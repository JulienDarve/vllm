// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::Stream;
use thiserror_ext::AsReport as _;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::warn;
use vllm_engine_core_client::Error as EngineCoreError;
use vllm_engine_core_client::kv_events::{KvSnapshot, SequencedKvEventBatch};
use vllm_engine_core_client::protocol::kv_events::{
    BlockRemoved, BlockStored, ExternalBlockHash, ExtraKeyValue, KvCacheEvent, KvEventBatch,
};

use super::{KvEventsServer, pb};
use crate::state::AppState;

pub(crate) type KvEventsGrpcService = KvEventsServer<KvEventsServiceImpl>;

type StreamItem = pb::subscribe_kv_events_response::Item;

/// How long `start.snapshot` waits for one live message to confirm ZMQ SUB
/// delivery before requesting the snapshot from EngineCore.
const BOOTSTRAP_LIVE_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum live batches buffered while waiting for the EngineCore snapshot reply.
const MAX_BOOTSTRAP_BATCHES: usize = 4096;

/// gRPC KV event service: re-publishes each engine's ZMQ KV events as typed
/// streams and forwards snapshot requests to the engine's snapshot recorder.
pub struct KvEventsServiceImpl {
    state: Arc<AppState>,
    /// Ends the streams, which would otherwise hold up a graceful shutdown.
    shutdown: CancellationToken,
}

impl KvEventsServiceImpl {
    pub fn new(state: Arc<AppState>, shutdown: CancellationToken) -> Self {
        Self { state, shutdown }
    }

    async fn subscribe_from_snapshot(
        &self,
        rank: u32,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + Send>>,
        Status,
    > {
        let client = self.state.engine_core_client();
        client
            .check_kv_snapshot_enabled(rank)
            .map_err(|error| snapshot_status(rank, error))?;
        let mut live = client
            .subscribe_kv_events(rank)
            .await
            .map_err(|error| subscribe_status(rank, error))?;

        // Wait for one live batch (or heartbeat) before requesting the snapshot,
        // proving the ZMQ SUB socket's subscription has reached the publisher.
        let mut buffered = VecDeque::new();
        let first_batch = tokio::time::timeout(BOOTSTRAP_LIVE_TIMEOUT, async {
            loop {
                let recv = tokio::select! {
                    _ = self.shutdown.cancelled() => {
                        return Err(Status::unavailable("the server is shutting down"));
                    }
                    recv = live.recv() => recv,
                };
                match recv {
                    Ok(batch) => return Ok(batch),
                    // Lag before the snapshot is requested does not lose post-snapshot batches.
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => {
                        return Err(Status::unavailable("the KV event relay stopped"));
                    }
                }
            }
        })
        .await
        .map_err(|_| {
            Status::unavailable(format!(
                "timed out waiting for a live KV event on rank {rank} before requesting snapshot"
            ))
        })??;
        buffered.push_back(first_batch);

        // Fetch the EngineCore snapshot while draining live batches so the
        // broadcast receiver does not lag while the snapshot is built.
        let snapshot_fut = client.get_kv_snapshot(rank);
        tokio::pin!(snapshot_fut);
        let snapshot = loop {
            tokio::select! {
                _ = self.shutdown.cancelled() => {
                    return Err(Status::unavailable("the server is shutting down"));
                }
                result = &mut snapshot_fut => {
                    break result.map_err(|error| snapshot_status(rank, error))?;
                }
                recv = live.recv() => {
                    match recv {
                        Ok(batch) => {
                            if buffered.len() >= MAX_BOOTSTRAP_BATCHES {
                                return Err(Status::data_loss(
                                    "live KV event buffer overflowed during snapshot",
                                ));
                            }
                            buffered.push_back(batch);
                        }
                        Err(RecvError::Lagged(_)) => {
                            return Err(Status::data_loss(
                                "missed live KV events while building snapshot",
                            ));
                        }
                        Err(RecvError::Closed) => {
                            return Err(Status::unavailable("the KV event relay stopped"));
                        }
                    }
                }
            }
        };

        if buffered
            .back()
            .and_then(|batch| batch.batch.publisher_id.as_deref())
            .is_some_and(|live_id| live_id != snapshot.publisher_id.as_slice())
        {
            return Err(Status::data_loss(
                "the KV event publisher restarted while building snapshot",
            ));
        }

        // Drop buffered batches already covered by the snapshot.
        let next_seq = snapshot.next_sequence_number;
        let publisher_id = snapshot.publisher_id.as_slice();
        buffered.retain(|batch| {
            let is_same_publisher =
                batch.batch.publisher_id.as_deref().is_none_or(|id| id == publisher_id);
            is_same_publisher && batch.sequence_number >= next_seq
        });

        Ok(Box::pin(kv_snapshot_and_live_responses(
            snapshot,
            buffered,
            live,
            self.shutdown.clone(),
        )))
    }
}

#[tonic::async_trait]
impl pb::kv_events_server::KvEvents for KvEventsServiceImpl {
    type SubscribeKvEventsStream =
        Pin<Box<dyn Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + Send>>;

    async fn subscribe_kv_events(
        &self,
        request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        use pb::subscribe_kv_events_request::Start;

        let request = request.into_inner();
        let rank = request.data_parallel_rank;
        let stream: Self::SubscribeKvEventsStream = match request.start {
            None => {
                let live = (self.state.engine_core_client().subscribe_kv_events(rank).await)
                    .map_err(|error| subscribe_status(rank, error))?;
                Box::pin(kv_event_responses(live, rank, self.shutdown.clone()))
            }
            Some(Start::Snapshot(pb::KvSnapshotStart {})) => {
                self.subscribe_from_snapshot(rank).await?
            }
        };

        Ok(Response::new(stream))
    }
}

fn subscribe_status(rank: u32, error: EngineCoreError) -> Status {
    match error {
        EngineCoreError::InvalidDataParallelRank { .. } => {
            Status::invalid_argument(error.to_report_string())
        }
        EngineCoreError::KvEventsNotPublished { .. } => Status::failed_precondition(format!(
            "{}; enable them with --kv-events-config",
            error.as_report()
        )),
        // A failed connect is retried by the next subscriber.
        error => Status::unavailable(format!(
            "failed to connect to the KV event publisher of rank {rank}: {}",
            error.as_report()
        )),
    }
}

fn snapshot_status(rank: u32, error: EngineCoreError) -> Status {
    match error {
        EngineCoreError::InvalidDataParallelRank { .. } => {
            Status::invalid_argument(error.to_report_string())
        }
        EngineCoreError::KvEventsNotPublished { .. } => Status::failed_precondition(format!(
            "{}; enable them with --kv-events-config",
            error.as_report()
        )),
        EngineCoreError::KvSnapshotsNotEnabled { .. } => Status::failed_precondition(format!(
            "{}; set snapshot_endpoint in --kv-events-config",
            error.as_report()
        )),
        EngineCoreError::KvSnapshotUnavailable { .. } => {
            Status::unavailable(error.to_report_string())
        }
        error => Status::unavailable(format!(
            "failed to fetch KV snapshot from rank {rank}: {}",
            error.as_report()
        )),
    }
}

#[try_stream]
async fn kv_snapshot_and_live_responses(
    snapshot: KvSnapshot,
    mut buffered: VecDeque<Arc<SequencedKvEventBatch>>,
    mut live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::SubscribeKvEventsResponse, Status>,
) -> Result<(), Status> {
    let publisher_id = snapshot.publisher_id;
    let mut expected_seq = snapshot.next_sequence_number;

    for chunk in snapshot.chunks {
        if shutdown.is_cancelled() {
            return Err(Status::unavailable("the server is shutting down"));
        }
        y.yield_ok(pb::SubscribeKvEventsResponse {
            item: Some(StreamItem::SnapshotBlocks(pb::KvSnapshotBlocks {
                events: chunk.events.into_iter().map(event_to_proto).collect(),
            })),
        })
        .await;
    }
    if shutdown.is_cancelled() {
        return Err(Status::unavailable("the server is shutting down"));
    }
    y.yield_ok(pb::SubscribeKvEventsResponse {
        item: Some(StreamItem::SnapshotEnd(pb::KvSnapshotEnd {
            next_sequence_number: expected_seq,
            complete: true,
        })),
    })
    .await;

    loop {
        let sequenced = if let Some(batch) = buffered.pop_front() {
            Arc::unwrap_or_clone(batch)
        } else {
            let recv = tokio::select! {
                _ = shutdown.cancelled() => {
                    return Err(Status::unavailable("the server is shutting down"));
                }
                recv = live.recv() => recv,
            };
            match recv {
                Ok(batch) => Arc::unwrap_or_clone(batch),
                Err(RecvError::Lagged(_)) => {
                    return Err(Status::data_loss("the KV event subscriber fell behind"));
                }
                Err(RecvError::Closed) => {
                    return Err(Status::unavailable("the KV event relay stopped"));
                }
            }
        };

        if sequenced
            .batch
            .publisher_id
            .as_deref()
            .is_some_and(|id| id != publisher_id.as_slice())
        {
            return Err(Status::data_loss("the KV event publisher restarted"));
        }
        if sequenced.sequence_number < expected_seq {
            continue;
        }
        if sequenced.sequence_number > expected_seq {
            return Err(Status::data_loss(format!(
                "KV event sequence gap: expected {expected_seq}, got {}",
                sequenced.sequence_number
            )));
        }
        expected_seq = sequenced.sequence_number.saturating_add(1);
        y.yield_ok(pb::SubscribeKvEventsResponse {
            item: Some(StreamItem::Batch(batch_to_proto(
                sequenced.sequence_number,
                sequenced.batch,
            ))),
        })
        .await;
    }
}

#[try_stream]
async fn kv_event_responses(
    mut live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
    data_parallel_rank: u32,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::SubscribeKvEventsResponse, Status>,
) -> Result<(), Status> {
    loop {
        let batch = tokio::select! {
            _ = shutdown.cancelled() => {
                return Err(Status::unavailable("the server is shutting down"));
            }
            batch = live.recv() => batch,
        };
        let SequencedKvEventBatch {
            sequence_number,
            batch,
        } = match batch {
            Ok(batch) => Arc::unwrap_or_clone(batch),
            // The subscriber sees the skipped batches as a gap in sequence numbers.
            Err(RecvError::Lagged(skipped)) => {
                warn!(data_parallel_rank, skipped, "KV event subscriber lagged");
                continue;
            }
            Err(RecvError::Closed) => {
                return Err(Status::unavailable("the KV event relay stopped"));
            }
        };
        y.yield_ok(pb::SubscribeKvEventsResponse {
            item: Some(StreamItem::Batch(batch_to_proto(sequence_number, batch))),
        })
        .await;
    }
}

fn batch_to_proto(sequence_number: u64, batch: KvEventBatch) -> pb::KvEventBatch {
    pb::KvEventBatch {
        sequence_number,
        ts: batch.ts,
        data_parallel_rank: batch.data_parallel_rank,
        events: batch.events.into_iter().map(event_to_proto).collect(),
    }
}

fn event_to_proto(event: KvCacheEvent) -> pb::KvCacheEvent {
    use pb::kv_cache_event::Event;

    let event = match event {
        KvCacheEvent::BlockStored(stored) => Event::BlockStored(stored_to_proto(stored)),
        KvCacheEvent::BlockRemoved(removed) => Event::BlockRemoved(removed_to_proto(removed)),
        KvCacheEvent::AllBlocksCleared => Event::AllBlocksCleared(pb::AllBlocksCleared {}),
    };
    pb::KvCacheEvent { event: Some(event) }
}

fn stored_to_proto(stored: BlockStored) -> pb::BlockStored {
    let extra_keys =
        stored
            .extra_keys
            .unwrap_or_default()
            .into_iter()
            .map(|keys| pb::BlockExtraKeys {
                keys: keys.unwrap_or_default().into_iter().map(extra_key_to_proto).collect(),
            });

    pb::BlockStored {
        block_hashes: stored.block_hashes.into_iter().map(hash_to_proto).collect(),
        parent_block_hash: stored.parent_block_hash.map(hash_to_proto),
        token_ids: stored.token_ids,
        block_size: stored.block_size,
        lora_id: stored.lora_id,
        medium: stored.medium,
        lora_name: stored.lora_name,
        extra_keys: extra_keys.collect(),
        group_idx: stored.group_idx,
        kv_cache_spec_kind: stored.kv_cache_spec_kind,
        kv_cache_spec_sliding_window: stored.kv_cache_spec_sliding_window,
        locality: stored.locality,
        ownership: stored.ownership,
        session_id: stored.session_id,
        lookahead_token_ids: (stored.lookahead_token_ids.unwrap_or_default().into_iter())
            .map(|ids| pb::TokenIds { ids })
            .collect(),
    }
}

fn removed_to_proto(removed: BlockRemoved) -> pb::BlockRemoved {
    pb::BlockRemoved {
        block_hashes: removed.block_hashes.into_iter().map(hash_to_proto).collect(),
        medium: removed.medium,
        group_idx: removed.group_idx,
        locality: removed.locality,
        ownership: removed.ownership,
    }
}

fn hash_to_proto(hash: ExternalBlockHash) -> pb::BlockHash {
    use pb::block_hash::Value;

    let value = match hash {
        ExternalBlockHash::Unsigned(value) => Value::UnsignedValue(value),
        ExternalBlockHash::Signed(value) => Value::SignedValue(value),
        ExternalBlockHash::Digest(digest) => Value::Digest(digest),
    };
    pb::BlockHash { value: Some(value) }
}

fn extra_key_to_proto(key: ExtraKeyValue) -> pb::ExtraKeyValue {
    use pb::extra_key_value::Value;

    let value = match key {
        ExtraKeyValue::Text(text) => Value::Text(text),
        ExtraKeyValue::Data(data) => Value::Data(data),
        ExtraKeyValue::Integer(value) => Value::Integer(value),
        ExtraKeyValue::Tuple(items) => Value::Tuple(pb::ExtraKeyTuple {
            items: items.into_iter().map(extra_key_to_proto).collect(),
        }),
    };
    pb::ExtraKeyValue { value: Some(value) }
}
