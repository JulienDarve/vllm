// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Subscription to the engines' KV-event publishers.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::{OnceCell, broadcast};
use tokio_util::task::AbortOnDropHandle;
use tracing::warn;
use zeromq::prelude::{Socket, SocketRecv, SocketSend};
use zeromq::{ReqSocket, SocketOptions, SubSocket, ZmqMessage};

use crate::error::{Error, Result, bail_unexpected_kv_event_message};
use crate::protocol::handshake::KvEventsConfig;
use crate::protocol::kv_events::KvEventBatch;
use crate::transport::ConnectedEngine;

/// How long connecting to the publisher may take.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Total time allowed for one snapshot request/reply round trip.
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);

/// Request payload expected by `KVEventSnapshotRecorder`.
const SNAPSHOT_REQUEST: &[u8] = b"snapshot";

/// Publisher identity length in bytes (UUIDv4).
const PUBLISHER_ID_LEN: usize = 16;

/// Live batches a subscriber may fall behind by before it skips ahead.
const LIVE_CAPACITY: usize = 1024;

/// Pause after a failed read from the publisher, which fails repeatedly while
/// the connection is down.
const RETRY_DELAY: Duration = Duration::from_secs(1);

/// A KV event batch with the sequence number it was published with.
#[derive(Debug, Clone, PartialEq)]
pub struct SequencedKvEventBatch {
    pub sequence_number: u64,
    pub batch: KvEventBatch,
}

/// Snapshot reply returned by an engine's `KVEventSnapshotRecorder`.
#[derive(Debug, Clone, PartialEq)]
pub struct KvSnapshot {
    /// First live sequence number not covered by this snapshot.
    pub next_sequence_number: u64,
    /// 16-byte publisher identity from the snapshot reply.
    pub publisher_id: Vec<u8>,
    /// Decoded event batches (`KVEventBatch` chunks) in engine order.
    pub chunks: Vec<KvEventBatch>,
}

/// The KV event relays of the connected engines.
pub(crate) struct KvEventRelays {
    /// By data-parallel rank: the private address its engine publishes on for
    /// this frontend, and its relay, started by its first subscriber.
    ranks: BTreeMap<u32, (Option<PublisherAddress>, OnceCell<KvEventRelay>)>,
}

impl KvEventRelays {
    pub(crate) fn new(engines: &[ConnectedEngine]) -> Self {
        let ranks = engines
            .iter()
            .map(|engine| {
                let ready = &engine.ready_response;
                let publisher = PublisherAddress::of(ready.kv_events_config.as_ref());
                (ready.data_parallel_rank, (publisher, OnceCell::new()))
            })
            .collect();
        Self { ranks }
    }

    /// The batches the engine of `rank` publishes from now on. The relay and
    /// its socket run on `runtime`.
    pub(crate) async fn subscribe(
        &self,
        rank: u32,
        runtime: &Handle,
    ) -> Result<broadcast::Receiver<Arc<SequencedKvEventBatch>>> {
        let (publisher, relay) =
            self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
                rank,
                connected_ranks: self.ranks.keys().copied().collect(),
            })?;
        let publisher = publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        // A failed connect is retried by the next subscriber.
        let relay = relay
            .get_or_try_init(|| async {
                AbortOnDropHandle::new(runtime.spawn(KvEventRelay::connect(publisher.clone())))
                    .await?
            })
            .await?;
        Ok(relay.live.subscribe())
    }

    /// Check whether `rank` is connected, publishes KV events, and has a
    /// configured snapshot endpoint.
    pub(crate) fn check_snapshot_enabled(&self, rank: u32) -> Result<()> {
        let (publisher, _) =
            self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
                rank,
                connected_ranks: self.ranks.keys().copied().collect(),
            })?;
        let publisher = publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        if publisher.snapshot_endpoint.is_none() {
            return Err(Error::KvSnapshotsNotEnabled { rank });
        }
        Ok(())
    }

    /// Request a KV cache snapshot from the engine of `rank` over ZMQ REQ/ROUTER.
    pub(crate) async fn get_snapshot(&self, rank: u32, runtime: &Handle) -> Result<KvSnapshot> {
        let (publisher, _) =
            self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
                rank,
                connected_ranks: self.ranks.keys().copied().collect(),
            })?;
        let publisher = publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        let endpoint = publisher
            .snapshot_endpoint
            .clone()
            .ok_or(Error::KvSnapshotsNotEnabled { rank })?;
        AbortOnDropHandle::new(runtime.spawn(fetch_snapshot(rank, endpoint))).await?
    }

    /// The tasks of the relays started so far.
    pub(crate) fn into_tasks(self) -> impl Iterator<Item = AbortOnDropHandle<()>> {
        (self.ranks.into_values()).filter_map(|(_, relay)| Some(relay.into_inner()?.task))
    }
}

/// Where an engine publishes its KV events for this frontend.
#[derive(Clone)]
struct PublisherAddress {
    endpoint: String,
    topic: String,
    snapshot_endpoint: Option<String>,
}

impl PublisherAddress {
    /// The private address of an engine that publishes KV events to this
    /// frontend, as its ZMQ publisher reports it bound.
    fn of(config: Option<&KvEventsConfig>) -> Option<Self> {
        let config =
            config.filter(|config| config.enable_kv_cache_events && config.publisher == "zmq")?;
        let endpoint = config.frontend_endpoint.clone()?;
        let snapshot_endpoint = config
            .snapshot_endpoint
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| connectable_snapshot_endpoint(s, &endpoint));
        Some(Self {
            endpoint,
            topic: config.topic.clone(),
            snapshot_endpoint,
        })
    }
}

/// Replace wildcard bind hosts (`*`, `0.0.0.0`, `[::]`) in `snapshot_endpoint`
/// with a connectable host derived from `frontend_endpoint` (or loopback for
/// local IPC engines).
fn connectable_snapshot_endpoint(snapshot_endpoint: &str, frontend_endpoint: &str) -> String {
    let Some(rest) = snapshot_endpoint.strip_prefix("tcp://") else {
        return snapshot_endpoint.to_string();
    };
    let Some((host, port)) = rest.rsplit_once(':') else {
        return snapshot_endpoint.to_string();
    };
    if !matches!(host, "*" | "0.0.0.0" | "[::]") {
        return snapshot_endpoint.to_string();
    }
    let frontend_host = frontend_endpoint
        .strip_prefix("tcp://")
        .and_then(|s| s.rsplit_once(':'))
        .map(|(h, _)| h)
        .filter(|h| !matches!(*h, "*" | "0.0.0.0" | "[::]"));
    let target_host = frontend_host.unwrap_or(if host == "[::]" { "[::1]" } else { "127.0.0.1" });
    format!("tcp://{target_host}:{port}")
}

/// Forward one snapshot request to the engine's `KVEventSnapshotRecorder`
/// ROUTER socket and decode the multipart reply.
async fn fetch_snapshot(rank: u32, endpoint: String) -> Result<KvSnapshot> {
    tokio::time::timeout(SNAPSHOT_TIMEOUT, async {
        let mut options = SocketOptions::default();
        options.connect_timeout(CONNECT_TIMEOUT);
        let mut req = ReqSocket::with_options(options);
        req.connect(&endpoint).await?;
        req.send(ZmqMessage::from(Bytes::from_static(SNAPSHOT_REQUEST))).await?;
        let frames = req.recv().await?.into_vec();
        decode_snapshot_reply(rank, frames)
    })
    .await
    .map_err(|_| Error::UnexpectedKvEventMessage {
        message: format!(
            "KV snapshot request for rank {rank} timed out after {SNAPSHOT_TIMEOUT:?}"
        ),
    })?
}

fn decode_snapshot_reply(rank: u32, frames: Vec<Bytes>) -> Result<KvSnapshot> {
    let seq_bytes: [u8; 8] = frames
        .first()
        .and_then(|f| f.as_ref().try_into().ok())
        .ok_or_else(|| {
            Error::UnexpectedKvEventMessage {
                message: format!(
                    "invalid KV snapshot reply: expected >=2 frames with 8-byte sequence and 16-byte publisher_id, got frame lengths {:?}",
                    frames.iter().map(Bytes::len).collect::<Vec<_>>()
                ),
            }
        })?;
    let publisher_id = match frames.get(1) {
        Some(frame) if frame.len() == PUBLISHER_ID_LEN => frame.to_vec(),
        _ => bail_unexpected_kv_event_message!(
            "invalid KV snapshot reply: expected 16-byte publisher_id, got frame lengths {:?}",
            frames.iter().map(Bytes::len).collect::<Vec<_>>()
        ),
    };
    let seq = i64::from_be_bytes(seq_bytes);
    if seq < -1 {
        return Err(Error::KvSnapshotUnavailable { rank });
    }
    let next_sequence_number = (seq + 1) as u64;
    let chunks = frames[2..]
        .iter()
        .map(|frame| KvEventBatch::decode(frame))
        .collect::<Result<Vec<_>>>()?;
    Ok(KvSnapshot {
        next_sequence_number,
        publisher_id,
        chunks,
    })
}

/// Forwards one engine's KV event batches, as its PUB socket delivers them,
/// to any number of subscribers.
struct KvEventRelay {
    live: broadcast::Sender<Arc<SequencedKvEventBatch>>,
    task: AbortOnDropHandle<()>,
}

impl KvEventRelay {
    async fn connect(publisher: PublisherAddress) -> Result<Self> {
        let subscriber = KvEventSubscriber::connect(&publisher.endpoint, &publisher.topic).await?;
        let (live, _) = broadcast::channel(LIVE_CAPACITY);
        let task = tokio::spawn(follow(subscriber, live.clone()));
        Ok(Self {
            live,
            task: AbortOnDropHandle::new(task),
        })
    }
}

async fn follow(
    mut subscriber: KvEventSubscriber,
    live: broadcast::Sender<Arc<SequencedKvEventBatch>>,
) {
    loop {
        let (sequence_number, payload) = match subscriber.next().await {
            Ok(published) => published,
            Err(error) => {
                warn!(error = %error.as_report(), "failed to read KV events from the engine");
                tokio::time::sleep(RETRY_DELAY).await;
                continue;
            }
        };
        if live.receiver_count() == 0 {
            continue;
        }
        let batch = match KvEventBatch::decode(&payload) {
            Ok(batch) => batch,
            // A batch that cannot be decoded leaves a gap in the sequence numbers.
            Err(error) => {
                warn!(sequence_number, error = %error.as_report(), "dropping undecodable KV event batch");
                continue;
            }
        };
        // No receiver is not an error: subscribers come and go.
        let _ = live.send(Arc::new(SequencedKvEventBatch {
            sequence_number,
            batch,
        }));
    }
}

/// Subscriber to the PUB socket of one engine's `ZmqEventPublisher`.
struct KvEventSubscriber {
    events: SubSocket,
}

impl KvEventSubscriber {
    async fn connect(endpoint: &str, topic: &str) -> Result<Self> {
        let mut options = SocketOptions::default();
        options.connect_timeout(CONNECT_TIMEOUT);
        let mut events = SubSocket::with_options(options);
        events.connect(endpoint).await?;
        events.subscribe(topic).await?;
        Ok(Self { events })
    }

    /// The next batch the PUB socket delivers, with its sequence number. The
    /// socket drops batches its subscriber does not read in time.
    async fn next(&mut self) -> Result<(u64, Bytes)> {
        // `(topic, sequence number, payload)`.
        let mut frames = self.events.recv().await?.into_vec();
        let sequence_number = match frames.get(1).map(|frame| frame.as_ref()) {
            Some(&[b0, b1, b2, b3, b4, b5, b6, b7]) if frames.len() == 3 => {
                u64::from_be_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
            }
            _ => bail_unexpected_kv_event_message!(
                "expected 3 frames with an 8-byte sequence number, got frame lengths {:?}",
                frames.iter().map(Bytes::len).collect::<Vec<_>>()
            ),
        };
        Ok((sequence_number, frames.swap_remove(2)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connectable_snapshot_endpoint_resolves_wildcards() {
        assert_eq!(
            connectable_snapshot_endpoint("tcp://*:5559", "ipc:///tmp/vllm-kv0"),
            "tcp://127.0.0.1:5559"
        );
        assert_eq!(
            connectable_snapshot_endpoint("tcp://0.0.0.0:5559", "tcp://10.0.0.2:41233"),
            "tcp://10.0.0.2:5559"
        );
        assert_eq!(
            connectable_snapshot_endpoint("tcp://[::]:5559", "ipc:///tmp/vllm-kv0"),
            "tcp://[::1]:5559"
        );
        assert_eq!(
            connectable_snapshot_endpoint("tcp://10.0.0.5:5559", "ipc:///tmp/vllm-kv0"),
            "tcp://10.0.0.5:5559"
        );
        assert_eq!(
            connectable_snapshot_endpoint("ipc:///tmp/snap.sock", "ipc:///tmp/vllm-kv0"),
            "ipc:///tmp/snap.sock"
        );
    }

    #[test]
    fn decode_snapshot_reply_handles_sentinels_and_malformed_frames() {
        let publisher_id = Bytes::from_static(&[0xab; 16]);
        let empty = decode_snapshot_reply(
            0,
            vec![
                Bytes::copy_from_slice(&(-1_i64).to_be_bytes()),
                publisher_id.clone(),
            ],
        )
        .unwrap();
        assert_eq!(empty.next_sequence_number, 0);
        assert_eq!(empty.publisher_id, publisher_id.as_ref());
        assert!(empty.chunks.is_empty());

        let unavailable = decode_snapshot_reply(
            0,
            vec![
                Bytes::copy_from_slice(&(-2_i64).to_be_bytes()),
                publisher_id,
            ],
        )
        .unwrap_err();
        assert!(matches!(
            unavailable,
            Error::KvSnapshotUnavailable { rank: 0 }
        ));

        let bad_id = decode_snapshot_reply(
            0,
            vec![
                Bytes::copy_from_slice(&0_i64.to_be_bytes()),
                Bytes::from_static(b"short"),
            ],
        )
        .unwrap_err();
        assert!(matches!(bad_id, Error::UnexpectedKvEventMessage { .. }));
    }
}
