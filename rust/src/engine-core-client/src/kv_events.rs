// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Subscription to the engines' KV-event publishers and snapshot recorders.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::broadcast::error::{RecvError, TryRecvError};
use tokio::sync::{OnceCell, Semaphore, broadcast};
use tokio_util::sync::CancellationToken;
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

/// How long snapshot bootstrap waits for one live message to confirm ZMQ SUB
/// delivery before requesting the snapshot from EngineCore.
const BOOTSTRAP_LIVE_TIMEOUT: Duration = Duration::from_secs(5);

/// Total time allowed for one snapshot request/reply round trip.
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a caller waits for another in-flight snapshot on the same rank.
const SNAPSHOT_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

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
    pub publisher_id: [u8; PUBLISHER_ID_LEN],
    /// Decoded event batches (`KVEventBatch` chunks) in engine order.
    pub chunks: Vec<KvEventBatch>,
}

/// A validated snapshot together with any contiguous live batches that arrived
/// during snapshot bootstrap and the live broadcast receiver to continue from.
pub struct KvSnapshotSubscription {
    pub snapshot: KvSnapshot,
    pub buffered: Vec<SequencedKvEventBatch>,
    pub live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
}

/// Resolve a connectable ZMQ address (`tcp://` or `ipc://`) for the engine's
/// snapshot recorder, or `None` when KV events or snapshots are disabled or use
/// a transport that cannot cross processes (such as `inproc://`).
pub fn connectable_snapshot_endpoint(config: &KvEventsConfig) -> Option<String> {
    if !config.enable_kv_cache_events || config.publisher != "zmq" {
        return None;
    }
    let frontend_endpoint = config.frontend_endpoint.as_deref()?;
    let raw = config.snapshot_endpoint.as_deref().filter(|s| !s.is_empty())?;
    resolve_snapshot_endpoint(raw, frontend_endpoint)
}

/// Per-rank publisher address, lazy relay, and single-flight snapshot slot.
struct RankEntry {
    publisher: Option<PublisherAddress>,
    relay: OnceCell<KvEventRelay>,
    one_snapshot: Arc<Semaphore>,
}

/// The KV event relays of the connected engines.
pub(crate) struct KvEventRelays {
    ranks: BTreeMap<u32, RankEntry>,
}

impl KvEventRelays {
    pub(crate) fn new(engines: &[ConnectedEngine]) -> Self {
        let ranks = engines
            .iter()
            .map(|engine| {
                let ready = &engine.ready_response;
                let entry = RankEntry {
                    publisher: PublisherAddress::of(ready.kv_events_config.as_ref()),
                    relay: OnceCell::new(),
                    one_snapshot: Arc::new(Semaphore::new(1)),
                };
                (ready.data_parallel_rank, entry)
            })
            .collect();
        Self { ranks }
    }

    fn rank_entry(&self, rank: u32) -> Result<&RankEntry> {
        self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
            rank,
            connected_ranks: self.ranks.keys().copied().collect(),
        })
    }

    async fn subscribe_entry(
        entry: &RankEntry,
        publisher: &PublisherAddress,
        runtime: &Handle,
    ) -> Result<broadcast::Receiver<Arc<SequencedKvEventBatch>>> {
        // A failed connect is retried by the next subscriber.
        let relay = entry
            .relay
            .get_or_try_init(|| async {
                AbortOnDropHandle::new(runtime.spawn(KvEventRelay::connect(publisher.clone())))
                    .await?
            })
            .await?;
        Ok(relay.live.subscribe())
    }

    /// The batches the engine of `rank` publishes from now on. The relay and
    /// its socket run on `runtime`.
    pub(crate) async fn subscribe(
        &self,
        rank: u32,
        runtime: &Handle,
    ) -> Result<broadcast::Receiver<Arc<SequencedKvEventBatch>>> {
        let entry = self.rank_entry(rank)?;
        let publisher = entry.publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        Self::subscribe_entry(entry, publisher, runtime).await
    }

    /// Subscribe to `rank`'s live KV event relay, confirm ZMQ SUB delivery,
    /// fetch a snapshot from the engine's snapshot recorder (at most one
    /// in-flight snapshot per rank), and validate post-snapshot continuity
    /// before returning.
    pub(crate) async fn subscribe_with_snapshot(
        &self,
        rank: u32,
        runtime: &Handle,
        shutdown: &CancellationToken,
    ) -> Result<KvSnapshotSubscription> {
        let entry = self.rank_entry(rank)?;
        let publisher = entry.publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        let snapshot_endpoint = publisher
            .snapshot_endpoint
            .clone()
            .ok_or(Error::KvSnapshotsNotEnabled { rank })?;

        let _permit = acquire_snapshot_slot(rank, &entry.one_snapshot, shutdown).await?;
        let mut live = Self::subscribe_entry(entry, publisher, runtime).await?;

        // Wait for one live batch (or 1s heartbeat) before requesting the
        // snapshot so the ZMQ SUB socket's subscription has reached PUB.
        let first_batch = wait_for_first_live_batch(rank, &mut live, shutdown).await?;

        // `broadcast::Receiver` buffers up to `LIVE_CAPACITY` batches while
        // EngineCore builds the snapshot; overflowing it surfaces as `Lagged`.
        let fetch = AbortOnDropHandle::new(runtime.spawn(fetch_snapshot(rank, snapshot_endpoint)));
        let snapshot = tokio::select! {
            _ = shutdown.cancelled() => {
                return Err(Error::ClientClosed {
                    message: "the server is shutting down".to_string(),
                });
            }
            result = fetch => result??,
        };

        let buffered = drain_and_validate_bootstrap(rank, first_batch, &snapshot, &mut live)?;
        Ok(KvSnapshotSubscription {
            snapshot,
            buffered,
            live,
        })
    }

    /// The tasks of the relays started so far.
    pub(crate) fn into_tasks(self) -> impl Iterator<Item = AbortOnDropHandle<()>> {
        (self.ranks.into_values()).filter_map(|entry| Some(entry.relay.into_inner()?.task))
    }
}

async fn acquire_snapshot_slot<'a>(
    rank: u32,
    semaphore: &'a Semaphore,
    shutdown: &CancellationToken,
) -> Result<tokio::sync::SemaphorePermit<'a>> {
    let acquire = tokio::time::timeout(SNAPSHOT_WAIT_TIMEOUT, semaphore.acquire());
    tokio::select! {
        _ = shutdown.cancelled() => Err(Error::ClientClosed {
            message: "the server is shutting down".to_string(),
        }),
        result = acquire => match result {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(_)) => Err(Error::ClientClosed {
                message: "the server is shutting down".to_string(),
            }),
            Err(_) => Err(Error::KvSnapshotBusy { rank }),
        },
    }
}

async fn wait_for_first_live_batch(
    rank: u32,
    live: &mut broadcast::Receiver<Arc<SequencedKvEventBatch>>,
    shutdown: &CancellationToken,
) -> Result<Arc<SequencedKvEventBatch>> {
    tokio::time::timeout(BOOTSTRAP_LIVE_TIMEOUT, async {
        loop {
            let recv = tokio::select! {
                _ = shutdown.cancelled() => {
                    return Err(Error::ClientClosed {
                        message: "the server is shutting down".to_string(),
                    });
                }
                recv = live.recv() => recv,
            };
            match recv {
                Ok(batch) => return Ok(batch),
                // Lag before the snapshot is requested cannot lose post-snapshot batches.
                Err(RecvError::Lagged(_)) => continue,
                Err(RecvError::Closed) => bail_unexpected_kv_event_message!(
                    "the KV event relay stopped while bootstrapping rank {rank}"
                ),
            }
        }
    })
    .await
    .map_err(|_| Error::UnexpectedKvEventMessage {
        message: format!(
            "timed out waiting for a live KV event on rank {rank} before requesting snapshot"
        ),
    })?
}

/// Drain batches buffered in `live` while the snapshot was fetched, verifying
/// strict `publisher_id` equality and sequence contiguity from
/// `snapshot.next_sequence_number` before the caller streams any snapshot bytes.
fn drain_and_validate_bootstrap(
    rank: u32,
    first_batch: Arc<SequencedKvEventBatch>,
    snapshot: &KvSnapshot,
    live: &mut broadcast::Receiver<Arc<SequencedKvEventBatch>>,
) -> Result<Vec<SequencedKvEventBatch>> {
    let publisher_id = &snapshot.publisher_id[..];
    let mut expected_seq = snapshot.next_sequence_number;
    let mut buffered = Vec::new();

    let mut check_batch = |batch: Arc<SequencedKvEventBatch>| -> Result<()> {
        if batch.batch.publisher_id.as_deref() != Some(publisher_id) {
            return Err(Error::KvSnapshotDataLoss {
                rank,
                message: "KV event publisher identity missing or changed during snapshot"
                    .to_string(),
            });
        }
        if batch.sequence_number < expected_seq {
            return Ok(());
        }
        if batch.sequence_number > expected_seq {
            return Err(Error::KvSnapshotDataLoss {
                rank,
                message: format!(
                    "KV event sequence gap during snapshot: expected {expected_seq}, got {}",
                    batch.sequence_number
                ),
            });
        }
        expected_seq = batch.sequence_number.saturating_add(1);
        buffered.push(Arc::unwrap_or_clone(batch));
        Ok(())
    };

    check_batch(first_batch)?;
    loop {
        match live.try_recv() {
            Ok(batch) => check_batch(batch)?,
            Err(TryRecvError::Empty) => return Ok(buffered),
            Err(TryRecvError::Lagged(_)) => {
                return Err(Error::KvSnapshotDataLoss {
                    rank,
                    message: "missed live KV events while building snapshot".to_string(),
                });
            }
            Err(TryRecvError::Closed) => {
                bail_unexpected_kv_event_message!(
                    "the KV event relay stopped while bootstrapping rank {rank}"
                )
            }
        }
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
        let snapshot_endpoint = connectable_snapshot_endpoint(config);
        Some(Self {
            endpoint,
            topic: config.topic.clone(),
            snapshot_endpoint,
        })
    }
}

/// Validate a ZMQ snapshot endpoint (`tcp://` or `ipc://`) and replace wildcard
/// bind hosts (`*`, `0.0.0.0`, `::`, `[::]`) with a connectable host of a
/// compatible address family.
fn resolve_snapshot_endpoint(snapshot_endpoint: &str, frontend_endpoint: &str) -> Option<String> {
    if snapshot_endpoint.starts_with("ipc://") {
        return Some(snapshot_endpoint.to_string());
    }
    let rest = snapshot_endpoint.strip_prefix("tcp://")?;
    let (host, port) = rest.rsplit_once(':')?;
    if port.is_empty() {
        return None;
    }
    let frontend_host = frontend_endpoint
        .strip_prefix("tcp://")
        .and_then(|s| s.rsplit_once(':'))
        .map(|(h, _)| h)
        .filter(|h| !matches!(*h, "*" | "0.0.0.0" | "::" | "[::]"));
    let is_ipv6_host = |h: &str| h.starts_with('[') || h.contains(':');
    let is_ipv4_host = |h: &str| !h.is_empty() && !is_ipv6_host(h);

    let target_host = match host {
        "*" => frontend_host.unwrap_or("127.0.0.1"),
        "0.0.0.0" => frontend_host.filter(|h| is_ipv4_host(h)).unwrap_or("127.0.0.1"),
        "::" | "[::]" => {
            if let Some(h) = frontend_host.filter(|h| is_ipv6_host(h)) {
                return Some(if h.starts_with('[') {
                    format!("tcp://{h}:{port}")
                } else {
                    format!("tcp://[{h}]:{port}")
                });
            }
            "[::1]"
        }
        _ => return Some(snapshot_endpoint.to_string()),
    };
    Some(format!("tcp://{target_host}:{port}"))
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
        .ok_or_else(|| Error::UnexpectedKvEventMessage {
            message: format!(
                "invalid KV snapshot reply: expected >=2 frames with 8-byte sequence and 16-byte publisher_id, got frame lengths {:?}",
                frames.iter().map(Bytes::len).collect::<Vec<_>>()
            ),
        })?;
    let publisher_id: [u8; PUBLISHER_ID_LEN] = frames
        .get(1)
        .and_then(|f| f.as_ref().try_into().ok())
        .ok_or_else(|| Error::UnexpectedKvEventMessage {
            message: format!(
                "invalid KV snapshot reply: expected 16-byte publisher_id, got frame lengths {:?}",
                frames.iter().map(Bytes::len).collect::<Vec<_>>()
            ),
        })?;
    let next_sequence_number = match i64::from_be_bytes(seq_bytes) {
        -2 => return Err(Error::KvSnapshotUnavailable { rank }),
        -1 => 0,
        seq if seq >= 0 => (seq as u64) + 1,
        seq => bail_unexpected_kv_event_message!(
            "invalid KV snapshot sequence sentinel {seq} on rank {rank}"
        ),
    };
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
    fn resolve_snapshot_endpoint_handles_wildcards_families_and_inproc() {
        assert_eq!(
            resolve_snapshot_endpoint("tcp://*:5559", "ipc:///tmp/vllm-kv0").as_deref(),
            Some("tcp://127.0.0.1:5559")
        );
        assert_eq!(
            resolve_snapshot_endpoint("tcp://0.0.0.0:5559", "tcp://10.0.0.2:41233").as_deref(),
            Some("tcp://10.0.0.2:5559")
        );
        // IPv4 wildcard must not substitute an IPv6 frontend host, and vice versa.
        assert_eq!(
            resolve_snapshot_endpoint("tcp://0.0.0.0:5559", "tcp://[fd00::1]:41233").as_deref(),
            Some("tcp://127.0.0.1:5559")
        );
        assert_eq!(
            resolve_snapshot_endpoint("tcp://[::]:5559", "tcp://10.0.0.2:41233").as_deref(),
            Some("tcp://[::1]:5559")
        );
        assert_eq!(
            resolve_snapshot_endpoint("tcp://:::5559", "ipc:///tmp/vllm-kv0").as_deref(),
            Some("tcp://[::1]:5559")
        );
        assert_eq!(
            resolve_snapshot_endpoint("tcp://:::5559", "tcp://[fd00::1]:41233").as_deref(),
            Some("tcp://[fd00::1]:5559")
        );
        assert_eq!(
            resolve_snapshot_endpoint("tcp://10.0.0.5:5559", "ipc:///tmp/vllm-kv0").as_deref(),
            Some("tcp://10.0.0.5:5559")
        );
        assert_eq!(
            resolve_snapshot_endpoint("ipc:///tmp/snap.sock", "ipc:///tmp/vllm-kv0").as_deref(),
            Some("ipc:///tmp/snap.sock")
        );
        assert_eq!(
            resolve_snapshot_endpoint("inproc://kv-snap", "ipc:///tmp/vllm-kv0"),
            None
        );
    }

    #[test]
    fn decode_snapshot_reply_handles_sentinels_max_and_malformed_frames() {
        let publisher_id = [0xab; 16];
        let pub_frame = Bytes::copy_from_slice(&publisher_id);

        let empty = decode_snapshot_reply(
            0,
            vec![
                Bytes::copy_from_slice(&(-1_i64).to_be_bytes()),
                pub_frame.clone(),
            ],
        )
        .unwrap();
        assert_eq!(empty.next_sequence_number, 0);
        assert_eq!(empty.publisher_id, publisher_id);
        assert!(empty.chunks.is_empty());

        let max_seq = decode_snapshot_reply(
            0,
            vec![
                Bytes::copy_from_slice(&i64::MAX.to_be_bytes()),
                pub_frame.clone(),
            ],
        )
        .unwrap();
        assert_eq!(max_seq.next_sequence_number, (i64::MAX as u64) + 1);

        let unavailable = decode_snapshot_reply(
            0,
            vec![
                Bytes::copy_from_slice(&(-2_i64).to_be_bytes()),
                pub_frame.clone(),
            ],
        )
        .unwrap_err();
        assert!(matches!(
            unavailable,
            Error::KvSnapshotUnavailable { rank: 0 }
        ));

        let bad_sentinel = decode_snapshot_reply(
            0,
            vec![Bytes::copy_from_slice(&(-3_i64).to_be_bytes()), pub_frame],
        )
        .unwrap_err();
        assert!(matches!(
            bad_sentinel,
            Error::UnexpectedKvEventMessage { .. }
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

    #[test]
    fn bootstrap_validation_splices_contiguous_batches_and_rejects_gaps_or_missing_id() {
        let publisher_id = [0x3c; 16];
        let snapshot = KvSnapshot {
            next_sequence_number: 6,
            publisher_id,
            chunks: vec![],
        };
        let make = |seq: u64, pub_id: Option<[u8; 16]>| {
            Arc::new(SequencedKvEventBatch {
                sequence_number: seq,
                batch: KvEventBatch {
                    ts: 1.0,
                    events: vec![],
                    data_parallel_rank: Some(0),
                    publisher_id: pub_id.map(|id| id.to_vec()),
                },
            })
        };

        // Contiguous splice: seq 5 dropped, seq 6 and 7 retained.
        let (tx, mut rx) = broadcast::channel(16);
        let first = make(5, Some(publisher_id));
        tx.send(make(6, Some(publisher_id))).unwrap();
        tx.send(make(7, Some(publisher_id))).unwrap();
        let buffered = drain_and_validate_bootstrap(0, first, &snapshot, &mut rx).unwrap();
        assert_eq!(
            buffered.iter().map(|b| b.sequence_number).collect::<Vec<_>>(),
            vec![6, 7]
        );

        // Missing publisher_id on a live batch fails with KvSnapshotDataLoss.
        let (tx, mut rx) = broadcast::channel(16);
        let first = make(5, Some(publisher_id));
        tx.send(make(6, None)).unwrap();
        let err = drain_and_validate_bootstrap(0, first, &snapshot, &mut rx).unwrap_err();
        assert!(matches!(err, Error::KvSnapshotDataLoss { rank: 0, .. }));

        // Bootstrap sequence gap fails before streaming.
        let (tx, mut rx) = broadcast::channel(16);
        let first = make(5, Some(publisher_id));
        tx.send(make(7, Some(publisher_id))).unwrap();
        let err = drain_and_validate_bootstrap(0, first, &snapshot, &mut rx).unwrap_err();
        assert!(matches!(err, Error::KvSnapshotDataLoss { rank: 0, .. }));
    }
}
