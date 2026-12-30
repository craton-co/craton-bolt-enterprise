// SPDX-License-Identifier: BUSL-1.1

//! Pure-Rust embedded Raft control-plane state machine for coordinator HA.
//!
//! Holds cluster membership, resource pool configs, catalog entries, and distributed
//! cache topology for a 3- or 5-node consensus group. [`RaftCluster`] replicates them between
//! in-process nodes. Over a network, [`RaftDriver`] provides leader election and liveness only:
//! shipping log entries and snapshots to followers is up to the application.

use std::cmp::Reverse;
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex, OnceLock, Weak};
use std::task::{Poll, Waker};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bolt_core_spi::{BoltError, BoltResult};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

/// Raft `RequestVote` RPC payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestVoteRequest {
    pub term: u64,
    pub candidate_id: u64,
    pub last_log_index: u64,
    pub last_log_term: u64,
}

/// Raft `RequestVote` RPC reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestVoteResponse {
    pub term: u64,
    pub vote_granted: bool,
}

/// Raft `AppendEntries` RPC payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppendEntriesRequest {
    pub term: u64,
    pub leader_id: u64,
    pub prev_log_index: u64,
    pub prev_log_term: u64,
    pub entries: Vec<LogEntry>,
    pub leader_commit: u64,
}

/// Raft `AppendEntries` RPC reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppendEntriesResponse {
    pub term: u64,
    pub success: bool,
}

/// Async network transport abstraction for Raft consensus RPCs.
///
/// # Timeouts
///
/// [`RaftDriver::drive_tick`] drops RPC futures that are still pending after its RPC timeout
/// ([`RaftDriver::with_rpc_timeout`]), so implementations must be cancel-safe. They must also
/// never block the calling thread: a blocking call stalls every other peer.
///
/// # Security boundary
///
/// Implementations must authenticate peers at the transport layer (e.g., mTLS or a static peer
/// allowlist): [`RaftDriver`] admits unknown candidates with strictly newer valid logs for dynamic
/// membership joins, so an unauthenticated peer can otherwise exhaust `current_term`.
#[async_trait]
pub trait RaftTransport: Send + Sync {
    async fn send_request_vote(
        &self,
        target: u64,
        req: RequestVoteRequest,
    ) -> BoltResult<RequestVoteResponse>;

    async fn send_append_entries(
        &self,
        target: u64,
        req: AppendEntriesRequest,
    ) -> BoltResult<AppendEntriesResponse>;

    /// Send a Raft §9.6 Pre-Vote RPC without mutating the target's term or vote.
    async fn send_pre_vote(
        &self,
        _target: u64,
        _req: RequestVoteRequest,
    ) -> BoltResult<RequestVoteResponse> {
        Err(BoltError::Internal(
            "pre-vote not supported by transport".into(),
        ))
    }
}

/// Raft replica role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeRole {
    Follower,
    Candidate,
    Leader,
}

/// Control-plane command replicated through the Raft log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RaftCommand {
    AddNode {
        node_id: String,
        endpoint: String,
    },
    RemoveNode {
        node_id: String,
    },
    SetResourcePool {
        pool: String,
        weight: u32,
        max_vram_bytes: u64,
    },
    UpdateCatalogEntry {
        key: String,
        value: String,
    },
    UpdateCacheTopology {
        key: String,
        nodes: Vec<String>,
    },
    AddVoter {
        node_id: u64,
    },
    RemoveVoter {
        node_id: u64,
    },
    /// Whole voter set. A leader logs its first voter change in this form, seeded from all
    /// current members, so no replica ever sees a voter set that lacks them.
    SetVoters {
        voters: BTreeSet<u64>,
    },
}

impl RaftCommand {
    /// Voter set after this command, or `None` if it does not touch membership.
    fn voters_after(&self, current: &BTreeSet<u64>) -> Option<BTreeSet<u64>> {
        if !self.is_voter_change() {
            return None;
        }
        let mut next = current.clone();
        match self {
            RaftCommand::AddVoter { node_id } => {
                next.insert(*node_id);
            }
            RaftCommand::RemoveVoter { node_id } => {
                next.remove(node_id);
            }
            RaftCommand::SetVoters { voters } => next.clone_from(voters),
            _ => {}
        }
        Some(next)
    }

    fn is_voter_change(&self) -> bool {
        matches!(
            self,
            RaftCommand::AddVoter { .. }
                | RaftCommand::RemoveVoter { .. }
                | RaftCommand::SetVoters { .. }
        )
    }
}

/// Single replicated Raft log entry (1-based `index`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEntry {
    pub index: u64,
    pub term: u64,
    pub command: RaftCommand,
}

/// Replicated resource pool quota and scheduling weight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourcePoolConfig {
    pub weight: u32,
    pub max_vram_bytes: u64,
}

/// Deterministic control-plane state machine derived by applying committed log entries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaftClusterState {
    pub nodes: BTreeMap<String, String>,
    pub resource_pools: BTreeMap<String, ResourcePoolConfig>,
    pub catalog_entries: BTreeMap<String, String>,
    pub cache_topology: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub voters: BTreeSet<u64>,
    /// Distinguishes an unconfigured voter set (all nodes vote) from a configured
    /// voter set whose members were all removed via `RemoveVoter`.
    #[serde(default)]
    pub voters_configured: bool,
}

impl RaftClusterState {
    pub fn apply(&mut self, command: &RaftCommand) {
        match command {
            RaftCommand::AddNode { node_id, endpoint } => {
                self.nodes.insert(node_id.clone(), endpoint.clone());
            }
            RaftCommand::RemoveNode { node_id } => {
                self.nodes.remove(node_id);
            }
            RaftCommand::SetResourcePool {
                pool,
                weight,
                max_vram_bytes,
            } => {
                self.resource_pools.insert(
                    pool.clone(),
                    ResourcePoolConfig {
                        weight: *weight,
                        max_vram_bytes: *max_vram_bytes,
                    },
                );
            }
            RaftCommand::UpdateCatalogEntry { key, value } => {
                self.catalog_entries.insert(key.clone(), value.clone());
            }
            RaftCommand::UpdateCacheTopology { key, nodes } => {
                self.cache_topology.insert(key.clone(), nodes.clone());
            }
            RaftCommand::AddVoter { .. }
            | RaftCommand::RemoveVoter { .. }
            | RaftCommand::SetVoters { .. } => {
                if let Some(voters) = command.voters_after(&self.voters) {
                    self.voters = voters;
                    self.voters_configured = true;
                }
            }
        }
    }

    fn configured_voters(&self) -> Option<&BTreeSet<u64>> {
        (self.voters_configured || !self.voters.is_empty()).then_some(&self.voters)
    }
}

#[derive(Debug, Clone, Deserialize)]
enum WalRecord {
    Meta {
        current_term: u64,
        voted_for: Option<u64>,
    },
    Append(LogEntry),
    Truncate {
        up_to_index: u64,
    },
    Snapshot {
        snapshot_index: u64,
        snapshot_term: u64,
        state: RaftClusterState,
    },
}

enum WalRecordRef<'a> {
    Meta {
        current_term: u64,
        voted_for: Option<u64>,
    },
    Append(&'a LogEntry),
    Truncate {
        up_to_index: u64,
    },
    Snapshot {
        snapshot_index: u64,
        snapshot_term: u64,
        state: &'a RaftClusterState,
    },
}

static WAL_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
const MAX_WAL_TMP_ATTEMPTS: usize = 16;
const MAX_WAL_RECORD_BYTES: u64 = 16 * 1024 * 1024;
/// A snapshot holds the whole cluster state in one record.
const MAX_WAL_SNAPSHOT_BYTES: u64 = 1024 * 1024 * 1024;
const WAL_BINARY_VERSION: u8 = 0x01;
const WAL_V2_MAGIC: [u8; 4] = *b"BRW2";

fn is_likely_legacy_text_prefix(buf: &[u8]) -> bool {
    if buf.is_empty() {
        return false;
    }
    let b0 = buf[0];
    if b0 == b'{' || b0 == b' ' || b0 == b'\t' || b0 == b'\r' || b0 == b'\n' {
        return true;
    }
    if buf.starts_with(b"CRC32:") || (buf.len() < 6 && b"CRC32:".starts_with(buf)) {
        return true;
    }
    if buf.len() >= 9 {
        buf[8] == b' ' && buf[..8].iter().all(u8::is_ascii_hexdigit)
    } else {
        buf.iter().all(u8::is_ascii_hexdigit)
    }
}

const WAL_TAG_META: u8 = 0x01;
const WAL_TAG_APPEND: u8 = 0x02;
const WAL_TAG_TRUNCATE: u8 = 0x03;
const WAL_TAG_SNAPSHOT: u8 = 0x04;

const CMD_TAG_ADD_NODE: u8 = 0x01;
const CMD_TAG_REMOVE_NODE: u8 = 0x02;
const CMD_TAG_SET_RESOURCE_POOL: u8 = 0x03;
const CMD_TAG_UPDATE_CATALOG_ENTRY: u8 = 0x04;
const CMD_TAG_UPDATE_CACHE_TOPOLOGY: u8 = 0x05;
const CMD_TAG_ADD_VOTER: u8 = 0x06;
const CMD_TAG_REMOVE_VOTER: u8 = 0x07;
const CMD_TAG_SET_VOTERS: u8 = 0x08;

fn max_wal_record_bytes(tag: Option<u8>) -> u64 {
    if tag == Some(WAL_TAG_SNAPSHOT) {
        MAX_WAL_SNAPSHOT_BYTES
    } else {
        MAX_WAL_RECORD_BYTES
    }
}

fn encode_u32_len(buf: &mut Vec<u8>, len: usize) -> BoltResult<()> {
    let len_u32 = u32::try_from(len)
        .map_err(|_| BoltError::Internal("WAL binary field length exceeds u32::MAX".into()))?;
    buf.extend_from_slice(&len_u32.to_le_bytes());
    Ok(())
}

fn encode_str(buf: &mut Vec<u8>, s: &str) -> BoltResult<()> {
    encode_u32_len(buf, s.len())?;
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

fn encode_str_vec(buf: &mut Vec<u8>, items: &[String]) -> BoltResult<()> {
    encode_u32_len(buf, items.len())?;
    for item in items {
        encode_str(buf, item)?;
    }
    Ok(())
}

fn encode_voters(buf: &mut Vec<u8>, voters: &BTreeSet<u64>) -> BoltResult<()> {
    encode_u32_len(buf, voters.len())?;
    for voter in voters {
        buf.extend_from_slice(&voter.to_le_bytes());
    }
    Ok(())
}

fn encode_raft_command(buf: &mut Vec<u8>, command: &RaftCommand) -> BoltResult<()> {
    match command {
        RaftCommand::AddNode { node_id, endpoint } => {
            buf.push(CMD_TAG_ADD_NODE);
            encode_str(buf, node_id)?;
            encode_str(buf, endpoint)?;
        }
        RaftCommand::RemoveNode { node_id } => {
            buf.push(CMD_TAG_REMOVE_NODE);
            encode_str(buf, node_id)?;
        }
        RaftCommand::SetResourcePool {
            pool,
            weight,
            max_vram_bytes,
        } => {
            buf.push(CMD_TAG_SET_RESOURCE_POOL);
            encode_str(buf, pool)?;
            buf.extend_from_slice(&weight.to_le_bytes());
            buf.extend_from_slice(&max_vram_bytes.to_le_bytes());
        }
        RaftCommand::UpdateCatalogEntry { key, value } => {
            buf.push(CMD_TAG_UPDATE_CATALOG_ENTRY);
            encode_str(buf, key)?;
            encode_str(buf, value)?;
        }
        RaftCommand::UpdateCacheTopology { key, nodes } => {
            buf.push(CMD_TAG_UPDATE_CACHE_TOPOLOGY);
            encode_str(buf, key)?;
            encode_str_vec(buf, nodes)?;
        }
        RaftCommand::AddVoter { node_id } => {
            buf.push(CMD_TAG_ADD_VOTER);
            buf.extend_from_slice(&node_id.to_le_bytes());
        }
        RaftCommand::RemoveVoter { node_id } => {
            buf.push(CMD_TAG_REMOVE_VOTER);
            buf.extend_from_slice(&node_id.to_le_bytes());
        }
        RaftCommand::SetVoters { voters } => {
            buf.push(CMD_TAG_SET_VOTERS);
            encode_voters(buf, voters)?;
        }
    }
    Ok(())
}

fn encode_cluster_state(buf: &mut Vec<u8>, state: &RaftClusterState) -> BoltResult<()> {
    encode_u32_len(buf, state.nodes.len())?;
    for (k, v) in &state.nodes {
        encode_str(buf, k)?;
        encode_str(buf, v)?;
    }

    encode_u32_len(buf, state.resource_pools.len())?;
    for (k, cfg) in &state.resource_pools {
        encode_str(buf, k)?;
        buf.extend_from_slice(&cfg.weight.to_le_bytes());
        buf.extend_from_slice(&cfg.max_vram_bytes.to_le_bytes());
    }

    encode_u32_len(buf, state.catalog_entries.len())?;
    for (k, v) in &state.catalog_entries {
        encode_str(buf, k)?;
        encode_str(buf, v)?;
    }

    encode_u32_len(buf, state.cache_topology.len())?;
    for (k, nodes) in &state.cache_topology {
        encode_str(buf, k)?;
        encode_str_vec(buf, nodes)?;
    }

    encode_voters(buf, &state.voters)?;

    buf.push(u8::from(state.voters_configured));
    Ok(())
}

fn encode_wal_record_payload(buf: &mut Vec<u8>, record: &WalRecordRef<'_>) -> BoltResult<()> {
    match record {
        WalRecordRef::Meta {
            current_term,
            voted_for,
        } => {
            buf.push(WAL_TAG_META);
            buf.extend_from_slice(&current_term.to_le_bytes());
            match voted_for {
                None => buf.push(0),
                Some(v) => {
                    buf.push(1);
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        WalRecordRef::Append(entry) => {
            buf.push(WAL_TAG_APPEND);
            buf.extend_from_slice(&entry.index.to_le_bytes());
            buf.extend_from_slice(&entry.term.to_le_bytes());
            encode_raft_command(buf, &entry.command)?;
        }
        WalRecordRef::Truncate { up_to_index } => {
            buf.push(WAL_TAG_TRUNCATE);
            buf.extend_from_slice(&up_to_index.to_le_bytes());
        }
        WalRecordRef::Snapshot {
            snapshot_index,
            snapshot_term,
            state,
        } => {
            buf.push(WAL_TAG_SNAPSHOT);
            buf.extend_from_slice(&snapshot_index.to_le_bytes());
            buf.extend_from_slice(&snapshot_term.to_le_bytes());
            encode_cluster_state(buf, state)?;
        }
    }
    Ok(())
}

struct BinaryReader<'a> {
    buf: &'a [u8],
}

impl<'a> BinaryReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    fn remaining(&self) -> usize {
        self.buf.len()
    }

    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], &'static str> {
        if self.buf.len() < len {
            return Err("unexpected end of binary WAL record");
        }
        let (head, tail) = self.buf.split_at(len);
        self.buf = tail;
        Ok(head)
    }

    fn read_u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_bool(&mut self) -> Result<bool, &'static str> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid boolean tag in binary WAL record"),
        }
    }

    fn read_u32(&mut self) -> Result<u32, &'static str> {
        let bytes: [u8; 4] = self
            .read_exact(4)?
            .try_into()
            .expect("4-byte slice for u32");
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_u64(&mut self) -> Result<u64, &'static str> {
        let bytes: [u8; 8] = self
            .read_exact(8)?
            .try_into()
            .expect("8-byte slice for u64");
        Ok(u64::from_le_bytes(bytes))
    }

    fn read_string(&mut self) -> Result<String, &'static str> {
        let len = self.read_u32()? as usize;
        let raw = self.read_exact(len)?;
        let s = std::str::from_utf8(raw).map_err(|_| "invalid UTF-8 in binary WAL string")?;
        Ok(s.to_owned())
    }
}

fn decode_voters(r: &mut BinaryReader<'_>) -> Result<BTreeSet<u64>, &'static str> {
    let len = r.read_u32()? as usize;
    if len > r.remaining() / 8 {
        return Err("corrupt voters count");
    }
    (0..len).map(|_| r.read_u64()).collect()
}

fn decode_raft_command(r: &mut BinaryReader<'_>) -> Result<RaftCommand, &'static str> {
    match r.read_u8()? {
        CMD_TAG_ADD_NODE => Ok(RaftCommand::AddNode {
            node_id: r.read_string()?,
            endpoint: r.read_string()?,
        }),
        CMD_TAG_REMOVE_NODE => Ok(RaftCommand::RemoveNode {
            node_id: r.read_string()?,
        }),
        CMD_TAG_SET_RESOURCE_POOL => Ok(RaftCommand::SetResourcePool {
            pool: r.read_string()?,
            weight: r.read_u32()?,
            max_vram_bytes: r.read_u64()?,
        }),
        CMD_TAG_UPDATE_CATALOG_ENTRY => Ok(RaftCommand::UpdateCatalogEntry {
            key: r.read_string()?,
            value: r.read_string()?,
        }),
        CMD_TAG_UPDATE_CACHE_TOPOLOGY => {
            let key = r.read_string()?;
            let count = r.read_u32()? as usize;
            if count > r.remaining() / 4 {
                return Err("corrupt cache topology node count");
            }
            let mut nodes = Vec::with_capacity(count.min(1024));
            for _ in 0..count {
                nodes.push(r.read_string()?);
            }
            Ok(RaftCommand::UpdateCacheTopology { key, nodes })
        }
        CMD_TAG_ADD_VOTER => Ok(RaftCommand::AddVoter {
            node_id: r.read_u64()?,
        }),
        CMD_TAG_REMOVE_VOTER => Ok(RaftCommand::RemoveVoter {
            node_id: r.read_u64()?,
        }),
        CMD_TAG_SET_VOTERS => Ok(RaftCommand::SetVoters {
            voters: decode_voters(r)?,
        }),
        _ => Err("unknown RaftCommand tag in binary WAL record"),
    }
}

fn decode_cluster_state(r: &mut BinaryReader<'_>) -> Result<RaftClusterState, &'static str> {
    let nodes_len = r.read_u32()? as usize;
    if nodes_len > r.remaining() / 8 {
        return Err("corrupt snapshot nodes count");
    }
    let mut nodes = BTreeMap::new();
    for _ in 0..nodes_len {
        let k = r.read_string()?;
        let v = r.read_string()?;
        nodes.insert(k, v);
    }

    let pools_len = r.read_u32()? as usize;
    if pools_len > r.remaining() / 16 {
        return Err("corrupt snapshot resource_pools count");
    }
    let mut resource_pools = BTreeMap::new();
    for _ in 0..pools_len {
        let k = r.read_string()?;
        let weight = r.read_u32()?;
        let max_vram_bytes = r.read_u64()?;
        resource_pools.insert(
            k,
            ResourcePoolConfig {
                weight,
                max_vram_bytes,
            },
        );
    }

    let catalog_len = r.read_u32()? as usize;
    if catalog_len > r.remaining() / 8 {
        return Err("corrupt snapshot catalog_entries count");
    }
    let mut catalog_entries = BTreeMap::new();
    for _ in 0..catalog_len {
        let k = r.read_string()?;
        let v = r.read_string()?;
        catalog_entries.insert(k, v);
    }

    let topo_len = r.read_u32()? as usize;
    if topo_len > r.remaining() / 8 {
        return Err("corrupt snapshot cache_topology count");
    }
    let mut cache_topology = BTreeMap::new();
    for _ in 0..topo_len {
        let k = r.read_string()?;
        let vec_len = r.read_u32()? as usize;
        if vec_len > r.remaining() / 4 {
            return Err("corrupt snapshot cache_topology node count");
        }
        let mut entry_nodes = Vec::with_capacity(vec_len.min(1024));
        for _ in 0..vec_len {
            entry_nodes.push(r.read_string()?);
        }
        cache_topology.insert(k, entry_nodes);
    }

    let voters = decode_voters(r)?;
    let voters_configured = r.read_bool()?;

    Ok(RaftClusterState {
        nodes,
        resource_pools,
        catalog_entries,
        cache_topology,
        voters,
        voters_configured,
    })
}

fn decode_wal_record_payload(bytes: &[u8]) -> Result<WalRecord, &'static str> {
    let mut r = BinaryReader::new(bytes);
    let record = match r.read_u8()? {
        WAL_TAG_META => {
            let current_term = r.read_u64()?;
            let voted_for = match r.read_u8()? {
                0 => None,
                1 => Some(r.read_u64()?),
                _ => return Err("invalid voted_for option tag in binary WAL record"),
            };
            WalRecord::Meta {
                current_term,
                voted_for,
            }
        }
        WAL_TAG_APPEND => {
            let index = r.read_u64()?;
            let term = r.read_u64()?;
            let command = decode_raft_command(&mut r)?;
            WalRecord::Append(LogEntry {
                index,
                term,
                command,
            })
        }
        WAL_TAG_TRUNCATE => WalRecord::Truncate {
            up_to_index: r.read_u64()?,
        },
        WAL_TAG_SNAPSHOT => {
            let snapshot_index = r.read_u64()?;
            let snapshot_term = r.read_u64()?;
            let state = decode_cluster_state(&mut r)?;
            WalRecord::Snapshot {
                snapshot_index,
                snapshot_term,
                state,
            }
        }
        _ => return Err("unknown WalRecord tag in binary WAL record"),
    };
    if !r.is_empty() {
        return Err("trailing bytes in binary WAL record");
    }
    Ok(record)
}

fn read_exact_or_eof<R: Read>(reader: &mut R, mut dst: &mut [u8]) -> std::io::Result<usize> {
    let mut total = 0;
    while !dst.is_empty() {
        match reader.read(dst) {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                dst = &mut dst[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

/// Consume `reader` until its first non-zero byte or its end.
fn rest_is_zero<R: BufRead>(reader: &mut R) -> std::io::Result<bool> {
    loop {
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            return Ok(true);
        }
        if chunk.iter().any(|&b| b != 0) {
            return Ok(false);
        }
        let len = chunk.len();
        reader.consume(len);
    }
}

/// Whether `prefix` is the start of [`WAL_V2_MAGIC`] followed only by zeros (bytes never written).
fn is_torn_v2_magic(prefix: &[u8; 4]) -> bool {
    let written = prefix.iter().position(|&b| b == 0).unwrap_or(4);
    (1..4).contains(&written)
        && WAL_V2_MAGIC.starts_with(&prefix[..written])
        && prefix[written..] == [0u8; 4][written..]
}

fn wal_sibling_path(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

#[cfg(unix)]
fn apply_private_mode(opts: &mut OpenOptions) {
    std::os::unix::fs::OpenOptionsExt::mode(opts, 0o600);
}

/// Take the exclusive lock of the WAL at `path`; the OS releases it when the handle closes.
///
/// It lives in a sidecar file because compaction replaces the WAL file itself. The sidecar is
/// never deleted: a waiter could then lock a file that no longer has a name.
fn lock_wal(path: &Path) -> BoltResult<File> {
    let lock_path = wal_sibling_path(path, ".lock");
    let mut opts = OpenOptions::new();
    opts.create(true).truncate(false).write(true);
    #[cfg(unix)]
    {
        apply_private_mode(&mut opts);
        // shortcut: replace target-gated UAPI constants with `libc::O_NOFOLLOW` if `libc` is added.
        #[cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]
        const O_NOFOLLOW: Option<i32> = Some(0o0400000);
        #[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
        const O_NOFOLLOW: Option<i32> = Some(0o0100000);
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        const O_NOFOLLOW: Option<i32> = Some(0x0100);
        #[cfg(not(any(
            all(
                target_os = "linux",
                any(
                    target_arch = "x86",
                    target_arch = "x86_64",
                    target_arch = "arm",
                    target_arch = "aarch64"
                )
            ),
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd"
        )))]
        const O_NOFOLLOW: Option<i32> = None;
        if let Some(flag) = O_NOFOLLOW {
            std::os::unix::fs::OpenOptionsExt::custom_flags(&mut opts, flag);
        }
    }
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::share_mode(&mut opts, 0);
    let locked = opts.open(&lock_path);
    #[cfg(unix)]
    let locked = locked.and_then(|file| flock_exclusive(&file).map(|()| file));
    locked.map_err(|e| {
        BoltError::Internal(format!(
            "lock WAL {} via {} (is another process using it?): {e}",
            path.display(),
            lock_path.display()
        ))
    })
}

// shortcut: `File::try_lock` needs Rust 1.89; use it once the MSRV (1.85) allows.
#[cfg(unix)]
fn flock_exclusive(file: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;

    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    // SAFETY: `file` keeps the descriptor open for the duration of the call.
    if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Delete `<wal>.tmp.<pid>.<n>` files a crashed compaction left behind (best effort).
///
/// Call only with the WAL lock held: no live compaction can own them then.
fn remove_stale_compact_temps(path: &Path) {
    let dir = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let (Some(wal_name), Ok(entries)) = (path.file_name(), fs::read_dir(dir)) else {
        return;
    };
    let prefix = format!("{}.tmp.", wal_name.to_string_lossy());
    let is_number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    for entry in entries.flatten() {
        let name = entry.file_name();
        let stale = name
            .to_str()
            .and_then(|n| n.strip_prefix(&prefix))
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(pid, seq)| is_number(pid) && is_number(seq));
        if stale {
            if let Err(e) = fs::remove_file(entry.path()) {
                warn!(path = %entry.path().display(), error = %e, "Failed to delete stale WAL temp");
            }
        }
    }
}

fn reopen_wal_file(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    apply_private_mode(&mut opts);
    opts.open(path)
}

fn rename_with_retry(from: &Path, to: &Path) -> std::io::Result<()> {
    let max_attempts = if cfg!(unix) { 1 } else { 4 };
    let mut last_err = None;
    for attempt in 0..max_attempts {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e)
                if !cfg!(unix)
                    // Win32 ERROR_SHARING_VIOLATION (32) maps to Uncategorized in Rust std.
                    && (e.kind() == std::io::ErrorKind::PermissionDenied
                        || e.raw_os_error() == Some(32))
                    && attempt + 1 < max_attempts =>
            {
                last_err = Some(e);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(e) => return Err(e),
        }
    }
    Err(last_err.expect("at least one rename attempt"))
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> std::io::Result<()> {
    let dir_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    File::open(dir_path).and_then(|d| d.sync_all())
}

fn rollback_wal_len(file: &File, path: &Path, prev_len: u64) -> bool {
    rollback_wal_len_with(file, path, prev_len, File::sync_all)
}

fn rollback_wal_len_with(
    file: &File,
    path: &Path,
    prev_len: u64,
    sync_fn: impl FnOnce(&File) -> std::io::Result<()>,
) -> bool {
    let result = if file.set_len(prev_len).is_ok() {
        sync_fn(file)
    } else {
        // On Windows, append-mode handles lack FILE_WRITE_DATA for `set_len`.
        OpenOptions::new().write(true).open(path).and_then(|trunc| {
            trunc.set_len(prev_len)?;
            sync_fn(&trunc)
        })
    };
    match result {
        Ok(()) => true,
        Err(err) => {
            warn!(
                path = %path.display(),
                prev_len,
                error = %err,
                "Failed to roll back WAL length after write/sync error"
            );
            false
        }
    }
}

#[derive(Debug, Default)]
struct WalReplayState {
    seen_meta: bool,
    current_term: u64,
    voted_for: Option<u64>,
    snapshot_index: u64,
    snapshot_term: u64,
    state: RaftClusterState,
    log: Vec<Arc<LogEntry>>,
}

fn replay_wal_record(
    replay: &mut WalReplayState,
    record: WalRecord,
    path: &Path,
    line_no: usize,
) -> BoltResult<()> {
    match record {
        WalRecord::Meta {
            current_term,
            voted_for,
        } => {
            if current_term == 0 && voted_for.is_some() {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: voted_for {:?} with invalid term 0",
                    path.display(),
                    line_no + 1,
                    voted_for
                )));
            }
            let min_term = replay.current_term.max(replay.snapshot_term);
            if current_term < min_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: term regression ({current_term} < {min_term})",
                    path.display(),
                    line_no + 1,
                )));
            }
            if current_term == replay.current_term {
                if let Some(prev_vote) = replay.voted_for {
                    if voted_for != Some(prev_vote) {
                        return Err(BoltError::Internal(format!(
                            "corrupt WAL {} line {}: conflicting voted_for in term {current_term} ({prev_vote} -> {voted_for:?})",
                            path.display(),
                            line_no + 1,
                        )));
                    }
                }
            }
            replay.seen_meta = true;
            replay.current_term = current_term;
            replay.voted_for = voted_for;
        }
        WalRecord::Append(entry) => {
            if entry.index == 0 {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: invalid log index 0",
                    path.display(),
                    line_no + 1,
                )));
            }
            if entry.term == 0 {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: invalid log entry term 0 at index {}",
                    path.display(),
                    line_no + 1,
                    entry.index
                )));
            }
            if replay.seen_meta && entry.term > replay.current_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: entry term {} exceeds current_term {}",
                    path.display(),
                    line_no + 1,
                    entry.term,
                    replay.current_term
                )));
            }
            if entry.index == replay.snapshot_index && entry.term != replay.snapshot_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: entry term {} conflicts with snapshot_term {} at index {}",
                    path.display(),
                    line_no + 1,
                    entry.term,
                    replay.snapshot_term,
                    entry.index
                )));
            }
            if entry.index < replay.snapshot_index && entry.term > replay.snapshot_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: entry term {} at index {} exceeds snapshot_term {} at index {}",
                    path.display(),
                    line_no + 1,
                    entry.term,
                    entry.index,
                    replay.snapshot_term,
                    replay.snapshot_index
                )));
            }
            if entry.index > replay.snapshot_index {
                let pos =
                    usize::try_from(entry.index - replay.snapshot_index - 1).map_err(|_| {
                        BoltError::Internal(format!(
                            "corrupt WAL {} line {}: log index {} exceeds addressable range",
                            path.display(),
                            line_no + 1,
                            entry.index
                        ))
                    })?;
                if pos > replay.log.len() {
                    return Err(BoltError::Internal(format!(
                        "corrupt WAL {} line {}: non-contiguous log entry {} (expected <= {})",
                        path.display(),
                        line_no + 1,
                        entry.index,
                        replay.snapshot_index + replay.log.len() as u64 + 1
                    )));
                }
                if pos < replay.log.len() {
                    return Err(BoltError::Internal(format!(
                        "corrupt WAL {} line {}: out-of-order log entry {} without preceding Truncate (expected {})",
                        path.display(),
                        line_no + 1,
                        entry.index,
                        replay.snapshot_index + replay.log.len() as u64 + 1
                    )));
                }
                let prev_term = replay.log.last().map_or(replay.snapshot_term, |e| e.term);
                if entry.term < prev_term {
                    return Err(BoltError::Internal(format!(
                        "corrupt WAL {} line {}: non-monotonic entry term {} at index {} (previous term {})",
                        path.display(),
                        line_no + 1,
                        entry.term,
                        entry.index,
                        prev_term
                    )));
                }
                replay.log.push(Arc::new(entry));
            }
        }
        WalRecord::Truncate { up_to_index } => {
            if up_to_index < replay.snapshot_index {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: truncate index {up_to_index} below snapshot_index {}",
                    path.display(),
                    line_no + 1,
                    replay.snapshot_index
                )));
            }
            let keep = usize::try_from(up_to_index - replay.snapshot_index).unwrap_or(usize::MAX);
            replay.log.truncate(keep);
        }
        WalRecord::Snapshot {
            snapshot_index,
            snapshot_term,
            state,
        } => {
            if (snapshot_index > 0 && snapshot_term == 0)
                || (snapshot_index == 0 && snapshot_term != 0)
            {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: invalid snapshot_term {snapshot_term} for snapshot_index {snapshot_index}",
                    path.display(),
                    line_no + 1,
                )));
            }
            if replay.seen_meta && snapshot_term > replay.current_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: snapshot_term {snapshot_term} exceeds current_term {}",
                    path.display(),
                    line_no + 1,
                    replay.current_term
                )));
            }
            if snapshot_index == replay.snapshot_index && snapshot_term != replay.snapshot_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: conflicting snapshot_term ({} vs {}) at index {snapshot_index}",
                    path.display(),
                    line_no + 1,
                    replay.snapshot_term,
                    snapshot_term
                )));
            }
            if snapshot_index < replay.snapshot_index && snapshot_term > replay.snapshot_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: stale snapshot_index {snapshot_index} has snapshot_term {snapshot_term} exceeding current snapshot_term {}",
                    path.display(),
                    line_no + 1,
                    replay.snapshot_term
                )));
            }
            if snapshot_index > replay.snapshot_index && snapshot_term < replay.snapshot_term {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: snapshot_term {snapshot_term} at index {snapshot_index} regresses below previous snapshot_term {}",
                    path.display(),
                    line_no + 1,
                    replay.snapshot_term
                )));
            }
            if snapshot_index > replay.snapshot_index {
                let drop_count =
                    usize::try_from(snapshot_index - replay.snapshot_index).unwrap_or(usize::MAX);
                let boundary_matches = replay
                    .log
                    .get(drop_count.saturating_sub(1))
                    .is_some_and(|e| e.index == snapshot_index && e.term == snapshot_term);
                if drop_count < replay.log.len() && boundary_matches {
                    replay.log.drain(..drop_count);
                } else {
                    replay.log.clear();
                }
                replay.snapshot_index = snapshot_index;
                replay.snapshot_term = snapshot_term;
                replay.state = state;
            }
        }
    }
    Ok(())
}

/// File-backed compact binary write-ahead log for persistent Raft consensus state and snapshots.
///
/// New records are written in compact binary v2 framing:
/// `[4-byte magic b"BRW2"][u32 payload_len_le][u8 record_tag][binary payload][u32 crc32_le]`
/// where `crc32_le` covers `[magic][payload_len_le][record_tag][binary payload]`.
/// Legacy v1 (`0x01` version byte) binary frames, `CRC32:<8-hex> <json>\n`,
/// `<8-hex> <json>\n`, and raw JSON-lines records are automatically detected and
/// replayed on open for backward compatibility.
///
/// An open WAL holds an exclusive OS lock on the sidecar file `<path>.lock`, so opening the same
/// path twice, from this or another process, fails.
#[derive(Debug)]
pub struct RaftWal {
    path: PathBuf,
    file: Option<File>,
    _lock: File,
    file_len: u64,
    write_buf: Vec<u8>,
    needs_newline: bool,
    #[cfg(test)]
    fail_next_write: bool,
    #[cfg(test)]
    fail_next_sync: bool,
    #[cfg(test)]
    fail_next_rollback: bool,
    #[cfg(test)]
    fail_next_compact_rename: bool,
    #[cfg(test)]
    fail_next_compact_reopen: bool,
    #[cfg(test)]
    fail_next_compact_post_rename: bool,
}

impl RaftWal {
    /// Open or create a WAL at `path` and replay any previously persisted records.
    fn open(path: impl AsRef<Path>) -> BoltResult<(Self, WalReplayState)> {
        Self::open_with_mode(path, false)
    }

    /// Open a WAL at `path`, safely truncating an incomplete trailing binary frame, legacy
    /// text line or zero-filled tail while still failing loudly on any mid-file corruption, oversized records, or
    /// CRC32 mismatch.
    ///
    /// Note: this method discards the replayed consensus state. Prefer
    /// [`RaftNode::open_wal_recovering_torn_tail`] to recover and construct a replica in a single pass.
    pub fn open_recovering_torn_tail(path: &Path) -> BoltResult<Self> {
        Self::open_with_mode(path, true).map(|(wal, _)| wal)
    }

    fn parse_wal_line(line: &str, path: &Path, line_no: usize) -> BoltResult<WalRecord> {
        fn verify_crc_frame<'a>(rest: &'a str, path: &Path, line_no: usize) -> BoltResult<&'a str> {
            let bytes = rest.as_bytes();
            if bytes.len() < 9 || bytes[8] != b' ' || !bytes[..8].iter().all(u8::is_ascii_hexdigit)
            {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: malformed CRC32 frame header",
                    path.display(),
                    line_no + 1
                )));
            }
            let expected = u32::from_str_radix(&rest[..8], 16).map_err(|e| {
                BoltError::Internal(format!(
                    "corrupt WAL {} line {}: invalid CRC32 checksum: {e}",
                    path.display(),
                    line_no + 1
                ))
            })?;
            let payload = &rest[9..];
            let actual = crc32fast::hash(payload.as_bytes());
            if actual != expected {
                return Err(BoltError::Internal(format!(
                    "corrupt WAL {} line {}: CRC32 mismatch (expected {expected:08x}, got {actual:08x})",
                    path.display(),
                    line_no + 1
                )));
            }
            Ok(payload)
        }

        let json = if let Some(rest) = line.strip_prefix("CRC32:") {
            verify_crc_frame(rest, path, line_no)?
        } else if line.len() >= 9
            && line.as_bytes()[8] == b' '
            && line.as_bytes()[..8].iter().all(u8::is_ascii_hexdigit)
        {
            verify_crc_frame(line, path, line_no)?
        } else {
            // Backward-compatible replay for legacy raw JSON lines.
            line
        };
        serde_json::from_str(json).map_err(|e| {
            BoltError::Internal(format!(
                "corrupt WAL {} line {}: {e}",
                path.display(),
                line_no + 1
            ))
        })
    }

    fn read_binary_frame(
        reader: &mut BufReader<File>,
        hdr: &[u8],
        path: &Path,
        line_no: usize,
        record_start: u64,
        recover_torn_tail: bool,
        buf: &mut Vec<u8>,
    ) -> BoltResult<Option<(WalRecord, u64)>> {
        let len_off = hdr.len() - 4;
        let payload_len = u32::from_le_bytes(
            hdr[len_off..]
                .try_into()
                .expect("4-byte payload length in binary WAL header"),
        );
        if payload_len == 0 {
            return Err(BoltError::Internal(format!(
                "corrupt WAL {} record {}: empty binary frame payload",
                path.display(),
                line_no + 1
            )));
        }
        let read_err = |e: std::io::Error| {
            BoltError::Internal(format!(
                "read WAL {} record {}: {e}",
                path.display(),
                line_no + 1
            ))
        };
        let tag = reader.fill_buf().map_err(read_err)?.first().copied();
        // Without a tag byte (EOF or preallocated zeroed tail) the frame is torn, unless its
        // length fits no record type at all.
        let max_len = max_wal_record_bytes(tag.filter(|&t| t != 0).or(Some(WAL_TAG_SNAPSHOT)));
        if u64::from(payload_len) > max_len {
            return Err(BoltError::Internal(format!(
                "corrupt WAL {} record {}: binary record exceeds max size of {max_len} bytes",
                path.display(),
                line_no + 1
            )));
        }
        buf.clear();
        let expected_tail = payload_len as usize + 4;
        let tail_n = reader
            .by_ref()
            .take(expected_tail as u64)
            .read_to_end(buf)
            .map_err(read_err)?;
        if tail_n < expected_tail {
            if recover_torn_tail {
                warn!(
                    path = %path.display(),
                    record = line_no + 1,
                    truncate_to = record_start,
                    "Truncating incomplete trailing binary WAL frame"
                );
                return Ok(None);
            }
            return Err(BoltError::Internal(format!(
                "corrupt WAL {} record {}: truncated binary frame (expected {expected_tail} bytes, got {tail_n})",
                path.display(),
                line_no + 1
            )));
        }
        let payload = &buf[..payload_len as usize];
        let expected_crc = u32::from_le_bytes(
            buf[payload_len as usize..expected_tail]
                .try_into()
                .expect("4-byte CRC32 trailer"),
        );
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(hdr);
        hasher.update(payload);
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc {
            // The file grew before all of the frame was written: its end, CRC included, is zero.
            if recover_torn_tail && expected_crc == 0 && rest_is_zero(reader).map_err(read_err)? {
                warn!(
                    path = %path.display(),
                    record = line_no + 1,
                    truncate_to = record_start,
                    "Truncating trailing binary WAL frame with a zero-filled end"
                );
                return Ok(None);
            }
            return Err(BoltError::Internal(format!(
                "corrupt WAL {} record {}: CRC32 mismatch (expected {expected_crc:08x}, got {actual_crc:08x})",
                path.display(),
                line_no + 1
            )));
        }
        let record = decode_wal_record_payload(payload).map_err(|msg| {
            BoltError::Internal(format!(
                "corrupt WAL {} record {}: {msg}",
                path.display(),
                line_no + 1
            ))
        })?;
        Ok(Some((record, hdr.len() as u64 + expected_tail as u64)))
    }

    fn open_with_mode(
        path: impl AsRef<Path>,
        recover_torn_tail: bool,
    ) -> BoltResult<(Self, WalReplayState)> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    BoltError::Internal(format!("create WAL dir {}: {e}", parent.display()))
                })?;
            }
        }

        let lock = lock_wal(&path)?;
        remove_stale_compact_temps(&path);

        let mut replay = WalReplayState::default();
        let mut truncate_to: Option<u64> = None;
        let mut needs_newline = false;
        if path.exists() {
            let reader_file = File::open(&path)
                .map_err(|e| BoltError::Internal(format!("open WAL {}: {e}", path.display())))?;
            let mut reader = BufReader::with_capacity(128 * 1024, reader_file);
            let mut buf = Vec::new();
            let mut offset = 0u64;
            let mut line_no = 0usize;
            let mut seen_binary = false;
            loop {
                let mut first = [0u8; 1];
                let first_n = read_exact_or_eof(&mut reader, &mut first).map_err(|e| {
                    BoltError::Internal(format!(
                        "read WAL {} record {}: {e}",
                        path.display(),
                        line_no + 1
                    ))
                })?;
                if first_n == 0 {
                    break;
                }
                let first_byte = first[0];
                let record_start = offset;

                // No record starts with 0x00: a power loss can extend the file before its data
                // is written.
                if first_byte == 0
                    && recover_torn_tail
                    && rest_is_zero(&mut reader).map_err(|e| {
                        BoltError::Internal(format!("read WAL {}: {e}", path.display()))
                    })?
                {
                    warn!(
                        path = %path.display(),
                        record = line_no + 1,
                        truncate_to = record_start,
                        "Truncating zero-filled WAL tail"
                    );
                    truncate_to = Some(record_start);
                    break;
                }

                let record = if first_byte == WAL_BINARY_VERSION {
                    seen_binary = true;
                    let mut hdr = [0u8; 5];
                    hdr[0] = first_byte;
                    let hdr_n = 1 + read_exact_or_eof(&mut reader, &mut hdr[1..]).map_err(|e| {
                        BoltError::Internal(format!(
                            "read WAL {} record {}: {e}",
                            path.display(),
                            line_no + 1
                        ))
                    })?;
                    if hdr_n < 5 {
                        if recover_torn_tail {
                            warn!(
                                path = %path.display(),
                                record = line_no + 1,
                                truncate_to = record_start,
                                "Truncating incomplete trailing binary WAL header"
                            );
                            truncate_to = Some(record_start);
                            break;
                        }
                        return Err(BoltError::Internal(format!(
                            "corrupt WAL {} record {}: truncated binary frame header",
                            path.display(),
                            line_no + 1
                        )));
                    }
                    match Self::read_binary_frame(
                        &mut reader,
                        &hdr,
                        &path,
                        line_no,
                        record_start,
                        recover_torn_tail,
                        &mut buf,
                    )? {
                        Some((rec, frame_len)) => {
                            offset += frame_len;
                            rec
                        }
                        None => {
                            truncate_to = Some(record_start);
                            break;
                        }
                    }
                } else {
                    let mut prefix = [0u8; 4];
                    let mut prefix_len = 1usize;
                    prefix[0] = first_byte;
                    if first_byte == WAL_V2_MAGIC[0] {
                        prefix_len +=
                            read_exact_or_eof(&mut reader, &mut prefix[1..]).map_err(|e| {
                                BoltError::Internal(format!(
                                    "read WAL {} record {}: {e}",
                                    path.display(),
                                    line_no + 1
                                ))
                            })?;
                    }
                    if prefix_len == 4 && prefix == WAL_V2_MAGIC {
                        seen_binary = true;
                        let mut hdr = [0u8; 8];
                        hdr[..4].copy_from_slice(&prefix);
                        let hdr_n =
                            4 + read_exact_or_eof(&mut reader, &mut hdr[4..]).map_err(|e| {
                                BoltError::Internal(format!(
                                    "read WAL {} record {}: {e}",
                                    path.display(),
                                    line_no + 1
                                ))
                            })?;
                        if hdr_n < 8 {
                            if recover_torn_tail {
                                warn!(
                                    path = %path.display(),
                                    record = line_no + 1,
                                    truncate_to = record_start,
                                    "Truncating incomplete trailing binary WAL v2 header"
                                );
                                truncate_to = Some(record_start);
                                break;
                            }
                            return Err(BoltError::Internal(format!(
                                "corrupt WAL {} record {}: truncated binary v2 frame header",
                                path.display(),
                                line_no + 1
                            )));
                        }
                        if recover_torn_tail
                            && hdr[4..] == [0u8; 4]
                            && rest_is_zero(&mut reader).map_err(|e| {
                                BoltError::Internal(format!(
                                    "read WAL {} record {}: {e}",
                                    path.display(),
                                    line_no + 1
                                ))
                            })?
                        {
                            warn!(
                                path = %path.display(),
                                record = line_no + 1,
                                truncate_to = record_start,
                                "Truncating zero-filled trailing binary WAL v2 header"
                            );
                            truncate_to = Some(record_start);
                            break;
                        }
                        match Self::read_binary_frame(
                            &mut reader,
                            &hdr,
                            &path,
                            line_no,
                            record_start,
                            recover_torn_tail,
                            &mut buf,
                        )? {
                            Some((rec, frame_len)) => {
                                offset += frame_len;
                                rec
                            }
                            None => {
                                truncate_to = Some(record_start);
                                break;
                            }
                        }
                    } else if recover_torn_tail
                        && is_torn_v2_magic(&prefix)
                        && rest_is_zero(&mut reader).map_err(|e| {
                            BoltError::Internal(format!("read WAL {}: {e}", path.display()))
                        })?
                    {
                        warn!(
                            path = %path.display(),
                            record = line_no + 1,
                            truncate_to = record_start,
                            "Truncating incomplete trailing binary WAL v2 magic"
                        );
                        truncate_to = Some(record_start);
                        break;
                    } else if seen_binary {
                        return Err(BoltError::Internal(format!(
                            "corrupt WAL {} record {}: invalid binary frame magic/version header",
                            path.display(),
                            line_no + 1
                        )));
                    } else {
                        buf.clear();
                        buf.extend_from_slice(&prefix[..prefix_len]);
                        let remaining_cap =
                            (MAX_WAL_RECORD_BYTES + 1).saturating_sub(prefix_len as u64);
                        let n = reader
                            .by_ref()
                            .take(remaining_cap)
                            .read_until(b'\n', &mut buf)
                            .map_err(|e| {
                                BoltError::Internal(format!(
                                    "read WAL {} line {}: {e}",
                                    path.display(),
                                    line_no + 1
                                ))
                            })?;
                        let line_start = offset;
                        offset += (prefix_len + n) as u64;
                        let has_newline = buf.ends_with(b"\n");
                        if !has_newline && buf.len() as u64 > MAX_WAL_RECORD_BYTES {
                            return Err(BoltError::Internal(format!(
                                "corrupt WAL {} line {}: record exceeds max size of {MAX_WAL_RECORD_BYTES} bytes",
                                path.display(),
                                line_no + 1
                            )));
                        }
                        if !has_newline && recover_torn_tail {
                            if !is_likely_legacy_text_prefix(&buf) {
                                return Err(BoltError::Internal(format!(
                                    "corrupt WAL {} record {}: invalid trailing frame magic/version header",
                                    path.display(),
                                    line_no + 1
                                )));
                            }
                            warn!(
                                path = %path.display(),
                                line = line_no + 1,
                                truncate_to = line_start,
                                "Truncating incomplete trailing WAL record"
                            );
                            truncate_to = Some(line_start);
                            break;
                        }
                        if has_newline {
                            buf.pop();
                        } else {
                            needs_newline = true;
                        }
                        if buf.ends_with(b"\r") {
                            buf.pop();
                        }
                        let line = std::str::from_utf8(&buf).map_err(|e| {
                            BoltError::Internal(format!(
                                "corrupt WAL {} line {}: invalid UTF-8: {e}",
                                path.display(),
                                line_no + 1
                            ))
                        })?;
                        if line.trim().is_empty() {
                            line_no += 1;
                            continue;
                        }
                        Self::parse_wal_line(line, &path, line_no)?
                    }
                };
                replay_wal_record(&mut replay, record, &path, line_no)?;
                line_no += 1;
            }
            drop(reader);
        }

        if let Some(len) = truncate_to {
            let trunc_file = OpenOptions::new().write(true).open(&path).map_err(|e| {
                BoltError::Internal(format!(
                    "open WAL {} for torn-tail truncation: {e}",
                    path.display()
                ))
            })?;
            trunc_file.set_len(len).map_err(|e| {
                BoltError::Internal(format!("truncate WAL {} to {len}: {e}", path.display()))
            })?;
            trunc_file.sync_all().map_err(|e| {
                BoltError::Internal(format!("sync WAL {} after truncation: {e}", path.display()))
            })?;
        }

        let file = reopen_wal_file(&path).map_err(|e| {
            BoltError::Internal(format!("open WAL {} for append: {e}", path.display()))
        })?;
        // Even for an existing file: its creator may have crashed before this sync, and then a
        // power loss drops the WAL along with its fsynced vote.
        #[cfg(unix)]
        sync_parent_dir(&path).map_err(|e| {
            BoltError::Internal(format!("sync WAL parent dir for {}: {e}", path.display()))
        })?;
        let file_len = file
            .metadata()
            .map_err(|e| BoltError::Internal(format!("stat WAL {}: {e}", path.display())))?
            .len();

        Ok((
            Self {
                path,
                file: Some(file),
                _lock: lock,
                file_len,
                write_buf: Vec::new(),
                needs_newline: truncate_to.is_none() && needs_newline,
                #[cfg(test)]
                fail_next_write: false,
                #[cfg(test)]
                fail_next_sync: false,
                #[cfg(test)]
                fail_next_rollback: false,
                #[cfg(test)]
                fail_next_compact_rename: false,
                #[cfg(test)]
                fail_next_compact_reopen: false,
                #[cfg(test)]
                fail_next_compact_post_rename: false,
            },
            replay,
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn serialize_record(buf: &mut Vec<u8>, record: &WalRecordRef<'_>) -> BoltResult<()> {
        let frame_start = buf.len();
        buf.extend_from_slice(&WAL_V2_MAGIC);
        let len_pos = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());
        let payload_start = buf.len();
        if let Err(e) = encode_wal_record_payload(buf, record) {
            buf.truncate(frame_start);
            return Err(e);
        }
        let payload_len = buf.len() - payload_start;
        let max_len = max_wal_record_bytes(buf.get(payload_start).copied());
        if payload_len == 0 || payload_len as u64 > max_len {
            buf.truncate(frame_start);
            return Err(BoltError::Internal(format!(
                "WAL binary record size {payload_len} out of bounds (1..={max_len})"
            )));
        }
        buf[len_pos..len_pos + 4].copy_from_slice(&(payload_len as u32).to_le_bytes());
        let crc = crc32fast::hash(&buf[frame_start..]);
        buf.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    fn write_records<'a>(
        &mut self,
        records: impl IntoIterator<Item = WalRecordRef<'a>>,
    ) -> BoltResult<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| BoltError::Internal("WAL file handle is closed".into()))?;
        self.write_buf.clear();
        if self.needs_newline {
            self.write_buf.push(b'\n');
        }
        for record in records {
            Self::serialize_record(&mut self.write_buf, &record)?;
        }
        let write_res = {
            #[cfg(test)]
            {
                if self.fail_next_write {
                    self.fail_next_write = false;
                    // Write a partial prefix so rollback_wal_len must truncate it back to prev_len.
                    let _ = file.write_all(&self.write_buf[..self.write_buf.len().min(3)]);
                    Err(std::io::Error::other("injected WAL write failure"))
                } else {
                    file.write_all(&self.write_buf)
                }
            }
            #[cfg(not(test))]
            {
                file.write_all(&self.write_buf)
            }
        };
        if let Err(e) = write_res {
            self.roll_back_or_close();
            return Err(BoltError::Internal(format!(
                "write WAL {}: {e}",
                self.path.display()
            )));
        }
        let sync_res = {
            #[cfg(test)]
            {
                if self.fail_next_sync {
                    self.fail_next_sync = false;
                    Err(std::io::Error::other("injected WAL sync failure"))
                } else {
                    file.sync_data()
                }
            }
            #[cfg(not(test))]
            {
                file.sync_data()
            }
        };
        if let Err(e) = sync_res {
            // Roll back unsynced bytes so callers rolling back memory stay consistent with the WAL.
            self.roll_back_or_close();
            return Err(BoltError::Internal(format!(
                "sync WAL {}: {e}",
                self.path.display()
            )));
        }
        self.file_len += self.write_buf.len() as u64;
        self.needs_newline = false;
        Ok(())
    }

    /// Cut the file back to its last good length. If that fails, close the handle: a record
    /// written after leftover bytes would make the whole log unreadable. A later successful
    /// compaction rewrites the file and reopens it.
    fn roll_back_or_close(&mut self) {
        let Some(file) = &self.file else { return };
        #[cfg(test)]
        let rolled_back = !std::mem::take(&mut self.fail_next_rollback)
            && rollback_wal_len(file, &self.path, self.file_len);
        #[cfg(not(test))]
        let rolled_back = rollback_wal_len(file, &self.path, self.file_len);
        if !rolled_back {
            self.file = None;
        }
    }

    fn append_meta(&mut self, current_term: u64, voted_for: Option<u64>) -> BoltResult<()> {
        self.write_records(std::iter::once(WalRecordRef::Meta {
            current_term,
            voted_for,
        }))
    }

    fn append_entries(&mut self, entries: &[Arc<LogEntry>]) -> BoltResult<()> {
        if entries.is_empty() {
            return Ok(());
        }
        self.write_records(entries.iter().map(|e| WalRecordRef::Append(e.as_ref())))
    }

    fn append_truncate_and_entries(
        &mut self,
        up_to_index: u64,
        entries: &[Arc<LogEntry>],
    ) -> BoltResult<()> {
        self.write_records(
            std::iter::once(WalRecordRef::Truncate { up_to_index })
                .chain(entries.iter().map(|e| WalRecordRef::Append(e.as_ref()))),
        )
    }

    fn create_compact_temp(path: &Path, counter: &AtomicU64) -> BoltResult<(File, PathBuf)> {
        let pid = std::process::id();
        let mut last_err: Option<(PathBuf, std::io::Error)> = None;
        for _ in 0..MAX_WAL_TMP_ATTEMPTS {
            let seq = counter.fetch_add(1, Ordering::Relaxed);
            let candidate = wal_sibling_path(path, &format!(".tmp.{pid}.{seq}"));
            let mut opts = OpenOptions::new();
            opts.create_new(true).write(true);
            #[cfg(unix)]
            apply_private_mode(&mut opts);
            match opts.open(&candidate) {
                Ok(file) => return Ok((file, candidate)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some((candidate, e));
                }
                Err(e) => {
                    return Err(BoltError::Internal(format!(
                        "create WAL temp {}: {e}",
                        candidate.display()
                    )));
                }
            }
        }
        let (candidate, err) = last_err.expect("at least one AlreadyExists attempt");
        Err(BoltError::Internal(format!(
            "create WAL temp {} after {MAX_WAL_TMP_ATTEMPTS} attempts: {err}",
            candidate.display()
        )))
    }

    /// Atomically rewrite the WAL with the compacted snapshot and remaining suffix entries.
    ///
    /// Returns `Ok(None)` on full durability, `Err(e)` when the rename did not occur (callers
    /// must keep prior in-memory state), or `Ok(Some(e))` when the rename succeeded on disk
    /// but a post-rename reopen or directory `sync_all` failed (callers must apply in-memory
    /// compaction and then surface `e`).
    fn compact(
        &mut self,
        current_term: u64,
        voted_for: Option<u64>,
        snapshot_index: u64,
        snapshot_term: u64,
        state: &RaftClusterState,
        remaining_log: &[Arc<LogEntry>],
    ) -> BoltResult<Option<BoltError>> {
        let (mut tmp, tmp_path) = Self::create_compact_temp(&self.path, &WAL_TMP_COUNTER)?;
        let mut written_len = 0u64;
        let write_result = {
            let mut writer = BufWriter::with_capacity(64 * 1024, &mut tmp);
            let mut write_one = |record: &WalRecordRef<'_>| -> BoltResult<()> {
                self.write_buf.clear();
                Self::serialize_record(&mut self.write_buf, record)?;
                writer.write_all(&self.write_buf).map_err(|e| {
                    BoltError::Internal(format!("write WAL temp {}: {e}", tmp_path.display()))
                })?;
                written_len += self.write_buf.len() as u64;
                Ok(())
            };
            write_one(&WalRecordRef::Meta {
                current_term,
                voted_for,
            })
            .and_then(|()| {
                write_one(&WalRecordRef::Snapshot {
                    snapshot_index,
                    snapshot_term,
                    state,
                })
            })
            .and_then(|()| {
                for entry in remaining_log {
                    write_one(&WalRecordRef::Append(entry.as_ref()))?;
                }
                Ok(())
            })
            .and_then(|()| {
                writer.flush().map_err(|e| {
                    BoltError::Internal(format!("flush WAL temp {}: {e}", tmp_path.display()))
                })
            })
        }
        .and_then(|()| {
            tmp.sync_all().map_err(|e| {
                BoltError::Internal(format!("sync WAL temp {}: {e}", tmp_path.display()))
            })
        });
        drop(tmp);
        if let Err(e) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        // On Windows, release the open handle before renaming so replacement succeeds.
        // On Unix, rename replaces the directory entry while the old inode stays open.
        #[cfg(not(unix))]
        let was_open = self.file.take().is_some();
        let rename_res = {
            #[cfg(test)]
            {
                if self.fail_next_compact_rename {
                    self.fail_next_compact_rename = false;
                    Err(std::io::Error::other("injected WAL compact rename failure"))
                } else {
                    rename_with_retry(&tmp_path, &self.path)
                }
            }
            #[cfg(not(test))]
            {
                rename_with_retry(&tmp_path, &self.path)
            }
        };
        if let Err(e) = rename_res {
            let _ = fs::remove_file(&tmp_path);
            // A log closed by a failed rollback still ends in broken bytes, so it stays closed.
            #[cfg(not(unix))]
            if was_open {
                match reopen_wal_file(&self.path) {
                    Ok(f) => self.file = Some(f),
                    Err(reopen_err) => {
                        warn!(
                            path = %self.path.display(),
                            error = %reopen_err,
                            "Failed to reopen WAL after rename failure"
                        );
                    }
                }
            }
            return Err(BoltError::Internal(format!(
                "replace WAL {}: {e}",
                self.path.display()
            )));
        }

        self.file_len = written_len;
        self.needs_newline = false;
        let mut post_rename_err: Option<BoltError> = None;

        // Never retain the pre-rename unlinked inode after rename succeeds; clear
        // `self.file` on reopen failure so subsequent writes fail loudly instead of
        // silently vanishing into the deleted file.
        let mut reopen_err = None;
        #[cfg(test)]
        let injected_reopen = {
            let fail = self.fail_next_compact_reopen;
            self.fail_next_compact_reopen = false;
            fail
        };
        let max_attempts = if cfg!(unix) { 1 } else { 4 };
        for attempt in 0..max_attempts {
            #[cfg(test)]
            if injected_reopen {
                reopen_err = Some(std::io::Error::other("injected WAL compact reopen failure"));
                break;
            }
            match reopen_wal_file(&self.path) {
                Ok(new_file) => {
                    self.file = Some(new_file);
                    reopen_err = None;
                    break;
                }
                Err(e) => {
                    reopen_err = Some(e);
                    if !cfg!(unix) && attempt + 1 < max_attempts {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
            }
        }
        if let Some(e) = reopen_err {
            self.file = None;
            warn!(
                path = %self.path.display(),
                error = %e,
                "Failed to reopen WAL after compaction; cleared stale file handle"
            );
            post_rename_err = Some(BoltError::Internal(format!(
                "reopen WAL {} after compaction: {e}",
                self.path.display()
            )));
        }

        #[cfg(unix)]
        if let Err(e) = sync_parent_dir(&self.path) {
            warn!(
                path = %self.path.display(),
                error = %e,
                "Failed to sync WAL parent dir after compaction rename"
            );
            if post_rename_err.is_none() {
                post_rename_err = Some(BoltError::Internal(format!(
                    "sync WAL parent dir for {}: {e}",
                    self.path.display()
                )));
            }
        }

        #[cfg(test)]
        if self.fail_next_compact_post_rename {
            self.fail_next_compact_post_rename = false;
            if post_rename_err.is_none() {
                post_rename_err = Some(BoltError::Internal(
                    "injected WAL compact post-rename durability failure".into(),
                ));
            }
        }

        if self.write_buf.capacity() > 1024 * 1024 {
            self.write_buf.clear();
            self.write_buf.shrink_to(64 * 1024);
        }

        Ok(post_rename_err)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppendResult {
    Accepted,
    LogMismatch,
    Rejected,
}

/// Latest voter set in the log, committed or not, and the index of the entry that set it.
///
/// Raft uses a configuration as soon as it is in the log: after a restart a node does not know
/// which entries are committed, and falling back to an older voter set could elect two leaders
/// in one term.
#[derive(Debug, Default)]
struct VoterConfig {
    voters: Option<BTreeSet<u64>>,
    index: u64,
}

impl VoterConfig {
    fn replay(snapshot_index: u64, snapshot: &RaftClusterState, log: &[Arc<LogEntry>]) -> Self {
        let mut config = Self {
            voters: snapshot.configured_voters().cloned(),
            index: snapshot_index,
        };
        config.observe(log);
        config
    }

    fn observe(&mut self, entries: &[Arc<LogEntry>]) {
        for entry in entries.iter().filter(|e| e.command.is_voter_change()) {
            let current = self.voters.take().unwrap_or_default();
            self.voters = entry.command.voters_after(&current);
            self.index = entry.index;
        }
    }
}

/// Single Raft control-plane replica.
///
/// Voter changes (`AddVoter`, `RemoveVoter`, `SetVoters`) are accepted one at a time: one per
/// batch, none while an earlier one is uncommitted, and none before the leader has committed an
/// entry in its own term. The first change starts from all members known to the owning
/// [`RaftCluster`] or [`RaftDriver`]; a bare `RaftNode` knows none and must start with
/// `SetVoters`.
///
/// # Examples
///
/// ```
/// use bolt_ha::{NodeRole, RaftCommand, RaftNode};
///
/// let mut node = RaftNode::new(1);
/// node.start_election();
/// assert!(node.become_leader());
/// assert_eq!(node.role(), NodeRole::Leader);
/// let entry = node
///     .append_leader_entry(RaftCommand::UpdateCatalogEntry {
///         key: "db.orders".into(),
///         value: "v1".into(),
///     })
///     .unwrap();
/// node.advance_commit(entry.index);
/// assert_eq!(node.state().catalog_entries.get("db.orders").map(String::as_str), Some("v1"));
/// ```
#[derive(Debug)]
pub struct RaftNode {
    id: u64,
    role: NodeRole,
    current_term: u64,
    voted_for: Option<u64>,
    snapshot_index: u64,
    snapshot_term: u64,
    snapshot_state: RaftClusterState,
    log: Vec<Arc<LogEntry>>,
    commit_index: u64,
    last_applied: u64,
    state: RaftClusterState,
    /// Every node of the cluster; all of them vote until the first voter change.
    members: BTreeSet<u64>,
    voter_config: VoterConfig,
    wal: Option<RaftWal>,
}

impl RaftNode {
    pub fn new(id: u64) -> Self {
        Self {
            id,
            role: NodeRole::Follower,
            current_term: 0,
            voted_for: None,
            snapshot_index: 0,
            snapshot_term: 0,
            snapshot_state: RaftClusterState::default(),
            log: Vec::new(),
            commit_index: 0,
            last_applied: 0,
            state: RaftClusterState::default(),
            members: BTreeSet::new(),
            voter_config: VoterConfig::default(),
            wal: None,
        }
    }

    fn from_wal(id: u64, wal: RaftWal, replay: WalReplayState) -> Self {
        Self {
            id,
            role: NodeRole::Follower,
            current_term: replay.current_term,
            voted_for: replay.voted_for,
            snapshot_index: replay.snapshot_index,
            snapshot_term: replay.snapshot_term,
            snapshot_state: replay.state.clone(),
            members: BTreeSet::new(),
            voter_config: VoterConfig::replay(replay.snapshot_index, &replay.state, &replay.log),
            log: replay.log,
            commit_index: replay.snapshot_index,
            last_applied: replay.snapshot_index,
            state: replay.state,
            wal: Some(wal),
        }
    }

    /// Open a persistent Raft replica backed by a WAL file at `path`.
    pub fn open_wal(id: u64, path: impl AsRef<Path>) -> BoltResult<Self> {
        let (wal, replay) = RaftWal::open(path)?;
        Ok(Self::from_wal(id, wal, replay))
    }

    /// Open a persistent Raft replica in a single pass, truncating an incomplete trailing
    /// binary frame, legacy WAL line or zero-filled tail while still rejecting mid-file corruption
    /// or CRC32 mismatches.
    pub fn open_wal_recovering_torn_tail(id: u64, path: impl AsRef<Path>) -> BoltResult<Self> {
        let (wal, replay) = RaftWal::open_with_mode(path, true)?;
        Ok(Self::from_wal(id, wal, replay))
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn role(&self) -> NodeRole {
        self.role
    }

    pub fn current_term(&self) -> u64 {
        self.current_term
    }

    pub fn voted_for(&self) -> Option<u64> {
        self.voted_for
    }

    pub fn snapshot_index(&self) -> u64 {
        self.snapshot_index
    }

    pub fn snapshot_term(&self) -> u64 {
        self.snapshot_term
    }

    pub fn snapshot_state(&self) -> &RaftClusterState {
        &self.snapshot_state
    }

    pub fn log(&self) -> &[Arc<LogEntry>] {
        &self.log
    }

    pub fn commit_index(&self) -> u64 {
        self.commit_index
    }

    pub fn last_applied(&self) -> u64 {
        self.last_applied
    }

    pub fn state(&self) -> &RaftClusterState {
        &self.state
    }

    /// Voters according to the latest configuration in the log, or all members without one.
    fn voters(&self) -> &BTreeSet<u64> {
        self.voter_config.voters.as_ref().unwrap_or(&self.members)
    }

    /// Voters according to the latest committed configuration, or all members without one.
    fn committed_voters(&self) -> &BTreeSet<u64> {
        self.state.configured_voters().unwrap_or(&self.members)
    }

    /// True if `id` votes in the current configuration, or in the committed configuration
    /// while a voter change is still uncommitted.
    fn is_eligible_candidate(&self, id: u64) -> bool {
        self.voters().contains(&id)
            || (self.voter_config.index > self.commit_index
                && self.committed_voters().contains(&id))
    }

    /// A node removed by an entry not known to be committed must still be able to win (without
    /// counting its own vote): it may be the only one holding that entry.
    fn can_campaign(&self) -> bool {
        self.voters().contains(&self.id) || self.voter_config.index > self.commit_index
    }

    /// Validate a leader's voter change; the first one becomes a full `SetVoters`.
    fn prepare_voter_change(&self, change: &mut RaftCommand) -> BoltResult<()> {
        if self.voter_config.index > self.commit_index {
            return Err(BoltError::Conflict(format!(
                "voter change at log index {} is not committed yet",
                self.voter_config.index
            )));
        }
        // An older leader may hold a voter change this node never saw; a commit in the current
        // term makes sure that leader cannot win anymore. Term 1 has no older leader.
        if self.current_term > 1 && self.log_term_at(self.commit_index) != Some(self.current_term) {
            return Err(BoltError::Conflict(format!(
                "voter change refused: commit another entry in term {} first",
                self.current_term
            )));
        }
        let current = self.voters();
        if current.is_empty() && !matches!(change, RaftCommand::SetVoters { .. }) {
            return Err(BoltError::Conflict(
                "cluster members are unknown: start with SetVoters".into(),
            ));
        }
        let Some(next) = change.voters_after(current) else {
            return Ok(());
        };
        if next.is_empty() {
            return Err(BoltError::InvalidArgument(
                "cannot remove the last voter".into(),
            ));
        }
        if !current.is_empty() && current.symmetric_difference(&next).count() > 1 {
            return Err(BoltError::InvalidArgument(
                "only one voter can be added or removed at a time".into(),
            ));
        }
        if self.voter_config.voters.is_none() {
            *change = RaftCommand::SetVoters { voters: next };
        }
        Ok(())
    }

    pub fn last_log_index(&self) -> u64 {
        self.log.last().map_or(self.snapshot_index, |e| e.index)
    }

    pub fn last_log_term(&self) -> u64 {
        self.log.last().map_or(self.snapshot_term, |e| e.term)
    }

    pub fn log_term_at(&self, index: u64) -> Option<u64> {
        if index == 0 {
            return Some(0);
        }
        if index == self.snapshot_index {
            return Some(self.snapshot_term);
        }
        if index < self.snapshot_index {
            return None;
        }
        let pos = usize::try_from(index - self.snapshot_index - 1).ok()?;
        self.log.get(pos).map(|e| e.term)
    }

    fn persist_meta(&mut self) -> BoltResult<()> {
        if let Some(wal) = &mut self.wal {
            wal.append_meta(self.current_term, self.voted_for)?;
        }
        Ok(())
    }

    /// Persist a strictly higher term with `voted_for = None`, rolling back metadata
    /// and stepping down to `Follower` if WAL persistence fails.
    fn advance_term(&mut self, new_term: u64) -> BoltResult<()> {
        let prev_term = self.current_term;
        let prev_voted_for = self.voted_for;
        self.current_term = new_term;
        self.voted_for = None;
        if let Err(e) = self.persist_meta() {
            self.current_term = prev_term;
            self.voted_for = prev_voted_for;
            self.role = NodeRole::Follower;
            return Err(e);
        }
        Ok(())
    }

    /// Increment term, vote for self, and transition to `Candidate`, returning an error on
    /// `u64::MAX` term overflow or WAL persistence failure.
    pub fn try_start_election(&mut self) -> BoltResult<()> {
        let next_term = self
            .current_term
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("Raft term overflow".into()))?;
        let prev_term = self.current_term;
        let prev_voted_for = self.voted_for;
        self.current_term = next_term;
        self.voted_for = Some(self.id);
        if let Err(e) = self.persist_meta() {
            self.current_term = prev_term;
            self.voted_for = prev_voted_for;
            return Err(e);
        }
        self.role = NodeRole::Candidate;
        Ok(())
    }

    /// Increment term, vote for self, and transition to `Candidate`.
    pub fn start_election(&mut self) {
        if let Err(e) = self.try_start_election() {
            warn!(node_id = self.id, error = %e, "Aborting election transition");
        }
    }

    fn is_log_up_to_date(&self, last_log_index: u64, last_log_term: u64) -> bool {
        let my_last_term = self.last_log_term();
        let my_last_index = self.last_log_index();
        last_log_term > my_last_term
            || (last_log_term == my_last_term && last_log_index >= my_last_index)
    }

    fn is_valid_log_ref(rpc_term: u64, log_index: u64, log_term: u64) -> bool {
        log_term <= rpc_term && (log_index == 0) == (log_term == 0)
    }

    /// Handle a Raft §9.6 Pre-Vote RPC without mutating term, `voted_for`, role, or WAL.
    pub fn request_pre_vote(
        &self,
        next_term: u64,
        _candidate_id: u64,
        last_log_index: u64,
        last_log_term: u64,
    ) -> bool {
        next_term > self.current_term
            && Self::is_valid_log_ref(next_term, last_log_index, last_log_term)
            && self.is_log_up_to_date(last_log_index, last_log_term)
    }

    /// Handle a Raft `RequestVote` RPC.
    pub fn request_vote(
        &mut self,
        term: u64,
        candidate_id: u64,
        last_log_index: u64,
        last_log_term: u64,
    ) -> bool {
        if term == 0
            || term < self.current_term
            || !Self::is_valid_log_ref(term, last_log_index, last_log_term)
        {
            return false;
        }
        let up_to_date = self.is_log_up_to_date(last_log_index, last_log_term);
        if term > self.current_term {
            // Coalesce term advance and vote grant into a single WAL meta fsync.
            let prev_term = self.current_term;
            let prev_voted_for = self.voted_for;
            self.current_term = term;
            self.voted_for = up_to_date.then_some(candidate_id);
            if let Err(e) = self.persist_meta() {
                self.current_term = prev_term;
                self.voted_for = prev_voted_for;
                self.role = NodeRole::Follower;
                warn!(node_id = self.id, error = %e, "Failed to persist term update; rejecting RequestVote");
                return false;
            }
            self.role = NodeRole::Follower;
            return up_to_date;
        }

        let can_vote = self.voted_for.is_none() || self.voted_for == Some(candidate_id);
        if can_vote && up_to_date {
            if self.voted_for != Some(candidate_id) {
                let prev_voted_for = self.voted_for;
                self.voted_for = Some(candidate_id);
                if let Err(e) = self.persist_meta() {
                    self.voted_for = prev_voted_for;
                    warn!(node_id = self.id, error = %e, "Failed to persist vote; rejecting RequestVote");
                    return false;
                }
            }
            true
        } else {
            false
        }
    }

    /// Transition a `Candidate` into `Leader`; returns `false` if not currently a `Candidate`.
    pub fn become_leader(&mut self) -> bool {
        if self.role != NodeRole::Candidate {
            return false;
        }
        self.role = NodeRole::Leader;
        true
    }

    pub fn step_down(&mut self, new_term: u64) {
        if new_term > self.current_term {
            if let Err(e) = self.advance_term(new_term) {
                warn!(node_id = self.id, error = %e, "Failed to persist term update; stepped down without advancing term");
                return;
            }
        }
        self.role = NodeRole::Follower;
    }

    /// Append a new command to the leader's uncommitted log.
    pub fn append_leader_entry(&mut self, command: RaftCommand) -> BoltResult<Arc<LogEntry>> {
        let mut entries = self.append_leader_batch(vec![command])?;
        Ok(entries.pop().expect("one command produces one entry"))
    }

    /// Append a batch of commands to the leader's uncommitted log in a single group-commit WAL write.
    pub fn append_leader_batch(
        &mut self,
        mut commands: Vec<RaftCommand>,
    ) -> BoltResult<Vec<Arc<LogEntry>>> {
        if self.role != NodeRole::Leader {
            return Err(BoltError::Conflict(format!(
                "node {} is {:?}, not Leader",
                self.id, self.role
            )));
        }
        if commands.is_empty() {
            return Ok(Vec::new());
        }
        let mut voter_changes = commands.iter_mut().filter(|c| c.is_voter_change());
        if let Some(change) = voter_changes.next() {
            if voter_changes.next().is_some() {
                return Err(BoltError::InvalidArgument(
                    "a batch can hold only one voter change".into(),
                ));
            }
            self.prepare_voter_change(change)?;
        }
        let base_index = self.last_log_index();
        base_index
            .checked_add(commands.len() as u64)
            .ok_or_else(|| BoltError::Internal("Raft log index overflow".into()))?;
        let term = self.current_term;
        let entries: Vec<Arc<LogEntry>> = commands
            .into_iter()
            .enumerate()
            .map(|(offset, command)| {
                Arc::new(LogEntry {
                    index: base_index + offset as u64 + 1,
                    term,
                    command,
                })
            })
            .collect();
        if let Some(wal) = &mut self.wal {
            wal.append_entries(&entries)?;
        }
        self.log.extend(entries.iter().cloned());
        self.voter_config.observe(&entries);
        Ok(entries)
    }

    /// Handle a Raft `AppendEntries` RPC (heartbeat or log replication).
    ///
    /// Pre-validates all incoming entries for contiguity and committed-index safety
    /// before allocating `Arc` wrappers or mutating/truncating `self.log`.
    pub fn append_entries(
        &mut self,
        term: u64,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: &[LogEntry],
        leader_commit: u64,
    ) -> bool {
        let Some(validated) =
            self.validate_append_batch(term, prev_log_index, prev_log_term, entries.iter())
        else {
            return false;
        };
        let shared: Vec<Arc<LogEntry>> = entries.iter().cloned().map(Arc::new).collect();
        matches!(
            self.apply_validated_append(
                term,
                prev_log_index,
                prev_log_term,
                &shared,
                leader_commit,
                validated,
            ),
            AppendResult::Accepted
        )
    }

    /// Handle an [`AppendEntriesRequest`] RPC payload and return an [`AppendEntriesResponse`].
    pub fn handle_append_entries(&mut self, req: AppendEntriesRequest) -> AppendEntriesResponse {
        self.handle_append_entries_with_outcome(req).0
    }

    fn handle_append_entries_with_outcome(
        &mut self,
        req: AppendEntriesRequest,
    ) -> (AppendEntriesResponse, AppendResult) {
        let shared: Vec<Arc<LogEntry>> = req.entries.into_iter().map(Arc::new).collect();
        let outcome = self.append_entries_outcome(
            req.term,
            req.prev_log_index,
            req.prev_log_term,
            &shared,
            req.leader_commit,
        );
        (
            AppendEntriesResponse {
                term: self.current_term,
                success: matches!(outcome, AppendResult::Accepted),
            },
            outcome,
        )
    }

    /// Zero-deep-clone `AppendEntries` path sharing `Arc<LogEntry>` across in-process replicas.
    pub fn append_entries_shared(
        &mut self,
        term: u64,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: &[Arc<LogEntry>],
        leader_commit: u64,
    ) -> bool {
        matches!(
            self.append_entries_outcome(
                term,
                prev_log_index,
                prev_log_term,
                entries,
                leader_commit
            ),
            AppendResult::Accepted
        )
    }

    fn validate_append_batch<'a>(
        &self,
        term: u64,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: impl ExactSizeIterator<Item = &'a LogEntry>,
    ) -> Option<(Option<usize>, Option<usize>)> {
        if term == 0
            || term < self.current_term
            || !Self::is_valid_log_ref(term, prev_log_index, prev_log_term)
        {
            return None;
        }
        if prev_log_index < self.snapshot_index && prev_log_term > self.snapshot_term {
            return None;
        }
        prev_log_index.checked_add(entries.len() as u64)?;
        let prev_log_mismatch = prev_log_index >= self.snapshot_index
            && prev_log_index > 0
            && self.log_term_at(prev_log_index) != Some(prev_log_term);
        let mut first_write_offset: Option<usize> = None;
        let mut truncate_pos: Option<usize> = None;
        let mut prev_term_check = prev_log_term;
        for (offset, entry) in entries.enumerate() {
            if entry.term == 0 || entry.term > term || entry.term < prev_term_check {
                return None;
            }
            prev_term_check = entry.term;
            let expected_index = prev_log_index
                .checked_add(1)
                .and_then(|v| v.checked_add(offset as u64))?;
            if entry.index == 0 || entry.index != expected_index {
                return None;
            }
            if entry.index <= self.snapshot_index {
                if entry.term > self.snapshot_term
                    || (entry.index == self.snapshot_index && entry.term != self.snapshot_term)
                {
                    return None;
                }
                continue;
            }
            if first_write_offset.is_none() {
                let pos = usize::try_from(entry.index - self.snapshot_index - 1).ok()?;
                if pos > self.log.len() {
                    if prev_log_mismatch {
                        continue;
                    }
                    return None;
                }
                if let Some(existing) = self.log.get(pos) {
                    if existing.term != entry.term {
                        // Never truncate committed entries.
                        if entry.index <= self.commit_index {
                            return None;
                        }
                        truncate_pos = Some(pos);
                        first_write_offset = Some(offset);
                    }
                } else {
                    first_write_offset = Some(offset);
                }
            }
        }
        Some((first_write_offset, truncate_pos))
    }

    fn append_entries_outcome(
        &mut self,
        term: u64,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: &[Arc<LogEntry>],
        leader_commit: u64,
    ) -> AppendResult {
        let Some(validated) = self.validate_append_batch(
            term,
            prev_log_index,
            prev_log_term,
            entries.iter().map(Arc::as_ref),
        ) else {
            return AppendResult::Rejected;
        };
        self.apply_validated_append(
            term,
            prev_log_index,
            prev_log_term,
            entries,
            leader_commit,
            validated,
        )
    }

    fn apply_validated_append(
        &mut self,
        term: u64,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: &[Arc<LogEntry>],
        leader_commit: u64,
        (first_write_offset, truncate_pos): (Option<usize>, Option<usize>),
    ) -> AppendResult {
        let last_new_index = prev_log_index + entries.len() as u64;

        if term > self.current_term {
            if let Err(e) = self.advance_term(term) {
                warn!(node_id = self.id, error = %e, "Failed to persist term update; rejecting AppendEntries");
                return AppendResult::Rejected;
            }
        }
        self.role = NodeRole::Follower;

        if prev_log_index >= self.snapshot_index && prev_log_index > 0 {
            match self.log_term_at(prev_log_index) {
                Some(t) if t == prev_log_term => {}
                _ => return AppendResult::LogMismatch,
            }
        }

        // Apply validated mutations atomically.
        if let Some(start) = first_write_offset {
            let to_append = &entries[start..];
            if let Some(pos) = truncate_pos {
                let up_to_index = self.snapshot_index + pos as u64;
                if let Some(wal) = &mut self.wal {
                    if let Err(e) = wal.append_truncate_and_entries(up_to_index, to_append) {
                        warn!(node_id = self.id, error = %e, "Failed to persist truncated Raft log");
                        return AppendResult::Rejected;
                    }
                }
                self.log.truncate(pos);
                if self.voter_config.index > up_to_index {
                    self.voter_config =
                        VoterConfig::replay(self.snapshot_index, &self.snapshot_state, &self.log);
                }
            } else if let Some(wal) = &mut self.wal {
                if let Err(e) = wal.append_entries(to_append) {
                    warn!(node_id = self.id, error = %e, "Failed to persist Raft log entries");
                    return AppendResult::Rejected;
                }
            }
            self.log.extend_from_slice(to_append);
            self.voter_config.observe(to_append);
        }

        // Raft Figure 2 Rule 5: commit only up to the last entry confirmed by this RPC,
        // never blindly up to `self.last_log_index()` (which may contain stale uncommitted entries).
        let new_commit = leader_commit.min(last_new_index);
        if new_commit > self.commit_index {
            self.commit_index = new_commit;
            self.apply_committed();
        }
        AppendResult::Accepted
    }

    /// Advance commit index up to `new_commit_index` and apply newly committed entries.
    ///
    /// Enforces Raft §5.4.2: only a `Leader` may advance `commit_index` directly, and only
    /// when the target entry belongs to `self.current_term`.
    pub fn advance_commit(&mut self, new_commit_index: u64) {
        if self.role != NodeRole::Leader {
            return;
        }
        let bounded = new_commit_index.min(self.last_log_index());
        if bounded > self.commit_index && self.log_term_at(bounded) == Some(self.current_term) {
            self.commit_index = bounded;
            self.apply_committed();
        }
    }

    /// Compact applied log entries up to `up_to_index` into a snapshot (and rewrite the WAL).
    pub fn compact_snapshot(&mut self, up_to_index: u64) -> BoltResult<()> {
        if up_to_index > self.last_applied {
            return Err(BoltError::InvalidArgument(format!(
                "cannot compact up to {up_to_index}: last_applied is {}",
                self.last_applied
            )));
        }
        if up_to_index <= self.snapshot_index {
            return Ok(());
        }
        let snap_term = self.log_term_at(up_to_index).ok_or_else(|| {
            BoltError::InvalidArgument(format!("missing log entry at snapshot index {up_to_index}"))
        })?;
        let drain_count = (up_to_index - self.snapshot_index) as usize;
        let new_snapshot_state = if up_to_index == self.last_applied {
            self.state.clone()
        } else {
            let mut s = self.snapshot_state.clone();
            for entry in &self.log[..drain_count] {
                s.apply(&entry.command);
            }
            s
        };
        let post_rename_err = if let Some(wal) = &mut self.wal {
            wal.compact(
                self.current_term,
                self.voted_for,
                up_to_index,
                snap_term,
                &new_snapshot_state,
                &self.log[drain_count..],
            )?
        } else {
            None
        };
        self.log.drain(..drain_count);
        self.snapshot_index = up_to_index;
        self.snapshot_term = snap_term;
        self.snapshot_state = new_snapshot_state;
        match post_rename_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Install a leader snapshot onto a lagging follower.
    pub fn install_snapshot(
        &mut self,
        term: u64,
        snapshot_index: u64,
        snapshot_term: u64,
        state: RaftClusterState,
    ) -> bool {
        if term == 0
            || term < self.current_term
            || !Self::is_valid_log_ref(term, snapshot_index, snapshot_term)
        {
            return false;
        }
        // Reject snapshots that contradict committed/compacted history or regress term monotonicity
        // before advancing term or stepping down.
        if snapshot_index < self.snapshot_index && snapshot_term > self.snapshot_term {
            return false;
        }
        if snapshot_index <= self.commit_index {
            if let Some(existing_term) = self.log_term_at(snapshot_index) {
                if existing_term != snapshot_term {
                    return false;
                }
            }
        } else {
            let min_term = self
                .log_term_at(self.commit_index)
                .unwrap_or(self.snapshot_term)
                .max(self.snapshot_term);
            if snapshot_term < min_term {
                return false;
            }
        }
        if term > self.current_term {
            if let Err(e) = self.advance_term(term) {
                warn!(node_id = self.id, error = %e, "Failed to persist term update in install_snapshot");
                return false;
            }
        }
        self.role = NodeRole::Follower;

        if snapshot_index <= self.commit_index || snapshot_index <= self.snapshot_index {
            return true;
        }

        let drain_count = if self.log_term_at(snapshot_index) == Some(snapshot_term) {
            Some((snapshot_index - self.snapshot_index) as usize)
        } else {
            None
        };
        let remaining_log: &[Arc<LogEntry>] = match drain_count {
            Some(n) => &self.log[n..],
            None => &[],
        };
        let post_rename_err = if let Some(wal) = &mut self.wal {
            match wal.compact(
                self.current_term,
                self.voted_for,
                snapshot_index,
                snapshot_term,
                &state,
                remaining_log,
            ) {
                Ok(err) => err,
                Err(e) => {
                    warn!(node_id = self.id, error = %e, "Failed to persist installed snapshot");
                    return false;
                }
            }
        } else {
            None
        };
        match drain_count {
            Some(n) => {
                self.log.drain(..n);
            }
            None => self.log.clear(),
        }
        self.snapshot_index = snapshot_index;
        self.snapshot_term = snapshot_term;
        self.voter_config = VoterConfig::replay(snapshot_index, &state, &self.log);
        self.snapshot_state = state.clone();
        self.state = state;
        self.commit_index = self.commit_index.max(snapshot_index);
        self.last_applied = self.last_applied.max(snapshot_index);
        if let Some(e) = post_rename_err {
            warn!(
                node_id = self.id,
                error = %e,
                "Installed snapshot applied after rename, but post-rename WAL step failed"
            );
            return false;
        }
        true
    }

    fn apply_committed(&mut self) {
        while self.last_applied < self.commit_index {
            let next_idx = self.last_applied + 1;
            if next_idx <= self.snapshot_index {
                self.last_applied = self.snapshot_index;
                continue;
            }
            let pos = (next_idx - self.snapshot_index - 1) as usize;
            if let Some(entry) = self.log.get(pos) {
                self.state.apply(&entry.command);
                self.last_applied = next_idx;
            } else {
                break;
            }
        }
    }
}

fn majority(voters: &BTreeSet<u64>) -> usize {
    voters.len() / 2 + 1
}

/// Simulated in-process 3- or 5-node Raft consensus group for control-plane HA.
#[derive(Debug)]
pub struct RaftCluster {
    nodes: BTreeMap<u64, RaftNode>,
    alive: BTreeSet<u64>,
    leader_id: Option<u64>,
    /// Per-follower replication cursor avoiding O(M^2) full-tail log resends.
    next_index: BTreeMap<u64, u64>,
}

impl RaftCluster {
    /// Construct a 3- or 5-node cluster with replica IDs `1..=node_count`.
    pub fn new(node_count: usize) -> BoltResult<Self> {
        if !matches!(node_count, 3 | 5) {
            return Err(BoltError::InvalidArgument(format!(
                "RaftCluster requires 3 or 5 nodes, got {node_count}"
            )));
        }
        let alive: BTreeSet<u64> = (1..=node_count as u64).collect();
        let nodes = alive
            .iter()
            .map(|&id| {
                let mut node = RaftNode::new(id);
                node.members.clone_from(&alive);
                (id, node)
            })
            .collect();
        Ok(Self {
            nodes,
            alive,
            leader_id: None,
            next_index: BTreeMap::new(),
        })
    }

    /// Voters as seen by the leader or, without one, by the most up-to-date live node.
    fn voters(&self) -> &BTreeSet<u64> {
        let live = self.alive.iter().filter_map(|id| self.nodes.get(id));
        self.leader_id
            .and_then(|id| self.nodes.get(&id))
            .or_else(|| live.max_by_key(|n| (n.last_log_term(), n.last_log_index())))
            .or_else(|| self.nodes.values().next())
            .expect("a cluster has at least 3 nodes")
            .voters()
    }

    fn is_voter(&self, id: u64) -> bool {
        self.voters().contains(&id)
    }

    fn alive_voter_count(&self) -> usize {
        self.alive.iter().filter(|&&id| self.is_voter(id)).count()
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn quorum_size(&self) -> usize {
        majority(self.voters())
    }

    pub fn leader_id(&self) -> Option<u64> {
        self.leader_id
    }

    pub fn node(&self, id: u64) -> Option<&RaftNode> {
        self.nodes.get(&id)
    }

    pub fn alive_nodes(&self) -> Vec<u64> {
        self.alive.iter().copied().collect()
    }

    pub fn is_alive(&self, id: u64) -> bool {
        self.alive.contains(&id)
    }

    /// The candidate and the voters whose majority it needs, per its own log.
    fn candidate(&self, candidate_id: u64) -> BoltResult<(&RaftNode, BTreeSet<u64>)> {
        let candidate = self
            .nodes
            .get(&candidate_id)
            .ok_or_else(|| BoltError::NotFound(format!("raft node {candidate_id}")))?;
        if !self.alive.contains(&candidate_id) {
            return Err(BoltError::Conflict(format!(
                "raft node {candidate_id} is unavailable"
            )));
        }
        if !candidate.can_campaign() {
            return Err(BoltError::Conflict(format!(
                "raft node {candidate_id} is not a voting member"
            )));
        }
        Ok((candidate, candidate.voters().clone()))
    }

    /// Run a Raft §9.6 Pre-Vote phase before initiating a real election so
    /// partitioned or lagging nodes never bump cluster terms.
    pub fn elect_leader_with_pre_vote(&mut self, candidate_id: u64) -> BoltResult<u64> {
        let (candidate, voters) = self.candidate(candidate_id)?;
        let next_term = candidate
            .current_term()
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("Raft term overflow".into()))?;
        let last_log_index = candidate.last_log_index();
        let last_log_term = candidate.last_log_term();

        let mut pre_votes = usize::from(voters.contains(&candidate_id));
        for &peer_id in self.alive.intersection(&voters) {
            if peer_id == candidate_id {
                continue;
            }
            if let Some(peer) = self.nodes.get(&peer_id) {
                if peer.request_pre_vote(next_term, candidate_id, last_log_index, last_log_term) {
                    pre_votes += 1;
                }
            }
        }
        let quorum = majority(&voters);
        if pre_votes < quorum {
            return Err(BoltError::Conflict(format!(
                "candidate {candidate_id} failed pre-vote for term {next_term}: {pre_votes}/{quorum} votes"
            )));
        }
        self.elect_leader(candidate_id)
    }

    /// Run a Raft leader election initiated by `candidate_id`, returning the winning term.
    pub fn elect_leader(&mut self, candidate_id: u64) -> BoltResult<u64> {
        let (_, voters) = self.candidate(candidate_id)?;
        let quorum = majority(&voters);

        let (term, last_log_index, last_log_term) = {
            let candidate = self
                .nodes
                .get_mut(&candidate_id)
                .ok_or_else(|| BoltError::NotFound(format!("raft node {candidate_id}")))?;
            candidate.start_election();
            if candidate.role() != NodeRole::Candidate {
                return Err(BoltError::Internal(format!(
                    "raft node {candidate_id} failed to start election"
                )));
            }
            (
                candidate.current_term(),
                candidate.last_log_index(),
                candidate.last_log_term(),
            )
        };

        let peers: Vec<u64> = self
            .alive
            .iter()
            .copied()
            .filter(|id| *id != candidate_id && voters.contains(id))
            .collect();

        let mut votes = usize::from(voters.contains(&candidate_id));
        let mut max_peer_term = term;
        for peer_id in peers {
            if let Some(peer) = self.nodes.get_mut(&peer_id) {
                if peer.request_vote(term, candidate_id, last_log_index, last_log_term) {
                    votes += 1;
                } else {
                    max_peer_term = max_peer_term.max(peer.current_term());
                }
            }
        }

        if max_peer_term <= term && votes >= quorum {
            let next_idx = match self.nodes.get_mut(&candidate_id) {
                Some(candidate) => {
                    if !candidate.become_leader() {
                        return Err(BoltError::Conflict(format!(
                            "candidate {candidate_id} failed to transition to Leader in term {term}"
                        )));
                    }
                    candidate.last_log_index().saturating_add(1)
                }
                None => {
                    return Err(BoltError::Conflict(format!(
                        "candidate {candidate_id} failed to transition to Leader in term {term}"
                    )));
                }
            };
            self.leader_id = Some(candidate_id);
            self.next_index.clear();
            for &id in self.nodes.keys() {
                if id != candidate_id {
                    self.next_index.insert(id, next_idx);
                }
            }

            // Replicate leader heartbeat / missing log entries to all alive followers.
            let followers: Vec<u64> = self
                .alive
                .iter()
                .copied()
                .filter(|&id| id != candidate_id)
                .collect();
            for peer_id in followers {
                if !self.replicate_to_peer(candidate_id, peer_id)
                    && self.leader_id != Some(candidate_id)
                {
                    break;
                }
            }

            if self.leader_id != Some(candidate_id) {
                return Err(BoltError::Conflict(format!(
                    "leader {candidate_id} stepped down during initial replication in term {term}"
                )));
            }

            info!(leader_id = candidate_id, term, votes, "Raft leader elected");
            Ok(term)
        } else {
            // Always step a losing candidate back to Follower so it cannot remain stuck in Candidate.
            if let Some(candidate) = self.nodes.get_mut(&candidate_id) {
                candidate.step_down(max_peer_term);
            }
            // If an existing leader stepped down when observing the higher election term,
            // clear `self.leader_id` so it never points at a Follower.
            if let Some(lid) = self.leader_id {
                if self
                    .nodes
                    .get(&lid)
                    .is_some_and(|n| n.role() != NodeRole::Leader)
                {
                    self.leader_id = None;
                }
            }
            warn!(
                candidate_id,
                term, votes, quorum, "Raft election failed to reach quorum"
            );
            Err(BoltError::Conflict(format!(
                "candidate {candidate_id} failed election in term {term}: {votes}/{quorum} votes"
            )))
        }
    }

    fn active_leader(&mut self) -> BoltResult<u64> {
        let leader_id = self
            .leader_id
            .ok_or_else(|| BoltError::Conflict("no active Raft leader".into()))?;
        if !self.alive.contains(&leader_id) {
            self.leader_id = None;
            return Err(BoltError::Conflict(format!(
                "Raft leader {leader_id} is unavailable"
            )));
        }
        Ok(leader_id)
    }

    fn replicate_and_commit(&mut self, leader_id: u64, target_index: u64) -> BoltResult<()> {
        let peers: Vec<u64> = self
            .alive
            .iter()
            .copied()
            .filter(|&id| id != leader_id)
            .collect();

        let mut acks = usize::from(self.is_voter(leader_id));
        let mut replicated_peers = Vec::new();
        for peer_id in peers {
            if self.replicate_to_peer(leader_id, peer_id) {
                if self.is_voter(peer_id) {
                    acks += 1;
                }
                replicated_peers.push(peer_id);
            } else if self.leader_id != Some(leader_id) {
                // Leader discovered a higher term and stepped down; abort immediately.
                return Err(BoltError::Conflict(format!(
                    "leader {leader_id} stepped down during replication"
                )));
            }
        }

        if acks < self.quorum_size() {
            return Err(BoltError::Conflict(format!(
                "quorum not reached for log index {target_index}: {acks}/{} acks",
                self.quorum_size()
            )));
        }

        // Commit on leader and propagate commit index to followers that accepted.
        if let Some(leader) = self.nodes.get_mut(&leader_id) {
            leader.advance_commit(target_index);
        }
        for peer_id in replicated_peers {
            if !self.replicate_to_peer(leader_id, peer_id) && self.leader_id != Some(leader_id) {
                break;
            }
        }
        // Step down if committing this membership change removed the leader from active voters.
        if self.leader_id == Some(leader_id) && !self.is_voter(leader_id) {
            if let Some(leader) = self.nodes.get_mut(&leader_id) {
                let term = leader.current_term();
                leader.step_down(term);
            }
            self.leader_id = None;
        }
        Ok(())
    }

    /// Propose a command through the current leader, replicating to a quorum before committing.
    pub fn propose(&mut self, command: RaftCommand) -> BoltResult<u64> {
        let leader_id = self.active_leader()?;
        let entry = self
            .nodes
            .get_mut(&leader_id)
            .ok_or_else(|| BoltError::NotFound(format!("raft node {leader_id}")))?
            .append_leader_entry(command)?;
        self.replicate_and_commit(leader_id, entry.index)?;
        Ok(entry.index)
    }

    /// Propose a batch of commands via single-fsync group commit and replicate to a quorum.
    pub fn propose_batch(&mut self, commands: Vec<RaftCommand>) -> BoltResult<Vec<u64>> {
        let leader_id = self.active_leader()?;
        if commands.is_empty() {
            return Ok(Vec::new());
        }
        let entries = self
            .nodes
            .get_mut(&leader_id)
            .ok_or_else(|| BoltError::NotFound(format!("raft node {leader_id}")))?
            .append_leader_batch(commands)?;
        let last_index = entries
            .last()
            .expect("non-empty commands produces non-empty entries")
            .index;
        self.replicate_and_commit(leader_id, last_index)?;
        Ok(entries.into_iter().map(|e| e.index).collect())
    }

    /// Mark a node unreachable/crashed, clearing `leader_id` if the leader failed.
    pub fn fail_node(&mut self, node_id: u64) -> BoltResult<()> {
        if !self.nodes.contains_key(&node_id) {
            return Err(BoltError::NotFound(format!("raft node {node_id}")));
        }
        self.alive.remove(&node_id);
        if self.leader_id == Some(node_id) {
            self.leader_id = None;
            if let Some(node) = self.nodes.get_mut(&node_id) {
                let t = node.current_term();
                node.step_down(t);
            }
            warn!(node_id, "Raft leader failed; failover election required");
        }
        Ok(())
    }

    /// Bring a previously failed node back online and sync it from the active leader.
    pub fn recover_node(&mut self, node_id: u64) -> BoltResult<()> {
        if !self.nodes.contains_key(&node_id) {
            return Err(BoltError::NotFound(format!("raft node {node_id}")));
        }
        self.alive.insert(node_id);
        if let Some(leader_id) = self.leader_id {
            if leader_id != node_id && self.alive.contains(&leader_id) {
                let _ = self.replicate_to_peer(leader_id, node_id);
            }
        }
        Ok(())
    }

    /// Compact a node's applied log entries up to `up_to_index` into a snapshot.
    pub fn compact_node_snapshot(&mut self, node_id: u64, up_to_index: u64) -> BoltResult<()> {
        let node = self
            .nodes
            .get_mut(&node_id)
            .ok_or_else(|| BoltError::NotFound(format!("raft node {node_id}")))?;
        node.compact_snapshot(up_to_index)
    }

    /// Read the active leader's committed control-plane state (requires live leader + quorum).
    pub fn state(&self) -> BoltResult<&RaftClusterState> {
        let leader_id = self
            .leader_id
            .ok_or_else(|| BoltError::Conflict("no active Raft leader".into()))?;
        if !self.alive.contains(&leader_id) {
            return Err(BoltError::Conflict(format!(
                "Raft leader {leader_id} is unavailable"
            )));
        }
        let alive_voters = self.alive_voter_count();
        let quorum = self.quorum_size();
        if alive_voters < quorum {
            return Err(BoltError::Conflict(format!(
                "Raft cluster has no quorum: {alive_voters}/{quorum} voters alive"
            )));
        }
        self.nodes
            .get(&leader_id)
            .map(RaftNode::state)
            .ok_or_else(|| BoltError::NotFound(format!("raft node {leader_id}")))
    }

    fn peer_needs_snapshot(peer: &RaftNode, leader_snap_index: u64, leader_snap_term: u64) -> bool {
        leader_snap_index > 0
            && (peer.last_log_index() < leader_snap_index
                || (peer.snapshot_index() <= leader_snap_index
                    && peer.log_term_at(leader_snap_index) != Some(leader_snap_term)))
    }

    fn replicate_prev_index(leader: &RaftNode, peer: &RaftNode, start_next: u64) -> u64 {
        let leader_snap_index = leader.snapshot_index();
        let peer_snap_index = peer.snapshot_index();
        let floor = if peer.log_term_at(peer_snap_index) == leader.log_term_at(peer_snap_index) {
            peer_snap_index.max(leader_snap_index)
        } else {
            leader_snap_index
        };
        let mut idx = (start_next - 1).min(peer.last_log_index()).max(floor);
        while idx > floor && peer.log_term_at(idx) != leader.log_term_at(idx) {
            idx -= 1;
        }
        idx
    }

    fn replicate_to_peer(&mut self, leader_id: u64, peer_id: u64) -> bool {
        let (leader_term, leader_last_index, leader_commit, leader_snap_index, leader_snap_term) = {
            let Some(leader) = self.nodes.get(&leader_id) else {
                return false;
            };
            (
                leader.current_term(),
                leader.last_log_index(),
                leader.commit_index(),
                leader.snapshot_index(),
                leader.snapshot_term(),
            )
        };

        let peer_term = self.nodes.get(&peer_id).map_or(0, RaftNode::current_term);
        if peer_term > leader_term {
            if let Some(leader) = self.nodes.get_mut(&leader_id) {
                leader.step_down(peer_term);
            }
            if self.leader_id == Some(leader_id) {
                self.leader_id = None;
            }
            return false;
        }

        // If the peer is behind the leader's compacted snapshot or conflicts at snapshot_index, install the snapshot first.
        let needs_snapshot = self
            .nodes
            .get(&peer_id)
            .is_some_and(|p| Self::peer_needs_snapshot(p, leader_snap_index, leader_snap_term));
        if needs_snapshot {
            let snap_state = match self.nodes.get(&leader_id) {
                Some(l) => l.snapshot_state().clone(),
                None => return false,
            };
            let installed = self.nodes.get_mut(&peer_id).is_some_and(|p| {
                p.install_snapshot(leader_term, leader_snap_index, leader_snap_term, snap_state)
            });
            if !installed {
                return false;
            }
        }

        // Find the highest matching prefix index in-memory without O(K^2) suffix cloning.
        let prev_index = {
            let (Some(leader), Some(peer)) = (self.nodes.get(&leader_id), self.nodes.get(&peer_id))
            else {
                return false;
            };
            let start_next = self
                .next_index
                .get(&peer_id)
                .copied()
                .unwrap_or_else(|| leader_last_index.saturating_add(1))
                .clamp(
                    leader_snap_index.saturating_add(1),
                    leader_last_index.saturating_add(1),
                );
            Self::replicate_prev_index(leader, peer, start_next)
        };

        let (prev_term, entries) = {
            let Some(leader) = self.nodes.get(&leader_id) else {
                return false;
            };
            let prev_term = leader.log_term_at(prev_index).unwrap_or(0);
            let slice_start = prev_index.saturating_sub(leader_snap_index) as usize;
            let entries = if slice_start < leader.log().len() {
                leader.log()[slice_start..].to_vec()
            } else {
                Vec::new()
            };
            (prev_term, entries)
        };

        let accepted = self.nodes.get_mut(&peer_id).is_some_and(|peer| {
            peer.append_entries_shared(leader_term, prev_index, prev_term, &entries, leader_commit)
        });

        if accepted {
            self.next_index
                .insert(peer_id, leader_last_index.saturating_add(1));
            true
        } else {
            false
        }
    }
}

/// Default limit for one batch of peer RPCs, see [`RaftDriver::with_rpc_timeout`].
pub const DEFAULT_RPC_TIMEOUT: Duration = Duration::from_millis(100);

/// Bounds the log while a lagging follower delays auto-compaction.
const MAX_COMPACTION_DELAY_FACTOR: usize = 16;

/// Outbound RPC action emitted by [`RaftDriver::tick`] and response handlers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverAction {
    SendPreVote {
        targets: Vec<u64>,
        req: RequestVoteRequest,
    },
    SendRequestVote {
        targets: Vec<u64>,
        req: RequestVoteRequest,
    },
    SendHeartbeat {
        targets: Vec<u64>,
        req: AppendEntriesRequest,
    },
}

/// Runtime-agnostic tick-based Raft consensus driver with election/heartbeat
/// timeout scheduling and Raft §9.6 Pre-Vote over [`RaftTransport`].
///
/// # Leader election and liveness only
///
/// The driver does **not** replicate: its heartbeats carry no log entries and there is no
/// snapshot RPC, so a lagging follower does not catch up by itself. The application has to ship
/// entries (feed [`RaftNode::log`] to the follower's [`Self::on_append_entries`]) or a snapshot
/// ([`RaftNode::snapshot_state`] to [`RaftNode::install_snapshot`]) and call
/// [`RaftNode::advance_commit`]. The driver logs a warning when a follower reports a log
/// mismatch. Only the in-process [`RaftCluster`] replicates.
///
/// # Security boundary
///
/// Deployments must enforce transport-layer peer authentication (e.g., mTLS or an allowlist) on
/// [`RaftTransport`], because [`Self::on_request_vote`] admits unknown candidates carrying a
/// strictly newer valid log to support dynamic membership joins.
#[derive(Debug)]
pub struct RaftDriver {
    node: RaftNode,
    peers: Vec<u64>,
    election_timeout_ticks: u64,
    heartbeat_interval_ticks: u64,
    ticks_since_event: u64,
    leader_id: Option<u64>,
    leader_term: u64,
    min_election_ticks: u64,
    check_quorum: bool,
    leader_election_ticks: u64,
    heartbeat_acks: BTreeSet<u64>,
    /// Followers whose last reply in this leadership reported a log mismatch.
    lagging_followers: BTreeSet<u64>,
    election_jitter_ticks: u64,
    rpc_timeout: Duration,
    auto_compact_threshold: Option<usize>,
}

impl RaftDriver {
    /// Construct a tick-based Raft driver.
    ///
    /// `node` and `peers` are all members of the cluster; every one of them votes until the
    /// first voter change. A `heartbeat_interval_ticks` not below `election_timeout_ticks`
    /// would depose every leader, so it is lowered to fit.
    pub fn new(
        mut node: RaftNode,
        peers: Vec<u64>,
        election_timeout_ticks: u64,
        heartbeat_interval_ticks: u64,
    ) -> Self {
        let id = node.id();
        let mut seen = BTreeSet::from([id]);
        let peers = peers.into_iter().filter(|&p| seen.insert(p)).collect();
        node.members = seen;
        let election_timeout_ticks = election_timeout_ticks.max(1);
        let max_heartbeat_ticks = (election_timeout_ticks - 1).max(1);
        if heartbeat_interval_ticks > max_heartbeat_ticks {
            warn!(
                node_id = id,
                heartbeat_interval_ticks,
                election_timeout_ticks,
                max_heartbeat_ticks,
                "heartbeat_interval_ticks must be below election_timeout_ticks; lowering it"
            );
        }
        let heartbeat_interval_ticks = heartbeat_interval_ticks.clamp(1, max_heartbeat_ticks);
        Self {
            node,
            peers,
            election_timeout_ticks,
            heartbeat_interval_ticks,
            ticks_since_event: 0,
            leader_id: None,
            leader_term: 0,
            min_election_ticks: 0,
            check_quorum: false,
            leader_election_ticks: 0,
            heartbeat_acks: BTreeSet::new(),
            lagging_followers: BTreeSet::new(),
            election_jitter_ticks: 0,
            rpc_timeout: DEFAULT_RPC_TIMEOUT,
            auto_compact_threshold: None,
        }
    }

    /// Ignore `PreVote` / `RequestVote` RPCs received within `ticks` of the last valid
    /// leader contact so partitioned nodes cannot disrupt a healthy leader (Raft §6).
    pub fn with_min_election_ticks(mut self, ticks: u64) -> Self {
        self.min_election_ticks = ticks;
        self
    }

    /// Enable Raft §6.2 CheckQuorum so a leader steps down if it does not receive
    /// heartbeat responses from a quorum within `election_timeout_ticks`.
    pub fn with_check_quorum(mut self, enabled: bool) -> Self {
        self.check_quorum = enabled;
        self
    }

    /// Limit how long [`Self::drive_tick`] waits for the replies to one batch of RPCs (default
    /// [`DEFAULT_RPC_TIMEOUT`]). An election takes up to three batches, so keep it below a third
    /// of the election timeout.
    pub fn with_rpc_timeout(mut self, timeout: Duration) -> Self {
        self.rpc_timeout = timeout;
        self
    }

    /// Automatically compact applied log entries into a snapshot once the number of
    /// uncompacted committed entries reaches `threshold` (`0` disables auto-compaction).
    ///
    /// The driver sends neither entries nor snapshots, so while a follower reports a log
    /// mismatch a leader keeps up to 16 times `threshold` entries for the application to
    /// repair it with, and logs a warning when it then compacts anyway.
    pub fn with_auto_compact_threshold(mut self, threshold: usize) -> Self {
        self.auto_compact_threshold = (threshold > 0).then_some(threshold);
        self
    }

    /// Configure or clear the automatic snapshot compaction threshold (`None` or `Some(0)` disables it).
    pub fn set_auto_compact_threshold(&mut self, threshold: Option<usize>) {
        self.auto_compact_threshold = threshold.filter(|&t| t > 0);
    }

    fn maybe_auto_compact(&mut self) {
        let Some(threshold) = self.auto_compact_threshold else {
            return;
        };
        let applied = self.node.last_applied();
        let pending = usize::try_from(applied.saturating_sub(self.node.snapshot_index()))
            .unwrap_or(usize::MAX);
        if pending < threshold {
            return;
        }
        if self.node.role() == NodeRole::Leader && !self.lagging_followers.is_empty() {
            if pending < threshold.saturating_mul(MAX_COMPACTION_DELAY_FACTOR) {
                return;
            }
            warn!(
                node_id = self.node.id(),
                lagging_followers = ?self.lagging_followers,
                "Compacting entries that lagging followers still miss; they now need a snapshot"
            );
        }
        if let Err(e) = self.node.compact_snapshot(applied) {
            warn!(
                node_id = self.node.id(),
                up_to_index = applied,
                error = %e,
                "Auto-compaction failed"
            );
        }
    }

    pub fn node(&self) -> &RaftNode {
        &self.node
    }

    pub fn node_mut(&mut self) -> &mut RaftNode {
        &mut self.node
    }

    pub fn leader_id(&self) -> Option<u64> {
        self.leader_id.filter(|&id| {
            self.leader_term == self.node.current_term()
                && (id != self.node.id() || self.node.role() == NodeRole::Leader)
                && self.is_voter(id)
        })
    }

    fn reset_election_timer(&mut self) {
        self.ticks_since_event = 0;
        self.election_jitter_ticks = 0;
    }

    fn is_voter(&self, id: u64) -> bool {
        self.node.voters().contains(&id)
    }

    fn is_voting_peer(&self, peer_id: u64) -> bool {
        peer_id != self.node.id() && self.is_voter(peer_id)
    }

    fn is_known_peer(&self, peer_id: u64) -> bool {
        peer_id != self.node.id() && (self.peers.contains(&peer_id) || self.is_voter(peer_id))
    }

    fn voting_targets(&self) -> Vec<u64> {
        let voters = self.node.voters().iter().copied();
        voters.filter(|&id| id != self.node.id()).collect()
    }

    /// Voters that answered, counting this node only if it votes itself.
    fn count_votes(&self, peers: &BTreeSet<u64>) -> usize {
        let peers = peers.iter().filter(|&&id| self.is_voting_peer(id)).count();
        peers + usize::from(self.is_voter(self.node.id()))
    }

    fn step_down_if_removed_leader(&mut self) -> bool {
        if self.node.role() == NodeRole::Leader && !self.node.can_campaign() {
            let term = self.node.current_term();
            self.node.step_down(term);
            self.leader_id = None;
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
            self.lagging_followers.clear();
            return true;
        }
        false
    }

    fn quorum_size(&self) -> usize {
        majority(self.node.voters())
    }

    fn heartbeat_action(&self) -> DriverAction {
        let mut targets: BTreeSet<u64> = self.peers.iter().copied().collect();
        targets.extend(self.voting_targets());
        DriverAction::SendHeartbeat {
            targets: targets.into_iter().collect(),
            req: AppendEntriesRequest {
                term: self.node.current_term(),
                leader_id: self.node.id(),
                prev_log_index: self.node.last_log_index(),
                prev_log_term: self.node.last_log_term(),
                entries: Vec::new(),
                leader_commit: self.node.commit_index(),
            },
        }
    }

    /// Advance the logical tick clock and emit any due Pre-Vote or heartbeat RPC actions.
    pub fn tick(&mut self) -> Vec<DriverAction> {
        self.maybe_auto_compact();
        self.ticks_since_event = self.ticks_since_event.saturating_add(1);
        match self.node.role() {
            NodeRole::Leader => {
                if self.step_down_if_removed_leader() {
                    return Vec::new();
                }
                if self.check_quorum {
                    self.leader_election_ticks = self.leader_election_ticks.saturating_add(1);
                    if self.leader_election_ticks >= self.election_timeout_ticks {
                        let active = self.count_votes(&self.heartbeat_acks);
                        self.heartbeat_acks.clear();
                        self.leader_election_ticks = 0;
                        if active < self.quorum_size() {
                            let term = self.node.current_term();
                            self.node.step_down(term);
                            self.leader_id = None;
                            self.lagging_followers.clear();
                            return Vec::new();
                        }
                    }
                }
                if self.ticks_since_event >= self.heartbeat_interval_ticks {
                    self.ticks_since_event = 0;
                    vec![self.heartbeat_action()]
                } else {
                    Vec::new()
                }
            }
            NodeRole::Follower | NodeRole::Candidate => {
                let timeout = self
                    .election_timeout_ticks
                    .saturating_add(self.election_jitter_ticks);
                if self.ticks_since_event >= timeout {
                    self.ticks_since_event = 0;
                    // Retries are randomized, or nodes that tick in step split votes forever.
                    self.election_jitter_ticks = random_up_to(self.election_timeout_ticks);
                    self.leader_id = None;
                    if !self.node.can_campaign() {
                        return Vec::new();
                    }
                    let Some(next_term) = self.node.current_term().checked_add(1) else {
                        return Vec::new();
                    };
                    vec![DriverAction::SendPreVote {
                        targets: self.voting_targets(),
                        req: RequestVoteRequest {
                            term: next_term,
                            candidate_id: self.node.id(),
                            last_log_index: self.node.last_log_index(),
                            last_log_term: self.node.last_log_term(),
                        },
                    }]
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Process Pre-Vote replies; transitions to `Candidate` and emits `SendRequestVote` on quorum.
    pub fn step_pre_vote_responses(
        &mut self,
        responses: &[(u64, RequestVoteResponse)],
    ) -> Option<DriverAction> {
        if self.node.role() == NodeRole::Leader {
            self.step_down_if_removed_leader();
            return None;
        }
        let max_term = responses
            .iter()
            .filter(|(peer_id, _)| self.is_known_peer(*peer_id))
            .map(|(_, r)| r.term)
            .max()
            .unwrap_or(self.node.current_term());
        let rejected_higher_term = responses
            .iter()
            .filter(|(peer_id, _)| self.is_known_peer(*peer_id))
            .filter(|(_, r)| !r.vote_granted && r.term > self.node.current_term())
            .map(|(_, r)| r.term)
            .max();
        if max_term > self.node.current_term().saturating_add(1) {
            self.node.step_down(max_term);
            self.leader_id = None;
            return None;
        }
        if let Some(higher_term) = rejected_higher_term {
            self.node.step_down(higher_term);
            self.leader_id = None;
            return None;
        }
        if !self.node.can_campaign() {
            return None;
        }
        let granted: BTreeSet<u64> = responses
            .iter()
            .filter(|(_, resp)| resp.vote_granted)
            .map(|(peer_id, _)| *peer_id)
            .collect();
        if self.count_votes(&granted) < self.quorum_size() {
            return None;
        }
        if let Err(e) = self.node.try_start_election() {
            warn!(
                node_id = self.node.id(),
                error = %e,
                "Failed to start election after pre-vote quorum"
            );
            return None;
        }
        self.leader_id = None;
        self.ticks_since_event = 0;
        Some(DriverAction::SendRequestVote {
            targets: self.voting_targets(),
            req: RequestVoteRequest {
                term: self.node.current_term(),
                candidate_id: self.node.id(),
                last_log_index: self.node.last_log_index(),
                last_log_term: self.node.last_log_term(),
            },
        })
    }

    /// Process `RequestVote` replies; becomes `Leader` and emits initial heartbeats on quorum.
    pub fn step_vote_responses(
        &mut self,
        responses: &[(u64, RequestVoteResponse)],
    ) -> Option<Vec<DriverAction>> {
        if self.node.role() != NodeRole::Candidate {
            return None;
        }
        let max_term = responses
            .iter()
            .filter(|(peer_id, _)| self.is_known_peer(*peer_id))
            .map(|(_, r)| r.term)
            .max()
            .unwrap_or(self.node.current_term());
        if max_term > self.node.current_term() {
            self.node.step_down(max_term);
            self.leader_id = None;
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
            return None;
        }
        if !self.node.can_campaign() {
            self.node.step_down(max_term);
            self.leader_id = None;
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
            return None;
        }
        let current_term = self.node.current_term();
        let granted: BTreeSet<u64> = responses
            .iter()
            .filter(|(_, resp)| resp.vote_granted && resp.term == current_term)
            .map(|(peer_id, _)| *peer_id)
            .collect();
        if self.count_votes(&granted) >= self.quorum_size() && self.node.become_leader() {
            self.leader_id = Some(self.node.id());
            self.leader_term = self.node.current_term();
            self.reset_election_timer();
            self.lagging_followers.clear();
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
            Some(vec![self.heartbeat_action()])
        } else {
            self.node.step_down(max_term);
            self.leader_id = None;
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
            None
        }
    }

    fn is_healthy_leader(&self) -> bool {
        self.node.role() == NodeRole::Leader && self.check_quorum && self.min_election_ticks > 0
    }

    fn within_leader_lease(&self) -> bool {
        self.node.role() == NodeRole::Follower
            && self.min_election_ticks > 0
            && self.leader_id().is_some()
            && self.ticks_since_event < self.min_election_ticks
    }

    /// An unknown candidate with a newer log may hold the entry that made it a voter.
    fn may_be_voter(&self, req: &RequestVoteRequest) -> bool {
        if !RaftNode::is_valid_log_ref(req.term, req.last_log_index, req.last_log_term) {
            return false;
        }
        let newer_log = (req.last_log_term, req.last_log_index)
            > (self.node.last_log_term(), self.node.last_log_index());
        req.candidate_id != self.node.id()
            && (newer_log || self.node.is_eligible_candidate(req.candidate_id))
    }

    /// Handle an inbound Raft §9.6 `PreVote` RPC, honoring `min_election_ticks`.
    ///
    /// A leader with both `min_election_ticks` and CheckQuorum enabled refuses pre-votes: it
    /// steps down by itself once it loses its quorum.
    pub fn on_pre_vote(&self, req: RequestVoteRequest) -> RequestVoteResponse {
        if !self.may_be_voter(&req) || self.is_healthy_leader() || self.within_leader_lease() {
            return RequestVoteResponse {
                term: self.node.current_term(),
                vote_granted: false,
            };
        }
        let vote_granted = self.node.request_pre_vote(
            req.term,
            req.candidate_id,
            req.last_log_index,
            req.last_log_term,
        );
        RequestVoteResponse {
            term: self.node.current_term(),
            vote_granted,
        }
    }

    /// Handle an inbound `RequestVote` RPC, rejecting unknown candidates (unless their log is
    /// newer, so it may hold the entry that made them a voter) and honoring
    /// `check_quorum` + `min_election_ticks` so partitioned or rogue nodes cannot disrupt
    /// a healthy leader or poison term state.
    pub fn on_request_vote(&mut self, req: RequestVoteRequest) -> RequestVoteResponse {
        if !self.may_be_voter(&req) || self.is_healthy_leader() || self.within_leader_lease() {
            return RequestVoteResponse {
                term: self.node.current_term(),
                vote_granted: false,
            };
        }
        let prev_term = self.node.current_term();
        let vote_granted = self.node.request_vote(
            req.term,
            req.candidate_id,
            req.last_log_index,
            req.last_log_term,
        );
        if vote_granted {
            self.ticks_since_event = 0;
        }
        if vote_granted || self.node.current_term() > prev_term {
            self.leader_id = None;
        }
        if self.node.role() != NodeRole::Leader {
            if self.leader_id == Some(self.node.id()) {
                self.leader_id = None;
            }
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
        }
        RequestVoteResponse {
            term: self.node.current_term(),
            vote_granted,
        }
    }

    /// Record a follower's heartbeat reply for term checks and Raft §6.2 CheckQuorum.
    pub fn on_heartbeat_response(&mut self, peer_id: u64, resp: &AppendEntriesResponse) {
        if self.node.role() != NodeRole::Leader || !self.is_known_peer(peer_id) {
            return;
        }
        if resp.term > self.node.current_term() {
            self.node.step_down(resp.term);
            self.leader_id = None;
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
            self.lagging_followers.clear();
        } else if !self.step_down_if_removed_leader() && resp.term == self.node.current_term() {
            self.heartbeat_acks.insert(peer_id);
            if resp.success {
                self.lagging_followers.remove(&peer_id);
            } else if self.lagging_followers.insert(peer_id) {
                warn!(
                    node_id = self.node.id(),
                    peer_id,
                    "Follower log does not match; RaftDriver does not replicate, so the application must send it entries or a snapshot"
                );
            }
        }
    }

    /// Handle an inbound `AppendEntries` RPC, resetting the election timer on valid
    /// current-term leader contact (including `prev_log_index` mismatches, but not stale
    /// terms or WAL errors). Self-echoed RPCs (`req.leader_id == self.node.id()`) are rejected.
    pub fn on_append_entries(&mut self, req: AppendEntriesRequest) -> AppendEntriesResponse {
        let leader = req.leader_id;
        if leader == self.node.id() {
            return AppendEntriesResponse {
                term: self.node.current_term(),
                success: false,
            };
        }
        let (rpc_last_term, rpc_last_index) = req
            .entries
            .last()
            .map_or((req.prev_log_term, req.prev_log_index), |e| {
                (e.term, e.index)
            });
        let newer_log = (rpc_last_term, rpc_last_index)
            > (self.node.last_log_term(), self.node.last_log_index());
        let prev_term = self.node.current_term();
        let (resp, outcome) = self.node.handle_append_entries_with_outcome(req);
        if matches!(outcome, AppendResult::Accepted | AppendResult::LogMismatch) {
            // Reset only for eligible candidates or a strictly newer log that may carry a
            // voter change adding this leader. Only the lease (`leader_id`) requires a voter.
            if self.node.is_eligible_candidate(leader) || newer_log {
                self.reset_election_timer();
            }
            if self.is_voter(leader) {
                self.leader_id = Some(leader);
                self.leader_term = self.node.current_term();
            } else if self.leader_id == Some(leader) || self.node.current_term() > prev_term {
                self.leader_id = None;
            }
        } else if self.node.current_term() > prev_term {
            // Clear any prior term's leader lease if advance_term succeeded before a WAL failure.
            self.leader_id = None;
        }
        if self.node.role() != NodeRole::Leader {
            if self.leader_id == Some(self.node.id()) {
                self.leader_id = None;
            }
            self.leader_election_ticks = 0;
            self.heartbeat_acks.clear();
        }
        if matches!(outcome, AppendResult::Accepted) {
            self.maybe_auto_compact();
        }
        resp
    }

    async fn send_heartbeats(
        &mut self,
        transport: &dyn RaftTransport,
        targets: Vec<u64>,
        req: AppendEntriesRequest,
    ) {
        let futs = targets
            .into_iter()
            .map(|target| {
                let req = req.clone();
                Box::pin(async move {
                    transport
                        .send_append_entries(target, req)
                        .await
                        .ok()
                        .map(|resp| (target, resp))
                }) as BoxFuture<'_, _>
            })
            .collect();
        let replies = join_all_until(futs, self.rpc_timeout).await;
        for (target, resp) in replies.into_iter().flatten() {
            self.on_heartbeat_response(target, &resp);
            if self.node.role() != NodeRole::Leader {
                break;
            }
        }
    }

    async fn run_election(
        &mut self,
        transport: &dyn RaftTransport,
        targets: Vec<u64>,
        req: RequestVoteRequest,
    ) {
        let futs = targets
            .into_iter()
            .map(|target| {
                let req = req.clone();
                Box::pin(async move {
                    transport
                        .send_request_vote(target, req)
                        .await
                        .ok()
                        .map(|resp| (target, resp))
                }) as BoxFuture<'_, _>
            })
            .collect();
        let vote_replies: Vec<_> = join_all_until(futs, self.rpc_timeout)
            .await
            .into_iter()
            .flatten()
            .collect();
        if let Some(hbs) = self.step_vote_responses(&vote_replies) {
            for hb in hbs {
                if let DriverAction::SendHeartbeat { targets, req } = hb {
                    self.send_heartbeats(transport, targets, req).await;
                    if self.node.role() != NodeRole::Leader {
                        return;
                    }
                }
            }
        }
    }

    /// Advance one tick and dispatch any resulting RPC actions via `transport`.
    ///
    /// Peers are contacted concurrently. A batch ends when all of them answered or after the
    /// RPC timeout (see [`Self::with_rpc_timeout`]); late RPCs are then dropped, as if they had
    /// failed.
    pub async fn drive_tick(&mut self, transport: &dyn RaftTransport) -> BoltResult<()> {
        for action in self.tick() {
            match action {
                DriverAction::SendPreVote { targets, req } => {
                    let futs = targets
                        .into_iter()
                        .map(|target| {
                            let req = req.clone();
                            Box::pin(async move {
                                transport
                                    .send_pre_vote(target, req)
                                    .await
                                    .ok()
                                    .map(|resp| (target, resp))
                            }) as BoxFuture<'_, _>
                        })
                        .collect();
                    let replies: Vec<_> = join_all_until(futs, self.rpc_timeout)
                        .await
                        .into_iter()
                        .flatten()
                        .collect();
                    if let Some(DriverAction::SendRequestVote { targets, req }) =
                        self.step_pre_vote_responses(&replies)
                    {
                        self.run_election(transport, targets, req).await;
                    }
                }
                DriverAction::SendRequestVote { targets, req } => {
                    self.run_election(transport, targets, req).await;
                }
                DriverAction::SendHeartbeat { targets, req } => {
                    self.send_heartbeats(transport, targets, req).await;
                }
            }
        }
        Ok(())
    }
}

type BoxFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;

/// Uniform enough random number in `0..=max`, seeded by the OS through the std hasher.
fn random_up_to(max: u64) -> u64 {
    let random = RandomState::new().build_hasher().finish();
    random % max.saturating_add(1)
}

struct TimerEntry {
    deadline: Instant,
    id: u64,
    waker: Weak<Mutex<Waker>>,
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline && self.id == other.id
    }
}

impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.deadline
            .cmp(&other.deadline)
            .then_with(|| self.id.cmp(&other.id))
    }
}

struct SharedTimer {
    queue: StdMutex<BinaryHeap<Reverse<TimerEntry>>>,
    cvar: Condvar,
}

fn timer_loop(timer: &'static SharedTimer) {
    let mut queue = timer.queue.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let Some(Reverse(next)) = queue.peek() else {
            queue = timer.cvar.wait(queue).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        let deadline = next.deadline;
        let now = Instant::now();
        if deadline > now {
            let (q, _) = timer
                .cvar
                .wait_timeout(queue, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            queue = q;
            continue;
        }
        let Reverse(entry) = queue.pop().expect("peeked entry");
        if let Some(waker) = entry.waker.upgrade() {
            drop(queue);
            let waker = waker.lock().clone();
            waker.wake();
            queue = timer.queue.lock().unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn shared_timer() -> std::io::Result<&'static SharedTimer> {
    static TIMER: OnceLock<SharedTimer> = OnceLock::new();
    static SPAWNED: OnceLock<()> = OnceLock::new();
    let timer = TIMER.get_or_init(|| SharedTimer {
        queue: StdMutex::new(BinaryHeap::new()),
        cvar: Condvar::new(),
    });
    if SPAWNED.get().is_none() {
        static SPAWN_LOCK: Mutex<()> = Mutex::new(());
        let _guard = SPAWN_LOCK.lock();
        if SPAWNED.get().is_none() {
            std::thread::Builder::new()
                .name("raft-rpc-timeout".into())
                .spawn(move || timer_loop(timer))?;
            let _ = SPAWNED.set(());
        }
    }
    Ok(timer)
}

/// Schedule a one-shot wakeup on the shared lazily-started timer thread.
///
/// The wakeup cancels automatically when the caller drops its `Arc<Mutex<Waker>>`.
fn schedule_wakeup(deadline: Instant, waker: &Arc<Mutex<Waker>>) -> std::io::Result<()> {
    static NEXT_TIMER_ID: AtomicU64 = AtomicU64::new(0);
    let timer = shared_timer()?;
    let id = NEXT_TIMER_ID.fetch_add(1, Ordering::Relaxed);
    let mut queue = timer.queue.lock().unwrap_or_else(|e| e.into_inner());
    if queue.len() >= 1024 {
        queue.retain(|Reverse(entry)| entry.waker.strong_count() > 0);
    }
    let wake_thread = queue
        .peek()
        .is_none_or(|Reverse(top)| deadline < top.deadline);
    queue.push(Reverse(TimerEntry {
        deadline,
        id,
        waker: Arc::downgrade(waker),
    }));
    if wake_thread {
        timer.cvar.notify_one();
    }
    Ok(())
}

/// Poll all futures concurrently until every one is done or `timeout` has passed, and return
/// the results that made it.
async fn join_all_until<T>(futs: Vec<BoxFuture<'_, T>>, timeout: Duration) -> Vec<T> {
    let deadline = Instant::now().checked_add(timeout);
    let mut results = Vec::with_capacity(futs.len());
    let mut pending = futs;
    let mut timer: Option<Arc<Mutex<Waker>>> = None;
    std::future::poll_fn(|cx| {
        pending.retain_mut(|fut| match fut.as_mut().poll(cx) {
            Poll::Ready(value) => {
                results.push(value);
                false
            }
            Poll::Pending => true,
        });
        if pending.is_empty() || deadline.is_some_and(|dl| Instant::now() >= dl) {
            return Poll::Ready(());
        }
        if let Some(dl) = deadline {
            if let Some(waker) = &timer {
                waker.lock().clone_from(cx.waker());
            } else {
                let waker = Arc::new(Mutex::new(cx.waker().clone()));
                if let Err(e) = schedule_wakeup(dl, &waker) {
                    warn!(error = %e, "Cannot start the Raft RPC timer; dropping unanswered RPCs");
                    return Poll::Ready(());
                }
                timer = Some(waker);
            }
            // Re-check after registering the new waker so a timer firing with the old one cannot lose wakeup.
            if Instant::now() >= dl {
                return Poll::Ready(());
            }
        }
        Poll::Pending
    })
    .await;
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wal_rollback_len_truncates_partial_bytes_from_append_handle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("rollback.wal");
        std::fs::write(&path, b"good\n").expect("seed file");
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .expect("open append");
        file.write_all(b"torn").expect("append torn bytes");
        assert!(rollback_wal_len(&file, &path, 5));
        drop(file);
        assert_eq!(std::fs::read(&path).expect("read back"), b"good\n");
    }

    #[test]
    fn wal_rollback_len_returns_false_when_sync_all_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("rollback-sync-fail.wal");
        std::fs::write(&path, b"good\n").expect("seed file");
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .expect("open append");
        file.write_all(b"torn").expect("append torn bytes");
        let ok = rollback_wal_len_with(&file, &path, 5, |_| {
            Err(std::io::Error::other("injected sync_all failure"))
        });
        assert!(!ok, "rollback must fail closed when sync_all fails");
        drop(file);
        assert_eq!(std::fs::read(&path).expect("read back"), b"good\n");
    }

    #[test]
    fn wal_record_of_exactly_the_maximum_size_can_be_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("max.wal");
        let entry = |value_len| LogEntry {
            index: 1,
            term: 1,
            command: RaftCommand::UpdateCatalogEntry {
                key: "k".into(),
                value: "x".repeat(value_len),
            },
        };
        let mut buf = Vec::new();
        encode_wal_record_payload(&mut buf, &WalRecordRef::Append(&entry(0))).unwrap();
        let largest = entry(MAX_WAL_RECORD_BYTES as usize - buf.len());

        let mut node = RaftNode::open_wal(1, &path).unwrap();
        assert!(node.append_entries(1, 0, 0, std::slice::from_ref(&largest), 0));
        drop(node);
        let reopened = RaftNode::open_wal(1, &path).unwrap();
        assert_eq!(*reopened.log()[0], largest);
    }

    #[test]
    fn wal_binary_frame_roundtrip_all_variants_and_crc32() {
        let mut state = RaftClusterState::default();
        state.nodes.insert("w1".into(), "10.0.0.1:50051".into());
        state.resource_pools.insert(
            "analytics".into(),
            ResourcePoolConfig {
                weight: 4,
                max_vram_bytes: 80 * 1024 * 1024 * 1024,
            },
        );
        state
            .catalog_entries
            .insert("db.orders".into(), "v1".into());
        state
            .cache_topology
            .insert("part-0".into(), vec!["w1".into(), "w2".into()]);
        state.voters.insert(1);
        state.voters.insert(2);
        state.voters_configured = true;

        let commands = [
            RaftCommand::AddNode {
                node_id: "w1".into(),
                endpoint: "10.0.0.1:50051".into(),
            },
            RaftCommand::RemoveNode {
                node_id: "w2".into(),
            },
            RaftCommand::SetResourcePool {
                pool: "ml".into(),
                weight: 8,
                max_vram_bytes: 128 * 1024 * 1024 * 1024,
            },
            RaftCommand::UpdateCatalogEntry {
                key: "k".into(),
                value: "v".into(),
            },
            RaftCommand::UpdateCacheTopology {
                key: "p0".into(),
                nodes: vec!["n1".into(), "n2".into()],
            },
            RaftCommand::AddVoter { node_id: 7 },
            RaftCommand::RemoveVoter { node_id: 9 },
            RaftCommand::SetVoters {
                voters: [1, 7].into(),
            },
        ];

        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 42,
                voted_for: Some(7),
            },
        )
        .expect("serialize meta");
        assert_eq!(&buf[..4], &WAL_V2_MAGIC);
        let payload_len = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        assert_eq!(buf.len(), 8 + payload_len + 4);
        let expected_crc = crc32fast::hash(&buf[..8 + payload_len]);
        let actual_crc = u32::from_le_bytes(buf[8 + payload_len..].try_into().unwrap());
        assert_eq!(actual_crc, expected_crc);

        let decoded_meta =
            decode_wal_record_payload(&buf[8..8 + payload_len]).expect("decode meta");
        assert!(matches!(
            decoded_meta,
            WalRecord::Meta {
                current_term: 42,
                voted_for: Some(7)
            }
        ));

        for (i, cmd) in commands.iter().enumerate() {
            buf.clear();
            let entry = LogEntry {
                index: (i + 1) as u64,
                term: 3,
                command: cmd.clone(),
            };
            RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&entry))
                .expect("serialize append");
            let plen = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
            let decoded = decode_wal_record_payload(&buf[8..8 + plen]).expect("decode append");
            match decoded {
                WalRecord::Append(got) => assert_eq!(got, entry),
                other => panic!("expected Append, got {other:?}"),
            }
        }

        buf.clear();
        RaftWal::serialize_record(&mut buf, &WalRecordRef::Truncate { up_to_index: 12 })
            .expect("serialize truncate");
        let plen = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        assert!(matches!(
            decode_wal_record_payload(&buf[8..8 + plen]).expect("decode truncate"),
            WalRecord::Truncate { up_to_index: 12 }
        ));

        buf.clear();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 10,
                snapshot_term: 4,
                state: &state,
            },
        )
        .expect("serialize snapshot");
        let plen = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        match decode_wal_record_payload(&buf[8..8 + plen]).expect("decode snapshot") {
            WalRecord::Snapshot {
                snapshot_index,
                snapshot_term,
                state: got_state,
            } => {
                assert_eq!(snapshot_index, 10);
                assert_eq!(snapshot_term, 4);
                assert_eq!(got_state, state);
                assert!(got_state.voters_configured);
            }
            other => panic!("expected Snapshot, got {other:?}"),
        }
    }

    #[test]
    fn wal_fault_injection_write_sync_and_compact_rename_roll_back_atomically() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fault.wal");
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
        node.start_election();
        assert!(node.become_leader());
        let e1 = node
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "w1".into(),
                endpoint: "ep1".into(),
            })
            .expect("append e1");
        node.advance_commit(e1.index);

        let baseline_bytes = std::fs::read(&path).expect("read baseline WAL");
        let baseline_len = node.wal.as_ref().unwrap().file_len;
        assert_eq!(baseline_bytes.len() as u64, baseline_len);

        // 1. Injected write_all failure (after partial bytes written) rolls back disk & memory.
        node.wal.as_mut().unwrap().fail_next_write = true;
        assert!(node
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "bad-write".into(),
                endpoint: "ep".into(),
            })
            .is_err());
        assert_eq!(node.log().len(), 1);
        assert_eq!(node.wal.as_ref().unwrap().file_len, baseline_len);
        assert_eq!(
            std::fs::read(&path).expect("read after write fault"),
            baseline_bytes
        );

        // 2. Injected sync_data failure rolls back unsynced tail on disk & memory.
        node.wal.as_mut().unwrap().fail_next_sync = true;
        assert!(node
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "bad-sync".into(),
                endpoint: "ep".into(),
            })
            .is_err());
        assert_eq!(node.log().len(), 1);
        assert_eq!(node.wal.as_ref().unwrap().file_len, baseline_len);
        assert_eq!(
            std::fs::read(&path).expect("read after sync fault"),
            baseline_bytes
        );

        // 3. Injected compact rename failure keeps WAL handle open, cleans temp file, and preserves state.
        node.wal.as_mut().unwrap().fail_next_compact_rename = true;
        assert!(node.compact_snapshot(e1.index).is_err());
        assert!(node.wal.as_ref().unwrap().file.is_some());
        assert_eq!(node.snapshot_index(), 0);
        assert_eq!(node.log().len(), 1);
        assert_eq!(
            std::fs::read(&path).expect("read after compact fault"),
            baseline_bytes
        );
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp file must be removed on rename failure"
        );

        // Subsequent append and reopen still succeed cleanly.
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: "w2".into(),
            endpoint: "ep2".into(),
        })
        .expect("append after faults");
        drop(node);

        let reopened = RaftNode::open_wal(1, &path).expect("reopen after faults");
        assert_eq!(reopened.log().len(), 2);
        assert_eq!(reopened.snapshot_index(), 0);
    }

    #[test]
    fn wal_compact_shrinks_oversized_write_buf_capacity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("shrink.wal");
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
        node.start_election();
        assert!(node.become_leader());
        let e1 = node
            .append_leader_entry(RaftCommand::UpdateCatalogEntry {
                key: "k".into(),
                value: "v".into(),
            })
            .expect("append e1");
        node.advance_commit(e1.index);

        node.wal
            .as_mut()
            .unwrap()
            .write_buf
            .reserve(2 * 1024 * 1024);
        assert!(node.wal.as_ref().unwrap().write_buf.capacity() > 1024 * 1024);
        node.compact_snapshot(e1.index).expect("compact");
        assert!(
            node.wal.as_ref().unwrap().write_buf.capacity() <= 64 * 1024,
            "write_buf should shrink after compaction"
        );
    }

    #[test]
    fn wal_compact_temp_retries_on_already_exists_and_fails_after_max_attempts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("retry.wal");
        let pid = std::process::id();
        let counter = AtomicU64::new(0);

        // Pre-create colliding temp files for sequences 0..3; helper must skip them and succeed at 3.
        for seq in 0..3u64 {
            let mut colliding = path.as_os_str().to_os_string();
            colliding.push(format!(".tmp.{pid}.{seq}"));
            std::fs::write(&colliding, b"occupied").expect("seed colliding temp");
        }
        let (file, chosen_path) =
            RaftWal::create_compact_temp(&path, &counter).expect("retry should succeed at seq 3");
        drop(file);
        assert!(chosen_path
            .to_string_lossy()
            .ends_with(&format!(".tmp.{pid}.3")));
        let _ = std::fs::remove_file(&chosen_path);

        // Pre-create 16 consecutive colliding temp files; helper must fail after MAX_WAL_TMP_ATTEMPTS.
        let exhausted_counter = AtomicU64::new(100);
        for seq in 100..(100 + MAX_WAL_TMP_ATTEMPTS as u64) {
            let mut colliding = path.as_os_str().to_os_string();
            colliding.push(format!(".tmp.{pid}.{seq}"));
            std::fs::write(&colliding, b"occupied").expect("seed colliding temp");
        }
        let err = RaftWal::create_compact_temp(&path, &exhausted_counter)
            .expect_err("16 consecutive collisions must return an error");
        assert!(
            err.to_string().contains("after 16 attempts"),
            "unexpected error: {err}"
        );
        assert_eq!(
            exhausted_counter.load(Ordering::Relaxed),
            100 + MAX_WAL_TMP_ATTEMPTS as u64
        );
    }

    #[test]
    fn wal_compact_post_rename_error_applies_in_memory_and_surfaces_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("post_rename.wal");
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
        node.start_election(); // term 1
        assert!(node.become_leader());
        let e1 = node
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "w1".into(),
                endpoint: "ep1".into(),
            })
            .expect("append e1");
        node.advance_commit(e1.index);

        // Post-rename failure in compact_snapshot must still update memory to match disk AND return Err.
        node.wal.as_mut().unwrap().fail_next_compact_post_rename = true;
        let err = node
            .compact_snapshot(e1.index)
            .expect_err("post-rename durability error must be surfaced");
        assert!(err.to_string().contains("post-rename"), "unexpected: {err}");
        assert_eq!(node.snapshot_index(), e1.index);
        assert_eq!(node.snapshot_term(), 1);
        assert!(node.log().is_empty());

        // Post-rename failure in install_snapshot must update memory to match disk AND return false.
        let mut snap_state = node.state().clone();
        snap_state.nodes.insert("w2".into(), "ep2".into());
        node.wal.as_mut().unwrap().fail_next_compact_post_rename = true;
        assert!(!node.install_snapshot(2, 5, 2, snap_state.clone()));
        assert_eq!(node.snapshot_index(), 5);
        assert_eq!(node.snapshot_term(), 2);
        assert_eq!(node.state(), &snap_state);
        drop(node);

        // Reopening from disk matches in-memory state.
        let reopened = RaftNode::open_wal(1, &path).expect("reopen WAL");
        assert_eq!(reopened.snapshot_index(), 5);
        assert_eq!(reopened.snapshot_term(), 2);
        assert_eq!(reopened.state(), &snap_state);
    }

    #[test]
    fn wal_open_rejects_term_zero_vote_and_term_zero_append() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Legacy JSON Meta with current_term == 0 and voted_for == Some(_).
        let bad_meta_json = dir.path().join("bad_meta.wal");
        std::fs::write(
            &bad_meta_json,
            "{\"Meta\":{\"current_term\":0,\"voted_for\":1}}\n",
        )
        .expect("write bad meta json");
        let err = RaftNode::open_wal(1, &bad_meta_json).expect_err("term-0 vote must fail");
        assert!(
            err.to_string().contains("invalid term 0"),
            "unexpected error: {err}"
        );

        // 2. Binary v2 Meta with current_term == 0 and voted_for == Some(_).
        let bad_meta_bin = dir.path().join("bad_meta_bin.wal");
        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 0,
                voted_for: Some(7),
            },
        )
        .expect("serialize bad meta");
        std::fs::write(&bad_meta_bin, &buf).expect("write bad meta bin");
        let err = RaftNode::open_wal(1, &bad_meta_bin).expect_err("binary term-0 vote must fail");
        assert!(
            err.to_string().contains("invalid term 0"),
            "unexpected error: {err}"
        );

        // 3. Legacy JSON Append with entry.term == 0.
        let bad_append_json = dir.path().join("bad_append.wal");
        std::fs::write(
            &bad_append_json,
            "{\"Append\":{\"index\":1,\"term\":0,\"command\":{\"RemoveNode\":{\"node_id\":\"w1\"}}}}\n",
        )
        .expect("write bad append json");
        let err = RaftNode::open_wal(1, &bad_append_json).expect_err("term-0 append must fail");
        assert!(
            err.to_string().contains("invalid log entry term 0"),
            "unexpected error: {err}"
        );

        // 4. Binary v2 Append with entry.term == 0.
        let bad_append_bin = dir.path().join("bad_append_bin.wal");
        buf.clear();
        let bad_entry = LogEntry {
            index: 1,
            term: 0,
            command: RaftCommand::RemoveNode {
                node_id: "w1".into(),
            },
        };
        RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&bad_entry))
            .expect("serialize bad append");
        std::fs::write(&bad_append_bin, &buf).expect("write bad append bin");
        let err =
            RaftNode::open_wal(1, &bad_append_bin).expect_err("binary term-0 append must fail");
        assert!(
            err.to_string().contains("invalid log entry term 0"),
            "unexpected error: {err}"
        );

        // 5. Term 0 with voted_for == None remains valid.
        let valid_meta = dir.path().join("valid_meta_t0.wal");
        buf.clear();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 0,
                voted_for: None,
            },
        )
        .expect("serialize valid meta");
        std::fs::write(&valid_meta, &buf).expect("write valid meta");
        let node = RaftNode::open_wal(1, &valid_meta).expect("term-0 unvoted meta is valid");
        assert_eq!(node.current_term(), 0);
        assert_eq!(node.voted_for(), None);
    }

    #[test]
    fn wal_compact_reopen_failure_clears_handle_and_blocks_silent_loss() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("reopen_fail.wal");
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
        node.start_election();
        assert!(node.become_leader());
        let e1 = node
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "w1".into(),
                endpoint: "ep1".into(),
            })
            .expect("append e1");
        node.advance_commit(e1.index);

        node.wal.as_mut().unwrap().fail_next_compact_reopen = true;
        let err = node
            .compact_snapshot(e1.index)
            .expect_err("reopen failure after rename must return Err");
        assert!(err.to_string().contains("reopen WAL"), "unexpected: {err}");
        assert!(
            node.wal.as_ref().unwrap().file.is_none(),
            "stale WAL handle must be cleared after post-rename reopen failure"
        );
        let write_err = node
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "w2".into(),
                endpoint: "ep2".into(),
            })
            .expect_err("writes after reopen failure must fail loudly");
        assert!(
            write_err.to_string().contains("closed"),
            "unexpected write error: {write_err}"
        );
        assert_eq!(node.log().len(), 0);
    }

    #[test]
    fn append_entries_rejects_term_zero_and_non_monotonic_entry_terms() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("term_check.wal");
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");

        // Entry with term == 0 must be rejected so it can never brick WAL replay.
        let term_zero = [LogEntry {
            index: 1,
            term: 0,
            command: RaftCommand::RemoveNode {
                node_id: "bad".into(),
            },
        }];
        assert!(!node.append_entries(1, 0, 0, &term_zero, 0));
        assert!(node.log().is_empty());
        assert_eq!(node.current_term(), 0);

        // prev_log_index > 0 with prev_log_term == 0 must be rejected.
        assert!(!node.append_entries(2, 1, 0, &[], 0));
        assert_eq!(node.current_term(), 0);

        // Non-monotonic terms within a batch (term 2 -> term 1) must be rejected.
        let non_mono = [
            LogEntry {
                index: 1,
                term: 2,
                command: RaftCommand::RemoveNode {
                    node_id: "a".into(),
                },
            },
            LogEntry {
                index: 2,
                term: 1,
                command: RaftCommand::RemoveNode {
                    node_id: "b".into(),
                },
            },
        ];
        assert!(!node.append_entries(2, 0, 0, &non_mono, 0));
        assert!(node.log().is_empty());
        assert_eq!(node.current_term(), 0);

        // Entry term strictly below prev_log_term must be rejected.
        let below_prev = [LogEntry {
            index: 2,
            term: 1,
            command: RaftCommand::RemoveNode {
                node_id: "c".into(),
            },
        }];
        assert!(!node.append_entries(2, 1, 2, &below_prev, 0));
        assert_eq!(node.current_term(), 0);

        drop(node);
        let reopened = RaftNode::open_wal(1, &path).expect("WAL must still reopen cleanly");
        assert!(reopened.log().is_empty());
    }

    #[test]
    fn install_snapshot_and_wal_reject_term_zero_and_index_zero_nonzero_term() {
        let mut node = RaftNode::new(1);
        assert!(!node.install_snapshot(0, 0, 0, RaftClusterState::default()));

        node.start_election(); // term 1
        assert!(node.become_leader());
        assert!(!node.install_snapshot(2, 0, 1, RaftClusterState::default()));
        assert_eq!(node.current_term(), 1);
        assert_eq!(node.role(), NodeRole::Leader);

        let dir = tempfile::tempdir().expect("tempdir");
        let wal_path = dir.path().join("bad_zero_snap.wal");
        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 2,
                state: &RaftClusterState::default(),
            },
        )
        .expect("serialize valid snapshot");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 0,
                snapshot_term: 3,
                state: &RaftClusterState::default(),
            },
        )
        .expect("serialize invalid index-0 snapshot");
        std::fs::write(&wal_path, &buf).expect("write WAL");
        let err = RaftNode::open_wal(1, &wal_path)
            .expect_err("snapshot_index 0 with non-zero term must fail WAL replay");
        assert!(
            err.to_string().contains("invalid snapshot_term"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn driver_clears_stale_lease_on_higher_term_append_wal_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("lease_wal_fail.wal");
        let node = RaftNode::open_wal(2, &path).expect("open WAL");
        let mut drv = RaftDriver::new(node, vec![1, 3], 5, 1).with_min_election_ticks(3);

        // Establish term-1 leader lease for leader 1.
        let ok = drv.on_append_entries(AppendEntriesRequest {
            term: 1,
            leader_id: 1,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        });
        assert!(ok.success);
        assert_eq!(drv.leader_id(), Some(1));

        // Oversized entry (> MAX_WAL_RECORD_BYTES) fails serialize_record AFTER advance_term(2).
        let huge_value = "x".repeat(MAX_WAL_RECORD_BYTES as usize);
        let rejected = drv.on_append_entries(AppendEntriesRequest {
            term: 2,
            leader_id: 3,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: vec![LogEntry {
                index: 1,
                term: 2,
                command: RaftCommand::UpdateCatalogEntry {
                    key: "k".into(),
                    value: huge_value,
                },
            }],
            leader_commit: 0,
        });
        assert!(!rejected.success);
        assert_eq!(drv.node().current_term(), 2);
        assert_eq!(
            drv.leader_id(),
            None,
            "term advance before WAL entry failure must clear prior term leader lease"
        );
        // Subsequent RequestVote must not be blocked by the dead term-1 leader lease.
        let rv = drv.on_request_vote(RequestVoteRequest {
            term: 3,
            candidate_id: 3,
            last_log_index: 0,
            last_log_term: 0,
        });
        assert!(rv.vote_granted);
    }

    #[test]
    fn driver_ignores_unknown_peer_heartbeat_response_and_heartbeats_added_voter() {
        // 1. Unknown peer cannot step down leader or poison term to u64::MAX.
        let mut leader = RaftNode::new(1);
        leader.start_election(); // term 1
        assert!(leader.become_leader());
        let mut drv = RaftDriver::new(leader, vec![2, 3], 3, 1).with_check_quorum(true);
        drv.on_heartbeat_response(
            999,
            &AppendEntriesResponse {
                term: u64::MAX,
                success: false,
            },
        );
        assert_eq!(drv.node().role(), NodeRole::Leader);
        assert_eq!(drv.node().current_term(), 1);

        // 2. Dynamically added voter 4 (outside initial peers [2, 3]) receives heartbeats
        //    and sustains CheckQuorum when peer 3 is down.
        let mut node = RaftNode::new(1);
        node.start_election(); // term 1
        assert!(node.become_leader());
        let entry = node
            .append_leader_entry(RaftCommand::SetVoters {
                voters: [1, 3, 4].into(),
            })
            .expect("append voter config");
        node.advance_commit(entry.index);
        let mut drv2 = RaftDriver::new(node, vec![2, 3], 2, 1).with_check_quorum(true);
        let actions = drv2.tick();
        assert!(matches!(
            actions.as_slice(),
            [DriverAction::SendHeartbeat { targets, .. }] if targets == &vec![2, 3, 4]
        ));
        drv2.on_heartbeat_response(
            4,
            &AppendEntriesResponse {
                term: 1,
                success: true,
            },
        );
        let _ = drv2.tick(); // window tick 2: self + voter 4 = 2/3 quorum
        assert_eq!(drv2.node().role(), NodeRole::Leader);
    }

    #[test]
    fn wal_open_rejects_overlapping_append_without_preceding_truncate() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("overlapping_append.wal");
        let mut buf = Vec::new();
        for entry in [
            LogEntry {
                index: 1,
                term: 1,
                command: RaftCommand::RemoveNode {
                    node_id: "a".into(),
                },
            },
            LogEntry {
                index: 2,
                term: 1,
                command: RaftCommand::RemoveNode {
                    node_id: "b".into(),
                },
            },
            // Out-of-order / overlapping index 1 without a preceding Truncate.
            LogEntry {
                index: 1,
                term: 2,
                command: RaftCommand::RemoveNode {
                    node_id: "c".into(),
                },
            },
        ] {
            RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&entry))
                .expect("serialize append");
        }
        std::fs::write(&path, &buf).expect("write WAL");
        let err = RaftNode::open_wal(1, &path)
            .expect_err("overlapping Append without Truncate must fail replay");
        assert!(
            err.to_string().contains("without preceding Truncate"),
            "unexpected error: {err}"
        );

        // Valid Truncate followed by Append at the truncated position still succeeds.
        let valid_path = dir.path().join("truncated_append.wal");
        let mut valid_buf = Vec::new();
        RaftWal::serialize_record(
            &mut valid_buf,
            &WalRecordRef::Append(&LogEntry {
                index: 1,
                term: 1,
                command: RaftCommand::RemoveNode {
                    node_id: "a".into(),
                },
            }),
        )
        .expect("serialize e1");
        RaftWal::serialize_record(&mut valid_buf, &WalRecordRef::Truncate { up_to_index: 0 })
            .expect("serialize truncate");
        RaftWal::serialize_record(
            &mut valid_buf,
            &WalRecordRef::Append(&LogEntry {
                index: 1,
                term: 2,
                command: RaftCommand::RemoveNode {
                    node_id: "c".into(),
                },
            }),
        )
        .expect("serialize replacement e1");
        std::fs::write(&valid_path, &valid_buf).expect("write valid WAL");
        let node = RaftNode::open_wal(1, &valid_path)
            .expect("Truncate followed by Append at truncated index must succeed");
        assert_eq!(node.log().len(), 1);
        assert_eq!(node.log()[0].term, 2);
    }

    #[test]
    fn driver_dispatches_rpcs_concurrently_without_stalling_on_slow_peer() {
        use std::future::Future;
        use std::pin::Pin;
        use std::sync::atomic::AtomicBool;
        use std::task::{Context, Poll, Waker};

        struct GateFut<T> {
            release: Arc<AtomicBool>,
            value: Option<T>,
        }

        impl<T: Unpin> Future for GateFut<T> {
            type Output = BoltResult<T>;

            fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
                if self.release.load(Ordering::SeqCst) {
                    Poll::Ready(Ok(self.value.take().expect("value already taken")))
                } else {
                    Poll::Pending
                }
            }
        }

        struct StalledPeerTransport {
            stalled_peer: u64,
            release_pre_vote: Arc<AtomicBool>,
            release_vote: Arc<AtomicBool>,
            release_hb: Arc<AtomicBool>,
            pre_vote_healthy: AtomicBool,
            vote_healthy: AtomicBool,
            hb_healthy: AtomicBool,
        }

        #[async_trait]
        impl RaftTransport for StalledPeerTransport {
            async fn send_pre_vote(
                &self,
                target: u64,
                req: RequestVoteRequest,
            ) -> BoltResult<RequestVoteResponse> {
                let resp = RequestVoteResponse {
                    term: req.term,
                    vote_granted: true,
                };
                if target == self.stalled_peer {
                    return GateFut {
                        release: Arc::clone(&self.release_pre_vote),
                        value: Some(resp),
                    }
                    .await;
                }
                self.pre_vote_healthy.store(true, Ordering::SeqCst);
                Ok(resp)
            }

            async fn send_request_vote(
                &self,
                target: u64,
                req: RequestVoteRequest,
            ) -> BoltResult<RequestVoteResponse> {
                let resp = RequestVoteResponse {
                    term: req.term,
                    vote_granted: true,
                };
                if target == self.stalled_peer {
                    return GateFut {
                        release: Arc::clone(&self.release_vote),
                        value: Some(resp),
                    }
                    .await;
                }
                self.vote_healthy.store(true, Ordering::SeqCst);
                Ok(resp)
            }

            async fn send_append_entries(
                &self,
                target: u64,
                req: AppendEntriesRequest,
            ) -> BoltResult<AppendEntriesResponse> {
                let resp = AppendEntriesResponse {
                    term: req.term,
                    success: true,
                };
                if target == self.stalled_peer {
                    return GateFut {
                        release: Arc::clone(&self.release_hb),
                        value: Some(resp),
                    }
                    .await;
                }
                self.hb_healthy.store(true, Ordering::SeqCst);
                Ok(resp)
            }
        }

        fn assert_send<F: Future + Send>(_: &F) {}

        let transport = StalledPeerTransport {
            stalled_peer: 2,
            release_pre_vote: Arc::new(AtomicBool::new(false)),
            release_vote: Arc::new(AtomicBool::new(false)),
            release_hb: Arc::new(AtomicBool::new(false)),
            pre_vote_healthy: AtomicBool::new(false),
            vote_healthy: AtomicBool::new(false),
            hb_healthy: AtomicBool::new(false),
        };
        let mut driver = RaftDriver::new(RaftNode::new(1), vec![2, 3], 1, 1);
        let mut cx = Context::from_waker(Waker::noop());

        {
            let fut = driver.drive_tick(&transport);
            assert_send(&fut);
            let mut fut = std::pin::pin!(fut);

            // 1. PreVote reaches healthy peer 3 while stalled peer 2 is still Pending.
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            assert!(
                transport.pre_vote_healthy.load(Ordering::SeqCst),
                "slow peer must not delay PreVote delivery to healthy peer"
            );

            // 2. Release PreVote -> RequestVote reaches healthy peer 3 while peer 2 is Pending.
            transport.release_pre_vote.store(true, Ordering::SeqCst);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            assert!(
                transport.vote_healthy.load(Ordering::SeqCst),
                "slow peer must not delay RequestVote delivery to healthy peer"
            );

            // 3. Release RequestVote -> initial heartbeat reaches peer 3 while peer 2 is Pending.
            transport.release_vote.store(true, Ordering::SeqCst);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
            assert!(
                transport.hb_healthy.load(Ordering::SeqCst),
                "slow peer must not delay initial heartbeat delivery to healthy peer"
            );

            // 4. Release initial heartbeat -> election tick finishes as Leader.
            transport.release_hb.store(true, Ordering::SeqCst);
            assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
        }
        assert_eq!(driver.node().role(), NodeRole::Leader);

        // 5. Subsequent Leader heartbeat tick also reaches peer 3 while peer 2 is Pending.
        transport.hb_healthy.store(false, Ordering::SeqCst);
        transport.release_hb.store(false, Ordering::SeqCst);
        let mut hb_fut = std::pin::pin!(driver.drive_tick(&transport));
        assert!(matches!(hb_fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(
            transport.hb_healthy.load(Ordering::SeqCst),
            "slow peer must not delay Leader heartbeat delivery to healthy peer"
        );
        transport.release_hb.store(true, Ordering::SeqCst);
        assert!(matches!(hb_fut.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
    }

    #[test]
    fn try_start_election_errors_on_term_overflow_and_wal_failure() {
        // 1. u64::MAX term overflow returns Err and preserves state.
        let mut node = RaftNode::new(1);
        node.step_down(u64::MAX);
        let err = node
            .try_start_election()
            .expect_err("term overflow must return Err");
        assert!(err.to_string().contains("overflow"), "unexpected: {err}");
        assert_eq!(node.current_term(), u64::MAX);
        assert_eq!(node.role(), NodeRole::Follower);
        assert_eq!(node.voted_for(), None);

        // 2. WAL write failure returns Err and rolls back term/vote/role.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("election_fail.wal");
        let mut wal_node = RaftNode::open_wal(7, &path).expect("open WAL");
        wal_node.wal.as_mut().unwrap().fail_next_write = true;
        let err = wal_node
            .try_start_election()
            .expect_err("WAL failure must return Err");
        assert!(err.to_string().contains("write WAL"), "unexpected: {err}");
        assert_eq!(wal_node.current_term(), 0);
        assert_eq!(wal_node.role(), NodeRole::Follower);
        assert_eq!(wal_node.voted_for(), None);

        // 3. RaftDriver::step_pre_vote_responses aborts cleanly on WAL failure.
        wal_node.wal.as_mut().unwrap().fail_next_write = true;
        let mut drv = RaftDriver::new(wal_node, vec![8, 9], 2, 1);
        let action = drv.step_pre_vote_responses(&[(
            8,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        )]);
        assert!(action.is_none());
        assert_eq!(drv.node().current_term(), 0);
        assert_eq!(drv.node().role(), NodeRole::Follower);
    }

    #[test]
    fn cluster_elect_leader_aborts_on_higher_term_rejection_without_follower_broadcast() {
        let mut cluster = RaftCluster::new(5).expect("5-node cluster");
        cluster.elect_leader(1).expect("node 1 elected in term 1");

        // Isolate node 1 and bump it to term 5 via failed solo elections.
        for id in [2, 3, 4, 5] {
            cluster.fail_node(id).unwrap();
        }
        for _ in 0..4 {
            assert!(cluster.elect_leader(1).is_err());
        }
        assert_eq!(cluster.node(1).unwrap().current_term(), 5);

        // Bring back nodes 2, 3, 4 (all still at term 1) while node 5 stays down.
        for id in [2, 3, 4] {
            cluster.recover_node(id).unwrap();
        }
        // Node 2 gets votes from 3 and 4 at term 2 (3/5 quorum), but peer 1 rejects with term 5.
        // Node 2 must step down to term 5 immediately without becoming leader or sending
        // bogus term-5 AppendEntries to nodes 3 and 4.
        assert!(cluster.elect_leader(2).is_err());
        assert_eq!(cluster.leader_id(), None);
        assert_eq!(cluster.node(2).unwrap().role(), NodeRole::Follower);
        assert_eq!(cluster.node(2).unwrap().current_term(), 5);
        assert_eq!(cluster.node(3).unwrap().current_term(), 2);
        assert_eq!(cluster.node(4).unwrap().current_term(), 2);
    }

    #[test]
    fn driver_clears_self_leader_lease_when_wal_fails_on_higher_term_step_down() {
        let dir = tempfile::tempdir().expect("tempdir");
        let rv_path = dir.path().join("rv_stepdown.wal");
        let mut node = RaftNode::open_wal(1, &rv_path).expect("open WAL");
        node.start_election(); // term 1
        assert!(node.become_leader());
        let mut drv = RaftDriver::new(node, vec![2, 3], 5, 1).with_min_election_ticks(3);
        drv.leader_id = Some(1);
        drv.leader_term = 1;

        // WAL failure during advance_term(2) in on_request_vote demotes leader to Follower
        // while keeping current_term = 1. leader_id must NOT stay pinned to self (1).
        drv.node_mut().wal.as_mut().unwrap().fail_next_write = true;
        let denied = drv.on_request_vote(RequestVoteRequest {
            term: 2,
            candidate_id: 2,
            last_log_index: 0,
            last_log_term: 0,
        });
        assert!(!denied.vote_granted);
        assert_eq!(drv.node().role(), NodeRole::Follower);
        assert_eq!(drv.node().current_term(), 1);
        assert_eq!(drv.leader_id(), None);
        // Subsequent valid RequestVote must NOT be suppressed by a ghost self-lease.
        let granted = drv.on_request_vote(RequestVoteRequest {
            term: 2,
            candidate_id: 2,
            last_log_index: 0,
            last_log_term: 0,
        });
        assert!(granted.vote_granted);

        // Same invariant when WAL fails during advance_term in on_append_entries.
        let ae_path = dir.path().join("ae_stepdown.wal");
        let mut node2 = RaftNode::open_wal(1, &ae_path).expect("open WAL");
        node2.start_election(); // term 1
        assert!(node2.become_leader());
        let mut drv2 = RaftDriver::new(node2, vec![2, 3], 5, 1).with_min_election_ticks(3);
        drv2.leader_id = Some(1);
        drv2.leader_term = 1;
        drv2.node_mut().wal.as_mut().unwrap().fail_next_write = true;
        let ae_resp = drv2.on_append_entries(AppendEntriesRequest {
            term: 2,
            leader_id: 2,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        });
        assert!(!ae_resp.success);
        assert_eq!(drv2.node().role(), NodeRole::Follower);
        assert_eq!(drv2.node().current_term(), 1);
        assert_eq!(drv2.leader_id(), None);
        let rv2 = drv2.on_request_vote(RequestVoteRequest {
            term: 2,
            candidate_id: 2,
            last_log_index: 0,
            last_log_term: 0,
        });
        assert!(rv2.vote_granted);
    }

    #[test]
    fn append_entries_rejects_empty_heartbeat_with_prev_log_term_above_rpc_term() {
        let mut drv =
            RaftDriver::new(RaftNode::new(2), vec![1, 3], 5, 1).with_min_election_ticks(3);
        let resp = drv.on_append_entries(AppendEntriesRequest {
            term: 2,
            leader_id: 1,
            prev_log_index: 5,
            prev_log_term: 99,
            entries: Vec::new(),
            leader_commit: 0,
        });
        assert!(!resp.success);
        assert_eq!(drv.node().current_term(), 0);
        assert_eq!(drv.leader_id(), None);
    }

    #[test]
    fn peer_needs_snapshot_skips_followers_compacted_ahead_of_leader() {
        let mut cluster = RaftCluster::new(3).expect("cluster");
        cluster.elect_leader(1).expect("elect leader");
        for i in 0..5 {
            cluster
                .propose(RaftCommand::UpdateCatalogEntry {
                    key: format!("k{i}"),
                    value: format!("v{i}"),
                })
                .expect("propose");
        }
        cluster
            .compact_node_snapshot(1, 2)
            .expect("compact leader to 2");
        cluster
            .compact_node_snapshot(2, 4)
            .expect("compact follower ahead to 4");
        cluster
            .compact_node_snapshot(3, 2)
            .expect("compact follower to 2");

        let leader = cluster.node(1).unwrap();
        let snap_idx = leader.snapshot_index();
        let snap_term = leader.snapshot_term();
        assert_eq!(snap_idx, 2);

        // Follower compacted ahead of leader must NOT trigger snapshot install/clone.
        assert!(!RaftCluster::peer_needs_snapshot(
            cluster.node(2).unwrap(),
            snap_idx,
            snap_term
        ));
        // Follower at exact matching snapshot index also does not need snapshot.
        assert!(!RaftCluster::peer_needs_snapshot(
            cluster.node(3).unwrap(),
            snap_idx,
            snap_term
        ));
        // Replicating to the ahead follower still succeeds and keeps its higher snapshot_index.
        assert!(cluster.replicate_to_peer(1, 2));
        assert_eq!(cluster.node(2).unwrap().snapshot_index(), 4);

        // Follower behind leader's snapshot index still needs snapshot.
        let behind = RaftNode::new(4);
        assert!(RaftCluster::peer_needs_snapshot(
            &behind, snap_idx, snap_term
        ));

        // Follower with conflicting term at leader's snapshot index still needs snapshot.
        let mut conflicting = RaftNode::new(5);
        conflicting.start_election(); // term 1
        conflicting.start_election(); // term 2
        assert!(conflicting.become_leader());
        let c1 = conflicting
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "x".into(),
                endpoint: "1".into(),
            })
            .unwrap();
        let c2 = conflicting
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "y".into(),
                endpoint: "2".into(),
            })
            .unwrap();
        conflicting.advance_commit(c2.index);
        assert_eq!(c1.index, 1);
        assert_eq!(c2.index, 2);
        assert_ne!(conflicting.log_term_at(snap_idx), Some(snap_term));
        assert!(RaftCluster::peer_needs_snapshot(
            &conflicting,
            snap_idx,
            snap_term
        ));
    }

    #[test]
    fn wal_compact_streams_frames_without_buffering_entire_wal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("stream_compact.wal");
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
        node.start_election();
        assert!(node.become_leader());
        let mut last = 0;
        for i in 0..20u64 {
            let e = node
                .append_leader_entry(RaftCommand::UpdateCatalogEntry {
                    key: format!("k{i}"),
                    value: "x".repeat(512),
                })
                .expect("append");
            last = e.index;
        }
        node.advance_commit(1);
        node.compact_snapshot(1).expect("compact up to 1");

        let disk_len = std::fs::metadata(&path).expect("stat wal").len();
        let wal = node.wal.as_ref().expect("wal present");
        assert_eq!(wal.file_len, disk_len);
        assert!(
            (wal.write_buf.len() as u64) < disk_len,
            "write_buf ({}) should hold only the last frame, not the entire WAL ({disk_len})",
            wal.write_buf.len()
        );
        drop(node);

        let reopened = RaftNode::open_wal(1, &path).expect("reopen");
        assert_eq!(reopened.snapshot_index(), 1);
        assert_eq!(reopened.last_log_index(), last);
        assert_eq!(reopened.log().len(), 19);
    }

    #[test]
    fn wal_open_rejects_non_monotonic_append_term() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1. Append with term < previous log entry term must fail replay.
        let path_log = dir.path().join("non_monotonic_log.wal");
        let mut buf = Vec::new();
        for entry in [
            LogEntry {
                index: 1,
                term: 2,
                command: RaftCommand::RemoveNode {
                    node_id: "a".into(),
                },
            },
            LogEntry {
                index: 2,
                term: 1,
                command: RaftCommand::RemoveNode {
                    node_id: "b".into(),
                },
            },
        ] {
            RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&entry))
                .expect("serialize append");
        }
        std::fs::write(&path_log, &buf).expect("write WAL");
        let err = RaftNode::open_wal(1, &path_log)
            .expect_err("non-monotonic Append term must fail replay");
        assert!(
            err.to_string().contains("non-monotonic"),
            "unexpected error: {err}"
        );

        // 2. Append right after Snapshot with term < snapshot_term must fail replay.
        let path_snap = dir.path().join("non_monotonic_snap.wal");
        buf.clear();
        let snap_state = RaftClusterState::default();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 2,
                snapshot_term: 3,
                state: &snap_state,
            },
        )
        .expect("serialize snapshot");
        let bad_after_snap = LogEntry {
            index: 3,
            term: 2,
            command: RaftCommand::RemoveNode {
                node_id: "c".into(),
            },
        };
        RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&bad_after_snap))
            .expect("serialize append");
        std::fs::write(&path_snap, &buf).expect("write WAL");
        let err = RaftNode::open_wal(1, &path_snap)
            .expect_err("Append term below snapshot_term must fail replay");
        assert!(
            err.to_string().contains("non-monotonic"),
            "unexpected error: {err}"
        );

        // 3. Legacy Meta-less fixture with entry.term > replay.current_term (0) remains allowed.
        let path_legacy = dir.path().join("legacy_metaless.wal");
        buf.clear();
        let legacy_entry = LogEntry {
            index: 1,
            term: 3,
            command: RaftCommand::RemoveNode {
                node_id: "legacy".into(),
            },
        };
        RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&legacy_entry))
            .expect("serialize legacy append");
        std::fs::write(&path_legacy, &buf).expect("write legacy WAL");
        let node = RaftNode::open_wal(1, &path_legacy).expect("Meta-less fixture stays allowed");
        assert_eq!(node.log().len(), 1);
        assert_eq!(node.log()[0].term, 3);
    }

    #[test]
    fn driver_preserves_leader_on_same_term_non_voter_append_and_clears_on_current_or_higher_term()
    {
        let mut drv = RaftDriver::new(RaftNode::new(2), vec![1, 3], 5, 1);

        // Establish valid current-term leader lease for voter 1.
        let resp = drv.on_append_entries(AppendEntriesRequest {
            term: 1,
            leader_id: 1,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        });
        assert!(resp.success);
        assert_eq!(drv.leader_id(), Some(1));

        // Same-term AppendEntries from unrelated non-voter 99 must NOT clear leader_id.
        let resp_nv_same = drv.on_append_entries(AppendEntriesRequest {
            term: 1,
            leader_id: 99,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        });
        assert!(resp_nv_same.success);
        assert_eq!(drv.leader_id(), Some(1));

        // Higher-term AppendEntries from non-voter 99 MUST clear prior-term leader_id.
        let resp_nv_higher = drv.on_append_entries(AppendEntriesRequest {
            term: 2,
            leader_id: 99,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        });
        assert!(resp_nv_higher.success);
        assert_eq!(drv.leader_id(), None);

        // Re-establish voter 1 as leader in term 2, then commit voter config excluding 1.
        let resp_v1 = drv.on_append_entries(AppendEntriesRequest {
            term: 2,
            leader_id: 1,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        });
        assert!(resp_v1.success);
        assert_eq!(drv.leader_id(), Some(1));

        // Same-term AppendEntries from current leader_id (1) once it is no longer a voter
        // must clear leader_id.
        let resp_demoted = drv.on_append_entries(AppendEntriesRequest {
            term: 2,
            leader_id: 1,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: vec![
                LogEntry {
                    index: 1,
                    term: 2,
                    command: RaftCommand::AddVoter { node_id: 2 },
                },
                LogEntry {
                    index: 2,
                    term: 2,
                    command: RaftCommand::AddVoter { node_id: 3 },
                },
            ],
            leader_commit: 2,
        });
        assert!(resp_demoted.success);
        assert_eq!(drv.leader_id(), None);
    }

    #[test]
    fn replicate_to_peer_clamps_floor_to_matching_peer_snapshot_index() {
        let mut cluster = RaftCluster::new(3).expect("cluster");
        cluster.elect_leader(1).expect("elect leader 1");
        for i in 1..=3 {
            cluster
                .propose(RaftCommand::UpdateCatalogEntry {
                    key: format!("k{i}"),
                    value: format!("v{i}"),
                })
                .expect("propose");
        }
        cluster
            .compact_node_snapshot(2, 3)
            .expect("compact peer 2 to index 3");
        assert_eq!(cluster.node(1).unwrap().snapshot_index(), 0);
        assert_eq!(cluster.node(2).unwrap().snapshot_index(), 3);
        assert_eq!(
            cluster.node(2).unwrap().log_term_at(3),
            cluster.node(1).unwrap().log_term_at(3)
        );

        // Append an uncommitted entry at index 4 on peer 2 (term 1) and advance leader to term 2.
        let e4_stale = LogEntry {
            index: 4,
            term: 1,
            command: RaftCommand::UpdateCatalogEntry {
                key: "stale".into(),
                value: "v".into(),
            },
        };
        assert!(cluster.nodes.get_mut(&2).unwrap().append_entries_shared(
            1,
            3,
            1,
            &[Arc::new(e4_stale)],
            3
        ));
        cluster.nodes.get_mut(&1).unwrap().step_down(1);
        cluster
            .elect_leader(1)
            .expect("re-elect leader 1 in term 2");
        cluster
            .nodes
            .get_mut(&1)
            .unwrap()
            .append_leader_entry(RaftCommand::UpdateCatalogEntry {
                key: "leader4".into(),
                value: "new".into(),
            })
            .expect("leader appends term-2 entry at index 4");

        // Verify prev_index clamps to peer snapshot_index (3) both when next_index is stale
        // and when walking back from diverging index 4.
        assert_eq!(
            RaftCluster::replicate_prev_index(
                cluster.node(1).unwrap(),
                cluster.node(2).unwrap(),
                1
            ),
            3
        );
        assert_eq!(
            RaftCluster::replicate_prev_index(
                cluster.node(1).unwrap(),
                cluster.node(2).unwrap(),
                5
            ),
            3
        );

        // Negative case: if peer's snapshot term conflicts with leader's term at snapshot_index,
        // floor stays at leader's snapshot_index (0) instead of clamping to peer's snapshot_index.
        let mut conflicting_peer = RaftNode::new(4);
        conflicting_peer.install_snapshot(2, 3, 2, RaftClusterState::default());
        assert_eq!(
            RaftCluster::replicate_prev_index(cluster.node(1).unwrap(), &conflicting_peer, 1),
            0
        );

        // Force stale next_index below peer's snapshot_index (3).
        cluster.next_index.insert(2, 1);
        assert!(
            cluster.replicate_to_peer(1, 2),
            "replicate_to_peer must clamp floor to matching peer snapshot_index (3)"
        );
        assert_eq!(cluster.node(2).unwrap().last_log_index(), 4);
        assert_eq!(cluster.node(2).unwrap().log_term_at(4), Some(2));
    }

    #[test]
    fn wal_open_rejects_meta_term_regression_below_snapshot_term() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("meta_below_snap.wal");
        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 3,
                state: &RaftClusterState::default(),
            },
        )
        .expect("serialize snapshot");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 2,
                voted_for: None,
            },
        )
        .expect("serialize regressed meta");
        std::fs::write(&path, &buf).expect("write WAL");

        let err = RaftNode::open_wal(1, &path)
            .expect_err("Meta term below snapshot_term must fail WAL replay");
        assert!(
            err.to_string().contains("term regression"),
            "unexpected error: {err}"
        );

        // Meta equal to snapshot_term remains valid.
        let ok_path = dir.path().join("meta_eq_snap.wal");
        let mut ok_buf = Vec::new();
        RaftWal::serialize_record(
            &mut ok_buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 3,
                state: &RaftClusterState::default(),
            },
        )
        .expect("serialize snapshot");
        RaftWal::serialize_record(
            &mut ok_buf,
            &WalRecordRef::Meta {
                current_term: 3,
                voted_for: None,
            },
        )
        .expect("serialize equal meta");
        std::fs::write(&ok_path, &ok_buf).expect("write valid WAL");
        let node = RaftNode::open_wal(1, &ok_path).expect("equal meta term must succeed");
        assert_eq!(node.snapshot_term(), 3);
        assert_eq!(node.current_term(), 3);
    }

    #[test]
    fn wal_needs_newline_preserved_on_rolled_back_sync_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("legacy_no_nl.wal");
        // Legacy JSON line without trailing newline.
        std::fs::write(&path, r#"{"Meta":{"current_term":1,"voted_for":null}}"#)
            .expect("seed legacy WAL");
        let mut node = RaftNode::open_wal(1, &path).expect("open legacy WAL");
        assert!(node.wal.as_ref().unwrap().needs_newline);

        // Rolled-back sync failure keeps file at prev_len, so needs_newline stays true.
        node.wal.as_mut().unwrap().fail_next_sync = true;
        assert!(node.try_start_election().is_err());
        assert!(node.wal.as_ref().unwrap().needs_newline);

        // Next write prepends '\n' once, clears needs_newline, and reopens cleanly.
        node.try_start_election().expect("retry election");
        assert!(!node.wal.as_ref().unwrap().needs_newline);
        drop(node);

        let reopened = RaftNode::open_wal(1, &path).expect("reopen mixed WAL");
        assert_eq!(reopened.current_term(), 2);
        assert_eq!(reopened.voted_for(), Some(1));
    }

    #[test]
    fn wal_open_rejects_snapshot_term_above_meta_current_term() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("snap_above_meta.wal");
        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 2,
                voted_for: None,
            },
        )
        .expect("serialize meta");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 3,
                state: &RaftClusterState::default(),
            },
        )
        .expect("serialize future-term snapshot");
        std::fs::write(&path, &buf).expect("write WAL");

        let err = RaftNode::open_wal(1, &path)
            .expect_err("Snapshot term above prior Meta current_term must fail WAL replay");
        assert!(
            err.to_string().contains("snapshot_term") && err.to_string().contains("current_term"),
            "unexpected error: {err}"
        );

        // Meta equal to snapshot_term remains valid.
        let ok_path = dir.path().join("snap_eq_meta.wal");
        let mut ok_buf = Vec::new();
        RaftWal::serialize_record(
            &mut ok_buf,
            &WalRecordRef::Meta {
                current_term: 3,
                voted_for: None,
            },
        )
        .expect("serialize meta");
        RaftWal::serialize_record(
            &mut ok_buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 3,
                state: &RaftClusterState::default(),
            },
        )
        .expect("serialize matching snapshot");
        std::fs::write(&ok_path, &ok_buf).expect("write valid WAL");
        let node = RaftNode::open_wal(1, &ok_path).expect("equal snapshot term must succeed");
        assert_eq!(node.snapshot_term(), 3);
        assert_eq!(node.current_term(), 3);

        // Meta-less fixture remains valid for backward compatibility with snapshot-only WALs.
        let metaless_path = dir.path().join("snap_only.wal");
        let mut metaless_buf = Vec::new();
        RaftWal::serialize_record(
            &mut metaless_buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 3,
                state: &RaftClusterState::default(),
            },
        )
        .expect("serialize snapshot");
        std::fs::write(&metaless_path, &metaless_buf).expect("write metaless WAL");
        let node = RaftNode::open_wal(1, &metaless_path).expect("meta-less snapshot WAL must load");
        assert_eq!(node.snapshot_term(), 3);
        assert_eq!(node.current_term(), 0);
    }

    #[test]
    fn wal_failed_rollback_closes_the_log_instead_of_writing_after_broken_bytes() {
        for torn_write in [true, false] {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("rollback_fail.wal");
            let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
            node.try_start_election().expect("term 1");

            let wal = node.wal.as_mut().unwrap();
            wal.fail_next_write = torn_write;
            wal.fail_next_sync = !torn_write;
            wal.fail_next_rollback = true;
            assert!(node.try_start_election().is_err());

            // The bytes of the failed record are still there: nothing may follow them.
            let on_disk = std::fs::read(&path).unwrap();
            let err = node.try_start_election().expect_err("log must be closed");
            assert!(err.to_string().contains("closed"), "unexpected: {err}");
            assert_eq!(node.current_term(), 1);
            assert_eq!(std::fs::read(&path).unwrap(), on_disk);
            drop(node);

            let node = RaftNode::open_wal_recovering_torn_tail(1, &path).expect("reopen");
            assert_eq!(node.current_term(), if torn_write { 1 } else { 2 });
        }
    }

    #[cfg(not(unix))]
    #[test]
    fn wal_closed_by_a_failed_rollback_stays_closed_when_compaction_rename_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("closed_compact.wal");
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
        node.try_start_election().expect("term 1");
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::SetVoters { voters: [1].into() })
            .expect("append");
        node.advance_commit(1);

        let wal = node.wal.as_mut().unwrap();
        wal.fail_next_write = true;
        wal.fail_next_rollback = true;
        assert!(node.try_start_election().is_err());

        node.wal.as_mut().unwrap().fail_next_compact_rename = true;
        assert!(node.compact_snapshot(1).is_err());
        let err = node.try_start_election().expect_err("log must stay closed");
        assert!(err.to_string().contains("closed"), "unexpected: {err}");
        drop(node);
        let node = RaftNode::open_wal_recovering_torn_tail(1, &path).expect("reopen");
        assert_eq!((node.current_term(), node.log().len()), (1, 1));
    }

    #[test]
    fn wal_recovery_truncates_a_record_whose_end_was_never_written() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("zero_end.wal");
        let good = {
            let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
            node.try_start_election().expect("term 1");
            std::fs::read(&path).expect("read WAL")
        };
        let mut record = Vec::new();
        RaftWal::serialize_record(
            &mut record,
            &WalRecordRef::Meta {
                current_term: 2,
                voted_for: Some(1),
            },
        )
        .expect("serialize");
        // Power loss after the file grew: only the first `written` bytes reached the disk.
        for written in 1..record.len() - 4 {
            for extra in [0usize, 100_000] {
                let mut raw = good.clone();
                raw.extend_from_slice(&record[..written]);
                raw.resize(good.len() + record.len() + extra, 0);
                std::fs::write(&path, &raw).expect("write torn WAL");
                assert!(RaftNode::open_wal(1, &path).is_err());
                let node = RaftNode::open_wal_recovering_torn_tail(1, &path)
                    .unwrap_or_else(|e| panic!("written={written} extra={extra}: {e}"));
                assert_eq!(node.current_term(), 1);
                drop(node);
                assert_eq!(std::fs::read(&path).unwrap(), good);

                // With a later record behind it this is corruption, not a tail.
                raw.extend_from_slice(&record);
                std::fs::write(&path, &raw).expect("write corrupt WAL");
                assert!(RaftNode::open_wal_recovering_torn_tail(1, &path).is_err());
            }
        }
    }

    #[test]
    fn a_voter_missing_the_config_entry_votes_for_the_new_member() {
        // Node 3 knows voters {1, 2, 3}. Node 4 joined, holds the newer log, and needs its vote.
        let mut node = RaftNode::new(3);
        assert!(
            node.handle_append_entries(AppendEntriesRequest {
                term: 1,
                leader_id: 1,
                prev_log_index: 0,
                prev_log_term: 0,
                entries: vec![LogEntry {
                    term: 1,
                    index: 1,
                    command: RaftCommand::SetVoters {
                        voters: [1, 2, 3].into(),
                    },
                }],
                leader_commit: 1,
            })
            .success
        );
        let mut drv = RaftDriver::new(node, vec![1, 2], 5, 1);
        let mut req = RequestVoteRequest {
            term: 2,
            candidate_id: 4,
            last_log_index: 1,
            last_log_term: 1,
        };
        // An equally long log holds the same voters, so this candidate is no member.
        assert!(!drv.on_pre_vote(req.clone()).vote_granted);
        assert!(!drv.on_request_vote(req.clone()).vote_granted);
        assert_eq!(drv.node().current_term(), 1);
        req.last_log_index = 3;
        assert!(drv.on_pre_vote(req.clone()).vote_granted);
        assert!(drv.on_request_vote(req).vote_granted);
        assert_eq!(drv.node().voted_for(), Some(4));
    }

    #[test]
    fn on_request_vote_rejects_unknown_candidate_with_max_term() {
        let mut drv = RaftDriver::new(RaftNode::new(1), vec![2, 3], 5, 1);
        let resp = drv.on_request_vote(RequestVoteRequest {
            term: u64::MAX,
            candidate_id: 999,
            last_log_index: 0,
            last_log_term: 0,
        });
        assert!(!resp.vote_granted);
        assert_eq!(resp.term, 0);
        assert_eq!(drv.node().current_term(), 0);
        assert_eq!(drv.node().voted_for(), None);
    }

    #[test]
    fn on_request_vote_protects_healthy_leader_with_check_quorum_and_min_election_ticks() {
        let mut node = RaftNode::new(1);
        node.start_election(); // term 1
        assert!(node.become_leader());
        let mut leader = RaftDriver::new(node, vec![2, 3], 5, 1)
            .with_check_quorum(true)
            .with_min_election_ticks(3);
        let req = RequestVoteRequest {
            term: 2,
            candidate_id: 2,
            last_log_index: 0,
            last_log_term: 0,
        };
        let blocked = leader.on_request_vote(req.clone());
        assert!(!blocked.vote_granted);
        assert_eq!(blocked.term, 1);
        assert_eq!(leader.node().role(), NodeRole::Leader);
        assert_eq!(leader.node().current_term(), 1);

        // Once CheckQuorum expires and steps the leader down, higher-term RequestVote succeeds.
        for _ in 0..5 {
            leader.tick();
        }
        assert_eq!(leader.node().role(), NodeRole::Follower);
        let granted = leader.on_request_vote(req);
        assert!(granted.vote_granted);
        assert_eq!(leader.node().current_term(), 2);
    }

    #[test]
    fn wal_zero_filled_8byte_v2_header_at_eof_truncates_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("zero_v2_hdr.wal");
        let good_len = {
            let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
            node.try_start_election().expect("term 1");
            std::fs::metadata(&path).expect("stat").len()
        };

        // Append zero-filled 8-byte v2 header (b"BRW2\0\0\0\0") at EOF.
        let mut bytes = std::fs::read(&path).expect("read WAL");
        bytes.extend_from_slice(b"BRW2\0\0\0\0");
        std::fs::write(&path, &bytes).expect("write torn WAL");

        // Strict open still rejects it.
        assert!(RaftNode::open_wal(1, &path).is_err());

        // Recovering open truncates cleanly back to good_len and preserves term 1.
        let recovered =
            RaftNode::open_wal_recovering_torn_tail(1, &path).expect("recover zero v2 hdr");
        assert_eq!(recovered.current_term(), 1);
        drop(recovered);
        assert_eq!(std::fs::metadata(&path).expect("stat").len(), good_len);

        // Zero-padded page after b"BRW2\0\0\0\0" also truncates cleanly on recovery.
        let mut padded = std::fs::read(&path).expect("read clean WAL");
        padded.extend_from_slice(b"BRW2\0\0\0\0");
        padded.resize(good_len as usize + 4096, 0);
        std::fs::write(&path, &padded).expect("write zero-padded v2 hdr WAL");
        assert!(RaftNode::open_wal(1, &path).is_err());
        let recovered =
            RaftNode::open_wal_recovering_torn_tail(1, &path).expect("recover padded zero v2 hdr");
        assert_eq!(recovered.current_term(), 1);
        drop(recovered);
        assert_eq!(std::fs::metadata(&path).expect("stat").len(), good_len);

        // Non-zero byte after b"BRW2\0\0\0\0" zeros is corruption, not a torn tail.
        padded.push(0x42);
        std::fs::write(&path, &padded).expect("write corrupt padded v2 hdr WAL");
        assert!(RaftNode::open_wal_recovering_torn_tail(1, &path).is_err());
    }

    #[test]
    fn drive_tick_handles_pending_then_ready_peer_through_shared_timer() {
        use std::future::Future;
        use std::pin::Pin;
        use std::sync::atomic::AtomicBool;
        use std::task::{Context, Poll, Wake, Waker};

        struct DelayedReady {
            ready: Arc<AtomicBool>,
            waker: Arc<Mutex<Option<Waker>>>,
            resp: Option<AppendEntriesResponse>,
        }

        impl Future for DelayedReady {
            type Output = BoltResult<AppendEntriesResponse>;

            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                if self.ready.load(Ordering::Acquire) {
                    Poll::Ready(Ok(self.resp.take().expect("resp")))
                } else {
                    *self.waker.lock() = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        }

        struct AsyncPeerTransport {
            ready: Arc<AtomicBool>,
            waker: Arc<Mutex<Option<Waker>>>,
        }

        #[async_trait]
        impl RaftTransport for AsyncPeerTransport {
            async fn send_request_vote(
                &self,
                _target: u64,
                req: RequestVoteRequest,
            ) -> BoltResult<RequestVoteResponse> {
                Ok(RequestVoteResponse {
                    term: req.term,
                    vote_granted: true,
                })
            }

            async fn send_append_entries(
                &self,
                target: u64,
                req: AppendEntriesRequest,
            ) -> BoltResult<AppendEntriesResponse> {
                let resp = AppendEntriesResponse {
                    term: req.term,
                    success: true,
                };
                if target == 2 {
                    return DelayedReady {
                        ready: Arc::clone(&self.ready),
                        waker: Arc::clone(&self.waker),
                        resp: Some(resp),
                    }
                    .await;
                }
                Ok(resp)
            }
        }

        struct Unpark(std::thread::Thread);
        impl Wake for Unpark {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }
        fn block_on<F: Future>(fut: F) -> F::Output {
            let mut fut = std::pin::pin!(fut);
            let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
            loop {
                match fut.as_mut().poll(&mut Context::from_waker(&waker)) {
                    Poll::Ready(out) => return out,
                    Poll::Pending => std::thread::park(),
                }
            }
        }

        let ready = Arc::new(AtomicBool::new(false));
        let waker = Arc::new(Mutex::new(None));
        let transport = AsyncPeerTransport {
            ready: Arc::clone(&ready),
            waker: Arc::clone(&waker),
        };
        let mut node = RaftNode::new(1);
        node.start_election();
        assert!(node.become_leader());
        let mut driver = RaftDriver::new(node, vec![2, 3], 5, 1)
            .with_check_quorum(true)
            .with_rpc_timeout(Duration::from_secs(5));

        let ready_bg = Arc::clone(&ready);
        let waker_bg = Arc::clone(&waker);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            ready_bg.store(true, Ordering::Release);
            if let Some(w) = waker_bg.lock().take() {
                w.wake();
            }
        });

        let start = Instant::now();
        block_on(driver.drive_tick(&transport)).expect("drive_tick succeeds");
        releaser.join().expect("join releaser");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "should complete promptly on Pending -> Ready wakeup, not wait for 5s timeout"
        );
        assert!(driver.heartbeat_acks.contains(&2));
        assert!(driver.heartbeat_acks.contains(&3));
    }

    #[test]
    fn join_all_until_handles_duration_max_without_panicking() {
        use std::future::Future;
        use std::task::Context;

        let mut cx = Context::from_waker(Waker::noop());
        let fut = join_all_until(vec![Box::pin(async { 7u32 })], Duration::MAX);
        let mut fut = std::pin::pin!(fut);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(res) => assert_eq!(res, vec![7]),
            Poll::Pending => panic!("ready future with Duration::MAX must complete immediately"),
        }
    }

    #[test]
    fn wal_replay_rejects_append_from_future_term_after_meta() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("future_append.wal");
        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 2,
                voted_for: None,
            },
        )
        .expect("serialize meta");
        let future_entry = LogEntry {
            index: 1,
            term: 3,
            command: RaftCommand::RemoveNode {
                node_id: "w1".into(),
            },
        };
        RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&future_entry))
            .expect("serialize append");
        std::fs::write(&path, &buf).expect("write WAL");

        let err = RaftNode::open_wal(1, &path)
            .expect_err("Append entry from future term after Meta must fail WAL replay");
        assert!(
            matches!(err, BoltError::Internal(ref msg) if msg.contains("exceeds current_term")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn driver_on_pre_vote_rejects_unknown_candidate_outside_leader_lease() {
        let driver = RaftDriver::new(RaftNode::new(1), vec![2, 3], 5, 1);
        assert_eq!(driver.leader_id(), None);
        let resp = driver.on_pre_vote(RequestVoteRequest {
            term: 2,
            candidate_id: 99,
            last_log_index: 0,
            last_log_term: 0,
        });
        assert!(!resp.vote_granted, "unknown candidate must be rejected");
    }

    #[test]
    fn request_vote_and_pre_vote_reject_impossible_log_refs_and_protect_driver_term() {
        let mut node = RaftNode::new(1);
        let impossible = [
            (u64::MAX, 1, 0), // non-zero index with term 0
            (2, 0, 1),        // index 0 with non-zero term
            (2, 1, 3),        // last_log_term > rpc term
        ];
        for (term, idx, log_term) in impossible {
            assert!(!node.request_pre_vote(term, 2, idx, log_term));
            assert!(!node.request_vote(term, 2, idx, log_term));
            assert_eq!(node.current_term(), 0);
            assert_eq!(node.voted_for(), None);
        }

        let mut drv = RaftDriver::new(RaftNode::new(1), vec![2, 3], 5, 1);
        for (candidate_id, term, idx, log_term) in [
            (999, u64::MAX, 1, 0),
            (999, 2, 0, 1),
            (999, 2, 1, 3),
            (2, u64::MAX, 1, 0),
        ] {
            let req = RequestVoteRequest {
                term,
                candidate_id,
                last_log_index: idx,
                last_log_term: log_term,
            };
            assert!(!drv.on_pre_vote(req.clone()).vote_granted);
            assert!(!drv.on_request_vote(req).vote_granted);
            assert_eq!(drv.node().current_term(), 0);
            assert_eq!(drv.node().voted_for(), None);
        }
    }

    #[test]
    fn schedule_wakeup_prunes_dropped_wakers_past_threshold() {
        let far_future = Instant::now() + Duration::from_secs(600);
        let timer = shared_timer().unwrap();
        let start_len = timer.queue.lock().unwrap_or_else(|e| e.into_inner()).len();
        for _ in 0..1100 {
            let waker = Arc::new(Mutex::new(std::task::Waker::noop().clone()));
            schedule_wakeup(far_future, &waker).unwrap();
            // Dropping `waker` immediately marks the timer entry dead.
        }
        let end_len = timer.queue.lock().unwrap_or_else(|e| e.into_inner()).len();
        assert!(
            end_len < start_len + 1024,
            "expected dead timer entries to be pruned (start={start_len}, end={end_len})"
        );
    }

    #[test]
    fn committed_removed_voter_and_learner_cannot_win_votes_or_reset_election_timers() {
        let make_driver = |id: u64, peers: Vec<u64>| {
            let mut drv = RaftDriver::new(RaftNode::new(id), peers, 5, 1);
            // Commit SetVoters { 1, 2, 4 } at (1, 1) on nodes 1, 2, and 4.
            assert!(
                drv.on_append_entries(AppendEntriesRequest {
                    term: 1,
                    leader_id: 1,
                    prev_log_index: 0,
                    prev_log_term: 0,
                    entries: vec![LogEntry {
                        term: 1,
                        index: 1,
                        command: RaftCommand::SetVoters {
                            voters: [1, 2, 4].into(),
                        },
                    }],
                    leader_commit: 1,
                })
                .success
            );
            drv
        };

        // 4-node cluster: node 3 was removed by committed SetVoters { 1, 2, 4 } while holding
        // uncommitted (1, 1) with commit_index = 0.
        let mut node3 = RaftNode::new(3);
        assert!(
            node3
                .handle_append_entries(AppendEntriesRequest {
                    term: 1,
                    leader_id: 1,
                    prev_log_index: 0,
                    prev_log_term: 0,
                    entries: vec![LogEntry {
                        term: 1,
                        index: 1,
                        command: RaftCommand::SetVoters {
                            voters: [1, 2, 4].into(),
                        },
                    }],
                    leader_commit: 0,
                })
                .success
        );
        let d3 = RaftDriver::new(node3, vec![1, 2, 4], 5, 1);
        let mut d2 = make_driver(2, vec![1, 3, 4]);
        let mut d4 = make_driver(4, vec![1, 2, 3]);

        // Node 1 crashes; advance d2 and d4 to ticks_since_event = 4 (one tick before election).
        for _ in 0..4 {
            assert!(d2.tick().is_empty());
            assert!(d4.tick().is_empty());
        }

        // Node 3 sends PreVote, RequestVote, and heartbeat AppendEntries with (1, 1).
        let stale_vote = RequestVoteRequest {
            term: 2,
            candidate_id: 3,
            last_log_index: 1,
            last_log_term: 1,
        };
        let stale_hb = AppendEntriesRequest {
            term: 1,
            leader_id: 3,
            prev_log_index: 1,
            prev_log_term: 1,
            entries: Vec::new(),
            leader_commit: 0,
        };
        for drv in [&mut d2, &mut d4] {
            assert!(!drv.on_pre_vote(stale_vote.clone()).vote_granted);
            assert!(!drv.on_request_vote(stale_vote.clone()).vote_granted);
            assert_eq!(drv.node().current_term(), 1);
            let _ = drv.on_append_entries(stale_hb.clone());
            assert_eq!(
                drv.ticks_since_event, 4,
                "removed voter heartbeat must not reset election timer"
            );
        }

        // Next tick fires d2's election and d4 elects d2 in Term 2.
        let pre_votes = d2.tick();
        let [DriverAction::SendPreVote { targets, req }] = pre_votes.as_slice() else {
            panic!("expected SendPreVote from d2, got {pre_votes:?}");
        };
        assert_eq!(targets, &vec![1, 4]);
        let pre_resp = d4.on_pre_vote(req.clone());
        assert!(pre_resp.vote_granted);
        let vote_action = d2
            .step_pre_vote_responses(&[(4, pre_resp)])
            .expect("d2 should start Term 2 election");
        let DriverAction::SendRequestVote { targets, req } = vote_action else {
            panic!("expected SendRequestVote from d2");
        };
        assert_eq!(targets, vec![1, 4]);
        let vote_resp = d4.on_request_vote(req);
        assert!(vote_resp.vote_granted);
        assert!(d2.step_vote_responses(&[(4, vote_resp)]).is_some());
        assert_eq!(d2.node().role(), NodeRole::Leader);
        assert_eq!(d2.node().current_term(), 2);
        assert_eq!(d2.leader_id(), Some(2));
        // Sanity: d3 still exists unused without altering the election.
        assert_eq!(d3.node().commit_index(), 0);

        // Learner 4 in `peers` with committed voters { 1, 2, 3 } is also rejected.
        let mut learner_node = RaftNode::new(1);
        assert!(
            learner_node
                .handle_append_entries(AppendEntriesRequest {
                    term: 1,
                    leader_id: 1,
                    prev_log_index: 0,
                    prev_log_term: 0,
                    entries: vec![LogEntry {
                        term: 1,
                        index: 1,
                        command: RaftCommand::SetVoters {
                            voters: [1, 2, 3].into(),
                        },
                    }],
                    leader_commit: 1,
                })
                .success
        );
        let mut drv = RaftDriver::new(learner_node, vec![2, 3, 4], 5, 1);
        for _ in 0..3 {
            let _ = drv.tick();
        }
        let learner_vote = RequestVoteRequest {
            term: 2,
            candidate_id: 4,
            last_log_index: 1,
            last_log_term: 1,
        };
        assert!(!drv.on_pre_vote(learner_vote.clone()).vote_granted);
        assert!(!drv.on_request_vote(learner_vote).vote_granted);
        let _ = drv.on_append_entries(AppendEntriesRequest {
            term: 1,
            leader_id: 4,
            prev_log_index: 1,
            prev_log_term: 1,
            entries: Vec::new(),
            leader_commit: 1,
        });
        assert_eq!(drv.ticks_since_event, 3);
    }

    #[test]
    fn join_all_until_wakes_when_executor_swaps_waker_per_poll() {
        use std::future::Future;
        use std::sync::{Condvar, Mutex as StdMutex};
        use std::task::{Context, Wake};

        struct FlagWake {
            pair: (StdMutex<bool>, Condvar),
        }
        impl Wake for FlagWake {
            fn wake(self: Arc<Self>) {
                *self.pair.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                self.pair.1.notify_all();
            }
        }
        let new_waker = || {
            let flag = Arc::new(FlagWake {
                pair: (StdMutex::new(false), Condvar::new()),
            });
            let waker = Waker::from(Arc::clone(&flag));
            (flag, waker)
        };

        let ready_on_poll_2 = {
            let mut polled = false;
            Box::pin(std::future::poll_fn(move |_cx| {
                if polled {
                    Poll::Ready(42u32)
                } else {
                    polled = true;
                    Poll::Pending
                }
            })) as BoxFuture<'_, u32>
        };
        let never = Box::pin(std::future::pending::<u32>()) as BoxFuture<'_, u32>;
        let mut fut = Box::pin(join_all_until(
            vec![ready_on_poll_2, never],
            Duration::from_millis(5),
        ));

        let (_flag1, waker1) = new_waker();
        let mut cx1 = Context::from_waker(&waker1);
        assert!(matches!(fut.as_mut().poll(&mut cx1), Poll::Pending));

        let (flag2, waker2) = new_waker();
        let mut cx2 = Context::from_waker(&waker2);
        let results = match fut.as_mut().poll(&mut cx2) {
            Poll::Ready(res) => res,
            Poll::Pending => {
                let woken = flag2.pair.0.lock().unwrap_or_else(|e| e.into_inner());
                let (woken, _timeout) = flag2
                    .pair
                    .1
                    .wait_timeout_while(woken, Duration::from_secs(2), |w| !*w)
                    .unwrap_or_else(|e| e.into_inner());
                assert!(
                    *woken,
                    "swapped waker must be woken when join_all_until timeout expires"
                );
                let (_flag3, waker3) = new_waker();
                let mut cx3 = Context::from_waker(&waker3);
                match fut.as_mut().poll(&mut cx3) {
                    Poll::Ready(res) => res,
                    Poll::Pending => panic!("join_all_until must complete after timeout wakeup"),
                }
            }
        };
        assert_eq!(results, vec![42]);
    }

    #[test]
    fn driver_clears_leader_and_lease_after_install_snapshot() {
        let mut node = RaftNode::new(1);
        node.start_election(); // term 1
        let mut drv = RaftDriver::new(node, vec![2, 3], 5, 1).with_min_election_ticks(3);
        let actions = drv.step_vote_responses(&[(
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        )]);
        assert!(actions.is_some());
        assert_eq!(drv.leader_id(), Some(1));

        drv.node_mut()
            .install_snapshot(2, 10, 2, RaftClusterState::default());
        assert_eq!(drv.node().role(), NodeRole::Follower);
        assert_eq!(drv.leader_id(), None);

        let req = RequestVoteRequest {
            term: 3,
            candidate_id: 3,
            last_log_index: 10,
            last_log_term: 2,
        };
        assert!(drv.on_pre_vote(req.clone()).vote_granted);
        assert!(drv.on_request_vote(req).vote_granted);
        assert_eq!(drv.node().current_term(), 3);
        assert_eq!(drv.node().voted_for(), Some(3));
    }

    #[test]
    fn append_entries_rejects_impossible_terms_below_snapshot_index() {
        let mut node = RaftNode::new(1);
        node.start_election(); // term 1
        assert!(node.become_leader());
        for i in 1..=3 {
            node.append_leader_entry(RaftCommand::AddNode {
                node_id: format!("w{i}"),
                endpoint: format!("ep{i}"),
            })
            .unwrap();
        }
        node.advance_commit(3);
        node.compact_snapshot(3).expect("compact snapshot at 3");
        assert_eq!(node.snapshot_index(), 3);
        assert_eq!(node.snapshot_term(), 1);
        assert_eq!(node.role(), NodeRole::Leader);
        assert_eq!(node.current_term(), 1);

        // Case 1: prev_log_index < snapshot_index with prev_log_term > snapshot_term.
        assert!(!node.append_entries(5, 1, 2, &[], 0));
        assert_eq!(node.role(), NodeRole::Leader);
        assert_eq!(node.current_term(), 1);

        // Case 2: entry with index < snapshot_index and term > snapshot_term.
        let bad_entry = LogEntry {
            index: 1,
            term: 2,
            command: RaftCommand::AddNode {
                node_id: "bad".into(),
                endpoint: "ep-bad".into(),
            },
        };
        assert!(!node.append_entries(5, 0, 0, &[bad_entry], 0));
        assert_eq!(node.role(), NodeRole::Leader);
        assert_eq!(node.current_term(), 1);
    }

    #[test]
    fn wal_recovers_torn_zero_padded_snapshot_over_16_mib_at_tag_offset() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wal_path = dir.path().join("torn_snap.wal");

        {
            let mut node = RaftNode::open_wal(1, &wal_path).expect("open WAL");
            node.start_election(); // term 1
            assert!(node.become_leader());
            node.append_leader_entry(RaftCommand::AddNode {
                node_id: "w1".into(),
                endpoint: "ep1".into(),
            })
            .unwrap();
        }
        let good_len = fs::metadata(&wal_path).expect("metadata").len();

        // Append a torn v2 frame header claiming a >16 MiB payload with zeroed bytes at offset 8
        // (tag == 0x00, as on a preallocated zeroed tail before the snapshot tag was written).
        let mut f = OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .expect("open append");
        f.write_all(&WAL_V2_MAGIC).unwrap();
        let over_16_mib = (MAX_WAL_RECORD_BYTES as u32) + 64;
        f.write_all(&over_16_mib.to_le_bytes()).unwrap();
        f.write_all(&[0u8; 32]).unwrap();
        f.sync_all().unwrap();
        drop(f);

        let recovered = RaftNode::open_wal_recovering_torn_tail(1, &wal_path)
            .expect("torn zero-padded >16 MiB snapshot frame must be truncated, not rejected");
        assert_eq!(recovered.current_term(), 1);
        assert_eq!(recovered.last_log_index(), 1);
        assert_eq!(
            fs::metadata(&wal_path)
                .expect("metadata after recovery")
                .len(),
            good_len
        );
    }

    #[test]
    fn wal_open_rejects_stale_snapshot_with_higher_term() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("stale_higher_term.wal");
        let state = RaftClusterState::default();
        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 5,
                voted_for: None,
            },
        )
        .expect("serialize meta");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 2,
                state: &state,
            },
        )
        .expect("serialize snapshot 5");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 3,
                snapshot_term: 3,
                state: &state,
            },
        )
        .expect("serialize corrupt stale snapshot 3");
        std::fs::write(&path, &buf).expect("write WAL");

        let err = RaftNode::open_wal(1, &path)
            .expect_err("stale snapshot with higher term must fail replay");
        assert!(
            err.to_string().contains("stale snapshot_index"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn check_quorum_step_down_clears_lagging_followers() {
        let mut leader = RaftNode::new(1);
        leader.start_election(); // term 1
        assert!(leader.become_leader());
        let mut drv = RaftDriver::new(leader, vec![2, 3], 2, 1).with_check_quorum(true);
        drv.on_heartbeat_response(
            2,
            &AppendEntriesResponse {
                term: 1,
                success: false,
            },
        );
        assert!(drv.lagging_followers.contains(&2));

        // Window 1: self + peer 2 satisfies quorum; peer 2 remains tracked as lagging.
        let _ = drv.tick();
        let _ = drv.tick();
        assert_eq!(drv.node().role(), NodeRole::Leader);
        assert!(drv.lagging_followers.contains(&2));

        // Window 2: no follower acks -> CheckQuorum steps down and clears lagging_followers.
        let _ = drv.tick();
        let _ = drv.tick();
        assert_eq!(drv.node().role(), NodeRole::Follower);
        assert!(drv.lagging_followers.is_empty());
    }

    #[test]
    fn on_heartbeat_response_higher_term_clears_lagging_followers() {
        let mut leader = RaftNode::new(1);
        leader.start_election(); // term 1
        assert!(leader.become_leader());
        let mut drv = RaftDriver::new(leader, vec![2, 3], 2, 1);
        drv.on_heartbeat_response(
            2,
            &AppendEntriesResponse {
                term: 1,
                success: false,
            },
        );
        assert!(drv.lagging_followers.contains(&2));

        drv.on_heartbeat_response(
            3,
            &AppendEntriesResponse {
                term: 2,
                success: false,
            },
        );
        assert_eq!(drv.node().role(), NodeRole::Follower);
        assert_eq!(drv.node().current_term(), 2);
        assert!(drv.lagging_followers.is_empty());
    }

    #[test]
    fn install_snapshot_rejects_term_regression_and_committed_boundary_conflicts() {
        let mut node = RaftNode::new(1);
        assert!(node.install_snapshot(3, 5, 3, RaftClusterState::default()));
        node.start_election(); // term 4
        assert!(node.become_leader());
        let e6 = node
            .append_leader_entry(RaftCommand::AddNode {
                node_id: "w6".into(),
                endpoint: "ep6".into(),
            })
            .expect("append e6");
        node.advance_commit(e6.index);
        assert_eq!(node.snapshot_index(), 5);
        assert_eq!(node.snapshot_term(), 3);
        assert_eq!(node.commit_index(), 6);
        assert_eq!(node.log_term_at(6), Some(4));

        // 1. Newer snapshot with term below snapshot_term is rejected without term bump/demotion.
        assert!(!node.install_snapshot(5, 10, 2, RaftClusterState::default()));
        assert_eq!(node.current_term(), 4);
        assert_eq!(node.role(), NodeRole::Leader);
        assert_eq!(node.snapshot_index(), 5);
        assert_eq!(node.snapshot_term(), 3);

        // 2. Newer snapshot beyond commit_index with term below commit_index's term is rejected.
        assert!(!node.install_snapshot(5, 10, 3, RaftClusterState::default()));
        assert_eq!(node.current_term(), 4);
        assert_eq!(node.role(), NodeRole::Leader);
        assert_eq!(node.snapshot_index(), 5);

        // 3. Stale snapshot_index < snapshot_index with term > snapshot_term is rejected.
        assert!(!node.install_snapshot(5, 3, 4, RaftClusterState::default()));
        assert_eq!(node.current_term(), 4);
        assert_eq!(node.role(), NodeRole::Leader);

        // 4. Snapshot conflicting at snapshot_index or committed index 6 is rejected.
        assert!(!node.install_snapshot(5, 5, 2, RaftClusterState::default()));
        assert!(!node.install_snapshot(5, 6, 3, RaftClusterState::default()));
        assert_eq!(node.current_term(), 4);
        assert_eq!(node.role(), NodeRole::Leader);

        // 5. Valid snapshot at index 10 with term 4 >= commit_index term succeeds.
        assert!(node.install_snapshot(5, 10, 4, RaftClusterState::default()));
        assert_eq!(node.current_term(), 5);
        assert_eq!(node.role(), NodeRole::Follower);
        assert_eq!(node.snapshot_index(), 10);
        assert_eq!(node.snapshot_term(), 4);
    }

    #[test]
    fn wal_open_rejects_snapshot_term_regression_and_impossible_append_below_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = RaftClusterState::default();

        // 1. Newer snapshot with lower term than previous snapshot must fail replay.
        let reg_path = dir.path().join("snap_term_regress.wal");
        let mut buf = Vec::new();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 5,
                voted_for: None,
            },
        )
        .expect("serialize meta");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 3,
                state: &state,
            },
        )
        .expect("serialize snapshot 5");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 10,
                snapshot_term: 2,
                state: &state,
            },
        )
        .expect("serialize regressed snapshot 10");
        std::fs::write(&reg_path, &buf).expect("write WAL");
        let err = RaftNode::open_wal(1, &reg_path)
            .expect_err("snapshot term regression must fail WAL replay");
        assert!(
            err.to_string()
                .contains("regresses below previous snapshot_term"),
            "unexpected error: {err}"
        );

        // 2. Append strictly below snapshot_index with term > snapshot_term must fail replay.
        let append_path = dir.path().join("impossible_below_snap.wal");
        buf.clear();
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Meta {
                current_term: 5,
                voted_for: None,
            },
        )
        .expect("serialize meta");
        RaftWal::serialize_record(
            &mut buf,
            &WalRecordRef::Snapshot {
                snapshot_index: 5,
                snapshot_term: 2,
                state: &state,
            },
        )
        .expect("serialize snapshot 5");
        let bad_entry = LogEntry {
            index: 3,
            term: 3,
            command: RaftCommand::RemoveNode {
                node_id: "bad".into(),
            },
        };
        RaftWal::serialize_record(&mut buf, &WalRecordRef::Append(&bad_entry))
            .expect("serialize impossible append");
        std::fs::write(&append_path, &buf).expect("write WAL");
        let err = RaftNode::open_wal(1, &append_path)
            .expect_err("append below snapshot_index with higher term must fail replay");
        assert!(
            err.to_string().contains("exceeds snapshot_term"),
            "unexpected error: {err}"
        );
    }
}
