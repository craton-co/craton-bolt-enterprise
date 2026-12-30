// SPDX-License-Identifier: BUSL-1.1

//! Immutable cache block keys and aligned range chunking helpers.

use bolt_core_spi::{BoltError, BoltResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Default aligned block size: 8 MiB.
pub const DEFAULT_BLOCK_SIZE_BYTES: u64 = 8 * 1024 * 1024;
/// Upper bound on chunks returned by [`chunk_keys_for_range`] to prevent OOM aborts.
pub(crate) const MAX_RANGE_CHUNKS: u64 = 1_048_576;
/// Upper bound on total estimated metadata bytes allocated by [`chunk_keys_for_range`] (64 MiB).
pub(crate) const MAX_RANGE_METADATA_BYTES: u64 = 64 * 1024 * 1024;

/// Immutable content-addressed key identifying a single data lake block.
///
/// Multi-tenant deployments MUST namespace `object_uri` (e.g., per tenant/account
/// prefix) because cache lookups, digests, and L2 file names are keyed solely by
/// `(object_uri, etag_or_snapshot, offset, length)`.
///
/// # Examples
///
/// ```
/// use bolt_dist_cache::{chunk_keys_for_range, CacheBlockKey, DEFAULT_BLOCK_SIZE_BYTES};
///
/// let key = CacheBlockKey::new("s3://lake/events.parquet", "etag-v1", 0, 1024);
/// assert_eq!(key.end_offset(), 1024);
/// assert_eq!(key.digest().len(), 64);
///
/// let chunks = chunk_keys_for_range(
///     "s3://lake/events.parquet",
///     "etag-v1",
///     0,
///     DEFAULT_BLOCK_SIZE_BYTES + 1,
///     DEFAULT_BLOCK_SIZE_BYTES,
/// ).unwrap();
/// assert_eq!(chunks.len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CacheBlockKey {
    pub object_uri: String,
    pub etag_or_snapshot: String,
    pub offset: u64,
    pub length: u64,
}

impl CacheBlockKey {
    /// Construct a new immutable cache block key.
    pub fn new(
        object_uri: impl Into<String>,
        etag_or_snapshot: impl Into<String>,
        offset: u64,
        length: u64,
    ) -> Self {
        Self {
            object_uri: object_uri.into(),
            etag_or_snapshot: etag_or_snapshot.into(),
            offset,
            length,
        }
    }

    /// Exclusive end byte offset (`offset + length`, saturating on overflow).
    pub fn end_offset(&self) -> u64 {
        self.offset.saturating_add(self.length)
    }

    /// Deterministic SHA-256 hex digest using length-prefixed framing to prevent
    /// boundary collisions between `object_uri` and `etag_or_snapshot`.
    pub fn digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update((self.object_uri.len() as u64).to_le_bytes());
        hasher.update(self.object_uri.as_bytes());
        hasher.update((self.etag_or_snapshot.len() as u64).to_le_bytes());
        hasher.update(self.etag_or_snapshot.as_bytes());
        hasher.update(self.offset.to_le_bytes());
        hasher.update(self.length.to_le_bytes());
        hex::encode(hasher.finalize())
    }
}

/// Validate `[range_offset, range_offset + range_length)` against chunking limits
/// and return `Some((start_block, last_block, count))`, or `None` when `range_length == 0`.
pub(crate) fn range_chunk_bounds(
    object_uri: &str,
    etag_or_snapshot: &str,
    range_offset: u64,
    range_length: u64,
    block_size: u64,
) -> BoltResult<Option<(u64, u64, u64)>> {
    if block_size == 0 {
        return Err(BoltError::InvalidArgument(
            "block_size must be greater than zero".to_string(),
        ));
    }
    if range_length == 0 {
        return Ok(None);
    }
    let end = range_offset.checked_add(range_length).ok_or_else(|| {
        BoltError::InvalidArgument("range_offset + range_length overflows u64".to_string())
    })?;

    let start_block = (range_offset / block_size) * block_size;
    let last_block = ((end - 1) / block_size) * block_size;

    let count = ((last_block - start_block) / block_size) + 1;
    if count > MAX_RANGE_CHUNKS {
        return Err(BoltError::InvalidArgument(format!(
            "requested range produces {count} chunks (max {MAX_RANGE_CHUNKS})"
        )));
    }
    let per_key_bytes = (object_uri.len() as u64)
        .saturating_add(etag_or_snapshot.len() as u64)
        .saturating_add(64);
    if count.saturating_mul(per_key_bytes) > MAX_RANGE_METADATA_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "requested range metadata size ({count} chunks x {per_key_bytes}B) exceeds limit {MAX_RANGE_METADATA_BYTES}B"
        )));
    }
    Ok(Some((start_block, last_block, count)))
}

/// Partition `[range_offset, range_offset + range_length)` into aligned
/// [`CacheBlockKey`]s of size `block_size` covering the full requested range.
pub fn chunk_keys_for_range(
    object_uri: &str,
    etag_or_snapshot: &str,
    range_offset: u64,
    range_length: u64,
    block_size: u64,
) -> BoltResult<Vec<CacheBlockKey>> {
    let Some((start_block, last_block, count)) = range_chunk_bounds(
        object_uri,
        etag_or_snapshot,
        range_offset,
        range_length,
        block_size,
    )?
    else {
        return Ok(Vec::new());
    };
    let mut keys = Vec::with_capacity(count as usize);

    let mut offset = start_block;
    loop {
        keys.push(CacheBlockKey::new(
            object_uri,
            etag_or_snapshot,
            offset,
            block_size,
        ));
        if offset == last_block {
            break;
        }
        offset += block_size;
    }
    Ok(keys)
}
