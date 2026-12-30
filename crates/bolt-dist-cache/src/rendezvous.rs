// SPDX-License-Identifier: BUSL-1.1

//! Highest Random Weight (Rendezvous) consistent hashing for cluster block routing.

use std::cmp::Ordering;

use parking_lot::RwLock;

/// Routes `(object_uri, row_group_id)` tasks to cluster nodes using Rendezvous
/// (Highest Random Weight) hashing so node joins/leaves cause minimal remapping.
///
/// Nodes are stored in a sorted contiguous `Vec<(node_id, precomputed_hash)>` so
/// hot-path lookups avoid tree traversal and node-ID re-hashing.
///
/// # Examples
///
/// ```
/// use bolt_dist_cache::RendezvousRouter;
///
/// let router = RendezvousRouter::new(["node-a", "node-b", "node-c"]);
/// let owner = router.select_node("s3://lake/orders.parquet", 0).unwrap();
/// let top2 = router.top_k_nodes("s3://lake/orders.parquet", 0, 2);
/// assert_eq!(top2.len(), 2);
/// assert_eq!(top2[0], owner);
/// ```
#[derive(Debug, Default)]
pub struct RendezvousRouter {
    nodes: RwLock<Vec<(String, u64)>>,
}

impl RendezvousRouter {
    /// Construct a router seeded with the initial set of active node IDs.
    pub fn new<I, S>(nodes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut entries: Vec<(String, u64)> = nodes
            .into_iter()
            .map(|s| {
                let id = s.into();
                let hash = hash_node_id(&id);
                (id, hash)
            })
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        entries.dedup_by(|a, b| a.0 == b.0);
        Self {
            nodes: RwLock::new(entries),
        }
    }

    /// Add an active node ID. Returns `true` if the node was newly inserted.
    pub fn add_node(&self, node_id: impl Into<String>) -> bool {
        let id = node_id.into();
        let mut nodes = self.nodes.write();
        match nodes.binary_search_by(|(existing, _)| existing.as_str().cmp(id.as_str())) {
            Ok(_) => false,
            Err(pos) => {
                let hash = hash_node_id(&id);
                nodes.insert(pos, (id, hash));
                true
            }
        }
    }

    /// Remove a node ID. Returns `true` if the node was present and removed.
    pub fn remove_node(&self, node_id: &str) -> bool {
        let mut nodes = self.nodes.write();
        match nodes.binary_search_by(|(existing, _)| existing.as_str().cmp(node_id)) {
            Ok(pos) => {
                nodes.remove(pos);
                true
            }
            Err(_) => false,
        }
    }

    /// Return a sorted snapshot of active node IDs.
    pub fn nodes(&self) -> Vec<String> {
        self.nodes.read().iter().map(|(id, _)| id.clone()).collect()
    }

    /// Number of currently active nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.read().len()
    }

    /// Select the primary owner node for `(object_uri, row_group_id)` in O(N)
    /// without intermediate allocations.
    pub fn select_node(&self, object_uri: &str, row_group_id: u64) -> Option<String> {
        let obj_hash = hash_object(object_uri, row_group_id);
        let nodes = self.nodes.read();
        nodes
            .iter()
            .max_by_key(|(id, node_hash)| (hrw_score(*node_hash, obj_hash), id.as_str()))
            .map(|(id, _)| id.clone())
    }

    /// Return the top `k` active nodes ordered from highest weight (primary) to lowest,
    /// using zero-alloc fast paths for `k == 1` and small `k <= 8`, and
    /// `select_nth_unstable_by` for larger `k`.
    pub fn top_k_nodes(&self, object_uri: &str, row_group_id: u64, k: usize) -> Vec<String> {
        if k == 0 {
            return Vec::new();
        }
        if k == 1 {
            return self
                .select_node(object_uri, row_group_id)
                .into_iter()
                .collect();
        }
        let obj_hash = hash_object(object_uri, row_group_id);
        let nodes = self.nodes.read();
        if nodes.is_empty() {
            return Vec::new();
        }
        let limit = k.min(nodes.len());
        if limit <= 8 {
            let mut top: [(u64, &str); 8] = [(0, ""); 8];
            let mut count = 0usize;
            for (id, node_hash) in nodes.iter() {
                let cand = (hrw_score(*node_hash, obj_hash), id.as_str());
                if count < limit {
                    let mut pos = count;
                    while pos > 0 && rank_cmp_desc(&cand, &top[pos - 1]) == Ordering::Less {
                        top[pos] = top[pos - 1];
                        pos -= 1;
                    }
                    top[pos] = cand;
                    count += 1;
                } else if rank_cmp_desc(&cand, &top[limit - 1]) == Ordering::Less {
                    let mut pos = limit - 1;
                    while pos > 0 && rank_cmp_desc(&cand, &top[pos - 1]) == Ordering::Less {
                        top[pos] = top[pos - 1];
                        pos -= 1;
                    }
                    top[pos] = cand;
                }
            }
            return top[..count]
                .iter()
                .map(|(_, id)| (*id).to_string())
                .collect();
        }
        let mut scored: Vec<(u64, &str)> = nodes
            .iter()
            .map(|(id, node_hash)| (hrw_score(*node_hash, obj_hash), id.as_str()))
            .collect();
        if limit < scored.len() {
            scored.select_nth_unstable_by(limit, rank_cmp_desc);
            scored.truncate(limit);
        }
        scored.sort_unstable_by(rank_cmp_desc);
        scored.into_iter().map(|(_, id)| id.to_string()).collect()
    }

    /// Return all active nodes ordered from highest weight (primary) to lowest.
    pub fn ranked_nodes(&self, object_uri: &str, row_group_id: u64) -> Vec<String> {
        let obj_hash = hash_object(object_uri, row_group_id);
        let nodes = self.nodes.read();
        let mut scored: Vec<(u64, &str)> = nodes
            .iter()
            .map(|(id, node_hash)| (hrw_score(*node_hash, obj_hash), id.as_str()))
            .collect();
        scored.sort_unstable_by(rank_cmp_desc);
        scored.into_iter().map(|(_, id)| id.to_string()).collect()
    }
}

fn rank_cmp_desc(a: &(u64, &str), b: &(u64, &str)) -> Ordering {
    b.0.cmp(&a.0).then_with(|| b.1.cmp(a.1))
}

pub(crate) fn fnv1a_feed(state: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *state ^= u64::from(b);
        *state = state.wrapping_mul(0x0100_0000_01b3);
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic length-framed FNV-1a + SplitMix64 hash for a node ID (domain tag `0x01`).
fn hash_node_id(node_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed(&mut h, &[0x01]);
    fnv1a_feed(&mut h, &(node_id.len() as u64).to_le_bytes());
    fnv1a_feed(&mut h, node_id.as_bytes());
    splitmix64(h)
}

/// Deterministic length-framed FNV-1a + SplitMix64 hash for `(object_uri, row_group_id)` (domain tag `0x02`).
fn hash_object(object_uri: &str, row_group_id: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_feed(&mut h, &[0x02]);
    fnv1a_feed(&mut h, &(object_uri.len() as u64).to_le_bytes());
    fnv1a_feed(&mut h, object_uri.as_bytes());
    fnv1a_feed(&mut h, &row_group_id.to_le_bytes());
    splitmix64(h)
}

/// Fast deterministic 64-bit HRW score combining pre-hashed node and object keys.
#[inline]
fn hrw_score(node_hash: u64, obj_hash: u64) -> u64 {
    splitmix64(node_hash ^ obj_hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn dedup_add_remove_and_order_independence() {
        let r1 = RendezvousRouter::new(["node-c", "node-a", "node-b", "node-a"]);
        assert_eq!(r1.node_count(), 3);
        assert_eq!(r1.nodes(), vec!["node-a", "node-b", "node-c"]);
        assert!(!r1.add_node("node-b"));
        assert!(r1.add_node("node-d"));
        assert_eq!(r1.node_count(), 4);
        assert!(!r1.remove_node("node-missing"));
        assert!(r1.remove_node("node-d"));
        assert_eq!(r1.nodes(), vec!["node-a", "node-b", "node-c"]);

        let r2 = RendezvousRouter::new(["node-b", "node-c", "node-a"]);
        for rg in 0..100u64 {
            assert_eq!(
                r1.ranked_nodes("s3://lake/table.parquet", rg),
                r2.ranked_nodes("s3://lake/table.parquet", rg)
            );
            assert_eq!(
                r1.select_node("s3://lake/table.parquet", rg),
                r2.select_node("s3://lake/table.parquet", rg)
            );
        }
    }

    #[test]
    fn distribution_uniformity_and_tie_determinism() {
        let node_names: Vec<String> = (0..8).map(|i| format!("node-{i:02}")).collect();
        let router = RendezvousRouter::new(node_names.clone());
        let total = 8_000u64;
        let mut counts: HashMap<String, u64> = HashMap::new();
        for rg in 0..total {
            let owner = router
                .select_node("s3://lake/uniform.parquet", rg)
                .expect("owner");
            *counts.entry(owner).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), node_names.len());
        let expected = total / node_names.len() as u64; // 1000
        for name in &node_names {
            let c = counts[name];
            assert!(
                c > expected * 8 / 10 && c < expected * 12 / 10,
                "node {name} skewed: {c} vs expected {expected}"
            );
        }

        // Exact tie-breaking orders descending by node_id (matching max_by_key).
        let mut tied = [(42u64, "node-a"), (42u64, "node-c"), (42u64, "node-b")];
        tied.sort_unstable_by(rank_cmp_desc);
        assert_eq!(
            tied.map(|(_, id)| id),
            ["node-c", "node-b", "node-a"],
            "score ties must break deterministically in descending node_id order"
        );
    }
}
