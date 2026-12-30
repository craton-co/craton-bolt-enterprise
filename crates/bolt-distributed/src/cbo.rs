// SPDX-License-Identifier: BUSL-1.1

//! Distributed GPU Cost-Based Optimizer (CBO) implementing the 4-term cost model
//! from Section 4.2 Step A.4 of the enterprise architecture blueprint.

use bolt_core_spi::{BoltError, BoltResult, ClusterTopology, ExecutionTier};
use serde::{Deserialize, Serialize};

/// Column-level statistics sourced from `StorageTable` / Iceberg manifests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnStats {
    pub ndv_hll_estimate: u64,
    pub null_fraction: f64,
    pub min_bytes: Vec<u8>,
    pub max_bytes: Vec<u8>,
    pub row_count: u64,
}

impl ColumnStats {
    pub fn new(
        ndv_hll_estimate: u64,
        null_fraction: f64,
        min_bytes: Vec<u8>,
        max_bytes: Vec<u8>,
        row_count: u64,
    ) -> Self {
        Self {
            ndv_hll_estimate,
            null_fraction,
            min_bytes,
            max_bytes,
            row_count,
        }
    }

    /// Validate statistics before feeding them into cost estimation.
    pub fn validate(&self) -> BoltResult<()> {
        if !self.null_fraction.is_finite() || !(0.0..=1.0).contains(&self.null_fraction) {
            return Err(BoltError::InvalidArgument(format!(
                "null_fraction must be in [0.0, 1.0], got {}",
                self.null_fraction
            )));
        }
        Ok(())
    }

    /// Fraction of non-null rows contributing to hash build/probe traffic.
    pub fn non_null_fraction(&self) -> f64 {
        if !self.null_fraction.is_finite() {
            return 1.0;
        }
        1.0 - self.null_fraction.clamp(0.0, 1.0)
    }

    /// Estimated non-null payload size in bytes for `avg_row_bytes` wide rows.
    pub fn estimated_bytes(&self, avg_row_bytes: u64) -> u64 {
        let non_null = self.non_null_fraction();
        if self.row_count == 0 || avg_row_bytes == 0 || non_null == 0.0 {
            return 0;
        }
        if non_null == 1.0 {
            return self.row_count.saturating_mul(avg_row_bytes);
        }
        let raw = (self.row_count as f64) * (avg_row_bytes as f64) * non_null;
        if raw >= u64::MAX as f64 {
            u64::MAX
        } else {
            raw.ceil() as u64
        }
    }
}

/// Hardware bandwidth profile (bytes/second) for the four memory/network tiers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BandwidthProfile {
    pub hbm_bps: f64,
    pub nvlink_bps: f64,
    pub rdma_bps: f64,
    pub pcie_bps: f64,
}

impl Default for BandwidthProfile {
    fn default() -> Self {
        Self {
            hbm_bps: 3_000_000_000_000.0,  // 3.0 TB/s HBM3
            nvlink_bps: 450_000_000_000.0, // 450 GB/s NVLink
            rdma_bps: 50_000_000_000.0,    // 50 GB/s RoCEv2 / InfiniBand
            pcie_bps: 64_000_000_000.0,    // 64 GB/s PCIe Gen5 x16
        }
    }
}

/// Multi-dimensional cost term weights.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CostWeights {
    pub w_vram: f64,
    pub w_nvlink: f64,
    pub w_net: f64,
    pub w_pcie: f64,
}

impl Default for CostWeights {
    fn default() -> Self {
        Self {
            w_vram: 1.0,
            w_nvlink: 1.0,
            w_net: 1.0,
            w_pcie: 1.0,
        }
    }
}

/// Unweighted transfer time components (in seconds) across the 4 hardware tiers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CostVector {
    pub hbm_sec: f64,
    pub nvlink_sec: f64,
    pub rdma_sec: f64,
    pub pcie_sec: f64,
}

impl CostVector {
    /// Weighted scalar cost:
    /// `w_vram * hbm_sec + w_nvlink * nvlink_sec + w_net * rdma_sec + w_pcie * pcie_sec`.
    pub fn total(&self, weights: &CostWeights) -> f64 {
        weighted_term(weights.w_vram, self.hbm_sec)
            + weighted_term(weights.w_nvlink, self.nvlink_sec)
            + weighted_term(weights.w_net, self.rdma_sec)
            + weighted_term(weights.w_pcie, self.pcie_sec)
    }
}

/// Distributed join execution strategy chosen by [`DistributedCbo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JoinStrategy {
    Broadcast,
    HashPartitioned,
    NvLinkShuffle,
    RdmaPartitioned,
    HostHybrid,
}

/// Result of CBO join strategy and execution-tier selection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JoinDecision {
    pub strategy: JoinStrategy,
    pub tier: ExecutionTier,
    pub cost: CostVector,
    pub weighted_cost: f64,
}

/// Default broadcast join build-table cap (512 MiB, per Section 4.2 Step A.1).
pub const DEFAULT_BROADCAST_THRESHOLD_BYTES: u64 = 512 * 1024 * 1024;

/// GPU-aware distributed Cost-Based Optimizer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributedCbo {
    pub weights: CostWeights,
    pub bandwidth: BandwidthProfile,
    pub broadcast_threshold_bytes: u64,
}

impl Default for DistributedCbo {
    fn default() -> Self {
        Self {
            weights: CostWeights::default(),
            bandwidth: BandwidthProfile::default(),
            broadcast_threshold_bytes: DEFAULT_BROADCAST_THRESHOLD_BYTES,
        }
    }
}

impl DistributedCbo {
    pub fn new(weights: CostWeights, bandwidth: BandwidthProfile) -> Self {
        Self {
            weights: sanitize_weights(weights),
            bandwidth,
            broadcast_threshold_bytes: DEFAULT_BROADCAST_THRESHOLD_BYTES,
        }
    }

    pub fn with_broadcast_threshold(mut self, bytes: u64) -> Self {
        self.broadcast_threshold_bytes = bytes;
        self
    }

    /// Compute the exact 4-term cost vector:
    /// `scan/BW_HBM`, `p2p/BW_NVLink`, `shuffle/BW_RDMA`, `spill/BW_PCIe`.
    pub fn cost_vector(
        &self,
        scan_bytes: u64,
        p2p_bytes: u64,
        shuffle_bytes: u64,
        spill_bytes: u64,
    ) -> CostVector {
        self.cost_vector_with_nvlink(
            scan_bytes,
            p2p_bytes,
            shuffle_bytes,
            spill_bytes,
            self.bandwidth.nvlink_bps,
        )
    }

    fn cost_vector_with_nvlink(
        &self,
        scan_bytes: u64,
        p2p_bytes: u64,
        shuffle_bytes: u64,
        spill_bytes: u64,
        nvlink_bps: f64,
    ) -> CostVector {
        CostVector {
            hbm_sec: div_bandwidth(scan_bytes, self.bandwidth.hbm_bps),
            nvlink_sec: div_bandwidth(p2p_bytes, nvlink_bps),
            rdma_sec: div_bandwidth(shuffle_bytes, self.bandwidth.rdma_bps),
            pcie_sec: div_bandwidth(spill_bytes, self.bandwidth.pcie_bps),
        }
    }

    /// Compute the weighted scalar cost:
    /// `w_vram * (scan/BW_HBM) + w_nvlink * (p2p/BW_NVLink) + w_net * (shuffle/BW_RDMA) + w_pcie * (spill/BW_PCIe)`.
    pub fn total_cost(
        &self,
        scan_bytes: u64,
        p2p_bytes: u64,
        shuffle_bytes: u64,
        spill_bytes: u64,
    ) -> f64 {
        self.cost_vector(scan_bytes, p2p_bytes, shuffle_bytes, spill_bytes)
            .total(&self.weights)
    }

    /// Choose the lowest-cost [`JoinStrategy`] and [`ExecutionTier`] for the given
    /// table statistics and cluster topology.
    ///
    /// When the cluster has no GPUs or all GPU nodes report `0` bytes of VRAM
    /// (`total_vram == 0`), returns [`JoinStrategy::HostHybrid`] on [`ExecutionTier::Host`].
    pub fn estimate_join(
        &self,
        build: &ColumnStats,
        probe: &ColumnStats,
        avg_row_bytes: u64,
        cluster: &ClusterTopology,
    ) -> JoinDecision {
        self.estimate_join_with_row_widths(build, avg_row_bytes, probe, avg_row_bytes, cluster)
    }

    /// Choose the lowest-cost [`JoinStrategy`] and [`ExecutionTier`] when build and
    /// probe relations have different average row widths.
    ///
    /// When the cluster has no GPUs or all GPU nodes report `0` bytes of VRAM
    /// (`total_vram == 0`), returns [`JoinStrategy::HostHybrid`] on [`ExecutionTier::Host`].
    pub fn estimate_join_with_row_widths(
        &self,
        build: &ColumnStats,
        build_row_bytes: u64,
        probe: &ColumnStats,
        probe_row_bytes: u64,
        cluster: &ClusterTopology,
    ) -> JoinDecision {
        if let Err(e) = build.validate() {
            tracing::warn!(error = %e, "invalid build ColumnStats in CBO join estimate");
        }
        if let Err(e) = probe.validate() {
            tracing::warn!(error = %e, "invalid probe ColumnStats in CBO join estimate");
        }
        let build_bytes = build.estimated_bytes(build_row_bytes);
        let probe_bytes = probe.estimated_bytes(probe_row_bytes);
        let scan_bytes = build_bytes.saturating_add(probe_bytes);

        let gpu_nodes: Vec<_> = cluster
            .nodes
            .iter()
            .filter(|n| !n.gpus.is_empty())
            .collect();
        let gpu_node_count = gpu_nodes.len() as u64;
        let total_gpus: u64 = gpu_nodes.iter().map(|n| n.gpus.len() as u64).sum();
        let total_vram: u64 = gpu_nodes
            .iter()
            .map(|n| n.vram_bytes_per_gpu.saturating_mul(n.gpus.len() as u64))
            .fold(0u64, u64::saturating_add);
        let min_gpu_vram = gpu_nodes
            .iter()
            .map(|n| n.vram_bytes_per_gpu)
            .min()
            .unwrap_or(0);

        // No GPUs or VRAM available: host fallback via PCIe/system memory.
        if total_gpus == 0 || total_vram == 0 {
            let cost = self.cost_vector(0, 0, 0, scan_bytes);
            return JoinDecision {
                strategy: JoinStrategy::HostHybrid,
                tier: ExecutionTier::Host,
                weighted_cost: cost.total(&self.weights),
                cost,
            };
        }

        let spill_bytes = scan_bytes.saturating_sub(total_vram);
        let zero_vram_nodes = gpu_nodes
            .iter()
            .filter(|n| n.vram_bytes_per_gpu == 0)
            .count() as u64;
        let zero_vram_spill = if zero_vram_nodes > 0 && scan_bytes > 0 {
            scale_fraction_u64(scan_bytes, zero_vram_nodes, gpu_node_count).max(1)
        } else {
            0
        };
        let all_rdma = gpu_node_count > 1 && gpu_nodes.iter().all(|n| n.rdma_capable);
        let has_nvlink = gpu_nodes
            .iter()
            .any(|n| is_valid_nvlink_gbps(n.nvlink_bandwidth_gbps))
            && gpu_nodes
                .iter()
                .filter(|n| n.gpus.len() > 1)
                .all(|n| is_valid_nvlink_gbps(n.nvlink_bandwidth_gbps));
        let effective_nvlink_bps = gpu_nodes
            .iter()
            .filter(|n| n.gpus.len() > 1)
            .map(|n| n.nvlink_bandwidth_gbps)
            .filter(|&bw| is_valid_nvlink_gbps(bw))
            .reduce(f64::min)
            .map(|gbps| gbps * 1_000_000_000.0)
            .unwrap_or(self.bandwidth.nvlink_bps);

        // Detect extreme join-key skew (single distinct key) where hash partitioning cannot spread rows.
        // Uses `== 1` (not `<= 1`) because `ndv_hll_estimate == 0` denotes missing/uncollected HLL stats
        // or an empty/all-null column; `*_bytes > 0` prevents zero-byte sides from inflating shuffle.
        let extreme_skew = (build_bytes > 0 && build.ndv_hll_estimate == 1 && build.row_count > 1)
            || (probe_bytes > 0 && probe.ndv_hll_estimate == 1 && probe.row_count > 1);

        let mut best: Option<JoinDecision> = None;
        let mut consider = |strategy: JoinStrategy, tier: ExecutionTier, cost: CostVector| {
            let weighted_cost = cost.total(&self.weights);
            if best.is_none_or(|b| weighted_cost < b.weighted_cost) {
                best = Some(JoinDecision {
                    strategy,
                    tier,
                    cost,
                    weighted_cost,
                });
            }
        };

        // 0. Local single-node GPU hash join (single-GPU or multi-GPU without NVLink).
        // Always competes on cost so medium/large non-NVLink joins stay on GPU instead of HostHybrid.
        if gpu_node_count == 1 && (total_gpus == 1 || !has_nvlink) {
            let pcie_shuffle = if total_gpus > 1 {
                if extreme_skew {
                    scan_bytes
                } else {
                    scale_fraction_u64(scan_bytes, total_gpus - 1, total_gpus)
                }
            } else {
                0
            };
            let tier = if spill_bytes > 0 {
                ExecutionTier::GpuOutOfCore
            } else {
                ExecutionTier::Gpu
            };
            let cost = self.cost_vector_with_nvlink(
                scan_bytes,
                0,
                0,
                pcie_shuffle.saturating_add(spill_bytes),
                effective_nvlink_bps,
            );
            let strategy = if total_gpus > 1 {
                JoinStrategy::HashPartitioned
            } else {
                JoinStrategy::Broadcast
            };
            consider(strategy, tier, cost);
        }

        // 1. Broadcast Join: build relation fits threshold and per-GPU VRAM.
        if build_bytes <= self.broadcast_threshold_bytes && build_bytes <= min_gpu_vram {
            let remote_nodes = gpu_node_count.saturating_sub(1);
            let local_peers = total_gpus.saturating_sub(gpu_node_count);
            let bcast_vram_footprint = build_bytes
                .saturating_mul(total_gpus)
                .saturating_add(probe_bytes);
            let bcast_vram_spill = bcast_vram_footprint
                .saturating_sub(total_vram)
                .max(zero_vram_spill);
            let shuffle_bytes = if all_rdma {
                build_bytes.saturating_mul(remote_nodes)
            } else {
                0
            };
            let p2p_bytes = if has_nvlink {
                build_bytes.saturating_mul(local_peers)
            } else {
                0
            };
            let mut bcast_pcie = bcast_vram_spill;
            if gpu_node_count > 1 && !all_rdma {
                bcast_pcie = bcast_pcie.saturating_add(build_bytes.saturating_mul(remote_nodes));
            }
            if !has_nvlink && local_peers > 0 {
                // Single-node multi-GPU without NVLink broadcasts over PCIe.
                bcast_pcie = bcast_pcie.saturating_add(build_bytes.saturating_mul(local_peers));
            }
            let tier = if gpu_node_count > 1 && !all_rdma {
                ExecutionTier::Hybrid
            } else if bcast_vram_spill > 0 {
                ExecutionTier::GpuOutOfCore
            } else if gpu_node_count > 1 {
                ExecutionTier::GpuDistributed
            } else {
                ExecutionTier::Gpu
            };
            let cost = self.cost_vector_with_nvlink(
                scan_bytes,
                p2p_bytes,
                shuffle_bytes,
                bcast_pcie,
                effective_nvlink_bps,
            );
            consider(JoinStrategy::Broadcast, tier, cost);
        }

        // 2. Intra-node NVLink P2P Shuffle Join.
        if gpu_node_count == 1 && total_gpus > 1 && has_nvlink {
            let p2p_bytes = if extreme_skew {
                scan_bytes
            } else {
                scale_fraction_u64(scan_bytes, total_gpus - 1, total_gpus)
            };
            let tier = if spill_bytes > 0 {
                ExecutionTier::GpuOutOfCore
            } else {
                ExecutionTier::Gpu
            };
            let cost = self.cost_vector_with_nvlink(
                scan_bytes,
                p2p_bytes,
                0,
                spill_bytes,
                effective_nvlink_bps,
            );
            consider(JoinStrategy::NvLinkShuffle, tier, cost);
        }

        // 3. Inter-node RDMA Partitioned Join.
        if all_rdma {
            let total_gpus_sq = (total_gpus as u128).saturating_mul(total_gpus as u128);
            let inter_weight: u128 = gpu_nodes
                .iter()
                .map(|n| {
                    let g = n.gpus.len() as u128;
                    g.saturating_mul((total_gpus as u128).saturating_sub(g))
                })
                .fold(0u128, u128::saturating_add);
            let shuffle_bytes = if extreme_skew {
                scan_bytes
            } else {
                scale_fraction_u128(scan_bytes, inter_weight, total_gpus_sq)
            };
            let intra_weight: u128 = gpu_nodes
                .iter()
                .map(|n| {
                    let g = n.gpus.len() as u128;
                    g.saturating_mul(g.saturating_sub(1))
                })
                .fold(0u128, u128::saturating_add);
            let intra_bytes = if intra_weight > 0 {
                if extreme_skew {
                    scan_bytes
                } else {
                    scale_fraction_u128(scan_bytes, intra_weight, total_gpus_sq)
                }
            } else {
                0
            };
            let (p2p_bytes, intra_pcie_bytes) = if has_nvlink {
                (intra_bytes, 0)
            } else {
                (0, intra_bytes)
            };
            let rdma_spill = spill_bytes.max(zero_vram_spill);
            let tier = if rdma_spill > 0 {
                ExecutionTier::GpuOutOfCore
            } else {
                ExecutionTier::GpuDistributed
            };
            let cost = self.cost_vector_with_nvlink(
                scan_bytes,
                p2p_bytes,
                shuffle_bytes,
                rdma_spill.saturating_add(intra_pcie_bytes),
                effective_nvlink_bps,
            );
            consider(JoinStrategy::RdmaPartitioned, tier, cost);
        }

        // 4. Always-available HostHybrid fallback (used when multi-node lacks RDMA
        // or no GPU P2P path is cheaper). Host CPU execution incurs a ~2x
        // memory-bandwidth penalty compared with GPU HBM/NVMe spill.
        // Scale in f64 so `scan_bytes == u64::MAX` never saturates downward below NvLinkShuffle.
        let mut fallback_cost = self.cost_vector(scan_bytes, 0, 0, scan_bytes);
        fallback_cost.pcie_sec *= 2.0;
        consider(
            JoinStrategy::HostHybrid,
            ExecutionTier::Hybrid,
            fallback_cost,
        );

        best.unwrap_or(JoinDecision {
            strategy: JoinStrategy::HostHybrid,
            tier: ExecutionTier::Hybrid,
            cost: fallback_cost,
            weighted_cost: fallback_cost.total(&self.weights),
        })
    }
}

fn is_valid_nvlink_gbps(gbps: f64) -> bool {
    let bps = gbps * 1_000_000_000.0;
    bps.is_finite() && bps > 0.0
}

fn sanitize_weight(w: f64) -> f64 {
    if w.is_finite() && w >= 0.0 {
        w
    } else {
        0.0
    }
}

fn sanitize_weights(weights: CostWeights) -> CostWeights {
    CostWeights {
        w_vram: sanitize_weight(weights.w_vram),
        w_nvlink: sanitize_weight(weights.w_nvlink),
        w_net: sanitize_weight(weights.w_net),
        w_pcie: sanitize_weight(weights.w_pcie),
    }
}

fn weighted_term(weight: f64, sec: f64) -> f64 {
    let w = sanitize_weight(weight);
    if w == 0.0 || sec == 0.0 {
        0.0
    } else if sec.is_nan() || sec < 0.0 {
        f64::INFINITY
    } else {
        w * sec
    }
}

pub(crate) fn scale_fraction_u64(bytes: u64, num: u64, denom: u64) -> u64 {
    scale_fraction_u128(bytes, num as u128, denom as u128)
}

fn scale_fraction_u128(bytes: u64, num: u128, denom: u128) -> u64 {
    if denom == 0 || bytes == 0 || num == 0 {
        return 0;
    }
    let b = bytes as u128;
    match b.checked_mul(num) {
        Some(prod) => (prod / denom).min(u64::MAX as u128) as u64,
        None => ((b as f64) * (num as f64 / denom as f64)).min(u64::MAX as f64) as u64,
    }
}

fn div_bandwidth(bytes: u64, bw_bps: f64) -> f64 {
    if bytes == 0 {
        0.0
    } else if !bw_bps.is_finite() || bw_bps <= 0.0 {
        f64::INFINITY
    } else {
        bytes as f64 / bw_bps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimated_bytes_exact_above_2_pow_53_when_non_null() {
        let rows = (1u64 << 53) + 1;
        let stats = ColumnStats::new(1, 0.0, vec![], vec![], rows);
        assert_eq!(stats.estimated_bytes(1), rows);
    }

    #[test]
    fn rdma_partitioned_inter_and_intra_bytes_consistent_on_asymmetric_nodes() {
        use bolt_core_spi::{DeviceId, NodeInfo};
        let cbo = DistributedCbo::default();
        // Force RDMA partitioned by making build huge relative to broadcast, both nodes RDMA.
        let build = ColumnStats::new(1_000_000, 0.0, vec![], vec![], 10_000_000);
        let probe = ColumnStats::new(1_000_000, 0.0, vec![], vec![], 10_000_000);
        let scan_bytes = build.estimated_bytes(8) + probe.estimated_bytes(8);

        // Node 0: 3 GPUs, Node 1: 1 GPU -> total_gpus = 4, total_gpus^2 = 16.
        // inter_weight = 3*(4-3) + 1*(4-1) = 6 -> 6/16 of scan_bytes.
        // intra_weight = 3*2 + 1*0 = 6 -> 6/16 of scan_bytes.
        let asym_cluster = ClusterTopology {
            nodes: vec![
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0), DeviceId(1), DeviceId(2)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                NodeInfo {
                    node_id: "w2".into(),
                    endpoint: "grpc://w2:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
            ],
        };
        let decision = cbo.estimate_join_with_row_widths(&build, 8, &probe, 8, &asym_cluster);
        assert_eq!(decision.strategy, JoinStrategy::RdmaPartitioned);
        let expected_inter = scale_fraction_u128(scan_bytes, 6, 16);
        let expected_intra = scale_fraction_u128(scan_bytes, 6, 16);
        let expected_cost = cbo.cost_vector(scan_bytes, expected_intra, expected_inter, 0);
        assert!(
            (decision.cost.rdma_sec - expected_cost.rdma_sec).abs() <= 1e-12,
            "rdma_sec mismatch: {} vs {}",
            decision.cost.rdma_sec,
            expected_cost.rdma_sec
        );
        assert!(
            (decision.cost.nvlink_sec - expected_cost.nvlink_sec).abs() <= 1e-12,
            "nvlink_sec mismatch: {} vs {}",
            decision.cost.nvlink_sec,
            expected_cost.nvlink_sec
        );
        // On homogeneous nodes (2x2 GPUs), inter_weight = 2*2+2*2 = 8 -> 8/16 = 1/2 = (N-1)/N.
        let hom_cluster = ClusterTopology {
            nodes: vec![
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0), DeviceId(1)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                NodeInfo {
                    node_id: "w2".into(),
                    endpoint: "grpc://w2:50051".into(),
                    gpus: vec![DeviceId(0), DeviceId(1)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
            ],
        };
        let hom_decision = cbo.estimate_join_with_row_widths(&build, 8, &probe, 8, &hom_cluster);
        assert_eq!(hom_decision.strategy, JoinStrategy::RdmaPartitioned);
        let expected_hom_rdma = cbo
            .cost_vector(0, 0, scale_fraction_u64(scan_bytes, 1, 2), 0)
            .rdma_sec;
        assert!((hom_decision.cost.rdma_sec - expected_hom_rdma).abs() <= 1e-12);
    }
}
