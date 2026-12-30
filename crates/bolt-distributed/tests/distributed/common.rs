// SPDX-License-Identifier: BUSL-1.1

use bolt_core_spi::{DeviceId, NodeInfo};
use bolt_distributed::ColumnStats;

pub(crate) fn node(id: &str, gpus: usize, vram_gb: u64, rdma: bool, nvlink_gbps: f64) -> NodeInfo {
    NodeInfo {
        node_id: id.to_string(),
        endpoint: format!("grpc://{id}:50051"),
        gpus: (0..gpus).map(|i| DeviceId(i as u32)).collect(),
        vram_bytes_per_gpu: vram_gb * 1024 * 1024 * 1024,
        rdma_capable: rdma,
        nvlink_bandwidth_gbps: nvlink_gbps,
    }
}

pub(crate) fn stats(rows: u64, ndv: u64, null_fraction: f64) -> ColumnStats {
    ColumnStats::new(ndv, null_fraction, vec![0u8; 4], vec![255u8; 4], rows)
}
