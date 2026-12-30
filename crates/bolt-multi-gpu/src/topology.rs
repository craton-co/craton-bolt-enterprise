// SPDX-License-Identifier: BUSL-1.1

//! Intra-node multi-GPU interconnect topology discovery and P2P token matrix.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bolt_core_spi::{BoltError, BoltResult, DeviceContext, DeviceId, PeerAccessibleToken};
use serde::{Deserialize, Serialize};
use tracing::debug;

/// Interconnect transport class connecting two local GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InterconnectKind {
    /// NVSwitch full-mesh fabric (all-to-all non-blocking bandwidth).
    NvSwitch,
    /// Direct point-to-point NVLink lanes.
    NvLink,
    /// PCIe Gen4/Gen5 peer-to-peer DMA.
    PcieP2P,
    /// No direct P2P; transfers bounce through pinned host memory.
    HostBounce,
}

impl InterconnectKind {
    /// Nominal unidirectional bandwidth used when hardware telemetry is absent.
    pub fn default_bandwidth_gbps(self) -> f64 {
        match self {
            Self::NvSwitch => 900.0,
            Self::NvLink => 450.0,
            Self::PcieP2P => 64.0,
            Self::HostBounce => 32.0,
        }
    }

    /// Returns `true` if direct GPU-to-GPU peer access is supported.
    pub fn is_p2p(self) -> bool {
        !matches!(self, Self::HostBounce)
    }
}

/// Directed edge authorizing views on `src` to be read on `dst`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopologyEdge {
    pub src: DeviceId,
    pub dst: DeviceId,
    pub kind: InterconnectKind,
    pub bandwidth_gbps: f64,
    pub p2p_token: Option<PeerAccessibleToken>,
}

/// Weighted adjacency matrix over local [`DeviceContext`] instances and P2P tokens.
#[derive(Debug)]
pub struct TopologyMatrix {
    devices: Vec<Arc<DeviceContext>>,
    by_id: HashMap<DeviceId, Arc<DeviceContext>>,
    edges: HashMap<(DeviceId, DeviceId), TopologyEdge>,
}

impl TopologyMatrix {
    /// Discover local GPU topology and enable P2P access across distinct pairs.
    ///
    /// In the current host-stub implementation, every distinct device pair is
    /// unconditionally modeled as [`InterconnectKind::NvLink`] (hardware
    /// NVML/CUDA peer probing is not yet gated).
    pub fn discover(devices: Vec<Arc<DeviceContext>>) -> BoltResult<Self> {
        Self::with_interconnect(devices, |_, _| InterconnectKind::NvLink)
    }

    /// Build a topology matrix using a caller-supplied interconnect classifier.
    ///
    /// Pairs classified as [`InterconnectKind::HostBounce`] receive no
    /// [`PeerAccessibleToken`] and must stage transfers through host memory.
    pub fn with_interconnect(
        devices: Vec<Arc<DeviceContext>>,
        kind_for: impl Fn(DeviceId, DeviceId) -> InterconnectKind,
    ) -> BoltResult<Self> {
        if devices.is_empty() {
            return Err(BoltError::InvalidArgument(
                "topology requires at least one device".into(),
            ));
        }

        let mut seen = HashSet::with_capacity(devices.len());
        let mut by_id = HashMap::with_capacity(devices.len());
        for ctx in &devices {
            if !seen.insert(ctx.device()) {
                return Err(BoltError::InvalidArgument(format!(
                    "duplicate device id {:?} in topology",
                    ctx.device()
                )));
            }
            by_id.insert(ctx.device(), Arc::clone(ctx));
        }

        let mut edges = HashMap::with_capacity(
            devices
                .len()
                .saturating_mul(devices.len().saturating_sub(1)),
        );
        for src in &devices {
            for dst in &devices {
                if src.device() == dst.device() {
                    continue;
                }
                let kind = kind_for(src.device(), dst.device());
                let p2p_token = if kind.is_p2p() {
                    Some(PeerAccessibleToken::grant(src, dst)?)
                } else {
                    None
                };
                let edge = TopologyEdge {
                    src: src.device(),
                    dst: dst.device(),
                    kind,
                    bandwidth_gbps: kind.default_bandwidth_gbps(),
                    p2p_token,
                };
                debug!(
                    src = edge.src.0,
                    dst = edge.dst.0,
                    ?kind,
                    p2p = edge.p2p_token.is_some(),
                    "registered topology edge"
                );
                edges.insert((src.device(), dst.device()), edge);
            }
        }

        Ok(Self {
            devices,
            by_id,
            edges,
        })
    }

    pub fn devices(&self) -> &[Arc<DeviceContext>] {
        &self.devices
    }

    pub fn num_gpus(&self) -> usize {
        self.devices.len()
    }

    pub fn context(&self, id: DeviceId) -> Option<&Arc<DeviceContext>> {
        self.by_id.get(&id)
    }

    pub fn edge(&self, src: DeviceId, dst: DeviceId) -> Option<&TopologyEdge> {
        self.edges.get(&(src, dst))
    }

    pub fn peer_token(&self, src: DeviceId, dst: DeviceId) -> Option<&PeerAccessibleToken> {
        self.edges
            .get(&(src, dst))
            .and_then(|e| e.p2p_token.as_ref())
    }

    pub fn has_p2p(&self, src: DeviceId, dst: DeviceId) -> bool {
        self.peer_token(src, dst).is_some()
    }

    pub fn edges(&self) -> impl Iterator<Item = &TopologyEdge> {
        self.edges.values()
    }

    #[cfg(all(test, feature = "cuda-stub"))]
    pub(crate) fn remove_edge(&mut self, src: DeviceId, dst: DeviceId) -> Option<TopologyEdge> {
        self.edges.remove(&(src, dst))
    }
}
