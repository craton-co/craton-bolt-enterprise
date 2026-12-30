// SPDX-License-Identifier: Apache-2.0

//! Error types shared across the Apache-2.0 core SPI and enterprise crates.

use thiserror::Error;

/// Unified error type returned by SPI hooks and enterprise runtime components.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum BoltError {
    #[error("device context mismatch: expected {expected:?}, got {actual:?}")]
    ContextMismatch {
        expected: crate::device::DeviceContextId,
        actual: crate::device::DeviceContextId,
    },

    #[error("out of memory on device {device}: requested {requested} bytes, available {available} bytes")]
    OutOfMemory {
        device: u32,
        requested: usize,
        available: usize,
    },

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("permission denied: {0}")]
    PermissionDenied(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error("timeout: {0}")]
    Timeout(String),

    #[error("hardware fault on device {device}: {message}")]
    HardwareFault { device: u32, message: String },

    #[error("security policy violation: {0}")]
    SecurityViolation(String),

    /// Retained for pre-1.0 compatibility; may move or consolidate before 1.0.
    #[error("license error: {0}")]
    LicenseError(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error("internal error: {0}")]
    Internal(String),
}

/// Convenience result alias for Bolt operations.
pub type BoltResult<T> = Result<T, BoltError>;
