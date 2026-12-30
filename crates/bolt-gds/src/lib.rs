// SPDX-License-Identifier: BUSL-1.1

//! NVIDIA GPUDirect Storage (`libcufile`) abstraction, CUDA-Oxide async read
//! guards, and Parquet page decompression pipeline for Craton Bolt Enterprise.

pub mod driver;
pub mod file;
pub mod parquet_decode;

pub use driver::{BufferedHostBackend, CuFileBackend, CuFileDriver, CuFileDriverKind};
pub use file::{
    gds_read_async, GdsDirectStorage, GdsFile, GdsReadGuard, GdsReadRange, GDS_PAGE_SIZE,
};
pub use parquet_decode::{
    decode_bool_page, decode_byte_stream_split_f64, decode_byte_stream_split_i64,
    decode_delta_binary_packed_i32, decode_delta_binary_packed_i64, decode_f64_page,
    decode_i32_page, decode_nullable_column, decode_page_to_i64, decode_validity_bitmap,
    CompressedPage, DecodedColumn, PageCompression, ValidityBitmap,
};
