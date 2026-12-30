// SPDX-License-Identifier: BUSL-1.1

//! Parquet column-page decompression pipeline abstraction for GDS reads.

use bolt_core_spi::{BoltError, BoltResult};

#[cfg(target_arch = "x86")]
use std::arch::x86 as simd_x86;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as simd_x86;

#[inline]
fn has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Upper bound on values per Parquet page (1M i64 values = 8 MiB) to prevent untrusted OOM aborts.
const MAX_PAGE_VALUES: usize = 1024 * 1024;
/// Cap on initial `Vec::with_capacity` pre-allocation before payload validation.
const INITIAL_ALLOC_CAP: usize = 65_536;

/// Compression / encoding scheme applied to a Parquet column page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageCompression {
    Uncompressed,
    Snappy,
    Zstd,
    RleDictionary,
}

/// Raw Parquet page bytes paired with optional dictionary values.
#[derive(Debug, Clone)]
pub struct CompressedPage {
    pub compression: PageCompression,
    pub num_values: usize,
    pub data: Vec<u8>,
    pub dictionary: Option<Vec<i64>>,
}

/// Packed LSB-first validity bitmap (1 bit per row; unused trailing bits are masked to zero).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidityBitmap {
    bytes: Vec<u8>,
    len: usize,
}

impl ValidityBitmap {
    /// Validate and wrap an LSB-first bit-packed validity bitmap for `num_values` rows.
    /// Unused padding bits in the final byte are masked off so equality is canonical.
    pub fn from_packed(bytes: &[u8], num_values: usize) -> BoltResult<Self> {
        validate_num_values(num_values)?;
        let expected_bytes = num_values.div_ceil(8);
        if bytes.len() != expected_bytes {
            return Err(BoltError::InvalidArgument(format!(
                "expected {expected_bytes} bytes for {num_values}-value validity bitmap, got {}",
                bytes.len()
            )));
        }
        let mut owned = bytes.to_vec();
        let rem_bits = num_values % 8;
        if rem_bits > 0 {
            if let Some(last) = owned.last_mut() {
                *last &= (1u8 << rem_bits) - 1;
            }
        }
        Ok(Self {
            bytes: owned,
            len: num_values,
        })
    }

    /// Pack a slice of row validity booleans into a compact LSB-first bitmap.
    pub fn from_bools(bools: &[bool]) -> Self {
        let mut bytes = vec![0u8; bools.len().div_ceil(8)];
        for (i, &valid) in bools.iter().enumerate() {
            if valid {
                bytes[i >> 3] |= 1u8 << (i & 7);
            }
        }
        Self {
            bytes,
            len: bools.len(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_valid(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        (self.bytes[idx >> 3] >> (idx & 7)) & 1 != 0
    }

    /// Count valid (non-null) rows via byte popcount (trailing padding bits are always zero).
    pub fn count_valid(&self) -> usize {
        self.bytes.iter().map(|b| b.count_ones() as usize).sum()
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = bool> + '_ {
        (0..self.len).map(|i| (self.bytes[i >> 3] >> (i & 7)) & 1 != 0)
    }

    pub fn to_bool_vec(&self) -> Vec<bool> {
        self.iter().collect()
    }
}

/// Decoded typed Parquet column page with optional packed nullability validity bitmap.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedColumn<T> {
    pub values: Vec<T>,
    pub validity: Option<ValidityBitmap>,
}

/// Decode an LSB-first bit-packed Parquet/Arrow validity bitmap into `num_values` booleans.
pub fn decode_validity_bitmap(bytes: &[u8], num_values: usize) -> BoltResult<Vec<bool>> {
    Ok(ValidityBitmap::from_packed(bytes, num_values)?.to_bool_vec())
}

fn zstd_unsupported() -> BoltError {
    BoltError::Unsupported("Zstd Parquet page decompression requires zstd or nvCOMP backend".into())
}

/// Decode a nullable column of `num_values` rows from a page that, as Parquet requires,
/// stores only the non-null values.
///
/// `decode` receives the stored value count (set bits of `validity_bitmap`, or `num_values`
/// without a bitmap) and may wrap any decoder of this module. Null rows get `T::default()`
/// and stay marked `false` in [`DecodedColumn::validity`]. Bitmap padding bits are ignored.
///
/// # Examples
///
/// ```
/// use bolt_gds::{decode_byte_stream_split_i64, decode_nullable_column, ValidityBitmap};
///
/// // Rows: 7, null, 7.
/// let page = [7i64.to_le_bytes(), 7i64.to_le_bytes()];
/// let split: Vec<u8> = (0..8).flat_map(|b| page.map(|v| v[b])).collect();
/// let col = decode_nullable_column(3, Some(&[0b101]), |stored| {
///     decode_byte_stream_split_i64(&split, stored)
/// })
/// .unwrap();
/// assert_eq!(col.values, vec![7, 0, 7]);
/// assert_eq!(col.validity, Some(ValidityBitmap::from_bools(&[true, false, true])));
/// ```
pub fn decode_nullable_column<T: Copy + Default>(
    num_values: usize,
    validity_bitmap: Option<&[u8]>,
    decode: impl FnOnce(usize) -> BoltResult<Vec<T>>,
) -> BoltResult<DecodedColumn<T>> {
    validate_num_values(num_values)?;
    let Some(bitmap) = validity_bitmap else {
        let values = decode(num_values)?;
        if values.len() != num_values {
            return Err(BoltError::InvalidArgument(format!(
                "page decoded to {} values, expected {num_values} values",
                values.len()
            )));
        }
        return Ok(DecodedColumn {
            values,
            validity: None,
        });
    };
    let validity = ValidityBitmap::from_packed(bitmap, num_values)?;
    let stored = validity.count_valid();
    let dense = decode(stored)?;
    if dense.len() != stored {
        return Err(BoltError::InvalidArgument(format!(
            "page decoded to {} values, expected {stored} non-null values",
            dense.len()
        )));
    }
    let values = if stored == num_values {
        dense
    } else {
        let mut dense = dense.into_iter();
        validity
            .iter()
            .map(|valid| if valid { dense.next() } else { None }.unwrap_or_default())
            .collect()
    };
    Ok(DecodedColumn {
        values,
        validity: Some(validity),
    })
}

/// Private sealed trait for fixed-width primitives whose every little-endian bit
/// pattern is valid (`f64`, `i32`, and `i64`).
trait LePrimitive: Copy {
    const NAME: &'static str;
    #[cfg(not(target_endian = "little"))]
    fn from_le_slice(bytes: &[u8]) -> Self;
}

impl LePrimitive for f64 {
    const NAME: &'static str = "f64";
    #[cfg(not(target_endian = "little"))]
    fn from_le_slice(bytes: &[u8]) -> Self {
        f64::from_le_bytes(bytes.try_into().expect("8-byte f64 chunk"))
    }
}

impl LePrimitive for i32 {
    const NAME: &'static str = "i32";
    #[cfg(not(target_endian = "little"))]
    fn from_le_slice(bytes: &[u8]) -> Self {
        i32::from_le_bytes(bytes.try_into().expect("4-byte i32 chunk"))
    }
}

impl LePrimitive for i64 {
    const NAME: &'static str = "i64";
    #[cfg(not(target_endian = "little"))]
    fn from_le_slice(bytes: &[u8]) -> Self {
        i64::from_le_bytes(bytes.try_into().expect("8-byte i64 chunk"))
    }
}

/// Decode `stored` fixed-width values from a Plain, `Snappy`, or `RleDictionary` page body.
fn decode_fixed_width<T: LePrimitive>(
    compression: PageCompression,
    data: &[u8],
    stored: usize,
    dictionary: Option<&[T]>,
) -> BoltResult<Vec<T>> {
    match compression {
        PageCompression::Zstd => Err(zstd_unsupported()),
        PageCompression::Uncompressed => decode_le_values(data, stored),
        PageCompression::Snappy => decode_snappy_le(data, stored),
        PageCompression::RleDictionary => {
            let dict = dictionary.ok_or_else(|| {
                BoltError::InvalidArgument(format!(
                    "missing dictionary for {} RleDictionary page",
                    T::NAME
                ))
            })?;
            decode_rle_dictionary(data, dict, stored)
        }
    }
}

/// Decode a Parquet `f64` column page (Plain/`Uncompressed`, `Snappy`, or `RleDictionary`)
/// with an optional LSB-first validity bitmap (see [`decode_nullable_column`]).
pub fn decode_f64_page(
    compression: PageCompression,
    data: &[u8],
    num_values: usize,
    dictionary: Option<&[f64]>,
    validity_bitmap: Option<&[u8]>,
) -> BoltResult<DecodedColumn<f64>> {
    reject_unsupported(compression, num_values)?;
    decode_nullable_column(num_values, validity_bitmap, |stored| {
        decode_fixed_width(compression, data, stored, dictionary)
    })
}

/// Decode a Parquet `i32` column page (Plain/`Uncompressed`, `Snappy`, or `RleDictionary`)
/// with an optional LSB-first validity bitmap (see [`decode_nullable_column`]).
pub fn decode_i32_page(
    compression: PageCompression,
    data: &[u8],
    num_values: usize,
    dictionary: Option<&[i32]>,
    validity_bitmap: Option<&[u8]>,
) -> BoltResult<DecodedColumn<i32>> {
    reject_unsupported(compression, num_values)?;
    decode_nullable_column(num_values, validity_bitmap, |stored| {
        decode_fixed_width(compression, data, stored, dictionary)
    })
}

/// Decode a Parquet `bool` column page (Plain/`Uncompressed` LSB-first bit-packed,
/// `Snappy`-compressed bit-packed, or `RleDictionary` over `[false, true]`) with an
/// optional LSB-first validity bitmap (see [`decode_nullable_column`]).
pub fn decode_bool_page(
    compression: PageCompression,
    data: &[u8],
    num_values: usize,
    validity_bitmap: Option<&[u8]>,
) -> BoltResult<DecodedColumn<bool>> {
    reject_unsupported(compression, num_values)?;
    decode_nullable_column(num_values, validity_bitmap, |stored| match compression {
        PageCompression::Zstd => Err(zstd_unsupported()),
        PageCompression::Uncompressed => decode_validity_bitmap(data, stored),
        PageCompression::Snappy => {
            decode_validity_bitmap(&decode_snappy_page(data, stored.div_ceil(8))?, stored)
        }
        PageCompression::RleDictionary => decode_rle_dictionary(data, &[false, true], stored),
    })
}

/// Report a codec without a backend before looking at any other page input.
fn reject_unsupported(compression: PageCompression, num_values: usize) -> BoltResult<()> {
    validate_num_values(num_values)?;
    if compression == PageCompression::Zstd {
        return Err(zstd_unsupported());
    }
    Ok(())
}

fn validate_num_values(num_values: usize) -> BoltResult<()> {
    if num_values > MAX_PAGE_VALUES {
        return Err(BoltError::InvalidArgument(format!(
            "page num_values {num_values} exceeds limit {MAX_PAGE_VALUES}"
        )));
    }
    Ok(())
}

/// Decode a Parquet page payload into `i64` values.
///
/// Supports `Uncompressed` little-endian `i64`, raw `Snappy` block decoding, and
/// Parquet `RleDictionary` hybrid RLE/bit-packed decoding. `Zstd` returns
/// [`BoltError::Unsupported`] until linked with a Zstd / nvCOMP backend.
///
/// `num_values` counts stored values; for a page with nulls wrap this call in
/// [`decode_nullable_column`].
///
/// # Examples
///
/// ```
/// use bolt_gds::{decode_page_to_i64, CompressedPage, PageCompression};
///
/// let data: Vec<u8> = [10i64, -20, 30]
///     .into_iter()
///     .flat_map(i64::to_le_bytes)
///     .collect();
/// let page = CompressedPage {
///     compression: PageCompression::Uncompressed,
///     num_values: 3,
///     data,
///     dictionary: None,
/// };
/// assert_eq!(decode_page_to_i64(&page).unwrap(), vec![10, -20, 30]);
/// ```
pub fn decode_page_to_i64(page: &CompressedPage) -> BoltResult<Vec<i64>> {
    validate_num_values(page.num_values)?;
    decode_fixed_width(
        page.compression,
        &page.data,
        page.num_values,
        page.dictionary.as_deref(),
    )
}

fn expected_typed_bytes<T>(num_values: usize) -> BoltResult<usize> {
    num_values
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| BoltError::InvalidArgument("page value count overflow".into()))
}

fn decode_le_values<T: LePrimitive>(bytes: &[u8], num_values: usize) -> BoltResult<Vec<T>> {
    let expected = expected_typed_bytes::<T>(num_values)?;
    if bytes.len() != expected {
        return Err(BoltError::InvalidArgument(format!(
            "expected {expected} bytes for {num_values} {} values, got {}",
            T::NAME,
            bytes.len()
        )));
    }
    if num_values == 0 {
        return Ok(Vec::new());
    }
    #[cfg(target_endian = "little")]
    {
        let mut out: Vec<T> = Vec::with_capacity(num_values);
        // SAFETY:
        // - `T: LePrimitive` is sealed to `f64`, `i32`, and `i64`, where every bit pattern is valid.
        // - `bytes.len() == expected == num_values * size_of::<T>()`, so `bytes` is readable for
        //   `expected` bytes and cannot overlap the freshly allocated `out` buffer.
        // - `out` has capacity for `num_values` elements (`expected` bytes), so
        //   `copy_nonoverlapping` handles unaligned `bytes` and initializes all elements before
        //   `set_len(num_values)`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), expected);
            out.set_len(num_values);
        }
        Ok(out)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let width = std::mem::size_of::<T>();
        let mut out: Vec<T> = Vec::with_capacity(num_values);
        for chunk in bytes.chunks_exact(width) {
            out.push(T::from_le_slice(chunk));
        }
        Ok(out)
    }
}

/// Read an unsigned LEB128 varint; accepts non-canonical overlong encodings up to 10 bytes
/// (e.g. `[0x80, 0x00]` for `0`).
fn read_varint(src: &[u8], pos: &mut usize) -> BoltResult<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < src.len() {
        let byte = src[*pos];
        *pos += 1;
        if shift >= 64 || (shift == 63 && byte > 1) {
            return Err(BoltError::InvalidArgument("varint overflow".into()));
        }
        val |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(BoltError::InvalidArgument("truncated varint".into()))
}

fn read_zigzag_varint(src: &[u8], pos: &mut usize) -> BoltResult<i64> {
    let raw = read_varint(src, pos)?;
    Ok(((raw >> 1) as i64) ^ -((raw & 1) as i64))
}

/// Decode a Parquet `DELTA_BINARY_PACKED` `i64` payload into `num_values` values.
///
/// Uses wrapping delta reconstruction per the Parquet specification while enforcing
/// strict header, bit-width, bounds, and truncation checks.
pub fn decode_delta_binary_packed_i64(src: &[u8], num_values: usize) -> BoltResult<Vec<i64>> {
    decode_delta_binary_packed_inner::<i64>(src, num_values)
}

/// Decode a Parquet `DELTA_BINARY_PACKED` `i32` payload into `num_values` values.
pub fn decode_delta_binary_packed_i32(src: &[u8], num_values: usize) -> BoltResult<Vec<i32>> {
    decode_delta_binary_packed_inner::<i32>(src, num_values)
}

trait DeltaInt: Copy {
    const MAX_BIT_WIDTH: u8;
    const TYPE_NAME: &'static str;
    const ZERO: Self;
    fn try_from_i64(v: i64, field: &str) -> BoltResult<Self>;
    fn step(self, min_delta: Self, rel: u64) -> Self;
    fn prefix_sum_rel_u32(
        deltas: &[u32],
        min_delta: Self,
        current: &mut Self,
        dst: &mut [Self],
        use_avx2: bool,
    );
}

impl DeltaInt for i64 {
    const MAX_BIT_WIDTH: u8 = 64;
    const TYPE_NAME: &'static str = "i64";
    const ZERO: Self = 0;

    #[inline]
    fn try_from_i64(v: i64, _field: &str) -> BoltResult<Self> {
        Ok(v)
    }

    #[inline]
    fn step(self, min_delta: Self, rel: u64) -> Self {
        self.wrapping_add(min_delta).wrapping_add(rel as i64)
    }

    #[inline]
    fn prefix_sum_rel_u32(
        deltas: &[u32],
        min_delta: Self,
        current: &mut Self,
        dst: &mut [Self],
        use_avx2: bool,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if use_avx2 && deltas.len() >= 4 {
            // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")` succeeded;
            // `prefix_sum_i64_avx2` processes full 4-lane chunks in bounds and handles any tail.
            unsafe {
                prefix_sum_i64_avx2(deltas, min_delta, current, dst);
            }
            return;
        }
        let _ = use_avx2;
        prefix_sum_i64_scalar(deltas, min_delta, current, dst);
    }
}

impl DeltaInt for i32 {
    const MAX_BIT_WIDTH: u8 = 32;
    const TYPE_NAME: &'static str = "i32";
    const ZERO: Self = 0;

    #[inline]
    fn try_from_i64(v: i64, field: &str) -> BoltResult<Self> {
        i32::try_from(v).map_err(|_| {
            BoltError::InvalidArgument(format!(
                "delta {} {field} {v} out of range",
                Self::TYPE_NAME
            ))
        })
    }

    #[inline]
    fn step(self, min_delta: Self, rel: u64) -> Self {
        self.wrapping_add(min_delta).wrapping_add(rel as i32)
    }

    #[inline]
    fn prefix_sum_rel_u32(
        deltas: &[u32],
        min_delta: Self,
        current: &mut Self,
        dst: &mut [Self],
        use_avx2: bool,
    ) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if use_avx2 && deltas.len() >= 8 {
            // SAFETY: `use_avx2` is only true when `is_x86_feature_detected!("avx2")` succeeded;
            // `prefix_sum_i32_avx2` processes full 8-lane chunks in bounds and handles any tail.
            unsafe {
                prefix_sum_i32_avx2(deltas, min_delta, current, dst);
            }
            return;
        }
        let _ = use_avx2;
        prefix_sum_i32_scalar(deltas, min_delta, current, dst);
    }
}

#[inline]
fn prefix_sum_i32_scalar(deltas: &[u32], min_delta: i32, current: &mut i32, dst: &mut [i32]) {
    debug_assert_eq!(deltas.len(), dst.len());
    let mut cur = *current;
    for (&rel, slot) in deltas.iter().zip(dst.iter_mut()) {
        cur = cur.wrapping_add(min_delta).wrapping_add(rel as i32);
        *slot = cur;
    }
    *current = cur;
}

#[inline]
fn prefix_sum_i64_scalar(deltas: &[u32], min_delta: i64, current: &mut i64, dst: &mut [i64]) {
    debug_assert_eq!(deltas.len(), dst.len());
    let mut cur = *current;
    for (&rel, slot) in deltas.iter().zip(dst.iter_mut()) {
        cur = cur.wrapping_add(min_delta).wrapping_add(i64::from(rel));
        *slot = cur;
    }
    *current = cur;
}

/// AVX2 8-lane `i32` inclusive prefix sum over unpacked `u32` relative deltas.
///
/// # Safety
/// Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn prefix_sum_i32_avx2(deltas: &[u32], min_delta: i32, current: &mut i32, dst: &mut [i32]) {
    let n = deltas.len().min(dst.len());
    let simd_len = n & !7;
    if simd_len > 0 {
        let v_min = simd_x86::_mm256_set1_epi32(min_delta);
        let mut v_carry = simd_x86::_mm256_set1_epi32(*current);
        let src_ptr = deltas.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < simd_len {
            // SAFETY: `i + 8 <= simd_len <= deltas.len()` and `dst.len()`;
            // `_mm256_loadu_si256` / `_mm256_storeu_si256` permit unaligned 32-byte accesses.
            unsafe {
                let rel = simd_x86::_mm256_loadu_si256(src_ptr.add(i).cast::<simd_x86::__m256i>());
                let d = simd_x86::_mm256_add_epi32(rel, v_min);
                // Intra-128-bit-lane inclusive prefix sum.
                let s1 = simd_x86::_mm256_add_epi32(d, simd_x86::_mm256_slli_si256::<4>(d));
                let s2 = simd_x86::_mm256_add_epi32(s1, simd_x86::_mm256_slli_si256::<8>(s1));
                // Broadcast lane 3 (low-lane total) into the upper 128-bit lane, zeroing low lane.
                let lo_sum = simd_x86::_mm256_shuffle_epi32::<0xFF>(s2);
                let lane_carry = simd_x86::_mm256_permute2x128_si256::<0x08>(lo_sum, lo_sum);
                let prefix = simd_x86::_mm256_add_epi32(s2, lane_carry);
                let res = simd_x86::_mm256_add_epi32(prefix, v_carry);
                simd_x86::_mm256_storeu_si256(dst_ptr.add(i).cast::<simd_x86::__m256i>(), res);
                // Broadcast lane 7 of `res` to all 8 lanes as the running carry.
                let hi_bcast = simd_x86::_mm256_shuffle_epi32::<0xFF>(res);
                v_carry = simd_x86::_mm256_permute2x128_si256::<0x11>(hi_bcast, hi_bcast);
            }
            i += 8;
        }
        *current = dst[simd_len - 1];
    }
    if simd_len < n {
        prefix_sum_i32_scalar(
            &deltas[simd_len..n],
            min_delta,
            current,
            &mut dst[simd_len..n],
        );
    }
}

/// AVX2 4-lane `i64` inclusive prefix sum over unpacked `u32` relative deltas.
///
/// # Safety
/// Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn prefix_sum_i64_avx2(deltas: &[u32], min_delta: i64, current: &mut i64, dst: &mut [i64]) {
    let n = deltas.len().min(dst.len());
    let simd_len = n & !3;
    if simd_len > 0 {
        let v_min = simd_x86::_mm256_set1_epi64x(min_delta);
        let mut v_carry = simd_x86::_mm256_set1_epi64x(*current);
        let src_ptr = deltas.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i < simd_len {
            // SAFETY: `i + 4 <= simd_len <= deltas.len()` and `dst.len()`;
            // `_mm_loadu_si128` reads 16 bytes (4 x u32) and `_mm256_storeu_si256` writes 32 bytes (4 x i64),
            // both unaligned-safe.
            unsafe {
                let rel32 = simd_x86::_mm_loadu_si128(src_ptr.add(i).cast::<simd_x86::__m128i>());
                let rel64 = simd_x86::_mm256_cvtepu32_epi64(rel32);
                let d = simd_x86::_mm256_add_epi64(rel64, v_min);
                // Intra-128-bit-lane inclusive prefix sum (2 x i64 per lane).
                let s1 = simd_x86::_mm256_add_epi64(d, simd_x86::_mm256_slli_si256::<8>(d));
                // Duplicate high 64-bit element (dwords 2,3 -> imm 0xEE) within each 128-bit lane.
                let lo_sum = simd_x86::_mm256_shuffle_epi32::<0xEE>(s1);
                let lane_carry = simd_x86::_mm256_permute2x128_si256::<0x08>(lo_sum, lo_sum);
                let prefix = simd_x86::_mm256_add_epi64(s1, lane_carry);
                let res = simd_x86::_mm256_add_epi64(prefix, v_carry);
                simd_x86::_mm256_storeu_si256(dst_ptr.add(i).cast::<simd_x86::__m256i>(), res);
                // Broadcast lane 3 (high 64-bit element of upper 128-bit lane) to all 4 lanes.
                let hi_bcast = simd_x86::_mm256_shuffle_epi32::<0xEE>(res);
                v_carry = simd_x86::_mm256_permute2x128_si256::<0x11>(hi_bcast, hi_bcast);
            }
            i += 4;
        }
        *current = dst[simd_len - 1];
    }
    if simd_len < n {
        prefix_sum_i64_scalar(
            &deltas[simd_len..n],
            min_delta,
            current,
            &mut dst[simd_len..n],
        );
    }
}

/// Unpack 8 LSB-first values of compile-time width `BW` (`1..=8`) from a loaded `u64`.
#[inline(always)]
fn unpack_8_le_u64<const BW: u32>(word: u64, out: &mut [u32; 8]) {
    let mask = (1u64 << BW) - 1;
    out[0] = (word & mask) as u32;
    out[1] = ((word >> BW) & mask) as u32;
    out[2] = ((word >> (BW * 2)) & mask) as u32;
    out[3] = ((word >> (BW * 3)) & mask) as u32;
    out[4] = ((word >> (BW * 4)) & mask) as u32;
    out[5] = ((word >> (BW * 5)) & mask) as u32;
    out[6] = ((word >> (BW * 6)) & mask) as u32;
    out[7] = ((word >> (BW * 7)) & mask) as u32;
}

/// Unpack 8 LSB-first values of compile-time width `BW` (`9..=16`) from a loaded `u128`.
#[inline(always)]
fn unpack_8_le_u128<const BW: u32>(word: u128, out: &mut [u32; 8]) {
    let mask = (1u128 << BW) - 1;
    out[0] = (word & mask) as u32;
    out[1] = ((word >> BW) & mask) as u32;
    out[2] = ((word >> (BW * 2)) & mask) as u32;
    out[3] = ((word >> (BW * 3)) & mask) as u32;
    out[4] = ((word >> (BW * 4)) & mask) as u32;
    out[5] = ((word >> (BW * 5)) & mask) as u32;
    out[6] = ((word >> (BW * 6)) & mask) as u32;
    out[7] = ((word >> (BW * 7)) & mask) as u32;
}

/// Load `len` (`1..=8`) little-endian bytes into a `u64` without zeroing a stack array on `len == 8`.
#[inline(always)]
fn load_le_u64_exact(bytes: &[u8], len: usize) -> u64 {
    if len == 8 {
        u64::from_le_bytes(bytes[..8].try_into().expect("8-byte slice"))
    } else {
        let mut buf = [0u8; 8];
        buf[..len].copy_from_slice(&bytes[..len]);
        u64::from_le_bytes(buf)
    }
}

/// Load `len` (`9..=16`) little-endian bytes into a `u128` without zeroing a stack array on `len == 16`.
#[inline(always)]
fn load_le_u128_exact(bytes: &[u8], len: usize) -> u128 {
    if len == 16 {
        u128::from_le_bytes(bytes[..16].try_into().expect("16-byte slice"))
    } else {
        let mut buf = [0u8; 16];
        buf[..len].copy_from_slice(&bytes[..len]);
        u128::from_le_bytes(buf)
    }
}

/// Unpack 8 LSB-first bit-packed values of width `bit_width` (1..=32) with unrolled
/// register-shift fast paths for widths `1..=16` and direct `u64` windows for `17..=31`.
#[inline]
fn unpack_8_values(bytes: &[u8], bit_width: u8, out: &mut [u32; 8]) {
    debug_assert!((1..=32).contains(&bit_width));
    let bw = usize::from(bit_width);
    debug_assert!(bytes.len() >= bw);
    match bit_width {
        1 => unpack_8_le_u64::<1>(load_le_u64_exact(bytes, 1), out),
        2 => unpack_8_le_u64::<2>(load_le_u64_exact(bytes, 2), out),
        3 => unpack_8_le_u64::<3>(load_le_u64_exact(bytes, 3), out),
        4 => unpack_8_le_u64::<4>(load_le_u64_exact(bytes, 4), out),
        5 => unpack_8_le_u64::<5>(load_le_u64_exact(bytes, 5), out),
        6 => unpack_8_le_u64::<6>(load_le_u64_exact(bytes, 6), out),
        7 => unpack_8_le_u64::<7>(load_le_u64_exact(bytes, 7), out),
        8 => unpack_8_le_u64::<8>(load_le_u64_exact(bytes, 8), out),
        9 => unpack_8_le_u128::<9>(load_le_u128_exact(bytes, 9), out),
        10 => unpack_8_le_u128::<10>(load_le_u128_exact(bytes, 10), out),
        11 => unpack_8_le_u128::<11>(load_le_u128_exact(bytes, 11), out),
        12 => unpack_8_le_u128::<12>(load_le_u128_exact(bytes, 12), out),
        13 => unpack_8_le_u128::<13>(load_le_u128_exact(bytes, 13), out),
        14 => unpack_8_le_u128::<14>(load_le_u128_exact(bytes, 14), out),
        15 => unpack_8_le_u128::<15>(load_le_u128_exact(bytes, 15), out),
        16 => unpack_8_le_u128::<16>(load_le_u128_exact(bytes, 16), out),
        32 => {
            for (slot, chunk) in out.iter_mut().zip(bytes[..32].chunks_exact(4)) {
                *slot = u32::from_le_bytes(chunk.try_into().expect("4-byte chunk"));
            }
        }
        _ => {
            let mask = (1u64 << bit_width) - 1;
            let src = &bytes[..bw];
            for (i, slot) in out.iter_mut().enumerate() {
                let bit_off = i * bw;
                let byte_off = bit_off / 8;
                let shift = bit_off % 8;
                let word = if byte_off + 8 <= bw {
                    u64::from_le_bytes(
                        src[byte_off..byte_off + 8]
                            .try_into()
                            .expect("8-byte window"),
                    )
                } else {
                    let tail = &src[byte_off..];
                    let mut buf = [0u8; 8];
                    buf[..tail.len()].copy_from_slice(tail);
                    u64::from_le_bytes(buf)
                };
                *slot = ((word >> shift) & mask) as u32;
            }
        }
    }
}

fn decode_delta_binary_packed_inner<T: DeltaInt>(
    src: &[u8],
    num_values: usize,
) -> BoltResult<Vec<T>> {
    decode_delta_binary_packed_inner_with_simd(src, num_values, has_avx2())
}

fn decode_delta_binary_packed_inner_with_simd<T: DeltaInt>(
    src: &[u8],
    num_values: usize,
    use_avx2: bool,
) -> BoltResult<Vec<T>> {
    validate_num_values(num_values)?;
    if src.is_empty() {
        if num_values == 0 {
            return Ok(Vec::new());
        }
        return Err(BoltError::InvalidArgument(
            "empty DELTA_BINARY_PACKED payload for non-empty page".into(),
        ));
    }

    let mut pos = 0usize;
    let block_size = usize::try_from(read_varint(src, &mut pos)?)
        .map_err(|_| BoltError::InvalidArgument("delta block_size overflow".into()))?;
    let miniblocks_per_block = usize::try_from(read_varint(src, &mut pos)?)
        .map_err(|_| BoltError::InvalidArgument("delta miniblocks_per_block overflow".into()))?;
    let total_values = usize::try_from(read_varint(src, &mut pos)?)
        .map_err(|_| BoltError::InvalidArgument("delta total_value_count overflow".into()))?;
    let first_value = read_zigzag_varint(src, &mut pos)?;

    if block_size == 0 || block_size % 128 != 0 {
        return Err(BoltError::InvalidArgument(format!(
            "invalid delta block_size {block_size} (must be non-zero multiple of 128)"
        )));
    }
    if miniblocks_per_block == 0 || block_size % miniblocks_per_block != 0 {
        return Err(BoltError::InvalidArgument(format!(
            "invalid delta miniblocks_per_block {miniblocks_per_block} for block_size {block_size}"
        )));
    }
    let values_per_miniblock = block_size / miniblocks_per_block;
    if values_per_miniblock == 0 || values_per_miniblock % 32 != 0 {
        return Err(BoltError::InvalidArgument(format!(
            "invalid delta values_per_miniblock {values_per_miniblock} (must be non-zero multiple of 32)"
        )));
    }
    if total_values != num_values {
        return Err(BoltError::InvalidArgument(format!(
            "delta header count {total_values} does not match expected {num_values}"
        )));
    }
    let mut current = T::try_from_i64(first_value, "first_value")?;
    if total_values == 0 {
        if pos != src.len() {
            return Err(BoltError::InvalidArgument(
                "trailing bytes in empty DELTA_BINARY_PACKED page".into(),
            ));
        }
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(total_values.min(INITIAL_ALLOC_CAP));
    out.push(current);

    while out.len() < total_values {
        let min_delta = T::try_from_i64(read_zigzag_varint(src, &mut pos)?, "min_delta")?;
        if src.len() - pos < miniblocks_per_block {
            return Err(BoltError::InvalidArgument(
                "truncated delta miniblock bit-widths".into(),
            ));
        }
        let bit_widths = &src[pos..pos + miniblocks_per_block];
        pos += miniblocks_per_block;

        for &bw in bit_widths {
            // Parquet spec: unneeded miniblocks may carry arbitrary bit widths and have no body.
            if out.len() >= total_values {
                break;
            }
            if bw > T::MAX_BIT_WIDTH {
                return Err(BoltError::InvalidArgument(format!(
                    "invalid delta miniblock bit_width {bw} (max {})",
                    T::MAX_BIT_WIDTH
                )));
            }
            let bytes_needed = (values_per_miniblock / 8)
                .checked_mul(usize::from(bw))
                .ok_or_else(|| {
                    BoltError::InvalidArgument("delta miniblock byte count overflow".into())
                })?;
            if src.len() - pos < bytes_needed {
                return Err(BoltError::InvalidArgument(
                    "truncated delta miniblock payload".into(),
                ));
            }
            let mb = &src[pos..pos + bytes_needed];
            pos += bytes_needed;
            let to_decode = values_per_miniblock.min(total_values - out.len());

            if bw == 0 {
                out.reserve(to_decode);
                for _ in 0..to_decode {
                    current = current.step(min_delta, 0);
                    out.push(current);
                }
            } else if bw <= 32 {
                let bw_usize = usize::from(bw);
                let full_groups = to_decode / 8;
                let rem = to_decode % 8;
                out.reserve(to_decode);

                let mut rel_buf = [0u32; 256];
                let mut dst_buf = [T::ZERO; 256];
                let mut g = 0usize;
                while g < full_groups {
                    let batch_groups = (full_groups - g).min(32);
                    for k in 0..batch_groups {
                        let g_start = (g + k) * bw_usize;
                        let slot: &mut [u32; 8] = (&mut rel_buf[k * 8..(k + 1) * 8])
                            .try_into()
                            .expect("8-element slice");
                        unpack_8_values(&mb[g_start..g_start + bw_usize], bw, slot);
                    }
                    let count = batch_groups * 8;
                    T::prefix_sum_rel_u32(
                        &rel_buf[..count],
                        min_delta,
                        &mut current,
                        &mut dst_buf[..count],
                        use_avx2,
                    );
                    out.extend_from_slice(&dst_buf[..count]);
                    g += batch_groups;
                }
                if rem > 0 {
                    let g_start = full_groups * bw_usize;
                    let mut tail = [0u32; 8];
                    unpack_8_values(&mb[g_start..g_start + bw_usize], bw, &mut tail);
                    for &rel in &tail[..rem] {
                        current = current.step(min_delta, u64::from(rel));
                        out.push(current);
                    }
                }
            } else if bw == 64 {
                out.reserve(to_decode);
                for chunk in mb.chunks_exact(8).take(to_decode) {
                    let rel = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
                    current = current.step(min_delta, rel);
                    out.push(current);
                }
            } else {
                let bw_bits = u32::from(bw);
                let mask = (1u64 << bw_bits) - 1;
                let mut bit_buf = 0u128;
                let mut bits_in_buf = 0u32;
                let mut byte_idx = 0usize;
                out.reserve(to_decode);
                for _ in 0..to_decode {
                    while bits_in_buf < bw_bits && byte_idx < mb.len() {
                        bit_buf |= u128::from(mb[byte_idx]) << bits_in_buf;
                        bits_in_buf += 8;
                        byte_idx += 1;
                    }
                    let rel = (bit_buf as u64) & mask;
                    bit_buf >>= bw_bits;
                    bits_in_buf -= bw_bits;
                    current = current.step(min_delta, rel);
                    out.push(current);
                }
            }
        }
    }

    if pos != src.len() {
        return Err(BoltError::InvalidArgument(
            "trailing bytes in DELTA_BINARY_PACKED page".into(),
        ));
    }
    Ok(out)
}

/// Decode a Parquet `BYTE_STREAM_SPLIT` `f64` payload into `num_values` values.
pub fn decode_byte_stream_split_f64(src: &[u8], num_values: usize) -> BoltResult<Vec<f64>> {
    decode_byte_stream_split_8(src, num_values, has_avx2())
}

/// Decode a Parquet `BYTE_STREAM_SPLIT` `i64` payload into `num_values` values.
pub fn decode_byte_stream_split_i64(src: &[u8], num_values: usize) -> BoltResult<Vec<i64>> {
    decode_byte_stream_split_8(src, num_values, has_avx2())
}

/// Private sealed trait for 8-byte `BYTE_STREAM_SPLIT` elements whose every 64-bit
/// little-endian bit pattern is valid (`f64` and `i64`).
trait Bss8Element: Copy {
    const TYPE_NAME: &'static str;
    fn from_le(bytes: [u8; 8]) -> Self;
}

impl Bss8Element for f64 {
    const TYPE_NAME: &'static str = "f64";

    #[inline]
    fn from_le(bytes: [u8; 8]) -> Self {
        f64::from_le_bytes(bytes)
    }
}

impl Bss8Element for i64 {
    const TYPE_NAME: &'static str = "i64";

    #[inline]
    fn from_le(bytes: [u8; 8]) -> Self {
        i64::from_le_bytes(bytes)
    }
}

fn decode_byte_stream_split_8<T: Bss8Element>(
    src: &[u8],
    num_values: usize,
    use_avx2: bool,
) -> BoltResult<Vec<T>> {
    debug_assert_eq!(std::mem::size_of::<T>(), 8);
    validate_num_values(num_values)?;
    let expected = expected_typed_bytes::<T>(num_values)?;
    if src.len() != expected {
        return Err(BoltError::InvalidArgument(format!(
            "expected {expected} bytes for {num_values} BYTE_STREAM_SPLIT {} values, got {}",
            T::TYPE_NAME,
            src.len()
        )));
    }
    if num_values == 0 {
        return Ok(Vec::new());
    }

    // Pre-slice the 8 byte streams once to eliminate per-byte offset arithmetic.
    let (s0, rest) = src.split_at(num_values);
    let (s1, rest) = rest.split_at(num_values);
    let (s2, rest) = rest.split_at(num_values);
    let (s3, rest) = rest.split_at(num_values);
    let (s4, rest) = rest.split_at(num_values);
    let (s5, rest) = rest.split_at(num_values);
    let (s6, s7) = rest.split_at(num_values);

    let mut out: Vec<T> = Vec::with_capacity(num_values);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 && num_values >= 32 {
        let simd_count = num_values & !31;
        // SAFETY:
        // - `use_avx2` is gated on `is_x86_feature_detected!("avx2")`.
        // - `simd_count` is a multiple of 32 and `<= num_values == s_k.len()` for all 8 streams.
        // - `out` has capacity `>= num_values >= simd_count` and `size_of::<T>() == 8`, so
        //   `out.as_mut_ptr().cast::<u8>()` is valid for `simd_count * 8` writable bytes.
        // - On x86/x86_64 (little-endian), every 8-byte pattern written by `decode_bss8_avx2`
        //   is a valid bit representation of `T` (`f64` or `i64`), so `set_len(simd_count)`
        //   exposes only initialized values.
        unsafe {
            decode_bss8_avx2(
                [s0, s1, s2, s3, s4, s5, s6, s7],
                out.as_mut_ptr().cast::<u8>(),
                simd_count,
            );
            out.set_len(simd_count);
        }
    }
    let _ = use_avx2;
    let processed = out.len();

    if processed < num_values {
        decode_bss8_scalar(
            [
                &s0[processed..],
                &s1[processed..],
                &s2[processed..],
                &s3[processed..],
                &s4[processed..],
                &s5[processed..],
                &s6[processed..],
                &s7[processed..],
            ],
            &mut out,
        );
    }
    Ok(out)
}

/// Unrolled 8-value scalar `BYTE_STREAM_SPLIT` decoder over 8 equal-length byte streams.
fn decode_bss8_scalar<T: Bss8Element>(streams: [&[u8]; 8], out: &mut Vec<T>) {
    let [s0, s1, s2, s3, s4, s5, s6, s7] = streams;
    let n = s0.len();
    debug_assert!(streams.iter().all(|s| s.len() == n));
    let bulk = n & !7;
    for (((((((b0, b1), b2), b3), b4), b5), b6), b7) in s0[..bulk]
        .chunks_exact(8)
        .zip(s1[..bulk].chunks_exact(8))
        .zip(s2[..bulk].chunks_exact(8))
        .zip(s3[..bulk].chunks_exact(8))
        .zip(s4[..bulk].chunks_exact(8))
        .zip(s5[..bulk].chunks_exact(8))
        .zip(s6[..bulk].chunks_exact(8))
        .zip(s7[..bulk].chunks_exact(8))
    {
        let batch = [
            T::from_le([b0[0], b1[0], b2[0], b3[0], b4[0], b5[0], b6[0], b7[0]]),
            T::from_le([b0[1], b1[1], b2[1], b3[1], b4[1], b5[1], b6[1], b7[1]]),
            T::from_le([b0[2], b1[2], b2[2], b3[2], b4[2], b5[2], b6[2], b7[2]]),
            T::from_le([b0[3], b1[3], b2[3], b3[3], b4[3], b5[3], b6[3], b7[3]]),
            T::from_le([b0[4], b1[4], b2[4], b3[4], b4[4], b5[4], b6[4], b7[4]]),
            T::from_le([b0[5], b1[5], b2[5], b3[5], b4[5], b5[5], b6[5], b7[5]]),
            T::from_le([b0[6], b1[6], b2[6], b3[6], b4[6], b5[6], b6[6], b7[6]]),
            T::from_le([b0[7], b1[7], b2[7], b3[7], b4[7], b5[7], b6[7], b7[7]]),
        ];
        out.extend_from_slice(&batch);
    }
    for i in bulk..n {
        out.push(T::from_le([
            s0[i], s1[i], s2[i], s3[i], s4[i], s5[i], s6[i], s7[i],
        ]));
    }
}

/// AVX2 8-stream byte transpose writing `count` 8-byte little-endian values (32 values / 256 bytes per iteration).
///
/// # Safety
/// - Caller must verify `std::arch::is_x86_feature_detected!("avx2")`.
/// - `count` must be a multiple of 32.
/// - Every slice in `streams` must have `len() >= count`.
/// - `dst` must be valid for writes of `count * 8` bytes and must not alias `streams`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn decode_bss8_avx2(streams: [&[u8]; 8], dst: *mut u8, count: usize) {
    debug_assert_eq!(count % 32, 0);
    debug_assert!(streams.iter().all(|s| s.len() >= count));

    let p0 = streams[0].as_ptr();
    let p1 = streams[1].as_ptr();
    let p2 = streams[2].as_ptr();
    let p3 = streams[3].as_ptr();
    let p4 = streams[4].as_ptr();
    let p5 = streams[5].as_ptr();
    let p6 = streams[6].as_ptr();
    let p7 = streams[7].as_ptr();

    let mut off = 0usize;
    while off < count {
        // SAFETY: `off + 32 <= count <= streams[k].len()` for all `k in 0..8`, and
        // `off * 8 + 256 <= count * 8`, so all 8 unaligned 32-byte loads (`_mm256_loadu_si256`)
        // and all 8 unaligned 32-byte stores (`_mm256_storeu_si256`) are strictly in bounds.
        unsafe {
            let v0 = simd_x86::_mm256_loadu_si256(p0.add(off).cast::<simd_x86::__m256i>());
            let v1 = simd_x86::_mm256_loadu_si256(p1.add(off).cast::<simd_x86::__m256i>());
            let v2 = simd_x86::_mm256_loadu_si256(p2.add(off).cast::<simd_x86::__m256i>());
            let v3 = simd_x86::_mm256_loadu_si256(p3.add(off).cast::<simd_x86::__m256i>());
            let v4 = simd_x86::_mm256_loadu_si256(p4.add(off).cast::<simd_x86::__m256i>());
            let v5 = simd_x86::_mm256_loadu_si256(p5.add(off).cast::<simd_x86::__m256i>());
            let v6 = simd_x86::_mm256_loadu_si256(p6.add(off).cast::<simd_x86::__m256i>());
            let v7 = simd_x86::_mm256_loadu_si256(p7.add(off).cast::<simd_x86::__m256i>());

            // Stage 1: interleave 8-bit pairs within each 128-bit lane.
            let lo01 = simd_x86::_mm256_unpacklo_epi8(v0, v1);
            let hi01 = simd_x86::_mm256_unpackhi_epi8(v0, v1);
            let lo23 = simd_x86::_mm256_unpacklo_epi8(v2, v3);
            let hi23 = simd_x86::_mm256_unpackhi_epi8(v2, v3);
            let lo45 = simd_x86::_mm256_unpacklo_epi8(v4, v5);
            let hi45 = simd_x86::_mm256_unpackhi_epi8(v4, v5);
            let lo67 = simd_x86::_mm256_unpacklo_epi8(v6, v7);
            let hi67 = simd_x86::_mm256_unpackhi_epi8(v6, v7);

            // Stage 2: interleave 16-bit pairs -> 32-bit halves (bytes 0..4 and 4..8).
            let q0123_0 = simd_x86::_mm256_unpacklo_epi16(lo01, lo23);
            let q0123_1 = simd_x86::_mm256_unpackhi_epi16(lo01, lo23);
            let q0123_2 = simd_x86::_mm256_unpacklo_epi16(hi01, hi23);
            let q0123_3 = simd_x86::_mm256_unpackhi_epi16(hi01, hi23);

            let q4567_0 = simd_x86::_mm256_unpacklo_epi16(lo45, lo67);
            let q4567_1 = simd_x86::_mm256_unpackhi_epi16(lo45, lo67);
            let q4567_2 = simd_x86::_mm256_unpacklo_epi16(hi45, hi67);
            let q4567_3 = simd_x86::_mm256_unpackhi_epi16(hi45, hi67);

            // Stage 3: interleave 32-bit pairs -> full 64-bit values (still 128-bit lane-split).
            let r0 = simd_x86::_mm256_unpacklo_epi32(q0123_0, q4567_0); // [0,1 | 16,17]
            let r1 = simd_x86::_mm256_unpackhi_epi32(q0123_0, q4567_0); // [2,3 | 18,19]
            let r2 = simd_x86::_mm256_unpacklo_epi32(q0123_1, q4567_1); // [4,5 | 20,21]
            let r3 = simd_x86::_mm256_unpackhi_epi32(q0123_1, q4567_1); // [6,7 | 22,23]
            let r4 = simd_x86::_mm256_unpacklo_epi32(q0123_2, q4567_2); // [8,9 | 24,25]
            let r5 = simd_x86::_mm256_unpackhi_epi32(q0123_2, q4567_2); // [10,11 | 26,27]
            let r6 = simd_x86::_mm256_unpacklo_epi32(q0123_3, q4567_3); // [12,13 | 28,29]
            let r7 = simd_x86::_mm256_unpackhi_epi32(q0123_3, q4567_3); // [14,15 | 30,31]

            // Stage 4: permute 128-bit lanes into linear output order 0..32.
            let out0 = simd_x86::_mm256_permute2x128_si256::<0x20>(r0, r1);
            let out1 = simd_x86::_mm256_permute2x128_si256::<0x20>(r2, r3);
            let out2 = simd_x86::_mm256_permute2x128_si256::<0x20>(r4, r5);
            let out3 = simd_x86::_mm256_permute2x128_si256::<0x20>(r6, r7);
            let out4 = simd_x86::_mm256_permute2x128_si256::<0x31>(r0, r1);
            let out5 = simd_x86::_mm256_permute2x128_si256::<0x31>(r2, r3);
            let out6 = simd_x86::_mm256_permute2x128_si256::<0x31>(r4, r5);
            let out7 = simd_x86::_mm256_permute2x128_si256::<0x31>(r6, r7);

            let out_base = dst.add(off * 8);
            simd_x86::_mm256_storeu_si256(out_base.cast::<simd_x86::__m256i>(), out0);
            simd_x86::_mm256_storeu_si256(out_base.add(32).cast::<simd_x86::__m256i>(), out1);
            simd_x86::_mm256_storeu_si256(out_base.add(64).cast::<simd_x86::__m256i>(), out2);
            simd_x86::_mm256_storeu_si256(out_base.add(96).cast::<simd_x86::__m256i>(), out3);
            simd_x86::_mm256_storeu_si256(out_base.add(128).cast::<simd_x86::__m256i>(), out4);
            simd_x86::_mm256_storeu_si256(out_base.add(160).cast::<simd_x86::__m256i>(), out5);
            simd_x86::_mm256_storeu_si256(out_base.add(192).cast::<simd_x86::__m256i>(), out6);
            simd_x86::_mm256_storeu_si256(out_base.add(224).cast::<simd_x86::__m256i>(), out7);
        }
        off += 32;
    }
}

/// Read a canonical Snappy uncompressed-length varint (`u32`, at most 5 bytes).
fn read_snappy_length(src: &[u8], pos: &mut usize) -> BoltResult<u32> {
    let mut val = 0u32;
    for i in 0..5u32 {
        let Some(&byte) = src.get(*pos) else {
            return Err(BoltError::InvalidArgument(
                "truncated snappy uncompressed length varint".into(),
            ));
        };
        *pos += 1;
        if i == 4 && byte > 0x0F {
            return Err(BoltError::InvalidArgument(
                "snappy uncompressed length overflow".into(),
            ));
        }
        if byte & 0x80 == 0 {
            if i > 0 && byte == 0 {
                return Err(BoltError::InvalidArgument(
                    "non-canonical snappy uncompressed length varint".into(),
                ));
            }
            val |= u32::from(byte) << (i * 7);
            return Ok(val);
        }
        val |= u32::from(byte & 0x7F) << (i * 7);
    }
    Err(BoltError::InvalidArgument(
        "snappy uncompressed length overflow".into(),
    ))
}

#[cfg(target_endian = "little")]
const MAX_SNAPPY_PREALLOC_BYTES: usize = 8 * 1024 * 1024;

/// Decode a Snappy-compressed typed little-endian page directly into `Vec<T>` on little-endian
/// targets, avoiding the intermediate `Vec<u8>` allocation and second copy.
fn decode_snappy_le<T: LePrimitive>(src: &[u8], num_values: usize) -> BoltResult<Vec<T>> {
    let expected = expected_typed_bytes::<T>(num_values)?;
    if src.is_empty() && expected == 0 {
        return Ok(Vec::new());
    }
    #[cfg(target_endian = "little")]
    if expected <= MAX_SNAPPY_PREALLOC_BYTES {
        let mut pos = 0usize;
        let declared_len = usize::try_from(read_snappy_length(src, &mut pos)?).map_err(|_| {
            BoltError::InvalidArgument("snappy uncompressed length overflow".into())
        })?;
        if declared_len != expected {
            return Err(BoltError::InvalidArgument(format!(
                "snappy declared length {declared_len} does not match expected {expected}"
            )));
        }
        if num_values == 0 {
            if !src[pos..].is_empty() {
                // Validate trailing tokens/errors with zero-capacity output.
                let mut empty = 0u8;
                // SAFETY: `declared_len == 0` so `decode_snappy_body_into_ptr` never reads/writes `dst`.
                unsafe { decode_snappy_body_into_ptr(&src[pos..], 0, &mut empty)? };
            }
            return Ok(Vec::new());
        }
        if declared_len > src[pos..].len().saturating_mul(22) {
            return Err(BoltError::InvalidArgument(
                "snappy payload too short for declared output length".into(),
            ));
        }
        let mut out: Vec<T> = Vec::with_capacity(num_values);
        // SAFETY:
        // - `T: LePrimitive` is sealed to `f64`, `i32`, and `i64` where every bit pattern is valid.
        // - `out` has capacity for `num_values` elements (`expected` bytes) and cannot alias `src`.
        // - `decode_snappy_body_into_ptr` returns `Ok(())` only after writing exactly `declared_len == expected` bytes.
        unsafe {
            decode_snappy_body_into_ptr(&src[pos..], declared_len, out.as_mut_ptr().cast::<u8>())?;
            out.set_len(num_values);
        }
        return Ok(out);
    }
    let raw = decode_snappy_page(src, expected)?;
    decode_le_values(&raw, num_values)
}

/// Like [`decode_snappy_block`], but accepts the empty body some writers emit for zero values.
fn decode_snappy_page(src: &[u8], expected_len: usize) -> BoltResult<Vec<u8>> {
    if src.is_empty() && expected_len == 0 {
        return Ok(Vec::new());
    }
    decode_snappy_block(src, expected_len)
}

#[inline]
fn decode_snappy_token(src: &[u8], pos: &mut usize) -> BoltResult<SnappyToken> {
    let tag = src[*pos];
    *pos += 1;
    let tag_type = tag & 0x03;
    if tag_type == 0x00 {
        let len_code = (tag >> 2) as usize;
        let lit_len = if len_code < 60 {
            len_code + 1
        } else {
            let extra_bytes = len_code - 59;
            if src.len() - *pos < extra_bytes {
                return Err(BoltError::InvalidArgument(
                    "truncated snappy literal length".into(),
                ));
            }
            let mut raw_len = 0u32;
            for i in 0..extra_bytes {
                raw_len |= u32::from(src[*pos + i]) << (i * 8);
            }
            *pos += extra_bytes;
            usize::try_from(raw_len)
                .ok()
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| {
                    BoltError::InvalidArgument("snappy literal length overflow".into())
                })?
        };
        if src.len() - *pos < lit_len {
            return Err(BoltError::InvalidArgument(
                "truncated snappy literal payload".into(),
            ));
        }
        let start = *pos;
        *pos += lit_len;
        Ok(SnappyToken::Literal {
            start,
            len: lit_len,
        })
    } else {
        let (len, offset) = match tag_type {
            0x01 => {
                if *pos >= src.len() {
                    return Err(BoltError::InvalidArgument(
                        "truncated snappy 1-byte copy offset".into(),
                    ));
                }
                let len = (((tag >> 2) & 0x07) as usize) + 4;
                let off = (((tag >> 5) as usize) << 8) | usize::from(src[*pos]);
                *pos += 1;
                (len, off)
            }
            0x02 => {
                if src.len() - *pos < 2 {
                    return Err(BoltError::InvalidArgument(
                        "truncated snappy 2-byte copy offset".into(),
                    ));
                }
                let len = ((tag >> 2) as usize) + 1;
                let off = usize::from(u16::from_le_bytes([src[*pos], src[*pos + 1]]));
                *pos += 2;
                (len, off)
            }
            0x03 => {
                if src.len() - *pos < 4 {
                    return Err(BoltError::InvalidArgument(
                        "truncated snappy 4-byte copy offset".into(),
                    ));
                }
                let len = ((tag >> 2) as usize) + 1;
                let off = usize::try_from(u32::from_le_bytes([
                    src[*pos],
                    src[*pos + 1],
                    src[*pos + 2],
                    src[*pos + 3],
                ]))
                .map_err(|_| {
                    BoltError::InvalidArgument("snappy 4-byte copy offset overflow".into())
                })?;
                *pos += 4;
                (len, off)
            }
            _ => unreachable!(),
        };
        Ok(SnappyToken::Copy { len, offset })
    }
}

enum SnappyToken {
    Literal { start: usize, len: usize },
    Copy { len: usize, offset: usize },
}

/// Decode a Snappy stream (after the length varint) straight into `dst[..declared_len]`.
///
/// # Safety
/// - `dst` must be valid for writes of `declared_len` bytes and must not alias `src`.
unsafe fn decode_snappy_body_into_ptr(
    src: &[u8],
    declared_len: usize,
    dst: *mut u8,
) -> BoltResult<()> {
    let mut pos = 0usize;
    let mut written = 0usize;
    let src_ptr = src.as_ptr();
    while pos < src.len() {
        match decode_snappy_token(src, &mut pos)? {
            SnappyToken::Literal { start, len } => {
                if written.saturating_add(len) > declared_len {
                    return Err(BoltError::InvalidArgument(
                        "snappy literal exceeds declared output length".into(),
                    ));
                }
                // SAFETY: `start + len <= src.len()`, `written + len <= declared_len`, non-overlapping.
                unsafe {
                    std::ptr::copy_nonoverlapping(src_ptr.add(start), dst.add(written), len);
                }
                written += len;
            }
            SnappyToken::Copy { len, offset } => {
                if offset == 0 || offset > written {
                    return Err(BoltError::InvalidArgument(format!(
                        "invalid snappy copy offset {offset} at output position {written}"
                    )));
                }
                if written.saturating_add(len) > declared_len {
                    return Err(BoltError::InvalidArgument(
                        "snappy copy exceeds declared output length".into(),
                    ));
                }
                let start = written - offset;
                // SAFETY: `start < written`, `written + len <= declared_len`, so all accessed
                // bytes lie in `[0, declared_len)` and initialized prefix `[0, written)` is read.
                unsafe {
                    if offset >= len {
                        std::ptr::copy_nonoverlapping(dst.add(start), dst.add(written), len);
                    } else if offset == 1 {
                        std::ptr::write_bytes(dst.add(written), *dst.add(start), len);
                    } else {
                        // Exponential doubling keeps `available` a multiple of `offset` so every step preserves periodicity.
                        let mut cur = written;
                        let mut remaining = len;
                        let mut available = offset;
                        while remaining > 0 {
                            let step = available.min(remaining);
                            std::ptr::copy_nonoverlapping(dst.add(start), dst.add(cur), step);
                            cur += step;
                            remaining -= step;
                            available += step;
                        }
                    }
                }
                written += len;
            }
        }
    }
    if written != declared_len {
        return Err(BoltError::InvalidArgument(format!(
            "snappy decoded {written}/{declared_len} expected bytes"
        )));
    }
    Ok(())
}

fn decode_snappy_block(src: &[u8], expected_len: usize) -> BoltResult<Vec<u8>> {
    let mut pos = 0usize;
    let declared_len = usize::try_from(read_snappy_length(src, &mut pos)?)
        .map_err(|_| BoltError::InvalidArgument("snappy uncompressed length overflow".into()))?;
    if declared_len != expected_len {
        return Err(BoltError::InvalidArgument(format!(
            "snappy declared length {declared_len} does not match expected {expected_len}"
        )));
    }
    if declared_len == 0 && pos == src.len() {
        return Ok(Vec::new());
    }
    if declared_len > src[pos..].len().saturating_mul(22) {
        return Err(BoltError::InvalidArgument(
            "snappy payload too short for declared output length".into(),
        ));
    }
    let mut out = Vec::with_capacity(declared_len);
    // SAFETY: `out` has capacity `declared_len`, cannot alias `src`, and `set_len(declared_len)`
    // runs only after `decode_snappy_body_into_ptr` writes all `declared_len` bytes.
    unsafe {
        decode_snappy_body_into_ptr(&src[pos..], declared_len, out.as_mut_ptr())?;
        out.set_len(declared_len);
    }
    Ok(out)
}

fn decode_rle_dictionary<T: Copy>(src: &[u8], dict: &[T], num_values: usize) -> BoltResult<Vec<T>> {
    // A page without stored values (e.g. all null) may still carry its bit-width byte.
    if num_values == 0 && src.is_empty() {
        return Ok(Vec::new());
    }
    if dict.is_empty() && num_values > 0 {
        return Err(BoltError::InvalidArgument(
            "empty dictionary for non-empty RleDictionary page".into(),
        ));
    }
    if src.is_empty() {
        return Err(BoltError::InvalidArgument(
            "missing bit-width byte in RleDictionary page".into(),
        ));
    }

    let bit_width = src[0];
    if bit_width > 32 {
        return Err(BoltError::InvalidArgument(format!(
            "invalid RleDictionary bit width {bit_width} (max 32)"
        )));
    }
    // Writers may omit the runs for bit width 0; when present they are validated below.
    if bit_width == 0 && src.len() == 1 && num_values > 0 {
        return Ok(vec![dict[0]; num_values]);
    }

    let mut pos = 1usize;
    let mut out = Vec::with_capacity(num_values.min(INITIAL_ALLOC_CAP));
    let rle_byte_width = (bit_width as usize).div_ceil(8);
    let mask = (1u64 << bit_width) - 1;

    while out.len() < num_values {
        let header = read_varint(src, &mut pos)?;
        if header & 1 == 0 {
            let run_len = usize::try_from(header >> 1)
                .map_err(|_| BoltError::InvalidArgument("RLE run length overflow".into()))?;
            if run_len == 0 || run_len > num_values - out.len() {
                return Err(BoltError::InvalidArgument(format!(
                    "invalid RLE run length {run_len} (remaining {})",
                    num_values - out.len()
                )));
            }
            if src.len() - pos < rle_byte_width {
                return Err(BoltError::InvalidArgument("truncated RLE value".into()));
            }
            let mut idx = 0usize;
            for i in 0..rle_byte_width {
                idx |= usize::from(src[pos + i]) << (i * 8);
            }
            pos += rle_byte_width;
            if (idx as u64) > mask {
                return Err(BoltError::InvalidArgument(format!(
                    "RLE dictionary index {idx} has non-zero bits above bit_width {bit_width}"
                )));
            }
            let val = lookup_dict(dict, idx)?;
            out.extend(std::iter::repeat_n(val, run_len));
        } else {
            let num_groups = usize::try_from(header >> 1).map_err(|_| {
                BoltError::InvalidArgument("bit-packed group count overflow".into())
            })?;
            if num_groups == 0 {
                return Err(BoltError::InvalidArgument(
                    "bit-packed run must contain at least one group".into(),
                ));
            }
            let max_groups = (num_values - out.len()).div_ceil(8);
            if num_groups > max_groups {
                return Err(BoltError::InvalidArgument(format!(
                    "bit-packed group count {num_groups} exceeds remaining {max_groups}"
                )));
            }
            let count = num_groups.checked_mul(8).ok_or_else(|| {
                BoltError::InvalidArgument("bit-packed value count overflow".into())
            })?;
            let bytes_needed = num_groups.checked_mul(bit_width as usize).ok_or_else(|| {
                BoltError::InvalidArgument("bit-packed byte count overflow".into())
            })?;
            if src.len() - pos < bytes_needed {
                return Err(BoltError::InvalidArgument(
                    "truncated bit-packed run payload".into(),
                ));
            }
            let group = &src[pos..pos + bytes_needed];
            pos += bytes_needed;
            let to_decode = count.min(num_values - out.len());
            out.reserve(to_decode);

            let all_indices_in_bounds = dict.len() > (mask as usize);
            let dict_len = dict.len();
            if bit_width == 0 {
                out.extend(std::iter::repeat_n(dict[0], to_decode));
            } else if bit_width == 8 {
                if all_indices_in_bounds {
                    out.extend(group[..to_decode].iter().map(|&b| dict[usize::from(b)]));
                } else {
                    for &b in &group[..to_decode] {
                        let idx = usize::from(b);
                        if idx >= dict_len {
                            return Err(BoltError::InvalidArgument(format!(
                                "dictionary index {idx} out of bounds (dict len {dict_len})"
                            )));
                        }
                        out.push(dict[idx]);
                    }
                }
            } else {
                let bw = usize::from(bit_width);
                let mut unpacked = [0u32; 8];
                let mut decoded = 0usize;
                for g in 0..num_groups {
                    let g_start = g * bw;
                    unpack_8_values(&group[g_start..g_start + bw], bit_width, &mut unpacked);
                    let take = (to_decode - decoded).min(8);
                    if all_indices_in_bounds {
                        if take == 8 {
                            let batch = [
                                dict[unpacked[0] as usize],
                                dict[unpacked[1] as usize],
                                dict[unpacked[2] as usize],
                                dict[unpacked[3] as usize],
                                dict[unpacked[4] as usize],
                                dict[unpacked[5] as usize],
                                dict[unpacked[6] as usize],
                                dict[unpacked[7] as usize],
                            ];
                            out.extend_from_slice(&batch);
                        } else {
                            for &idx in &unpacked[..take] {
                                out.push(dict[idx as usize]);
                            }
                        }
                    } else {
                        for &idx in &unpacked[..take] {
                            let idx = idx as usize;
                            if idx >= dict_len {
                                return Err(BoltError::InvalidArgument(format!(
                                    "dictionary index {idx} out of bounds (dict len {dict_len})"
                                )));
                            }
                            out.push(dict[idx]);
                        }
                    }
                    decoded += take;
                    if decoded == to_decode {
                        break;
                    }
                }
            }
        }
    }

    if pos != src.len() {
        return Err(BoltError::InvalidArgument(
            "trailing bytes in RleDictionary page".into(),
        ));
    }

    Ok(out)
}

fn lookup_dict<T: Copy>(dict: &[T], idx: usize) -> BoltResult<T> {
    dict.get(idx).copied().ok_or_else(|| {
        BoltError::InvalidArgument(format!(
            "dictionary index {idx} out of bounds (len {})",
            dict.len()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_snappy_literal(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        // Uncompressed length as varint
        let mut len = raw.len();
        loop {
            let mut b = (len & 0x7f) as u8;
            len >>= 7;
            if len != 0 {
                b |= 0x80;
            }
            out.push(b);
            if len == 0 {
                break;
            }
        }
        if !raw.is_empty() {
            assert!(raw.len() <= 60);
            out.push(((raw.len() - 1) as u8) << 2);
            out.extend_from_slice(raw);
        }
        out
    }

    #[test]
    fn decode_validity_bitmap_round_trip_and_errors() {
        // 10 values: bits 0,2,3,8 set -> [0b0000_1101, 0b0000_0001]
        let bm = [0b0000_1101u8, 0b0000_0001u8];
        let decoded = decode_validity_bitmap(&bm, 10).unwrap();
        assert_eq!(
            decoded,
            vec![true, false, true, true, false, false, false, false, true, false]
        );
        assert!(decode_validity_bitmap(&[], 0).unwrap().is_empty());

        // Truncated bitmap fails
        assert!(decode_validity_bitmap(&[0xff], 9).is_err());
        // Trailing bytes fail
        assert!(decode_validity_bitmap(&[0xff, 0x00], 8).is_err());
        // Over MAX_PAGE_VALUES fails
        assert!(decode_validity_bitmap(&[], MAX_PAGE_VALUES + 1).is_err());
    }

    #[test]
    fn decode_f64_page_plain_snappy_rle_and_errors() {
        let vals = [1.5f64, -2.25, 0.0, 42.125];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let validity = [0b0000_1011u8];

        // Row 2 is null, so the page stores only the other three values.
        let stored = [&raw[..16], &raw[24..]].concat();
        let col = decode_f64_page(
            PageCompression::Uncompressed,
            &stored,
            vals.len(),
            None,
            Some(&validity),
        )
        .unwrap();
        assert_eq!(col.values, vals);
        assert_eq!(
            col.validity,
            Some(ValidityBitmap::from_bools(&[true, true, false, true]))
        );

        let snappy = encode_snappy_literal(&raw);
        let col_s =
            decode_f64_page(PageCompression::Snappy, &snappy, vals.len(), None, None).unwrap();
        assert_eq!(col_s.values, vals);
        assert_eq!(col_s.validity, None);

        // RLE dictionary: bit_width=1, RLE run of 3x idx 1 then RLE run of 1x idx 0
        let rle = [1u8, 3 << 1, 1, 1 << 1, 0];
        let dict = [10.5f64, -99.5];
        let col_d =
            decode_f64_page(PageCompression::RleDictionary, &rle, 4, Some(&dict), None).unwrap();
        assert_eq!(col_d.values, vec![-99.5, -99.5, -99.5, 10.5]);

        // Truncated plain payload & missing dictionary fail
        assert!(decode_f64_page(PageCompression::Uncompressed, &raw[..10], 4, None, None).is_err());
        assert!(decode_f64_page(PageCompression::RleDictionary, &rle, 4, None, None).is_err());
        assert!(matches!(
            decode_f64_page(PageCompression::Zstd, &raw, 4, None, None),
            Err(BoltError::Unsupported(_))
        ));
    }

    #[test]
    fn decode_i32_page_plain_snappy_rle_and_errors() {
        let vals = [10i32, -20, i32::MAX, i32::MIN];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let col =
            decode_i32_page(PageCompression::Uncompressed, &raw, vals.len(), None, None).unwrap();
        assert_eq!(col.values, vals);

        let snappy = encode_snappy_literal(&raw);
        let col_s = decode_i32_page(
            PageCompression::Snappy,
            &snappy,
            vals.len(),
            None,
            Some(&[0b0000_1111]),
        )
        .unwrap();
        assert_eq!(col_s.values, vals);
        assert_eq!(col_s.validity, Some(ValidityBitmap::from_bools(&[true; 4])));

        let dict = [100i32, 200];
        let rle = [1u8, 2 << 1, 0, 2 << 1, 1];
        let col_d =
            decode_i32_page(PageCompression::RleDictionary, &rle, 4, Some(&dict), None).unwrap();
        assert_eq!(col_d.values, vec![100, 100, 200, 200]);

        // Truncated payload & truncated validity fail
        assert!(decode_i32_page(PageCompression::Uncompressed, &raw[..6], 4, None, None).is_err());
        assert!(decode_i32_page(PageCompression::Uncompressed, &raw, 4, None, Some(&[])).is_err());
    }

    #[test]
    fn decode_bool_page_plain_snappy_rle_and_errors() {
        // 5 bools: [true, false, true, true, false] -> 0b0000_1101
        let packed = [0b0000_1101u8];
        let validity = [0b0001_1111u8];
        let col =
            decode_bool_page(PageCompression::Uncompressed, &packed, 5, Some(&validity)).unwrap();
        assert_eq!(col.values, vec![true, false, true, true, false]);
        assert_eq!(col.validity, Some(ValidityBitmap::from_bools(&[true; 5])));

        let snappy = encode_snappy_literal(&packed);
        let col_s = decode_bool_page(PageCompression::Snappy, &snappy, 5, None).unwrap();
        assert_eq!(col_s.values, vec![true, false, true, true, false]);

        // RLE bool: bit_width=1, 3x true (idx 1), 2x false (idx 0)
        let rle = [1u8, 3 << 1, 1, 2 << 1, 0];
        let col_r = decode_bool_page(PageCompression::RleDictionary, &rle, 5, None).unwrap();
        assert_eq!(col_r.values, vec![true, true, true, false, false]);

        // Truncated bool page fails
        assert!(decode_bool_page(PageCompression::Uncompressed, &[], 5, None).is_err());
    }

    #[test]
    fn decode_snappy_copy_runs_non_overlapping_rle_and_overlapping() {
        // Build a single raw Snappy block exercising all three copy paths:
        // 1) Literal "ABCD" (4 bytes)
        // 2) offset == 1 RLE copy of length 6 -> "DDDDDD" (total 10: "ABCDDDDDDD")
        // 3) offset >= copy_len non-overlapping copy (offset=10, len=4) -> "ABCD" (total 14: "ABCDDDDDDDABCD")
        // 4) 1 < offset < copy_len overlapping copy (offset=3, len=7) -> "BCDBCDB" (total 21)
        let mut snappy = Vec::new();
        snappy.push(21u8); // varint uncompressed length = 21
                           // Literal of length 4: tag = ((4 - 1) << 2) | 0x00
        snappy.push(3 << 2);
        snappy.extend_from_slice(b"ABCD");
        // Copy-1 (tag_type 0x01): len = 6 -> ((6 - 4) << 2) | 0x01, offset = 1
        snappy.push(((6 - 4) << 2) | 0x01);
        snappy.push(1);
        // Copy-1: len = 4 -> ((4 - 4) << 2) | 0x01, offset = 10
        snappy.push(0x01);
        snappy.push(10);
        // Copy-1: len = 7 -> ((7 - 4) << 2) | 0x01, offset = 3 (last 3 bytes are "BCD")
        snappy.push(((7 - 4) << 2) | 0x01);
        snappy.push(3);

        let decoded = decode_snappy_block(&snappy, 21).unwrap();
        assert_eq!(decoded, b"ABCDDDDDDDABCDBCDBCDB");
    }

    #[test]
    fn decode_snappy_copy1_high_offset_bits() {
        // Offset 300 = (1 << 8) | 44 exercises the upper 3 offset bits stored in tag[7:5].
        let literal: Vec<u8> = (0..300usize).map(|i| ((i * 7 + 13) % 251) as u8).collect();
        let copy_len = 6usize;
        let expected_len = literal.len() + copy_len;

        let mut snappy = Vec::new();
        encode_varint(&mut snappy, expected_len as u64);
        // Literal of length 300 uses 2-byte length encoding (len_code = 61).
        snappy.push(61 << 2);
        snappy.extend_from_slice(&((literal.len() - 1) as u16).to_le_bytes());
        snappy.extend_from_slice(&literal);
        // Copy-1: tag = 0x01 | ((len - 4) << 2) | (high_offset << 5), followed by low offset byte.
        let tag = 0x01 | (((copy_len - 4) as u8) << 2) | (1 << 5);
        snappy.push(tag);
        snappy.push(44);

        let mut expected = literal.clone();
        expected.extend_from_slice(&literal[..copy_len]);
        let decoded = decode_snappy_block(&snappy, expected_len).unwrap();
        assert_eq!(decoded, expected);
    }

    fn encode_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn encode_zigzag(out: &mut Vec<u8>, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        encode_varint(out, zz);
    }

    fn encode_delta_i64(values: &[i64], block_size: usize, miniblocks_per_block: usize) -> Vec<u8> {
        let mut out = Vec::new();
        encode_varint(&mut out, block_size as u64);
        encode_varint(&mut out, miniblocks_per_block as u64);
        encode_varint(&mut out, values.len() as u64);
        if values.is_empty() {
            encode_zigzag(&mut out, 0);
            return out;
        }
        encode_zigzag(&mut out, values[0]);
        let vals_per_mb = block_size / miniblocks_per_block;
        let mut idx = 1usize;
        while idx < values.len() {
            let block_end = (idx + block_size).min(values.len());
            let mut deltas = Vec::with_capacity(block_end - idx);
            for i in idx..block_end {
                deltas.push(values[i].wrapping_sub(values[i - 1]));
            }
            let min_delta = *deltas.iter().min().unwrap();
            encode_zigzag(&mut out, min_delta);
            let rel: Vec<u64> = deltas
                .iter()
                .map(|d| d.wrapping_sub(min_delta) as u64)
                .collect();
            let mb_count = rel.len().div_ceil(vals_per_mb);
            let mut bit_widths = vec![0u8; miniblocks_per_block];
            for mb in 0..mb_count {
                let slice = &rel[mb * vals_per_mb..((mb + 1) * vals_per_mb).min(rel.len())];
                let max_val = slice.iter().copied().max().unwrap_or(0);
                bit_widths[mb] = if max_val == 0 {
                    0
                } else {
                    (64 - max_val.leading_zeros()) as u8
                };
            }
            out.extend_from_slice(&bit_widths);
            for mb in 0..mb_count {
                let bw = bit_widths[mb] as usize;
                let slice = &rel[mb * vals_per_mb..((mb + 1) * vals_per_mb).min(rel.len())];
                if bw == 0 {
                    continue;
                }
                let mut bit_buf = 0u128;
                let mut bits_in_buf = 0usize;
                for i in 0..vals_per_mb {
                    let v = slice.get(i).copied().unwrap_or(0);
                    if bw == 64 {
                        out.extend_from_slice(&v.to_le_bytes());
                    } else {
                        bit_buf |= u128::from(v) << bits_in_buf;
                        bits_in_buf += bw;
                        while bits_in_buf >= 8 {
                            out.push(bit_buf as u8);
                            bit_buf >>= 8;
                            bits_in_buf -= 8;
                        }
                    }
                }
                assert_eq!(bits_in_buf, 0);
            }
            idx = block_end;
        }
        out
    }

    fn encode_byte_stream_split<const W: usize>(values: &[[u8; W]]) -> Vec<u8> {
        let n = values.len();
        let mut out = vec![0u8; n * W];
        for (i, v) in values.iter().enumerate() {
            for b in 0..W {
                out[b * n + i] = v[b];
            }
        }
        out
    }

    #[test]
    fn delta_binary_packed_i64_roundtrip_multi_miniblock_and_errors() {
        // Empty input (both empty bytes and empty header)
        assert!(decode_delta_binary_packed_i64(&[], 0).unwrap().is_empty());
        let empty_hdr = encode_delta_i64(&[], 128, 4);
        assert!(decode_delta_binary_packed_i64(&empty_hdr, 0)
            .unwrap()
            .is_empty());
        assert!(decode_delta_binary_packed_i64(&[], 1).is_err());

        // Single value
        let one = encode_delta_i64(&[-42], 128, 4);
        assert_eq!(decode_delta_binary_packed_i64(&one, 1).unwrap(), vec![-42]);

        // Constant sequence (bit_width == 0) with negative start
        let const_vals = vec![-1000i64; 70];
        let enc_const = encode_delta_i64(&const_vals, 128, 4);
        assert_eq!(
            decode_delta_binary_packed_i64(&enc_const, const_vals.len()).unwrap(),
            const_vals
        );

        // Multi-block + multi-miniblock with negative deltas and full 64-bit delta span
        let mut vals = Vec::with_capacity(200);
        let mut cur = 500i64;
        for i in 0..198i64 {
            vals.push(cur);
            cur += if i % 3 == 0 { -(i * 7 + 1) } else { i * 13 };
        }
        vals.push(i64::MIN);
        vals.push(i64::MAX);
        let enc = encode_delta_i64(&vals, 128, 4);
        assert_eq!(
            decode_delta_binary_packed_i64(&enc, vals.len()).unwrap(),
            vals
        );

        // Adversarial / truncated / overflow inputs
        let mut trailing = enc.clone();
        trailing.push(0);
        assert!(decode_delta_binary_packed_i64(&trailing, vals.len()).is_err());
        assert!(decode_delta_binary_packed_i64(&enc[..enc.len() - 1], vals.len()).is_err());
        assert!(decode_delta_binary_packed_i64(&enc, vals.len() + 1).is_err());
        assert!(decode_delta_binary_packed_i64(&enc, MAX_PAGE_VALUES + 1).is_err());

        // Invalid block_size (not multiple of 128)
        let mut bad_bs = Vec::new();
        encode_varint(&mut bad_bs, 64);
        encode_varint(&mut bad_bs, 2);
        encode_varint(&mut bad_bs, 1);
        encode_zigzag(&mut bad_bs, 0);
        assert!(decode_delta_binary_packed_i64(&bad_bs, 1).is_err());

        // Invalid miniblocks_per_block (zero)
        let mut bad_mb = Vec::new();
        encode_varint(&mut bad_mb, 128);
        encode_varint(&mut bad_mb, 0);
        encode_varint(&mut bad_mb, 1);
        encode_zigzag(&mut bad_mb, 0);
        assert!(decode_delta_binary_packed_i64(&bad_mb, 1).is_err());

        // Invalid bit_width > 64
        let mut bad_bw = Vec::new();
        encode_varint(&mut bad_bw, 128);
        encode_varint(&mut bad_bw, 4);
        encode_varint(&mut bad_bw, 2);
        encode_zigzag(&mut bad_bw, 0);
        encode_zigzag(&mut bad_bw, 0);
        bad_bw.extend_from_slice(&[65, 0, 0, 0]);
        assert!(decode_delta_binary_packed_i64(&bad_bw, 2).is_err());

        // Truncated varint / huge miniblocks_per_block header
        assert!(decode_delta_binary_packed_i64(&[0x80], 1).is_err());
        let mut huge_mb = Vec::new();
        encode_varint(&mut huge_mb, 128);
        encode_varint(&mut huge_mb, 4);
        encode_varint(&mut huge_mb, 2);
        encode_zigzag(&mut huge_mb, 0);
        encode_zigzag(&mut huge_mb, 0);
        huge_mb.extend_from_slice(&[1, 0]); // truncated bit-widths (needs 4)
        assert!(decode_delta_binary_packed_i64(&huge_mb, 2).is_err());
    }

    #[test]
    fn delta_binary_packed_i32_roundtrip_and_errors() {
        let vals = vec![10i32, -5, -100, 0, i32::MAX, i32::MIN, 42, 42, 41];
        let as_i64: Vec<i64> = vals.iter().map(|&v| i64::from(v)).collect();
        let mut enc = Vec::new();
        encode_varint(&mut enc, 128);
        encode_varint(&mut enc, 4);
        encode_varint(&mut enc, vals.len() as u64);
        encode_zigzag(&mut enc, as_i64[0]);
        let deltas: Vec<i32> = vals.windows(2).map(|w| w[1].wrapping_sub(w[0])).collect();
        let min_delta = *deltas.iter().min().unwrap();
        encode_zigzag(&mut enc, i64::from(min_delta));
        let rel: Vec<u32> = deltas
            .iter()
            .map(|d| d.wrapping_sub(min_delta) as u32)
            .collect();
        let max_val = *rel.iter().max().unwrap();
        let bw = (32 - max_val.leading_zeros()) as u8;
        enc.extend_from_slice(&[bw, 0, 0, 0]);
        let mut bit_buf = 0u128;
        let mut bits = 0usize;
        for i in 0..32 {
            let v = rel.get(i).copied().unwrap_or(0);
            bit_buf |= u128::from(v) << bits;
            bits += bw as usize;
            while bits >= 8 {
                enc.push(bit_buf as u8);
                bit_buf >>= 8;
                bits -= 8;
            }
        }
        assert_eq!(bits, 0);
        assert_eq!(
            decode_delta_binary_packed_i32(&enc, vals.len()).unwrap(),
            vals
        );

        // Out-of-range first_value for i32 rejected
        let oob = encode_delta_i64(&[i64::from(i32::MAX) + 1], 128, 4);
        assert!(decode_delta_binary_packed_i32(&oob, 1).is_err());

        // Out-of-range first_value for i32 rejected even on an empty page header
        let mut oob_empty = Vec::new();
        encode_varint(&mut oob_empty, 128);
        encode_varint(&mut oob_empty, 4);
        encode_varint(&mut oob_empty, 0);
        encode_zigzag(&mut oob_empty, i64::from(i32::MAX) + 1);
        assert!(decode_delta_binary_packed_i32(&oob_empty, 0).is_err());

        // bit_width 33 rejected for i32
        let mut bad_bw = Vec::new();
        encode_varint(&mut bad_bw, 128);
        encode_varint(&mut bad_bw, 4);
        encode_varint(&mut bad_bw, 2);
        encode_zigzag(&mut bad_bw, 0);
        encode_zigzag(&mut bad_bw, 0);
        bad_bw.extend_from_slice(&[33, 0, 0, 0]);
        assert!(decode_delta_binary_packed_i32(&bad_bw, 2).is_err());
    }

    #[test]
    fn byte_stream_split_f64_and_i64_roundtrip_and_errors() {
        let fvals = [1.25f64, -3.5, 0.0, 42.125, f64::MIN_POSITIVE];
        let fraw: Vec<[u8; 8]> = fvals.iter().map(|v| v.to_le_bytes()).collect();
        let fenc = encode_byte_stream_split(&fraw);
        assert_eq!(
            decode_byte_stream_split_f64(&fenc, fvals.len()).unwrap(),
            fvals
        );
        assert!(decode_byte_stream_split_f64(&[], 0).unwrap().is_empty());
        assert!(decode_byte_stream_split_f64(&fenc[..fenc.len() - 1], fvals.len()).is_err());
        assert!(decode_byte_stream_split_f64(&fenc, MAX_PAGE_VALUES + 1).is_err());

        let ivals = [i64::MIN, -1, 0, 1, 0x0102_0304_0506_0708, i64::MAX];
        let iraw: Vec<[u8; 8]> = ivals.iter().map(|v| v.to_le_bytes()).collect();
        let ienc = encode_byte_stream_split(&iraw);
        assert_eq!(
            decode_byte_stream_split_i64(&ienc, ivals.len()).unwrap(),
            ivals
        );
        assert!(decode_byte_stream_split_i64(&[], 0).unwrap().is_empty());
        assert!(decode_byte_stream_split_i64(&ienc[..10], ivals.len()).is_err());
    }

    fn pack_u32_lsb(values: &[u32], bit_width: u8) -> Vec<u8> {
        let bw = usize::from(bit_width);
        let mut out = Vec::with_capacity(values.len().div_ceil(8) * bw);
        let mut bit_buf = 0u64;
        let mut bits_in_buf = 0usize;
        for &v in values {
            let masked = if bit_width == 32 {
                u64::from(v)
            } else {
                u64::from(v) & ((1u64 << bit_width) - 1)
            };
            bit_buf |= masked << bits_in_buf;
            bits_in_buf += bw;
            while bits_in_buf >= 8 {
                out.push(bit_buf as u8);
                bit_buf >>= 8;
                bits_in_buf -= 8;
            }
        }
        assert_eq!(bits_in_buf, 0);
        out
    }

    #[test]
    fn rle_dictionary_all_bit_widths_1_to_32() {
        for bw in 1..=32u8 {
            let num_values = 19usize; // non-multiple of 8 across 3 groups
            let num_groups = num_values.div_ceil(8);
            let mask = if bw == 32 { u32::MAX } else { (1u32 << bw) - 1 };
            let max_idx = if bw <= 6 { 1usize << bw } else { 64usize };
            let dict: Vec<i64> = (0..max_idx).map(|i| (i as i64) * 17 - 5).collect();
            let indices: Vec<u32> = (0..num_groups * 8)
                .map(|i| {
                    if i < num_values {
                        ((i * 13 + usize::from(bw)) % max_idx) as u32 & mask
                    } else {
                        0
                    }
                })
                .collect();

            let mut page_data = vec![bw];
            encode_varint(&mut page_data, ((num_groups as u64) << 1) | 1);
            page_data.extend_from_slice(&pack_u32_lsb(&indices, bw));

            let page = CompressedPage {
                compression: PageCompression::RleDictionary,
                num_values,
                data: page_data,
                dictionary: Some(dict.clone()),
            };
            let decoded =
                decode_page_to_i64(&page).unwrap_or_else(|e| panic!("bit_width {bw} failed: {e}"));
            let expected: Vec<i64> = indices[..num_values]
                .iter()
                .map(|&idx| dict[idx as usize])
                .collect();
            assert_eq!(decoded, expected, "mismatch for bit_width {bw}");

            // Out-of-bounds index check for widths where dict does not cover full bit range.
            if bw > 6 {
                let mut oob_indices = indices.clone();
                oob_indices[3] = (max_idx as u32) & mask;
                let mut bad_page = vec![bw];
                encode_varint(&mut bad_page, ((num_groups as u64) << 1) | 1);
                bad_page.extend_from_slice(&pack_u32_lsb(&oob_indices, bw));
                let bad = CompressedPage {
                    compression: PageCompression::RleDictionary,
                    num_values,
                    data: bad_page,
                    dictionary: Some(dict),
                };
                assert!(
                    decode_page_to_i64(&bad).is_err(),
                    "expected OOB error for bit_width {bw}"
                );
            }
        }
    }

    #[test]
    fn delta_binary_packed_all_bit_widths_1_to_64() {
        // Test every bit width 1..=64 for i64 and 1..=32 for i32.
        for bw in 1..=64u8 {
            let max_rel = if bw == 64 { u64::MAX } else { (1u64 << bw) - 1 };
            let vals_per_mb = 32usize;
            let num_values = 37usize; // 1 first value + 36 deltas (1 full miniblock + partial second)
            let mut vals = Vec::with_capacity(num_values);
            let mut cur = if bw <= 32 { 100i64 } else { -12345i64 };
            vals.push(cur);
            for i in 0..(num_values - 1) {
                let rel = if i == 0 {
                    max_rel
                } else {
                    (max_rel.wrapping_mul((i as u64) + 3) ^ (i as u64 * 0x9e37)) & max_rel
                };
                let delta = rel as i64;
                cur = cur.wrapping_add(delta);
                vals.push(cur);
            }

            // Encode explicitly with exact target `bw` in the first miniblock so we exercise it directly.
            let mut enc = Vec::new();
            encode_varint(&mut enc, 128);
            encode_varint(&mut enc, 4);
            encode_varint(&mut enc, num_values as u64);
            encode_zigzag(&mut enc, vals[0]);
            encode_zigzag(&mut enc, 0); // min_delta = 0
            enc.extend_from_slice(&[bw, bw, 0, 0]);
            let mut bit_buf = 0u128;
            let mut bits = 0usize;
            let rels: Vec<u64> = vals
                .windows(2)
                .map(|w| w[1].wrapping_sub(w[0]) as u64)
                .collect();
            for mb in 0..2 {
                for i in 0..vals_per_mb {
                    let v = rels.get(mb * vals_per_mb + i).copied().unwrap_or(0);
                    if bw == 64 {
                        enc.extend_from_slice(&v.to_le_bytes());
                    } else {
                        bit_buf |= u128::from(v) << bits;
                        bits += usize::from(bw);
                        while bits >= 8 {
                            enc.push(bit_buf as u8);
                            bit_buf >>= 8;
                            bits -= 8;
                        }
                    }
                }
                assert_eq!(bits, 0);
            }

            let decoded_i64 = decode_delta_binary_packed_i64(&enc, num_values)
                .unwrap_or_else(|e| panic!("delta i64 bw={bw} failed: {e}"));
            assert_eq!(decoded_i64, vals, "delta i64 mismatch for bw={bw}");

            if bw <= 32 {
                let decoded_i32 = decode_delta_binary_packed_i32(&enc, num_values)
                    .unwrap_or_else(|e| panic!("delta i32 bw={bw} failed: {e}"));
                let expected_i32: Vec<i32> = vals.iter().map(|&v| v as i32).collect();
                assert_eq!(decoded_i32, expected_i32, "delta i32 mismatch for bw={bw}");
            }
        }
    }

    #[test]
    fn byte_stream_split_tiled_odd_and_large_lengths() {
        for &n in &[1usize, 7, 63, 64, 65, 127, 129, 1024, 1037, 1500] {
            let fvals: Vec<f64> = (0..n)
                .map(|i| (i as f64) * 1.125 - (n as f64) * 0.5)
                .collect();
            let fraw: Vec<[u8; 8]> = fvals.iter().map(|v| v.to_le_bytes()).collect();
            let fenc = encode_byte_stream_split(&fraw);
            assert_eq!(
                decode_byte_stream_split_f64(&fenc, n).unwrap(),
                fvals,
                "f64 BSS mismatch at len {n}"
            );

            let ivals: Vec<i64> = (0..n)
                .map(|i| ((i as i64).wrapping_mul(0x0102_0304_0506_0709)) ^ -0x55aa)
                .collect();
            let iraw: Vec<[u8; 8]> = ivals.iter().map(|v| v.to_le_bytes()).collect();
            let ienc = encode_byte_stream_split(&iraw);
            assert_eq!(
                decode_byte_stream_split_i64(&ienc, n).unwrap(),
                ivals,
                "i64 BSS mismatch at len {n}"
            );
        }
    }

    #[test]
    fn decode_snappy_overlapping_long_copies() {
        for &offset in &[1usize, 2, 3, 5, 17] {
            let seed: Vec<u8> = (0..offset).map(|i| b'A' + (i as u8 % 26)).collect();
            let copy_len = 64usize; // max single copy-2 length
            let repeats = 64usize; // 4096 bytes of overlapping copies
            let total_len = offset + copy_len * repeats;
            let mut snappy = Vec::new();
            encode_varint(&mut snappy, total_len as u64);
            // Literal seed bytes
            snappy.push(((offset - 1) as u8) << 2);
            snappy.extend_from_slice(&seed);
            // Emit `repeats` copy-2 commands with overlapping `offset`
            for _ in 0..repeats {
                snappy.push((((copy_len - 1) as u8) << 2) | 0x02);
                snappy.extend_from_slice(&(offset as u16).to_le_bytes());
            }

            let decoded = decode_snappy_block(&snappy, total_len)
                .unwrap_or_else(|e| panic!("snappy offset={offset} failed: {e}"));
            let expected: Vec<u8> = (0..total_len).map(|i| seed[i % offset]).collect();
            assert_eq!(decoded, expected, "snappy mismatch for offset={offset}");
        }
    }

    const SIMD_PARITY_LENGTHS: [usize; 14] =
        [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 1024, 32768];

    fn encode_delta_i32(values: &[i32], block_size: usize, miniblocks_per_block: usize) -> Vec<u8> {
        let mut out = Vec::new();
        encode_varint(&mut out, block_size as u64);
        encode_varint(&mut out, miniblocks_per_block as u64);
        encode_varint(&mut out, values.len() as u64);
        if values.is_empty() {
            encode_zigzag(&mut out, 0);
            return out;
        }
        encode_zigzag(&mut out, i64::from(values[0]));
        let vals_per_mb = block_size / miniblocks_per_block;
        let mut idx = 1usize;
        while idx < values.len() {
            let block_end = (idx + block_size).min(values.len());
            let mut deltas = Vec::with_capacity(block_end - idx);
            for i in idx..block_end {
                deltas.push(values[i].wrapping_sub(values[i - 1]));
            }
            let min_delta = *deltas.iter().min().unwrap();
            encode_zigzag(&mut out, i64::from(min_delta));
            let rel: Vec<u32> = deltas
                .iter()
                .map(|d| d.wrapping_sub(min_delta) as u32)
                .collect();
            let mb_count = rel.len().div_ceil(vals_per_mb);
            let mut bit_widths = vec![0u8; miniblocks_per_block];
            for mb in 0..mb_count {
                let slice = &rel[mb * vals_per_mb..((mb + 1) * vals_per_mb).min(rel.len())];
                let max_val = slice.iter().copied().max().unwrap_or(0);
                bit_widths[mb] = if max_val == 0 {
                    0
                } else {
                    (32 - max_val.leading_zeros()) as u8
                };
            }
            out.extend_from_slice(&bit_widths);
            for mb in 0..mb_count {
                let bw = bit_widths[mb] as usize;
                let slice = &rel[mb * vals_per_mb..((mb + 1) * vals_per_mb).min(rel.len())];
                if bw == 0 {
                    continue;
                }
                let mut bit_buf = 0u128;
                let mut bits_in_buf = 0usize;
                for i in 0..vals_per_mb {
                    let v = slice.get(i).copied().unwrap_or(0);
                    bit_buf |= u128::from(v) << bits_in_buf;
                    bits_in_buf += bw;
                    while bits_in_buf >= 8 {
                        out.push(bit_buf as u8);
                        bit_buf >>= 8;
                        bits_in_buf -= 8;
                    }
                }
                assert_eq!(bits_in_buf, 0);
            }
            idx = block_end;
        }
        out
    }

    #[test]
    fn byte_stream_split_f64_scalar_avx2_bit_parity() {
        let specials = [
            f64::NAN,
            f64::from_bits(0x7ff8_1234_5678_9abc),
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0f64,
            0.0f64,
            f64::MIN,
            f64::MAX,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(0x8000_0000_0000_0001), // negative subnormal
        ];

        for &n in &SIMD_PARITY_LENGTHS {
            let vals: Vec<f64> = (0..n)
                .map(|i| {
                    if i < specials.len() {
                        specials[i]
                    } else if i % 29 == 0 {
                        specials[i % specials.len()]
                    } else {
                        ((i as f64) * 1.375 - (n as f64) * 0.5)
                            * if i % 2 == 0 { 1.0 } else { -1.0 }
                    }
                })
                .collect();
            let raw: Vec<[u8; 8]> = vals.iter().map(|v| v.to_le_bytes()).collect();
            let enc = encode_byte_stream_split(&raw);

            let expected_bits: Vec<u64> = vals.iter().map(|v| v.to_bits()).collect();
            let scalar = decode_byte_stream_split_8::<f64>(&enc, n, false).unwrap();
            let scalar_bits: Vec<u64> = scalar.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                scalar_bits, expected_bits,
                "f64 BSS scalar mismatch at n={n}"
            );

            let dispatched = decode_byte_stream_split_f64(&enc, n).unwrap();
            let dispatched_bits: Vec<u64> = dispatched.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                dispatched_bits, expected_bits,
                "f64 BSS dispatched mismatch at n={n}"
            );

            if has_avx2() {
                let avx2 = decode_byte_stream_split_8::<f64>(&enc, n, true).unwrap();
                let avx2_bits: Vec<u64> = avx2.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    avx2_bits, scalar_bits,
                    "f64 BSS AVX2 vs scalar bit mismatch at n={n}"
                );
            }
        }
    }

    #[test]
    fn byte_stream_split_i64_scalar_avx2_bit_parity() {
        let specials = [i64::MIN, i64::MAX, -1, 0, 1, -0x0123_4567_89ab_cdef];

        for &n in &SIMD_PARITY_LENGTHS {
            let vals: Vec<i64> = (0..n)
                .map(|i| {
                    if i < specials.len() {
                        specials[i]
                    } else {
                        (i as i64)
                            .wrapping_mul(0x517c_c1b7_2722_0a95u64 as i64)
                            .wrapping_sub(0x1234_5678)
                    }
                })
                .collect();
            let raw: Vec<[u8; 8]> = vals.iter().map(|v| v.to_le_bytes()).collect();
            let enc = encode_byte_stream_split(&raw);

            let scalar = decode_byte_stream_split_8::<i64>(&enc, n, false).unwrap();
            assert_eq!(scalar, vals, "i64 BSS scalar mismatch at n={n}");

            let dispatched = decode_byte_stream_split_i64(&enc, n).unwrap();
            assert_eq!(dispatched, vals, "i64 BSS dispatched mismatch at n={n}");

            if has_avx2() {
                let avx2 = decode_byte_stream_split_8::<i64>(&enc, n, true).unwrap();
                assert_eq!(avx2, scalar, "i64 BSS AVX2 vs scalar mismatch at n={n}");
            }
        }
    }

    #[test]
    fn delta_binary_packed_i32_scalar_avx2_parity() {
        let specials = [
            i32::MIN,
            i32::MAX,
            -1,
            0,
            1,
            i32::MIN + 1,
            i32::MAX - 1,
            -42,
        ];

        for &n in &SIMD_PARITY_LENGTHS {
            let vals: Vec<i32> = (0..n)
                .map(|i| {
                    if i < specials.len() {
                        specials[i]
                    } else {
                        let base =
                            ((i as i32).wrapping_mul(37) ^ ((i as i32) << 5)).wrapping_sub(1000);
                        if i % 17 == 0 {
                            base.wrapping_add(i32::MAX / 2)
                        } else {
                            base
                        }
                    }
                })
                .collect();
            let enc = encode_delta_i32(&vals, 128, 4);

            let scalar = decode_delta_binary_packed_inner_with_simd::<i32>(&enc, n, false).unwrap();
            assert_eq!(scalar, vals, "delta i32 scalar mismatch at n={n}");

            let dispatched = decode_delta_binary_packed_i32(&enc, n).unwrap();
            assert_eq!(dispatched, vals, "delta i32 dispatched mismatch at n={n}");

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if has_avx2() {
                let avx2 =
                    decode_delta_binary_packed_inner_with_simd::<i32>(&enc, n, true).unwrap();
                assert_eq!(avx2, scalar, "delta i32 AVX2 vs scalar mismatch at n={n}");

                // Also test the prefix-sum kernel directly across all lengths with wrapping carries.
                let rel: Vec<u32> = (0..n)
                    .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x55aa_55aa)
                    .collect();
                let mut cur_scalar = i32::MAX - 7;
                let mut cur_avx2 = cur_scalar;
                let min_delta = -123_456_789i32;
                let mut out_scalar = vec![0i32; n];
                let mut out_avx2 = vec![0i32; n];
                prefix_sum_i32_scalar(&rel, min_delta, &mut cur_scalar, &mut out_scalar);
                // SAFETY: guarded by `has_avx2()` above.
                unsafe {
                    prefix_sum_i32_avx2(&rel, min_delta, &mut cur_avx2, &mut out_avx2);
                }
                assert_eq!(out_avx2, out_scalar, "prefix_sum_i32 mismatch at n={n}");
                assert_eq!(
                    cur_avx2, cur_scalar,
                    "prefix_sum_i32 carry mismatch at n={n}"
                );
            }
        }
    }

    #[test]
    fn delta_binary_packed_i64_scalar_avx2_parity() {
        let specials = [i64::MIN, i64::MAX, -1, 0, 1, -1_000_000_000_000, 999_999];

        for &n in &SIMD_PARITY_LENGTHS {
            let vals: Vec<i64> = (0..n)
                .map(|i| {
                    if i < specials.len() {
                        specials[i]
                    } else {
                        ((i as i64).wrapping_mul(131) ^ ((i as i64) << 7)).wrapping_sub(50_000)
                    }
                })
                .collect();
            let enc = encode_delta_i64(&vals, 128, 4);

            let scalar = decode_delta_binary_packed_inner_with_simd::<i64>(&enc, n, false).unwrap();
            assert_eq!(scalar, vals, "delta i64 scalar mismatch at n={n}");

            let dispatched = decode_delta_binary_packed_i64(&enc, n).unwrap();
            assert_eq!(dispatched, vals, "delta i64 dispatched mismatch at n={n}");

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if has_avx2() {
                let avx2 =
                    decode_delta_binary_packed_inner_with_simd::<i64>(&enc, n, true).unwrap();
                assert_eq!(avx2, scalar, "delta i64 AVX2 vs scalar mismatch at n={n}");

                let rel: Vec<u32> = (0..n)
                    .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0xdead_beef)
                    .collect();
                let mut cur_scalar = i64::MAX - 1024;
                let mut cur_avx2 = cur_scalar;
                let min_delta = -9_876_543_210i64;
                let mut out_scalar = vec![0i64; n];
                let mut out_avx2 = vec![0i64; n];
                prefix_sum_i64_scalar(&rel, min_delta, &mut cur_scalar, &mut out_scalar);
                // SAFETY: guarded by `has_avx2()` above.
                unsafe {
                    prefix_sum_i64_avx2(&rel, min_delta, &mut cur_avx2, &mut out_avx2);
                }
                assert_eq!(out_avx2, out_scalar, "prefix_sum_i64 mismatch at n={n}");
                assert_eq!(
                    cur_avx2, cur_scalar,
                    "prefix_sum_i64 carry mismatch at n={n}"
                );
            }
        }
    }

    #[test]
    fn rle_dictionary_rejects_excess_bit_packed_groups() {
        let dict = vec![10i64, 20, 30, 40];
        let num_values = 5; // max_groups = 1
        let num_groups = 2; // invalid extra group
        let mut page_data = vec![2u8]; // bit_width = 2
        encode_varint(&mut page_data, ((num_groups as u64) << 1) | 1);
        page_data.extend_from_slice(&vec![0u8; num_groups * 2]);

        let page = CompressedPage {
            compression: PageCompression::RleDictionary,
            num_values,
            data: page_data,
            dictionary: Some(dict),
        };
        let err = decode_page_to_i64(&page).unwrap_err();
        assert!(
            matches!(err, BoltError::InvalidArgument(_)),
            "expected InvalidArgument, got {err:?}"
        );
    }

    #[test]
    fn delta_binary_packed_accepts_any_bit_width_for_unneeded_miniblocks() {
        // 5 values -> 1 first value + 4 deltas, so only miniblock 0 is used.
        let mut enc = Vec::new();
        encode_varint(&mut enc, 128); // block_size
        encode_varint(&mut enc, 4); // miniblocks_per_block (32 values each)
        encode_varint(&mut enc, 5); // total_values
        encode_zigzag(&mut enc, 100); // first_value
        encode_zigzag(&mut enc, 1); // min_delta
        enc.extend_from_slice(&[0, 7, 0xFF, 4]); // miniblocks 1..=3 are unneeded and have no body

        assert_eq!(
            decode_delta_binary_packed_i64(&enc, 5).unwrap(),
            vec![100, 101, 102, 103, 104]
        );
        enc.push(0);
        assert!(decode_delta_binary_packed_i64(&enc, 5).is_err());
    }

    #[test]
    fn zstd_with_invalid_validity_bitmap_returns_unsupported() {
        let bad_validity = [0u8; 3]; // num_values=4 expects 1 byte
        assert!(matches!(
            decode_f64_page(PageCompression::Zstd, &[], 4, None, Some(&bad_validity)),
            Err(BoltError::Unsupported(_))
        ));
        assert!(matches!(
            decode_i32_page(PageCompression::Zstd, &[], 4, None, Some(&bad_validity)),
            Err(BoltError::Unsupported(_))
        ));
        assert!(matches!(
            decode_bool_page(PageCompression::Zstd, &[], 4, Some(&bad_validity)),
            Err(BoltError::Unsupported(_))
        ));
    }

    #[test]
    fn decode_snappy_block_rejects_non_canonical_and_overflow_length_varint() {
        // Canonical zero-length block succeeds.
        assert_eq!(decode_snappy_block(&[0x00], 0).unwrap(), Vec::<u8>::new());

        // Overlong trailing 0x00 byte for 0 and for 1 must be rejected.
        assert!(matches!(
            decode_snappy_block(&[0x80, 0x00], 0),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            decode_snappy_block(&[0x81, 0x00, 0x00, b'a'], 1),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            decode_snappy_block(&[0x80, 0x80, 0x80, 0x80, 0x00], 0),
            Err(BoltError::InvalidArgument(_))
        ));

        // 5th byte > 0x0F overflows u32 (must fail during varint decoding, not length match).
        let err_ovf = decode_snappy_block(&[0x80, 0x80, 0x80, 0x80, 0x10], 0).unwrap_err();
        assert!(
            matches!(&err_ovf, BoltError::InvalidArgument(msg) if msg.contains("overflow")),
            "expected snappy length overflow error, got {err_ovf:?}"
        );

        // > 5 bytes must be rejected during varint decoding.
        let err_len = decode_snappy_block(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x00], 0).unwrap_err();
        assert!(
            matches!(&err_len, BoltError::InvalidArgument(msg) if msg.contains("overflow")),
            "expected snappy length overflow error, got {err_len:?}"
        );
    }

    #[test]
    fn rle_dictionary_zero_bit_width_accepts_run_headers() {
        // parquet-mr writes a one-entry dictionary as bit width 0 followed by normal run headers.
        let dict = [42i64];
        assert_eq!(
            decode_rle_dictionary(&[0, 10 << 1], &dict, 10).unwrap(),
            vec![42; 10]
        );
        assert_eq!(
            decode_rle_dictionary(&[0, (1 << 1) | 1, 2 << 1], &dict, 10).unwrap(),
            vec![42; 10]
        );
        assert!(decode_rle_dictionary(&[0, 9 << 1], &dict, 10).is_err());
        assert!(decode_rle_dictionary(&[0, 10 << 1, 0], &dict, 10).is_err());
    }

    fn le_bytes<const N: usize>(vals: &[[u8; N]]) -> Vec<u8> {
        vals.concat()
    }

    #[test]
    fn pages_with_nulls_store_only_non_null_values() {
        // Rows 1, 2 and 5 of 6 are valid; the two padding bits are set and must be ignored.
        let bitmap = [0b1110_0110u8];
        let validity = Some(ValidityBitmap::from_bools(&[
            false, true, true, false, false, true,
        ]));

        let raw = le_bytes(&[1.5f64, -2.0, 3.0].map(f64::to_le_bytes));
        for (compression, data) in [
            (PageCompression::Uncompressed, raw.clone()),
            (PageCompression::Snappy, encode_snappy_literal(&raw)),
        ] {
            let col = decode_f64_page(compression, &data, 6, None, Some(&bitmap)).unwrap();
            assert_eq!(col.values, vec![0.0, 1.5, -2.0, 0.0, 0.0, 3.0]);
            assert_eq!(col.validity, validity);
        }

        let raw = le_bytes(&[7i32, 8, 9].map(i32::to_le_bytes));
        let col =
            decode_i32_page(PageCompression::Uncompressed, &raw, 6, None, Some(&bitmap)).unwrap();
        assert_eq!(col.values, vec![0, 7, 8, 0, 0, 9]);
        assert_eq!(col.validity, validity);

        // Dictionary: bit width 1, RLE run of 2x index 1 then 1x index 0.
        let rle = [1u8, 2 << 1, 1, 1 << 1, 0];
        let col = decode_i32_page(
            PageCompression::RleDictionary,
            &rle,
            6,
            Some(&[10, 20]),
            Some(&bitmap),
        )
        .unwrap();
        assert_eq!(col.values, vec![0, 20, 20, 0, 0, 10]);

        // Three packed bools: true, false, true.
        let col =
            decode_bool_page(PageCompression::Uncompressed, &[0b101], 6, Some(&bitmap)).unwrap();
        assert_eq!(col.values, vec![false, true, false, false, false, true]);
        assert_eq!(col.validity, validity);

        // One stored value per row is not a Parquet page and must not be misread.
        let per_row = [0u8; 6 * 4];
        assert!(decode_i32_page(
            PageCompression::Uncompressed,
            &per_row,
            6,
            None,
            Some(&bitmap)
        )
        .is_err());
        // Bitmap length must match the row count.
        assert!(
            decode_i32_page(PageCompression::Uncompressed, &raw, 9, None, Some(&bitmap)).is_err()
        );
    }

    #[test]
    fn all_null_pages_decode_to_defaults() {
        let bitmap = Some(&[0u8][..]);
        for bit_width in [0u8, 3] {
            let col = decode_f64_page(
                PageCompression::RleDictionary,
                &[bit_width],
                5,
                Some(&[]),
                bitmap,
            )
            .unwrap();
            assert_eq!(col.values, vec![0.0; 5]);
            assert_eq!(col.validity, Some(ValidityBitmap::from_bools(&[false; 5])));
        }
        for compression in [PageCompression::Uncompressed, PageCompression::Snappy] {
            let col = decode_bool_page(compression, &[], 5, bitmap).unwrap();
            assert_eq!(col.values, vec![false; 5]);
        }
        for garbage in [&[33u8][..], &[1, 2]] {
            assert!(decode_i32_page(
                PageCompression::RleDictionary,
                garbage,
                5,
                Some(&[]),
                bitmap
            )
            .is_err());
        }
    }

    #[test]
    fn decode_nullable_column_without_bitmap_rejects_wrong_length() {
        let too_short = decode_nullable_column(3, None, |_stored| Ok(vec![1i64, 2]));
        assert!(matches!(too_short, Err(BoltError::InvalidArgument(_))));

        let too_long = decode_nullable_column(3, None, |_stored| Ok(vec![1i64, 2, 3, 4]));
        assert!(matches!(too_long, Err(BoltError::InvalidArgument(_))));

        let exact = decode_nullable_column(3, None, |_stored| Ok(vec![1i64, 2, 3])).unwrap();
        assert_eq!(exact.values, vec![1, 2, 3]);
        assert_eq!(exact.validity, None);
    }

    #[test]
    fn validity_bitmap_masks_padding_bits_and_tracks_bounds() {
        let a = ValidityBitmap::from_packed(&[0b1111_0101], 5).unwrap();
        let b = ValidityBitmap::from_packed(&[0b0001_0101], 5).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 5);
        assert!(!a.is_empty());
        assert_eq!(a.count_valid(), 3);
        assert_eq!(a.as_bytes(), &[0b0001_0101]);
        assert!(a.is_valid(0));
        assert!(!a.is_valid(1));
        assert!(a.is_valid(2));
        assert!(!a.is_valid(3));
        assert!(a.is_valid(4));
        assert!(!a.is_valid(5));
        assert_eq!(a.to_bool_vec(), vec![true, false, true, false, true]);

        let empty = ValidityBitmap::from_packed(&[], 0).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.count_valid(), 0);
        assert!(!empty.is_valid(0));
    }

    #[test]
    fn decode_snappy_rejects_corrupt_varint_payload_too_short_before_prealloc() {
        // Varint [0x80, 0x80, 0x80, 0x04] declares 4 << 21 = 8 MiB with 0 body bytes.
        let corrupt = [0x80u8, 0x80, 0x80, 0x04];
        let err_block = decode_snappy_block(&corrupt, 8 * 1024 * 1024).unwrap_err();
        assert!(
            matches!(&err_block, BoltError::InvalidArgument(msg) if msg.contains("too short")),
            "expected InvalidArgument(too short) from decode_snappy_block, got {err_block:?}"
        );

        let err_le = decode_snappy_le::<i64>(&corrupt, 1024 * 1024).unwrap_err();
        assert!(
            matches!(&err_le, BoltError::InvalidArgument(msg) if msg.contains("too short")),
            "expected InvalidArgument(too short) from decode_snappy_le, got {err_le:?}"
        );
    }

    #[test]
    fn validity_bitmap_boundary_lengths_with_dirty_padding_bits() {
        for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129] {
            let expected: Vec<bool> = (0..len).map(|i| i % 3 == 0 || i % 7 == 1).collect();
            let from_bools = ValidityBitmap::from_bools(&expected);

            // Dirty every unused padding bit in the final byte with 1s.
            let mut dirty = from_bools.as_bytes().to_vec();
            if len % 8 != 0 {
                let pad_mask = !((1u8 << (len % 8)) - 1);
                *dirty.last_mut().unwrap() |= pad_mask;
            }
            let from_dirty = ValidityBitmap::from_packed(&dirty, len).unwrap();
            assert_eq!(from_dirty, from_bools, "canonical equality at len={len}");
            assert_eq!(from_dirty.len(), len);
            assert_eq!(from_dirty.is_empty(), len == 0);
            assert_eq!(
                from_dirty.count_valid(),
                expected.iter().filter(|&&b| b).count(),
                "count_valid at len={len}"
            );
            for (i, &exp) in expected.iter().enumerate() {
                assert_eq!(from_dirty.is_valid(i), exp, "is_valid({i}) at len={len}");
            }
            assert!(!from_dirty.is_valid(len), "OOB is_valid({len})");
            assert_eq!(
                from_dirty.to_bool_vec(),
                expected,
                "to_bool_vec at len={len}"
            );
            assert_eq!(
                from_dirty.iter().collect::<Vec<_>>(),
                expected,
                "iter at len={len}"
            );

            // All-0xFF packed bytes must mask trailing padding bits so count_valid == len.
            let all_ff = vec![0xFFu8; len.div_ceil(8)];
            let bm_ff = ValidityBitmap::from_packed(&all_ff, len).unwrap();
            assert_eq!(
                bm_ff.count_valid(),
                len,
                "all-0xFF count_valid at len={len}"
            );
            assert_eq!(bm_ff.to_bool_vec(), vec![true; len]);
        }
    }

    #[test]
    fn unpack_8_values_full_width_patterns_and_delta_tail_remainders() {
        for bw in 1..=32u8 {
            let mask = if bw == 32 { u32::MAX } else { (1u32 << bw) - 1 };
            let high_bit = 1u32 << (bw - 1);
            let alt_a = 0xAAAA_AAAAu32 & mask;
            let alt_5 = 0x5555_5555u32 & mask;

            let patterns: [[u32; 8]; 4] = [
                [mask; 8],
                [high_bit; 8],
                [alt_a, alt_5, alt_a, alt_5, alt_a, alt_5, alt_a, alt_5],
                [
                    0,
                    mask,
                    high_bit,
                    alt_a,
                    alt_5,
                    mask ^ high_bit,
                    1 & mask,
                    mask,
                ],
            ];
            for pattern in patterns {
                let packed = pack_u32_lsb(&pattern, bw);
                let mut out = [0u32; 8];
                unpack_8_values(&packed, bw, &mut out);
                assert_eq!(out, pattern, "unpack_8_values mismatch for bw={bw}");
            }
        }

        // Exercise delta tail remainders 1..=7 across representative bit widths (1..=32).
        for bw in [1u8, 2, 7, 8, 9, 15, 16, 17, 24, 31, 32] {
            let mask = if bw == 32 { u32::MAX } else { (1u32 << bw) - 1 };
            let high_bit = 1u32 << (bw - 1);
            for rem in 1..=7usize {
                for base_groups in [0usize, 1] {
                    let num_deltas = base_groups * 8 + rem;
                    let num_values = 1 + num_deltas;
                    let mut vals_i64 = Vec::with_capacity(num_values);
                    let mut cur = 17i64;
                    vals_i64.push(cur);
                    for i in 0..num_deltas {
                        let rel = match i % 4 {
                            0 => mask,
                            1 => high_bit,
                            2 => 0xAAAA_AAAAu32 & mask,
                            _ => 0x5555_5555u32 & mask,
                        };
                        cur = cur.wrapping_add(i64::from(rel));
                        vals_i64.push(cur);
                    }

                    let mut enc = Vec::new();
                    encode_varint(&mut enc, 128);
                    encode_varint(&mut enc, 4);
                    encode_varint(&mut enc, num_values as u64);
                    encode_zigzag(&mut enc, vals_i64[0]);
                    encode_zigzag(&mut enc, 0);
                    enc.extend_from_slice(&[bw, 0, 0, 0]);
                    let mut mb_rels = [0u32; 32];
                    for (i, w) in vals_i64.windows(2).enumerate() {
                        mb_rels[i] = w[1].wrapping_sub(w[0]) as u32;
                    }
                    enc.extend_from_slice(&pack_u32_lsb(&mb_rels, bw));

                    assert_eq!(
                        decode_delta_binary_packed_i64(&enc, num_values).unwrap(),
                        vals_i64,
                        "delta i64 tail mismatch bw={bw} rem={rem} base_groups={base_groups}"
                    );
                    let expected_i32: Vec<i32> = vals_i64.iter().map(|&v| v as i32).collect();
                    assert_eq!(
                        decode_delta_binary_packed_i32(&enc, num_values).unwrap(),
                        expected_i32,
                        "delta i32 tail mismatch bw={bw} rem={rem} base_groups={base_groups}"
                    );
                }
            }
        }
    }

    #[test]
    fn decode_snappy_le_zero_values_handles_valid_and_trailing_garbage() {
        // Canonical zero-length Snappy block succeeds for all three typed decoders.
        let page_ok = CompressedPage {
            compression: PageCompression::Snappy,
            num_values: 0,
            data: vec![0x00],
            dictionary: None,
        };
        assert!(decode_page_to_i64(&page_ok).unwrap().is_empty());
        assert!(
            decode_i32_page(PageCompression::Snappy, &[0x00], 0, None, None)
                .unwrap()
                .values
                .is_empty()
        );
        assert!(
            decode_f64_page(PageCompression::Snappy, &[0x00], 0, None, None)
                .unwrap()
                .values
                .is_empty()
        );

        // Zero declared length followed by trailing literal token must error on all three.
        let trailing = [0x00u8, 0x00, b'x'];
        let page_bad = CompressedPage {
            compression: PageCompression::Snappy,
            num_values: 0,
            data: trailing.to_vec(),
            dictionary: None,
        };
        assert!(matches!(
            decode_page_to_i64(&page_bad),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            decode_i32_page(PageCompression::Snappy, &trailing, 0, None, None),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            decode_f64_page(PageCompression::Snappy, &trailing, 0, None, None),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    mod proptests {
        use super::*;
        use proptest::prelude::*;

        #[derive(Debug, Clone)]
        enum SnappyOp {
            Literal(Vec<u8>),
            Copy {
                offset_frac: u16,
                len: usize,
                use_copy2: bool,
            },
        }

        fn snappy_op_strategy() -> impl Strategy<Value = SnappyOp> {
            prop_oneof![
                proptest::collection::vec(any::<u8>(), 1..=80).prop_map(SnappyOp::Literal),
                (any::<u16>(), 4usize..=64, any::<bool>()).prop_map(
                    |(offset_frac, len, use_copy2)| SnappyOp::Copy {
                        offset_frac,
                        len,
                        use_copy2,
                    }
                ),
            ]
        }

        fn encode_snappy_ops(ops: &[SnappyOp]) -> (Vec<u8>, Vec<u8>) {
            let mut plain = Vec::new();
            let mut body = Vec::new();
            for op in ops {
                match op {
                    SnappyOp::Literal(lit) => {
                        plain.extend_from_slice(lit);
                        if lit.len() <= 60 {
                            body.push(((lit.len() - 1) as u8) << 2);
                        } else {
                            body.push(60 << 2);
                            body.push((lit.len() - 1) as u8);
                        }
                        body.extend_from_slice(lit);
                    }
                    SnappyOp::Copy {
                        offset_frac,
                        len,
                        use_copy2,
                    } => {
                        if plain.is_empty() {
                            continue;
                        }
                        let max_off = if *use_copy2 {
                            plain.len().min(u16::MAX as usize)
                        } else {
                            plain.len().min(2047)
                        };
                        let offset = (usize::from(*offset_frac) % max_off) + 1;
                        let copy_len = (*len).min(if *use_copy2 { 64 } else { 11 });
                        let start = plain.len() - offset;
                        for i in 0..copy_len {
                            plain.push(plain[start + (i % offset)]);
                        }
                        if *use_copy2 {
                            body.push((((copy_len - 1) as u8) << 2) | 0x02);
                            body.extend_from_slice(&(offset as u16).to_le_bytes());
                        } else {
                            let tag =
                                0x01 | (((copy_len - 4) as u8) << 2) | (((offset >> 8) as u8) << 5);
                            body.push(tag);
                            body.push((offset & 0xff) as u8);
                        }
                    }
                }
            }
            let mut encoded = Vec::with_capacity(body.len() + 5);
            encode_varint(&mut encoded, plain.len() as u64);
            encoded.extend_from_slice(&body);
            (encoded, plain)
        }

        proptest! {
            #[test]
            fn decode_snappy_block_never_panics_on_arbitrary_bytes(
                data in proptest::collection::vec(any::<u8>(), 0..=256),
                expected_len in 0usize..=512,
            ) {
                let _ = decode_snappy_block(&data, expected_len);
            }

            #[test]
            fn decode_snappy_block_round_trips_valid_streams(
                ops in proptest::collection::vec(snappy_op_strategy(), 0..=24),
            ) {
                let (encoded, expected) = encode_snappy_ops(&ops);
                let decoded = decode_snappy_block(&encoded, expected.len()).unwrap();
                prop_assert_eq!(decoded, expected);
            }

            #[test]
            fn decode_snappy_le_typed_pages_match_plain_le_decode(
                mut ops in proptest::collection::vec(snappy_op_strategy(), 0..=16),
            ) {
                let (_, unaligned) = encode_snappy_ops(&ops);
                let pad = (8 - (unaligned.len() % 8)) % 8;
                if pad > 0 {
                    ops.push(SnappyOp::Literal(vec![0x5Au8; pad]));
                }
                let (encoded, plain) = encode_snappy_ops(&ops);
                let n64 = plain.len() / 8;
                let n32 = plain.len() / 4;

                let page_i64 = CompressedPage {
                    compression: PageCompression::Snappy,
                    num_values: n64,
                    data: encoded.clone(),
                    dictionary: None,
                };
                let got_i64 = decode_page_to_i64(&page_i64).unwrap();
                let exp_i64 = decode_le_values::<i64>(&plain, n64).unwrap();
                prop_assert_eq!(got_i64, exp_i64);

                let got_i32 = decode_i32_page(PageCompression::Snappy, &encoded, n32, None, None)
                    .unwrap()
                    .values;
                let exp_i32 = decode_le_values::<i32>(&plain, n32).unwrap();
                prop_assert_eq!(got_i32, exp_i32);

                let got_f64: Vec<u64> =
                    decode_f64_page(PageCompression::Snappy, &encoded, n64, None, None)
                        .unwrap()
                        .values
                        .into_iter()
                        .map(f64::to_bits)
                        .collect();
                let exp_f64: Vec<u64> = decode_le_values::<f64>(&plain, n64)
                    .unwrap()
                    .into_iter()
                    .map(f64::to_bits)
                    .collect();
                prop_assert_eq!(got_f64, exp_f64);
            }

            #[test]
            fn decode_rle_dictionary_never_panics_on_arbitrary_bytes(
                bit_width in 0u8..=32,
                rest in proptest::collection::vec(any::<u8>(), 0..=256),
                dict_len in 0usize..=64,
                num_values in 0usize..=128,
            ) {
                let mut data = Vec::with_capacity(1 + rest.len());
                data.push(bit_width);
                data.extend_from_slice(&rest);
                let dict: Vec<i64> = (0..dict_len).map(|i| i as i64).collect();
                let _ = decode_rle_dictionary(&data, &dict, num_values);
            }

            #[test]
            fn decode_delta_binary_packed_never_panics_on_arbitrary_bytes(
                data in proptest::collection::vec(any::<u8>(), 0..=256),
                num_values in 0usize..=128,
            ) {
                let _ = decode_delta_binary_packed_i32(&data, num_values);
                let _ = decode_delta_binary_packed_i64(&data, num_values);
            }
        }
    }
}
