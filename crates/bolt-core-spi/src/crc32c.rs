// SPDX-License-Identifier: Apache-2.0

//! Castagnoli CRC32C checksum with runtime SSE4.2 acceleration and slice-by-4 fallback.

const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn build_table() -> [[u32; 256]; 4] {
    let mut table = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[0][i] = crc;
        i += 1;
    }
    let mut slice = 1usize;
    while slice < 4 {
        let mut j = 0usize;
        while j < 256 {
            let prev = table[slice - 1][j];
            table[slice][j] = (prev >> 8) ^ table[0][(prev & 0xFF) as usize];
            j += 1;
        }
        slice += 1;
    }
    table
}

const CRC32C_TABLES: [[u32; 256]; 4] = build_table();

/// Compute the Castagnoli CRC32C checksum of `bytes`.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("sse4.2") {
        // SAFETY: guarded by runtime `is_x86_feature_detected!("sse4.2")`.
        return unsafe { crc32c_sse42(bytes) };
    }
    crc32c_software(bytes)
}

fn crc32c_software(mut bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    while bytes.len() >= 4 {
        let word = u32::from_le_bytes(bytes[..4].try_into().expect("4 bytes")) ^ crc;
        crc = CRC32C_TABLES[3][(word & 0xFF) as usize]
            ^ CRC32C_TABLES[2][((word >> 8) & 0xFF) as usize]
            ^ CRC32C_TABLES[1][((word >> 16) & 0xFF) as usize]
            ^ CRC32C_TABLES[0][((word >> 24) & 0xFF) as usize];
        bytes = &bytes[4..];
    }
    for &b in bytes {
        crc = (crc >> 8) ^ CRC32C_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    !crc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(mut bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86 as arch;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64 as arch;

    let mut crc = !0u32;
    #[cfg(target_arch = "x86_64")]
    {
        let mut crc64 = u64::from(crc);
        while bytes.len() >= 8 {
            let word = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
            crc64 = arch::_mm_crc32_u64(crc64, word);
            bytes = &bytes[8..];
        }
        crc = crc64 as u32;
    }
    while bytes.len() >= 4 {
        let word = u32::from_le_bytes(bytes[..4].try_into().expect("4 bytes"));
        crc = arch::_mm_crc32_u32(crc, word);
        bytes = &bytes[4..];
    }
    for &b in bytes {
        crc = arch::_mm_crc32_u8(crc, b);
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3720_check_values() {
        assert_eq!(crc32c(b""), 0);
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c_software(b""), 0);
        assert_eq!(crc32c_software(b"123456789"), 0xe306_9283);
    }

    #[test]
    fn hardware_matches_software_across_lengths_and_alignments() {
        let data: Vec<u8> = (0..520).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        for start in 0..8 {
            for len in 0..=512 {
                let slice = &data[start..start + len];
                assert_eq!(crc32c(slice), crc32c_software(slice));
            }
        }
    }
}
