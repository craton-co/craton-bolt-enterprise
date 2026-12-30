// SPDX-License-Identifier: BUSL-1.1

use std::io::Write;

#[cfg(feature = "cuda-stub")]
use bolt_core_spi::DirectStorageSpi;
use bolt_core_spi::{BoltError, DeviceContext, DeviceId, GpuVec, StreamPriority};

#[cfg(not(feature = "cuda-stub"))]
fn test_device_context(device: DeviceId, bytes: usize) -> std::sync::Arc<DeviceContext> {
    use bolt_core_spi::BoltResult;
    use std::sync::Arc;

    #[derive(Debug)]
    struct NoopTestBackend;

    impl bolt_core_spi::DeviceBackend for NoopTestBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }
        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }
        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            Ok(())
        }
    }

    DeviceContext::with_backend(device, bytes, "sm_90", Arc::new(NoopTestBackend))
}

#[cfg(feature = "cuda-stub")]
fn test_device_context(device: DeviceId, bytes: usize) -> std::sync::Arc<DeviceContext> {
    DeviceContext::new(device, bytes, "sm_90")
}
use bolt_gds::{
    decode_page_to_i64, gds_read_async, CompressedPage, CuFileDriver, CuFileDriverKind, GdsFile,
    PageCompression,
};
#[cfg(feature = "cuda-stub")]
use bolt_gds::{GdsDirectStorage, GDS_PAGE_SIZE};
use tempfile::NamedTempFile;

#[cfg(feature = "cuda-stub")]
fn file_uri(path: &std::path::Path) -> String {
    let normalized = path.to_string_lossy().replace('\\', "/");
    if normalized.starts_with('/') {
        format!("file://{normalized}")
    } else {
        format!("file:///{normalized}")
    }
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn push_snappy_literal(out: &mut Vec<u8>, lit: &[u8]) {
    let n = lit.len();
    assert!(n > 0);
    if n <= 60 {
        out.push(((n - 1) as u8) << 2);
    } else if n <= 256 {
        out.push(60 << 2);
        out.push((n - 1) as u8);
    } else {
        let v = (n - 1) as u16;
        out.push(61 << 2);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(lit);
}

#[test]
fn driver_probe_returns_fallback_in_stub_mode() {
    let driver = CuFileDriver::open();
    if cfg!(feature = "cuda-stub") {
        assert_eq!(driver.kind(), CuFileDriverKind::BufferedHostFallback);
    }
    assert_eq!(driver.read_count(), 0);
    assert_eq!(driver.bytes_read(), 0);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn gds_read_async_reads_temp_file_and_tracks_stats() {
    let mut tmp = NamedTempFile::new().unwrap();
    let payload: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
    tmp.write_all(&payload).unwrap();
    tmp.flush().unwrap();

    let driver = CuFileDriver::open();
    let gds = GdsFile::open(tmp.path(), driver.clone()).unwrap();
    assert_eq!(gds.file_len().unwrap(), 1024);

    let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
    let stream = ctx.create_stream(StreamPriority::High);
    let mut dst = GpuVec::<u8>::zeros(&ctx, 256).unwrap();

    let guard = gds_read_async(&gds, 128, dst.view_mut(), &stream).unwrap();
    assert_eq!(guard.bytes_read(), 256);
    assert!(!guard.is_complete());
    let ev = guard.event().clone();

    let n = guard.wait();
    assert_eq!(n, 256);
    assert!(ev.is_complete());
    assert_eq!(dst.copy_to_vec().as_slice(), &payload[128..384]);
    assert_eq!(driver.read_count(), 1);
    assert_eq!(driver.bytes_read(), 256);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn gds_read_guard_drop_synchronizes_event() {
    let mut tmp = NamedTempFile::new().unwrap();
    tmp.write_all(b"bolt-gds-drop-sync").unwrap();
    tmp.flush().unwrap();

    let driver = CuFileDriver::buffered_fallback();
    let gds = GdsFile::open(tmp.path(), driver).unwrap();
    let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_89");
    let stream = ctx.create_stream(StreamPriority::Normal);
    let mut dst = GpuVec::<u8>::zeros(&ctx, 18).unwrap();

    let ev = {
        let guard = gds_read_async(&gds, 0, dst.view_mut(), &stream).unwrap();
        assert!(!guard.is_complete());
        guard.event().clone()
    };
    assert!(ev.is_complete());
    assert_eq!(dst.copy_to_vec().as_slice(), b"bolt-gds-drop-sync");
}

#[test]
fn gds_read_async_rejects_mismatched_context() {
    let mut tmp = NamedTempFile::new().unwrap();
    tmp.write_all(&[7u8; 64]).unwrap();
    tmp.flush().unwrap();

    let driver = CuFileDriver::buffered_fallback();
    let gds = GdsFile::open(tmp.path(), driver).unwrap();
    let c0 = test_device_context(DeviceId(0), 4096);
    let c1 = test_device_context(DeviceId(1), 4096);
    let stream1 = c1.create_stream(StreamPriority::Normal);
    let mut dst0 = GpuVec::<u8>::zeros(&c0, 64).unwrap();

    let err = gds_read_async(&gds, 0, dst0.view_mut(), &stream1)
        .err()
        .expect("context mismatch must fail");
    assert!(matches!(err, BoltError::ContextMismatch { .. }));
}

#[cfg(feature = "cuda-stub")]
#[test]
fn gds_file_aligned_validation() {
    let mut tmp = NamedTempFile::new().unwrap();
    let mut data = vec![0xAAu8; GDS_PAGE_SIZE as usize];
    data.extend(std::iter::repeat_n(0x55u8, GDS_PAGE_SIZE as usize));
    tmp.write_all(&data).unwrap();
    tmp.flush().unwrap();

    let driver = CuFileDriver::buffered_fallback();
    let gds = GdsFile::open_aligned(tmp.path(), driver).unwrap();
    assert!(gds.require_aligned());

    let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
    let stream = ctx.create_stream(StreamPriority::Normal);

    let mut ok_dst = GpuVec::<u8>::zeros(&ctx, GDS_PAGE_SIZE as usize).unwrap();
    let n = gds_read_async(&gds, GDS_PAGE_SIZE, ok_dst.view_mut(), &stream)
        .unwrap()
        .wait();
    assert_eq!(n, GDS_PAGE_SIZE as usize);
    assert!(ok_dst.copy_to_vec().iter().all(|&b| b == 0x55));

    let err_off = gds_read_async(&gds, 1, ok_dst.view_mut(), &stream)
        .err()
        .expect("unaligned offset must fail");
    assert!(matches!(err_off, BoltError::InvalidArgument(_)));

    let mut bad_dst = GpuVec::<u8>::zeros(&ctx, 100).unwrap();
    let err_len = gds_read_async(&gds, 0, bad_dst.view_mut(), &stream)
        .err()
        .expect("unaligned length must fail");
    assert!(matches!(err_len, BoltError::InvalidArgument(_)));
}

#[cfg(feature = "cuda-stub")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_reads_race_atomic_replace_and_invalidate() {
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, SystemTime};

    const PAYLOAD_LEN: usize = 16 * 1024;
    const NUM_UPDATES: u64 = 40;
    const NUM_READERS: usize = 4;

    fn write_generation(staged: &Path, target: &Path, gen: u64, base_time: SystemTime) {
        let mut buf = Vec::with_capacity(PAYLOAD_LEN);
        for _ in 0..(PAYLOAD_LEN / 8) {
            buf.extend_from_slice(&gen.to_le_bytes());
        }
        {
            let mut f = std::fs::File::create(staged).unwrap();
            f.write_all(&buf).unwrap();
            f.set_modified(base_time + Duration::from_secs(gen))
                .unwrap();
        }
        std::fs::rename(staged, target).unwrap();
    }

    fn verify_payload(bytes: &[u8], min_gen: u64, max_gen: u64) -> u64 {
        assert_eq!(bytes.len(), PAYLOAD_LEN, "short or truncated read");
        let gen = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        assert!(
            (min_gen..=max_gen).contains(&gen),
            "stale or out-of-range payload gen {gen}, expected {min_gen}..={max_gen}"
        );
        for chunk in bytes.chunks_exact(8) {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            assert_eq!(word, gen, "torn payload mixing generations");
        }
        gen
    }

    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("race.bin");
    let staged = dir.path().join("race.bin.tmp");
    let base_time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    write_generation(&staged, &target, 1, base_time);

    let driver = CuFileDriver::buffered_fallback();
    let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());

    let max_started_gen = Arc::new(AtomicU64::new(1));
    let committed_gen = Arc::new(AtomicU64::new(1));
    let done = Arc::new(AtomicBool::new(false));
    let total_reads = Arc::new(AtomicUsize::new(0));

    let writer = {
        let max_started_gen = Arc::clone(&max_started_gen);
        let committed_gen = Arc::clone(&committed_gen);
        let done = Arc::clone(&done);
        tokio::task::spawn_blocking(move || {
            for gen in 2..=NUM_UPDATES {
                max_started_gen.store(gen, Ordering::Release);
                write_generation(&staged, &target, gen, base_time);
                committed_gen.store(gen, Ordering::Release);
                std::thread::yield_now();
            }
            done.store(true, Ordering::Release);
        })
    };

    let invalidator = {
        let store = store.clone();
        let done = Arc::clone(&done);
        tokio::spawn(async move {
            while !done.load(Ordering::Acquire) {
                let _ = store.invalidate(Path::new("race.bin"));
                tokio::task::yield_now().await;
            }
        })
    };

    let ctx = DeviceContext::new(DeviceId(0), 256 * 1024, "sm_90");
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let mut handles = Vec::with_capacity(NUM_READERS);
            for _ in 0..NUM_READERS {
                let store = store.clone();
                let ctx = Arc::clone(&ctx);
                let max_started_gen = Arc::clone(&max_started_gen);
                let committed_gen = Arc::clone(&committed_gen);
                let done = Arc::clone(&done);
                let total_reads = Arc::clone(&total_reads);
                handles.push(tokio::task::spawn_local(async move {
                    let mut dst = GpuVec::<u8>::zeros(&ctx, PAYLOAD_LEN).unwrap();
                    let mut local_reads = 0usize;
                    while !done.load(Ordering::Acquire) || local_reads < 2 {
                        let min_gen = committed_gen.load(Ordering::Acquire);
                        match store
                            .read_range_to_vram("race.bin", 0, PAYLOAD_LEN, dst.view_mut())
                            .await
                        {
                            Ok(n) => {
                                let upper_gen = max_started_gen.load(Ordering::Acquire);
                                let buf = dst.copy_to_vec();
                                verify_payload(&buf[..n], min_gen, upper_gen);
                                local_reads += 1;
                            }
                            // NTFS rename replacement can transiently expose NotFound/PermissionDenied
                            // to a racing reader; Unix POSIX rename must stay error-free.
                            Err(BoltError::Io(e))
                                if cfg!(windows)
                                    && matches!(
                                        e.kind(),
                                        std::io::ErrorKind::NotFound
                                            | std::io::ErrorKind::PermissionDenied
                                    ) => {}
                            Err(err) => {
                                panic!("unexpected error during concurrent race: {err:?}")
                            }
                        }
                    }
                    total_reads.fetch_add(local_reads, Ordering::Relaxed);
                }));
            }
            for h in handles {
                h.await.unwrap();
            }
        })
        .await;

    writer.await.unwrap();
    invalidator.await.unwrap();
    assert!(total_reads.load(Ordering::Relaxed) >= NUM_READERS * 2);

    // Final post-race read without manual invalidate() must converge to NUM_UPDATES.
    let mut dst = GpuVec::<u8>::zeros(&ctx, PAYLOAD_LEN).unwrap();
    let n = store
        .read_range_to_vram("race.bin", 0, PAYLOAD_LEN, dst.view_mut())
        .await
        .unwrap();
    let buf = dst.copy_to_vec();
    assert_eq!(
        verify_payload(&buf[..n], NUM_UPDATES, NUM_UPDATES),
        NUM_UPDATES
    );
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn direct_storage_spi_reads_file_uri_and_rejects_remote_scheme() {
    let mut tmp = NamedTempFile::new().unwrap();
    let payload: Vec<u8> = (0..500).map(|i| (i % 256) as u8).collect();
    tmp.write_all(&payload).unwrap();
    tmp.flush().unwrap();

    let driver = CuFileDriver::open();
    let store = GdsDirectStorage::new(driver.clone());
    let spi: &dyn DirectStorageSpi = &store;

    let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
    let mut dst = GpuVec::<u8>::zeros(&ctx, 300).unwrap();

    // Full read via file:// URI.
    let uri = file_uri(tmp.path());
    let n = spi
        .read_range_to_vram(&uri, 100, 200, dst.view_mut())
        .await
        .unwrap();
    assert_eq!(n, 200);
    assert_eq!(&dst.copy_to_vec()[..200], &payload[100..300]);

    // Partial read clamped at EOF.
    let n = spi
        .read_range_to_vram(&tmp.path().to_string_lossy(), 450, 100, dst.view_mut())
        .await
        .unwrap();
    assert_eq!(n, 50);
    assert_eq!(&dst.copy_to_vec()[..50], &payload[450..500]);

    // Length exceeding destination capacity fails cleanly.
    let err = spi
        .read_range_to_vram(&uri, 0, 301, dst.view_mut())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    // Remote URI schemes are rejected explicitly.
    let err = spi
        .read_range_to_vram("s3://bucket/table.parquet", 0, 16, dst.view_mut())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::Unsupported(_)));

    // Non-local file:// authorities (RFC 8089) are rejected.
    for bad_uri in [
        "file://localhost.evil/etc/passwd",
        "file://remotehost/share/data.parquet",
    ] {
        let err = spi
            .read_range_to_vram(bad_uri, 0, 16, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::InvalidArgument(_)));
    }

    // Allowed-root sandboxing permits files inside root and rejects files outside root.
    let root_dir = tmp.path().parent().unwrap().to_path_buf();
    let rooted = GdsDirectStorage::new(std::sync::Arc::clone(&driver)).with_allowed_root(root_dir);
    let n = rooted
        .read_range_to_vram(&uri, 0, 16, dst.view_mut())
        .await
        .unwrap();
    assert_eq!(n, 16);

    let other_dir = tempfile::tempdir().unwrap();
    let other_rooted =
        GdsDirectStorage::new(std::sync::Arc::clone(&driver)).with_allowed_root(other_dir.path());
    let err = other_rooted
        .read_range_to_vram(&uri, 0, 16, dst.view_mut())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::SecurityViolation(_)));

    assert_eq!(driver.read_count(), 3);
    assert_eq!(driver.bytes_read(), 266);
}

#[test]
fn decode_uncompressed_i64_and_errors() {
    let values = vec![0i64, 42, -7, i64::MIN, i64::MAX];
    let mut data = Vec::with_capacity(values.len() * 8);
    for v in &values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    let page = CompressedPage {
        compression: PageCompression::Uncompressed,
        num_values: values.len(),
        data,
        dictionary: None,
    };
    assert_eq!(decode_page_to_i64(&page).unwrap(), values);

    let bad = CompressedPage {
        compression: PageCompression::Uncompressed,
        num_values: 2,
        data: vec![0u8; 9],
        dictionary: None,
    };
    assert!(matches!(
        decode_page_to_i64(&bad),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[test]
fn decode_rle_dictionary_i64() {
    let dict = vec![100i64, -200, 300, 400];

    // bit_width = 0 -> all index 0.
    let zero_bw = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 4,
        data: vec![0u8],
        dictionary: Some(dict.clone()),
    };
    assert_eq!(decode_page_to_i64(&zero_bw).unwrap(), vec![100; 4]);

    // bit_width = 2:
    //   RLE run of 3x dict[2] (header = (3 << 1) | 0 = 6, value = 2)
    //   Bit-packed 1 group of 8 values [0, 1, 2, 3, 1, 0, 0, 0] (last 3 are padding)
    //   header = (1 << 1) | 1 = 3
    //   byte 0: 0b11_10_01_00 = 0xE4; byte 1: 0b00_00_00_01 = 0x01
    let mut data = Vec::new();
    data.push(2);
    push_varint(&mut data, 3 << 1);
    data.push(2);
    push_varint(&mut data, (1 << 1) | 1);
    data.push(0xE4);
    data.push(0x01);

    let page = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 8,
        data,
        dictionary: Some(dict.clone()),
    };
    assert_eq!(
        decode_page_to_i64(&page).unwrap(),
        vec![300, 300, 300, 100, -200, 300, 400, -200]
    );

    // Missing dictionary.
    let missing_dict = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 1,
        data: vec![0u8],
        dictionary: None,
    };
    assert!(matches!(
        decode_page_to_i64(&missing_dict),
        Err(BoltError::InvalidArgument(_))
    ));

    // Out-of-bounds dictionary index.
    let oob_idx = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 1,
        data: vec![2, 1 << 1, 5],
        dictionary: Some(dict.clone()),
    };
    assert!(matches!(
        decode_page_to_i64(&oob_idx),
        Err(BoltError::InvalidArgument(_))
    ));

    // Invalid bit width > 32.
    let bad_bw = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 1,
        data: vec![33],
        dictionary: Some(dict),
    };
    assert!(matches!(
        decode_page_to_i64(&bad_bw),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[test]
fn decode_snappy_i64_literals_and_copies() {
    // Expected: [0x0102030405060708, same, same, 10, 20, 30, 40, 50, 60, 70, 80, same_as_index_0]
    // Exercises: short literal (8B), 1-byte overlapping copy (16B via len=8 twice),
    // extended literal (64B), 2-byte copy (8B), and 4-byte copy (8B).
    let mut expected = vec![0x0102_0304_0506_0708i64; 3];
    for v in 1..=8i64 {
        expected.push(v * 10);
    }
    expected.push(expected[0]);
    expected.push(expected[0]);

    let mut raw = Vec::new();
    for v in &expected {
        raw.extend_from_slice(&v.to_le_bytes());
    }

    let mut snappy = Vec::new();
    push_varint(&mut snappy, raw.len() as u64);
    // 1. Short literal: first 8 bytes (value 0).
    push_snappy_literal(&mut snappy, &raw[0..8]);
    // 2. 1-byte offset copy: len=8, offset=8 (value 1).
    snappy.push(0x01 | (4 << 2));
    snappy.push(8);
    // 3. 1-byte offset copy: len=8, offset=16 (value 2).
    snappy.push(0x01 | (4 << 2));
    snappy.push(16);
    // 4. Extended literal (> 60 bytes): next 64 bytes (values 3..11).
    push_snappy_literal(&mut snappy, &raw[24..88]);
    // 5. 2-byte offset copy: len=8, offset=88 (value 11 == value 0).
    snappy.push(0x02 | (7 << 2));
    snappy.extend_from_slice(&88u16.to_le_bytes());
    // 6. 4-byte offset copy: len=8, offset=96 (value 12 == value 0).
    snappy.push(0x03 | (7 << 2));
    snappy.extend_from_slice(&96u32.to_le_bytes());

    let page = CompressedPage {
        compression: PageCompression::Snappy,
        num_values: expected.len(),
        data: snappy,
        dictionary: None,
    };
    assert_eq!(decode_page_to_i64(&page).unwrap(), expected);

    // Overlapping 1-byte RLE copy: repeat 0x11 eight times.
    let val = 0x1111_1111_1111_1111i64;
    let mut ov = Vec::new();
    push_varint(&mut ov, 8);
    push_snappy_literal(&mut ov, &[0x11]);
    // Copy len=7, offset=1 (overlapping repeat of 0x11).
    ov.push(0x01 | (3 << 2));
    ov.push(1);
    let ov_page = CompressedPage {
        compression: PageCompression::Snappy,
        num_values: 1,
        data: ov,
        dictionary: None,
    };
    assert_eq!(decode_page_to_i64(&ov_page).unwrap(), vec![val]);

    // Corrupt payloads: zip-bomb declared length, zero offset, truncated varint.
    let bad_len = CompressedPage {
        compression: PageCompression::Snappy,
        num_values: 1,
        data: vec![0xff, 0xff, 0x01],
        dictionary: None,
    };
    assert!(matches!(
        decode_page_to_i64(&bad_len),
        Err(BoltError::InvalidArgument(_))
    ));

    let zero_off = CompressedPage {
        compression: PageCompression::Snappy,
        num_values: 1,
        data: vec![8, 0x01 | (4 << 2), 0],
        dictionary: None,
    };
    assert!(matches!(
        decode_page_to_i64(&zero_off),
        Err(BoltError::InvalidArgument(_))
    ));

    let trunc = CompressedPage {
        compression: PageCompression::Snappy,
        num_values: 1,
        data: vec![0x80],
        dictionary: None,
    };
    assert!(matches!(
        decode_page_to_i64(&trunc),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[test]
fn decode_zstd_returns_unsupported() {
    let page = CompressedPage {
        compression: PageCompression::Zstd,
        num_values: 4,
        data: vec![0x28, 0xb5, 0x2f, 0xfd],
        dictionary: None,
    };
    assert!(matches!(
        decode_page_to_i64(&page),
        Err(BoltError::Unsupported(_))
    ));
}

#[test]
fn gds_read_guard_alias_fails_to_compile() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/gds_read_guard_alias.rs");
}

#[tokio::test]
async fn gds_rejects_traversal_and_huge_page_values() {
    #[cfg(feature = "cuda-stub")]
    {
        let driver = CuFileDriver::open();
        let store = GdsDirectStorage::new(driver);
        let ctx = test_device_context(DeviceId(0), 4096);
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        let err = store
            .read_range_to_vram("file:///tmp/../etc/passwd", 0, 8, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::SecurityViolation(_)));
    }

    let huge = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: usize::MAX,
        data: vec![0u8],
        dictionary: Some(vec![1]),
    };
    assert!(matches!(
        decode_page_to_i64(&huge),
        Err(BoltError::InvalidArgument(_))
    ));

    // 64M values with 1-byte bit_width=0 payload must be rejected instead of allocating 512 MiB.
    let oom_bomb = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 64 * 1024 * 1024,
        data: vec![0u8],
        dictionary: Some(vec![7]),
    };
    assert!(matches!(
        decode_page_to_i64(&oom_bomb),
        Err(BoltError::InvalidArgument(_))
    ));

    // Trailing bytes in RleDictionary page are rejected.
    let trailing = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 2,
        data: vec![0u8, 0xFF],
        dictionary: Some(vec![7]),
    };
    assert!(matches!(
        decode_page_to_i64(&trailing),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn direct_storage_spi_handles_uppercase_file_scheme() {
    let mut tmp = NamedTempFile::new().unwrap();
    tmp.write_all(b"UPPERCASE-SCHEME-OK").unwrap();
    tmp.flush().unwrap();

    let driver = CuFileDriver::open();
    let store = GdsDirectStorage::new(driver);
    let ctx = test_device_context(DeviceId(0), 4096);
    let mut dst = GpuVec::<u8>::zeros(&ctx, 19).unwrap();

    let upper_uri = file_uri(tmp.path()).replacen("file://", "FILE://", 1);
    let n = store
        .read_range_to_vram(&upper_uri, 0, 19, dst.view_mut())
        .await
        .expect("FILE:// must be accepted");
    assert_eq!(n, 19);
    assert_eq!(dst.copy_to_vec().as_slice(), b"UPPERCASE-SCHEME-OK");
}

fn pack_bit_group(indices: &[u32; 8], bit_width: u8) -> Vec<u8> {
    let mut out = vec![0u8; bit_width as usize];
    let mut bit_pos = 0usize;
    for &idx in indices {
        for b in 0..bit_width as usize {
            if (idx >> b) & 1 != 0 {
                out[(bit_pos + b) / 8] |= 1u8 << ((bit_pos + b) % 8);
            }
        }
        bit_pos += bit_width as usize;
    }
    out
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn direct_storage_uri_security_encoding_alignment_and_oversized_dst() {
    let dir = tempfile::tempdir().unwrap();
    let spaced_path = dir.path().join("hello world.bin");
    std::fs::write(&spaced_path, b"0123456789").unwrap();

    let driver = CuFileDriver::open();
    let store = GdsDirectStorage::new(driver.clone());
    assert_eq!(store.driver().read_count(), 0);

    let ctx = DeviceContext::new(DeviceId(0), 2 * 1024 * 1024, "sm_90");
    let mut dst = GpuVec::<u8>::zeros(&ctx, 64).unwrap();

    // Reject Windows UNC / network share paths (including mixed separators) to prevent SMB SSRF.
    for unc in [
        r"\\evil-server\share\secret.parquet",
        "//evil-server/share/secret.parquet",
        r"\/evil-server\share\secret.parquet",
        r"/\evil-server\share\secret.parquet",
        "file://///evil-server/share/secret.parquet",
        r"file:///\\evil-server/share/secret.parquet",
        "file:///%5cevil-server/share/secret.parquet",
    ] {
        let err = store
            .read_range_to_vram(unc, 0, 8, dst.view_mut())
            .await
            .unwrap_err();
        assert!(
            matches!(err, BoltError::SecurityViolation(_)),
            "expected SecurityViolation for {unc}, got {err:?}"
        );
    }

    // Empty path and malformed empty file:// URI fail with InvalidArgument.
    for empty in ["", "file://"] {
        let err = store
            .read_range_to_vram(empty, 0, 8, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::InvalidArgument(_)));
    }

    // Percent-encoded space (%20) and file://localhost/... authority succeed.
    let raw_uri = file_uri(&spaced_path);
    let encoded_uri = raw_uri.replace(' ', "%20");
    let n = store
        .read_range_to_vram(&encoded_uri, 0, 10, dst.view_mut())
        .await
        .unwrap();
    assert_eq!(n, 10);
    assert_eq!(&dst.copy_to_vec()[..10], b"0123456789");

    let localhost_uri = encoded_uri.replacen("file:///", "file://localhost/", 1);
    let n = store
        .read_range_to_vram(&localhost_uri, 2, 5, dst.view_mut())
        .await
        .unwrap();
    assert_eq!(n, 5);
    assert_eq!(&dst.copy_to_vec()[..5], b"23456");

    // Encoded traversal (%2e%2e), invalid hex (%ZZ), and truncated escape (%2) are rejected.
    let err = store
        .read_range_to_vram("file:///tmp/%2e%2e/etc/passwd", 0, 8, dst.view_mut())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::SecurityViolation(_)));

    for bad_pct in ["file:///tmp/bad%ZZfile", "file:///tmp/trunc%2"] {
        let err = store
            .read_range_to_vram(bad_pct, 0, 8, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::InvalidArgument(_)));
    }

    // Relative path with allowed_root resolves against allowed_root (not process CWD).
    let rooted = GdsDirectStorage::new(driver.clone()).with_allowed_root(dir.path());
    let n = rooted
        .read_range_to_vram("hello world.bin", 0, 10, dst.view_mut())
        .await
        .unwrap();
    assert_eq!(n, 10);
    assert_eq!(&dst.copy_to_vec()[..10], b"0123456789");

    // Oversized dst buffer against a tiny 10-byte file caps temporary host allocation cleanly.
    let mut big_dst = GpuVec::<u8>::zeros(&ctx, 1024 * 1024).unwrap();
    let n = rooted
        .read_range_to_vram("hello world.bin", 0, 1024 * 1024, big_dst.view_mut())
        .await
        .unwrap();
    assert_eq!(n, 10);
    assert_eq!(&big_dst.copy_to_vec()[..10], b"0123456789");

    // Nonexistent file returns BoltError::Io.
    let err = rooted
        .read_range_to_vram("does-not-exist.bin", 0, 8, dst.view_mut())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::Io(_)));

    // GdsDirectStorage::with_alignment(..., true) enforces 4 KiB alignment and handles short EOF.
    let aligned_store =
        GdsDirectStorage::with_alignment(driver.clone(), true).with_allowed_root(dir.path());
    let mut page_dst = GpuVec::<u8>::zeros(&ctx, GDS_PAGE_SIZE as usize).unwrap();
    let n = aligned_store
        .read_range_to_vram(
            "hello world.bin",
            0,
            GDS_PAGE_SIZE as usize,
            page_dst.view_mut(),
        )
        .await
        .unwrap();
    assert_eq!(n, 10);
    assert_eq!(&page_dst.copy_to_vec()[..10], b"0123456789");

    let err_off = aligned_store
        .read_range_to_vram(
            "hello world.bin",
            1,
            GDS_PAGE_SIZE as usize,
            page_dst.view_mut(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err_off, BoltError::InvalidArgument(_)));

    let err_len = aligned_store
        .read_range_to_vram("hello world.bin", 0, 16, page_dst.view_mut())
        .await
        .unwrap_err();
    assert!(matches!(err_len, BoltError::InvalidArgument(_)));
}

#[test]
fn gds_file_accessors_nonexistent_and_offset_overflow() {
    let driver = CuFileDriver::buffered_fallback();
    let missing = std::env::temp_dir().join("bolt_gds_nonexistent_test_file.bin");
    assert!(matches!(
        GdsFile::open(&missing, driver.clone()),
        Err(BoltError::Io(_))
    ));

    let mut tmp = NamedTempFile::new().unwrap();
    tmp.write_all(b"abcdefgh").unwrap();
    tmp.flush().unwrap();

    let gds = GdsFile::open(tmp.path(), driver).unwrap();
    assert_eq!(gds.path(), tmp.path());
    assert_eq!(gds.driver().read_count(), 0);
    assert!(!gds.require_aligned());

    let ctx = test_device_context(DeviceId(0), 4096);
    let stream = ctx.create_stream(StreamPriority::Normal);
    let mut dst = GpuVec::<u8>::zeros(&ctx, 8).unwrap();

    // Reading at u64::MAX must either fail cleanly (OS EINVAL/overflow) or return 0 bytes without panicking.
    if let Ok(guard) = gds_read_async(&gds, u64::MAX, dst.view_mut(), &stream) {
        assert_eq!(guard.wait(), 0);
    };
}

#[test]
fn decode_rle_dictionary_all_bit_widths_and_error_paths() {
    let dict = vec![10i64, -20, 30, 40];

    // bit_width = 1, 7, 8, 9, 13, 17, 31, 32: test both RLE run and bit-packed group.
    for bit_width in [1u8, 7, 8, 9, 13, 17, 31, 32] {
        let rle_idx: u32 = if bit_width == 1 { 1 } else { 2 };
        let group_indices: [u32; 8] = if bit_width == 1 {
            [0, 1, 1, 0, 1, 0, 0, 1]
        } else {
            [0, 1, 2, 3, 3, 2, 1, 0]
        };

        let mut data = vec![bit_width];
        // RLE run of 3 values.
        push_varint(&mut data, 3 << 1);
        let rle_bytes = (bit_width as usize).div_ceil(8);
        data.extend_from_slice(&rle_idx.to_le_bytes()[..rle_bytes]);
        // Bit-packed 2 groups of 8 values (truncate to 13 remaining values, exercising u64/u32/tail refills).
        push_varint(&mut data, (2 << 1) | 1);
        data.extend_from_slice(&pack_bit_group(&group_indices, bit_width));
        data.extend_from_slice(&pack_bit_group(&group_indices, bit_width));

        let page = CompressedPage {
            compression: PageCompression::RleDictionary,
            num_values: 16,
            data,
            dictionary: Some(dict.clone()),
        };
        let mut expected = vec![dict[rle_idx as usize]; 3];
        for &idx in &group_indices {
            expected.push(dict[idx as usize]);
        }
        for &idx in &group_indices[..5] {
            expected.push(dict[idx as usize]);
        }
        assert_eq!(
            decode_page_to_i64(&page).unwrap(),
            expected,
            "bit_width={bit_width}"
        );
    }

    // num_values == 0: empty payload or a lone bit-width byte succeeds, trailing bytes rejected.
    let empty_ok = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 0,
        data: vec![],
        dictionary: Some(dict.clone()),
    };
    assert!(decode_page_to_i64(&empty_ok).unwrap().is_empty());
    let bit_width_only = CompressedPage {
        data: vec![0x00],
        ..empty_ok
    };
    assert!(decode_page_to_i64(&bit_width_only).unwrap().is_empty());

    let empty_trailing = CompressedPage {
        compression: PageCompression::RleDictionary,
        num_values: 0,
        data: vec![0x00, 0x00],
        dictionary: Some(dict.clone()),
    };
    assert!(matches!(
        decode_page_to_i64(&empty_trailing),
        Err(BoltError::InvalidArgument(_))
    ));

    // Error cases: empty dict, missing bit-width byte, run_len == 0, num_groups == 0,
    // truncated RLE value, truncated bit-packed payload, RLE index exceeding bit_width mask,
    // and trailing bytes after valid decode.
    let error_cases: Vec<(usize, Vec<u8>, Vec<i64>)> = vec![
        (1, vec![0], vec![]),                           // empty dict with num_values > 0
        (1, vec![], dict.clone()),                      // missing bit-width byte
        (2, vec![2, 0, 0], dict.clone()),               // run_len == 0
        (2, vec![2, 1], dict.clone()),                  // num_groups == 0
        (2, vec![9, 2 << 1, 0x01], dict.clone()),       // truncated 2-byte RLE value
        (2, vec![2, (1 << 1) | 1, 0x00], dict.clone()), // truncated bit-packed payload (needs 2B)
        (1, vec![1, 1 << 1, 0x02], dict.clone()),       // index 2 > mask 1 for bit_width=1
        (1, vec![2, 1 << 1, 0x00, 0xFF], dict),         // trailing garbage byte
    ];
    for (num_values, data, d) in error_cases {
        let page = CompressedPage {
            compression: PageCompression::RleDictionary,
            num_values,
            data,
            dictionary: Some(d),
        };
        assert!(matches!(
            decode_page_to_i64(&page),
            Err(BoltError::InvalidArgument(_))
        ));
    }
}

#[test]
fn decode_snappy_extended_literals_and_error_paths() {
    let val = 0x1234_5678_9ABC_DEF0i64;
    let raw = val.to_le_bytes();

    // 3-byte extended literal length (len_code = 62 -> extra_bytes = 3).
    let mut s3 = vec![8u8, 62 << 2, 7, 0, 0];
    s3.extend_from_slice(&raw);
    let p3 = CompressedPage {
        compression: PageCompression::Snappy,
        num_values: 1,
        data: s3,
        dictionary: None,
    };
    assert_eq!(decode_page_to_i64(&p3).unwrap(), vec![val]);

    // 4-byte extended literal length (len_code = 63 -> extra_bytes = 4).
    let mut s4 = vec![8u8, 63 << 2, 7, 0, 0, 0];
    s4.extend_from_slice(&raw);
    let p4 = CompressedPage {
        compression: PageCompression::Snappy,
        num_values: 1,
        data: s4,
        dictionary: None,
    };
    assert_eq!(decode_page_to_i64(&p4).unwrap(), vec![val]);

    // Error paths: output-length exceeded on literal & copy, truncated lengths/offsets, short output.
    let bad_payloads = vec![
        vec![8u8, 60 << 2],                           // truncated extended literal length
        vec![8u8, 7 << 2, 1, 2],                      // truncated literal payload
        vec![8u8, 8 << 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], // literal (9B) exceeds declared 8B
        vec![8u8, 3 << 2, 1, 2, 3, 4, 0x01 | (4 << 2), 4], // copy (8B) exceeds declared 8B
        vec![8u8, 0x01],                              // truncated 1-byte copy offset
        vec![8u8, 0x02, 0x01],                        // truncated 2-byte copy offset
        vec![8u8, 0x03, 0x01, 0x00],                  // truncated 4-byte copy offset
        vec![8u8, 3 << 2, 1, 2, 3, 4],                // decoded 4/8 bytes (short)
    ];
    for data in bad_payloads {
        let page = CompressedPage {
            compression: PageCompression::Snappy,
            num_values: 1,
            data,
            dictionary: None,
        };
        assert!(matches!(
            decode_page_to_i64(&page),
            Err(BoltError::InvalidArgument(_))
        ));
    }
}

#[test]
fn parquet_decoders_never_panic_on_fuzzed_or_truncated_inputs() {
    use bolt_gds::{
        decode_bool_page, decode_byte_stream_split_f64, decode_byte_stream_split_i64,
        decode_delta_binary_packed_i32, decode_delta_binary_packed_i64, decode_f64_page,
        decode_i32_page, decode_validity_bitmap,
    };

    // Deterministic splitmix64 PRNG (zero external deps).
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn fill_bytes(&mut self, buf: &mut [u8]) {
            for chunk in buf.chunks_mut(8) {
                let bytes = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&bytes[..chunk.len()]);
            }
        }
    }

    let mut rng = Rng(0xB017_6D5F_0022_C0DE);
    let counts = [
        0usize,
        1,
        2,
        7,
        8,
        9,
        15,
        16,
        31,
        32,
        33,
        64,
        128,
        1024 * 1024,
        1024 * 1024 + 1,
        usize::MAX,
    ];
    let compressions = [
        PageCompression::Uncompressed,
        PageCompression::Snappy,
        PageCompression::RleDictionary,
        PageCompression::Zstd,
    ];
    let dict_i64_small: Vec<i64> = vec![10, -20, 30, 40];
    let dict_f64_small: Vec<f64> = vec![1.0, -2.5, 0.0, f64::NAN];
    let dict_i32_small: Vec<i32> = vec![1, -2, i32::MIN, i32::MAX];
    let dict_i64_wide: Vec<i64> = (0..257).collect();

    // 1. Random payloads + boundary num_values across every public decoder.
    for iter in 0..512usize {
        let len = (rng.next_u64() as usize) % 129;
        let mut payload = vec![0u8; len];
        rng.fill_bytes(&mut payload);

        let val_len = (rng.next_u64() as usize) % 24;
        let mut validity_buf = vec![0u8; val_len];
        rng.fill_bytes(&mut validity_buf);
        let validity = match iter % 3 {
            0 => None,
            1 => Some(validity_buf.as_slice()),
            _ => Some(&[][..]),
        };

        let num_values = counts[iter % counts.len()];
        let comp = compressions[(iter / 4) % compressions.len()];

        let _ = decode_validity_bitmap(&payload, num_values);
        let _ = decode_delta_binary_packed_i64(&payload, num_values);
        let _ = decode_delta_binary_packed_i32(&payload, num_values);
        let _ = decode_byte_stream_split_f64(&payload, num_values);
        let _ = decode_byte_stream_split_i64(&payload, num_values);
        let _ = decode_bool_page(comp, &payload, num_values, validity);

        let dict_i64 = match iter % 4 {
            0 => None,
            1 => Some(vec![]),
            2 => Some(dict_i64_small.clone()),
            _ => Some(dict_i64_wide.clone()),
        };
        let dict_f64 = match iter % 3 {
            0 => None,
            1 => Some(&[][..]),
            _ => Some(dict_f64_small.as_slice()),
        };
        let dict_i32 = match iter % 3 {
            0 => None,
            1 => Some(&[][..]),
            _ => Some(dict_i32_small.as_slice()),
        };

        let page = CompressedPage {
            compression: comp,
            num_values,
            data: payload.clone(),
            dictionary: dict_i64,
        };
        let _ = decode_page_to_i64(&page);
        let _ = decode_f64_page(comp, &payload, num_values, dict_f64, validity);
        let _ = decode_i32_page(comp, &payload, num_values, dict_i32, validity);
    }

    // 2. Systematic truncation and single-byte mutation of valid seed payloads.
    let mut snappy_seed = Vec::new();
    push_varint(&mut snappy_seed, 32);
    push_snappy_literal(&mut snappy_seed, &[1, 2, 3, 4, 5, 6, 7, 8]);
    snappy_seed.push(0x01 | (4 << 2));
    snappy_seed.push(8);
    snappy_seed.push(0x02 | (7 << 2));
    snappy_seed.extend_from_slice(&16u16.to_le_bytes());
    snappy_seed.push(0x03 | (7 << 2));
    snappy_seed.extend_from_slice(&24u32.to_le_bytes());

    let mut rle_seed = vec![2u8];
    push_varint(&mut rle_seed, 3 << 1);
    rle_seed.push(2);
    push_varint(&mut rle_seed, (1 << 1) | 1);
    rle_seed.extend_from_slice(&[0xE4, 0x01]);

    let mut delta_seed = Vec::new();
    push_varint(&mut delta_seed, 128);
    push_varint(&mut delta_seed, 4);
    push_varint(&mut delta_seed, 5);
    push_varint(&mut delta_seed, 42);
    push_varint(&mut delta_seed, 2);
    delta_seed.extend_from_slice(&[2, 0, 0, 0]);
    delta_seed.extend_from_slice(&[0xE4; 8]);

    for (comp, seed, num_values) in [
        (PageCompression::Snappy, snappy_seed.as_slice(), 4usize),
        (PageCompression::RleDictionary, rle_seed.as_slice(), 8usize),
        (PageCompression::Uncompressed, delta_seed.as_slice(), 5usize),
    ] {
        for cut in 0..=seed.len() {
            let slice = &seed[..cut];
            let page = CompressedPage {
                compression: comp,
                num_values,
                data: slice.to_vec(),
                dictionary: Some(dict_i64_small.clone()),
            };
            let _ = decode_page_to_i64(&page);
            let _ = decode_f64_page(comp, slice, num_values, Some(&dict_f64_small), None);
            let _ = decode_i32_page(comp, slice, num_values, Some(&dict_i32_small), None);
            let _ = decode_bool_page(comp, slice, num_values, None);
            let _ = decode_delta_binary_packed_i64(slice, num_values);
            let _ = decode_delta_binary_packed_i32(slice, num_values);
            let _ = decode_byte_stream_split_f64(slice, num_values);
            let _ = decode_byte_stream_split_i64(slice, num_values);
        }
        for i in 0..seed.len() {
            let mut mutated = seed.to_vec();
            mutated[i] ^= 0xFF;
            let page = CompressedPage {
                compression: comp,
                num_values,
                data: mutated.clone(),
                dictionary: Some(dict_i64_small.clone()),
            };
            let _ = decode_page_to_i64(&page);
            let _ = decode_f64_page(comp, &mutated, num_values, Some(&dict_f64_small), None);
            let _ = decode_i32_page(comp, &mutated, num_values, Some(&dict_i32_small), None);
            let _ = decode_bool_page(comp, &mutated, num_values, None);
            let _ = decode_delta_binary_packed_i64(&mutated, num_values);
            let _ = decode_delta_binary_packed_i32(&mutated, num_values);
            let _ = decode_byte_stream_split_f64(&mutated, num_values);
            let _ = decode_byte_stream_split_i64(&mutated, num_values);
        }
    }
}

#[test]
fn decode_nullable_column_rejects_a_decoder_with_the_wrong_value_count() {
    for count in [1usize, 3] {
        let res = bolt_gds::decode_nullable_column(3, Some(&[0b101]), |_| Ok(vec![7i64; count]));
        assert!(res.is_err(), "{count} values for 2 stored rows");
    }
}
