// SPDX-License-Identifier: BUSL-1.1

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::Arc;

use bolt_core_spi::{
    BoltError, DeviceAllocatorSpi, DeviceId, ExecutionTier, QueryId, QueryMemoryContext, TenantId,
};
use bolt_out_of_core::{
    external_radix_sort, external_radix_sort_f64, grace_hash_join, spillable_group_by_sum,
    Aes256GcmSpillCipher, BlockCipherHook, GroupByConfig, JoinConfig, SortConfig, SpillConfig,
    SpillManager, SpillTier, Watermark, WatermarkedAllocator, NVME_ALIGNMENT,
};
use proptest::prelude::*;
use tempfile::TempDir;

fn test_spill_manager(dir: &TempDir, pinned_bytes: usize, nvme_bytes: usize) -> Arc<SpillManager> {
    Arc::new(
        SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: pinned_bytes,
                nvme_budget_bytes: nvme_bytes,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: NVME_ALIGNMENT,
            },
            None,
        )
        .expect("spill manager"),
    )
}

fn ref_join(build: &[(i64, i64)], probe: &[(i64, i64)]) -> Vec<(i64, i64, i64)> {
    let mut map: HashMap<i64, Vec<i64>> = HashMap::new();
    for &(k, v) in build {
        map.entry(k).or_default().push(v);
    }
    let mut out = Vec::new();
    for &(k, pv) in probe {
        if let Some(bvs) = map.get(&k) {
            for &bv in bvs {
                out.push((k, bv, pv));
            }
        }
    }
    out.sort_unstable();
    out
}

fn ref_group_by(rows: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let mut map: BTreeMap<i64, i64> = BTreeMap::new();
    for &(k, v) in rows {
        map.entry(k)
            .and_modify(|s| *s = s.wrapping_add(v))
            .or_insert(v);
    }
    map.into_iter().collect()
}

#[test]
fn watermark_transitions_green_yellow_red() {
    assert_eq!(Watermark::classify(0, 100), Watermark::Green);
    assert_eq!(Watermark::classify(74, 100), Watermark::Green);
    assert_eq!(Watermark::classify(75, 100), Watermark::Yellow);
    assert_eq!(Watermark::classify(88, 100), Watermark::Yellow);
    assert_eq!(Watermark::classify(89, 100), Watermark::Red);
    assert_eq!(Watermark::classify(100, 100), Watermark::Red);
    assert_eq!(Watermark::classify(0, 0), Watermark::Red);
}

#[test]
fn allocator_yellow_evicts_unpinned_and_red_spills_without_oom() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 4096, 64 * 1024 * 1024);
    let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
    let dev = DeviceId(0);
    alloc.register_device(dev, 1000);

    // Register 300B unpinned + 300B pinned => 60% Green.
    let unpinned_data = vec![0xABu8; 300];
    let unpinned_id = alloc
        .register_cache(dev, unpinned_data.clone())
        .expect("register unpinned");
    let pinned_id = alloc
        .register_cache(dev, vec![0xCDu8; 300])
        .expect("register pinned");
    alloc.pin_cache(dev, pinned_id).expect("pin");
    assert_eq!(alloc.watermark(dev), Watermark::Green);

    // Allocate 200B => projected 800B (80%, Yellow) -> evicts unpinned cache entry to Tier 1/2.
    let spillable_ctx = QueryMemoryContext {
        query_id: QueryId(1),
        tenant_id: TenantId(10),
        operator_name: "hash_join".into(),
        spillable: true,
    };
    let permit = alloc
        .reserve_or_spill(dev, 200, &spillable_ctx)
        .expect("yellow permit");
    assert_eq!(permit.spilled_bytes, 300);
    assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);
    let stats_after_yellow = alloc.device_stats(dev);
    assert_eq!(stats_after_yellow.evictions, 1);
    assert_eq!(stats_after_yellow.evictable_cache_bytes, 0);
    assert_eq!(stats_after_yellow.pinned_bytes, 300);
    assert_eq!(stats_after_yellow.watermark, Watermark::Green);

    // Evicted cache entry must be intact in SpillManager.
    let handle = alloc
        .spilled_cache_handle(dev, unpinned_id)
        .expect("spilled cache handle");
    assert_eq!(spill.restore(&handle).expect("restore"), unpinned_data);

    // Push into Red (>88%): spillable query MUST succeed with GpuOutOfCore & spilled_bytes > 0.
    let raw = alloc
        .allocate(dev, 400, 256, TenantId(10))
        .expect("fill to 900B");
    assert_eq!(alloc.watermark(dev), Watermark::Red);
    let red_permit = alloc
        .reserve_or_spill(dev, 500, &spillable_ctx)
        .expect("red spill permit");
    assert_eq!(red_permit.tier, ExecutionTier::GpuOutOfCore);
    assert!(red_permit.spilled_bytes > 0);
    let stats_after_red = alloc.device_stats(dev);
    assert!(stats_after_red.spill_reservations >= 1);
    assert!(stats_after_red.reserved_spill_bytes > 0);
    // Unused Red permit reservation must NOT inflate actual spill counters.
    assert_eq!(stats_after_red.spills_triggered, 1);
    assert_eq!(stats_after_red.bytes_spilled, 300);

    // Non-spillable query exceeding hard capacity MUST return OutOfMemory.
    let non_spillable_ctx = QueryMemoryContext {
        query_id: QueryId(2),
        tenant_id: TenantId(10),
        operator_name: "pinned_index".into(),
        spillable: false,
    };
    let err = alloc
        .reserve_or_spill(dev, 500, &non_spillable_ctx)
        .expect_err("non-spillable overflow must OOM");
    assert!(matches!(err, BoltError::OutOfMemory { device: 0, .. }));

    alloc.release_allocation(raw);
    alloc.release_reservation(red_permit);
    alloc.release_reservation(permit);
    // Only the 300B pinned cache entry should remain accounted in VRAM (zero leak),
    // and releasing the unused Red permit must not inflate actual spill metrics.
    let final_stats = alloc.device_stats(dev);
    assert_eq!(final_stats.allocated_bytes, 300);
    assert_eq!(final_stats.spills_triggered, 1);
    assert_eq!(final_stats.bytes_spilled, 300);
}

#[test]
fn yellow_reservation_succeeds_when_spill_budget_full_and_nvme_checksum_preserves_entry() {
    let dir = TempDir::new().expect("tempdir");
    // Zero pinned & zero NVMe budget: Yellow eviction fails, but VRAM still has capacity.
    let empty_spill = test_spill_manager(&dir, 0, 0);
    let alloc = WatermarkedAllocator::new(1000, Arc::clone(&empty_spill));
    let dev = DeviceId(0);
    alloc.register_device(dev, 1000);
    alloc
        .register_cache(dev, vec![1u8; 700])
        .expect("70% Green");
    // Exceeding capacity on register_cache is rejected.
    assert!(matches!(
        alloc.register_cache(dev, vec![2u8; 400]),
        Err(BoltError::OutOfMemory { .. })
    ));
    let ctx = QueryMemoryContext {
        query_id: QueryId(99),
        tenant_id: TenantId(1),
        operator_name: "scan".into(),
        spillable: true,
    };
    let yellow = alloc
        .reserve_or_spill(dev, 100, &ctx)
        .expect("80% Yellow fits in VRAM even if spill budget is exhausted");
    assert_eq!(yellow.vram_bytes, 100);
    alloc.release_reservation(yellow);
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 700);

    // Unencrypted NVMe checksum corruption fails restore WITHOUT deleting the entry/file.
    let spill = test_spill_manager(&dir, 0, 16 * 1024 * 1024);
    let handle = spill
        .spill_to_nvme(b"important-spill-payload")
        .expect("spill");
    let path = spill.nvme_file_path(&handle).expect("nvme path");
    let mut raw = std::fs::read(&path).expect("read spill file");
    raw[10] ^= 0xFF;
    std::fs::write(&path, &raw).expect("corrupt spill file");
    assert!(spill.restore(&handle).is_err());
    // File and metadata entry remain intact after failed restore.
    assert!(path.exists());
    assert!(spill.nvme_file_path(&handle).is_some());
    spill.discard(&handle).expect("discard");
}

#[test]
fn encrypted_nvme_spill_roundtrip_alignment_tamper_and_cleanup() {
    let dir = TempDir::new().expect("tempdir");
    let cipher = Arc::new(Aes256GcmSpillCipher::generate().expect("cipher"));
    let spill_path;
    let secret = b"TOP-SECRET-CUSTOMER-SSN-123-45-6789-BOLT-ENTERPRISE";

    {
        let spill = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 64 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: NVME_ALIGNMENT,
            },
            Some(cipher.clone()),
        )
        .expect("encrypted spill mgr");

        let handle = spill.spill_to_nvme(secret).expect("spill to nvme");
        assert_eq!(handle.tier(), SpillTier::Nvme);
        assert!(handle.is_encrypted());
        // Small block is slab-packed with 4 KiB sector alignment (not 4 MiB).
        assert_eq!(handle.stored_bytes(), 4096);

        spill_path = spill.nvme_file_path(&handle).expect("nvme path");
        let meta = fs::metadata(&spill_path).expect("metadata");
        assert!(meta.len() < NVME_ALIGNMENT as u64);

        // On-disk bytes must not expose plaintext substring.
        let disk_head = fs::read(&spill_path).expect("read spill file");
        let head_len = disk_head.len().min(4096);
        assert!(
            !disk_head[..head_len]
                .windows(16)
                .any(|w| secret.windows(16).any(|sw| sw == w)),
            "plaintext leaked to NVMe file"
        );

        // Clean read round-trip succeeds.
        assert_eq!(spill.read(&handle).expect("read decrypted"), secret);

        // Flip a ciphertext byte (right after 8-byte header + 12-byte nonce) -> must fail GCM tag.
        let mut tampered = disk_head;
        tampered[20] ^= 0xFF;
        fs::write(&spill_path, &tampered).expect("write tampered");
        let err = spill.read(&handle).expect_err("tampered read must fail");
        assert!(matches!(err, BoltError::SecurityViolation(_)));

        // Also keep a second file to prove Drop removes un-restored spill files.
        let leftover = spill.spill_to_nvme(b"cleanup-me").expect("leftover spill");
        let leftover_path = spill.nvme_file_path(&leftover).expect("leftover path");
        assert!(leftover_path.exists());
        drop(spill);
        assert!(!leftover_path.exists(), "drop must clean up spill files");
        assert!(!spill_path.exists(), "drop must clean up spill files");
    }
}

#[test]
fn spill_manager_tier1_overflow_and_eviction_to_nvme() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 64, 64 * 1024 * 1024);

    let h1 = spill.spill(&[1u8; 40]).expect("tier 1");
    assert_eq!(h1.tier(), SpillTier::PinnedHost);

    // Overflow pinned budget (40 + 40 > 64) -> automatically goes to NVMe.
    let h2 = spill.spill(&[2u8; 40]).expect("tier 2 overflow");
    assert_eq!(h2.tier(), SpillTier::Nvme);

    // Evict h1 from Tier 1 to Tier 2; original handle remains valid!
    let moved = spill.evict_pinned_to_nvme(40).expect("evict");
    assert_eq!(moved, 40);
    assert_eq!(spill.stats().pinned_used_bytes, 0);
    assert!(spill.nvme_file_path(&h1).is_some());
    assert_eq!(spill.restore(&h1).expect("restore h1"), vec![1u8; 40]);
    assert_eq!(spill.restore(&h2).expect("restore h2"), vec![2u8; 40]);
}

#[test]
fn grace_hash_join_out_of_core_and_extreme_skew() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 512, 1024 * 1024 * 1024);

    let build: Vec<(i64, i64)> = (0..120).map(|i| (i % 30, i)).collect();
    let probe: Vec<(i64, i64)> = (0..150).map(|i| (i % 35, i * 10)).collect();
    let cfg = JoinConfig {
        vram_budget_bytes: 256,
        radix_bits: 2,
        max_recursion_depth: 4,
    };

    let (mut actual, stats) = grace_hash_join(&build, &probe, &cfg, &spill).expect("join");
    actual.sort_unstable();
    assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
    assert!(stats.spilled_partitions > 0);
    assert!(stats.spilled_bytes > 0);
    assert_eq!(actual, ref_join(&build, &probe));

    // Extreme duplicate-key skew: 100% of rows share key 777.
    let skew_build: Vec<(i64, i64)> = (0..40).map(|i| (777, i)).collect();
    let skew_probe: Vec<(i64, i64)> = (0..15).map(|i| (777, i + 100)).collect();
    let (mut skew_actual, skew_stats) =
        grace_hash_join(&skew_build, &skew_probe, &cfg, &spill).expect("skew join");
    skew_actual.sort_unstable();
    assert_eq!(skew_stats.execution_tier, ExecutionTier::GpuOutOfCore);
    assert_eq!(skew_actual.len(), 40 * 15);
    assert_eq!(skew_actual, ref_join(&skew_build, &skew_probe));
}

#[test]
fn spillable_group_by_forced_multi_run_flush() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 512, 256 * 1024 * 1024);

    let rows: Vec<(i64, i64)> = (0..200).map(|i| ((i % 40) - 20, i)).collect();
    let cfg = GroupByConfig {
        table_slots: 8,
        max_load_factor: 0.75,
    };

    let (actual, stats) = spillable_group_by_sum(&rows, &cfg, &spill).expect("group by");
    assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
    assert!(stats.flushes >= 3);
    assert!(stats.spilled_bytes > 0);
    assert_eq!(actual, ref_group_by(&rows));
}

#[test]
fn external_radix_sort_multi_run_kway_merge() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 0, 128 * 1024 * 1024);

    let mut input: Vec<i64> = (0..64).rev().map(|i| i * 3 - 50).collect();
    input.push(i64::MIN);
    input.push(i64::MAX);
    input.push(0);
    input.push(0);
    let mut expected = input.clone();
    expected.sort_unstable();

    let cfg = SortConfig {
        run_budget_bytes: 8 * 8, // 8 i64s per run => >= 8 NVMe runs
    };
    let (actual, stats) = external_radix_sort(&input, &cfg, &spill).expect("sort");
    assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
    assert!(stats.runs_created >= 8);
    assert!(stats.spilled_bytes > 0);
    assert_eq!(actual, expected);

    // Exercise the 8-pass LSD radix sort path (>= 64 elements per run) including extremes & Tier 1 spill.
    let spill_tiered = test_spill_manager(&dir, 4096, 128 * 1024 * 1024);
    let mut large: Vec<i64> = (0..512)
        .map(|i| {
            let x = (i as i64).wrapping_mul(6364136223846793005).wrapping_add(1);
            if i % 3 == 0 {
                -x
            } else {
                x
            }
        })
        .collect();
    large.extend_from_slice(&[i64::MIN, i64::MIN + 1, -1, 0, 0, 1, i64::MAX - 1, i64::MAX]);
    let mut expected_large = large.clone();
    expected_large.sort_unstable();

    let (actual_single, single_stats) = external_radix_sort(
        &large,
        &SortConfig {
            run_budget_bytes: large.len() * 8 * 2,
        },
        &spill_tiered,
    )
    .expect("radix single run");
    assert_eq!(single_stats.runs_created, 1);
    assert_eq!(actual_single, expected_large);

    let (actual_multi, multi_stats) = external_radix_sort(
        &large,
        &SortConfig {
            run_budget_bytes: 128 * 8, // 128 i64s per run => exercises radix sort + multi-run spill
        },
        &spill_tiered,
    )
    .expect("radix multi run");
    assert!(multi_stats.runs_created >= 4);
    assert_eq!(actual_multi, expected_large);
}

#[test]
fn grace_hash_join_incremental_partition_flush() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 8192, 1024 * 1024 * 1024);
    // Enough rows to exceed the incremental flush threshold per partition.
    let build: Vec<(i64, i64)> = (0..600).map(|i| (i % 100, i)).collect();
    let probe: Vec<(i64, i64)> = (0..700).map(|i| (i % 110, i * 2)).collect();
    let cfg = JoinConfig {
        vram_budget_bytes: 1024,
        radix_bits: 2,
        max_recursion_depth: 4,
    };
    let (mut actual, stats) = grace_hash_join(&build, &probe, &cfg, &spill).expect("join");
    actual.sort_unstable();
    assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
    assert!(stats.spilled_partitions > 0);
    assert_eq!(actual, ref_join(&build, &probe));
}

#[test]
fn grace_hash_join_streaming_multi_chunk_probe_matches_reference() {
    let dir = TempDir::new().expect("tempdir");
    // Small pinned budget forces multi-chunk probe spills to overflow onto NVMe too.
    let spill = test_spill_manager(&dir, 4096, 256 * 1024 * 1024);

    // 4 partitions (radix_bits = 2), vram_budget_bytes = 2048 -> ~64 build rows fit per partition,
    // while 200 build rows exceed the top-level budget and trigger Grace partitioning.
    // 1,200 probe rows (~300 per partition) force ~4 spilled probe chunks per partition plus
    // an in-memory probe tail, exercising chunk-at-a-time streaming probe.
    let build: Vec<(i64, i64)> = (0..200).map(|i| (i % 80, i)).collect();
    let probe: Vec<(i64, i64)> = (0..1200).map(|i| ((i * 7) % 95, i * 3)).collect();
    let cfg = JoinConfig {
        vram_budget_bytes: 2048,
        radix_bits: 2,
        max_recursion_depth: 4,
    };

    let (mut actual, stats) =
        grace_hash_join(&build, &probe, &cfg, &spill).expect("streaming join");
    actual.sort_unstable();
    assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
    assert!(stats.spilled_partitions > 0);
    assert!(stats.spilled_bytes > 0);
    assert_eq!(actual, ref_join(&build, &probe));
    assert_eq!(spill.stats().pinned_used_bytes, 0);
    assert_eq!(spill.stats().nvme_used_bytes, 0);
    assert_eq!(spill.stats().nvme_spill_files, 0);
}

#[test]
fn spillable_group_by_max_load_factor_one_terminates_and_allocator_no_race() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 4096, 64 * 1024 * 1024);

    // Regression: max_load_factor == 1.0 previously looped forever once table filled.
    let rows: Vec<(i64, i64)> = (0..10).map(|i| (i, 1)).collect();
    let cfg = GroupByConfig {
        table_slots: 4,
        max_load_factor: 1.0,
    };
    let (actual, stats) = spillable_group_by_sum(&rows, &cfg, &spill).expect("group by");
    assert_eq!(actual, ref_group_by(&rows));
    assert!(stats.flushes >= 1);

    // Regression: concurrent Green reserve_or_spill must never exceed device capacity.
    let alloc = Arc::new(WatermarkedAllocator::new(1000, Arc::clone(&spill)));
    let dev = DeviceId(0);
    alloc.register_device(dev, 1000);
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    for i in 0..4u64 {
        let a = Arc::clone(&alloc);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let ctx = QueryMemoryContext {
                query_id: QueryId(i + 1),
                tenant_id: TenantId(1),
                operator_name: "scan".into(),
                spillable: false,
            };
            b.wait();
            a.reserve_or_spill(dev, 700, &ctx)
        }));
    }
    let permits: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().unwrap())
        .filter_map(Result::ok)
        .collect();
    assert_eq!(permits.len(), 1);
    assert!(alloc.device_stats(dev).allocated_bytes <= 1000);
    for p in permits {
        alloc.release_reservation(p);
    }
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
}

#[test]
fn spill_manager_concurrent_restore_and_discard_never_double_returns() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 0, 64 * 1024 * 1024);
    let payload: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
    let handle = spill.spill_to_nvme(&payload).expect("spill nvme");

    let barrier = Arc::new(std::sync::Barrier::new(6));
    let mut threads = Vec::new();
    for i in 0..6 {
        let s = Arc::clone(&spill);
        let h = handle.clone();
        let b = Arc::clone(&barrier);
        threads.push(std::thread::spawn(move || {
            b.wait();
            if i == 5 {
                let _ = s.discard(&h);
                None
            } else {
                Some(s.restore(&h))
            }
        }));
    }

    let mut successes = 0usize;
    let mut not_founds = 0usize;
    for t in threads {
        if let Some(res) = t.join().unwrap() {
            match res {
                Ok(data) => {
                    assert_eq!(data, payload);
                    successes += 1;
                }
                Err(BoltError::NotFound(_)) => not_founds += 1,
                Err(other) => panic!("unexpected error: {other}"),
            }
        }
    }
    // Either 1 restore won (and discard was a no-op/deferred) or discard won before all restores.
    assert!(successes <= 1);
    assert_eq!(successes + not_founds, 5);
    assert_eq!(spill.stats().nvme_used_bytes, 0);
    assert_eq!(spill.stats().nvme_spill_files, 0);
}

#[test]
fn allocator_unknown_release_overflow_remove_spilled_and_atomic_spill_budget() {
    let dir = TempDir::new().expect("tempdir");
    // Pinned=0, NVMe=4 KiB (exactly one slab sector alignment block).
    let spill = test_spill_manager(&dir, 0, 4096);
    let alloc = Arc::new(WatermarkedAllocator::new(1000, Arc::clone(&spill)));
    let dev = DeviceId(0);
    alloc.register_device(dev, 1000);

    let live = alloc
        .allocate(dev, 900, 256, TenantId(1))
        .expect("allocate 900");
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 900);

    // Releasing an unknown/forged allocation or permit must NOT corrupt allocated_bytes.
    alloc.release_allocation(bolt_core_spi::RawDeviceAllocation {
        device: dev,
        bytes: 900,
        align: 256,
        tenant: TenantId(1),
        handle_id: 999_999,
    });
    alloc.release_reservation(bolt_core_spi::ReservationPermit {
        permit_id: 999_999,
        device: dev,
        tenant: TenantId(1),
        reserved_bytes: 900,
        vram_bytes: 900,
        spilled_bytes: 0,
        tier: ExecutionTier::Gpu,
    });
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 900);

    // usize overflow in capacity check must return OutOfMemory instead of clamping.
    assert!(matches!(
        alloc.allocate(dev, usize::MAX, 256, TenantId(1)),
        Err(BoltError::OutOfMemory { .. })
    ));

    // Concurrent Red reserve_or_spill with 1 slab sector block: only ONE may succeed.
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    for i in 0..4u64 {
        let a = Arc::clone(&alloc);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let ctx = QueryMemoryContext {
                query_id: QueryId(i + 1),
                tenant_id: TenantId(1),
                operator_name: "sort".into(),
                spillable: true,
            };
            b.wait();
            a.reserve_or_spill(dev, 500, &ctx)
        }));
    }
    let permits: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().unwrap())
        .filter_map(Result::ok)
        .collect();
    assert_eq!(permits.len(), 1);
    assert!(permits[0].spilled_bytes <= 500);
    assert_eq!(spill.available_spill_bytes(), 0);
    for p in permits {
        alloc.release_reservation(p);
    }
    assert_eq!(spill.available_spill_bytes(), 4096);
    alloc.release_allocation(live);
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);

    // remove_cache cleans up spilled_cache and discards the underlying SpillHandle.
    let cid = alloc.register_cache(dev, vec![0x42u8; 400]).expect("cache");
    assert_eq!(alloc.evict_unpinned(dev, 400).expect("evict"), 400);
    assert!(alloc.spilled_cache_handle(dev, cid).is_some());
    assert!(alloc.remove_cache(dev, cid));
    assert!(alloc.spilled_cache_handle(dev, cid).is_none());
    assert_eq!(spill.stats().nvme_spill_files, 0);

    // Failed evict_unpinned rollback never allows allocated_bytes > capacity_bytes.
    let zero_spill = test_spill_manager(&dir, 0, 0);
    let rb_alloc = WatermarkedAllocator::new(1000, zero_spill);
    rb_alloc.register_device(dev, 1000);
    rb_alloc.register_cache(dev, vec![1u8; 600]).expect("cache");
    assert!(rb_alloc.evict_unpinned(dev, 600).is_err());
    assert_eq!(rb_alloc.device_stats(dev).allocated_bytes, 600);
    assert_eq!(rb_alloc.device_stats(dev).evictable_cache_bytes, 600);
}

#[test]
fn operators_pack_nvme_chunks_without_amplification() {
    let dir = TempDir::new().expect("tempdir");
    // Pinned=0, NVMe=16 MiB (4 alignment blocks).
    // 100,000 i64s = 800 KiB split into 2 runs of 400 KiB each -> only 2 NVMe blocks (not 25!).
    let spill = test_spill_manager(&dir, 0, 16 * 1024 * 1024);
    let input: Vec<i64> = (0..100_000i64).rev().collect();
    let cfg = SortConfig {
        run_budget_bytes: 50_000 * 8 * 2,
    };
    let (sorted, stats) = external_radix_sort(&input, &cfg, &spill).expect("sort");
    assert_eq!(stats.runs_created, 2);
    assert_eq!(sorted.len(), input.len());
    assert_eq!(sorted[0], 0);
    assert_eq!(*sorted.last().unwrap(), 99_999);
    assert_eq!(spill.stats().spill_ops, 2);
}

#[test]
fn spill_reservation_prevents_oversubscription() {
    let dir = TempDir::new().expect("tempdir");

    // Pinned host tier: reservation leaves only 20 bytes free.
    let spill_pinned = test_spill_manager(&dir, 100, 0);
    let res = spill_pinned.reserve_spill_budget(80).expect("reserve 80");
    assert_eq!(res.pinned_bytes(), 80);
    assert!(matches!(
        spill_pinned.spill(&[1u8; 50]),
        Err(BoltError::OutOfMemory { .. })
    ));
    let h_small = spill_pinned
        .spill(&[2u8; 20])
        .expect("fits in remaining 20");
    assert_eq!(h_small.tier(), SpillTier::PinnedHost);
    spill_pinned.release_spill_budget(res);
    let h_after = spill_pinned.spill(&[3u8; 80]).expect("fits after release");
    assert_eq!(h_after.tier(), SpillTier::PinnedHost);

    // NVMe tier: small reservation occupies the only 4 KiB slab sector block.
    let spill_nvme = test_spill_manager(&dir, 32, 4096);
    let h_pin = spill_nvme.spill(&[4u8; 32]).expect("pin 32");
    assert_eq!(h_pin.tier(), SpillTier::PinnedHost);
    let nvme_res = spill_nvme
        .reserve_spill_budget(1)
        .expect("reserve 1 nvme slab block");
    assert_eq!(nvme_res.nvme_bytes(), 4096);
    assert!(matches!(
        spill_nvme.spill_to_nvme(b"overflow"),
        Err(BoltError::OutOfMemory { .. })
    ));
    assert!(matches!(
        spill_nvme.evict_pinned_to_nvme(32),
        Err(BoltError::OutOfMemory { .. })
    ));
    spill_nvme.release_spill_budget(nvme_res);
    assert_eq!(
        spill_nvme
            .evict_pinned_to_nvme(32)
            .expect("evict after release"),
        32
    );
}

#[test]
fn spill_manager_creates_distinct_directories_with_random_suffix() {
    let dir = TempDir::new().expect("tempdir");
    let _s1 = test_spill_manager(&dir, 0, NVME_ALIGNMENT);
    let _s2 = test_spill_manager(&dir, 0, NVME_ALIGNMENT);

    let mut names: Vec<String> = fs::read_dir(dir.path())
        .expect("read nvme_dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names.len(), 2);
    assert_ne!(names[0], names[1]);
    for name in &names {
        let parts: Vec<&str> = name.split('-').collect();
        assert_eq!(parts.len(), 4, "expected mgr-<pid>-<id>-<rand>, got {name}");
        assert_eq!(parts[0], "mgr");
        assert_eq!(
            parts[3].len(),
            16,
            "expected 16-hex random suffix in {name}"
        );
        assert!(u64::from_str_radix(parts[3], 16).is_ok());
    }
}

#[test]
fn nvme_slab_packing_stores_many_small_blocks_within_modest_budget() {
    let dir = TempDir::new().expect("tempdir");
    // 8 MiB budget: previously failed after just 2 blocks (4 MiB padding each).
    let spill = test_spill_manager(&dir, 0, 8 * 1024 * 1024);

    let mut handles = Vec::with_capacity(500);
    let mut payloads = Vec::with_capacity(500);
    for i in 0..500u32 {
        let data: Vec<u8> = (0..1024)
            .map(|j| ((i.wrapping_mul(31) + j) & 0xFF) as u8)
            .collect();
        let h = spill.spill_to_nvme(&data).expect("slab spill");
        assert_eq!(h.tier(), SpillTier::Nvme);
        assert_eq!(h.stored_bytes(), 4096);
        handles.push(h);
        payloads.push(data);
    }

    // 500 * 4 KiB = 2,048,000 bytes (fits comfortably inside 8 MiB budget).
    assert_eq!(spill.stats().nvme_used_bytes, 500 * 4096);
    assert_eq!(spill.stats().nvme_spill_files, 500);

    // Every block restores byte-for-byte with checksum verification.
    for (h, expected) in handles.iter().zip(payloads.iter()) {
        assert_eq!(spill.restore(h).expect("restore"), *expected);
    }

    // Once all live blocks are released, budget and slab files are freed.
    assert_eq!(spill.stats().nvme_used_bytes, 0);
    assert_eq!(spill.stats().nvme_spill_files, 0);
    let mgr_dirs: Vec<_> = fs::read_dir(dir.path()).expect("read dir").collect();
    assert_eq!(mgr_dirs.len(), 1);
    let remaining_spill_files: Vec<_> = fs::read_dir(mgr_dirs[0].as_ref().unwrap().path())
        .expect("read mgr dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .filter(|name| name != "owner.json")
        .collect();
    assert!(
        remaining_spill_files.is_empty(),
        "expected all slab files removed, found {remaining_spill_files:?}"
    );
}

#[test]
fn grace_hash_join_recursive_skew_streams_probe_chunks_matches_reference() {
    let dir = TempDir::new().expect("tempdir");
    // Tiny pinned budget forces probe chunks onto NVMe slabs while build skew triggers recursion.
    let spill = test_spill_manager(&dir, 256, 8 * 1024 * 1024);

    // Most build rows have distinct keys across buckets, while a hot subset (key 42)
    // plus repeated keys force a partition to exceed vram_budget_bytes and recurse.
    let mut build: Vec<(i64, i64)> = (0..180).map(|i| (i % 12, i)).collect();
    for i in 0..80 {
        build.push((42, 1000 + i));
    }
    let mut probe: Vec<(i64, i64)> = (0..600).map(|i| (i % 15, i * 2)).collect();
    for i in 0..200 {
        probe.push((42, 5000 + i));
    }

    let cfg = JoinConfig {
        vram_budget_bytes: 512,
        radix_bits: 2,
        max_recursion_depth: 4,
    };

    let (mut actual, stats) = grace_hash_join(&build, &probe, &cfg, &spill).expect("skewed join");
    actual.sort_unstable();
    assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
    assert!(stats.max_depth_reached >= 2);
    assert!(stats.spilled_partitions > 0);
    assert_eq!(actual, ref_join(&build, &probe));
    assert_eq!(spill.stats().pinned_used_bytes, 0);
    assert_eq!(spill.stats().nvme_used_bytes, 0);
    assert_eq!(spill.stats().nvme_spill_files, 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_grace_hash_join_matches_reference(
        build in proptest::collection::vec((-12i64..12, -100i64..100), 0..60),
        probe in proptest::collection::vec((-12i64..12, -100i64..100), 0..60),
    ) {
        let dir = TempDir::new().expect("tempdir");
        let spill = test_spill_manager(&dir, 256, 256 * 1024 * 1024);
        let cfg = JoinConfig {
            vram_budget_bytes: 160,
            radix_bits: 2,
            max_recursion_depth: 4,
        };
        let (mut actual, _) = grace_hash_join(&build, &probe, &cfg, &spill).expect("join");
        actual.sort_unstable();
        prop_assert_eq!(actual, ref_join(&build, &probe));
    }

    #[test]
    fn prop_spillable_group_by_matches_reference(
        rows in proptest::collection::vec((-20i64..20, -1000i64..1000), 0..100),
    ) {
        let dir = TempDir::new().expect("tempdir");
        let spill = test_spill_manager(&dir, 256, 256 * 1024 * 1024);
        let cfg = GroupByConfig {
            table_slots: 8,
            max_load_factor: 0.75,
        };
        let (actual, _) = spillable_group_by_sum(&rows, &cfg, &spill).expect("group by");
        prop_assert_eq!(actual, ref_group_by(&rows));
    }

    #[test]
    fn prop_external_sort_matches_reference(
        input in proptest::collection::vec(any::<i64>(), 0..80),
    ) {
        let dir = TempDir::new().expect("tempdir");
        let spill = test_spill_manager(&dir, 0, 128 * 1024 * 1024);
        let cfg = SortConfig {
            run_budget_bytes: 8 * 7,
        };
        let (actual, _) = external_radix_sort(&input, &cfg, &spill).expect("sort");
        let mut expected = input;
        expected.sort_unstable();
        prop_assert_eq!(actual, expected);
    }

    #[test]
    fn prop_external_sort_f64_matches_total_cmp(
        input in proptest::collection::vec(
            prop_oneof![
                Just(-0.0f64),
                Just(0.0f64),
                Just(f64::NEG_INFINITY),
                Just(f64::INFINITY),
                Just(f64::MIN_POSITIVE),
                Just(-f64::MIN_POSITIVE),
                Just(f64::from_bits(1)), // positive subnormal
                Just(f64::from_bits(0x8000_0000_0000_0001)), // negative subnormal
                Just(f64::from_bits(0x7ff8_0000_0000_0000)), // positive quiet NaN
                Just(f64::from_bits(0xfff8_0000_0000_0000)), // negative quiet NaN
                any::<u64>().prop_map(f64::from_bits), // arbitrary bits including NaN payloads
                any::<f64>(),
            ],
            0..120,
        ),
    ) {
        let dir = TempDir::new().expect("tempdir");
        let spill = test_spill_manager(&dir, 0, 128 * 1024 * 1024);
        let cfg = SortConfig {
            run_budget_bytes: 8 * 7,
        };
        let (actual, stats) = external_radix_sort_f64(&input, &cfg, &spill).expect("sort f64");
        if input.len() > 7 {
            prop_assert!(stats.runs_created > 1);
        }
        let mut expected = input;
        expected.sort_by(f64::total_cmp);
        prop_assert_eq!(actual.len(), expected.len());
        for w in actual.windows(2) {
            prop_assert!(w[0].total_cmp(&w[1]) != std::cmp::Ordering::Greater);
        }
        for (a, b) in actual.iter().zip(expected.iter()) {
            prop_assert_eq!(a.total_cmp(b), std::cmp::Ordering::Equal);
        }
    }
}

#[test]
fn spill_with_reservation_end_to_end_pinned_and_nvme() {
    let dir = TempDir::new().expect("tempdir");

    // 1. Tier 2 NVMe: exact 4 KiB budget reserved by Red permit, then spilled without double-counting.
    let spill_nvme = test_spill_manager(&dir, 0, 4096);
    let alloc_nvme = WatermarkedAllocator::new(1000, Arc::clone(&spill_nvme));
    let dev = DeviceId(0);
    alloc_nvme.register_device(dev, 1000);
    let fill = alloc_nvme
        .allocate(dev, 900, 64, TenantId(1))
        .expect("fill to 90%");
    let ctx = QueryMemoryContext {
        query_id: QueryId(10),
        tenant_id: TenantId(1),
        operator_name: "sort".into(),
        spillable: true,
    };
    let permit = alloc_nvme
        .reserve_or_spill(dev, 500, &ctx)
        .expect("red nvme permit");
    assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);
    assert_eq!(spill_nvme.available_spill_bytes(), 0);

    let payload = vec![0x5Au8; 500];
    assert_eq!(alloc_nvme.device_stats(dev).spills_triggered, 0);
    assert_eq!(alloc_nvme.device_stats(dev).bytes_spilled, 0);
    assert_eq!(alloc_nvme.device_stats(dev).spill_reservations, 1);
    let handle = alloc_nvme
        .spill_with_reservation(&permit, &payload)
        .expect("spill using permit reservation must not double-count");
    assert_eq!(alloc_nvme.device_stats(dev).spills_triggered, 1);
    assert_eq!(alloc_nvme.device_stats(dev).bytes_spilled, 500);
    assert_eq!(handle.tier(), SpillTier::Nvme);
    assert_eq!(handle.logical_bytes(), 500);
    assert_eq!(spill_nvme.restore(&handle).expect("restore"), payload);
    alloc_nvme.release_reservation(permit);
    alloc_nvme.release_allocation(fill);
    assert_eq!(spill_nvme.available_spill_bytes(), 4096);
    assert_eq!(alloc_nvme.device_stats(dev).allocated_bytes, 0);

    // 2. Tier 1 PinnedHost: exact 500B budget split across two spills using one permit.
    let spill_pin = test_spill_manager(&dir, 500, 0);
    let alloc_pin = WatermarkedAllocator::new(1000, Arc::clone(&spill_pin));
    alloc_pin.register_device(dev, 1000);
    let fill2 = alloc_pin
        .allocate(dev, 900, 64, TenantId(1))
        .expect("fill2");
    let permit2 = alloc_pin
        .reserve_or_spill(dev, 500, &ctx)
        .expect("red pinned permit");
    assert_eq!(spill_pin.available_spill_bytes(), 0);

    let h1 = alloc_pin
        .spill_with_reservation(&permit2, &[1u8; 200])
        .expect("first pinned spill");
    let h2 = alloc_pin
        .spill_with_reservation(&permit2, &[2u8; 300])
        .expect("second pinned spill");
    assert_eq!(h1.tier(), SpillTier::PinnedHost);
    assert_eq!(h2.tier(), SpillTier::PinnedHost);
    alloc_pin.release_reservation(permit2);
    assert_eq!(spill_pin.restore(&h1).expect("r1"), vec![1u8; 200]);
    assert_eq!(spill_pin.restore(&h2).expect("r2"), vec![2u8; 300]);
    alloc_pin.release_allocation(fill2);
    assert_eq!(spill_pin.available_spill_bytes(), 500);

    // 3. Unknown / released permit is rejected with NotFound.
    let bogus = bolt_core_spi::ReservationPermit {
        permit_id: 999_999,
        device: dev,
        tenant: TenantId(1),
        reserved_bytes: 64,
        vram_bytes: 0,
        spilled_bytes: 64,
        tier: ExecutionTier::GpuOutOfCore,
    };
    assert!(matches!(
        alloc_pin.spill_with_reservation(&bogus, b"nope"),
        Err(BoltError::NotFound(_))
    ));
}

#[test]
fn spill_with_reservation_pinned_releases_unused_nvme_immediately() {
    let dir = TempDir::new().expect("tempdir");
    // Exact 500B pinned + 4096B NVMe budget.
    let spill = test_spill_manager(&dir, 500, 4096);
    let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
    let dev = DeviceId(0);
    alloc.register_device(dev, 1000);
    let fill = alloc.allocate(dev, 900, 64, TenantId(1)).expect("fill");
    let ctx = QueryMemoryContext {
        query_id: QueryId(11),
        tenant_id: TenantId(1),
        operator_name: "agg".into(),
        spillable: true,
    };

    // Occupy pinned budget so the reservation goes entirely to NVMe (100B pinned remains free).
    let blocker = spill.spill(&[0xBBu8; 400]).expect("occupy pinned");
    let permit = alloc
        .reserve_or_spill(dev, 500, &ctx)
        .expect("nvme reservation while pinned is tight");
    assert_eq!(spill.available_spill_bytes(), 100);

    // Free pinned budget so `spill_with_reservation` lands in PinnedHost while `remaining.nvme_bytes > 0`.
    spill.discard(&blocker).expect("free pinned");
    let payload = vec![0xCCu8; 200];
    let handle = alloc
        .spill_with_reservation(&permit, &payload)
        .expect("spill lands in pinned");
    assert_eq!(handle.tier(), SpillTier::PinnedHost);
    // Unused NVMe reservation (4096B) must be released immediately before permit drop/release.
    assert_eq!(spill.available_spill_bytes(), 300 + 4096);

    // Releasing the permit later must not double-subtract NVMe bytes.
    alloc.release_reservation(permit);
    assert_eq!(spill.available_spill_bytes(), 300 + 4096);
    assert_eq!(spill.restore(&handle).expect("restore"), payload);
    spill.discard(&handle).expect("discard");
    alloc.release_allocation(fill);
    assert_eq!(spill.available_spill_bytes(), 500 + 4096);
}

#[test]
fn reserve_spill_budget_rounds_small_and_large_blocks_to_4kib_sector() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 0, 2 * NVME_ALIGNMENT);

    // Zero-byte reservation is a no-op.
    let zero = spill.reserve_spill_budget(0).expect("zero");
    assert_eq!(zero.pinned_bytes(), 0);
    assert_eq!(zero.nvme_bytes(), 0);

    // Small block (< 4 MiB) aligns to 4 KiB slab sector, not 4 MiB.
    let small = spill.reserve_spill_budget(100).expect("small");
    assert_eq!(small.pinned_bytes(), 0);
    assert_eq!(small.nvme_bytes(), 4096);
    spill.release_spill_budget(small);

    // Large block (>= 4 MiB) also takes one extra sector for its frame, not another 4 MiB.
    let large = spill.reserve_spill_budget(NVME_ALIGNMENT).expect("large");
    assert_eq!(large.nvme_bytes(), NVME_ALIGNMENT + 4096);
    spill.release_spill_budget(large);
    assert_eq!(spill.available_spill_bytes(), 2 * NVME_ALIGNMENT);
}

#[test]
fn concurrent_nvme_read_with_discard_and_restore_no_race() {
    let dir = TempDir::new().expect("tempdir");
    // Use 8 KiB alignment to test both slab-packed and standalone full-file NVMe paths.
    let spill = Arc::new(
        SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 8192,
            },
            None,
        )
        .expect("spill"),
    );

    for payload_len in [1024usize, 10_000usize] {
        let payload: Vec<u8> = (0..payload_len).map(|i| (i % 251) as u8).collect();

        // Race read() vs discard().
        for _ in 0..8 {
            let handle = spill.spill_to_nvme(&payload).expect("spill");
            let barrier = Arc::new(std::sync::Barrier::new(5));
            let mut threads = Vec::new();
            for i in 0..5 {
                let s = Arc::clone(&spill);
                let h = handle.clone();
                let b = Arc::clone(&barrier);
                let expected = payload.clone();
                threads.push(std::thread::spawn(move || {
                    b.wait();
                    if i == 0 {
                        s.discard(&h).expect("discard");
                    } else {
                        match s.read(&h) {
                            Ok(data) => assert_eq!(data, expected),
                            Err(BoltError::NotFound(_)) => {}
                            Err(other) => panic!("unexpected read vs discard error: {other}"),
                        }
                    }
                }));
            }
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(spill.stats().nvme_used_bytes, 0);
            assert_eq!(spill.stats().nvme_spill_files, 0);
        }

        // Race read() vs restore().
        for _ in 0..8 {
            let handle = spill.spill_to_nvme(&payload).expect("spill");
            let barrier = Arc::new(std::sync::Barrier::new(5));
            let mut threads = Vec::new();
            for i in 0..5 {
                let s = Arc::clone(&spill);
                let h = handle.clone();
                let b = Arc::clone(&barrier);
                let expected = payload.clone();
                threads.push(std::thread::spawn(move || {
                    b.wait();
                    if i == 0 {
                        assert_eq!(s.restore(&h).expect("restore"), expected);
                    } else {
                        match s.read(&h) {
                            Ok(data) => assert_eq!(data, expected),
                            Err(BoltError::NotFound(_)) => {}
                            Err(other) => panic!("unexpected read vs restore error: {other}"),
                        }
                    }
                }));
            }
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(spill.stats().nvme_used_bytes, 0);
            assert_eq!(spill.stats().nvme_spill_files, 0);
        }
    }
}

#[test]
fn allocator_align_validation_cache_lifecycle_eviction_oom_and_multi_device() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 4096, 64 * 1024);
    let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
    assert_eq!(
        alloc.spill_manager().config().pinned_host_budget_bytes,
        4096
    );

    let dev0 = DeviceId(0);
    let dev1 = DeviceId(1);
    let dev_missing = DeviceId(99);

    // Unregistered device defaults.
    assert_eq!(alloc.watermark(dev_missing), Watermark::Green);
    assert_eq!(alloc.device_stats(dev_missing).capacity_bytes, 1000);
    assert!(!alloc.remove_cache(dev_missing, 1));
    assert_eq!(alloc.evict_unpinned(dev_missing, 100).expect("empty"), 0);
    assert!(matches!(
        alloc.pin_cache(dev_missing, 1),
        Err(BoltError::NotFound(_))
    ));
    assert!(matches!(
        alloc.unpin_cache(dev_missing, 1),
        Err(BoltError::NotFound(_))
    ));

    // Invalid align rejected with InvalidArgument.
    assert!(matches!(
        alloc.allocate(dev0, 64, 0, TenantId(1)),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        alloc.allocate(dev0, 64, 3, TenantId(1)),
        Err(BoltError::InvalidArgument(_))
    ));

    // Register & update device capacity, verify register_device_if_absent preserves existing entry.
    alloc.register_device(dev0, 500);
    alloc.register_device_if_absent(dev0, 9999);
    assert_eq!(alloc.device_stats(dev0).capacity_bytes, 500);
    alloc.register_device(dev0, 1000);
    alloc.register_device_if_absent(dev1, 1000);
    assert_eq!(alloc.device_stats(dev1).capacity_bytes, 1000);

    let c1 = alloc.register_cache(dev0, vec![0x11u8; 200]).expect("c1");
    let c2 = alloc.register_cache(dev0, vec![0x22u8; 200]).expect("c2");
    assert!(matches!(
        alloc.pin_cache(dev0, 999_999),
        Err(BoltError::NotFound(_))
    ));
    assert!(matches!(
        alloc.unpin_cache(dev0, 999_999),
        Err(BoltError::NotFound(_))
    ));

    alloc.pin_cache(dev0, c1).expect("pin c1");
    assert_eq!(alloc.device_stats(dev0).pinned_bytes, 200);
    // Zero target_bytes is a no-op.
    assert_eq!(alloc.evict_unpinned(dev0, 0).expect("zero"), 0);
    // Remove resident unpinned c2 directly.
    assert!(alloc.remove_cache(dev0, c2));
    assert_eq!(alloc.device_stats(dev0).evictable_cache_bytes, 0);

    // Pinned c1 cannot be evicted until unpinned.
    assert_eq!(alloc.evict_unpinned(dev0, 200).expect("pinned"), 0);
    alloc.unpin_cache(dev0, c1).expect("unpin c1");
    assert_eq!(alloc.device_stats(dev0).pinned_bytes, 0);
    assert_eq!(alloc.device_stats(dev0).evictable_cache_bytes, 200);
    assert_eq!(alloc.evict_unpinned(dev0, 200).expect("evict c1"), 200);

    let h = alloc
        .take_spilled_cache_handle(dev0, c1)
        .expect("take spilled handle");
    assert!(alloc.take_spilled_cache_handle(dev0, c1).is_none());
    assert_eq!(spill.restore(&h).expect("restore c1"), vec![0x11u8; 200]);

    // Remove resident pinned entry decrements pinned_bytes.
    let c3 = alloc.register_cache(dev0, vec![0x33u8; 100]).expect("c3");
    alloc.pin_cache(dev0, c3).expect("pin c3");
    assert!(alloc.remove_cache(dev0, c3));
    assert_eq!(alloc.device_stats(dev0).allocated_bytes, 0);
    assert_eq!(alloc.device_stats(dev0).pinned_bytes, 0);

    // Multi-device isolation: filling dev0 to Red does not affect dev1.
    let raw0 = alloc
        .allocate(dev0, 900, 64, TenantId(1))
        .expect("dev0 red");
    assert_eq!(alloc.watermark(dev0), Watermark::Red);
    assert_eq!(alloc.watermark(dev1), Watermark::Green);
    assert_eq!(alloc.device_stats(dev1).allocated_bytes, 0);

    // Non-spillable Red reservation that still fits in VRAM capacity succeeds.
    let non_spill = QueryMemoryContext {
        query_id: QueryId(5),
        tenant_id: TenantId(1),
        operator_name: "lookup".into(),
        spillable: false,
    };
    let p_red_fit = alloc
        .reserve_or_spill(dev0, 50, &non_spill)
        .expect("fits in remaining 100B");
    assert_eq!(p_red_fit.tier, ExecutionTier::Gpu);
    alloc.release_reservation(p_red_fit);
    alloc.release_allocation(raw0);

    // evict_unpinned OOM must report actual device ID, not u32::MAX.
    let zero_spill = test_spill_manager(&dir, 0, 0);
    let oom_alloc = WatermarkedAllocator::new(1000, zero_spill);
    let dev7 = DeviceId(7);
    oom_alloc.register_device(dev7, 1000);
    oom_alloc
        .register_cache(dev7, vec![0x99u8; 400])
        .expect("cache dev7");
    let err = oom_alloc
        .evict_unpinned(dev7, 400)
        .expect_err("zero spill budget must OOM");
    assert!(
        matches!(err, BoltError::OutOfMemory { device: 7, .. }),
        "expected OutOfMemory for device 7, got {err:?}"
    );
}

#[test]
fn spill_security_cross_instance_aad_rejection_and_cipher_edge_cases() {
    let dir = TempDir::new().expect("tempdir");

    // Zero alignment rejected.
    assert!(matches!(
        SpillManager::new(
            SpillConfig {
                nvme_alignment: 0,
                ..SpillConfig::default()
            },
            None,
        ),
        Err(BoltError::InvalidArgument(_))
    ));

    // Deterministic key constructor, Debug impl, and truncated ciphertext rejection.
    let cipher = Arc::new(Aes256GcmSpillCipher::new([0x42u8; 32]));
    assert!(format!("{cipher:?}").contains("Aes256GcmSpillCipher"));
    assert!(matches!(
        cipher.decrypt(&[0u8; 10], b"aad"),
        Err(BoltError::SecurityViolation(_))
    ));

    // Cross-instance AAD binding: two SpillManagers sharing one cipher must reject swapped files.
    let cfg = SpillConfig {
        pinned_host_budget_bytes: 0,
        nvme_budget_bytes: 1024 * 1024,
        nvme_dir: dir.path().to_path_buf(),
        nvme_alignment: 8192,
    };
    let mgr1 = SpillManager::new(
        cfg.clone(),
        Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
    )
    .expect("mgr1");
    let mgr2 = SpillManager::new(cfg, Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>))
        .expect("mgr2");
    assert!(format!("{mgr1:?}").contains("SpillManager"));

    // Both handles get id == 1 and standalone 8 KiB+ encrypted files.
    let payload = vec![0xABu8; 9000];
    let h1 = mgr1.spill_to_nvme(&payload).expect("spill mgr1");
    let h2 = mgr2.spill_to_nvme(&payload).expect("spill mgr2");
    assert_eq!(h1.id(), h2.id());
    assert_eq!(mgr1.read(&h1).expect("read mgr1"), payload);

    // Substitute mgr1's ciphertext file into mgr2's file path: AAD instance_id mismatch must fail!
    let path1 = mgr1.nvme_file_path(&h1).expect("path1");
    let path2 = mgr2.nvme_file_path(&h2).expect("path2");
    let raw1 = fs::read(&path1).expect("read path1");
    fs::write(&path2, &raw1).expect("overwrite path2");
    let err = mgr2
        .read(&h2)
        .expect_err("cross-instance ciphertext substitution must fail AAD check");
    assert!(matches!(err, BoltError::SecurityViolation(_)));

    // PinnedHost read & discard + unknown handle read/discard.
    let pin_mgr = test_spill_manager(&dir, 1024, 0);
    let hp = pin_mgr.spill(b"pinned-data").expect("pin");
    assert_eq!(pin_mgr.read(&hp).expect("read pin"), b"pinned-data");
    pin_mgr.discard(&hp).expect("discard pin");
    assert!(matches!(pin_mgr.read(&hp), Err(BoltError::NotFound(_))));
    pin_mgr.discard(&hp).expect("idempotent discard");
}

#[test]
fn operators_reject_invalid_configs_and_handle_empty_inputs() {
    let dir = TempDir::new().expect("tempdir");
    let spill = test_spill_manager(&dir, 4096, 64 * 1024 * 1024);

    // Grace Hash Join invalid configs + empty input.
    assert!(matches!(
        grace_hash_join(
            &[],
            &[],
            &JoinConfig {
                vram_budget_bytes: 0,
                ..JoinConfig::default()
            },
            &spill,
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        grace_hash_join(
            &[],
            &[],
            &JoinConfig {
                radix_bits: 0,
                ..JoinConfig::default()
            },
            &spill,
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        grace_hash_join(
            &[],
            &[],
            &JoinConfig {
                radix_bits: 16,
                ..JoinConfig::default()
            },
            &spill,
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    let (empty_join, _) =
        grace_hash_join(&[], &[(1, 2)], &JoinConfig::default(), &spill).expect("empty join");
    assert!(empty_join.is_empty());

    // Group By invalid configs + in-VRAM path.
    assert!(matches!(
        spillable_group_by_sum(
            &[],
            &GroupByConfig {
                table_slots: 1,
                ..GroupByConfig::default()
            },
            &spill,
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        spillable_group_by_sum(
            &[],
            &GroupByConfig {
                max_load_factor: 0.0,
                ..GroupByConfig::default()
            },
            &spill,
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        spillable_group_by_sum(
            &[],
            &GroupByConfig {
                max_load_factor: f64::NAN,
                ..GroupByConfig::default()
            },
            &spill,
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    let (gb_small, gb_stats) = spillable_group_by_sum(
        &[(1, 10), (1, 5), (2, 3)],
        &GroupByConfig::default(),
        &spill,
    )
    .expect("in-vram group by");
    assert_eq!(gb_stats.execution_tier, ExecutionTier::Gpu);
    assert_eq!(gb_small, vec![(1, 15), (2, 3)]);

    // External Radix Sort invalid config + empty input + many-run bounded merge chunking.
    assert!(matches!(
        external_radix_sort(
            &[],
            &SortConfig {
                run_budget_bytes: 7
            },
            &spill
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    let (empty_sort, _) = external_radix_sort(&[], &SortConfig::default(), &spill).expect("empty");
    assert!(empty_sort.is_empty());

    let small_align_spill = Arc::new(
        SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 4 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .expect("small align"),
    );
    let input: Vec<i64> = (0..500i64).rev().collect();
    let (sorted, stats) = external_radix_sort(
        &input,
        &SortConfig {
            run_budget_bytes: 25 * 8, // 20 runs
        },
        &small_align_spill,
    )
    .expect("many-run sort");
    assert_eq!(stats.runs_created, 20);
    assert_eq!(sorted, (0..500i64).collect::<Vec<_>>());
}

#[test]
fn multi_pass_bounded_fan_in_merge_handles_over_64_runs() {
    let dir = TempDir::new().expect("tempdir");
    // Tiny 4 KiB alignment, zero pinned budget forces every run onto NVMe slabs.
    let spill = Arc::new(
        SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .expect("spill"),
    );

    // 1. external_radix_sort with 150 runs (> 64 fan-in cap).
    let input: Vec<i64> = (0..150i64).rev().map(|i| i * 5 - 300).collect();
    let mut expected_sort = input.clone();
    expected_sort.sort_unstable();
    let (sorted, sort_stats) = external_radix_sort(
        &input,
        &SortConfig {
            run_budget_bytes: 8, // 1 i64 per run => 150 runs
        },
        &spill,
    )
    .expect("150-run sort");
    assert_eq!(sort_stats.runs_created, 150);
    assert_eq!(sorted, expected_sort);
    assert_eq!(spill.stats().nvme_used_bytes, 0);
    assert_eq!(spill.stats().nvme_spill_files, 0);

    // 2. spillable_group_by_sum with > 64 flushed runs and duplicate keys across runs.
    let rows: Vec<(i64, i64)> = (0..220i64).map(|i| (i % 150, i + 1)).collect();
    let (grouped, gb_stats) = spillable_group_by_sum(
        &rows,
        &GroupByConfig {
            table_slots: 2, // threshold = 1 => flushes on almost every new key (> 100 runs)
            max_load_factor: 0.75,
        },
        &spill,
    )
    .expect("multi-pass group by");
    assert!(
        gb_stats.flushes > 64,
        "expected > 64 flushes, got {}",
        gb_stats.flushes
    );
    assert_eq!(grouped, ref_group_by(&rows));
    assert_eq!(spill.stats().nvme_used_bytes, 0);
    assert_eq!(spill.stats().nvme_spill_files, 0);
}

#[test]
fn slab_corrupted_header_bounded_to_slot_and_spillable_red_survives_cache_eviction_oom() {
    let dir = TempDir::new().expect("tempdir");

    // 1. Multi-block slab: inflating block 0's header payload_len beyond its 4 KiB slot
    //    must be rejected even though the slab file itself is larger than 4 KiB.
    let spill = test_spill_manager(&dir, 0, 1024 * 1024);
    let h1 = spill.spill_to_nvme(b"block-one-data").expect("spill 1");
    let h2 = spill.spill_to_nvme(b"block-two-data").expect("spill 2");
    let slab_path = spill.nvme_file_path(&h1).expect("slab path");
    assert_eq!(slab_path, spill.nvme_file_path(&h2).expect("same slab"));
    let mut raw = fs::read(&slab_path).expect("read slab");
    assert!(raw.len() > 4096);
    // Overwrite block 0's 8-byte payload_len header to 4096 (exceeds 4096 - 8 slot cap, <= file_len).
    raw[..8].copy_from_slice(&4096u64.to_le_bytes());
    fs::write(&slab_path, &raw).expect("write corrupted slab");
    assert!(spill.read(&h1).is_err());
    // Block 2 in the same slab remains readable and intact.
    assert_eq!(spill.restore(&h2).expect("restore h2"), b"block-two-data");
    spill.discard(&h1).expect("discard h1");

    // 2. Spillable Red reservation succeeds even when unpinned cache eviction fails with OOM
    //    because the unpinned cache entry (400B) exceeds remaining spill budget (200B).
    let tight_spill = test_spill_manager(&dir, 200, 0);
    let alloc = WatermarkedAllocator::new(1000, Arc::clone(&tight_spill));
    let dev = DeviceId(0);
    alloc.register_device(dev, 1000);
    let fill = alloc
        .allocate(dev, 500, 64, TenantId(1))
        .expect("alloc 500");
    let _cache = alloc
        .register_cache(dev, vec![0xAAu8; 400])
        .expect("cache 400");
    let ctx = QueryMemoryContext {
        query_id: QueryId(77),
        tenant_id: TenantId(1),
        operator_name: "hash_join".into(),
        spillable: true,
    };
    let permit = alloc
        .reserve_or_spill(dev, 200, &ctx)
        .expect("spillable reservation must succeed by spilling needed_bytes");
    assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);
    assert_eq!(permit.spilled_bytes, 200);
    assert_eq!(permit.vram_bytes, 0);
    alloc.release_reservation(permit);
    alloc.release_allocation(fill);

    // 3. Unregistered device with zero default capacity reports Watermark::Red consistently.
    let zero_alloc = WatermarkedAllocator::new(0, tight_spill);
    assert_eq!(zero_alloc.watermark(DeviceId(9)), Watermark::Red);
    assert_eq!(
        zero_alloc.device_stats(DeviceId(9)).watermark,
        Watermark::Red
    );
}

#[test]
fn partial_eviction_failure_still_allows_allocation_and_non_spillable_reservation() {
    let dir = TempDir::new().expect("tempdir");
    // Spill budget holds only 200B (enough for ONE 200B cache victim, not both).
    let spill = test_spill_manager(&dir, 200, 0);
    let alloc = WatermarkedAllocator::new(1000, spill);
    let dev = DeviceId(0);
    alloc.register_device(dev, 1000);

    let fill = alloc
        .allocate(dev, 500, 64, TenantId(1))
        .expect("alloc 500");
    let c1 = alloc.register_cache(dev, vec![1u8; 200]).expect("cache 1");
    let c2 = alloc.register_cache(dev, vec![2u8; 200]).expect("cache 2");

    // allocate(200) projects 1100 > 1000 and tries to evict 351B (both c1 and c2).
    // c1 evicts (freeing 200B -> allocated=700B), c2 fails with OOM.
    // The 200B allocation fits (700 + 200 = 900 <= 1000) and must succeed!
    let extra = alloc
        .allocate(dev, 200, 64, TenantId(1))
        .expect("partial eviction freed enough VRAM for allocate(200)");
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 900);
    assert!(alloc.spilled_cache_handle(dev, c1).is_some());
    assert!(alloc.spilled_cache_handle(dev, c2).is_none());

    alloc.release_allocation(extra);
    alloc.release_allocation(fill);
    let _ = alloc.remove_cache(dev, c1);
    let _ = alloc.remove_cache(dev, c2);
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);

    // Same scenario for non-spillable reserve_or_spill(200).
    let fill2 = alloc
        .allocate(dev, 500, 64, TenantId(1))
        .expect("alloc 500 again");
    let c3 = alloc.register_cache(dev, vec![3u8; 200]).expect("cache 3");
    let c4 = alloc.register_cache(dev, vec![4u8; 200]).expect("cache 4");
    let ctx = QueryMemoryContext {
        query_id: QueryId(88),
        tenant_id: TenantId(1),
        operator_name: "lookup".into(),
        spillable: false,
    };
    let permit = alloc
        .reserve_or_spill(dev, 200, &ctx)
        .expect("partial eviction freed enough VRAM for non-spillable reserve_or_spill(200)");
    assert_eq!(permit.vram_bytes, 200);
    assert_eq!(permit.spilled_bytes, 200);
    assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);
    alloc.release_reservation(permit);
    alloc.release_allocation(fill2);
    let _ = alloc.remove_cache(dev, c3);
    let _ = alloc.remove_cache(dev, c4);
    assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
}
