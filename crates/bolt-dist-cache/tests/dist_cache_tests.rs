// SPDX-License-Identifier: BUSL-1.1

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bolt_core_spi::{BoltError, ExecutionTier};
use bolt_dist_cache::{
    chunk_keys_for_range, CacheBlockKey, CacheLookupSource, CountMinSketch, DistributedBlockCache,
    L1VramCache, L2NvmeCache, RendezvousRouter, DEFAULT_BLOCK_SIZE_BYTES,
};
use bytes::Bytes;
use tempfile::TempDir;

fn make_key(id: u64, len: u64) -> CacheBlockKey {
    CacheBlockKey::new(
        format!("s3://bucket/table/part-{id}.parquet"),
        "etag-v1",
        0,
        len,
    )
}

#[test]
fn chunk_alignment_8mib_and_edge_cases() {
    assert_eq!(DEFAULT_BLOCK_SIZE_BYTES, 8 * 1024 * 1024);

    // Unaligned range spanning 3 aligned 8 MiB blocks: [5 MiB, 17 MiB)
    let mib = 1024 * 1024;
    let keys = chunk_keys_for_range(
        "s3://lake/events.parquet",
        "snap-42",
        5 * mib,
        12 * mib,
        DEFAULT_BLOCK_SIZE_BYTES,
    )
    .expect("valid range");
    assert_eq!(keys.len(), 3);
    assert_eq!(keys[0].offset, 0);
    assert_eq!(keys[1].offset, DEFAULT_BLOCK_SIZE_BYTES);
    assert_eq!(keys[2].offset, 2 * DEFAULT_BLOCK_SIZE_BYTES);
    for k in &keys {
        assert_eq!(k.length, DEFAULT_BLOCK_SIZE_BYTES);
        assert_eq!(k.offset % DEFAULT_BLOCK_SIZE_BYTES, 0);
    }

    // Exact single aligned block boundary
    let exact = chunk_keys_for_range(
        "s3://lake/events.parquet",
        "snap-42",
        DEFAULT_BLOCK_SIZE_BYTES,
        DEFAULT_BLOCK_SIZE_BYTES,
        DEFAULT_BLOCK_SIZE_BYTES,
    )
    .expect("exact boundary");
    assert_eq!(exact.len(), 1);
    assert_eq!(exact[0].offset, DEFAULT_BLOCK_SIZE_BYTES);
    assert_eq!(exact[0].end_offset(), 2 * DEFAULT_BLOCK_SIZE_BYTES);

    // Empty range
    assert!(
        chunk_keys_for_range("s3://lake/a", "e1", 100, 0, DEFAULT_BLOCK_SIZE_BYTES)
            .expect("empty")
            .is_empty()
    );

    // Zero block size rejected
    assert!(chunk_keys_for_range("s3://lake/a", "e1", 0, 10, 0).is_err());

    // Range overflow rejected
    assert!(chunk_keys_for_range("s3://lake/a", "e1", u64::MAX - 5, 10, 8).is_err());

    // Near-u64::MAX valid range does not overflow loop increment
    let near_max = chunk_keys_for_range("s3://lake/a", "e1", u64::MAX - 3, 3, 8)
        .expect("near max non-overflow");
    assert_eq!(near_max.len(), 1);
    assert_eq!(near_max[0].offset, (u64::MAX / 8) * 8);

    // Digest determinism and length-prefixed collision resistance
    let k1 = CacheBlockKey::new("ab", "c", 0, 8);
    let k2 = CacheBlockKey::new("a", "bc", 0, 8);
    assert_eq!(k1.digest(), k1.digest());
    assert_ne!(k1.digest(), k2.digest());
}

#[test]
fn tinylfu_keeps_hot_blocks_and_rejects_one_hit_wonders() {
    let payload = Bytes::from(vec![0xAB; 1024]);
    let cache = L1VramCache::new(3 * 1024);

    let hot_a = make_key(1, 1024);
    let hot_b = make_key(2, 1024);
    let hot_c = make_key(3, 1024);

    assert!(cache.insert(hot_a.clone(), payload.clone()));
    assert!(cache.insert(hot_b.clone(), payload.clone()));
    assert!(cache.insert(hot_c.clone(), payload.clone()));

    // Warm up the three hot blocks.
    for _ in 0..10 {
        assert!(cache.get(&hot_a).is_some());
        assert!(cache.get(&hot_b).is_some());
        assert!(cache.get(&hot_c).is_some());
    }

    // Flood with one-hit wonders; all must be rejected.
    for i in 100..150 {
        assert!(!cache.insert(make_key(i, 1024), payload.clone()));
    }

    assert!(cache.contains(&hot_a));
    assert!(cache.contains(&hot_b));
    assert!(cache.contains(&hot_c));

    let m = cache.metrics();
    assert_eq!(m.hits, 30);
    assert_eq!(m.admissions, 3);
    assert_eq!(m.rejections, 50);
    assert_eq!(m.evictions, 0);
    assert_eq!(m.entry_count, 3);

    // A genuinely hot new block eventually overtakes a victim and is admitted.
    let challenger = make_key(999, 1024);
    for _ in 0..12 {
        assert!(cache.get(&challenger).is_none());
    }
    assert!(cache.insert(challenger.clone(), payload));
    assert!(cache.contains(&challenger));
    assert_eq!(cache.len(), 3);
    assert_eq!(cache.metrics().evictions, 1);
}

#[test]
fn tinylfu_sketch_aging_halves_counters() {
    let mut sketch = CountMinSketch::new(64, 4, 20);
    let k = make_key(1, 64);
    for _ in 0..10 {
        sketch.increment(&k);
    }
    let before = sketch.estimate(&k);
    assert!(before >= 10);
    sketch.reset_age();
    assert_eq!(sketch.estimate(&k), before / 2);
}

#[test]
fn l1_instant_pressure_eviction_frees_coldest_first() {
    let cache = L1VramCache::new(4 * 1024);
    let block = Bytes::from(vec![1u8; 1024]);

    let cold = make_key(1, 1024);
    let warm = make_key(2, 1024);
    let hot = make_key(3, 1024);
    let hotter = make_key(4, 1024);

    assert!(cache.insert(cold.clone(), block.clone()));
    assert!(cache.insert(warm.clone(), block.clone()));
    assert!(cache.insert(hot.clone(), block.clone()));
    assert!(cache.insert(hotter.clone(), block));

    for _ in 0..2 {
        cache.get(&warm);
    }
    for _ in 0..5 {
        cache.get(&hot);
    }
    for _ in 0..10 {
        cache.get(&hotter);
    }

    assert_eq!(cache.evict_for_pressure(0), 0);
    assert_eq!(cache.used_bytes(), 4096);

    // Free 1500 bytes -> must evict 2 blocks (2048 bytes): cold and warm.
    let freed = cache.evict_for_pressure(1500);
    assert_eq!(freed, 2048);
    assert!(!cache.contains(&cold));
    assert!(!cache.contains(&warm));
    assert!(cache.contains(&hot));
    assert!(cache.contains(&hotter));

    // Requesting more than currently used clears everything and returns exact freed bytes.
    let freed_rest = cache.evict_for_pressure(100_000);
    assert_eq!(freed_rest, 2048);
    assert!(cache.is_empty());

    let m = cache.metrics();
    assert_eq!(m.pressure_evictions, 4);
    assert_eq!(m.evictions, 4);
    assert_eq!(m.used_bytes, 0);
}

#[test]
fn l1_rejects_oversized_block_without_evicting_existing() {
    let cache = L1VramCache::new(1024);
    let k = make_key(1, 512);
    assert!(cache.insert(k.clone(), Bytes::from(vec![7u8; 512])));
    assert!(!cache.insert(make_key(2, 2048), Bytes::from(vec![9u8; 2048])));
    assert!(cache.contains(&k));
    assert_eq!(cache.used_bytes(), 512);
    assert_eq!(cache.metrics().rejections, 1);
}

#[test]
fn l2_nvme_persists_across_restart_and_evicts_lru() {
    let tmp = TempDir::new().expect("tempdir");
    let k1 = make_key(1, 512);
    let k2 = make_key(2, 512);
    let k3 = make_key(3, 512);

    let d1 = vec![0x11u8; 512];
    let d2 = vec![0x22u8; 512];
    let d3 = vec![0x33u8; 512];

    {
        let l2 = L2NvmeCache::open(tmp.path(), 1024).expect("open l2");
        assert!(l2.put(&k1, &d1).expect("put k1"));
        assert!(l2.put(&k2, &d2).expect("put k2"));
        assert_eq!(l2.used_bytes(), 1024);

        // Oversized block rejected cleanly without evicting resident entries.
        assert!(!l2.put(&make_key(9, 2048), &[0u8; 2048]).expect("oversized"));
        assert_eq!(l2.entry_count(), 2);

        // Touch k1 so k2 becomes the LRU victim.
        assert_eq!(l2.get(&k1).expect("get k1").as_deref(), Some(d1.as_slice()));

        // Inserting k3 must evict k2 (LRU) and keep k1.
        assert!(l2.put(&k3, &d3).expect("put k3"));
        assert!(l2.contains(&k1));
        assert!(!l2.contains(&k2));
        assert!(l2.contains(&k3));
        assert_eq!(l2.metrics().evictions, 1);
    }

    // Reopen cache from the same directory to verify durability across restart.
    let reopened = L2NvmeCache::open(tmp.path(), 1024).expect("reopen l2");
    assert_eq!(reopened.entry_count(), 2);
    assert_eq!(reopened.used_bytes(), 1024);
    assert_eq!(
        reopened.get(&k1).expect("reopen k1").as_deref(),
        Some(d1.as_slice())
    );
    assert_eq!(
        reopened.get(&k3).expect("reopen k3").as_deref(),
        Some(d3.as_slice())
    );
    assert!(reopened.get(&k2).expect("reopen k2").is_none());
}

#[test]
fn rendezvous_minimal_churn_on_node_leave_and_join() {
    let router = RendezvousRouter::new(["node-a", "node-b", "node-c", "node-d", "node-e"]);
    let total = 1000u64;
    let before: Vec<String> = (0..total)
        .map(|rg| {
            router
                .select_node("s3://lake/orders.parquet", rg)
                .expect("owner")
        })
        .collect();

    // Remove node-c: only keys previously owned by node-c may change owner.
    assert!(router.remove_node("node-c"));
    assert_eq!(router.node_count(), 4);
    let mut remapped_on_leave = 0usize;
    let after_leave: Vec<String> = (0..total)
        .map(|rg| {
            let owner = router
                .select_node("s3://lake/orders.parquet", rg)
                .expect("owner");
            assert_ne!(owner, "node-c");
            if before[rg as usize] != "node-c" {
                assert_eq!(owner, before[rg as usize]);
            } else {
                remapped_on_leave += 1;
            }
            owner
        })
        .collect();
    assert!(remapped_on_leave > 100 && remapped_on_leave < 300);

    // Add node-f: only keys reassigned to node-f may move.
    assert!(router.add_node("node-f"));
    let mut moved_to_new = 0usize;
    for rg in 0..total {
        let owner = router
            .select_node("s3://lake/orders.parquet", rg)
            .expect("owner");
        if owner != after_leave[rg as usize] {
            assert_eq!(owner, "node-f");
            moved_to_new += 1;
        }
    }
    assert!(moved_to_new > 100 && moved_to_new < 300);

    // Ranked ordering starts with primary owner.
    let ranked = router.ranked_nodes("s3://lake/orders.parquet", 42);
    assert_eq!(ranked.len(), 5);
    assert_eq!(
        ranked[0],
        router
            .select_node("s3://lake/orders.parquet", 42)
            .expect("owner")
    );

    // Empty router returns None.
    let empty = RendezvousRouter::default();
    assert!(empty.select_node("s3://lake/orders.parquet", 0).is_none());
}

#[test]
fn full_waterfall_l1_l2_peer_object_store() {
    let tmp = TempDir::new().expect("tempdir");
    let l1 = Arc::new(L1VramCache::new(16 * 1024));
    let l2 = Arc::new(L2NvmeCache::open(tmp.path(), 64 * 1024).expect("open l2"));
    let router = Arc::new(RendezvousRouter::new(["local", "remote"]));

    // Find one row group owned by "remote" and one owned by "local".
    let uri = "s3://lake/sales.parquet";
    let remote_rg = (0..1000)
        .find(|&rg| router.select_node(uri, rg).as_deref() == Some("remote"))
        .expect("remote rg");
    let local_rg = (0..1000)
        .find(|&rg| router.select_node(uri, rg).as_deref() == Some("local"))
        .expect("local rg");

    let key_remote_hit = CacheBlockKey::new(uri, "e1", remote_rg * 1024, 7);
    let key_peer_miss = CacheBlockKey::new(uri, "e2", remote_rg * 1024, 1024);
    let key_peer_err = CacheBlockKey::new(uri, "e3", remote_rg * 1024, 1024);
    let key_local = CacheBlockKey::new(uri, "e4", local_rg * 1024, 1024);

    let obj_calls = Arc::new(AtomicUsize::new(0));
    let peer_calls = Arc::new(AtomicUsize::new(0));

    let obj_calls_c = Arc::clone(&obj_calls);
    let loader = Arc::new(move |k: &CacheBlockKey| {
        obj_calls_c.fetch_add(1, Ordering::SeqCst);
        Ok(Bytes::from(format!("obj:{}", k.etag_or_snapshot)))
    });

    let peer_calls_c = Arc::clone(&peer_calls);
    let peer_fetch = Arc::new(move |k: &CacheBlockKey, peer: &str| {
        assert_eq!(peer, "remote");
        peer_calls_c.fetch_add(1, Ordering::SeqCst);
        match k.etag_or_snapshot.as_str() {
            "e1" => Ok(Some(Bytes::from_static(b"peer:e1"))),
            "e2" => Ok(None),
            "e3" => Err(BoltError::Timeout("rdma timeout".to_string())),
            _ => unreachable!("unexpected peer call for {}", k.etag_or_snapshot),
        }
    });

    let cache =
        DistributedBlockCache::new("local", l1, l2, router, loader).with_peer_fetch(peer_fetch);

    // 1. Remote-owned key hits PeerRdma first and populates L2 + L1.
    let r1 = cache.get_or_load(&key_remote_hit, remote_rg).expect("r1");
    assert_eq!(r1.source, CacheLookupSource::PeerRdma);
    assert_eq!(r1.execution_tier, ExecutionTier::GpuDistributed);
    assert_eq!(r1.data, Bytes::from_static(b"peer:e1"));
    assert_eq!(r1.owner_node.as_deref(), Some("remote"));

    // 2. Immediate repeat hits L1Vram.
    let r2 = cache.get_or_load(&key_remote_hit, remote_rg).expect("r2");
    assert_eq!(r2.source, CacheLookupSource::L1Vram);
    assert_eq!(r2.execution_tier, ExecutionTier::Gpu);
    assert_eq!(r2.data, Bytes::from_static(b"peer:e1"));

    // 3. Evict L1 under pressure -> next read hits L2Nvme and promotes back to L1.
    assert!(cache.evict_l1_for_pressure(1024) > 0);
    let r3 = cache.get_or_load(&key_remote_hit, remote_rg).expect("r3");
    assert_eq!(r3.source, CacheLookupSource::L2Nvme);
    assert_eq!(r3.execution_tier, ExecutionTier::GpuOutOfCore);
    assert_eq!(r3.data, Bytes::from_static(b"peer:e1"));
    let r4 = cache.get_or_load(&key_remote_hit, remote_rg).expect("r4");
    assert_eq!(r4.source, CacheLookupSource::L1Vram);

    // 4. Peer returning None falls back to ObjectStore.
    let r5 = cache.get_or_load(&key_peer_miss, remote_rg).expect("r5");
    assert_eq!(r5.source, CacheLookupSource::ObjectStore);
    assert_eq!(r5.execution_tier, ExecutionTier::Host);
    assert_eq!(r5.data, Bytes::from_static(b"obj:e2"));

    // 5. Peer error warns and falls back to ObjectStore.
    let r6 = cache.get_or_load(&key_peer_err, remote_rg).expect("r6");
    assert_eq!(r6.source, CacheLookupSource::ObjectStore);
    assert_eq!(r6.data, Bytes::from_static(b"obj:e3"));

    // 6. Local-owned key skips peer_fetch and goes straight to ObjectStore.
    let peer_before_local = peer_calls.load(Ordering::SeqCst);
    let r7 = cache.get_or_load(&key_local, local_rg).expect("r7");
    assert_eq!(r7.source, CacheLookupSource::ObjectStore);
    assert_eq!(r7.owner_node.as_deref(), Some("local"));
    assert_eq!(peer_calls.load(Ordering::SeqCst), peer_before_local);

    assert_eq!(obj_calls.load(Ordering::SeqCst), 3);
    assert_eq!(peer_calls.load(Ordering::SeqCst), 3);

    let metrics = cache.metrics();
    assert_eq!(metrics.peer_hits, 1);
    assert_eq!(metrics.peer_misses, 2);
    assert_eq!(metrics.object_store_loads, 3);
    assert_eq!(metrics.l1.hits, 2);
    assert_eq!(metrics.l2.hits, 1);
}

#[test]
fn chunk_keys_rejects_excessive_count_and_single_flight_dedups_misses() {
    assert!(chunk_keys_for_range("s3://lake/a", "e1", 0, u64::MAX, 1).is_err());

    let tmp = TempDir::new().expect("tempdir");
    let l1 = Arc::new(L1VramCache::new(64 * 1024));
    let l2 = Arc::new(L2NvmeCache::open(tmp.path(), 64 * 1024).expect("open l2"));
    let router = Arc::new(RendezvousRouter::new(["local"]));

    let loads = Arc::new(AtomicUsize::new(0));
    let loads_c = Arc::clone(&loads);
    let loader = Arc::new(move |_k: &CacheBlockKey| {
        loads_c.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(20));
        Ok(Bytes::from_static(b"deduped-payload"))
    });
    let cache = Arc::new(DistributedBlockCache::new("local", l1, l2, router, loader));
    let key = make_key(77, 15);
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&cache);
        let k = key.clone();
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            c.get_or_load(&k, 0).unwrap().data
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), Bytes::from_static(b"deduped-payload"));
    }
    assert_eq!(loads.load(Ordering::SeqCst), 1);
}

#[test]
fn l2_detects_bitrot_and_cold_miss_does_not_double_increment_tinylfu() {
    let tmp = TempDir::new().expect("tempdir");
    // L1 fits exactly 1 block of 16 bytes; hot key gets freq 1 on load + 1 on hit = 2.
    let l1 = Arc::new(L1VramCache::new(16));
    let l2 = Arc::new(L2NvmeCache::open(tmp.path(), 4096).expect("open l2"));
    let router = Arc::new(RendezvousRouter::new(["local"]));
    let loader = Arc::new(|k: &CacheBlockKey| Ok(Bytes::from(vec![(k.offset % 250) as u8; 16])));
    let cache =
        DistributedBlockCache::new("local", Arc::clone(&l1), Arc::clone(&l2), router, loader);

    let hot = make_key(1, 16);
    let cold = make_key(2, 16);
    cache.get_or_load(&hot, 0).expect("load hot"); // freq(hot) == 1
    cache.get_or_load(&hot, 0).expect("hit hot"); // freq(hot) == 2

    // Single cold miss must only increment freq(cold) once (to 1 < 2), so hot stays in L1!
    cache.get_or_load(&cold, 0).expect("load cold");
    assert!(l1.get(&hot).is_some());

    // Corrupt L2 block on disk and confirm checksum catches bit-rot as a clean miss.
    let blk_path = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("blk"))
        .expect("at least one blk file");
    let mut raw = std::fs::read(&blk_path).unwrap();
    raw[0] ^= 0xFF;
    std::fs::write(&blk_path, &raw).unwrap();
    // At least one of hot/cold was the corrupted file and must now return None from L2.
    let r_hot = l2.get(&hot).unwrap();
    let r_cold = l2.get(&cold).unwrap();
    assert!(r_hot.is_none() || r_cold.is_none());
}

#[test]
fn cold_miss_counts_l2_miss_once_and_l2_restart_prefers_highest_gen() {
    let tmp = TempDir::new().expect("tempdir");
    let l1 = Arc::new(L1VramCache::new(4096));
    let l2 = Arc::new(
        L2NvmeCache::open(tmp.path(), 16 * 1024)
            .expect("open l2")
            .with_sync_on_write(true),
    );
    let router = Arc::new(RendezvousRouter::new(["local"]));
    let loader = Arc::new(|_k: &CacheBlockKey| Ok(Bytes::from_static(b"cold-miss-payload")));
    let cache = DistributedBlockCache::new("local", l1, Arc::clone(&l2), router, loader);

    let key = make_key(42, 17);
    let res = cache.get_or_load(&key, 0).expect("cold load");
    assert_eq!(res.source, CacheLookupSource::ObjectStore);
    // Single cold miss must increment l2.misses exactly once (not twice on single-flight recheck).
    assert_eq!(cache.metrics().l2.misses, 1);

    // Same-size overwrite with different content must update L2 payload (consistent with L1).
    let updated = b"UPDATED-012345678";
    assert_eq!(updated.len(), 17);
    assert!(l2.put(&key, updated).expect("overwrite same size"));
    assert_eq!(
        l2.get(&key).expect("get updated").as_deref(),
        Some(updated.as_slice())
    );
    drop(cache);
    drop(l2);

    // Restart recovery with two generations where older gen has a NEWER mtime (clock skew):
    // highest generation MUST win and older generation file must be deleted.
    let dir2 = TempDir::new().expect("tempdir2");
    let k = make_key(7, 8);
    let digest = k.digest();
    let write_blk = |gen: u64, payload: &[u8]| {
        // v2 trailer: 4-byte LE CRC32C plus 0x11 ("plain bytes") tag.
        let mut buf = payload.to_vec();
        buf.extend_from_slice(&bolt_core_spi::crc32c(payload).to_le_bytes());
        buf.push(0x11);
        let path = dir2.path().join(format!("{digest}-{gen}.blk"));
        std::fs::write(&path, &buf).expect("write blk");
        path
    };
    let newer_gen_path = write_blk(10, b"NEWGEN10");
    // Sleep briefly so gen=5 gets a strictly newer mtime than gen=10.
    std::thread::sleep(std::time::Duration::from_millis(25));
    let older_gen_path = write_blk(5, b"OLDGEN05");

    let reopened = L2NvmeCache::open(dir2.path(), 4096).expect("reopen");
    assert_eq!(
        reopened.get(&k).expect("get k").as_deref(),
        Some(&b"NEWGEN10"[..])
    );
    assert!(newer_gen_path.exists());
    assert!(!older_gen_path.exists());
}

#[test]
fn cms_sample_window_one_clamps_to_two_and_retains_count() {
    let mut cms = CountMinSketch::new(16, 2, 1);
    let key = make_key(99, 8);
    assert_eq!(cms.increment(&key), 1);
    assert_eq!(cms.estimate(&key), 1);
}

#[test]
fn multi_peer_fallback_and_oversized_payload_rejection() {
    let tmp = TempDir::new().expect("tempdir");
    let l1 = Arc::new(L1VramCache::new(16 * 1024));
    let l2 = Arc::new(L2NvmeCache::open(tmp.path(), 64 * 1024).expect("open l2"));
    let router = Arc::new(RendezvousRouter::new([
        "local", "peer-a", "peer-b", "peer-c",
    ]));

    let uri = "s3://lake/multi.parquet";
    // Pick a row group where the top two ranked nodes are both remote peers.
    let rg = (0..1000)
        .find(|&r| {
            let ranked = router.ranked_nodes(uri, r);
            ranked.len() >= 3 && ranked[0] != "local" && ranked[1] != "local"
        })
        .expect("row group with >=2 leading remote peers");
    let ranked = router.ranked_nodes(uri, rg);
    let primary_peer = ranked[0].clone();
    let second_peer = ranked[1].clone();

    // 1. Primary peer fails, 2nd ranked peer succeeds -> PeerRdma hit, no object-store load.
    let attempted = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
    let attempted_c = Arc::clone(&attempted);
    let primary_c = primary_peer.clone();
    let second_c = second_peer.clone();
    let peer_fetch = Arc::new(move |k: &CacheBlockKey, peer: &str| {
        attempted_c.lock().push(peer.to_string());
        match k.etag_or_snapshot.as_str() {
            "fallback-ok" => {
                if peer == primary_c {
                    Err(BoltError::Timeout("primary down".into()))
                } else if peer == second_c {
                    Ok(Some(Bytes::from_static(b"from-2nd")))
                } else {
                    unreachable!("MAX_PEER_ATTEMPTS=2 must stop at 2nd peer")
                }
            }
            "all-miss" => Ok(None),
            "oversized-peer" => {
                if peer == primary_c {
                    // Return 32 bytes when key.length == 8 -> must be rejected!
                    Ok(Some(Bytes::from(vec![0xFFu8; 32])))
                } else {
                    Ok(Some(Bytes::from_static(b"valid-8b")))
                }
            }
            _ => Ok(None),
        }
    });

    let obj_calls = Arc::new(AtomicUsize::new(0));
    let obj_calls_c = Arc::clone(&obj_calls);
    let loader = Arc::new(move |k: &CacheBlockKey| {
        obj_calls_c.fetch_add(1, Ordering::SeqCst);
        if k.etag_or_snapshot == "oversized-loader" {
            Ok(Bytes::from(vec![0xAAu8; 64]))
        } else {
            Ok(Bytes::from_static(b"from-obj"))
        }
    });

    let cache =
        DistributedBlockCache::new("local", l1, l2, router, loader).with_peer_fetch(peer_fetch);
    assert_eq!(cache.local_node_id(), "local");
    assert_eq!(cache.router().node_count(), 4);

    let k_fallback = CacheBlockKey::new(uri, "fallback-ok", 0, 8);
    let r = cache.get_or_load(&k_fallback, rg).expect("2nd peer hit");
    assert_eq!(r.source, CacheLookupSource::PeerRdma);
    assert_eq!(r.data, Bytes::from_static(b"from-2nd"));
    assert_eq!(
        *attempted.lock(),
        vec![primary_peer.clone(), second_peer.clone()]
    );
    assert_eq!(obj_calls.load(Ordering::SeqCst), 0);

    // 2. All peers miss: verifies MAX_PEER_ATTEMPTS == 2 (3rd remote peer is not contacted).
    attempted.lock().clear();
    let k_all_miss = CacheBlockKey::new(uri, "all-miss", 8, 8);
    let r = cache.get_or_load(&k_all_miss, rg).expect("object fallback");
    assert_eq!(r.source, CacheLookupSource::ObjectStore);
    assert_eq!(attempted.lock().len(), 2);
    assert_eq!(obj_calls.load(Ordering::SeqCst), 1);

    // 3. Oversized peer payload is rejected and falls back to 2nd peer without poisoning cache.
    attempted.lock().clear();
    let k_over_peer = CacheBlockKey::new(uri, "oversized-peer", 16, 8);
    let r = cache.get_or_load(&k_over_peer, rg).expect("2nd peer valid");
    assert_eq!(r.source, CacheLookupSource::PeerRdma);
    assert_eq!(r.data, Bytes::from_static(b"valid-8b"));
    assert_eq!(attempted.lock().len(), 2);

    // 4. Oversized backing-loader payload returns InvalidArgument and does not populate L1/L2.
    let k_over_loader = CacheBlockKey::new(uri, "oversized-loader", 24, 8);
    let err = cache.get_or_load(&k_over_loader, rg).unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(_)));
    assert!(!cache.l1().contains(&k_over_loader));
    assert!(!cache.l2().contains(&k_over_loader));
}

#[test]
fn l2_concurrent_puts_remove_and_open_cleanup() {
    let tmp = TempDir::new().expect("tempdir");
    let k = make_key(50, 16);
    let digest = k.digest();

    // Seed leftover .tmp, truncated < 8B .blk, and uppercase-hex .blk before open().
    let leftover_tmp = tmp.path().join(format!("{digest}.99.tmp"));
    let truncated_blk = tmp.path().join(format!("{digest}-1.blk"));
    let upper_blk = tmp
        .path()
        .join(format!("{}-2.blk", digest.to_ascii_uppercase()));
    std::fs::write(&leftover_tmp, b"partial").unwrap();
    std::fs::write(&truncated_blk, b"tiny").unwrap();
    std::fs::write(&upper_blk, [0u8; 24]).unwrap();

    let l2 = Arc::new(L2NvmeCache::open(tmp.path(), 4096).expect("open l2"));
    assert_eq!(l2.dir(), tmp.path());
    assert_eq!(l2.capacity_bytes(), 4096);
    assert!(!leftover_tmp.exists());
    assert!(!truncated_blk.exists());
    assert_eq!(l2.entry_count(), 0);
    assert_eq!(l2.used_bytes(), 0);
    let _ = std::fs::remove_file(&upper_blk);

    // Concurrent puts to the same key must all succeed and leave exactly one valid entry.
    let barrier = Arc::new(std::sync::Barrier::new(6));
    let mut handles = Vec::new();
    for tid in 0u8..6 {
        let c = Arc::clone(&l2);
        let key = k.clone();
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let payload = vec![tid + 1; 16];
            b.wait();
            for _ in 0..8 {
                assert!(c.put(&key, &payload).expect("concurrent put"));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(l2.entry_count(), 1);
    let got = l2.get(&k).expect("get").expect("present");
    assert_eq!(got.len(), 16);
    assert!(got.iter().all(|&b| b == got[0] && (1..=6).contains(&b)));

    // Only one .blk file should remain for this digest.
    let blk_count = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("blk"))
        .count();
    assert_eq!(blk_count, 1);

    // Remove existing key succeeds; second remove returns false.
    assert!(l2.remove(&k).expect("remove existing"));
    assert!(!l2.contains(&k));
    assert_eq!(l2.used_bytes(), 0);
    assert!(!l2.remove(&k).expect("remove absent"));
}

#[test]
fn l1_clear_replacement_zero_byte_accounting_and_cms_overflow_safety() {
    // CountMinSketch::new must never panic or OOM on huge dimensions.
    let mut huge_cms = CountMinSketch::new(usize::MAX, 4, 10);
    let k = make_key(1, 8);
    assert_eq!(huge_cms.increment(&k), 1);
    huge_cms.clear();
    assert_eq!(huge_cms.estimate(&k), 0);
    let huge_depth = CountMinSketch::new(1024, usize::MAX, 0);
    assert_eq!(huge_depth.estimate(&k), 0);

    // L1 key replacement with smaller, larger, and oversized payloads + clear().
    let l1 = L1VramCache::new(64);
    assert_eq!(l1.capacity_bytes(), 64);
    assert!(l1.insert(k.clone(), Bytes::from(vec![1u8; 32])));
    assert_eq!(l1.used_bytes(), 32);

    // Replace with smaller payload.
    assert!(l1.insert(k.clone(), Bytes::from(vec![2u8; 16])));
    assert_eq!(l1.used_bytes(), 16);

    // Replace with larger payload that fits.
    assert!(l1.insert(k.clone(), Bytes::from(vec![3u8; 48])));
    assert_eq!(l1.used_bytes(), 48);

    // Replace with oversized payload evicts existing entry and returns false.
    assert!(!l1.insert(k.clone(), Bytes::from(vec![4u8; 128])));
    assert!(!l1.contains(&k));
    assert_eq!(l1.used_bytes(), 0);

    // Clear resets entries and used_bytes.
    assert!(l1.insert(k.clone(), Bytes::from(vec![5u8; 16])));
    l1.clear();
    assert!(l1.is_empty());
    assert_eq!(l1.used_bytes(), 0);

    // Zero-byte block accounting in L1 and L2 prevents unbounded metadata growth.
    let zero_l1 = L1VramCache::new(0);
    assert!(!zero_l1.insert(make_key(10, 0), Bytes::new()));

    let tiny_l1 = L1VramCache::new(2);
    assert!(tiny_l1.insert(make_key(11, 0), Bytes::new()));
    assert!(tiny_l1.insert(make_key(12, 0), Bytes::new()));
    assert_eq!(tiny_l1.used_bytes(), 2);
    assert_eq!(tiny_l1.len(), 2);
    // 3rd zero-byte block cannot bypass capacity_bytes=2.
    assert!(!tiny_l1.insert(make_key(13, 0), Bytes::new()));
    assert_eq!(tiny_l1.len(), 2);

    let tmp_zero = TempDir::new().expect("tempdir");
    let zero_l2 = L2NvmeCache::open(tmp_zero.path(), 0).expect("open 0-cap");
    assert!(!zero_l2.put(&make_key(20, 0), &[]).expect("0-cap put"));

    let tmp_tiny = TempDir::new().expect("tempdir");
    let tiny_l2 = L2NvmeCache::open(tmp_tiny.path(), 2).expect("open 2-cap");
    let z1 = make_key(21, 0);
    let z2 = make_key(22, 0);
    let z3 = make_key(23, 0);
    assert!(tiny_l2.put(&z1, &[]).expect("put z1"));
    assert!(tiny_l2.put(&z2, &[]).expect("put z2"));
    assert_eq!(tiny_l2.used_bytes(), 2);
    assert_eq!(tiny_l2.get(&z1).expect("get z1"), Some(Bytes::new()));
    assert!(tiny_l2.put(&z3, &[]).expect("put z3 evicts z2"));
    assert_eq!(tiny_l2.entry_count(), 2);
    assert_eq!(tiny_l2.used_bytes(), 2);

    // chunk_keys_for_range rejects memory-amplifying URI x chunk-count combinations.
    let huge_uri = format!("s3://bucket/{}", "a".repeat(65_536));
    assert!(matches!(
        chunk_keys_for_range(&huge_uri, "etag", 0, 2048 * 8, 8),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[test]
fn rendezvous_top_k_matches_ranked_prefix_and_sharded_l1_concurrency_is_consistent() {
    let router = RendezvousRouter::new((0..12).map(|i| format!("node-{i:02}")));
    for rg in 0..64 {
        let ranked = router.ranked_nodes("s3://lake/events.parquet", rg);
        assert!(router
            .top_k_nodes("s3://lake/events.parquet", rg, 0)
            .is_empty());
        for k in [1, 2, 3, 5, 12, 20] {
            let expected: Vec<String> = ranked.iter().take(k).cloned().collect();
            assert_eq!(
                router.top_k_nodes("s3://lake/events.parquet", rg, k),
                expected
            );
        }
    }
    let empty = RendezvousRouter::default();
    assert!(empty
        .top_k_nodes("s3://lake/events.parquet", 0, 3)
        .is_empty());

    // Multi-threaded L1VramCache concurrent inserts, hits, and pressure evictions stay consistent.
    let cap = 16 * 1024;
    let l1 = Arc::new(L1VramCache::new(cap));
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for tid in 0u64..8 {
        let cache = Arc::clone(&l1);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            let payload = Bytes::from(vec![tid as u8; 512]);
            for i in 0u64..32 {
                let key = make_key(tid * 100 + i, 512);
                let _ = cache.insert(key.clone(), payload.clone());
                let _ = cache.get(&key);
                if i % 10 == 0 {
                    let _ = cache.evict_for_pressure(1024);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let m = l1.metrics();
    assert!(m.used_bytes <= cap);
    assert_eq!(m.used_bytes, l1.used_bytes());
    assert_eq!(m.entry_count, l1.len());
    assert_eq!(m.used_bytes, m.entry_count * 512);
    assert!(m.hits > 0);
    assert!(m.pressure_evictions > 0);
}

#[test]
fn short_peer_block_is_not_cached_and_the_store_decides() {
    let tmp = TempDir::new().expect("tempdir");
    let router = Arc::new(RendezvousRouter::new(["local", "remote"]));
    let uri = "s3://lake/tail.parquet";
    let rg = (0..1000)
        .find(|&rg| router.select_node(uri, rg).as_deref() == Some("remote"))
        .expect("remote rg");
    // The object is 24 bytes long: one full 16-byte block and an 8-byte tail.
    let loader = Arc::new(|k: &CacheBlockKey| {
        let len = 24u64.saturating_sub(k.offset).min(k.length);
        Ok(Bytes::from(vec![1u8; len as usize]))
    });
    let cache = DistributedBlockCache::new(
        "local",
        Arc::new(L1VramCache::new(1024)),
        Arc::new(L2NvmeCache::open(tmp.path(), 1024).expect("open l2")),
        router,
        loader,
    )
    .with_peer_fetch(Arc::new(|_: &CacheBlockKey, _: &str| {
        Ok(Some(Bytes::from(vec![1u8; 8])))
    }));

    // Half of a full block: serving it would silently drop rows.
    let full = cache
        .get_or_load(&CacheBlockKey::new(uri, "v1", 0, 16), rg)
        .unwrap();
    assert_eq!(full.data.len(), 16);
    assert_eq!(full.source, CacheLookupSource::ObjectStore);
    // The real tail looks the same from here, so the store confirms it.
    let tail = cache
        .get_or_load(&CacheBlockKey::new(uri, "v1", 16, 16), rg)
        .unwrap();
    assert_eq!(tail.data.len(), 8);
    assert_eq!(tail.source, CacheLookupSource::ObjectStore);
    assert_eq!(cache.metrics().peer_misses, 2);
}
