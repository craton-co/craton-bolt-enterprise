// SPDX-License-Identifier: BUSL-1.1
//! Lightweight zero-dependency microbenchmark suite covering 14 optimization
//! targets across the Craton Bolt Enterprise workspace.
//!
//! Run with: `cargo bench -p bolt-enterprise-runtime --bench perf_suite`

use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use bolt_core_spi::plan::{BinaryOp, LiteralValue};
use bolt_core_spi::{
    ClusterTopology, DeviceAllocatorSpi, DeviceContext, DeviceId, Expr, GpuBuffer, LogicalPlan,
    NodeInfo, QueryId, SessionContext, StageId, StreamPriority, TableIdent, TenantId,
};
use bolt_dist_cache::{
    CacheBlockKey, L1VramCache, L2NvmeCache, RendezvousRouter, DEFAULT_BLOCK_SIZE_BYTES,
};
use bolt_distributed::{ControlMessage, Coordinator, ExchangeKind, QueryStage};
use bolt_enterprise_runtime::EnterpriseEngine;
use bolt_gds::{
    decode_byte_stream_split_f64, decode_delta_binary_packed_i32, decode_page_to_i64,
    CompressedPage, PageCompression,
};
use bolt_ha::{RaftCommand, RaftNode};
use bolt_observability::scrub_pii;
use bolt_out_of_core::{grace_hash_join, JoinConfig, SpillConfig, SpillManager};
use bolt_security::{AbacPolicy, ColumnMaskRule, MaskKind, RlsRule, UnifiedPolicyEngine};
use bytes::Bytes;
use pg_bolt_enterprise::{Ctid, Lsn, ReplicaWalTailer, RoleQuota, RoleQuotaCatalog};
use tempfile::tempdir;

fn print_bench(name: &str, iters: u32, elapsed: std::time::Duration) {
    let per_iter_us = (elapsed.as_secs_f64() * 1_000_000.0) / f64::from(iters);
    println!("{name:<38} | {iters:>5} iters | {per_iter_us:>10.2} us/iter | total {elapsed:.2?}");
}

fn bench<F: FnMut()>(name: &str, iters: u32, mut f: F) {
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    print_bench(name, iters, start.elapsed());
}

fn build_rle_dict_payload(
    dict_len: usize,
    num_values: usize,
    bit_width: u8,
) -> (Vec<i64>, Vec<u8>) {
    let dict: Vec<i64> = (0..dict_len as i64).map(|i| i * 17 + 3).collect();
    let mut src = vec![bit_width];
    let num_groups = num_values.div_ceil(8);
    push_varint(&mut src, ((num_groups as u64) << 1) | 1);
    let total_vals = num_groups * 8;
    let mask = (1u64 << bit_width) - 1;
    let mut bit_buf = 0u64;
    let mut bits_in_buf = 0u32;
    for i in 0..total_vals {
        let val = ((i % dict_len) as u64) & mask;
        bit_buf |= val << bits_in_buf;
        bits_in_buf += u32::from(bit_width);
        while bits_in_buf >= 8 {
            src.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bits_in_buf -= 8;
        }
    }
    if bits_in_buf > 0 {
        src.push((bit_buf & 0xFF) as u8);
    }
    (dict, src)
}

fn build_snappy_literal_i64(count: usize) -> Vec<u8> {
    let raw_len = count * 8;
    let mut out = Vec::with_capacity(raw_len + 16);
    push_varint(&mut out, raw_len as u64);
    let mut raw = Vec::with_capacity(raw_len);
    for i in 0..count as i64 {
        raw.extend_from_slice(&i.to_le_bytes());
    }
    for chunk in raw.chunks(60) {
        let tag = ((chunk.len() - 1) as u8) << 2;
        out.push(tag);
        out.extend_from_slice(chunk);
    }
    out
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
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

fn push_zigzag(out: &mut Vec<u8>, v: i64) {
    push_varint(out, ((v << 1) ^ (v >> 63)) as u64);
}

fn build_delta_packed_i32_payload(num_values: usize) -> Vec<u8> {
    const BLOCK_SIZE: usize = 128;
    const MINIBLOCKS: usize = 4;
    const VALS_PER_MB: usize = BLOCK_SIZE / MINIBLOCKS;
    const BW: u8 = 10;

    let mut out = Vec::with_capacity(num_values * 2);
    push_varint(&mut out, BLOCK_SIZE as u64);
    push_varint(&mut out, MINIBLOCKS as u64);
    push_varint(&mut out, num_values as u64);
    push_zigzag(&mut out, 1_000);

    let total_deltas = num_values.saturating_sub(1);
    let mut delta_idx = 0usize;
    while delta_idx < total_deltas {
        push_zigzag(&mut out, -10);
        out.extend_from_slice(&[BW; MINIBLOCKS]);
        for _ in 0..MINIBLOCKS {
            if delta_idx >= total_deltas {
                break;
            }
            let mut bit_buf = 0u64;
            let mut bits = 0u32;
            for _ in 0..VALS_PER_MB {
                let rel = if delta_idx < total_deltas {
                    delta_idx += 1;
                    ((delta_idx * 37) & 0x3FF) as u64
                } else {
                    0
                };
                bit_buf |= rel << bits;
                bits += u32::from(BW);
                while bits >= 8 {
                    out.push((bit_buf & 0xFF) as u8);
                    bit_buf >>= 8;
                    bits -= 8;
                }
            }
            debug_assert_eq!(bits, 0);
        }
    }
    out
}

fn build_byte_stream_split_f64_payload(num_values: usize) -> Vec<u8> {
    let mut out = vec![0u8; num_values * 8];
    for i in 0..num_values {
        let bytes = ((i as f64) * 1.25 - 500.0).to_le_bytes();
        for b in 0..8 {
            out[b * num_values + i] = bytes[b];
        }
    }
    out
}

fn main() {
    println!("=== Craton Bolt Enterprise Microbenchmark Suite ===");

    // 1. Out-of-core slab & 4 MiB NVMe spill + read + discard (CRC32C + cached slab FD)
    {
        let dir = tempdir().unwrap();
        let cfg = SpillConfig {
            pinned_host_budget_bytes: 0,
            nvme_budget_bytes: 256 * 1024 * 1024,
            nvme_dir: dir.path().to_path_buf(),
            nvme_alignment: 4 * 1024 * 1024,
        };
        let mgr = SpillManager::new(cfg, None).unwrap();
        let payload = vec![0x5Au8; 16 * 1024];
        bench("1a_spill_slab_16k_write_read_discard", 200, || {
            let h = mgr.spill(&payload).unwrap();
            let got = mgr.read(&h).unwrap();
            black_box(&got);
            mgr.discard(&h).unwrap();
        });

        let big = vec![0xA5u8; 4 * 1024 * 1024];
        bench("1b_spill_nvme_4mib_write_read_discard", 20, || {
            let h = mgr.spill(&big).unwrap();
            let got = mgr.read(&h).unwrap();
            black_box(&got);
            mgr.discard(&h).unwrap();
        });
    }

    // 2. L2 NVMe 8 MiB get (CRC32C)
    {
        let dir = tempdir().unwrap();
        let l2 = L2NvmeCache::open(dir.path(), 128 * 1024 * 1024).unwrap();
        let data = Bytes::from(vec![0x3Cu8; DEFAULT_BLOCK_SIZE_BYTES as usize]);
        let key = CacheBlockKey::new(
            "s3://bench/table.parquet",
            "etag-1",
            0,
            DEFAULT_BLOCK_SIZE_BYTES,
        );
        l2.put(&key, &data).unwrap();
        bench("2_l2_nvme_8mib_get", 30, || {
            let got = l2.get(&key).unwrap().unwrap();
            black_box(&got);
        });
    }

    // 3. L1 TinyLFU concurrent hits (4 threads, single start/done barrier outside timed loop)
    {
        let l1 = Arc::new(L1VramCache::new(64 * 1024 * 1024));
        let keys: Vec<CacheBlockKey> = (0..128u64)
            .map(|i| {
                let k = CacheBlockKey::new(
                    "s3://bench/hot.parquet",
                    "v1",
                    i * DEFAULT_BLOCK_SIZE_BYTES,
                    DEFAULT_BLOCK_SIZE_BYTES,
                );
                let _ = l1.insert(k.clone(), Bytes::from(vec![i as u8; 4096]));
                k
            })
            .collect();
        let keys = Arc::new(keys);
        let iters = 40u32;
        let warmup = (iters / 10).max(1);
        let start_barrier = Arc::new(Barrier::new(5));
        let done_barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::with_capacity(4);
        for t in 0..4usize {
            let l1 = Arc::clone(&l1);
            let keys = Arc::clone(&keys);
            let start_barrier = Arc::clone(&start_barrier);
            let done_barrier = Arc::clone(&done_barrier);
            handles.push(thread::spawn(move || {
                let run_round = || {
                    let mut sum = 0usize;
                    for i in 0..1024usize {
                        let k = &keys[(i + t * 17) & 127];
                        if let Some(b) = l1.get(k) {
                            sum += b.len();
                        }
                    }
                    black_box(sum);
                };
                for _ in 0..warmup {
                    run_round();
                }
                start_barrier.wait();
                for _ in 0..iters {
                    run_round();
                }
                done_barrier.wait();
            }));
        }
        start_barrier.wait();
        let start = Instant::now();
        done_barrier.wait();
        print_bench("3_tinylfu_l1_4thread_4096_hits", iters, start.elapsed());
        for h in handles {
            h.join().unwrap();
        }
    }

    // 4. Grace Hash Join (FlatBuildTable CSR vs HashMap<i64, Vec<i64>>)
    {
        let dir = tempdir().unwrap();
        let spill = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 32 * 1024 * 1024,
                nvme_budget_bytes: 64 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4 * 1024 * 1024,
            },
            None,
        )
        .unwrap();
        let build: Vec<(i64, i64)> = (0..25_000i64).map(|i| (i % 5_000, i)).collect();
        let probe: Vec<(i64, i64)> = (0..50_000i64).map(|i| (i % 5_000, i * 2)).collect();
        let cfg = JoinConfig {
            vram_budget_bytes: 4 * 1024 * 1024,
            radix_bits: 4,
            max_recursion_depth: 3,
        };
        bench("4_grace_hash_join_25k_x_50k", 15, || {
            let (rows, _) = grace_hash_join(&build, &probe, &cfg, &spill).unwrap();
            black_box(&rows);
        });
    }

    // 5. Parquet RLE dictionary + Snappy i64 decode
    {
        let (dict, rle_bytes) = build_rle_dict_payload(256, 32_768, 8);
        let page8 = CompressedPage {
            compression: PageCompression::RleDictionary,
            num_values: 32_768,
            data: rle_bytes,
            dictionary: Some(dict),
        };
        bench("5a_parquet_rle_dict_32k_8bit", 200, || {
            let out = decode_page_to_i64(&page8).unwrap();
            black_box(&out);
        });

        let (dict13, rle13_bytes) = build_rle_dict_payload(5_000, 32_768, 13);
        let page13 = CompressedPage {
            compression: PageCompression::RleDictionary,
            num_values: 32_768,
            data: rle13_bytes,
            dictionary: Some(dict13),
        };
        bench("5b_parquet_rle_dict_32k_13bit", 200, || {
            let out = decode_page_to_i64(&page13).unwrap();
            black_box(&out);
        });

        let snappy_bytes = build_snappy_literal_i64(16_384);
        let page_snappy = CompressedPage {
            compression: PageCompression::Snappy,
            num_values: 16_384,
            data: snappy_bytes,
            dictionary: None,
        };
        bench("5c_parquet_snappy_i64_16k", 200, || {
            let out = decode_page_to_i64(&page_snappy).unwrap();
            black_box(&out);
        });
    }

    // 6. Rendezvous routing over 64 nodes
    {
        let nodes: Vec<String> = (0..64).map(|i| format!("gpu-worker-{i:02}")).collect();
        let router = RendezvousRouter::new(nodes);
        bench("6a_rendezvous_64_nodes_ranked", 500, || {
            let ranked = router.ranked_nodes("s3://bucket/part-0001.parquet", 42);
            black_box(&ranked);
        });
        bench("6b_rendezvous_64_nodes_top3", 500, || {
            let top = router.top_k_nodes("s3://bucket/part-0001.parquet", 42, 3);
            black_box(&top);
        });
    }

    // 7. PII scrubbing on mixed log text
    {
        let sample = "I'm running postgres://admin:s3cr3t/pw@db.internal:5432/prod \
            email=alice@example.com ssn=123-45-6789 \
            {\"sql\": \"SELECT * FROM users WHERE pw = 'hunter2' AND token = 'AKIAIOSFODNN7EXAMPLE'\"} \
            password=\"my_pw\" api_key=tok_99887766";
        bench("7_diag_scrub_pii_mixed", 500, || {
            let clean = scrub_pii(sample);
            black_box(&clean);
        });
    }

    // 8. PG RoleQuotaCatalog allocate + release with 500 active handles across 50 tenants
    {
        let catalog = RoleQuotaCatalog::new();
        for t in 1..=50u32 {
            catalog.upsert_quota(RoleQuota {
                role_oid: t,
                database_oid: 1,
                max_cache_vram_bytes: 64 * 1024 * 1024,
                max_query_scratch_vram_bytes: 64 * 1024 * 1024,
                priority: StreamPriority::Normal,
            });
            for _ in 0..10 {
                let _ = catalog
                    .allocate(DeviceId(0), 4096, 64, TenantId((u64::from(t) << 32) | 1))
                    .unwrap();
            }
        }
        bench("8_pg_quotas_alloc_release_500_active", 2000, || {
            let alloc = catalog
                .allocate(DeviceId(0), 4096, 64, TenantId((25u64 << 32) | 1))
                .unwrap();
            catalog.release_allocation(alloc);
        });
    }

    // 9. Raft WAL append via RaftNode::open_wal (10-entry batch; isolated tempdirs & pre-built commands)
    {
        let iters = 15u32;
        let total_batches = ((iters / 10).max(1) + iters) as usize;
        let make_batches = || -> Vec<Vec<RaftCommand>> {
            (0..total_batches)
                .map(|b| {
                    (0..10)
                        .map(|i| RaftCommand::UpdateCatalogEntry {
                            key: format!("k{}", b * 10 + i + 1),
                            value: "v".into(),
                        })
                        .collect()
                })
                .collect()
        };

        let dir_a = tempdir().unwrap();
        let mut node_a = RaftNode::open_wal(1, dir_a.path().join("bench_a.wal")).unwrap();
        node_a.start_election();
        assert!(node_a.become_leader());
        let mut batches_a = make_batches();
        bench("9a_raft_wal_append_10_entries_each", iters, || {
            for cmd in batches_a.pop().unwrap() {
                node_a.append_leader_entry(cmd).unwrap();
            }
        });

        let dir_b = tempdir().unwrap();
        let mut node_b = RaftNode::open_wal(1, dir_b.path().join("bench_b.wal")).unwrap();
        node_b.start_election();
        assert!(node_b.become_leader());
        let mut batches_b = make_batches();
        bench("9b_raft_wal_append_10_entries_batch", iters, || {
            let batch = node_b
                .append_leader_batch(batches_b.pop().unwrap())
                .unwrap();
            black_box(&batch);
        });
    }

    // 10. Core SPI DeviceMemPool alloc/reuse (64 KiB)
    {
        let ctx = DeviceContext::new(DeviceId(0), 64 * 1024 * 1024, "sm_90");
        bench("10_device_mem_pool_64k_alloc_reuse", 2000, || {
            let buf = GpuBuffer::alloc(&ctx, 64 * 1024).unwrap();
            black_box(&buf);
        });
    }

    // 11. Core SPI DeviceContext::get_module hit and miss
    {
        let ctx = DeviceContext::new(DeviceId(0), 16 * 1024 * 1024, "sm_90");
        let ptx_hit = ".version 8.0\n.target sm_90\n.entry bolt_hash_probe() { ret; }";
        let ptx_miss = ".version 8.0\n.target sm_90\n.entry bolt_missing_kernel() { ret; }";
        ctx.cache_module(ptx_hit, vec![0xABu8; 4096]);
        bench("11a_device_ctx_get_module_hit", 5000, || {
            let m = ctx.get_module(ptx_hit).unwrap();
            black_box(&m);
        });
        bench("11b_device_ctx_get_module_miss", 5000, || {
            let m = ctx.get_module(ptx_miss);
            black_box(m.is_some());
        });
    }

    // 12. EnterpriseEngine::plan_and_authorize overhead split into sub-benchmarks.
    // Note: `UnifiedPolicyEngine` appends to its Merkle audit log on every call and exposes
    // no reset API, so `12b` and `12c` each start with a fresh engine to avoid cross-run
    // audit log growth contamination while still capturing per-call audit append cost.
    {
        let build_bench_engine = || {
            let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().unwrap());
            policy
                .try_add_abac_policy(
                    AbacPolicy::allow("allow-analysts", "prod.sales.orders").with_role("analyst"),
                )
                .expect("valid policy");
            policy
                .try_add_rls_rule(RlsRule::new(
                    "prod.sales.orders",
                    Expr::Binary {
                        left: Box::new(Expr::Column("region".to_string())),
                        op: BinaryOp::Eq,
                        right: Box::new(Expr::Literal(LiteralValue::Utf8("us-east".to_string()))),
                    },
                ))
                .expect("valid policy");
            policy
                .try_add_mask_rule(ColumnMaskRule::new(
                    "prod.sales.orders",
                    "customer_email",
                    MaskKind::Redact,
                ))
                .expect("valid policy");
            EnterpriseEngine::builder()
                .with_devices(vec![
                    DeviceContext::new(DeviceId(0), 64 * 1024 * 1024, "sm_90"),
                    DeviceContext::new(DeviceId(1), 64 * 1024 * 1024, "sm_90"),
                ])
                .with_policy_engine(policy)
                .build()
                .unwrap()
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "10.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 900.0,
            }],
        };
        let plan = LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("customer_email".to_string())],
            aggr_exprs: vec![Expr::AggCall {
                func: "SUM".to_string(),
                arg: Box::new(Expr::Column("amount".to_string())),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "sales", "orders"),
                projection: Some(vec![
                    "customer_email".to_string(),
                    "region".to_string(),
                    "amount".to_string(),
                ]),
                snapshot: None,
                branch: None,
            }),
        };
        let make_session = |qid: u64| SessionContext {
            query_id: QueryId(qid),
            tenant_id: TenantId(42),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: Some("10.0.0.9".to_string()),
        };

        let iters = 500u32;
        let total_calls = ((iters / 10).max(1) + iters) as usize;
        let sessions: Vec<SessionContext> = (1..=total_calls as u64).map(make_session).collect();

        bench("12a_plan_ast_clone_baseline", iters, || {
            black_box(plan.clone());
        });

        let engine_e2e = build_bench_engine();
        let mut idx = 0usize;
        bench(
            "12b_engine_plan_and_authorize_e2e_with_clone_and_audit",
            iters,
            || {
                let session = &sessions[idx];
                idx += 1;
                let planned = engine_e2e
                    .plan_and_authorize(session, plan.clone(), &cluster)
                    .unwrap();
                black_box(&planned);
            },
        );

        let engine_no_clone = build_bench_engine();
        let mut precloned_plans: Vec<LogicalPlan> =
            (0..total_calls).map(|_| plan.clone()).collect();
        let mut idx = 0usize;
        bench("12c_engine_plan_and_authorize_no_clone", iters, || {
            let session = &sessions[idx];
            idx += 1;
            let p = precloned_plans.pop().unwrap();
            let planned = engine_no_clone
                .plan_and_authorize(session, p, &cluster)
                .unwrap();
            black_box(&planned);
        });

        let engine_exec = build_bench_engine();
        let exec_planned = engine_exec
            .plan_and_authorize(&sessions[0], plan.clone(), &cluster)
            .unwrap();
        let exec_iters = 200u32;
        assert!(exec_iters <= iters);
        let mut idx = 0usize;
        bench("12d_engine_execute_planned", exec_iters, || {
            let session = &sessions[idx];
            idx += 1;
            let executed = engine_exec.execute_planned(session, &exec_planned).unwrap();
            black_box(&executed);
        });

        let single_gpu_policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().unwrap());
        single_gpu_policy
            .try_add_abac_policy(
                AbacPolicy::allow("allow-analysts", "prod.sales.orders").with_role("analyst"),
            )
            .expect("valid policy");
        let engine_exec_single = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(
                DeviceId(0),
                64 * 1024 * 1024,
                "sm_90",
            )])
            .with_policy_engine(single_gpu_policy)
            .build()
            .unwrap();
        let single_gpu_cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "10.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 900.0,
            }],
        };
        let single_exec_planned = engine_exec_single
            .plan_and_authorize(&sessions[0], plan.clone(), &single_gpu_cluster)
            .unwrap();
        let mut idx = 0usize;
        bench("12e_engine_execute_planned_single_gpu", exec_iters, || {
            let session = &sessions[idx];
            idx += 1;
            let executed = engine_exec_single
                .execute_planned(session, &single_exec_planned)
                .unwrap();
            black_box(&executed);
        });

        let mt_engine = Arc::new(build_bench_engine());
        let mt_cluster = Arc::new(cluster.clone());
        let mt_threads = 4usize;
        let mt_rounds = 25u32;
        let mt_warmup = (mt_rounds / 10).max(1);
        let start_barrier = Arc::new(Barrier::new(mt_threads + 1));
        let done_barrier = Arc::new(Barrier::new(mt_threads + 1));
        let mut handles = Vec::with_capacity(mt_threads);
        for t in 0..mt_threads {
            let eng = Arc::clone(&mt_engine);
            let cluster = Arc::clone(&mt_cluster);
            let plan = plan.clone();
            let start_barrier = Arc::clone(&start_barrier);
            let done_barrier = Arc::clone(&done_barrier);
            handles.push(thread::spawn(move || {
                let mut qid = (t as u64 + 1) * 100_000;
                let mut run_round = || {
                    for _ in 0..4 {
                        qid += 1;
                        let s = make_session(qid);
                        let p = eng.plan_and_authorize(&s, plan.clone(), &cluster).unwrap();
                        black_box(&p);
                    }
                };
                for _ in 0..mt_warmup {
                    run_round();
                }
                start_barrier.wait();
                for _ in 0..mt_rounds {
                    run_round();
                }
                done_barrier.wait();
            }));
        }
        start_barrier.wait();
        let start = Instant::now();
        done_barrier.wait();
        print_bench(
            "12f_engine_plan_and_auth_4thread_4x",
            mt_rounds,
            start.elapsed(),
        );
        for h in handles {
            h.join().unwrap();
        }
    }

    // 5d & 5e. Parquet DELTA_BINARY_PACKED i32 & BYTE_STREAM_SPLIT f64 (32k values)
    {
        const N: usize = 32_768;
        let delta_bytes = build_delta_packed_i32_payload(N);
        assert_eq!(
            decode_delta_binary_packed_i32(&delta_bytes, N)
                .unwrap()
                .len(),
            N
        );
        bench("5d_parquet_delta_packed_i32_32k", 200, || {
            let out = decode_delta_binary_packed_i32(&delta_bytes, N).unwrap();
            black_box(&out);
        });

        let bss_bytes = build_byte_stream_split_f64_payload(N);
        assert_eq!(
            decode_byte_stream_split_f64(&bss_bytes, N).unwrap().len(),
            N
        );
        bench("5e_parquet_byte_stream_split_32k", 200, || {
            let out = decode_byte_stream_split_f64(&bss_bytes, N).unwrap();
            black_box(&out);
        });
    }

    // 13. Coordinator 4-thread heartbeats racing with stage dispatch/completion
    {
        let coord = Arc::new(Coordinator::new());
        let node_ids: Vec<String> = (0..4).map(|i| format!("worker-{i}")).collect();
        for (i, node_id) in node_ids.iter().enumerate() {
            coord
                .register_worker(
                    NodeInfo {
                        node_id: node_id.clone(),
                        endpoint: format!("10.0.0.{}:50051", i + 1),
                        gpus: vec![DeviceId(0)],
                        vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                        rdma_capable: true,
                        nvlink_bandwidth_gbps: 900.0,
                    },
                    1,
                )
                .unwrap();
        }
        let stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "sales", "orders"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::HashPartitionExchange,
            target_nodes: node_ids.clone(),
            estimated_cost: 1.0,
        });
        let iters = 40u32;
        let warmup = (iters / 10).max(1);
        let start_barrier = Arc::new(Barrier::new(5));
        let done_barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::with_capacity(4);
        for node_id in node_ids {
            let coord = Arc::clone(&coord);
            let start_barrier = Arc::clone(&start_barrier);
            let done_barrier = Arc::clone(&done_barrier);
            handles.push(thread::spawn(move || {
                let mut ts = 2u64;
                let mut run_hb_round = || {
                    for _ in 0..256 {
                        let _ = coord
                            .handle_message(
                                ControlMessage::Heartbeat {
                                    node_id: node_id.clone(),
                                    free_vram_bytes: 64 * 1024 * 1024 * 1024,
                                    sm_utilization_pct: 50.0,
                                    active_stages: 1,
                                },
                                ts,
                            )
                            .unwrap();
                        ts += 1;
                    }
                };
                for _ in 0..warmup {
                    run_hb_round();
                }
                start_barrier.wait();
                for _ in 0..iters {
                    run_hb_round();
                }
                done_barrier.wait();
            }));
        }
        let mut qid = 1u64;
        let mut run_dispatch_round = || {
            for _ in 0..64 {
                let id = QueryId(qid);
                qid += 1;
                let _ = coord.dispatch_stage(id, Arc::clone(&stage)).unwrap();
                coord.complete_query(id);
            }
        };
        for _ in 0..warmup {
            run_dispatch_round();
        }
        start_barrier.wait();
        let start = Instant::now();
        for _ in 0..iters {
            run_dispatch_round();
        }
        done_barrier.wait();
        print_bench("13_coordinator_4thread_hb_dispatch", iters, start.elapsed());
        for h in handles {
            h.join().unwrap();
        }
    }

    // 14. PG ReplicaWalTailer live_rows() vs live_rows_flat() over 10,000 rows
    {
        let base_rows: Vec<(Ctid, u64, Vec<i64>)> = (0..10_000u64)
            .map(|i| {
                (
                    Ctid::new((i / 256) as u32, (i % 256) as u16),
                    i,
                    vec![i as i64, (i * 2) as i64, (i + 7) as i64, 42],
                )
            })
            .collect();
        let tailer = ReplicaWalTailer::new(Lsn(1), base_rows).unwrap();
        assert_eq!(tailer.live_rows().len(), 10_000);
        bench("14a_pg_wal_10k_live_rows", 100, || {
            black_box(tailer.live_rows());
        });
        assert_eq!(tailer.live_rows_flat().len(), 10_000);
        bench("14b_pg_wal_10k_live_rows_flat", 100, || {
            let flat = tailer.live_rows_flat();
            black_box(&flat);
        });
    }
}
