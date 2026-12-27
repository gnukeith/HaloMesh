use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use halomesh_control_plane::scheduler::{
    DrrPlanner, FabricGate, PendingUserWork, PlanEntry, adaptive_k_star,
};
use halomesh_control_plane::speculation::{
    DraftNode, EcoSpecConfig, SpecConfig, SpecScope, SpeculationPlan, SuffixSpeculator,
    eco_spec_select,
};

fn scope(user_id: u32) -> SpecScope {
    SpecScope {
        user_id,
        model_id: 7,
        tokenizer_hash: [1; 32],
    }
}

#[test]
fn suffix_speculator_is_per_user_model_tokenizer_and_purges() {
    let mut spec = SuffixSpeculator::new(SpecConfig::default());
    let mut tokens: Vec<u32> = (1..=8).collect();
    tokens.extend([42, 43, 44]);
    spec.commit_tokens(scope(1), &tokens);
    let plan = spec
        .query(scope(1), &(1..=8).collect::<Vec<_>>())
        .expect("match");
    assert_eq!(plan.match_len, 8);
    assert_eq!(plan.draft_tokens, vec![42, 43, 44]);
    assert_eq!(plan.k_star, 3);
    assert!(plan.score >= 24);

    // Same tokens for another user, another model, or another tokenizer never match.
    assert!(spec.query(scope(2), &(1..=8).collect::<Vec<_>>()).is_none());
    let other_model = SpecScope {
        model_id: 8,
        ..scope(1)
    };
    assert!(
        spec.query(other_model, &(1..=8).collect::<Vec<_>>())
            .is_none()
    );
    let other_tokenizer = SpecScope {
        tokenizer_hash: [2; 32],
        ..scope(1)
    };
    assert!(
        spec.query(other_tokenizer, &(1..=8).collect::<Vec<_>>())
            .is_none()
    );
    assert_eq!(spec.purge_user(1), 1);
    assert!(spec.query(scope(1), &(1..=8).collect::<Vec<_>>()).is_none());
    assert_eq!(spec.store_count(), 0);
}

#[test]
fn suffix_ties_keep_the_newest_draft_across_wrap() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 16,
        max_spec: 4,
        ..SpecConfig::default()
    });
    spec.commit_tokens(scope(1), &[90, 91, 1, 2, 3, 4, 10, 11, 12, 13]);
    spec.commit_tokens(scope(1), &[1, 2, 3, 4, 20, 21, 22, 23]);
    spec.commit_tokens(scope(2), &[1, 2, 3, 4, 30, 31, 32, 33]);

    for (user, first) in [(1, 20), (2, 30)] {
        assert_eq!(
            spec.query(scope(user), &[99, 1, 2, 3, 4]),
            Some(SpeculationPlan {
                draft_tokens: (first..first + 4).collect(),
                match_len: 4,
                score: 16,
                k_star: 4,
            })
        );
    }
}

#[test]
fn suffix_scans_past_shorter_full_matches() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        max_spec: 128,
        ..SpecConfig::default()
    });
    let context: Vec<u32> = (1..=16).collect();
    let mut history = Vec::new();
    for row in 0..7 {
        history.extend_from_slice(&context);
        history.extend([100 + row; 8]);
    }
    spec.commit_tokens(scope(1), &history);

    // Only the oldest two matches have 128 tokens left. The second wins the tie.
    let plan = spec.query(scope(1), &context).expect("full match");
    assert_eq!(plan.draft_tokens, history[40..]);
    assert_eq!((plan.match_len, plan.k_star, plan.score), (16, 128, 2048));
}

#[test]
fn suffix_grades_at_each_boundary() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        max_spec: 512,
        ..SpecConfig::default()
    });
    let history: Vec<u32> = (0..528).collect();
    spec.commit_tokens(scope(1), &history);
    for (matched, cap) in [(5, 12), (6, 48), (9, 48), (10, 256), (15, 256), (16, 512)] {
        let plan = spec
            .query(scope(1), &history[16 - matched..16])
            .expect("graded match");
        assert_eq!(plan.match_len, matched);
        assert_eq!(plan.draft_tokens, history[16..16 + cap]);
        assert_eq!(plan.k_star, cap as u32);
        assert_eq!(plan.score, (matched * cap) as u64);
    }
}

#[test]
fn suffix_requires_an_enabled_nonempty_continuation() {
    let history = [1, 2, 3, 4, 5];
    for (max_spec, scan_cap) in [(0, 128), (128, 0), (128, 128)] {
        let mut spec = SuffixSpeculator::new(SpecConfig {
            max_spec,
            scan_cap,
            ..SpecConfig::default()
        });
        spec.commit_tokens(scope(1), &history);
        assert_eq!(spec.query(scope(1), &[]), None);
        assert_eq!(spec.query(scope(1), &history[..3]), None);
        assert_eq!(spec.query(scope(1), &history), None);
        let plan = spec.query(scope(1), &history[..4]);
        assert_eq!(
            plan.map(|p| p.draft_tokens),
            (max_spec > 0 && scan_cap > 0).then(|| vec![5])
        );
    }
}

#[test]
fn suffix_round_is_committed_only_and_rollback_is_zero_mutation() {
    let mut spec = SuffixSpeculator::new(SpecConfig::default());
    let mut base: Vec<u32> = (1..=8).collect();
    base.push(50);
    spec.commit_tokens(scope(1), &base);
    let context: Vec<u32> = (1..=8).collect();

    let round = spec.begin_round(scope(1), &context, 4);
    let draft = round.draft().to_vec();
    assert_eq!(draft, vec![50]);
    round.rollback();
    assert_eq!(
        spec.query(scope(1), &context)
            .expect("still there")
            .draft_tokens,
        vec![50]
    );

    let round = spec.begin_round(scope(1), &context, 4);
    let draft = round.draft().to_vec();
    // Accepted committed tokens are appended; the speculative draft itself was never indexed.
    round.commit(&[60]);
    assert_eq!(draft, vec![50]);
    let after = spec.query(scope(1), &context).expect("continuation");
    assert_eq!(after.draft_tokens, vec![50, 60]);

    let round = spec.begin_round(scope(1), &context, 2);
    assert!(round.draft().len() <= 2);
    round.rollback();
}

#[test]
fn suffix_store_is_bounded() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 32,
        max_spec: 8,
        scan_cap: 4,
    });
    let tokens: Vec<u32> = (0..200).collect();
    spec.commit_tokens(scope(3), &tokens);
    // Old tokens were evicted from the bounded ring.
    let old: Vec<u32> = (0..8).collect();
    assert!(spec.query(scope(3), &old).is_none());
    let recent: Vec<u32> = (184..192).collect();
    let plan = spec.query(scope(3), &recent).expect("recent match");
    assert_eq!(plan.draft_tokens, (192..200).collect::<Vec<_>>());
    assert!(spec.store_count() <= 1);
}

#[test]
fn eco_spec_prefers_warm_expert_branches_and_keeps_tree_connected() {
    let config = EcoSpecConfig {
        max_nodes: 8,
        max_depth: 8,
        min_survival_permille: 100,
        lambda_milli: 14_000,
        c_expert_milli: 10,
        c_row_milli: 10,
        predictor_acc_pct: 100,
        fallback_new_experts: 3,
    };
    let warm: HashSet<u16> = (1..=6).collect();
    let nodes = vec![
        DraftNode {
            token: 100,
            parent: None,
            depth: 1,
            survival_permille: 900,
            experts: (1..=6).collect(),
        },
        DraftNode {
            token: 200,
            parent: None,
            depth: 1,
            survival_permille: 900,
            experts: (50..=55).collect(),
        },
        DraftNode {
            token: 101,
            parent: Some(0),
            depth: 2,
            survival_permille: 900,
            experts: (1..=6).collect(),
        },
        DraftNode {
            token: 201,
            parent: Some(1),
            depth: 2,
            survival_permille: 900,
            experts: (50..=55).collect(),
        },
    ];
    let scored = eco_spec_select(&nodes, &warm, &config);
    assert!(scored.selected_indices.contains(&0));
    assert!(scored.selected_indices.contains(&2));
    assert!(!scored.selected_indices.contains(&1));
    assert!(!scored.selected_indices.contains(&3));
    assert_eq!(scored.draft_tokens, vec![100, 101]);
    assert!(scored.estimated_survival >= 1800);
}

#[test]
fn drr_fairness_and_ragged_k_star_and_free_ride_along() {
    assert_eq!(adaptive_k_star(0, 16), 0);
    assert_eq!(adaptive_k_star(1000, 16), 16);
    assert_eq!(adaptive_k_star(500, 16), 8);

    let mut planner = DrrPlanner::new(100);
    let work = vec![
        PendingUserWork {
            user_id: 1,
            pending_prefill_tokens: 400,
            active_decodes: 0,
            acceptance_permille: 0,
            coalesced_tool_prefill: false,
        },
        PendingUserWork {
            user_id: 2,
            pending_prefill_tokens: 400,
            active_decodes: 0,
            acceptance_permille: 0,
            coalesced_tool_prefill: false,
        },
    ];
    let mut total: HashMap<u32, u32> = HashMap::new();
    for _ in 0..4 {
        let plan = planner.plan(&work, 250, 200, 0);
        let sum: u32 = plan.iter().map(|entry| entry.prefill_tokens).sum();
        assert!(sum <= 250);
        let max = plan
            .iter()
            .map(|entry| entry.prefill_tokens)
            .max()
            .unwrap_or(0);
        let min = plan
            .iter()
            .map(|entry| entry.prefill_tokens)
            .min()
            .unwrap_or(0);
        assert!(max - min <= 100);
        for entry in plan {
            *total.entry(entry.user_id).or_insert(0) += entry.prefill_tokens;
        }
    }
    let one = *total.get(&1).unwrap_or(&0);
    let two = *total.get(&2).unwrap_or(&0);
    assert!(one.abs_diff(two) <= 100, "DRR drift {one} vs {two}");

    // Ragged K* across users plus coalesced free decode ride-along.
    let ragged = vec![
        PendingUserWork {
            user_id: 10,
            pending_prefill_tokens: 300,
            active_decodes: 2,
            acceptance_permille: 900,
            coalesced_tool_prefill: true,
        },
        PendingUserWork {
            user_id: 20,
            pending_prefill_tokens: 300,
            active_decodes: 1,
            acceptance_permille: 200,
            coalesced_tool_prefill: false,
        },
    ];
    let mut planner2 = DrrPlanner::new(256);
    let plan = planner2.plan(&ragged, 4096, 512, 10);
    let by_user: HashMap<u32, _> = plan.iter().map(|entry| (entry.user_id, entry)).collect();
    let u10 = by_user[&10];
    let u20 = by_user[&20];
    // ABI caps verify width at 8 tokens per slot; the default lead cap L=5
    // bounds u10's extra rows relative to the floor after its two mandatory
    // anchors, while still letting it verify more rows than u20.
    assert!(u10.k_star > u20.k_star);
    assert_eq!(u20.k_star, 1);
    assert!(u10.k_star <= 8 && u20.k_star <= 8);
    assert!(u10.decode_rows > u20.decode_rows);
    assert_eq!(u10.free_decode_ride_along, 2);
    assert_eq!(u20.free_decode_ride_along, 0);
    let used: u32 = plan
        .iter()
        .map(|entry| entry.decode_rows + entry.prefill_tokens)
        .sum();
    assert!(used <= 4096);
    assert!(plan.iter().all(|entry| entry.prefill_tokens > 0));

    // Decode-first: when decode rows consume the entire step, prefill is zero.
    let decode_heavy = vec![PendingUserWork {
        user_id: 30,
        pending_prefill_tokens: 300,
        active_decodes: 4,
        acceptance_permille: 1000,
        coalesced_tool_prefill: false,
    }];
    let mut planner3 = DrrPlanner::new(256);
    let plan = planner3.plan(&decode_heavy, 64, 512, 16);
    assert!(plan[0].decode_rows <= 64);
    assert_eq!(
        plan[0].prefill_tokens + plan[0].decode_rows,
        64,
        "mandatory decodes and verify rows are reserved before prefill"
    );
    assert!(plan[0].k_star <= 8);
}

#[test]
fn fabric_gate_prevents_gpu_decode_and_burst_overlap() {
    let gate = Arc::new(FabricGate::new());
    let decode = gate.try_enter_decode().expect("decode");
    assert!(gate.try_acquire_burst().is_none());
    assert!(
        gate.acquire_burst_timeout(Duration::from_millis(10))
            .is_none()
    );
    let gate_for_thread = gate.clone();
    let waiter = std::thread::spawn(move || {
        gate_for_thread
            .acquire_burst_timeout(Duration::from_millis(500))
            .is_some()
    });
    std::thread::sleep(Duration::from_millis(20));
    drop(decode);
    assert!(waiter.join().expect("join"));
    // Waiter dropped its burst guard when the closure returned.
    assert!(!gate.burst_active());
    let burst = gate.try_acquire_burst().expect("burst");
    assert!(gate.try_enter_decode().is_none());
    drop(burst);
    let _decode = gate.try_enter_decode().expect("decode again");
}

#[test]
fn drr_never_exceeds_row_budget_and_reserves_mandatory_decodes() {
    let work = vec![
        PendingUserWork {
            user_id: 1,
            pending_prefill_tokens: 0,
            active_decodes: 1,
            acceptance_permille: 1000,
            coalesced_tool_prefill: false,
        },
        PendingUserWork {
            user_id: 2,
            pending_prefill_tokens: 0,
            active_decodes: 1,
            acceptance_permille: 1000,
            coalesced_tool_prefill: false,
        },
    ];
    let mut planner = DrrPlanner::new(256);
    let plan = planner.plan(&work, 8, 512, 16);
    let total: u32 = plan.iter().map(|entry| entry.decode_rows).sum();
    assert!(total <= 8, "planned {total} rows for an 8-row budget");
    for entry in &plan {
        assert!(entry.k_star <= 8, "verify width exceeds ABI slot width");
    }
    // Both users must get their mandatory decode row before any verify rows.
    assert!(plan.iter().all(|entry| entry.decode_rows >= 1));
    assert_eq!(
        plan.iter().map(|entry| entry.user_id).collect::<Vec<_>>(),
        vec![1, 2]
    );

    // Mandatory decodes themselves exceeding the budget are fairly deferred.
    let overload = vec![
        PendingUserWork {
            user_id: 3,
            pending_prefill_tokens: 100,
            active_decodes: 8,
            acceptance_permille: 1000,
            coalesced_tool_prefill: false,
        },
        PendingUserWork {
            user_id: 4,
            pending_prefill_tokens: 100,
            active_decodes: 8,
            acceptance_permille: 1000,
            coalesced_tool_prefill: false,
        },
    ];
    let mut planner2 = DrrPlanner::new(256);
    let plan = planner2.plan(&overload, 8, 512, 16);
    let decode_total: u32 = plan.iter().map(|entry| entry.decode_rows).sum();
    assert!(
        decode_total <= 6,
        "prefill floor must leave decode room bounded"
    );
    let prefill_total: u32 = plan.iter().map(|entry| entry.prefill_tokens).sum();
    assert_eq!(
        prefill_total, 2,
        "pending prefill must keep a guaranteed floor"
    );
    assert_eq!(plan[0].decode_rows, 3);
    assert_eq!(plan[1].decode_rows, 3);
}

#[test]
fn drr_256_decoders_never_starve_one_pending_prefill() {
    let mut work: Vec<PendingUserWork> = (1..=256)
        .map(|user_id| PendingUserWork {
            user_id,
            pending_prefill_tokens: 0,
            active_decodes: 1,
            acceptance_permille: 1000,
            coalesced_tool_prefill: false,
        })
        .collect();
    work.push(PendingUserWork {
        user_id: 999,
        pending_prefill_tokens: 256,
        active_decodes: 0,
        acceptance_permille: 0,
        coalesced_tool_prefill: false,
    });
    let mut planner = DrrPlanner::new(256);
    for _ in 0..8 {
        let plan = planner.plan(&work, 64, 512, 16);
        let pending = plan
            .iter()
            .find(|entry| entry.user_id == 999)
            .expect("pending user plan");
        assert!(
            pending.prefill_tokens > 0,
            "256 decoders must never starve a pending prefill"
        );
        let used: u32 = plan
            .iter()
            .map(|entry| entry.decode_rows + entry.prefill_tokens)
            .sum();
        assert!(used <= 64, "planned {used} rows for 64-row budget");
    }
}

#[test]
fn drr_lead_cap_bounds_k512_coder_against_six_peers() {
    let work: Vec<PendingUserWork> = (0..7)
        .map(|index| PendingUserWork {
            user_id: index + 1,
            pending_prefill_tokens: 0,
            active_decodes: 1,
            acceptance_permille: if index == 0 { 1000 } else { 200 },
            coalesced_tool_prefill: false,
        })
        .collect();
    let mut planner = DrrPlanner::with_lead_cap(256, 5);
    assert_eq!(planner.lead_cap(), 5);
    let mut totals: HashMap<u32, u64> = HashMap::new();
    for _ in 0..100 {
        let plan = planner.plan(&work, 4096, 512, 512);
        for entry in plan {
            *totals.entry(entry.user_id).or_insert(0) += u64::from(entry.decode_rows);
        }
    }
    let coder = totals[&1];
    let peer_min = (2..=7).map(|id| totals[&id]).min().expect("peers");
    let peer_max = (2..=7).map(|id| totals[&id]).max().expect("peers");
    assert!(
        coder <= peer_min + 5,
        "K=512 coder lead {} exceeds L=5 over floor {}",
        coder,
        peer_min
    );
    assert!(coder >= peer_min, "coder must still make progress");
    assert!(peer_max - peer_min <= 1, "interactive peers stay fair");
}

struct TestRng(u64);

impl TestRng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[(self.next() % values.len() as u64) as usize]
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Aggregate-equivalent empty peer session: forcing the two-item general path
/// gives the same grants and state as one item, so it is an oracle for the
/// single-item fast path without a second implementation in this test.
fn shadowed_item(item: &PendingUserWork) -> [PendingUserWork; 2] {
    [
        item.clone(),
        PendingUserWork {
            user_id: item.user_id,
            pending_prefill_tokens: 0,
            active_decodes: 0,
            acceptance_permille: item.acceptance_permille,
            coalesced_tool_prefill: false,
        },
    ]
}

#[test]
fn drr_single_item_matches_general_path_black_box() {
    let users = [1u32, 2, 3, 17];
    let chunks = [0u32, 1, 3, 64, 256, 512, 2048];
    let specs = [0u32, 1, 8, 16, 512];
    for (quantum, lead_cap, seed) in [
        (1u32, 0u32, 0x1234_5678_9abc_def1u64),
        (256, 5, 0x0f0f_1e1e_2d2d_3c3cu64),
        (7, 512, 0xfeed_face_dead_beefu64),
    ] {
        let budgets: &[u32] = if quantum <= 3 {
            &[0, 1, 2, 3, 8, 16, 64, 384]
        } else {
            &[0, 1, 2, 3, 8, 16, 64, 384, 4096, 8192]
        };
        let mut fast = DrrPlanner::with_lead_cap(quantum, lead_cap);
        let mut general = DrrPlanner::with_lead_cap(quantum, lead_cap);
        let mut rng = TestRng(seed);
        for step in 0..500 {
            let max_batch_tokens = rng.pick(budgets);
            let chunk_cap = rng.pick(&chunks);
            let spec_max_k = rng.pick(&specs);
            if rng.below(4) != 0 {
                let item = PendingUserWork {
                    user_id: rng.pick(&users),
                    pending_prefill_tokens: rng.pick(&[0, 1, 17, 256, 300, 512, 8192]),
                    active_decodes: rng.pick(&[0, 1, 2, 4, 64, 256]),
                    acceptance_permille: rng.pick(&[0, 1, 200, 500, 1000, 1001]),
                    coalesced_tool_prefill: rng.below(2) == 0,
                };
                let planned = fast.plan(
                    std::slice::from_ref(&item),
                    max_batch_tokens,
                    chunk_cap,
                    spec_max_k,
                );
                let expected = general.plan(
                    &shadowed_item(&item),
                    max_batch_tokens,
                    chunk_cap,
                    spec_max_k,
                );
                assert_eq!(
                    planned, expected,
                    "seed {seed:#x} step {step} quantum {quantum} lead {lead_cap}"
                );
            } else {
                let count = 1 + rng.below(4) as usize;
                let work: Vec<_> = (0..count)
                    .map(|_| PendingUserWork {
                        user_id: rng.pick(&users),
                        pending_prefill_tokens: rng.pick(&[0, 1, 25, 512, 4096]),
                        active_decodes: rng.pick(&[0, 1, 3, 16]),
                        acceptance_permille: rng.pick(&[0, 100, 500, 1000, 1001]),
                        coalesced_tool_prefill: rng.below(2) == 0,
                    })
                    .collect();
                assert_eq!(
                    fast.plan(&work, max_batch_tokens, chunk_cap, spec_max_k),
                    general.plan(&work, max_batch_tokens, chunk_cap, spec_max_k),
                    "seed {seed:#x} step {step} quantum {quantum} lead {lead_cap}"
                );
            }
        }
    }
}

#[test]
fn drr_single_item_pressure_plan_and_future_fairness_contract() {
    let item = PendingUserWork {
        user_id: 7,
        pending_prefill_tokens: 512,
        active_decodes: 256,
        acceptance_permille: 0,
        coalesced_tool_prefill: false,
    };
    let mut planner = DrrPlanner::new(256);
    for _ in 0..16 {
        assert_eq!(
            planner.plan(std::slice::from_ref(&item), 8192, 512, 8),
            vec![PlanEntry {
                user_id: 7,
                decode_rows: 256,
                k_star: 0,
                prefill_tokens: 512,
                free_decode_ride_along: 0,
            }]
        );
    }
    let work = vec![
        PendingUserWork {
            user_id: 1,
            pending_prefill_tokens: 400,
            active_decodes: 1,
            acceptance_permille: 1000,
            coalesced_tool_prefill: true,
        },
        PendingUserWork {
            user_id: 2,
            pending_prefill_tokens: 400,
            active_decodes: 1,
            acceptance_permille: 1000,
            coalesced_tool_prefill: true,
        },
    ];
    let mut fresh = DrrPlanner::new(256);
    let planned = planner.plan(&work, 300, 512, 8);
    assert_eq!(planned, fresh.plan(&work, 300, 512, 8));
    let next = vec![
        PendingUserWork {
            user_id: 1,
            pending_prefill_tokens: 300,
            active_decodes: 1,
            acceptance_permille: 500,
            coalesced_tool_prefill: false,
        },
        PendingUserWork {
            user_id: 2,
            pending_prefill_tokens: 300,
            active_decodes: 1,
            acceptance_permille: 500,
            coalesced_tool_prefill: false,
        },
    ];
    assert_eq!(
        planner.plan(&next, 1024, 512, 8),
        fresh.plan(&next, 1024, 512, 8)
    );
}

#[test]
fn drr_partial_round_384_rotates_cursor_and_equalizes_service() {
    let work = vec![
        PendingUserWork {
            user_id: 1,
            pending_prefill_tokens: 8192,
            active_decodes: 0,
            acceptance_permille: 0,
            coalesced_tool_prefill: false,
        },
        PendingUserWork {
            user_id: 2,
            pending_prefill_tokens: 8192,
            active_decodes: 0,
            acceptance_permille: 0,
            coalesced_tool_prefill: false,
        },
    ];
    let mut planner = DrrPlanner::new(256);
    let mut totals: HashMap<u32, u32> = HashMap::new();
    let mut first_rounds = Vec::new();
    for _ in 0..4 {
        let plan = planner.plan(&work, 384, 2048, 0);
        let used: u32 = plan.iter().map(|entry| entry.prefill_tokens).sum();
        assert_eq!(used, 384);
        let g1 = plan
            .iter()
            .find(|e| e.user_id == 1)
            .expect("u1")
            .prefill_tokens;
        let g2 = plan
            .iter()
            .find(|e| e.user_id == 2)
            .expect("u2")
            .prefill_tokens;
        first_rounds.push((g1, g2));
        assert!(
            g1.abs_diff(g2) <= 128,
            "partial-round order bias: {g1} vs {g2}"
        );
        for entry in plan {
            *totals.entry(entry.user_id).or_insert(0) += entry.prefill_tokens;
        }
    }
    assert_eq!(totals[&1], totals[&2], "rounds: {first_rounds:?}");
    assert_eq!(totals[&1], 768);
}

#[test]
fn drr_enforces_per_call_chunk_cap_for_million_token_prompt() {
    let work = vec![PendingUserWork {
        user_id: 9,
        pending_prefill_tokens: 1_000_000,
        active_decodes: 0,
        acceptance_permille: 0,
        coalesced_tool_prefill: false,
    }];
    let mut planner = DrrPlanner::new(256);
    let plan = planner.plan(&work, 8192, 2048, 0);
    assert_eq!(
        plan[0].prefill_tokens, 2048,
        "per-call chunk cap must bound one plan"
    );
}

#[test]
fn suffix_ranking_and_posting_index_stay_bounded_across_wraps() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 64,
        max_spec: 8,
        scan_cap: 4,
    });
    let mut base: Vec<u32> = (1..=16).collect();
    base.extend([5, 6, 7, 8, 42]);
    spec.commit_tokens(scope(1), &base);
    let plan = spec
        .query(scope(1), &(1..=8).collect::<Vec<_>>())
        .expect("match");
    assert_eq!(plan.match_len, 8);
    assert_eq!(plan.score, 64);
    assert_eq!(plan.draft_tokens, (9..=16).collect::<Vec<_>>());

    let mut wrapped = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 64,
        max_spec: 8,
        scan_cap: 4,
    });
    for token in 0..65_536u32 {
        wrapped.commit_tokens(scope(2), &[token]);
    }
    let keys = wrapped.posting_key_count(&scope(2));
    assert!(
        keys <= 128,
        "posting index leaked {keys} keys after ring wraps"
    );
    let recent: Vec<u32> = (65_520..65_528).collect();
    let tail: Vec<u32> = (65_528..65_536).collect();
    let plan = wrapped
        .query(scope(2), &recent)
        .expect("recent continuation");
    assert_eq!(plan.draft_tokens, tail);
}

#[test]
fn eco_spec_validates_survival_topology_and_dedupes_experts() {
    let config = EcoSpecConfig {
        max_nodes: 4,
        max_depth: 8,
        min_survival_permille: 100,
        lambda_milli: 1000,
        c_expert_milli: 100,
        c_row_milli: 10,
        predictor_acc_pct: 100,
        fallback_new_experts: 1,
    };
    let warm = HashSet::new();
    let nodes = vec![
        // Duplicate expert IDs must be priced once, not six times.
        DraftNode {
            token: 1,
            parent: None,
            depth: 1,
            survival_permille: 900,
            experts: vec![7, 7, 7, 7, 7, 7],
        },
        // Survival > 1000 fails closed.
        DraftNode {
            token: 2,
            parent: None,
            depth: 1,
            survival_permille: 1001,
            experts: vec![1],
        },
        // Invalid parent index (future node) fails closed.
        DraftNode {
            token: 3,
            parent: Some(3),
            depth: 2,
            survival_permille: 900,
            experts: vec![1],
        },
        // Depth inconsistent with parent fails closed.
        DraftNode {
            token: 4,
            parent: Some(0),
            depth: 5,
            survival_permille: 900,
            experts: vec![1],
        },
    ];
    let scored = eco_spec_select(&nodes, &warm, &config);
    assert_eq!(scored.selected_indices, vec![0]);
    assert_eq!(scored.draft_tokens, vec![1]);
}

#[test]
fn fabric_gate_blocks_new_decodes_while_armor_waits() {
    let gate = Arc::new(FabricGate::new());
    let decode = gate.try_enter_decode().expect("decode");
    let gate_wait = gate.clone();
    let waiter = std::thread::spawn(move || {
        gate_wait
            .acquire_burst_timeout(Duration::from_millis(500))
            .is_some()
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(1);
    while gate.burst_waiting() == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "armor waiter never registered"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    // New decodes are refused while the Armor burst is waiting.
    assert!(gate.try_enter_decode().is_none());
    drop(decode);
    assert!(waiter.join().expect("join"));
    assert!(!gate.burst_active());
}

#[test]
fn fabric_gate_serializes_concurrent_armor_bursts_under_decode_load() {
    let gate = Arc::new(FabricGate::new());
    let completed_bursts = Arc::new(AtomicUsize::new(0));
    let decode_steps = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        let mut decode_handles = Vec::new();
        for _ in 0..2 {
            let gate = gate.clone();
            let decode_steps = decode_steps.clone();
            let stop = stop.clone();
            decode_handles.push(scope.spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let step = gate.begin_step();
                    assert!(!gate.burst_active(), "decode must never overlap a burst");
                    assert!(gate.decode_active() >= 1);
                    decode_steps.fetch_add(1, Ordering::Relaxed);
                    drop(step);
                    std::thread::yield_now();
                }
            }));
        }
        let mut burst_handles = Vec::new();
        for _ in 0..4 {
            let gate = gate.clone();
            let completed = completed_bursts.clone();
            burst_handles.push(scope.spawn(move || {
                let burst = gate
                    .acquire_burst_timeout(Duration::from_secs(3))
                    .expect("waiting armor burst must not starve behind continuous decode");
                assert_eq!(gate.decode_active(), 0, "burst must not overlap decode");
                assert!(gate.burst_active());
                for _ in 0..8 {
                    std::thread::yield_now();
                }
                drop(burst);
                completed.fetch_add(1, Ordering::Relaxed);
            }));
        }
        for handle in burst_handles {
            handle.join().expect("burst join");
        }
        stop.store(true, Ordering::Release);
        for handle in decode_handles {
            handle.join().expect("decode join");
        }
    });
    assert_eq!(completed_bursts.load(Ordering::Relaxed), 4);
    assert!(
        decode_steps.load(Ordering::Relaxed) > 0,
        "decode steps must resume after armor bursts"
    );
    assert!(!gate.burst_active());
    assert_eq!(gate.decode_active(), 0);
}

#[test]
fn burst_guard_cancel_and_unwind_release_without_leaking_fabric() {
    let gate = Arc::new(FabricGate::new());
    let decode = gate.try_enter_decode().expect("decode");
    let cancelled = Arc::new(AtomicBool::new(false));
    let gate_wait = gate.clone();
    let cancelled_wait = cancelled.clone();
    let waiter = std::thread::spawn(move || {
        gate_wait
            .acquire_burst_until(Instant::now() + Duration::from_secs(5), || {
                cancelled_wait.load(Ordering::Acquire)
            })
            .is_some()
    });
    let deadline = Instant::now() + Duration::from_secs(1);
    while gate.burst_waiting() == 0 {
        assert!(Instant::now() < deadline, "armor waiter never registered");
        std::thread::sleep(Duration::from_millis(2));
    }
    cancelled.store(true, Ordering::Release);
    gate.notify_waiters();
    assert!(!waiter.join().expect("waiter join"));
    assert_eq!(gate.burst_waiting(), 0);
    assert!(!gate.burst_active());
    drop(decode);

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _burst = gate.try_acquire_burst().expect("burst");
        panic!("worker panic must still release the burst");
    }));
    assert!(unwound.is_err());
    assert!(!gate.burst_active());
    assert_eq!(gate.burst_waiting(), 0);

    let after = gate
        .acquire_burst_until(Instant::now() + Duration::from_millis(100), || false)
        .expect("fabric usable after unwind");
    drop(after);
    assert!(!gate.burst_active());
}

#[test]
fn suffix_grades_continuation_and_prefers_longest_backward_match() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 4096,
        max_spec: 512,
        scan_cap: 128,
    });
    // Earlier block: 24-token exact prefix followed by unique continuation 9000..9300
    let mut history: Vec<u32> = (100..124).collect();
    history.extend(9000..9300);
    // Later block: repeats only the last 8 tokens (116..124) followed by wrong tokens 5000..5300
    history.extend(116..124);
    history.extend(5000..5300);
    spec.commit_tokens(scope(9), &history);

    // Query with 4-token context -> must grade cap to 12 (never gamble 512 rows on 4 tokens).
    let short_plan = spec
        .query(scope(9), &(120..124).collect::<Vec<_>>())
        .expect("short match");
    assert_eq!(short_plan.match_len, 4);
    assert_eq!(short_plan.draft_tokens.len(), 12);

    // Query with 12-token context -> must prefer earlier 12-token match (9000..) and grade cap to 256.
    let mid_plan = spec
        .query(scope(9), &(112..124).collect::<Vec<_>>())
        .expect("mid match");
    assert_eq!(mid_plan.match_len, 12);
    assert_eq!(mid_plan.draft_tokens.len(), 256);
    assert_eq!(mid_plan.draft_tokens[0], 9000);

    // Query with 24-token context -> must prefer earlier 24-token match (9000..) over newer 8-token match (5000..),
    // and unlock full continuation up to max_spec.
    let long_plan = spec
        .query(scope(9), &(100..124).collect::<Vec<_>>())
        .expect("long match");
    assert_eq!(long_plan.match_len, 24);
    assert_eq!(long_plan.draft_tokens.len(), 512);
    assert_eq!(long_plan.draft_tokens[0], 9000);
}
