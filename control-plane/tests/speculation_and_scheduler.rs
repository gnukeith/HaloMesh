use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use halomesh_control_plane::scheduler::{
    CommittedFairness, DRR_COMMITTED_WINDOW_NS, DRR_STEP_BUDGET_NS, DrrPlanner, FabricGate,
    PREFILL_AGING_GROWTH_DIVISOR, PendingUserWork, adaptive_k_star,
};
use halomesh_control_plane::speculation::{
    DraftNode, EcoSpecConfig, SpecConfig, SpecScope, SuffixSpeculator, eco_spec_select,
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
    for step in 1..=100u64 {
        let now_ns = step * DRR_STEP_BUDGET_NS;
        let plan = planner.plan_at(&work, 4096, 512, 512, now_ns);
        for entry in plan {
            *totals.entry(entry.user_id).or_insert(0) += u64::from(entry.decode_rows);
            // Each planned decode row models one committed token; the lead
            // cap bounds the committed-token total against the least-served
            // peer.
            planner.record_committed(entry.user_id, entry.decode_rows, now_ns);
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

fn decode_work(user_id: u32, active_decodes: u32, acceptance_permille: u32) -> PendingUserWork {
    PendingUserWork {
        user_id,
        pending_prefill_tokens: 0,
        active_decodes,
        acceptance_permille,
        coalesced_tool_prefill: false,
    }
}

fn prefill_work(user_id: u32, pending_prefill_tokens: u32) -> PendingUserWork {
    PendingUserWork {
        user_id,
        pending_prefill_tokens,
        active_decodes: 0,
        acceptance_permille: 0,
        coalesced_tool_prefill: false,
    }
}

#[test]
fn drr_committed_floor_and_rolling_window_mark_owner_urgent() {
    let work = vec![decode_work(1, 1, 0)];
    let mut planner = DrrPlanner::with_policy(256, 5, 400, u64::MAX);
    assert_eq!(planner.committed_floor_tokens(), 400);
    assert_eq!(planner.max_gap_ns(), u64::MAX);
    let t0 = 1_000_000_000u64;
    planner.plan_at(&work, 64, 512, 0, t0);
    assert!(
        planner.is_urgent(1, t0),
        "empty committed window is below the floor"
    );
    planner.record_committed(1, 399, t0 + 100);
    assert!(planner.is_urgent(1, t0 + 200), "399 < floor 400");
    planner.record_committed(1, 1, t0 + 300);
    assert_eq!(planner.committed_window_tokens(1, t0 + 400), 400);
    assert!(
        !planner.is_urgent(1, t0 + 400),
        "window at the floor is not urgent"
    );
    assert_eq!(planner.committed_total(1), 400);
    let window = DRR_COMMITTED_WINDOW_NS;
    assert_eq!(planner.committed_window_tokens(1, t0 + window), 400);
    assert_eq!(
        planner.committed_window_tokens(1, t0 + window + 100),
        1,
        "half-open window drops the commit at now - window"
    );
    assert_eq!(planner.committed_window_tokens(1, t0 + window + 300), 0);
    assert!(
        planner.is_urgent(1, t0 + window + 300),
        "window below the floor is urgent again"
    );
}

#[test]
fn drr_max_gap_marks_owner_urgent_despite_window_tokens() {
    let work = vec![decode_work(1, 1, 0), decode_work(2, 1, 0)];
    let mut planner = DrrPlanner::with_policy(256, 5, 400, 500_000_000);
    let t0 = 10_000_000_000u64;
    planner.plan_at(&work, 64, 512, 0, t0);
    planner.record_committed(1, 400, t0 + 100);
    planner.record_committed(2, 400, t0 + 100);
    assert!(
        !planner.is_urgent(1, t0 + 200),
        "owner at floor with a recent commit is not urgent"
    );
    assert_eq!(planner.committed_window_tokens(1, t0 + 500_000_101), 400);
    assert!(
        planner.is_urgent(1, t0 + 500_000_101),
        "max-gap is urgent even while the rolling window is at the floor"
    );
    planner.record_committed(2, 1, t0 + 500_000_000);
    assert!(
        !planner.is_urgent(2, t0 + 500_000_001),
        "fresh commit clears the max-gap urgency"
    );
}

#[test]
fn drr_urgent_owner_gets_verify_and_mandatory_before_non_urgent_peers() {
    let work = vec![decode_work(1, 1, 1000), decode_work(2, 1, 1000)];
    let mut planner = DrrPlanner::with_policy(256, 5, 400, 500_000_000);
    let t0 = 10_000_000_000u64;
    planner.plan_at(&work, 64, 512, 16, t0);
    planner.record_committed(2, 400, t0 + 100);
    assert!(
        planner.is_urgent(1, t0 + 200),
        "owner with an empty committed window is urgent"
    );
    assert!(
        !planner.is_urgent(2, t0 + 200),
        "owner at the floor with a fresh commit is not urgent"
    );
    let plan = planner.plan_at(&work, 64, 512, 16, t0 + 200);
    let urgent = plan.iter().find(|entry| entry.user_id == 1).expect("u1");
    let steady = plan.iter().find(|entry| entry.user_id == 2).expect("u2");
    assert!(urgent.k_star > 0, "urgent decoder keeps verify rows");
    assert!(urgent.decode_rows > 1);
    assert_eq!(
        steady.decode_rows, 1,
        "non-urgent decoder is capped to mandatory rows while a peer is urgent"
    );
    assert_eq!(steady.k_star, 0);

    // Scarcity: after the cursor advances to user 2, the single mandatory row
    // still goes to the urgent owner.
    let mut planner = DrrPlanner::with_policy(256, 5, 400, 500_000_000);
    planner.plan_at(&work, 64, 512, 0, t0);
    planner.record_committed(2, 400, t0 + 100);
    let plan = planner.plan_at(&work, 1, 512, 0, t0 + 200);
    let urgent = plan.iter().find(|entry| entry.user_id == 1).expect("u1");
    let steady = plan.iter().find(|entry| entry.user_id == 2).expect("u2");
    assert_eq!(
        urgent.decode_rows, 1,
        "urgent owner wins the scarce mandatory row"
    );
    assert_eq!(steady.decode_rows, 0);
}

#[test]
fn drr_prefill_aging_reserve_grows_with_wait_and_protects_from_decode() {
    let mut work: Vec<PendingUserWork> =
        (1..=64).map(|user_id| decode_work(user_id, 1, 0)).collect();
    work.push(prefill_work(900, 10_000));
    let mut planner = DrrPlanner::with_policy(256, 5, 0, u64::MAX);
    let fresh = planner.plan_at(&work, 64, 512, 0, 0);
    let fresh_prefill = fresh
        .iter()
        .find(|entry| entry.user_id == 900)
        .expect("prefill");
    assert_eq!(fresh_prefill.prefill_tokens, 1, "base reserve is one row");
    let fresh_decode: u32 = fresh.iter().map(|entry| entry.decode_rows).sum();
    assert_eq!(fresh_decode, 63, "decode keeps the rest of the batch");

    let aged = planner.plan_at(&work, 64, 512, 0, DRR_STEP_BUDGET_NS);
    let aged_prefill = aged
        .iter()
        .find(|entry| entry.user_id == 900)
        .expect("prefill");
    assert_eq!(
        aged_prefill.prefill_tokens, 32,
        "reserve grows by chunk_cap/{PREFILL_AGING_GROWTH_DIVISOR} per step and caps at half batch"
    );
    let aged_decode: u32 = aged.iter().map(|entry| entry.decode_rows).sum();
    assert_eq!(
        aged_decode, 32,
        "protected prefill rows are unavailable to decode"
    );

    let capped = planner.plan_at(&work, 64, 512, 0, 3 * DRR_STEP_BUDGET_NS);
    let capped_prefill = capped
        .iter()
        .find(|entry| entry.user_id == 900)
        .expect("prefill");
    assert_eq!(
        capped_prefill.prefill_tokens, 32,
        "aging reserve stays capped at half the batch"
    );
    let capped_decode: u32 = capped.iter().map(|entry| entry.decode_rows).sum();
    assert_eq!(capped_decode, 32);
}

#[test]
fn drr_aged_prefill_is_served_first_and_reserve_rows_cannot_be_stolen() {
    let t0 = 1_000_000_000u64;
    let mut planner = DrrPlanner::with_policy(256, 5, 0, u64::MAX);
    let first = vec![prefill_work(1, 10_000), prefill_work(2, 0)];
    planner.plan_at(&first, 64, 512, 0, t0);
    let both = vec![prefill_work(1, 10_000), prefill_work(2, 10_000)];
    let plan = planner.plan_at(&both, 64, 512, 0, t0 + 1_000_000_000);
    let aged = plan.iter().find(|entry| entry.user_id == 1).expect("aged");
    let fresh = plan.iter().find(|entry| entry.user_id == 2).expect("fresh");
    assert_eq!(aged.prefill_tokens, 63, "aged owner is served first");
    assert_eq!(fresh.prefill_tokens, 1, "fresh owner keeps its base row");

    let mut work: Vec<PendingUserWork> =
        (1..=60).map(|user_id| decode_work(user_id, 1, 0)).collect();
    work.push(prefill_work(900, 10_000));
    work.push(prefill_work(901, 10_000));
    let mut planner = DrrPlanner::with_policy(256, 5, 0, u64::MAX);
    let plan = planner.plan_at(&work, 64, 512, 0, 0);
    let first = plan.iter().find(|entry| entry.user_id == 900).expect("p1");
    let second = plan.iter().find(|entry| entry.user_id == 901).expect("p2");
    assert_eq!(first.prefill_tokens, 3);
    assert_eq!(
        second.prefill_tokens, 1,
        "reserved row for the second pending prefill is preserved"
    );
    let decode: u32 = plan.iter().map(|entry| entry.decode_rows).sum();
    assert_eq!(decode, 60);
}

#[test]
fn committed_fairness_urgent_owners_and_verify_allowance() {
    let mut fairness = CommittedFairness::new(400, 500_000_000);
    let t0 = 10_000_000_000u64;
    let one_slot: std::collections::HashMap<u32, u32> = [(1, 1), (2, 1)].into_iter().collect();
    fairness.observe(&[1, 2], &[1, 2], t0);
    assert_eq!(
        fairness.verify_allowance(&[1, 2], 1, 8, 5, t0, &one_slot),
        5
    );
    fairness.record_committed(2, 400, t0 + 100);
    assert!(fairness.is_urgent(1, t0 + 200));
    assert!(!fairness.is_urgent(2, t0 + 200));
    assert_eq!(
        fairness.verify_allowance(&[1, 2], 1, 8, 5, t0 + 200, &one_slot),
        5,
        "urgent owner keeps verify rows"
    );
    assert_eq!(
        fairness.verify_allowance(&[1, 2], 2, 8, 5, t0 + 200, &one_slot),
        0,
        "non-urgent owner is mandatory-only while a peer is urgent"
    );
    fairness.record_committed(1, 400, t0 + 300);
    assert!(fairness.urgent_owners(&[1, 2], t0 + 400).is_empty());
    fairness.record_committed(2, 400, t0 + 350);
    assert_eq!(
        fairness.verify_allowance(&[1, 2], 2, 8, 5, t0 + 400, &one_slot),
        0,
        "committed-token lead cap bounds the heavy owner"
    );
    assert_eq!(
        fairness.verify_allowance(&[1, 2], 1, 8, 5, t0 + 400, &one_slot),
        5
    );

    // Every mandatory decode slot an owner holds counts toward its projected
    // committed total, so a multi-sequence owner does not receive a full lead
    // cap per sequence.
    let mut fairness = CommittedFairness::new(400, 500_000_000);
    fairness.observe(&[1, 2], &[1, 2], t0);
    fairness.record_committed(1, 400, t0 + 10);
    fairness.record_committed(2, 400, t0 + 20);
    let two_vs_one: std::collections::HashMap<u32, u32> = [(1, 2), (2, 1)].into_iter().collect();
    assert_eq!(
        fairness.verify_allowance(&[1, 2], 1, 8, 5, t0 + 400, &two_vs_one),
        4,
        "two mandatory slots project owner 1 to 402 against peer floor 401, leaving room 4"
    );
    assert_eq!(
        fairness.verify_allowance(&[1, 2], 2, 8, 5, t0 + 400, &two_vs_one),
        5,
        "single-slot peer projects to 401 against floor 401 and keeps the full lead cap"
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
