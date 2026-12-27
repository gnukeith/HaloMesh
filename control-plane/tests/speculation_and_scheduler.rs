mod common;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::tokenizer;
use halomesh_control_plane::scheduler::{
    AcceptanceEma, DrrPlanner, FabricGate, FairnessGrant, FairnessStream, PendingUserWork,
    allocate_token_floor_drafts,
};
use halomesh_control_plane::speculation::{
    DEFAULT_DIFF_MAX_SPEC, SpecConfig, SpecFormat, SpecScope, SuffixSpeculator,
};
use halomesh_control_plane::wire::{
    ChatRequest, MAX_EDIT_VIEW_SOURCE_BYTES, MAX_EDIT_VIEW_TOTAL_GENERATED_BYTES,
    collect_edit_view_documents,
};
use serde_json::json;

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
fn drr_fairness_and_ragged_k_star_and_free_ride_along() {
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
    // Token-floor fairness gives the lower-acceptance stream more drafts so
    // both streams target the same expected committed tokens; the lead cap
    // bounds the higher-acceptance stream's row offer.
    assert!(u20.k_star > u10.k_star);
    assert_eq!(u10.k_star, 1);
    assert_eq!(u20.k_star, 3);
    assert!(u10.k_star <= 8 && u20.k_star <= 8);
    assert_eq!(u10.decode_rows, 4);
    assert_eq!(u20.decode_rows, 4);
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
fn token_floor_allocator_matches_expected_floor_and_lead_cap() {
    // Equal acceptance and committed service receive identical draft grants.
    let equal = vec![
        FairnessStream {
            committed: 10,
            acceptance_permille: 600,
            weight: 1,
            max_drafts: 8,
        };
        3
    ];
    let allocation = allocate_token_floor_drafts(&equal, 12, 100);
    assert!(allocation.target_permille > 1000);
    let first = allocation.grants[0].drafts_per_seq;
    assert!(first > 0);
    assert!(allocation.grants.iter().all(|g| g.drafts_per_seq == first));
    let rows: u32 = allocation.grants.iter().map(|g| g.draft_rows).sum();
    assert!(rows <= 12);

    // Lower acceptance gets more drafts for the same expected token floor.
    let mixed = vec![
        FairnessStream {
            committed: 0,
            acceptance_permille: 300,
            weight: 1,
            max_drafts: 8,
        },
        FairnessStream {
            committed: 0,
            acceptance_permille: 900,
            weight: 1,
            max_drafts: 8,
        },
    ];
    let allocation = allocate_token_floor_drafts(&mixed, 64, 100);
    let low = allocation.grants[0].drafts_per_seq;
    let high = allocation.grants[1].drafts_per_seq;
    assert!(low > high, "low acceptance drafts {low} vs high {high}");
    assert!(1 + low * 300 / 1000 >= 3);
    assert!(1 + high * 900 / 1000 >= 3);

    // The token-lead cap denies drafts to a leader and lets laggards catch up.
    let lead = vec![
        FairnessStream {
            committed: 50,
            acceptance_permille: 900,
            weight: 1,
            max_drafts: 8,
        },
        FairnessStream {
            committed: 0,
            acceptance_permille: 900,
            weight: 1,
            max_drafts: 8,
        },
    ];
    let allocation = allocate_token_floor_drafts(&lead, 64, 4);
    assert_eq!(allocation.grants[0].drafts_per_seq, 0);
    assert!(allocation.grants[1].drafts_per_seq > 0);
    assert!(allocation.lead_capped >= 1);

    // Zero acceptance or no available proposals grant nothing.
    let empty = vec![
        FairnessStream {
            committed: 0,
            acceptance_permille: 0,
            weight: 1,
            max_drafts: 8,
        },
        FairnessStream {
            committed: 0,
            acceptance_permille: 900,
            weight: 1,
            max_drafts: 0,
        },
    ];
    let allocation = allocate_token_floor_drafts(&empty, 64, 4);
    assert!(allocation.grants.iter().all(|g| g.draft_rows == 0));
}

#[test]
fn tiny_budget_allocator_does_not_overcharge_or_reward_zero_acceptance() {
    // Three identical streams with 2 rows: one row per stream, never two rows
    // charged to Stream 0 for a single draft.
    let equal = vec![
        FairnessStream {
            committed: 0,
            acceptance_permille: 500,
            weight: 1,
            max_drafts: 8,
        };
        3
    ];
    let allocation = allocate_token_floor_drafts(&equal, 2, 3);
    assert_eq!(allocation.target_permille, 1000);
    assert_eq!(
        allocation.grants[0],
        FairnessGrant {
            drafts_per_seq: 1,
            draft_rows: 1,
        }
    );
    assert_eq!(
        allocation.grants[1],
        FairnessGrant {
            drafts_per_seq: 1,
            draft_rows: 1,
        }
    );
    assert_eq!(
        allocation.grants[2],
        FairnessGrant {
            drafts_per_seq: 0,
            draft_rows: 0,
        }
    );
    assert!(allocation.grants.iter().map(|g| g.draft_rows).sum::<u32>() <= 2);

    // A zero-acceptance stream must never steal a tiny-budget row from
    // eligible peers (three streams force the common target back to 1000).
    let mixed = vec![
        FairnessStream {
            committed: 0,
            acceptance_permille: 0,
            weight: 1,
            max_drafts: 8,
        },
        FairnessStream {
            committed: 0,
            acceptance_permille: 500,
            weight: 1,
            max_drafts: 8,
        },
        FairnessStream {
            committed: 0,
            acceptance_permille: 500,
            weight: 1,
            max_drafts: 8,
        },
    ];
    let allocation = allocate_token_floor_drafts(&mixed, 1, 3);
    assert_eq!(allocation.target_permille, 1000);
    assert_eq!(
        allocation.grants[0],
        FairnessGrant {
            drafts_per_seq: 0,
            draft_rows: 0,
        }
    );
    assert_eq!(
        allocation.grants[1],
        FairnessGrant {
            drafts_per_seq: 1,
            draft_rows: 1,
        }
    );
    assert_eq!(
        allocation.grants[2],
        FairnessGrant {
            drafts_per_seq: 0,
            draft_rows: 0,
        }
    );
}

#[test]
fn lead_capped_leader_does_not_throttle_laggard_catchup_drafts() {
    let work = vec![
        FairnessStream {
            committed: 2,
            acceptance_permille: 600,
            weight: 1,
            max_drafts: 8,
        },
        FairnessStream {
            committed: 0,
            acceptance_permille: 600,
            weight: 1,
            max_drafts: 8,
        },
    ];
    let allocation = allocate_token_floor_drafts(&work, 16, 3);
    assert_eq!(
        allocation.grants[0].drafts_per_seq, 1,
        "leader must stay capped at its lead room: {:?}",
        allocation.grants
    );
    assert_eq!(
        allocation.grants[1].drafts_per_seq, 3,
        "laggard must receive full catch-up drafts: {:?}",
        allocation.grants
    );
}

#[derive(Clone, Copy)]
struct FairnessSimStream {
    committed: u64,
    acceptance: AcceptanceEma,
    suffix_period: u32,
    suffix_frac: u32,
    p: f64,
    rng: u64,
}

impl FairnessSimStream {
    fn new(p: f64, suffix_period: u32, suffix_frac: u32, seed: u64) -> Self {
        Self {
            committed: 0,
            acceptance: AcceptanceEma::new(),
            suffix_period,
            suffix_frac,
            p,
            rng: seed,
        }
    }

    fn next_unit(&mut self) -> f64 {
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.rng >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn draw_emitted(&mut self, drafts: u32, p: f64) -> u32 {
        let mut emitted = 1;
        for _ in 0..drafts {
            if self.next_unit() < p {
                emitted += 1;
            } else {
                break;
            }
        }
        emitted
    }

    fn is_suffix_step(&self, step: u32) -> bool {
        self.suffix_period > 0
            && (step % self.suffix_period)
                < ((self.suffix_period * self.suffix_frac + 50) / 100).max(1)
    }
}

fn simulate_three_users(uniform: bool, steps: u32) -> (f64, f64) {
    let mut streams = [
        FairnessSimStream::new(0.62, 15, 27, 0x1001),
        FairnessSimStream::new(0.62, 0, 0, 0x2002),
        FairnessSimStream::new(0.38, 0, 0, 0x3003),
    ];
    let lead_cap = 3u32;
    let max_drafts = 8u32;
    for step in 0..steps {
        let suffix = [
            streams[0].is_suffix_step(step),
            streams[1].is_suffix_step(step),
            streams[2].is_suffix_step(step),
        ];
        let drafts: [u32; 3] = if uniform {
            let work: Vec<FairnessStream> = streams
                .iter()
                .map(|stream| FairnessStream {
                    committed: stream.committed,
                    acceptance_permille: stream.acceptance.permille(),
                    weight: 1,
                    max_drafts,
                })
                .collect();
            let allocation = allocate_token_floor_drafts(&work, 16, lead_cap);
            [
                allocation.grants[0].drafts_per_seq,
                allocation.grants[1].drafts_per_seq,
                allocation.grants[2].drafts_per_seq,
            ]
        } else {
            // V18.5 uneven scheduler: suffix burst 32 rows for U1, small
            // runtime draft cap for U2, destructive backoff (0) for U3.
            [if suffix[0] { 32 } else { 2 }, 2, 0]
        };
        for (index, stream) in streams.iter_mut().enumerate() {
            let p = if suffix[index] { 0.93 } else { stream.p };
            let emitted = stream.draw_emitted(drafts[index], p);
            stream.committed += u64::from(emitted);
            if uniform && !suffix[index] {
                stream.acceptance.observe(drafts[index], emitted);
            }
        }
    }
    let rates: Vec<f64> = streams
        .iter()
        .map(|stream| stream.committed as f64 / f64::from(steps))
        .collect();
    let floor = rates.iter().copied().fold(f64::INFINITY, f64::min);
    let ceiling = rates.iter().copied().fold(0.0_f64, f64::max);
    (floor, ceiling / floor)
}

#[test]
fn three_user_uniform_fairness_simulator_collapses_skew() {
    let (old_floor, old_skew) = simulate_three_users(false, 2_000);
    let (new_floor, new_skew) = simulate_three_users(true, 2_000);
    assert!(
        old_skew >= 2.0,
        "uneven scheduler should show skew, got floor={old_floor} skew={old_skew}"
    );
    assert!(
        new_skew <= 1.15,
        "token-floor fairness must collapse skew, got floor={new_floor} skew={new_skew}"
    );
    assert!(
        new_floor > old_floor * 1.25,
        "token-floor fairness must raise the slowest-stream floor: old={old_floor} new={new_floor}"
    );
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
        coder <= peer_min + 8,
        "K=512 coder lead {} exceeds bounded service over floor {}",
        coder,
        peer_min
    );
    assert!(
        coder + 8 >= peer_min,
        "coder {} must not be starved below peer floor {}",
        coder,
        peer_min
    );
    assert!(coder > 0, "coder must still make progress");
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

#[test]
fn suffix_recovers_raw_and_json_escaped_edit_hints_with_scope_isolation_and_purge() {
    let tokenizer = tokenizer();
    let source = "pub fn add(a: u32, b: u32) -> u32 {\n    let note = \"quoted \\\\ value\\twith tab\";\n    let mixed = mixed + a;\n    mixed + b\n}\n";
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": source}
        ]
    }))
    .expect("valid request");
    let documents = collect_edit_view_documents(&request.messages);
    let raw_doc = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::WholeFile)
        .expect("whole-file view");
    assert_eq!(raw_doc.text, source);
    let escaped_doc = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::JsonEscaped)
        .expect("json-escaped view");
    let quoted = serde_json::to_string(source).expect("escape");
    let expected_escaped = &quoted[1..quoted.len() - 1];
    assert_eq!(escaped_doc.text, expected_escaped);
    assert_ne!(escaped_doc.text, source);
    let diff_context = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::DiffContext)
        .expect("diff context view");
    assert!(
        diff_context
            .text
            .split('\n')
            .next()
            .unwrap_or("")
            .starts_with(' ')
    );
    let diff_deletion = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::DiffDeletion)
        .expect("diff deletion view");
    assert!(
        diff_deletion
            .text
            .split('\n')
            .next()
            .unwrap_or("")
            .starts_with('-')
    );

    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 4096,
        max_spec: 128,
        scan_cap: 128,
    });
    let raw_tokens = tokenizer.encode(source).expect("raw encode");
    assert!(raw_tokens.len() > 16);
    spec.commit_tokens(scope(1), &raw_tokens);
    let raw_context = &raw_tokens[..raw_tokens.len() - 3];
    let raw_plan = spec.query(scope(1), raw_context).expect("raw match");
    assert_eq!(raw_plan.format, SpecFormat::Raw);
    assert_eq!(raw_plan.draft_tokens, raw_tokens[raw_tokens.len() - 3..]);

    for document in &documents {
        let tokens = tokenizer.encode(&document.text).expect("view encode");
        spec.commit_document(scope(1), document.format, &tokens);
    }
    let escaped_tokens = tokenizer.encode(&escaped_doc.text).expect("escaped encode");
    let escaped_context = &escaped_tokens[..escaped_tokens.len() - 3];
    let escaped_tail = &escaped_tokens[escaped_tokens.len() - 3..];
    let escaped_plan = spec
        .query(scope(1), escaped_context)
        .expect("escaped match");
    assert_eq!(escaped_plan.format, SpecFormat::JsonEscaped);
    assert_eq!(escaped_plan.draft_tokens, escaped_tail);

    assert!(spec.query(scope(2), escaped_context).is_none());
    assert!(spec.query(scope(2), raw_context).is_none());
    let other_model = SpecScope {
        model_id: 8,
        ..scope(1)
    };
    assert!(spec.query(other_model, escaped_context).is_none());
    let other_tokenizer = SpecScope {
        tokenizer_hash: [2; 32],
        ..scope(1)
    };
    assert!(spec.query(other_tokenizer, escaped_context).is_none());

    let escaped_doc_tokens = tokenizer
        .encode(&escaped_doc.text)
        .expect("escaped doc encode");
    spec.commit_document(scope(2), SpecFormat::JsonEscaped, &escaped_doc_tokens);
    assert!(spec.query(scope(2), escaped_context).is_some());
    assert_eq!(spec.purge_user(1), 1);
    assert!(spec.query(scope(1), escaped_context).is_none());
    assert!(spec.query(scope(1), raw_context).is_none());
    assert!(spec.query(scope(2), escaped_context).is_some());
    assert_eq!(spec.store_count(), 1);
}

#[test]
fn suffix_document_views_respect_boundaries_and_format_k_caps() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 4096,
        max_spec: 512,
        scan_cap: 128,
    });
    // Bounded documents never continue into the next document.
    let doc_a: Vec<u32> = (1..=20).collect();
    let doc_b: Vec<u32> = (100..=140).collect();
    spec.commit_document(scope(1), SpecFormat::WholeFile, &doc_a);
    spec.commit_document(scope(1), SpecFormat::WholeFile, &doc_b);
    let plan = spec
        .query(scope(1), &doc_a[..16])
        .expect("bounded whole-file continuation");
    assert_eq!(plan.format, SpecFormat::WholeFile);
    assert_eq!(plan.match_len, 16);
    assert_eq!(plan.draft_tokens, doc_a[16..]);

    // Unified-diff views stay on the short format cap even with a long anchor.
    let diff_doc: Vec<u32> = (1000..1200).collect();
    spec.commit_document(scope(1), SpecFormat::UnifiedDiff, &diff_doc);
    let diff_plan = spec
        .query(scope(1), &diff_doc[..80])
        .expect("diff continuation");
    assert_eq!(diff_plan.format, SpecFormat::UnifiedDiff);
    assert_eq!(diff_plan.match_len, 80);
    assert_eq!(diff_plan.draft_tokens.len(), 32);
    assert_eq!(diff_plan.draft_tokens, diff_doc[80..112]);

    // Whole-file and JSON-escaped views keep the long configured K budget.
    let long_doc: Vec<u32> = (2000..2700).collect();
    spec.commit_document(scope(1), SpecFormat::JsonEscaped, &long_doc);
    let long_plan = spec
        .query(scope(1), &long_doc[..100])
        .expect("escaped continuation");
    assert_eq!(long_plan.format, SpecFormat::JsonEscaped);
    assert_eq!(long_plan.match_len, 100);
    assert_eq!(long_plan.draft_tokens.len(), 512);
    assert_eq!(long_plan.draft_tokens, long_doc[100..612]);
}

#[test]
fn unified_diff_tie_with_raw_enforces_diff_k_cap() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 4096,
        max_spec: 512,
        scan_cap: 128,
    });
    let diff_doc: Vec<u32> = (1..=200).collect();
    spec.commit_tokens(scope(1), &diff_doc);
    spec.commit_document(scope(1), SpecFormat::UnifiedDiff, &diff_doc);
    // Both Raw and UnifiedDiff match 100 context tokens; Raw would offer 100
    // continuation tokens while the diff view must clamp to 32.
    let plan = spec.query(scope(1), &diff_doc[..100]).expect("tie plan");
    assert_eq!(plan.match_len, 100);
    assert_eq!(plan.format, SpecFormat::UnifiedDiff);
    assert_eq!(plan.draft_tokens.len(), DEFAULT_DIFF_MAX_SPEC);
    assert_eq!(
        plan.draft_tokens,
        diff_doc[100..100 + DEFAULT_DIFF_MAX_SPEC]
    );
}

#[test]
fn commit_document_ignores_raw_format_publicly() {
    let mut spec = SuffixSpeculator::new(SpecConfig {
        capacity_tokens: 64,
        max_spec: 8,
        scan_cap: 4,
    });
    let tokens: Vec<u32> = (1..=100).collect();
    spec.commit_document(scope(1), SpecFormat::Raw, &tokens);
    assert_eq!(spec.store_count(), 0);

    spec.commit_tokens(scope(1), &tokens[..32]);
    spec.commit_document(scope(1), SpecFormat::Raw, &tokens[50..100]);
    let plan = spec.query(scope(1), &tokens[..16]).expect("raw intact");
    assert_eq!(plan.format, SpecFormat::Raw);
    assert_eq!(plan.draft_tokens, tokens[16..24]);
}

fn tool_message_request(content: String) -> ChatRequest {
    serde_json::from_value(json!({
        "model": "m",
        "messages": [{
            "role": "tool",
            "tool_call_id": "c1",
            "content": content
        }]
    }))
    .expect("valid request")
}

#[test]
fn amplified_control_and_newline_views_stay_byte_bounded() {
    // 8,000 pairs of \x01\n = 16,000 source bytes. Uncapped JSON escaping
    // would be 8 bytes per pair (64 KiB) and diff prefixes add another byte
    // per line; both must stay inside MAX_EDIT_VIEW_SOURCE_BYTES.
    let request = tool_message_request("\u{0001}\n".repeat(8_000));
    let documents = collect_edit_view_documents(&request.messages);
    let total_generated: usize = documents.iter().map(|doc| doc.text.len()).sum();
    assert!(
        documents
            .iter()
            .all(|doc| doc.text.len() <= MAX_EDIT_VIEW_SOURCE_BYTES),
        "each generated view must be byte-capped"
    );
    assert!(
        total_generated <= MAX_EDIT_VIEW_TOTAL_GENERATED_BYTES,
        "total generated bytes {total_generated} exceeded budget"
    );
    let whole = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::WholeFile)
        .expect("whole-file view");
    assert_eq!(whole.text.len(), 16_000);
    let escaped = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::JsonEscaped)
        .expect("escaped view");
    assert_eq!(escaped.text.len(), MAX_EDIT_VIEW_SOURCE_BYTES);
    assert!(escaped.text.starts_with("\\u0001\\n\\u0001\\n"));
    let diff_context = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::DiffContext)
        .expect("diff context view");
    assert!(diff_context.text.len() <= MAX_EDIT_VIEW_SOURCE_BYTES);
    assert!(diff_context.text.len() > MAX_EDIT_VIEW_SOURCE_BYTES - 16);
    let diff_deletion = documents
        .iter()
        .find(|doc| doc.format == SpecFormat::DiffDeletion)
        .expect("diff deletion view");
    assert!(diff_deletion.text.len() <= MAX_EDIT_VIEW_SOURCE_BYTES);
    assert!(diff_deletion.text.len() > MAX_EDIT_VIEW_SOURCE_BYTES - 16);

    // Truncation must land on a UTF-8 char boundary.
    let boundary_source = format!(
        "{}é{}",
        "a".repeat(MAX_EDIT_VIEW_SOURCE_BYTES - 1),
        "b".repeat(64)
    );
    let boundary_docs =
        collect_edit_view_documents(&tool_message_request(boundary_source).messages);
    let whole = boundary_docs
        .iter()
        .find(|doc| doc.format == SpecFormat::WholeFile)
        .expect("whole-file boundary view");
    assert_eq!(whole.text.len(), MAX_EDIT_VIEW_SOURCE_BYTES - 1);
    assert!(whole.text.chars().all(|ch| ch == 'a'));
}

#[test]
fn huge_multi_call_assistant_history_and_message_scan_are_bounded() {
    let filler = serde_json::to_string(&vec!["abcdefgh"; 300]).expect("filler json");
    let mut calls = Vec::new();
    for index in 0..100 {
        let arguments = if index == 80 {
            json!({
                "path": "src/lib.rs",
                "content": "pub fn hidden_target() -> u32 { 4242 }\n"
            })
            .to_string()
        } else {
            filler.clone()
        };
        calls.push(json!({
            "id": format!("call_{index}"),
            "type": "function",
            "function": {"name": "edit_file", "arguments": arguments}
        }));
    }
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "assistant", "content": "", "tool_calls": calls}]
    }))
    .expect("assistant request");
    let documents = collect_edit_view_documents(&request.messages);
    assert!(
        documents
            .iter()
            .all(|doc| !doc.text.contains("hidden_target")),
        "scan caps must stop before parsing hundreds of tool calls"
    );
    let total_generated: usize = documents.iter().map(|doc| doc.text.len()).sum();
    assert!(total_generated <= MAX_EDIT_VIEW_TOTAL_GENERATED_BYTES);

    let mut messages = Vec::new();
    for index in 0..80 {
        let content = if index == 0 {
            "pub fn buried_source() -> u32 { 99 }\n".to_owned()
        } else {
            "tiny".to_owned()
        };
        messages.push(json!({
            "role": "tool",
            "tool_call_id": format!("c{index}"),
            "content": content
        }));
    }
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": messages
    }))
    .expect("message history request");
    let documents = collect_edit_view_documents(&request.messages);
    assert!(
        documents
            .iter()
            .all(|doc| !doc.text.contains("buried_source")),
        "message scan cap must bound history inspected"
    );
}
