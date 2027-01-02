//! B07 - realized-earliness debt policy for indivisible minimum cold chunks.
//!
//! Build and run (one core, no cargo):
//!   taskset -c 15 rustc --edition 2021 -O --test work/b07/src/b07.rs -o work/b07/b07_test
//!   taskset -c 15 work/b07/b07_test --nocapture
//!
//! Levels: L1 arithmetic on archived L0 observations, L2 deterministic simulation,
//! L3 host prototype decision core. Nothing here is an L4+ hardware claim.

#![forbid(unsafe_code)]

#[path = "../b05src/check.rs"]
pub mod check;
#[path = "../b05src/rolling.rs"]
pub mod rolling;
#[path = "../b05src/v3d.rs"]
pub mod v3d;
#[path = "../b05src/sim.rs"]
pub mod b05sim;

pub mod debt;
pub mod sim2;

use debt::{DebtFacts, DebtLimits, Spend};
use rolling::{Basis, Decision, Health, Limits, REJECT_U64, RING, WINDOW_NS};
use sim2::{Cost, Features, Policy};

const MS: u64 = 1_000_000;
const INPUT_TOKENS: u64 = 409_600;

/// Archived client observation, used only as a parameter: solo repetitive-edit decode
/// was 90.43 tok/s, i.e. an 11.06 ms step. Never a measurement made here.
fn cost_feasible() -> Cost {
    Cost {
        decode_est_ns: 11_060_000,
        row_est_ns: 1_000_000,
        fixed_ns: 2_000_000,
        tok_x100: 200,
        step_budget_ns: 500_000_000,
        err_bound_ns: 2_000_000,
        actual_err_ns: 1_500_000,
        certified: true,
    }
}

fn cost_one_token() -> Cost {
    Cost { tok_x100: 100, ..cost_feasible() }
}

fn cost_uncertified() -> Cost {
    Cost { err_bound_ns: 0, actual_err_ns: 20_000_000, certified: false, ..cost_feasible() }
}

struct Scenario {
    name: &'static str,
    cost: Cost,
    feat: Features,
    stagger_ns: u64,
    /// Extra steps on top of B05's horizon rule, for the staggered arrivals that
    /// need a longer run before a late session can finish its cold work.
    extra_steps: u64,
}

fn scenario(name: &str) -> Scenario {
    let f = Features::default();
    let s = |name: &'static str, cost, feat, stagger_ns, extra_steps| Scenario {
        name,
        cost,
        feat,
        stagger_ns,
        extra_steps,
    };
    match name {
        "baseline" => s("baseline", cost_feasible(), f, 0, 0),
        "tied_burst" => s("tied_burst", cost_feasible(), Features { tied_burst: 8, ..f }, 0, 0),
        "skipped_steps" => {
            s("skipped_steps", cost_feasible(), Features { skip_target: 0, skip_steps: 900, ..f }, 0, 0)
        }
        "cold_arrivals" => s("cold_arrivals", cost_feasible(), f, 500_000_000_000, 0),
        "one_token_per_step" => s("one_token_per_step", cost_one_token(), f, 0, 0),
        // The headline: one accepted token per step, sessions arriving while others
        // already decode. Per-step duty pacing cannot afford a 16-row chunk here.
        "one_token_cold_arrivals" => {
            s("one_token_cold_arrivals", cost_one_token(), f, 500_000_000_000, 60_000)
        }
        "unknown_bounds" => s("unknown_bounds", cost_uncertified(), f, 500_000_000_000, 0),
        "impossible_service" => s("impossible_service", sim2::shipped_default_cost(), f, 0, 0),
        "terminal_cancel" => {
            s("terminal_cancel", cost_feasible(), Features { cancel_after: 2_400, ..f }, 0, 0)
        }
        "starvation" => {
            s("starvation", cost_feasible(), Features { starve_target: 1, starve_steps: 900, ..f }, 0, 0)
        }
        "capped_grants" => s("capped_grants", cost_feasible(), Features { cap_rows: 64, ..f }, 0, 0),
        "capped_grants_mixed" => {
            s("capped_grants_mixed", cost_feasible(), Features { cap_rows: 20, ..f }, 500_000_000_000, 0)
        }
        // An acceptance collapse mid-flight: stream 0 falls from two tokens per step
        // to one token every third step, which is 39 ms per token against a 25 ms
        // budget. The floor can no longer be held and the policy must say so.
        "rate_collapse" => s(
            "rate_collapse",
            cost_feasible(),
            Features {
                rate_drop_target: 0,
                rate_drop_after: 2_000,
                rate_drop_to: 1,
                rate_drop_every: 3,
                ..f
            },
            500_000_000_000,
            0,
        ),
        // The same collapse from the very first decode step, so the realized rate is
        // already too slow when the ledger starts.
        "stalled_from_start" => s(
            "stalled_from_start",
            cost_feasible(),
            Features {
                rate_drop_target: 0,
                rate_drop_after: 0,
                rate_drop_to: 1,
                rate_drop_every: 3,
                ..f
            },
            500_000_000_000,
            0,
        ),
        // A short cold continuation admitted under decode load.
        "tool_probe" => s(
            "tool_probe",
            cost_feasible(),
            Features { tool_probe_at_ns: 450_000_000_000, tool_probe_tokens: 128, ..f },
            500_000_000_000,
            0,
        ),
        other => panic!("unknown scenario {other}"),
    }
}

const SCENARIOS: [&str; 15] = [
    "baseline",
    "tied_burst",
    "skipped_steps",
    "cold_arrivals",
    "one_token_per_step",
    "one_token_cold_arrivals",
    "unknown_bounds",
    "impossible_service",
    "terminal_cancel",
    "starvation",
    "capped_grants",
    "capped_grants_mixed",
    "rate_collapse",
    "stalled_from_start",
    "tool_probe",
];

const POLICIES: [Policy; 6] = [
    Policy::V3d,
    Policy::Exact,
    Policy::DebtThrifty,
    Policy::DebtGreedy,
    Policy::Oracle,
    Policy::Unbounded,
];

/// B05's horizon rule, plus this lane's extra steps for staggered arrivals.
fn horizon(sc: &Scenario, sessions: u32) -> u64 {
    let headroom = sc.cost.step_budget_ns.saturating_sub(sc.cost.decode_est_ns);
    let cap = if sc.feat.cap_rows == 0 { 512 } else { sc.feat.cap_rows };
    let per_step = (headroom / sc.cost.row_est_ns.max(10_000)).min(cap).max(1);
    INPUT_TOKENS.div_ceil(per_step) * sessions as u64 + 3_000 + sc.extra_steps
}

fn cfg_for(sc: &Scenario, sessions: u32, policy: Policy, extra: u64) -> sim2::Config {
    sim2::Config {
        sessions,
        input_tokens: INPUT_TOKENS,
        stagger_ns: sc.stagger_ns,
        horizon_steps: horizon(sc, sessions) + extra,
        cost: sc.cost,
        policy,
        feat: sc.feat,
        margin_ns: 0,
    }
}

// ---------------------------------------------------------------------------------------
// 1. Control: this harness must reproduce B05's harness before any comparison counts.
// ---------------------------------------------------------------------------------------

#[test]
fn harness_reproduces_b05_on_b05_matrix() {
    let mut checked = 0u64;
    for name in SCENARIOS {
        if name == "rate_collapse" || name == "stalled_from_start" || name == "tool_probe" {
            continue; // features B05 does not have
        }
        let sc = scenario(name);
        for sessions in [1u32, 2, 4, 8] {
            for policy in [Policy::V3d, Policy::Exact] {
                let b05 = b05sim::run(&b05sim::Config {
                    sessions,
                    input_tokens: INPUT_TOKENS,
                    stagger_ns: sc.stagger_ns,
                    horizon_steps: horizon(&sc, sessions),
                    cost: b05sim::Cost {
                        decode_est_ns: sc.cost.decode_est_ns,
                        row_est_ns: sc.cost.row_est_ns,
                        fixed_ns: sc.cost.fixed_ns,
                        tok_x100: sc.cost.tok_x100,
                        step_budget_ns: sc.cost.step_budget_ns,
                        err_bound_ns: sc.cost.err_bound_ns,
                        actual_err_ns: sc.cost.actual_err_ns,
                        certified: sc.cost.certified,
                    },
                    policy: match policy {
                        Policy::V3d => b05sim::Policy::V3d,
                        _ => b05sim::Policy::Exact,
                    },
                    feat: b05sim::Features {
                        tied_burst: sc.feat.tied_burst,
                        skip_target: sc.feat.skip_target,
                        skip_steps: sc.feat.skip_steps,
                        starve_target: sc.feat.starve_target,
                        starve_steps: sc.feat.starve_steps,
                        cancel_after: sc.feat.cancel_after,
                        cap_rows: sc.feat.cap_rows,
                    },
                    margin_ns: 0,
                });
                let mine = sim2::run(&cfg_for(&sc, sessions, policy, 0));
                assert_eq!(b05.steps, mine.steps, "{name}/{sessions}/{policy:?} steps");
                assert_eq!(b05.clock_ns, mine.clock_ns, "{name}/{sessions}/{policy:?} clock");
                assert_eq!(b05.granted, mine.granted, "{name}/{sessions}/{policy:?} granted");
                assert_eq!(b05.deferred, mine.deferred, "{name}/{sessions}/{policy:?} deferred");
                assert_eq!(b05.denied, mine.denied, "{name}/{sessions}/{policy:?} denied");
                assert_eq!(
                    b05.floor_refused, mine.floor_refused,
                    "{name}/{sessions}/{policy:?} refused"
                );
                assert_eq!(
                    b05.uncertified, mine.uncertified,
                    "{name}/{sessions}/{policy:?} uncertified"
                );
                assert_eq!(
                    b05.violated_streams, mine.violated_streams,
                    "{name}/{sessions}/{policy:?} violated"
                );
                assert_eq!(b05.streams.len(), mine.streams.len());
                for (x, y) in b05.streams.iter().zip(mine.streams.iter()) {
                    assert_eq!(x.visible, y.visible, "{name}/{sessions}/{policy:?} visible");
                    assert_eq!(x.prefilled, y.prefilled, "{name}/{sessions}/{policy:?} prefilled");
                    assert_eq!(x.offer, y.offer, "{name}/{sessions}/{policy:?} offer");
                    assert_eq!(x.stop, y.stop, "{name}/{sessions}/{policy:?} stop");
                    assert_eq!(x.exact_ok, y.exact_ok, "{name}/{sessions}/{policy:?} exact_ok");
                    assert_eq!(x.brute_ok, y.brute_ok, "{name}/{sessions}/{policy:?} brute_ok");
                    assert_eq!(x.min_window, y.min_window, "{name}/{sessions}/{policy:?} minwin");
                    assert_eq!(
                        x.mean_rate_x1000, y.mean_rate_x1000,
                        "{name}/{sessions}/{policy:?} rate"
                    );
                    assert_eq!(x.evaluated, y.evaluated);
                }
                checked += 1;
            }
        }
    }
    println!("b05 harness reproductions checked: {checked}");
    assert!(checked >= 96, "control too small: {checked}");
}

// ---------------------------------------------------------------------------------------
// 2. The criterion, the units and the ties, on the debt core itself.
// ---------------------------------------------------------------------------------------

/// The debt core keeps B05's exact past obligation and only replaces the future bound.
#[test]
fn debt_core_keeps_b05_past_ledger_and_uses_real_time_units() {
    // A67's own witness: 400 commits at 25 ms, decided 24 ms before the deadline.
    let mut ring = [0u64; RING];
    for (i, slot) in ring.iter_mut().enumerate() {
        *slot = 25 * MS * i as u64;
    }
    let now = 9_976 * MS;
    let exact = rolling::stream_t_max(ring, 400, 0, 400, 1);
    assert_eq!(exact, WINDOW_NS);

    // With every later step cheap, the debt bound is the same instant: the oldest
    // bill is discharged by this step, so its bound is exactly its due date.
    let c_cheap = 13_060_000;
    let d = debt::stream_debt_max(ring, 400, 0, 400, 1, 1, 1, c_cheap, 0);
    assert_eq!(d, WINDOW_NS, "the discharged oldest bill must not tighten the bound");

    // Real time units. On a ring that runs at exactly the cheap pace, every bill is
    // binding, so one extra nanosecond per step costs 399 nanoseconds of bound.
    let mut fast = [0u64; RING];
    for (i, slot) in fast.iter_mut().enumerate() {
        *slot = c_cheap * i as u64;
    }
    assert_eq!(debt::stream_debt_max(fast, 400, 0, 400, 1, 1, 1, c_cheap, 0), WINDOW_NS);
    assert_eq!(
        debt::stream_debt_max(fast, 400, 0, 400, 1, 1, 1, c_cheap + 1, 0),
        WINDOW_NS - 399,
        "the bound is in nanoseconds, not in steps or rows"
    );

    // The bank is realized earliness against the committed pace line at `now`.
    let ahead_now = c_cheap * 399;
    let bank = debt::stream_bank(fast, 400, 0, 400, 1, 1, 1, c_cheap, 0, ahead_now, 25 * MS);
    assert_eq!(bank, WINDOW_NS as i128 - (ahead_now as i128 + 25 * MS as i128));
    assert!(bank > 0, "a stream running ahead of the pace line must own a bank: {bank}");
    let behind = debt::stream_bank(fast, 400, 0, 400, 1, 1, 1, c_cheap, 0, now, 25 * MS);
    assert!(behind < 0, "the same stream, asked 24 ms after its last commit, owes time: {behind}");

    // A realized rate below one token per step must be charged as it was realized.
    // One token every third step is a rate of 1/3, not a rate of one, and at that
    // rate the 399 owed tokens do not fit in the window at all.
    assert_eq!(
        debt::stream_debt_max(fast, 400, 0, 400, 1, 1, 3, c_cheap, 0),
        REJECT_U64,
        "a 1/3 rate must charge three steps per token, which cannot catch up here"
    );
    assert_eq!(
        debt::stream_debt_max(fast, 400, 0, 400, 1, 1, 2, c_cheap, 0),
        WINDOW_NS - 399 * c_cheap,
        "a 1/2 rate must charge two steps per token"
    );
    assert_eq!(debt::stream_debt_max(fast, 400, 0, 400, 1, 0, 1, c_cheap, 0), REJECT_U64);

    // Out of domain: refuse, never wrap.
    assert_eq!(debt::stream_debt_max(ring, 401, 0, 400, 1, 1, 1, c_cheap, 0), REJECT_U64);
    assert_eq!(debt::stream_debt_max(ring, 400, 0, 400, 0, 1, 1, c_cheap, 0), REJECT_U64);
    assert_eq!(
        debt::stream_debt_max([u64::MAX; RING], 400, 0, 400, 1, 1, 1, c_cheap, 0),
        REJECT_U64
    );
    assert_eq!(
        debt::stream_debt_max(ring, 400, 0, 400, 1, 1, 1, c_cheap, WINDOW_NS + 1),
        REJECT_U64
    );
    // A non-monotone ring is refused, exactly as B05 refuses it.
    let mut bad = [0u64; RING];
    bad[1] = 5;
    bad[0] = 9;
    assert_eq!(debt::stream_debt_max(bad, 2, 0, 2, 1, 1, 1, c_cheap, 0), REJECT_U64);
}

/// Every simultaneous expiry needs its own replacement, in the debt bound too.
#[test]
fn tied_expiries_need_every_replacement() {
    let mut ring = [0u64; RING];
    for (i, slot) in ring.iter_mut().enumerate() {
        *slot = 100 * MS * (i / 4) as u64;
    }
    // Four tokens expire together at 10 s. Four replacements discharge the group.
    let b4 = rolling::stream_t_max(ring, 400, 0, 400, 4);
    let b3 = rolling::stream_t_max(ring, 400, 0, 400, 3);
    assert_eq!(b4, WINDOW_NS);
    assert_eq!(b3, WINDOW_NS - 1);
    // The debt bound charges the step-quantized catch-up, so a tie group is charged
    // per step, not per token: four tokens at two per step is two steps, not four.
    let d4 = debt::stream_debt_max(ring, 400, 0, 400, 4, 4, 1, 20 * MS, 0);
    let d2 = debt::stream_debt_max(ring, 400, 0, 400, 2, 2, 1, 20 * MS, 0);
    assert!(d4 >= WINDOW_NS, "four replacements must admit a finish at 10 s: {d4}");
    assert!(d2 < d4, "two per step must be charged for fewer catch-up steps: {d2} {d4}");
    // And the criterion agrees: four replacements hold, three do not.
    let ts: Vec<u64> = (0..400).map(|i| 100 * MS * (i / 4) as u64).collect();
    let stop = WINDOW_NS + 1;
    let mut four = ts.clone();
    four.extend_from_slice(&[WINDOW_NS; 4]);
    let mut three = ts.clone();
    three.extend_from_slice(&[WINDOW_NS; 3]);
    assert!(check::deadlines_hold(&four, 0, stop));
    assert!(!check::deadlines_hold(&three, 0, stop));
}

/// A stream that has not yet delivered 400 tokens owns no bank at all.
#[test]
fn startup_owes_the_bill_and_owns_no_bank() {
    let empty = rolling::empty_ring();
    // Offer at zero, nothing delivered: the startup bill is due at 10 s.
    let d = debt::stream_debt_max(empty, 0, 0, 0, 1, 1, 1, 13_060_000, 0);
    assert_eq!(
        d,
        WINDOW_NS - 399 * 13_060_000,
        "the startup bill must charge the whole remaining 399-token run"
    );
    // A step that cannot fit even the cheapest catch-up is refused, not granted.
    assert_eq!(debt::stream_debt_max(empty, 0, 0, 0, 1, 1, 1, 30 * MS, 0), REJECT_U64);
    assert!(!debt::floor_feasible(30 * MS, 1, 1, 0));
    assert!(debt::floor_feasible(24 * MS, 1, 1, 0));
    assert!(debt::floor_feasible(48 * MS, 2, 1, 0), "two tokens per step halves the run");
    assert!(debt::floor_feasible(8 * MS, 1, 3, 0), "one token every third step fits at 8 ms");
    assert!(!debt::floor_feasible(9 * MS, 1, 3, 0), "and does not at 9 ms");
    assert!(!debt::floor_feasible(13_060_000, 0, 1, 0), "an unobserved rate is not a rate");
    // B05's own boundary, unchanged.
    assert!(rolling::budget_ok(24_999_999, 0));
    assert!(!rolling::budget_ok(25_000_000, 1));
    // The archived solo prose rate cannot hold the floor at one token per step.
    assert!(!debt::floor_feasible(1_000_000_000_000 / 39_370, 1, 1, 0));
    assert!(debt::floor_feasible(1_000_000_000_000 / 90_430, 1, 1, 0));
}

/// The spend is indivisible and the decision is typed.
#[test]
fn spend_is_indivisible_and_decisions_are_typed() {
    let now = 9_976 * MS;
    let base = Limits {
        now,
        fixed: 12_250_000,
        row: 250_000,
        decode: 10 * MS,
        err: 0,
        cap: 512,
        min_rows: 16,
        tokens: 1,
        p_max_ns: 25 * MS,
        margin_ns: 0,
    };
    let lim = DebtLimits { base, step_budget_ns: 500 * MS, gap_ns: debt::MIXED_GAP_NS };
    let c_cheap = 10 * MS;
    // Clean, certified, feasible: a minimum chunk is admissible and Thrifty spends
    // exactly the indivisible minimum while Greedy spends the whole admissible chunk.
    let f = DebtFacts {
        t_max: WINDOW_NS,
        debt_max: WINDOW_NS,
        health: Health::Clean,
        certified: true,
        rate_realized: true,
    };
    match debt::decide_debt(f, lim, c_cheap, 1, 1, Spend::Thrifty) {
        Decision::Grant { rows, basis } => {
            assert_eq!(rows, 16, "Thrifty must spend exactly the minimum chunk");
            assert_eq!(basis, Basis::Certified);
        }
        other => panic!("expected a grant, got {other:?}"),
    }
    match debt::decide_debt(f, lim, c_cheap, 1, 1, Spend::Greedy) {
        Decision::Grant { rows, .. } => {
            assert!(rows > 16, "Greedy must spend more than the minimum when it can: {rows}");
            assert!(now + base.fixed + rows * base.row <= WINDOW_NS);
            assert!(now + base.fixed + rows * base.row <= now + debt::MIXED_GAP_NS);
        }
        other => panic!("expected a grant, got {other:?}"),
    }
    // The MIXED_GAP gate is a real gate: a 250 ms step is the longest admitted.
    let gap_rows = debt::decide_debt(f, lim, c_cheap, 1, 1, Spend::Greedy);
    if let Decision::Grant { rows, .. } = gap_rows {
        assert!(base.fixed + rows * base.row <= debt::MIXED_GAP_NS);
    }
    // A deadline too close for a minimum chunk defers rather than denies.
    let tight = DebtFacts { t_max: now + 11 * MS, ..f };
    assert_eq!(debt::decide_debt(tight, lim, c_cheap, 1, 1, Spend::Thrifty), Decision::Defer);
    // Already missed: report it.
    let over = DebtFacts { health: Health::Overdue, ..f };
    assert_eq!(debt::decide_debt(over, lim, c_cheap, 1, 1, Spend::Thrifty), Decision::Violated);
    // No plan of cheap steps can keep the ledger: refuse, never serve silently.
    let impossible = DebtFacts { debt_max: REJECT_U64, ..f };
    assert_eq!(debt::decide_debt(impossible, lim, c_cheap, 1, 1, Spend::Thrifty), Decision::Deny);
    // The same impossible guard on estimates is not evidence, so it is a labelled
    // estimate instead of a refusal - B05's discipline, unchanged.
    let est = DebtFacts { debt_max: REJECT_U64, certified: false, ..f };
    match debt::decide_debt(est, lim, c_cheap, 1, 1, Spend::Thrifty) {
        Decision::Grant { basis, .. } => assert_eq!(basis, Basis::Estimate),
        other => panic!("expected a labelled estimate grant, got {other:?}"),
    }
    // A planning rate that was never observed is an estimate, not a certified bound.
    let unobserved = DebtFacts { rate_realized: false, ..f };
    match debt::decide_debt(unobserved, lim, c_cheap, 1, 1, Spend::Thrifty) {
        Decision::Grant { basis, .. } => assert_eq!(basis, Basis::Estimate),
        other => panic!("expected a labelled estimate grant, got {other:?}"),
    }
    // Out of domain: refuse, never guess.
    let refused = DebtFacts { t_max: REJECT_U64, ..f };
    assert_eq!(debt::decide_debt(refused, lim, c_cheap, 1, 1, Spend::Thrifty), Decision::Refused);
    // Impossible service is refused even before the ledger is consulted.
    assert_eq!(debt::decide_debt(f, lim, 70_400_000, 1, 1, Spend::Thrifty), Decision::Deny);
    // A realized rate too slow to hold the floor is refused too, not served.
    assert_eq!(debt::decide_debt(f, lim, c_cheap, 1, 4, Spend::Thrifty), Decision::Deny);
}

// ---------------------------------------------------------------------------------------
// 3. The headline: per-step duty pacing defers a minimum chunk forever.
// ---------------------------------------------------------------------------------------

#[test]
fn duty_pacing_defers_forever_and_the_debt_policy_does_not() {
    println!(
        "\n{:<26} {:>3} {:<12} {:>8} {:>7} {:>7} {:>9} {:>9} {:>7} {:>8}",
        "scenario", "n", "policy", "steps", "mixed", "deny", "cold_left", "lastprog_s", "never", "clock_s"
    );
    for name in ["one_token_cold_arrivals", "one_token_per_step"] {
        let sc = scenario(name);
        for sessions in [2u32, 4, 8] {
            for policy in [Policy::V3d, Policy::Exact, Policy::DebtThrifty, Policy::DebtGreedy, Policy::Oracle] {
                let out = sim2::run(&cfg_for(&sc, sessions, policy, 0));
                let cold_left: u64 = out.streams.iter().map(|s| s.cold_remaining).sum();
                let last_prog = out
                    .streams
                    .iter()
                    .filter(|s| s.cold_remaining > 0)
                    .map(|s| s.last_progress_ns)
                    .min()
                    .unwrap_or(out.clock_ns);
                println!(
                    "{:<26} {:>3} {:<12} {:>8} {:>7} {:>7} {:>9} {:>9} {:>7} {:>8}",
                    name,
                    sessions,
                    format!("{policy:?}"),
                    out.steps,
                    out.mixed_grants,
                    out.denied,
                    cold_left,
                    last_prog / 1_000_000_000,
                    out.never_offered,
                    out.clock_ns / 1_000_000_000
                );
                // The two independent checkers must never disagree, on any policy.
                assert!(
                    out.streams.iter().all(|s| s.checkers_agree),
                    "checkers disagreed in {name}/{sessions}/{policy:?}"
                );
            }
        }
    }
    // The claim itself, on the case that produces it.
    let sc = scenario("one_token_cold_arrivals");
    for sessions in [2u32, 4, 8] {
        let exact = sim2::run(&cfg_for(&sc, sessions, Policy::Exact, 0));
        let thrifty = sim2::run(&cfg_for(&sc, sessions, Policy::DebtThrifty, 0));
        let left_exact: u64 = exact.streams.iter().map(|s| s.cold_remaining).sum();
        let left_debt: u64 = thrifty.streams.iter().map(|s| s.cold_remaining).sum();
        assert!(left_exact > 0, "B05 should leave cold work unfinished at {sessions} sessions");
        assert_eq!(
            exact.mixed_grants, 0,
            "B05 must grant no mixed chunk at all at {sessions} sessions (got {})",
            exact.mixed_grants
        );
        assert!(
            exact.never_offered > 0,
            "B05 must leave a session that never produced a token at {sessions} sessions"
        );
        assert!(
            left_debt < left_exact,
            "the debt policy must finish more cold work at {sessions} sessions: {left_debt} vs {left_exact}"
        );
        assert_eq!(
            thrifty.violated_streams, 0,
            "certified debt policy must hold the floor at {sessions} sessions"
        );
        // At two sessions the horizon is long enough to finish the whole cold
        // history, so completion - not just progress - is the claim there.
        if sessions == 2 {
            assert_eq!(left_debt, 0, "two sessions must both finish their cold work");
            assert_eq!(thrifty.never_offered, 0);
        }
    }
}

/// The same case with a horizon long enough for all eight 409,600-token cold
/// histories to finish, so the claim is completion rather than progress.
#[test]
fn headline_long_horizon_completes_eight_cold_histories() {
    let sc = scenario("one_token_cold_arrivals");
    println!(
        "\n{:<14} {:>8} {:>8} {:>10} {:>10} {:>8} {:>9} {:>9} {:>10}",
        "policy", "steps", "mixed", "cold_left", "clock_s", "viol", "never", "minwin", "maxgap_ms"
    );
    for policy in [Policy::Exact, Policy::DebtThrifty, Policy::DebtGreedy] {
        let out = sim2::run(&cfg_for(&sc, 8, policy, 240_000));
        let cold_left: u64 = out.streams.iter().map(|s| s.cold_remaining).sum();
        let minwin = out
            .streams
            .iter()
            .filter(|s| s.offer != sim2::NONE)
            .map(|s| s.min_window)
            .min()
            .unwrap_or(0);
        let maxgap = out.streams.iter().map(|s| s.max_gap_ns).max().unwrap_or(0);
        println!(
            "{:<14} {:>8} {:>8} {:>10} {:>10} {:>8} {:>9} {:>9} {:>10}",
            format!("{policy:?}"),
            out.steps,
            out.mixed_grants,
            cold_left,
            out.clock_ns / 1_000_000_000,
            out.violated_streams,
            out.never_offered,
            minwin,
            maxgap / MS
        );
        assert!(out.streams.iter().all(|s| s.checkers_agree));
        if policy == Policy::Exact {
            assert_eq!(out.mixed_grants, 0, "per-step duty pacing grants nothing here");
            assert_eq!(out.never_offered, 7, "seven of eight sessions never start");
        } else {
            assert_eq!(out.violated_streams, 0, "certified debt policy must hold the floor");
        }
    }
}

// ---------------------------------------------------------------------------------------
// 4. The matrix.
// ---------------------------------------------------------------------------------------

#[test]
fn matrix_1_2_4_8_by_409600() {
    println!(
        "\n{:<26} {:>3} {:<12} {:>8} {:>7} {:>7} {:>7} {:>7} {:>6} {:>8} {:>8} {:>9} {:>9} {:>10}",
        "scenario", "n", "policy", "steps", "mixed", "defer", "deny", "uncert", "viol", "minwin",
        "p99_ms", "maxgap_ms", "cold_s", "cold_left"
    );
    for name in SCENARIOS {
        let sc = scenario(name);
        for sessions in [1u32, 2, 4, 8] {
            for policy in POLICIES {
                let out = sim2::run(&cfg_for(&sc, sessions, policy, 0));
                let agree = out.streams.iter().all(|s| s.checkers_agree);
                let minwin = out
                    .streams
                    .iter()
                    .filter(|s| s.offer != sim2::NONE)
                    .map(|s| s.min_window)
                    .min()
                    .unwrap_or(u64::MAX);
                let p99 = out.streams.iter().map(|s| s.p99_gap_ns).max().unwrap_or(0);
                let maxgap = out.streams.iter().map(|s| s.max_gap_ns).max().unwrap_or(0);
                let cold_left: u64 = out.streams.iter().map(|s| s.cold_remaining).sum();
                let cold_s = out
                    .streams
                    .iter()
                    .filter(|s| s.offer != sim2::NONE)
                    .map(|s| s.cold_duration_ns)
                    .max()
                    .unwrap_or(0);
                println!(
                    "{:<26} {:>3} {:<12} {:>8} {:>7} {:>7} {:>7} {:>7} {:>6} {:>8} {:>8} {:>9} {:>9} {:>10}",
                    sc.name,
                    sessions,
                    format!("{policy:?}"),
                    out.steps,
                    out.mixed_grants,
                    out.deferred,
                    out.denied,
                    out.uncertified,
                    out.violated_streams,
                    if minwin == u64::MAX { 0 } else { minwin },
                    p99 / MS,
                    maxgap / MS,
                    cold_s / 1_000_000_000,
                    cold_left
                );
                assert!(agree, "checkers disagreed in {name}/{sessions}/{policy:?}");
                // Every policy that claims to be safe must be safe on certified
                // inputs, and the unbounded reference must not be trusted.
                if policy == Policy::Unbounded {
                    continue;
                }
                // A forced rate collapse is an overload the policy cannot prevent,
                // so it is excluded here and asserted separately.
                if sc.cost.certified
                    && matches!(
                        name,
                        "baseline"
                            | "tied_burst"
                            | "capped_grants"
                            | "capped_grants_mixed"
                            | "terminal_cancel"
                            | "one_token_per_step"
                            | "one_token_cold_arrivals"
                            | "cold_arrivals"
                            | "tool_probe"
                    )
                    && matches!(policy, Policy::DebtThrifty | Policy::DebtGreedy | Policy::Oracle)
                {
                    assert_eq!(
                        out.violated_streams, 0,
                        "certified debt policy violated the floor in {name}/{sessions}/{policy:?}"
                    );
                }
            }
        }
    }
}
/// An overload the policy cannot prevent must still be reported, never absorbed.
#[test]
fn overload_is_reported_not_hidden() {
    println!(
        "\n{:<20} {:>3} {:<12} {:>7} {:>7} {:>7} {:>8} {:>8} {:>9}",
        "scenario", "n", "policy", "mixed", "defer", "deny", "refused", "viol", "minwin"
    );
    for name in ["rate_collapse", "stalled_from_start"] {
        let sc = scenario(name);
        for sessions in [2u32, 4, 8] {
            for policy in [Policy::DebtThrifty, Policy::DebtGreedy, Policy::Oracle] {
                let out = sim2::run(&cfg_for(&sc, sessions, policy, 0));
                let minwin = out
                    .streams
                    .iter()
                    .filter(|s| s.offer != sim2::NONE)
                    .map(|s| s.min_window)
                    .min()
                    .unwrap_or(0);
                println!(
                    "{:<20} {:>3} {:<12} {:>7} {:>7} {:>7} {:>8} {:>8} {:>9}",
                    name,
                    sessions,
                    format!("{policy:?}"),
                    out.mixed_grants,
                    out.deferred,
                    out.denied,
                    out.floor_refused,
                    out.violated_streams,
                    minwin
                );
                assert!(out.streams.iter().all(|s| s.checkers_agree));
                // A violation must never be silent. Either the policy refused the
                // service, or the exact checker reports the miss - and when the floor
                // is genuinely unreachable both must happen.
                if out.violated_streams > 0 {
                    assert!(
                        out.denied + out.floor_refused > 0,
                        "silent overload in {name}/{sessions}/{policy:?}: {} violations, no refusal",
                        out.violated_streams
                    );
                }
            }
        }
    }
    // The collapse really is an overload: one token every third step at an 11.06 ms
    // step is 33.2 ms per token against a 25 ms budget, so no policy can hold 400
    // tokens per ten seconds for that stream.
    assert!(!debt::floor_feasible(13_060_000, 1, 3, 0));
    assert!(debt::floor_feasible(12_000_000, 1, 2, 0));
    assert!(!debt::floor_feasible(13_000_000, 1, 2, 0));
}/// Repeated deferral must terminate. A policy that can never afford the indivisible
/// minimum chunk defers on every step, and the run length is the whole horizon.
#[test]
fn repeated_deferrals_terminate() {
    println!(
        "\n{:<26} {:>3} {:<12} {:>8} {:>10} {:>10} {:>9}",
        "scenario", "n", "policy", "steps", "wait_steps", "max_run", "mixed"
    );
    let sc = scenario("one_token_cold_arrivals");
    for sessions in [2u32, 4, 8] {
        for policy in [Policy::Exact, Policy::DebtThrifty, Policy::DebtGreedy] {
            let out = sim2::run(&cfg_for(&sc, sessions, policy, 0));
            println!(
                "{:<26} {:>3} {:<12} {:>8} {:>10} {:>10} {:>9}",
                sc.name,
                sessions,
                format!("{policy:?}"),
                out.steps,
                out.cold_wait_steps,
                out.max_defer_run,
                out.mixed_grants
            );
            if policy == Policy::Exact {
                // Per-step duty pacing never terminates its deferral here: the run is
                // as long as the whole horizon.
                assert_eq!(
                    out.max_defer_run, out.cold_wait_steps,
                    "B05 defers on every waiting step at {sessions} sessions"
                );
                assert!(out.max_defer_run > 1_000, "and the run is long: {}", out.max_defer_run);
            } else {
                // The debt policy banks earliness and spends it, so no single run of
                // deferrals can be the whole horizon.
                assert!(
                    out.max_defer_run < out.cold_wait_steps,
                    "the debt policy must break its deferral runs at {sessions} sessions: {} of {}",
                    out.max_defer_run,
                    out.cold_wait_steps
                );
                assert!(out.mixed_grants > 0, "and must actually grant chunks");
            }
        }
    }
}

/// Cold progress for a short tool continuation admitted under decode load.
#[test]
fn tool_continuation_latency_is_measured() {
    println!(
        "\n{:<12} {:>3} {:>12} {:>12} {:>12}",
        "policy", "n", "probe_ms", "cold_s", "maxgap_ms"
    );
    let sc = scenario("tool_probe");
    for sessions in [2u32, 4, 8] {
        for policy in [Policy::Exact, Policy::DebtThrifty, Policy::DebtGreedy] {
            let out = sim2::run(&cfg_for(&sc, sessions, policy, 0));
            let probe = out.streams.iter().find(|s| s.is_probe).expect("probe stream");
            println!(
                "{:<12} {:>3} {:>12} {:>12} {:>12}",
                format!("{policy:?}"),
                sessions,
                probe.cold_duration_ns / MS,
                out.streams.iter().map(|s| s.cold_duration_ns).max().unwrap_or(0) / 1_000_000_000,
                out.streams.iter().map(|s| s.max_gap_ns).max().unwrap_or(0) / MS
            );
            // The probe is a 128-row continuation admitted while session 0 decodes.
            // It must actually be served, or the measurement is vacuous.
            assert_ne!(
                probe.offer,
                sim2::NONE,
                "the tool continuation was never served at {sessions} sessions/{policy:?}"
            );
            assert!(
                probe.cold_duration_ns < 500 * MS,
                "tool continuation took {} ms at {sessions} sessions/{policy:?}",
                probe.cold_duration_ns / MS
            );
        }
    }
}/// Emit this lane's criterion verdicts for the same small-trace family a67 sweeps, so
/// an independent implementation in another language can check them.
#[test]
fn emit_criterion_vectors() {
    fn multisets(n: u64, k: u64, out: &mut Vec<Vec<u64>>) {
        let mut cur = vec![0u64; k as usize];
        fn go(cur: &mut Vec<u64>, i: usize, start: u64, n: u64, out: &mut Vec<Vec<u64>>) {
            if i == cur.len() {
                out.push(cur.clone());
                return;
            }
            for v in start..=n {
                cur[i] = v;
                go(cur, i + 1, v, n, out);
            }
        }
        go(&mut cur, 0, 0, n, out);
    }
    let mut text = String::new();
    let mut lines = 0u64;
    for end in 0..9u64 {
        for n in 0..9u64 {
            let mut traces = Vec::new();
            multisets(end, n, &mut traces);
            for ts in traces {
                for k in 1..5u64 {
                    let d = check::deadlines_hold_k(&ts, 0, end, k, 4);
                    let least = check::min_window_k(&ts, 0, end, 4);
                    let w = least != u64::MAX && least >= k;
                    let csv: Vec<String> = ts.iter().map(|t| t.to_string()).collect();
                    text.push_str(&format!("{}|{}|{}|{}|{}\n", csv.join(","), end, k, d, w));
                    lines += 1;
                }
            }
        }
    }
    std::fs::write("work/b07/out/criterion_vectors.txt", text).expect("write vectors");
    println!("criterion vectors emitted: {lines}");
    assert!(lines > 100_000, "sweep too small: {lines}");
}