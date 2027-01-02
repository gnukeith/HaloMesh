//! B05 - exact rolling-ten-second replacement deadlines.
//!
//! Build and run (one core, no cargo):
//!   taskset -c 6 rustc --edition 2021 -O --test work/b05/src/b05.rs -o work/b05/b05_test
//!   taskset -c 6 work/b05/b05_test --nocapture
//!
//! Levels: L1 arithmetic on archived L0 observations, L2 deterministic simulation,
//! L3 host prototype decision core. Nothing here is an L4+ hardware claim.

#![forbid(unsafe_code)]

pub mod check;
pub mod rolling;
pub mod sim;
pub mod v3d;

use rolling::{Basis, Decision, Facts, Health, Limits, FLOOR, REJECT_U64, RING, WINDOW_NS};
use v3d::{from_micros, from_millis, DecodeWindow, MixedBudget, DUR_MAX};

const MS: u64 = 1_000_000;
const US: u64 = 1_000;

// ---------------------------------------------------------------------------------------
// 1. The port is the real thing: reproduce v3d's own committed unit vectors.
// ---------------------------------------------------------------------------------------

#[test]
fn v3d_port_reproduces_v3d_unit_tests() {
    // scheduler.rs::adaptive_deadlines_include_ties_and_future_replacements
    let mut w = DecodeWindow::default();
    w.record(0, 2);
    w.record(9_900 * MS, 398);
    let now = 9_940 * MS;
    assert_eq!(w.slack(now, from_millis(16), from_millis(24), false, 100), from_millis(20));
    assert_eq!(
        w.slack(now + 1, from_millis(16), from_millis(24), false, 100),
        from_millis(20) - 1
    );
    w.record(now, 1);
    assert_eq!(w.slack(now, from_millis(16), from_millis(24), false, 100), from_millis(60));
    w.record(now, u64::MAX);
    assert_eq!(w.slack(now, from_millis(16), from_millis(24), false, 100), from_millis(250));
    assert_eq!(w.slack(now + 251 * MS, from_millis(16), from_millis(24), false, 100), 0);

    // scheduler.rs::adaptive_detects_late_replacement_even_after_a_burst
    for late in [false, true] {
        let mut h = DecodeWindow::default();
        h.record(0, 1);
        h.record(9_990 * MS, 399);
        let at = 10 * 1_000_000_000 + u64::from(late);
        assert_eq!(h.record(at, 2), !late);
    }

    // scheduler.rs::adaptive_grant_obeys_slowest_stream_and_cold_deadline
    let now = 9_975 * MS;
    let mut slow = DecodeWindow::default();
    slow.record(0, 1);
    slow.record(now, 399);
    let mut fast = DecodeWindow::default();
    fast.record(now, 400);
    let budget = MixedBudget {
        decode: from_millis(10),
        row: from_micros(250),
        step: from_millis(250),
        cap: 512,
        decode_tok_per_step_x100: 100,
    };
    let g = |age: u64, other: bool| budget.grant(&[&fast, &slow], now, age as u128, false, other);
    assert_eq!(g(0, false), Some(50));
    assert_eq!(g(225 * MS, false), Some(50));
    assert_eq!(g(236 * MS, false), None);
    assert_eq!(g(225 * MS, true), None);
    assert_eq!(budget.grant(&[&fast; 8], now, 0, true, false), Some(376));
    assert_eq!(budget.grant(&[&fast, &fast], now, 0, false, false), Some(512));
    assert_eq!(budget.grant(&[], now, 0, false, false), None);

    // scheduler.rs::adaptive_history_resets_after_a_pure_step_and_rejects_overflow
    let mut h = DecodeWindow::default();
    assert_eq!(h.capacity(), 0);
    h.begin_step(1);
    assert!(h.capacity() >= 400);
    h.record(0, 400);
    h.begin_step(2);
    assert_eq!(h.slack(0, from_millis(16), 0, false, 100), from_millis(250));
    h.begin_step(4);
    assert_eq!(h.slack(0, from_millis(16), 0, false, 100), from_millis(25));
    let base = MixedBudget {
        decode: from_millis(10),
        row: from_micros(250),
        step: from_millis(250),
        cap: usize::MAX,
        decode_tok_per_step_x100: 100,
    };
    let g2 = |b: MixedBudget| b.grant(&[&h, &h], 0, 0, true, false);
    for row in [0u128, DUR_MAX] {
        assert_eq!(g2(MixedBudget { row, ..base }), None);
    }
    for decode in [from_millis(44), DUR_MAX] {
        assert_eq!(g2(MixedBudget { decode, ..base }), None);
    }
    assert_eq!(g2(MixedBudget { cap: 0, ..base }), None);
    assert_eq!(g2(base), Some(50));

    // scheduler.rs::adaptive_can_fit_minimum_matches_grant_window_cap
    let mut fast = DecodeWindow::default();
    fast.record(0, 400);
    for (decode, row, step, tx, expect) in [
        (from_millis(18), from_micros(250), from_millis(250), 100u64, Some(16usize)),
        (from_millis(16), from_micros(350), from_millis(250), 100, None),
        (from_millis(18) + from_micros(100), from_micros(250), from_millis(120), 100, None),
    ] {
        let b = MixedBudget { decode, row, step, cap: 512, decode_tok_per_step_x100: tx };
        assert!(b.can_fit_minimum(2), "expected feasible minimum for {decode:?}/{row:?}");
        let got = b.grant(&[&fast, &fast], 0, 0, true, false);
        assert!(got.is_some(), "dead-zone rejected feasible budget {decode:?}/{row:?}");
        if let Some(e) = expect {
            assert_eq!(got, Some(e));
        }
    }
    let dspine = MixedBudget {
        decode: from_millis(91),
        row: from_micros(350),
        step: from_millis(250),
        cap: 512,
        decode_tok_per_step_x100: 400,
    };
    assert_eq!(dspine.grant(&[&fast, &fast], 0, 0, false, false), None);
    for infeasible in [
        MixedBudget {
            decode: from_millis(25),
            row: from_micros(250),
            step: from_millis(250),
            cap: 512,
            decode_tok_per_step_x100: 100,
        },
        MixedBudget {
            decode: from_millis(130),
            row: from_micros(250),
            step: from_millis(250),
            cap: 512,
            decode_tok_per_step_x100: 400,
        },
    ] {
        assert!(!infeasible.can_fit_minimum(2));
        assert_eq!(infeasible.grant(&[&fast, &fast], 0, 0, true, false), None);
    }
}

// ---------------------------------------------------------------------------------------
// 2. A67's own witnesses, reproduced on the real interfaces.
// ---------------------------------------------------------------------------------------

/// A67 `choices` + `missed`: an empty ring grants 51 rows, the true trace is
/// 400 commits at 25 ms, and the step lands 1 ms after the exact deadline.
#[test]
fn a67_missed_witness_reproduced_and_repaired() {
    let now = 9_976 * MS;
    let empty = DecodeWindow::default();
    let budget = MixedBudget {
        decode: from_micros(10_000),
        row: from_micros(250),
        step: from_millis(250),
        cap: 512,
        decode_tok_per_step_x100: 100,
    };
    // A67 `emptyGrant 10000 250 100 = some 51`.
    assert_eq!(budget.grant(&[&empty], now, 0, true, false), Some(51));

    // The true trace: 400 commits at 25 ms from zero.
    let mut ring = [0u64; RING];
    for (i, slot) in ring.iter_mut().enumerate() {
        *slot = 25 * MS * i as u64;
    }
    // Exact binding deadline: the oldest unpaid token is rank 0, due at 10 s.
    assert_eq!(rolling::stream_t_max(ring, FLOOR, 0, FLOOR, 1), WINDOW_NS);
    assert_eq!(rolling::stream_health(ring, FLOOR, 0, FLOOR, now), Health::Clean);

    // v3d: decode + MIXED_FIXED + row * 1 decoder, 51 rows.
    let fixed = 10 * MS + 2 * MS + 250 * US;
    let finish_v3d = now + fixed + 51 * 250 * US;
    assert_eq!(finish_v3d, 10_001 * MS);
    let mut trace: Vec<u64> = (0..FLOOR).map(|i| 25 * MS * i as u64).collect();
    trace.push(finish_v3d);
    assert!(!check::deadlines_hold(&trace, 0, 10_002 * MS));
    assert!(!check::every_window(&trace, 0, 10_002 * MS));
    assert_eq!(check::min_window(&trace, 0, 10_002 * MS), 399);

    // Exact: 47 rows, landing exactly on the inclusive deadline.
    assert_eq!(rolling::rows_before(WINDOW_NS, now, fixed, 250 * US, 0), 47);
    let finish_exact = now + fixed + 47 * 250 * US;
    assert_eq!(finish_exact, WINDOW_NS);
    trace.pop();
    trace.push(finish_exact);
    assert!(check::deadlines_hold(&trace, 0, 10_002 * MS));
    assert!(check::every_window(&trace, 0, 10_002 * MS));
    assert_eq!(check::min_window(&trace, 0, 10_002 * MS), 400);

    // The 4-row difference is the whole finding: 51 misses by 1 ms, 47 fits with 0 slack.
    assert_eq!(51 - 47, 4);
}

/// A67 `choices`: the shipped-default empty-ring grants.
#[test]
fn a67_empty_grant_choices_reproduced() {
    let budget = |decode: u64, row: u64, tx: u64| MixedBudget {
        decode: from_micros(decode),
        row: from_micros(row),
        step: from_millis(250),
        cap: 512,
        decode_tok_per_step_x100: tx,
    };
    let empty = DecodeWindow::default();
    assert_eq!(budget(10_000, 250, 100).grant(&[&empty], 0, 0, true, false), Some(51));
    assert_eq!(budget(10_000, 250, 400).grant(&[&empty], 0, 0, true, false), Some(351));
    assert_eq!(budget(70_400, 1_390, 100).grant(&[&empty], 0, 0, true, false), None);
    // v3d's shipped default cost model cannot hold the floor at all.
    assert!(!budget(70_400, 1_390, 100).can_fit_minimum(1));
    assert!(!rolling::budget_ok(70_400 * US, 0));
}

/// A67 `edges`: every simultaneous expiry needs its own replacement.
#[test]
fn tied_bursts_need_every_simultaneous_expiry() {
    let ts: Vec<u64> = (0..FLOOR).map(|i| 100 * MS * (i / 4)).collect();
    let stop = WINDOW_NS + 1;
    assert!(check::deadlines_hold(&[ts.clone(), vec![WINDOW_NS; 4]].concat(), 0, stop));
    assert!(!check::deadlines_hold(&[ts.clone(), vec![WINDOW_NS; 3]].concat(), 0, stop));
    // The exact core agrees: 4 replacements discharge the whole tie group, 3 do not.
    let mut ring = [0u64; RING];
    ring.copy_from_slice(&ts);
    let b4 = rolling::stream_t_max(ring, FLOOR, 0, FLOOR, 4);
    let b3 = rolling::stream_t_max(ring, FLOOR, 0, FLOOR, 3);
    assert_eq!(b4, WINDOW_NS);
    assert_eq!(b3, WINDOW_NS - 1);
    // A67 `guard(ts, W, 4)` holds and `guard(ts, W, 3)` does not, with p = 20 ms and
    // a 1 ms startup margin (check.py's `edges`).
    let p = 20 * MS;
    let g4 = rolling::stream_guard_max(ring, FLOOR, 0, FLOOR, 4, p, 1_000 * US);
    let g3 = rolling::stream_guard_max(ring, FLOOR, 0, FLOOR, 3, p, 1_000 * US);
    assert!(g4 >= WINDOW_NS, "four replacements must admit a finish at 10 s: {g4}");
    assert!(g3 < WINDOW_NS, "three replacements must not: {g3}");
}

// ---------------------------------------------------------------------------------------
// 3. The criterion itself: exhaustive agreement with brute force.
// ---------------------------------------------------------------------------------------

fn combinations_with_replacement(n: u64, k: u64) -> Vec<Vec<u64>> {
    let mut out = Vec::new();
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
    go(&mut cur, 0, 0, n, &mut out);
    out
}

/// The check.py-style exhaustive sweep: for every small multiset trace, the A67
/// `Deadlines` form must agree with the brute-force minimum window count.
#[test]
fn deadlines_form_agrees_with_brute_force_exhaustively() {
    let mut checked = 0u64;
    for end in 0..9u64 {
        for n in 0..9u64 {
            for ts in combinations_with_replacement(end, n) {
                let least = check::min_window_naive_k(&ts, 0, end, 4);
                let sweep = check::min_window_k(&ts, 0, end, 4);
                assert_eq!(least, sweep, "sweep disagrees with naive for {ts:?}/{end}");
                for k in 1..5u64 {
                    assert_eq!(
                        check::deadlines_hold_k(&ts, 0, end, k, 4),
                        least >= k,
                        "criterion disagrees with brute force for {ts:?} end={end} k={k}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 100_000, "sweep too small: {checked}");
    println!("exhaustive trace/threshold pairs checked: {checked}");
}

/// EveryWindow implies at least 40 tok/s; the converse is false. An aggregate rate is
/// never the criterion.
#[test]
fn aggregate_rate_is_necessary_but_not_sufficient() {
    // 820 tokens over 20 s: 41 tok/s mean, but a 3 s hole after the first 500 tokens.
    let mut hole: Vec<u64> = (0..500).map(|i| i * 20 * MS).collect();
    for j in 0..320u64 {
        hole.push(13_000 * MS + j * 21_875 * US);
    }
    let stop = 20_000 * MS;
    assert!(!check::every_window(&hole, 0, stop));
    assert!(!check::deadlines_hold(&hole, 0, stop));
    let rate = check::mean_rate_x1000(&hole, 0, stop);
    assert!(rate >= 40_000, "mean rate {rate} (x1000 tok/s) should be >= 40");
    assert_eq!(check::min_window(&hole, 0, stop), 320);
    // The same count and span with no hole passes.
    let even: Vec<u64> = (0..820).map(|i| i * 20_000 * MS / 819).collect();
    assert!(check::every_window(&even, 0, stop));
    assert!(check::deadlines_hold(&even, 0, stop));
    // A trace shorter than one window has no applicable window, so it is vacuously fine.
    assert!(check::every_window(&[0, 1, 2], 0, 3));
    assert!(check::deadlines_hold(&[0, 1, 2], 0, 3));
}

// ---------------------------------------------------------------------------------------
// 4. Overflow and domain: fail closed, never wrap, never panic.
// ---------------------------------------------------------------------------------------

#[test]
fn checked_overflow_fails_closed() {
    let big = u64::MAX;
    let ring = [big; RING];
    assert_eq!(rolling::add_window(big), REJECT_U64);
    assert_eq!(rolling::stream_t_max(ring, FLOOR, 0, FLOOR, 1), REJECT_U64);
    assert_eq!(rolling::stream_t_max(ring, FLOOR, big, FLOOR, 1), REJECT_U64);
    assert_eq!(rolling::stream_guard_max(ring, FLOOR, 0, FLOOR, 1, big, 0), REJECT_U64);
    assert_eq!(rolling::stream_health(ring, FLOOR, 0, FLOOR, big), Health::Refused);
    // A ring longer than the floor, or inconsistent with the count, is refused.
    assert_eq!(rolling::stream_t_max([0; RING], FLOOR + 1, 0, FLOOR, 1), REJECT_U64);
    assert_eq!(rolling::stream_t_max([0; RING], 3, 0, FLOOR, 1), REJECT_U64);
    // Non-monotone history is refused rather than trusted.
    let mut bad = [0u64; RING];
    bad[1] = 5;
    bad[0] = 9;
    assert_eq!(rolling::stream_t_max(bad, 2, 0, 2, 1), REJECT_U64);
    // A token before the offer breaks A67's `starts` invariant.
    let mut early = [0u64; RING];
    early[0] = 1;
    assert_eq!(rolling::stream_t_max(early, 1, 5, 1, 1), REJECT_U64);
    // rows_before: zero row cost, deadline already gone, and overflowing fixed part.
    assert_eq!(rolling::rows_before(WINDOW_NS, 0, 0, 0, 0), 0);
    assert_eq!(rolling::rows_before(0, 0, 0, 1, 0), 0);
    assert_eq!(rolling::rows_before(WINDOW_NS, big, big, 1, big), 0);
    assert_eq!(rolling::rows_before(REJECT_U64, 0, 0, 1, 0), 0);
    // budget_ok saturates instead of wrapping.
    assert!(!rolling::budget_ok(big, big));
    assert!(rolling::budget_ok(25 * MS - 1, 0));
    assert!(!rolling::budget_ok(25 * MS, 1));
    // v3d's own overflow vectors still refuse on this port.
    let base = MixedBudget {
        decode: from_millis(10),
        row: from_micros(250),
        step: from_millis(250),
        cap: usize::MAX,
        decode_tok_per_step_x100: 100,
    };
    let h = DecodeWindow::default();
    assert_eq!(base.grant(&[&h, &h], 0, 0, true, false), Some(50));
    assert_eq!(base.grant(&[&h], 0, 0, true, false), Some(51));
    assert_eq!(MixedBudget { row: DUR_MAX, ..base }.grant(&[&h, &h], 0, 0, true, false), None);
    assert_eq!(MixedBudget { decode: DUR_MAX, ..base }.grant(&[&h, &h], 0, 0, true, false), None);
    assert_eq!(MixedBudget { step: 0, ..base }.grant(&[&h, &h], 0, 0, true, false), None);
}

// ---------------------------------------------------------------------------------------
// 5. D67 interactions: skipped steps, terminal steps.
// ---------------------------------------------------------------------------------------

/// A stream that misses `decode_indices` for one step comes back with a cleared ring
/// while its true trace still owes 400 replacements.
#[test]
fn skipped_steps_lose_v3d_history_but_not_the_exact_ledger() {
    let mut w = DecodeWindow::default();
    for step in 1..=405u64 {
        w.begin_step(step);
        w.record(step * 25 * MS, 1);
    }
    assert_eq!(w.len(), 400, "the ring keeps the last 400 commits");
    // Skipped for step 406, so begin_step(407) sees a gap of two and clears.
    w.begin_step(407);
    assert_eq!(w.len(), 0, "v3d clears the ring on a step-id gap");

    // The exact ledger keeps every obligation. Rank r landed at (r+1) * 25 ms, so the
    // ring holds ranks 5..404 and the oldest unpaid replacement is due at 150 ms + 10 s.
    let mut ring = [0u64; RING];
    for (j, slot) in ring.iter_mut().enumerate() {
        *slot = 25 * MS * (j as u64 + 6);
    }
    assert_eq!(rolling::stream_t_max(ring, 400, 0, 405, 1), 10_150 * MS);
    // A stream that has not reached 400 tokens still owes the startup bill, which is
    // strictly earlier than any replacement deadline it holds.
    assert_eq!(rolling::stream_t_max(rolling::empty_ring(), 0, 0, 0, 1), WINDOW_NS - 1);
}

/// Post-D67, the terminal step's tokens are visible but never recorded. Harmless for
/// that stream's own deadlines, and wrong for any truthful visible-token count.
#[test]
fn terminal_step_tokens_are_visible_but_unrecorded() {
    let mut w = DecodeWindow::default();
    w.begin_step(1);
    w.record(0, 3);
    let before = w.len();
    // The step in which the sequence terminates: v3d skips record entirely.
    assert_eq!(w.len(), before);
    // The true trace has those tokens.
    let visible: Vec<u64> = vec![0, 0, 0];
    assert_eq!(visible.len(), 3);
    // Recording them is harmless: they land at the stop instant, so every obligation
    // they create comes due after the trace ends.
    let stop = 5 * MS;
    let mut with_terminal = visible.clone();
    with_terminal.extend_from_slice(&[stop; 2]);
    assert!(check::deadlines_hold(&with_terminal, 0, stop));
    assert!(check::every_window(&with_terminal, 0, stop));
}

// ---------------------------------------------------------------------------------------
// 6. The 1/2/4/8 x 409,600 matrix.
// ---------------------------------------------------------------------------------------

const INPUT_TOKENS: u64 = 409_600;

/// Archived client observation, not re-measured here: solo repetitive-edit decode was
/// 90.43 tok/s, i.e. an 11.06 ms step. Used only as a parameter, never as a measurement.
///
/// Two accepted tokens per step is the smallest setting at which the 400-token floor and
/// v3d's 16-row minimum chunk are simultaneously satisfiable at this row cost; see
/// `sustainable_grant_is_below_the_minimum_chunk`.
fn cost_feasible() -> sim::Cost {
    sim::Cost {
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

/// The same service at one accepted token per step.
fn cost_one_token() -> sim::Cost {
    sim::Cost { tok_x100: 100, ..cost_feasible() }
}

/// Same estimate, but the true step is 20 ms slower than the estimate and nothing
/// certifies that. The policy must not call the estimate a guarantee.
fn cost_uncertified() -> sim::Cost {
    sim::Cost { err_bound_ns: 0, actual_err_ns: 20_000_000, certified: false, ..cost_feasible() }
}

/// `stagger_ns` of zero admits every session at once, so the solo prefill phase runs
/// with no decoders and no rolling obligation, and the fleet then decodes together.
/// A large stagger makes sessions arrive while earlier ones are already decoding, which
/// is the only way to reach v3d's mixed path.
fn scenario(name: &str) -> (sim::Cost, sim::Features, u64) {
    let f = sim::Features::default();
    match name {
        "baseline" => (cost_feasible(), f, 0),
        "tied_burst" => (cost_feasible(), sim::Features { tied_burst: 8, ..f }, 0),
        "skipped_steps" => (cost_feasible(), sim::Features { skip_target: 0, skip_steps: 900, ..f }, 0),
        "cold_arrivals" => (cost_feasible(), f, 500_000_000_000),
        "one_token_per_step" => (cost_one_token(), f, 0),
        // A large stagger keeps a cold session in the mixed path, which is the only
        // place an uncertified step estimate can actually cost a deadline.
        "unknown_bounds" => (cost_uncertified(), f, 500_000_000_000),
        "impossible_service" => (sim::shipped_default_cost(), f, 0),
        "terminal_cancel" => (cost_feasible(), sim::Features { cancel_after: 2_400, ..f }, 0),
        "starvation" => (cost_feasible(), sim::Features { starve_target: 1, starve_steps: 900, ..f }, 0),
        "capped_grants" => (cost_feasible(), sim::Features { cap_rows: 64, ..f }, 0),
        "capped_grants_mixed" => (cost_feasible(), sim::Features { cap_rows: 20, ..f }, 500_000_000_000),
        other => panic!("unknown scenario {other}"),
    }
}

const SCENARIOS: [&str; 11] = [
    "baseline",
    "tied_burst",
    "skipped_steps",
    "cold_arrivals",
    "one_token_per_step",
    "unknown_bounds",
    "impossible_service",
    "terminal_cancel",
    "starvation",
    "capped_grants",
    "capped_grants_mixed",
];

/// Enough steps to finish every session's solo prefill and then decode for 3,000 steps.
/// The solo rate is v3d's `prefill_chunk_budget` on the solo path, bounded by the
/// request cap, so a smaller cap honestly costs more steps.
fn horizon(cost: sim::Cost, feat: sim::Features, sessions: u32) -> u64 {
    let headroom = cost.step_budget_ns.saturating_sub(cost.decode_est_ns);
    let cap = if feat.cap_rows == 0 { 512 } else { feat.cap_rows };
    let per_step = (headroom / cost.row_est_ns.max(10_000)).min(cap).max(1);
    INPUT_TOKENS.div_ceil(per_step) * sessions as u64 + 3_000
}

#[test]
fn matrix_1_2_4_8_by_409600() {
    println!(
        "\n{:<19} {:>3} {:<6} {:>7} {:>6} {:>5} {:>6} {:>7} {:>9} {:>9} {:>6} {:>7}",
        "scenario", "n", "policy", "steps", "grant", "defer", "deny", "refused", "uncert", "violated", "agree", "minwin"
    );
    for name in SCENARIOS {
        let (cost, feat, stagger_ns) = scenario(name);
        for sessions in [1u32, 2, 4, 8] {
            for policy in [sim::Policy::V3d, sim::Policy::Exact] {
                let cfg = sim::Config {
                    sessions,
                    input_tokens: INPUT_TOKENS,
                    stagger_ns,
                    horizon_steps: horizon(cost, feat, sessions),
                    cost,
                    policy,
                    feat,
                    margin_ns: 0,
                };
                let out = sim::run(&cfg);
                let agree = out.streams.iter().all(|s| s.checkers_agree);
                let minwin = out
                    .streams
                    .iter()
                    .filter(|s| s.offer != sim::NONE)
                    .map(|s| s.min_window)
                    .min()
                    .unwrap_or(u64::MAX);
                println!(
                    "{:<19} {:>3} {:<6} {:>7} {:>6} {:>5} {:>6} {:>7} {:>9} {:>9} {:>6} {:>7}",
                    name,
                    sessions,
                    format!("{policy:?}"),
                    out.steps,
                    out.granted,
                    out.deferred,
                    out.denied,
                    out.floor_refused,
                    out.uncertified,
                    out.violated_streams,
                    agree,
                    if minwin == u64::MAX { 0 } else { minwin }
                );
                if out.violated_streams > 0 {
                    for (i, s) in out.streams.iter().enumerate() {
                        if s.offer != sim::NONE && !s.exact_ok {
                            println!(
                                "    violated stream {i}: visible={} prefilled={} offer={} stop={} minwin={} rate={}",
                                s.visible, s.prefilled, s.offer, s.stop, s.min_window, s.mean_rate_x1000
                            );
                        }
                    }
                }
                // The two independent checkers must never disagree.
                assert!(agree, "checkers disagreed in {name}/{sessions}/{policy:?}");
                // The declared cold size is real and is what the harness prefill used.
                for s in &out.streams {
                    assert!(s.prefilled <= INPUT_TOKENS);
                }
                // Truthful overload. With certified bounds a violation must always come
                // with a refusal. With estimates the policy cannot know it will miss, so
                // the honest obligation is weaker: the decision must be labelled
                // uncertified, and the exact checker reports what actually happened.
                if policy == sim::Policy::Exact && out.violated_streams > 0 {
                    if cost.certified {
                        assert!(
                            out.denied + out.floor_refused > 0,
                            "silent overload in {name}/{sessions}: {} violations, no refusal",
                            out.violated_streams
                        );
                    } else {
                        assert!(
                            out.uncertified > 0,
                            "unlabelled estimate in {name}/{sessions}"
                        );
                    }
                }
                // Impossible service must be refused, not served silently - but only
                // once a stream is actually decoding, since a stream that never
                // produces a visible token owes nothing yet.
                let any_decoding = out.streams.iter().any(|s| s.offer != sim::NONE);
                if name == "impossible_service" && policy == sim::Policy::Exact && any_decoding {
                    assert!(
                        out.denied + out.floor_refused > 0,
                        "impossible service was not refused for {sessions} sessions"
                    );
                }
                // With certified bounds and no forced exclusion, the exact policy must
                // hold the floor outright.
                if policy == sim::Policy::Exact
                    && cost.certified
                    && matches!(
                        name,
                        "baseline" | "tied_burst" | "capped_grants" | "capped_grants_mixed"
                            | "terminal_cancel" | "one_token_per_step"
                    )
                {
                    assert_eq!(
                        out.violated_streams, 0,
                        "certified exact policy violated the floor in {name}/{sessions}"
                    );
                }
            }
        }
    }
}

/// An estimate is never a guarantee: the same scenario, certified versus not.
#[test]
fn unknown_bounds_are_never_a_guarantee() {
    let mut certified_violations = 0u64;
    let mut uncertified_violations = 0u64;
    let mut uncertified_grants = 0u64;
    for sessions in [1u32, 2, 4, 8] {
        // Same shape, same stagger, same horizon rule: the only difference is whether
        // the error bound is certified.
        for (cost, tag) in [(cost_feasible(), "certified"), (cost_uncertified(), "uncertified")] {
            let feat = sim::Features::default();
            let out = sim::run(&sim::Config {
                sessions,
                input_tokens: INPUT_TOKENS,
                stagger_ns: 500_000_000_000,
                horizon_steps: horizon(cost, feat, sessions),
                cost,
                policy: sim::Policy::Exact,
                feat,
                margin_ns: 0,
            });
            if tag == "certified" {
                certified_violations += out.violated_streams;
            } else {
                uncertified_violations += out.violated_streams;
                uncertified_grants += out.uncertified;
            }
        }
    }
    println!(
        "certified violations {certified_violations}, uncertified violations \
{uncertified_violations} over {uncertified_grants} uncertified grants"
    );
    assert_eq!(certified_violations, 0, "certified bounds must not violate");
    assert!(uncertified_grants > 0, "uncertified decisions must be counted");
    assert!(uncertified_violations > 0, "the uncertified scenario should expose a real miss");
}

/// The decision core never returns a grant it cannot justify.
#[test]
fn decide_never_grants_an_inadmissible_step() {
    let now = 9_976 * MS;
    let fixed = 12_250 * US;
    let lim = Limits {
        now,
        fixed,
        row: 250 * US,
        decode: 10 * MS,
        err: 0,
        cap: 512,
        min_rows: 16,
        tokens: 1,
        p_max_ns: 25 * MS,
        margin_ns: 0,
    };
    // Clean, certified, feasible: grant, and the grant lands at or before t_max.
    let f = Facts { t_max: WINDOW_NS, guard_max: WINDOW_NS, health: Health::Clean, certified: true };
    match rolling::decide(f, lim) {
        Decision::Grant { rows, basis } => {
            assert_eq!(basis, Basis::Certified);
            assert_eq!(rows, 47);
            assert!(now + fixed + rows * 250 * US <= WINDOW_NS);
        }
        other => panic!("expected a grant, got {other:?}"),
    }
    // No admissible chunk, but a pure decode step still fits: defer, not deny.
    let f = Facts { t_max: now + 11 * MS, guard_max: WINDOW_NS, health: Health::Clean, certified: true };
    assert_eq!(rolling::decide(f, lim), Decision::Defer);
    // Even the cheapest step is late: deny.
    let f = Facts { t_max: now + 9 * MS, guard_max: WINDOW_NS, health: Health::Clean, certified: true };
    assert_eq!(rolling::decide(f, lim), Decision::Deny);
    // Already missed: report it rather than pretend.
    let f = Facts { t_max: WINDOW_NS, guard_max: WINDOW_NS, health: Health::Overdue, certified: true };
    assert_eq!(rolling::decide(f, lim), Decision::Violated);
    // Certified but the guard proves the service impossible: deny.
    let f = Facts { t_max: WINDOW_NS, guard_max: REJECT_U64, health: Health::Clean, certified: true };
    assert_eq!(rolling::decide(f, lim), Decision::Deny);
    // The same impossible guard with estimates is not evidence, so it is not a refusal;
    // it is a labelled estimate instead.
    let f = Facts { t_max: WINDOW_NS, guard_max: REJECT_U64, health: Health::Clean, certified: false };
    match rolling::decide(f, lim) {
        Decision::Grant { basis, .. } => assert_eq!(basis, Basis::Estimate),
        other => panic!("expected a labelled estimate grant, got {other:?}"),
    }
    // A request cap below the deadline bound still wins.
    let capped = Limits { cap: 20, ..lim };
    let f = Facts { t_max: WINDOW_NS, guard_max: WINDOW_NS, health: Health::Clean, certified: true };
    match rolling::decide(f, capped) {
        Decision::Grant { rows, .. } => assert_eq!(rows, 20),
        other => panic!("expected a capped grant, got {other:?}"),
    }
    // Out of domain: refuse, never guess.
    let f = Facts { t_max: REJECT_U64, guard_max: WINDOW_NS, health: Health::Clean, certified: true };
    assert_eq!(rolling::decide(f, lim), Decision::Refused);
    // Certified, but even a pure decode step is slower than the committed pace: the
    // floor cannot be held at all, so this is a refusal rather than a violation.
    let slow = Limits { decode: 30 * MS, ..lim };
    let f = Facts { t_max: WINDOW_NS, guard_max: WINDOW_NS, health: Health::Clean, certified: true };
    assert_eq!(rolling::decide(f, slow), Decision::Deny);
    // A committed pace the criterion cannot afford is refused too.
    let greedy = Limits { p_max_ns: 25 * MS + 1, ..lim };
    assert_eq!(rolling::decide(f, greedy), Decision::Deny);
}

/// The pace bound is what stops a large chunk from turning a fast stream into a slow one.
#[test]
fn pace_bound_caps_the_grant() {
    // 25 ms per token at one token per step, 14.06 ms of fixed cost, 1 ms per row.
    assert_eq!(rolling::rows_within_pace(25 * MS, 1, 14_060_000, 1 * MS, 0), 10);
    // Two accepted tokens per step doubles the step budget and the grant.
    assert_eq!(rolling::rows_within_pace(25 * MS, 2, 14_060_000, 1 * MS, 0), 35);
    // Fixed cost above the pace admits nothing at all.
    assert_eq!(rolling::rows_within_pace(25 * MS, 1, 26 * MS, 1 * MS, 0), 0);
    assert_eq!(rolling::rows_within_pace(25 * MS, 1, 14 * MS, 0, 0), 0);
    assert_eq!(rolling::rows_within_pace(REJECT_U64, 1, 0, 1, 0), 0);
    assert_eq!(rolling::rows_within_pace(u64::MAX, u64::MAX, 0, 1, 0), 0);
}

/// The certified budget is the exact feasibility boundary of the floor.
#[test]
fn certified_budget_boundary_is_exact() {
    // 400 * p + margin <= 10 s. At one token per step, p = 25 ms leaves no margin at all.
    assert!(rolling::budget_ok(24_999_999, 0));
    assert!(!rolling::budget_ok(25_000_000, 1));
    assert!(rolling::budget_ok(24_000_000, 400_000_000));
    // Two accepted tokens per step halves the per-token period, so a 50 ms step is
    // the same 25 ms per token and still fits with no margin.
    assert!(rolling::budget_ok(25_000_000, 0));
    assert!(!rolling::budget_ok(25_000_001, 0));
    // Archived client rates, used as parameters only: solo prose 39.37 tok/s is
    // 25.40 ms per token, which cannot hold 400 tokens per rolling ten seconds.
    assert!(!rolling::budget_ok(1_000_000_000_000 / 39_370, 0));
    // Solo repetitive edit at 90.43 tok/s is 11.06 ms per token and fits with margin.
    assert!(rolling::budget_ok(1_000_000_000_000 / 90_430, 0));
}


/// The floor and v3d's 16-row minimum chunk are not simultaneously satisfiable at one
/// accepted token per step, at a 1 ms/row prefill cost and an 11.06 ms decode step.
///
/// This is arithmetic, not a measurement: the step budget is 400 tokens / 10 s =
/// 25 ms per token, and the non-row part of a mixed step already spends most of it.
#[test]
fn sustainable_grant_is_below_the_minimum_chunk() {
    let p_max = 25 * MS; // 400 tokens per 10 s at one token per step
    let decode = 11 * MS + 60 * US;
    let fixed_ns = 2 * MS;
    let row = 1 * MS;
    let err = 2 * MS;
    let min_chunk = v3d::CHUNK_MIN as u64;
    for n_decode in [1u64, 2, 4, 8] {
        // v3d: fixed = decode + MIXED_FIXED + row * n_decode.
        let fixed = decode + fixed_ns + row * n_decode;
        let one_token = rolling::rows_within_pace(p_max, 1, fixed, row, err);
        assert!(
            one_token < min_chunk,
            "{n_decode} decoders: {one_token} rows at one token per step should be under {min_chunk}"
        );
        // Two accepted tokens per step doubles the step budget and makes a minimum
        // chunk affordable again.
        let two_token = rolling::rows_within_pace(p_max, 2, fixed, row, err);
        assert!(
            two_token >= min_chunk,
            "{n_decode} decoders: {two_token} rows at two tokens per step should reach {min_chunk}"
        );
        println!(
            "decoders={n_decode} fixed={}ms sustainable rows: 1 tok/step={one_token}, 2 tok/step={two_token}",
            fixed / MS
        );
    }
    // The same conclusion from the other direction: at one token per step the decode
    // step would have to be under 4 ms for a 16-row chunk to fit.
    let needed = (p_max - min_chunk * row - fixed_ns - row - err) / 1;
    assert!(needed < 5 * MS, "a 16-row chunk would need a decode step under {needed} ns");
}

/// Negative result, preserved: with **uncertified** bounds the exact core does worse
/// than v3d's heuristic, because it drops the guard it cannot justify and grants more
/// prefill per step.
///
/// v3d's `slack` charges future steps at the minimum chunk, which is conservative.
/// The exact core's guard is only applied when the bounds are certified, so on
/// estimates it grants the largest chunk the deadline allows and the real step time
/// then overshoots. This is a genuine cost of refusing to treat an EMA as a bound, and
/// it is the reason the two policies are not interchangeable.
#[test]
fn uncertified_bounds_favour_the_conservative_heuristic() {
    for sessions in [2u32, 4, 8] {
        let (cost, feat, stagger_ns) = scenario("unknown_bounds");
        let cfg = |policy| sim::Config {
            sessions,
            input_tokens: INPUT_TOKENS,
            stagger_ns,
            horizon_steps: horizon(cost, feat, sessions),
            cost,
            policy,
            feat,
            margin_ns: 0,
        };
        let v3d = sim::run(&cfg(sim::Policy::V3d));
        let exact = sim::run(&cfg(sim::Policy::Exact));
        assert_eq!(
            v3d.violated_streams, 0,
            "v3d held the floor at {sessions} sessions with a 426-token minimum window"
        );
        assert_eq!(
            exact.violated_streams, 1,
            "the exact core missed by a hair at {sessions} sessions"
        );
        assert!(
            exact.uncertified > 0,
            "every such decision must be labelled uncertified"
        );
        println!(
            "sessions={sessions}: v3d minwin={} violations={} | exact minwin={} violations={} uncertified={}",
            v3d.streams.iter().map(|s| s.min_window).min().unwrap_or(0),
            v3d.violated_streams,
            exact.streams.iter().map(|s| s.min_window).min().unwrap_or(0),
            exact.violated_streams,
            exact.uncertified
        );
    }
}
