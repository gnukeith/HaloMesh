//! B07 - a realized-earliness debt policy for indivisible minimum cold chunks.
//!
//! B05's exact core refuses a chunk whenever `rows_within_pace` falls below
//! `min_rows`, which at one accepted token per step is *always*: the sustainable
//! grant is 8 rows at one decoder and 1 row at eight, against `CHUNK_MIN = 16`.
//! The result is a cold session that never finishes prefill.
//!
//! The floor is a rolling 400-token / 10-second ledger, not a per-step rate. This
//! module keeps B05's exact past obligation and replaces the per-step pace bound
//! with a bank of **realized** earliness inside each stream's own 400-token window,
//! spent on indivisible minimum chunks.
//!
//! Shape matches `rolling.rs`: pointer-free scalar Rust, no `unsafe`, no floats, no
//! heap, no panics. Every sum is checked and every failure is a typed refusal.

use crate::rolling::{self, Basis, Decision, Health, Limits, DOMAIN_NS, FLOOR, REJECT_U64, RING, WINDOW_NS};

/// `scheduler.rs:655` `MIXED_GAP`. The longest mixed step the engine admits.
pub const MIXED_GAP_NS: u64 = 250_000_000;

/// Steps needed to deliver `owed` tokens at a realized rate of `num` tokens per
/// `den` steps. `REJECT_U64` when the rate is zero or unknown, so a stream that
/// realized nothing can never be planned for.
///
/// A per-step minimum clamped to one would be a lie here: a stream that delivers one
/// token every third step has realized a rate of 1/3, and planning its catch-up at one
/// token per step spends credit it cannot repay.
#[inline]
pub fn steps_for_rate(owed: u64, num: u64, den: u64) -> u64 {
    if num == 0 || den == 0 {
        return REJECT_U64;
    }
    let need = (owed as u128) * (den as u128);
    let steps = need.div_ceil(num as u128);
    if steps > u64::MAX as u128 {
        return REJECT_U64;
    }
    steps as u64
}

/// Steps needed to deliver `owed` tokens at `b` tokens per step.
#[inline]
pub fn steps_for(owed: u64, b: u64) -> u64 {
    steps_for_rate(owed, b, 1)
}

/// Same admission test as `rolling.rs`, re-declared because the original is private.
#[inline]
fn len_ok(len: u64, count: u64) -> bool {
    len <= FLOOR && len == if count < FLOOR { count } else { FLOOR }
}

/// Total element read that cannot panic and cannot silently wrap.
#[inline]
fn ring_at(ring: [u64; RING], i: u64) -> u64 {
    if i < RING as u64 { ring[i as usize] } else { REJECT_U64 }
}

/// Can a stream hold the floor at all, if every step is the cheapest certified step
/// delivering `b` tokens? This is the honest feasibility test: it uses the cheap step
/// and the realized rate, not the committed pace constant.
pub fn floor_feasible(c_cheap: u64, num: u64, den: u64, margin: u64) -> bool {
    if c_cheap > DOMAIN_NS || margin > WINDOW_NS {
        return false;
    }
    let steps = steps_for_rate(FLOOR, num, den);
    if steps == REJECT_U64 {
        return false;
    }
    (steps as u128) * (c_cheap as u128) + (margin as u128) <= WINDOW_NS as u128
}

/// Latest admissible landing instant for this step, if **every later step is the
/// cheapest certified step** `c_cheap` delivering `b` tokens.
///
/// Sufficient, not necessary. The charge is step-quantized,
/// `ceil(owed * den / num) * c_cheap`, which is exact for the step model and never
/// smaller than the per-token form `owed * (c_cheap / b)` that A67's `Guard` uses.
/// `REJECT_U64` when no plan of cheap steps can keep the ledger.
///
/// The bound reads only `ring[0..len]`, the stream's own last <= 400 commits, so
/// credit older than the window is structurally unspendable.
pub fn stream_debt_max(
    ring: [u64; RING],
    len: u64,
    offer: u64,
    count: u64,
    b: u64,
    rate_num: u64,
    rate_den: u64,
    c_cheap: u64,
    margin: u64,
) -> u64 {
    if count > DOMAIN_NS
        || b == 0
        || b > DOMAIN_NS
        || offer > DOMAIN_NS
        || c_cheap > DOMAIN_NS
        || margin > WINDOW_NS
        || !len_ok(len, count)
    {
        return REJECT_U64;
    }
    let newest = count + b;
    let mut best = REJECT_U64;
    let mut prev = offer;
    let mut j: u64 = 0;
    while j < len {
        let t = ring_at(ring, j);
        if t > DOMAIN_NS || t < prev {
            return REJECT_U64;
        }
        prev = t;
        // A67 `Bill`: the token at rank `count - len + j` owes rank `k` by `t + W`.
        let k = count - len + j + FLOOR + 1;
        let owed = if k > newest { k - newest } else { 0 };
        let steps = steps_for_rate(owed, rate_num, rate_den);
        if steps == REJECT_U64 {
            return REJECT_U64;
        }
        let charge = (steps as u128) * (c_cheap as u128);
        let due = (t as u128) + (WINDOW_NS as u128);
        if charge > due {
            return REJECT_U64;
        }
        let bound = (due - charge) as u64;
        if bound < best {
            best = bound;
        }
        j += 1;
    }
    if count < FLOOR {
        // The startup bill: rank 399 must land strictly before `offer + W - margin`.
        let owed = if FLOOR > newest { FLOOR - newest } else { 0 };
        let steps = steps_for_rate(owed, rate_num, rate_den);
        if steps == REJECT_U64 {
            return REJECT_U64;
        }
        let charge = (steps as u128) * (c_cheap as u128);
        let due = (offer as u128) + (WINDOW_NS as u128) - (margin as u128);
        if charge > due {
            return REJECT_U64;
        }
        let bound = (due - charge) as u64;
        if bound < best {
            best = bound;
        }
    }
    best
}

/// Realized earliness a stream may spend on a slow step, in nanoseconds, measured
/// against the committed pace line `now + p_max * b`.
///
/// Negative means the stream is behind the pace line and owes time rather than
/// owning it. Zero when no plan of cheap steps exists, because nothing is spendable.
/// Signed on purpose: the bank must be auditable, not merely "enough".
pub fn stream_bank(
    ring: [u64; RING],
    len: u64,
    offer: u64,
    count: u64,
    b: u64,
    rate_num: u64,
    rate_den: u64,
    c_cheap: u64,
    margin: u64,
    now: u64,
    p_max: u64,
) -> i128 {
    let g = stream_debt_max(ring, len, offer, count, b, rate_num, rate_den, c_cheap, margin);
    if g == REJECT_U64 {
        return 0;
    }
    let pace_land = (now as i128) + (p_max as i128) * (b as i128);
    (g as i128) - pace_land
}

/// How much of an admissible grant to spend.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Spend {
    /// Grant exactly the indivisible minimum chunk and keep the bank for later.
    Thrifty,
    /// Grant the largest admissible chunk.
    Greedy,
}

/// Precomputed per-step facts for the debt policy.
#[derive(Clone, Copy, Debug)]
pub struct DebtFacts {
    /// Minimum over streams of B05's exact `stream_t_max`.
    pub t_max: u64,
    /// Minimum over streams of `stream_debt_max`, or `REJECT_U64`.
    pub debt_max: u64,
    /// Worst health over streams.
    pub health: Health,
    /// Are the cost inputs certified upper bounds?
    pub certified: bool,
    /// Has every stream in the step realized at least one decode step, so its
    /// planning rate is observed rather than assumed?
    pub rate_realized: bool,
}

/// Per-step limits: B05's, plus the two v3d gates B05's `Limits` does not carry.
#[derive(Clone, Copy, Debug)]
pub struct DebtLimits {
    pub base: Limits,
    /// `LatencyBudget::step_budget_us` as nanoseconds.
    pub step_budget_ns: u64,
    /// `MIXED_GAP`: the longest mixed step the engine admits.
    pub gap_ns: u64,
}

/// Decide the prefill grant for one step under the debt policy.
///
/// The past bound is B05's and stays exact. The future bound is sufficient only and
/// is applied only when the bounds are certified: with estimates it is not evidence,
/// so it is dropped and the decision is labelled `Basis::Estimate` instead of being
/// denied - the same discipline B05 uses for its own guard.
pub fn decide_debt(
    f: DebtFacts,
    l: DebtLimits,
    c_cheap: u64,
    rate_num: u64,
    rate_den: u64,
    spend: Spend,
) -> Decision {
    let b = l.base;
    if f.health == Health::Refused || f.t_max == REJECT_U64 {
        return Decision::Refused;
    }
    if f.health == Health::Overdue {
        return Decision::Violated;
    }
    if f.certified {
        // Impossible service is refused, never served silently. With estimates this
        // is not evidence, so it is not a refusal.
        if !floor_feasible(c_cheap, rate_num, rate_den, b.margin_ns) {
            return Decision::Deny;
        }
        if f.debt_max == REJECT_U64 {
            return Decision::Deny;
        }
    }
    let basis = if f.certified && f.rate_realized { Basis::Certified } else { Basis::Estimate };
    let deadline = rolling::rows_before(f.t_max, b.now, b.fixed, b.row, b.err);
    let debt = if f.certified && f.debt_max != REJECT_U64 {
        rolling::rows_before(f.debt_max, b.now, b.fixed, b.row, b.err)
    } else {
        deadline
    };
    // v3d's own gates, preserved: a mixed step never exceeds MIXED_GAP or the step
    // budget, so a banked chunk cannot buy a silence the engine would not admit.
    let gap = rolling::rows_before(b.now.saturating_add(l.gap_ns), b.now, b.fixed, b.row, b.err);
    let budget = rolling::rows_before(
        b.now.saturating_add(l.step_budget_ns),
        b.now,
        b.fixed,
        b.row,
        b.err,
    );
    let rows = deadline.min(debt).min(gap).min(budget).min(b.cap);
    let min_rows = b.min_rows.max(1);
    if rows >= min_rows {
        let granted = match spend {
            Spend::Thrifty => min_rows,
            Spend::Greedy => rows,
        };
        return Decision::Grant { rows: granted, basis };
    }
    match b.now.checked_add(b.decode).and_then(|v| v.checked_add(b.err)) {
        Some(t) if t <= f.t_max => Decision::Defer,
        Some(_) => Decision::Deny,
        None => Decision::Refused,
    }
}
