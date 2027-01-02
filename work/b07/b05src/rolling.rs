//! Exact rolling-ten-second replacement deadlines, as a pure decision core.
//!
//! Criterion and vocabulary come from `cycle/a67/Rolling.lean`: `exact_criterion`
//! (`EveryWindow <=> Deadlines`), `initial`, `recovery`, `advance`, `certified`,
//! `all_steps`, `error_guard`.
//!
//! Shape, chosen so the module lifts into `control-plane/core` unchanged: pointer-free
//! scalar Rust. No `unsafe`, no references or slices in any signature, no heap, no
//! floats, no `std`, no panics. Every sum is checked and every failure is a typed
//! refusal, so a malformed or out-of-domain input can never be mistaken for an
//! admissible one.
//!
//! Time unit: integer nanoseconds. Arrays are passed by value to stay in MIR Profile v1
//! (the cargo-anneal skill lists references, raw pointers and slices as Profile v2
//! triggers). `cargo anneal verify` was not run here - see REPORT.md.

/// Ring length as an array bound (array lengths must be `usize`).
pub const RING: usize = 400;
/// Tokens required in every rolling ten-second window.
pub const FLOOR: u64 = RING as u64;
/// Window width in nanoseconds.
pub const WINDOW_NS: u64 = 10_000_000_000;
/// Sentinel for "no admissible value" and for every domain failure.
pub const REJECT_U64: u64 = u64::MAX;
/// Largest accepted timestamp or count. 2^62 keeps every checked sum in this module
/// below `u64::MAX`.
pub const DOMAIN_NS: u64 = 1u64 << 62;

/// Replacement deadline of a token committed at `at`: the token `FLOOR` ranks later
/// must land at or before `at + WINDOW_NS` (inclusive). `REJECT_U64` out of domain.
#[inline]
pub fn add_window(at: u64) -> u64 {
    if at > DOMAIN_NS {
        return REJECT_U64;
    }
    at + WINDOW_NS
}

/// Total element read that cannot panic and cannot silently wrap.
#[inline]
fn ring_at(ring: [u64; RING], i: u64) -> u64 {
    if i < RING as u64 { ring[i as usize] } else { REJECT_U64 }
}

/// Whether `len` is the only length consistent with `count` visible tokens.
#[inline]
fn len_ok(len: u64, count: u64) -> bool {
    len <= FLOOR && len == if count < FLOOR { count } else { FLOOR }
}

/// A zero-length ring with a zero count, for callers that need a placeholder.
pub fn empty_ring() -> [u64; RING] {
    [0; RING]
}

/// Health of a stream's unpaid bills at decision time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Health {
    /// Every unpaid bill can still be met.
    Clean,
    /// Some deadline has already passed without its replacement.
    Overdue,
    /// Inputs are malformed or outside the verified domain.
    Refused,
}

/// Health of the `count` visible tokens whose last `len` commit times are
/// `ring[0..len]` (oldest first, non-decreasing, all at or after `offer`).
pub fn stream_health(
    ring: [u64; RING],
    len: u64,
    offer: u64,
    count: u64,
    now: u64,
) -> Health {
    if count > DOMAIN_NS || offer > DOMAIN_NS || now > DOMAIN_NS || !len_ok(len, count) {
        return Health::Refused;
    }
    // Startup bill: rank 399 must land strictly before offer + WINDOW_NS.
    if count < FLOOR && offer + WINDOW_NS <= now {
        return Health::Overdue;
    }
    let mut j: u64 = 0;
    while j < len {
        let t = ring_at(ring, j);
        if t > DOMAIN_NS || t < offer {
            return Health::Refused;
        }
        if t + WINDOW_NS <= now {
            return Health::Overdue;
        }
        j += 1;
    }
    Health::Clean
}

/// Latest admissible landing instant for a step that delivers `b` tokens to a stream
/// with `count` visible tokens.
///
/// This is the exact past obligation, necessary and sufficient for this step:
/// a bill the step discharges needs `at <= due`; a bill it leaves open needs the
/// deadline to still be in the future, `at < due`. The oldest `b` bills are the ones
/// discharged, so with a tie at `ring[0]` an open bill shares the oldest due time and
/// the bound becomes strict. The startup bill is strict in both cases.
///
/// `REJECT_U64` on any domain or ordering failure.
pub fn stream_t_max(
    ring: [u64; RING],
    len: u64,
    offer: u64,
    count: u64,
    b: u64,
) -> u64 {
    if count > DOMAIN_NS || b > DOMAIN_NS || offer > DOMAIN_NS || !len_ok(len, count) {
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
        let due = t + WINDOW_NS;
        let rank = count - len + j + FLOOR;
        let bound = if rank < newest { due } else { due - 1 };
        if bound < best {
            best = bound;
        }
        j += 1;
    }
    if count < FLOOR {
        let due = offer + WINDOW_NS;
        if due - 1 < best {
            best = due - 1;
        }
    }
    best
}

/// A67 `Guard` solved for the largest admissible next finish `upper`.
///
/// `p` is a **certified** upper bound on the time per later token and `margin` is the
/// startup margin A67 subtracts from the startup bill only. Sufficient, not necessary.
/// `REJECT_U64` when no finish can keep the ledger.
pub fn stream_guard_max(
    ring: [u64; RING],
    len: u64,
    offer: u64,
    count: u64,
    b: u64,
    p: u64,
    margin: u64,
) -> u64 {
    if count > DOMAIN_NS
        || b > DOMAIN_NS
        || offer > DOMAIN_NS
        || p > DOMAIN_NS
        || margin > WINDOW_NS
        || !len_ok(len, count)
    {
        return REJECT_U64;
    }
    let newest = count + b;
    let mut best = REJECT_U64;
    let mut j: u64 = 0;
    while j < len {
        let t = ring_at(ring, j);
        if t > DOMAIN_NS {
            return REJECT_U64;
        }
        // A67 `Bill`: token at rank i owes rank k = i + 401 by time i + 10.
        let k = count - len + j + FLOOR + 1;
        let owed = if k > newest { k - newest } else { 0 };
        let charge = (owed as u128) * (p as u128);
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
        let owed = if FLOOR > newest { FLOOR - newest } else { 0 };
        let charge = (owed as u128) * (p as u128);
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

/// A67 `initial` / `Run` budget: a certified per-token period plus a startup margin
/// must fit the window. False means the service model cannot hold the floor at all.
pub fn budget_ok(p: u64, margin: u64) -> bool {
    (p as u128) * (FLOOR as u128) + (margin as u128) <= WINDOW_NS as u128
}

/// Largest row count whose upper-bound finish lands at or before `t_max`.
///
/// Fails closed to `0` on any overflow, on a zero row cost, or when the fixed part
/// already exceeds the deadline. `err` is a certified bound on this step's estimate
/// error; passing an EMA point estimate here is a lie the caller must not tell.
pub fn rows_before(t_max: u64, now: u64, fixed: u64, row: u64, err: u64) -> u64 {
    if row == 0 || t_max == REJECT_U64 {
        return 0;
    }
    let start = match now.checked_add(fixed).and_then(|v| v.checked_add(err)) {
        Some(v) => v,
        None => return 0,
    };
    if start >= t_max {
        return 0;
    }
    (t_max - start) / row
}

/// Largest row count whose step still runs at or below the committed per-token
/// period `p_max` while delivering `b` tokens.
///
/// A67's `Run` assumes one certified `p` that upper-bounds every step. A grant that
/// makes this step slower than `p_max` breaks that assumption for every later step,
/// which is exactly how a large chunk turns a 42 tok/s stream into a 2 tok/s one.
pub fn rows_within_pace(p_max: u64, b: u64, fixed: u64, row: u64, err: u64) -> u64 {
    if row == 0 || p_max == REJECT_U64 {
        return 0;
    }
    let budget = match p_max.checked_mul(b.max(1)) {
        Some(v) => v,
        None => return 0,
    };
    let start = match fixed.checked_add(err) {
        Some(v) => v,
        None => return 0,
    };
    if start >= budget {
        return 0;
    }
    (budget - start) / row
}

/// What a decision is allowed to claim.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Basis {
    /// Every cost input is a certified upper bound.
    Certified,
    /// At least one cost input is an estimate. No guarantee of any kind.
    Estimate,
}

/// Outcome of one scheduling decision.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    /// Prefill `rows` rows in this step.
    Grant { rows: u64, basis: Basis },
    /// No admissible prefill chunk; serve the cheapest step that still delivers tokens.
    Defer,
    /// No admissible service exists. Refuse or renegotiate; never serve silently.
    Deny,
    /// A deadline has already passed. Report it.
    Violated,
    /// Inputs are malformed or outside the verified domain.
    Refused,
}

/// Precomputed per-step facts about every decode stream in the step.
#[derive(Clone, Copy, Debug)]
pub struct Facts {
    /// Minimum over streams of `stream_t_max`.
    pub t_max: u64,
    /// Minimum over streams of `stream_guard_max`, or `REJECT_U64` when unknown.
    pub guard_max: u64,
    /// Worst health over streams.
    pub health: Health,
    /// Are `t_max`/`guard_max` built from certified upper bounds?
    pub certified: bool,
}

/// Per-step cost and policy limits. `decode`/`fixed`/`row`/`err` must be upper
/// bounds when `Facts::certified` is set.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub now: u64,
    /// Upper bound on the non-row part of a mixed step.
    pub fixed: u64,
    /// Upper bound per prefill row.
    pub row: u64,
    /// Upper bound on a pure decode step.
    pub decode: u64,
    /// Certified bound on this step's estimate error.
    pub err: u64,
    /// Policy cap on rows (request chunk, ring room, chunk max).
    pub cap: u64,
    /// Smallest acceptable chunk. v3d uses `cap.min(HM_MIXED_PREFILL_CHUNK_MIN)`, so a
    /// tail shorter than the minimum chunk stays grantable.
    pub min_rows: u64,
    /// Tokens this step delivers to each decode slot.
    pub tokens: u64,
    /// Committed per-token period: no step may be slower than this.
    pub p_max_ns: u64,
    /// Startup margin used by the guard.
    pub margin_ns: u64,
}

/// Decide the prefill grant for one step.
///
/// The deadline bound is exact. The guard bound is sufficient only, and is applied
/// only when the bounds are certified: with estimates the guard is not evidence, so it
/// is dropped and the decision is labelled `Basis::Estimate` instead of being denied.
pub fn decide(f: Facts, l: Limits) -> Decision {
    if f.health == Health::Refused || f.t_max == REJECT_U64 {
        return Decision::Refused;
    }
    if f.health == Health::Overdue {
        return Decision::Violated;
    }
    if !budget_ok(l.p_max_ns, l.margin_ns) {
        return Decision::Deny;
    }
    if f.certified {
        if f.guard_max == REJECT_U64 {
            return Decision::Deny;
        }
        // The cheapest service available must itself fit the committed pace, or no
        // sequence of steps can hold the floor. With estimates this is not evidence,
        // so it is not a refusal.
        let min_pace = match l.decode.checked_add(l.err) {
            Some(v) => v.div_ceil(l.tokens.max(1)),
            None => return Decision::Refused,
        };
        if min_pace > l.p_max_ns {
            return Decision::Deny;
        }
    }
    let basis = if f.certified { Basis::Certified } else { Basis::Estimate };
    let deadline = rows_before(f.t_max, l.now, l.fixed, l.row, l.err);
    let guard = if f.certified {
        rows_before(f.guard_max, l.now, l.fixed, l.row, l.err)
    } else {
        deadline
    };
    let pace = rows_within_pace(l.p_max_ns, l.tokens, l.fixed, l.row, l.err);
    let rows = deadline.min(guard).min(pace).min(l.cap);
    if rows >= l.min_rows.max(1) {
        return Decision::Grant { rows, basis };
    }
    match l.now.checked_add(l.decode).and_then(|v| v.checked_add(l.err)) {
        Some(t) if t <= f.t_max => Decision::Defer,
        Some(_) => Decision::Deny,
        None => Decision::Refused,
    }
}
