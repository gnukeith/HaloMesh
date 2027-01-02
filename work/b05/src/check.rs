//! Ground truth for the rolling criterion. Two independent checkers plus a naive
//! reference. Deliberately **not** Anneal-scoped: these take slices.

use crate::rolling::{FLOOR, WINDOW_NS};

/// A67 `Deadlines` for a general floor `k` and window `width`, offer-relative.
///
/// `(offer + width <= stop -> k-1 < size && time (k-1) < offer + width)` and
/// `(forall i, time i + width < stop -> i + k < size && time (i+k) <= time i + width)`.
pub fn deadlines_hold_k(times: &[u64], offer: u64, stop: u64, k: u64, width: u64) -> bool {
    if offer + width <= stop {
        match times.get((k - 1) as usize) {
            Some(&t) if t < offer + width => {}
            _ => return false,
        }
    }
    for (i, &t) in times.iter().enumerate() {
        if t + width >= stop {
            continue; // the trace ends before this obligation comes due
        }
        match times.get(i + k as usize) {
            Some(&later) if later <= t + width => {}
            _ => return false,
        }
    }
    true
}

/// A67 `Deadlines` at the shipped floor (400 tokens, 10 s).
pub fn deadlines_hold(times: &[u64], offer: u64, stop: u64) -> bool {
    deadlines_hold_k(times, offer, stop, FLOOR, WINDOW_NS)
}

/// Candidate window starts that can minimise the count: `offer`, and the instant
/// just after every token. The count only changes at those points.
fn candidates(times: &[u64], offer: u64, stop: u64, width: u64) -> Vec<u64> {
    let mut out = Vec::new();
    if offer + width > stop {
        return out;
    }
    out.push(offer);
    for &t in times {
        let s = t.saturating_add(1);
        if s >= offer && s + width <= stop {
            out.push(s);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Naive `O(n * candidates)` minimum window count. Obviously correct, and the
/// reference the sweep is checked against. `u64::MAX` when no window applies.
pub fn min_window_naive_k(times: &[u64], offer: u64, stop: u64, width: u64) -> u64 {
    let mut best = u64::MAX;
    for &s in &candidates(times, offer, stop, width) {
        let c = times
            .iter()
            .filter(|&&t| t >= s && t < s + width)
            .count() as u64;
        best = best.min(c);
    }
    best
}

/// `O(n)` two-pointer sweep over the same candidates.
pub fn min_window_k(times: &[u64], offer: u64, stop: u64, width: u64) -> u64 {
    let cand = candidates(times, offer, stop, width);
    let mut best = u64::MAX;
    let mut lo = 0usize;
    let mut hi = 0usize;
    for &s in &cand {
        let end = s + width;
        while lo < times.len() && times[lo] < s {
            lo += 1;
        }
        if hi < lo {
            hi = lo;
        }
        while hi < times.len() && times[hi] < end {
            hi += 1;
        }
        best = best.min((hi - lo) as u64);
    }
    best
}

pub fn min_window(times: &[u64], offer: u64, stop: u64) -> u64 {
    min_window_k(times, offer, stop, WINDOW_NS)
}

/// `EveryWindow`: at least `FLOOR` tokens in every window that fits inside
/// `[offer, stop]`. Vacuously true when no window fits.
pub fn every_window(times: &[u64], offer: u64, stop: u64) -> bool {
    min_window(times, offer, stop) >= FLOOR
}

/// Mean rate in tokens per second x1000 over `[offer, stop]`. EveryWindow implies at
/// least 40 tok/s; the converse is false. Reported so an aggregate rate is never
/// mistaken for the criterion.
pub fn mean_rate_x1000(times: &[u64], offer: u64, stop: u64) -> u64 {
    let span = stop.saturating_sub(offer);
    if span == 0 {
        return 0;
    }
    (times.len() as u128 * 1_000_000_000_000 / span as u128) as u64
}
