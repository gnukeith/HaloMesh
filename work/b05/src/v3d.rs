//! Faithful port of the real v3d mixed-step scheduling interfaces **after D67**.
//!
//! Source of truth: `../reference-wave8/control-plane/src/scheduler.rs`
//! (`DecodeWindow`, `MixedBudget`) and `src/ffi.rs` (`run_decode_batch`,
//! `run_mixed_batch`), with `cycle/d67/d67_decode_window.patch` applied. That patch
//! applies cleanly to that tree (`patch -p1 --dry-run` exit 0).
//!
//! The only translation is `std::time::{Duration, Instant}` -> a saturating `u128`
//! nanosecond type, so the port can reproduce v3d's own committed unit vectors exactly.
//! Two documented deviations, neither reachable in the committed tests:
//!   * `Duration` saturates at `Duration::MAX`; this port saturates at the same value
//!     expressed in nanoseconds (`DUR_MAX`), which is exact.
//!   * v3d's `record` calls `Instant::duration_since`, which panics if the clock went
//!     backwards; this port saturates at zero instead of panicking.

use std::collections::VecDeque;

/// Nanosecond duration saturating exactly like `std::time::Duration`.
pub type Dur = u128;

/// `Duration::MAX` expressed in nanoseconds.
pub const DUR_MAX: Dur = (u64::MAX as Dur) * 1_000_000_000 + 999_999_999;

#[inline]
pub fn sat_add(a: Dur, b: Dur) -> Dur {
    a.saturating_add(b).min(DUR_MAX)
}
#[inline]
pub fn sat_sub(a: Dur, b: Dur) -> Dur {
    a.saturating_sub(b)
}
#[inline]
pub fn sat_mul(a: Dur, k: u32) -> Dur {
    a.saturating_mul(k as Dur).min(DUR_MAX)
}
/// `Duration::from_micros`
#[inline]
pub fn from_micros(us: u64) -> Dur {
    (us as Dur).saturating_mul(1_000).min(DUR_MAX)
}
/// `Duration::from_nanos`
#[inline]
pub fn from_nanos(ns: u64) -> Dur {
    ns as Dur
}
/// `Duration::from_millis`
#[inline]
pub fn from_millis(ms: u64) -> Dur {
    (ms as Dur).saturating_mul(1_000_000).min(DUR_MAX)
}

/// `scheduler.rs` `MIXED_FIXED_US`
pub const MIXED_FIXED_US: u64 = 2_000;
/// `scheduler.rs` `FLOOR`
pub const FLOOR: usize = 400;
/// `scheduler.rs` `WINDOW`
pub const WINDOW: Dur = 10_000_000_000;
/// `scheduler.rs` `MIXED_GAP`
pub const MIXED_GAP: Dur = 250_000_000;
/// `ffi.rs` `HM_MIXED_PREFILL_CHUNK_MIN`
pub const CHUNK_MIN: usize = 16;
/// `ffi.rs` `HM_MIXED_PREFILL_CHUNK_MAX`
pub const CHUNK_MAX: usize = 512;
/// `ffi.rs` `HM_STEP_PREFILL_RING_TOKENS`
pub const RING_TOKENS: usize = 8_192;
/// `ffi.rs` `ADAPTIVE_STARVATION_GAP`
pub const STARVATION_GAP: Dur = 10_000_000_000;

/// `scheduler.rs` `DecodeWindow`, with D67's `begin_step`.
#[derive(Default)]
pub struct DecodeWindow {
    step: u64,
    times: VecDeque<u64>,
}

impl DecodeWindow {
    /// D67: a mixed step can pre-begin a step and then yield to pure decode, so the
    /// same step id may arrive twice. Only a real gap clears the history.
    pub fn begin_step(&mut self, step: u64) {
        if self.step != step && self.step.checked_add(1) != Some(step) {
            self.times.clear();
        }
        if self.times.capacity() == 0 {
            self.times.reserve_exact(FLOOR);
        }
        self.step = step;
    }

    pub fn record(&mut self, at: u64, count: u64) -> bool {
        let on_time = (self.times.len() < FLOOR || at.saturating_sub(self.times[0]) <= WINDOW as u64)
            && self
                .times
                .back()
                .is_none_or(|&last| at.saturating_sub(last) <= MIXED_GAP as u64);
        let count = count.min(FLOOR as u64) as usize;
        let expired = (self.times.len() + count).saturating_sub(FLOOR);
        self.times.drain(..expired);
        self.times.extend(std::iter::repeat_n(at, count));
        on_time
    }

    pub fn record_if_active(&mut self, step: u64, at: u64, count: u64) {
        if self.step == step {
            self.record(at, count);
        }
    }

    pub fn len(&self) -> usize {
        self.times.len()
    }
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.times.capacity()
    }
    pub fn step(&self) -> u64 {
        self.step
    }
    /// Committed instants, oldest first. Test/diagnostic only.
    pub fn times(&self) -> Vec<u64> {
        self.times.iter().copied().collect()
    }

    pub fn slack(
        &self,
        now: u64,
        minimum: Dur,
        reserve: Dur,
        interrupt: bool,
        tok_per_step_x100: u64,
    ) -> Dur {
        let tok_x100 = tok_per_step_x100.clamp(100, (FLOOR as u64) * 100);
        let steps_for = |tokens: usize| -> u32 {
            (tokens as u64)
                .saturating_mul(100)
                .div_ceil(tok_x100)
                .min(u64::from(u32::MAX)) as u32
        };
        let pace = from_nanos((WINDOW * tok_x100 as Dur / (FLOOR as Dur * 100)) as u64).min(MIXED_GAP);
        let missing = FLOOR - self.times.len();
        let mut limit = if missing == 0 || (interrupt && !self.times.is_empty()) {
            MIXED_GAP
        } else {
            pace
        };
        if let Some(&last) = self.times.back() {
            limit = sat_sub(limit, now.saturating_sub(last) as Dur);
        }
        let deadline = |elapsed: Dur, j: u32| {
            sat_sub(
                sat_sub(sat_sub(WINDOW, elapsed), sat_mul(minimum, j)),
                sat_mul(reserve, j.min(2)),
            )
        };
        if missing > 0 && let Some(&first) = self.times.front() {
            let elapsed = sat_add(now.saturating_sub(first) as Dur, pace);
            limit = limit.min(deadline(elapsed, steps_for(missing - 1)));
        }
        for (i, &at) in self.times.iter().enumerate() {
            limit = limit.min(deadline(now.saturating_sub(at) as Dur, steps_for(missing + i)));
        }
        limit
    }
}

/// `scheduler.rs` `MixedBudget`.
#[derive(Clone, Copy, Debug)]
pub struct MixedBudget {
    pub decode: Dur,
    pub row: Dur,
    pub step: Dur,
    pub cap: usize,
    pub decode_tok_per_step_x100: u64,
}

impl MixedBudget {
    pub fn fixed_and_min(&self, n: usize) -> Option<(usize, Dur, Dur, u64)> {
        let cap = self
            .cap
            .min(CHUNK_MAX)
            .min(RING_TOKENS.saturating_sub(n));
        if n == 0 || cap == 0 || self.row == 0 {
            return None;
        }
        // v3d casts `n as u32`; kept verbatim.
        let fixed = sat_add(
            sat_add(self.decode, from_micros(MIXED_FIXED_US)),
            sat_mul(self.row, n as u32),
        );
        let minimum = sat_add(fixed, sat_mul(self.row, CHUNK_MIN as u32));
        let tok_x100 = self.decode_tok_per_step_x100.clamp(100, (FLOOR as u64) * 100);
        Some((cap, fixed, minimum, tok_x100))
    }

    pub fn can_fit_minimum(&self, n: usize) -> bool {
        let Some((cap, _, minimum, tok_x100)) = self.fixed_and_min(n) else {
            return false;
        };
        let min_steps = (FLOOR as u64).saturating_mul(100).div_ceil(tok_x100) as u32;
        cap >= CHUNK_MIN
            && minimum <= self.step
            && sat_mul(minimum, min_steps) <= WINDOW
            && sat_mul(minimum, 2) <= MIXED_GAP
    }

    pub fn grant(
        &self,
        histories: &[&DecodeWindow],
        now: u64,
        age: Dur,
        reserve: bool,
        other: bool,
    ) -> Option<usize> {
        let (cap, fixed, minimum, tok_x100) = self.fixed_and_min(histories.len())?;
        let cost = |rows: usize| sat_add(fixed, sat_mul(self.row, rows as u32));
        let min_steps = (FLOOR as u64).saturating_mul(100).div_ceil(tok_x100) as u32;
        let window_tool_cap = sat_add(minimum, sat_sub(WINDOW, sat_mul(minimum, min_steps)) / 2);
        let tool = if reserve {
            cost(CHUNK_MAX)
                .min(self.step)
                .min(sat_sub(MIXED_GAP, minimum))
                .min(window_tool_cap)
                .max(minimum)
        } else {
            minimum
        };
        let extra = sat_sub(tool, minimum);
        if sat_add(sat_mul(minimum, min_steps), sat_mul(extra, 2)) > WINDOW
            || sat_add(minimum, tool) > MIXED_GAP
        {
            return None;
        }
        let mut limit = self.step.min(sat_sub(MIXED_GAP, age));
        if other {
            limit = sat_sub(limit, minimum);
        } else if reserve {
            // v3d writes `MIXED_GAP - tool`; the guard above makes it non-negative.
            limit = limit.min(sat_sub(MIXED_GAP, tool));
        }
        for history in histories {
            limit = limit.min(history.slack(now, minimum, extra, other, tok_x100));
        }
        let rows = (sat_sub(limit, fixed) / self.row).min(cap as Dur) as usize;
        (rows >= cap.min(CHUNK_MIN)).then_some(rows)
    }
}
