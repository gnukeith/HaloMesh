//! Deterministic host simulation over the real v3d step shape.
//!
//! Level: L2 (simulation) with an L3 host prototype decision core. Every cost input is
//! a **parameter**, never a measurement. No number produced here is a hardware speed.

use crate::check;
use crate::rolling::{self, Basis, Decision, Facts, Health, Limits, REJECT_U64, RING};
use crate::v3d::{self, DecodeWindow, MixedBudget};

/// "Not yet" marker for offer/stop.
pub const NONE: u64 = u64::MAX;

/// Cost model. `*_est` are the point estimates the policies see (v3d's EMA);
/// `actual_err_ns` is what really happens to the step finish.
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    pub decode_est_ns: u64,
    pub row_est_ns: u64,
    pub fixed_ns: u64,
    /// Accepted tokens per decode slot per step, x100 (v3d's
    /// `decode_tok_per_step_x100`).
    pub tok_x100: u64,
    pub step_budget_ns: u64,
    /// Certified bound on `actual_err_ns`. Only usable when `certified`.
    pub err_bound_ns: u64,
    pub actual_err_ns: u64,
    /// May a policy treat the estimates plus `err_bound_ns` as upper bounds?
    pub certified: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    /// The real v3d `MixedBudget::grant` after D67.
    V3d,
    /// The exact rolling-deadline core.
    Exact,
}

/// The eight required behaviours. Every field is off by default.
#[derive(Clone, Copy, Debug)]
pub struct Features {
    /// Deliver this many tokens per slot per step instead of `tok_x100` (0 = off).
    /// A value above 1 makes every commit a tied burst.
    pub tied_burst: u64,
    /// Drop this stream from `decode_indices` for this many steps (0 = off).
    pub skip_target: usize,
    pub skip_steps: u32,
    /// Drop this stream from `decode_indices` for a long stretch (0 = off).
    pub starve_target: usize,
    pub starve_steps: u32,
    /// Cancel a stream once it reaches this many visible tokens (0 = off).
    pub cancel_after: u64,
    /// Request cap on prefill rows (v3d's `prefill_chunk`); 0 = `CHUNK_MAX`.
    pub cap_rows: u64,
}

impl Default for Features {
    fn default() -> Self {
        Self {
            tied_burst: 0,
            skip_target: 0,
            skip_steps: 0,
            starve_target: 0,
            starve_steps: 0,
            cancel_after: 0,
            cap_rows: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub sessions: u32,
    /// Declared cold input size per session.
    pub input_tokens: u64,
    pub stagger_ns: u64,
    pub horizon_steps: u64,
    pub cost: Cost,
    pub policy: Policy,
    pub feat: Features,
    /// Startup margin handed to A67's guard.
    pub margin_ns: u64,
}

pub struct Stream {
    pub input_tokens: u64,
    pub prefilled: u64,
    pub admitted_at: u64,
    pub progress_at: u64,
    pub offer: u64,
    pub count: u64,
    pub ring: [u64; RING],
    pub len: u64,
    pub stop: u64,
    pub live: bool,
    pub visible: Vec<u64>,
    pub win: DecodeWindow,
    pub skip_left: u32,
    pub skip_started: bool,
    pub starve_left: u32,
    pub starve_started: bool,
}

impl Stream {
    fn new(input_tokens: u64, admitted_at: u64) -> Self {
        Self {
            input_tokens,
            prefilled: 0,
            admitted_at,
            progress_at: admitted_at,
            offer: NONE,
            count: 0,
            ring: [0; RING],
            len: 0,
            stop: NONE,
            live: true,
            visible: Vec::new(),
            win: DecodeWindow::default(),
            skip_left: 0,
            skip_started: false,
            starve_left: 0,
            starve_started: false,
        }
    }

    /// Append `n` visible tokens, all at instant `at`.
    fn push(&mut self, at: u64, n: u64) {
        for _ in 0..n {
            if self.len < RING as u64 {
                self.ring[self.len as usize] = at;
                self.len += 1;
            } else {
                let mut j = 0usize;
                while j + 1 < RING {
                    self.ring[j] = self.ring[j + 1];
                    j += 1;
                }
                self.ring[RING - 1] = at;
            }
            self.count += 1;
            self.visible.push(at);
        }
    }
}

#[derive(Clone, Debug)]
pub struct StreamReport {
    pub visible: u64,
    pub prefilled: u64,
    pub offer: u64,
    pub stop: u64,
    pub exact_ok: bool,
    pub brute_ok: bool,
    pub min_window: u64,
    pub mean_rate_x1000: u64,
    pub checkers_agree: bool,
    pub evaluated: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub sessions: u32,
    pub steps: u64,
    pub clock_ns: u64,
    pub granted: u64,
    pub deferred: u64,
    pub denied: u64,
    pub floor_refused: u64,
    /// Decisions taken on estimates rather than certified upper bounds.
    pub uncertified: u64,
    pub violated_streams: u64,
    pub streams: Vec<StreamReport>,
}

/// v3d's `prefill_chunk_budget` restricted to the solo prefill path.
fn solo_rows(c: &Cost, remaining: u64, cap_rows: u64, n_decode: u64) -> u64 {
    let headroom = c.step_budget_ns.saturating_sub(c.decode_est_ns);
    let cost = c.row_est_ns.max(10_000);
    let raw = headroom / cost;
    let cap = remaining
        .min(cap_rows)
        .min((v3d::RING_TOKENS as u64).saturating_sub(n_decode));
    if raw >= cap {
        return cap;
    }
    raw.max(1).min(cap)
}

pub fn run(cfg: &Config) -> Outcome {
    let mut out = Outcome { sessions: cfg.sessions, ..Default::default() };
    let mut streams: Vec<Stream> = (0..cfg.sessions)
        .map(|i| Stream::new(cfg.input_tokens, cfg.stagger_ns * i as u64))
        .collect();
    let cap_rows = if cfg.feat.cap_rows == 0 { v3d::CHUNK_MAX as u64 } else { cfg.feat.cap_rows };
    let b = if cfg.feat.tied_burst > 0 {
        cfg.feat.tied_burst
    } else {
        (cfg.cost.tok_x100 / 100).max(1)
    };
    // Committed per-token period: the fastest the criterion allows, so the guard is
    // evaluated at the slowest pace the scheduler is willing to run.
    let p_max = (rolling::WINDOW_NS - cfg.margin_ns) / rolling::FLOOR;
    let mut now: u64 = 0;
    let mut step_id: u64 = 1;
    let mut cursor: usize = 0;

    while step_id <= cfg.horizon_steps {
        let admitted = |s: &Stream, now: u64| s.live && now >= s.admitted_at;
        // v3d's decode_indices, after the feature exclusions.
        let live_decodes: Vec<usize> = (0..cfg.sessions as usize)
            .filter(|&i| admitted(&streams[i], now) && streams[i].offer != NONE)
            .collect();
        let mut decodes: Vec<usize> = live_decodes.clone();
        for &i in &decodes.clone() {
            if cfg.feat.skip_steps > 0 && i == cfg.feat.skip_target && streams[i].count > 0 {
                if !streams[i].skip_started {
                    streams[i].skip_started = true;
                    streams[i].skip_left = cfg.feat.skip_steps;
                }
                if streams[i].skip_left > 0 {
                    streams[i].skip_left -= 1;
                    decodes.retain(|&x| x != i);
                }
            }
            if cfg.feat.starve_steps > 0 && i == cfg.feat.starve_target && streams[i].count > 0 {
                if !streams[i].starve_started {
                    streams[i].starve_started = true;
                    streams[i].starve_left = cfg.feat.starve_steps;
                }
                if streams[i].starve_left > 0 {
                    streams[i].starve_left -= 1;
                    decodes.retain(|&x| x != i);
                }
            }
        }
        // Round-robin cold choice, identical for both policies.
        let mut cold: Option<usize> = None;
        for k in 0..cfg.sessions as usize {
            let i = (cursor + k) % cfg.sessions as usize;
            if admitted(&streams[i], now) && streams[i].prefilled < streams[i].input_tokens {
                cold = Some(i);
                break;
            }
        }
        if live_decodes.is_empty() && cold.is_none() {
            break;
        }
        // Every live decoder is excluded this step: the engine still runs, and no
        // token is produced for them.
        let idle = decodes.is_empty() && cold.is_none();

        let mut rows: u64 = 0;
        let mut mixed = false;
        if !decodes.is_empty() {
            if let Some(ci) = cold {
                let remaining = streams[ci].input_tokens - streams[ci].prefilled;
                let cap = cap_rows.min(remaining);
                let age = now.saturating_sub(streams[ci].progress_at);
                match cfg.policy {
                    Policy::V3d => {
                        let budget = MixedBudget {
                            decode: cfg.cost.decode_est_ns as v3d::Dur,
                            row: cfg.cost.row_est_ns as v3d::Dur,
                            step: cfg.cost.step_budget_ns as v3d::Dur,
                            cap: cap as usize,
                            decode_tok_per_step_x100: cfg.cost.tok_x100,
                        };
                        let hist: Vec<&DecodeWindow> = decodes.iter().map(|&i| &streams[i].win).collect();
                        match budget.grant(&hist, now, age as v3d::Dur, true, false) {
                            Some(r) => {
                                rows = r as u64;
                                mixed = true;
                                out.granted += 1;
                            }
                            None => {
                                if budget.can_fit_minimum(decodes.len()) {
                                    out.deferred += 1;
                                } else {
                                    out.denied += 1;
                                }
                            }
                        }
                    }
                    Policy::Exact => {
                        let mut t_max = REJECT_U64;
                        let mut g_max = REJECT_U64;
                        let mut health = Health::Clean;
                        let mut bad = false;
                        for &i in &decodes {
                            let s = &streams[i];
                            match rolling::stream_health(s.ring, s.len, s.offer, s.count, now) {
                                Health::Refused => bad = true,
                                Health::Overdue => health = Health::Overdue,
                                Health::Clean => {}
                            }
                            let t = rolling::stream_t_max(s.ring, s.len, s.offer, s.count, b);
                            let g = rolling::stream_guard_max(
                                s.ring, s.len, s.offer, s.count, b, p_max, cfg.margin_ns,
                            );
                            if t == REJECT_U64 || g == REJECT_U64 {
                                bad = true;
                            }
                            t_max = t_max.min(t);
                            g_max = g_max.min(g);
                        }
                        if bad {
                            health = Health::Refused;
                        }
                        let facts = Facts {
                            t_max,
                            guard_max: g_max,
                            health,
                            certified: cfg.cost.certified,
                        };
                        let limits = Limits {
                            now,
                            // v3d: fixed = decode + MIXED_FIXED + row * n_decode.
                            fixed: cfg.cost.decode_est_ns
                                + cfg.cost.fixed_ns
                                + cfg.cost.row_est_ns * decodes.len() as u64,
                            row: cfg.cost.row_est_ns,
                            decode: cfg.cost.decode_est_ns,
                            err: if cfg.cost.certified { cfg.cost.err_bound_ns } else { 0 },
                            cap,
                            // v3d: `rows >= cap.min(HM_MIXED_PREFILL_CHUNK_MIN)`, so a
                            // tail shorter than the minimum chunk is still grantable.
                            min_rows: cap.min(v3d::CHUNK_MIN as u64),
                            tokens: b,
                            p_max_ns: p_max,
                            margin_ns: cfg.margin_ns,
                        };
                        match rolling::decide(facts, limits) {
                            Decision::Grant { rows: r, basis } => {
                                rows = r;
                                mixed = true;
                                out.granted += 1;
                                if basis == Basis::Estimate {
                                    out.uncertified += 1;
                                }
                            }
                            Decision::Defer => out.deferred += 1,
                            Decision::Deny => out.denied += 1,
                            Decision::Violated => out.floor_refused += 1,
                            Decision::Refused => out.floor_refused += 1,
                        }
                    }
                }
            } else {
                // No cold work left: check whether the decode floor itself is servable.
                if cfg.policy == Policy::Exact {
                    let mut t_max = REJECT_U64;
                    let mut bad = false;
                    let mut health = Health::Clean;
                    for &i in &decodes {
                        let s = &streams[i];
                        match rolling::stream_health(s.ring, s.len, s.offer, s.count, now) {
                            Health::Refused => bad = true,
                            Health::Overdue => health = Health::Overdue,
                            Health::Clean => {}
                        }
                        let t = rolling::stream_t_max(s.ring, s.len, s.offer, s.count, b);
                        if t == REJECT_U64 {
                            bad = true;
                        }
                        t_max = t_max.min(t);
                    }
                    if bad {
                        health = Health::Refused;
                    }
                    let land = now
                        .saturating_add(cfg.cost.decode_est_ns)
                        .saturating_add(cfg.cost.actual_err_ns);
                    if health == Health::Overdue || health == Health::Refused || land > t_max {
                        out.floor_refused += 1;
                    }
                    if !cfg.cost.certified {
                        // A pure decode step sized from estimates is still an
                        // uncertified decision, and is counted as one.
                        out.uncertified += 1;
                    }
                }
            }
        } else if let Some(ci) = cold {
            // Solo prefill: no decode slots, so no rolling obligation is at risk.
            let remaining = streams[ci].input_tokens - streams[ci].prefilled;
            rows = solo_rows(&cfg.cost, remaining, cap_rows, 0);
            mixed = true;
            out.granted += 1;
        }

        // D67: begin_step for every decode slot on both the pure and mixed paths.
        for &i in &decodes {
            streams[i].win.begin_step(step_id);
        }

        let duration = if idle {
            cfg.cost.decode_est_ns + cfg.cost.actual_err_ns
        } else if decodes.is_empty() {
            cfg.cost.fixed_ns + rows * cfg.cost.row_est_ns + cfg.cost.actual_err_ns
        } else if mixed {
            cfg.cost.decode_est_ns + cfg.cost.fixed_ns + rows * cfg.cost.row_est_ns
                + cfg.cost.actual_err_ns
        } else {
            cfg.cost.decode_est_ns + cfg.cost.actual_err_ns
        };
        now = now.saturating_add(duration);
        out.steps += 1;
        step_id += 1;

        if mixed {
            if let Some(ci) = cold {
                streams[ci].prefilled += rows;
                streams[ci].progress_at = now;
                if streams[ci].prefilled >= streams[ci].input_tokens {
                    // The token delivered by prefill is visible, but v3d records only
                    // decode slots, so it never enters the ring. A67 models this by
                    // prepending it to the ring (`first_mixed`: `ts = [0] + ring`).
                    streams[ci].offer = now;
                    streams[ci].push(now, 1);
                }
            }
        }
        for &i in &decodes {
            let cancel = cfg.feat.cancel_after != 0 && streams[i].count + b >= cfg.feat.cancel_after;
            streams[i].push(now, b);
            // Post-D67: record unless the sequence terminates in this step. The true
            // visible trace above keeps those tokens; v3d's ring does not.
            if !cancel {
                streams[i].win.record(now, b);
            } else {
                streams[i].live = false;
                streams[i].stop = now;
            }
        }
        if let Some(ci) = cold {
            cursor = (ci + 1) % cfg.sessions as usize;
        }
    }

    out.clock_ns = now;
    for s in &streams {
        let evaluated = s.offer != NONE && s.stop != NONE;
        let stop = if s.stop != NONE { s.stop } else { now };
        let (exact_ok, brute_ok, min_window, rate) = if s.offer != NONE {
            (
                check::deadlines_hold(&s.visible, s.offer, stop),
                check::every_window(&s.visible, s.offer, stop),
                check::min_window(&s.visible, s.offer, stop),
                check::mean_rate_x1000(&s.visible, s.offer, stop),
            )
        } else {
            (true, true, u64::MAX, 0)
        };
        if s.offer != NONE && !exact_ok {
            out.violated_streams += 1;
        }
        out.streams.push(StreamReport {
            visible: s.count,
            prefilled: s.prefilled,
            offer: s.offer,
            stop,
            exact_ok,
            brute_ok,
            min_window,
            mean_rate_x1000: rate,
            checkers_agree: exact_ok == brute_ok,
            evaluated,
        });
    }
    out
}

/// v3d's shipped default cost model (`DEFAULT_DECODE_STEP_MS`, `DEFAULT_PREFILL_MS_PER_TOK`,
/// `DEFAULT_STEP_BUDGET_MS`). Infeasible for the floor; used as the "impossible service"
/// scenario, not as a claim about hardware.
pub fn shipped_default_cost() -> Cost {
    Cost {
        decode_est_ns: 70_400_000,
        row_est_ns: 1_390_000,
        fixed_ns: 2_000_000,
        tok_x100: 100,
        step_budget_ns: 120_000_000,
        err_bound_ns: 0,
        actual_err_ns: 0,
        certified: true,
    }
}
