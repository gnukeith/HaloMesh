//! B07 simulation harness. A superset of B05's `sim.rs` step semantics.
//!
//! The `V3d` and `Exact` branches are B05's, unchanged, so `Outcome` equality
//! against `crate::b05sim` on B05's own matrix is a real control. The debt, oracle
//! and unbounded branches are added here, together with the metrics B05 does not
//! report: per-stream p99 and maximum silence, cold completion, and the stall that
//! makes "deferred forever" visible.
//!
//! Level: L2 simulation with an L3 host decision core. Every cost input is a
//! **parameter**, never a measurement. No number produced here is a hardware speed.

use crate::check;
use crate::debt::{self, DebtFacts, DebtLimits, Spend};
use crate::rolling::{self, Basis, Decision, Health, Limits, REJECT_U64, RING};
use crate::v3d::{self, DecodeWindow, MixedBudget};

/// "Not yet" marker for offer/stop.
pub const NONE: u64 = u64::MAX;
/// Realized per-step delivery history length, in steps.
pub const BHIST: usize = 400;

#[derive(Clone, Copy, Debug)]
pub struct Cost {
    pub decode_est_ns: u64,
    pub row_est_ns: u64,
    pub fixed_ns: u64,
    pub tok_x100: u64,
    pub step_budget_ns: u64,
    pub err_bound_ns: u64,
    pub actual_err_ns: u64,
    pub certified: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    /// The real v3d `MixedBudget::grant` after D67.
    V3d,
    /// B05's exact rolling-deadline core.
    Exact,
    /// B07: bank realized earliness, spend the indivisible minimum chunk.
    DebtThrifty,
    /// B07: bank realized earliness, spend the largest admissible chunk.
    DebtGreedy,
    /// B07 with perfect information: true costs, true rate, no error bound.
    Oracle,
    /// Not a policy: grants the whole cap every step and ignores the floor. A bound.
    Unbounded,
}

#[derive(Clone, Copy, Debug)]
pub struct Features {
    pub tied_burst: u64,
    pub skip_target: usize,
    pub skip_steps: u32,
    pub starve_target: usize,
    pub starve_steps: u32,
    pub cancel_after: u64,
    pub cap_rows: u64,
    /// Deliver this many tokens per step to `rate_drop_target` once it has this many
    /// visible tokens (0 = off). Models an acceptance collapse.
    pub rate_drop_target: usize,
    pub rate_drop_after: u64,
    pub rate_drop_to: u64,
    /// After the collapse, deliver tokens only on every Nth step (0 = every step).
    pub rate_drop_every: u64,
    /// Admit an extra short cold continuation at this absolute instant (0 = off).
    pub tool_probe_at_ns: u64,
    pub tool_probe_tokens: u64,
    /// Charge `row * n_decode` in the policy's fixed cost. v3d does
    /// (`scheduler.rs:769-773`); B05's harness never spends it.
    pub charge_row_per_decoder: bool,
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
            rate_drop_target: 0,
            rate_drop_after: 0,
            rate_drop_to: 0,
            rate_drop_every: 0,
            tool_probe_at_ns: 0,
            tool_probe_tokens: 0,
            charge_row_per_decoder: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub sessions: u32,
    pub input_tokens: u64,
    pub stagger_ns: u64,
    pub horizon_steps: u64,
    pub cost: Cost,
    pub policy: Policy,
    pub feat: Features,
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
    /// Realized tokens delivered in each of the last `BHIST` steps, including 0 for
    /// a step in which the stream was excluded from decoding.
    pub b_hist: [u32; BHIST],
    pub b_len: u64,
    pub steps_seen: u64,
    pub is_probe: bool,
}

impl Stream {
    fn new(input_tokens: u64, admitted_at: u64, is_probe: bool) -> Self {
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
            b_hist: [0; BHIST],
            b_len: 0,
            steps_seen: 0,
            is_probe,
        }
    }

    /// Append `n` visible tokens, all at instant `at`. B05's, unchanged.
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

    /// Record one realized step. Zero counts: an excluded step realized nothing.
    fn push_b(&mut self, n: u64) {
        let v = n.min(u32::MAX as u64) as u32;
        if self.b_len < BHIST as u64 {
            self.b_hist[self.b_len as usize] = v;
            self.b_len += 1;
        } else {
            let mut j = 0usize;
            while j + 1 < BHIST {
                self.b_hist[j] = self.b_hist[j + 1];
                j += 1;
            }
            self.b_hist[BHIST - 1] = v;
        }
    }

    /// The realized planning rate over the stream's own window: `(tokens, steps)`.
    /// `(0, 0)` when nothing has been observed yet, which the policy must treat as an
    /// unknown rather than as one token per step.
    fn rate(&self) -> (u64, u64) {
        if self.b_len == 0 {
            return (0, 0);
        }
        let mut num = 0u64;
        let mut j = 0u64;
        while j < self.b_len {
            num += self.b_hist[j as usize] as u64;
            j += 1;
        }
        (num, self.b_len)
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
    /// Largest gap between consecutive visible tokens.
    pub max_gap_ns: u64,
    /// 99th percentile gap between consecutive visible tokens.
    pub p99_gap_ns: u64,
    /// Gap from the last visible token to the end of service.
    pub tail_gap_ns: u64,
    /// `offer - admitted_at`: how long the cold work took, in simulated time.
    pub cold_duration_ns: u64,
    /// Cold rows still outstanding when the horizon ended.
    pub cold_remaining: u64,
    /// Last instant at which this stream's prefill advanced.
    pub last_progress_ns: u64,
    pub is_probe: bool,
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
    pub uncertified: u64,
    pub violated_streams: u64,
    /// Grants taken on the mixed path, as opposed to the solo prefill path.
    pub mixed_grants: u64,
    /// Streams that never finished prefill, so they never produced a visible token.
    /// A stream with no offer is invisible to `violated_streams`; counting it here is
    /// what keeps "zero violations" from hiding "seven sessions never started".
    pub never_offered: u64,
    /// Steps on which the debt policy spent a banked chunk.
    pub banked_grants: u64,
    /// Steps on which a cold stream was waiting and no chunk was granted.
    pub cold_wait_steps: u64,
    /// Longest run of consecutive steps on which a cold stream waited in vain.
    /// Unbounded here is exactly what "deferred forever" looks like.
    pub max_defer_run: u64,
    pub streams: Vec<StreamReport>,
}

/// B05's `solo_rows`, unchanged.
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

/// Gap statistics over consecutive visible tokens. `(max, p99)`.
fn gap_stats(visible: &[u64]) -> (u64, u64) {
    if visible.len() < 2 {
        return (0, 0);
    }
    let mut gaps: Vec<u64> = Vec::with_capacity(visible.len() - 1);
    for w in visible.windows(2) {
        gaps.push(w[1].saturating_sub(w[0]));
    }
    gaps.sort_unstable();
    let n = gaps.len() as u64;
    // Smallest value v with at least 99% of the gaps <= v.
    let idx = (n.saturating_mul(99).div_ceil(100)).saturating_sub(1).min(n - 1) as usize;
    (gaps[gaps.len() - 1], gaps[idx])
}

pub fn run(cfg: &Config) -> Outcome {
    let probe = cfg.feat.tool_probe_at_ns != 0 && cfg.feat.tool_probe_tokens != 0;
    let total_streams = cfg.sessions as usize + if probe { 1 } else { 0 };
    let mut out = Outcome { sessions: cfg.sessions, ..Default::default() };
    let mut streams: Vec<Stream> = (0..cfg.sessions)
        .map(|i| Stream::new(cfg.input_tokens, cfg.stagger_ns * i as u64, false))
        .collect();
    if probe {
        streams.push(Stream::new(cfg.feat.tool_probe_tokens, cfg.feat.tool_probe_at_ns, true));
    }
    let cap_rows = if cfg.feat.cap_rows == 0 { v3d::CHUNK_MAX as u64 } else { cfg.feat.cap_rows };
    let b = if cfg.feat.tied_burst > 0 {
        cfg.feat.tied_burst
    } else {
        (cfg.cost.tok_x100 / 100).max(1)
    };
    let p_max = (rolling::WINDOW_NS - cfg.margin_ns) / rolling::FLOOR;
    let mut now: u64 = 0;
    let mut step_id: u64 = 1;
    let mut cursor: usize = 0;
    let mut defer_run: u64 = 0;

    while step_id <= cfg.horizon_steps {
        let admitted = |s: &Stream, now: u64| s.live && now >= s.admitted_at;
        let live_decodes: Vec<usize> = (0..total_streams)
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
        let mut cold: Option<usize> = None;
        for k in 0..total_streams {
            let i = (cursor + k) % total_streams;
            if admitted(&streams[i], now) && streams[i].prefilled < streams[i].input_tokens {
                cold = Some(i);
                break;
            }
        }
        if live_decodes.is_empty() && cold.is_none() {
            break;
        }
        let idle = decodes.is_empty() && cold.is_none();

        let mut rows: u64 = 0;
        let mut mixed = false;
        if !decodes.is_empty() {
            if let Some(ci) = cold {
                let remaining = streams[ci].input_tokens - streams[ci].prefilled;
                let cap = cap_rows.min(remaining);
                let age = now.saturating_sub(streams[ci].progress_at);
                let n_dec = decodes.len() as u64;
                let fixed = cfg.cost.decode_est_ns
                    + cfg.cost.fixed_ns
                    + if cfg.feat.charge_row_per_decoder { cfg.cost.row_est_ns * n_dec } else { 0 };
                let err = if cfg.cost.certified { cfg.cost.err_bound_ns } else { 0 };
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
                                out.mixed_grants += 1;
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
                        let facts = rolling::Facts { t_max, guard_max: g_max, health, certified: cfg.cost.certified };
                        let limits = Limits {
                            now,
                            fixed: cfg.cost.decode_est_ns
                                + cfg.cost.fixed_ns
                                + cfg.cost.row_est_ns * n_dec,
                            row: cfg.cost.row_est_ns,
                            decode: cfg.cost.decode_est_ns,
                            err,
                            cap,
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
                                out.mixed_grants += 1;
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
                    Policy::DebtThrifty | Policy::DebtGreedy | Policy::Oracle => {
                        let oracle = cfg.policy == Policy::Oracle;
                        let certified = cfg.cost.certified || oracle;
                        let err_use = if oracle { cfg.cost.actual_err_ns } else { err };
                        let c_cheap = cfg.cost.decode_est_ns.saturating_add(err_use);
                        if c_cheap == u64::MAX {
                            // Overflow is a domain failure, not a grant.
                            out.floor_refused += 1;
                        }
                        let mut t_max = REJECT_U64;
                        let mut d_max = REJECT_U64;
                        let mut health = Health::Clean;
                        let mut bad = false;
                        let mut worst = (u64::MAX, 1u64);
                        let mut all_realized = true;
                        for &i in &decodes {
                            let s = &streams[i];
                            match rolling::stream_health(s.ring, s.len, s.offer, s.count, now) {
                                Health::Refused => bad = true,
                                Health::Overdue => health = Health::Overdue,
                                Health::Clean => {}
                            }
                            // The oracle knows the true costs, never the future
                            // acceptance: it plans on the realized rate like everyone
                            // else, so it cannot bank credit that was never earned.
                            let (mut rn, mut rd) = s.rate();
                            if rn == 0 || rd == 0 {
                                // Nothing observed yet: plan at one token per step and
                                // label the decision an estimate rather than a bound.
                                all_realized = false;
                                rn = 1;
                                rd = 1;
                            }
                            let t = rolling::stream_t_max(s.ring, s.len, s.offer, s.count, b);
                            let d = debt::stream_debt_max(
                                s.ring, s.len, s.offer, s.count, b, rn, rd, c_cheap, cfg.margin_ns,
                            );
                            if t == REJECT_U64 || d == REJECT_U64 {
                                bad = true;
                            }
                            t_max = t_max.min(t);
                            d_max = d_max.min(d);
                            // Keep the slowest realized rate in the fleet.
                            if (rn as u128) * (worst.1 as u128) < (worst.0 as u128) * (rd as u128) {
                                worst = (rn, rd);
                            }
                        }
                        if bad {
                            health = Health::Refused;
                        }
                        if worst.0 == u64::MAX {
                            worst = (1, 1);
                        }
                        let facts = DebtFacts {
                            t_max,
                            debt_max: d_max,
                            health,
                            certified,
                            rate_realized: all_realized,
                        };
                        let limits = DebtLimits {
                            base: Limits {
                                now,
                                fixed,
                                row: cfg.cost.row_est_ns,
                                decode: cfg.cost.decode_est_ns,
                                err: err_use,
                                cap,
                                min_rows: cap.min(v3d::CHUNK_MIN as u64),
                                tokens: b,
                                p_max_ns: p_max,
                                margin_ns: cfg.margin_ns,
                            },
                            step_budget_ns: cfg.cost.step_budget_ns,
                            gap_ns: debt::MIXED_GAP_NS,
                        };
                        let spend = if cfg.policy == Policy::DebtGreedy || oracle {
                            Spend::Greedy
                        } else {
                            Spend::Thrifty
                        };
                        match debt::decide_debt(facts, limits, c_cheap, worst.0, worst.1, spend) {
                            Decision::Grant { rows: r, basis } => {
                                rows = r;
                                mixed = true;
                                out.granted += 1;
                                out.mixed_grants += 1;
                                out.banked_grants += 1;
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
                    Policy::Unbounded => {
                        rows = cap;
                        mixed = true;
                        out.granted += 1;
                        out.mixed_grants += 1;
                    }
                }
            } else {
                if matches!(
                    cfg.policy,
                    Policy::Exact | Policy::DebtThrifty | Policy::DebtGreedy | Policy::Oracle
                ) {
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
                        out.uncertified += 1;
                    }
                }
                // The debt policy owes the same honesty when no cold work is pending:
                // a stream whose realized rate can no longer hold the floor must be
                // refused there too, not only when a chunk is at stake.
                if matches!(
                    cfg.policy,
                    Policy::DebtThrifty | Policy::DebtGreedy | Policy::Oracle
                ) {
                    let oracle = cfg.policy == Policy::Oracle;
                    let certified = cfg.cost.certified || oracle;
                    let err_use = if oracle { cfg.cost.actual_err_ns } else {
                        if cfg.cost.certified { cfg.cost.err_bound_ns } else { 0 }
                    };
                    let c_cheap = cfg.cost.decode_est_ns.saturating_add(err_use);
                    let mut worst = (u64::MAX, 1u64);
                    for &i in &decodes {
                        let (mut rn, mut rd) = streams[i].rate();
                        if rn == 0 || rd == 0 {
                            rn = 1;
                            rd = 1;
                        }
                        if (rn as u128) * (worst.1 as u128) < (worst.0 as u128) * (rd as u128) {
                            worst = (rn, rd);
                        }
                    }
                    if worst.0 == u64::MAX {
                        worst = (1, 1);
                    }
                    if certified && !debt::floor_feasible(c_cheap, worst.0, worst.1, cfg.margin_ns)
                    {
                        out.denied += 1;
                    }
                }
            }
        } else if let Some(ci) = cold {
            let remaining = streams[ci].input_tokens - streams[ci].prefilled;
            rows = solo_rows(&cfg.cost, remaining, cap_rows, 0);
            mixed = true;
            out.granted += 1;
        }
        if cold.is_some() && !mixed && !decodes.is_empty() {
            out.cold_wait_steps += 1;
            defer_run += 1;
            if defer_run > out.max_defer_run {
                out.max_defer_run = defer_run;
            }
        } else {
            defer_run = 0;
        }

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
                    streams[ci].offer = now;
                    streams[ci].push(now, 1);
                }
            }
        }
        for &i in &decodes {
            let collapsed = cfg.feat.rate_drop_to > 0
                && i == cfg.feat.rate_drop_target
                && streams[i].count >= cfg.feat.rate_drop_after;
            let delivered = if collapsed {
                let every = cfg.feat.rate_drop_every.max(1);
                if streams[i].steps_seen % every == 0 { cfg.feat.rate_drop_to } else { 0 }
            } else {
                b
            };
            streams[i].steps_seen += 1;
            let cancel = cfg.feat.cancel_after != 0 && streams[i].count + delivered >= cfg.feat.cancel_after;
            streams[i].push(now, delivered);
            streams[i].push_b(delivered);
            if !cancel {
                streams[i].win.record(now, delivered);
            } else {
                streams[i].live = false;
                streams[i].stop = now;
            }
        }
        // A live decoder that was excluded this step realized nothing.
        for &i in &live_decodes {
            if !decodes.contains(&i) {
                streams[i].push_b(0);
            }
        }
        if let Some(ci) = cold {
            cursor = (ci + 1) % total_streams;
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
        if s.offer == NONE {
            out.never_offered += 1;
        }
        let (max_gap, p99_gap) = gap_stats(&s.visible);
        let tail = match s.visible.last() {
            Some(&last) if s.offer != NONE => stop.saturating_sub(last),
            _ => 0,
        };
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
            max_gap_ns: max_gap,
            p99_gap_ns: p99_gap,
            tail_gap_ns: tail,
            cold_duration_ns: if s.offer != NONE { s.offer.saturating_sub(s.admitted_at) } else { 0 },
            cold_remaining: s.input_tokens.saturating_sub(s.prefilled),
            last_progress_ns: s.progress_at,
            is_probe: s.is_probe,
        });
    }
    out
}

/// B05's shipped default cost model, for the "impossible service" control.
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
