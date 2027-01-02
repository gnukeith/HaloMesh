// d172: allocation-free, std-only deterministic Rust harness for H's
// DecodeWindow / MixedBudget and the EngineWorker paths that advance step ids
// without delivering decoder tokens.
//
// Sources (read-only, H = review/reference-v8/control-plane):
//   src/scheduler.rs: FLOOR/WINDOW/MIXED_GAP, DecodeWindow::{begin_step,record,slack},
//                     MixedBudget::grant (lines ~653-792)
//   src/ffi.rs:       EmaState, mixed_chunk_for_budget, run_prefill_batch,
//                     run_decode_batch, run_mixed_batch, send_cancel_only,
//                     execute_cancels, expire_parked, purge_parked_user,
//                     discard_parked_key, park_seq, drain_terminals, run loop.
//
// No heap allocation, no threads, no clocks, no external crates. All times are
// integer nanoseconds (Instant/Duration differences in H are integer ns and
// saturating; durations here mirror Rust Duration::saturating_*).
//
// Build & run (coordinator-supplied rustc; no cargo):
//   rustc --test -O window_debt.rs -o /tmp/window_debt_tests
//   ./window_debt_tests --test-threads=1
//
// Two arms are exercised from the same scenarios:
//   mode = false : original H behavior (step gap clears history).
//   mode = true  : proposed delta (history retained across non-delivery steps;
//                  every committed decode-turn token recorded; lag-aware
//                  25 ms catch-up while the ring is filling; strictly checked
//                  duplicate/right-limit boundary in record()).

#![allow(dead_code)]

const NS: u64 = 1;
const US: u64 = 1_000 * NS;
const MS: u64 = 1_000 * US;
const S: u64 = 1_000 * MS;

const FLOOR: usize = 400;
const WINDOW: u64 = 10 * S;
const PACE: u64 = WINDOW / FLOOR as u64; // 25 ms
const MIXED_GAP: u64 = 250 * MS;
const MIXED_FIXED_US: u64 = 2_000;
const MIXED_FIXED_NS: u64 = MIXED_FIXED_US * US;
const CHUNK_MIN: usize = 16;
const CHUNK_MAX: usize = 512;
const RING_TOKENS: usize = 8192;
const COLD_PREFILL: usize = 409_600;
const SHORT_PREFILL: usize = 1_024;
const SOLO_PREFILL_CHUNK: usize = 4096;
const HM_STEP_MAX_SLOTS: usize = 256;
const HM_LIVE_PREFIX_GRANULARITY: usize = 128;
const MIN_PREFILL_US_PER_TOK: u64 = 10;
const MAX_PREFILL_US_PER_TOK: u64 = 20_000;
const DEFAULT_STEP_BUDGET_US: u64 = 120_000;
const DEFAULT_MAX_BATCH_SEQS: usize = 64;

// ---------------------------------------------------------------------------
// Saturating integer arithmetic mirroring Duration::saturating_* (H uses
// Instant::duration_since / Duration arithmetic throughout).
// ---------------------------------------------------------------------------

#[inline]
fn sat_add(a: u64, b: u64) -> u64 {
    a.saturating_add(b)
}
#[inline]
fn sat_sub(a: u64, b: u64) -> u64 {
    a.saturating_sub(b)
}
#[inline]
fn sat_mul(a: u64, b: u64) -> u64 {
    a.saturating_mul(b)
}

// ---------------------------------------------------------------------------
// Fixed-capacity DecodeWindow (no allocation). Mode selects original H vs the
// proposed delta.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DecodeWindow {
    new: bool,
    step: u64,
    len: usize,
    head: usize,
    buf: [u64; FLOOR],
}

impl DecodeWindow {
    const fn empty(new: bool) -> Self {
        Self {
            new,
            step: 0,
            len: 0,
            head: 0,
            buf: [0; FLOOR],
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.head = 0;
    }

    #[inline]
    fn at(&self, i: usize) -> u64 {
        debug_assert!(i < self.len);
        self.buf[(self.head + i) % FLOOR]
    }

    #[inline]
    fn front(&self) -> Option<u64> {
        if self.len == 0 {
            None
        } else {
            Some(self.buf[self.head])
        }
    }

    #[inline]
    fn back(&self) -> Option<u64> {
        if self.len == 0 {
            None
        } else {
            Some(self.at(self.len - 1))
        }
    }

    fn push_back(&mut self, at: u64) {
        debug_assert!(self.len < FLOOR);
        let idx = (self.head + self.len) % FLOOR;
        self.buf[idx] = at;
        self.len += 1;
    }

    fn pop_front(&mut self) {
        debug_assert!(self.len > 0);
        self.head = (self.head + 1) % FLOOR;
        self.len -= 1;
    }

    // H scheduler.rs DecodeWindow::begin_step. Original clears on any
    // non-consecutive engine step id; new retains history across engine steps
    // (genuine pauses are new/resumed ActiveSeq with a fresh window).
    fn begin_step(&mut self, step: u64) {
        if !self.new {
            if self.step.checked_add(1) != Some(step) {
                self.clear();
            }
        }
        self.step = step;
    }

    /// H scheduler.rs DecodeWindow::record with the duplicate/right-limit
    /// boundary tightening for the new arm.
    fn record(&mut self, at: u64, count: u64) -> bool {
        let on_time = if self.new {
            let prev_last = self.back();
            let gap_ok = match prev_last {
                None => true,
                Some(last) => sat_sub(at, last) <= MIXED_GAP,
            };
            let floor_ok = match self.front() {
                None => true,
                Some(first) => {
                    let age = sat_sub(at, first);
                    if self.len < FLOOR {
                        // A complete [first, first + W) window with fewer than
                        // FLOOR tokens is already a violation; tokens at `at`
                        // at/beyond the boundary cannot repair it.
                        age < WINDOW
                    } else if age < WINDOW {
                        true
                    } else if age == WINDOW {
                        // Right-limit (first, first + W]: tokens still at
                        // `first` are excluded; only `count` newly delivered
                        // tokens at the boundary can replace them.
                        let mut m0: u64 = 0;
                        let mut i = 0;
                        while i < self.len && self.at(i) == first {
                            m0 += 1;
                            i += 1;
                        }
                        count.min(FLOOR as u64) >= m0
                    } else {
                        false
                    }
                }
            };
            gap_ok && floor_ok
        } else {
            let old_len_ok = self.len < FLOOR
                || self
                    .front()
                    .is_some_and(|first| sat_sub(at, first) <= WINDOW);
            let gap_ok = self
                .back()
                .is_none_or(|last| sat_sub(at, last) <= MIXED_GAP);
            old_len_ok && gap_ok
        };

        let count = count.min(FLOOR as u64) as usize;
        let expired = (self.len + count).saturating_sub(FLOOR);
        for _ in 0..expired {
            self.pop_front();
        }
        for _ in 0..count {
            self.push_back(at);
        }
        on_time
    }

    /// H scheduler.rs DecodeWindow::slack, with the new-arm lag-aware 25 ms
    /// pacing cap while the ring is still filling.
    fn slack(&self, now: u64, minimum: u64, reserve: u64, interrupt: bool) -> u64 {
        let missing = FLOOR - self.len;
        let base = if missing == 0 || (interrupt && self.len > 0) {
            MIXED_GAP
        } else {
            PACE
        };
        let mut limit = if let Some(last) = self.back() {
            let since_last = sat_sub(now, last);
            if self.new && missing > 0 && !interrupt {
                // Ideal token index `len` is due at first + PACE * len. When
                // on schedule this equals PACE - since_last; when a non-delivery
                // step or slow step made the decoder late, allow catching up
                // down to one minimum-cost step. The deadline terms below still
                // reduce this when the real debt is tighter.
                let first = self.front().unwrap_or(last);
                let ideal_next = sat_add(first, sat_mul(PACE, self.len as u64));
                let allow = sat_sub(ideal_next, now);
                let pace = allow.min(base);
                let floor = minimum.min(base);
                pace.max(floor)
            } else {
                sat_sub(base, since_last)
            }
        } else {
            base
        };

        let deadline = |elapsed: u64, j: u64| -> u64 {
            let left = sat_sub(WINDOW, elapsed);
            let left = sat_sub(left, sat_mul(minimum, j));
            sat_sub(left, sat_mul(reserve, j.min(2)))
        };

        if missing > 0 && self.len > 0 {
            let first = self.front().unwrap();
            let elapsed = sat_add(sat_sub(now, first), PACE);
            limit = limit.min(deadline(elapsed, (missing - 1) as u64));
        }
        for i in 0..self.len {
            let at = self.at(i);
            let elapsed = sat_sub(now, at);
            limit = limit.min(deadline(elapsed, (missing + i) as u64));
        }
        limit
    }
}

#[derive(Clone, Copy)]
struct MixedBudget {
    decode_ns: u64,
    row_ns: u64,
    step_ns: u64,
    cap: usize,
}

const EMPTY_WINDOW: DecodeWindow = DecodeWindow::empty(false);

impl MixedBudget {
    fn grant(
        &self,
        histories: &[&DecodeWindow],
        now: u64,
        age: u64,
        reserve: bool,
        other: bool,
    ) -> Option<usize> {
        let n = histories.len();
        let cap = self
            .cap
            .min(CHUNK_MAX)
            .min(RING_TOKENS.saturating_sub(n));
        if n == 0 || cap == 0 || self.row_ns == 0 {
            return None;
        }
        let fixed = sat_add(
            sat_add(self.decode_ns, MIXED_FIXED_NS),
            sat_mul(self.row_ns, n as u64),
        );
        let cost = |rows: usize| sat_add(fixed, sat_mul(self.row_ns, rows as u64));
        let minimum = cost(CHUNK_MIN);
        let tool = if reserve {
            cost(CHUNK_MAX).min(self.step_ns)
        } else {
            minimum
        };
        let extra = sat_sub(tool, minimum);
        if sat_add(sat_mul(minimum, FLOOR as u64), sat_mul(extra, 2)) > WINDOW
            || sat_add(minimum, tool) > MIXED_GAP
        {
            return None;
        }
        let mut limit = self.step_ns.min(sat_sub(MIXED_GAP, age));
        if other {
            limit = sat_sub(limit, minimum);
        } else if reserve {
            limit = limit.min(sat_sub(MIXED_GAP, tool));
        }
        for h in histories {
            limit = limit.min(h.slack(now, minimum, extra, other));
        }
        let rows_ns = sat_sub(limit, fixed);
        let rows = if limit > fixed {
            (rows_ns / self.row_ns) as usize
        } else {
            0
        };
        let rows = rows.min(cap);
        (rows >= cap.min(CHUNK_MIN)).then_some(rows)
    }
}

// ---------------------------------------------------------------------------
// Deterministic worker-path model (H ffi.rs). Fixed capacities: no heap.
// ---------------------------------------------------------------------------

const MAX_RIDS: usize = 8;
const MAX_TOKENS: usize = 1200;
const MAX_SLOTS: usize = 8;
const MAX_PEND: usize = 64;
const MAX_ORPHANS: usize = 64;
const MAX_PARKED: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResultKind {
    None,
    OkLength,
    OkStop,
    Cancelled,
    Rejected,
    Unavailable,
}

#[derive(Debug, Clone, Copy)]
struct Terminal {
    kind: ResultKind,
    parked: bool,
    at: u64,
    reason: &'static str,
}

impl Terminal {
    const fn none() -> Self {
        Self {
            kind: ResultKind::None,
            parked: false,
            at: 0,
            reason: "",
        }
    }
}

#[derive(Clone, Copy)]
struct ReqSpec {
    rid: u32,
    user: u32,
    prompt_len: usize,
    max_tokens: u32,
    prefill_chunk: usize,
    arrive_at: u64,
    lease_admitted_at: u64,
    session_key: Option<u32>,
    park_on_finish: bool,
    cancel_at: Option<u64>,
    resume_mismatch: bool,
    sink_fail_after: u64,
    ring_cap: usize,
}

impl ReqSpec {
    fn basic(rid: u32, user: u32, prompt_len: usize, max_tokens: u32, arrive_at: u64) -> Self {
        Self {
            rid,
            user,
            prompt_len,
            max_tokens,
            prefill_chunk: CHUNK_MAX,
            arrive_at,
            lease_admitted_at: arrive_at,
            session_key: None,
            park_on_finish: false,
            cancel_at: None,
            resume_mismatch: false,
            sink_fail_after: u64::MAX,
            ring_cap: usize::MAX,
        }
    }
}

#[derive(Clone, Copy)]
struct WorkerCfg {
    new: bool,
    ema_decode_us: u64,
    ema_prefill_us: u64,
    step_budget_us: u64,
    max_chunk: usize,
    max_batch_seqs: usize,
    solo_prefill_chunk: usize,
    session_ttl: u64,
    session_max_parked: usize,
    start_step_id: u64,
    prefill_step_us: u64,
    decode_step_us: u64,
    cancel_step_us: u64,
    mixed_decode_tokens: u64,
    purge_events: &'static [(u64, u32)],
    shutdown_at: Option<u64>,
    client_stall: Option<(u64, u64)>,
    client_delay: u64,
}

impl Default for WorkerCfg {
    fn default() -> Self {
        Self {
            new: false,
            ema_decode_us: 10_000,
            ema_prefill_us: 250,
            step_budget_us: DEFAULT_STEP_BUDGET_US,
            max_chunk: CHUNK_MAX,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS,
            solo_prefill_chunk: SOLO_PREFILL_CHUNK,
            session_ttl: 300 * S,
            session_max_parked: 16,
            start_step_id: 1,
            prefill_step_us: 10_000,
            decode_step_us: 10_000,
            cancel_step_us: 25_000,
            mixed_decode_tokens: 1,
            purge_events: &[],
            shutdown_at: None,
            client_stall: None,
            client_delay: 0,
        }
    }
}

#[derive(Clone)]
struct ActiveSeq {
    rid: u32,
    user: u32,
    seq_id: u32,
    window: DecodeWindow,
    progress_at: u64,
    tool_reserved: bool,
    input_len: usize,
    prefix_tokens: usize,
    total: usize,
    gen_start: u32,
    max_tokens: u32,
    prefill_offset: usize,
    prefill_done: bool,
    prefill_mixed: bool,
    prefill_yoco: bool,
    resumed: bool,
    last_token_id: u32,
    last_pos: u32,
    next_index: u64,
    count: u64,
    emitted_base: u64,
    touched_engine: bool,
    terminal: Option<Terminal>,
    terminal_seq: u64,
    session_key: Option<u32>,
    park_on_finish: bool,
    prefill_chunk: usize,
}

impl Default for ActiveSeq {
    fn default() -> Self {
        Self {
            rid: 0,
            user: 0,
            seq_id: 0,
            window: DecodeWindow::empty(false),
            progress_at: 0,
            tool_reserved: false,
            input_len: 0,
            prefix_tokens: 0,
            total: 0,
            gen_start: 0,
            max_tokens: 0,
            prefill_offset: 0,
            prefill_done: false,
            prefill_mixed: false,
            prefill_yoco: false,
            resumed: false,
            last_token_id: 0,
            last_pos: 0,
            next_index: 0,
            count: 0,
            emitted_base: 0,
            touched_engine: false,
            terminal: None,
            terminal_seq: 0,
            session_key: None,
            park_on_finish: false,
            prefill_chunk: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct ParkedSeq {
    key: u32,
    rid: u32,
    user: u32,
    seq_id: u32,
    last_pos: u32,
    total_len: usize,
    emitted_total: u64,
    parked_at: u64,
}

#[derive(Clone, Copy)]
struct PendingCancel {
    rid: u32,
    seq_id: u32,
    pos: u32,
    result: Terminal,
}

#[derive(Clone, Copy)]
enum SlotKind {
    Prefill { chunk: u16, last: bool },
    Decode,
    Cancel,
}

#[derive(Clone, Copy)]
struct StepSlot {
    kind: SlotKind,
    rid: u32,
    seq_id: u32,
    pos: u32,
}

impl Default for StepSlot {
    fn default() -> Self {
        Self {
            kind: SlotKind::Cancel,
            rid: 0,
            seq_id: 0,
            pos: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SlotOutcome {
    rid: u32,
    seq_id: u32,
    step_count: u64,
    sink_rejected: bool,
    last_token: u32,
    touched: bool,
}

#[derive(Clone, Copy)]
enum StepTiming {
    None,
    Decode,
    Prefill { tokens: usize },
    MixedPrefill { tokens: usize, adaptive: bool },
}

struct World {
    cfg: WorkerCfg,
    reqs: [ReqSpec; MAX_RIDS],
    n_reqs: usize,
    results: [Terminal; MAX_RIDS],
    engine_times: [[u64; MAX_TOKENS]; MAX_RIDS],
    client_times: [[u64; MAX_TOKENS]; MAX_RIDS],
    emit_count: [usize; MAX_RIDS],
    client_count: [usize; MAX_RIDS],
    sink_accepted: [u64; MAX_RIDS],
    admit_progress: [u64; MAX_RIDS],
    admit_window_len: [usize; MAX_RIDS],
    admit_seq_id: [u32; MAX_RIDS],
    admit_resumed: [bool; MAX_RIDS],
    admit_prefix: [usize; MAX_RIDS],
    admit_seen: [bool; MAX_RIDS],

    now: u64,
    next_step_id: u64,
    next_seq_id: u32,
    next_terminal_seq: u64,
    ema_decode_us: u64,
    ema_prefill_us: u64,

    queue: [u32; MAX_RIDS], // rid indices in arrival order
    queue_len: usize,
    arrived: [bool; MAX_RIDS],

    active: [ActiveSeq; MAX_RIDS],
    active_len: usize,

    parked: [ParkedSeq; MAX_PARKED],
    parked_len: usize,

    pending: [PendingCancel; MAX_PEND],
    pending_len: usize,
    orphans: [(u32, u32); MAX_ORPHANS],
    orphan_len: usize,

    steps_executed: u64,
    cancel_steps: u64,
    step_log: [u8; 128], // 1 prefill, 2 decode, 3 mixed, 4 cancel
    step_log_len: usize,
    purged: u32,
    broken: bool,
    finished: bool,
}

impl World {
    fn new(cfg: WorkerCfg, reqs: &[ReqSpec]) -> Self {
        let mut w = Self {
            cfg,
            reqs: [ReqSpec::basic(0, 0, 0, 0, 0); MAX_RIDS],
            n_reqs: reqs.len(),
            results: [Terminal::none(); MAX_RIDS],
            engine_times: [[0; MAX_TOKENS]; MAX_RIDS],
            client_times: [[0; MAX_TOKENS]; MAX_RIDS],
            emit_count: [0; MAX_RIDS],
            client_count: [0; MAX_RIDS],
            sink_accepted: [0; MAX_RIDS],
            admit_progress: [0; MAX_RIDS],
            admit_window_len: [0; MAX_RIDS],
            admit_seq_id: [0; MAX_RIDS],
            admit_resumed: [false; MAX_RIDS],
            admit_prefix: [0; MAX_RIDS],
            admit_seen: [false; MAX_RIDS],
            now: 0,
            next_step_id: cfg.start_step_id,
            next_seq_id: 1,
            next_terminal_seq: 1,
            ema_decode_us: cfg.ema_decode_us,
            ema_prefill_us: cfg.ema_prefill_us,
            queue: [0; MAX_RIDS],
            queue_len: 0,
            arrived: [false; MAX_RIDS],
            active: std::array::from_fn(|_| ActiveSeq::default()),
            active_len: 0,
            parked: [ParkedSeq {
                key: 0,
                rid: 0,
                user: 0,
                seq_id: 0,
                last_pos: 0,
                total_len: 0,
                emitted_total: 0,
                parked_at: 0,
            }; MAX_PARKED],
            parked_len: 0,
            pending: [PendingCancel {
                rid: 0,
                seq_id: 0,
                pos: 0,
                result: Terminal::none(),
            }; MAX_PEND],
            pending_len: 0,
            orphans: [(0, 0); MAX_ORPHANS],
            orphan_len: 0,
            steps_executed: 0,
            cancel_steps: 0,
            step_log: [0; 128],
            step_log_len: 0,
            purged: 0,
            broken: false,
            finished: false,
        };
        assert!(reqs.len() <= MAX_RIDS);
        for (i, r) in reqs.iter().enumerate() {
            w.reqs[i] = *r;
        }
        w
    }

    fn rid_index(&self, rid: u32) -> usize {
        for i in 0..self.n_reqs {
            if self.reqs[i].rid == rid {
                return i;
            }
        }
        panic!("unknown rid");
    }

    fn set_complete(&mut self, rid: u32, kind: ResultKind, parked: bool, reason: &'static str) {
        let idx = self.rid_index(rid);
        if self.results[idx].kind == ResultKind::None {
            self.results[idx] = Terminal {
                kind,
                parked,
                at: self.now,
                reason,
            };
        }
    }

    fn complete_pending_item(&mut self, item: PendingCancel) {
        self.set_complete(
            item.rid,
            item.result.kind,
            item.result.parked,
            item.result.reason,
        );
    }

    fn push_orphan(&mut self, seq_id: u32, pos: u32) {
        assert!(self.orphan_len < MAX_ORPHANS);
        self.orphans[self.orphan_len] = (seq_id, pos);
        self.orphan_len += 1;
    }

    fn push_pending(&mut self, item: PendingCancel) {
        assert!(self.pending_len < MAX_PEND);
        self.pending[self.pending_len] = item;
        self.pending_len += 1;
    }

    fn peek_step_id(&self) -> Result<u64, &'static str> {
        if self.next_step_id == u64::MAX {
            Err("engine step id space exhausted")
        } else {
            Ok(self.next_step_id)
        }
    }

    fn log_step(&mut self, kind: u8) {
        if self.step_log_len < self.step_log.len() {
            self.step_log[self.step_log_len] = kind;
            self.step_log_len += 1;
        }
    }

    // H ffi.rs call_engine_step: timing/EMA update, sink emission handling,
    // step id increment on success. The caller has already fixed slot order.
    fn engine_step(
        &mut self,
        kind_tag: u8,
        slots: &[StepSlot],
        outcomes: &mut [SlotOutcome],
        timing: StepTiming,
        duration_ns: u64,
    ) {
        let step_id = match self.peek_step_id() {
            Ok(id) => id,
            Err(_) => panic!("caller must peek"),
        };
        let start = self.now;
        let end = sat_add(start, duration_ns);
        // Emission (all emissions are at step end in this deterministic model).
        for (i, slot) in slots.iter().enumerate() {
            let mut oc = SlotOutcome {
                rid: slot.rid,
                seq_id: slot.seq_id,
                ..SlotOutcome::default()
            };
            let is_emit = matches!(
                slot.kind,
                SlotKind::Prefill { last: true, .. } | SlotKind::Decode
            );
            if is_emit {
                let emit_n: u64 = match slot.kind {
                    SlotKind::Decode => self.cfg.mixed_decode_tokens,
                    SlotKind::Prefill { .. } => 1,
                    SlotKind::Cancel => 0,
                };
                let ridx = self.rid_index(slot.rid);
                let req = self.reqs[ridx];
                // Consumer failure / ring overflow: reject this sequence's
                // emission; callback sets sink_rejected and keeps advancing
                // speculative indices (terminal for this sequence only).
                let fail_after = req.sink_fail_after.min(req.ring_cap as u64);
                let mut accepted = 0u64;
                for _ in 0..emit_n {
                    if self.sink_accepted[ridx] >= fail_after {
                        oc.sink_rejected = true;
                        continue;
                    }
                    self.sink_accepted[ridx] += 1;
                    accepted += 1;
                    let n = self.emit_count[ridx];
                    if n < MAX_TOKENS {
                        self.engine_times[ridx][n] = end;
                        let ct = match self.cfg.client_stall {
                            Some((a, b)) if end >= a && end < b => b,
                            _ => sat_add(end, self.cfg.client_delay),
                        };
                        let cn = self.client_count[ridx];
                        if cn < MAX_TOKENS {
                            self.client_times[ridx][cn] = ct;
                        }
                        self.client_count[ridx] += 1;
                        self.emit_count[ridx] += 1;
                    }
                }
                oc.step_count = accepted;
                oc.touched = true;
                oc.last_token = 1000 + i as u32;
                if oc.sink_rejected {
                    oc.step_count = 0;
                }
            }
            outcomes[i] = oc;
        }
        // EMA updates mirror H call_engine_step (elapsed_us = start.elapsed()).
        let elapsed_us = duration_ns / US;
        match timing {
            StepTiming::None => {}
            StepTiming::Decode => {
                self.ema_decode_us =
                    ((self.ema_decode_us as u128 * 9 + elapsed_us as u128) / 10) as u64;
            }
            StepTiming::Prefill { tokens } if tokens >= 16 => {
                if elapsed_us > 0 {
                    let sample = (elapsed_us / tokens as u64)
                        .clamp(MIN_PREFILL_US_PER_TOK, MAX_PREFILL_US_PER_TOK);
                    self.ema_prefill_us =
                        ((self.ema_prefill_us as u128 * 9 + sample as u128) / 10) as u64;
                }
            }
            StepTiming::MixedPrefill { tokens, adaptive } if tokens >= 16 => {
                let e = if adaptive {
                    elapsed_us.saturating_sub(MIXED_FIXED_US)
                } else {
                    elapsed_us
                };
                let marginal = e.saturating_sub(self.ema_decode_us);
                if marginal > 0 {
                    let sample = (marginal / tokens as u64)
                        .clamp(MIN_PREFILL_US_PER_TOK, MAX_PREFILL_US_PER_TOK);
                    self.ema_prefill_us =
                        ((self.ema_prefill_us as u128 * 9 + sample as u128) / 10) as u64;
                }
            }
            _ => {}
        }
        self.next_step_id = self.next_step_id.saturating_add(1);
        self.now = end;
        let _ = step_id;
        self.steps_executed += 1;
        if kind_tag == 4 {
            self.cancel_steps += 1;
        }
        self.log_step(kind_tag);
    }

    fn apply_track(&mut self, seq_index: usize, oc: &SlotOutcome, is_decode: bool) {
        let seq = &mut self.active[seq_index];
        seq.touched_engine = true;
        seq.terminal_seq = 0;
        if oc.sink_rejected {
            seq.terminal = Some(Terminal {
                kind: ResultKind::Rejected,
                parked: false,
                at: self.now,
                reason: "token sink rejected output",
            });
            return;
        }
        if oc.step_count > 0 {
            seq.next_index = seq.next_index.saturating_add(oc.step_count);
            seq.count = seq.count.saturating_add(oc.step_count);
            seq.last_token_id = oc.last_token;
            let last_index = seq.next_index.saturating_sub(1);
            let pos = u64::from(seq.gen_start).saturating_add(last_index);
            match u32::try_from(pos) {
                Ok(new_pos) => seq.last_pos = new_pos,
                Err(_) => {
                    seq.terminal = Some(Terminal {
                        kind: ResultKind::Rejected,
                        parked: false,
                        at: self.now,
                        reason: "generated position exceeds ABI range",
                    });
                    return;
                }
            }
            if seq.count >= u64::from(seq.max_tokens) {
                seq.terminal_seq = self.next_terminal_seq;
                self.next_terminal_seq += 1;
                seq.terminal = Some(Terminal {
                    kind: ResultKind::OkLength,
                    parked: false,
                    at: self.now,
                    reason: "",
                });
            }
        } else if is_decode {
            seq.terminal = Some(Terminal {
                kind: ResultKind::Rejected,
                parked: false,
                at: self.now,
                reason: "decode step emitted no token",
            });
        }
    }

    fn finish_pending(&mut self) {
        let n = self.pending_len;
        let mut items = [PendingCancel {
            rid: 0,
            seq_id: 0,
            pos: 0,
            result: Terminal::none(),
        }; MAX_PEND];
        items[..n].copy_from_slice(&self.pending[..n]);
        self.pending_len = 0;
        for item in &items[..n] {
            self.complete_pending_item(*item);
        }
    }

    fn fail_pending(&mut self, kind: ResultKind, reason: &'static str) {
        let n = self.pending_len;
        let mut items = [PendingCancel {
            rid: 0,
            seq_id: 0,
            pos: 0,
            result: Terminal::none(),
        }; MAX_PEND];
        items[..n].copy_from_slice(&self.pending[..n]);
        self.pending_len = 0;
        for item in &items[..n] {
            self.set_complete(item.rid, kind, false, reason);
        }
    }

    fn send_cancel_only_now(&mut self, cancels: &[(u32, u32)]) -> Result<(), &'static str> {
        for chunk in cancels.chunks(HM_STEP_MAX_SLOTS) {
            if self.broken {
                return Err("Unavailable");
            }
            if self.peek_step_id().is_err() {
                return Err("engine step id space exhausted");
            }
            let mut slots = [StepSlot::default(); MAX_SLOTS];
            let n = chunk.len(); // cancellations do not emit; only seq/pos matter
            let mut outcomes = [SlotOutcome::default(); MAX_SLOTS];
            for (i, (seq_id, pos)) in chunk.iter().enumerate() {
                slots[i] = StepSlot {
                    kind: SlotKind::Cancel,
                    rid: 0,
                    seq_id: *seq_id,
                    pos: *pos,
                };
            }
            // H chunks at HM_STEP_MAX_SLOTS, but our test schedules keep chunks <= MAX_SLOTS.
            assert!(n <= MAX_SLOTS);
            self.engine_step(
                4,
                &slots[..n],
                &mut outcomes[..n],
                StepTiming::None,
                self.cfg.cancel_step_us * US,
            );
        }
        Ok(())
    }

    fn flush_orphans(&mut self) -> Result<(), ()> {
        if self.orphan_len == 0 {
            return Ok(());
        }
        let n = self.orphan_len;
        let mut items = [(0u32, 0u32); MAX_ORPHANS];
        items[..n].copy_from_slice(&self.orphans[..n]);
        self.orphan_len = 0;
        // Mirror send_cancel_only chunking; our scenarios use <= HM_STEP_MAX_SLOTS.
        if self.send_cancel_only_now(&items[..n]).is_err() {
            // H extends orphan_cancels and marks broken.
            for &it in &items[..n] {
                if self.orphan_len < MAX_ORPHANS {
                    self.orphans[self.orphan_len] = it;
                    self.orphan_len += 1;
                }
            }
            self.broken = true;
            return Err(());
        }
        Ok(())
    }

    fn execute_pending_cancels(&mut self) -> Result<(), &'static str> {
        while self.pending_len > 0 {
            if self.broken {
                self.fail_pending(ResultKind::Unavailable, "Unavailable");
                return Err("broken");
            }
            if self.peek_step_id().is_err() {
                self.broken = true;
                self.fail_pending(ResultKind::Rejected, "engine step id space exhausted");
                return Err("engine step id space exhausted");
            }
            let n = self.pending_len.min(MAX_SLOTS);
            let mut chunk = [PendingCancel {
                rid: 0,
                seq_id: 0,
                pos: 0,
                result: Terminal::none(),
            }; MAX_SLOTS];
            for i in 0..n {
                chunk[i] = self.pending[i];
            }
            for i in n..self.pending_len {
                self.pending[i - n] = self.pending[i];
            }
            self.pending_len -= n;
            let mut slots = [StepSlot::default(); MAX_SLOTS];
            let mut outcomes = [SlotOutcome::default(); MAX_SLOTS];
            for i in 0..n {
                slots[i] = StepSlot {
                    kind: SlotKind::Cancel,
                    rid: chunk[i].rid,
                    seq_id: chunk[i].seq_id,
                    pos: chunk[i].pos,
                };
            }
            self.engine_step(
                4,
                &slots[..n],
                &mut outcomes[..n],
                StepTiming::None,
                self.cfg.cancel_step_us * US,
            );
            for item in &chunk[..n] {
                self.complete_pending_item(*item);
            }
        }
        Ok(())
    }

    fn mixed_chunk_for_budget(&self, remaining: usize) -> usize {
        let headroom = self.cfg.step_budget_us.saturating_sub(self.ema_decode_us);
        let min_chunk = CHUNK_MIN;
        let max_chunk = self.cfg.max_chunk;
        let row = self.ema_prefill_us;
        let budgeted = if headroom < row.max(MIN_PREFILL_US_PER_TOK) {
            0usize
        } else {
            let cap = max_chunk.max(min_chunk).max(CHUNK_MIN);
            let cost = row.max(MIN_PREFILL_US_PER_TOK);
            let raw = (headroom / cost) as usize;
            let remcap = remaining.min(cap);
            if raw >= remcap {
                remcap
            } else if raw >= 1 {
                raw
            } else if 1 < remcap {
                1
            } else {
                remcap
            }
        };
        let floor = remaining.min(min_chunk);
        let chunk = budgeted.max(floor).min(max_chunk);
        if chunk < remaining && remaining <= max_chunk && remaining - chunk < min_chunk {
            remaining
        } else {
            chunk
        }
    }

    fn oldest_cold(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for i in 0..self.active_len {
            let seq = &self.active[i];
            if seq.total >= COLD_PREFILL && !seq.prefill_done && seq.terminal.is_none() {
                match best {
                    None => best = Some(i),
                    Some(b) => {
                        if seq.progress_at < self.active[b].progress_at {
                            best = Some(i);
                        }
                    }
                }
            }
        }
        best
    }

    fn choose_prefill(&self, cursor: u32, has_decode: bool, cold: Option<usize>) -> Option<usize> {
        let prioritize_short = cold.is_some_and(|i| self.active[i].prefill_offset > 0);
        let mut best: Option<usize> = None;
        let mut best_key: (bool, (bool, usize), bool, u32, usize) =
            (true, (true, usize::MAX), true, u32::MAX, usize::MAX);
        for i in 0..self.active_len {
            let seq = &self.active[i];
            if seq.prefill_done || seq.terminal.is_some() {
                continue;
            }
            let remaining = seq.total.saturating_sub(seq.prefill_offset);
            let priority: (bool, usize) = if has_decode {
                (prioritize_short && seq.total > SHORT_PREFILL, 0)
            } else {
                (seq.prefill_offset == 0, remaining)
            };
            let key = (
                !seq.prefill_yoco,
                priority,
                seq.seq_id < cursor,
                seq.seq_id,
                i,
            );
            if best.is_none() || key < best_key {
                best = Some(i);
                best_key = key;
            }
        }
        best
    }

    fn active_has_decode(&self) -> bool {
        (0..self.active_len).any(|i| {
            let s = &self.active[i];
            s.prefill_done && s.terminal.is_none()
        })
    }

    fn active_has_prefill(&self) -> bool {
        (0..self.active_len).any(|i| {
            let s = &self.active[i];
            !s.prefill_done && s.terminal.is_none()
        })
    }

    fn active_has_yoco(&self) -> bool {
        (0..self.active_len).any(|i| {
            let s = &self.active[i];
            s.prefill_yoco && !s.prefill_done && s.terminal.is_none()
        })
    }

    fn mixed_step_duration_us(&self, chunk: usize, n_decode: usize) -> u64 {
        let fixed = sat_add(
            sat_add(self.ema_decode_us, MIXED_FIXED_US),
            sat_mul(self.ema_prefill_us, n_decode as u64),
        );
        sat_add(fixed, sat_mul(self.ema_prefill_us, chunk as u64))
    }

    // ---- run_prefill_batch ----
    fn run_prefill_batch(&mut self, cursor: &mut u32) {
        let has_decode = self.active_has_decode();
        let chosen = match self.choose_prefill(*cursor, has_decode, None) {
            Some(c) => c,
            None => return,
        };
        let seq_id = self.active[chosen].seq_id;
        *cursor = seq_id.wrapping_add(1).max(1);
        let prefix_tokens = self.active[chosen].prefix_tokens;
        let total = self.active[chosen].total;
        let offset = self.active[chosen].prefill_offset;
        let request_cap = self.active[chosen].prefill_chunk.max(1);
        let remaining = total.saturating_sub(offset);
        let full_chunk = !has_decode
            && !self.active[chosen].prefill_mixed
            && true; // stage_prefill_tokens present
        if has_decode {
            self.active[chosen].prefill_mixed = true;
        }
        let has_other_ready = self.queue_len > 0;
        let resumed = self.active[chosen].resumed;
        let can_yoco = self.active[chosen].prefill_yoco
            || (full_chunk
                && self.pending_len == 0
                && (!resumed || remaining > HM_LIVE_PREFIX_GRANULARITY)
                && ((self.active_len == 1 && !has_other_ready) || remaining <= self.cfg.solo_prefill_chunk));
        let chunk_cap = if full_chunk || self.active[chosen].prefill_yoco {
            let solo = self.cfg.solo_prefill_chunk;
            if solo > 4096 && remaining > 4096 && remaining < 4096 + 2048 {
                4096
            } else {
                solo
            }
        } else {
            self.mixed_chunk_for_budget(remaining).min(request_cap)
        };
        let chunk = remaining.min(chunk_cap).max(1);
        let last = offset + chunk == total;
        let step_id = match self.peek_step_id() {
            Ok(id) => id,
            Err(reason) => {
                self.active[chosen].terminal = Some(Terminal {
                    kind: ResultKind::Rejected,
                    parked: false,
                    at: self.now,
                    reason,
                });
                return;
            }
        };
        let mut slots = [StepSlot::default(); MAX_SLOTS];
        let mut n_slots = 1usize;
        slots[0] = StepSlot {
            kind: SlotKind::Prefill {
                chunk: chunk as u16,
                last,
            },
            rid: self.active[chosen].rid,
            seq_id,
            pos: (prefix_tokens + offset) as u32,
        };
        // Pack pending cancellations unless YOCO skip owns the step.
        let mut staged: [PendingCancel; MAX_PEND] = [PendingCancel {
            rid: 0,
            seq_id: 0,
            pos: 0,
            result: Terminal::none(),
        }; MAX_PEND];
        let staged_n;
        if !can_yoco {
            let room = HM_STEP_MAX_SLOTS.saturating_sub(n_slots).min(MAX_SLOTS - n_slots);
            let take = room.min(self.pending_len);
            for i in 0..take {
                staged[i] = self.pending[i];
            }
            staged_n = take;
            for i in take..self.pending_len {
                self.pending[i - take] = self.pending[i];
            }
            self.pending_len -= take;
            for i in 0..take {
                slots[n_slots] = StepSlot {
                    kind: SlotKind::Cancel,
                    rid: staged[i].rid,
                    seq_id: staged[i].seq_id,
                    pos: staged[i].pos,
                };
                n_slots += 1;
            }
        } else {
            staged_n = 0;
        }
        let mut outcomes = [SlotOutcome::default(); MAX_SLOTS];
        self.engine_step(
            1,
            &slots[..n_slots],
            &mut outcomes[..n_slots],
            StepTiming::Prefill { tokens: chunk },
            self.cfg.prefill_step_us * US,
        );
        for item in &staged[..staged_n] {
            self.complete_pending_item(*item);
        }
        let _ = step_id;
        self.active[chosen].prefill_offset = offset + chunk;
        if last {
            self.active[chosen].prefill_done = true;
            self.active[chosen].prefill_yoco = false;
        } else if can_yoco {
            self.active[chosen].prefill_yoco = true;
        }
        self.apply_track(chosen, &outcomes[0], false);
        // New arm: the last-chunk token is the first committed decode-turn
        // token; record it so the floor clock starts at first delivery.
        if self.cfg.new
            && self.active[chosen].terminal.is_none()
            && outcomes[0].step_count > 0
        {
            let at = self.now;
            let cnt = outcomes[0].step_count;
            let _ = self.active[chosen].window.record(at, cnt);
        }
    }

    // ---- run_decode_batch ----
    fn run_decode_batch(&mut self) {
        let mut indices = [0usize; MAX_SLOTS];
        let mut n_dec = 0usize;
        for i in 0..self.active_len {
            let s = &self.active[i];
            if s.prefill_done && s.terminal.is_none() {
                indices[n_dec] = i;
                n_dec += 1;
                if n_dec == HM_STEP_MAX_SLOTS {
                    break;
                }
            }
        }
        if n_dec == 0 {
            return;
        }
        // cohort sort: all cohort 0 in this model; keep index order.
        let step_id = match self.peek_step_id() {
            Ok(id) => id,
            Err(reason) => {
                for i in 0..n_dec {
                    let idx = indices[i];
                    self.active[idx].terminal = Some(Terminal {
                        kind: ResultKind::Rejected,
                        parked: false,
                        at: self.now,
                        reason,
                    });
                }
                return;
            }
        };
        let mut slots = [StepSlot::default(); MAX_SLOTS];
        let mut n_slots = n_dec;
        for i in 0..n_dec {
            let idx = indices[i];
            slots[i] = StepSlot {
                kind: SlotKind::Decode,
                rid: self.active[idx].rid,
                seq_id: self.active[idx].seq_id,
                pos: self.active[idx].last_pos,
            };
        }
        let mut staged: [PendingCancel; MAX_PEND] = [PendingCancel {
            rid: 0,
            seq_id: 0,
            pos: 0,
            result: Terminal::none(),
        }; MAX_PEND];
        let staged_n;
        let room = HM_STEP_MAX_SLOTS
            .saturating_sub(n_slots)
            .min(MAX_SLOTS.saturating_sub(n_slots));
        let take = room.min(self.pending_len);
        for i in 0..take {
            staged[i] = self.pending[i];
        }
        staged_n = take;
        for i in take..self.pending_len {
            self.pending[i - take] = self.pending[i];
        }
        self.pending_len -= take;
        for i in 0..take {
            slots[n_slots] = StepSlot {
                kind: SlotKind::Cancel,
                rid: staged[i].rid,
                seq_id: staged[i].seq_id,
                pos: staged[i].pos,
            };
            n_slots += 1;
        }
        let mut outcomes = [SlotOutcome::default(); MAX_SLOTS];
        self.engine_step(
            2,
            &slots[..n_slots],
            &mut outcomes[..n_slots],
            StepTiming::Decode,
            self.cfg.decode_step_us * US,
        );
        let _ = step_id;
        for item in &staged[..staged_n] {
            self.complete_pending_item(*item);
        }
        for i in 0..n_dec {
            let idx = indices[i];
            self.apply_track(idx, &outcomes[i], true);
            if self.cfg.new
                && self.active[idx].terminal.is_none()
                && outcomes[i].step_count > 0
            {
                let at = self.now;
                let cnt = outcomes[i].step_count;
                let _ = self.active[idx].window.record(at, cnt);
            }
        }
    }

    fn adaptive_chunk(
        &self,
        decodes: &[usize],
        cold: usize,
        chosen: usize,
        now: u64,
        budget: MixedBudget,
    ) -> Option<(usize, usize)> {
        let age = sat_sub(now, self.active[cold].progress_at);
        let mut refs: [&DecodeWindow; MAX_SLOTS] = [&EMPTY_WINDOW; MAX_SLOTS];
        for (k, &i) in decodes.iter().enumerate() {
            refs[k] = &self.active[i].window;
        }
        let histories = &refs[..decodes.len()];
        let grant_for = |index: usize| -> Option<(usize, usize)> {
            let seq = &self.active[index];
            let remaining = seq.total.saturating_sub(seq.prefill_offset);
            let cap = budget
                .cap
                .min(seq.prefill_chunk)
                .min(remaining);
            if cap < remaining.min(CHUNK_MIN) {
                return None;
            }
            let b = MixedBudget { cap, ..budget };
            let reserve = index == cold && self.active[cold].tool_reserved;
            let other = index != cold;
            b.grant(histories, now, age, reserve, other)
                .map(|rows| (index, rows))
        };
        if chosen != cold
            && self.active[cold].prefill_offset > 0
            && let Some(other) = grant_for(chosen)
        {
            return Some(other);
        }
        grant_for(cold)
    }

    // ---- run_mixed_batch ----
    fn run_mixed_batch(&mut self, cursor: &mut u32) {
        let cold0 = self.oldest_cold();
        let chosen0 = match self.choose_prefill(*cursor, true, cold0) {
            Some(c) => c,
            None => return,
        };
        let mut decodes = [0usize; MAX_SLOTS];
        let mut n_decode = 0usize;
        for i in 0..self.active_len {
            if i != chosen0
                && self.active[i].prefill_done
                && self.active[i].terminal.is_none()
            {
                decodes[n_decode] = i;
                n_decode += 1;
                if n_decode + 1 == HM_STEP_MAX_SLOTS || n_decode == MAX_SLOTS {
                    break;
                }
            }
        }
        if n_decode == 0 {
            return;
        }
        // sort_by_key((cohort,index)); cohort=0 all, indices already ascending.
        let cold = cold0.filter(|_| !self.active[chosen0].prefill_yoco);
        let mut chosen = chosen0;
        let chunk;
        if let Some(cold_idx) = cold {
            // Original H: begin_step before the grant attempt.
            if !self.cfg.new {
                for &i in &decodes[..n_decode] {
                    let step = self.next_step_id;
                    self.active[i].window.begin_step(step);
                }
            }
            let budget = MixedBudget {
                decode_ns: sat_mul(self.ema_decode_us, US),
                row_ns: sat_mul(self.ema_prefill_us, US),
                step_ns: sat_mul(self.cfg.step_budget_us, US),
                cap: self.cfg.max_chunk,
            };
            let now = self.now;
            let grant = self.adaptive_chunk(&decodes[..n_decode], cold_idx, chosen0, now, budget);
            let (g_chosen, g_chunk) = match grant {
                Some(v) => v,
                None => {
                    self.active[cold_idx].terminal = Some(Terminal {
                        kind: ResultKind::Rejected,
                        parked: false,
                        at: self.now,
                        reason: "mixed prefill cannot meet decode or progress deadline",
                    });
                    return;
                }
            };
            chosen = g_chosen;
            chunk = g_chunk;
        } else {
            let remaining = self.active[chosen].total.saturating_sub(self.active[chosen].prefill_offset);
            let ring_cap = RING_TOKENS.saturating_sub(n_decode).max(1);
            let cap = self
                .mixed_chunk_for_budget(remaining.min(ring_cap))
                .min(self.active[chosen].prefill_chunk.max(1));
            chunk = remaining.min(cap).max(1);
        }
        let seq_id = self.active[chosen].seq_id;
        *cursor = seq_id.wrapping_add(1).max(1);
        self.active[chosen].prefill_mixed = true;
        let total = self.active[chosen].total;
        let offset = self.active[chosen].prefill_offset;
        let last = offset + chunk == total;
        if self.peek_step_id().is_err() {
            let reason = "engine step id space exhausted";
            for &i in &decodes[..n_decode] {
                self.active[i].terminal = Some(Terminal {
                    kind: ResultKind::Rejected,
                    parked: false,
                    at: self.now,
                    reason,
                });
            }
            self.active[chosen].terminal = Some(Terminal {
                kind: ResultKind::Rejected,
                parked: false,
                at: self.now,
                reason,
            });
            return;
        }
        let mut slots = [StepSlot::default(); MAX_SLOTS];
        let mut n_slots = 1usize;
        slots[0] = StepSlot {
            kind: SlotKind::Prefill {
                chunk: chunk as u16,
                last,
            },
            rid: self.active[chosen].rid,
            seq_id,
            pos: self.active[chosen].prefix_tokens.wrapping_add(offset) as u32,
        };
        for k in 0..n_decode {
            let idx = decodes[k];
            slots[n_slots] = StepSlot {
                kind: SlotKind::Decode,
                rid: self.active[idx].rid,
                seq_id: self.active[idx].seq_id,
                pos: self.active[idx].last_pos,
            };
            n_slots += 1;
        }
        let mut staged: [PendingCancel; MAX_PEND] = [PendingCancel {
            rid: 0,
            seq_id: 0,
            pos: 0,
            result: Terminal::none(),
        }; MAX_PEND];
        let staged_n;
        let room = HM_STEP_MAX_SLOTS
            .saturating_sub(n_slots)
            .min(MAX_SLOTS.saturating_sub(n_slots));
        let take = room.min(self.pending_len);
        for i in 0..take {
            staged[i] = self.pending[i];
        }
        staged_n = take;
        for i in take..self.pending_len {
            self.pending[i - take] = self.pending[i];
        }
        self.pending_len -= take;
        for i in 0..take {
            slots[n_slots] = StepSlot {
                kind: SlotKind::Cancel,
                rid: staged[i].rid,
                seq_id: staged[i].seq_id,
                pos: staged[i].pos,
            };
            n_slots += 1;
        }
        let duration_us = self.mixed_step_duration_us(chunk, n_decode);
        let mut outcomes = [SlotOutcome::default(); MAX_SLOTS];
        self.engine_step(
            3,
            &slots[..n_slots],
            &mut outcomes[..n_slots],
            StepTiming::MixedPrefill {
                tokens: chunk,
                adaptive: cold.is_some(),
            },
            sat_mul(duration_us, US),
        );
        for item in &staged[..staged_n] {
            self.complete_pending_item(*item);
        }
        let mut on_time = true;
        if let Some(cold_idx) = cold {
            let now = self.now;
            on_time = sat_sub(now, self.active[cold_idx].progress_at) <= MIXED_GAP;
            self.active[chosen].progress_at = now;
            if chosen != cold_idx {
                self.active[cold_idx].tool_reserved = false;
            }
        }
        self.active[chosen].prefill_offset = offset + chunk;
        if last {
            self.active[chosen].prefill_done = true;
            self.active[chosen].prefill_yoco = false;
        }
        self.apply_track(chosen, &outcomes[0], false);
        if self.cfg.new
            && self.active[chosen].terminal.is_none()
            && outcomes[0].step_count > 0
        {
            let at = self.now;
            let cnt = outcomes[0].step_count;
            let _ = self.active[chosen].window.record(at, cnt);
        }
        for k in 0..n_decode {
            let idx = decodes[k];
            let oc = outcomes[1 + k];
            self.apply_track(idx, &oc, true);
            if cold.is_some() && self.active[idx].terminal.is_none() {
                let at = self.now;
                on_time &= self.active[idx].window.record(at, oc.step_count);
            } else if self.cfg.new
                && self.active[idx].terminal.is_none()
                && oc.step_count > 0
            {
                let at = self.now;
                let _ = self.active[idx].window.record(at, oc.step_count);
            }
        }
        if let Some(cold_idx) = cold
            && !on_time
            && !matches!(self.active[cold_idx].terminal, Some(Terminal { kind: ResultKind::Rejected, .. }))
        {
            self.active[cold_idx].terminal = Some(Terminal {
                kind: ResultKind::Rejected,
                parked: false,
                at: self.now,
                reason: "mixed prefill exceeded decode or progress deadline",
            });
        }
    }

    // ---- parked/session/terminal handling ----
    fn expire_parked(&mut self) {
        let ttl = self.cfg.session_ttl;
        let mut kept = 0usize;
        let n = self.parked_len;
        let mut entries = [ParkedSeq {
            key: 0,
            rid: 0,
            user: 0,
            seq_id: 0,
            last_pos: 0,
            total_len: 0,
            emitted_total: 0,
            parked_at: 0,
        }; MAX_PARKED];
        entries[..n].copy_from_slice(&self.parked[..n]);
        for e in &entries[..n] {
            if sat_sub(self.now, e.parked_at) >= ttl {
                self.push_orphan(e.seq_id, e.last_pos);
            } else {
                self.parked[kept] = *e;
                kept += 1;
            }
        }
        self.parked_len = kept;
    }

    fn purge_parked_user(&mut self, user: u32) -> u32 {
        let mut removed = 0u32;
        let mut kept = 0usize;
        for i in 0..self.parked_len {
            let e = self.parked[i];
            if e.user == user {
                self.push_orphan(e.seq_id, e.last_pos);
                removed += 1;
            } else {
                self.parked[kept] = e;
                kept += 1;
            }
        }
        self.parked_len = kept;
        removed
    }

    fn drain_queued_user(&mut self, user: u32) -> u32 {
        let mut removed = 0u32;
        let mut kept = 0usize;
        let n = self.queue_len;
        let mut q = [0u32; MAX_RIDS];
        q[..n].copy_from_slice(&self.queue[..n]);
        for &rid in &q[..n] {
            let idx = self.rid_index(rid);
            if self.reqs[idx].user == user {
                self.set_complete(rid, ResultKind::Cancelled, false, "Cancelled");
                removed += 1;
            } else {
                self.queue[kept] = rid;
                kept += 1;
            }
        }
        self.queue_len = kept;
        removed
    }

    fn cancel_active_user(&mut self, user: u32) -> u32 {
        let mut canceled = 0u32;
        let mut kept: [ActiveSeq; MAX_RIDS] = std::array::from_fn(|_| ActiveSeq::default());
        let mut kept_n = 0usize;
        let n = self.active_len;
        let mut old: [ActiveSeq; MAX_RIDS] = std::array::from_fn(|_| ActiveSeq::default());
        for i in 0..n {
            old[i] = std::mem::take(&mut self.active[i]);
        }
        for mut seq in old[..n].iter().cloned() {
            if seq.user != user {
                kept[kept_n] = seq;
                kept_n += 1;
                continue;
            }
            canceled += 1;
            let terminal_result = seq.terminal.take();
            let kind = match terminal_result {
                Some(t) if t.kind == ResultKind::OkLength && seq.terminal_seq != 0 => t,
                Some(t) if t.kind == ResultKind::OkStop && seq.terminal_seq != 0 => t,
                _ => Terminal {
                    kind: ResultKind::Cancelled,
                    parked: false,
                    at: self.now,
                    reason: "Cancelled",
                },
            };
            let rid = seq.rid;
            if seq.touched_engine {
                self.push_pending(PendingCancel {
                    rid,
                    seq_id: seq.seq_id,
                    pos: seq.last_pos,
                    result: kind,
                });
            } else {
                self.set_complete(rid, kind.kind, false, kind.reason);
            }
        }
        for i in 0..kept_n {
            self.active[i] = std::mem::take(&mut kept[i]);
        }
        self.active_len = kept_n;
        canceled
    }

    fn park_seq(&mut self, seq: ActiveSeq, result: Terminal) {
        let key = match seq.session_key {
            Some(k) => k,
            None => {
                self.set_complete(seq.rid, result.kind, false, result.reason);
                return;
            }
        };
        let total_len = seq.input_len.saturating_add(seq.count as usize);
        let emitted_total = seq.emitted_base.saturating_add(seq.count);
        let last_pos = seq.last_pos;
        let seq_id = seq.seq_id;
        let rid = seq.rid;
        let user = seq.user;
        self.set_complete(rid, result.kind, true, result.reason);
        // Replace an existing parked entry with the same key.
        let mut kept = 0usize;
        for i in 0..self.parked_len {
            let e = self.parked[i];
            if e.key == key {
                self.push_orphan(e.seq_id, e.last_pos);
            } else {
                self.parked[kept] = e;
                kept += 1;
            }
        }
        self.parked_len = kept;
        self.expire_parked();
        while self.parked_len >= self.cfg.session_max_parked {
            // Evict least recently used (parked_at).
            let mut oldest = 0usize;
            for i in 1..self.parked_len {
                if self.parked[i].parked_at < self.parked[oldest].parked_at {
                    oldest = i;
                }
            }
            let e = self.parked[oldest];
            self.push_orphan(e.seq_id, e.last_pos);
            for i in oldest + 1..self.parked_len {
                self.parked[i - 1] = self.parked[i];
            }
            self.parked_len -= 1;
        }
        self.parked[self.parked_len] = ParkedSeq {
            key,
            rid,
            user,
            seq_id,
            last_pos,
            total_len,
            emitted_total,
            parked_at: self.now,
        };
        self.parked_len += 1;
    }

    fn drain_terminals(&mut self) {
        let mut i = 0usize;
        loop {
            if i >= self.active_len {
                break;
            }
            if self.active[i].terminal.is_none() {
                i += 1;
                continue;
            }
            // H swap_remove(index)
            let last = self.active_len - 1;
            let seq = std::mem::replace(&mut self.active[i], ActiveSeq::default());
            if i != last {
                self.active[i] = std::mem::replace(&mut self.active[last], ActiveSeq::default());
            }
            self.active_len -= 1;
            let result = seq.terminal.clone().unwrap();
            let should_park = !self.broken
                && seq.touched_engine
                && seq.park_on_finish
                && seq.session_key.is_some();
            if result.kind != ResultKind::Rejected && should_park {
                self.park_seq(seq, result);
                continue;
            }
            if seq.touched_engine && !self.broken {
                self.push_pending(PendingCancel {
                    rid: seq.rid,
                    seq_id: seq.seq_id,
                    pos: seq.last_pos,
                    result,
                });
            } else {
                self.set_complete(seq.rid, result.kind, false, result.reason);
            }
        }
    }

    fn parked_matches(&self, e: &ParkedSeq, req: &ReqSpec) -> bool {
        !req.resume_mismatch
            && req.session_key == Some(e.key)
            && req.user == e.user
            && req.prompt_len >= e.total_len
            && e.total_len > 0
    }

    fn admit_pending(&mut self) {
        self.expire_parked();
        loop {
            if self.active_len >= self.cfg.max_batch_seqs {
                break;
            }
            if self.broken || self.pending_len > 0 {
                break;
            }
            if self.queue_len == 0 {
                break;
            }
            let yoco_busy = self.active_has_yoco();
            if yoco_busy {
                break;
            }
            // pop_matching FIFO; live-prefix deferral disabled.
            let rid = self.queue[0];
            for i in 1..self.queue_len {
                self.queue[i - 1] = self.queue[i];
            }
            self.queue_len -= 1;
            let req = self.reqs[self.rid_index(rid)];
            if req.cancel_at.is_some_and(|t| self.now >= t) {
                self.set_complete(req.rid, ResultKind::Cancelled, false, "Cancelled");
                continue;
            }
            let progress_at = req.lease_admitted_at;
            let mut resumed_seq_id: Option<u32> = None;
            let mut matched_prefix: Option<usize> = None;
            let mut emitted_base = 0u64;
            if let Some(key) = req.session_key {
                // find and remove parked key
                let mut pos_opt = None;
                for i in 0..self.parked_len {
                    if self.parked[i].key == key {
                        pos_opt = Some(i);
                        break;
                    }
                }
                if let Some(pi) = pos_opt {
                    let e = self.parked[pi];
                    for i in pi + 1..self.parked_len {
                        self.parked[i - 1] = self.parked[i];
                    }
                    self.parked_len -= 1;
                    if self.parked_matches(&e, &req) {
                        resumed_seq_id = Some(e.seq_id);
                        matched_prefix = Some(e.total_len);
                        emitted_base = e.emitted_total;
                    } else {
                        self.push_orphan(e.seq_id, e.last_pos);
                        // if broken, complete Unavailable (broken false here)
                    }
                }
            }
            let resumed = resumed_seq_id.is_some();
            let seq_id = match resumed_seq_id {
                Some(id) => id,
                None => {
                    let id = self.next_seq_id;
                    self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);
                    id
                }
            };
            let input_len = req.prompt_len;
            let gen_start = input_len as u32;
            let (prefix_tokens, total) = match matched_prefix {
                Some(p) => (p, input_len.saturating_sub(p)),
                None => (0, input_len),
            };
            let last_token_id = 0u32;
            let last_pos = if resumed {
                (prefix_tokens + 0).saturating_sub(1) as u32
            } else {
                (gen_start as usize).saturating_sub(1) as u32
            };
            let seq = ActiveSeq {
                rid: req.rid,
                user: req.user,
                seq_id,
                window: DecodeWindow::empty(self.cfg.new),
                progress_at,
                tool_reserved: true,
                input_len,
                prefix_tokens,
                total,
                gen_start,
                max_tokens: req.max_tokens,
                prefill_offset: 0,
                prefill_done: false,
                prefill_mixed: false,
                prefill_yoco: false,
                resumed,
                last_token_id,
                last_pos,
                next_index: 0,
                count: 0,
                emitted_base,
                touched_engine: resumed,
                terminal: None,
                terminal_seq: 0,
                session_key: req.session_key,
                park_on_finish: req.park_on_finish,
                prefill_chunk: req.prefill_chunk,
            };
            let ridx = self.rid_index(req.rid);
            self.admit_seen[ridx] = true;
            self.admit_progress[ridx] = progress_at;
            self.admit_window_len[ridx] = 0; // fresh DecodeWindow at admission
            self.admit_seq_id[ridx] = seq_id;
            self.admit_resumed[ridx] = resumed;
            self.admit_prefix[ridx] = prefix_tokens;
            assert!(self.active_len < MAX_RIDS);
            self.active[self.active_len] = seq;
            self.active_len += 1;
        }
    }

    fn purge_user(&mut self, user: u32) -> u32 {
        let mut removed = self.purge_parked_user(user);
        removed += self.drain_queued_user(user);
        removed += self.cancel_active_user(user);
        let _ = self.execute_pending_cancels();
        let n = self.orphan_len;
        let mut items = [(0u32, 0u32); MAX_ORPHANS];
        items[..n].copy_from_slice(&self.orphans[..n]);
        self.orphan_len = 0;
        if n > 0 {
            if self.send_cancel_only_now(&items[..n]).is_err() {
                for &it in &items[..n] {
                    if self.orphan_len < MAX_ORPHANS {
                        self.orphans[self.orphan_len] = it;
                        self.orphan_len += 1;
                    }
                }
                self.broken = true;
            }
        }
        removed += self.drain_queued_user(user);
        self.purged += removed;
        removed
    }

    fn fail_everything(&mut self, kind: ResultKind, reason: &'static str) {
        for i in 0..self.active_len {
            let rid = self.active[i].rid;
            self.set_complete(rid, kind, false, reason);
        }
        self.active_len = 0;
        self.fail_pending(kind, reason);
        self.parked_len = 0;
        self.orphan_len = 0;
        // queue jobs also fail
        let n = self.queue_len;
        let mut q = [0u32; MAX_RIDS];
        q[..n].copy_from_slice(&self.queue[..n]);
        self.queue_len = 0;
        for &rid in &q[..n] {
            self.set_complete(rid, kind, false, reason);
        }
        // Not-yet-arrived jobs do not exist in the queue yet; at shutdown the
        // backend queue is closed, so H's fail path covers already queued jobs.
        for i in 0..self.n_reqs {
            if self.results[i].kind == ResultKind::None && self.reqs[i].arrive_at <= self.now {
                self.results[i] = Terminal {
                    kind,
                    parked: false,
                    at: self.now,
                    reason,
                };
            }
        }
    }

    fn next_external_time(&self) -> Option<u64> {
        let mut next: Option<u64> = None;
        let mut consider = |t: u64| {
            if t >= self.now && next.is_none_or(|n| t < n) {
                next = Some(t);
            }
        };
        for i in 0..self.n_reqs {
            if !self.arrived[i] && self.reqs[i].arrive_at >= self.now {
                consider(self.reqs[i].arrive_at);
            }
        }
        for &(t, _) in self.cfg.purge_events {
            if t >= self.now {
                consider(t);
            }
        }
        for i in 0..self.n_reqs {
            if let Some(t) = self.reqs[i].cancel_at {
                if t >= self.now {
                    consider(t);
                }
            }
        }
        if let Some(t) = self.cfg.shutdown_at {
            if t >= self.now {
                consider(t);
            }
        }
        for i in 0..self.parked_len {
            let t = sat_add(self.parked[i].parked_at, self.cfg.session_ttl);
            if t >= self.now {
                consider(t);
            }
        }
        next
    }

    fn any_work(&self) -> bool {
        if self.active_len > 0 || self.pending_len > 0 || self.parked_len > 0 || self.queue_len > 0 {
            return true;
        }
        for i in 0..self.n_reqs {
            if !self.arrived[i] {
                return true;
            }
            if self.results[i].kind == ResultKind::None && self.reqs[i].arrive_at > self.now {
                return true;
            }
        }
        if self.cfg.shutdown_at.is_some_and(|t| t > self.now) {
            return true;
        }
        for &(t, _) in self.cfg.purge_events {
            if t > self.now {
                return true;
            }
        }
        for i in 0..self.n_reqs {
            if self.reqs[i].cancel_at.is_some_and(|t| t > self.now) {
                return true;
            }
        }
        false
    }

    fn ingest_arrivals(&mut self) {
        // Deliver all not-yet-arrived requests with arrive_at <= now in
        // (arrival order, rid) order. Queue capacity = MAX_RIDS; also allow
        // requests already being admitted.
        loop {
            let mut pick: Option<usize> = None;
            for i in 0..self.n_reqs {
                if !self.arrived[i] && self.reqs[i].arrive_at <= self.now {
                    match pick {
                        None => pick = Some(i),
                        Some(p) => {
                            if (self.reqs[i].arrive_at, self.reqs[i].rid)
                                < (self.reqs[p].arrive_at, self.reqs[p].rid)
                            {
                                pick = Some(i);
                            }
                        }
                    }
                }
            }
            let Some(i) = pick else { break };
            self.arrived[i] = true;
            assert!(self.queue_len < MAX_RIDS);
            self.queue[self.queue_len] = self.reqs[i].rid;
            self.queue_len += 1;
        }
    }

    fn set_cancellations(&mut self) {
        for i in 0..self.active_len {
            if self.active[i].terminal.is_none()
                && let Some(t) = self.reqs[self.rid_index(self.active[i].rid)].cancel_at
                && self.now >= t
            {
                self.active[i].terminal = Some(Terminal {
                    kind: ResultKind::Cancelled,
                    parked: false,
                    at: self.now,
                    reason: "Cancelled",
                });
            }
        }
    }

    fn run(&mut self) {
        let mut cursor: u32 = 1;
        let mut purge_done = [false; 16];
        let mut guard = 0u64;
        loop {
            guard += 1;
            assert!(guard < 2_000_000, "worker loop did not terminate");
            // If idle, advance to the next external event; otherwise events
            // that arrived during the previous step are ingested at loop top.
            if self.active_len == 0 && self.pending_len == 0 && self.queue_len == 0 {
                if let Some(t) = self.next_external_time() {
                    if t > self.now {
                        self.now = t;
                    }
                } else if self.parked_len > 0 {
                    // No external events; wait for TTL expiry.
                    let mut earliest = u64::MAX;
                    for i in 0..self.parked_len {
                        earliest = earliest.min(sat_add(
                            self.parked[i].parked_at,
                            self.cfg.session_ttl,
                        ));
                    }
                    if earliest > self.now {
                        self.now = earliest;
                    }
                } else if !self.any_work() {
                    self.finished = true;
                    break;
                }
            }
            self.ingest_arrivals();
            // 1. controls (PurgeUser) with time <= now, in event order
            for (idx, &(t, user)) in self.cfg.purge_events.iter().enumerate() {
                if !purge_done[idx] && t <= self.now {
                    purge_done[idx] = true;
                    self.purge_user(user);
                }
            }
            // 2. orphan cancels from previous loop top (before expiry here)
            if self.flush_orphans().is_err() {
                // broken path: H fails everything next check
            }
            // 3. expire parked (orphans flush at next loop top)
            self.expire_parked();
            // 4. queue closed (shutdown)
            if let Some(t) = self.cfg.shutdown_at
                && self.now >= t
            {
                self.fail_everything(ResultKind::Unavailable, "Unavailable");
                self.finished = true;
                break;
            }
            // 5. broken
            if self.broken {
                self.fail_everything(ResultKind::Unavailable, "Unavailable");
                self.finished = true;
                break;
            }
            // 6. cancel flags
            self.set_cancellations();
            // 7. drain terminals
            self.drain_terminals();
            // 8. admit
            if self.active_len < self.cfg.max_batch_seqs && self.pending_len == 0 {
                self.admit_pending();
                if self.broken {
                    continue;
                }
            }
            // 9. empty active: execute cancels or wait
            if self.active_len == 0 {
                if self.pending_len > 0 {
                    let _ = self.execute_pending_cancels();
                    continue;
                }
                if !self.any_work() {
                    self.finished = true;
                    break;
                }
                continue;
            }
            // 10. dispatch
            let has_decode = self.active_has_decode();
            let has_prefill = self.active_has_prefill();
            if has_decode && has_prefill {
                self.run_mixed_batch(&mut cursor);
            } else if has_decode {
                self.run_decode_batch();
            } else {
                self.run_prefill_batch(&mut cursor);
            }
        }
    }
}

fn run_world(cfg: WorkerCfg, reqs: &[ReqSpec]) -> World {
    let mut w = World::new(cfg, reqs);
    w.run();
    w
}

// ---------------------------------------------------------------------------
// Independent rolling-window audit over emitted token timestamps.
// Half-open complete windows [s, s+W) inside [dstart, dend]. Candidate starts
// are dstart and 1 ns after every distinct token time t (the right limit
// (t, t+W], exact for integer-nanosecond timestamps), i.e. the window-c repair.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Audit {
    complete: usize,
    min_count: u64,
    violations: usize,
    max_gap: u64,
    total: usize,
    active_span: u64,
    rate_ok: bool,
}

fn audit_times(times: &[u64], dstart: u64, dend: u64) -> Audit {
    let total = times.len();
    let mut max_gap = 0u64;
    for i in 1..total {
        let gap = sat_sub(times[i], times[i - 1]);
        if gap > max_gap {
            max_gap = gap;
        }
    }
    let mut complete = 0usize;
    let mut min_count = u64::MAX;
    let mut violations = 0usize;
    if total > 0 && dend >= sat_add(dstart, WINDOW) {
        let mut eval = |s: u64| {
            if s < dstart || sat_add(s, WINDOW) > dend {
                return;
            }
            let end = sat_add(s, WINDOW);
            let mut cnt = 0u64;
            for &t in times {
                if t >= s && t < end {
                    cnt += 1;
                }
            }
            complete += 1;
            if cnt < min_count {
                min_count = cnt;
            }
            if cnt < FLOOR as u64 {
                violations += 1;
            }
        };
        eval(dstart);
        if dend >= WINDOW {
            eval(sat_sub(dend, WINDOW));
        }
        for i in 0..total {
            // distinct t right-limit candidate
            if i + 1 < total && times[i + 1] == times[i] {
                continue;
            }
            let t = times[i];
            if t < dstart {
                continue;
            }
            let s = sat_add(t, 1);
            if sat_add(s, WINDOW) > dend {
                continue;
            }
            eval(s);
        }
    }
    let active_span = if total >= 2 {
        sat_sub(times[total - 1], times[0])
    } else {
        0
    };
    let rate_ok = if total <= 1 {
        true
    } else if active_span == 0 {
        false
    } else {
        // >= 40 tokens/s over the emitted span: (total-1)*1e9 / span >= 40
        (total as u64 - 1) as u128 * 1_000_000_000u128 >= 40u128 * active_span as u128
    };
    Audit {
        complete,
        min_count: if min_count == u64::MAX { 0 } else { min_count },
        violations,
        max_gap,
        total,
        active_span,
        rate_ok,
    }
}

fn audit_world(w: &World, rid: u32, client: bool) -> Audit {
    let idx = w.rid_index(rid);
    let n = if client {
        w.client_count[idx]
    } else {
        w.emit_count[idx]
    };
    let arr = if client {
        &w.client_times[idx]
    } else {
        &w.engine_times[idx]
    };
    let times = &arr[..n];
    let dstart = if n > 0 { times[0] } else { 0 };
    let dend = if w.results[idx].kind != ResultKind::None {
        w.results[idx].at
    } else if n > 0 {
        times[n - 1]
    } else {
        w.now
    };
    audit_times(times, dstart, dend)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn anchors_from_h_scheduler_tests() {
    let ms = MS;
    let us = US;
    // adaptive_deadlines_include_ties_and_future_replacements
    let start = 1_000 * ms;
    for new in [false, true] {
        let mut w = DecodeWindow::empty(new);
        w.record(start, 2);
        w.record(start + 9_900 * ms, 398);
        let now = start + 9_940 * ms;
        assert_eq!(w.slack(now, 16 * ms, 24 * ms, false), 20 * ms, "new={new}");
        assert_eq!(
            w.slack(now + 1, 16 * ms, 24 * ms, false),
            20 * ms - 1,
            "new={new}"
        );
        w.record(now, 1);
        assert_eq!(w.slack(now, 16 * ms, 24 * ms, false), 60 * ms, "new={new}");
        w.record(now, u64::MAX);
        assert_eq!(w.slack(now, 16 * ms, 24 * ms, false), 250 * ms, "new={new}");
        assert_eq!(
            w.slack(now + 251 * ms, 16 * ms, 24 * ms, false),
            0,
            "new={new}"
        );
    }
    // adaptive_detects_late_replacement_even_after_a_burst
    let at = 1_000 * ms;
    for late in [false, true] {
        let mut h = DecodeWindow::empty(false);
        h.record(at, 1);
        h.record(at + 9_990 * ms, 399);
        let got = h.record(at + 10_000 * ms + u64::from(late), 2);
        assert_eq!(got, !late);
    }
    // adaptive_grant_obeys_slowest_stream_and_cold_deadline
    for new in [false, true] {
        let start = 1_000 * ms;
        let now = start + 9_975 * ms;
        let mut slow = DecodeWindow::empty(new);
        slow.record(start, 1);
        slow.record(now, 399);
        let mut fast = DecodeWindow::empty(new);
        fast.record(now, 400);
        let budget = MixedBudget {
            decode_ns: 10 * ms,
            row_ns: 250 * us,
            step_ns: 250 * ms,
            cap: 512,
        };
        assert_eq!(
            budget.grant(&[&fast, &slow], now, 0, false, false),
            Some(50),
            "new={new}"
        );
        assert_eq!(
            budget.grant(&[&fast, &slow], now, 225 * ms, false, false),
            Some(50),
            "new={new}"
        );
        assert_eq!(
            budget.grant(&[&fast, &slow], now, 236 * ms, false, false),
            None,
            "new={new}"
        );
        assert_eq!(
            budget.grant(&[&fast, &slow], now, 225 * ms, false, true),
            None,
            "new={new}"
        );
        assert_eq!(
            budget.grant(&[&fast; 8], now, 0, true, false),
            Some(376),
            "new={new}"
        );
        assert_eq!(
            budget.grant(&[&fast; 2], now, 0, false, false),
            Some(512),
            "new={new}"
        );
        assert_eq!(
            budget.grant(&[].as_slice(), now, 0, false, false),
            None,
            "new={new}"
        );
        // overflow rejects
        let big = MixedBudget {
            decode_ns: 10 * ms,
            row_ns: 250 * us,
            step_ns: 250 * ms,
            cap: usize::MAX,
        };
        for row in [0u64, u64::MAX] {
            let b = MixedBudget { row_ns: row, ..big };
            assert_eq!(b.grant(&[&slow; 2], now, 0, true, false), None);
        }
        for decode in [44 * ms, u64::MAX] {
            let b = MixedBudget { decode_ns: decode, ..big };
            assert_eq!(b.grant(&[&slow; 2], now, 0, true, false), None);
        }
        assert_eq!(
            MixedBudget { cap: 0, ..big }.grant(&[&slow; 2], now, 0, true, false),
            None
        );
    }
    // cold-v2 warm_age grid against an empty window (adaptive_chunk helper).
    let anchor = 10_000 * ms;
    for (age, expected) in [
        (0u64, Some(51usize)),
        (225_000_000u64, Some(51)),
        (225_000_001, Some(50)),
        (233_750_000, Some(16)),
        (233_750_001, None),
        (250_000_000, None),
    ] {
        for new in [false, true] {
            let budget = MixedBudget {
                decode_ns: 10_000 * us,
                row_ns: 250 * us,
                step_ns: DEFAULT_STEP_BUDGET_US * us,
                cap: 512,
            };
            let w = DecodeWindow::empty(new);
            let mut cold = ActiveSeq::default();
            cold.progress_at = anchor;
            cold.total = COLD_PREFILL;
            cold.prefill_chunk = 512;
            let mut ww = World::new(WorkerCfg { new, ..WorkerCfg::default() }, &[]);
            ww.active[0] = cold;
            ww.active_len = 1;
            ww.active[1] = ActiveSeq::default();
            ww.active[1].window = w; // unused placeholder
            let got = ww.adaptive_chunk(&[0], 0, 0, anchor + age, budget).map(|x| x.1);
            assert_eq!(got, expected, "age={age} new={new}");
        }
    }
    for row in [10u64, 250, 1390] {
        let budget = MixedBudget {
            decode_ns: 70_400 * us,
            row_ns: row * us,
            step_ns: DEFAULT_STEP_BUDGET_US * us,
            cap: 512,
        };
        let w = DecodeWindow::empty(false);
        assert_eq!(budget.grant(&[&w], anchor, 0, false, false), None);
    }
}

#[test]
fn record_duplicate_right_limit_and_audit() {
    let ms = MS;
    // d155 direct duplicate-boundary fixture: 400 tokens with duplicate oldest
    // at t=0, then 1 token at exactly W. Original accepts; right-limit (0,W]
    // and half-open [1ns, W+1ns) both have 399.
    let mut orig = DecodeWindow::empty(false);
    let mut neww = DecodeWindow::empty(true);
    let t0 = 0u64;
    orig.record(t0, 2);
    neww.record(t0, 2);
    for i in 1..=49u64 {
        let t = i * 200 * ms;
        orig.record(t, 8);
        neww.record(t, 8);
    }
    orig.record(9_950 * ms, 6);
    neww.record(9_950 * ms, 6);
    let got_orig = orig.record(10_000 * ms, 1);
    let got_new = neww.record(10_000 * ms, 1);
    assert!(got_orig, "original accepts boundary duplicate");
    assert!(!got_new, "new rejects duplicate/right-limit boundary");
    // Stream audit catches 399 in right-limit (0, 10000ms].
    let mut stream = [0u64; 402];
    let mut n = 0usize;
    stream[n] = 0; n += 1;
    stream[n] = 0; n += 1;
    for i in 1..=49u64 {
        for _ in 0..8 {
            stream[n] = i * 200 * ms;
            n += 1;
        }
    }
    for _ in 0..6 {
        stream[n] = 9_950 * ms;
        n += 1;
    }
    stream[n] = 10_000 * ms;
    n += 1;
    // Decode continues past the boundary (another complete window opens).
    let a = audit_times(&stream[..n], 0, 10_001 * ms);
    assert!(a.violations > 0);
    assert_eq!(a.min_count, 399);
    // With 2 tokens at the boundary, the oldest duplicates drain and both
    // window checks pass; new record() accepts.
    let mut new2 = DecodeWindow::empty(true);
    new2.record(t0, 2);
    for i in 1..=49u64 {
        new2.record(i * 200 * ms, 8);
    }
    new2.record(9_950 * ms, 6);
    assert!(new2.record(10_000 * ms, 2));
    let mut stream2 = [0u64; 402];
    // stream2 = 2@0 + 392 + 6 + 2@10000 = 402 tokens
    let mut m = 0usize;
    stream2[m] = 0; m += 1;
    stream2[m] = 0; m += 1;
    for i in 1..=49u64 {
        for _ in 0..8 {
            stream2[m] = i * 200 * ms;
            m += 1;
        }
    }
    for _ in 0..6 {
        stream2[m] = 9_950 * ms;
        m += 1;
    }
    stream2[m] = 10_000 * ms;
    m += 1;
    stream2[m] = 10_000 * ms;
    m += 1;
    let a2 = audit_times(&stream2[..m], 0, 10_001 * ms);
    assert_eq!(a2.violations, 0);
    assert_eq!(a2.min_count, 400);
    // window-c audit anchors (repaired audit)
    let q = 25 * ms;
    let mut ev = [0u64; 410];
    for i in 0..401 {
        ev[i] = q * i as u64;
    }
    let check = |slice: &[u64], start: u64, end: u64, expect_min: u64| {
        let a = audit_times(slice, start, end);
        assert_eq!(a.min_count, expect_min);
    };
    check(&ev[..400], 0, 10_000 * ms, 400);
    check(&ev[..399], 0, 10_000 * ms, 399); // early stop / right limit at 1ns
    check(&ev[..401], 0, 10_000 * ms, 400);
}

#[test]
fn record_retains_debt_across_non_delivery_steps() {
    let ms = MS;
    // Original clears on non-consecutive step; new retains.
    for new in [false, true] {
        let mut w = DecodeWindow::empty(new);
        w.begin_step(1);
        let t0 = 1_000 * ms;
        assert!(w.record(t0, 400));
        w.begin_step(2);
        assert_eq!(w.slack(t0, 16 * ms, 0, false), 250 * ms, "new={new}");
        w.begin_step(4); // step 3 was a cancel/control non-delivery step
        if new {
            // Full history retained: 400 tokens just delivered -> MIXED_GAP.
            assert_eq!(w.slack(t0, 16 * ms, 0, false), 250 * ms);
        } else {
            // Original clears even a full ring to warmup pace.
            assert_eq!(w.slack(t0, 16 * ms, 0, false), 25 * ms);
        }
    }
    // Original clears even when a cancel step consumes time; new retains and
    // catches up for the first-400 window.
    let mut orig = DecodeWindow::empty(false);
    let mut neww = DecodeWindow::empty(true);
    let start = 20 * ms;
    orig.begin_step(1);
    neww.begin_step(1);
    orig.record(start, 1);
    neww.record(start, 1);
    let mut t = start;
    for step in 2..=41u64 {
        t += 25 * ms;
        orig.begin_step(step);
        neww.begin_step(step);
        orig.record(t, 1);
        neww.record(t, 1);
    }
    // cancel-only engine step consumes step id 42 at time t+25ms
    t += 25 * ms;
    orig.begin_step(43);
    neww.begin_step(43);
    let lim_orig = orig.slack(t, 16 * ms, 0, false);
    let lim_new = neww.slack(t, 16 * ms, 0, false);
    assert_eq!(lim_orig, 25 * ms, "original clears and paces fresh");
    assert_eq!(lim_new, 16 * ms, "new retains debt and can take min catch-up");
}

static PURGE_USER2_AT_1S: [(u64, u32); 1] = [(1_000 * MS, 2)];

fn s2_requests() -> [ReqSpec; 3] {
    let mut e = ReqSpec::basic(1, 2, 15, 1, 0);
    e.session_key = Some(0xE);
    e.park_on_finish = true;
    let d = ReqSpec::basic(2, 1, 15, 1000, 10 * MS);
    let a = ReqSpec::basic(3, 1, COLD_PREFILL, 1, 10 * MS);
    [e, d, a]
}

#[test]
fn s2_purge_parked_user_retains_decoder_debt() {
    let reqs = s2_requests();
    let mut orig = None;
    let mut neww = None;
    for new in [false, true] {
        let cfg = WorkerCfg {
            new,
            purge_events: &PURGE_USER2_AT_1S,
            ..WorkerCfg::default()
        };
        let w = run_world(cfg, &reqs);
        let eng = audit_world(&w, 2, false);
        let cli = audit_world(&w, 2, true);
        let r_e = w.results[w.rid_index(1)];
        let r_d = w.results[w.rid_index(2)];
        let r_a = w.results[w.rid_index(3)];
        assert_eq!(r_e.kind, ResultKind::OkLength, "new={new} E");
        assert!(r_e.parked, "new={new} E parked");
        assert_eq!(r_d.kind, ResultKind::OkLength, "new={new} D");
        assert_eq!(r_a.kind, ResultKind::Rejected, "new={new} A");
        assert_eq!(w.emit_count[1], 1000, "new={new} D tokens");
        assert_eq!(w.client_count[1], 1000);
        assert_eq!(w.emit_count[0], 1, "new={new} E token");
        assert_eq!(w.emit_count[2], 0, "new={new} A emitted none");
        assert_eq!(w.purged, 1, "parked E removed");
        assert_eq!(w.cancel_steps, 2, "new={new} purge cancel + D close cancel");
        assert!(eng.max_gap <= MIXED_GAP, "new={new} gap {} ", eng.max_gap);
        assert!(eng.rate_ok, "new={new} rate");
        assert!(cli.rate_ok, "new={new} client rate");
        assert_eq!(cli.violations, eng.violations, "zero client lag");
        if new {
            assert_eq!(eng.violations, 0, "new min={} complete={}", eng.min_count, eng.complete);
            assert!(eng.min_count >= FLOOR as u64);
            assert_eq!(cli.violations, 0);
            neww = Some((w, eng, cli));
        } else {
            assert!(eng.violations > 0, "original must show the 399 window");
            assert_eq!(eng.min_count, 399, "original sample min");
            orig = Some((w, eng, cli));
        }
    }
    let (wo, eo, co) = orig.unwrap();
    let (wn, en, cn) = neww.unwrap();
    assert!(co.violations > 0);
    assert!(cn.violations == 0);
    // Same step kinds and both reject A after admission; new retains debt so
    // its rejection can occur before the 10 s boundary while original cleared.
    assert!(eo.complete >= 1 && en.complete >= 1);
    assert!(wn.results[wn.rid_index(3)].at < wo.results[wo.rid_index(3)].at);
}

static PURGE_USER2_AT_1000MS: [(u64, u32); 1] = [(1_000 * MS, 2)];

#[test]
fn s2_ttl_expiry_retains_decoder_debt() {
    let reqs = s2_requests();
    let mut orig_bad = 0usize;
    let mut new_bad = 0usize;
    for new in [false, true] {
        let cfg = WorkerCfg {
            new,
            session_ttl: 1_000 * MS,
            ..WorkerCfg::default()
        };
        let w = run_world(cfg, &reqs);
        let eng = audit_world(&w, 2, false);
        let cli = audit_world(&w, 2, true);
        assert_eq!(w.results[w.rid_index(1)].kind, ResultKind::OkLength);
        assert!(w.results[w.rid_index(1)].parked);
        assert_eq!(w.results[w.rid_index(2)].kind, ResultKind::OkLength);
        assert_eq!(w.results[w.rid_index(3)].kind, ResultKind::Rejected);
        assert_eq!(w.emit_count[1], 1000);
        assert_eq!(w.emit_count[2], 0);
        assert!(w.step_log[..w.step_log_len].contains(&4));
        assert!(eng.max_gap <= MIXED_GAP);
        assert!(eng.rate_ok && cli.rate_ok);
        assert_eq!(cli.violations, eng.violations);
        if new {
            new_bad = eng.violations;
            assert_eq!(eng.violations, 0, "new min={} complete={}", eng.min_count, eng.complete);
            assert!(eng.min_count >= FLOOR as u64);
        } else {
            orig_bad = eng.violations;
            assert!(orig_bad > 0, "original TTL expiry must show violation");
            assert_eq!(eng.min_count, 399);
        }
    }
    assert_eq!(new_bad, 0);
    assert!(orig_bad > 0);
}

#[test]
fn active_foreign_purge_cancel_step_retains_debt() {
    let mut d = ReqSpec::basic(1, 1, 15, 1000, 0);
    d.lease_admitted_at = 0;
    let mut s = ReqSpec::basic(2, 2, 15, 1000, 0);
    s.lease_admitted_at = 0;
    let mut a = ReqSpec::basic(3, 1, COLD_PREFILL, 1, 26 * MS);
    a.lease_admitted_at = 26 * MS;
    let reqs = [d, s, a];
    let mut orig_bad = 0usize;
    let mut new_bad = 0usize;
    let mut orig_a_at = 0u64;
    let mut new_a_at = 0u64;
    for new in [false, true] {
        let cfg = WorkerCfg {
            new,
            purge_events: &PURGE_USER2_AT_1000MS,
            ..WorkerCfg::default()
        };
        let w = run_world(cfg, &reqs);
        let eng = audit_world(&w, 1, false);
        let cli = audit_world(&w, 1, true);
        let r_d = w.results[w.rid_index(1)];
        let r_s = w.results[w.rid_index(2)];
        let r_a = w.results[w.rid_index(3)];
        assert_eq!(r_d.kind, ResultKind::OkLength, "new={new} D {:?}", r_d);
        assert_eq!(r_s.kind, ResultKind::Cancelled, "new={new} S {:?}", r_s);
        assert_eq!(r_a.kind, ResultKind::Rejected, "new={new} A {:?}", r_a);
        assert_eq!(w.emit_count[w.rid_index(1)], 1000, "new={new} D tokens");
        assert_eq!(w.emit_count[w.rid_index(3)], 0, "new={new} A tokens");
        let si = w.rid_index(2);
        assert!(w.emit_count[si] > 0 && w.emit_count[si] < 1000, "new={new} S pre-cancel tokens");
        let s_last = w.engine_times[si][w.emit_count[si] - 1];
        assert!(s_last < r_s.at, "new={new} no S token after cancel step");
        assert!(w.purged >= 1);
        assert!(w.step_log[..w.step_log_len].contains(&4));
        assert!(eng.max_gap <= MIXED_GAP, "new={new} gap {}", eng.max_gap);
        assert!(eng.rate_ok && cli.rate_ok);
        assert_eq!(w.cancel_steps, 2, "new={new} purge cancel + D close cancel");
        if new {
            new_bad = eng.violations;
            new_a_at = r_a.at;
            assert_eq!(eng.violations, 0, "new min={} complete={}", eng.min_count, eng.complete);
            assert!(eng.min_count >= FLOOR as u64);
        } else {
            orig_bad = eng.violations;
            orig_a_at = r_a.at;
            assert!(eng.min_count >= FLOOR as u64);
        }
    }
    assert_eq!(new_bad, 0);
    let _ = orig_bad;
    // Retained debt tightens the mixed deadline: new rejects A earlier than
    // original (which cleared its window at the active purge cancel step).
    assert!(
        new_a_at < orig_a_at,
        "new={new_a_at} orig={orig_a_at}"
    );
}

#[test]
fn tool_resume_gets_fresh_window_and_new_lease_origin() {
    let mut e = ReqSpec::basic(1, 2, 15, 1, 0);
    e.session_key = Some(0xE);
    e.park_on_finish = true;
    let d = ReqSpec::basic(2, 1, 15, 1000, 10 * MS);
    let a = ReqSpec::basic(3, 1, COLD_PREFILL, 1, 10 * MS);
    // Second turn: 16-token parked prefix (15 prompt + 1 generated) + 15 suffix.
    let mut r = ReqSpec::basic(4, 2, 31, 20, 600 * MS);
    r.lease_admitted_at = 600 * MS;
    r.session_key = Some(0xE);
    r.park_on_finish = false;
    let reqs = [e, d, a, r];
    for new in [false, true] {
        let cfg = WorkerCfg { new, ..WorkerCfg::default() };
        let w = run_world(cfg, &reqs);
        let ei = w.rid_index(1);
        let di = w.rid_index(2);
        let ai = w.rid_index(3);
        let ri = w.rid_index(4);
        assert_eq!(w.results[ei].kind, ResultKind::OkLength);
        assert!(w.results[ei].parked);
        assert_eq!(w.results[di].kind, ResultKind::OkLength);
        assert!(
            matches!(w.results[ai].kind, ResultKind::Rejected | ResultKind::OkLength),
            "new={new} A terminal {:?}",
            w.results[ai]
        );
        if w.results[ai].kind == ResultKind::OkLength {
            assert_eq!(w.emit_count[ai], 1);
        }
        assert_eq!(w.results[ri].kind, ResultKind::OkLength);
        assert!(w.admit_seen[ri]);
        assert!(w.admit_resumed[ri], "new={new} resumed");
        assert_eq!(w.admit_prefix[ri], 16, "new={new} parked prefix length");
        assert_eq!(w.admit_seq_id[ri], w.admit_seq_id[ei], "new={new} seq reuse");
        assert_eq!(w.admit_progress[ri], 600 * MS, "new={new} new lease origin");
        assert_eq!(w.admit_window_len[ri], 0, "new={new} fresh window");
        assert_eq!(w.emit_count[ri], 20, "new={new} resumed turn tokens");
        assert!(
            w.engine_times[ri][0] >= 600 * MS,
            "new={new} no pre-pause token in resumed turn"
        );
        let er = audit_world(&w, 2, false);
        if new {
            assert_eq!(er.violations, 0, "new floor min={}", er.min_count);
            assert!(er.min_count >= FLOOR as u64);
        }
    }
}

#[test]
fn arrivals_mid_mixed_get_fresh_window_and_keep_decoder_debt() {
    let d = ReqSpec::basic(1, 1, 15, 1000, 0);
    let a = ReqSpec::basic(2, 1, COLD_PREFILL, 1, 10 * MS);
    let c = ReqSpec::basic(3, 3, 15, 1000, 300 * MS);
    let reqs = [d, a, c];
    for new in [false, true] {
        let cfg = WorkerCfg { new, ..WorkerCfg::default() };
        let w = run_world(cfg, &reqs);
        let di = w.rid_index(1);
        let ai = w.rid_index(2);
        let ci = w.rid_index(3);
        assert_eq!(w.results[di].kind, ResultKind::OkLength);
        assert_eq!(w.results[ai].kind, ResultKind::Rejected);
        assert_eq!(w.results[ci].kind, ResultKind::OkLength);
        assert_eq!(w.emit_count[di], 1000);
        assert_eq!(w.emit_count[ci], 1000);
        assert!(w.admit_seen[ci]);
        assert_eq!(w.admit_progress[ci], 300 * MS);
        assert_eq!(w.admit_window_len[ci], 0);
        assert!(w.engine_times[ci][0] >= 300 * MS);
        assert!(!w.admit_resumed[ci]);
        // Tenant 1's floor and tenant 3's floor are independent.
        let ad = audit_world(&w, 1, false);
        let ac = audit_world(&w, 3, false);
        assert!(ad.max_gap <= MIXED_GAP);
        assert!(ac.max_gap <= MIXED_GAP);
        if new {
            assert_eq!(ad.violations, 0, "D floor min={}", ad.min_count);
            assert!(ad.min_count >= FLOOR as u64);
            assert_eq!(ac.violations, 0, "C floor min={}", ac.min_count);
            assert!(ac.min_count >= FLOOR as u64);
        }
    }
}

#[test]
fn pending_cancel_packed_in_step_does_not_reset_window() {
    let d = ReqSpec::basic(1, 1, 15, 1000, 0);
    let c = ReqSpec::basic(2, 1, 15, 30, 0);
    let a = ReqSpec::basic(3, 1, COLD_PREFILL, 1, 26 * MS);
    let reqs = [d, c, a];
    for new in [false, true] {
        let cfg = WorkerCfg { new, ..WorkerCfg::default() };
        let w = run_world(cfg, &reqs);
        let di = w.rid_index(1);
        let ci = w.rid_index(2);
        let ai = w.rid_index(3);
        assert_eq!(w.results[di].kind, ResultKind::OkLength);
        assert_eq!(w.results[ci].kind, ResultKind::OkLength);
        assert_eq!(w.results[ai].kind, ResultKind::Rejected);
        assert_eq!(w.emit_count[di], 1000);
        assert_eq!(w.emit_count[ci], 30);
        // C's terminal is packed into the following mixed step; only D's
        // final pending cancel runs a standalone cancel step.
        assert_eq!(w.cancel_steps, 1, "new={new} one standalone cancel at drain");
        let ad = audit_world(&w, 1, false);
        if new {
            assert_eq!(ad.violations, 0, "new min={}", ad.min_count);
            assert!(ad.min_count >= FLOOR as u64);
        }
    }
}

#[test]
fn active_cancel_flag_preserves_status_and_isolation() {
    let mut d = ReqSpec::basic(1, 1, 15, 1000, 0);
    d.cancel_at = Some(1_000 * MS);
    let a = ReqSpec::basic(2, 2, COLD_PREFILL, 1, 10 * MS);
    let reqs = [d, a];
    for new in [false, true] {
        let cfg = WorkerCfg { new, ..WorkerCfg::default() };
        let w = run_world(cfg, &reqs);
        let di = w.rid_index(1);
        let ai = w.rid_index(2);
        assert_eq!(w.results[di].kind, ResultKind::Cancelled);
        assert_eq!(w.results[ai].kind, ResultKind::OkLength);
        assert_eq!(w.emit_count[ai], 1);
        let last_d = w.engine_times[di][w.emit_count[di] - 1];
        assert!(last_d < w.results[di].at, "no token after cancel step");
        assert!(w.emit_count[di] < 1000);
        // Cancelled user 1 request does not disturb user 2's cold completion.
        let aa = audit_world(&w, 2, false);
        assert!(aa.total == 1);
    }
}

static PURGE_USER2_600MS: [(u64, u32); 1] = [(600 * MS, 2)];

#[test]
fn failed_consumer_and_ring_overflow_are_sequence_local() {
    // (a) sink failure after 30 tokens with a concurrent cold prefill.
    let mut d = ReqSpec::basic(1, 1, 15, 1000, 0);
    d.sink_fail_after = 30;
    let a = ReqSpec::basic(2, 2, COLD_PREFILL, 1, 10 * MS);
    let reqs = [d, a];
    for new in [false, true] {
        let cfg = WorkerCfg { new, ..WorkerCfg::default() };
        let w = run_world(cfg, &reqs);
        let di = w.rid_index(1);
        let ai = w.rid_index(2);
        assert_eq!(w.results[di].kind, ResultKind::Rejected);
        assert_eq!(w.results[di].reason, "token sink rejected output");
        assert_eq!(w.emit_count[di], 30);
        let last = w.engine_times[di][29];
        assert!(last < w.results[di].at);
        assert_eq!(w.results[ai].kind, ResultKind::OkLength);
        assert_eq!(w.emit_count[ai], 1);
    }
    // (b) ring overflow after 1024 unreaped tokens (failed consumer).
    let mut d2 = ReqSpec::basic(1, 1, 15, 1100, 0);
    d2.ring_cap = 1024;
    let reqs2 = [d2];
    for new in [false, true] {
        let cfg = WorkerCfg { new, ..WorkerCfg::default() };
        let w = run_world(cfg, &reqs2);
        let di = w.rid_index(1);
        assert_eq!(w.results[di].kind, ResultKind::Rejected);
        assert_eq!(w.results[di].reason, "token sink rejected output");
        assert_eq!(w.emit_count[di], 1024);
        let last = w.engine_times[di][1023];
        assert!(last < w.results[di].at);
        assert!(w.cancel_steps >= 1);
    }
}

#[test]
fn shutdown_fails_active_parked_and_queued_without_cancel_steps() {
    let mut e = ReqSpec::basic(1, 2, 15, 1, 0);
    e.session_key = Some(0xE);
    e.park_on_finish = true;
    let d = ReqSpec::basic(2, 1, 15, 1000, 10 * MS);
    let a = ReqSpec::basic(3, 1, COLD_PREFILL, 1, 10 * MS);
    let reqs = [e, d, a];
    for new in [false, true] {
        let cfg = WorkerCfg {
            new,
            shutdown_at: Some(500 * MS),
            ..WorkerCfg::default()
        };
        let w = run_world(cfg, &reqs);
        let ei = w.rid_index(1);
        let di = w.rid_index(2);
        let ai = w.rid_index(3);
        assert_eq!(w.results[ei].kind, ResultKind::OkLength);
        assert!(w.results[ei].parked);
        assert_eq!(w.results[di].kind, ResultKind::Unavailable);
        assert_eq!(w.results[ai].kind, ResultKind::Unavailable);
        assert_eq!(w.parked_len, 0);
        assert_eq!(w.orphan_len, 0);
        assert_eq!(w.pending_len, 0);
        assert_eq!(w.cancel_steps, 0, "shutdown must not emit orphan cancel steps");
        assert!(w.results[di].at >= 500 * MS);
        assert_eq!(w.results[di].at, w.results[ai].at);
        let last_d = if w.emit_count[di] > 0 {
            w.engine_times[di][w.emit_count[di] - 1]
        } else {
            0
        };
        assert!(last_d <= w.results[di].at);
    }
    // Parked-only shutdown: waiting loop wakes on close time, no cancel step.
    let mut e = ReqSpec::basic(1, 2, 15, 1, 0);
    e.session_key = Some(0xE);
    e.park_on_finish = true;
    let cfg = WorkerCfg {
        new: true,
        shutdown_at: Some(500 * MS),
        ..WorkerCfg::default()
    };
    let w = run_world(cfg, &[e]);
    let ei = w.rid_index(1);
    assert_eq!(w.results[ei].kind, ResultKind::OkLength);
    assert!(w.results[ei].parked);
    assert_eq!(w.parked_len, 0);
    assert_eq!(w.steps_executed, 1);
    assert_eq!(w.cancel_steps, 0);
}

#[test]
fn step_id_overflow_rejects_without_wrapping() {
    let d = ReqSpec::basic(1, 1, 15, 1000, 0);
    let cfg = WorkerCfg {
        new: true,
        start_step_id: u64::MAX - 1,
        ..WorkerCfg::default()
    };
    let w = run_world(cfg, &[d]);
    let di = w.rid_index(1);
    assert_eq!(w.steps_executed, 1);
    assert_eq!(w.next_step_id, u64::MAX);
    assert_eq!(w.results[di].kind, ResultKind::Rejected);
    assert_eq!(w.results[di].reason, "engine step id space exhausted");
    assert_eq!(w.emit_count[di], 1);
}

#[test]
fn client_receipt_lag_gap_is_outside_worker_window() {
    let reqs = s2_requests();
    let cfg = WorkerCfg {
        new: true,
        purge_events: &PURGE_USER2_AT_1S,
        client_stall: Some((5 * S, 12 * S)),
        ..WorkerCfg::default()
    };
    let w = run_world(cfg, &reqs);
    let eng = audit_world(&w, 2, false);
    let cli = audit_world(&w, 2, true);
    assert_eq!(eng.violations, 0);
    assert!(eng.min_count >= FLOOR as u64);
    assert!(eng.rate_ok);
    assert!(
        cli.violations > 0,
        "client lag/backpressure can still violate 400/10s: min={}",
        cli.min_count
    );
    assert_eq!(w.results[w.rid_index(2)].kind, ResultKind::OkLength);
}

#[test]
fn residual_zero_margin_full_ring_control_step_gap() {
    // Known residual stale-policy gap: with tool_reserved=false and a full
    // ring paced at exactly 25 ms (40 tok/s, zero margin), a non-delivery step
    // of 25 ms completes right-limit (T0, T0+W] with 399 tokens before the
    // next mixed step can deliver. Debt retention rejects the cold rather than
    // resetting (original hides it and grants another 25 ms step).
    let ms = MS;
    let t0 = 1_000 * ms;
    let mut orig = DecodeWindow::empty(false);
    let mut neww = DecodeWindow::empty(true);
    for k in 0..400u64 {
        let at = t0 + k * 25 * ms;
        orig.begin_step(k + 1);
        neww.begin_step(k + 1);
        assert!(orig.record(at, 1));
        assert!(neww.record(at, 1));
    }
    // cancel-only control step consumes step id 402 and occupies 25 ms.
    let gap_end = t0 + 399 * 25 * ms + 25 * ms;
    orig.begin_step(402);
    neww.begin_step(402);
    let bo = MixedBudget {
        decode_ns: 10 * ms,
        row_ns: 250 * US,
        step_ns: 120_000 * US,
        cap: 512,
    };
    let go = bo.grant(&[&orig], gap_end, 0, false, false);
    let gn = bo.grant(&[&neww], gap_end, 0, false, false);
    assert!(go.is_some(), "original resets and keeps granting");
    assert_eq!(gn, None, "new retains debt and refuses");
    assert_eq!(neww.slack(gap_end, 16 * ms, 0, false), 0);
    // Stream audit at the gap: the right-limit window (T0, T0+W] has 399.
    let mut times = [0u64; 400];
    for k in 0..400u64 {
        times[k as usize] = t0 + k * 25 * ms;
    }
    let a = audit_times(&times, t0, gap_end + 1);
    assert!(a.violations > 0);
    assert_eq!(a.min_count, 399);
}

#[test]
fn h_full_cold_trace_protects_every_expiry_for_orig_and_new() {
    fn observe_mixed(ema_row: &mut u64, decode_us: u64, elapsed_us: u64, tokens: usize, adaptive: bool) {
        let e = if adaptive {
            elapsed_us.saturating_sub(MIXED_FIXED_US)
        } else {
            elapsed_us
        };
        let marginal = e.saturating_sub(decode_us);
        if marginal > 0 && tokens > 0 {
            let sample = (marginal / tokens as u64)
                .clamp(MIN_PREFILL_US_PER_TOK, MAX_PREFILL_US_PER_TOK);
            *ema_row = ((*ema_row as u128 * 9 + sample as u128) / 10) as u64;
        }
    }
    for new in [false, true] {
        for (n, decode_ms) in [(2usize, 10u64), (8, 16)] {
            let decode = decode_ms * MS;
            for (warm, tail) in [
                (false, 33usize),
                (true, 33),
                (true, 512),
                (false, 512),
                (true, 1024),
                (false, 1024),
            ] {
                let start = 10_000 * MS;
                let mut now = start;
                let mut events = [0u64; 400];
                let mut ev_head = 0usize;
                // events = start - decode*i for i = 399..=0 (oldest first)
                for j in 0..400usize {
                    events[j] = start - decode * (399 - j) as u64;
                }
                let mut wins: [DecodeWindow; 8] =
                    std::array::from_fn(|_| DecodeWindow::empty(new));
                for d in 0..n {
                    if warm {
                        for j in 0..400usize {
                            let at = events[j];
                            let _ = wins[d].record(at, 1);
                        }
                    }
                }
                let offer = start - decode + 1;
                let mut cold_progress = offer;
                let tool = offer + 1_000 * MS;
                let mut cold_offset = 0usize;
                let mut tail_offset = 0usize;
                let mut tail_done = false;
                let mut tool_reserved = true;
                let mut cursor: u32 = 1;
                let mut ema_row = 250u64;
                let decode_us = decode / US;
                let mut smallest = 512usize;
                let mut largest = 0usize;
                let mut guard = 0u64;
                while cold_offset < COLD_PREFILL {
                    guard += 1;
                    assert!(guard < 200_000, "loop guard new={new} n={n} warm={warm} tail={tail}");
                    let choice = if now < tool {
                        0usize
                    } else {
                        // mixed_pick: choose_prefill(active, cursor, true, oldest_cold)
                        let prioritize_short = cold_offset > 0;
                        let priority = (prioritize_short && COLD_PREFILL > SHORT_PREFILL, 0);
                        let mut best_key = (false, priority, 1u32 < cursor, 1u32, 0usize);
                        let mut best_idx = 0usize;
                        if !tail_done {
                            let tail_priority = (prioritize_short && tail > SHORT_PREFILL, 0);
                            let tail_key = (false, tail_priority, 2u32 < cursor, 2u32, 1usize);
                            if tail_key < best_key {
                                best_key = tail_key;
                                best_idx = 1;
                            }
                        }
                        let _ = best_key;
                        best_idx
                    };
                    // adaptive_chunk(cold=0, chosen=choice)
                    let age = sat_sub(now, cold_progress);
                    let histories: [&DecodeWindow; 8] = std::array::from_fn(|i| &wins[i]);
                    let grant_for = |index: usize| -> Option<(usize, usize)> {
                        let remaining = if index == 0 {
                            COLD_PREFILL - cold_offset
                        } else {
                            tail - tail_offset
                        };
                        let cap = CHUNK_MAX.min(512).min(remaining);
                        if cap < remaining.min(CHUNK_MIN) {
                            return None;
                        }
                        let budget = MixedBudget {
                            decode_ns: decode,
                            row_ns: ema_row * US,
                            step_ns: 250 * MS,
                            cap,
                        };
                        let reserve = index == 0 && tool_reserved;
                        let other = index != 0;
                        budget
                            .grant(&histories[..n], now, age, reserve, other)
                            .map(|rows| (index, rows))
                    };
                    let (index, chunk) = if choice != 0 && cold_offset > 0 {
                        match grant_for(choice).or_else(|| grant_for(0)) {
                            Some(v) => v,
                            None => panic!("no grant new={new} n={n} warm={warm} tail={tail}"),
                        }
                    } else {
                        match grant_for(0) {
                            Some(v) => v,
                            None => panic!("no cold grant new={new} n={n} warm={warm} tail={tail}"),
                        }
                    };
                    let elapsed = decode + 2 * MS + 250 * US * chunk as u64;
                    if chunk >= 16 {
                        observe_mixed(&mut ema_row, decode_us, elapsed / US, chunk, true);
                    }
                    now += elapsed;
                    let expiry = events[ev_head];
                    ev_head = (ev_head + 1) % 400;
                    assert!(
                        sat_sub(now, expiry) <= WINDOW,
                        "expiry new={new} n={n} warm={warm} tail={tail} span={}",
                        sat_sub(now, expiry)
                    );
                    events[(ev_head + 399) % 400] = now;
                    assert!(
                        sat_sub(now, cold_progress) <= MIXED_GAP,
                        "cold gap new={new} n={n} warm={warm} tail={tail}"
                    );
                    if index == 0 {
                        assert!(chunk >= 16 || cold_offset + chunk == COLD_PREFILL);
                        cold_progress = now;
                        smallest = smallest.min(chunk);
                        largest = largest.max(chunk);
                        cold_offset += chunk;
                    } else {
                        tool_reserved = false;
                        assert!(
                            sat_sub(now, tool) < 500 * MS,
                            "tool500 new={new} n={n} warm={warm} tail={tail}"
                        );
                        if tail == 33 {
                            assert!(
                                sat_sub(now, tool) < 250 * MS,
                                "tool250 new={new} n={n} warm={warm} tail={tail}"
                            );
                        }
                        tail_offset += chunk;
                        if tail_offset == tail {
                            tail_done = true;
                        }
                    }
                    cursor = if index == 0 { 2 } else { 3 };
                    for d in 0..n {
                        assert!(
                            wins[d].record(now, 1),
                            "record false new={new} n={n} warm={warm} tail={tail}"
                        );
                    }
                }
                assert!(tail_done, "tail done new={new} n={n} warm={warm} tail={tail}");
                assert!(
                    smallest < largest && largest <= 512,
                    "range new={new} n={n} warm={warm} tail={tail} {smallest} {largest}"
                );
            }
        }
    }
}

#[test]
fn record_overflow_caps_history_at_floor() {
    let t = 5_000 * MS;
    for new in [false, true] {
        let mut w = DecodeWindow::empty(new);
        let _ = w.record(t, 500);
        assert_eq!(w.len, FLOOR, "new={new}");
        for i in 0..w.len {
            assert_eq!(w.at(i), t, "new={new} i={i}");
        }
        assert_eq!(w.slack(t, 16 * MS, 0, false), 250 * MS, "new={new}");
        // Record overflow arithmetic: count > FLOOR does not grow the ring.
        let _ = w.record(t + 25 * MS, u64::MAX);
        assert_eq!(w.len, FLOOR, "new={new}");
        for i in 0..w.len {
            assert_eq!(w.at(i), t + 25 * MS, "new={new} i={i}");
        }
    }
}

#[test]
fn duplicate_multitoken_steps_keep_floor() {
    let d = ReqSpec::basic(1, 1, 15, 1001, 0);
    let a = ReqSpec::basic(2, 2, COLD_PREFILL, 1, 10 * MS);
    let reqs = [d, a];
    for new in [false, true] {
        let cfg = WorkerCfg {
            new,
            mixed_decode_tokens: 2,
            ..WorkerCfg::default()
        };
        let w = run_world(cfg, &reqs);
        let di = w.rid_index(1);
        assert_eq!(w.results[di].kind, ResultKind::OkLength, "new={new}");
        assert_eq!(w.emit_count[di], 1001, "new={new}");
        // Duplicate timestamps from multi-token steps are present.
        let mut dup = 0usize;
        for i in 1..w.emit_count[di] {
            if w.engine_times[di][i] == w.engine_times[di][i - 1] {
                dup += 1;
            }
        }
        assert!(dup >= 300, "new={new} duplicate pairs={dup}");
        let ad = audit_world(&w, 1, false);
        if new {
            assert_eq!(ad.violations, 0, "new min={} complete={}", ad.min_count, ad.complete);
            assert!(ad.complete > 0);
            assert!(ad.min_count >= FLOOR as u64);
            assert!(ad.max_gap <= MIXED_GAP);
        }
    }
}

#[test]
fn arrival_queue_wait_keeps_admission_anchor_visible() {
    let d = ReqSpec::basic(1, 1, 15, 5, 0);
    let c = ReqSpec::basic(2, 2, 15, 5, 10 * MS);
    let reqs = [d, c];
    for new in [false, true] {
        let cfg = WorkerCfg {
            new,
            max_batch_seqs: 1,
            ..WorkerCfg::default()
        };
        let w = run_world(cfg, &reqs);
        let di = w.rid_index(1);
        let ci = w.rid_index(2);
        assert_eq!(w.results[di].kind, ResultKind::OkLength);
        assert_eq!(w.results[ci].kind, ResultKind::OkLength);
        assert_eq!(w.emit_count[di], 5);
        assert_eq!(w.emit_count[ci], 5);
        // C's lease was stamped at submission (10 ms) before admission; the
        // queue wait is therefore charged to progress_at (existing policy).
        assert_eq!(w.admit_progress[ci], 10 * MS);
        assert_eq!(w.admit_window_len[ci], 0);
        assert!(
            w.engine_times[ci][0] > w.results[di].at,
            "C is admitted only after D finishes"
        );
    }
}

#[test]
fn updated_h_scheduler_test_values() {
    let ms = MS;
    let now = 1_000 * ms;
    let mut history = DecodeWindow::empty(true);
    assert!(history.record(now, 1));
    let mut at = now;
    for _ in 0..40u32 {
        at += 25 * ms;
        assert!(history.record(at, 1));
    }
    let cancelled = at + 25 * ms;
    assert_eq!(history.len, 41);
    assert_eq!(history.slack(cancelled, 16 * ms, 0, false), 16 * ms);
    let budget = MixedBudget {
        decode_ns: 10 * ms,
        row_ns: 250 * US,
        step_ns: 250 * ms,
        cap: usize::MAX,
    };
    let grant = |b: MixedBudget, at: u64| b.grant(&[&history, &history], at, 0, true, false);
    for row in [0u64, u64::MAX] {
        assert_eq!(grant(MixedBudget { row_ns: row, ..budget }, cancelled), None);
    }
    for decode in [44 * ms, u64::MAX] {
        assert_eq!(grant(MixedBudget { decode_ns: decode, ..budget }, cancelled), None);
    }
    assert_eq!(grant(MixedBudget { cap: 0, ..budget }, cancelled), None);
    assert_eq!(grant(budget, cancelled), Some(16));
}

#[test]
fn naive_retention_without_catchup_would_reject_cold() {
    // Rival control: retain history but keep H's old pace subtraction
    // (base - since_last). After a 25 ms cancel-only step on a 25 ms grid,
    // limit collapses to zero and the cold grant is refused at 45 ms into the
    // run, before the catch-up term in the new slack.
    let now = 1_000 * MS;
    let mut w = DecodeWindow::empty(true);
    let _ = w.record(now, 1);
    let mut at = now;
    for _ in 0..40u32 {
        at += 25 * MS;
        let _ = w.record(at, 1);
    }
    let cancelled = at + 25 * MS;
    let old_pace = PACE.saturating_sub(sat_sub(cancelled, w.back().unwrap()));
    assert_eq!(old_pace, 0);
    let fixed = 10 * MS + MIXED_FIXED_NS + 250 * US;
    let minimum = fixed + 16 * 250 * US;
    assert!(old_pace < minimum, "old pace cannot fund a 16-row grant");
    let budget = MixedBudget {
        decode_ns: 10 * MS,
        row_ns: 250 * US,
        step_ns: 120_000 * US,
        cap: 512,
    };
    // New catch-up slack grants the minimum catch-up chunk instead.
    assert_eq!(
        budget.grant(&[&w], cancelled, 0, true, false),
        Some(16)
    );
}
