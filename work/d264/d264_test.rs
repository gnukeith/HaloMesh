// D264 additive module. Inserted after the unmodified d221c mod d221.
// No production/source change; only tests and mock FFI.
mod d264 {
    use super::*;
    use crate::{CLOCK, D172, D221, a155_now};
    use std::sync::mpsc;

    const HISTORY: usize = 409_600;
    const WARM: usize = HISTORY - 128;
    const LIMIT: u32 = 8_192;
    const DEADLINE: &str = "mixed prefill cannot meet decode or progress deadline";
    const TTL_60_US: u64 = 60_010_000;

    fn us() -> u64 {
        CLOCK.with(|c| c.get().unwrap().1)
    }

    fn scope(id: u32) -> u64 {
        prefix_scope_hash(id, 1, &[0; 32])
    }

    fn input(id: u32, pos: usize) -> u32 {
        10_000 * id + (pos % 9_973) as u32
    }

    fn token(id: u32, index: u32) -> u32 {
        50_000 + 2_000 * id + index
    }

    #[derive(Default)]
    struct Sink(Mutex<Vec<(u64, u32, u32, u32)>>);
    impl TokenSink for Sink {
        fn emit(&self, id: u32, _: &str, index: u32, flags: u32) -> bool {
            let Ok(mut log) = self.0.lock() else { return false };
            log.push((us(), id, index, flags));
            true
        }
    }

    fn audit(times: &[u64], done: u64) -> (usize, usize, u64, u64) {
        let ns: Vec<_> = times.iter().map(|t| t * 1_000).collect();
        let width = 10_000_000_000;
        let last = done * 1_000 - width;
        assert!(last >= ns[0]);
        let mut starts = vec![ns[0], last];
        starts.extend(ns.iter().filter(|&&t| t < last).map(|t| t + 1));
        starts.sort_unstable();
        starts.dedup();
        let mut min = ns.len();
        let mut bad = 0;
        for s in starts {
            let count = ns.partition_point(|&t| t < s + width)
                - ns.partition_point(|&t| t < s);
            min = min.min(count);
            bad += usize::from(count < 400);
        }
        let mut gaps: Vec<_> = times.windows(2).map(|p| p[1] - p[0]).collect();
        gaps.sort_unstable();
        let p99 = gaps[(99 * gaps.len()).div_ceil(100) - 1];
        (min, bad, p99, (*gaps.last().unwrap()).max(done - times.last().unwrap()))
    }

    // ------------------------------------------------------------------
    // Full d221c four-job fixture with the 60 s TTL left active.
    // The old NoGap lease assertion is intentionally not repeated here:
    // the parked helper expires at the first loop top >= 60,010,000 us.
    // ------------------------------------------------------------------
    struct FullMock {
        decode: u64,
        row: u64,
        queue: Arc<JobQueue>,
        arrival: Option<Job>,
        parked_lease: std::sync::Weak<AdmissionLease>,
        staged: Vec<u32>,
        emitted: [u32; 5],
        steps: u64,
        cold_rows: u32,
        grants: Vec<(u64, u32)>,
        cancels: Vec<(u64, u64, u32, u32, usize)>,
        lease_log: Vec<(u64, u64, u64, bool)>,
        panic: Option<Box<dyn std::any::Any + Send>>,
    }

    unsafe extern "C" fn full_stage(
        ctx: *mut c_void, slot: u32, data: *const u32, n: u32,
    ) -> c_int {
        if slot != HM_PREFILL_RING_SLOT || n == 0 || n as usize > HM_STEP_PREFILL_RING_TOKENS {
            return -1;
        }
        // SAFETY: synchronous exclusive access and n staged words for this call.
        let m = unsafe { &mut *ctx.cast::<FullMock>() };
        m.staged = unsafe { std::slice::from_raw_parts(data, n as usize) }.to_vec();
        0
    }

    unsafe extern "C" fn full_attach(
        _: *mut c_void, id: u32, key: u64, data: *const u32, len: u32, out: *mut u32,
    ) -> c_int {
        if !(2..=4).contains(&id) || len as usize != HISTORY || key != scope(id) {
            return -1;
        }
        // SAFETY: the worker supplies the full prompt and a writable match count.
        let prompt = unsafe { std::slice::from_raw_parts(data, HISTORY) };
        if !prompt.iter().enumerate().all(|(i, &v)| v == input(id, i)) {
            return -1;
        }
        // SAFETY: only the two incumbents have matching tenant-local pages.
        unsafe { *out = if id == 4 { 0 } else { WARM as u32 } };
        0
    }

    unsafe extern "C" fn full_step(
        ctx: *mut c_void, batch: *const HmStepBatch, cb: HmTokenCb, sink: *mut c_void,
    ) -> c_int {
        // SAFETY: exclusive test context and live worker batch through return.
        let m = unsafe { &mut *ctx.cast::<FullMock>() };
        let b = unsafe { &*batch };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.run_step(b, cb, sink))) {
            Ok(status) => status,
            Err(payload) => {
                m.panic = Some(payload);
                fail_jobs(m.queue.close_and_drain(), BackendError::Unavailable);
                HM_ENGINE_E_HIP
            }
        }
    }

    impl FullMock {
        fn run_step(&mut self, b: &HmStepBatch, cb: HmTokenCb, sink: *mut c_void) -> c_int {
            self.steps += 1;
            assert_eq!(b.step_id, self.steps);
            assert!(self.steps <= 12_000);
            let slots = &b.slots[..b.n_slots as usize];
            let staged = std::mem::take(&mut self.staged);
            assert_eq!(staged.len(), b.token_ring_count as usize);
            let words = if staged.is_empty() {
                &b.inline_tokens[..b.n_inline_tokens as usize]
            } else {
                &staged[..]
            };
            let first = slots[0];
            let rows = u32::from(first.token_count);
            let dt = match first.kind {
                HM_STEP_KIND_PREFILL => {
                    let pos = first.pos as usize;
                    assert!(words[..rows as usize].iter().enumerate()
                        .all(|(j, &v)| v == input(first.seq_id, pos + j)));
                    match first.seq_id {
                        1 => { assert_eq!((pos, rows), (0, 15)); 10_000 }
                        2 => { assert_eq!((pos, rows), (WARM, 128)); 51_200 }
                        3 => { assert_eq!((pos, rows, slots.len()), (WARM, 128, 2)); 25_000 }
                        4 => {
                            assert_eq!(first.pos, self.cold_rows);
                            assert_eq!(first.total_prompt_tokens, HISTORY as u32);
                            assert_eq!(slots.len(), 3);
                            assert!(slots[1..].iter().all(|s| s.kind == HM_STEP_KIND_DECODE));
                            assert_ne!(slots[1].seq_id, slots[2].seq_id);
                            assert!((16..=512).contains(&rows));
                            self.cold_rows += rows;
                            self.grants.push((b.step_id, rows));
                            let n = u64::from(rows);
                            let elapsed = self.decode + 2_000 + (n + 2) * self.row;
                            self.row = (9 * self.row + (elapsed - self.decode - 2_000) / n) / 10;
                            elapsed
                        }
                        _ => panic!("unknown prefill"),
                    }
                }
                HM_STEP_KIND_DECODE => self.decode,
                HM_STEP_KIND_CANCEL => { assert_eq!(slots.len(), 1); 25_000 }
                _ => panic!("unexpected engine operation"),
            };
            let start = us();
            let end = start + dt;
            self.lease_log.push((
                self.steps, start, end, self.parked_lease.upgrade().is_some(),
            ));
            let advance = |time| CLOCK.with(|c| c.set(Some((c.get().unwrap().0, time))));
            advance(end);
            for (i, s) in slots.iter().enumerate() {
                let id = s.seq_id;
                if s.kind == HM_STEP_KIND_CANCEL {
                    self.cancels.push((b.step_id, start, id, s.pos, slots.len()));
                    continue;
                }
                let index = self.emitted[id as usize];
                if s.kind == HM_STEP_KIND_DECODE {
                    assert!(matches!(id, 2 | 3));
                    assert_eq!(s.pos, HISTORY as u32 + index - 1);
                    assert_eq!(words[s.token_offset as usize], token(id, index - 1));
                    assert_eq!(s.token_count, 1);
                }
                if s.flags & HM_STEP_FLAG_EMIT != 0 {
                    let event = HmTokenEvent {
                        seq_id: id, token_id: token(id, index), index, flags: 0,
                        step_id: b.step_id, text: std::ptr::null(), text_len: 0,
                        slot_index: i as u32,
                    };
                    // SAFETY: worker-supplied callback and context live for this step.
                    assert_eq!(unsafe { cb(sink, &event) }, 0);
                    self.emitted[id as usize] += 1;
                }
            }
            if b.step_id == 3 {
                assert_eq!(self.emitted, [0, 1, 2, 1, 0]);
                let mut job = self.arrival.take().unwrap();
                Arc::get_mut(job.lease.as_mut().unwrap()).unwrap().admitted_at = a155_now();
                assert!(self.queue.push(job).is_ok());
            }
            0
        }
    }

    fn full_replay(decode: u64) {
        CLOCK.with(|c| c.set(Some((Instant::now(), 0))));
        let queue = JobQueue::new();
        let broken = Arc::new(AtomicBool::new(false));
        let running = Arc::new(Mutex::new(4));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let outcomes = Arc::new(Mutex::new(HashMap::new()));
        let mut sinks = Vec::new();
        let mut arrival = None;
        let mut parked_lease = std::sync::Weak::new();
        for id in 1..=4u32 {
            let len = if id == 1 { 15 } else { HISTORY };
            let mut job = adaptive_seq(id, len).job;
            let req = Arc::get_mut(&mut job.request).unwrap();
            req.scope_hash = scope(id);
            req.armor_enabled = true;
            req.max_tokens = if matches!(id, 2 | 3) { LIMIT } else { 1 };
            for (i, v) in req.input_tokens.iter_mut().enumerate() {
                *v = input(id, i);
            }
            if id == 1 {
                req.session = Some(SessionRequest {
                    key: SessionKey::new(id, 1, [0; 32], [1; 16]),
                    park_on_finish: true,
                });
            }
            let mut lease = AdmissionLease::new(running.clone(), budget.clone());
            lease.admitted_at = a155_now();
            lease.reserve_kv(crate::prefix::ACTIVE_WINDOW_RING_BYTES).unwrap();
            let lease = Arc::new(lease);
            if id == 1 {
                parked_lease = Arc::downgrade(&lease);
            }
            job.lease = Some(lease);
            let sink = Arc::new(Sink::default());
            job.sink = sink.clone();
            sinks.push(sink);
            let log = outcomes.clone();
            let q = queue.clone();
            job.completion = Some(GuardedCompletion::new(Box::new(move |result| {
                let mut done = log.lock().unwrap();
                assert!(done.insert(id, (us(), result)).is_none());
                if done.len() == 4 {
                    assert!(q.close_and_drain().is_empty());
                }
            }), broken.clone()));
            if id == 4 { arrival = Some(job) } else { assert!(queue.push(job).is_ok()) }
        }
        let mut m = FullMock {
            decode, row: 250, queue: queue.clone(), arrival, parked_lease,
            staged: vec![], emitted: [0; 5], steps: 0, cold_rows: 0,
            grants: vec![], cancels: vec![], lease_log: vec![], panic: None,
        };
        let mut worker = EngineWorker::new(WorkerConfig {
            engine: EngineHandle { ctx: (&mut m as *mut FullMock).cast(), step_batch: full_step },
            ext: FfiExtensions {
                stage_prefill_tokens: Some(full_stage), attach_prefix: Some(full_attach),
                ..Default::default()
            },
            attach_prefix_ex: None, set_seq_images_scoped: None, get_parked_state: None,
            purge_scope: None, engine_health: None, eos_token_id: 0, spec_enabled: true,
            prefix_cache_enabled: true, mixed_batch_enabled: true,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS, latency_budget: LatencyBudget::default(),
            solo_prefill_chunk: DEFAULT_SOLO_PREFILL_CHUNK, text_mode: false,
            broken: broken.clone(), queue: queue.clone(), fabric_gate: Arc::new(FabricGate::new()),
            speculator: None, session_max_parked: 16, session_ttl: Duration::from_secs(60),
        });
        worker.ema = EmaState { prefill_us_per_tok: 250, decode_step_us: decode };
        worker.run();
        if let Some(payload) = m.panic.take() {
            std::panic::resume_unwind(payload);
        }
        CLOCK.with(|c| c.set(None));
        assert!(!broken.load(Ordering::Acquire));
        assert!(queue.is_closed() && m.arrival.is_none());
        assert_eq!(*running.lock().unwrap(), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
        let log = outcomes.lock().unwrap();
        assert_eq!(log.len(), 4);
        assert_eq!(log[&1].0, 10_000);
        assert!(log[&1].1.parked);
        assert_eq!(m.emitted[1], 1);
        // Expiry order: first loop top whose time is >= 60,010,000 drops the
        // parked lease; the next loop top flushes the orphan cancel step.
        let (exp_step, exp_start, exp_end): (u64, u64, u64) =
            match (D172, D221, decode) {
            (false, false, 9_750) => (5_562, 60_019_700, 60_029_450),
            (false, false, 10_000) => (5_708, 60_014_685, 60_024_685),
            (true, false, 9_750) => (5_565, 60_018_450, 60_028_200),
            (true, false, 10_000) => (5_708, 60_014_685, 60_024_685),
            (false, true, 9_750) => (2_641, 60_033_950, 60_043_700),
            (false, true, 10_000) => (2_637, 60_030_200, 60_040_200),
            _ => panic!("unexpected arm/decode"),
        };
        let first_dead = m.lease_log.iter().find(|x| !x.3).unwrap();
        assert_eq!((first_dead.0, first_dead.1, first_dead.2),
                   (exp_step, exp_start, exp_end));
        for &(step, start, _, live) in &m.lease_log {
            if step < exp_step {
                assert!(live, "lease expired early at step {step} start {start}");
                assert!(start < TTL_60_US);
            } else {
                assert!(!live, "lease survived past expiry at step {step}");
            }
        }
        let orphans: Vec<_> = m.cancels.iter().filter(|c| c.2 == 1).copied().collect();
        assert_eq!(orphans, vec![(exp_step + 1, exp_end, 1u32, 15u32, 1usize)]);
        let mut ids: Vec<_> = m.cancels.iter().map(|c| c.2).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2, 3, 4]);
        // Cold first grant/progress happened well before the 60 s expiry; the
        // expiry is a parked-request event, not a scheduler decision.
        let (first_grant, exp_grants, exp_rows, exp_cold_done):
            ((u64, u32), usize, u32, u64) = match (D172, D221, decode) {
                (false, false, 9_750) => ((4, 51), 377, 19_202, 9_514_700),
                (false, false, 10_000) => ((4, 50), 195, 6_592, 4_934_685),
                (true, false, 9_750) => ((4, 51), 375, 19_100, 9_464_700),
                (true, false, 10_000) => ((4, 50), 195, 6_592, 4_934_685),
                (false, true, 9_750) => ((403, 431), 2_822, HISTORY as u32, 184_202_450),
                (false, true, 10_000) => ((403, 430), 2_919, HISTORY as u32, 189_428_700),
                _ => panic!("unexpected arm/decode"),
            };
        assert_eq!(m.grants.first().copied(), Some(first_grant));
        assert_eq!(m.grants.len(), exp_grants);
        assert_eq!(m.cold_rows, exp_rows);
        assert_eq!(log[&4].0, exp_cold_done);
        if D221 {
            let result = log[&4].1.result.as_ref().unwrap();
            assert_eq!(result.finish_reason, FinishReason::Length);
            assert_eq!((result.input_tokens, result.output_tokens,
                        result.cache_hit_tokens), (HISTORY as u64, 1, 0));
        } else {
            assert_eq!(log[&4].1.result,
                       Err(BackendError::Rejected(DEADLINE.into())));
        }
        assert_eq!(m.emitted, [0, 1, LIMIT, LIMIT, u32::from(D221)]);
        assert_eq!(m.steps, 8_196);
        for id in 2..=3u32 {
            let (done, outcome) = &log[&id];
            let result = outcome.result.as_ref().unwrap();
            assert_eq!(result.finish_reason, FinishReason::Length);
            assert_eq!((result.input_tokens, result.output_tokens,
                        result.cache_hit_tokens),
                       (HISTORY as u64, u64::from(LIMIT), WARM as u64));
            let events = sinks[id as usize - 1].0.lock().unwrap();
            assert_eq!(events.len(), LIMIT as usize);
            for (index, &(_, value, ordinal, flags)) in events.iter().enumerate() {
                assert_eq!((value, ordinal, flags),
                           (token(id, index as u32), index as u32, 0));
            }
            let times: Vec<_> = events.iter().map(|e| e.0).collect();
            assert_eq!(times[0], if id == 2 { 61_200 } else { 86_200 });
            let stats = audit(&times, *done);
            assert_eq!(stats.1, 0);
            assert!(stats.0 >= 400);
            assert!(stats.3 <= 250_000);
        }
    }

    #[test]
    fn old_fixture_no_gap_60s_expiry() {
        full_replay(9_750);
        full_replay(10_000);
    }

    // ------------------------------------------------------------------
    // Small positive-boundary and early-purge harness. Two jobs:
    // seq 1 parks at 10,000 us; seq 2 has 3 tokens and takes pure decode
    // steps. decode_us places the loop top just below or at the exact
    // 60 s eligibility boundary (last_used + ttl = 60,010,000 us).
    // ------------------------------------------------------------------
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SimpleMode { Under, Over, Purge }

    struct SimpleMock {
        mode: SimpleMode,
        decode: u64,
        queue: Arc<JobQueue>,
        parked_lease: std::sync::Weak<AdmissionLease>,
        active_lease: std::sync::Weak<AdmissionLease>,
        purge: Option<QueueControl>,
        purged: Vec<u64>,
        staged: Vec<u32>,
        emitted: [u32; 3],
        steps: Vec<(u64, u64, u64, u8, u32, usize, bool, bool)>,
        cancels: Vec<(u64, u64, u32, u32, usize)>,
        panic: Option<Box<dyn std::any::Any + Send>>,
    }

    unsafe extern "C" fn simple_stage(
        ctx: *mut c_void, slot: u32, data: *const u32, n: u32,
    ) -> c_int {
        if slot != HM_PREFILL_RING_SLOT || n == 0 || n as usize > HM_STEP_PREFILL_RING_TOKENS {
            return -1;
        }
        let m = unsafe { &mut *ctx.cast::<SimpleMock>() };
        m.staged = unsafe { std::slice::from_raw_parts(data, n as usize) }.to_vec();
        0
    }

    unsafe extern "C" fn simple_purge(ctx: *mut c_void, key: u64) -> c_int {
        unsafe { (*ctx.cast::<SimpleMock>()).purged.push(key) };
        0
    }

    unsafe extern "C" fn simple_step(
        ctx: *mut c_void, batch: *const HmStepBatch, cb: HmTokenCb, sink: *mut c_void,
    ) -> c_int {
        let m = unsafe { &mut *ctx.cast::<SimpleMock>() };
        let b = unsafe { &*batch };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.run_step(b, cb, sink))) {
            Ok(status) => status,
            Err(payload) => {
                m.panic = Some(payload);
                fail_jobs(m.queue.close_and_drain(), BackendError::Unavailable);
                HM_ENGINE_E_HIP
            }
        }
    }

    impl SimpleMock {
        fn run_step(&mut self, b: &HmStepBatch, cb: HmTokenCb, sink: *mut c_void) -> c_int {
            let step = b.step_id;
            let slots = &b.slots[..b.n_slots as usize];
            let staged = std::mem::take(&mut self.staged);
            assert_eq!(staged.len(), b.token_ring_count as usize);
            let words = if staged.is_empty() {
                &b.inline_tokens[..b.n_inline_tokens as usize]
            } else {
                &staged[..]
            };
            let first = slots[0];
            let rows = u32::from(first.token_count);
            let dt = match first.kind {
                HM_STEP_KIND_PREFILL => {
                    let pos = first.pos as usize;
                    assert!(words[..rows as usize].iter().enumerate()
                        .all(|(j, &v)| v == input(first.seq_id, pos + j)));
                    match first.seq_id {
                        1 => { assert_eq!((pos, rows, slots.len()), (0, 15, 1)); 10_000 }
                        2 => { assert_eq!((pos, rows, slots.len()), (0, 128, 1)); 51_200 }
                        _ => panic!("unknown prefill"),
                    }
                }
                HM_STEP_KIND_DECODE => {
                    assert_eq!(slots.len(), 1);
                    assert_eq!(first.seq_id, 2);
                    self.decode
                }
                HM_STEP_KIND_CANCEL => {
                    assert_eq!(slots.len(), 1);
                    25_000
                }
                _ => panic!("unexpected engine operation"),
            };
            let start = us();
            let end = start + dt;
            self.steps.push((
                step, start, end, first.kind, first.seq_id, slots.len(),
                self.parked_lease.upgrade().is_some(),
                self.active_lease.upgrade().is_some(),
            ));
            let advance = |time| CLOCK.with(|c| c.set(Some((c.get().unwrap().0, time))));
            if self.mode == SimpleMode::Purge
                && start < 1_010_000 && end >= 1_010_000
                && let Some(control) = self.purge.take()
            {
                advance(1_010_000);
                assert!(self.queue.push_control(control).is_ok());
            }
            advance(end);
            for (i, s) in slots.iter().enumerate() {
                let id = s.seq_id;
                if s.kind == HM_STEP_KIND_CANCEL {
                    self.cancels.push((step, start, id, s.pos, slots.len()));
                    continue;
                }
                let index = self.emitted[id as usize];
                if s.kind == HM_STEP_KIND_DECODE {
                    assert_eq!(s.pos, 128 + index - 1);
                    assert_eq!(words[s.token_offset as usize], token(id, index - 1));
                    assert_eq!(s.token_count, 1);
                }
                if s.flags & HM_STEP_FLAG_EMIT != 0 {
                    let event = HmTokenEvent {
                        seq_id: id, token_id: token(id, index), index, flags: 0,
                        step_id: step, text: std::ptr::null(), text_len: 0,
                        slot_index: i as u32,
                    };
                    assert_eq!(unsafe { cb(sink, &event) }, 0);
                    self.emitted[id as usize] += 1;
                }
            }
            0
        }
    }

    fn simple_replay(mode: SimpleMode) {
        CLOCK.with(|c| c.set(Some((Instant::now(), 0))));
        let decode = match mode {
            SimpleMode::Under => 59_948_799,
            SimpleMode::Over => 59_948_800,
            SimpleMode::Purge => 1_000_000,
        };
        let queue = JobQueue::new();
        let broken = Arc::new(AtomicBool::new(false));
        let running = Arc::new(Mutex::new(2));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let outcomes = Arc::new(Mutex::new(HashMap::new()));
        let mut parked_lease = std::sync::Weak::new();
        let mut active_lease = std::sync::Weak::new();
        for id in 1..=2u32 {
            let len = if id == 1 { 15 } else { 128 };
            let mut job = adaptive_seq(id, len).job;
            let req = Arc::get_mut(&mut job.request).unwrap();
            req.scope_hash = scope(id);
            req.armor_enabled = true;
            req.max_tokens = if id == 1 { 1 } else { 3 };
            for (i, v) in req.input_tokens.iter_mut().enumerate() {
                *v = input(id, i);
            }
            if id == 1 {
                req.session = Some(SessionRequest {
                    key: SessionKey::new(id, 1, [0; 32], [1; 16]),
                    park_on_finish: true,
                });
            }
            let mut lease = AdmissionLease::new(running.clone(), budget.clone());
            lease.admitted_at = a155_now();
            lease.reserve_kv(crate::prefix::ACTIVE_WINDOW_RING_BYTES).unwrap();
            let lease = Arc::new(lease);
            if id == 1 {
                parked_lease = Arc::downgrade(&lease);
            } else {
                active_lease = Arc::downgrade(&lease);
            }
            job.lease = Some(lease);
            job.sink = Arc::new(Sink::default());
            let log = outcomes.clone();
            let q = queue.clone();
            job.completion = Some(GuardedCompletion::new(Box::new(move |result| {
                let mut done = log.lock().unwrap();
                assert!(done.insert(id, (us(), result)).is_none());
                if done.len() == 2 {
                    assert!(q.close_and_drain().is_empty());
                }
            }), broken.clone()));
            assert!(queue.push(job).is_ok());
        }
        let (tx, rx) = mpsc::channel();
        let mut m = SimpleMock {
            mode, decode, queue: queue.clone(), parked_lease, active_lease,
            purge: (mode == SimpleMode::Purge).then_some(QueueControl::PurgeUser {
                user_id: 1, canonical_scope: scope(1), strict: true, token: 0, ack: tx,
            }),
            purged: vec![], staged: vec![], emitted: [0; 3],
            steps: vec![], cancels: vec![], panic: None,
        };
        let mut worker = EngineWorker::new(WorkerConfig {
            engine: EngineHandle { ctx: (&mut m as *mut SimpleMock).cast(), step_batch: simple_step },
            ext: FfiExtensions {
                stage_prefill_tokens: Some(simple_stage), ..Default::default()
            },
            attach_prefix_ex: None, set_seq_images_scoped: None, get_parked_state: None,
            purge_scope: Some(simple_purge), engine_health: None, eos_token_id: 0,
            spec_enabled: true, prefix_cache_enabled: true, mixed_batch_enabled: true,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS, latency_budget: LatencyBudget::default(),
            solo_prefill_chunk: DEFAULT_SOLO_PREFILL_CHUNK, text_mode: false,
            broken: broken.clone(), queue: queue.clone(), fabric_gate: Arc::new(FabricGate::new()),
            speculator: None, session_max_parked: 16, session_ttl: Duration::from_secs(60),
        });
        worker.ema = EmaState { prefill_us_per_tok: 250, decode_step_us: decode };
        worker.run();
        if let Some(payload) = m.panic.take() {
            std::panic::resume_unwind(payload);
        }
        CLOCK.with(|c| c.set(None));
        assert!(!broken.load(Ordering::Acquire));
        assert!(queue.is_closed());
        assert_eq!(*running.lock().unwrap(), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
        assert!(m.parked_lease.upgrade().is_none());
        assert!(m.active_lease.upgrade().is_none());
        let log = outcomes.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[&1].0, 10_000);
        assert!(log[&1].1.parked);
        let result = log[&2].1.result.as_ref().unwrap();
        assert_eq!(result.finish_reason, FinishReason::Length);
        assert_eq!(result.output_tokens, 3);
        assert_eq!(m.emitted, [0, 1, 3]);
        if mode == SimpleMode::Purge {
            assert_eq!(rx.try_recv().unwrap(), Ok(1));
            assert_eq!(m.purged, vec![scope(1)]);
        }
        assert_eq!(m.steps.len(), 6);
        let starts: Vec<u64> = m.steps.iter().map(|s| s.1).collect();
        let ends: Vec<u64> = m.steps.iter().map(|s| s.2).collect();
        let cancels: Vec<_> = m.cancels.iter().map(|c| (c.0, c.1, c.2, c.3, c.4)).collect();
        let live: Vec<_> = m.steps.iter().map(|s| (s.6, s.7)).collect();
        match mode {
            SimpleMode::Under => {
                assert_eq!(starts, vec![0, 10_000, 61_200, 60_009_999,
                                        119_958_798, 119_983_798]);
                assert_eq!(ends, vec![10_000, 61_200, 60_009_999,
                                      119_958_798, 119_983_798, 120_008_798]);
                assert_eq!(cancels, vec![(5, 119_958_798, 2, 130, 1),
                                         (6, 119_983_798, 1, 15, 1)]);
                // Just under 60,010,000 at step 4 start: lease still held.
                assert_eq!(live, vec![(true, true), (true, true), (true, true),
                                      (true, true), (false, false), (false, false)]);
            }
            SimpleMode::Over => {
                assert_eq!(starts, vec![0, 10_000, 61_200, 60_010_000,
                                        119_958_800, 119_983_800]);
                assert_eq!(ends, vec![10_000, 61_200, 60_010_000,
                                      119_958_800, 119_983_800, 120_008_800]);
                assert_eq!(cancels, vec![(5, 119_958_800, 1, 15, 1),
                                         (6, 119_983_800, 2, 130, 1)]);
                // At/over 60,010,000 at step 4 start: expired before step 4;
                // orphan seq 1 flushes before the decoder pending cancel.
                assert_eq!(live, vec![(true, true), (true, true), (true, true),
                                      (false, true), (false, true), (false, false)]);
            }
            SimpleMode::Purge => {
                assert_eq!(starts, vec![0, 10_000, 61_200, 1_061_200,
                                        1_086_200, 2_086_200]);
                assert_eq!(ends, vec![10_000, 61_200, 1_061_200, 1_086_200,
                                      2_086_200, 2_111_200]);
                assert_eq!(cancels, vec![(4, 1_061_200, 1, 15, 1),
                                         (6, 2_086_200, 2, 130, 1)]);
                // Early purge drops and flushes seq 1 in the same loop top,
                // before the next decoder step (step 5).
                assert_eq!(live, vec![(true, true), (true, true), (true, true),
                                      (false, true), (false, true), (false, false)]);
            }
        }
    }

    #[test]
    fn ttl_60s_boundary_under_and_over() {
        simple_replay(SimpleMode::Under);
        simple_replay(SimpleMode::Over);
    }

    #[test]
    fn early_purge_flushes_orphan_same_loop_top() {
        simple_replay(SimpleMode::Purge);
    }

    #[test]
    fn repeated_lease_negative_controls() {
        let running = Arc::new(Mutex::new(1u32));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let lease = Arc::new(AdmissionLease::new(running.clone(), budget.clone()));
        lease.reserve_kv(crate::prefix::ACTIVE_WINDOW_RING_BYTES).unwrap();
        let shared = lease.clone();
        assert_eq!(*running.lock().unwrap(), 1);
        assert!(budget.lock().unwrap().kv_used() > 0);
        // Dropping one Arc (e.g. a parked entry) must not release a lease
        // still held by another owner.
        drop(lease);
        assert_eq!(*running.lock().unwrap(), 1);
        assert!(budget.lock().unwrap().kv_used() > 0);
        shared.release();
        assert_eq!(*running.lock().unwrap(), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
        // Repeated release is idempotent: no underflow, no double KV release.
        shared.release();
        assert_eq!(*running.lock().unwrap(), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
        drop(shared);
        assert_eq!(*running.lock().unwrap(), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
    }
}
