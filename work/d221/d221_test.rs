mod d221 {
    use super::*;
    use crate::{CLOCK, D172, D221, a155_now};
    use std::sync::mpsc;

    const HISTORY: usize = 409_600;
    const WARM: usize = HISTORY - 128;
    const LIMIT: u32 = 8_192;
    const DEADLINE: &str = "mixed prefill cannot meet decode or progress deadline";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case { NoGap, Purge, Expiry, FailedPurge }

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

    struct Mock {
        case: Case,
        decode: u64,
        row: u64,
        queue: Arc<JobQueue>,
        arrival: Option<Job>,
        parked_lease: std::sync::Weak<AdmissionLease>,
        purge: Option<QueueControl>,
        purged: Vec<u64>,
        staged: Vec<u32>,
        emitted: [u32; 5],
        steps: u64,
        cold_rows: u32,
        grants: Vec<(u64, u32)>,
        cancels: Vec<(u64, u64, u32, u32, usize)>,
        panic: Option<Box<dyn std::any::Any + Send>>,
    }

    // All callbacks run synchronously on the worker thread. The test owns Mock
    // through run(), and the worker owns the input slices and out pointer.
    unsafe extern "C" fn attach(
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

    unsafe extern "C" fn stage(ctx: *mut c_void, slot: u32, data: *const u32, n: u32) -> c_int {
        if slot != HM_PREFILL_RING_SLOT || n == 0 || n as usize > HM_STEP_PREFILL_RING_TOKENS {
            return -1;
        }
        // SAFETY: synchronous exclusive access and n staged words for this call.
        let m = unsafe { &mut *ctx.cast::<Mock>() };
        m.staged = unsafe { std::slice::from_raw_parts(data, n as usize) }.to_vec();
        0
    }

    unsafe extern "C" fn purge(ctx: *mut c_void, key: u64) -> c_int {
        // SAFETY: the worker has exclusive access for the callback.
        unsafe { (*ctx.cast::<Mock>()).purged.push(key) };
        0
    }

    unsafe extern "C" fn step(
        ctx: *mut c_void, batch: *const HmStepBatch, cb: HmTokenCb, sink: *mut c_void,
    ) -> c_int {
        // SAFETY: exclusive test context and live worker batch through return.
        let m = unsafe { &mut *ctx.cast::<Mock>() };
        let b = unsafe { &*batch };
        // Never unwind across the ABI. The test rethrows the first failure after drain.
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.run_step(b, cb, sink))) {
            Ok(status) => status,
            Err(payload) => {
                m.panic = Some(payload);
                fail_jobs(m.queue.close_and_drain(), BackendError::Unavailable);
                HM_ENGINE_E_HIP
            }
        }
    }

    impl Mock {
        fn run_step(&mut self, b: &HmStepBatch, cb: HmTokenCb, sink: *mut c_void) -> c_int {
            self.steps += 1;
            assert_eq!(b.step_id, self.steps);
            assert!(self.steps <= 12_000);
            let slots = &b.slots[..b.n_slots as usize];
            let staged = std::mem::take(&mut self.staged);
            assert_eq!(staged.len(), b.token_ring_count as usize);
            let words = if staged.is_empty() {
                &b.inline_tokens[..b.n_inline_tokens as usize]
            } else { &staged[..] };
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
                            // D172's cost model, with two marginal decode rows.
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
            // Expiry drops the lease at the eligible loop top, one engine
            // step before its orphan is flushed. Purge flushes immediately.
            let held = self.case == Case::NoGap || start < 1_010_000;
            assert_eq!(self.parked_lease.upgrade().is_some(), held);
            let advance = |time| CLOCK.with(|c| c.set(Some((c.get().unwrap().0, time))));
            if start < 1_010_000 && end >= 1_010_000 && let Some(control) = self.purge.take() {
                advance(1_010_000);
                assert!(self.queue.push_control(control).is_ok());
            }
            advance(end);
            for (i, s) in slots.iter().enumerate() {
                let id = s.seq_id;
                if s.kind == HM_STEP_KIND_CANCEL {
                    self.cancels.push((b.step_id, start, id, s.pos, slots.len()));
                    if id == 1 && self.case == Case::FailedPurge {
                        return -1;
                    }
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
                        step_id: b.step_id, text: std::ptr::null(), text_len: 0, slot_index: i as u32,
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

    fn audit(times: &[u64], done: u64) -> (usize, usize, u64, u64) {
        // Integer ns. A half-open window can lose tokens only just past a
        // timestamp. Also inspect both endpoints, including terminal silence.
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
            let count = ns.partition_point(|&t| t < s + width) - ns.partition_point(|&t| t < s);
            min = min.min(count);
            bad += usize::from(count < 400);
        }
        let mut gaps: Vec<_> = times.windows(2).map(|p| p[1] - p[0]).collect();
        gaps.sort_unstable();
        let p99 = gaps[(99 * gaps.len()).div_ceil(100) - 1];
        (min, bad, p99, (*gaps.last().unwrap()).max(done - times.last().unwrap()))
    }

    fn replay(case: Case, decode: u64) {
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
        let (tx, rx) = mpsc::channel();
        let purge_requested = matches!(case, Case::Purge | Case::FailedPurge);
        let mut m = Mock {
            case, decode, row: 250, queue: queue.clone(), arrival, parked_lease,
            purge: purge_requested.then_some(QueueControl::PurgeUser {
                user_id: 1, canonical_scope: scope(1), strict: true, token: 0, ack: tx,
            }),
            purged: vec![], staged: vec![], emitted: [0; 5], steps: 0, cold_rows: 0,
            grants: vec![], cancels: vec![], panic: None,
        };
        let mut worker = EngineWorker::new(WorkerConfig {
            engine: EngineHandle { ctx: (&mut m as *mut Mock).cast(), step_batch: step },
            ext: FfiExtensions {
                stage_prefill_tokens: Some(stage), attach_prefix: Some(attach), ..Default::default()
            },
            attach_prefix_ex: None, set_seq_images_scoped: None, get_parked_state: None,
            purge_scope: Some(purge), engine_health: None, eos_token_id: 0, spec_enabled: true,
            prefix_cache_enabled: true, mixed_batch_enabled: true,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS, latency_budget: LatencyBudget::default(),
            solo_prefill_chunk: DEFAULT_SOLO_PREFILL_CHUNK, text_mode: false,
            broken: broken.clone(), queue: queue.clone(), fabric_gate: Arc::new(FabricGate::new()),
            speculator: None, session_max_parked: 16,
            session_ttl: Duration::from_secs(if case == Case::Expiry { 1 } else { 60 }),
        });
        worker.ema = EmaState { prefill_us_per_tok: 250, decode_step_us: decode };
        worker.run();
        if let Some(payload) = m.panic.take() {
            std::panic::resume_unwind(payload);
        }
        CLOCK.with(|c| c.set(None));
        let failed = case == Case::FailedPurge;
        assert_eq!(broken.load(Ordering::Acquire), failed);
        assert!(queue.is_closed() && m.arrival.is_none() && m.purge.is_none());
        assert_eq!(*running.lock().unwrap(), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
        if purge_requested {
            let ack = rx.try_recv().unwrap();
            if failed {
                assert_eq!(ack, Err((1, BackendError::Rejected("cancel step failed with status -1".into()))));
            } else {
                assert_eq!(ack, Ok(1));
            }
        }
        assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Disconnected));
        assert_eq!(m.purged, if case == Case::Purge { vec![scope(1)] } else { vec![] });
        let log = outcomes.lock().unwrap();
        assert_eq!(log.len(), 4);
        assert_eq!(log[&1].0, 10_000);
        assert_eq!(m.emitted[1], 1);
        let gap = case != Case::NoGap;
        let boundary = decode == 9_750;
        let mut summary = vec![];
        let mut next_grant = None;
        for id in 1..=4u32 {
            let (done, outcome) = &log[&id];
            let events = sinks[id as usize - 1].0.lock().unwrap();
            assert_eq!(outcome.parked, id == 1);
            assert_eq!(events.len(), m.emitted[id as usize] as usize);
            for (index, &(_, value, ordinal, flags)) in events.iter().enumerate() {
                assert_eq!((value, ordinal, flags), (token(id, index as u32), index as u32, 0));
            }
            if id != 1 && failed {
                assert_eq!(outcome.result, Err(BackendError::Unavailable));
                assert_eq!(*done, 1_036_200);
            } else if id == 4 {
                if D221 {
                    let result = outcome.result.as_ref().unwrap();
                    assert_eq!(result.finish_reason, FinishReason::Length);
                    assert_eq!(
                        (result.input_tokens, result.output_tokens, result.cache_hit_tokens),
                        (HISTORY as u64, 1, 0)
                    );
                    assert_eq!(m.cold_rows, HISTORY as u32);
                    assert!(m.grants.first().unwrap().0 > 100);
                } else {
                    assert_eq!(outcome.result, Err(BackendError::Rejected(DEADLINE.into())));
                    assert!(m.cold_rows > 0 && m.cold_rows < HISTORY as u32);
                }
            } else {
                let result = outcome.result.as_ref().unwrap();
                assert_eq!(result.finish_reason, FinishReason::Length);
                if id == 1 {
                    assert_eq!((result.input_tokens, result.output_tokens, result.cache_hit_tokens), (15, 1, 0));
                } else {
                    assert_eq!((result.input_tokens, result.output_tokens, result.cache_hit_tokens),
                               (HISTORY as u64, u64::from(LIMIT), WARM as u64));
                    let times: Vec<_> = events.iter().map(|e| e.0).collect();
                    assert_eq!(times[0], if id == 2 { 61_200 } else { 86_200 });
                    let stats = audit(&times, *done);
                    let witness = gap && boundary && !D172 && !D221;
                    assert_eq!(stats.1 > 0, witness);
                    if witness {
                        assert_eq!(stats.0, 399);
                        assert_eq!(times[399] - times[0], 10_000_000);
                        assert!(log[&4].0 > times[399]);
                    } else {
                        assert!(stats.0 >= 400);
                    }
                    if D221 {
                        assert_eq!(stats.1, 0);
                        let cold_events = sinks[3].0.lock().unwrap();
                        let cold_first = cold_events[0].0;
                        let at_cold = events.iter().filter(|e| e.0 <= cold_first).count();
                        assert!(at_cold <= LIMIT as usize);
                    }
                    assert!(stats.3 <= 250_000);
                    summary.push((id, stats, *done));
                }
            }
        }
        let orphan = m.cancels.iter().find(|c| c.2 == 1);
        assert_eq!(orphan.is_some(), gap);
        if let Some(&(step, start, _, pos, width)) = orphan {
            assert_eq!((pos, width), (15, 1));
            if D221 {
                assert!(start >= 1_000_000);
            } else {
                let (p, t): (u64, u64) = if boundary { (41, 1_011_200) } else { (42, 1_031_109) };
                let expiry = case == Case::Expiry;
                assert_eq!(step, p + u64::from(expiry));
                assert_eq!(start, t + if expiry { if boundary { 25_000 } else { 24_960 } } else { 0 });
                assert!(m.grants.iter().any(|g| g.0 == step - 1));
                if !failed {
                    let next = m.grants.iter().find(|g| g.0 == step + 1).unwrap().1;
                    next_grant = Some(next);
                    assert_eq!(next, if D172 { 16 } else if boundary { 51 } else if expiry { 42 } else { 43 });
                }
            }
        }
        if failed {
            assert_eq!(m.emitted, [0, 1, 39, 38, 0]);
            assert_eq!(m.steps, 41);
            assert_eq!(m.cancels.len(), 1);
        } else {
            assert_eq!(m.emitted, [0, 1, LIMIT, LIMIT, u32::from(D221)]);
            assert!(m.steps > 1_000 && m.steps < 12_000);
            let mut ids: Vec<_> = m.cancels.iter().map(|c| c.2).collect();
            ids.sort_unstable();
            if gap {
                assert_eq!(ids, vec![1, 2, 3, 4]);
            } else {
                assert_eq!(ids, vec![2, 3, 4]);
            }
            if D221 {
                assert!((1_000..=3_000).contains(&m.grants.len()));
                assert_eq!(m.cold_rows, HISTORY as u32);
            } else {
                assert_eq!(m.cancels.iter().find(|c| c.2 == 4).unwrap().4, 3);
            }
        }
        println!("D172={D172} D221={D221} case={case:?} decode_us={decode} steps={} grants={} cold_rows={} cold_done_us={} orphan={orphan:?} next_rows={next_grant:?} emitted={:?} streams={summary:?}",
                 m.steps, m.grants.len(), m.cold_rows, log[&4].0, m.emitted);
    }

    #[test]
    fn worker_service_debt() {
        for decode in [10_000, 9_750] {
            for case in [Case::NoGap, Case::Purge, Case::Expiry] {
                replay(case, decode);
            }
        }
        if !D221 {
            replay(Case::FailedPurge, 9_750);
        }
    }
}
