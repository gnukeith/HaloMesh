
    // -----------------------------------------------------------------------
    // mb8 · cohort finish reserve · real-loop fixture
    //
    // Every test drives the production `EngineWorker` against a synchronous
    // mock engine. The mock only supplies the engine boundary; selection,
    // chunk math, staging counts, progress accounting, the mixed gate, the
    // refusal, cancellation and drain all run the real code.
    // -----------------------------------------------------------------------

    #[derive(Default)]
    struct Mb8Mock {
        batches: usize,
        staged: usize,
        prefills: Vec<(u32, u32, u32, u8)>,
        emitted: std::collections::HashMap<u32, u32>,
        interrupt: Option<Arc<AtomicBool>>,
        interrupt_at: Option<usize>,
        fatal_after: Option<usize>,
    }

    unsafe extern "C" fn mb8_stage(ctx: *mut c_void, _: u32, _: *const u32, count: u32) -> c_int {
        // SAFETY: the local mock outlives every synchronous stage call.
        unsafe {
            (*ctx.cast::<Mb8Mock>()).staged = count as usize;
        }
        0
    }

    unsafe extern "C" fn mb8_step(
        ctx: *mut c_void,
        batch: *const HmStepBatch,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> c_int {
        // SAFETY: both arguments are held by the test for this entire call.
        let mock = unsafe { &mut *ctx.cast::<Mb8Mock>() };
        let batch = unsafe { &*batch };
        mock.batches += 1;
        if mock.fatal_after.is_some_and(|limit| mock.batches >= limit) {
            return HM_ENGINE_E_HIP;
        }
        if mock.interrupt_at == Some(mock.batches) {
            if let Some(cancel) = mock.interrupt.take() {
                cancel.store(true, Ordering::Release);
            }
        }
        for i in 0..batch.n_slots as usize {
            let s = batch.slots[i];
            if s.kind == HM_STEP_KIND_PREFILL {
                if (s.token_offset as usize + s.token_count as usize) > mock.staged {
                    return -1;
                }
                mock.prefills
                    .push((s.seq_id, s.pos, u32::from(s.token_count), s.flags));
            }
            if s.flags & HM_STEP_FLAG_EMIT != 0 {
                let index = mock.emitted.entry(s.seq_id).or_insert(0);
                let e = HmTokenEvent {
                    seq_id: s.seq_id,
                    token_id: 1000 + i as u32,
                    index: *index,
                    flags: 0,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: i as u32,
                };
                *index += 1;
                // SAFETY: the event and the supplied callback context are live synchronously.
                if unsafe { cb(cb_ctx, &e) } != 0 {
                    return -1;
                }
            }
        }
        0
    }

    fn mb8_worker(mock: &mut Mb8Mock) -> EngineWorker {
        EngineWorker::new(WorkerConfig {
            engine: EngineHandle {
                ctx: (&mut *mock as *mut Mb8Mock).cast(),
                step_batch: mb8_step,
            },
            ext: FfiExtensions {
                stage_prefill_tokens: Some(mb8_stage),
                ..Default::default()
            },
            attach_prefix_ex: None,
            set_seq_images_scoped: None,
            get_parked_state: None,
            purge_scope: None,
            engine_health: None,
            eos_token_id: 0,
            spec_enabled: true,
            prefix_cache_enabled: false,
            mixed_batch_enabled: true,
            max_batch_seqs: DEFAULT_MAX_BATCH_SEQS,
            latency_budget: LatencyBudget::default(),
            solo_prefill_chunk: DEFAULT_SOLO_PREFILL_CHUNK,
            text_mode: false,
            broken: Arc::new(AtomicBool::new(false)),
            queue: JobQueue::new(),
            fabric_gate: Arc::new(FabricGate::new()),
            speculator: None,
            session_max_parked: 16,
            session_ttl: Duration::from_secs(60),
        })
    }

    fn mb8_job(
        id: u32,
        total: usize,
        max_tokens: u32,
        outcomes: &Arc<Mutex<Vec<(u32, &'static str, u64)>>>,
        expected: usize,
        queue: &Arc<JobQueue>,
        broken: &Arc<AtomicBool>,
    ) -> Job {
        let mut job = adaptive_seq(id, total).job;
        let q = Arc::get_mut(&mut job.request).unwrap();
        q.max_tokens = max_tokens;
        q.armor_enabled = true;
        for (j, v) in q.input_tokens.iter_mut().enumerate() {
            *v = 256 + (j as u32 % 10000) + 11000 * id;
        }
        let done = outcomes.clone();
        let queue = queue.clone();
        job.completion = Some(GuardedCompletion::new(
            Box::new(move |result| {
                let (reason, count) = match result.result {
                    Err(BackendError::Cancelled) => ("cancel", 0),
                    Err(BackendError::Rejected(ref why))
                        if why == "mixed prefill cannot meet decode or progress deadline" =>
                    {
                        ("deadline", 0)
                    }
                    Err(BackendError::Rejected(_)) => ("fatal", 0),
                    Err(BackendError::Unavailable) => ("unavailable", 0),
                    Ok(output) if output.finish_reason == FinishReason::Length => {
                        ("budget", output.output_tokens)
                    }
                    other => panic!("unexpected completion {:?}", other),
                };
                let mut log = done.lock().unwrap();
                log.push((id, reason, count));
                if log.len() == expected {
                    assert!(queue.close_and_drain().is_empty());
                }
            }),
            broken.clone(),
        ));
        job
    }

    fn mb8_lease(running: &Arc<Mutex<u32>>, budget: &Arc<Mutex<crate::prefix::MemoryBudget>>) -> AdmissionLease {
        AdmissionLease::new(running.clone(), budget.clone())
    }

    /// All-success control: eight simultaneous 409,600-token prompts, each
    /// generating 8,192 tokens. The reference completes one and terminally
    /// refuses seven; the reserve must serve all eight.
    #[test]
    fn mb8_cohort_finish_serves_every_cold_sequence() {
        let mut mock = Mb8Mock::default();
        let worker = mb8_worker(&mut mock);
        let running = Arc::new(Mutex::new(8u32));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let outcomes = Arc::new(Mutex::new(Vec::<(u32, &'static str, u64)>::new()));
        let broken = worker.broken.clone();
        let at = Instant::now();
        for id in 1..=8u32 {
            let mut job = mb8_job(id, COLD_PREFILL, 8192, &outcomes, 8, &worker.queue, &broken);
            let mut lease = mb8_lease(&running, &budget);
            lease.admitted_at = at;
            job.lease = Some(Arc::new(lease));
            assert!(worker.queue.push(job).is_ok());
        }
        worker.run();
        let mut result = outcomes.lock().unwrap().clone();
        result.sort_unstable();
        assert!(!broken.load(Ordering::Acquire));
        assert_eq!(result.len(), 8);
        assert_eq!(*running.lock().unwrap(), 0);
        for id in 1..=8u32 {
            assert_eq!(result[(id - 1) as usize], (id, "budget", 8192));
        }
        // 792 rotation grants plus the 8 held final chunks.
        assert_eq!(mock.prefills.len(), 800);
        // 800 pure grants, 8191 lockstep decode steps and one cancel step.
        assert_eq!(mock.batches, 800 + 8191 + 1);
        assert_eq!(mock.emitted.len(), 8);
        for id in 1..=8u32 {
            assert_eq!(mock.emitted[&id], 8192);
        }
        // Every dispatched grant is the shipped grant for that sequence: the
        // reserve may only reorder, never reshape.
        let mut seen: std::collections::HashMap<u32, Vec<(u32, u32, u8)>> =
            std::collections::HashMap::new();
        for &(seq, pos, count, flags) in &mock.prefills {
            seen.entry(seq).or_default().push((pos, count, flags));
        }
        for id in 1..=8u32 {
            let rows = seen.get(&id).expect("every sequence prefilled");
            assert_eq!(rows.len(), 100);
            for (i, &(pos, count, flags)) in rows.iter().enumerate() {
                assert_eq!((pos, count), (4096 * i as u32, 4096));
                let mut expected = 0u8;
                if i == 0 {
                    expected |= HM_STEP_FLAG_FIRST_PREFILL;
                }
                if i == 99 {
                    expected |= HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT;
                }
                assert_eq!(flags, expected, "seq {id} grant {i}");
            }
        }
    }

    /// All-loss control: one non-cold admission makes the joint finish
    /// infeasible, so the reserve must never engage and the shipped outcome
    /// must be reproduced exactly.
    #[test]
    fn mb8_reserve_is_off_when_a_non_cold_sequence_is_admitted() {
        let mut mock = Mb8Mock::default();
        let worker = mb8_worker(&mut mock);
        let running = Arc::new(Mutex::new(9u32));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let outcomes = Arc::new(Mutex::new(Vec::<(u32, &'static str, u64)>::new()));
        let broken = worker.broken.clone();
        let at = Instant::now();
        for id in 1..=9u32 {
            let (total, max_tokens) = if id == 9 {
                (SHORT_PREFILL, 4)
            } else {
                (COLD_PREFILL, 8192)
            };
            let mut job = mb8_job(id, total, max_tokens, &outcomes, 9, &worker.queue, &broken);
            let mut lease = mb8_lease(&running, &budget);
            lease.admitted_at = at;
            job.lease = Some(Arc::new(lease));
            assert!(worker.queue.push(job).is_ok());
        }
        worker.run();
        let mut result = outcomes.lock().unwrap().clone();
        result.sort_unstable();
        assert!(!broken.load(Ordering::Acquire));
        assert_eq!(result.len(), 9);
        assert_eq!(*running.lock().unwrap(), 0);
        for id in 1..=8u32 {
            assert_eq!(result[(id - 1) as usize], (id, "deadline", 0));
        }
        assert_eq!(result[8], (9, "budget", 4));
        // The short prompt took the only pure grant; no cold grant was issued.
        assert_eq!(mock.prefills.len(), 1);
        assert_eq!(
            mock.prefills[0],
            (
                9,
                0,
                SHORT_PREFILL as u32,
                HM_STEP_FLAG_FIRST_PREFILL | HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT
            )
        );
    }

    /// Censored control: the observation ends after the reserve has finished
    /// and 100 decode steps have run. No sequence may be reported as refused
    /// by the deadline, and none may be reported as complete.
    #[test]
    fn mb8_truncated_observation_never_reports_a_deadline_refusal() {
        let mut mock = Mb8Mock {
            fatal_after: Some(900),
            ..Default::default()
        };
        let worker = mb8_worker(&mut mock);
        let running = Arc::new(Mutex::new(8u32));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let outcomes = Arc::new(Mutex::new(Vec::<(u32, &'static str, u64)>::new()));
        let broken = worker.broken.clone();
        let at = Instant::now();
        for id in 1..=8u32 {
            let mut job = mb8_job(id, COLD_PREFILL, 8192, &outcomes, 8, &worker.queue, &broken);
            let mut lease = mb8_lease(&running, &budget);
            lease.admitted_at = at;
            job.lease = Some(Arc::new(lease));
            assert!(worker.queue.push(job).is_ok());
        }
        worker.run();
        let mut result = outcomes.lock().unwrap().clone();
        result.sort_unstable();
        assert_eq!(result.len(), 8);
        for (id, reason, count) in &result {
            assert_eq!(*reason, "fatal", "seq {id}");
            assert_eq!(*count, 0);
        }
        assert_eq!(mock.prefills.len(), 800);
        assert_eq!(mock.batches, 900);
        for id in 1..=8u32 {
            assert_eq!(mock.emitted[&id], 101);
        }
    }

    /// Cancellation and re-entry: a touched sequence cancels through the
    /// engine, the returning request carries a new reservation anchor, and the
    /// reserve keeps serving the cohort it can still finish.
    #[test]
    fn mb8_cancellation_and_reentry_keep_the_cohort_servable() {
        let mut mock = Mb8Mock {
            interrupt_at: Some(150),
            ..Default::default()
        };
        let worker = mb8_worker(&mut mock);
        let running = Arc::new(Mutex::new(8u32));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
        ));
        let outcomes = Arc::new(Mutex::new(Vec::<(u32, &'static str, u64)>::new()));
        let broken = worker.broken.clone();
        let at = Instant::now();
        let mut jobs = Vec::new();
        for id in 1..=8u32 {
            jobs.push(mb8_job(id, COLD_PREFILL, 8192, &outcomes, 9, &worker.queue, &broken));
        }
        // Sequence 2 is cancelled at batch 150, inside its own rotation run,
        // so it has a touched grant and must cancel through the engine.
        mock.interrupt = Some(jobs[1].request.cancel.clone());
        let prior = jobs[1].completion.take().expect("completion");
        let mut returning = mb8_job(9, COLD_PREFILL, 8192, &outcomes, 9, &worker.queue, &broken);
        let queue = worker.queue.clone();
        let reserve = running.clone();
        let memory = budget.clone();
        jobs[1].completion = Some(GuardedCompletion::new(
            Box::new(move |outcome| {
                assert!(matches!(outcome.result, Err(BackendError::Cancelled)));
                prior.complete(outcome);
                *reserve.lock().unwrap() += 1;
                let mut lease = AdmissionLease::new(reserve.clone(), memory.clone());
                lease.admitted_at = Instant::now();
                returning.lease = Some(Arc::new(lease));
                assert!(queue.push(returning).is_ok());
            }),
            broken.clone(),
        ));
        for mut job in jobs {
            let mut lease = mb8_lease(&running, &budget);
            lease.admitted_at = at;
            job.lease = Some(Arc::new(lease));
            assert!(worker.queue.push(job).is_ok());
        }
        worker.run();
        let mut result = outcomes.lock().unwrap().clone();
        result.sort_unstable();
        assert!(!broken.load(Ordering::Acquire));
        assert_eq!(result.len(), 9);
        assert_eq!(*running.lock().unwrap(), 0);
        assert_eq!(result[1], (2, "cancel", 0));
        for (id, reason, count) in &result {
            if *id == 2 {
                continue;
            }
            assert_eq!(*reason, "budget", "seq {id}");
            assert_eq!(*count, 8192, "seq {id}");
        }
        for id in [1u32, 3, 4, 5, 6, 7, 8, 9] {
            assert_eq!(mock.emitted[&id], 8192, "seq {id}");
        }
    }

    /// The reserve never touches the mixed gate: the shipped warm-age grid and
    /// the shipped refusal still decide.
    #[test]
    fn mb8_mixed_gate_and_stale_age_are_unchanged() {
        let mut active = [adaptive_seq(1, 409_600), adaptive_seq(2, 409_600)];
        active[0].prefill_done = true;
        let anchor = Instant::now();
        active[1].progress_at = anchor;
        let check = |us: u64, row_us: u64, age_ns: u64| {
            EngineWorker::adaptive_chunk(
                &active,
                &[0],
                1,
                1,
                anchor + Duration::from_nanos(age_ns),
                MixedBudget {
                    decode: Duration::from_micros(us),
                    row: Duration::from_micros(row_us),
                    step: Duration::from_micros(LatencyBudget::default().step_budget_us()),
                    cap: 512,
                },
            )
        };
        for (age, expected) in [
            (0, Some(51)),
            (225_000_000, Some(51)),
            (225_000_001, Some(50)),
            (233_750_000, Some(16)),
            (233_750_001, None),
            (250_000_000, None),
        ] {
            assert_eq!(check(10_000, 250, age), expected.map(|v| (1, v)));
        }
        for row in [10, 250, 1390] {
            assert_eq!(check(70_400, row, 0), None);
        }
    }

    /// The reserve predicates themselves, including the fail-closed cases.
    #[test]
    fn mb8_reserve_predicates_fail_closed() {
        let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
        assert!(EngineWorker::cohort_finish_reserved(&active));
        // A lone unfinished sequence never waits for itself.
        active[1].prefill_done = true;
        assert!(!EngineWorker::cohort_finish_reserved(&active));
        // A decoder disables the reserve.
        active[1].terminal = Some(Err(BackendError::Cancelled));
        active[1].prefill_done = false;
        active.push(adaptive_seq(3, COLD_PREFILL));
        active[1].terminal = None;
        active[1].prefill_done = true;
        assert!(!EngineWorker::cohort_finish_reserved(&active));
        // A non-cold, a mixed and a YOCO prefill each disable the reserve.
        let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
        active[1].total = SHORT_PREFILL;
        assert!(!EngineWorker::cohort_finish_reserved(&active));
        let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
        active[1].prefill_mixed = true;
        assert!(!EngineWorker::cohort_finish_reserved(&active));
        let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
        active[1].prefill_yoco = true;
        assert!(!EngineWorker::cohort_finish_reserved(&active));
        // Release: nothing held is a no-op, a held cohort with rows left waits,
        // and a fully consumed cohort is released.
        let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
        assert!(!EngineWorker::release_finished_cohort(&mut active));
        active[0].prefill_offset = active[0].total;
        assert!(!EngineWorker::release_finished_cohort(&mut active));
        assert!(!active[0].prefill_done);
        active[1].prefill_offset = active[1].total;
        assert!(EngineWorker::release_finished_cohort(&mut active));
        assert!(active[0].prefill_done && active[1].prefill_done);
    }
