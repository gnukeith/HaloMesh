    // ---------------------------------------------------------------------
    // mb7 - isolated real-loop checks for the pure-prefill admission
    // interleave and for progress accounting after successful processing.
    //
    // Every fixture is deterministic: the engine boundary is a synchronous
    // mock, ages come from explicit lease anchors, and mixed-path costs are
    // injected through `EmaState`. Nothing here measures a rate, and no
    // default prior is changed.
    // ---------------------------------------------------------------------

    #[derive(Default)]
    struct Mb7Mock {
        batches: usize,
        stages: usize,
        staged: usize,
        fail_stage_at: Option<usize>,
        fail_step_at: Option<usize>,
        prefills: Vec<(u32, u32, u32)>,
        emitted: std::collections::HashMap<u32, u32>,
    }

    unsafe extern "C" fn mb7_stage(ctx: *mut c_void, _: u32, _: *const u32, count: u32) -> c_int {
        // SAFETY: the local mock outlives every synchronous stage/step callback.
        unsafe {
            let mock = &mut *ctx.cast::<Mb7Mock>();
            mock.stages += 1;
            if mock.fail_stage_at == Some(mock.stages) {
                return -1;
            }
            mock.staged = count as usize;
        }
        0
    }

    unsafe extern "C" fn mb7_step(
        ctx: *mut c_void,
        batch: *const HmStepBatch,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> c_int {
        // SAFETY: both arguments are held by the test for this entire call.
        unsafe {
            let mock = &mut *ctx.cast::<Mb7Mock>();
            let batch = &*batch;
            mock.batches += 1;
            if mock.fail_step_at == Some(mock.batches) {
                return -1;
            }
            for index in 0..batch.n_slots as usize {
                let slot = batch.slots[index];
                if slot.kind == HM_STEP_KIND_PREFILL {
                    if (slot.token_offset as usize + slot.token_count as usize) > mock.staged {
                        return -1;
                    }
                    mock.prefills
                        .push((slot.seq_id, slot.pos, u32::from(slot.token_count)));
                }
                if slot.flags & HM_STEP_FLAG_EMIT != 0 {
                    let emitted = mock.emitted.entry(slot.seq_id).or_insert(0);
                    let event = HmTokenEvent {
                        seq_id: slot.seq_id,
                        token_id: 1000 + index as u32,
                        index: *emitted,
                        flags: 0,
                        step_id: batch.step_id,
                        text: std::ptr::null(),
                        text_len: 0,
                        slot_index: index as u32,
                    };
                    *emitted += 1;
                    if cb(cb_ctx, &event) != 0 {
                        return -1;
                    }
                }
            }
            0
        }
    }

    fn mb7_worker(mock: &mut Mb7Mock) -> EngineWorker {
        EngineWorker::new(WorkerConfig {
            engine: EngineHandle {
                ctx: (mock as *mut Mb7Mock).cast(),
                step_batch: mb7_step,
            },
            ext: FfiExtensions {
                stage_prefill_tokens: Some(mb7_stage),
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

    #[test]
    fn mb7_pure_prefill_interleaves_initial_grants() {
        let mut mock = Mb7Mock::default();
        let mut worker = mb7_worker(&mut mock);
        let at = Instant::now();
        let mut active: Vec<ActiveSeq> = (1..=8u32)
            .map(|id| {
                let mut seq = adaptive_seq(id, COLD_PREFILL);
                seq.progress_at = at;
                seq
            })
            .collect();
        let mut cancels: Vec<PendingCancel> = Vec::new();
        let mut cursor = 1u32;

        for _ in 0..8 {
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
        }

        // No monopoly: after eight pure steps every admitted sequence holds its
        // initial grant, oldest anchor first.
        assert_eq!(mock.prefills.len(), 8);
        for (index, &(seq_id, pos, rows)) in mock.prefills.iter().enumerate() {
            assert_eq!(seq_id, index as u32 + 1);
            assert_eq!(pos, 0);
            assert_eq!(rows, DEFAULT_SOLO_PREFILL_CHUNK as u32);
        }
        for seq in &active {
            assert_eq!(seq.prefill_offset, DEFAULT_SOLO_PREFILL_CHUNK);
            assert!(!seq.prefill_done);
            assert!(seq.terminal.is_none());
            assert!(seq.progress_at > at, "a successful step must be accounted");
        }

        // With no eligible initial grant left, the shipped order resumes.
        worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
        assert_eq!(mock.prefills.len(), 9);
        assert_eq!(
            mock.prefills[8],
            (
                1,
                DEFAULT_SOLO_PREFILL_CHUNK as u32,
                DEFAULT_SOLO_PREFILL_CHUNK as u32
            )
        );
        assert!(cancels.is_empty());
    }

    #[test]
    fn mb7_interleave_keeps_finishing_and_yoco_prefills() {
        // A candidate that can finish in this step is never delayed.
        {
            let mut mock = Mb7Mock::default();
            let mut worker = mb7_worker(&mut mock);
            let at = Instant::now();
            let mut active = vec![adaptive_seq(1, 8192), adaptive_seq(2, COLD_PREFILL)];
            active[0].prefill_offset = DEFAULT_SOLO_PREFILL_CHUNK;
            active[0].progress_at = at;
            active[1].progress_at = at;
            let mut cancels: Vec<PendingCancel> = Vec::new();
            let mut cursor = 2u32;
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
            assert_eq!(mock.prefills.len(), 1);
            assert_eq!(
                mock.prefills[0],
                (
                    1,
                    DEFAULT_SOLO_PREFILL_CHUNK as u32,
                    DEFAULT_SOLO_PREFILL_CHUNK as u32
                )
            );
            assert!(active[0].prefill_done);
            assert_eq!(active[1].prefill_offset, 0);
            assert_eq!(active[1].progress_at, at);
        }

        // An in-progress YOCO prefill still finishes solo.
        {
            let mut mock = Mb7Mock::default();
            let mut worker = mb7_worker(&mut mock);
            let at = Instant::now();
            let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
            active[0].prefill_offset = DEFAULT_SOLO_PREFILL_CHUNK;
            active[0].prefill_yoco = true;
            active[0].progress_at = at;
            active[1].progress_at = at;
            let mut cancels: Vec<PendingCancel> = Vec::new();
            let mut cursor = 2u32;
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
            assert_eq!(mock.prefills.len(), 1);
            assert_eq!(mock.prefills[0].0, 1);
            assert!(active[0].prefill_yoco);
            assert_eq!(active[1].prefill_offset, 0);
        }
    }

    #[test]
    fn mb7_failed_pure_steps_never_account_progress() {
        // A failed staging call consumes no engine step and stamps nothing.
        {
            let mut mock = Mb7Mock {
                fail_stage_at: Some(1),
                ..Mb7Mock::default()
            };
            let mut worker = mb7_worker(&mut mock);
            let at = Instant::now();
            let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
            active[0].progress_at = at;
            active[1].progress_at = at;
            let mut cancels: Vec<PendingCancel> = Vec::new();
            let mut cursor = 1u32;
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
            assert_eq!(mock.batches, 0);
            let terminal = active[0].terminal.as_ref();
            assert!(matches!(
                terminal,
                Some(Err(BackendError::Rejected(why)))
                    if why.starts_with("hm_engine_stage_prefill_tokens failed")
            ));
            assert_eq!(active[0].prefill_offset, 0);
            assert_eq!(active[0].progress_at, at);
            assert_eq!(active[1].progress_at, at);
        }

        // An exhausted step id fails closed before anything is staged.
        {
            let mut mock = Mb7Mock::default();
            let mut worker = mb7_worker(&mut mock);
            worker.next_step_id = u64::MAX;
            let at = Instant::now();
            let mut active = vec![adaptive_seq(1, COLD_PREFILL)];
            active[0].progress_at = at;
            let mut cancels: Vec<PendingCancel> = Vec::new();
            let mut cursor = 1u32;
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
            assert_eq!(mock.batches, 0);
            assert_eq!(mock.stages, 0);
            let terminal = active[0].terminal.as_ref();
            assert!(matches!(
                terminal,
                Some(Err(BackendError::Rejected(why))) if why == "engine step id space exhausted"
            ));
            assert_eq!(active[0].progress_at, at);
            assert_eq!(active[0].prefill_offset, 0);
        }

        // A failed engine step records no grant and aborts the work.
        {
            let mut mock = Mb7Mock {
                fail_step_at: Some(2),
                ..Mb7Mock::default()
            };
            let mut worker = mb7_worker(&mut mock);
            let at = Instant::now();
            let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, COLD_PREFILL)];
            active[0].progress_at = at;
            active[1].progress_at = at;
            let mut cancels: Vec<PendingCancel> = Vec::new();
            let mut cursor = 1u32;
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
            assert_eq!(mock.batches, 1);
            assert_eq!(mock.prefills.len(), 1);
            assert!(active[0].progress_at > at);
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
            assert!(mock.batches >= 2);
            assert_eq!(mock.prefills.len(), 1, "the failed step must record no grant");
            assert!(active.is_empty(), "a failed engine step must abort the work");
            assert!(cancels.is_empty());
        }
    }

    #[test]
    fn mb7_mixed_gate_and_stale_age_are_unchanged() {
        // A stale age is still refused, and a refusal consumes no engine step.
        {
            let mut mock = Mb7Mock::default();
            let mut worker = mb7_worker(&mut mock);
            worker.ema = EmaState {
                decode_step_us: 10_000,
                prefill_us_per_tok: 250,
            };
            let at = Instant::now() - Duration::from_millis(251);
            let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, 1)];
            active[1].prefill_done = true;
            active[0].progress_at = at;
            active[1].progress_at = at;
            let mut cancels: Vec<PendingCancel> = Vec::new();
            let mut cursor = 1u32;
            worker.run_mixed_batch(&mut active, &mut cancels, &mut cursor);
            assert_eq!(mock.batches, 0);
            assert!(mock.prefills.is_empty());
            let terminal = active[0].terminal.as_ref();
            assert!(matches!(
                terminal,
                Some(Err(BackendError::Rejected(why)))
                    if why == "mixed prefill cannot meet decode or progress deadline"
            ));
            assert_eq!(active[0].prefill_offset, 0);
            assert_eq!(active[0].progress_at, at, "a refusal must never re-stamp");
        }

        // A fresh age grants exactly the 51 rows H's own fixture produces.
        {
            let mut mock = Mb7Mock::default();
            let mut worker = mb7_worker(&mut mock);
            worker.ema = EmaState {
                decode_step_us: 10_000,
                prefill_us_per_tok: 250,
            };
            let at = Instant::now();
            let mut active = vec![adaptive_seq(1, COLD_PREFILL), adaptive_seq(2, 1)];
            active[1].prefill_done = true;
            active[0].progress_at = at;
            active[1].progress_at = at;
            let mut cancels: Vec<PendingCancel> = Vec::new();
            let mut cursor = 1u32;
            worker.run_mixed_batch(&mut active, &mut cancels, &mut cursor);
            assert_eq!(mock.batches, 1);
            assert_eq!(mock.prefills, vec![(1, 0, 51)]);
            assert_eq!(active[0].prefill_offset, 51);
            assert!(active[0].prefill_mixed);
            assert!(active[0].progress_at > at);
            assert!(active[0].terminal.is_none());
            assert!(active[1].terminal.is_none());
            assert_eq!(active[1].count, 1);
        }
    }

    #[test]
    fn mb7_cancellation_and_reentry_keep_admission_honest() {
        let mut mock = Mb7Mock::default();
        let mut worker = mb7_worker(&mut mock);
        let running = Arc::new(Mutex::new(2u32));
        let budget = Arc::new(Mutex::new(
            crate::prefix::MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000)
                .expect("budget"),
        ));
        let first_at = Instant::now();
        let mut jobs: Vec<_> = (1..=2u32)
            .map(|id| {
                let mut job = adaptive_seq(id, COLD_PREFILL).job;
                let mut lease = AdmissionLease::new(running.clone(), budget.clone());
                lease.admitted_at = first_at;
                job.lease = Some(Arc::new(lease));
                job
            })
            .collect();
        for job in jobs.drain(..) {
            assert!(worker.queue.push(job).is_ok());
        }

        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut cancels: Vec<PendingCancel> = Vec::new();
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 2);
        assert!(active.iter().all(|seq| seq.progress_at == first_at));
        assert!(active.iter().all(|seq| !seq.touched_engine));

        // One real pure step: sequence 1 takes the initial grant.
        let mut cursor = 1u32;
        worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
        assert_eq!(mock.prefills.len(), 1);
        assert_eq!(mock.prefills[0].0, 1);
        assert!(active[0].progress_at > first_at);
        assert_eq!(active[1].progress_at, first_at);

        // The ungranted sequence is cancelled exactly as the loop marks it.
        active[1].cancel.store(true, Ordering::Release);
        active[1].terminal = Some(Err(BackendError::Cancelled));
        worker.drain_terminals(&mut active, &mut cancels);
        assert_eq!(active.len(), 1);
        assert!(
            cancels.is_empty(),
            "an ungranted cancellation needs no engine cancel"
        );

        // A cancelled sequence is never interleaved back into admission.
        worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
        assert_eq!(mock.prefills.len(), 2);
        assert_eq!(mock.prefills[1].0, 1);

        // The granted sequence is cancelled: its cancel goes through the engine.
        active[0].cancel.store(true, Ordering::Release);
        active[0].terminal = Some(Err(BackendError::Cancelled));
        worker.drain_terminals(&mut active, &mut cancels);
        assert!(active.is_empty());
        assert_eq!(cancels.len(), 1, "a touched sequence cancels through the engine");
        assert!(worker.execute_cancels(&mut cancels).is_none());
        assert!(cancels.is_empty());

        // Re-entry carries a new reservation anchor and is eligible again.
        let reentry_at = Instant::now();
        let mut returning = adaptive_seq(3, COLD_PREFILL).job;
        let mut lease = AdmissionLease::new(running.clone(), budget.clone());
        lease.admitted_at = reentry_at;
        returning.lease = Some(Arc::new(lease));
        assert!(worker.queue.push(returning).is_ok());
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].progress_at, reentry_at);
        assert_eq!(active[0].prefill_offset, 0);
        worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
        assert_eq!(mock.prefills.len(), 3);
        assert_eq!(
            mock.prefills[2],
            (3, 0, DEFAULT_SOLO_PREFILL_CHUNK as u32)
        );
        assert!(active[0].progress_at > reentry_at);
        assert!(!worker.broken.load(Ordering::Acquire));
    }
