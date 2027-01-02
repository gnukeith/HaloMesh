
    // ===================== D67 DecodeWindow accounting tests =====================
    struct D67Mock {
        decode_tokens: u32,
        per_seq_tokens: HashMap<u32, u32>,
        emitted: HashMap<u32, u32>,
        prefills: Vec<(u32, usize)>,
        pure_decode_steps: usize,
        mixed_steps: usize,
        step_calls: usize,
        stage_calls: usize,
        fail_next_step: bool,
        fail_next_stage: bool,
    }

    impl D67Mock {
        fn new(decode_tokens: u32) -> Self {
            Self {
                decode_tokens,
                per_seq_tokens: HashMap::new(),
                emitted: HashMap::new(),
                prefills: Vec::new(),
                pure_decode_steps: 0,
                mixed_steps: 0,
                step_calls: 0,
                stage_calls: 0,
                fail_next_step: false,
                fail_next_stage: false,
            }
        }

        fn set_seq_tokens(&mut self, id: u32, tokens: u32) {
            self.per_seq_tokens.insert(id, tokens);
        }
    }

    extern "C" fn d67_stage(
        ctx: *mut c_void,
        _slot: u32,
        _tokens: *const u32,
        _count: u32,
    ) -> c_int {
        // SAFETY: test owns D67Mock for the worker lifetime.
        let mock = unsafe { &mut *ctx.cast::<D67Mock>() };
        mock.stage_calls += 1;
        if mock.fail_next_stage {
            mock.fail_next_stage = false;
            return 1;
        }
        0
    }

    extern "C" fn d67_step(
        ctx: *mut c_void,
        batch: *const HmStepBatch,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> c_int {
        // SAFETY: test owns D67Mock and EngineWorker supplies a live batch/callback.
        let mock = unsafe { &mut *ctx.cast::<D67Mock>() };
        mock.step_calls += 1;
        if mock.fail_next_step {
            mock.fail_next_step = false;
            return 1;
        }
        let batch = unsafe { &*batch };
        let mut n_prefill = 0usize;
        let mut n_decode = 0usize;
        for i in 0..batch.n_slots as usize {
            let slot = &batch.slots[i];
            match slot.kind {
                HM_STEP_KIND_PREFILL => {
                    n_prefill += 1;
                    mock.prefills.push((slot.seq_id, slot.token_count as usize));
                }
                HM_STEP_KIND_DECODE => n_decode += 1,
                _ => continue,
            }
            if slot.flags & HM_STEP_FLAG_EMIT == 0 {
                continue;
            }
            let count = if slot.kind == HM_STEP_KIND_DECODE {
                let want = *mock
                    .per_seq_tokens
                    .get(&slot.seq_id)
                    .unwrap_or(&mock.decode_tokens);
                let already = *mock.emitted.get(&slot.seq_id).unwrap_or(&0);
                want.min(8_192u32.saturating_sub(already))
            } else {
                1
            };
            for j in 0..count {
                let next = mock.emitted.entry(slot.seq_id).or_insert(0);
                let index = *next;
                *next += 1;
                let event = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 100 + j,
                    index,
                    flags: 0,
                    step_id: batch.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: i as u32,
                };
                // SAFETY: event and callback context stay live for the synchronous call.
                if unsafe { cb(cb_ctx, &event) } != 0 {
                    return -1;
                }
            }
        }
        if n_prefill > 0 && n_decode > 0 {
            mock.mixed_steps += 1;
        } else if n_decode > 0 {
            mock.pure_decode_steps += 1;
        }
        0
    }

    fn d67_worker(mock: &mut D67Mock) -> EngineWorker {
        EngineWorker::new(WorkerConfig {
            engine: EngineHandle {
                ctx: (mock as *mut D67Mock).cast::<c_void>(),
                step_batch: d67_step,
            },
            ext: FfiExtensions {
                stage_prefill_tokens: Some(d67_stage),
                ..FfiExtensions::default()
            },
            attach_prefix_ex: None,
            set_seq_images_scoped: None,
            get_parked_state: None,
            purge_scope: None,
            engine_health: None,
            eos_token_id: 0,
            spec_enabled: false,
            prefix_cache_enabled: false,
            mixed_batch_enabled: true,
            adaptive_mixed_all: true,
            max_batch_seqs: 8,
            latency_budget: LatencyBudget {
                step_budget_ms: 250.0,
                min_chunk: 128,
                max_chunk: 512,
            },
            solo_prefill_chunk: 8_192,
            text_mode: false,
            broken: Arc::new(AtomicBool::new(false)),
            queue: JobQueue::new(),
            fabric_gate: Arc::new(FabricGate::new()),
            speculator: None,
            session_max_parked: 8,
            session_ttl: Duration::from_secs(60),
        })
    }

    fn d67_warm(worker: &mut EngineWorker) {
        worker.ema.decode_step_us = 10_000;
        worker.ema.prefill_us_per_tok = 250;
        worker.ema.decode_tok_per_step_x100 = 100;
    }

    fn d67_cold(id: u32, total: usize, max_tokens: u32) -> ActiveSeq {
        let mut seq = adaptive_seq(id, total);
        seq.max_tokens = max_tokens;
        let req = Arc::get_mut(&mut seq.job.request).expect("sole request owner");
        req.max_tokens = max_tokens;
        req.prefill_chunk = 512;
        seq.progress_at = Instant::now();
        seq
    }

    fn d67_decoder(id: u32) -> ActiveSeq {
        let mut seq = adaptive_seq(id, 1);
        seq.prefill_done = true;
        seq.max_tokens = 1_000_000;
        Arc::get_mut(&mut seq.job.request)
            .expect("sole request owner")
            .max_tokens = 1_000_000;
        seq
    }

    #[test]
    fn d67_original_mixed_to_pure_records_decode_window() {
        let mut mock = D67Mock::new(1);
        let mut worker = d67_worker(&mut mock);
        d67_warm(&mut worker);
        let mut cold = d67_cold(1, COLD_PREFILL, 8_192);
        cold.progress_at = Instant::now();
        let decoder = d67_decoder(2);
        let mut active = vec![cold, decoder];
        let mut pending = Vec::new();
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        let mixed_step = active[1].window.test_step();
        let mixed_entries = active[1].window.test_entries();
        assert_eq!(mixed_entries, 1, "mixed step should record one decode token");
        assert!(!active[0].prefill_done);
        active.remove(0);
        let before_step = worker.next_step_id;
        worker.run_decode_batch(&mut active, &mut pending);
        assert!(worker.next_step_id > before_step);
        let pure_step = active[0].window.test_step();
        let pure_entries = active[0].window.test_entries();
        assert_eq!(
            pure_step,
            mixed_step + 1,
            "pure decode step did not advance window step"
        );
        assert_eq!(
            pure_entries,
            mixed_entries + 1,
            "pure decode step did not record: mixed_step={mixed_step} pure_step={pure_step} \
             window_entries={mixed_entries}->{pure_entries}"
        );
        assert!(active[0].terminal.is_none());
    }

    #[test]
    fn d67_pure_to_mixed_preserves_per_session_history() {
        let mut mock = D67Mock::new(1);
        mock.set_seq_tokens(3, 2);
        let mut worker = d67_worker(&mut mock);
        let a = d67_decoder(2);
        let b = d67_decoder(3);
        let mut active = vec![a, b];
        let mut pending = Vec::new();
        for _ in 0..2 {
            worker.run_decode_batch(&mut active, &mut pending);
        }
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (2, 2)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (2, 4)
        );
        d67_warm(&mut worker);
        let mut cold = d67_cold(1, 5_680, 8_192);
        cold.progress_at = Instant::now();
        active.insert(0, cold);
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert!(!mock.prefills.is_empty(), "cold prefill must advance");
        let chunk = mock.prefills.last().map(|p| p.1).unwrap_or(0);
        assert!(chunk >= HM_MIXED_PREFILL_CHUNK_MIN);
        assert_eq!(active[0].prefill_offset, chunk);
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (3, 3)
        );
        assert_eq!(
            (active[2].window.test_step(), active[2].window.test_entries()),
            (3, 6)
        );
        assert!(active.iter().all(|s| s.terminal.is_none()));
    }

    #[test]
    fn d67_partial_final_prefill_transitions_to_pure_decode() {
        let mut mock = D67Mock::new(1);
        let mut worker = d67_worker(&mut mock);
        d67_warm(&mut worker);
        let mut cold = d67_cold(1, COLD_PREFILL, 8_192);
        cold.prefill_offset = COLD_PREFILL - 10;
        cold.prefill_mixed = true;
        cold.progress_at = Instant::now();
        let decoder = d67_decoder(2);
        let mut active = vec![cold, decoder];
        let mut pending = Vec::new();
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert!(active[0].prefill_done);
        assert_eq!(mock.prefills, vec![(1, 10)]);
        assert_eq!(active[0].prefill_offset, COLD_PREFILL);
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (1, 1)
        );
        assert!(active.iter().all(|s| s.terminal.is_none()));
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (2, 1)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (2, 2)
        );
        assert!(active.iter().all(|s| s.terminal.is_none()));
    }

    #[test]
    fn d67_terminal_decode_step_does_not_record_or_bleed() {
        let mut mock = D67Mock::new(1);
        mock.set_seq_tokens(2, 1);
        mock.set_seq_tokens(3, 2);
        let mut worker = d67_worker(&mut mock);
        let mut a = d67_decoder(2);
        a.max_tokens = 2;
        let mut b = d67_decoder(3);
        b.max_tokens = 10;
        let mut active = vec![a, b];
        let mut pending = Vec::new();
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (1, 1)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (1, 2)
        );
        worker.run_decode_batch(&mut active, &mut pending);
        assert!(matches!(
            &active[0].terminal,
            Some(Ok(res)) if res.finish_reason == FinishReason::Length
        ));
        assert_eq!(
            active[0].window.test_entries(),
            1,
            "terminal step must not record"
        );
        assert!(active[1].terminal.is_none());
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (2, 4)
        );
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(active[0].window.test_entries(), 1);
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (3, 6)
        );
    }

    #[test]
    fn d67_late_join_preserves_existing_history_and_starts_new_window() {
        let mut mock = D67Mock::new(1);
        let mut worker = d67_worker(&mut mock);
        let mut active = vec![d67_decoder(1)];
        let mut pending = Vec::new();
        for _ in 0..2 {
            worker.run_decode_batch(&mut active, &mut pending);
        }
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (2, 2)
        );
        d67_warm(&mut worker);
        let mut cold = d67_cold(2, COLD_PREFILL, 8_192);
        cold.progress_at = Instant::now();
        active.push(cold);
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert!(!mock.prefills.is_empty());
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (3, 3)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (0, 0)
        );
        active[1].prefill_offset = COLD_PREFILL - 16;
        active[1].prefill_mixed = true;
        d67_warm(&mut worker);
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert!(active[1].prefill_done);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (4, 4)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (0, 0)
        );
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (5, 5)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (5, 1)
        );
        assert!(active.iter().all(|s| s.terminal.is_none()));
    }

    #[test]
    fn d67_step_gap_resets_window_and_same_step_is_idempotent() {
        let mut window = DecodeWindow::default();
        let now = Instant::now();
        window.begin_step(1);
        window.record(now, 5);
        window.begin_step(1);
        assert_eq!((window.test_step(), window.test_entries()), (1, 5));
        window.begin_step(2);
        assert_eq!((window.test_step(), window.test_entries()), (2, 5));
        window.begin_step(4);
        assert_eq!((window.test_step(), window.test_entries()), (4, 0));

        let mut mock = D67Mock::new(2);
        let mut worker = d67_worker(&mut mock);
        d67_warm(&mut worker);
        let mut cold = d67_cold(1, COLD_PREFILL, 8_192);
        cold.progress_at = Instant::now();
        let decoder = d67_decoder(2);
        let mut active = vec![cold, decoder];
        let mut pending = Vec::new();
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (1, 2)
        );
        active.remove(0);
        worker
            .send_cancel_only(&[(99, 0)])
            .expect("cancel transport step");
        assert_eq!(worker.next_step_id, 3);
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (3, 2)
        );
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (4, 4)
        );
    }

    #[test]
    fn d67_mixed_yield_reuses_step_without_reset() {
        let mut mock = D67Mock::new(1);
        let mut worker = d67_worker(&mut mock);
        d67_warm(&mut worker);
        let now = Instant::now();
        let mut decoder = d67_decoder(2);
        decoder
            .window
            .record(now - Duration::from_millis(9_995), 1);
        decoder.window.record(now, 399);
        let mut cold = d67_cold(1, COLD_PREFILL, 8_192);
        cold.progress_at = now;
        let mut active = vec![cold, decoder];
        let mut pending = Vec::new();
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert!(mock.prefills.is_empty(), "expired window must yield");
        assert_eq!(mock.pure_decode_steps, 1);
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (1, 400)
        );
    }

    #[test]
    fn d67_cancellation_and_failed_stage_keep_other_sessions_consistent() {
        let mut mock = D67Mock::new(1);
        let mut worker = d67_worker(&mut mock);
        let a = d67_decoder(1);
        let mut b = d67_decoder(2);
        b.terminal = Some(Err(BackendError::Cancelled));
        let mut active = vec![a, b];
        let mut pending = Vec::new();
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (1, 1)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (0, 0)
        );

        let mut mock2 = D67Mock::new(1);
        let mut worker2 = d67_worker(&mut mock2);
        d67_warm(&mut worker2);
        let mut cold = d67_cold(1, 5_680, 8_192);
        cold.progress_at = Instant::now();
        let decoder = d67_decoder(2);
        let mut active2 = vec![cold, decoder];
        let mut pending2 = Vec::new();
        let mut cursor = 1u32;
        worker2.run_mixed_batch(&mut active2, &mut pending2, &mut cursor);
        assert_eq!(
            (active2[1].window.test_step(), active2[1].window.test_entries()),
            (1, 1)
        );
        let before_step = worker2.next_step_id;
        let prefills_before = mock2.prefills.len();
        mock2.fail_next_stage = true;
        worker2.run_mixed_batch(&mut active2, &mut pending2, &mut cursor);
        assert!(matches!(
            active2[0].terminal,
            Some(Err(BackendError::Rejected(_)))
        ));
        assert_eq!(
            worker2.next_step_id, before_step,
            "failed stage must not consume step id"
        );
        assert_eq!(mock2.prefills.len(), prefills_before);
        assert_eq!(
            (active2[1].window.test_step(), active2[1].window.test_entries()),
            (2, 1),
            "failed stage must not record tokens"
        );
        active2.remove(0);
        worker2.run_decode_batch(&mut active2, &mut pending2);
        assert_eq!(
            (active2[0].window.test_step(), active2[0].window.test_entries()),
            (2, 2)
        );
        assert!(active2[0].terminal.is_none());

        mock2.fail_next_step = true;
        let steps_before = mock2.step_calls;
        worker2.run_decode_batch(&mut active2, &mut pending2);
        assert!(active2.is_empty(), "failed decode step must abort work");
        assert!(mock2.step_calls > steps_before);
    }

    #[test]
    fn d67_nonadaptive_mixed_records_and_carries_to_pure() {
        let mut mock = D67Mock::new(1);
        let mut worker = d67_worker(&mut mock);
        d67_warm(&mut worker);
        let short = d67_cold(1, 33, 8_192);
        let decoder = d67_decoder(2);
        let mut active = vec![short, decoder];
        let mut pending = Vec::new();
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert_eq!(mock.prefills.len(), 1);
        assert!(active[0].prefill_done);
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (1, 1)
        );
        worker.run_decode_batch(&mut active, &mut pending);
        assert_eq!(
            (active[0].window.test_step(), active[0].window.test_entries()),
            (2, 1)
        );
        assert_eq!(
            (active[1].window.test_step(), active[1].window.test_entries()),
            (2, 2)
        );
    }
