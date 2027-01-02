
    // ===================== D57 admission / scheduler tests =====================
    use crate::prefix::MemoryBudget;
    use crate::scheduler::{Scheduler, SchedulerConfig};

    const D57_ACTIVE_SEQ_STATE_BYTES: u64 = crate::scheduler::ACTIVE_SEQ_STATE_BYTES;
    static D57_ATTACH_MATCH: AtomicU32 = AtomicU32::new(0);

    struct D57TempDir(std::path::PathBuf);
    impl Drop for D57TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct D57Mock {
        decode_tokens_per_step: u32,
        prefills: Vec<(u32, usize)>,
        emitted: HashMap<u32, u32>,
        max_prefill_slots: usize,
        max_decode_slots: usize,
        mixed_chunks: HashMap<usize, usize>,
        pure_chunks: HashMap<usize, usize>,
        max_mixed_chunk: usize,
        pure_decode_steps: usize,
    }

    impl D57Mock {
        fn new(decode_tokens_per_step: u32) -> Self {
            Self {
                decode_tokens_per_step,
                prefills: Vec::new(),
                emitted: HashMap::new(),
                max_prefill_slots: 0,
                max_decode_slots: 0,
                mixed_chunks: HashMap::new(),
                pure_chunks: HashMap::new(),
                max_mixed_chunk: 0,
                pure_decode_steps: 0,
            }
        }
    }

    extern "C" fn d57_stage(_ctx: *mut c_void, _slot: u32, _tokens: *const u32, _count: u32) -> c_int {
        0
    }

    extern "C" fn d57_step(
        ctx: *mut c_void,
        batch: *const HmStepBatch,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> c_int {
        // SAFETY: test owns D57Mock and EngineWorker supplies a live batch/callback.
        let mock = unsafe { &mut *ctx.cast::<D57Mock>() };
        let batch = unsafe { &*batch };
        let mut n_prefill = 0usize;
        let mut n_decode = 0usize;
        let mut prefill_chunk = 0usize;
        for i in 0..batch.n_slots as usize {
            let slot = &batch.slots[i];
            if slot.kind == HM_STEP_KIND_PREFILL {
                n_prefill += 1;
                prefill_chunk = slot.token_count as usize;
                mock.prefills.push((slot.seq_id, prefill_chunk));
            } else if slot.kind == HM_STEP_KIND_DECODE {
                n_decode += 1;
            } else {
                continue;
            }
            if slot.flags & HM_STEP_FLAG_EMIT == 0 {
                continue;
            }
            let count = if slot.kind == HM_STEP_KIND_DECODE {
                let already = *mock.emitted.get(&slot.seq_id).unwrap_or(&0);
                (8_192u32.saturating_sub(already)).min(mock.decode_tokens_per_step)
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
        mock.max_prefill_slots = mock.max_prefill_slots.max(n_prefill);
        mock.max_decode_slots = mock.max_decode_slots.max(n_decode);
        if n_prefill > 0 {
            let table = if n_decode > 0 { &mut mock.mixed_chunks } else { &mut mock.pure_chunks };
            *table.entry(prefill_chunk).or_insert(0) += 1;
            if n_decode > 0 {
                mock.max_mixed_chunk = mock.max_mixed_chunk.max(prefill_chunk);
            }
        } else if n_decode > 0 {
            mock.pure_decode_steps += 1;
        }
        0
    }

    unsafe extern "C" fn d57_attach_match(
        _ctx: *mut c_void,
        _seq_id: u32,
        _scope_hash: u64,
        _tokens: *const u32,
        token_count: u32,
        out_matched: *mut u32,
    ) -> c_int {
        let matched = D57_ATTACH_MATCH.load(Ordering::SeqCst).min(token_count);
        // SAFETY: FFI caller provides a valid out pointer.
        unsafe { *out_matched = matched };
        0
    }

    fn d57_worker_config(
        mock: *mut D57Mock,
        ext: FfiExtensions,
        prefix_cache_enabled: bool,
    ) -> WorkerConfig {
        WorkerConfig {
            engine: EngineHandle { ctx: mock.cast::<c_void>(), step_batch: d57_step },
            ext,
            attach_prefix_ex: None,
            set_seq_images_scoped: None,
            get_parked_state: None,
            purge_scope: None,
            engine_health: None,
            eos_token_id: 0,
            spec_enabled: true,
            prefix_cache_enabled,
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
        }
    }

    fn d57_worker(mock: &mut D57Mock, decode_tokens_per_step: u32) -> EngineWorker {
        mock.decode_tokens_per_step = decode_tokens_per_step;
        EngineWorker::new(d57_worker_config(
            mock as *mut D57Mock,
            FfiExtensions {
                stage_prefill_tokens: Some(d57_stage),
                ..FfiExtensions::default()
            },
            false,
        ))
    }

    fn d57_cold_seq(id: u32, total: usize, max_tokens: u32) -> ActiveSeq {
        let mut seq = adaptive_seq(id, total);
        seq.max_tokens = max_tokens;
        let req = Arc::get_mut(&mut seq.job.request).expect("sole request owner");
        req.max_tokens = max_tokens;
        req.prefill_chunk = 512;
        seq.progress_at = Instant::now();
        seq
    }

    fn d57_decoder(id: u32, max_tokens: u32) -> ActiveSeq {
        let mut seq = d57_cold_seq(id, 1, max_tokens);
        seq.prefill_done = true;
        seq
    }

    fn d57_job(id: u32, tokens: Vec<u32>) -> Job {
        let len = tokens.len();
        Job {
            request: Arc::new(BatchRequest {
                user_id: id,
                scope_hash: 7,
                model: "test".to_owned(),
                model_id: 1,
                tokenizer_hash: [0u8; 32],
                input_tokens: tokens,
                max_tokens: 8_192,
                sampling: SamplingParams::default(),
                armor_enabled: false,
                prefix: None,
                seed: None,
                cancel: Arc::new(AtomicBool::new(false)),
                prefill_chunk: 512,
                images: Vec::new(),
                session: None,
                template: None,
                prefix_boundaries: Vec::new(),
                system_tools_page: None,
            }),
            sink: Arc::new(StringSink::default()),
            lease: None,
            prefix_tokens: 0,
            total: len,
            gate: None,
            completion: None,
        }
    }

    fn d57_active_tokens(id: u32, tokens: Vec<u32>, prefix_tokens: usize) -> ActiveSeq {
        let len = tokens.len();
        let mut seq = d57_cold_seq(id, len, 8_192);
        {
            let req = Arc::get_mut(&mut seq.job.request).expect("sole");
            req.input_tokens = tokens;
            req.scope_hash = 7;
            req.user_id = 7;
        }
        seq.input_len = len;
        seq.total = len;
        seq.prefix_tokens = prefix_tokens;
        seq.scope.user_id = 7;
        seq
    }

    fn d57_drive(
        worker: &mut EngineWorker,
        active: &mut Vec<ActiveSeq>,
        pin_ema: Option<(u64, u64, u64)>,
    ) -> (usize, usize, usize, usize, u32, Vec<&'static str>, usize) {
        let mut pending_cancels = Vec::new();
        let mut cursor = 1u32;
        let mut steps = 0usize;
        let mut errors = 0usize;
        let mut peak_decoders = 0usize;
        let mut peak_pages = 0usize;
        let mut completed = 0u32;
        let mut transitions: Vec<&'static str> = Vec::new();
        let mut last_phase = "";
        loop {
            let mut i = 0;
            while i < active.len() {
                if let Some(terminal) = active[i].terminal.take() {
                    match terminal {
                        Ok(outcome) => {
                            assert_eq!(outcome.finish_reason, FinishReason::Length);
                            assert_eq!(outcome.input_tokens, COLD_PREFILL as u64);
                            assert_eq!(outcome.output_tokens, 8_192);
                            assert_eq!(outcome.cache_hit_tokens, 0);
                            completed += 1;
                        }
                        Err(err) => {
                            errors += 1;
                            eprintln!("d57 terminal error: {err:?}");
                        }
                    }
                    active.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            if active.is_empty() {
                break;
            }
            if let Some((decode, row, tok)) = pin_ema {
                worker.ema.decode_step_us = decode;
                worker.ema.prefill_us_per_tok = row;
                worker.ema.decode_tok_per_step_x100 = tok;
            }
            let has_decode = active.iter().any(|s| s.prefill_done && s.terminal.is_none());
            let has_prefill = active.iter().any(|s| !s.prefill_done && s.terminal.is_none());
            let phase = if has_decode && has_prefill {
                "mixed"
            } else if has_decode {
                "pure_decode"
            } else {
                "pure_prefill"
            };
            if phase != last_phase {
                transitions.push(phase);
                last_phase = phase;
            }
            let before_step = worker.next_step_id;
            if has_decode && has_prefill {
                worker.run_mixed_batch(active, &mut pending_cancels, &mut cursor);
            } else if has_decode {
                worker.run_decode_batch(active, &mut pending_cancels);
            } else {
                worker.run_prefill_batch(active, &mut pending_cancels, &mut cursor);
            }
            pending_cancels.clear();
            if worker.next_step_id == before_step {
                break;
            }
            steps += 1;
            let decoders = active.iter().filter(|s| s.prefill_done && s.terminal.is_none()).count();
            peak_decoders = peak_decoders.max(decoders);
            // Committed model pages after the step; terminal sequences still hold pages
            // until the cancel transport releases them.
            let pages: usize = active.iter().map(|s| {
                let processed = if s.prefill_done { s.last_pos as usize } else { s.prefill_offset };
                (processed + 127) / 128
            }).sum();
            peak_pages = peak_pages.max(pages);
            assert!(steps <= 200_000, "synthetic schedule did not terminate");
        }
        (steps, errors, peak_decoders, peak_pages, completed, transitions, active.len())
    }

    #[test]
    fn d57_scheduler_admission_and_http_max_tokens() {
        struct HoldingBackend {
            held: Mutex<Vec<(Arc<BatchRequest>, Option<Arc<AdmissionLease>>, BackendCompletionFn)>>,
        }
        impl Backend for HoldingBackend {
            fn submit_batch(
                &self,
                _ticket: &DispatchTicket,
                _request: &BatchRequest,
                _sink: &dyn TokenSink,
            ) -> Result<BatchResult, BackendError> {
                Err(BackendError::Unavailable)
            }

            fn submit_async(
                self: Arc<Self>,
                _ticket: DispatchTicket,
                request: Arc<BatchRequest>,
                _sink: Arc<dyn TokenSink>,
                lease: Option<Arc<AdmissionLease>>,
                completion: BackendCompletionFn,
            ) -> Result<(), BackendError> {
                self.held.lock().expect("held").push((request, lease, completion));
                Ok(())
            }
        }

        let dir = D57TempDir(std::env::temp_dir().join(format!(
            "hm-d57-admission-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        )));
        let mut builder = std::fs::DirBuilder::new();
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.recursive(true).create(&dir.0).expect("private temp dir");
        let keys = Arc::new(
            KeyStore::open(dir.0.join("keys.db"), dir.0.join("pepper.bin"), None).expect("keystore"),
        );
        let created = keys.add_key(Some(7), false, false).expect("key");
        let auth = keys.verify(&created.raw_key).expect("auth");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(134_217_728_000, 99_000_000_000, 6_500_000_000).expect("budget"),
        ));
        assert_eq!(budget.lock().expect("budget").kv_limit(), 28_717_728_000);
        let backend = Arc::new(HoldingBackend { held: Mutex::new(Vec::new()) });
        let mut scheduler_config = SchedulerConfig::default();
        scheduler_config.suffix_max_k = 512;
        let scheduler = Scheduler::new(keys.clone(), budget.clone(), backend.clone(), scheduler_config);

        for id in 1..=8u32 {
            let result = scheduler.submit_async_with_prefix_hints(
                &auth,
                7,
                "test-model",
                vec![id; COLD_PREFILL],
                8_192,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                Vec::new(),
                None,
                Arc::new(StringSink::default()),
                Box::new(|_| {}),
            );
            assert!(result.is_ok(), "admission {id} rejected: {result:?}");
        }
        {
            let held = backend.held.lock().expect("held");
            assert_eq!(held.len(), 8);
            for (request, lease, _) in held.iter() {
                assert_eq!(request.input_tokens.len(), COLD_PREFILL);
                assert_eq!(request.max_tokens, 8_192);
                assert_eq!(request.prefill_chunk, 512);
                assert!(lease.is_some());
            }
        }
        // Admission reserves only 8 per-sequence state leases in the logical budget.
        assert_eq!(
            budget.lock().expect("budget").kv_used(),
            8 * D57_ACTIVE_SEQ_STATE_BYTES
        );
        assert_eq!(8 * D57_ACTIVE_SEQ_STATE_BYTES, 21_839_216);
        // Scheduler-level rejection and HTTP max_tokens validation.
        let invalid = scheduler.submit_async_with_prefix_hints(
            &auth,
            7,
            "test-model",
            vec![1; 16],
            0,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            Vec::new(),
            None,
            None,
            Vec::new(),
            None,
            Arc::new(StringSink::default()),
            Box::new(|_| {}),
        );
        assert_eq!(invalid, Err(crate::scheduler::SchedulerError::Invalid));
        assert_eq!(backend.held.lock().expect("held").len(), 8);
        let zero: crate::wire::ChatRequest =
            serde_json::from_str(r#"{"model":"m","messages":[],"max_tokens":0}"#).expect("json");
        assert_eq!(
            crate::wire::resolve_max_tokens(&zero, 32_768, 384_000),
            Err("max_tokens must be positive".to_owned())
        );
        let over: crate::wire::ChatRequest =
            serde_json::from_str(r#"{"model":"m","messages":[],"max_tokens":384001}"#)
                .expect("json");
        assert_eq!(
            crate::wire::resolve_max_tokens(&over, 32_768, 384_000),
            Err("max_tokens exceeds configured limit".to_owned())
        );

        let held = std::mem::take(&mut *backend.held.lock().expect("held"));
        drop(held);
        assert_eq!(budget.lock().expect("budget").kv_used(), 0);
        drop(scheduler);
        drop(backend);
        drop(keys);
    }

    #[test]
    fn d57_admission_pending_admits_eight_independent_cold_histories() {
        let mut mock = D57Mock::new(1);
        let mut worker = d57_worker(&mut mock, 1);
        for id in 1..=8u32 {
            let mut job = d57_job(id, vec![id; COLD_PREFILL]);
            Arc::get_mut(&mut job.request).expect("sole").user_id = id;
            Arc::get_mut(&mut job.request).expect("sole").scope_hash = u64::from(id);
            assert!(worker.queue.push(job).is_ok());
        }
        let mut active = Vec::new();
        let mut cancels = Vec::new();
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 8);
        assert!(cancels.is_empty());
        assert!(!worker.queue.has_matching(|_| true));
        for seq in &active {
            assert!(!seq.prefill_done && seq.terminal.is_none());
            assert_eq!(seq.total, COLD_PREFILL);
            assert_eq!(seq.max_tokens, 8_192);
            assert_eq!(seq.job.request.prefill_chunk, 512);
        }
    }

    #[test]
    fn d57_prefix_127_128_and_live_prefix_deferral() {
        let base = vec![7u32; COLD_PREFILL];
        let mut change_127 = base.clone();
        change_127[127] = 8;
        let mut change_128 = base.clone();
        change_128[128] = 8;
        let short_128 = base[..128].to_vec();
        let short_129 = base[..129].to_vec();
        assert_eq!(shared_aligned_prefix_tokens(&base, &base), 409_600 - 128);
        assert_eq!(shared_aligned_prefix_tokens(&base, &change_127), 0);
        assert_eq!(shared_aligned_prefix_tokens(&base, &change_128), 128);
        assert_eq!(shared_aligned_prefix_tokens(&short_128, &short_128), 0);
        assert_eq!(shared_aligned_prefix_tokens(&short_129, &short_129), 128);

        let mut mock = D57Mock::new(1);
        let mut worker = EngineWorker::new(d57_worker_config(
            &mut mock as *mut D57Mock,
            FfiExtensions {
                stage_prefill_tokens: Some(d57_stage),
                attach_prefix: Some(d57_attach_match),
                ..FfiExtensions::default()
            },
            true,
        ));
        D57_ATTACH_MATCH.store(0, Ordering::SeqCst);
        let active_seq = d57_active_tokens(1, short_129.clone(), 0);
        let job = |id: u32, tokens: Vec<u32>| {
            let mut job = d57_job(id, tokens);
            Arc::get_mut(&mut job.request).expect("sole").scope_hash = 7;
            Arc::get_mut(&mut job.request).expect("sole").user_id = 7;
            job
        };
        assert!(worker.should_defer_for_live_prefix(&[active_seq], &job(2, short_129.clone())));
        let active_seq = d57_active_tokens(1, short_129.clone(), 0);
        assert!(!worker.should_defer_for_live_prefix(&[active_seq], &job(2, change_127.clone())));
        let active_seq = d57_active_tokens(1, short_129.clone(), 0);
        let mut short_change_128 = short_129.clone();
        short_change_128[128] = 8;
        assert!(worker.should_defer_for_live_prefix(&[active_seq], &job(2, short_change_128)));
        let active_seq = d57_active_tokens(1, short_129.clone(), 0);
        assert!(!worker.should_defer_for_live_prefix(&[active_seq], &job(2, short_128)));
        let prefixed = d57_active_tokens(1, short_129, 128);
        short_change_128 = base[..129].to_vec();
        short_change_128[128] = 8;
        assert!(!worker.should_defer_for_live_prefix(&[prefixed], &job(2, short_change_128)));

        // Actual admit_pending: 128-token shared page defers; 127-token page change does not.
        assert!(worker.queue.push(job(1, base.clone())).is_ok());
        let mut active = Vec::new();
        let mut cancels = Vec::new();
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 1);
        assert!(worker.queue.push(job(2, change_128.clone())).is_ok());
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 1);
        assert!(worker.queue.has_matching(|_| true));
        active[0].prefix_tokens = 128;
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 2, "prefix_tokens=128 is not > shared 128");

        // 127-token page change admits immediately.
        let mut mock2 = D57Mock::new(1);
        let mut worker2 = EngineWorker::new(d57_worker_config(
            &mut mock2 as *mut D57Mock,
            FfiExtensions {
                stage_prefill_tokens: Some(d57_stage),
                attach_prefix: Some(d57_attach_match),
                ..FfiExtensions::default()
            },
            true,
        ));
        assert!(worker2.queue.push(job(1, base.clone())).is_ok());
        assert!(worker2.queue.push(job(2, change_127.clone())).is_ok());
        let mut active2 = Vec::new();
        let mut cancels2 = Vec::new();
        worker2.admit_pending(&mut active2, &mut cancels2);
        assert_eq!(active2.len(), 2);

        // Match 128 shifts total to 409,472; match 127 is rejected to 0 by alignment.
        D57_ATTACH_MATCH.store(128, Ordering::SeqCst);
        let mut mock3 = D57Mock::new(1);
        let mut worker3 = EngineWorker::new(d57_worker_config(
            &mut mock3 as *mut D57Mock,
            FfiExtensions {
                stage_prefill_tokens: Some(d57_stage),
                attach_prefix: Some(d57_attach_match),
                ..FfiExtensions::default()
            },
            true,
        ));
        assert!(worker3.queue.push(job(1, base.clone())).is_ok());
        let mut active3 = Vec::new();
        worker3.admit_pending(&mut active3, &mut cancels2);
        assert_eq!(active3[0].prefix_tokens, 128);
        assert_eq!(active3[0].total, COLD_PREFILL - 128);
        let now = Instant::now();
        assert!(EngineWorker::select_adaptive_primary(&active3, now, true).is_some());
        assert!(EngineWorker::select_adaptive_primary(&active3, now, false).is_none());

        D57_ATTACH_MATCH.store(127, Ordering::SeqCst);
        let mut mock4 = D57Mock::new(1);
        let mut worker4 = EngineWorker::new(d57_worker_config(
            &mut mock4 as *mut D57Mock,
            FfiExtensions {
                stage_prefill_tokens: Some(d57_stage),
                attach_prefix: Some(d57_attach_match),
                ..FfiExtensions::default()
            },
            true,
        ));
        assert!(worker4.queue.push(job(1, base)).is_ok());
        let mut active4 = Vec::new();
        worker4.admit_pending(&mut active4, &mut cancels2);
        assert_eq!(active4[0].prefix_tokens, 0);
        assert_eq!(active4[0].total, COLD_PREFILL);
        D57_ATTACH_MATCH.store(0, Ordering::SeqCst);
    }

    #[test]
    fn d57_yoco_solo_start_queues_later_arrivals_without_rejecting() {
        let mut mock = D57Mock::new(1);
        let mut worker = d57_worker(&mut mock, 1);
        let mut active = Vec::new();
        let mut cancels = Vec::new();
        let mut cursor = 1u32;
        assert!(worker.queue.push(d57_job(1, vec![1; COLD_PREFILL])).is_ok());
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 1);
        worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
        assert_eq!(active[0].prefill_offset, 8_192);
        assert!(active[0].prefill_yoco);
        assert!(!active[0].prefill_done);
        assert!(active[0].terminal.is_none());
        for id in 2..=8u32 {
            let mut job = d57_job(id, vec![id; COLD_PREFILL]);
            Arc::get_mut(&mut job.request).expect("sole").scope_hash = u64::from(id);
            assert!(worker.queue.push(job).is_ok());
        }
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 1, "YOCO prefill blocks new admission");
        assert!(worker.queue.has_matching(|_| true));
        assert!(active[0].terminal.is_none());
        for _ in 0..49 {
            worker.run_prefill_batch(&mut active, &mut cancels, &mut cursor);
            if active[0].prefill_done {
                break;
            }
        }
        assert!(active[0].prefill_done);
        assert!(!active[0].prefill_yoco);
        assert!(active[0].terminal.is_none());
        assert_eq!(mock.prefills.len(), 50);
        assert!(mock.prefills.iter().all(|(id, n)| *id == 1 && *n == 8_192));
        worker.admit_pending(&mut active, &mut cancels);
        assert_eq!(active.len(), 8);
        assert!(!worker.queue.has_matching(|_| true));
    }

    #[test]
    fn d57_mixed_step_occupies_seven_decoders_plus_one_prefill() {
        let mut mock = D57Mock::new(1);
        let mut worker = d57_worker(&mut mock, 1);
        let mut active: Vec<ActiveSeq> = (1..=7)
            .map(|id| d57_decoder(id, 1_000_000))
            .chain(std::iter::once(d57_cold_seq(8, COLD_PREFILL, 8_192)))
            .collect();
        let mut pending = Vec::new();
        let mut cursor = 1u32;
        worker.ema.decode_step_us = 10_000;
        worker.ema.prefill_us_per_tok = 250;
        worker.ema.decode_tok_per_step_x100 = 100;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert_eq!(mock.max_prefill_slots, 1);
        assert_eq!(mock.max_decode_slots, 7);
        assert_eq!(mock.prefills.len(), 1);
        assert!(active.iter().all(|s| s.terminal.is_none()));
    }

    #[test]
    fn d57_fresh_fallback_eight_cold_schedule_no_rejection() {
        let mut fresh_expected = Vec::new();
        for (rate, peak_pages, mixed, pure_pre, pure_dec, total_steps) in [
            (1u32, 4288usize, 57_337usize, 15_163usize, 8_191usize, 80_691usize),
            (4u32, 3520usize, 14_336usize, 20_497usize, 2_048usize, 36_881usize),
        ] {
            let mut mock = D57Mock::new(rate);
            let mut worker = d57_worker(&mut mock, rate);
            let mut active: Vec<ActiveSeq> = (1..=8)
                .map(|id| d57_cold_seq(id, COLD_PREFILL, 8_192))
                .collect();
            let (steps, errors, peak_decoders, peak_pages_seen, completed, transitions, left) =
                d57_drive(&mut worker, &mut active, Some((70_400, 1_390, 100)));
            assert_eq!(errors, 0, "fresh rate={rate} had terminal errors");
            assert_eq!(completed, 8, "fresh rate={rate}");
            assert_eq!(left, 0);
            assert_eq!(peak_decoders, 1, "fresh rate={rate}");
            assert_eq!(peak_pages_seen, peak_pages, "fresh rate={rate}");
            assert_eq!(steps, total_steps, "fresh rate={rate}");
            assert_eq!(transitions.first().copied(), Some("pure_prefill"));
            assert_eq!(transitions.last().copied(), Some("pure_decode"));
            assert!(transitions.contains(&"mixed"));
            assert!(transitions.contains(&"pure_prefill"));
            assert_eq!(mock.max_prefill_slots, 1);
            assert_eq!(mock.max_decode_slots, 1);
            assert_eq!(mock.max_mixed_chunk, 16);
            let mixed_steps: usize = mock.mixed_chunks.values().sum();
            let pure_pre_steps: usize = mock.pure_chunks.values().sum();
            assert_eq!(mixed_steps, mixed);
            assert_eq!(pure_pre_steps, pure_pre);
            assert_eq!(mock.pure_decode_steps, pure_dec);
            assert_eq!(mock.prefills.len(), mixed + pure_pre);
            fresh_expected.push((rate, mock.mixed_chunks.get(&16).copied().unwrap_or(0)));
        }
        assert_eq!(fresh_expected, vec![(1, 57_337), (4, 14_336)]);
    }

    #[test]
    fn d57_fresh_warm_ema_and_pure_decode_yield_are_not_rejection() {
        // Fresh default EMA: grant None -> 16-row fallback, no terminal error.
        let mut mock = D57Mock::new(1);
        let mut worker = d57_worker(&mut mock, 1);
        let cold = d57_cold_seq(1, COLD_PREFILL, 8_192);
        let decoder = d57_decoder(2, 1_000_000);
        let mut active = vec![cold, decoder];
        let mut pending = Vec::new();
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending, &mut cursor);
        assert_eq!(mock.prefills, vec![(1, 16)]);
        assert_eq!(active[0].prefill_offset, 16);
        assert!(active.iter().all(|s| s.terminal.is_none()));

        // Warm feasible EMA (10 ms decode, 250 us/row, 4 tok/step) grants 351 rows.
        let mut mock2 = D57Mock::new(4);
        let mut worker2 = d57_worker(&mut mock2, 4);
        worker2.ema.decode_step_us = 10_000;
        worker2.ema.prefill_us_per_tok = 250;
        worker2.ema.decode_tok_per_step_x100 = 400;
        let mut cold2 = d57_cold_seq(1, COLD_PREFILL, 8_192);
        cold2.progress_at = Instant::now() - Duration::from_millis(50);
        let decoder2 = d57_decoder(2, 1_000_000);
        let mut active2 = vec![cold2, decoder2];
        worker2.run_mixed_batch(&mut active2, &mut pending, &mut cursor);
        assert_eq!(mock2.prefills, vec![(1, 351)]);
        assert!(active2.iter().all(|s| s.terminal.is_none()));

        // Expired decode window on a feasible warm EMA: pure-decode yield, no rejection.
        let mut mock3 = D57Mock::new(1);
        let mut worker3 = d57_worker(&mut mock3, 1);
        worker3.ema.decode_step_us = 10_000;
        worker3.ema.prefill_us_per_tok = 250;
        worker3.ema.decode_tok_per_step_x100 = 100;
        let mut cold3 = d57_cold_seq(1, COLD_PREFILL, 8_192);
        cold3.progress_at = Instant::now();
        let mut decoder3 = d57_decoder(2, 1_000_000);
        decoder3.window.record(Instant::now() - Duration::from_secs(11), 400);
        let mut active3 = vec![cold3, decoder3];
        let before_step = worker3.next_step_id;
        worker3.run_mixed_batch(&mut active3, &mut pending, &mut cursor);
        assert!(worker3.next_step_id > before_step);
        assert!(mock3.prefills.is_empty(), "yield must run pure decode, not prefill");
        assert_eq!(active3[0].prefill_offset, 0);
        assert!(active3.iter().all(|s| s.terminal.is_none()));
    }

    #[test]
    fn d57_speculative_k3_warm_occupancy_canary() {
        let mut mock = D57Mock::new(4);
        let mut worker = d57_worker(&mut mock, 4);
        let mut active: Vec<ActiveSeq> = (1..=8)
            .map(|id| d57_cold_seq(id, COLD_PREFILL, 8_192))
            .collect();
        let (steps, errors, peak_decoders, peak_pages, completed, transitions, left) =
            d57_drive(&mut worker, &mut active, Some((10_000, 250, 400)));
        assert_eq!(errors, 0);
        assert_eq!(completed, 8);
        assert_eq!(left, 0);
        assert!(steps > 0);
        assert!(peak_decoders >= 2 && peak_decoders <= 7);
        assert!(peak_pages < 26_112);
        assert!(mock.max_mixed_chunk > 16);
        assert_eq!(transitions.last().copied(), Some("pure_decode"));
    }
