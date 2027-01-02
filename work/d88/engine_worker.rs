pub struct EngineWorker {
    pub engine: EngineHandle,
    pub engine_health: Option<HmEngineHealthFn>,
    pub ext: FfiExtensions,
    pub latency_budget: LatencyBudget,
    pub adaptive_mixed_all: bool,
    pub broken: Arc<AtomicBool>,
    pub fabric_gate: Arc<FabricGate>,
    pub speculator: Option<Arc<Mutex<FakeSpec>>>,
    pub next_step_id: u64,
    pub ema: EmaState,
    pub batch: Box<AlignedBatch>,
    pub decode_indices: Vec<usize>,
    pub mixed_tokens: Vec<u32>,
    pub sink_ctx: BatchSinkCtx,
}

impl EngineWorker {
    pub fn test_new(mock: *mut MockState, with_stage: bool) -> Self {
        Self {
            engine: EngineHandle {
                ctx: mock.cast::<c_void>(),
                step_batch: mock_step,
            },
            engine_health: None,
            ext: FfiExtensions {
                stage_prefill_tokens: if with_stage { Some(mock_stage) } else { None },
            },
            latency_budget: LatencyBudget {
                step_budget_ms: 250.0,
                min_chunk: HM_MIXED_PREFILL_CHUNK_MIN,
                max_chunk: HM_MIXED_PREFILL_CHUNK_MAX,
            },
            adaptive_mixed_all: false,
            broken: Arc::new(AtomicBool::new(false)),
            fabric_gate: Arc::new(FabricGate::new()),
            speculator: None,
            next_step_id: 1,
            ema: EmaState {
                prefill_us_per_tok: 250,
                decode_step_us: 10_000,
                decode_tok_per_step_x100: 100,
            },
            batch: Box::new(AlignedBatch::new()),
            decode_indices: Vec::with_capacity(HM_STEP_MAX_SLOTS),
            mixed_tokens: Vec::with_capacity(HM_STEP_PREFILL_RING_TOKENS),
            sink_ctx: BatchSinkCtx::new(),
        }
    }

    pub fn seed_drafts_for(&mut self, _seq: &ActiveSeq, _active_decodes: usize, _wide: bool) {}

    pub fn pack_staged_cancels(&mut self, _pending: &mut Vec<PendingCancel>) {}

    pub fn complete_staged_cancels(&mut self) {}

    pub fn fail_staged_cancels(&mut self, _err: &BackendError) {}

    pub fn abort_work(&mut self, active: &mut Vec<ActiveSeq>, _err: BackendError) {
        active.clear();
    }

    pub fn budget_chunk(&self, remaining: usize) -> usize {
        remaining.min(self.latency_budget.max_chunk).max(1)
    }

    /// One cancel-only engine step, mirroring execute_cancels/send_cancel_only:
    /// consumes the current step id without any decoder window begin/record.
    pub fn cancel_step(&mut self, seq_id: u32, pos: u32) {
        let step_id = self.peek_step_id().expect("step id");
        self.batch.reset(step_id, 1, 0);
        self.batch.batch.n_slots = 1;
        {
            let slot = &mut self.batch.batch.slots[0];
            *slot = HmStepSlot::empty();
            slot.seq_id = seq_id;
            slot.pos = pos;
            slot.kind = HM_STEP_KIND_CANCEL;
        }
        let status = Self::call_engine_step(
            &self.engine,
            self.engine_health,
            &self.batch.batch,
            &self.fabric_gate,
            &self.broken,
            &mut self.next_step_id,
            &mut self.ema,
            StepTiming::None,
            discard_token_callback,
            std::ptr::null_mut(),
        );
        assert!(status.is_ok(), "cancel step failed: {status:?}");
    }

    /// One solo-prefill engine step without decoders (run_prefill_batch path):
    /// consumes the current step id and leaves decoder windows untouched.
    pub fn solo_prefill_step(&mut self, seq_id: u32, pos: u32, tokens: u32) {
        let step_id = self.peek_step_id().expect("step id");
        self.batch.reset(step_id, 1, 0);
        self.batch.batch.n_slots = 1;
        {
            let slot = &mut self.batch.batch.slots[0];
            *slot = HmStepSlot::empty();
            slot.seq_id = seq_id;
            slot.pos = pos;
            slot.token_count = tokens as u16;
            slot.kind = HM_STEP_KIND_PREFILL;
            slot.flags = HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT;
        }
        let status = Self::call_engine_step(
            &self.engine,
            self.engine_health,
            &self.batch.batch,
            &self.fabric_gate,
            &self.broken,
            &mut self.next_step_id,
            &mut self.ema,
            StepTiming::Prefill {
                tokens: tokens as usize,
            },
            discard_token_callback,
            std::ptr::null_mut(),
        );
        assert!(status.is_ok(), "solo prefill failed: {status:?}");
    }
}
