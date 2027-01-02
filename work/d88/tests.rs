fn ms(v: u64) -> Duration {
    Duration::from_millis(v)
}

fn make_seq_with_sink(
    id: u32,
    total: usize,
    prefill_done: bool,
    sink: Arc<Sink>,
    cohort: u64,
) -> ActiveSeq {
    let input_len = if prefill_done { 8 } else { total.max(16) };
    let sampling = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
    };
    ActiveSeq {
        progress_at: Instant::now(),
        window: DecodeWindow::default(),
        tool_reserved: false,
        job: Job {
            request: Arc::new(BatchRequest {
                input_tokens: vec![7u32; input_len],
                prefill_chunk: 512,
                images: Vec::new(),
                sampling,
            }),
            sink,
        },
        seq_id: id,
        scope: 0,
        cohort,
        emitted_base: 0,
        prefix_tokens: 0,
        expanded_extra: 0,
        total,
        gen_start: 10,
        input_len,
        max_tokens: 1_000_000,
        last_token_id: 0,
        last_pos: 0,
        next_index: 0,
        count: 0,
        touched_engine: false,
        terminal: None,
        terminal_seq: 0,
        prefill_offset: 0,
        prefill_done,
        prefill_mixed: false,
        prefill_yoco: false,
        resumed: false,
    }
}

fn make_seq(id: u32, total: usize, prefill_done: bool) -> ActiveSeq {
    make_seq_with_sink(id, total, prefill_done, Sink::new(usize::MAX), 0)
}


/// One pure decode step over the active decoders through the real
/// `run_decode_batch`.
fn pure_step(w: &mut EngineWorker, active: &mut Vec<ActiveSeq>) {
    let mut cancels: Vec<PendingCancel> = Vec::new();
    w.run_decode_batch(active, &mut cancels);
}

/// One mixed step through the real `run_mixed_batch`.
fn mixed_step(w: &mut EngineWorker, active: &mut Vec<ActiveSeq>) {
    let mut cancels: Vec<PendingCancel> = Vec::new();
    let mut cursor = 1u32;
    w.run_mixed_batch(active, &mut cancels, &mut cursor);
}

#[test]
fn d88_pure_and_mixed_count_all_nonterminal_decoders() {
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    mock.decode_tokens = 2;
    let mut active = vec![
        make_seq(1, 8, true),
        make_seq(2, 8, true),
        make_seq(3, 512, false),
    ];
    // Step 1: pure decode, 2 tokens per decoder.
    pure_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 2);
    assert_eq!(mock.calls.len(), 1);
    assert_eq!(mock.calls[0].slots.len(), 2);
    for seq in &active[..2] {
        assert_eq!(seq.window.times.len(), 2);
        assert!(seq.terminal.is_none());
    }
    assert!(active[2].window.times.is_empty());

    // Step 2: non-adaptive mixed (short prefill < COLD_PREFILL => cold None),
    // still a successful nonterminal mixed decode step.
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 3);
    assert_eq!(mock.calls.len(), 2);
    assert_eq!(mock.calls[1].slots.len(), 3);
    assert_eq!(mock.calls[1].slots[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(mock.calls[1].slots[0].token_count, 512);
    assert!(active[2].prefill_done);
    for seq in &active[..2] {
        assert_eq!(seq.window.times.len(), 4, "pure + non-adaptive mixed");
    }
    // Chosen prefill is not a decode window.
    assert!(active[2].window.times.is_empty());
}

#[test]
fn d88_adaptive_mixed_and_yoco_filtered_mixed_both_record() {
    // Adaptive cold mixed step.
    {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 3;
        let mut cold = make_seq(1, COLD_PREFILL, false);
        cold.progress_at = Instant::now();
        // Seed a full recent window through pure steps so adaptive_chunk is feasible.
        let mut decs = vec![make_seq(2, 8, true), make_seq(3, 8, true)];
        let mut active = vec![cold];
        pure_step(&mut w, &mut decs); // step 1: decoders get 3 tokens each
        for d in &decs {
            assert_eq!(d.window.times.len(), 3);
        }
        // Fill to FLOOR with pure steps so missing=0 and adaptive_chunk grants.
        mock.decode_tokens = 1;
        for _ in 0..397 {
            pure_step(&mut w, &mut decs);
        }
        for d in &decs {
            assert_eq!(d.window.times.len(), 400);
        }
        active.extend(decs);

        let before = w.next_step_id;
        mixed_step(&mut w, &mut active);
        assert_eq!(w.next_step_id, before + 1);
        assert_eq!(mock.calls.last().unwrap().slots[0].kind, HM_STEP_KIND_PREFILL);
        assert!(active[0].prefill_offset > 0);
        for seq in &active[1..] {
            assert!(seq.terminal.is_none());
            assert_eq!(seq.window.times.len(), 400);
        }
        assert!(active[0].window.times.is_empty());
    }

    // YOCO-filtered cold: primary cold exists, but chosen.prefill_yoco forces
    // the non-adaptive branch. b06 begins/records before and regardless of the
    // cold filter.
    {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 1;
        let mut cold = make_seq(1, COLD_PREFILL, false);
        cold.prefill_yoco = true;
        cold.progress_at = Instant::now();
        let dec = make_seq(2, 8, true);
        let mut active = vec![cold, dec];
        mixed_step(&mut w, &mut active);
        assert_eq!(mock.calls.len(), 1);
        assert_eq!(mock.calls[0].slots.len(), 2);
        assert_eq!(mock.calls[0].slots[0].kind, HM_STEP_KIND_PREFILL);
        // cold filter turns the branch non-adaptive: legacy budget chunk 512.
        assert_eq!(active[0].prefill_offset, 512);
        assert_eq!(active[1].window.times.len(), 1);
    }
}

#[test]
fn d88_yield_prepares_one_id_twice_and_records_once() {
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    mock.decode_tokens = 1;

    let seed_now = Instant::now();
    let mut d1 = make_seq(2, 8, true);
    let mut d2 = make_seq(3, 8, true);
    // Seed a nearly expired window. Direct record() before any begin_step uses
    // step 0 / last_ok 0, so begin_step(1) retains it (both stock and b06).
    for d in [&mut d1, &mut d2] {
        d.window.record(seed_now - ms(9_990), 1);
        d.window.record(seed_now, 399);
    }
    let mut cold = make_seq(1, COLD_PREFILL, false);
    cold.progress_at = seed_now;
    let mut active = vec![cold, d1, d2];
    mixed_step(&mut w, &mut active);
    // Must have yielded to one pure decode step on the same step id 1.
    assert_eq!(mock.calls.len(), 1);
    assert_eq!(mock.calls[0].step_id, 1);
    assert_eq!(mock.calls[0].slots.len(), 2, "yield must run pure decode only");
    assert_eq!(mock.calls[0].slots[0].kind, HM_STEP_KIND_DECODE);
    assert_eq!(mock.calls[0].slots[1].kind, HM_STEP_KIND_DECODE);
    assert_eq!(w.next_step_id, 2);
    assert_eq!(active[0].prefill_offset, 0, "yield must not stage prefill");
    for seq in &active[1..] {
        assert_eq!(seq.window.times.len(), 400, "record once, evict one expired");
        assert!(*seq.window.times.front().unwrap() > seed_now - ms(9_990));
    }
    // Next step id 2 retains the history and runs a real adaptive mixed step.
    mixed_step(&mut w, &mut active);
    assert_eq!(mock.calls.len(), 2);
    assert_eq!(mock.calls[1].step_id, 2);
    assert_eq!(mock.calls[1].slots.len(), 3);
    assert_eq!(mock.calls[1].slots[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(mock.calls[1].slots[0].token_count, 512);
    assert_eq!(w.next_step_id, 3);
    for seq in &active[1..] {
        assert_eq!(seq.window.times.len(), 400, "retained then one more record");
    }
}

#[test]
fn d88_abandoned_staging_then_cancel_consumes_prepared_id_then_retry() {
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    mock.decode_tokens = 1;
    let mut decs = vec![make_seq(2, 8, true), make_seq(3, 8, true)];
    // 400 pure steps: full recent window, next_step_id = 401.
    for _ in 0..400 {
        pure_step(&mut w, &mut decs);
    }
    assert_eq!(w.next_step_id, 401);
    for d in &decs {
        assert_eq!(d.window.times.len(), 400);
    }

    // Failed nonfatal staging on step 401: begin_step(401) prepared, then
    // abandoned with no engine call and no id consumption.
    let mut cold = make_seq(4, COLD_PREFILL, false);
    cold.progress_at = Instant::now();
    let mut active = vec![cold];
    active.extend(decs);
    mock.stage_status = 1;
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 401, "failed staging must not consume id");
    assert_eq!(mock.stage_calls, 1);
    assert_eq!(mock.calls.len(), 400, "failed staging makes no engine call");
    assert!(matches!(
        &active[0].terminal,
        Some(Err(BackendError::Rejected(msg))) if msg.contains("stage_prefill_tokens failed with status 1")
    ));
    for d in &active[1..] {
        assert!(d.terminal.is_none());
        assert_eq!(d.window.times.len(), 400);
    }

    // Retry the same prepared id 401 without a cancel/prefill in between:
    // idempotent, history retained, grant 512.
    mock.stage_status = 0;
    active.retain(|s| s.seq_id != 4);
    let mut retry_cold = make_seq(5, COLD_PREFILL, false);
    retry_cold.progress_at = Instant::now();
    active.insert(0, retry_cold);
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 402);
    assert_eq!(mock.calls.len(), 401);
    assert_eq!(mock.calls[400].step_id, 401);
    assert_eq!(mock.calls[400].slots[0].token_count, 512, "retry retained history");
    // Remove the completed prefill so only decoders remain for the next check.
    active.remove(0);

    // Now an abandoned preparation followed by an unrelated standalone cancel
    // consuming the prepared id must clear stale history on the next prepare.
    let mut cold2 = make_seq(6, COLD_PREFILL, false);
    cold2.progress_at = Instant::now();
    active.insert(0, cold2);
    mock.stage_status = 1;
    mixed_step(&mut w, &mut active); // prepares 402, fails staging
    assert_eq!(w.next_step_id, 402);
    active.retain(|s| s.seq_id != 6);
    w.cancel_step(9_999, 0); // standalone cancel consumes id 402
    assert_eq!(w.next_step_id, 403);
    let mut cold3 = make_seq(7, COLD_PREFILL, false);
    cold3.progress_at = Instant::now();
    active.insert(0, cold3);
    mock.stage_status = 0;
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 404);
    assert_eq!(mock.calls.len(), 403);
    let last = mock.calls.last().unwrap();
    assert_eq!(last.step_id, 403);
    // After 400 pure steps the mock's near-zero step time has decayed the
    // decode EMA, so the pace-limited grant is ~90 rows; the point is that it
    // is far below the 512-row grant a retained full window would produce.
    assert!(
        last.slots[0].token_count < 512 && last.slots[0].token_count <= 100,
        "stale history must be discarded after the missed completed cancel step; got {}",
        last.slots[0].token_count
    );
    for d in &active[1..] {
        assert_eq!(d.window.times.len(), 1, "cleared then one record");
    }
}

#[test]
fn d88_failed_staging_then_intervening_pure_step_keeps_continuity() {
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    mock.decode_tokens = 1;
    let mut decs = vec![make_seq(2, 8, true), make_seq(3, 8, true)];
    for _ in 0..400 {
        pure_step(&mut w, &mut decs);
    }
    assert_eq!(w.next_step_id, 401);
    let mut cold = make_seq(4, COLD_PREFILL, false);
    cold.progress_at = Instant::now();
    let mut active = vec![cold];
    active.extend(decs);
    mock.stage_status = 1;
    mixed_step(&mut w, &mut active); // prepare 401, staging fails, no engine call
    assert_eq!(w.next_step_id, 401);
    active.retain(|s| s.seq_id != 4);
    // The same decoder(s) participate in successful pure step 401: no missed
    // completed step, so history stays valid and step 401 is counted.
    pure_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 402);
    for d in &active {
        assert_eq!(d.window.times.len(), 400);
    }
    // Next mixed step 402 retains history => full grant 512.
    let mut cold2 = make_seq(5, COLD_PREFILL, false);
    cold2.progress_at = Instant::now();
    active.insert(0, cold2);
    mock.stage_status = 0;
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 403);
    assert_eq!(
        mock.calls.last().unwrap().slots[0].token_count,
        512,
        "decoder did not miss a completed step"
    );
}

#[test]
fn d88_missed_step_without_abandoned_prep_clears_history() {
    // A standalone cancel between pure decode steps.
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    mock.decode_tokens = 2;
    let mut active = vec![make_seq(1, 8, true), make_seq(2, 8, true)];
    pure_step(&mut w, &mut active); // step 1
    pure_step(&mut w, &mut active); // step 2
    for d in &active {
        assert_eq!(d.window.times.len(), 4);
    }
    w.cancel_step(9_999, 0); // step 3, no decoder
    mock.decode_tokens = 1;
    pure_step(&mut w, &mut active); // step 4: gap 2 -> 4 clears
    assert_eq!(w.next_step_id, 5);
    for d in &active {
        assert_eq!(d.window.times.len(), 1, "cleared stale history after missed step 3");
    }
    // A solo prefill step also consumes an id and clears on the next prepare.
    w.solo_prefill_step(1234, 0, 16); // step 5
    pure_step(&mut w, &mut active); // step 6: gap 4 -> 6 clears
    assert_eq!(w.next_step_id, 7);
    for d in &active {
        assert_eq!(d.window.times.len(), 1);
    }
}

#[test]
fn d88_slot_cap_exclusion_clears_only_the_missed_decoder() {
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    mock.decode_tokens = 1;
    // One long prefill at index 0, 256 decoders at indices 1..=256.
    let mut active = Vec::with_capacity(257);
    let mut prefill = make_seq(1, COLD_PREFILL, false);
    prefill.progress_at = Instant::now();
    active.push(prefill);
    for i in 0..256u32 {
        active.push(make_seq(100 + i, 8, true));
    }
    // Step 1 pure decode: all 256 decoders fit.
    pure_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 2);
    for d in &active[1..] {
        assert_eq!(d.window.times.len(), 1);
    }
    // Step 2 mixed: slot 0 is prefill, so at most 255 decoders (indices
    // 1..=255); decoder at index 256 misses this completed step.
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 3);
    assert_eq!(mock.calls[1].slots.len(), 256);
    for d in &active[1..256] {
        assert_eq!(d.window.times.len(), 2);
    }
    assert_eq!(active[256].window.times.len(), 1);
    // Step 3 pure decode: all 256 decoders fit again; excluded decoder must
    // clear its stale step-1 history before recording step 3.
    pure_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 4);
    for d in &active[1..256] {
        assert_eq!(d.window.times.len(), 3);
    }
    assert_eq!(active[256].window.times.len(), 1, "missed step 2 cleared stale history");
}

#[test]
fn d88_terminal_paths_never_record_and_peer_still_records() {
    // Pure decode: backpressure mid-step, max_tokens, FINAL, zero output,
    // position overflow.
    {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 3;
        let rejected_sink = Sink::new(2); // accepts 2 of 3, then backpressure
        let mut rejected = make_seq_with_sink(1, 8, true, rejected_sink, 0);
        let mut length = make_seq(2, 8, true);
        length.max_tokens = 2;
        let mut normal = make_seq(3, 8, true);
        let mut overflow = make_seq(4, 8, true);
        overflow.gen_start = u32::MAX;
        let mut active = vec![rejected, length, normal, overflow];
        mock.final_last = false;
        pure_step(&mut w, &mut active);
        assert_eq!(w.next_step_id, 2);
        assert!(active[0].window.times.is_empty());
        assert!(matches!(
            &active[0].terminal,
            Some(Err(BackendError::Rejected(m))) if m.as_str() == "token sink rejected output"
        ));
        assert!(active[1].window.times.is_empty());
        assert!(matches!(
            active[1].terminal,
            Some(Ok(BatchResult { finish_reason: FinishReason::Length }))
        ));
        assert_eq!(active[2].window.times.len(), 3);
        assert!(active[2].terminal.is_none());
        assert!(active[3].window.times.is_empty());
        assert!(matches!(
            &active[3].terminal,
            Some(Err(BackendError::Rejected(m))) if m.as_str() == "generated position exceeds ABI range"
        ));
        // A mixed step counts only the still-nonterminal decoder.
        let mut prefill = make_seq(5, 512, false);
        prefill.progress_at = Instant::now();
        active.retain(|s| s.terminal.is_none());
        active.insert(0, prefill);
        mock.decode_tokens = 2;
        mixed_step(&mut w, &mut active);
        assert_eq!(active[1].window.times.len(), 5);
    }

    // FINAL flag makes the decoder terminal Stop in a mixed step.
    {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 2;
        mock.prefill_emit = 1;
        mock.final_last = true;
        let mut prefill = make_seq(1, 512, false);
        prefill.progress_at = Instant::now();
        let mut active = vec![prefill, make_seq(2, 8, true)];
        mixed_step(&mut w, &mut active);
        assert!(active[1].window.times.is_empty());
        assert!(matches!(
            active[1].terminal,
            Some(Ok(BatchResult { finish_reason: FinishReason::Stop }))
        ));
        assert_eq!(w.next_step_id, 2);
    }

    // Nonterminal zero-output is impossible for a decode slot: apply_track
    // marks it terminal Rejected and nothing is recorded. The chosen prefill
    // slot with zero output stays nonterminal but has no window.
    {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 0;
        mock.prefill_emit = 0;
        let mut prefill = make_seq(1, 512, false);
        prefill.progress_at = Instant::now();
        let mut active = vec![prefill, make_seq(2, 8, true)];
        mixed_step(&mut w, &mut active);
        assert!(active[0].terminal.is_none(), "prefill zero output remains nonterminal");
        assert!(active[0].window.times.is_empty());
        assert!(matches!(
            &active[1].terminal,
            Some(Err(BackendError::Rejected(m))) if m.as_str() == "decode step emitted no token"
        ));
        assert!(active[1].window.times.is_empty());
        assert_eq!(w.next_step_id, 2);
    }

    // Pure zero-output decoder.
    {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 0;
        let mut active = vec![make_seq(1, 8, true)];
        pure_step(&mut w, &mut active);
        assert!(matches!(
            &active[0].terminal,
            Some(Err(BackendError::Rejected(m))) if m.as_str() == "decode step emitted no token"
        ));
        assert!(active[0].window.times.is_empty());
        assert_eq!(w.next_step_id, 2);
    }

    // Mixed step with one backpressured decoder and one live peer: only the
    // live peer records its accepted tokens.
    {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 2;
        mock.prefill_emit = 1;
        let mut prefill = make_seq(1, 512, false);
        prefill.progress_at = Instant::now();
        let mut active = vec![
            prefill,
            make_seq_with_sink(2, 8, true, Sink::new(1), 0),
            make_seq(3, 8, true),
        ];
        mixed_step(&mut w, &mut active);
        assert!(active[1].window.times.is_empty());
        assert!(matches!(
            &active[1].terminal,
            Some(Err(BackendError::Rejected(m))) if m.as_str() == "token sink rejected output"
        ));
        assert_eq!(active[2].window.times.len(), 2);
        assert!(active[2].terminal.is_none());
    }
}

#[test]
fn d88_non_adaptive_mixed_abandoned_staging_then_cancel_clears() {
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    mock.decode_tokens = 1;
    let mut decs = vec![make_seq(2, 8, true), make_seq(3, 8, true)];
    for _ in 0..400 {
        pure_step(&mut w, &mut decs);
    }
    assert_eq!(w.next_step_id, 401);
    // Short prefill (< COLD_PREFILL) => non-adaptive mixed (cold None).
    let mut short = make_seq(4, 512, false);
    short.progress_at = Instant::now();
    let mut active = vec![short];
    active.extend(decs);
    mock.stage_status = 1;
    mixed_step(&mut w, &mut active); // prepares 401 before non-adaptive branch, fails staging
    assert_eq!(w.next_step_id, 401);
    assert!(active[0].terminal.is_some());
    for d in &active[1..] {
        assert_eq!(d.window.times.len(), 400);
    }
    active.retain(|s| s.seq_id != 4);
    w.cancel_step(9_999, 0); // standalone cancel consumes 401
    assert_eq!(w.next_step_id, 402);
    let mut short2 = make_seq(5, 512, false);
    short2.progress_at = Instant::now();
    active.insert(0, short2);
    mock.stage_status = 0;
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, 403);
    assert_eq!(mock.calls.last().unwrap().slots[0].token_count, 512);
    for d in &active[1..] {
        assert_eq!(d.window.times.len(), 1, "non-adaptive mixed clears stale history after miss");
    }
}

#[test]
fn d88_window_footprint_no_realloc_after_reserve() {
    let now = Instant::now();
    let mut w = DecodeWindow::default();
    assert_eq!(w.times.capacity(), 0);
    w.begin_step(1);
    assert!(w.times.capacity() >= 400);
    let cap = w.times.capacity();
    for i in 0..100 {
        w.record(now, 4);
        w.begin_step(2 + i);
    }
    assert_eq!(w.times.capacity(), cap, "pre-reserved ring must not realloc");
    println!(
        "Instant bytes={} capacity={} ring_payload_bytes={}",
        std::mem::size_of::<Instant>(),
        cap,
        cap * std::mem::size_of::<Instant>()
    );
}

#[test]
fn d88_callback_protocol_error_aborts_step_without_recording() {
    for bad_step in [true, false] {
        let mut mock = Box::new(MockState::new());
        let ptr: *mut MockState = &mut *mock;
        let mut w = EngineWorker::test_new(ptr, true);
        mock.decode_tokens = 2;
        mock.protocol_bad_step = bad_step;
        mock.protocol_bad_index = !bad_step;
        let mut active = vec![make_seq(1, 8, true), make_seq(2, 8, true)];
        pure_step(&mut w, &mut active);
        // Engine returns protocol error; call_engine_step must not advance the
        // id and abort_work removes active; no window records.
        assert_eq!(w.next_step_id, 1);
        assert!(active.is_empty());
        assert!(mock.calls.len() == 1);
        // Mixed path with callback protocol error also aborts and records nothing.
        let mut mock2 = Box::new(MockState::new());
        let ptr2: *mut MockState = &mut *mock2;
        let mut w2 = EngineWorker::test_new(ptr2, true);
        mock2.decode_tokens = 1;
        mock2.protocol_bad_step = bad_step;
        mock2.protocol_bad_index = !bad_step;
        let mut prefill = make_seq(1, 512, false);
        prefill.progress_at = Instant::now();
        let mut active2 = vec![prefill, make_seq(2, 8, true)];
        mixed_step(&mut w2, &mut active2);
        assert_eq!(w2.next_step_id, 1);
        assert!(active2.is_empty());
    }
}

#[test]
fn d88_parked_resume_starts_fresh_and_max_step_id_is_safe() {
    // Fresh window on a resumed sequence entering at a large step id.
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    w.next_step_id = 50;
    mock.decode_tokens = 1;
    let mut resumed = make_seq(7, 8, true);
    resumed.resumed = true;
    // A stale timestamp on a freshly constructed window cannot match step 50.
    resumed.window.record(Instant::now(), 99);
    let mut active = vec![resumed];
    pure_step(&mut w, &mut active);
    assert_eq!(active[0].window.times.len(), 1, "stale pre-begin history cleared");
    assert_eq!(w.next_step_id, 51);
    pure_step(&mut w, &mut active);
    assert_eq!(active[0].window.times.len(), 2);
    assert_eq!(w.next_step_id, 52);

    // Window boundary at u64::MAX: peek_step_id refuses MAX before any engine
    // call, so MAX can only be prepared (never recorded) in production. The
    // reachable duplicate preparation must stay idempotent and not panic.
    let now = Instant::now();
    let mut win = DecodeWindow::default();
    win.begin_step(u64::MAX - 1);
    win.record(now, 1);
    assert_eq!(win.times.len(), 1);
    win.begin_step(u64::MAX);
    assert_eq!(win.times.len(), 1, "MAX follows MAX-1");
    win.begin_step(u64::MAX);
    assert_eq!(win.times.len(), 1, "duplicate begin is idempotent");

    // Worker boundary: peek_step_id refuses u64::MAX. Pure decode marks the
    // decoder terminal; mixed prepares then marks chosen + decoders terminal.
    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    w.next_step_id = u64::MAX;
    let mut active = vec![make_seq(1, 8, true)];
    pure_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, u64::MAX);
    assert!(mock.calls.is_empty());
    assert!(matches!(
        &active[0].terminal,
        Some(Err(BackendError::Rejected(m))) if m.as_str() == "engine step id space exhausted"
    ));
    assert!(active[0].window.times.is_empty());

    let mut mock = Box::new(MockState::new());
    let ptr: *mut MockState = &mut *mock;
    let mut w = EngineWorker::test_new(ptr, true);
    w.next_step_id = u64::MAX;
    let mut prefill = make_seq(1, 512, false);
    prefill.progress_at = Instant::now();
    let mut active = vec![prefill, make_seq(2, 8, true)];
    mixed_step(&mut w, &mut active);
    assert_eq!(w.next_step_id, u64::MAX);
    assert!(mock.calls.is_empty());
    assert!(matches!(
        &active[0].terminal,
        Some(Err(BackendError::Rejected(m))) if m.as_str() == "engine step id space exhausted"
    ));
    assert!(matches!(
        &active[1].terminal,
        Some(Err(BackendError::Rejected(m))) if m.as_str() == "engine step id space exhausted"
    ));
    assert!(active[1].window.times.is_empty());
}
