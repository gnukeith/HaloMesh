
    // ===================== D57 RED accounting-gap reproduction =====================
    // Reference-wave8 run_decode_batch calls DecodeWindow::record_if_active without
    // begin_step. After a mixed step sets window.step = mixed step id, the next pure
    // decode step has step_id + 1, so record_if_active is a no-op. This test asserts
    // that pure decode progress is recorded and fails against the unmodified source.
    #[test]
    fn d57_red_pure_decode_window_is_not_recorded_after_mixed() {
        let mut mock = D57Mock::new(1);
        let mut worker = d57_worker(&mut mock, 1);
        worker.ema.decode_step_us = 10_000;
        worker.ema.prefill_us_per_tok = 250;
        worker.ema.decode_tok_per_step_x100 = 100;
        let mut cold = d57_cold_seq(1, COLD_PREFILL, 8_192);
        cold.progress_at = Instant::now();
        let decoder = d57_decoder(2, 1_000_000);
        let mut active = vec![cold, decoder];
        let mut pending_cancels = Vec::new();
        let mut cursor = 1u32;
        worker.run_mixed_batch(&mut active, &mut pending_cancels, &mut cursor);
        let (mixed_step, after_mixed) = active[1].window.test_state();
        assert_eq!(after_mixed, 1, "mixed step should record one decode token");
        active.remove(0); // prefill removed: pure decode branch
        worker.run_decode_batch(&mut active, &mut pending_cancels);
        let (pure_step, after_pure) = active[0].window.test_state();
        assert!(
            after_pure > after_mixed,
            "pure decode step did not record: mixed_step={mixed_step} pure_step={pure_step} \
             window_entries={after_mixed}->{after_pure}"
        );
    }
