
    #[test]
    fn d67_scenario_decision_metrics() {
        // A: pure decode -> mixed (grant and cold completion decisions).
        let mut mock_a = D67Mock::new(1);
        let mut worker_a = d67_worker(&mut mock_a);
        let mut active_a = vec![d67_decoder(2)];
        let mut pending_a = Vec::new();
        for _ in 0..400 {
            d67_warm(&mut worker_a);
            worker_a.run_decode_batch(&mut active_a, &mut pending_a);
        }
        let a_pure_steps = mock_a.pure_decode_steps;
        let a_window_step = active_a[0].window.test_step();
        let a_window_entries = active_a[0].window.test_entries();
        mock_a.prefills.clear();
        let mut cold_a = d67_cold(1, 5_680, 8_192);
        cold_a.progress_at = Instant::now();
        active_a.insert(0, cold_a);
        let mut cursor_a = 1u32;
        d67_warm(&mut worker_a);
        let before = mock_a.prefills.len();
        worker_a.run_mixed_batch(&mut active_a, &mut pending_a, &mut cursor_a);
        let first_a: Vec<usize> = mock_a.prefills[before..].iter().map(|p| p.1).collect();
        let a_first_grant = first_a.first().copied().unwrap_or(0);
        let mut a_chunks = first_a;
        let mut a_steps = 1usize;
        let mut a_yields = usize::from(a_first_grant == 0);
        while !active_a[0].prefill_done && active_a[0].terminal.is_none() && a_steps < 1_000 {
            d67_warm(&mut worker_a);
            let before = mock_a.prefills.len();
            worker_a.run_mixed_batch(&mut active_a, &mut pending_a, &mut cursor_a);
            a_steps += 1;
            if mock_a.prefills.len() > before {
                a_chunks.extend(mock_a.prefills[before..].iter().map(|p| p.1));
            } else {
                a_yields += 1;
            }
        }
        let a_total_rows: usize = a_chunks.iter().sum();
        println!(
            "SCENARIO_A pure_steps={a_pure_steps} window_step={a_window_step} window_entries={a_window_entries} first_grant_rows={a_first_grant} cold_steps={a_steps} pure_yields={a_yields} total_rows={a_total_rows} done={}",
            active_a[0].prefill_done
        );

        // B: mixed -> pure -> mixed (history loss resets the next grant).
        let mut mock_b = D67Mock::new(1);
        let mut worker_b = d67_worker(&mut mock_b);
        let mut cold_b = d67_cold(1, COLD_PREFILL, 1_000_000);
        cold_b.progress_at = Instant::now();
        let mut active_b = vec![cold_b, d67_decoder(2)];
        let mut pending_b = Vec::new();
        let mut cursor_b = 1u32;
        for _ in 0..400 {
            d67_warm(&mut worker_b);
            worker_b.run_mixed_batch(&mut active_b, &mut pending_b, &mut cursor_b);
        }
        let b_mixed_entries = active_b[1].window.test_entries();
        let b_mixed_step = active_b[1].window.test_step();
        let b_cold_unfinished = !active_b[0].prefill_done;
        active_b.remove(0);
        let pure_before = mock_b.pure_decode_steps;
        for _ in 0..5 {
            d67_warm(&mut worker_b);
            worker_b.run_decode_batch(&mut active_b, &mut pending_b);
        }
        let b_pure_steps = mock_b.pure_decode_steps - pure_before;
        let b_pure_entries = active_b[0].window.test_entries();
        let b_pure_step = active_b[0].window.test_step();
        mock_b.prefills.clear();
        let mut cold_b2 = d67_cold(3, 5_680, 8_192);
        cold_b2.progress_at = Instant::now();
        active_b.insert(0, cold_b2);
        d67_warm(&mut worker_b);
        let before = mock_b.prefills.len();
        worker_b.run_mixed_batch(&mut active_b, &mut pending_b, &mut cursor_b);
        let first_b: Vec<usize> = mock_b.prefills[before..].iter().map(|p| p.1).collect();
        let b_first_grant = first_b.first().copied().unwrap_or(0);
        let mut b_chunks = first_b;
        let mut b_steps = 1usize;
        let mut b_yields = usize::from(b_first_grant == 0);
        while !active_b[0].prefill_done && active_b[0].terminal.is_none() && b_steps < 1_000 {
            d67_warm(&mut worker_b);
            let before = mock_b.prefills.len();
            worker_b.run_mixed_batch(&mut active_b, &mut pending_b, &mut cursor_b);
            b_steps += 1;
            if mock_b.prefills.len() > before {
                b_chunks.extend(mock_b.prefills[before..].iter().map(|p| p.1));
            } else {
                b_yields += 1;
            }
        }
        let b_total_rows: usize = b_chunks.iter().sum();
        println!(
            "SCENARIO_B mixed_entries={b_mixed_entries} mixed_step={b_mixed_step} cold_unfinished={b_cold_unfinished} pure_steps={b_pure_steps} window_step_after_pure={b_pure_step} window_entries_after_pure={b_pure_entries} first_grant_rows={b_first_grant} cold_steps={b_steps} pure_yields={b_yields} total_rows={b_total_rows} done={}",
            active_b[0].prefill_done
        );
    }
