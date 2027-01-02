use halomesh_core::*;

#[test]
fn only_live_matching_unfenced_checkpoints_are_reusable() {
    for mask in 0..256u32 {
        let bit = |i: u32| mask & (1u32 << i) != 0;
        let admit = cache_entry_admit(
            1,
            1 + u32::from(bit(0)),
            9,
            9 + u64::from(bit(1)),
            !bit(2),
            !bit(3),
            !bit(4),
            !bit(5),
            bit(6),
            bit(7),
        );
        assert_eq!(admit, mask == 0);
        assert_eq!(purge_fence_blocks(bit(6), bit(7)), mask >= 64);
        assert_eq!(
            purge_reclaim_complete(u64::from(bit(0)), u64::from(bit(1)), u64::from(bit(2))),
            mask & 7 == 0
        );
    }
}

#[test]
fn armor_fails_closed_for_unknown_codes_and_worker_errors() {
    for decision in [0, 1, 2, 3, u32::MAX] {
        for calls in [false, true] {
            for verdict in [0, 1, u32::MAX] {
                for failure in [0, 1, u32::MAX] {
                    let expected = match (decision, calls, verdict, failure) {
                        (1, ..) | (2, false, ..) | (2, true, 0, 0) => 1,
                        (2, true, _, 1..) => 2,
                        _ => 0,
                    };
                    assert_eq!(
                        armor_final_decision(decision, calls, verdict, failure),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn planning_bounds_hold_at_counter_and_clock_limits() {
    for n in [0, 1, 2, 8, u32::MAX] {
        assert_eq!(prefill_reserve_floor(n, 5, 3), n.min(3));
        assert_eq!(prefill_chunk_budget(0, 0, 1, n, 8), n.min(1));
        assert_eq!(prefill_chunk_budget(u64::MAX, 0, 1, n, u32::MAX), n);
        assert_eq!(prefill_chunk_budget(100, 1, 1, 512, n), n.min(10));
        assert_eq!(prefill_chunk_budget(1, 1, 16, 512, n), n.min(16));
        for user in [0, 1, 8, u64::MAX] {
            for floor in [0, 3, u64::MAX] {
                for cap in [0, 5, u64::MAX] {
                    let room = cap.saturating_sub(user.saturating_sub(floor));
                    assert_eq!(
                        u64::from(fairness_lead_allow(user, floor, cap, n)),
                        room.min(n.into())
                    );
                }
            }
        }
    }
}

#[test]
fn rollback_preserves_every_page_containing_kept_tokens() {
    for rows in 0..=577 {
        for emitted in 0..=520 {
            assert_eq!(spec_valid_rows(rows, emitted), rows.min(emitted.max(1)));
        }
    }
    for rejected in 0..=8192 {
        assert_eq!(journal_restore_count(rejected, 128), rejected.min(128));
    }
    for window in [1, 2, 127, 128, u64::MAX] {
        for pos in [0, 1, 127, 128, u64::MAX - 1, u64::MAX] {
            for keep in 1..=577 {
                let first = spec_page_rollback_first(pos, keep, window);
                assert_eq!(
                    first,
                    pos.checked_add(keep)
                        .map_or(u64::MAX, |end| end.div_ceil(window))
                );
            }
        }
    }
    assert_eq!(spec_page_rollback_first(0, 0, 128), u64::MAX);
    assert_eq!(spec_page_rollback_first(0, 1, 0), u64::MAX);
}
