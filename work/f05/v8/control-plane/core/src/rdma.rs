//! Pointer-free scalar RDMA ring-slot, sequence, credit, and epoch guards.
//!
//! These predicates model the receive-side validation of the control ring:
//! an out-of-range slot, a stale/duplicate sequence, a credit for a sequence
//! that was never posted, a mismatched epoch, or a sequence/slot mismatch is
//! always rejected. Sequence progression is explicit: accepting `expected_seq`
//! advances to `expected_seq + 1`, so the receiver can never freeze on the
//! first tag and never accepts a terminal value whose successor is the reject
//! sentinel.

/// Sentinel returned by [`rdma_seq_advance`] when a tag must be rejected.
pub const RDMA_REJECT_U64: u64 = u64::MAX;

/// Decide whether `slot` addresses a slot of a ring with `slot_count` slots.
#[inline]
pub fn rdma_slot_allowed(slot: u32, slot_count: u32) -> bool {
    (slot_count != 0) & (slot < slot_count)
}

/// Advance the expected receive sequence when `wire_seq` is the exact next
/// in-flight sequence.
///
/// Returns `expected_seq + 1` on acceptance and [`RDMA_REJECT_U64`] otherwise.
/// The caller starts `expected_seq` at `0`, so the first tag (`0`) always
/// advances the state instead of leaving a negative sentinel frozen.
#[inline]
pub fn rdma_seq_advance(expected_seq: u64, wire_seq: u64, in_flight: bool) -> u64 {
    if in_flight & (wire_seq == expected_seq) & (expected_seq < RDMA_REJECT_U64 - 1) {
        expected_seq + 1
    } else {
        RDMA_REJECT_U64
    }
}

/// Validate a control-ring tag across epoch, slot, sequence, and in-flight state.
///
/// Every condition is checked with no early exit except the zero ring-depth
/// guard needed before forming `slot_count - 1`. A matching tag guarantees:
/// the epoch is nonzero and equal, `slot_count` is a nonzero power of two
/// (the transport ring depth is 8), `slot` is in range and equals
/// `wire_seq % slot_count` (computed as `wire_seq & (slot_count - 1)`, which is
/// exact for power-of-two ring depths), `expected_seq` has a successor that is
/// not the reject sentinel, and a collective is in flight.
#[inline]
pub fn rdma_tag_allowed(
    current_epoch: u32,
    wire_epoch: u32,
    expected_seq: u64,
    wire_seq: u64,
    slot: u32,
    slot_count: u32,
    in_flight: bool,
) -> bool {
    if slot_count == 0 {
        return false;
    }
    let count = slot_count as u64;
    let mask = count - 1;
    let power_of_two = (count & mask) == 0;
    let expected_slot = (wire_seq & mask) as u32;
    (current_epoch != 0)
        & (current_epoch == wire_epoch)
        & power_of_two
        & (slot < slot_count)
        & (slot == expected_slot)
        & (expected_seq < RDMA_REJECT_U64 - 1)
        & in_flight
        & (wire_seq == expected_seq)
}

/// Decide whether a received CREDIT tag may advance the consumer window.
///
/// A credit is accepted only for chunk `0`, an exact 8-byte payload, a valid
/// slot, an active in-flight collective, and `seq == last_consumed + 1` with
/// `seq <= next_seq`. Retired credits still require an in-flight collective,
/// matching the C receiver. The early return prevents `last_consumed + 1`
/// from overflowing when `last_consumed` is at or above `RDMA_REJECT_U64 - 1`.
#[inline]
pub fn rdma_credit_allowed(
    last_consumed: u64,
    next_seq: u64,
    in_flight: bool,
    seq: u64,
    chunk: u32,
    byte_len: u32,
    slot: u32,
    slot_count: u32,
) -> bool {
    if last_consumed >= RDMA_REJECT_U64 - 1 {
        return false;
    }
    let next_credit = last_consumed + 1;
    (chunk == 0)
        & (byte_len == 8)
        & (slot_count != 0)
        & (slot < slot_count)
        & in_flight
        & (seq == next_credit)
        & (seq <= next_seq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_rejects_sequence_slot_mismatch() {
        assert!(!rdma_tag_allowed(1, 1, 1, 1, 0, 8, true));
        assert!(rdma_tag_allowed(1, 1, 1, 1, 1, 8, true));
        // Ring depth must be a power of two; non-power-of-two fails closed.
        assert!(!rdma_tag_allowed(1, 1, 1, 1, 1, 6, true));
    }

    #[test]
    fn tag_rejects_terminal_sequence_without_successor() {
        assert!(!rdma_tag_allowed(1, 1, u64::MAX, u64::MAX, 7, 8, true));
        let accepted = rdma_tag_allowed(1, 1, 6, 6, 6, 8, true);
        assert!(accepted);
        assert!(rdma_seq_advance(6, 6, true) != RDMA_REJECT_U64);
    }

    #[test]
    fn credit_requires_in_flight_even_for_retired_sequence() {
        assert!(!rdma_credit_allowed(0, 2, false, 1, 0, 8, 1, 8));
        assert!(rdma_credit_allowed(0, 2, true, 1, 0, 8, 1, 8));
    }

    #[test]
    fn credit_does_not_overflow_under_checks() {
        assert!(!rdma_credit_allowed(u64::MAX, 0, true, 0, 0, 8, 0, 8));
        assert!(!rdma_credit_allowed(u64::MAX - 1, 0, true, 0, 0, 8, 0, 8));
        assert!(rdma_credit_allowed(
            u64::MAX - 2,
            u64::MAX - 1,
            true,
            u64::MAX - 1,
            0,
            8,
            7,
            8
        ));
    }
}
