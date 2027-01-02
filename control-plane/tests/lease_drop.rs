use halomesh_control_plane::scheduler::FabricGate;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[test]
fn probe_panicking_cancel_closure_does_not_strand_fabric() {
    let gate = FabricGate::new();
    let decode = gate.try_enter_decode().expect("decode");
    let calls = AtomicUsize::new(0);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        gate.acquire_burst_until(Instant::now() + Duration::from_millis(50), || {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                false
            } else {
                panic!("cancellation probe panic");
            }
        })
    }));
    assert!(outcome.is_err());
    drop(decode);
    assert_eq!(
        gate.decode_active(),
        0,
        "DecodeGuard::drop must recover a poisoned fabric state"
    );
    assert_eq!(
        gate.burst_waiting(),
        0,
        "panicking wait must restore burst_waiting"
    );
}

#[test]
fn expired_deadline_cannot_start_a_quiet_burst() {
    let gate = FabricGate::new();
    assert!(gate.acquire_burst_until(Instant::now(), || false).is_none());
    assert_eq!(gate.burst_waiting(), 0);
    assert!(!gate.burst_active());
    assert!(gate.try_enter_decode().is_some());
}
