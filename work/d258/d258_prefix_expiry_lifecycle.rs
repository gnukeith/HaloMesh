// D258 additive integration test for coordinator B compilation.
// Real Scheduler + FfiBackend + EngineWorker with a synchronous mock engine.
// Distinguishes idle vs active expiry, active cancellation, multiple owners,
// slot reuse, cancel-step errors and double-cancel controls.
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use halomesh_control_plane::ffi::{
    Backend, BackendError, FfiBackend, FinishReason, HM_STEP_FLAG_EMIT, HM_STEP_FLAG_FIRST_PREFILL,
    HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE, HM_STEP_KIND_PREFILL, HmStepBatch, HmTokenCb,
    HmTokenEvent, SamplingParams, StringSink, TokenSink, model_scope_id,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::MemoryBudget;
use halomesh_control_plane::scheduler::{
    ACTIVE_SEQ_STATE_BYTES, Scheduler, SchedulerConfig, SchedulerError,
};
use halomesh_control_plane::session::{SessionKey, SessionRequest};

#[derive(Clone, Copy, Debug)]
struct CancelRecord {
    step_id: u64,
    seq_id: u32,
    pos: u32,
    ok: bool,
}

#[derive(Default)]
struct MockInner {
    next_emit: HashMap<u32, u32>,
    cancels: Vec<CancelRecord>,
    prefills: Vec<(u64, u32, u32, u8)>,
    emits: Vec<(u64, u32)>,
    last_prefill_seq: Option<u32>,
    gate_armed: bool,
    gate_entered: bool,
    gate_released: bool,
    fail_cancel: bool,
}

struct Mock {
    inner: Mutex<MockInner>,
    cv: Condvar,
}

impl Default for Mock {
    fn default() -> Self {
        Self {
            inner: Mutex::new(MockInner::default()),
            cv: Condvar::new(),
        }
    }
}

unsafe extern "C" fn d258_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    let mock = unsafe { &*(ctx as *const Mock) };
    let b = unsafe { &*batch };
    let slots: Vec<_> = (0..b.n_slots as usize).map(|i| b.slots[i]).collect();
    let mut events: Vec<HmTokenEvent> = Vec::new();
    let mut gate_wait = false;
    {
        let Ok(mut inner) = mock.inner.lock() else {
            return -1;
        };
        let mut has_work = false;
        let mut any_cancel = false;
        let fail_cancel = inner.fail_cancel;
        for (i, s) in slots.iter().enumerate() {
            match s.kind {
                HM_STEP_KIND_CANCEL => {
                    any_cancel = true;
                    inner.cancels.push(CancelRecord {
                        step_id: b.step_id,
                        seq_id: s.seq_id,
                        pos: s.pos,
                        ok: !fail_cancel,
                    });
                }
                HM_STEP_KIND_PREFILL => {
                    has_work = true;
                    inner.prefills.push((b.step_id, s.seq_id, s.pos, s.flags));
                    inner.last_prefill_seq = Some(s.seq_id);
                }
                HM_STEP_KIND_DECODE => {
                    has_work = true;
                }
                _ => return -1,
            }
            if s.kind != HM_STEP_KIND_CANCEL
                && (s.flags & HM_STEP_FLAG_EMIT != 0 || s.kind == HM_STEP_KIND_DECODE)
            {
                let index = {
                    let next = inner.next_emit.entry(s.seq_id).or_insert(0);
                    let index = *next;
                    *next += 1;
                    index
                };
                events.push(HmTokenEvent {
                    seq_id: s.seq_id,
                    token_id: 1000 + s.seq_id * 100 + index,
                    index,
                    flags: 0,
                    step_id: b.step_id,
                    text: std::ptr::null(),
                    text_len: 0,
                    slot_index: i as u32,
                });
                inner.emits.push((b.step_id, s.seq_id));
            }
        }
        if any_cancel {
            mock.cv.notify_all();
            if fail_cancel {
                return -1;
            }
        }
        if has_work && inner.gate_armed && !inner.gate_entered {
            inner.gate_entered = true;
            inner.gate_armed = false;
            mock.cv.notify_all();
            gate_wait = true;
        }
    }
    if gate_wait {
        let deadline = Instant::now() + Duration::from_secs(5);
        let Ok(mut inner) = mock.inner.lock() else {
            return -1;
        };
        while !inner.gate_released {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return -1;
            }
            let Ok((next, _)) = mock.cv.wait_timeout(inner, left) else {
                return -1;
            };
            inner = next;
        }
    }
    for ev in events {
        if unsafe { cb(cb_ctx, &ev) } != 0 {
            return -1;
        }
    }
    0
}

fn temp_dir(label: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-d258-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn auth_for(keys: &Arc<KeyStore>, user: u32) -> AuthContext {
    let created = keys.add_key(Some(user), false, false).expect("key");
    keys.verify(&created.raw_key).expect("auth")
}

fn arm_gate(mock: &Mock) {
    let mut inner = mock.inner.lock().expect("mock lock");
    inner.gate_armed = true;
    inner.gate_entered = false;
    inner.gate_released = false;
}

fn wait_gate_entered(mock: &Mock, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    let mut inner = mock.inner.lock().expect("mock lock");
    while !inner.gate_entered {
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(!left.is_zero(), "active step did not reach gate");
        let (next, _) = mock
            .cv
            .wait_timeout(inner, left)
            .expect("gate wait poisoned");
        inner = next;
    }
}

fn release_gate(mock: &Mock) {
    let mut inner = mock.inner.lock().expect("mock lock");
    inner.gate_released = true;
    mock.cv.notify_all();
}

fn wait_cancel(mock: &Mock, seq_id: u32, timeout: Duration) -> CancelRecord {
    let deadline = Instant::now() + timeout;
    let mut inner = mock.inner.lock().expect("mock lock");
    loop {
        if let Some(record) = inner.cancels.iter().find(|c| c.seq_id == seq_id) {
            return *record;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(
            !left.is_zero(),
            "D258 engine cancel for seq {seq_id} not observed"
        );
        let (next, _) = mock
            .cv
            .wait_timeout(inner, left)
            .expect("cancel wait poisoned");
        inner = next;
    }
}

fn count_cancels(mock: &Mock, seq_id: u32) -> usize {
    mock.inner
        .lock()
        .expect("mock lock")
        .cancels
        .iter()
        .filter(|c| c.seq_id == seq_id)
        .count()
}

struct Rig {
    scheduler: Arc<Scheduler>,
    backend: Arc<dyn Backend>,
    mock: Arc<Mock>,
    keys: Arc<KeyStore>,
    budget: Arc<Mutex<MemoryBudget>>,
    dir: PathBuf,
}

impl Rig {
    fn new(label: &str, ttl: Duration, max_seqs: u32) -> Self {
        let dir = temp_dir(label);
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keystore"),
        );
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let mock = Arc::new(Mock::default());
        let ctx = Arc::as_ptr(&mock) as *mut c_void;
        let backend: Arc<dyn Backend> = Arc::new(unsafe {
            FfiBackend::new(ctx, d258_step)
                .with_prefix_cache(false)
                .with_mixed_batch(false)
                .with_max_batch_seqs(8)
                .with_session_config(16, ttl)
        });
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget.clone(),
            backend.clone(),
            SchedulerConfig {
                max_seqs,
                tokenizer_fingerprint: [7u8; 32],
                ..Default::default()
            },
        ));
        Self {
            scheduler,
            backend,
            mock,
            keys,
            budget,
            dir,
        }
    }

    fn kv_used(&self) -> u64 {
        self.budget.lock().expect("budget lock").kv_used()
    }

    fn cleanup(self) {
        let Rig {
            scheduler,
            backend,
            mock,
            keys,
            budget,
            dir,
        } = self;
        drop(scheduler);
        drop(backend);
        drop(mock);
        drop(keys);
        drop(budget);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn d258_idle_expiry_emits_one_cancel_before_reuse() {
    let rig = Rig::new("idle", Duration::from_millis(200), 1);
    let auth_a = auth_for(&rig.keys, 9);
    let auth_reuse = auth_for(&rig.keys, 30);
    let model = "d258-idle-model";
    let tok_fp = rig.scheduler.config().tokenizer_fingerprint;
    let key = SessionKey::new(9, model_scope_id(model), tok_fp, [0x11; 16]);
    let sink = StringSink::default();
    let res = rig
        .scheduler
        .submit_batch_with_session(
            &auth_a,
            9,
            model,
            vec![10, 11, 12, 13],
            1,
            SessionRequest {
                key,
                park_on_finish: true,
            },
            &sink,
        )
        .expect("turn1 park");
    assert_eq!(res.finish_reason, FinishReason::Length);
    assert_eq!(res.output_tokens, 1);
    let seq_id = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("turn1 seq id");
    assert_eq!(seq_id, 1, "fresh sequence id");
    assert_eq!(rig.scheduler.running(), 1, "parked admission lease held");
    assert_eq!(rig.kv_used(), ACTIVE_SEQ_STATE_BYTES);
    // Capacity is still owned by the parked session; submit must be refused
    // before reaching the backend (no queue wake or side effect).
    let sink_probe = StringSink::default();
    let rejected = rig.scheduler.submit_batch(
        &auth_reuse,
        30,
        model,
        vec![20, 21],
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &sink_probe,
    );
    match rejected {
        Err(SchedulerError::Capacity) => {}
        other => panic!("pre-expiry capacity must remain held: {other:?}"),
    }
    // No new work is submitted: idle expiry alone must wake, release the lease
    // and send exactly one correct CANCEL for the parked sequence id/position.
    let cancel = wait_cancel(&rig.mock, seq_id, Duration::from_secs(2));
    assert!(cancel.ok, "expiry cancel succeeded");
    assert_eq!(cancel.pos, 4, "parked last_pos = input_len + emitted - 1");
    assert_eq!(rig.scheduler.running(), 0, "lease released before cancel");
    assert_eq!(rig.kv_used(), 0);
    assert_eq!(count_cancels(&rig.mock, seq_id), 1, "one orphan cancel");
    // Repeated discard/purge after expiry must not emit a double cancel.
    rig.scheduler.discard_parked_session(key);
    assert_eq!(rig.scheduler.purge_user(9), 0);
    assert_eq!(count_cancels(&rig.mock, seq_id), 1, "no double cancel");
    // Reuse the slot only after cancel; new sequence id/prefill follows cancel.
    let reuse_sink = StringSink::default();
    let reused = rig
        .scheduler
        .submit_batch(
            &auth_reuse,
            30,
            model,
            vec![20, 21],
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &reuse_sink,
        )
        .expect("slot reuse after release");
    assert_eq!(reused.finish_reason, FinishReason::Length);
    assert_eq!(reused.output_tokens, 1);
    assert_eq!(rig.scheduler.running(), 0);
    assert_eq!(rig.kv_used(), 0);
    let (reuse_seq, reuse_step) = {
        let inner = rig.mock.inner.lock().expect("mock lock");
        let entry = inner
            .prefills
            .iter()
            .find(|entry| entry.0 > cancel.step_id && entry.1 != seq_id)
            .copied()
            .expect("reuse prefill");
        (entry.1, entry.0)
    };
    assert!(cancel.step_id < reuse_step, "cancel must precede reuse");
    assert_ne!(reuse_seq, seq_id, "reuse gets a fresh sequence id");
    assert_eq!(count_cancels(&rig.mock, seq_id), 1);
    assert_eq!(count_cancels(&rig.mock, reuse_seq), 1);
    println!(
        "D258 idle_expiry: seq={seq_id} pos={} cancel_step={} reuse_seq={reuse_seq} \
         reuse_step={reuse_step} lease_released=1 double_cancel=0",
        cancel.pos, cancel.step_id
    );
    rig.cleanup();
}

#[test]
fn d258_active_expiry_cancels_parked_while_active_runs() {
    let rig = Rig::new("active", Duration::from_millis(250), 4);
    let auth_a = auth_for(&rig.keys, 9);
    let auth_b = auth_for(&rig.keys, 20);
    let model = "d258-active-model";
    let tok_fp = rig.scheduler.config().tokenizer_fingerprint;
    let key_a = SessionKey::new(9, model_scope_id(model), tok_fp, [0x22; 16]);
    let sink_a = StringSink::default();
    let res_a = rig
        .scheduler
        .submit_batch_with_session(
            &auth_a,
            9,
            model,
            vec![10, 11, 12, 13],
            1,
            SessionRequest {
                key: key_a,
                park_on_finish: true,
            },
            &sink_a,
        )
        .expect("park A");
    assert_eq!(res_a.output_tokens, 1);
    let seq_a = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("A seq id");
    arm_gate(&rig.mock);
    let (tx, rx) = std::sync::mpsc::channel();
    let sink_b: Arc<dyn TokenSink> = Arc::new(StringSink::default());
    rig.scheduler
        .submit_async_with_images(
            &auth_b,
            20,
            model,
            vec![30, 31, 32, 33],
            6,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            Vec::new(),
            None,
            None,
            sink_b,
            Box::new(move |result| {
                let _ = tx.send(result);
            }),
        )
        .expect("submit active B");
    wait_gate_entered(&rig.mock, Duration::from_secs(5));
    // Worker is inside B's active step; let A's TTL elapse before releasing.
    std::thread::sleep(Duration::from_millis(300));
    release_gate(&rig.mock);
    let cancel_a = wait_cancel(&rig.mock, seq_a, Duration::from_secs(2));
    assert!(cancel_a.ok, "A expiry cancel succeeded");
    assert_eq!(cancel_a.pos, 4, "A parked last_pos");
    let result_b = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("B completion");
    let b_out = result_b.expect("active B succeeds");
    assert_eq!(b_out.finish_reason, FinishReason::Length);
    assert_eq!(b_out.output_tokens, 6);
    let (seq_b, b_final_step) = {
        let inner = rig.mock.inner.lock().expect("mock lock");
        let seq_b = inner
            .prefills
            .iter()
            .find(|entry| entry.1 != seq_a)
            .map(|entry| entry.1)
            .expect("B seq id");
        let final_step = inner
            .emits
            .iter()
            .filter(|entry| entry.1 == seq_b)
            .map(|entry| entry.0)
            .max()
            .expect("B emits");
        (seq_b, final_step)
    };
    assert!(
        cancel_a.step_id < b_final_step,
        "A cancel step {} must precede B final emit step {}",
        cancel_a.step_id,
        b_final_step
    );
    assert_eq!(count_cancels(&rig.mock, seq_a), 1);
    assert_eq!(count_cancels(&rig.mock, seq_b), 1);
    assert_eq!(rig.scheduler.running(), 0);
    assert_eq!(rig.kv_used(), 0);
    println!(
        "D258 active_expiry: parked_seq={seq_a} cancel_step={} active_seq={seq_b} \
         active_final_step={b_final_step} active_tokens=6 lease_released=1",
        cancel_a.step_id
    );
    rig.cleanup();
}

#[test]
fn d258_active_cancellation_emits_one_cancel_without_duplicate() {
    let rig = Rig::new("cancel", Duration::from_millis(250), 2);
    let auth = auth_for(&rig.keys, 20);
    let model = "d258-cancel-model";
    arm_gate(&rig.mock);
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    let sink: Arc<dyn TokenSink> = Arc::new(StringSink::default());
    rig.scheduler
        .submit_async_with_images(
            &auth,
            20,
            model,
            vec![30, 31, 32, 33],
            6,
            SamplingParams::default(),
            false,
            None,
            None,
            cancel.clone(),
            Vec::new(),
            None,
            None,
            sink,
            Box::new(move |result| {
                let _ = tx.send(result);
            }),
        )
        .expect("submit active");
    wait_gate_entered(&rig.mock, Duration::from_secs(5));
    cancel.store(true, Ordering::Release);
    release_gate(&rig.mock);
    let result = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("cancel completion");
    match result {
        Err(SchedulerError::Backend(BackendError::Cancelled)) => {}
        other => panic!("active cancel outcome: {other:?}"),
    }
    let seq = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("active seq id");
    let cancel_record = wait_cancel(&rig.mock, seq, Duration::from_secs(1));
    assert!(cancel_record.ok, "active cancel step succeeded");
    assert_eq!(cancel_record.pos, 4, "pos is the last emitted position");
    assert_eq!(count_cancels(&rig.mock, seq), 1, "exactly one cancel");
    assert_eq!(rig.scheduler.running(), 0);
    assert_eq!(rig.kv_used(), 0);
    // Purge after completion must not emit a second cancel for the same seq.
    assert_eq!(rig.scheduler.purge_user(20), 0);
    assert_eq!(count_cancels(&rig.mock, seq), 1);
    println!(
        "D258 cancellation: seq={seq} pos={} cancel_step={} lease_released=1 \
         double_cancel=0",
        cancel_record.pos, cancel_record.step_id
    );
    rig.cleanup();
}

#[test]
fn d258_multiple_owners_isolate_discard_expiry_and_double_cancel() {
    let rig = Rig::new("owners", Duration::from_millis(500), 4);
    let model = "d258-owners-model";
    let model_id = model_scope_id(model);
    let tok_fp = rig.scheduler.config().tokenizer_fingerprint;
    let auth_a = auth_for(&rig.keys, 61);
    let auth_b = auth_for(&rig.keys, 62);
    let auth_c = auth_for(&rig.keys, 63);
    let auth_reuse = auth_for(&rig.keys, 64);
    let key_a = SessionKey::new(61, model_id, tok_fp, [0xA1; 16]);
    let key_b = SessionKey::new(62, model_id, tok_fp, [0xB2; 16]);
    let sink_a = StringSink::default();
    let res_a = rig
        .scheduler
        .submit_batch_with_session(
            &auth_a,
            61,
            model,
            vec![101, 102, 103, 104],
            1,
            SessionRequest {
                key: key_a,
                park_on_finish: true,
            },
            &sink_a,
        )
        .expect("park A");
    assert_eq!(res_a.output_tokens, 1);
    let seq_a = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("A seq id");
    let sink_b = StringSink::default();
    let res_b = rig
        .scheduler
        .submit_batch_with_session(
            &auth_b,
            62,
            model,
            vec![201, 202, 203, 204],
            1,
            SessionRequest {
                key: key_b,
                park_on_finish: true,
            },
            &sink_b,
        )
        .expect("park B");
    assert_eq!(res_b.output_tokens, 1);
    let seq_b = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("B seq id");
    assert_eq!(seq_a, 1);
    assert_eq!(seq_b, 2);
    assert_eq!(rig.scheduler.running(), 2);
    assert_eq!(rig.kv_used(), 2 * ACTIVE_SEQ_STATE_BYTES);
    // Unrelated owner C runs while A and B stay parked; neither is touched.
    let sink_c = StringSink::default();
    let res_c = rig
        .scheduler
        .submit_batch(
            &auth_c,
            63,
            model,
            vec![301, 302],
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &sink_c,
        )
        .expect("C");
    assert_eq!(res_c.finish_reason, FinishReason::Length);
    assert_eq!(res_c.output_tokens, 1);
    let seq_c = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("C seq id");
    assert_eq!(seq_c, 3);
    assert_eq!(count_cancels(&rig.mock, seq_a), 0);
    assert_eq!(count_cancels(&rig.mock, seq_b), 0);
    let cancel_c = wait_cancel(&rig.mock, seq_c, Duration::from_secs(1));
    assert_eq!(cancel_c.pos, 2, "C normal completion cancel");
    assert_eq!(rig.scheduler.running(), 2);
    assert_eq!(rig.kv_used(), 2 * ACTIVE_SEQ_STATE_BYTES);
    // Explicit discard cancels only B, once, releasing only B's lease.
    rig.scheduler.discard_parked_session(key_b);
    let cancel_b = wait_cancel(&rig.mock, seq_b, Duration::from_secs(2));
    assert!(cancel_b.ok);
    assert_eq!(cancel_b.pos, 4, "B parked last_pos");
    assert_eq!(rig.scheduler.running(), 1);
    assert_eq!(rig.kv_used(), ACTIVE_SEQ_STATE_BYTES);
    assert_eq!(count_cancels(&rig.mock, seq_a), 0);
    assert_eq!(count_cancels(&rig.mock, seq_b), 1);
    // Repeated discard/purge for B must not double cancel.
    rig.scheduler.discard_parked_session(key_b);
    assert_eq!(rig.scheduler.purge_user(62), 0);
    assert_eq!(count_cancels(&rig.mock, seq_b), 1);
    assert_eq!(rig.scheduler.running(), 1);
    // A expires while idle; repair must send one cancel without another wake.
    let cancel_a = wait_cancel(&rig.mock, seq_a, Duration::from_secs(2));
    assert!(cancel_a.ok);
    assert_eq!(cancel_a.pos, 4, "A parked last_pos");
    assert_eq!(rig.scheduler.running(), 0);
    assert_eq!(rig.kv_used(), 0);
    assert_eq!(count_cancels(&rig.mock, seq_a), 1);
    // Double-cancel controls after expiry: discard + purge emit nothing new.
    rig.scheduler.discard_parked_session(key_a);
    assert_eq!(rig.scheduler.purge_user(61), 0);
    assert_eq!(count_cancels(&rig.mock, seq_a), 1);
    assert_eq!(count_cancels(&rig.mock, seq_b), 1);
    // Fresh slot reuse gets a new sequence id after all parked releases.
    let reuse_sink = StringSink::default();
    let reused = rig
        .scheduler
        .submit_batch(
            &auth_reuse,
            64,
            model,
            vec![401, 402],
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &reuse_sink,
        )
        .expect("reuse");
    assert_eq!(reused.output_tokens, 1);
    let reuse_seq = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("reuse seq id");
    assert_eq!(reuse_seq, 4);
    assert!(
        cancel_b.step_id < cancel_a.step_id,
        "B discard precedes A expiry"
    );
    assert_eq!(rig.scheduler.running(), 0);
    assert_eq!(rig.kv_used(), 0);
    assert_eq!(count_cancels(&rig.mock, seq_a), 1);
    assert_eq!(count_cancels(&rig.mock, seq_b), 1);
    assert_eq!(count_cancels(&rig.mock, reuse_seq), 1);
    println!(
        "D258 owners: A_seq={seq_a} A_cancel_step={} B_seq={seq_b} B_cancel_step={} \
         C_seq={seq_c} reuse_seq={reuse_seq} double_cancel=0",
        cancel_a.step_id, cancel_b.step_id
    );
    rig.cleanup();
}

#[test]
fn d258_parked_resume_reuses_seq_and_cancel_uses_updated_pos() {
    let rig = Rig::new("resume", Duration::from_millis(250), 2);
    let auth = auth_for(&rig.keys, 41);
    let model = "d258-resume-model";
    let tok_fp = rig.scheduler.config().tokenizer_fingerprint;
    let key = SessionKey::new(41, model_scope_id(model), tok_fp, [0x51; 16]);
    let sink1 = StringSink::default();
    let res1 = rig
        .scheduler
        .submit_batch_with_session(
            &auth,
            41,
            model,
            vec![1, 2, 3, 4],
            1,
            SessionRequest {
                key,
                park_on_finish: true,
            },
            &sink1,
        )
        .expect("turn1 park");
    assert_eq!(res1.output_tokens, 1);
    let seq1 = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("turn1 seq id");
    assert_eq!(seq1, 1);
    assert_eq!(rig.scheduler.running(), 1);
    assert_eq!(rig.kv_used(), ACTIVE_SEQ_STATE_BYTES);
    // Mock token_id for sequence 1 index 0 is 1000 + 1*100 + 0 = 1100.
    let sink2 = StringSink::default();
    let res2 = rig
        .scheduler
        .submit_batch_with_session(
            &auth,
            41,
            model,
            vec![1, 2, 3, 4, 1100, 5, 6],
            1,
            SessionRequest {
                key,
                park_on_finish: true,
            },
            &sink2,
        )
        .expect("turn2 resumes parked session");
    assert_eq!(res2.finish_reason, FinishReason::Length);
    assert_eq!(res2.output_tokens, 1);
    {
        let inner = rig.mock.inner.lock().expect("mock lock");
        let resumed = inner
            .prefills
            .iter()
            .rev()
            .find(|entry| entry.1 == seq1)
            .expect("resumed prefill");
        assert_eq!(resumed.2, 5, "resumed prefill starts at prefix tokens");
        assert_eq!(
            resumed.3 & HM_STEP_FLAG_FIRST_PREFILL,
            0,
            "resume must not restart with FIRST_PREFILL"
        );
        assert_eq!(
            inner.emits.iter().filter(|entry| entry.1 == seq1).count(),
            2,
            "two generated tokens for seq id across resumed turns"
        );
    }
    assert_eq!(rig.scheduler.running(), 1, "adopted lease re-parked");
    assert_eq!(rig.kv_used(), ACTIVE_SEQ_STATE_BYTES);
    // Re-parked entry keeps seq id 1 and updated last_pos = 7 + 1 - 1 = 7.
    let cancel = wait_cancel(&rig.mock, seq1, Duration::from_secs(2));
    assert!(cancel.ok, "expiry cancel after resume succeeded");
    assert_eq!(cancel.pos, 7, "cancel uses updated parked last_pos");
    assert_eq!(count_cancels(&rig.mock, seq1), 1);
    assert_eq!(rig.scheduler.running(), 0);
    assert_eq!(rig.kv_used(), 0);
    assert_eq!(rig.scheduler.purge_user(41), 0);
    assert_eq!(count_cancels(&rig.mock, seq1), 1);
    println!(
        "D258 resume_expiry: seq={seq1} resumed_pos=5 cancel_pos={} \
         cancel_step={} lease_released=1 double_cancel=0",
        cancel.pos, cancel.step_id
    );
    rig.cleanup();
}

#[test]
fn d258_expiry_cancel_error_fails_closed_once() {
    let rig = Rig::new("error", Duration::from_millis(150), 1);
    let auth = auth_for(&rig.keys, 9);
    let auth_reuse = auth_for(&rig.keys, 30);
    let model = "d258-error-model";
    let tok_fp = rig.scheduler.config().tokenizer_fingerprint;
    let key = SessionKey::new(9, model_scope_id(model), tok_fp, [0xE1; 16]);
    let sink = StringSink::default();
    let res = rig
        .scheduler
        .submit_batch_with_session(
            &auth,
            9,
            model,
            vec![10, 11, 12, 13],
            1,
            SessionRequest {
                key,
                park_on_finish: true,
            },
            &sink,
        )
        .expect("park");
    assert_eq!(res.output_tokens, 1);
    let seq = rig
        .mock
        .inner
        .lock()
        .expect("mock lock")
        .last_prefill_seq
        .expect("seq id");
    rig.mock.inner.lock().expect("mock lock").fail_cancel = true;
    let attempt = wait_cancel(&rig.mock, seq, Duration::from_secs(2));
    assert!(!attempt.ok, "cancel step failed");
    assert_eq!(attempt.pos, 4, "cancel still carries exact parked pos");
    assert_eq!(count_cancels(&rig.mock, seq), 1, "no retry after error");
    // The worker sets broken just after the mock returns its error.
    let deadline = Instant::now() + Duration::from_secs(2);
    while rig.scheduler.backend_available() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        !rig.scheduler.backend_available(),
        "worker must mark broken"
    );
    assert_eq!(rig.scheduler.running(), 0, "lease released before error");
    assert_eq!(rig.kv_used(), 0);
    // Fail closed: a later request returns backend Unavailable, no success.
    let sink_reuse = StringSink::default();
    let rejected = rig.scheduler.submit_batch(
        &auth_reuse,
        30,
        model,
        vec![20, 21],
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &sink_reuse,
    );
    match rejected {
        Err(SchedulerError::Backend(BackendError::Unavailable)) => {}
        other => panic!("broken worker rejects cleanly: {other:?}"),
    }
    assert_eq!(rig.scheduler.running(), 0);
    assert_eq!(rig.kv_used(), 0);
    assert_eq!(count_cancels(&rig.mock, seq), 1);
    let prefills = rig.mock.inner.lock().expect("mock lock").prefills.len();
    assert_eq!(prefills, 1, "no work admitted after broken error");
    println!(
        "D258 cancel_error: seq={seq} attempt_step={} ok=false lease_released=1 \
         broken=1 retries=0 submit=unavailable reuse_prefills=0",
        attempt.step_id
    );
    rig.cleanup();
}
