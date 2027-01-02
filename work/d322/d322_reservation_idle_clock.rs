// D322 additive integration test for coordinator B compilation against
// H+MB8+D301 (+D258/B21 orphan guard). Real Scheduler + FfiBackend +
// EngineWorker with a synchronous mock engine. No production edit, no
// network/GPU/model payloads. Host-clock idle waits are bounded and measured;
// cohort gates place expiry, same-tick jobs, stale activity and cancellation
// deterministically. D297's test-only Debug correction (assert!(push.is_ok()))
// is preserved; no Job is pushed through a non-Debug expect here.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use halomesh_control_plane::ffi::{
    BackendError, BatchResult, FfiBackend, FfiExtensions, FinishReason, HM_STEP_FLAG_EMIT,
    HM_STEP_FLAG_FIRST_PREFILL, HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE, HM_STEP_KIND_PREFILL,
    HmStepBatch, HmTokenCb, HmTokenEvent, PrefixAttach, SamplingParams, TokenSink, model_scope_id,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::MemoryBudget;
use halomesh_control_plane::scheduler::{
    ACTIVE_SEQ_STATE_BYTES, Scheduler, SchedulerConfig, SchedulerError,
};
use halomesh_control_plane::session::{SessionKey, SessionRequest};

#[derive(Clone, Debug)]
struct Outcome {
    kind: String,
    tokens: u64,
    done_batch: usize,
    done_at: Instant,
}

#[derive(Clone, Debug)]
struct GrantRec {
    batch: usize,
    seq: u32,
    pos: u32,
    count: u32,
    flags: u8,
    n_decode: usize,
}

#[derive(Clone, Debug)]
struct CancelRec {
    batch: usize,
    seq: u32,
    pos: u32,
    ok: bool,
    at: Instant,
}

#[derive(Clone, Debug)]
struct StepRec {
    batch: usize,
    running: u32,
    kv_used: u64,
}

#[derive(Default)]
struct Inner {
    batches: usize,
    staged: usize,
    cold_final_grants: usize,
    emitted: HashMap<u32, u32>,
    steps: Vec<StepRec>,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    start_block_batch: Option<usize>,
    now_block_enabled: bool,
    hold_batch: Option<usize>,
    held_batch: Option<usize>,
}

struct Gate {
    inner: Mutex<Inner>,
    step_cv: Condvar,
    start_blocked: (Mutex<bool>, Condvar),
    start_release: (Mutex<bool>, Condvar),
    now_blocked: (Mutex<bool>, Condvar),
    now_release: (Mutex<bool>, Condvar),
    hold_blocked: (Mutex<bool>, Condvar),
    hold_release: (Mutex<bool>, Condvar),
    observer: Mutex<Option<(Weak<Scheduler>, Arc<Mutex<MemoryBudget>>)>>,
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            step_cv: Condvar::new(),
            start_blocked: (Mutex::new(false), Condvar::new()),
            start_release: (Mutex::new(false), Condvar::new()),
            now_blocked: (Mutex::new(false), Condvar::new()),
            now_release: (Mutex::new(false), Condvar::new()),
            hold_blocked: (Mutex::new(false), Condvar::new()),
            hold_release: (Mutex::new(false), Condvar::new()),
            observer: Mutex::new(None),
        }
    }
}

impl Gate {
    fn set_observer(&self, scheduler: &Arc<Scheduler>, budget: &Arc<Mutex<MemoryBudget>>) {
        *self
            .observer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some((Arc::downgrade(scheduler), budget.clone()));
    }

    fn observe(&self) -> (u32, u64) {
        let guard = self
            .observer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some((weak, budget)) = guard.as_ref() else {
            return (0, 0);
        };
        let Some(scheduler) = weak.upgrade() else {
            return (0, 0);
        };
        let running = scheduler.running();
        let kv = budget
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .kv_used();
        (running, kv)
    }
}

fn wait_flag(pair: &(Mutex<bool>, Condvar), what: &str) {
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut flag = pair
        .0
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    while !*flag {
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(!left.is_zero(), "{what} timeout");
        let (next, _) = pair
            .1
            .wait_timeout(flag, left)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        flag = next;
    }
}

fn set_flag(pair: &(Mutex<bool>, Condvar)) {
    let mut flag = pair
        .0
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *flag = true;
    pair.1.notify_all();
}

unsafe extern "C" fn d322_stage(
    ctx: *mut c_void,
    _slot: u32,
    _data: *const u32,
    count: u32,
) -> i32 {
    // SAFETY: the test Gate outlives every synchronous staging call.
    let gate = unsafe { &*(ctx as *const Gate) };
    if let Ok(mut inner) = gate.inner.lock() {
        inner.staged = count as usize;
    }
    0
}

unsafe extern "C" fn d322_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: the test Gate and batch are live for this synchronous call.
    let gate = unsafe { &*(ctx as *const Gate) };
    let b = unsafe { &*batch };
    let slots: Vec<_> = (0..b.n_slots as usize).map(|i| b.slots[i]).collect();
    let n_decode = slots
        .iter()
        .filter(|s| s.kind == HM_STEP_KIND_DECODE)
        .count();
    let (running, kv_used) = gate.observe();
    let at = Instant::now();
    let mut events: Vec<HmTokenEvent> = Vec::new();
    let mut block_start = false;
    let mut block_now = false;
    let mut block_hold = false;
    {
        let Ok(mut inner) = gate.inner.lock() else {
            return -1;
        };
        inner.batches += 1;
        let batch_no = inner.batches;
        if inner.start_block_batch == Some(batch_no) {
            block_start = true;
        }
        if inner.hold_batch == Some(batch_no) && inner.held_batch.is_none() {
            inner.held_batch = Some(batch_no);
            block_hold = true;
        }
        for (i, s) in slots.iter().enumerate() {
            match s.kind {
                HM_STEP_KIND_CANCEL => {
                    inner.cancels.push(CancelRec {
                        batch: batch_no,
                        seq: s.seq_id,
                        pos: s.pos,
                        ok: true,
                        at,
                    });
                    continue;
                }
                HM_STEP_KIND_PREFILL => {
                    if (s.token_offset as usize + s.token_count as usize) > inner.staged.max(1) {
                        return -1;
                    }
                    inner.grants.push(GrantRec {
                        batch: batch_no,
                        seq: s.seq_id,
                        pos: s.pos,
                        count: u32::from(s.token_count),
                        flags: s.flags,
                        n_decode,
                    });
                    if batch_no > 4 && s.seq_id != 1 && (s.flags & HM_STEP_FLAG_EMIT) != 0 {
                        inner.cold_final_grants += 1;
                    }
                }
                HM_STEP_KIND_DECODE => {}
                _ => return -1,
            }
            if s.kind == HM_STEP_KIND_DECODE || (s.flags & HM_STEP_FLAG_EMIT) != 0 {
                let idx = *inner.emitted.get(&s.seq_id).unwrap_or(&0);
                let text = "V";
                events.push(HmTokenEvent {
                    seq_id: s.seq_id,
                    token_id: 1_000 + idx,
                    index: idx,
                    flags: 0,
                    step_id: b.step_id,
                    text: text.as_ptr(),
                    text_len: text.len() as u32,
                    slot_index: i as u32,
                });
                inner.emitted.insert(s.seq_id, idx + 1);
            }
        }
        inner.steps.push(StepRec {
            batch: batch_no,
            running,
            kv_used,
        });
        if inner.now_block_enabled && batch_no == 803 && inner.cold_final_grants == 7 {
            block_now = true;
        }
    }
    gate.step_cv.notify_all();
    for ev in events {
        // SAFETY: the event is live for the synchronous callback.
        if unsafe { cb(cb_ctx, &ev) } != 0 {
            return -1;
        }
    }
    if block_start {
        set_flag(&gate.start_blocked);
        wait_flag(&gate.start_release, "start release");
    }
    if block_now {
        set_flag(&gate.now_blocked);
        wait_flag(&gate.now_release, "arrival release");
    }
    if block_hold {
        set_flag(&gate.hold_blocked);
        wait_flag(&gate.hold_release, "hold release");
    }
    0
}

struct NoopSink;

impl TokenSink for NoopSink {
    fn emit(&self, _token_id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
        true
    }
}

struct Outcomes {
    inner: Mutex<HashMap<String, Outcome>>,
    cv: Condvar,
}

impl Default for Outcomes {
    fn default() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
            cv: Condvar::new(),
        }
    }
}

impl Outcomes {
    fn wait_for(&self, label: &str, timeout: Duration) -> Outcome {
        let deadline = Instant::now() + timeout;
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if let Some(outcome) = guard.get(label) {
                return outcome.clone();
            }
            let now = Instant::now();
            assert!(now < deadline, "{label} completion timeout");
            let left = deadline.saturating_duration_since(now);
            let (next, _) = self
                .cv
                .wait_timeout(guard, left)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }
    }
}

fn wait_cancel(gate: &Arc<Gate>, seq: u32, timeout: Duration) -> Option<CancelRec> {
    let deadline = Instant::now() + timeout;
    let mut inner = gate
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    loop {
        if let Some(record) = inner.cancels.iter().find(|c| c.seq == seq) {
            return Some(record.clone());
        }
        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        let left = deadline.saturating_duration_since(now);
        let (next, _) = gate
            .step_cv
            .wait_timeout(inner, left)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner = next;
    }
}

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-d322-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn auth_for(keys: &Arc<KeyStore>, user: u32) -> AuthContext {
    let created = keys.add_key(Some(user), false, false).expect("key");
    keys.verify(&created.raw_key).expect("auth")
}

fn tokens_for(seq: u32, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| 10_000 * seq + (i as u32 % 9_973))
        .collect()
}

fn classify(result: Result<BatchResult, SchedulerError>) -> (String, u64) {
    match result {
        Ok(v) if v.finish_reason == FinishReason::Length => ("length".to_owned(), v.output_tokens),
        Ok(v) if v.finish_reason == FinishReason::Stop => ("stop".to_owned(), v.output_tokens),
        Err(SchedulerError::Backend(BackendError::Cancelled)) => ("cancel".to_owned(), 0),
        Err(SchedulerError::Backend(BackendError::Rejected(ref why)))
            if why == "mixed prefill cannot meet decode or progress deadline" =>
        {
            ("deadline".to_owned(), 0)
        }
        Err(SchedulerError::Backend(BackendError::Rejected(_))) => ("rejected".to_owned(), 0),
        Err(SchedulerError::Backend(BackendError::Unavailable)) => ("unavailable".to_owned(), 0),
        other => panic!("unexpected completion {other:?}"),
    }
}

fn build_backend(
    gate: &Arc<Gate>,
    ttl: Duration,
    max_batch_seqs: usize,
) -> Arc<dyn halomesh_control_plane::ffi::Backend> {
    let ctx = Arc::as_ptr(gate) as *mut c_void;
    Arc::new(unsafe {
        FfiBackend::new(ctx, d322_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d322_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(max_batch_seqs)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, ttl)
    })
}

fn submit_job(
    scheduler: &Arc<Scheduler>,
    auth: &AuthContext,
    owner: u32,
    model: &str,
    tokens: Vec<u32>,
    max_tokens: u32,
    prefix: Option<PrefixAttach>,
    session: Option<SessionRequest>,
    cancel: Arc<AtomicBool>,
    gate: &Arc<Gate>,
    label: &str,
    outcomes: &Arc<Outcomes>,
) -> Result<(), SchedulerError> {
    let sink = Arc::new(NoopSink);
    let gate_done = gate.clone();
    let label_done = label.to_owned();
    let outcomes_done = outcomes.clone();
    scheduler.submit_async_with_prefix_hints(
        auth,
        owner,
        model,
        tokens,
        max_tokens,
        SamplingParams::default(),
        false,
        prefix,
        None,
        cancel,
        Vec::new(),
        session,
        None,
        Vec::new(),
        None,
        sink,
        Box::new(move |result| {
            let batch = gate_done
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .batches;
            let (kind, tokens) = classify(result);
            outcomes_done
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(
                    label_done,
                    Outcome {
                        kind,
                        tokens,
                        done_batch: batch,
                        done_at: Instant::now(),
                    },
                );
            outcomes_done.cv.notify_all();
        }),
    )
}

fn count_cancel_seq(cancels: &[CancelRec], seq: u32) -> usize {
    cancels.iter().filter(|c| c.seq == seq).count()
}

fn first_grant(grants: &[GrantRec], seq: u32) -> &GrantRec {
    grants
        .iter()
        .find(|g| g.seq == seq)
        .unwrap_or_else(|| panic!("missing grant for seq {seq}"))
}

fn snapshot(steps: &[StepRec], batch: usize) -> &StepRec {
    steps
        .iter()
        .find(|s| s.batch == batch)
        .unwrap_or_else(|| panic!("missing step snapshot batch {batch}"))
}

struct IdleRun {
    t1: Outcome,
    t1_cancel: Option<CancelRec>,
    t1_elapsed: Duration,
    steps: Vec<StepRec>,
    cancels: Vec<CancelRec>,
    running_after_cancel: u32,
    kv_after_cancel: u64,
    fresh: Outcome,
    fresh_prefill: GrantRec,
    running_after_purge: u32,
    kv_used: u64,
}

fn run_idle_clock(
    label: &str,
    ttl: Duration,
    no_cancel_window: Duration,
    submit_fresh: bool,
) -> IdleRun {
    let dir = temp_dir(label);
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let auth_fresh = auth_for(&keys, 20);
    let gate = Arc::new(Gate::default());
    let backend = build_backend(&gate, ttl, 64);
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget.clone(),
        backend,
        SchedulerConfig {
            max_seqs: 256,
            prefill_chunk_cap: 16,
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    ));
    gate.set_observer(&scheduler, &budget);
    let outcomes = Arc::new(Outcomes::default());
    let model_id = model_scope_id("d322-idle");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xCD; 16]);
    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d322-idle",
        vec![10, 11, 12, 13],
        1,
        None,
        Some(SessionRequest {
            key: session_key,
            park_on_finish: true,
        }),
        Arc::new(AtomicBool::new(false)),
        &gate,
        "T1",
        &outcomes,
    )
    .expect("T1 submit");
    let t1 = outcomes.wait_for("T1", Duration::from_secs(5));
    assert_eq!(t1.kind, "length", "T1 kind");
    assert_eq!(t1.tokens, 1, "T1 tokens");
    assert_eq!(t1.done_batch, 1, "T1 batch");
    assert_eq!(scheduler.running(), 1, "parked lease held");
    assert_eq!(
        budget.lock().unwrap().kv_used(),
        ACTIVE_SEQ_STATE_BYTES,
        "parked KV reservation held"
    );
    if !no_cancel_window.is_zero() {
        std::thread::sleep(no_cancel_window);
        let cancels = gate
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .cancels
            .clone();
        assert!(cancels.is_empty(), "cancel before TTL/window: {cancels:?}");
    }
    let t1_cancel = wait_cancel(&gate, 1, Duration::from_secs(3));
    let t1_elapsed = t1_cancel
        .as_ref()
        .map(|c| c.at.saturating_duration_since(t1.done_at))
        .unwrap_or(Duration::ZERO);
    let running_after_cancel = scheduler.running();
    let kv_after_cancel = budget.lock().unwrap().kv_used();
    let (fresh, fresh_prefill) = if submit_fresh {
        submit_job(
            &scheduler,
            &auth_fresh,
            20,
            "d322-idle",
            vec![21, 22],
            1,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &gate,
            "F2",
            &outcomes,
        )
        .expect("F2 submit");
        let fresh = outcomes.wait_for("F2", Duration::from_secs(5));
        let fresh_grant = {
            let inner = gate
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            inner
                .grants
                .iter()
                .find(|g| g.seq != 1)
                .cloned()
                .expect("fresh prefill grant")
        };
        (fresh, fresh_grant)
    } else {
        (
            Outcome {
                kind: String::new(),
                tokens: 0,
                done_batch: 0,
                done_at: Instant::now(),
            },
            GrantRec {
                batch: 0,
                seq: 0,
                pos: 0,
                count: 0,
                flags: 0,
                n_decode: 0,
            },
        )
    };
    let (steps, cancels) = {
        let inner = gate
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (inner.steps.clone(), inner.cancels.clone())
    };
    let _ = scheduler.purge_user(9);
    let running_after_purge = scheduler.running();
    let kv_used = budget.lock().unwrap().kv_used();
    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);
    IdleRun {
        t1,
        t1_cancel,
        t1_elapsed,
        steps,
        cancels,
        running_after_cancel,
        kv_after_cancel,
        fresh,
        fresh_prefill,
        running_after_purge,
        kv_used,
    }
}

#[test]
fn d322_idle_clock_due_expiry_wakes() {
    let run = run_idle_clock(
        "idle-due",
        Duration::from_millis(250),
        Duration::from_millis(50),
        true,
    );
    let cancel = run.t1_cancel.expect("idle timed wait must expire T1");
    assert_eq!(cancel.seq, 1, "expired parked seq");
    assert_eq!(cancel.pos, 4, "expired parked pos");
    assert!(cancel.ok, "cancel step ok");
    assert!(
        run.t1_elapsed >= Duration::from_millis(200),
        "due wake too early: {:?}",
        run.t1_elapsed
    );
    assert!(
        run.t1_elapsed < Duration::from_secs(2),
        "due wake too late: {:?}",
        run.t1_elapsed
    );
    assert_eq!(run.running_after_cancel, 0, "parked lease released");
    assert_eq!(run.kv_after_cancel, 0, "parked KV released");
    assert_eq!(run.fresh.kind, "length", "fresh job kind");
    assert_eq!(run.fresh.tokens, 1, "fresh job tokens");
    assert_ne!(run.fresh_prefill.seq, 1, "fresh seq after expiry");
    assert_eq!(run.fresh_prefill.pos, 0, "fresh prefill pos");
    assert_eq!(run.fresh_prefill.count, 2, "fresh prefill count");
    assert_ne!(
        run.fresh_prefill.flags & HM_STEP_FLAG_FIRST_PREFILL,
        0,
        "fresh prefill has FIRST_PREFILL"
    );
    assert_eq!(count_cancel_seq(&run.cancels, 1), 1, "one seq1 cancel");
    assert_eq!(count_cancel_seq(&run.cancels, 2), 1, "one seq2 cancel");
    let cancel1 = run.cancels.iter().find(|c| c.seq == 1).unwrap();
    let cancel2 = run.cancels.iter().find(|c| c.seq == 2).unwrap();
    assert!(
        cancel1.batch < run.fresh_prefill.batch && run.fresh_prefill.batch < cancel2.batch,
        "idle cancel precedes restart prefill: {:?} {:?} {:?}",
        cancel1.batch,
        run.fresh_prefill.batch,
        cancel2.batch
    );
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
    assert_eq!(run.t1.done_batch, 1);
    assert!(run.steps.iter().all(|s| s.batch > 0));
}

#[test]
fn d322_idle_clock_poll_misses_due_then_expires_overdue() {
    // TTL 1100 ms > 1 s idle poll cap: poll at 1 s is not due; next poll at
    // 2 s expires overdue. H strands the orphan in wait(None); B21 flushes it.
    let run = run_idle_clock(
        "idle-overdue",
        Duration::from_millis(1100),
        Duration::from_millis(1250),
        false,
    );
    let cancel = run.t1_cancel.expect("overdue timed poll must expire T1");
    assert_eq!(cancel.seq, 1, "overdue seq");
    assert_eq!(cancel.pos, 4, "overdue pos");
    assert!(cancel.ok, "overdue cancel ok");
    assert!(
        run.t1_elapsed >= Duration::from_millis(1800),
        "poll must miss 1.1s due and expire at ~2s: {:?}",
        run.t1_elapsed
    );
    assert!(
        run.t1_elapsed < Duration::from_millis(3500),
        "overdue wake too late: {:?}",
        run.t1_elapsed
    );
    assert_eq!(run.running_after_cancel, 0);
    assert_eq!(run.kv_after_cancel, 0);
    assert_eq!(count_cancel_seq(&run.cancels, 1), 1);
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
}

#[derive(Clone, Copy)]
struct CohortCase {
    fixed_prefix: bool,
    newcomer: bool,
    ttl: Duration,
    sleep803: Duration,
    hold_batch: Option<usize>,
    hold_sleep: Duration,
    cancel_newcomer_at_hold: bool,
    cancel_returning_at_hold: bool,
}

#[derive(Clone)]
struct CohortRun {
    outcomes: HashMap<String, Outcome>,
    steps: Vec<StepRec>,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    batches: usize,
    hold_before: Option<(u32, u64)>,
    hold_after: Option<(u32, u64)>,
    running_after_purge: u32,
    kv_used: u64,
    backend_available: bool,
}

fn run_cohort_case(label: &str, case: CohortCase) -> CohortRun {
    let dir = temp_dir(label);
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let mut cold_auths = Vec::new();
    for user in 20..28u32 {
        cold_auths.push(auth_for(&keys, user));
    }
    let newcomer_auth = auth_for(&keys, 30);
    let gate = Arc::new(Gate::default());
    {
        let mut inner = gate
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.start_block_batch = Some(4);
        inner.now_block_enabled = true;
        inner.hold_batch = case.hold_batch;
    }
    let backend = build_backend(&gate, case.ttl, 64);
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget.clone(),
        backend,
        SchedulerConfig {
            max_seqs: 256,
            prefill_chunk_cap: 16,
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    ));
    gate.set_observer(&scheduler, &budget);
    let outcomes = Arc::new(Outcomes::default());
    let model_id = model_scope_id("d322-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);
    let turn1_base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();
    let checkpoint_tokens: Vec<u32> = (0..768u32).map(|i| 7000 + i).collect();
    let turn2_prompt = if case.fixed_prefix {
        let mut v = turn1_base.clone();
        v.extend([1000u32, 1001, 1002, 1003]);
        v.extend(8000..8000 + 164u32);
        v
    } else {
        let mut v = checkpoint_tokens.clone();
        v.extend(8000..8000 + 164u32);
        v
    };
    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d322-model",
        turn1_base,
        4,
        None,
        Some(SessionRequest {
            key: session_key,
            park_on_finish: true,
        }),
        Arc::new(AtomicBool::new(false)),
        &gate,
        "T1",
        &outcomes,
    )
    .expect("T1 submit");
    wait_flag(&gate.start_blocked, "turn1 final call");
    for (i, auth) in cold_auths.iter().enumerate() {
        let user = 20 + i as u32;
        submit_job(
            &scheduler,
            auth,
            user,
            "d322-model",
            tokens_for(user, 409_600),
            2,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &gate,
            &format!("{}", i + 1),
            &outcomes,
        )
        .expect("cold submit");
    }
    set_flag(&gate.start_release);
    wait_flag(&gate.now_blocked, "cohort call 799");
    std::thread::sleep(case.sleep803);
    let returning_cancel = Arc::new(AtomicBool::new(false));
    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d322-model",
        turn2_prompt,
        2,
        Some(PrefixAttach {
            matched_tokens: 768,
            page_ids: Vec::new(),
        }),
        Some(SessionRequest {
            key: session_key,
            park_on_finish: true,
        }),
        returning_cancel.clone(),
        &gate,
        "R",
        &outcomes,
    )
    .expect("R submit");
    let newcomer_cancel = Arc::new(AtomicBool::new(false));
    if case.newcomer {
        submit_job(
            &scheduler,
            &newcomer_auth,
            30,
            "d322-model",
            tokens_for(30, 1024),
            2,
            None,
            None,
            newcomer_cancel.clone(),
            &gate,
            "N",
            &outcomes,
        )
        .expect("N submit");
    }
    set_flag(&gate.now_release);
    let mut hold_before = None;
    let mut hold_after = None;
    if case.hold_batch.is_some() {
        wait_flag(&gate.hold_blocked, "hold batch");
        let before = (scheduler.running(), budget.lock().unwrap().kv_used());
        if !case.hold_sleep.is_zero() {
            std::thread::sleep(case.hold_sleep);
        }
        let after = (scheduler.running(), budget.lock().unwrap().kv_used());
        hold_before = Some(before);
        hold_after = Some(after);
        if case.cancel_returning_at_hold {
            returning_cancel.store(true, Ordering::Release);
        }
        if case.cancel_newcomer_at_hold {
            newcomer_cancel.store(true, Ordering::Release);
        }
        set_flag(&gate.hold_release);
    }
    let mut outcomes_map = HashMap::new();
    let labels = if case.newcomer {
        vec!["T1", "1", "2", "3", "4", "5", "6", "7", "8", "R", "N"]
    } else {
        vec!["T1", "1", "2", "3", "4", "5", "6", "7", "8", "R"]
    };
    for label in labels {
        let outcome = outcomes.wait_for(label, Duration::from_secs(15));
        outcomes_map.insert(label.to_owned(), outcome);
    }
    let (steps, grants, cancels, batches) = {
        let inner = gate
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (
            inner.steps.clone(),
            inner.grants.clone(),
            inner.cancels.clone(),
            inner.batches,
        )
    };
    let _ = scheduler.purge_user(9);
    let running_after_purge = scheduler.running();
    let kv_used = budget.lock().unwrap().kv_used();
    let backend_available = scheduler.backend_available();
    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);
    CohortRun {
        outcomes: outcomes_map,
        steps,
        grants,
        cancels,
        batches,
        hold_before,
        hold_after,
        running_after_purge,
        kv_used,
        backend_available,
    }
}

fn assert_cold_length(run: &CohortRun, done_batch: usize) {
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("{i}")).expect("cold outcome");
        assert_eq!(o.kind, "length", "cold {i} kind");
        assert_eq!(o.tokens, 2, "cold {i} tokens");
        assert_eq!(o.done_batch, done_batch, "cold {i} done");
    }
}

#[test]
fn d322_held_prefill_reservation_expiry_same_tick_job() {
    let run = run_cohort_case(
        "held-expiry",
        CohortCase {
            fixed_prefix: true,
            newcomer: true,
            ttl: Duration::from_millis(500),
            sleep803: Duration::from_millis(900),
            hold_batch: Some(804),
            hold_sleep: Duration::from_millis(600),
            cancel_newcomer_at_hold: false,
            cancel_returning_at_hold: false,
        },
    );
    let t1 = run.outcomes.get("T1").expect("T1");
    assert_eq!(t1.kind, "length");
    assert_eq!(t1.tokens, 4);
    assert_eq!(t1.done_batch, 4);
    assert_cold_length(&run, 807);
    let r = run.outcomes.get("R").expect("R");
    assert_eq!(r.kind, "length");
    assert_eq!(r.tokens, 2);
    assert_eq!(r.done_batch, 817);
    let n = run.outcomes.get("N").expect("N");
    assert_eq!(n.kind, "length");
    assert_eq!(n.tokens, 2);
    assert_eq!(n.done_batch, 882);
    assert!(
        run.outcomes.values().all(|o| o.kind != "deadline"),
        "held reservation must not deadline"
    );
    let cancel1: Vec<_> = run.cancels.iter().filter(|c| c.seq == 1).collect();
    assert_eq!(cancel1.len(), 1, "one final orphan cancel");
    assert_eq!(cancel1[0].pos, 767, "expired T1 pos");
    assert_eq!(cancel1[0].batch, 805, "orphan flush step");
    let r_first = first_grant(&run.grants, 10);
    assert_eq!(r_first.batch, 806, "R first grant batch");
    assert_eq!(r_first.pos, 768, "R resumed/prefix pos");
    assert_eq!(r_first.count, 16, "R mixed chunk");
    assert_ne!(
        r_first.flags & HM_STEP_FLAG_FIRST_PREFILL,
        0,
        "expired T1 state must not resume"
    );
    assert_eq!(r_first.n_decode, 8, "R mixed with cohort decoders");
    assert!(
        r_first.batch > cancel1[0].batch,
        "orphan precedes R prefill"
    );
    let n_first = first_grant(&run.grants, 11);
    assert_eq!(n_first.batch, 817, "N first grant batch");
    assert_eq!(n_first.pos, 0, "N first pos");
    assert_eq!(n_first.count, 16, "N mixed chunk");
    assert_eq!(n_first.n_decode, 1, "N mixed with R decoder");
    assert_eq!(run.batches, 882, "total batches");
    assert_eq!(
        run.hold_before,
        Some((10, 10 * ACTIVE_SEQ_STATE_BYTES)),
        "T1 lease released; 8 cold + R + N held"
    );
    assert_eq!(
        run.hold_after, run.hold_before,
        "stale active short reservations must not expire during hold"
    );
    let s805 = snapshot(&run.steps, 805);
    assert_eq!(s805.running, 10, "orphan step keeps 8 cold + R + N leases");
    assert_eq!(s805.kv_used, 10 * ACTIVE_SEQ_STATE_BYTES);
    let s806 = snapshot(&run.steps, 806);
    assert_eq!(s806.running, 10, "R prefill keeps all active leases");
    let s808 = snapshot(&run.steps, 808);
    assert_eq!(s808.running, 2, "cold release leaves R + N leases");
    assert_eq!(s808.kv_used, 2 * ACTIVE_SEQ_STATE_BYTES);
    assert_eq!(count_cancel_seq(&run.cancels, 1), 1);
    assert_eq!(count_cancel_seq(&run.cancels, 10), 0);
    for seq in 2..=9u32 {
        assert_eq!(count_cancel_seq(&run.cancels, seq), 1, "cold cancel {seq}");
    }
    assert_eq!(count_cancel_seq(&run.cancels, 11), 1);
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
    assert!(run.backend_available);
}

#[test]
fn d322_cancel_deferred_short_reservation_partially() {
    let run = run_cohort_case(
        "cancel-deferred",
        CohortCase {
            fixed_prefix: true,
            newcomer: true,
            ttl: Duration::from_millis(500),
            sleep803: Duration::from_millis(900),
            hold_batch: Some(804),
            hold_sleep: Duration::from_millis(600),
            cancel_newcomer_at_hold: true,
            cancel_returning_at_hold: false,
        },
    );
    let t1 = run.outcomes.get("T1").expect("T1");
    assert_eq!(t1.kind, "length");
    assert_eq!(t1.tokens, 4);
    let n = run.outcomes.get("N").expect("N");
    assert_eq!(n.kind, "cancel");
    assert_eq!(n.tokens, 0);
    assert_eq!(n.done_batch, 805);
    assert_cold_length(&run, 807);
    let r = run.outcomes.get("R").expect("R");
    assert_eq!(r.kind, "length");
    assert_eq!(r.tokens, 2);
    assert_eq!(r.done_batch, 817);
    assert!(
        run.outcomes.values().all(|o| o.kind != "deadline"),
        "partial cancel must not deadline cohort/R"
    );
    let cancel1: Vec<_> = run.cancels.iter().filter(|c| c.seq == 1).collect();
    assert_eq!(cancel1.len(), 1);
    assert_eq!(cancel1[0].pos, 767);
    assert_eq!(cancel1[0].batch, 805);
    assert!(
        run.grants.iter().all(|g| g.seq != 11),
        "cancelled deferred N never prefills"
    );
    assert_eq!(
        count_cancel_seq(&run.cancels, 11),
        0,
        "untouched deferred cancel emits no engine cancel"
    );
    let r_first = first_grant(&run.grants, 10);
    assert_eq!(r_first.batch, 806);
    assert_eq!(r_first.pos, 768);
    assert_eq!(r_first.count, 16);
    assert_eq!(r_first.n_decode, 8);
    assert_eq!(
        run.hold_before,
        Some((10, 10 * ACTIVE_SEQ_STATE_BYTES)),
        "N held before cancel"
    );
    assert_eq!(
        run.hold_after, run.hold_before,
        "stale active N/R leases remain held during hold"
    );
    let s805 = snapshot(&run.steps, 805);
    assert_eq!(s805.running, 10, "orphan flush runs before cancel drain");
    let s806 = snapshot(&run.steps, 806);
    assert_eq!(s806.running, 9, "only N lease released");
    assert_eq!(s806.kv_used, 9 * ACTIVE_SEQ_STATE_BYTES);
    let s808 = snapshot(&run.steps, 808);
    assert_eq!(s808.running, 1, "cold release leaves only R lease");
    assert_eq!(s808.kv_used, ACTIVE_SEQ_STATE_BYTES);
    assert_eq!(run.batches, 817);
    assert_eq!(count_cancel_seq(&run.cancels, 1), 1);
    assert_eq!(count_cancel_seq(&run.cancels, 10), 0);
    for seq in 2..=9u32 {
        assert_eq!(count_cancel_seq(&run.cancels, seq), 1, "cold cancel {seq}");
    }
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
    assert!(run.backend_available);
}

#[test]
fn d322_not_due_same_tick_job_resumes_parked_state() {
    let run = run_cohort_case(
        "not-due-resume",
        CohortCase {
            fixed_prefix: true,
            newcomer: false,
            ttl: Duration::from_millis(500),
            sleep803: Duration::from_millis(100),
            hold_batch: None,
            hold_sleep: Duration::ZERO,
            cancel_newcomer_at_hold: false,
            cancel_returning_at_hold: false,
        },
    );
    let t1 = run.outcomes.get("T1").expect("T1");
    assert_eq!(t1.kind, "length");
    assert_eq!(t1.tokens, 4);
    assert_eq!(t1.done_batch, 4);
    assert_cold_length(&run, 806);
    let r = run.outcomes.get("R").expect("R");
    assert_eq!(r.kind, "length");
    assert_eq!(r.tokens, 2);
    assert_eq!(r.done_batch, 816);
    assert!(
        run.outcomes.values().all(|o| o.kind != "deadline"),
        "not-due resume must not deadline"
    );
    assert_eq!(
        count_cancel_seq(&run.cancels, 1),
        0,
        "not-due T1 must not orphan-cancel"
    );
    let r_first = first_grant(&run.grants, 1);
    assert_eq!(r_first.batch, 805);
    assert_eq!(r_first.pos, 768);
    assert_eq!(r_first.count, 16);
    assert_eq!(
        r_first.flags & HM_STEP_FLAG_FIRST_PREFILL,
        0,
        "resumed seq1 has no FIRST_PREFILL"
    );
    assert_eq!(r_first.n_decode, 8);
    let s805 = snapshot(&run.steps, 805);
    assert_eq!(s805.running, 9, "adopted T1 lease plus 8 cold leases");
    assert_eq!(s805.kv_used, 9 * ACTIVE_SEQ_STATE_BYTES);
    assert_eq!(run.batches, 816);
    for seq in 2..=9u32 {
        assert_eq!(count_cancel_seq(&run.cancels, seq), 1, "cold cancel {seq}");
    }
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
    assert!(run.backend_available);
}
