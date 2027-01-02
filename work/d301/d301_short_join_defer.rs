// D301 additive integration test for coordinator B compilation against H+MB8+D301.
// Real Scheduler + FfiBackend + EngineWorker with a synchronous mock engine.
// No production edit, no model/network/GPU. Covers mismatched history (D288
// control), valid resume, newcomer, 8192 tokens, TTL during wait, one fatal
// failure, and both cancellation orders while the newcomer is reserved.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use halomesh_control_plane::ffi::{
    BackendError, BatchResult, FfiBackend, FfiExtensions, FinishReason, HM_STEP_FLAG_EMIT,
    HM_STEP_FLAG_FIRST_PREFILL, HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE, HM_STEP_KIND_PREFILL,
    HmStepBatch, HmTokenCb, HmTokenEvent, PrefixAttach, SamplingParams, TokenSink, model_scope_id,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::MemoryBudget;
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig, SchedulerError};
use halomesh_control_plane::session::{SessionKey, SessionRequest};

#[derive(Clone, Debug, PartialEq, Eq)]
struct Outcome {
    kind: String,
    tokens: u64,
    done_batch: usize,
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
}

#[derive(Clone, Debug)]
struct EmitRec {
    batch: usize,
    seq: u32,
}

struct NoopSink;

impl TokenSink for NoopSink {
    fn emit(&self, _seq_id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
        true
    }
}

struct Inner {
    batches: usize,
    staged: usize,
    cold_final_grants: usize,
    emitted: HashMap<u32, u32>,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    emits: Vec<EmitRec>,
    hold_batch: Option<usize>,
    fail_batch: Option<usize>,
    fail_status: i32,
    failed_steps: usize,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            batches: 0,
            staged: 0,
            cold_final_grants: 0,
            emitted: HashMap::new(),
            grants: Vec::new(),
            cancels: Vec::new(),
            emits: Vec::new(),
            hold_batch: None,
            fail_batch: None,
            fail_status: 0,
            failed_steps: 0,
        }
    }
}

struct Gate {
    inner: Mutex<Inner>,
    start_blocked: (Mutex<bool>, Condvar),
    start_release: (Mutex<bool>, Condvar),
    now_blocked: (Mutex<bool>, Condvar),
    now_release: (Mutex<bool>, Condvar),
    hold_blocked: (Mutex<bool>, Condvar),
    hold_release: (Mutex<bool>, Condvar),
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            start_blocked: (Mutex::new(false), Condvar::new()),
            start_release: (Mutex::new(false), Condvar::new()),
            now_blocked: (Mutex::new(false), Condvar::new()),
            now_release: (Mutex::new(false), Condvar::new()),
            hold_blocked: (Mutex::new(false), Condvar::new()),
            hold_release: (Mutex::new(false), Condvar::new()),
        }
    }
}

fn wait_flag(pair: &(Mutex<bool>, Condvar), what: &str) {
    let deadline = Instant::now() + Duration::from_secs(90);
    let mut flag = pair.0.lock().expect("flag lock");
    while !*flag {
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(!left.is_zero(), "{what} timeout");
        let (next, _) = pair.1.wait_timeout(flag, left).expect("flag wait");
        flag = next;
    }
}

fn set_flag(pair: &(Mutex<bool>, Condvar)) {
    let mut flag = pair.0.lock().expect("flag lock");
    *flag = true;
    pair.1.notify_all();
}

unsafe extern "C" fn d301_stage(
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

unsafe extern "C" fn d301_step(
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
        if inner.fail_batch == Some(batch_no) {
            inner.fail_batch = None;
            inner.failed_steps += 1;
            return inner.fail_status;
        }
        if batch_no == 4 {
            block_start = true;
        }
        for (i, s) in slots.iter().enumerate() {
            match s.kind {
                HM_STEP_KIND_CANCEL => {
                    inner.cancels.push(CancelRec {
                        batch: batch_no,
                        seq: s.seq_id,
                        pos: s.pos,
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
                inner.emits.push(EmitRec {
                    batch: batch_no,
                    seq: s.seq_id,
                });
                inner.emitted.insert(s.seq_id, idx + 1);
            }
        }
        if batch_no == 803 && inner.cold_final_grants == 7 {
            block_now = true;
        }
        if inner.hold_batch == Some(batch_no) {
            inner.hold_batch = None;
            block_hold = true;
        }
    }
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

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-d301-{label}-{}-{}",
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

#[derive(Clone, Copy)]
struct Case {
    max_batch_seqs: usize,
    cold_max_tokens: u32,
    newcomer: bool,
    fixed_prefix: bool,
    cancel_returning_at: Option<usize>,
    cancel_cohort_at: Option<usize>,
    fail_batch: Option<usize>,
    fail_status: i32,
    hold_batch: Option<usize>,
    ttl: Duration,
    arrival_sleep: Duration,
    hold_sleep: Duration,
}

impl Default for Case {
    fn default() -> Self {
        Self {
            max_batch_seqs: 64,
            cold_max_tokens: 2,
            newcomer: false,
            fixed_prefix: false,
            cancel_returning_at: None,
            cancel_cohort_at: None,
            fail_batch: None,
            fail_status: 0,
            hold_batch: None,
            ttl: Duration::from_secs(60),
            arrival_sleep: Duration::from_millis(0),
            hold_sleep: Duration::from_millis(0),
        }
    }
}

#[derive(Clone)]
struct RunResult {
    outcomes: HashMap<String, Outcome>,
    client_refusals: Vec<(String, String, usize)>,
    batches: usize,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    emits: Vec<EmitRec>,
    submit_batch: usize,
    running_after_purge: u32,
    kv_used: u64,
    backend_available: bool,
    failed_steps: usize,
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
    outcomes: &Arc<Mutex<HashMap<String, Outcome>>>,
    signals: &mut Vec<std::sync::mpsc::Receiver<()>>,
) -> Result<(), SchedulerError> {
    let sink = Arc::new(NoopSink);
    let (tx, rx) = std::sync::mpsc::channel();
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
            let batch = gate_done.inner.lock().map(|g| g.batches).unwrap_or(0);
            let (kind, tokens) = classify(result);
            outcomes_done.lock().unwrap().insert(
                label_done.clone(),
                Outcome {
                    kind,
                    tokens,
                    done_batch: batch,
                },
            );
            let _ = tx.send(());
        }),
    )?;
    signals.push(rx);
    Ok(())
}

fn run_case(label: &str, case: Case) -> RunResult {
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
        let mut inner = gate.inner.lock().expect("gate lock");
        inner.hold_batch = case.hold_batch;
        inner.fail_batch = case.fail_batch;
        inner.fail_status = case.fail_status;
    }
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d301_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d301_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(case.max_batch_seqs)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, case.ttl)
    });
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

    let model_id = model_scope_id("d301-model");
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

    let outcomes = Arc::new(Mutex::new(HashMap::<String, Outcome>::new()));
    let mut signals: Vec<std::sync::mpsc::Receiver<()>> = Vec::new();

    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d301-model",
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
        &mut signals,
    )
    .expect("turn1 submit");

    wait_flag(&gate.start_blocked, "turn1 final call");

    let mut cold_cancels = Vec::new();
    for (i, auth) in cold_auths.iter().enumerate() {
        let user = 20 + i as u32;
        let cancel = Arc::new(AtomicBool::new(false));
        cold_cancels.push(cancel.clone());
        submit_job(
            &scheduler,
            auth,
            user,
            "d301-model",
            tokens_for(user, 409_600),
            case.cold_max_tokens,
            None,
            None,
            cancel,
            &gate,
            &format!("{}", i + 1),
            &outcomes,
            &mut signals,
        )
        .expect("cold submit");
    }
    set_flag(&gate.start_release);
    wait_flag(&gate.now_blocked, "cohort call 799");

    let submit_batch = gate.inner.lock().unwrap().batches;
    let mut client_refusals = Vec::new();
    let mut returning_cancel: Option<Arc<AtomicBool>> = None;
    {
        let cancel = Arc::new(AtomicBool::new(false));
        returning_cancel = Some(cancel.clone());
        let submitted = submit_job(
            &scheduler,
            &auth_return,
            9,
            "d301-model",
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
            cancel,
            &gate,
            "R",
            &outcomes,
            &mut signals,
        );
        match submitted {
            Ok(()) => {}
            Err(SchedulerError::Capacity) => {
                client_refusals.push(("R".to_owned(), "Capacity".to_owned(), submit_batch));
            }
            Err(other) => panic!("unexpected returning submit error {other:?}"),
        }
    }
    if case.newcomer {
        submit_job(
            &scheduler,
            &newcomer_auth,
            30,
            "d301-model",
            tokens_for(30, 1024),
            2,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &gate,
            "N",
            &outcomes,
            &mut signals,
        )
        .expect("newcomer submit");
    }
    if !case.arrival_sleep.is_zero() {
        std::thread::sleep(case.arrival_sleep);
    }
    set_flag(&gate.now_release);

    if let Some(hold_batch) = case.hold_batch {
        wait_flag(&gate.hold_blocked, "hold batch");
        if case.cancel_returning_at == Some(hold_batch)
            && let Some(cancel) = &returning_cancel
        {
            cancel.store(true, Ordering::Release);
        }
        if case.cancel_cohort_at == Some(hold_batch) {
            for cancel in &cold_cancels {
                cancel.store(true, Ordering::Release);
            }
        }
        if !case.hold_sleep.is_zero() {
            std::thread::sleep(case.hold_sleep);
        }
        set_flag(&gate.hold_release);
    }

    for rx in &signals {
        rx.recv_timeout(Duration::from_secs(90))
            .expect("completion signal");
    }

    let (batches, grants, cancels, emits, failed_steps) = {
        let inner = gate.inner.lock().unwrap();
        (
            inner.batches,
            inner.grants.clone(),
            inner.cancels.clone(),
            inner.emits.clone(),
            inner.failed_steps,
        )
    };

    let _ = scheduler.purge_user(9);
    let running_after_purge = scheduler.running();
    let kv_used = budget.lock().unwrap().kv_used();
    let backend_available = scheduler.backend_available();

    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);

    RunResult {
        outcomes: outcomes.lock().unwrap().clone(),
        client_refusals,
        batches,
        grants,
        cancels,
        emits,
        submit_batch,
        running_after_purge,
        kv_used,
        backend_available,
        failed_steps,
    }
}

fn first_visible_batch(run: &RunResult, seq: u32, after_batch: usize) -> Option<usize> {
    run.emits
        .iter()
        .filter(|e| e.seq == seq && e.batch >= after_batch)
        .map(|e| e.batch)
        .min()
}

fn cold_seq(logical: usize) -> u32 {
    (logical as u32) + 1
}

fn assert_cold_length(run: &RunResult, tokens: u64, done_batch: usize) {
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("{i}")).expect("cold outcome");
        assert_eq!(o.kind, "length", "cold {i}");
        assert_eq!(o.tokens, tokens, "cold {i} tokens");
        assert_eq!(o.done_batch, done_batch, "cold {i} done");
    }
    assert!(!run.outcomes.values().any(|o| o.kind == "deadline"));
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
}

fn count_cancel_seq(run: &RunResult, seq: u32) -> usize {
    run.cancels.iter().filter(|c| c.seq == seq).count()
}

#[test]
fn d301_default64_mismatched_history_preserves_cohort() {
    let run = run_case("default64-mismatch", Case::default());
    assert_eq!(run.submit_batch, 803);
    assert!(run.client_refusals.is_empty());
    assert_cold_length(&run, 2, 807);
    for i in 1..=8usize {
        assert_eq!(
            first_visible_batch(&run, cold_seq(i), 5),
            Some(796 + i),
            "cold {i} first visible"
        );
    }
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.tokens, 2);
    assert_eq!(ret.done_batch, 817);
    assert_eq!(first_visible_batch(&run, 10, 804), Some(816));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 10 && g.batch > 803)
        .expect("returning first grant");
    assert_eq!(r_first.batch, 806);
    assert_eq!(r_first.pos, 768);
    assert_eq!(r_first.count, 16);
    assert_ne!(r_first.flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(count_cancel_seq(&run, 1), 1, "orphan cancel for seq 1");
    assert_eq!(run.batches, 817);
}

#[test]
fn d301_valid_resume_fixed_prefix_keeps_seq1() {
    let run = run_case(
        "default64-fixed",
        Case {
            fixed_prefix: true,
            ..Default::default()
        },
    );
    assert_cold_length(&run, 2, 806);
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.tokens, 2);
    assert_eq!(ret.done_batch, 816);
    assert_eq!(first_visible_batch(&run, 1, 804), Some(815));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 1 && g.batch > 803)
        .expect("returning first grant");
    assert_eq!(r_first.batch, 805);
    assert_eq!(r_first.pos, 768);
    assert_eq!(r_first.count, 16);
    assert_eq!(r_first.flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(count_cancel_seq(&run, 1), 0);
    assert_eq!(run.batches, 816);
}

#[test]
fn d301_nonprefix_newcomer_is_deferred_with_returning() {
    let run = run_case(
        "default64-newcomer",
        Case {
            newcomer: true,
            ..Default::default()
        },
    );
    assert_cold_length(&run, 2, 807);
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.done_batch, 817);
    assert_eq!(first_visible_batch(&run, 10, 804), Some(816));
    let newcomer = run.outcomes.get("N").expect("newcomer");
    assert_eq!(newcomer.kind, "length");
    assert_eq!(newcomer.tokens, 2);
    assert_eq!(newcomer.done_batch, 882);
    assert_eq!(first_visible_batch(&run, 11, 804), Some(880));
    let n_first = run
        .grants
        .iter()
        .find(|g| g.seq == 11)
        .expect("newcomer first grant");
    assert_eq!(n_first.batch, 817);
    assert_eq!(n_first.pos, 0);
    assert_eq!(n_first.count, 16);
    assert_eq!(n_first.n_decode, 1);
    assert_eq!(run.batches, 882);
}

#[test]
fn d301_8192_tokens_default64_preserves_cohort() {
    let run = run_case(
        "default64-8192",
        Case {
            cold_max_tokens: 8192,
            ..Default::default()
        },
    );
    assert_cold_length(&run, 8192, 8997);
    for i in 1..=8usize {
        assert_eq!(
            first_visible_batch(&run, cold_seq(i), 5),
            Some(796 + i),
            "cold {i} first visible"
        );
    }
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.done_batch, 817);
    assert_eq!(first_visible_batch(&run, 10, 804), Some(816));
    assert_eq!(run.batches, 8997);
}

#[test]
fn d301_cancel_returning_mismatched_while_deferred() {
    let run = run_case(
        "cancel-returning-mismatch",
        Case {
            hold_batch: Some(804),
            cancel_returning_at: Some(804),
            ..Default::default()
        },
    );
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "cancel");
    assert_eq!(ret.tokens, 0);
    assert_eq!(ret.done_batch, 805);
    assert_eq!(first_visible_batch(&run, 10, 804), None);
    assert_cold_length(&run, 2, 807);
    assert_eq!(count_cancel_seq(&run, 1), 1);
    assert_eq!(run.batches, 807);
}

#[test]
fn d301_cancel_returning_valid_resume_while_deferred() {
    let run = run_case(
        "cancel-returning-fixed",
        Case {
            fixed_prefix: true,
            hold_batch: Some(804),
            cancel_returning_at: Some(804),
            ..Default::default()
        },
    );
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "cancel");
    assert_eq!(ret.done_batch, 805);
    assert_eq!(first_visible_batch(&run, 1, 804), None);
    assert_cold_length(&run, 2, 806);
    assert_eq!(count_cancel_seq(&run, 1), 1);
    assert_eq!(run.batches, 806);
}

#[test]
fn d301_cancel_cohort_while_returning_deferred() {
    let run = run_case(
        "cancel-cohort",
        Case {
            hold_batch: Some(804),
            cancel_cohort_at: Some(804),
            ..Default::default()
        },
    );
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("{i}")).expect("cold");
        assert_eq!(o.kind, "cancel", "cold {i}");
        assert_eq!(o.tokens, 0);
        assert_eq!(o.done_batch, 806);
    }
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.tokens, 2);
    assert_eq!(ret.done_batch, 807);
    assert_eq!(first_visible_batch(&run, 10, 804), Some(806));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 10 && g.batch > 803)
        .expect("returning first grant");
    assert_eq!(r_first.batch, 806);
    assert_eq!(r_first.count, 164);
    assert_eq!(r_first.flags, 7);
    assert_eq!(count_cancel_seq(&run, 1), 1);
    assert_eq!(run.batches, 807);
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
}

#[test]
fn d301_fatal_failure_after_deferral_fails_closed() {
    let run = run_case(
        "fatal-failure",
        Case {
            fail_batch: Some(804),
            fail_status: -4,
            ..Default::default()
        },
    );
    assert_eq!(run.failed_steps, 1);
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("{i}")).expect("cold");
        assert_eq!(o.kind, "rejected", "cold {i}");
        assert_eq!(o.tokens, 0);
        assert_eq!(o.done_batch, 804);
    }
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "rejected");
    assert_eq!(ret.done_batch, 804);
    assert_eq!(first_visible_batch(&run, 10, 804), None);
    assert_eq!(run.outcomes.get("T1").expect("T1").kind, "length");
    assert_eq!(run.batches, 804);
    assert!(!run.backend_available);
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
}

#[test]
fn d301_ttl_expires_before_admission_fixed_prefix() {
    let run = run_case(
        "ttl-pre-admit",
        Case {
            fixed_prefix: true,
            ttl: Duration::from_millis(500),
            arrival_sleep: Duration::from_millis(900),
            ..Default::default()
        },
    );
    assert_cold_length(&run, 2, 807);
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.done_batch, 817);
    assert_eq!(first_visible_batch(&run, 10, 804), Some(816));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 10 && g.batch > 803)
        .expect("fresh returning first grant");
    assert_eq!(r_first.batch, 806);
    assert_eq!(count_cancel_seq(&run, 1), 1);
    assert_eq!(run.batches, 817);
}

#[test]
fn d301_ttl_after_admission_keeps_reservation() {
    let run = run_case(
        "ttl-post-admit",
        Case {
            fixed_prefix: true,
            ttl: Duration::from_millis(500),
            hold_batch: Some(804),
            hold_sleep: Duration::from_millis(900),
            ..Default::default()
        },
    );
    assert_cold_length(&run, 2, 806);
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.done_batch, 816);
    assert_eq!(first_visible_batch(&run, 1, 804), Some(815));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 1 && g.batch > 803)
        .expect("reserved returning first grant");
    assert_eq!(r_first.batch, 805);
    assert_eq!(count_cancel_seq(&run, 1), 0);
    assert_eq!(run.batches, 816);
}

#[test]
fn d301_capacity8_8192_ttl_wait_preserves_cohort() {
    let run = run_case(
        "capacity8-ttl-wait",
        Case {
            max_batch_seqs: 8,
            cold_max_tokens: 8192,
            fixed_prefix: true,
            ttl: Duration::from_millis(500),
            hold_batch: Some(900),
            hold_sleep: Duration::from_millis(900),
            ..Default::default()
        },
    );
    assert_cold_length(&run, 8192, 8997);
    for i in 1..=8usize {
        assert_eq!(
            first_visible_batch(&run, cold_seq(i), 5),
            Some(796 + i),
            "cold {i} first visible"
        );
    }
    let ret = run.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.tokens, 2);
    assert_eq!(ret.done_batch, 8999);
    assert_eq!(first_visible_batch(&run, 10, 804), Some(8998));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 10 && g.batch > 803)
        .expect("expired returning first grant");
    assert_eq!(r_first.batch, 8998);
    let seq1_cancel = run
        .cancels
        .iter()
        .find(|c| c.seq == 1)
        .expect("expired parked seq1 cancel");
    assert_eq!(seq1_cancel.batch, 902);
    assert_eq!(seq1_cancel.pos, 767);
    assert_eq!(run.batches, 8999);
}
