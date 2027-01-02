// D329 additive integration tests for coordinator B: H+MB8+D301+D329.
// Real Scheduler + FfiBackend + EngineWorker with synchronous mock engine.
// One 900ms hold at a chosen step forces the 500ms wall lease to expire:
//   - pure cohort regime -> escaped solo pure prefill (164/1024 rows) + decode
//   - YOCO exclusive -> explicit Rejected("deferred short request lease expired ...")
// Exact batches/outcomes match work/d329/d329_model.py.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use halomesh_control_plane::ffi::{
    BackendError, BatchResult, FfiBackend, FfiExtensions, FinishReason, HM_STEP_FLAG_EMIT,
    HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE, HM_STEP_KIND_PREFILL, HmStepBatch, HmTokenCb,
    HmTokenEvent, PrefixAttach, SamplingParams, TokenSink, model_scope_id,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::MemoryBudget;
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig, SchedulerError};
use halomesh_control_plane::session::{SessionKey, SessionRequest};

const LEASE_MS: u64 = 500;
const HOLD_MS: u64 = 900;
const LEASE_REFUSED: &str = "deferred short request lease expired behind active exclusive work";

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
    emitted: HashMap<u32, u32>,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    emits: Vec<EmitRec>,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            batches: 0,
            staged: 0,
            emitted: HashMap::new(),
            grants: Vec::new(),
            cancels: Vec::new(),
            emits: Vec::new(),
        }
    }
}

#[derive(Default)]
struct HoldState {
    target: Option<(usize, u64)>,
    next_token: u64,
    blocked: Option<u64>,
    released: u64,
}

struct Gate {
    inner: Mutex<Inner>,
    hold: Mutex<HoldState>,
    hold_cv: Condvar,
    sleep_at: Mutex<Option<(usize, u64)>>,
    cancel_at: Mutex<Option<(usize, Arc<AtomicBool>)>>,
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            hold: Mutex::new(HoldState::default()),
            hold_cv: Condvar::new(),
            sleep_at: Mutex::new(None),
            cancel_at: Mutex::new(None),
        }
    }
}

impl Gate {
    fn arm_hold(&self, batch: usize) -> u64 {
        let mut h = self.hold.lock().expect("hold lock");
        h.next_token += 1;
        let token = h.next_token;
        h.target = Some((batch, token));
        h.blocked = None;
        token
    }

    fn wait_hold(&self, token: u64) {
        let deadline = Instant::now() + Duration::from_secs(90);
        let mut h = self.hold.lock().expect("hold lock");
        while h.blocked != Some(token) {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "hold {token} timeout");
            let (next, _) = self.hold_cv.wait_timeout(h, left).expect("hold wait");
            h = next;
        }
    }

    fn release_hold(&self, token: u64) {
        let mut h = self.hold.lock().expect("hold lock");
        h.released = token;
        self.hold_cv.notify_all();
    }

    fn set_sleep(&self, batch: usize, ms: u64) {
        *self.sleep_at.lock().expect("sleep lock") = Some((batch, ms));
    }

    fn set_cancel(&self, batch: usize, flag: Arc<AtomicBool>) {
        *self.cancel_at.lock().expect("cancel lock") = Some((batch, flag));
    }
}

unsafe extern "C" fn d329_stage(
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

unsafe extern "C" fn d329_step(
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
    let batch_no;
    {
        let Ok(mut inner) = gate.inner.lock() else {
            return -1;
        };
        inner.batches += 1;
        batch_no = inner.batches;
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
    }
    for ev in events {
        // SAFETY: the event is live for the synchronous callback.
        if unsafe { cb(cb_ctx, &ev) } != 0 {
            return -1;
        }
    }
    {
        let cancel = gate.cancel_at.lock().ok().and_then(|g| match g.as_ref() {
            Some((at, flag)) if *at == batch_no => Some(flag.clone()),
            _ => None,
        });
        if let Some(flag) = cancel {
            flag.store(true, Ordering::SeqCst);
        }
    }
    let hold_token = {
        let h = gate.hold.lock().expect("hold lock");
        match h.target {
            Some((at, token)) if at == batch_no => Some(token),
            _ => None,
        }
    };
    if let Some(token) = hold_token {
        let mut h = gate.hold.lock().expect("hold lock");
        h.blocked = Some(token);
        gate.hold_cv.notify_all();
        while h.released < token {
            h = gate.hold_cv.wait(h).expect("hold wait");
        }
    }
    let sleep = *gate.sleep_at.lock().expect("sleep lock");
    if let Some((at, ms)) = sleep
        && at == batch_no
    {
        std::thread::sleep(Duration::from_millis(ms));
    }
    0
}

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-d329-{label}-{}-{}",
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
    match &result {
        Ok(v) if v.finish_reason == FinishReason::Length => ("length".to_owned(), v.output_tokens),
        Ok(v) if v.finish_reason == FinishReason::Stop => ("stop".to_owned(), v.output_tokens),
        Err(SchedulerError::Backend(BackendError::Cancelled)) => ("cancel".to_owned(), 0),
        Err(SchedulerError::Backend(BackendError::Rejected(why)))
            if why == "mixed prefill cannot meet decode or progress deadline" =>
        {
            ("deadline".to_owned(), 0)
        }
        Err(SchedulerError::Backend(BackendError::Rejected(why))) if why == LEASE_REFUSED => {
            ("lease_refused".to_owned(), 0)
        }
        Err(SchedulerError::Backend(BackendError::Rejected(_))) => ("rejected".to_owned(), 0),
        Err(SchedulerError::Backend(BackendError::Unavailable)) => ("unavailable".to_owned(), 0),
        other => panic!("unexpected completion {other:?}"),
    }
}

#[derive(Clone)]
struct RunResult {
    outcomes: HashMap<String, Outcome>,
    batches: usize,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    emits: Vec<EmitRec>,
    submit_batch: usize,
    running_after_purge: u32,
    kv_used: u64,
}

#[derive(Clone, Copy)]
enum Arrival {
    None,
    RAt900,
    RAt901,
}

struct CaseSpec {
    label: &'static str,
    max_batch: usize,
    returning_valid: bool,
    newcomer: bool,
    replacements: usize,
    replacements_lead: bool,
    yoco: bool,
    sleep: Option<(usize, u64)>,
    cancel: Arrival,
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
    signals: &mut Vec<Receiver<()>>,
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

fn run_case(spec: CaseSpec) -> RunResult {
    let dir = temp_dir(spec.label);
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let auth_new = auth_for(&keys, 30);
    let mut cold_auths = Vec::new();
    for user in 20..28u32 {
        cold_auths.push(auth_for(&keys, user));
    }
    let mut repl_auths = Vec::new();
    for k in 0..spec.replacements {
        repl_auths.push(auth_for(&keys, 40 + k as u32));
    }

    let gate = Arc::new(Gate::default());
    if let Some((batch, ms)) = spec.sleep {
        gate.set_sleep(batch, ms);
    }
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d329_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d329_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(spec.max_batch)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, Duration::from_secs(60))
            .with_defer_lease(Duration::from_millis(LEASE_MS))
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

    let model_id = model_scope_id("d329-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);
    let turn1_base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();
    let mut turn2_prompt: Vec<u32> = (0..768u32).map(|i| 7000 + i).collect();
    if spec.returning_valid {
        turn2_prompt.truncate(764);
        turn2_prompt.extend([1000, 1001, 1002, 1003]);
    }
    turn2_prompt.extend(8000..8000 + 164u32);

    let outcomes = Arc::new(Mutex::new(HashMap::<String, Outcome>::new()));
    let mut signals: Vec<Receiver<()>> = Vec::new();
    let no_cancel = || Arc::new(AtomicBool::new(false));

    let hold4 = gate.arm_hold(4);
    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d329-model",
        turn1_base,
        4,
        None,
        Some(SessionRequest {
            key: session_key,
            park_on_finish: true,
        }),
        no_cancel(),
        &gate,
        "T1",
        &outcomes,
        &mut signals,
    )
    .expect("turn1 submit");
    gate.wait_hold(hold4);

    let mut cold_cancels = Vec::new();
    for (i, auth) in cold_auths.iter().enumerate() {
        let user = 20 + i as u32;
        let cancel = no_cancel();
        cold_cancels.push(cancel.clone());
        submit_job(
            &scheduler,
            auth,
            user,
            "d329-model",
            tokens_for(user, 409_600),
            2,
            None,
            None,
            cancel,
            &gate,
            &format!("C{}", i + 1),
            &outcomes,
            &mut signals,
        )
        .expect("cold submit");
    }

    let ret_cancel = Arc::new(AtomicBool::new(false));
    let submit_ret = |scheduler: &Arc<Scheduler>, signals: &mut Vec<Receiver<()>>| {
        let prefix = PrefixAttach {
            matched_tokens: 768,
            page_ids: Vec::new(),
        };
        let session = SessionRequest {
            key: session_key,
            park_on_finish: true,
        };
        let prompt = if spec.returning_valid {
            turn2_prompt.clone()
        } else {
            let mut p: Vec<u32> = (0..768u32).map(|i| 7000 + i).collect();
            p.extend(8000..8000 + 164u32);
            p
        };
        submit_job(
            scheduler,
            &auth_return,
            9,
            "d329-model",
            prompt,
            2,
            Some(prefix),
            Some(session),
            ret_cancel.clone(),
            &gate,
            "R",
            &outcomes,
            signals,
        )
    };
    let submit_new = |scheduler: &Arc<Scheduler>, signals: &mut Vec<Receiver<()>>| {
        submit_job(
            scheduler,
            &auth_new,
            30,
            "d329-model",
            tokens_for(30, 1024),
            2,
            None,
            None,
            no_cancel(),
            &gate,
            "N",
            &outcomes,
            signals,
        )
    };
    let submit_repl = |scheduler: &Arc<Scheduler>, signals: &mut Vec<Receiver<()>>, k: usize| {
        let user = 40 + (k - 1) as u32;
        submit_job(
            scheduler,
            &repl_auths[k - 1],
            user,
            "d329-model",
            tokens_for(user, 409_600),
            2,
            None,
            None,
            no_cancel(),
            &gate,
            &format!("D{k}"),
            &outcomes,
            signals,
        )
    };

    if spec.yoco {
        let hold750 = gate.arm_hold(750);
        gate.release_hold(hold4);
        gate.wait_hold(hold750);
        submit_ret(&scheduler, &mut signals).expect("R yoco submit");
        let hold752 = gate.arm_hold(752);
        gate.release_hold(hold750);
        gate.wait_hold(hold752);
        for cancel in cold_cancels.iter().take(7) {
            cancel.store(true, Ordering::SeqCst);
        }
        gate.release_hold(hold752);
    } else {
        let hold803 = gate.arm_hold(803);
        gate.release_hold(hold4);
        gate.wait_hold(hold803);
        if spec.replacements_lead {
            for k in 1..=spec.replacements {
                submit_repl(&scheduler, &mut signals, k).expect("replacement submit");
            }
            submit_ret(&scheduler, &mut signals).expect("returning submit");
        } else {
            submit_ret(&scheduler, &mut signals).expect("returning submit");
            if spec.newcomer {
                submit_new(&scheduler, &mut signals).expect("newcomer submit");
            }
            for k in 1..=spec.replacements {
                submit_repl(&scheduler, &mut signals, k).expect("replacement submit");
            }
        }
        match spec.cancel {
            Arrival::RAt900 => gate.set_cancel(900, ret_cancel.clone()),
            Arrival::RAt901 => gate.set_cancel(901, ret_cancel.clone()),
            Arrival::None => {}
        }
        gate.release_hold(hold803);
    }

    for rx in &signals {
        rx.recv_timeout(Duration::from_secs(120))
            .expect("completion signal");
    }

    let (batches, grants, cancels, emits) = {
        let inner = gate.inner.lock().unwrap();
        (
            inner.batches,
            inner.grants.clone(),
            inner.cancels.clone(),
            inner.emits.clone(),
        )
    };
    let _ = scheduler.purge_user(9);
    let running_after_purge = scheduler.running();
    let kv_used = budget.lock().unwrap().kv_used();

    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);

    RunResult {
        outcomes: outcomes.lock().unwrap().clone(),
        batches,
        grants,
        cancels,
        emits,
        submit_batch: 803,
        running_after_purge,
        kv_used,
    }
}

fn first_visible_batch(run: &RunResult, seq: u32, after_batch: usize) -> Option<usize> {
    run.emits
        .iter()
        .filter(|e| e.seq == seq && e.batch >= after_batch)
        .map(|e| e.batch)
        .min()
}

fn count_cancel_seq(run: &RunResult, seq: u32) -> usize {
    run.cancels.iter().filter(|c| c.seq == seq).count()
}

fn assert_clean(run: &RunResult, allow_refused: bool, allow_cancel: bool) {
    for o in run.outcomes.values() {
        if (allow_refused && o.kind == "lease_refused") || (allow_cancel && o.kind == "cancel") {
            continue;
        }
        assert_eq!(o.kind, "length", "unexpected outcome kind {}", o.kind);
    }
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
}

fn base(label: &'static str, max_batch: usize) -> CaseSpec {
    CaseSpec {
        label,
        max_batch,
        returning_valid: false,
        newcomer: false,
        replacements: 1,
        replacements_lead: false,
        yoco: false,
        sleep: Some((900, HOLD_MS)),
        cancel: Arrival::None,
    }
}

#[test]
fn d329_default64_k1_block900_escapes_pure_and_cold_survives() {
    let run = run_case(base("k1", 64));
    assert_eq!(run.submit_batch, 803);
    let r = run.outcomes.get("R").expect("returning");
    assert_eq!(
        (r.kind.as_str(), r.tokens, r.done_batch),
        ("length", 2, 902)
    );
    assert_eq!(first_visible_batch(&run, 10, 900), Some(901));
    let rg = run
        .grants
        .iter()
        .find(|g| g.seq == 10 && g.batch >= 900)
        .expect("R escape grant");
    assert_eq!(
        (rg.batch, rg.pos, rg.count, rg.flags, rg.n_decode),
        (901, 768, 164, 0b111, 0)
    );
    assert_eq!(count_cancel_seq(&run, 1), 1, "mismatch orphan cancel");
    for i in 1..=7usize {
        let o = run.outcomes.get(&format!("C{i}")).expect("cold");
        assert_eq!(
            (o.kind.as_str(), o.tokens, o.done_batch),
            ("length", 2, 909),
            "C{i}"
        );
        assert_eq!(first_visible_batch(&run, (i + 1) as u32, 5), Some(796 + i));
    }
    let c8 = run.outcomes.get("C8").expect("C8");
    assert_eq!(
        (c8.kind.as_str(), c8.tokens, c8.done_batch),
        ("length", 2, 909)
    );
    assert_eq!(first_visible_batch(&run, 9, 900), Some(906));
    let d1 = run.outcomes.get("D1").expect("replacement");
    assert_eq!(
        (d1.kind.as_str(), d1.tokens, d1.done_batch),
        ("length", 2, 909)
    );
    assert_eq!(first_visible_batch(&run, 11, 804), Some(907));
    assert_eq!(run.batches, 909);
    assert!(!run.outcomes.values().any(|o| o.kind == "deadline"));
    assert_clean(&run, false, false);
}

#[test]
fn d329_default64_k10_escape_ignores_replenishment_chain() {
    let mut spec = base("k10", 64);
    spec.replacements = 10;
    let run = run_case(spec);
    let r = run.outcomes.get("R").expect("returning");
    assert_eq!(
        (r.kind.as_str(), r.tokens, r.done_batch),
        ("length", 2, 902)
    );
    assert_eq!(first_visible_batch(&run, 10, 900), Some(901));
    assert_eq!(run.outcomes.get("C8").unwrap().done_batch, 1809);
    assert_eq!(run.outcomes.get("D1").unwrap().done_batch, 1809);
    assert_eq!(run.outcomes.get("D10").unwrap().done_batch, 1809);
    assert_eq!(first_visible_batch(&run, 20, 902), Some(1807));
    assert_eq!(run.batches, 1809);
    assert_clean(&run, false, false);
}

#[test]
fn d329_capacity8_prequeued7_block900_escapes_behind_queue() {
    let mut spec = base("cap8", 8);
    spec.replacements = 7;
    spec.replacements_lead = true;
    let run = run_case(spec);
    let r = run.outcomes.get("R").expect("returning");
    assert_eq!(
        (r.kind.as_str(), r.tokens, r.done_batch),
        ("length", 2, 902)
    );
    assert_eq!(first_visible_batch(&run, 17, 804), Some(901));
    let rg = run
        .grants
        .iter()
        .find(|g| g.seq == 17 && g.batch >= 900)
        .expect("R escape grant");
    assert_eq!(
        (rg.batch, rg.pos, rg.count, rg.flags, rg.n_decode),
        (901, 768, 164, 0b111, 0)
    );
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("C{i}")).expect("cold");
        assert_eq!((o.kind.as_str(), o.done_batch), ("length", 806));
        assert_eq!(first_visible_batch(&run, (i + 1) as u32, 5), Some(796 + i));
    }
    for k in 1..=7usize {
        let o = run.outcomes.get(&format!("D{k}")).expect("repl");
        assert_eq!((o.kind.as_str(), o.done_batch), ("length", 1511));
        assert_eq!(
            first_visible_batch(&run, (9 + k) as u32, 804),
            Some(1502 + k),
            "D{k} visible"
        );
    }
    assert_eq!(count_cancel_seq(&run, 1), 1);
    assert_eq!(run.batches, 1511);
    assert_clean(&run, false, false);
}

#[test]
fn d329_simultaneous_expiry_fifo_prefix_isolation() {
    for (valid, ret_seq, n_seq) in ((true, 1u32, 10u32), (false, 10u32, 11u32)) {
        let mut spec = base("sim", 64);
        spec.returning_valid = valid;
        spec.newcomer = true;
        let run = run_case(spec);
        let r = run.outcomes.get("R").expect("R");
        let n = run.outcomes.get("N").expect("N");
        assert_eq!(
            (r.kind.as_str(), r.tokens, r.done_batch),
            ("length", 2, 902),
            "R valid={valid}"
        );
        assert_eq!(
            (n.kind.as_str(), n.tokens, n.done_batch),
            ("length", 2, 906),
            "N valid={valid}"
        );
        assert_eq!(first_visible_batch(&run, ret_seq, 900), Some(901));
        assert_eq!(first_visible_batch(&run, n_seq, 900), Some(903));
        let r_flags = if valid { 0b101 } else { 0b111 };
        let grants: Vec<_> = run
            .grants
            .iter()
            .filter(|g| g.seq == ret_seq || g.seq == n_seq)
            .map(|g| (g.seq, g.batch, g.pos, g.count, g.flags))
            .collect();
        assert_eq!(
            grants,
            vec![
                (ret_seq, 901, 768, 164, r_flags),
                (n_seq, 903, 0, 1024, 0b111),
            ],
            "FIFO/prefix grants valid={valid}"
        );
        if valid {
            assert_eq!(count_cancel_seq(&run, 1), 0, "valid resume no orphan");
            assert_eq!(run.outcomes.get("D1").unwrap().done_batch, 910);
        } else {
            assert_eq!(count_cancel_seq(&run, 1), 1, "mismatch orphan");
            assert_eq!(run.outcomes.get("D1").unwrap().done_batch, 911);
        }
        assert_eq!(run.batches, if valid { 910 } else { 911 });
        assert_clean(&run, false, false);
    }
}

#[test]
fn d329_cancel_wins_expiry_tick_and_after_escape_is_engine_cancel() {
    for valid in (false, true) {
        let mut spec = base("cancel-exp", 64);
        spec.returning_valid = valid;
        spec.cancel = Arrival::RAt900;
        let run = run_case(spec);
        let r = run.outcomes.get("R").expect("R");
        let (seq, done) = if valid {
            (1u32, 901usize)
        } else {
            (10u32, 900usize)
        };
        assert_eq!(
            (r.kind.as_str(), r.tokens, r.done_batch),
            ("cancel", 0, done),
            "cancel at expiry valid={valid}"
        );
        assert!(run.grants.iter().all(|g| g.seq != seq || g.batch < 900));
        if valid {
            assert_eq!(count_cancel_seq(&run, 1), 1);
        } else {
            assert_eq!(count_cancel_seq(&run, 1), 1, "mismatch orphan");
            assert_eq!(count_cancel_seq(&run, 10), 0, "untouched direct cancel");
        }
        assert_eq!(run.batches, if valid { 906 } else { 907 });
        assert_clean(&run, false, true);

        let mut spec = base("cancel-esc", 64);
        spec.returning_valid = valid;
        spec.cancel = Arrival::RAt901;
        let run = run_case(spec);
        let r = run.outcomes.get("R").expect("R");
        assert_eq!(
            (r.kind.as_str(), r.done_batch),
            ("cancel", 902),
            "cancel after escape prefill valid={valid}"
        );
        assert_eq!(first_visible_batch(&run, seq, 900), Some(901));
        let rg = run
            .grants
            .iter()
            .find(|g| g.seq == seq && g.batch >= 900)
            .expect("escape grant before cancel");
        assert_eq!(
            (rg.batch, rg.pos, rg.count, rg.flags),
            (901, 768, 164, if valid { 0b101 } else { 0b111 })
        );
        assert_eq!(count_cancel_seq(&run, seq), 1, "engine cancel slot");
        assert_eq!(run.batches, if valid { 907 } else { 908 });
        assert_clean(&run, false, true);
    }
}

#[test]
fn d329_yoco_exclusive_refusal_mismatch_direct_and_valid_pending_cancel() {
    for valid in (false, true) {
        let mut spec = base("yoco", 64);
        spec.returning_valid = valid;
        spec.yoco = true;
        spec.sleep = Some((760, HOLD_MS));
        let run = run_case(spec);
        let r = run.outcomes.get("R").expect("R");
        let (seq, done) = if valid {
            (1u32, 798usize)
        } else {
            (10u32, 760usize)
        };
        assert_eq!(
            (r.kind.as_str(), r.tokens, r.done_batch),
            ("lease_refused", 0, done),
            "yoco refusal valid={valid}"
        );
        assert!(run.grants.iter().all(|g| g.seq != seq));
        let c8 = run.outcomes.get("C8").expect("C8");
        if valid {
            assert_eq!(
                (c8.kind.as_str(), c8.tokens, c8.done_batch),
                ("length", 2, 799)
            );
            assert_eq!(first_visible_batch(&run, 9, 750), Some(797));
            assert_eq!(count_cancel_seq(&run, 1), 1);
            assert_eq!(run.batches, 799);
        } else {
            assert_eq!(
                (c8.kind.as_str(), c8.tokens, c8.done_batch),
                ("length", 2, 800)
            );
            assert_eq!(first_visible_batch(&run, 9, 750), Some(798));
            assert_eq!(count_cancel_seq(&run, 1), 1, "mismatch orphan");
            assert_eq!(run.batches, 800);
        }
        for i in 1..=7usize {
            let o = run.outcomes.get(&format!("C{i}")).expect("cancelled cold");
            assert_eq!((o.kind.as_str(), o.done_batch), ("cancel", 753), "C{i}");
        }
        assert!(!run.outcomes.values().any(|o| o.kind == "deadline"));
        assert_clean(&run, true, true);
    }
}

#[test]
fn d329_idle_ttl_poll_unchanged_with_lease_present() {
    // T1 parks; TTL 500ms expires exactly at the idle wait, B21 flushes cancel.
    let dir = temp_dir("idle");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth = auth_for(&keys, 9);
    let gate = Arc::new(Gate::default());
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d329_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d329_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(64)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, Duration::from_millis(500))
            .with_defer_lease(Duration::from_millis(LEASE_MS))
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
    let model_id = model_scope_id("d329-idle");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);
    let outcomes = Arc::new(Mutex::new(HashMap::<String, Outcome>::new()));
    let mut signals = Vec::new();
    submit_job(
        &scheduler,
        &auth,
        9,
        "d329-idle",
        (0..764u32).map(|i| 7000 + i).collect(),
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
    .expect("T1 submit");
    for rx in &signals {
        rx.recv_timeout(Duration::from_secs(10)).expect("T1 done");
    }
    // Parked lease stays live until idle TTL expiry; B21 loop-top guard flushes
    // one orphan CANCEL (batch 5) and releases the lease.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let cancels = gate.inner.lock().unwrap().cancels.clone();
        if cancels.iter().any(|c| c.seq == 1 && c.pos == 767) {
            break;
        }
        assert!(Instant::now() < deadline, "idle orphan cancel timeout");
        std::thread::sleep(Duration::from_millis(10));
    }
    let (batches, cancels) = {
        let inner = gate.inner.lock().unwrap();
        (inner.batches, inner.cancels.clone())
    };
    assert_eq!(batches, 5, "T1 4 steps + one orphan cancel step");
    assert_eq!(cancels.len(), 1);
    assert_eq!(
        (cancels[0].batch, cancels[0].seq, cancels[0].pos),
        (5, 1, 767)
    );
    let _ = scheduler.purge_user(9);
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);
}
