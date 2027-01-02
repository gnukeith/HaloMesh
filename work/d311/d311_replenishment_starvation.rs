// D311 additive integration test for coordinator B compilation against H+MB8+D301.
// Real Scheduler + FfiBackend + EngineWorker with synchronous mock engine.
// It binds the replenishment extension witnesses:
//   default64: two replacement cold prompts extend short-join deferral by 200 batches
//              (R first visible 1016/done 1017 vs D301 baseline 816/817); all colds survive.
//   capacity8: seven queued replacement colds ahead of R make R deferred at admission
//              (R first visible 1518/done 1519; no deadline/refusal; leaves zero after purge).
// The executable model proves the indefinite chain with slot-recycling cancellation.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::Receiver;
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
        }
    }
}

struct Gate {
    inner: Mutex<Inner>,
    start_blocked: (Mutex<bool>, Condvar),
    start_release: (Mutex<bool>, Condvar),
    now_blocked: (Mutex<bool>, Condvar),
    now_release: (Mutex<bool>, Condvar),
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            start_blocked: (Mutex::new(false), Condvar::new()),
            start_release: (Mutex::new(false), Condvar::new()),
            now_blocked: (Mutex::new(false), Condvar::new()),
            now_release: (Mutex::new(false), Condvar::new()),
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

unsafe extern "C" fn d311_stage(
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

unsafe extern "C" fn d311_step(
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
    {
        let Ok(mut inner) = gate.inner.lock() else {
            return -1;
        };
        inner.batches += 1;
        let batch_no = inner.batches;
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
    0
}

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-d311-{label}-{}-{}",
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

fn submit_job(
    scheduler: &Arc<Scheduler>,
    auth: &AuthContext,
    owner: u32,
    model: &str,
    tokens: Vec<u32>,
    max_tokens: u32,
    prefix: Option<PrefixAttach>,
    session: Option<SessionRequest>,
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
        Arc::new(AtomicBool::new(false)),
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

fn run_case(
    label: &str,
    max_batch_seqs: usize,
    replacements: usize,
    replacements_before_returning: bool,
) -> RunResult {
    let dir = temp_dir(label);
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let mut cold_auths = Vec::new();
    for user in 20..28u32 {
        cold_auths.push(auth_for(&keys, user));
    }
    let mut repl_auths = Vec::new();
    for k in 0..replacements {
        repl_auths.push(auth_for(&keys, 40 + k as u32));
    }

    let gate = Arc::new(Gate::default());
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d311_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d311_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(max_batch_seqs)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, Duration::from_secs(60))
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

    let model_id = model_scope_id("d311-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);
    let turn1_base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();
    let mut turn2_prompt: Vec<u32> = (0..768u32).map(|i| 7000 + i).collect();
    turn2_prompt.extend(8000..8000 + 164u32);
    let replacements_prompt_base = 409_600usize;

    let outcomes = Arc::new(Mutex::new(HashMap::<String, Outcome>::new()));
    let mut signals: Vec<Receiver<()>> = Vec::new();

    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d311-model",
        turn1_base,
        4,
        None,
        Some(SessionRequest {
            key: session_key,
            park_on_finish: true,
        }),
        &gate,
        "T1",
        &outcomes,
        &mut signals,
    )
    .expect("turn1 submit");

    wait_flag(&gate.start_blocked, "turn1 final call");

    for (i, auth) in cold_auths.iter().enumerate() {
        let user = 20 + i as u32;
        submit_job(
            &scheduler,
            auth,
            user,
            "d311-model",
            tokens_for(user, 409_600),
            2,
            None,
            None,
            &gate,
            &format!("C{}", i + 1),
            &outcomes,
            &mut signals,
        )
        .expect("cold submit");
    }
    set_flag(&gate.start_release);
    wait_flag(&gate.now_blocked, "cohort call 803");

    let submit_batch = gate.inner.lock().unwrap().batches;
    let submit_repl = |scheduler: &Arc<Scheduler>,
                       gate: &Arc<Gate>,
                       outcomes: &Arc<Mutex<HashMap<String, Outcome>>>,
                       signals: &mut Vec<Receiver<()>>,
                       prefix: &str,
                       k: usize| {
        let user = 40 + (k - 1) as u32;
        submit_job(
            scheduler,
            &repl_auths[k - 1],
            user,
            "d311-model",
            tokens_for(user, replacements_prompt_base),
            2,
            None,
            None,
            gate,
            &format!("{prefix}{k}"),
            outcomes,
            signals,
        )
        .expect("replacement submit");
    };
    let submit_ret = |scheduler: &Arc<Scheduler>,
                      gate: &Arc<Gate>,
                      outcomes: &Arc<Mutex<HashMap<String, Outcome>>>,
                      signals: &mut Vec<Receiver<()>>| {
        submit_job(
            scheduler,
            &auth_return,
            9,
            "d311-model",
            turn2_prompt.clone(),
            2,
            Some(PrefixAttach {
                matched_tokens: 768,
                page_ids: Vec::new(),
            }),
            Some(SessionRequest {
                key: session_key,
                park_on_finish: true,
            }),
            gate,
            "R",
            outcomes,
            signals,
        )
        .expect("returning submit");
    };

    if replacements_before_returning {
        for k in 1..=replacements {
            submit_repl(&scheduler, &gate, &outcomes, &mut signals, "D", k);
        }
        submit_ret(&scheduler, &gate, &outcomes, &mut signals);
    } else {
        submit_ret(&scheduler, &gate, &outcomes, &mut signals);
        for k in 1..=replacements {
            submit_repl(&scheduler, &gate, &outcomes, &mut signals, "D", k);
        }
    }
    set_flag(&gate.now_release);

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
        submit_batch,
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

fn assert_no_refusal(run: &RunResult) {
    for o in run.outcomes.values() {
        assert_eq!(o.kind, "length", "unexpected outcome kind {}", o.kind);
    }
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.kv_used, 0);
}

#[test]
fn d311_default64_two_replacements_extend_short_join_deferral() {
    let run = run_case("d64-two", 64, 2, false);
    assert_eq!(run.submit_batch, 803);
    // Initial cohort and two replacement cold prompts all survive; they hold
    // the cohort reserve for 200 extra solo chunks before R is released.
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("C{i}")).expect("cold outcome");
        assert_eq!(
            (o.kind.as_str(), o.tokens, o.done_batch),
            ("length", 2, 1007)
        );
        assert_eq!(
            first_visible_batch(&run, (i + 1) as u32, 5),
            Some(796 + i),
            "cold {i} first visible"
        );
    }
    for k in 1..=2usize {
        let o = run
            .outcomes
            .get(&format!("D{k}"))
            .expect("replacement outcome");
        assert_eq!(
            (o.kind.as_str(), o.tokens, o.done_batch),
            ("length", 2, 1007)
        );
    }
    let r = run.outcomes.get("R").expect("returning");
    assert_eq!(
        (r.kind.as_str(), r.tokens, r.done_batch),
        ("length", 2, 1017)
    );
    assert_eq!(first_visible_batch(&run, 10, 804), Some(1016));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 10 && g.batch > 803)
        .expect("R first grant");
    assert_eq!(
        (
            r_first.batch,
            r_first.pos,
            r_first.count,
            r_first.flags,
            r_first.n_decode
        ),
        (1006, 768, 16, HM_STEP_FLAG_FIRST_PREFILL, 10)
    );
    assert_eq!(count_cancel_seq(&run, 1), 1, "mismatch orphan cancel seq1");
    assert_eq!(run.batches, 1017);
    assert_no_refusal(&run);
}

#[test]
fn d311_capacity8_seven_replacements_defer_short_newcomer() {
    let run = run_case("cap8-seven", 8, 7, true);
    assert_eq!(run.submit_batch, 803);
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("C{i}")).expect("cold outcome");
        assert_eq!(
            (o.kind.as_str(), o.tokens, o.done_batch),
            ("length", 2, 806)
        );
        assert_eq!(
            first_visible_batch(&run, (i + 1) as u32, 5),
            Some(796 + i),
            "cold {i} first visible"
        );
    }
    for k in 1..=7usize {
        let o = run
            .outcomes
            .get(&format!("D{k}"))
            .expect("replacement outcome");
        assert_eq!(
            (o.kind.as_str(), o.tokens, o.done_batch),
            ("length", 2, 1509)
        );
        assert_eq!(
            first_visible_batch(&run, (9 + k) as u32, 804),
            Some(1500 + k),
            "replacement {k} first visible"
        );
    }
    let d1 = run
        .grants
        .iter()
        .find(|g| g.seq == 10)
        .expect("D1 first grant");
    assert_eq!(
        (d1.batch, d1.pos, d1.count, d1.flags),
        (807, 0, 4096, HM_STEP_FLAG_FIRST_PREFILL)
    );
    let r = run.outcomes.get("R").expect("returning");
    assert_eq!(
        (r.kind.as_str(), r.tokens, r.done_batch),
        ("length", 2, 1519)
    );
    assert_eq!(first_visible_batch(&run, 17, 804), Some(1518));
    let r_first = run
        .grants
        .iter()
        .find(|g| g.seq == 17 && g.batch > 803)
        .expect("R first grant");
    assert_eq!(
        (
            r_first.batch,
            r_first.pos,
            r_first.count,
            r_first.flags,
            r_first.n_decode
        ),
        (1508, 768, 16, HM_STEP_FLAG_FIRST_PREFILL, 7)
    );
    assert_eq!(count_cancel_seq(&run, 1), 1, "mismatch orphan cancel seq1");
    assert_eq!(run.batches, 1519);
    assert_no_refusal(&run);
}
