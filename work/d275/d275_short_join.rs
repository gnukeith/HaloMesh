// D275 additive integration tests for coordinator B compilation against H + MB8.
// Real Scheduler + FfiBackend + EngineWorker with a synchronous mock engine.
// No production source edit, no model/network/GPU; deterministic condvar gates
// place arrivals exactly at cohort call 799 (absolute batch 803 after the
// turn-1 parked session's 4 steps). Every stream, including denied/cancelled,
// is reported with its outcome, first visible batch, step ids and queued wait.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use halomesh_control_plane::ffi::{
    BackendError, BatchResult, FfiBackend, FfiExtensions, FinishReason, HM_STEP_FLAG_EMIT,
    HM_STEP_FLAG_FIRST_PREFILL, HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE, HM_STEP_KIND_PREFILL,
    HmStepBatch, HmTokenCb, HmTokenEvent, PrefixAttach, SamplingParams, TokenSink, model_scope_id,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::{
    CHECKPOINT_BYTES, MemoryBudget, PAGE_PAYLOAD_BYTES, PrefixCache,
};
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
    step_id: u64,
    seq: u32,
    pos: u32,
    count: u32,
    flags: u8,
    n_decode: usize,
}

#[derive(Clone, Debug)]
struct DecodeRec {
    batch: usize,
    step_id: u64,
    seq: u32,
}

#[derive(Clone, Debug)]
struct CancelRec {
    batch: usize,
    step_id: u64,
    seq: u32,
    pos: u32,
}

#[derive(Clone, Debug)]
struct EmitRec {
    batch: usize,
    step_id: u64,
    seq: u32,
    index: u32,
}

#[derive(Default)]
struct Inner {
    batches: usize,
    cold_final_grants: usize,
    staged: usize,
    emitted: HashMap<u32, u32>,
    grants: Vec<GrantRec>,
    decodes: Vec<DecodeRec>,
    cancels: Vec<CancelRec>,
    emits: Vec<EmitRec>,
}

#[derive(Default)]
struct Gate {
    inner: Mutex<Inner>,
    start_blocked: (Mutex<bool>, Condvar),
    start_release: (Mutex<bool>, Condvar),
    now_blocked: (Mutex<bool>, Condvar),
    now_release: (Mutex<bool>, Condvar),
}

#[derive(Default)]
struct SinkState {
    tokens: AtomicUsize,
    visible: AtomicUsize,
}

struct CountingSink(Arc<SinkState>);

impl TokenSink for CountingSink {
    fn emit(&self, _seq_id: u32, text: &str, _index: u32, _flags: u32) -> bool {
        self.0.tokens.fetch_add(1, Ordering::Relaxed);
        if !text.is_empty() {
            self.0.visible.fetch_add(1, Ordering::Relaxed);
        }
        true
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

unsafe extern "C" fn d275_stage(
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

unsafe extern "C" fn d275_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: the test Gate and batch are live for this synchronous call.
    let gate = unsafe { &*(ctx as *const Gate) };
    let b = unsafe { &*batch };
    let slots: Vec<_> = (0..b.n_slots as usize).map(|i| b.slots[i]).collect();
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
                        step_id: b.step_id,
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
                        step_id: b.step_id,
                        seq: s.seq_id,
                        pos: s.pos,
                        count: u32::from(s.token_count),
                        flags: s.flags,
                        n_decode: 0,
                    });
                    if batch_no > 4 && s.seq_id != 1 && (s.flags & HM_STEP_FLAG_EMIT) != 0 {
                        inner.cold_final_grants += 1;
                    }
                }
                HM_STEP_KIND_DECODE => {
                    inner.decodes.push(DecodeRec {
                        batch: batch_no,
                        step_id: b.step_id,
                        seq: s.seq_id,
                    });
                }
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
                    step_id: b.step_id,
                    seq: s.seq_id,
                    index: idx,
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
        "halomesh-d275-{label}-{}-{}",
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
        Err(SchedulerError::Backend(BackendError::Unavailable)) => ("unavailable".to_owned(), 0),
        other => panic!("unexpected completion {other:?}"),
    }
}

#[derive(Clone, Copy)]
struct Case {
    max_batch_seqs: usize,
    max_seqs: u32,
    cold_max_tokens: u32,
    returning: bool,
    newcomer: bool,
    cancel_returning: bool,
    cancel_cohort: bool,
}

#[derive(Clone)]
struct RunResult {
    outcomes: HashMap<String, Outcome>,
    client_refusals: Vec<(String, String, usize)>,
    batches: usize,
    grants: Vec<GrantRec>,
    decodes: Vec<DecodeRec>,
    cancels: Vec<CancelRec>,
    emits: Vec<EmitRec>,
    sinks: HashMap<String, (usize, usize)>,
    submit_batch: usize,
    returning_submitted: bool,
    running_after_purge: u32,
    kv_used: u64,
    cache_refcount: Option<u32>,
    cache_pages: usize,
    cache_user_used: u64,
}

#[allow(clippy::too_many_arguments)]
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
    sinks: &mut HashMap<String, Arc<SinkState>>,
    release: Option<(Arc<Mutex<PrefixCache>>, u64)>,
) -> Result<(), SchedulerError> {
    let state = Arc::new(SinkState::default());
    sinks.insert(label.to_owned(), state.clone());
    let sink = Arc::new(CountingSink(state));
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
            if let Some((cache, cp)) = release {
                let _ = cache.lock().unwrap().release_checkpoint(9, cp);
            }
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

fn run_case(case: Case) -> RunResult {
    let dir = temp_dir("case");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let mut cold_auths = Vec::new();
    for user in 20..28u32 {
        cold_auths.push(auth_for(&keys, user));
    }
    let newcomer_auth = auth_for(&keys, 30);

    let gate = Arc::new(Gate::default());
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d275_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d275_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(case.max_batch_seqs)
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
            max_seqs: case.max_seqs,
            prefill_chunk_cap: 16,
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    ));

    let model_id = model_scope_id("d275-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let delta = CHECKPOINT_BYTES + 6 * PAGE_PAYLOAD_BYTES;
    let cache = Arc::new(Mutex::new(PrefixCache::with_user_quota(
        budget.clone(),
        delta,
    )));
    let checkpoint_tokens: Vec<u32> = (0..768u32).map(|i| 7000 + i).collect();
    let cp = cache
        .lock()
        .unwrap()
        .insert_checkpoint(9, model_id, tok_hash, checkpoint_tokens.clone())
        .expect("checkpoint");
    let hit = if case.returning {
        Some(
            cache
                .lock()
                .unwrap()
                .acquire_prefix(9, model_id, tok_hash, &checkpoint_tokens)
                .unwrap()
                .expect("768 hit"),
        )
    } else {
        None
    };
    let turn2_prompt = {
        let mut v = checkpoint_tokens.clone();
        v.extend(8000..8000 + 164u32);
        v
    };
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);

    let outcomes = Arc::new(Mutex::new(HashMap::<String, Outcome>::new()));
    let mut signals: Vec<std::sync::mpsc::Receiver<()>> = Vec::new();
    let mut sinks: HashMap<String, Arc<SinkState>> = HashMap::new();

    // Turn 1: 764 prompt + 4 emitted -> parks session total_len 768, seq_id 1.
    let base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();
    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d275-model",
        base,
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
        &mut sinks,
        None,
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
            "d275-model",
            tokens_for(user, 409_600),
            case.cold_max_tokens,
            None,
            None,
            cancel,
            &gate,
            &format!("{}", i + 1),
            &outcomes,
            &mut signals,
            &mut sinks,
            None,
        )
        .expect("cold submit");
    }
    set_flag(&gate.start_release);
    wait_flag(&gate.now_blocked, "cohort call 799");

    let submit_batch = gate.inner.lock().unwrap().batches;
    let mut client_refusals = Vec::new();
    let mut returning_submitted = false;
    let mut returning_cancel: Option<Arc<AtomicBool>> = None;
    if case.returning {
        let cancel = Arc::new(AtomicBool::new(false));
        returning_cancel = Some(cancel.clone());
        let prefix = PrefixAttach {
            matched_tokens: 768,
            page_ids: hit.as_ref().expect("hit").page_ids.clone(),
        };
        let submitted = submit_job(
            &scheduler,
            &auth_return,
            9,
            "d275-model",
            turn2_prompt,
            2,
            Some(prefix),
            Some(SessionRequest {
                key: session_key,
                park_on_finish: true,
            }),
            cancel.clone(),
            &gate,
            "R",
            &outcomes,
            &mut signals,
            &mut sinks,
            Some((cache.clone(), cp)),
        );
        match submitted {
            Ok(()) => returning_submitted = true,
            Err(SchedulerError::Capacity) => {
                client_refusals.push(("R".to_owned(), "Capacity".to_owned(), submit_batch));
            }
            Err(other) => panic!("unexpected returning submit error {other:?}"),
        }
        if returning_submitted && case.cancel_returning {
            cancel.store(true, Ordering::Release);
        }
    }
    if case.newcomer {
        submit_job(
            &scheduler,
            &newcomer_auth,
            30,
            "d275-model",
            tokens_for(30, 1024),
            2,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &gate,
            "N",
            &outcomes,
            &mut signals,
            &mut sinks,
            None,
        )
        .expect("newcomer submit");
    }
    if case.cancel_cohort {
        for cancel in &cold_cancels {
            cancel.store(true, Ordering::Release);
        }
    }
    set_flag(&gate.now_release);

    for rx in &signals {
        rx.recv_timeout(Duration::from_secs(90))
            .expect("completion signal");
    }

    let snapshot = {
        let inner = gate.inner.lock().unwrap();
        (
            inner.batches,
            inner.grants.clone(),
            inner.decodes.clone(),
            inner.cancels.clone(),
            inner.emits.clone(),
        )
    };

    // Release the parked session (turn-1/returning) through the normal purge
    // path, then verify no lease, prefix reference or KV budget is left.
    let _ = scheduler.purge_user(9);
    let running_after_purge = scheduler.running();
    let kv_used = budget.lock().unwrap().kv_used();
    if case.returning && !returning_submitted {
        let _ = cache.lock().unwrap().release_checkpoint(9, cp);
    } else if !case.returning {
        let _ = cache.lock().unwrap().release_checkpoint(9, cp);
    }
    let cache_refcount = cache.lock().unwrap().checkpoint_refcount(cp);
    let cache_pages = cache.lock().unwrap().page_count();
    cache.lock().unwrap().purge_user(9).expect("cache purge");
    let cache_user_used = cache.lock().unwrap().user_used_bytes(9);

    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);

    let sink_counts = sinks
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                (
                    v.tokens.load(Ordering::Relaxed),
                    v.visible.load(Ordering::Relaxed),
                ),
            )
        })
        .collect();
    RunResult {
        outcomes: outcomes.lock().unwrap().clone(),
        client_refusals,
        batches: snapshot.0,
        grants: snapshot.1,
        decodes: snapshot.2,
        cancels: snapshot.3,
        emits: snapshot.4,
        sinks: sink_counts,
        submit_batch,
        returning_submitted,
        running_after_purge,
        kv_used,
        cache_refcount,
        cache_pages,
        cache_user_used,
    }
}

fn first_visible_batch(run: &RunResult, seq: u32, after_batch: usize) -> Option<usize> {
    run.emits
        .iter()
        .filter(|e| e.seq == seq && e.batch >= after_batch)
        .map(|e| e.batch)
        .min()
}

fn emit_step_ids(run: &RunResult, seq: u32) -> Vec<(u32, u64)> {
    run.emits
        .iter()
        .filter(|e| e.seq == seq)
        .map(|e| (e.index, e.step_id))
        .collect()
}

fn cold_seq(logical: usize) -> u32 {
    (logical as u32) + 1
}

#[test]
fn d275_control_and_default_capacity_preempts_last_cold() {
    let control = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: false,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: false,
    });
    assert_eq!(control.outcomes.len(), 9, "T1 + 8 cold");
    for i in 1..=8usize {
        let o = control.outcomes.get(&format!("{i}")).expect("cold outcome");
        assert_eq!(o.kind, "length", "control cold {i}");
        assert_eq!(o.tokens, 2);
        assert_eq!(o.done_batch, 806);
        assert_eq!(first_visible_batch(&control, cold_seq(i), 5), Some(796 + i));
        assert!(control.sinks.get(&format!("{i}")).unwrap().1 > 0);
    }
    assert_eq!(control.batches, 806);
    assert_eq!(control.running_after_purge, 0);
    assert_eq!(control.kv_used, 0);
    assert_eq!(control.cache_refcount, Some(0));
    assert_eq!(control.cache_pages, 0);
    assert_eq!(control.cache_user_used, 0);

    let default = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: true,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: false,
    });
    assert_eq!(default.submit_batch, 803, "arrival at cohort call 799");
    for i in 1..=7usize {
        let o = default.outcomes.get(&format!("{i}")).expect("cold");
        assert_eq!(o.kind, "length");
        assert_eq!(o.done_batch, 805);
    }
    let denied = default.outcomes.get("8").expect("cold 8");
    assert_eq!(denied.kind, "deadline");
    assert_eq!(denied.tokens, 0);
    assert_eq!(denied.done_batch, 804);
    assert_eq!(first_visible_batch(&default, cold_seq(8), 5), None);
    let ret = default.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.tokens, 2);
    assert_eq!(ret.done_batch, 815);
    let r_first_grant = default
        .grants
        .iter()
        .find(|g| g.seq == 1 && g.batch > 803)
        .expect("returning first grant");
    assert_eq!(r_first_grant.batch, 804);
    assert_eq!(r_first_grant.pos, 768);
    assert_eq!(r_first_grant.flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(first_visible_batch(&default, 1, 804), Some(814));
    assert_eq!(
        default
            .grants
            .iter()
            .find(|g| g.seq == 1 && g.batch > 803)
            .map(|g| g.batch - default.submit_batch),
        Some(1),
        "queued wait recorded without reset"
    );
    assert_ne!(
        emit_step_ids(&default, cold_seq(1)),
        emit_step_ids(&control, cold_seq(1)),
        "default preemption shifts survivor target step ids"
    );
    assert_eq!(default.running_after_purge, 0);
    assert_eq!(default.kv_used, 0);
    assert_eq!(default.cache_refcount, Some(0));
    assert_eq!(default.cache_pages, 0);
    println!(
        "D275 control/default: control_batches={} default_batches={} outcomes={:?}",
        control.batches, default.batches, default.outcomes
    );
}

#[test]
fn d275_legal_capacity_boundary_holds_short_join_and_preserves_cohort() {
    let control = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: false,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: false,
    });
    let capped = run_case(Case {
        max_batch_seqs: 8,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: true,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: false,
    });
    for i in 1..=8usize {
        let o = capped.outcomes.get(&format!("{i}")).expect("cold");
        assert_eq!(o.kind, "length", "cold {i}");
        assert_eq!(o.done_batch, 806);
        assert_eq!(
            emit_step_ids(&capped, cold_seq(i)),
            emit_step_ids(&control, cold_seq(i)),
            "cold {i} step ids/RNG preserved"
        );
    }
    assert!(!capped.outcomes.values().any(|o| o.kind == "deadline"));
    let ret = capped.outcomes.get("R").expect("returning");
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.tokens, 2);
    assert_eq!(ret.done_batch, 808);
    let r_first = capped
        .grants
        .iter()
        .find(|g| g.seq == 1 && g.batch > 803)
        .expect("returning grant");
    assert_eq!(r_first.batch, 807);
    assert_eq!(r_first.pos, 768);
    assert_eq!(r_first.flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(r_first.count, 164);
    assert_eq!(first_visible_batch(&capped, 1, 804), Some(807));
    assert_eq!(r_first.batch - capped.submit_batch, 4, "queued wait");
    assert_eq!(capped.outcomes.get("T1").unwrap().done_batch, 4);
    assert_eq!(capped.running_after_purge, 0);
    assert_eq!(capped.kv_used, 0);
    assert_eq!(capped.cache_refcount, Some(0));
    assert_eq!(capped.cache_pages, 0);
    println!(
        "D275 capacity8: batches={} outcomes={:?} queued_wait={}",
        capped.batches,
        capped.outcomes,
        r_first.batch - capped.submit_batch
    );
}

#[test]
fn d275_nonprefix_newcomer_control_and_capacity_boundary() {
    let default = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: true,
        newcomer: true,
        cancel_returning: false,
        cancel_cohort: false,
    });
    assert_eq!(default.outcomes.get("8").unwrap().kind, "deadline");
    for label in ["R", "N"] {
        let o = default
            .outcomes
            .get(label)
            .unwrap_or_else(|| panic!("{label}"));
        assert_eq!(o.kind, "length", "{label}");
        assert_eq!(o.tokens, 2);
        assert!(default.sinks.get(label).unwrap().1 > 0);
    }
    assert_eq!(default.outcomes.get("N").unwrap().done_batch, 869);
    assert_eq!(first_visible_batch(&default, 10, 804), Some(867));
    let n_first = default
        .grants
        .iter()
        .find(|g| g.seq == 10)
        .expect("N grant");
    assert_eq!(n_first.batch, 804);
    assert_eq!(n_first.batch - default.submit_batch, 1);
    assert_eq!(default.outcomes.get("R").unwrap().done_batch, 879);
    assert_eq!(first_visible_batch(&default, 1, 804), Some(878));

    let capped = run_case(Case {
        max_batch_seqs: 8,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: true,
        newcomer: true,
        cancel_returning: false,
        cancel_cohort: false,
    });
    for i in 1..=8usize {
        assert_eq!(capped.outcomes.get(&format!("{i}")).unwrap().kind, "length");
    }
    assert!(!capped.outcomes.values().any(|o| o.kind == "deadline"));
    assert_eq!(capped.outcomes.get("R").unwrap().done_batch, 808);
    assert_eq!(capped.outcomes.get("N").unwrap().done_batch, 873);
    assert_eq!(first_visible_batch(&capped, 1, 804), Some(807));
    assert_eq!(first_visible_batch(&capped, 10, 804), Some(871));
    let r_first = capped
        .grants
        .iter()
        .find(|g| g.seq == 1 && g.batch > 803)
        .unwrap();
    assert_eq!(r_first.batch, 807);
    assert_eq!(r_first.batch - capped.submit_batch, 4);
    let n_first = capped.grants.iter().find(|g| g.seq == 10).unwrap();
    assert_eq!(n_first.batch, 808);
    assert_eq!(n_first.batch - capped.submit_batch, 5);
    assert_eq!(capped.running_after_purge, 0);
    assert_eq!(capped.kv_used, 0);
    println!(
        "D275 newcomer: default={:?} capacity8={:?}",
        default.outcomes, capped.outcomes
    );
}

#[test]
fn d275_scheduler_capacity_refusal_is_client_side_not_preemption() {
    let refused = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 9,
        cold_max_tokens: 2,
        returning: true,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: false,
    });
    assert_eq!(
        refused.client_refusals,
        vec![("R".to_owned(), "Capacity".to_owned(), 803)]
    );
    assert!(!refused.returning_submitted);
    assert!(!refused.outcomes.contains_key("R"));
    for i in 1..=8usize {
        let o = refused.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "length", "cold {i}");
        assert_eq!(o.done_batch, 806);
    }
    assert!(!refused.outcomes.values().any(|o| o.kind == "deadline"));
    assert_eq!(refused.running_after_purge, 0);
    assert_eq!(refused.kv_used, 0);
    assert_eq!(refused.cache_refcount, Some(0));
    println!(
        "D275 client_refusal: refusals={:?} outcomes={:?}",
        refused.client_refusals, refused.outcomes
    );
}

#[test]
fn d275_cancel_controls_release_ownership_without_displacing_cohort() {
    let cancel_returning = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: true,
        newcomer: false,
        cancel_returning: true,
        cancel_cohort: false,
    });
    let r = cancel_returning.outcomes.get("R").expect("R cancel");
    assert_eq!(r.kind, "cancel");
    assert_eq!(r.tokens, 0);
    assert_eq!(r.done_batch, 803);
    assert_eq!(first_visible_batch(&cancel_returning, 1, 804), None);
    for i in 1..=8usize {
        assert_eq!(
            cancel_returning.outcomes.get(&format!("{i}")).unwrap().kind,
            "length"
        );
    }
    assert_eq!(cancel_returning.running_after_purge, 0);
    assert_eq!(cancel_returning.kv_used, 0);
    assert_eq!(cancel_returning.cache_refcount, Some(0));

    let cancel_cohort = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning: true,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: true,
    });
    for i in 1..=8usize {
        let o = cancel_cohort.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "cancel", "cold {i}");
        assert_eq!(o.done_batch, 804);
        assert_eq!(o.tokens, 0);
    }
    assert_eq!(
        first_visible_batch(&cancel_cohort, cold_seq(1), 5),
        Some(797),
        "cancelled member keeps already emitted first token time"
    );
    assert_eq!(first_visible_batch(&cancel_cohort, cold_seq(8), 5), None);
    let r = cancel_cohort.outcomes.get("R").expect("R");
    assert_eq!(r.kind, "length");
    assert_eq!(r.done_batch, 806);
    assert_eq!(first_visible_batch(&cancel_cohort, 1, 804), Some(805));
    assert_eq!(cancel_cohort.running_after_purge, 0);
    assert_eq!(cancel_cohort.kv_used, 0);
    assert_eq!(cancel_cohort.cache_refcount, Some(0));
    println!(
        "D275 cancel: returning={:?} cohort={:?}",
        cancel_returning.outcomes, cancel_cohort.outcomes
    );
}

#[test]
fn d275_8192_token_generation_capacity_wait_is_recorded() {
    let default = run_case(Case {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 8192,
        returning: true,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: false,
    });
    assert!(default.batches > 8_000);
    assert_eq!(default.outcomes.get("8").unwrap().kind, "deadline");
    for i in 1..=7usize {
        let o = default.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "length");
        assert_eq!(o.tokens, 8192);
    }
    let r = default.outcomes.get("R").unwrap();
    assert_eq!(r.kind, "length");
    assert_eq!(first_visible_batch(&default, 1, 804), Some(814));
    let r_first = default
        .grants
        .iter()
        .find(|g| g.seq == 1 && g.batch > 803)
        .unwrap();
    assert_eq!(r_first.batch, 804);

    let capped = run_case(Case {
        max_batch_seqs: 8,
        max_seqs: 256,
        cold_max_tokens: 8192,
        returning: true,
        newcomer: false,
        cancel_returning: false,
        cancel_cohort: false,
    });
    for i in 1..=8usize {
        let o = capped.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "length", "cold {i}");
        assert_eq!(o.tokens, 8192);
        assert_eq!(o.done_batch, 8996);
    }
    assert!(!capped.outcomes.values().any(|o| o.kind == "deadline"));
    let r = capped.outcomes.get("R").unwrap();
    assert_eq!(r.kind, "length");
    assert_eq!(r.done_batch, 8998);
    assert_eq!(first_visible_batch(&capped, 1, 804), Some(8997));
    let r_first = capped
        .grants
        .iter()
        .find(|g| g.seq == 1 && g.batch > 803)
        .unwrap();
    assert_eq!(r_first.batch, 8997);
    let wait = r_first.batch - capped.submit_batch;
    assert_eq!(wait, 8194, "queued wait across 8192-token generation");
    assert_eq!(capped.running_after_purge, 0);
    assert_eq!(capped.kv_used, 0);
    println!(
        "D275 8192gen: default_batches={} capacity_batches={} returning_wait={}",
        default.batches, capped.batches, wait
    );
}

#[test]
fn d275_expiry_ownership_release_without_editing_expiration() {
    let dir = temp_dir("expiry");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let wake_auth = auth_for(&keys, 30);
    let gate = Arc::new(Gate::default());
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d275_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d275_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(64)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, Duration::from_millis(50))
    });
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget.clone(),
        backend,
        SchedulerConfig {
            prefill_chunk_cap: 16,
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    ));
    let model_id = model_scope_id("d275-expiry");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xCD; 16]);
    set_flag(&gate.start_release);
    let base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();
    let (tx1, rx1) = std::sync::mpsc::channel();
    scheduler
        .submit_async_with_prefix_hints(
            &auth_return,
            9,
            "d275-expiry",
            base,
            4,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            Vec::new(),
            Some(SessionRequest {
                key: session_key,
                park_on_finish: true,
            }),
            None,
            Vec::new(),
            None,
            Arc::new(CountingSink(Arc::new(SinkState::default()))),
            Box::new(move |result| {
                let _ = tx1.send(classify(result));
            }),
        )
        .expect("turn1 submit");
    let (kind, tokens) = rx1
        .recv_timeout(Duration::from_secs(10))
        .expect("turn1 completion");
    assert_eq!((kind.as_str(), tokens), ("length", 4));
    std::thread::sleep(Duration::from_millis(150));
    // Wake the idle worker with new work; the expired parked seq1 orphan
    // cancel must be sent before the wake request is admitted (D258 is not edited).
    let wake = scheduler
        .submit_batch(
            &wake_auth,
            30,
            "d275-expiry",
            tokens_for(30, 16),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &CountingSink(Arc::new(SinkState::default())),
        )
        .expect("wake request");
    assert_eq!(wake.finish_reason, FinishReason::Length);
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    let cancels = gate.inner.lock().unwrap().cancels.clone();
    assert!(
        cancels.iter().any(|c| c.seq == 1),
        "expired parked seq1 orphan cancel must be sent on wake: {cancels:?}"
    );
    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);
    println!("D275 expiry: cancels={:?} running=0 kv_used=0", cancels);
}

#[test]
fn d275_poisoned_idle_fails_closed_without_lease_leak() {
    struct Fatal {
        steps: AtomicUsize,
    }
    unsafe extern "C" fn fatal_step(
        ctx: *mut c_void,
        _batch: *const HmStepBatch,
        _cb: HmTokenCb,
        _cb_ctx: *mut c_void,
    ) -> i32 {
        // SAFETY: the test Fatal state is live for the worker lifetime.
        let state = unsafe { &*(ctx as *const Fatal) };
        state.steps.fetch_add(1, Ordering::Relaxed);
        -4
    }
    let dir = temp_dir("poison");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth = auth_for(&keys, 9);
    let state = Arc::new(Fatal {
        steps: AtomicUsize::new(0),
    });
    let ctx = Arc::as_ptr(&state) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, fatal_step)
            .with_mixed_batch(true)
            .with_max_batch_seqs(8)
    });
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget.clone(),
        backend,
        SchedulerConfig {
            prefill_chunk_cap: 16,
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    ));
    let sink = CountingSink(Arc::new(SinkState::default()));
    let first = scheduler.submit_batch(
        &auth,
        9,
        "d275-poison",
        tokens_for(9, 16),
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &sink,
    );
    assert!(
        matches!(
            &first,
            Err(SchedulerError::Backend(BackendError::Rejected(_)))
        ),
        "fatal engine status must fail closed: {first:?}"
    );
    assert!(!scheduler.backend_available(), "fatal status marks broken");
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    let second = scheduler.submit_batch(
        &auth,
        9,
        "d275-poison",
        tokens_for(9, 16),
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &sink,
    );
    assert!(
        matches!(
            &second,
            Err(SchedulerError::Backend(BackendError::Unavailable))
        ),
        "broken idle backend must reject without retry: {second:?}"
    );
    assert_eq!(
        state.steps.load(Ordering::Relaxed),
        1,
        "no retry on broken engine"
    );
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);
    println!(
        "D275 poisoned_idle: steps={} running=0 kv_used=0",
        state.steps.load(Ordering::Relaxed)
    );
}
