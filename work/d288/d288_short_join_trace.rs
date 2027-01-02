// D288 additive integration instrumentation for coordinator B (H + MB8, no production edit).
// Real Scheduler + FfiBackend + EngineWorker with a synchronous mock engine.
// Sanitized trace only: stream class + synthetic ordinal, worker step, counts, flags,
// monotonic timestamps and completions. No raw user/model/key identifiers, token ids or text.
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

#[derive(Clone)]
struct TraceEv {
    t_us: u64,
    step: usize,
    kind: &'static str,
    seq: Option<u32>,
    class: Option<String>,
    detail: String,
}

#[derive(Default)]
struct Inner {
    batches: usize,
    cold_final_grants: usize,
    staged: usize,
    emitted: HashMap<u32, u32>,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    first_emit: HashMap<u32, usize>,
    first_emit_after_hold: HashMap<u32, usize>,
    emit_counts: HashMap<u32, usize>,
    decode_counts: HashMap<u32, usize>,
}

struct Gate {
    inner: Mutex<Inner>,
    start_blocked: (Mutex<bool>, Condvar),
    start_release: (Mutex<bool>, Condvar),
    now_blocked: (Mutex<bool>, Condvar),
    now_release: (Mutex<bool>, Condvar),
    hold_batch: usize,
    hold_cold_grants: usize,
    cancel_at_step: Option<usize>,
    cancel_target: Mutex<Option<Arc<AtomicBool>>>,
    start: Instant,
    trace: Mutex<Vec<TraceEv>>,
}

impl Gate {
    fn new(hold_batch: usize, hold_cold_grants: usize, cancel_at_step: Option<usize>) -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            start_blocked: (Mutex::new(false), Condvar::new()),
            start_release: (Mutex::new(false), Condvar::new()),
            now_blocked: (Mutex::new(false), Condvar::new()),
            now_release: (Mutex::new(false), Condvar::new()),
            hold_batch,
            hold_cold_grants,
            cancel_at_step,
            cancel_target: Mutex::new(None),
            start: Instant::now(),
            trace: Mutex::new(Vec::new()),
        }
    }
}

#[derive(Default)]
struct SinkState {
    tokens: std::sync::atomic::AtomicUsize,
    visible: std::sync::atomic::AtomicUsize,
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

fn trace_at(
    gate: &Gate,
    step: usize,
    kind: &'static str,
    seq: Option<u32>,
    class: Option<&str>,
    detail: String,
) {
    let t_us = gate.start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
    if let Ok(mut trace) = gate.trace.lock() {
        trace.push(TraceEv {
            t_us,
            step,
            kind,
            seq,
            class: class.map(str::to_owned),
            detail,
        });
    }
}

unsafe extern "C" fn d288_stage(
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

unsafe extern "C" fn d288_step(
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
    let mut local_trace: Vec<TraceEv> = Vec::new();
    let mut block_start = false;
    let mut block_now = false;
    let mut cancel_target_now = false;
    {
        let Ok(mut inner) = gate.inner.lock() else {
            return -1;
        };
        inner.batches += 1;
        let batch_no = inner.batches;
        let t_us = gate.start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        if batch_no == 4 {
            block_start = true;
        }
        if gate.cancel_at_step == Some(batch_no) {
            cancel_target_now = true;
        }
        for (i, s) in slots.iter().enumerate() {
            match s.kind {
                HM_STEP_KIND_CANCEL => {
                    inner.cancels.push(CancelRec {
                        batch: batch_no,
                        seq: s.seq_id,
                        pos: s.pos,
                    });
                    local_trace.push(TraceEv {
                        t_us,
                        step: batch_no,
                        kind: "cancel_slot",
                        seq: Some(s.seq_id),
                        class: None,
                        detail: format!("pos={} slots={}", s.pos, slots.len()),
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
                    local_trace.push(TraceEv {
                        t_us,
                        step: batch_no,
                        kind: "grant",
                        seq: Some(s.seq_id),
                        class: None,
                        detail: format!(
                            "pos={} rows={} flags={} n_decode={} cold_final_grants={}",
                            s.pos, s.token_count, s.flags, n_decode, inner.cold_final_grants
                        ),
                    });
                }
                HM_STEP_KIND_DECODE => {
                    *inner.decode_counts.entry(s.seq_id).or_insert(0) += 1;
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
                inner.emitted.insert(s.seq_id, idx + 1);
                inner.emit_counts.insert(s.seq_id, idx as usize + 1);
                inner.first_emit.entry(s.seq_id).or_insert(batch_no);
                if batch_no > gate.hold_batch {
                    inner
                        .first_emit_after_hold
                        .entry(s.seq_id)
                        .or_insert(batch_no);
                }
            }
        }
        if batch_no == gate.hold_batch && inner.cold_final_grants == gate.hold_cold_grants {
            block_now = true;
        }
    }
    if cancel_target_now {
        if let Ok(target) = gate.cancel_target.lock() {
            if let Some(flag) = target.as_ref() {
                flag.store(true, Ordering::Release);
                trace_at(
                    gate,
                    gate.inner.lock().map(|g| g.batches).unwrap_or(0),
                    "cancel_flag",
                    None,
                    Some("returning"),
                    "client_cancel_at_step".to_owned(),
                );
            }
        }
    }
    if let Ok(mut trace) = gate.trace.lock() {
        trace.extend(local_trace);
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
        "halomesh-d288-{label}-{}-{}",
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

#[derive(Clone)]
struct RunConfig {
    max_batch_seqs: usize,
    max_seqs: u32,
    cold_max_tokens: u32,
    returning_max_tokens: u32,
    newcomer: bool,
    cancel_returning: bool,
    cancel_at_step: Option<usize>,
    fixed_prefix: bool,
    hold_batch: usize,
    hold_cold_grants: usize,
}

#[derive(Clone)]
struct RunResult {
    outcomes: HashMap<String, Outcome>,
    client_refusals: Vec<(String, String, usize)>,
    batches: usize,
    grants: Vec<GrantRec>,
    cancels: Vec<CancelRec>,
    first_emit: HashMap<u32, usize>,
    first_emit_after_hold: HashMap<u32, usize>,
    emit_counts: HashMap<u32, usize>,
    decode_counts: HashMap<u32, usize>,
    submit_step: usize,
    arrivals: Vec<(String, usize, usize, usize, u32)>,
    returning_submitted: bool,
    running_after_purge: u32,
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

fn class_for(
    seq: u32,
    step: usize,
    hold_batch: usize,
    returning_seq: Option<u32>,
    newcomer_seq: Option<u32>,
) -> String {
    if seq == 1 {
        if returning_seq == Some(1) && step > hold_batch {
            "returning".to_owned()
        } else if step > hold_batch && returning_seq != Some(1) {
            "turn1_orphan".to_owned()
        } else {
            "turn1".to_owned()
        }
    } else if (2..=9).contains(&seq) {
        format!("cohort[{}]", seq - 1)
    } else if returning_seq == Some(seq) {
        "returning".to_owned()
    } else if newcomer_seq == Some(seq) {
        "newcomer".to_owned()
    } else {
        format!("seq{seq}")
    }
}

fn outcome_key(class: &str) -> String {
    if let Some(rest) = class.strip_prefix("cohort[") {
        if let Some(n) = rest.strip_suffix(']') {
            return n.to_owned();
        }
    }
    match class {
        "turn1" => "T1".to_owned(),
        "returning" => "R".to_owned(),
        "newcomer" => "N".to_owned(),
        other => other.to_owned(),
    }
}

fn print_trace(label: &str, cfg: &RunConfig, gate: &Gate, run: &RunResult) {
    let returning_seq = run.grants.iter().find(|g| g.pos == 768).map(|g| g.seq);
    let newcomer_seq = run
        .grants
        .iter()
        .find(|g| g.pos == 0 && g.batch > cfg.hold_batch)
        .map(|g| g.seq);
    println!(
        "D288 TRACE {label} hold_batch={} hold_cold_grants={} batches={} returning_seq={:?} newcomer_seq={:?}",
        cfg.hold_batch, cfg.hold_cold_grants, run.batches, returning_seq, newcomer_seq
    );
    let mut trace = gate.trace.lock().unwrap().clone();
    trace.sort_by_key(|e| (e.step, e.t_us));
    for ev in trace {
        let seq = ev.seq;
        let class = ev.class.unwrap_or_else(|| {
            seq.map(|s| class_for(s, ev.step, cfg.hold_batch, returning_seq, newcomer_seq))
                .unwrap_or_else(|| "engine".to_owned())
        });
        println!(
            "D288 ev t_us={} step={} kind={} class={} seq={} {}",
            ev.t_us,
            ev.step,
            ev.kind,
            class,
            seq.map(|s| s.to_string()).unwrap_or_else(|| "-".to_owned()),
            ev.detail
        );
    }
    for (class, submit_step, prefix_rows, total_rows, max_tokens) in &run.arrivals {
        let class_str = class.as_str();
        let first_grant = run
            .grants
            .iter()
            .filter(|g| {
                let c = class_for(g.seq, g.batch, cfg.hold_batch, returning_seq, newcomer_seq);
                c.as_str() == class_str
            })
            .map(|g| g.batch)
            .min();
        let grant_count = run
            .grants
            .iter()
            .filter(|g| {
                let c = class_for(g.seq, g.batch, cfg.hold_batch, returning_seq, newcomer_seq);
                c.as_str() == class_str
            })
            .count();
        let granted_rows: u64 = run
            .grants
            .iter()
            .filter(|g| {
                let c = class_for(g.seq, g.batch, cfg.hold_batch, returning_seq, newcomer_seq);
                c.as_str() == class_str
            })
            .map(|g| u64::from(g.count))
            .sum();
        let seq = run
            .grants
            .iter()
            .find(|g| {
                class_for(g.seq, g.batch, cfg.hold_batch, returning_seq, newcomer_seq).as_str()
                    == class_str
            })
            .map(|g| g.seq);
        let first_emit = seq.and_then(|s| run.first_emit.get(&s).copied());
        let first_visible = seq.and_then(|s| run.first_emit_after_hold.get(&s).copied());
        let outcome = run.outcomes.get(&outcome_key(class_str));
        println!(
            "D288 summary class={class} submit_step={submit_step} prefix_rows={prefix_rows} total_rows={total_rows} max_tokens={max_tokens} seq={} first_grant_step={:?} queued_wait={:?} grant_count={} granted_rows={} first_emit={:?} first_emit_after_hold={:?} outcome={:?}",
            seq.map(|s| s.to_string()).unwrap_or_else(|| "-".to_owned()),
            first_grant,
            first_grant.map(|g| g.saturating_sub(*submit_step)),
            grant_count,
            granted_rows,
            first_emit,
            first_visible,
            outcome.map(|o| (o.kind.clone(), o.tokens, o.done_batch))
        );
    }
    println!(
        "D288 memory running_after_purge={} cache_refcount={:?} cache_pages={} cache_user_used={} (checkpoint bytes={})",
        run.running_after_purge,
        run.cache_refcount,
        run.cache_pages,
        run.cache_user_used,
        CHECKPOINT_BYTES + 6 * PAGE_PAYLOAD_BYTES
    );
}

fn run_case(cfg: RunConfig, label: &str) -> (Arc<Gate>, RunResult) {
    let dir = temp_dir(label);
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let mut cold_auths = Vec::new();
    for user in 20..28u32 {
        cold_auths.push(auth_for(&keys, user));
    }
    let newcomer_auth = auth_for(&keys, 30);

    let gate = Arc::new(Gate::new(
        cfg.hold_batch,
        cfg.hold_cold_grants,
        cfg.cancel_at_step,
    ));
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d288_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d288_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(cfg.max_batch_seqs)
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
            max_seqs: cfg.max_seqs,
            prefill_chunk_cap: 16,
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    ));

    let model_id = model_scope_id("d288-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let delta = CHECKPOINT_BYTES + 6 * PAGE_PAYLOAD_BYTES;
    let cache = Arc::new(Mutex::new(PrefixCache::with_user_quota(
        budget.clone(),
        delta,
    )));
    let base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();
    let checkpoint_tokens: Vec<u32> = if cfg.fixed_prefix {
        let mut v = base.clone();
        v.extend(1000..1004u32);
        v
    } else {
        (0..768u32).map(|i| 7000 + i).collect()
    };
    let cp = cache
        .lock()
        .unwrap()
        .insert_checkpoint(9, model_id, tok_hash, checkpoint_tokens.clone())
        .expect("checkpoint");
    let hit = cache
        .lock()
        .unwrap()
        .acquire_prefix(9, model_id, tok_hash, &checkpoint_tokens)
        .unwrap()
        .expect("768 hit");
    let turn2_prompt = {
        let mut v = checkpoint_tokens.clone();
        v.extend(8000..8000 + 164u32);
        v
    };
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);

    let outcomes = Arc::new(Mutex::new(HashMap::<String, Outcome>::new()));
    let mut signals: Vec<std::sync::mpsc::Receiver<()>> = Vec::new();
    let mut sinks: HashMap<String, Arc<SinkState>> = HashMap::new();
    let mut arrivals: Vec<(String, usize, usize, usize, u32)> = Vec::new();

    // Turn 1: 764 prompt + 4 emitted -> parks at 768 tokens, seq_id 1.
    trace_at(
        &gate,
        0,
        "arrival",
        None,
        Some("turn1"),
        format!("prefix_rows=0 total_rows={} max_tokens=4", base.len()),
    );
    arrivals.push(("turn1".to_owned(), 0, 0, base.len(), 4));
    submit_job(
        &scheduler,
        &auth_return,
        9,
        "d288-model",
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

    for (i, auth) in cold_auths.iter().enumerate() {
        let user = 20 + i as u32;
        let cancel = Arc::new(AtomicBool::new(false));
        let class = format!("cohort[{}]", i + 1);
        trace_at(
            &gate,
            4,
            "arrival",
            None,
            Some(&class),
            format!(
                "prefix_rows=0 total_rows=409600 max_tokens={}",
                cfg.cold_max_tokens
            ),
        );
        arrivals.push((
            format!("cohort[{}]", i + 1),
            4,
            0,
            409_600,
            cfg.cold_max_tokens,
        ));
        submit_job(
            &scheduler,
            auth,
            user,
            "d288-model",
            tokens_for(user, 409_600),
            cfg.cold_max_tokens,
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
    wait_flag(&gate.now_blocked, "cohort arrival hold");

    let submit_batch = gate.inner.lock().unwrap().batches;
    let mut client_refusals = Vec::new();
    let mut returning_submitted = false;
    let returning_cancel_flag = Arc::new(AtomicBool::new(false));
    {
        let prefix = PrefixAttach {
            matched_tokens: 768,
            page_ids: hit.page_ids.clone(),
        };
        trace_at(
            &gate,
            submit_batch,
            "arrival",
            None,
            Some("returning"),
            format!(
                "prefix_rows=768 total_rows={} max_tokens={}",
                164, cfg.returning_max_tokens
            ),
        );
        arrivals.push((
            "returning".to_owned(),
            submit_batch,
            768,
            164,
            cfg.returning_max_tokens,
        ));
        let submitted = submit_job(
            &scheduler,
            &auth_return,
            9,
            "d288-model",
            turn2_prompt,
            cfg.returning_max_tokens,
            Some(prefix),
            Some(SessionRequest {
                key: session_key,
                park_on_finish: true,
            }),
            returning_cancel_flag.clone(),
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
        if returning_submitted && cfg.cancel_returning {
            returning_cancel_flag.store(true, Ordering::Release);
            trace_at(
                &gate,
                submit_batch,
                "cancel_flag",
                None,
                Some("returning"),
                "client_cancel_at_arrival".to_owned(),
            );
        }
        if returning_submitted && cfg.cancel_at_step.is_some() {
            *gate.cancel_target.lock().unwrap() = Some(returning_cancel_flag.clone());
        }
    }
    if cfg.newcomer {
        trace_at(
            &gate,
            submit_batch,
            "arrival",
            None,
            Some("newcomer"),
            "prefix_rows=0 total_rows=1024 max_tokens=2".to_owned(),
        );
        arrivals.push(("newcomer".to_owned(), submit_batch, 0, 1024, 2));
        submit_job(
            &scheduler,
            &newcomer_auth,
            30,
            "d288-model",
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
            inner.cancels.clone(),
            inner.first_emit.clone(),
            inner.first_emit_after_hold.clone(),
            inner.emit_counts.clone(),
            inner.decode_counts.clone(),
        )
    };

    let _ = scheduler.purge_user(9);
    let running_after_purge = scheduler.running();
    let _ = cache.lock().unwrap().release_checkpoint(9, cp);
    let cache_refcount = cache.lock().unwrap().checkpoint_refcount(cp);
    cache.lock().unwrap().purge_user(9).expect("cache purge");
    let cache_pages = cache.lock().unwrap().page_count();
    let cache_user_used = cache.lock().unwrap().user_used_bytes(9);

    drop(scheduler);
    let _ = std::fs::remove_dir_all(&dir);

    let run = RunResult {
        outcomes: outcomes.lock().unwrap().clone(),
        client_refusals,
        batches: snapshot.0,
        grants: snapshot.1,
        cancels: snapshot.2,
        first_emit: snapshot.3,
        first_emit_after_hold: snapshot.4,
        emit_counts: snapshot.5,
        decode_counts: snapshot.6,
        submit_step: submit_batch,
        arrivals,
        returning_submitted,
        running_after_purge,
        cache_refcount,
        cache_pages,
        cache_user_used,
    };
    print_trace(label, &cfg, &gate, &run);
    (gate, run)
}

fn base_cfg() -> RunConfig {
    RunConfig {
        max_batch_seqs: 64,
        max_seqs: 256,
        cold_max_tokens: 2,
        returning_max_tokens: 2,
        newcomer: false,
        cancel_returning: false,
        cancel_at_step: None,
        fixed_prefix: false,
        hold_batch: 803,
        hold_cold_grants: 7,
    }
}

fn first_grant_for_pos(run: &RunResult, pos: u32, after: usize) -> Option<&GrantRec> {
    run.grants.iter().find(|g| g.batch > after && g.pos == pos)
}

#[test]
fn d288_trace_capacity8_short_join_809() {
    let cfg = RunConfig {
        max_batch_seqs: 8,
        ..base_cfg()
    };
    let (_gate, run) = run_case(cfg, "capacity8_short_join");
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "length");
        assert_eq!(o.tokens, 2);
        assert_eq!(o.done_batch, 806);
    }
    let ret = run.outcomes.get("R").unwrap();
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.tokens, 2);
    assert_eq!(
        ret.done_batch, 809,
        "real D275 failure: 809 vs calendar 808"
    );
    let first = first_grant_for_pos(&run, 768, 803).expect("returning first grant");
    assert_eq!(first.batch, 807);
    assert_eq!(first.count, 164);
    assert_eq!(
        first.seq, 10,
        "resume rejected: new seq id 10, not parked seq 1"
    );
    assert_ne!(first.flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(run.first_emit_after_hold.get(&first.seq), Some(&807));
    assert!(
        run.cancels.iter().any(|c| c.seq == 1 && c.batch == 808),
        "orphan cancel for parked seq 1 flushed at step 808"
    );
    assert_eq!(run.running_after_purge, 0);
    assert_eq!(run.cache_refcount, Some(0));
    println!(
        "D288 DECISION capacity8: session_resume_rejected (seq 1 -> 10), orphan_flush step=808, R done=809 (calendar 808)"
    );
}

#[test]
fn d288_trace_nonprefix_newcomer_881() {
    let cfg = RunConfig {
        newcomer: true,
        ..base_cfg()
    };
    let (_gate, run) = run_case(cfg, "nonprefix_newcomer");
    assert_eq!(run.outcomes.get("8").unwrap().kind, "deadline");
    assert_eq!(run.outcomes.get("8").unwrap().done_batch, 805);
    let ret = run.outcomes.get("R").unwrap();
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.done_batch, 816);
    let first_r = first_grant_for_pos(&run, 768, 803).expect("R first grant");
    assert_eq!(first_r.batch, 805);
    assert_eq!(first_r.seq, 10);
    let newc = run.outcomes.get("N").unwrap();
    assert_eq!(newc.kind, "length");
    assert_eq!(
        newc.done_batch, 881,
        "real D275 failure: 881 vs calendar 869"
    );
    let n_first = run
        .grants
        .iter()
        .find(|g| g.pos == 0 && g.batch > 803)
        .expect("newcomer first grant");
    assert_eq!(n_first.batch, 816);
    assert_eq!(n_first.seq, 11);
    assert!(
        run.cancels.iter().any(|c| c.seq == 1 && c.batch == 804),
        "orphan cancel for parked seq 1 flushed at step 804"
    );
    println!(
        "D288 DECISION nonprefix: resume rejected (seq 1 -> 10), orphan_flush step=804, R done=816, N first_grant=816 done=881 (calendar N 804/869)"
    );
}

#[test]
fn d288_trace_8192_default_no_seq1_visible() {
    let cfg = RunConfig {
        cold_max_tokens: 8192,
        ..base_cfg()
    };
    let (_gate, run) = run_case(cfg, "default64_8192");
    let ret = run.outcomes.get("R").unwrap();
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.done_batch, 816);
    let first_r = first_grant_for_pos(&run, 768, 803).expect("R first grant");
    assert_eq!(first_r.batch, 805);
    assert_eq!(first_r.seq, 10);
    assert_eq!(run.first_emit_after_hold.get(&first_r.seq), Some(&815));
    assert_eq!(
        run.first_emit_after_hold.get(&1),
        None,
        "real D275 failure: first_visible_batch(seq 1, >=804) is None; calendar expected Some(814)"
    );
    assert_eq!(run.outcomes.get("8").unwrap().kind, "deadline");
    assert_eq!(run.outcomes.get("8").unwrap().done_batch, 805);
    for i in 1..=7usize {
        let o = run.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "length");
        assert_eq!(o.tokens, 8192);
        assert_eq!(o.done_batch, 8996);
    }
    assert!(run.cancels.iter().any(|c| c.seq == 1 && c.batch == 804));
    println!(
        "D288 DECISION 8192-default: resume rejected (seq 1 -> 10), orphan_flush step=804, seq1 visible after 804=None, R seq10 first_visible=815 (calendar 814)"
    );
}

#[test]
fn d288_fixed_prefix_resume_control() {
    let cfg = RunConfig {
        max_batch_seqs: 8,
        fixed_prefix: true,
        ..base_cfg()
    };
    let (_gate, run) = run_case(cfg, "fixed_prefix_control");
    let ret = run.outcomes.get("R").unwrap();
    assert_eq!(ret.kind, "length");
    assert_eq!(ret.done_batch, 808, "resume restores calendar 808");
    let first = first_grant_for_pos(&run, 768, 803).expect("R first grant");
    assert_eq!(first.batch, 807);
    assert_eq!(first.seq, 1, "parked seq 1 resumed");
    assert_eq!(first.flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(run.first_emit_after_hold.get(&1), Some(&807));
    assert!(
        !run.cancels.iter().any(|c| c.seq == 1),
        "no orphan cancel when prefix hash matches"
    );
    println!(
        "D288 CONTROL fixed_prefix: resumed seq 1, no orphan cancel, R done=808, first_visible=807"
    );
}

#[test]
fn d288_negative_one_step_shift() {
    let cfg_803 = base_cfg();
    let (_g1, run_803) = run_case(cfg_803, "shift_803");
    assert_eq!(run_803.outcomes.get("8").unwrap().kind, "deadline");
    assert_eq!(run_803.outcomes.get("8").unwrap().done_batch, 805);

    let cfg_804 = RunConfig {
        hold_batch: 804,
        hold_cold_grants: 8,
        ..base_cfg()
    };
    let (_g2, run_804) = run_case(cfg_804, "shift_804");
    for i in 1..=8usize {
        let o = run_804.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "length", "one-step later arrival keeps cohort[{i}]");
        assert_eq!(o.tokens, 2);
        assert_eq!(o.done_batch, 807);
    }
    assert!(
        !run_804.outcomes.values().any(|o| o.kind == "deadline"),
        "one-step shift changes the refusal decision"
    );
    assert_eq!(run_804.outcomes.get("R").unwrap().done_batch, 817);
    println!(
        "D288 NEG one_step_shift: arrival 803 -> cohort[8] deadline done=805; arrival 804 -> all 8 length done=807, R done=817"
    );
}

#[test]
fn d288_8192_cancellation_default64() {
    let cfg = RunConfig {
        cold_max_tokens: 8192,
        cancel_returning: true,
        ..base_cfg()
    };
    let (_gate, run) = run_case(cfg, "8192_cancel_default64");
    let ret = run.outcomes.get("R").unwrap();
    assert_eq!(ret.kind, "cancel");
    assert_eq!(ret.done_batch, 803);
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(
            o.kind, "length",
            "cohort[{i}] survives 8192-token cancellation"
        );
        assert_eq!(o.tokens, 8192);
        assert_eq!(o.done_batch, 8996);
    }
    assert!(!run.outcomes.values().any(|o| o.kind == "deadline"));
    assert_eq!(run.batches, 8996);
    println!(
        "D288 8192_CANCEL default64: R cancel done=803; all 8 cohort length/8192 done=8996, no deadline"
    );
}

#[test]
fn d288_8192_cancellation_queued_capacity8() {
    let cfg = RunConfig {
        max_batch_seqs: 8,
        cold_max_tokens: 8192,
        cancel_at_step: Some(900),
        ..base_cfg()
    };
    let (_gate, run) = run_case(cfg, "8192_cancel_queued_capacity8");
    let ret = run.outcomes.get("R").unwrap();
    assert_eq!(ret.kind, "cancel");
    assert_eq!(ret.done_batch, 8996);
    for i in 1..=8usize {
        let o = run.outcomes.get(&format!("{i}")).unwrap();
        assert_eq!(o.kind, "length", "cohort[{i}] survives queued cancellation");
        assert_eq!(o.tokens, 8192);
        assert_eq!(o.done_batch, 8996);
    }
    assert!(!run.outcomes.values().any(|o| o.kind == "deadline"));
    assert!(!run.cancels.iter().any(|c| c.seq == 1));
    println!(
        "D288 8192_CANCEL queued_capacity8: R queued then cancel flag step=900, cancel done=8996; all 8 cohort length/8192 done=8996, no deadline"
    );
}
