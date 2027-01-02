// D251 additive integration test for coordinator B compilation.
// Real Scheduler + FfiBackend + EngineWorker mock caller; no model/network/GPU.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use halomesh_control_plane::ffi::{
    BackendError, FfiBackend, FfiExtensions, FinishReason, HM_STEP_FLAG_EMIT,
    HM_STEP_FLAG_FIRST_PREFILL, HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE,
    HM_STEP_KIND_PREFILL, HmStepBatch, HmTokenCb, HmTokenEvent, PrefixAttach, SamplingParams,
    StringSink, TokenSink, model_scope_id,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::{
    CHECKPOINT_BYTES, MemoryBudget, PAGE_PAYLOAD_BYTES, PAGE_TOKENS, PrefixCache, PrefixError,
};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::session::{SessionKey, SessionRequest};

#[derive(Default)]
struct SinkLog {
    text: Mutex<String>,
    emits: Mutex<Vec<(u32, u32, u32)>>,
}

struct TestSink(Arc<SinkLog>);
impl TokenSink for TestSink {
    fn emit(&self, _seq_id: u32, text: &str, index: u32, flags: u32) -> bool {
        if !text.is_empty() {
            if let Ok(mut out) = self.0.text.lock() {
                out.push_str(text);
            }
        }
        if let Ok(mut log) = self.0.emits.lock() {
            log.push((index, flags, text.len() as u32));
        }
        true
    }
}

#[derive(Default)]
struct Inner {
    batches: usize,
    cohort_started: bool,
    cohort_calls: usize,
    cold_final_grants: usize,
    staged: usize,
    emitted: HashMap<u32, u32>,
    returning_first_pos: Option<u32>,
    returning_first_flags: Option<u8>,
    returning_rows: usize,
    cancel_seq1: usize,
}

#[derive(Default)]
struct Gate {
    inner: Mutex<Inner>,
    blocked: (Mutex<bool>, Condvar),
    release: (Mutex<bool>, Condvar),
    cancel_seen: (Mutex<bool>, Condvar),
    start_blocked: (Mutex<bool>, Condvar),
    start_release: (Mutex<bool>, Condvar),
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

unsafe extern "C" fn d251_stage(ctx: *mut c_void, _slot: u32, _data: *const u32, count: u32) -> i32 {
    let gate = unsafe { &*(ctx as *const Gate) };
    if let Ok(mut inner) = gate.inner.lock() {
        inner.staged = count as usize;
    }
    0
}

unsafe extern "C" fn d251_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    let gate = unsafe { &*(ctx as *const Gate) };
    let b = unsafe { &*batch };
    let slots: Vec<_> = (0..b.n_slots as usize).map(|i| b.slots[i]).collect();
    let mut events: Vec<HmTokenEvent> = Vec::new();
    let mut block_now = false;
    let mut block_start = false;
    {
        let Ok(mut inner) = gate.inner.lock() else { return -1 };
        inner.batches += 1;
        if inner.cohort_started {
            inner.cohort_calls += 1;
        }
        if !inner.cohort_started && inner.batches == 4 {
            block_start = true;
        }
        for (i, s) in slots.iter().enumerate() {
            if s.kind == HM_STEP_KIND_CANCEL {
                if s.seq_id == 1 {
                    inner.cancel_seq1 += 1;
                    if let Ok(mut seen) = gate.cancel_seen.0.lock() {
                        *seen = true;
                        gate.cancel_seen.1.notify_all();
                    }
                }
                continue;
            }
            if s.kind == HM_STEP_KIND_PREFILL {
                if (s.token_offset as usize + s.token_count as usize) > inner.staged.max(1) {
                    return -1;
                }
                if inner.cohort_started && s.seq_id != 1 && s.flags & HM_STEP_FLAG_EMIT != 0 {
                    inner.cold_final_grants += 1;
                }
                if inner.cohort_started && s.seq_id == 1 {
                    if inner.returning_first_pos.is_none() {
                        inner.returning_first_pos = Some(s.pos);
                        inner.returning_first_flags = Some(s.flags);
                    }
                    inner.returning_rows += u32::from(s.token_count) as usize;
                }
            }
            if s.flags & HM_STEP_FLAG_EMIT != 0 || s.kind == HM_STEP_KIND_DECODE {
                let index = inner.emitted.entry(s.seq_id).or_insert(0);
                let text = if s.seq_id == 1 { "VISIBLE" } else { "" };
                let token_id = if s.seq_id == 1 { 100 + *index } else { 1000 + s.seq_id };
                events.push(HmTokenEvent {
                    seq_id: s.seq_id,
                    token_id,
                    index: *index,
                    flags: 0,
                    step_id: b.step_id,
                    text: if text.is_empty() { std::ptr::null() } else { text.as_ptr() },
                    text_len: text.len() as u32,
                    slot_index: i as u32,
                });
                *index += 1;
            }
        }
        if inner.cohort_started && inner.cohort_calls == 799 && inner.cold_final_grants == 7 {
            block_now = true;
        }
    }
    for ev in events {
        if unsafe { cb(cb_ctx, &ev) } != 0 {
            return -1;
        }
    }
    if block_start {
        if let Ok(mut flag) = gate.start_blocked.0.lock() {
            *flag = true;
            gate.start_blocked.1.notify_all();
        }
        let Ok(mut released) = gate.start_release.0.lock() else { return -1 };
        while !*released {
            let Ok(next) = gate.start_release.1.wait(released) else { return -1 };
            released = next;
        }
    }
    if block_now {
        if let Ok(mut flag) = gate.blocked.0.lock() {
            *flag = true;
            gate.blocked.1.notify_all();
        }
        let Ok(mut released) = gate.release.0.lock() else { return -1 };
        while !*released {
            let Ok(next) = gate.release.1.wait(released) else { return -1 };
            released = next;
        }
    }
    0
}

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!("halomesh-d251-{label}-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn auth_for(keys: &Arc<KeyStore>, user: u32) -> AuthContext {
    let created = keys.add_key(Some(user), false, false).expect("key");
    keys.verify(&created.raw_key).expect("auth")
}

fn tokens_for(seq: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| 10_000 * seq + (i as u32 % 9_973)).collect()
}

fn run_case(cancel_returning: bool) {
    let dir = temp_dir(if cancel_returning { "cancel" } else { "attach" });
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_return = auth_for(&keys, 9);
    let mut cold_auths = Vec::new();
    for user in 20..28u32 {
        cold_auths.push(auth_for(&keys, user));
    }
    let reuse_auth = auth_for(&keys, 30);

    let gate = Arc::new(Gate::default());
    let ctx = Arc::as_ptr(&gate) as *mut c_void;
    let backend: Arc<dyn halomesh_control_plane::ffi::Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, d251_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d251_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(64)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, Duration::from_millis(250))
    });
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget.clone(),
        backend,
        SchedulerConfig {
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    ));

    // Prefix cache + quota/live-page accounting for the 768-token checkpoint.
    let model_id = model_scope_id("d251-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let delta = CHECKPOINT_BYTES + 6 * PAGE_PAYLOAD_BYTES;
    let cache = Arc::new(Mutex::new(PrefixCache::with_user_quota(budget.clone(), delta)));
    let quota_tokens: Vec<u32> = (0..768u32).map(|i| 5000 + i).collect();
    let cp8 = cache
        .lock()
        .unwrap()
        .insert_checkpoint(8, model_id, tok_hash, quota_tokens.clone())
        .expect("quota checkpoint");
    assert!(matches!(
        cache.lock().unwrap().insert_checkpoint(8, model_id, tok_hash, quota_tokens.iter().map(|t| t + 1).collect()),
        Err(PrefixError::QuotaExceeded)
    ));
    assert!(cache.lock().unwrap().acquire_prefix(10, model_id, tok_hash, &quota_tokens).unwrap().is_none());
    assert!(cache.lock().unwrap().acquire_prefix(8, model_id, tok_hash, &quota_tokens).unwrap().is_some());
    cache.lock().unwrap().release_checkpoint(8, cp8).unwrap();
    cache.lock().unwrap().purge_user(8).unwrap();
    // Turn 1: 764 prompt + 4 emitted -> parked session with total_len 768.
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);
    let base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();
    let mut checkpoint_tokens = base.clone();
    checkpoint_tokens.extend([100u32, 101, 102, 103]);
    assert_eq!(checkpoint_tokens.len(), 768);
    let cp = cache
        .lock()
        .unwrap()
        .insert_checkpoint(9, model_id, tok_hash, checkpoint_tokens.clone())
        .expect("checkpoint turn1");
    let hit = cache
        .lock()
        .unwrap()
        .acquire_prefix(9, model_id, tok_hash, &checkpoint_tokens)
        .unwrap()
        .expect("768 hit");
    assert_eq!(hit.matched_tokens, 768);
    assert_eq!(hit.page_ids.len(), 6);
    assert_eq!(cache.lock().unwrap().checkpoint_refcount(cp), Some(1));
    let turn2_prompt = {
        let mut v = checkpoint_tokens.clone();
        v.extend(8000..8000 + 164u32);
        v
    };
    assert_eq!(turn2_prompt.len(), 932);
    let sink1 = Arc::new(StringSink::default());
    let (tx1, rx1) = std::sync::mpsc::channel();
    scheduler
        .submit_async_with_prefix_hints(
            &auth_return,
            9,
            "d251-model",
            base.clone(),
            4,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            Vec::new(),
            Some(SessionRequest { key: session_key, park_on_finish: true }),
            None,
            Vec::new(),
            None,
            sink1,
            Box::new(move |result| {
                let _ = tx1.send(result);
            }),
        )
        .expect("turn1 submit");
    // Wait until the last turn1 call blocks, then queue all eight cold jobs
    // atomically before releasing the worker into the cohort.
    {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut flag = gate.start_blocked.0.lock().unwrap();
        while !*flag {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "turn1 did not reach final call");
            let (next, _) = gate.start_blocked.1.wait_timeout(flag, left).unwrap();
            flag = next;
        }
    }
    let mut cold_completions = Vec::new();
    for (i, auth) in cold_auths.iter().enumerate() {
        let (tx, rx) = std::sync::mpsc::channel();
        let sink = Arc::new(StringSink::default());
        scheduler
            .submit_async_with_prefix_hints(
                auth,
                20 + i as u32,
                "d251-model",
                tokens_for(20 + i as u32, 409_600),
                2,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                Vec::new(),
                None,
                sink,
                Box::new(move |result| {
                    let _ = tx.send(result);
                }),
            )
            .expect("cold submit");
        cold_completions.push(rx);
    }
    {
        let mut inner = gate.inner.lock().unwrap();
        inner.cohort_started = true;
    }
    {
        let mut released = gate.start_release.0.lock().unwrap();
        *released = true;
        gate.start_release.1.notify_all();
    }
    let r1 = rx1.recv_timeout(Duration::from_secs(20)).expect("turn1 done").expect("turn1 ok");
    assert_eq!(r1.finish_reason, FinishReason::Length);
    assert_eq!(r1.output_tokens, 4);

    // Wait until call 799 has been processed (7 held cold finals) and is blocked.
    {
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut flag = gate.blocked.0.lock().unwrap();
        while !*flag {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "cohort did not reach held call 799");
            let (next, _) = gate.blocked.1.wait_timeout(flag, left).unwrap();
            flag = next;
        }
    }
    {
        let inner = gate.inner.lock().unwrap();
        assert_eq!(inner.cohort_calls, 799);
        assert_eq!(inner.cold_final_grants, 7, "7 prior cold completions held");
    }

    // Returning 932-token / 768-attached tool stream at call 799.
    let cancel = Arc::new(AtomicBool::new(false));
    let returning_sink_log = Arc::new(SinkLog::default());
    let returning_sink = Arc::new(TestSink(returning_sink_log.clone()));
    let (tx_return, rx_return) = std::sync::mpsc::channel();
    let cache_for_done = cache.clone();
    let returning_result = scheduler.submit_async_with_prefix_hints(
        &auth_return,
        9,
        "d251-model",
        turn2_prompt.clone(),
        2,
        SamplingParams::default(),
        false,
        Some(PrefixAttach { matched_tokens: 768, page_ids: hit.page_ids.clone() }),
        None,
        cancel.clone(),
        Vec::new(),
        Some(SessionRequest { key: session_key, park_on_finish: true }),
        None,
        Vec::new(),
        None,
        returning_sink,
        Box::new(move |result| {
            let _ = cache_for_done.lock().unwrap().release_checkpoint(9, cp);
            let _ = tx_return.send(result);
        }),
    );
    assert!(returning_result.is_ok(), "returning submit");
    if cancel_returning {
        cancel.store(true, Ordering::Release);
    }
    {
        let mut released = gate.release.0.lock().unwrap();
        *released = true;
        gate.release.1.notify_all();
    }
    let result = rx_return
        .recv_timeout(Duration::from_secs(20))
        .expect("returning completion");
    if cancel_returning {
        assert!(matches!(result, Err(BackendError::Cancelled)), "cancelled returning");
    } else {
        let out = result.expect("returning ok");
        assert_eq!(out.finish_reason, FinishReason::Length);
        assert_eq!(out.output_tokens, 2);
        let text = returning_sink_log.text.lock().unwrap().clone();
        assert!(!text.is_empty(), "first visible text delivered");
        let emits = returning_sink_log.emits.lock().unwrap().clone();
        assert!(!emits.is_empty() && emits[0].2 > 0, "visible chunk before completion");
        let inner = gate.inner.lock().unwrap();
        assert_eq!(inner.returning_first_pos, Some(768), "resume at attached prefix");
        assert_eq!(inner.returning_first_flags.unwrap() & HM_STEP_FLAG_FIRST_PREFILL, 0,
                   "no restart/FIRST_PREFILL");
        assert_eq!(inner.returning_rows, 164, "only 164 new rows staged");
    }
    // Cold outcomes: attach at 799 denies seq8 deadline; cancel keeps all 8.
    let mut cold_ok = 0;
    let mut cold_deadline = 0;
    let mut cold_cancel = 0;
    for rx in cold_completions {
        let outcome = rx.recv_timeout(Duration::from_secs(20)).expect("cold done");
        match outcome {
            Ok(v) if v.finish_reason == FinishReason::Length => cold_ok += 1,
            Err(BackendError::Rejected(ref why))
                if why == "mixed prefill cannot meet decode or progress deadline" => cold_deadline += 1,
            Err(BackendError::Cancelled) => cold_cancel += 1,
            other => panic!("unexpected cold outcome {other:?}"),
        }
    }
    if cancel_returning {
        assert_eq!(cold_ok, 8, "cancel variant keeps all existing sessions");
        assert_eq!(cold_deadline, 0);
    } else {
        assert_eq!(cold_ok, 7, "attach variant charges seq8 denial");
        assert_eq!(cold_deadline, 1, "existing seq8 denied by non-cold release");
    }
    assert_eq!(cold_cancel, 0);

    // Prefix checkpoint lease released exactly once by completion.
    assert_eq!(cache.lock().unwrap().checkpoint_refcount(cp), Some(0));
    assert_eq!(cache.lock().unwrap().page_count(), 6, "live pages accounted");
    // Expire parked state (TTL 1 ms), observe orphan cancel for seq_id 1, then reuse slot.
    {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut seen = gate.cancel_seen.0.lock().unwrap();
        while !*seen {
            let left = deadline.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "parked expiry orphan cancel not observed");
            let (next, _) = gate.cancel_seen.1.wait_timeout(seen, left).unwrap();
            seen = next;
        }
    }
    assert!(scheduler.running() == 0, "all admission leases released after expiry");
    // Reuse the admission slot with a fresh request.
    let sink_reuse = Arc::new(StringSink::default());
    let reused = scheduler
        .submit_batch(
            &reuse_auth,
            30,
            "d251-model",
            tokens_for(30, 16),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            sink_reuse.as_ref(),
        )
        .expect("slot reuse");
    assert_eq!(reused.finish_reason, FinishReason::Length);
    assert_eq!(scheduler.running(), 0);
    // Early-return / double release control on the live checkpoint.
    assert!(cache.lock().unwrap().acquire_prefix(9, model_id, tok_hash, &checkpoint_tokens)
        .unwrap().is_some());
    assert!(cache.lock().unwrap().release_checkpoint(9, cp).unwrap());
    assert!(!cache.lock().unwrap().release_checkpoint(9, cp).unwrap());
    // Reclaim checkpoint pages after last lease; budget and page accounting zero.
    cache.lock().unwrap().purge_user(9).expect("purge");
    assert_eq!(cache.lock().unwrap().page_count(), 0);
    assert_eq!(cache.lock().unwrap().user_used_bytes(9), 0);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d251_attach_held_799_prefix_lease_expire_reuse() {
    run_case(false);
}

#[test]
fn d251_cancel_held_799_prefix_lease_expire_reuse() {
    run_case(true);
}
