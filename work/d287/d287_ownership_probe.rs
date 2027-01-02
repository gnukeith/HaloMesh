// D287 additive ownership/release probe for coordinator B.
// No production edit, no changes to D275 tests or assertions.
// Records exact MemoryBudget/PrefixCache counters across parked purge,
// per-owner purge returns, stale checkpoint cleanup/reuse, and closed/broken
// admission. No model/network/GPU; synchronous mock engine only.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use halomesh_control_plane::ffi::{
    Backend, BackendError, FfiBackend, FfiExtensions, FinishReason, HM_STEP_FLAG_EMIT,
    HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE, HM_STEP_KIND_PREFILL, HmStepBatch, HmTokenCb,
    HmTokenEvent, TokenSink, model_scope_id,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::{
    CHECKPOINT_BYTES, MemoryBudget, PAGE_PAYLOAD_BYTES, PAGE_TOKENS, PrefixCache, PrefixError,
};
use halomesh_control_plane::scheduler::{
    ACTIVE_SEQ_STATE_BYTES, Scheduler, SchedulerConfig, SchedulerError,
};
use halomesh_control_plane::session::{SessionKey, SessionRequest};

#[derive(Default)]
struct MockInner {
    batches: usize,
    staged: usize,
    emitted: HashMap<u32, u32>,
}

struct MockState {
    inner: Mutex<MockInner>,
}

impl Default for MockState {
    fn default() -> Self {
        Self {
            inner: Mutex::new(MockInner::default()),
        }
    }
}

struct NoopSink;

impl TokenSink for NoopSink {
    fn emit(&self, _seq_id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
        true
    }
}

unsafe extern "C" fn d287_stage(
    ctx: *mut c_void,
    _slot: u32,
    _data: *const u32,
    count: u32,
) -> i32 {
    // SAFETY: the test MockState outlives every synchronous staging call.
    let state = unsafe { &*(ctx as *const MockState) };
    if let Ok(mut inner) = state.inner.lock() {
        inner.staged = count as usize;
    }
    0
}

unsafe extern "C" fn d287_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: the test MockState and batch are live for this synchronous call.
    let state = unsafe { &*(ctx as *const MockState) };
    let b = unsafe { &*batch };
    let slots: Vec<_> = (0..b.n_slots as usize).map(|i| b.slots[i]).collect();
    let mut events: Vec<HmTokenEvent> = Vec::new();
    {
        let Ok(mut inner) = state.inner.lock() else {
            return -1;
        };
        inner.batches += 1;
        for (i, s) in slots.iter().enumerate() {
            match s.kind {
                HM_STEP_KIND_CANCEL => continue,
                HM_STEP_KIND_PREFILL => {
                    if (s.token_offset as usize + s.token_count as usize) > inner.staged.max(1) {
                        return -1;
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
    }
    for ev in events {
        // SAFETY: the event is live for the synchronous callback.
        if unsafe { cb(cb_ctx, &ev) } != 0 {
            return -1;
        }
    }
    0
}

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-d287-{label}-{}-{}",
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

fn probe_backend(state: &Arc<MockState>, max_batch_seqs: usize) -> Arc<dyn Backend> {
    let ctx = Arc::as_ptr(state) as *mut c_void;
    Arc::new(unsafe {
        FfiBackend::new(ctx, d287_step)
            .with_extensions(FfiExtensions {
                stage_prefill_tokens: Some(d287_stage),
                ..Default::default()
            })
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(max_batch_seqs)
            .with_solo_prefill_chunk(4096)
            .with_session_config(16, Duration::from_secs(60))
    })
}

fn probe_scheduler(
    keys: Arc<KeyStore>,
    budget: Arc<Mutex<MemoryBudget>>,
    backend: Arc<dyn Backend>,
) -> Scheduler {
    Scheduler::new(
        keys,
        budget,
        backend,
        SchedulerConfig {
            max_seqs: 256,
            prefill_chunk_cap: 16,
            tokenizer_fingerprint: [7u8; 32],
            ..Default::default()
        },
    )
}

#[test]
fn d287_parked_purge_and_checkpoint_cleanup_accounting() {
    let dir = temp_dir("park");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth9 = auth_for(&keys, 9);
    let state = Arc::new(MockState::default());
    let backend = probe_backend(&state, 64);
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let scheduler = probe_scheduler(keys.clone(), budget.clone(), backend);
    let model_id = model_scope_id("d287-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_key = SessionKey::new(9, model_id, tok_hash, [0xAB; 16]);
    let base: Vec<u32> = (0..764u32).map(|i| 7000 + i).collect();

    let turn1 = scheduler
        .submit_batch_with_session(
            &auth9,
            9,
            "d287-model",
            base,
            4,
            SessionRequest {
                key: session_key,
                park_on_finish: true,
            },
            &NoopSink,
        )
        .expect("turn1 submit");
    assert_eq!(turn1.finish_reason, FinishReason::Length);
    assert_eq!(turn1.output_tokens, 4);
    let t1_running = scheduler.running();
    let t1_kv = budget.lock().unwrap().kv_used();
    assert_eq!(t1_running, 1);
    assert_eq!(t1_kv, ACTIVE_SEQ_STATE_BYTES);

    for user in 20..28u32 {
        let auth = auth_for(&keys, user);
        let result = scheduler
            .submit_batch(
                &auth,
                user,
                "d287-model",
                tokens_for(user, 64),
                2,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &NoopSink,
            )
            .expect("cold cohort");
        assert_eq!(result.finish_reason, FinishReason::Length);
        assert_eq!(result.output_tokens, 2);
    }
    let cohort_running = scheduler.running();
    let cohort_kv = budget.lock().unwrap().kv_used();
    assert_eq!(cohort_running, 1);
    assert_eq!(cohort_kv, ACTIVE_SEQ_STATE_BYTES);

    let delta = CHECKPOINT_BYTES + 6 * PAGE_PAYLOAD_BYTES;
    assert_eq!(delta, 3_413_422);
    assert_eq!(768 / PAGE_TOKENS, 6);
    let cache = Arc::new(Mutex::new(PrefixCache::with_user_quota(
        budget.clone(),
        delta,
    )));
    let checkpoint_tokens: Vec<u32> = (0..768u32).map(|i| 7000 + i).collect();
    let cp = cache
        .lock()
        .unwrap()
        .insert_checkpoint(9, model_id, tok_hash, checkpoint_tokens)
        .expect("checkpoint");
    let kv_with_checkpoint = budget.lock().unwrap().kv_used();
    assert_eq!(kv_with_checkpoint, ACTIVE_SEQ_STATE_BYTES + delta);
    let cache_used_with_checkpoint = cache.lock().unwrap().user_used_bytes(9);
    let pages_with_checkpoint = cache.lock().unwrap().page_count();
    let ref_before = cache.lock().unwrap().checkpoint_refcount(cp);
    assert_eq!(cache_used_with_checkpoint, delta);
    assert_eq!(pages_with_checkpoint, 6);
    assert_eq!(ref_before, Some(0));

    let cold_purges: Vec<(u32, usize)> = (20..28u32)
        .chain(std::iter::once(30u32))
        .map(|user| (user, scheduler.purge_user(user)))
        .collect();
    assert!(cold_purges.iter().all(|(_, removed)| *removed == 0));
    let kv_after_cold_purges = budget.lock().unwrap().kv_used();
    assert_eq!(kv_after_cold_purges, ACTIVE_SEQ_STATE_BYTES + delta);

    let purge9 = scheduler.purge_user(9);
    assert_eq!(purge9, 1);
    let running_after_scheduler_purge = scheduler.running();
    let kv_after_scheduler_purge = budget.lock().unwrap().kv_used();
    let ref_at_measure = cache.lock().unwrap().checkpoint_refcount(cp);
    assert_eq!(running_after_scheduler_purge, 0);
    assert_eq!(kv_after_scheduler_purge, 3_413_422);
    assert_eq!(ref_at_measure, Some(0));

    let control_release = cache.lock().unwrap().release_checkpoint(9, cp);
    assert_eq!(control_release, Ok(false));
    let kv_after_control_release = budget.lock().unwrap().kv_used();
    assert_eq!(kv_after_control_release, 3_413_422);
    let cache_purged = cache.lock().unwrap().purge_user(9).expect("cache purge");
    assert_eq!(cache_purged, 1);
    let final_kv = budget.lock().unwrap().kv_used();
    let final_used = cache.lock().unwrap().user_used_bytes(9);
    let final_pages = cache.lock().unwrap().page_count();
    let final_checkpoints = cache.lock().unwrap().checkpoint_count();
    assert_eq!(final_kv, 0);
    assert_eq!(final_used, 0);
    assert_eq!(final_pages, 0);
    assert_eq!(final_checkpoints, 0);

    println!(
        "D287 parked_purge t1_running={} t1_kv={} cohort_running={} cohort_kv={} cp={} delta={} kv_with_checkpoint={} cache_used={} pages={} ref_before={:?} cold_purges={:?} kv_after_cold_purges={} purge9={} running_after_scheduler_purge={} kv_after_scheduler_purge={} ref_at_measure={:?} control_release={:?} kv_after_control_release={} cache_purged={} final_kv={} final_used={} final_pages={} final_checkpoints={}",
        t1_running,
        t1_kv,
        cohort_running,
        cohort_kv,
        cp,
        delta,
        kv_with_checkpoint,
        cache_used_with_checkpoint,
        pages_with_checkpoint,
        ref_before,
        cold_purges,
        kv_after_cold_purges,
        purge9,
        running_after_scheduler_purge,
        kv_after_scheduler_purge,
        ref_at_measure,
        control_release,
        kv_after_control_release,
        cache_purged,
        final_kv,
        final_used,
        final_pages,
        final_checkpoints
    );

    drop(scheduler);
    drop(cache);
    drop(keys);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d287_stale_checkpoint_purge_release_and_reuse() {
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let delta = CHECKPOINT_BYTES + 6 * PAGE_PAYLOAD_BYTES;
    let mut cache = PrefixCache::with_user_quota(budget.clone(), delta);
    let model_id = model_scope_id("d287-cp");
    let tok_hash = [7u8; 32];
    let tokens: Vec<u32> = (0..768u32).map(|i| 7000 + i).collect();
    let cp1 = cache
        .insert_checkpoint(9, model_id, tok_hash, tokens.clone())
        .expect("cp1");
    let hit = cache
        .acquire_prefix(9, model_id, tok_hash, &tokens)
        .expect("acquire")
        .expect("hit");
    assert_eq!(hit.checkpoint_id, cp1);
    assert_eq!(hit.matched_tokens, 768);
    let kv_held = budget.lock().unwrap().kv_used();
    assert_eq!(kv_held, delta);
    assert_eq!(cache.checkpoint_refcount(cp1), Some(1));

    let purge_while_held = cache.purge_user(9).expect("purge held");
    assert_eq!(purge_while_held, 0);
    let pending_held = cache.is_purge_pending(9);
    let ref_held = cache.checkpoint_refcount(cp1);
    let pages_held = cache.page_count();
    let kv_after_purge_held = budget.lock().unwrap().kv_used();
    let used_after_purge_held = cache.user_used_bytes(9);
    assert!(pending_held);
    assert_eq!(ref_held, Some(1));
    assert_eq!(pages_held, 6);
    assert_eq!(kv_after_purge_held, delta);
    assert_eq!(used_after_purge_held, delta);

    let released_pending = cache.release_checkpoint(9, cp1).expect("release pending");
    assert!(released_pending);
    let kv_after_release = budget.lock().unwrap().kv_used();
    let used_after_release = cache.user_used_bytes(9);
    let pages_after_release = cache.page_count();
    let before_reuse_checkpoints = cache.checkpoint_count();
    let pending_after_release = cache.is_purge_pending(9);
    let stale_release = cache.release_checkpoint(9, cp1);
    assert_eq!(kv_after_release, 0);
    assert_eq!(used_after_release, 0);
    assert_eq!(pages_after_release, 0);
    assert_eq!(before_reuse_checkpoints, 0);
    assert!(!pending_after_release);
    assert_eq!(stale_release, Err(PrefixError::PageNotFound));

    let cp2 = cache
        .insert_checkpoint(9, model_id, tok_hash, tokens.clone())
        .expect("reuse insert");
    assert_ne!(cp2, cp1);
    let _hit2 = cache
        .acquire_prefix(9, model_id, tok_hash, &tokens)
        .expect("reuse acquire")
        .expect("reuse hit");
    let reuse_release = cache.release_checkpoint(9, cp2).expect("reuse release");
    assert!(reuse_release);
    let kv_reuse_cached = budget.lock().unwrap().kv_used();
    assert_eq!(kv_reuse_cached, delta);
    let reuse_purge = cache.purge_user(9).expect("reuse purge");
    assert_eq!(reuse_purge, 1);
    let final_kv = budget.lock().unwrap().kv_used();
    assert_eq!(final_kv, 0);

    println!(
        "D287 stale_checkpoint kv_held={} purge_while_held={} pending_held={} ref_held={:?} pages_held={} kv_after_purge_held={} used_after_purge_held={} released_pending={} kv_after_release={} used_after_release={} pages_after_release={} before_reuse_checkpoints={} pending_after_release={} stale_release={:?} cp2={} kv_reuse_cached={} reuse_purge={} final_kv={}",
        kv_held,
        purge_while_held,
        pending_held,
        ref_held,
        pages_held,
        kv_after_purge_held,
        used_after_purge_held,
        released_pending,
        kv_after_release,
        used_after_release,
        pages_after_release,
        before_reuse_checkpoints,
        pending_after_release,
        stale_release,
        cp2,
        kv_reuse_cached,
        reuse_purge,
        final_kv
    );
}

#[test]
fn d287_closed_and_broken_admission_release_leases() {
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

    let dir = temp_dir("closed");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_closed = auth_for(&keys, 9);
    let closed_state = Arc::new(MockState::default());
    let closed_backend = probe_backend(&closed_state, 64);
    closed_backend.begin_shutdown();
    let closed_budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let closed_scheduler = probe_scheduler(keys.clone(), closed_budget.clone(), closed_backend);
    let closed_before_running = closed_scheduler.running();
    let closed_before_kv = closed_budget.lock().unwrap().kv_used();
    let closed_result = closed_scheduler.submit_batch(
        &auth_closed,
        9,
        "d287-closed",
        tokens_for(9, 16),
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &NoopSink,
    );
    assert!(matches!(
        closed_result,
        Err(SchedulerError::Backend(BackendError::Unavailable))
    ));
    let closed_after_running = closed_scheduler.running();
    let closed_after_kv = closed_budget.lock().unwrap().kv_used();
    let closed_batches = closed_state.inner.lock().unwrap().batches;
    assert_eq!(closed_before_running, 0);
    assert_eq!(closed_before_kv, 0);
    assert_eq!(closed_after_running, 0);
    assert_eq!(closed_after_kv, 0);
    assert_eq!(closed_batches, 0);
    drop(closed_scheduler);
    drop(keys);
    let _ = std::fs::remove_dir_all(&dir);

    let dir = temp_dir("broken");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let auth_broken = auth_for(&keys, 9);
    let fatal_state = Arc::new(Fatal {
        steps: AtomicUsize::new(0),
    });
    let fatal_ctx = Arc::as_ptr(&fatal_state) as *mut c_void;
    let broken_backend: Arc<dyn Backend> = Arc::new(unsafe {
        FfiBackend::new(fatal_ctx, fatal_step)
            .with_mixed_batch(true)
            .with_max_batch_seqs(8)
    });
    let broken_budget = Arc::new(Mutex::new(
        MemoryBudget::new(128 * 1024 * 1024, 2_000_000, 1_000_000).unwrap(),
    ));
    let broken_scheduler = probe_scheduler(keys.clone(), broken_budget.clone(), broken_backend);
    let broken_before_running = broken_scheduler.running();
    let broken_before_kv = broken_budget.lock().unwrap().kv_used();
    let first = broken_scheduler.submit_batch(
        &auth_broken,
        9,
        "d287-broken",
        tokens_for(9, 16),
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &NoopSink,
    );
    assert!(matches!(
        &first,
        Err(SchedulerError::Backend(BackendError::Rejected(_)))
    ));
    let broken_after_first_running = broken_scheduler.running();
    let broken_after_first_kv = broken_budget.lock().unwrap().kv_used();
    let broken_available = broken_scheduler.backend_available();
    let broken_steps_after_first = fatal_state.steps.load(Ordering::Relaxed);
    let second = broken_scheduler.submit_batch(
        &auth_broken,
        9,
        "d287-broken",
        tokens_for(9, 16),
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &NoopSink,
    );
    assert!(matches!(
        second,
        Err(SchedulerError::Backend(BackendError::Unavailable))
    ));
    let broken_after_second_running = broken_scheduler.running();
    let broken_after_second_kv = broken_budget.lock().unwrap().kv_used();
    let broken_steps_after_second = fatal_state.steps.load(Ordering::Relaxed);
    assert_eq!(broken_before_running, 0);
    assert_eq!(broken_before_kv, 0);
    assert_eq!(broken_after_first_running, 0);
    assert_eq!(broken_after_first_kv, 0);
    assert!(!broken_available);
    assert_eq!(broken_steps_after_first, 1);
    assert_eq!(broken_after_second_running, 0);
    assert_eq!(broken_after_second_kv, 0);
    assert_eq!(broken_steps_after_second, 1);

    println!(
        "D287 admission closed_before=({},{}) closed_after=({},{}) closed_batches={} broken_before=({},{}) broken_after_first=({},{}) broken_available={} broken_steps_first={} broken_after_second=({},{}) broken_steps_second={}",
        closed_before_running,
        closed_before_kv,
        closed_after_running,
        closed_after_kv,
        closed_batches,
        broken_before_running,
        broken_before_kv,
        broken_after_first_running,
        broken_after_first_kv,
        broken_available,
        broken_steps_after_first,
        broken_after_second_running,
        broken_after_second_kv,
        broken_steps_after_second
    );

    drop(broken_scheduler);
    drop(keys);
    let _ = std::fs::remove_dir_all(&dir);
}
