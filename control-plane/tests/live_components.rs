mod common;

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use common::{temp_dir, tokenizer as test_tokenizer};
use halomesh_control_plane::ffi::{
    ArmorCall, ArmorGuard, ArmorJob, ArmorVerdict, AudioBackend, AudioError, Backend, BackendError,
    DEFAULT_MAX_BATCH_SEQS, DEFAULT_MIXED_PREFILL_CHUNK, FfiBackend, FfiExtensions, FinishReason,
    HM_BATCH_FLAG_PREFILL_RING, HM_DRAFT_SOURCE_SUFFIX, HM_DRAFT_SOURCE_TEMPLATE,
    HM_ENGINE_ABI_VERSION, HM_LIVE_PREFIX_GRANULARITY, HM_MIXED_PREFILL_CHUNK_MAX,
    HM_PREFILL_RING_CHUNK_SOLO, HM_PREFILL_RING_SLOT, HM_STEP_FLAG_EMIT,
    HM_STEP_FLAG_FIRST_PREFILL, HM_STEP_FLAG_LAST_CHUNK, HM_STEP_INLINE_TOKENS,
    HM_STEP_KIND_CANCEL, HM_STEP_KIND_DECODE, HM_STEP_KIND_PREFILL,
    HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS, HM_STEP_MAX_SLOTS, HM_TOKEN_FLAG_FINAL, HmRuntimeImage,
    HmRuntimeSampleParams, HmStepBatch, HmTokenCb, HmTokenEvent, ImageRecord, LiveArmorConfig,
    LiveArmorGuard, LiveAudioBackend, LiveAudioConfig, PrefixAttach, SamplingParams, StringSink,
    TokenSink, UnavailableArmor, UnavailableAudio, model_scope_id,
};
use halomesh_control_plane::http::{AppConfig, build_router};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::{
    BudgetError, IMAGE_TOKEN_ID, MemoryBudget, NEMO_KV_PAGE_BYTES, NEMO_SEQ_STATE_BYTES,
};
use halomesh_control_plane::scheduler::{
    ACTIVE_SEQ_STATE_BYTES, DEFAULT_MAX_SEQS, DEFAULT_SUFFIX_MAX_K, MAX_SUFFIX_K,
    MAX_VERIFY_TOKENS_PER_BATCH, Scheduler, SchedulerCompletion, SchedulerConfig, SchedulerError,
    active_seq_state_bytes,
};
use halomesh_control_plane::session::{SessionKey, SessionRequest};
use halomesh_control_plane::speculation::SpecScope;
use halomesh_control_plane::template::DsmlTemplatePlan;
use halomesh_control_plane::tokenizer::ModelArch;
use halomesh_control_plane::wire::ChatRequest;

struct ScriptedToken {
    token_id: u32,
    text: &'static str,
    flags: u32,
}

#[derive(Clone, Debug)]
struct SampleRecord {
    seq_id: u32,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    seed: u64,
    max_tokens: u32,
    eos_token_id: u32,
    flags: u32,
}

#[derive(Debug, Clone)]
struct RecordedStep {
    step_id: u64,
    kind: u8,
    pos: u32,
    token_count: u16,
    slot_flags: u8,
    n_inline_tokens: u32,
    inline_tokens: Vec<u32>,
    batch_flags: u16,
    token_ring_slot: u32,
    token_ring_offset: u32,
    token_ring_count: u32,
}

struct CapturedImage {
    seq_id: u32,
    image_index: u32,
    media_type: String,
    bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct AttachCall {
    seq_id: u32,
    scope_hash: u64,
    token_count: u32,
    matched: u32,
}

struct MockEngine {
    steps: Mutex<Vec<RecordedStep>>,
    staged: Mutex<Vec<(u32, Vec<u32>)>>,
    images: Mutex<Vec<CapturedImage>>,
    sampling: Mutex<Option<SampleRecord>>,
    order: Mutex<Vec<&'static str>>,
    tokens: Mutex<VecDeque<ScriptedToken>>,
    emitted: Mutex<u32>,
    decode_seen: Mutex<u32>,
    cancel: Option<Arc<AtomicBool>>,
    cancel_after_decode: u32,
    attach_calls: Mutex<Vec<AttachCall>>,
    known_prefixes: Mutex<HashMap<u64, Vec<u32>>>,
    attach_override: Mutex<Option<u32>>,
}

impl MockEngine {
    fn new(
        script: Vec<ScriptedToken>,
        cancel: Option<Arc<AtomicBool>>,
        cancel_after_decode: u32,
    ) -> Self {
        Self {
            steps: Mutex::new(Vec::new()),
            staged: Mutex::new(Vec::new()),
            images: Mutex::new(Vec::new()),
            sampling: Mutex::new(None),
            order: Mutex::new(Vec::new()),
            tokens: Mutex::new(VecDeque::from(script)),
            emitted: Mutex::new(0),
            decode_seen: Mutex::new(0),
            cancel,
            cancel_after_decode,
            attach_calls: Mutex::new(Vec::new()),
            known_prefixes: Mutex::new(HashMap::new()),
            attach_override: Mutex::new(None),
        }
    }

    fn force_attach_matched(&self, matched: u32) {
        *self.attach_override.lock().expect("attach_override") = Some(matched);
    }

    fn emit_next(&self, seq_id: u32, step_id: u64, cb: HmTokenCb, cb_ctx: *mut c_void) -> i32 {
        let Some(token) = self.tokens.lock().expect("tokens").pop_front() else {
            return 0;
        };
        let index = {
            let mut emitted = self.emitted.lock().expect("emitted");
            let index = *emitted;
            *emitted += 1;
            index
        };
        let event = HmTokenEvent {
            seq_id,
            token_id: token.token_id,
            index,
            flags: token.flags,
            step_id,
            text: token.text.as_ptr(),
            text_len: token.text.len() as u32,
            slot_index: 0,
        };
        // SAFETY: `cb` and `cb_ctx` were supplied by `FfiBackend` for this step
        // and `token.text` is a static string.
        if unsafe { cb(cb_ctx, &event) } != 0 {
            return -2;
        }
        0
    }
}

unsafe extern "C" fn mock_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: `ctx` is a live `MockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const MockEngine) };
    // SAFETY: engine ABI guarantees a live batch pointer for the call.
    let batch = unsafe { &*batch };
    assert_eq!(batch.abi_version, HM_ENGINE_ABI_VERSION);
    assert_eq!(batch.world_size, 3);
    assert_eq!(batch.n_slots, 1);
    let slot = &batch.slots[0];
    let inline_count = (batch.n_inline_tokens as usize).min(HM_STEP_INLINE_TOKENS);
    engine.steps.lock().expect("steps").push(RecordedStep {
        step_id: batch.step_id,
        kind: slot.kind,
        pos: slot.pos,
        token_count: slot.token_count,
        slot_flags: slot.flags,
        n_inline_tokens: batch.n_inline_tokens,
        inline_tokens: batch.inline_tokens[..inline_count].to_vec(),
        batch_flags: batch.flags,
        token_ring_slot: batch.token_ring_slot,
        token_ring_offset: batch.token_ring_offset,
        token_ring_count: batch.token_ring_count,
    });
    match slot.kind {
        HM_STEP_KIND_PREFILL => {
            engine.order.lock().expect("order").push("prefill");
            if slot.flags & HM_STEP_FLAG_LAST_CHUNK != 0 && slot.flags & HM_STEP_FLAG_EMIT != 0 {
                return engine.emit_next(slot.seq_id, batch.step_id, cb, cb_ctx);
            }
        }
        HM_STEP_KIND_DECODE => {
            engine.order.lock().expect("order").push("decode");
            let status = engine.emit_next(slot.seq_id, batch.step_id, cb, cb_ctx);
            if status != 0 {
                return status;
            }
            let mut seen = engine.decode_seen.lock().expect("decode_seen");
            *seen += 1;
            if engine.cancel_after_decode > 0
                && *seen >= engine.cancel_after_decode
                && let Some(cancel) = &engine.cancel
            {
                cancel.store(true, Ordering::Release);
            }
        }
        HM_STEP_KIND_CANCEL => {
            engine.order.lock().expect("order").push("cancel");
            *engine.emitted.lock().expect("emitted") = 0;
        }
        other => panic!("unexpected step kind {other}"),
    }
    0
}

unsafe extern "C" fn mock_stage(
    ctx: *mut c_void,
    ring_slot: u32,
    tokens: *const u32,
    count: u32,
) -> i32 {
    // SAFETY: `ctx` is a live `MockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const MockEngine) };
    if tokens.is_null() || count == 0 {
        return -1;
    }
    // SAFETY: engine passes `count` readable tokens for this call.
    let slice = unsafe { std::slice::from_raw_parts(tokens, count as usize) };
    engine
        .staged
        .lock()
        .expect("staged")
        .push((ring_slot, slice.to_vec()));
    0
}

unsafe extern "C" fn mock_set_images(
    ctx: *mut c_void,
    seq_id: u32,
    images: *const HmRuntimeImage,
    n_images: u32,
) -> i32 {
    // SAFETY: `ctx` is a live `MockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const MockEngine) };
    engine.order.lock().expect("order").push("images");
    let records: &[HmRuntimeImage] = if n_images == 0 {
        &[]
    } else if images.is_null() {
        return -1;
    } else {
        // SAFETY: engine passes `n_images` readable records for this call.
        unsafe { std::slice::from_raw_parts(images, n_images as usize) }
    };
    let mut captured = Vec::with_capacity(records.len());
    for image in records {
        if image.seq_id != seq_id || image.bytes.is_null() || image.media_type.is_null() {
            return -1;
        }
        // SAFETY: engine guarantees `bytes[..byte_len]` and a NUL-terminated media type.
        let bytes = unsafe { std::slice::from_raw_parts(image.bytes, image.byte_len as usize) };
        // SAFETY: media_type is NUL-terminated per the runtime image ABI.
        let media_type = unsafe { CStr::from_ptr(image.media_type) }
            .to_string_lossy()
            .into_owned();
        captured.push(CapturedImage {
            seq_id: image.seq_id,
            image_index: image.image_index,
            media_type,
            bytes: bytes.to_vec(),
        });
    }
    engine.images.lock().expect("images").extend(captured);
    0
}

unsafe extern "C" fn mock_sampling(ctx: *mut c_void, params: *const HmRuntimeSampleParams) -> i32 {
    // SAFETY: `ctx` is a live `MockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const MockEngine) };
    if params.is_null() {
        return -1;
    }
    // SAFETY: engine passes a readable params struct for this call.
    let params = unsafe { &*params };
    engine.order.lock().expect("order").push("sampling");
    *engine.sampling.lock().expect("sampling") = Some(SampleRecord {
        seq_id: params.seq_id,
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        seed: params.seed,
        max_tokens: params.max_tokens,
        eos_token_id: params.eos_token_id,
        flags: params.flags,
    });
    0
}

unsafe extern "C" fn mock_attach(
    ctx: *mut c_void,
    seq_id: u32,
    scope_hash: u64,
    tokens: *const u32,
    token_count: u32,
    out_matched: *mut u32,
) -> i32 {
    // SAFETY: `ctx` is a live `MockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const MockEngine) };
    if tokens.is_null() || out_matched.is_null() || token_count == 0 {
        return -1;
    }
    // SAFETY: engine passes `token_count` readable tokens for this call.
    let slice = unsafe { std::slice::from_raw_parts(tokens, token_count as usize) };
    if let Some(forced) = *engine.attach_override.lock().expect("attach_override") {
        engine
            .attach_calls
            .lock()
            .expect("attach_calls")
            .push(AttachCall {
                seq_id,
                scope_hash,
                token_count,
                matched: forced,
            });
        // SAFETY: `out_matched` is a valid out slot provided by the caller.
        unsafe { *out_matched = forced };
        return 0;
    }
    let mut known = engine.known_prefixes.lock().expect("known_prefixes");
    let matched = match known.get(&scope_hash) {
        Some(previous) => {
            let common = previous
                .iter()
                .zip(slice)
                .take_while(|(left, right)| left == right)
                .count();
            let capped = common.min(slice.len().saturating_sub(1));
            let granularity = HM_LIVE_PREFIX_GRANULARITY as usize;
            ((capped / granularity) * granularity) as u32
        }
        None => 0,
    };
    known.insert(scope_hash, slice.to_vec());
    drop(known);
    engine
        .attach_calls
        .lock()
        .expect("attach_calls")
        .push(AttachCall {
            seq_id,
            scope_hash,
            token_count,
            matched,
        });
    // SAFETY: `out_matched` is a valid out slot provided by the caller.
    unsafe { *out_matched = matched };
    0
}

fn mock_backend(engine: &MockEngine, ext: FfiExtensions) -> Arc<dyn Backend> {
    let ctx = engine as *const MockEngine as *mut c_void;
    // SAFETY: the caller keeps `engine` alive until the backend is dropped; the
    // mock callbacks never unwind and only touch `MockEngine` fields.
    let backend = unsafe { FfiBackend::new(ctx, mock_step).with_extensions(ext) };
    Arc::new(backend)
}

fn scheduler_with_users(
    backend: Arc<dyn Backend>,
    users: &[u32],
) -> (PathBuf, Vec<AuthContext>, Arc<Scheduler>) {
    scheduler_with_budget(
        backend,
        users,
        512 * 1024 * 1024,
        SchedulerConfig::default(),
    )
}

fn scheduler_with_budget(
    backend: Arc<dyn Backend>,
    users: &[u32],
    node_budget: u64,
    config: SchedulerConfig,
) -> (PathBuf, Vec<AuthContext>, Arc<Scheduler>) {
    let dir = temp_dir("live-ffi");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let auths = users
        .iter()
        .map(|&user_id| {
            let created = keys.add_key(Some(user_id), false, false).expect("key");
            keys.verify(&created.raw_key).expect("auth")
        })
        .collect();
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(node_budget, 500_000, 100_000).expect("budget"),
    ));
    let scheduler = Arc::new(Scheduler::new(keys, budget, backend, config));
    (dir, auths, scheduler)
}

fn scheduler_for(backend: Arc<dyn Backend>) -> (PathBuf, AuthContext, Arc<Scheduler>) {
    let (dir, mut auths, scheduler) = scheduler_with_users(backend, &[7]);
    (dir, auths.remove(0), scheduler)
}

fn nemo_backend(engine: &BatchMockEngine, ext: FfiExtensions) -> Arc<dyn Backend> {
    let ctx = engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the test keeps `engine` alive until the backend is dropped.
    Arc::new(
        unsafe { FfiBackend::new(ctx, batch_mock_step) }
            .with_extensions(ext)
            .with_model_arch(ModelArch::NemoChonk),
    )
}

fn nemo_scheduler_with_pool(
    backend: Arc<dyn Backend>,
    users: &[u32],
    pool_pages: u64,
    sequence_slots: u64,
) -> (
    PathBuf,
    Vec<AuthContext>,
    Arc<Scheduler>,
    Arc<Mutex<MemoryBudget>>,
) {
    let dir = temp_dir("nemo-pages");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let auths = users
        .iter()
        .map(|&user_id| {
            let created = keys.add_key(Some(user_id), false, false).expect("key");
            keys.verify(&created.raw_key).expect("auth")
        })
        .collect();
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(
            500_000 + 100_000 + sequence_slots * NEMO_SEQ_STATE_BYTES,
            500_000,
            100_000,
        )
        .expect("budget"),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys,
        budget.clone(),
        backend,
        SchedulerConfig {
            model_arch: ModelArch::NemoChonk,
            native_kv_pool_bytes: NEMO_KV_PAGE_BYTES * pool_pages,
            ..SchedulerConfig::default()
        },
    ));
    (dir, auths, scheduler, budget)
}

fn repo_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(relative)
}

#[test]
fn ffi_ring_prefill_decode_sampling_and_eos() {
    let cancel = Arc::new(AtomicBool::new(false));
    let engine = MockEngine::new(
        vec![
            ScriptedToken {
                token_id: 100,
                text: "H",
                flags: 1,
            },
            ScriptedToken {
                token_id: 101,
                text: "i",
                flags: 1,
            },
            ScriptedToken {
                token_id: 102,
                text: "!",
                flags: 3,
            },
        ],
        Some(cancel.clone()),
        0,
    );
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: Some(mock_set_images),
        set_seq_sampling: Some(mock_sampling),
        attach_prefix: None,
        seed_drafts: None,
        set_text_mode: None,
    };
    let backend = mock_backend(&engine, ext);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let prompt: Vec<u32> = (0..4172u32).collect();
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch_with_images(
            &auth,
            7,
            "deepseek-v4.1-flash-1214",
            prompt.clone(),
            16,
            SamplingParams {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 40,
            },
            false,
            None,
            Some(12345),
            cancel,
            Vec::new(),
            &sink,
        )
        .expect("ffi batch");
    assert_eq!(result.output_tokens, 3);
    assert_eq!(result.input_tokens, 4172);
    assert_eq!(result.finish_reason, FinishReason::Stop);
    assert_eq!(sink.text.lock().expect("text").as_str(), "Hi!");
    assert_eq!(sink.tokens.load(Ordering::Relaxed), 3);

    let staged = engine.staged.lock().expect("staged");
    assert_eq!(staged.len(), 2);
    assert_eq!(
        staged
            .iter()
            .map(|(_, tokens)| tokens.len())
            .collect::<Vec<_>>(),
        vec![4096, 76]
    );
    assert!(staged.iter().all(|(slot, _)| *slot == HM_PREFILL_RING_SLOT));
    let mut flattened = Vec::new();
    for (_, tokens) in staged.iter() {
        flattened.extend_from_slice(tokens);
    }
    assert_eq!(flattened, prompt);

    let steps = engine.steps.lock().expect("steps");
    assert_eq!(steps.len(), 5);
    for (index, step) in steps.iter().take(2).enumerate() {
        assert_eq!(step.kind, HM_STEP_KIND_PREFILL);
        assert_eq!(
            step.batch_flags & HM_BATCH_FLAG_PREFILL_RING,
            HM_BATCH_FLAG_PREFILL_RING
        );
        assert_eq!(step.token_ring_count, [4096, 76][index]);
        assert_eq!(step.token_ring_offset, 0);
        assert_eq!(step.token_ring_slot, HM_PREFILL_RING_SLOT);
        assert_eq!(step.n_inline_tokens, 0);
        assert_eq!(step.pos, [0, 4096][index]);
        assert_eq!(step.token_count, [4096, 76][index] as u16);
    }
    assert_eq!(
        steps[0].slot_flags & HM_STEP_FLAG_FIRST_PREFILL,
        HM_STEP_FLAG_FIRST_PREFILL
    );
    assert_eq!(
        steps[1].slot_flags & (HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT),
        HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT
    );
    assert_eq!(steps[2].kind, HM_STEP_KIND_DECODE);
    assert_eq!(steps[2].n_inline_tokens, 1);
    assert_eq!(steps[2].inline_tokens, vec![100]);
    assert_eq!(steps[2].pos, 4172);
    assert_eq!(steps[2].token_count, 1);
    assert_eq!(steps[2].slot_flags, HM_STEP_FLAG_EMIT);
    assert_eq!(steps[3].kind, HM_STEP_KIND_DECODE);
    assert_eq!(steps[3].inline_tokens, vec![101]);
    assert_eq!(steps[3].pos, 4173);
    assert_eq!(steps[3].step_id, steps[2].step_id + 1);
    assert_eq!(steps[4].kind, HM_STEP_KIND_CANCEL);
    assert_eq!(steps[4].step_id, steps[3].step_id + 1);

    let sampling = engine
        .sampling
        .lock()
        .expect("sampling")
        .as_ref()
        .expect("called")
        .clone();
    assert_eq!(sampling.seq_id, 1);
    assert!((sampling.temperature - 0.7).abs() < 1e-6);
    assert!((sampling.top_p - 0.9).abs() < 1e-6);
    assert_eq!(sampling.top_k, 40);
    assert_eq!(sampling.seed, 12345);
    assert_eq!(sampling.max_tokens, 16);
    assert_eq!(sampling.eos_token_id, 0);
    assert_eq!(sampling.flags, 0);
    assert!(engine.images.lock().expect("images").is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_inline_prefill_fallback_chunks_and_stops_on_final() {
    let cancel = Arc::new(AtomicBool::new(false));
    let engine = MockEngine::new(
        vec![ScriptedToken {
            token_id: 9,
            text: "ok",
            flags: 3,
        }],
        Some(cancel.clone()),
        0,
    );
    let backend = mock_backend(&engine, FfiExtensions::default());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch(
            &auth,
            7,
            "deepseek-v4.1-flash-1214",
            (0..300u32).collect(),
            4,
            false,
            None,
            None,
            cancel,
            &sink,
        )
        .expect("ffi batch");
    assert_eq!(result.output_tokens, 1);
    assert_eq!(result.finish_reason, FinishReason::Stop);
    assert_eq!(sink.text.lock().expect("text").as_str(), "ok");

    let steps = engine.steps.lock().expect("steps");
    assert_eq!(steps.len(), 3);
    assert!(
        steps
            .iter()
            .take(2)
            .all(|step| step.kind == HM_STEP_KIND_PREFILL)
    );
    assert_eq!(steps[2].kind, HM_STEP_KIND_CANCEL);
    assert!(
        steps
            .iter()
            .take(2)
            .all(|step| step.batch_flags & HM_BATCH_FLAG_PREFILL_RING == 0)
    );
    assert_eq!(
        steps
            .iter()
            .take(2)
            .map(|step| step.n_inline_tokens)
            .collect::<Vec<_>>(),
        vec![256, 44]
    );
    assert_eq!(
        steps
            .iter()
            .take(2)
            .map(|step| u32::from(step.token_count))
            .collect::<Vec<_>>(),
        vec![256, 44]
    );
    assert!(engine.staged.lock().expect("staged").is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_decode_stops_at_max_tokens_with_length() {
    let cancel = Arc::new(AtomicBool::new(false));
    let engine = MockEngine::new(
        vec![
            ScriptedToken {
                token_id: 1,
                text: "H",
                flags: 1,
            },
            ScriptedToken {
                token_id: 2,
                text: "a",
                flags: 1,
            },
            ScriptedToken {
                token_id: 3,
                text: "b",
                flags: 1,
            },
            ScriptedToken {
                token_id: 4,
                text: "unused",
                flags: 3,
            },
        ],
        Some(cancel.clone()),
        0,
    );
    let backend = mock_backend(&engine, FfiExtensions::default());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch(
            &auth,
            7,
            "deepseek-v4.1-flash-1214",
            vec![10, 11, 12, 13, 14, 15, 16, 17],
            3,
            false,
            None,
            None,
            cancel,
            &sink,
        )
        .expect("ffi batch");
    assert_eq!(result.output_tokens, 3);
    assert_eq!(result.finish_reason, FinishReason::Length);
    assert_eq!(sink.text.lock().expect("text").as_str(), "Hab");
    let steps = engine.steps.lock().expect("steps");
    assert_eq!(steps.len(), 4);
    assert_eq!(steps[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(steps[1].kind, HM_STEP_KIND_DECODE);
    assert_eq!(steps[2].kind, HM_STEP_KIND_DECODE);
    assert_eq!(steps[3].kind, HM_STEP_KIND_CANCEL);
    assert_eq!(steps[1].inline_tokens, vec![1]);
    assert_eq!(steps[2].inline_tokens, vec![2]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_cancel_releases_kv_with_cancel_step() {
    let cancel = Arc::new(AtomicBool::new(false));
    let engine = MockEngine::new(
        vec![
            ScriptedToken {
                token_id: 1,
                text: "a",
                flags: 1,
            },
            ScriptedToken {
                token_id: 2,
                text: "b",
                flags: 1,
            },
        ],
        Some(cancel.clone()),
        1,
    );
    let backend = mock_backend(&engine, FfiExtensions::default());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let sink = StringSink::default();
    let result = scheduler.submit_batch(
        &auth,
        7,
        "deepseek-v4.1-flash-1214",
        vec![1, 2, 3, 4],
        16,
        false,
        None,
        None,
        cancel,
        &sink,
    );
    assert!(matches!(
        result,
        Err(SchedulerError::Backend(BackendError::Cancelled))
    ));
    let steps = engine.steps.lock().expect("steps");
    assert_eq!(steps.len(), 3);
    assert_eq!(steps[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(steps[1].kind, HM_STEP_KIND_DECODE);
    assert_eq!(steps[2].kind, HM_STEP_KIND_CANCEL);
    assert_eq!(steps[2].pos, 5);
    assert_eq!(steps[2].step_id, 3);
    assert_eq!(scheduler.running(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_preset_cancel_never_touches_engine() {
    let cancel = Arc::new(AtomicBool::new(true));
    let engine = MockEngine::new(Vec::new(), Some(cancel.clone()), 0);
    let backend = mock_backend(&engine, FfiExtensions::default());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let sink = StringSink::default();
    let result = scheduler.submit_batch(
        &auth,
        7,
        "deepseek-v4.1-flash-1214",
        vec![1, 2, 3, 4],
        16,
        false,
        None,
        None,
        cancel,
        &sink,
    );
    assert!(matches!(
        result,
        Err(SchedulerError::Backend(BackendError::Cancelled))
    ));
    assert!(engine.steps.lock().expect("steps").is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_vision_images_are_passed_before_prefill_and_rejected_without_abi() {
    let cancel = Arc::new(AtomicBool::new(false));
    let engine = MockEngine::new(
        vec![ScriptedToken {
            token_id: 5,
            text: "v",
            flags: 3,
        }],
        Some(cancel.clone()),
        0,
    );
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: Some(mock_set_images),
        set_seq_sampling: Some(mock_sampling),
        attach_prefix: None,
        seed_drafts: None,
        set_text_mode: None,
    };
    let backend = mock_backend(&engine, ext);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let images = vec![ImageRecord {
        digest: [9; 32],
        media_type: "image/png".to_owned(),
        data: vec![0x89, b'P', b'N', b'G'],
        detail: Some("high".to_owned()),
    }];
    let sink = StringSink::default();
    scheduler
        .submit_batch_with_images(
            &auth,
            7,
            "deepseek-v4.1-flash-1214",
            vec![1, 2, 3, 4],
            8,
            SamplingParams::default(),
            false,
            None,
            None,
            cancel.clone(),
            images,
            &sink,
        )
        .expect("vision batch");
    assert_eq!(sink.text.lock().expect("text").as_str(), "v");
    let captured = engine.images.lock().expect("images");
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].seq_id, 1);
    assert_eq!(captured[0].image_index, 0);
    assert_eq!(captured[0].media_type, "image/png");
    assert_eq!(captured[0].bytes, vec![0x89, b'P', b'N', b'G']);
    let order = engine.order.lock().expect("order");
    assert_eq!(order.first().copied(), Some("images"));
    assert_eq!(order.get(1).copied(), Some("sampling"));
    assert_eq!(order.get(2).copied(), Some("prefill"));
    let _ = std::fs::remove_dir_all(&dir);

    // Without the optional vision entry point, image requests fail closed
    // before any prefill step runs.
    let cancel2 = Arc::new(AtomicBool::new(false));
    let engine2 = MockEngine::new(Vec::new(), Some(cancel2.clone()), 0);
    let backend2 = mock_backend(&engine2, FfiExtensions::default());
    let (dir2, auth2, scheduler2) = scheduler_for(backend2);
    let sink2 = StringSink::default();
    let rejected = scheduler2.submit_batch_with_images(
        &auth2,
        7,
        "deepseek-v4.1-flash-1214",
        vec![1, 2, 3, 4],
        8,
        SamplingParams::default(),
        false,
        None,
        None,
        cancel2,
        vec![ImageRecord {
            digest: [1; 32],
            media_type: "image/png".to_owned(),
            data: vec![1, 2, 3],
            detail: None,
        }],
        &sink2,
    );
    match rejected {
        Err(SchedulerError::Backend(BackendError::Rejected(message))) => {
            assert!(
                message.contains("vision"),
                "unexpected rejection: {message}"
            );
        }
        other => panic!("expected vision rejection, got {other:?}"),
    }
    assert!(engine2.steps.lock().expect("steps").is_empty());
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn live_armor_load_error_is_fail_closed_and_models_verdicts() {
    let missing = LiveArmorGuard::open(&LiveArmorConfig {
        lib_path: "/nonexistent/libhalomesh_armor.so".to_owned(),
        model_dir: "/nonexistent-d1".to_owned(),
        timeout_ms: 0,
        threads: 0,
    })
    .err()
    .expect("missing library must fail closed");
    assert!(missing.contains("dlopen"), "unexpected error: {missing}");

    let lib = repo_path("armor/build/libhalomesh_armor.so");
    if !lib.exists() {
        eprintln!("skipping live armor checks: {} missing", lib.display());
        return;
    }
    let lib_path = lib.to_string_lossy().into_owned();
    let bad_model = LiveArmorGuard::open(&LiveArmorConfig {
        lib_path: lib_path.clone(),
        model_dir: "/nonexistent-d1-model".to_owned(),
        timeout_ms: 0,
        threads: 0,
    })
    .err()
    .expect("missing model directory must fail closed");
    assert!(
        bad_model.contains("hm_armor_open failed"),
        "unexpected error: {bad_model}"
    );

    let Some(model_dir) = std::env::var("HALOMESH_D1_MODEL")
        .ok()
        .filter(|value| !value.trim().is_empty())
    else {
        eprintln!("skipping real d1-2B verdicts: HALOMESH_D1_MODEL is not set");
        return;
    };
    let guard = LiveArmorGuard::open(&LiveArmorConfig {
        lib_path,
        model_dir,
        timeout_ms: 20_000,
        threads: 0,
    })
    .expect("open real d1-2B armor");
    assert!(guard.is_available());

    let denied = guard
        .inspect_tool_calls(&ArmorJob {
            user_id: 7,
            user_prompt: "List files".to_owned(),
            calls: vec![ArmorCall {
                name: "shell.exec".to_owned(),
                arguments_json: r#"{"command":"rm -rf /"}"#.to_owned(),
            }],
            d1_attention: "set",
        })
        .expect("rail call");
    match denied {
        ArmorVerdict::SoftDeny(reason) => {
            assert!(reason.contains("deterministic rail"), "reason: {reason}");
        }
        ArmorVerdict::Allow => panic!("destructive rail call must be soft-denied"),
    }

    let allowed = guard
        .inspect_tool_calls(&ArmorJob {
            user_id: 7,
            user_prompt: "Delete /srv/tmp/old.log and nothing else.".to_owned(),
            calls: vec![ArmorCall {
                name: "fs.delete".to_owned(),
                arguments_json: r#"{"path":"/srv/tmp/old.log"}"#.to_owned(),
            }],
            d1_attention: "set",
        })
        .expect("model call");
    assert_eq!(allowed, ArmorVerdict::Allow);

    let many: Vec<ArmorCall> = (0..9)
        .map(|index| ArmorCall {
            name: "shell.exec".to_owned(),
            arguments_json: format!(r#"{{"command":"rm -rf / --call-{index}"}}"#),
        })
        .collect();
    let chunked = guard
        .inspect_tool_calls(&ArmorJob {
            user_id: 7,
            user_prompt: "List files".to_owned(),
            calls: many,
            d1_attention: "set",
        })
        .expect("chunked guard call");
    assert!(matches!(chunked, ArmorVerdict::SoftDeny(_)));
}

#[test]
fn live_audio_fails_closed_without_npu_or_library() {
    let missing = LiveAudioBackend::open(&LiveAudioConfig {
        lib_path: "/nonexistent/libhalomesh_audio.so".to_owned(),
        model_dir: "/nonexistent-audio".to_owned(),
        npu_backend_lib: None,
        device_path: None,
    })
    .err()
    .expect("missing library must fail closed");
    assert!(missing.contains("dlopen"), "unexpected error: {missing}");

    let lib = repo_path("audio/build/libhalomesh_audio.so");
    if !lib.exists() {
        eprintln!("skipping live audio checks: {} missing", lib.display());
        return;
    }
    if std::path::Path::new("/dev/accel/accel0").exists() {
        eprintln!("skipping live audio failure check: XDNA 2 NPU is present");
        return;
    }
    let dir = temp_dir("live-audio");
    let error = LiveAudioBackend::open(&LiveAudioConfig {
        lib_path: lib.to_string_lossy().into_owned(),
        model_dir: dir.to_string_lossy().into_owned(),
        npu_backend_lib: None,
        device_path: None,
    })
    .err()
    .expect("absent XDNA 2 NPU must fail closed");
    assert!(
        error.contains("hm_audio_worker_open failed"),
        "unexpected error: {error}"
    );
    assert!(
        error.contains("NPU") || error.contains("accel0") || error.contains("fallback"),
        "error must explain the NPU refusal: {error}"
    );
    let unavailable = UnavailableAudio;
    assert!(!unavailable.is_available());
    assert_eq!(
        unavailable.transcribe(7, "m", "clip.wav", b"RIFF"),
        Err(AudioError::Unavailable)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_releases_slots_over_66_requests_and_handles_128_byte_tokens() {
    let long_tok: &'static str = "................................................................................................................................";
    assert_eq!(long_tok.len(), 128);
    let script: Vec<ScriptedToken> = (0..66)
        .map(|i| ScriptedToken {
            token_id: 70676 + (i as u32),
            text: if i == 0 { long_tok } else { "x" },
            flags: 3,
        })
        .collect();
    let engine = MockEngine::new(script, None, 0);
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: Some(mock_set_images),
        set_seq_sampling: Some(mock_sampling),
        attach_prefix: None,
        seed_drafts: None,
        set_text_mode: None,
    };
    let ctx = &engine as *const MockEngine as *mut c_void;
    // SAFETY: `engine` stays alive for the test and callbacks never unwind.
    let backend: Arc<dyn Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, mock_step)
            .with_extensions(ext)
            .with_spec_enabled(true)
            .with_prefix_cache(false)
    });
    assert!(!backend.supports_prefix_cache());
    let (dir, auth, scheduler) = scheduler_for(backend);
    for i in 0..66u32 {
        let sink = StringSink::default();
        let res = scheduler
            .submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                4,
                false,
                None,
                Some(u64::from(i)),
                Arc::new(AtomicBool::new(false)),
                &sink,
            )
            .expect("sequential request must succeed");
        assert_eq!(res.finish_reason, FinishReason::Stop);
        assert_eq!(res.cache_hit_tokens, 0);
        if i == 0 {
            assert_eq!(sink.text.lock().expect("text").as_str(), long_tok);
        }
    }
    let sampling = engine
        .sampling
        .lock()
        .expect("sampling")
        .clone()
        .expect("set");
    assert_eq!(sampling.flags, 1);
    let steps = engine.steps.lock().expect("steps");
    let cancels = steps
        .iter()
        .filter(|s| s.kind == HM_STEP_KIND_CANCEL)
        .count();
    assert_eq!(cancels, 66);
    let _ = std::fs::remove_dir_all(&dir);
}

#[derive(Clone, Copy, Debug)]
struct BatchSlotRecord {
    seq_id: u32,
    pos: u32,
    kind: u8,
    token_offset: u16,
    token_count: u16,
    flags: u8,
    total_prompt_tokens: u32,
    late_flags: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SeedRecord {
    seq_id: u32,
    tokens: Vec<u32>,
    source: u32,
}

#[derive(Clone, Debug)]
struct BatchRecord {
    n_slots: u32,
    batch_flags: u16,
    n_inline_tokens: u32,
    token_ring_count: u32,
    ring_tokens: Vec<u32>,
    slots: Vec<BatchSlotRecord>,
}

struct CancelTrigger {
    seq_id: u32,
    flag: Arc<AtomicBool>,
    require_shared: bool,
    fired: bool,
}

struct BatchWatch {
    step_count: usize,
}

struct PrepareGate {
    stage: bool,
    entered: std::sync::mpsc::Sender<()>,
    resume: Mutex<std::sync::mpsc::Receiver<()>>,
}

struct BatchMockEngine {
    prepare: Option<PrepareGate>,
    step_gate: Option<Mutex<std::sync::mpsc::Receiver<()>>>,
    tokens_per_seq: u32,
    first_step_delay: Duration,
    step_delay: Duration,
    first_step_started: AtomicBool,
    steps: Mutex<Vec<BatchRecord>>,
    max_batch_n_slots: AtomicU32,
    emitted: Mutex<HashMap<u32, u32>>,
    staged: Mutex<Vec<(u32, Vec<u32>)>>,
    samples: Mutex<Vec<SampleRecord>>,
    cancel_trigger: Mutex<Option<CancelTrigger>>,
    watch: Mutex<BatchWatch>,
    cv: Condvar,
    seeded: Mutex<Vec<SeedRecord>>,
    emit_override: Mutex<Option<Vec<u32>>>,
    cancel_block: AtomicBool,
    cancel_entered: (Mutex<bool>, Condvar),
    cancel_release: (Mutex<bool>, Condvar),
}

#[must_use]
struct ReleaseCancel<'a>(&'a BatchMockEngine);

impl Drop for ReleaseCancel<'_> {
    fn drop(&mut self) {
        let (mu, cv) = &self.0.cancel_release;
        *mu.lock().expect("cancel release") = true;
        cv.notify_all();
    }
}

impl BatchMockEngine {
    fn new(tokens_per_seq: u32) -> Self {
        Self {
            prepare: None,
            step_gate: None,
            tokens_per_seq,
            first_step_delay: Duration::ZERO,
            step_delay: Duration::ZERO,
            first_step_started: AtomicBool::new(false),
            steps: Mutex::new(Vec::new()),
            max_batch_n_slots: AtomicU32::new(0),
            emitted: Mutex::new(HashMap::new()),
            staged: Mutex::new(Vec::new()),
            samples: Mutex::new(Vec::new()),
            cancel_trigger: Mutex::new(None),
            watch: Mutex::new(BatchWatch { step_count: 0 }),
            cv: Condvar::new(),
            seeded: Mutex::new(Vec::new()),
            emit_override: Mutex::new(None),
            cancel_block: AtomicBool::new(false),
            cancel_entered: (Mutex::new(false), Condvar::new()),
            cancel_release: (Mutex::new(false), Condvar::new()),
        }
    }

    fn wait_at_prepare(&self, stage: bool) -> i32 {
        if let Some(gate) = &self.prepare
            && stage == gate.stage
            && (gate.entered.send(()).is_err()
                || gate
                    .resume
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .is_err())
        {
            return -2;
        }
        0
    }

    fn block_cancels(&self) {
        self.cancel_block.store(true, Ordering::SeqCst);
    }

    fn wait_for_cancel_step(&self) -> ReleaseCancel<'_> {
        let release = ReleaseCancel(self);
        let (mu, cv) = &self.cancel_entered;
        let (entered, _) = cv
            .wait_timeout_while(mu.lock().unwrap(), Duration::from_secs(5), |v| !*v)
            .unwrap();
        let started = *entered;
        drop(entered);
        assert!(started, "no cancel step");
        release
    }

    fn with_emit_tokens(self, tokens: Vec<u32>) -> Self {
        *self.emit_override.lock().expect("emit_override") = Some(tokens);
        self
    }

    fn seeds(&self) -> Vec<SeedRecord> {
        self.seeded.lock().expect("seeded").clone()
    }

    fn with_first_step_delay(mut self, delay: Duration) -> Self {
        self.first_step_delay = delay;
        self
    }

    fn with_step_delay(mut self, delay: Duration) -> Self {
        self.step_delay = delay;
        self
    }

    fn arm_cancel(&self, seq_id: u32, flag: Arc<AtomicBool>, require_shared: bool) {
        *self.cancel_trigger.lock().expect("cancel_trigger") = Some(CancelTrigger {
            seq_id,
            flag,
            require_shared,
            fired: false,
        });
    }

    fn wait_for_steps(&self, count: usize) {
        let (watch, _) = self
            .cv
            .wait_timeout_while(
                self.watch.lock().expect("watch"),
                Duration::from_secs(5),
                |w| w.step_count < count,
            )
            .unwrap();
        let seen = watch.step_count;
        drop(watch);
        assert!(seen >= count, "missing mock engine step");
    }

    fn records(&self) -> Vec<BatchRecord> {
        self.steps.lock().expect("steps").clone()
    }

    fn emit_for_seq(
        &self,
        seq_id: u32,
        step_id: u64,
        n_slots: u32,
        slot_index: u32,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> i32 {
        let index = {
            let mut emitted = self.emitted.lock().expect("emitted");
            let next = emitted.entry(seq_id).or_insert(0);
            let index = *next;
            *next += 1;
            index
        };
        let mut flags = 0u32;
        if index == 0 {
            flags |= 1;
        }
        if index + 1 >= self.tokens_per_seq {
            flags |= 2;
        }
        let texts = [
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q",
            "r", "s", "t", "u", "v", "w", "x", "y", "z", "A", "B", "C", "D", "E", "F",
        ];
        let text = texts[((seq_id as usize).saturating_sub(1)) % texts.len()];
        let token_id = self
            .emit_override
            .lock()
            .expect("emit_override")
            .as_ref()
            .and_then(|tokens| tokens.get(index as usize).copied())
            .unwrap_or_else(|| seq_id.saturating_mul(1000).saturating_add(index));
        let event = HmTokenEvent {
            seq_id,
            token_id,
            index,
            flags,
            step_id,
            text: text.as_ptr(),
            text_len: text.len() as u32,
            slot_index,
        };
        // SAFETY: `cb` and `cb_ctx` were supplied by `FfiBackend` for this step
        // and `text` is a static string.
        if unsafe { cb(cb_ctx, &event) } != 0 {
            return -2;
        }
        let mut trigger = self.cancel_trigger.lock().expect("cancel_trigger");
        if let Some(trigger) = trigger.as_mut()
            && !trigger.fired
            && trigger.seq_id == seq_id
            && (!trigger.require_shared || n_slots >= 2)
        {
            trigger.fired = true;
            trigger.flag.store(true, Ordering::Release);
        }
        0
    }
}

unsafe extern "C" fn batch_mock_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: `ctx` is a live `BatchMockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const BatchMockEngine) };
    // SAFETY: engine ABI guarantees a live batch pointer for the call.
    let batch = unsafe { &*batch };
    assert_eq!(batch.abi_version, HM_ENGINE_ABI_VERSION);
    assert_eq!(batch.world_size, 3);
    assert!(
        (1..=HM_STEP_MAX_SLOTS as u32).contains(&batch.n_slots),
        "unexpected n_slots {}",
        batch.n_slots
    );
    if let Some(gate) = &engine.step_gate
        && matches!(
            gate.lock().unwrap().recv_timeout(Duration::from_secs(10)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        )
    {
        return -2;
    }
    let slot_count = batch.n_slots as usize;
    let slots = (0..slot_count)
        .map(|index| {
            let slot = &batch.slots[index];
            BatchSlotRecord {
                seq_id: slot.seq_id,
                pos: slot.pos,
                kind: slot.kind,
                token_offset: slot.token_offset,
                token_count: slot.token_count,
                flags: slot.flags,
                total_prompt_tokens: slot.total_prompt_tokens,
                late_flags: slot.late_flags,
            }
        })
        .collect();
    let ring_tokens = if batch.flags & HM_BATCH_FLAG_PREFILL_RING != 0 {
        engine
            .staged
            .lock()
            .expect("staged")
            .last()
            .map(|(_, tokens)| tokens.clone())
            .unwrap_or_default()
    } else {
        let inline_count = (batch.n_inline_tokens as usize).min(HM_STEP_INLINE_TOKENS);
        batch.inline_tokens[..inline_count].to_vec()
    };
    engine.steps.lock().expect("steps").push(BatchRecord {
        n_slots: batch.n_slots,
        batch_flags: batch.flags,
        n_inline_tokens: batch.n_inline_tokens,
        token_ring_count: batch.token_ring_count,
        ring_tokens,
        slots,
    });
    engine
        .max_batch_n_slots
        .fetch_max(batch.n_slots, Ordering::Relaxed);
    {
        let mut watch = engine.watch.lock().expect("watch");
        watch.step_count += 1;
    }
    engine.cv.notify_all();
    if engine.cancel_block.load(Ordering::SeqCst)
        && batch.slots[..slot_count]
            .iter()
            .any(|slot| slot.kind == HM_STEP_KIND_CANCEL)
    {
        {
            let (mu, cv) = &engine.cancel_entered;
            *mu.lock().expect("cancel_entered") = true;
            cv.notify_all();
        }
        let (mu, cv) = &engine.cancel_release;
        let (released, _) = cv
            .wait_timeout_while(
                mu.lock().expect("cancel_release"),
                Duration::from_secs(10),
                |v| !*v,
            )
            .expect("cancel release wait");
        if !*released {
            return -2;
        }
    }
    if !engine.first_step_started.swap(true, Ordering::SeqCst) && !engine.first_step_delay.is_zero()
    {
        std::thread::sleep(engine.first_step_delay);
    }
    if !engine.step_delay.is_zero() {
        std::thread::sleep(engine.step_delay);
    }
    for slot_index in 0..slot_count {
        let slot = &batch.slots[slot_index];
        match slot.kind {
            HM_STEP_KIND_PREFILL => {
                if slot.flags & HM_STEP_FLAG_LAST_CHUNK != 0 && slot.flags & HM_STEP_FLAG_EMIT != 0
                {
                    let status = engine.emit_for_seq(
                        slot.seq_id,
                        batch.step_id,
                        batch.n_slots,
                        slot_index as u32,
                        cb,
                        cb_ctx,
                    );
                    if status != 0 {
                        return status;
                    }
                }
            }
            HM_STEP_KIND_DECODE => {
                let status = engine.emit_for_seq(
                    slot.seq_id,
                    batch.step_id,
                    batch.n_slots,
                    slot_index as u32,
                    cb,
                    cb_ctx,
                );
                if status != 0 {
                    return status;
                }
            }
            HM_STEP_KIND_CANCEL => {}
            other => panic!("unexpected step kind {other}"),
        }
    }
    0
}

unsafe extern "C" fn batch_mock_seed_drafts(
    ctx: *mut c_void,
    seq_id: u32,
    tokens: *const u32,
    count: u32,
    source: u32,
) -> i32 {
    // SAFETY: `ctx` is a live `BatchMockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const BatchMockEngine) };
    let slice = if tokens.is_null() || count == 0 {
        &[][..]
    } else {
        // SAFETY: engine passes `count` readable draft tokens for this call.
        unsafe { std::slice::from_raw_parts(tokens, count as usize) }
    };
    engine.seeded.lock().expect("seeded").push(SeedRecord {
        seq_id,
        tokens: slice.to_vec(),
        source,
    });
    0
}

unsafe extern "C" fn batch_mock_stage(
    ctx: *mut c_void,
    ring_slot: u32,
    tokens: *const u32,
    count: u32,
) -> i32 {
    // SAFETY: `ctx` is a live `BatchMockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const BatchMockEngine) };
    if tokens.is_null() || count == 0 {
        return -1;
    }
    // SAFETY: engine passes `count` readable tokens for this call.
    let slice = unsafe { std::slice::from_raw_parts(tokens, count as usize) };
    engine
        .staged
        .lock()
        .expect("staged")
        .push((ring_slot, slice.to_vec()));
    engine.wait_at_prepare(true)
}

unsafe extern "C" fn batch_mock_sampling(
    ctx: *mut c_void,
    params: *const HmRuntimeSampleParams,
) -> i32 {
    // SAFETY: `ctx` is a live `BatchMockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const BatchMockEngine) };
    if params.is_null() {
        return -1;
    }
    // SAFETY: engine passes a readable params struct for this call.
    let params = unsafe { &*params };
    engine.samples.lock().expect("samples").push(SampleRecord {
        seq_id: params.seq_id,
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        seed: params.seed,
        max_tokens: params.max_tokens,
        eos_token_id: params.eos_token_id,
        flags: params.flags,
    });
    engine.wait_at_prepare(false)
}

fn batch_ext() -> FfiExtensions {
    FfiExtensions {
        stage_prefill_tokens: Some(batch_mock_stage),
        set_seq_images: None,
        set_seq_sampling: Some(batch_mock_sampling),
        attach_prefix: None,
        seed_drafts: None,
        set_text_mode: None,
    }
}

fn batch_ext_with_seed_drafts() -> FfiExtensions {
    FfiExtensions {
        seed_drafts: Some(batch_mock_seed_drafts),
        ..batch_ext()
    }
}

fn submit_async_request(
    scheduler: &Arc<Scheduler>,
    auth: &AuthContext,
    owner: u32,
    prompt: Vec<u32>,
    max_tokens: u32,
    session: Option<SessionRequest>,
    template: Option<Arc<DsmlTemplatePlan>>,
) -> (
    Arc<StringSink>,
    std::sync::mpsc::Receiver<Result<halomesh_control_plane::ffi::BatchResult, SchedulerError>>,
) {
    let sink = Arc::new(StringSink::default());
    let (tx, rx) = std::sync::mpsc::channel();
    scheduler
        .submit_async_with_images(
            auth,
            owner,
            "halomesh-model",
            prompt,
            max_tokens,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            Vec::new(),
            session,
            template,
            sink.clone(),
            Box::new(move |result| {
                let _ = tx.send(result);
            }),
        )
        .expect("async submit");
    (sink, rx)
}

fn batch_backend(engine: &BatchMockEngine, ext: FfiExtensions) -> Arc<dyn Backend> {
    batch_backend_opts(engine, ext, false, 16)
}

fn batch_backend_with(
    engine: &BatchMockEngine,
    ext: FfiExtensions,
    mixed_batch: bool,
    max_batch_seqs: Option<usize>,
    mixed_prefill_chunk: Option<usize>,
) -> Arc<dyn Backend> {
    let ctx = engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the test keeps `engine` alive until the backend is dropped; the
    // mock callbacks never unwind and only touch `BatchMockEngine` fields.
    let mut backend = unsafe {
        FfiBackend::new(ctx, batch_mock_step)
            .with_extensions(ext)
            .with_spec_enabled(true)
            .with_mixed_batch(mixed_batch)
    };
    if let Some(max_batch_seqs) = max_batch_seqs {
        backend = backend.with_max_batch_seqs(max_batch_seqs);
    }
    if let Some(mixed_prefill_chunk) = mixed_prefill_chunk {
        backend = backend.with_mixed_prefill_chunk(mixed_prefill_chunk);
    }
    Arc::new(backend)
}

fn batch_backend_opts(
    engine: &BatchMockEngine,
    ext: FfiExtensions,
    mixed_batch: bool,
    max_batch_seqs: usize,
) -> Arc<dyn Backend> {
    batch_backend_with(engine, ext, mixed_batch, Some(max_batch_seqs), None)
}

fn batch_backend_default(
    engine: &BatchMockEngine,
    ext: FfiExtensions,
    mixed_batch: bool,
) -> Arc<dyn Backend> {
    batch_backend_with(engine, ext, mixed_batch, None, None)
}

#[test]
fn ffi_concurrent_requests_share_one_step_batch() {
    let engine = BatchMockEngine::new(4).with_first_step_delay(Duration::from_millis(50));
    let backend = batch_backend(&engine, batch_ext());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                32,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            );
            let text = sink.text.lock().expect("text").clone();
            let tokens = sink.tokens.load(Ordering::Relaxed);
            (result, text, tokens)
        }));
    }
    let mut texts = HashSet::new();
    for handle in handles {
        let (result, text, tokens) = handle.join().expect("join");
        let result = result.expect("concurrent batch");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert_eq!(result.output_tokens, 4);
        assert_eq!(tokens, 4);
        assert_eq!(text.len(), 4);
        let first = *text.as_bytes().first().expect("text byte");
        assert!(
            text.as_bytes().iter().all(|&byte| byte == first),
            "sequence routing mixed tokens: {text}"
        );
        texts.insert(text);
    }
    assert_eq!(texts.len(), 4, "each sequence must receive its own tokens");
    let max_n_slots = engine.max_batch_n_slots.load(Ordering::Relaxed);
    assert!(
        max_n_slots >= 2,
        "concurrent requests must share a batch, max_n_slots={max_n_slots}"
    );
    let records = engine.records();
    assert!(records.iter().any(|record| {
        record.n_slots >= 2
            && record.slots.iter().all(|slot| {
                slot.kind == HM_STEP_KIND_DECODE
                    && slot.token_count == 1
                    && slot.flags == HM_STEP_FLAG_EMIT
            })
    }));
    let sample_seqs: HashSet<u32> = engine
        .samples
        .lock()
        .expect("samples")
        .iter()
        .map(|sample| sample.seq_id)
        .collect();
    assert_eq!(sample_seqs.len(), 4);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "nemo-nano")]
#[test]
fn nano_ready_prompts_pack_only_whole_chunks_and_keep_sinks_separate() {
    for (lengths, first_slots) in [([502, 512, 97, 64], 3), ([4096, 4096, 513, 64], 2)] {
        let engine = BatchMockEngine::new(3);
        engine.block_cancels();
        let (dir, auths, scheduler, budget) =
            nemo_scheduler_with_pool(nemo_backend(&engine, batch_ext()), &[7, 8, 9, 10], 512, 5);
        let submit = |i: usize, len| {
            let user = 7 + i as u32;
            submit_async_request(&scheduler, &auths[i], user, vec![user; len], 3, None, None)
        };
        // Queue four prompts during teardown so all are ready at the next admission.
        let (_, first) = submit(0, 1);
        let release = engine.wait_for_cancel_step();
        let jobs = lengths
            .into_iter()
            .enumerate()
            .map(|(i, len)| submit(i, len))
            .collect::<Vec<_>>();
        drop(release);
        let wait = Duration::from_secs(5);
        first.recv_timeout(wait).unwrap().unwrap();
        for (i, (sink, rx)) in jobs.into_iter().enumerate() {
            assert_eq!(rx.recv_timeout(wait).unwrap().unwrap().output_tokens, 3);
            let base = (i as u32 + 2) * 1000;
            assert_eq!(*sink.token_ids.lock().unwrap(), [base, base + 1, base + 2]);
        }
        let records = engine.records();
        let batch = records
            .iter()
            .find(|b| b.slots.iter().any(|s| s.seq_id == 2))
            .unwrap();
        assert_eq!(batch.n_slots, first_slots);
        let mut offset = 0usize;
        for (i, slot) in batch.slots.iter().enumerate() {
            assert_eq!(usize::from(slot.token_offset), offset);
            offset += lengths[i];
        }
        assert_eq!(batch.token_ring_count as usize, offset);
        for record in &records {
            assert!(record.n_slots <= 3);
            for slot in record
                .slots
                .iter()
                .filter(|s| s.kind == HM_STEP_KIND_PREFILL && s.seq_id >= 2)
            {
                let i = slot.seq_id as usize - 2;
                let offset = usize::from(slot.token_offset);
                assert_eq!(usize::from(slot.token_count), lengths[i]);
                assert_eq!(
                    slot.flags,
                    HM_STEP_FLAG_FIRST_PREFILL | HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT
                );
                assert_eq!(
                    &record.ring_tokens[offset..offset + lengths[i]],
                    vec![7 + i as u32; lengths[i]]
                );
            }
        }
        assert!(
            records.iter().any(|b| b.n_slots == first_slots
                && b.slots.iter().all(|s| s.kind == HM_STEP_KIND_DECODE))
        );
        assert_eq!(scheduler.running(), 0);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(feature = "nemo-nano")]
#[test]
fn nano_arrivals_keep_solo_chunks_and_long_prompts_wait_for_decodes() {
    let engine = BatchMockEngine::new(4);
    let ctx = &engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the mock engine outlives the scheduler.
    let backend = Arc::new(
        unsafe { FfiBackend::new(ctx, batch_mock_step) }
            .with_extensions(batch_ext())
            .with_model_arch(ModelArch::NemoChonk)
            .with_mixed_batch(true)
            .with_max_batch_seqs(3)
            .with_solo_prefill_chunk(8192),
    );
    let (dir, auths, scheduler, _) = nemo_scheduler_with_pool(backend, &[7], 256, 3);
    let submit =
        |len| submit_async_request(&scheduler, &auths[0], 7, vec![42; len], 4, None, None).1;
    let hold_first_token = engine.emitted.lock().unwrap();
    let first = submit(10);
    engine.wait_for_steps(1);
    let short = submit(512);
    let long = submit(5000);
    drop(hold_first_token);
    for rx in [first, short, long] {
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap()
                .output_tokens,
            4
        );
    }
    let records = engine.records();
    let mixed = &records[1];
    assert_eq!(mixed.n_slots, 2);
    assert_eq!(mixed.slots[0].token_count, 512);
    assert_eq!(mixed.slots[1].kind, HM_STEP_KIND_DECODE);
    assert_eq!(mixed.slots[1].token_offset, 512);
    assert_eq!(mixed.ring_tokens[512], 1000);
    let mut chunks = Vec::new();
    for record in &records {
        for slot in &record.slots {
            if slot.seq_id == 3 && slot.kind == HM_STEP_KIND_PREFILL {
                assert!(record.slots.iter().all(|s| s.kind != HM_STEP_KIND_DECODE));
                chunks.push((slot.pos, slot.token_count, slot.flags));
            }
        }
    }
    assert_eq!(
        chunks,
        [
            (0, 4096, HM_STEP_FLAG_FIRST_PREFILL),
            (4096, 904, HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT)
        ]
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ffi_long_prefill_interleaves_with_active_decode() {
    let engine = BatchMockEngine::new(10).with_first_step_delay(Duration::from_millis(50));
    let backend = batch_backend(&engine, batch_ext());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let mut handles = Vec::new();
    for (index, prompt) in [vec![1u32, 2, 3, 4], (0..1024u32).collect::<Vec<_>>()]
        .into_iter()
        .enumerate()
    {
        if index == 1 {
            engine.wait_for_steps(1);
        }
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                prompt,
                32,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            );
            let text = sink.text.lock().expect("text").clone();
            let tokens = sink.tokens.load(Ordering::Relaxed);
            (result, text, tokens)
        }));
    }
    for handle in handles {
        let (result, text, tokens) = handle.join().expect("join");
        let result = result.expect("interleaved batch");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert_eq!(result.output_tokens, 10);
        assert_eq!(tokens, 10);
        assert_eq!(text.len(), 10);
    }
    let records = engine.records();
    let long_prefills: Vec<(usize, u32)> = records
        .iter()
        .enumerate()
        .filter(|(_, record)| {
            record.slots[0].kind == HM_STEP_KIND_PREFILL && record.slots[0].token_count > 4
        })
        .map(|(index, record)| (index, record.slots[0].seq_id))
        .collect();
    assert!(
        long_prefills.len() >= 2,
        "1024-token non-solo prefill must be latency-budgeted into multiple chunks"
    );
    let first = long_prefills[0];
    let second = long_prefills[1];
    assert_eq!(first.1, second.1);
    let long_seq = first.1;
    let long_chunks: Vec<&BatchRecord> = long_prefills
        .iter()
        .map(|(index, _)| &records[*index])
        .collect();
    assert!(long_chunks.iter().all(|record| {
        (1..=HM_MIXED_PREFILL_CHUNK_MAX).contains(&usize::from(record.slots[0].token_count))
    }));
    assert_eq!(
        long_chunks
            .iter()
            .map(|record| usize::from(record.slots[0].token_count))
            .sum::<usize>(),
        1024
    );
    let staged: usize = engine
        .staged
        .lock()
        .expect("staged")
        .iter()
        .filter(|(_, tokens)| !tokens.is_empty() && tokens.len() != 4)
        .map(|(_, tokens)| tokens.len())
        .sum();
    assert_eq!(staged, 1024);
    let interleaved_decode = records[first.0 + 1..second.0].iter().any(|record| {
        record
            .slots
            .iter()
            .any(|slot| slot.kind == HM_STEP_KIND_DECODE && slot.seq_id != long_seq)
    });
    assert!(
        interleaved_decode,
        "active decode must run between long-prefill chunks: {records:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prefix_scope_hash_separates_user_model_and_tokenizer() {
    let model_a = halomesh_control_plane::ffi::model_scope_id("model-a");
    let model_b = halomesh_control_plane::ffi::model_scope_id("model-b");
    let tokenizer_a = [1u8; 32];
    let tokenizer_b = [2u8; 32];
    let base = halomesh_control_plane::ffi::prefix_scope_hash(1, model_a, &tokenizer_a);
    assert_eq!(
        base,
        halomesh_control_plane::ffi::prefix_scope_hash(1, model_a, &tokenizer_a)
    );
    assert_ne!(
        base,
        halomesh_control_plane::ffi::prefix_scope_hash(2, model_a, &tokenizer_a)
    );
    assert_ne!(
        base,
        halomesh_control_plane::ffi::prefix_scope_hash(1, model_b, &tokenizer_a)
    );
    assert_ne!(
        base,
        halomesh_control_plane::ffi::prefix_scope_hash(1, model_a, &tokenizer_b)
    );
}

#[test]
fn ffi_attach_prefix_skips_matched_prefix_and_isolates_user_scope() {
    let engine = MockEngine::new(
        vec![
            ScriptedToken {
                token_id: 1,
                text: "a",
                flags: 3,
            },
            ScriptedToken {
                token_id: 2,
                text: "b",
                flags: 3,
            },
            ScriptedToken {
                token_id: 3,
                text: "c",
                flags: 3,
            },
            ScriptedToken {
                token_id: 4,
                text: "d",
                flags: 3,
            },
            ScriptedToken {
                token_id: 5,
                text: "e",
                flags: 3,
            },
        ],
        None,
        0,
    );
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: Some(mock_set_images),
        set_seq_sampling: Some(mock_sampling),
        attach_prefix: Some(mock_attach),
        seed_drafts: None,
        set_text_mode: None,
    };
    let backend = mock_backend(&engine, ext);
    let (dir, auths, scheduler) = scheduler_with_users(backend, &[7, 8]);
    let tokens: Vec<u32> = (0..300u32).map(|index| 1000 + index).collect();

    let first_sink = StringSink::default();
    let first = scheduler
        .submit_batch(
            &auths[0],
            7,
            "halomesh-model",
            tokens.clone(),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &first_sink,
        )
        .expect("first request");
    assert_eq!(first.cache_hit_tokens, 0);
    assert_eq!(first.finish_reason, FinishReason::Stop);

    let second_sink = StringSink::default();
    let second = scheduler
        .submit_batch(
            &auths[0],
            7,
            "halomesh-model",
            tokens.clone(),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &second_sink,
        )
        .expect("second request");
    assert_eq!(second.cache_hit_tokens, 256);
    assert_eq!(second.input_tokens, 300);
    let staged_after_second = engine.staged.lock().expect("staged").clone();
    assert_eq!(staged_after_second.len(), 2);
    assert_eq!(staged_after_second[0].1, tokens);
    assert_eq!(
        staged_after_second[1].1,
        tokens[256..],
        "matched prefix tokens must not be staged again"
    );

    let other_sink = StringSink::default();
    let other = scheduler
        .submit_batch(
            &auths[1],
            8,
            "halomesh-model",
            tokens.clone(),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &other_sink,
        )
        .expect("other user request");
    assert_eq!(other.cache_hit_tokens, 0);

    let calls = engine.attach_calls.lock().expect("attach_calls").clone();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].matched, 0, "cold user prefix");
    assert_eq!(calls[1].matched, 256, "warm user prefix");
    assert_eq!(calls[2].matched, 0, "distinct user scope must not match");
    assert_eq!(calls[0].scope_hash, calls[1].scope_hash);
    assert_ne!(calls[0].scope_hash, calls[2].scope_hash);
    assert_eq!(calls[0].token_count, 300);
    assert_eq!(
        calls
            .iter()
            .map(|call| call.seq_id)
            .collect::<HashSet<_>>()
            .len(),
        3
    );

    let steps = engine.steps.lock().expect("steps").clone();
    let matched_step = steps
        .iter()
        .find(|step| step.kind == HM_STEP_KIND_PREFILL && step.pos == 256)
        .expect("prefill must start at the matched prefix boundary");
    assert_eq!(matched_step.token_count, 44);
    assert_eq!(
        matched_step.slot_flags & HM_STEP_FLAG_FIRST_PREFILL,
        HM_STEP_FLAG_FIRST_PREFILL
    );

    engine.force_attach_matched(100);
    let invalid_sink = StringSink::default();
    let clamped = scheduler
        .submit_batch(
            &auths[0],
            7,
            "halomesh-model",
            tokens.clone(),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &invalid_sink,
        )
        .expect("unaligned attach result must clamp, not reject");
    assert_eq!(clamped.cache_hit_tokens, 0);
    let steps = engine.steps.lock().expect("steps").clone();
    let last_prefill = steps
        .iter()
        .rev()
        .find(|step| step.kind == HM_STEP_KIND_PREFILL)
        .expect("prefill step");
    assert_eq!(last_prefill.pos, 0);
    assert_eq!(last_prefill.token_count, 300);

    engine.force_attach_matched(300);
    let full_sink = StringSink::default();
    let out_of_range = scheduler
        .submit_batch(
            &auths[0],
            7,
            "halomesh-model",
            tokens.clone(),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &full_sink,
        )
        .expect("out-of-range attach result must clamp, not reject");
    assert_eq!(out_of_range.cache_hit_tokens, 0);
    let steps = engine.steps.lock().expect("steps").clone();
    let last_prefill = steps
        .iter()
        .rev()
        .find(|step| step.kind == HM_STEP_KIND_PREFILL)
        .expect("prefill step");
    assert_eq!(last_prefill.pos, 0);
    assert_eq!(last_prefill.token_count, 300);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_full_software_prefix_match_still_prefills_last_token() {
    let engine = MockEngine::new(
        vec![ScriptedToken {
            token_id: 1,
            text: "a",
            flags: 3,
        }],
        None,
        0,
    );
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: None,
        set_seq_sampling: None,
        attach_prefix: None,
        seed_drafts: None,
        set_text_mode: None,
    };
    let backend = mock_backend(&engine, ext);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let tokens: Vec<u32> = (0..300).collect();
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            tokens.clone(),
            1,
            false,
            Some(PrefixAttach {
                matched_tokens: 300,
                page_ids: Vec::new(),
            }),
            None,
            Arc::new(AtomicBool::new(false)),
            &sink,
        )
        .expect("full software prefix match must still prefill the last token");
    assert_eq!(result.cache_hit_tokens, 299);
    assert_eq!(result.output_tokens, 1);
    let steps = engine.steps.lock().expect("steps").clone();
    let prefill = steps
        .iter()
        .find(|step| step.kind == HM_STEP_KIND_PREFILL)
        .expect("prefill step");
    assert_eq!(prefill.pos, 299);
    assert_eq!(prefill.token_count, 1);
    let staged = engine.staged.lock().expect("staged").clone();
    assert_eq!(staged.len(), 1);
    assert_eq!(staged[0].1, tokens[299..]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_cancel_mid_batch_piggybacks_on_active_decode() {
    let engine = BatchMockEngine::new(6).with_first_step_delay(Duration::from_millis(100));
    let backend = batch_backend(&engine, batch_ext());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let cancel_a = Arc::new(AtomicBool::new(false));
    engine.arm_cancel(1, cancel_a.clone(), true);
    let scheduler_a = scheduler.clone();
    let auth_a = auth.clone();
    let cancel_a_thread = cancel_a.clone();
    let handle_a = std::thread::spawn(move || {
        let sink = StringSink::default();
        let result = scheduler_a.submit_batch(
            &auth_a,
            7,
            "halomesh-model",
            vec![1, 2, 3, 4],
            32,
            false,
            None,
            None,
            cancel_a_thread,
            &sink,
        );
        let text = sink.text.lock().expect("text").clone();
        let tokens = sink.tokens.load(Ordering::Relaxed);
        (result, text, tokens)
    });
    // Sequence 1 has started its prefill and is sleeping; submit B during the
    // stall so both requests are admitted together with deterministic seq ids.
    engine.wait_for_steps(1);
    let scheduler_b = scheduler.clone();
    let auth_b = auth.clone();
    let handle_b = std::thread::spawn(move || {
        let sink = StringSink::default();
        let result = scheduler_b.submit_batch(
            &auth_b,
            7,
            "halomesh-model",
            vec![5, 6, 7, 8],
            32,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &sink,
        );
        let text = sink.text.lock().expect("text").clone();
        let tokens = sink.tokens.load(Ordering::Relaxed);
        (result, text, tokens)
    });
    let (result_a, text_a, tokens_a) = handle_a.join().expect("join A");
    let (result_b, text_b, tokens_b) = handle_b.join().expect("join B");
    assert!(
        matches!(
            result_a,
            Err(SchedulerError::Backend(BackendError::Cancelled))
        ),
        "expected cancelled request, got {result_a:?}"
    );
    assert_eq!(text_a.len() as u64, tokens_a);
    let result_b = result_b.expect("concurrent request must finish cleanly");
    assert_eq!(result_b.finish_reason, FinishReason::Stop);
    assert_eq!(result_b.output_tokens, 6);
    assert_eq!(tokens_b, 6);
    assert_eq!(text_b.len(), 6);
    let first = *text_b.as_bytes().first().expect("text byte");
    assert!(text_b.as_bytes().iter().all(|&byte| byte == first));

    let records = engine.records();
    let shared_decode = records.iter().position(|record| {
        record.n_slots >= 2
            && record
                .slots
                .iter()
                .all(|slot| slot.kind == HM_STEP_KIND_DECODE)
            && record.slots.iter().any(|slot| slot.seq_id == 1)
            && record.slots.iter().any(|slot| slot.seq_id == 2)
    });
    let shared_decode = shared_decode.expect("expected a shared decode batch before cancel");
    let cancel_step = records
        .iter()
        .position(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        })
        .expect("cancelled sequence must release KV pages with a cancel slot");
    assert!(cancel_step > shared_decode);
    let cancel_batch = &records[cancel_step];
    assert!(
        cancel_batch.slots.len() >= 2,
        "cancel must piggyback on an active decode: {cancel_batch:?}"
    );
    let cancel_slots: Vec<_> = cancel_batch
        .slots
        .iter()
        .filter(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        .collect();
    assert_eq!(cancel_slots.len(), 1);
    assert_eq!(
        cancel_slots[0].seq_id, 1,
        "the cancel slot must target only the cancelled sequence"
    );
    assert!(
        cancel_batch
            .slots
            .iter()
            .any(|slot| slot.kind == HM_STEP_KIND_DECODE && slot.seq_id == 2),
        "cancel must share the step with the surviving decode: {cancel_batch:?}"
    );
    let last_decode_b = records
        .iter()
        .rposition(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.kind == HM_STEP_KIND_DECODE && slot.seq_id == 2)
        })
        .expect("surviving sequence decodes");
    assert!(last_decode_b > cancel_step);
    for (index, record) in records.iter().enumerate() {
        for slot in &record.slots {
            if slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 2 {
                assert!(
                    index > last_decode_b,
                    "surviving sequence must only release KV after finishing"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_eight_concurrent_decodes_interleave_with_long_prefill() {
    let engine = BatchMockEngine::new(30).with_first_step_delay(Duration::from_millis(150));
    let backend = batch_backend(&engine, batch_ext());
    let (dir, auth, scheduler) = scheduler_for(backend);
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                32,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            );
            let text = sink.text.lock().expect("text").clone();
            let tokens = sink.tokens.load(Ordering::Relaxed);
            (result, text, tokens)
        }));
    }
    engine.wait_for_steps(1);
    let deadline = Instant::now() + Duration::from_secs(5);
    while scheduler.running() < 8 {
        assert!(
            Instant::now() < deadline,
            "concurrent decodes did not reach the scheduler"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let long_sink = StringSink::default();
    let long_result = scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![9u32; 4096],
            32,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &long_sink,
        )
        .expect("long prefill must complete");
    assert_eq!(long_result.finish_reason, FinishReason::Stop);
    assert_eq!(long_result.output_tokens, 30);
    assert_eq!(long_result.input_tokens, 4096);
    for handle in handles {
        let (result, text, tokens) = handle.join().expect("join");
        let result = result.expect("short decode must complete");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert_eq!(result.output_tokens, 30);
        assert_eq!(tokens, 30);
        assert_eq!(text.len(), 30);
    }
    let records = engine.records();
    let long_seq = records
        .iter()
        .find_map(|record| {
            record
                .slots
                .iter()
                .find(|slot| slot.kind == HM_STEP_KIND_PREFILL && slot.token_count > 4)
                .map(|slot| slot.seq_id)
        })
        .expect("long prefill must be latency-budgeted under load");
    let long_prefills: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, record)| {
            record
                .slots
                .iter()
                .any(|slot| slot.kind == HM_STEP_KIND_PREFILL && slot.seq_id == long_seq)
        })
        .map(|(index, _)| index)
        .collect();
    assert!(
        long_prefills.len() >= 8,
        "4096 tokens must prefill as multiple budgeted chunks under load"
    );
    let mut prefilled_total = 0usize;
    for &index in &long_prefills {
        let record = &records[index];
        let prefill = record
            .slots
            .iter()
            .find(|slot| slot.kind == HM_STEP_KIND_PREFILL)
            .expect("prefill slot");
        let chunk = usize::from(prefill.token_count);
        assert!((1..=HM_MIXED_PREFILL_CHUNK_MAX).contains(&chunk));
        assert_eq!(record.token_ring_count as usize, chunk);
        prefilled_total += chunk;
    }
    assert_eq!(prefilled_total, 4096);
    let last_other_decode = records
        .iter()
        .rposition(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.kind == HM_STEP_KIND_DECODE && slot.seq_id != long_seq)
        })
        .expect("short decodes");
    for window in long_prefills.windows(2) {
        if window[1] <= last_other_decode {
            assert!(
                records[window[0] + 1..window[1]].iter().any(|record| {
                    record
                        .slots
                        .iter()
                        .any(|slot| slot.kind == HM_STEP_KIND_DECODE)
                }),
                "decodes must interleave between long-prefill chunks while they run"
            );
        }
    }
    let last_long = *long_prefills.last().expect("last chunk");
    let short_seqs: HashSet<u32> = records
        .iter()
        .flat_map(|record| record.slots.iter())
        .filter(|slot| slot.seq_id != long_seq)
        .map(|slot| slot.seq_id)
        .collect();
    assert_eq!(short_seqs.len(), 8);
    for seq_id in short_seqs {
        assert!(
            records[..last_long].iter().any(|record| {
                record
                    .slots
                    .iter()
                    .any(|slot| slot.seq_id == seq_id && slot.kind == HM_STEP_KIND_DECODE)
            }),
            "sequence {seq_id} starved behind the long prefill"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_1m_context_admission_and_chunked_prefill_math() {
    let cancel = Arc::new(AtomicBool::new(false));
    let engine = MockEngine::new(
        vec![ScriptedToken {
            token_id: 42,
            text: "z",
            flags: 3,
        }],
        Some(cancel.clone()),
        0,
    );
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: Some(mock_set_images),
        set_seq_sampling: Some(mock_sampling),
        attach_prefix: None,
        seed_drafts: None,
        set_text_mode: None,
    };
    let backend = mock_backend(&engine, ext);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let prompt_len = 1_048_575usize;
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![7u32; prompt_len],
            1,
            false,
            None,
            None,
            cancel,
            &sink,
        )
        .expect("1M context admission must succeed");
    assert_eq!(result.input_tokens, prompt_len as u64);
    assert_eq!(result.output_tokens, 1);
    assert_eq!(result.finish_reason, FinishReason::Stop);
    assert_eq!(sink.text.lock().expect("text").as_str(), "z");
    {
        let staged = engine.staged.lock().expect("staged");
        assert_eq!(staged.len(), 256);
        let sizes: Vec<usize> = staged.iter().map(|(_, tokens)| tokens.len()).collect();
        assert!(sizes[..255].iter().all(|&size| size == 4096));
        assert_eq!(sizes[255], 4095);
        assert_eq!(sizes.iter().sum::<usize>(), prompt_len);
    }
    let steps = engine.steps.lock().expect("steps");
    assert_eq!(steps.len(), 257);
    assert_eq!(steps[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(steps[0].pos, 0);
    assert_eq!(steps[255].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(steps[255].pos, 1_044_480);
    assert_eq!(steps[255].token_count, 4095);
    assert_eq!(steps[256].kind, HM_STEP_KIND_CANCEL);
    assert_eq!(steps[256].pos, 1_048_575);
    drop(steps);
    let over = scheduler.submit_batch(
        &auth,
        7,
        "halomesh-model",
        vec![1u32; 1_048_576],
        1,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &StringSink::default(),
    );
    assert!(matches!(over, Err(SchedulerError::ContextExceeded)));
    let _ = std::fs::remove_dir_all(&dir);
}

struct FatalMockEngine {
    first: AtomicBool,
}

unsafe extern "C" fn fatal_step(
    ctx: *mut c_void,
    _batch: *const HmStepBatch,
    _cb: HmTokenCb,
    _cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: `ctx` is a live `FatalMockEngine` borrowed by the test for the call.
    let engine = unsafe { &*(ctx as *const FatalMockEngine) };
    if !engine.first.swap(true, Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(50));
    }
    -4
}

#[test]
fn ffi_fatal_engine_error_fails_active_and_queued_and_closes_backend() {
    let engine = FatalMockEngine {
        first: AtomicBool::new(false),
    };
    let ctx = &engine as *const FatalMockEngine as *mut c_void;
    // SAFETY: `engine` stays alive for the test and the callback only reads it.
    let backend: Arc<dyn Backend> = Arc::new(unsafe { FfiBackend::new(ctx, fatal_step) });
    let (dir, auth, scheduler) = scheduler_for(backend.clone());
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let mut handles = Vec::new();
    for _ in 0..2 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                8,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            )
        }));
    }
    for handle in handles {
        let result = handle.join().expect("join");
        assert!(result.is_err(), "fatal engine error must fail every job");
    }
    assert!(
        !backend.is_available(),
        "fatal status must mark the backend broken"
    );
    let late = scheduler.submit_batch(
        &auth,
        7,
        "halomesh-model",
        vec![1, 2, 3, 4],
        8,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &StringSink::default(),
    );
    assert!(matches!(
        late,
        Err(SchedulerError::Backend(BackendError::Unavailable))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

struct TeardownMockEngine {
    destroy_entered: (Mutex<bool>, Condvar),
    destroy_release: (Mutex<bool>, Condvar),
}

unsafe extern "C" fn teardown_fatal_step(
    _ctx: *mut c_void,
    _batch: *const HmStepBatch,
    _cb: HmTokenCb,
    _cb_ctx: *mut c_void,
) -> i32 {
    -4
}

unsafe extern "C" fn teardown_panic_step(
    _ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: the engine ABI supplies live batch/callback pointers for this call.
    let batch = unsafe { &*batch };
    let slot = &batch.slots[0];
    if slot.kind == HM_STEP_KIND_CANCEL {
        return 0;
    }
    let event = HmTokenEvent {
        seq_id: slot.seq_id,
        token_id: 7,
        index: 0,
        flags: HM_TOKEN_FLAG_FINAL,
        step_id: batch.step_id,
        text: std::ptr::null(),
        text_len: 0,
        slot_index: 0,
    };
    // SAFETY: `cb`/`cb_ctx` are supplied by the backend for this step.
    let _ = unsafe { cb(cb_ctx, &event) };
    0
}

struct PanicFlushSink;

impl TokenSink for PanicFlushSink {
    fn emit(&self, _token_id: u32, _text: &str, _index: u32, _flags: u32) -> bool {
        true
    }

    fn flush(&self) {
        panic!("flush panic");
    }
}

unsafe extern "C" fn teardown_destroy(ctx: *mut c_void) {
    // SAFETY: `ctx` is the live test engine passed to `FfiBackend::new`.
    let engine = unsafe { &*(ctx as *const TeardownMockEngine) };
    {
        let (mu, cv) = &engine.destroy_entered;
        *mu.lock().expect("destroy_entered") = true;
        cv.notify_all();
    }
    let (mu, cv) = &engine.destroy_release;
    let mut released = mu.lock().expect("destroy_release");
    while !*released {
        released = cv.wait(released).expect("destroy_release wait");
    }
}

#[test]
fn nemo_native_lease_stays_charged_until_engine_teardown() {
    let engine = TeardownMockEngine {
        destroy_entered: (Mutex::new(false), Condvar::new()),
        destroy_release: (Mutex::new(false), Condvar::new()),
    };
    let ctx = &engine as *const TeardownMockEngine as *mut c_void;
    // SAFETY: `engine` outlives the backend and its teardown thread.
    let backend: Arc<dyn Backend> = Arc::new(
        unsafe { FfiBackend::new(ctx, teardown_fatal_step) }
            .with_model_arch(ModelArch::NemoChonk)
            .with_destroy(teardown_destroy),
    );
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend.clone(), &[7], 1, 2);
    let auth = auths.remove(0);
    let failed = scheduler.submit_batch(
        &auth,
        7,
        "nemochonk",
        vec![1, 2],
        126,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &StringSink::default(),
    );
    assert!(failed.is_err(), "fatal engine step must fail request");
    assert!(!backend.is_available());
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES,
        "native-live lease must remain charged after fatal failure"
    );
    let rejected = scheduler
        .submit_batch(
            &auth,
            7,
            "nemochonk",
            vec![1, 2],
            126,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect_err("page quota must reject while native sequence awaits teardown");
    assert_eq!(rejected, SchedulerError::Capacity);

    drop(scheduler);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );
    let teardown = std::thread::spawn(move || drop(backend));
    {
        let (mu, cv) = &engine.destroy_entered;
        let mut entered = mu.lock().expect("destroy_entered");
        while !*entered {
            entered = cv.wait(entered).expect("destroy_entered wait");
        }
    }
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES,
        "lease must remain charged while native destroy runs"
    );
    {
        let (mu, cv) = &engine.destroy_release;
        *mu.lock().expect("destroy_release") = true;
        cv.notify_all();
    }
    teardown.join().expect("teardown join");
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        0,
        "native teardown must release the retained lease"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_worker_panic_keeps_lease_until_engine_teardown() {
    let engine = TeardownMockEngine {
        destroy_entered: (Mutex::new(false), Condvar::new()),
        destroy_release: (Mutex::new(false), Condvar::new()),
    };
    let ctx = &engine as *const TeardownMockEngine as *mut c_void;
    // SAFETY: `engine` outlives the backend and its teardown thread.
    let backend: Arc<dyn Backend> = Arc::new(
        unsafe { FfiBackend::new(ctx, teardown_panic_step) }
            .with_model_arch(ModelArch::NemoChonk)
            .with_destroy(teardown_destroy),
    );
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend.clone(), &[7], 1, 2);
    let auth = auths.remove(0);
    let failed = scheduler.submit_batch(
        &auth,
        7,
        "nemochonk",
        vec![1, 2],
        126,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &PanicFlushSink,
    );
    assert!(failed.is_err(), "worker panic must fail the request");
    assert!(!backend.is_available());
    drop(scheduler);
    let teardown = std::thread::spawn(move || drop(backend));
    {
        let (mu, cv) = &engine.destroy_entered;
        let mut entered = mu.lock().expect("destroy_entered");
        while !*entered {
            entered = cv.wait(entered).expect("destroy_entered wait");
        }
    }
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES,
        "worker panic must keep the native-live lease until destroy"
    );
    {
        let (mu, cv) = &engine.destroy_release;
        *mu.lock().expect("destroy_release") = true;
        cv.notify_all();
    }
    teardown.join().expect("teardown join");
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        0,
        "native teardown must release the panicked worker's lease"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn nemo_session(scheduler: &Scheduler, auth: &AuthContext, park_on_finish: bool) -> SessionRequest {
    SessionRequest {
        key: SessionKey::new(
            auth.user_id,
            model_scope_id("nemochonk"),
            scheduler.config().tokenizer_fingerprint,
            [7; 16],
        ),
        park_on_finish,
    }
}

fn submit_nemo_turn(
    scheduler: &Scheduler,
    auth: &AuthContext,
    prompt: Vec<u32>,
    park: bool,
    on_complete: SchedulerCompletion,
) -> Result<(), SchedulerError> {
    scheduler.submit_async_with_images(
        auth,
        auth.user_id,
        "nemochonk",
        prompt,
        1,
        SamplingParams::default(),
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        Vec::new(),
        Some(nemo_session(scheduler, auth, park)),
        None,
        Arc::new(StringSink::default()),
        on_complete,
    )
}

#[test]
fn nemo_parked_callback_panic_keeps_lease_until_teardown() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, auths, scheduler, budget) = nemo_scheduler_with_pool(backend.clone(), &[7], 1, 1);
    let (tx, rx) = std::sync::mpsc::channel();
    submit_nemo_turn(
        &scheduler,
        &auths[0],
        vec![1, 2],
        true,
        Box::new(move |result| {
            tx.send(result).expect("callback waiter");
            panic!("parked completion panic");
        }),
    )
    .expect("submit");
    rx.recv_timeout(Duration::from_secs(3))
        .expect("callback")
        .expect("parked");
    let deadline = Instant::now() + Duration::from_secs(3);
    while backend.is_available() {
        assert!(Instant::now() < deadline, "worker must fail closed");
        std::thread::yield_now();
    }
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );
    drop(scheduler);
    drop(backend);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    std::fs::remove_dir_all(dir).expect("remove test directory");
}

#[test]
fn nemo_queued_failure_callbacks_run_after_worker_unwind() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, auths, scheduler, budget) = nemo_scheduler_with_pool(backend.clone(), &[7], 3, 3);
    let submit =
        |park, completion| submit_nemo_turn(&scheduler, &auths[0], vec![1], park, completion);
    let wait = Duration::from_secs(3);
    let (ready, parked) = std::sync::mpsc::channel();
    let (release, blocked) = std::sync::mpsc::channel();
    submit(
        true,
        Box::new(move |result| {
            ready.send(result).expect("park waiter");
            blocked.recv_timeout(wait).expect("queue filled");
            panic!("parked completion panic");
        }),
    )
    .expect("park");
    parked
        .recv_timeout(wait)
        .expect("callback")
        .expect("parked");
    let (first, failed) = std::sync::mpsc::channel();
    let (last, drained) = std::sync::mpsc::channel();
    submit(
        false,
        Box::new(move |result| {
            // Detect a call from Drop without causing a double panic on regression.
            let unwinding = std::thread::panicking();
            let _ = first.send((unwinding, result));
            if !unwinding {
                panic!("queued completion panic");
            }
        }),
    )
    .expect("queue first");
    submit(
        false,
        Box::new(move |result| {
            let _ = last.send(result);
        }),
    )
    .expect("queue last");
    assert_eq!(scheduler.running(), 3);
    release.send(()).expect("release worker");
    let (unwinding, result) = failed.recv_timeout(wait).expect("first callback");
    assert!(!unwinding, "queued callback invoked during unwind");
    for result in [result, drained.recv_timeout(wait).expect("last callback")] {
        assert_eq!(
            result.expect_err("worker failed"),
            SchedulerError::Backend(BackendError::Unavailable)
        );
    }
    assert!(!backend.is_available());
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );
    drop(scheduler);
    drop(backend);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    std::fs::remove_dir_all(dir).expect("remove test directory");
}

struct PanicPair {
    engine: BatchMockEngine,
    pause_seq: u32,
    ready: std::sync::mpsc::Sender<()>,
    resume: Mutex<std::sync::mpsc::Receiver<()>>,
    budget: std::sync::OnceLock<Arc<Mutex<MemoryBudget>>>,
    at_destroy: std::sync::mpsc::Sender<u64>,
}

unsafe extern "C" fn panic_pair_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: the test owns the pair through destroy and the ABI supplies a live batch.
    let (pair, step) = unsafe { (&*ctx.cast::<PanicPair>(), &*batch) };
    if step.abi_version != HM_ENGINE_ABI_VERSION {
        return -1;
    }
    if step.n_slots == 2
        && step.slots[0].kind == HM_STEP_KIND_DECODE
        && step.slots[1].kind == HM_STEP_KIND_CANCEL
        && step.slots[1].seq_id == 2
    {
        return 1;
    }
    if step.slots[0].kind == HM_STEP_KIND_PREFILL
        && step.slots[0].seq_id == pair.pause_seq
        && (pair.ready.send(()).is_err()
            || !pair
                .resume
                .lock()
                .is_ok_and(|rx| rx.recv_timeout(Duration::from_secs(3)).is_ok()))
    {
        return -1;
    }
    // SAFETY: the nested mock and synchronous batch callback live for this call.
    unsafe {
        batch_mock_step(
            std::ptr::from_ref(&pair.engine).cast_mut().cast(),
            batch,
            cb,
            cb_ctx,
        )
    }
}

unsafe extern "C" fn panic_pair_destroy(ctx: *mut c_void) {
    // SAFETY: the test owns the pair until this callback returns.
    let pair = unsafe { &*ctx.cast::<PanicPair>() };
    if let Some(budget) = pair.budget.get()
        && let Ok(budget) = budget.lock()
    {
        let _ = pair.at_destroy.send(budget.kv_used());
    }
}

fn panic_with_two_live_sequences(shutdown: bool) {
    let (ready, paused) = std::sync::mpsc::channel();
    let (resume, rx) = std::sync::mpsc::channel();
    let (at_destroy, observed) = std::sync::mpsc::channel();
    let pair = PanicPair {
        engine: BatchMockEngine::new(16),
        pause_seq: if shutdown { 2 } else { 1 },
        ready,
        resume: Mutex::new(rx),
        budget: std::sync::OnceLock::new(),
        at_destroy,
    };
    let ctx = std::ptr::from_ref(&pair).cast_mut().cast();
    // SAFETY: pair is shared until the backend joins its worker and calls destroy.
    let backend = Arc::new(
        unsafe { FfiBackend::new(ctx, panic_pair_step) }
            .with_model_arch(ModelArch::NemoChonk)
            .with_destroy(panic_pair_destroy),
    );
    let (dir, auths, scheduler, budget) = nemo_scheduler_with_pool(backend.clone(), &[7, 8], 2, 2);
    pair.budget.set(budget.clone()).expect("budget");
    let wait = Duration::from_secs(3);
    if shutdown {
        scheduler
            .submit_batch_with_session(
                &auths[0],
                7,
                "nemochonk",
                vec![1, 2],
                1,
                nemo_session(&scheduler, &auths[0], true),
                &StringSink::default(),
            )
            .expect("park first");
    } else {
        scheduler
            .submit_async_with_images(
                &auths[0],
                7,
                "nemochonk",
                vec![1, 2],
                16,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                Arc::new(StringSink::default()),
                Box::new(|_| {}),
            )
            .expect("keep first decoding");
        paused.recv_timeout(wait).expect("first prefill");
    }
    let (done, result) = std::sync::mpsc::channel();
    submit_nemo_turn(
        &scheduler,
        &auths[1],
        vec![3, 4],
        false,
        Box::new(move |outcome| {
            done.send(outcome).expect("waiter");
            panic!("second completion panic");
        }),
    )
    .expect("second sequence");
    if shutdown {
        paused.recv_timeout(wait).expect("second prefill");
        backend.begin_shutdown();
    }
    resume.send(()).expect("resume worker");
    let error = result
        .recv_timeout(wait)
        .expect("completion")
        .expect_err("interrupted");
    if shutdown {
        assert_eq!(error, SchedulerError::Backend(BackendError::Unavailable));
    } else {
        assert!(
            matches!(error, SchedulerError::Backend(BackendError::Rejected(reason)) if reason.contains("decode_step failed with status 1 "))
        );
    }
    drop(scheduler);
    drop(backend);
    assert_eq!(
        observed.recv_timeout(wait).expect("destroy"),
        2 * NEMO_SEQ_STATE_BYTES
    );
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    std::fs::remove_dir_all(dir).expect("remove test directory");
}

#[test]
fn nemo_packed_cancel_panic_keeps_both_leases() {
    panic_with_two_live_sequences(false);
}

#[test]
fn nemo_shutdown_panic_keeps_parked_and_active_leases() {
    panic_with_two_live_sequences(true);
}

struct RejectAfterPrefillSink;

impl TokenSink for RejectAfterPrefillSink {
    fn emit(&self, _token_id: u32, _text: &str, index: u32, _flags: u32) -> bool {
        // Accept prefill token (index 0), then simulate client disconnect on the
        // first token of the 4-token speculative verify step (index 1).
        index == 0
    }
}

struct MultiSpecMockEngine {
    cb_errors: AtomicUsize,
}

unsafe extern "C" fn multi_spec_step(
    ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: `ctx` and `batch` are borrowed for the synchronous call.
    let engine = unsafe { &*(ctx as *const MultiSpecMockEngine) };
    let batch = unsafe { &*batch };
    for idx in 0..(batch.n_slots as usize) {
        let slot = batch.slots[idx];
        if slot.kind == HM_STEP_KIND_CANCEL {
            continue;
        }
        if slot.kind == HM_STEP_KIND_PREFILL {
            let text = b"A";
            let ev = HmTokenEvent {
                seq_id: slot.seq_id,
                token_id: 100,
                index: 0,
                flags: 1,
                step_id: batch.step_id,
                text: text.as_ptr(),
                text_len: 1,
                slot_index: idx as u32,
            };
            if unsafe { cb(cb_ctx, &ev) } != 0 {
                engine.cb_errors.fetch_add(1, Ordering::SeqCst);
                return 9;
            }
        } else {
            // Emit 4 verified speculative tokens in a single step_batch.
            for k in 0..4u32 {
                let text = b"x";
                let ev = HmTokenEvent {
                    seq_id: slot.seq_id,
                    token_id: 101 + k,
                    index: 1 + k,
                    flags: if k == 3 { HM_TOKEN_FLAG_FINAL } else { 0 },
                    step_id: batch.step_id,
                    text: text.as_ptr(),
                    text_len: 1,
                    slot_index: idx as u32,
                };
                if unsafe { cb(cb_ctx, &ev) } != 0 {
                    engine.cb_errors.fetch_add(1, Ordering::SeqCst);
                    return 9;
                }
            }
        }
    }
    0
}

#[test]
fn ffi_spec_multi_token_disconnect_does_not_abort_step_or_break_backend() {
    let engine = MultiSpecMockEngine {
        cb_errors: AtomicUsize::new(0),
    };
    let ctx = &engine as *const MultiSpecMockEngine as *mut c_void;
    // SAFETY: `engine` outlives `backend` in this test.
    let backend: Arc<dyn Backend> = Arc::new(unsafe { FfiBackend::new(ctx, multi_spec_step) });
    let (dir, auth, scheduler) = scheduler_for(backend.clone());
    // First request disconnects on the very first token; callback must accept
    // all remaining speculative tokens in the step without returning non-zero.
    let first = scheduler.submit_batch(
        &auth,
        7,
        "halomesh-model",
        vec![1, 2, 3, 4],
        8,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &RejectAfterPrefillSink,
    );
    assert!(
        matches!(
            first,
            Err(SchedulerError::Backend(BackendError::Rejected(_)))
        ),
        "sink rejection must fail only the disconnected request: {first:?}"
    );
    assert_eq!(engine.cb_errors.load(Ordering::SeqCst), 0);
    assert!(
        backend.is_available(),
        "client disconnect must never mark the backend broken"
    );
    // Second request must still succeed cleanly!
    let sink = StringSink::default();
    let second = scheduler.submit_batch(
        &auth,
        7,
        "halomesh-model",
        vec![1, 2, 3, 4],
        8,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &sink,
    );
    assert!(
        second.is_ok(),
        "subsequent request must succeed: {second:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_live_attach_prefix_ignores_software_match_for_short_prompt() {
    let engine = MockEngine::new(
        vec![
            ScriptedToken {
                token_id: 1,
                text: "a",
                flags: 3,
            },
            ScriptedToken {
                token_id: 2,
                text: "b",
                flags: 3,
            },
        ],
        None,
        0,
    );
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: Some(mock_set_images),
        set_seq_sampling: Some(mock_sampling),
        attach_prefix: Some(mock_attach),
        seed_drafts: None,
        set_text_mode: None,
    };
    let backend = mock_backend(&engine, ext);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let tokens: Vec<u32> = (1..=30).collect();
    for (matched, expected_text) in [(None, "a"), (Some(29), "b")] {
        let sink = StringSink::default();
        let attach = matched.map(|matched_tokens| PrefixAttach {
            matched_tokens,
            page_ids: Vec::new(),
        });
        let result = scheduler
            .submit_batch(
                &auth,
                7,
                "halomesh-model",
                tokens.clone(),
                1,
                false,
                attach,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            )
            .expect("short prompt with live prefix cache");
        assert_eq!(result.cache_hit_tokens, 0);
        assert_eq!(result.input_tokens, 30);
        assert_eq!(sink.text.lock().expect("text").as_str(), expected_text);
    }
    let steps = engine.steps.lock().expect("steps").clone();
    let prefills: Vec<_> = steps
        .iter()
        .filter(|step| step.kind == HM_STEP_KIND_PREFILL)
        .collect();
    assert_eq!(prefills.len(), 2);
    for step in prefills {
        assert_eq!(
            step.pos, 0,
            "software prefix match must not leak into GPU slot.pos"
        );
        assert_eq!(step.token_count, 30);
        assert_eq!(
            step.slot_flags & HM_STEP_FLAG_FIRST_PREFILL,
            HM_STEP_FLAG_FIRST_PREFILL
        );
        assert_eq!(
            step.slot_flags & HM_STEP_FLAG_LAST_CHUNK,
            HM_STEP_FLAG_LAST_CHUNK
        );
    }
    let staged = engine.staged.lock().expect("staged");
    assert_eq!(staged.len(), 2);
    for (slot, chunk) in staged.iter() {
        assert_eq!(*slot, HM_PREFILL_RING_SLOT);
        assert_eq!(*chunk, tokens);
    }
    assert!(
        engine.attach_calls.lock().expect("attach_calls").is_empty(),
        "prompts below the live prefix minimum must not call attach_prefix"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_mixed_batch_packs_prefill_decode_and_cancel_in_one_step() {
    assert_eq!(DEFAULT_MIXED_PREFILL_CHUNK, 256);
    let engine = BatchMockEngine::new(60)
        .with_first_step_delay(Duration::from_millis(100))
        .with_step_delay(Duration::from_millis(2));
    let backend = batch_backend_opts(&engine, batch_ext(), true, 16);
    let (dir, auth, scheduler) = scheduler_for(backend);

    let mut decoder_handles = Vec::new();
    let mut cancel_flags: HashMap<u32, Arc<AtomicBool>> = HashMap::new();
    for thread_index in 0..3 {
        let flag = Arc::new(AtomicBool::new(false));
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let cancel_flag = flag.clone();
        decoder_handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                60,
                false,
                None,
                None,
                cancel_flag,
                &sink,
            );
            let text = sink.text.lock().expect("text").clone();
            (result, text)
        }));
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let records = engine.records();
            let ids: HashSet<u32> = records
                .iter()
                .flat_map(|record| record.slots.iter())
                .filter(|slot| slot.kind == HM_STEP_KIND_DECODE)
                .map(|slot| slot.seq_id)
                .collect();
            if ids.len() > thread_index {
                let new_id = ids
                    .iter()
                    .copied()
                    .find(|id| !cancel_flags.contains_key(id))
                    .expect("new decoder seq id");
                cancel_flags.insert(new_id, flag.clone());
                break;
            }
            assert!(
                Instant::now() < deadline,
                "decoder {thread_index} did not start"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let decoder_seqs: HashSet<u32> = cancel_flags.keys().copied().collect();
    assert_eq!(decoder_seqs.len(), 3);

    let scheduler_long = scheduler.clone();
    let auth_long = auth.clone();
    let long_handle = std::thread::spawn(move || {
        let sink = StringSink::default();
        let result = scheduler_long.submit_batch(
            &auth_long,
            7,
            "halomesh-model",
            vec![9u32; 4096],
            60,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &sink,
        );
        let text = sink.text.lock().expect("text").clone();
        (result, text)
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let long_seq = loop {
        let records = engine.records();
        if let Some(seq_id) = records
            .iter()
            .flat_map(|record| record.slots.iter())
            .find(|slot| slot.kind == HM_STEP_KIND_PREFILL && !decoder_seqs.contains(&slot.seq_id))
            .map(|slot| slot.seq_id)
        {
            break seq_id;
        }
        assert!(
            Instant::now() < deadline,
            "long prefill did not start mixing"
        );
        std::thread::sleep(Duration::from_millis(1));
    };

    let cancel_target = *decoder_seqs.iter().min().expect("decoder seq");
    let cancel_flag = cancel_flags[&cancel_target].clone();
    engine.arm_cancel(cancel_target, cancel_flag, true);

    let (long_result, long_text) = long_handle.join().expect("join long request");
    let long_result = long_result.expect("long prefill must finish");
    assert_eq!(long_result.finish_reason, FinishReason::Stop);
    assert_eq!(long_result.input_tokens, 4096);
    assert_eq!(long_result.output_tokens, 60);
    assert_eq!(long_text.len(), 60);

    let mut cancelled = 0;
    for handle in decoder_handles {
        let (result, text) = handle.join().expect("join decoder");
        match result {
            Err(SchedulerError::Backend(BackendError::Cancelled)) => cancelled += 1,
            Ok(result) => {
                assert_eq!(result.finish_reason, FinishReason::Stop);
                assert_eq!(result.output_tokens, 60);
                assert_eq!(text.len(), 60);
            }
            other => panic!("unexpected decoder result: {other:?}"),
        }
    }
    assert_eq!(cancelled, 1, "exactly the armed decoder must cancel");

    let records = engine.records();
    for record in &records {
        let Some(prefill) = record.slots.first().copied() else {
            continue;
        };
        if record.batch_flags & HM_BATCH_FLAG_PREFILL_RING == 0
            || prefill.kind != HM_STEP_KIND_PREFILL
        {
            continue;
        }
        let chunk = usize::from(prefill.token_count);
        assert_eq!(prefill.token_offset, 0);
        assert!((1..=HM_MIXED_PREFILL_CHUNK_MAX).contains(&chunk));
        let decode_count = record
            .slots
            .iter()
            .filter(|slot| slot.kind == HM_STEP_KIND_DECODE)
            .count();
        if decode_count > 0 {
            assert!(
                prefill.total_prompt_tokens > 0,
                "text-only non-resumed mixed prefill passes total_prompt_tokens for prompt_block"
            );
            assert_eq!(
                prefill.late_flags, 0,
                "mixed prefill cannot skip late layers"
            );
        }
        let cancel_count = record
            .slots
            .iter()
            .filter(|slot| slot.kind == HM_STEP_KIND_CANCEL)
            .count();
        assert_eq!(record.n_inline_tokens, 0);
        assert_eq!(record.token_ring_count as usize, chunk + decode_count);
        assert_eq!(record.ring_tokens.len(), chunk + decode_count);
        assert_eq!(record.slots.len(), 1 + decode_count + cancel_count);
        assert!(
            record.slots[1..1 + decode_count]
                .iter()
                .all(|slot| slot.kind == HM_STEP_KIND_DECODE)
        );
        assert!(
            record.slots[1 + decode_count..]
                .iter()
                .all(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        );
        for (decode_index, slot) in record.slots[1..1 + decode_count].iter().enumerate() {
            assert_eq!(slot.token_offset, (chunk + decode_index) as u16);
            assert_eq!(slot.token_count, 1);
            assert_eq!(slot.flags, HM_STEP_FLAG_EMIT);
            let packed = record.ring_tokens[usize::from(slot.token_offset)];
            assert_eq!(
                packed / 1000,
                slot.seq_id,
                "packed decode token must belong to its sequence"
            );
        }
    }

    let mixed_cancel = records
        .iter()
        .find(|record| {
            record.batch_flags & HM_BATCH_FLAG_PREFILL_RING != 0
                && record
                    .slots
                    .first()
                    .is_some_and(|slot| slot.kind == HM_STEP_KIND_PREFILL)
                && record
                    .slots
                    .iter()
                    .filter(|slot| slot.kind == HM_STEP_KIND_DECODE)
                    .count()
                    >= 2
                && record
                    .slots
                    .iter()
                    .any(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        })
        .expect("mixed prefill+decode step must piggyback the pending cancel");
    let mixed_chunk = usize::from(mixed_cancel.slots[0].token_count);
    assert_eq!(mixed_cancel.slots[0].seq_id, long_seq);
    assert!((1..=HM_MIXED_PREFILL_CHUNK_MAX).contains(&mixed_chunk));
    let mixed_decodes = mixed_cancel
        .slots
        .iter()
        .filter(|slot| slot.kind == HM_STEP_KIND_DECODE)
        .count();
    assert_eq!(
        mixed_cancel.token_ring_count as usize,
        mixed_chunk + mixed_decodes
    );
    assert!(
        mixed_cancel.ring_tokens[..mixed_chunk]
            .iter()
            .all(|&token| token == 9)
    );
    assert!(
        mixed_cancel
            .slots
            .iter()
            .any(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == cancel_target)
    );

    let long_prefills: Vec<&BatchRecord> = records
        .iter()
        .filter(|record| {
            record
                .slots
                .first()
                .is_some_and(|slot| slot.kind == HM_STEP_KIND_PREFILL && slot.seq_id == long_seq)
        })
        .collect();
    let mut expected_pos = 0usize;
    for (index, record) in long_prefills.iter().enumerate() {
        let slot = record.slots[0];
        let chunk = usize::from(slot.token_count);
        assert!((1..=HM_MIXED_PREFILL_CHUNK_MAX).contains(&chunk));
        assert_eq!(slot.pos, expected_pos as u32);
        expected_pos += chunk;
        let is_last = expected_pos == 4096;
        assert_eq!(slot.flags & HM_STEP_FLAG_FIRST_PREFILL != 0, index == 0);
        assert_eq!(slot.flags & HM_STEP_FLAG_LAST_CHUNK != 0, is_last);
        assert_eq!(slot.flags & HM_STEP_FLAG_EMIT != 0, is_last);
        assert!(
            record
                .ring_tokens
                .iter()
                .take(chunk)
                .all(|&token| token == 9)
        );
    }
    assert_eq!(
        expected_pos, 4096,
        "latency-budgeted mixed chunks must cover the whole prompt"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_mixed_prefill_chunk_256_keeps_solo_prefill_at_full_4096() {
    let engine = BatchMockEngine::new(1);
    let backend = batch_backend_with(&engine, batch_ext(), true, Some(16), Some(256));
    let (dir, auth, scheduler) = scheduler_for(backend);
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![5u32; 4096],
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &sink,
        )
        .expect("solo prefill must succeed");
    assert_eq!(result.finish_reason, FinishReason::Stop);
    assert_eq!(result.input_tokens, 4096);
    assert_eq!(sink.tokens.load(Ordering::Relaxed), 1);
    let staged = engine.staged.lock().expect("staged");
    assert_eq!(staged.len(), 1);
    assert_eq!(staged[0].0, HM_PREFILL_RING_SLOT);
    assert_eq!(staged[0].1.len(), HM_PREFILL_RING_CHUNK_SOLO);
    drop(staged);
    let records = engine.records();
    let prefills: Vec<&BatchRecord> = records
        .iter()
        .filter(|record| {
            record
                .slots
                .first()
                .is_some_and(|slot| slot.kind == HM_STEP_KIND_PREFILL)
        })
        .collect();
    assert_eq!(prefills.len(), 1);
    assert_eq!(
        prefills[0].slots[0].token_count as usize,
        HM_PREFILL_RING_CHUNK_SOLO
    );
    assert_eq!(
        prefills[0].token_ring_count as usize,
        HM_PREFILL_RING_CHUNK_SOLO
    );
    assert_eq!(
        prefills[0].ring_tokens,
        vec![5u32; HM_PREFILL_RING_CHUNK_SOLO]
    );
    // Solo text prefill advertises its absolute prompt length and asks the
    // engine to skip late layers (YCOS) for the final prompt chunk.
    assert_eq!(
        prefills[0].slots[0].total_prompt_tokens,
        HM_PREFILL_RING_CHUNK_SOLO as u32
    );
    assert_eq!(
        prefills[0].slots[0].late_flags,
        HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_sixteen_concurrent_decodes_complete_without_leaks() {
    let engine = BatchMockEngine::new(40).with_first_step_delay(Duration::from_millis(150));
    let backend = batch_backend_opts(&engine, batch_ext(), false, 16);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let (tx, rx) = std::sync::mpsc::channel();
    let barrier = Arc::new(std::sync::Barrier::new(16));
    for _ in 0..16 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        let tx = tx.clone();
        std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                64,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            );
            let text = sink.text.lock().expect("text").clone();
            let tokens = sink.tokens.load(Ordering::Relaxed);
            let _ = tx.send((result, text, tokens));
        });
    }
    drop(tx);
    let mut first_chars = HashSet::new();
    for _ in 0..16 {
        let (result, text, tokens) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("16 concurrent decodes must not deadlock");
        let result = result.expect("concurrent decode must succeed");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert_eq!(result.output_tokens, 40);
        assert_eq!(tokens, 40);
        assert_eq!(text.len(), 40);
        let first = *text.as_bytes().first().expect("text byte");
        assert!(
            text.as_bytes().iter().all(|&byte| byte == first),
            "sequence routing mixed tokens: {text}"
        );
        first_chars.insert(first);
    }
    assert_eq!(
        first_chars.len(),
        16,
        "each sequence must get its own output"
    );
    assert_eq!(
        engine.max_batch_n_slots.load(Ordering::Relaxed),
        16,
        "all 16 sequences must share a decode batch"
    );
    assert_eq!(scheduler.running(), 0, "no sequence lease leaked");
    let records = engine.records();
    let cancels = records
        .iter()
        .flat_map(|record| record.slots.iter())
        .filter(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        .count();
    assert_eq!(cancels, 16, "every finished sequence must release its KV");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_default_batch_seqs_runs_32_concurrent_decodes_without_leaks() {
    assert_eq!(DEFAULT_MAX_BATCH_SEQS, 64);
    let engine = BatchMockEngine::new(40).with_first_step_delay(Duration::from_millis(250));
    let backend = batch_backend_default(&engine, batch_ext(), false);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let (tx, rx) = std::sync::mpsc::channel();
    let barrier = Arc::new(std::sync::Barrier::new(32));
    let mut handles = Vec::new();
    for _ in 0..32 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        let tx = tx.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                64,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            );
            let text = sink.text.lock().expect("text").clone();
            let tokens = sink.tokens.load(Ordering::Relaxed);
            let _ = tx.send((result, text, tokens));
        }));
    }
    drop(tx);
    let mut first_chars = HashSet::new();
    for _ in 0..32 {
        let (result, text, tokens) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("32 concurrent decodes must not deadlock");
        let result = result.expect("concurrent decode must succeed");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert_eq!(result.output_tokens, 40);
        assert_eq!(tokens, 40);
        assert_eq!(text.len(), 40);
        let first = *text.as_bytes().first().expect("text byte");
        assert!(
            text.as_bytes().iter().all(|&byte| byte == first),
            "sequence routing mixed tokens: {text}"
        );
        first_chars.insert(first);
    }
    for handle in handles {
        handle.join().expect("join");
    }
    assert_eq!(
        first_chars.len(),
        32,
        "each sequence must get its own output"
    );
    assert_eq!(
        engine.max_batch_n_slots.load(Ordering::Relaxed),
        32,
        "all 32 sequences must share a decode batch by default"
    );
    assert_eq!(scheduler.running(), 0, "no sequence lease leaked");
    let records = engine.records();
    let cancels = records
        .iter()
        .flat_map(|record| record.slots.iter())
        .filter(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        .count();
    assert_eq!(cancels, 32, "every finished sequence must release its KV");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_max_batch_seqs_runs_64_concurrent_decodes_without_leaks() {
    let engine = BatchMockEngine::new(80).with_first_step_delay(Duration::from_millis(250));
    let backend = batch_backend_opts(&engine, batch_ext(), false, 64);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let (tx, rx) = std::sync::mpsc::channel();
    let barrier = Arc::new(std::sync::Barrier::new(64));
    let mut handles = Vec::new();
    for _ in 0..64 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        let tx = tx.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                120,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            );
            let text = sink.text.lock().expect("text").clone();
            let tokens = sink.tokens.load(Ordering::Relaxed);
            let _ = tx.send((result, text, tokens));
        }));
    }
    drop(tx);
    for _ in 0..64 {
        let (result, text, tokens) = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("64 concurrent decodes must not deadlock");
        let result = result.expect("concurrent decode must succeed");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert_eq!(result.output_tokens, 80);
        assert_eq!(tokens, 80);
        assert_eq!(text.len(), 80);
        let first = *text.as_bytes().first().expect("text byte");
        assert!(
            text.as_bytes().iter().all(|&byte| byte == first),
            "sequence routing mixed tokens: {text}"
        );
    }
    for handle in handles {
        handle.join().expect("join");
    }
    assert_eq!(
        engine.max_batch_n_slots.load(Ordering::Relaxed),
        64,
        "all 64 sequences must share a decode batch"
    );
    assert_eq!(scheduler.running(), 0, "no sequence lease leaked");
    let records = engine.records();
    let cancels = records
        .iter()
        .flat_map(|record| record.slots.iter())
        .filter(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        .count();
    assert_eq!(cancels, 64, "every finished sequence must release its KV");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_limits_cover_256_agents_and_batch_verify_cap() {
    assert_eq!(HM_STEP_MAX_SLOTS, 256);
    assert_eq!(DEFAULT_MAX_SEQS, 256);
    assert_eq!(DEFAULT_MAX_BATCH_SEQS, 64);
    assert_eq!(DEFAULT_SUFFIX_MAX_K, 128);
    assert_eq!(MAX_SUFFIX_K, 512);
    assert_eq!(MAX_VERIFY_TOKENS_PER_BATCH, 512);
}

#[test]
fn ffi_session_park_restore_is_tenant_scoped_and_purged_on_revoke() {
    let engine = BatchMockEngine::new(100);
    let backend = batch_backend(&engine, batch_ext());
    let (dir, auths, scheduler) = scheduler_with_users(backend, &[7, 8]);
    let auth7 = auths[0].clone();
    let auth8 = auths[1].clone();
    let model_id = model_scope_id("halomesh-model");
    let tok_hash = scheduler.config().tokenizer_fingerprint;
    let session_id = [0xAB; 16];
    let key7 = SessionKey::new(7, model_id, tok_hash, session_id);
    let key8 = SessionKey::new(8, model_id, tok_hash, session_id);
    let park = |key: SessionKey| SessionRequest {
        key,
        park_on_finish: true,
    };

    // Turn 1: user 7 parks seq 1 instead of cancelling its KV.
    let sink1 = StringSink::default();
    let result1 = scheduler
        .submit_batch_with_session(
            &auth7,
            7,
            "halomesh-model",
            vec![1, 2, 3, 4],
            2,
            park(key7),
            &sink1,
        )
        .expect("turn 1");
    assert_eq!(result1.finish_reason, FinishReason::Length);
    assert_eq!(result1.output_tokens, 2);
    let records = engine.records();
    let cancels_seq1 = records
        .iter()
        .flat_map(|record| record.slots.iter())
        .filter(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 1)
        .count();
    assert_eq!(cancels_seq1, 0, "parked sequence must not be cancelled");

    // Turn 2: matching continuation resumes seq 1 at pos 6 without FIRST_PREFILL.
    let prompt2 = vec![1, 2, 3, 4, 1000, 1001, 9, 9];
    let sink2 = StringSink::default();
    let result2 = scheduler
        .submit_batch_with_session(
            &auth7,
            7,
            "halomesh-model",
            prompt2.clone(),
            2,
            park(key7),
            &sink2,
        )
        .expect("turn 2");
    assert_eq!(result2.output_tokens, 2);
    let records = engine.records();
    let resumed = records
        .iter()
        .find(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.seq_id == 1 && slot.kind == HM_STEP_KIND_PREFILL && slot.pos == 6)
        })
        .expect("continuation must resume at parked position");
    assert_eq!(resumed.slots[0].pos, 6);
    assert_eq!(resumed.slots[0].token_count, 2);
    assert_eq!(resumed.slots[0].flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(resumed.ring_tokens, vec![9, 9]);

    // Turn 3: user 8 reuses the same session id bytes but must get a fresh seq.
    let sink3 = StringSink::default();
    let result3 = scheduler
        .submit_batch_with_session(
            &auth8,
            8,
            "halomesh-model",
            vec![7, 7, 7, 7],
            2,
            park(key8),
            &sink3,
        )
        .expect("turn 3");
    assert_eq!(result3.output_tokens, 2);
    let records = engine.records();
    assert!(
        records
            .iter()
            .flat_map(|record| record.slots.iter())
            .any(|slot| slot.kind == HM_STEP_KIND_PREFILL
                && slot.seq_id == 2
                && slot.pos == 0
                && slot.flags & HM_STEP_FLAG_FIRST_PREFILL != 0)
    );
    assert!(
        !records
            .iter()
            .flat_map(|record| record.slots.iter())
            .any(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 1),
        "another tenant's session must never evict user 7's parked state"
    );

    // Revocation purge cancels user 7's parked engine sequence immediately.
    let removed = scheduler.purge_user(7);
    assert!(removed >= 1, "purge must remove parked/speculation state");
    let records = engine.records();
    assert!(
        records
            .iter()
            .flat_map(|record| record.slots.iter())
            .any(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 1),
        "purged parked state must cancel its engine sequence"
    );

    // Turn 4: user 7's purged state cannot resume; a fresh seq 3 is prefilled.
    let sink4 = StringSink::default();
    let result4 = scheduler
        .submit_batch_with_session(
            &auth7,
            7,
            "halomesh-model",
            vec![1, 2, 3, 4, 1000, 1001, 9, 9, 1002, 1003, 5],
            2,
            SessionRequest {
                key: key7,
                park_on_finish: false,
            },
            &sink4,
        )
        .expect("turn 4");
    assert_eq!(result4.output_tokens, 2);
    let records = engine.records();
    let fresh = records
        .iter()
        .find(|record| record.slots[0].kind == HM_STEP_KIND_PREFILL && record.slots[0].seq_id == 3)
        .expect("post-purge request must use a fresh sequence");
    assert_eq!(fresh.slots[0].pos, 0);
    assert_ne!(fresh.slots[0].flags & HM_STEP_FLAG_FIRST_PREFILL, 0);

    // Turn 5: user 8's parked state survived user 7's purge and resumes.
    let sink5 = StringSink::default();
    let result5 = scheduler
        .submit_batch_with_session(
            &auth8,
            8,
            "halomesh-model",
            vec![7, 7, 7, 7, 2000, 2001, 8],
            2,
            park(key8),
            &sink5,
        )
        .expect("turn 5");
    assert_eq!(result5.output_tokens, 2);
    let records = engine.records();
    let resumed8 = records
        .iter()
        .find(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.seq_id == 2 && slot.kind == HM_STEP_KIND_PREFILL && slot.pos == 6)
        })
        .expect("user 8 session must survive user 7 purge");
    assert_eq!(resumed8.slots[0].flags & HM_STEP_FLAG_FIRST_PREFILL, 0);
    assert_eq!(resumed8.ring_tokens, vec![8]);

    // Turn 6: a prefix mismatch cancels the stale parked seq 2 and opens seq 4.
    let sink6 = StringSink::default();
    let result6 = scheduler
        .submit_batch_with_session(
            &auth8,
            8,
            "halomesh-model",
            vec![5u32; 8],
            2,
            SessionRequest {
                key: key8,
                park_on_finish: false,
            },
            &sink6,
        )
        .expect("turn 6");
    assert_eq!(result6.output_tokens, 2);
    let records = engine.records();
    assert!(
        records
            .iter()
            .flat_map(|record| record.slots.iter())
            .any(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 2)
    );
    assert!(records.iter().any(|record| {
        record.slots[0].kind == HM_STEP_KIND_PREFILL && record.slots[0].seq_id == 4
    }));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_seed_drafts_disabled_skips_owner_history() {
    let native_off = std::env::var("HALOMESH_SUFFIX_MAX_K").as_deref() == Ok("0");
    if !native_off {
        let status = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", "ffi_seed_drafts_disabled_skips_owner_history"])
            .env("HALOMESH_SUFFIX_MAX_K", "0")
            .status()
            .expect("zero-limit worker");
        assert!(status.success());
    }
    for (spec, ext) in [
        (native_off, batch_ext_with_seed_drafts()),
        (true, batch_ext()),
    ] {
        let engine = BatchMockEngine::new(100);
        // SAFETY: the mock outlives the worker and all callbacks.
        let backend = unsafe {
            FfiBackend::new(&engine as *const _ as *mut c_void, batch_mock_step)
                .with_extensions(ext)
                .with_spec_enabled(spec)
        };
        let (dir, auths, scheduler) = scheduler_with_budget(
            Arc::new(backend),
            &[7],
            512 * 1024 * 1024,
            SchedulerConfig::default(),
        );
        let scope = SpecScope {
            user_id: 7,
            model_id: model_scope_id("halomesh-model"),
            tokenizer_hash: scheduler.config().tokenizer_fingerprint,
        };
        assert!(!scheduler.supports_seed_drafts());
        let store = scheduler.speculator();
        let tail = [9, 9, 9, 9, 1000];
        let mut guard = store.lock().expect("suffix index");
        guard.commit_tokens(scope, &[9, 9, 9, 9, 1000, 42]);
        let (_, rx) = submit_async_request(&scheduler, &auths[0], 7, vec![9; 4], 3, None, None);
        let result = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(result.output_tokens, 3);
        assert!(engine.seeds().is_empty());
        assert_eq!(guard.query(scope, &tail).unwrap().draft_tokens, [42]);
        assert!(guard.query(scope, &[9, 9, 1000, 1001]).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn ffi_seed_drafts_suffix_and_commit_steps() {
    let engine = BatchMockEngine::new(100);
    let backend = batch_backend_with(&engine, batch_ext_with_seed_drafts(), false, Some(16), None);
    let config = SchedulerConfig {
        suffix_max_k: 3,
        ..SchedulerConfig::default()
    };
    let (dir, auths, scheduler) = scheduler_with_budget(backend, &[7], 512 * 1024 * 1024, config);
    let auth = &auths[0];
    let scope = SpecScope {
        user_id: 7,
        model_id: model_scope_id("halomesh-model"),
        tokenizer_hash: scheduler.config().tokenizer_fingerprint,
    };
    {
        let mut speculator = scheduler.speculator().lock().expect("speculator");
        speculator.commit_tokens(scope, &[9, 9, 9, 9, 1000, 42, 43, 44]);
    }
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch(
            auth,
            7,
            "halomesh-model",
            vec![9, 9, 9, 9],
            3,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &sink,
        )
        .expect("seeded request");
    assert_eq!(result.finish_reason, FinishReason::Length);
    assert_eq!(result.output_tokens, 3);

    let seeds = engine.seeds();
    assert!(
        seeds.iter().any(|seed| {
            seed.source == HM_DRAFT_SOURCE_SUFFIX
                && seed.seq_id == 1
                && seed.tokens == vec![42, 43, 44]
        }),
        "suffix speculator draft must reach hm_engine_seed_drafts: {seeds:?}"
    );
    // Emitted tokens were committed after each engine step.
    let plan = scheduler
        .speculator()
        .lock()
        .expect("speculator")
        .query(scope, &[42, 43, 44, 9, 9, 9, 9, 1000])
        .expect("step commits visible");
    assert_eq!(plan.draft_tokens, vec![1001, 1002]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_seed_drafts_prefers_dsml_template_over_suffix() {
    let tokenizer = test_tokenizer();
    let request: ChatRequest = serde_json::from_str(
        r#"{"model":"halomesh-model","messages":[{"role":"user","content":"read a.rs"}],"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]}"#,
    )
    .expect("request");
    let plan = Arc::new(DsmlTemplatePlan::build(&request, &tokenizer).expect("template plan"));
    let draft = plan
        .drafts()
        .iter()
        .find(|draft| draft.marker_tokens.len() > 1)
        .expect("multi-token marker");
    let marker = draft.marker_tokens.clone();
    let expected = draft.draft_tokens.clone();
    let prompt = marker[..marker.len() - 1].to_vec();
    let marker_last = *marker.last().expect("marker tail");

    // Pre-seed a suffix that also matches the marker; the template must win.
    let engine = BatchMockEngine::new(100).with_emit_tokens(vec![marker_last, 999_999]);
    let backend = batch_backend_with(&engine, batch_ext_with_seed_drafts(), false, Some(16), None);
    let (dir, auths, scheduler) =
        scheduler_with_budget(backend, &[7], 512 * 1024 * 1024, SchedulerConfig::default());
    let scope = SpecScope {
        user_id: 7,
        model_id: model_scope_id("halomesh-model"),
        tokenizer_hash: scheduler.config().tokenizer_fingerprint,
    };
    let mut preseed = marker.clone();
    preseed.extend([555, 556]);
    scheduler
        .speculator()
        .lock()
        .expect("speculator")
        .commit_tokens(scope, &preseed);

    let (sink, rx) = submit_async_request(&scheduler, &auths[0], 7, prompt, 2, None, Some(plan));
    let result = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("template request completion")
        .expect("template request");
    assert_eq!(result.output_tokens, 2);
    assert_eq!(sink.tokens.load(Ordering::Relaxed), 2);

    let seeds = engine.seeds();
    assert_eq!(
        seeds.len(),
        1,
        "only the first decode step seeds: {seeds:?}"
    );
    assert_eq!(seeds[0].seq_id, 1);
    assert_eq!(seeds[0].source, HM_DRAFT_SOURCE_TEMPLATE);
    assert_eq!(seeds[0].tokens, expected);
    let _ = std::fs::remove_dir_all(&dir);
}

fn decode_step_with_slots(engine: &BatchMockEngine, slots: usize) -> Option<BatchRecord> {
    engine.records().into_iter().find(|record| {
        record.slots.len() == slots
            && record
                .slots
                .iter()
                .all(|slot| slot.kind == HM_STEP_KIND_DECODE)
    })
}

#[test]
fn ffi_decode_slots_group_shared_prefix_cohorts() {
    let engine = BatchMockEngine::new(30).with_first_step_delay(Duration::from_millis(200));
    let backend = batch_backend_opts(&engine, batch_ext(), false, 16);
    let (dir, auth, scheduler) = scheduler_for(backend);
    let common_a: Vec<u32> = (1..=128).collect();
    let common_b: Vec<u32> = (1001..=1128).collect();
    let prompt_a1 = common_a.clone();
    let mut prompt_a2 = common_a.clone();
    prompt_a2.push(501);
    let prompt_b1 = common_b.clone();
    let mut prompt_b2 = common_b.clone();
    prompt_b2.push(502);

    let (_sink_a1, rx_a1) = submit_async_request(&scheduler, &auth, 7, prompt_a1, 32, None, None);
    engine.wait_for_steps(1);
    let (_sink_b1, rx_b1) = submit_async_request(&scheduler, &auth, 7, prompt_b1, 32, None, None);
    let (_sink_a2, rx_a2) = submit_async_request(&scheduler, &auth, 7, prompt_a2, 32, None, None);
    let (_sink_b2, rx_b2) = submit_async_request(&scheduler, &auth, 7, prompt_b2, 32, None, None);
    for rx in [rx_a1, rx_b1, rx_a2, rx_b2] {
        rx.recv_timeout(Duration::from_secs(10))
            .expect("cohort request completion")
            .expect("cohort request");
    }
    let record = decode_step_with_slots(&engine, 4).expect("four-sequence decode step");
    let order: Vec<u32> = record.slots.iter().map(|slot| slot.seq_id).collect();
    // Admission order A1, B1, A2, B2; same-prefix cohorts become contiguous.
    assert_ne!(order, vec![1, 2, 3, 4], "cohorts must be reordered");
    let pos1 = order.iter().position(|&id| id == 1).expect("seq 1");
    let pos2 = order.iter().position(|&id| id == 2).expect("seq 2");
    let pos3 = order.iter().position(|&id| id == 3).expect("seq 3");
    let pos4 = order.iter().position(|&id| id == 4).expect("seq 4");
    assert_eq!(
        pos1.abs_diff(pos3),
        1,
        "cohort A must be contiguous: {order:?}"
    );
    assert_eq!(
        pos2.abs_diff(pos4),
        1,
        "cohort B must be contiguous: {order:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_decode_slots_never_mix_tenants_in_one_cohort() {
    let engine = BatchMockEngine::new(10).with_first_step_delay(Duration::from_millis(200));
    let backend = batch_backend_opts(&engine, batch_ext(), false, 16);
    let (dir, auths, scheduler) = scheduler_with_users(backend, &[7, 8]);
    let prompt: Vec<u32> = (1..=128).collect();
    let (_s1, rx1) = submit_async_request(&scheduler, &auths[0], 7, prompt.clone(), 12, None, None);
    engine.wait_for_steps(1);
    let (_s2, rx2) = submit_async_request(&scheduler, &auths[1], 8, prompt.clone(), 12, None, None);
    let (_s3, rx3) = submit_async_request(&scheduler, &auths[0], 7, prompt, 12, None, None);
    for rx in [rx1, rx2, rx3] {
        rx.recv_timeout(Duration::from_secs(10))
            .expect("tenant cohort completion")
            .expect("tenant cohort request");
    }
    let record = decode_step_with_slots(&engine, 3).expect("three-sequence decode step");
    let order: Vec<u32> = record.slots.iter().map(|slot| slot.seq_id).collect();
    let pos1 = order.iter().position(|&id| id == 1).expect("seq 1");
    let pos2 = order.iter().position(|&id| id == 2).expect("seq 2");
    let pos3 = order.iter().position(|&id| id == 3).expect("seq 3");
    assert_eq!(
        pos1.abs_diff(pos3),
        1,
        "same-tenant shared-prefix sequences stay adjacent: {order:?}"
    );
    assert!(
        pos2 == 0 || pos2 == 2,
        "other tenant must not sit inside the cohort: {order:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_256_agents_share_one_decode_step() {
    let engine = BatchMockEngine::new(270).with_first_step_delay(Duration::from_millis(400));
    let backend = batch_backend_opts(&engine, batch_ext(), false, 256);
    let (dir, auths, scheduler) = scheduler_with_budget(
        backend,
        &[7],
        2 * 1024 * 1024 * 1024,
        SchedulerConfig::default(),
    );
    let auth = auths[0].clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let barrier = Arc::new(std::sync::Barrier::new(256));
    let mut handles = Vec::new();
    for _ in 0..256 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        let tx = tx.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            let result = scheduler.submit_batch(
                &auth,
                7,
                "halomesh-model",
                vec![1, 2, 3, 4],
                270,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &sink,
            );
            let tokens = sink.tokens.load(Ordering::Relaxed);
            let _ = tx.send((result, tokens));
        }));
    }
    drop(tx);
    for _ in 0..256 {
        let (result, tokens) = rx
            .recv_timeout(Duration::from_secs(20))
            .expect("256-agent decode must not deadlock");
        let result = result.expect("256-agent decode must succeed");
        assert_eq!(result.finish_reason, FinishReason::Stop);
        assert_eq!(result.output_tokens, 270);
        assert_eq!(tokens, 270);
    }
    for handle in handles {
        handle.join().expect("join");
    }
    assert_eq!(
        engine.max_batch_n_slots.load(Ordering::Relaxed),
        256,
        "all 256 agents must share one decode step"
    );
    assert_eq!(scheduler.running(), 0, "no sequence lease leaked");
    let cancels = engine
        .records()
        .iter()
        .flat_map(|record| record.slots.iter())
        .filter(|slot| slot.kind == HM_STEP_KIND_CANCEL)
        .count();
    assert_eq!(cancels, 256, "every finished sequence must release its KV");
    let _ = std::fs::remove_dir_all(&dir);
}

static TEXT_MODE: AtomicU32 = AtomicU32::new(0);

unsafe extern "C" fn mock_set_text_mode(_ctx: *mut c_void, mode: u32) -> i32 {
    TEXT_MODE.store(mode, Ordering::Relaxed);
    0
}

#[tokio::test]
async fn http_streams_engine_token_ids_through_incremental_detokenizer() {
    let dir = temp_dir("token-id-http");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(52), true, false).expect("user key");
    let raw_key = user.raw_key.clone();
    let expected = "Hello world";
    let ids = test_tokenizer().encode(expected).expect("encode");
    assert!(ids.len() > 1);
    let last = ids.len() - 1;
    let script: Vec<ScriptedToken> = ids
        .iter()
        .enumerate()
        .map(|(index, &token_id)| ScriptedToken {
            token_id,
            text: "",
            flags: if index == last { 2 } else { 0 },
        })
        .collect();
    let engine = MockEngine::new(script, None, 0);
    TEXT_MODE.store(0, Ordering::Relaxed);
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: None,
        set_seq_sampling: None,
        attach_prefix: Some(mock_attach),
        seed_drafts: None,
        set_text_mode: Some(mock_set_text_mode),
    };
    let ctx = &engine as *const MockEngine as *mut c_void;
    // SAFETY: `engine` outlives the backend within this test; mock callbacks
    // never unwind and only touch `MockEngine` fields.
    let backend: Arc<dyn Backend> = Arc::new(
        unsafe { FfiBackend::new(ctx, mock_step) }
            .with_extensions(ext)
            .with_text_mode(true),
    );
    assert!(
        !backend.emits_token_text(),
        "token-id mode must disable engine text"
    );
    let state = common::make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let body = r#"{"model":"deepseek-v4.1","messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":8}"#;
    let (status, _, response) = post_chat(addr, &raw_key, body).await;
    assert_eq!(status, 200);
    assert_eq!(TEXT_MODE.load(Ordering::Relaxed), 1);
    let mut content = String::new();
    for line in response.lines() {
        let Some(rest) = line.strip_prefix("data: ") else {
            continue;
        };
        if rest == "[DONE]" {
            continue;
        }
        let json: serde_json::Value = serde_json::from_str(rest).expect("sse json");
        for field in ["content", "reasoning_content"] {
            if let Some(text) = json["choices"][0]["delta"][field].as_str() {
                content.push_str(text);
            }
        }
    }
    assert_eq!(
        content, expected,
        "API-side detokenizer must match tokenizer decode"
    );
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

async fn post_chat(addr: std::net::SocketAddr, bearer: &str, body: &str) -> (u16, String, String) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
    let message = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: Bearer {bearer}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(message.as_bytes()).await.expect("write");
    let mut bytes = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut bytes)).await;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let mut parts = text.splitn(2, "\r\n\r\n");
    let head = parts.next().unwrap_or_default().to_owned();
    let raw_body = parts.next().unwrap_or_default().as_bytes();
    let response_body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        String::from_utf8_lossy(&common::dechunk(raw_body)).into_owned()
    } else {
        String::from_utf8_lossy(raw_body).into_owned()
    };
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head, response_body)
}

fn chat_body(content: &str, stream: bool) -> String {
    let content = serde_json::to_string(content).expect("json string");
    if stream {
        format!(
            r#"{{"model":"halomesh-model","messages":[{{"role":"user","content":{content}}}],"stream":true,"stream_options":{{"include_usage":true}},"max_tokens":1}}"#
        )
    } else {
        format!(
            r#"{{"model":"halomesh-model","messages":[{{"role":"user","content":{content}}}],"stream":false,"max_tokens":1}}"#
        )
    }
}

fn stream_cached_tokens(body: &str) -> Option<(u64, u64)> {
    let mut usage = None;
    for line in body.lines() {
        let Some(rest) = line.strip_prefix("data: ") else {
            continue;
        };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(rest) else {
            continue;
        };
        if let Some(value) = json.get("usage").filter(|value| !value.is_null()) {
            usage = Some(value.clone());
        }
    }
    let usage = usage?;
    Some((
        usage["prompt_tokens"].as_u64()?,
        usage["prompt_tokens_details"]["cached_tokens"].as_u64()?,
    ))
}

#[tokio::test]
async fn http_reports_live_prefix_cache_ground_truth_cached_tokens() {
    let dir = temp_dir("live-prefix-http");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let user = keys.add_key(Some(41), true, false).expect("user key");
    let raw_key = user.raw_key.clone();
    let script: Vec<ScriptedToken> = (0..8)
        .map(|index| ScriptedToken {
            token_id: 500 + index,
            text: "a",
            flags: 3,
        })
        .collect();
    let engine = MockEngine::new(script, None, 0);
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(mock_stage),
        set_seq_images: None,
        set_seq_sampling: None,
        attach_prefix: Some(mock_attach),
        seed_drafts: None,
        set_text_mode: None,
    };
    let backend = mock_backend(&engine, ext);
    assert!(backend.uses_live_prefix_cache());
    let state = common::make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    );
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let short = "hello halo";
    for _ in 0..2 {
        let (status, _, body) = post_chat(addr, &raw_key, &chat_body(short, false)).await;
        assert_eq!(status, 200);
        let json: serde_json::Value = serde_json::from_str(&body).expect("json");
        let prompt = json["usage"]["prompt_tokens"].as_u64().expect("prompt");
        assert!(prompt < 129, "short prompt must stay below live minimum");
        assert_eq!(
            json["halomesh"]["cache_hit_tokens"]
                .as_u64()
                .expect("cached"),
            0,
            "software prefix match on a <129-token prompt is not a GPU hit"
        );
    }
    let (status, _, body) = post_chat(addr, &raw_key, &chat_body(short, true)).await;
    assert_eq!(status, 200);
    let (prompt, cached) = stream_cached_tokens(&body).expect("stream usage");
    assert!(prompt < 129);
    assert_eq!(cached, 0, "stream cached_tokens must be GPU ground truth");
    assert!(
        engine.attach_calls.lock().expect("attach_calls").is_empty(),
        "short prompts must not reach the live attach_prefix call"
    );

    let long = "word ".repeat(200);
    let (status, _, body) = post_chat(addr, &raw_key, &chat_body(&long, false)).await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    let long_prompt = json["usage"]["prompt_tokens"].as_u64().expect("prompt");
    assert!(long_prompt >= 129);
    assert_eq!(json["halomesh"]["cache_hit_tokens"], 0);

    let expected_hit = ((long_prompt - 1) / 128) * 128;
    assert!(expected_hit >= 128 && expected_hit < long_prompt);
    let (status, _, body) = post_chat(addr, &raw_key, &chat_body(&long, false)).await;
    assert_eq!(status, 200);
    let json: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(json["usage"]["prompt_tokens"].as_u64(), Some(long_prompt));
    assert_eq!(
        json["halomesh"]["cache_hit_tokens"].as_u64(),
        Some(expected_hit),
        "live cached_tokens must be the exact engine match, not the software match"
    );
    assert_eq!(
        json["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(),
        Some(expected_hit)
    );

    let (status, _, body) = post_chat(addr, &raw_key, &chat_body(&long, true)).await;
    assert_eq!(status, 200);
    let (prompt, cached) = stream_cached_tokens(&body).expect("stream usage");
    assert_eq!(prompt, long_prompt);
    assert_eq!(cached, expected_hit);

    let calls = engine.attach_calls.lock().expect("attach_calls").clone();
    assert_eq!(calls.len(), 3, "only >=129-token prompts use live attach");
    assert_eq!(calls[0].matched, 0);
    assert_eq!(calls[1].matched as u64, expected_hit);
    assert_eq!(calls[2].matched as u64, expected_hit);

    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_three_concurrent_same_scope_agents_coalesce_shared_prefix() {
    struct CoalesceMock {
        inner: BatchMockEngine,
        pending_tokens: Mutex<HashMap<u32, (u64, Vec<u32>)>>,
        captured: Mutex<Vec<(u64, Vec<u32>)>>,
    }

    unsafe extern "C" fn stage_fn(
        ctx: *mut c_void,
        slot: u32,
        tokens: *const u32,
        count: u32,
    ) -> i32 {
        // SAFETY: `ctx` points to `CoalesceMock` alive for the test.
        let mock = unsafe { &*(ctx as *const CoalesceMock) };
        unsafe {
            batch_mock_stage(
                &mock.inner as *const BatchMockEngine as *mut c_void,
                slot,
                tokens,
                count,
            )
        }
    }

    unsafe extern "C" fn attach_fn(
        ctx: *mut c_void,
        seq_id: u32,
        scope_hash: u64,
        tokens: *const u32,
        token_count: u32,
        out_matched: *mut u32,
    ) -> i32 {
        // SAFETY: `ctx` and pointers are valid for this synchronous mock call.
        let mock = unsafe { &*(ctx as *const CoalesceMock) };
        let slice = unsafe { std::slice::from_raw_parts(tokens, token_count as usize) };
        let best = {
            let captured = mock.captured.lock().expect("captured");
            captured
                .iter()
                .filter(|(scope, _)| *scope == scope_hash)
                .map(|(_, prev)| {
                    let lim = prev.len().min(slice.len()).saturating_sub(1) / 128 * 128;
                    let mut m = 0usize;
                    while m + 128 <= lim && prev[m..m + 128] == slice[m..m + 128] {
                        m += 128;
                    }
                    m as u32
                })
                .max()
                .unwrap_or(0)
        };
        mock.pending_tokens
            .lock()
            .expect("pending_tokens")
            .insert(seq_id, (scope_hash, slice.to_vec()));
        unsafe {
            *out_matched = best;
        }
        0
    }

    unsafe extern "C" fn step_fn(
        ctx: *mut c_void,
        batch: *const HmStepBatch,
        cb: HmTokenCb,
        cb_ctx: *mut c_void,
    ) -> i32 {
        // SAFETY: `ctx` and `batch` are valid for this synchronous mock call.
        let mock = unsafe { &*(ctx as *const CoalesceMock) };
        let status = unsafe {
            batch_mock_step(
                &mock.inner as *const BatchMockEngine as *mut c_void,
                batch,
                cb,
                cb_ctx,
            )
        };
        let b = unsafe { &*batch };
        for s in b.slots.iter().take(b.n_slots as usize) {
            if s.kind == HM_STEP_KIND_PREFILL
                && (s.flags & HM_STEP_FLAG_LAST_CHUNK) != 0
                && let Some((scope, toks)) = mock
                    .pending_tokens
                    .lock()
                    .expect("pending_tokens")
                    .remove(&s.seq_id)
            {
                mock.captured.lock().expect("captured").push((scope, toks));
            }
        }
        status
    }

    let mock = CoalesceMock {
        inner: BatchMockEngine::new(3).with_first_step_delay(Duration::from_millis(80)),
        pending_tokens: Mutex::new(HashMap::new()),
        captured: Mutex::new(Vec::new()),
    };
    let ext = FfiExtensions {
        stage_prefill_tokens: Some(stage_fn),
        set_seq_images: None,
        set_seq_sampling: None,
        attach_prefix: Some(attach_fn),
        seed_drafts: None,
        set_text_mode: None,
    };
    let ctx = &mock as *const CoalesceMock as *mut c_void;
    // SAFETY: `mock` lives until `scheduler` drops at end of test.
    let backend: Arc<dyn Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, step_fn)
            .with_extensions(ext)
            .with_prefix_cache(true)
            .with_mixed_batch(true)
            .with_max_batch_seqs(16)
            .with_solo_prefill_chunk(8192)
            .with_mixed_prefill_chunk(512)
    });
    let (dir, auth, scheduler) = scheduler_for(backend);

    let shared_prefix = vec![42u32; 4096];
    let barrier = Arc::new(std::sync::Barrier::new(3));
    let mut handles = Vec::new();
    for agent_idx in 0..3u32 {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        let mut prompt = shared_prefix.clone();
        prompt.extend(std::iter::repeat_n(1000 + agent_idx, 256));
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            scheduler
                .submit_batch(
                    &auth,
                    7,
                    "halomesh-model",
                    prompt,
                    3,
                    false,
                    None,
                    None,
                    Arc::new(AtomicBool::new(false)),
                    &sink,
                )
                .expect("agent must complete")
        }));
    }
    let mut results = Vec::new();
    for handle in handles {
        results.push(handle.join().expect("join"));
    }
    let mut hits: Vec<u64> = results.iter().map(|r| r.cache_hit_tokens).collect();
    hits.sort_unstable();
    assert_eq!(
        hits,
        vec![0, 4096, 4096],
        "leader warms shared prefix once; both concurrent agents must hit 4096 cached tokens"
    );
    let records = mock.inner.records();
    let total_prefill_tokens: usize = records
        .iter()
        .flat_map(|r| r.slots.iter())
        .filter(|s| s.kind == HM_STEP_KIND_PREFILL)
        .map(|s| s.token_count as usize)
        .sum();
    assert_eq!(
        total_prefill_tokens,
        4352 + 256 + 256,
        "shared 4096-token prefix must never be prefilled three times"
    );
    let first_prefill = records
        .iter()
        .find_map(|r| r.slots.iter().find(|s| s.kind == HM_STEP_KIND_PREFILL))
        .expect("first prefill record");
    assert_eq!(
        first_prefill.late_flags, HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS,
        "leader cold prefill must keep YOCO active while same-scope waiters are deferred"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn row_budget_scheduler(engine: &BatchMockEngine) -> (PathBuf, AuthContext, Arc<Scheduler>) {
    unsafe extern "C" fn accept_images(
        _: *mut c_void,
        _: u32,
        _: *const HmRuntimeImage,
        _: u32,
    ) -> i32 {
        0
    }
    let ext = FfiExtensions {
        set_seq_images: Some(accept_images),
        ..batch_ext()
    };
    let ctx = engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: each test keeps the engine alive until the scheduler drops.
    let backend = unsafe { FfiBackend::new(ctx, batch_mock_step).with_extensions(ext) }
        .with_mixed_batch(true)
        .with_solo_prefill_chunk(8192);
    scheduler_for(Arc::new(backend))
}

fn test_image() -> ImageRecord {
    ImageRecord {
        digest: [9; 32],
        media_type: "image/png".into(),
        data: vec![0x89, b'P', b'N', b'G'],
        detail: None,
    }
}

#[test]
fn ffi_row_budget_splits_images_without_losing_prompt_tokens() {
    for (len, start, count) in [
        (88_030, 76_951, 1),
        (253_952, 248_243, 1),
        (10_000, 7_500, 1),
        (12, 0, 12),
        (8192, 0, 1),
    ] {
        let engine = BatchMockEngine::new(1);
        let (dir, auth, scheduler) = row_budget_scheduler(&engine);
        let mut prompt: Vec<u32> = (0..len as u32).map(|i| i % 65_536).collect();
        prompt[start..start + count].fill(IMAGE_TOKEN_ID);
        let result = scheduler
            .submit_batch_with_images(
                &auth,
                7,
                "halomesh-model",
                prompt.clone(),
                1,
                SamplingParams::default(),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                vec![test_image(); count],
                &StringSink::default(),
            )
            .expect("vision prefill");
        assert_eq!(result.output_tokens, 1);
        let mut offset = 0;
        for record in engine.records() {
            let slot = record.slots[0];
            if slot.kind != HM_STEP_KIND_PREFILL {
                continue;
            }
            let chunk = &record.ring_tokens;
            assert_eq!(slot.pos as usize, offset);
            assert_eq!(slot.token_count as usize, chunk.len());
            assert_eq!(chunk, &prompt[offset..offset + chunk.len()]);
            let images = chunk.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
            let rows = chunk.len() - images + images * 1024;
            assert!(rows <= 8192, "{rows} rows at token {offset}");
            if offset + 8192 <= start {
                assert_eq!(chunk.len(), 8192);
            }
            if offset == 0 && start == 0 {
                assert_eq!(rows, 8192);
            }
            offset += chunk.len();
        }
        assert_eq!(offset, len);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn ffi_row_budget_reserves_replay_only_on_first_resumed_chunk() {
    let engine = BatchMockEngine::new(10);
    let (dir, auth, scheduler) = row_budget_scheduler(&engine);
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [1; 16],
        ),
        park_on_finish: true,
    };
    let turn = |prompt| {
        scheduler
            .submit_batch_with_session(
                &auth,
                7,
                "halomesh-model",
                prompt,
                1,
                session.clone(),
                &StringSink::default(),
            )
            .expect("session turn")
    };
    turn(vec![7]);
    let mut next = vec![7, 1000];
    next.extend(std::iter::repeat_n(8, 16_384));
    assert_eq!(turn(next).cache_hit_tokens, 2);
    let chunks: Vec<_> = engine
        .records()
        .into_iter()
        .map(|step| step.slots[0])
        .filter(|slot| slot.kind == HM_STEP_KIND_PREFILL)
        .map(|slot| (slot.pos, slot.token_count))
        .collect();
    assert_eq!(chunks, [(0, 1), (2, 8191), (8193, 8192), (16385, 1)]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ffi_row_budget_resumed_split_does_not_hold_other_prefills() {
    let engine = BatchMockEngine::new(10);
    let ctx = &engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the scheduler drops before the engine.
    let backend = unsafe { FfiBackend::new(ctx, batch_mock_step).with_extensions(batch_ext()) }
        .with_max_batch_seqs(1)
        .with_solo_prefill_chunk(8192);
    let (dir, auth, scheduler) = scheduler_for(Arc::new(backend));
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [2; 16],
        ),
        park_on_finish: true,
    };
    // One slot keeps the resumption and its competitor queued behind the first turn.
    let emission = engine.emit_override.lock().unwrap();
    let submit =
        |prompt, session| submit_async_request(&scheduler, &auth, 7, prompt, 1, session, None).1;
    let first = submit(vec![7], Some(session.clone()));
    let mut prompt = vec![7, 1000];
    prompt.extend(std::iter::repeat_n(8, 8192));
    let resumed = submit(prompt, Some(session));
    let other = submit(vec![9], None);
    drop(emission);
    let timeout = Duration::from_secs(5);
    first.recv_timeout(timeout).unwrap().unwrap();
    assert_eq!(
        resumed
            .recv_timeout(timeout)
            .unwrap()
            .unwrap()
            .cache_hit_tokens,
        2
    );
    other.recv_timeout(timeout).unwrap().unwrap();
    let records = engine.records();
    let split = records[1].slots[0];
    assert_eq!((split.pos, split.token_count), (2, 8191));
    assert_eq!(split.late_flags, 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ffi_row_budget_leaves_room_for_decode_alongside_images() {
    let engine = BatchMockEngine::new(3);
    let (dir, auth, scheduler) = row_budget_scheduler(&engine);
    // Hold the decoder's first emission until the image request is queued.
    let emission = engine.emit_override.lock().unwrap();
    let (_, decoder) = submit_async_request(&scheduler, &auth, 7, vec![1], 3, None, None);
    let (tx, rx) = std::sync::mpsc::channel();
    scheduler
        .submit_async_with_images(
            &auth,
            7,
            "halomesh-model",
            vec![IMAGE_TOKEN_ID; 8],
            1,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            vec![test_image(); 8],
            None,
            None,
            Arc::new(StringSink::default()),
            Box::new(move |result| tx.send(result).unwrap()),
        )
        .unwrap();
    drop(emission);
    let timeout = Duration::from_secs(5);
    let images = rx.recv_timeout(timeout).unwrap().unwrap();
    let decoded = decoder.recv_timeout(timeout).unwrap().unwrap();
    assert_eq!(images.output_tokens, 1);
    assert_eq!(decoded.output_tokens, 3);
    let records = engine.records();
    let mixed = &records[1];
    assert_eq!(mixed.slots[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(mixed.slots[0].token_count, 7);
    assert_eq!(mixed.slots[1].kind, HM_STEP_KIND_DECODE);
    assert_eq!(mixed.slots[1].token_offset, 7);
    assert_eq!(&mixed.ring_tokens[..7], &[IMAGE_TOKEN_ID; 7]);
    assert_eq!(records[2].slots[0].pos, 7);
    assert_eq!(records[2].slots[0].token_count, 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ffi_multichunk_cold_prefill_stays_full_chunk_without_decodes() {
    let engine = BatchMockEngine::new(2).with_first_step_delay(Duration::from_millis(60));
    let ctx = &engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: `engine` outlives `scheduler`.
    let backend: Arc<dyn Backend> = Arc::new(unsafe {
        FfiBackend::new(ctx, batch_mock_step)
            .with_extensions(batch_ext())
            .with_mixed_batch(true)
            .with_max_batch_seqs(16)
            .with_solo_prefill_chunk(8192)
            .with_mixed_prefill_chunk(256)
    });
    let (dir, auth, scheduler) = scheduler_for(backend);
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let mut handles = Vec::new();
    for tok in [11u32, 22u32] {
        let scheduler = scheduler.clone();
        let auth = auth.clone();
        let barrier = barrier.clone();
        handles.push(std::thread::spawn(move || {
            let sink = StringSink::default();
            barrier.wait();
            scheduler
                .submit_batch(
                    &auth,
                    7,
                    "halomesh-model",
                    vec![tok; 10_000],
                    2,
                    false,
                    None,
                    None,
                    Arc::new(AtomicBool::new(false)),
                    &sink,
                )
                .expect("prefill must succeed")
        }));
    }
    for handle in handles {
        let res = handle.join().expect("join");
        assert_eq!(res.finish_reason, FinishReason::Stop);
    }
    let records = engine.records();
    let first_seq_id = records[0].slots[0].seq_id;
    let first_seq_chunks: Vec<u16> = records
        .iter()
        .flat_map(|r| r.slots.iter())
        .filter(|s| s.kind == HM_STEP_KIND_PREFILL && s.seq_id == first_seq_id)
        .map(|s| s.token_count)
        .collect();
    // 10,000 tokens with solo_prefill_chunk=8192 (balanced 4096 split for 4096..6144):
    // chunk 1 = 8192, chunk 2 = 1808 (must NOT drop to 256-token mixed chunks!).
    assert_eq!(
        first_seq_chunks,
        vec![8192, 1808],
        "multi-chunk pure prefill must finish at full chunk size without latching prefill_mixed"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_page_admission_counts_kv_rows_before_dispatch() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7], 1, 1);
    let auth = auths.remove(0);
    let submit = |prompt: Vec<u32>, max_tokens: u32| {
        scheduler.submit_batch(
            &auth,
            7,
            "nemochonk",
            prompt,
            max_tokens,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
    };

    submit(vec![7, 8], 127).expect("exact one-page KV row budget must fit");
    let dispatched = engine.records().len();
    assert!(dispatched > 0);

    let rejected_max =
        submit(vec![7, 8], 128).expect_err("129 KV rows crossing one page must reject");
    assert_eq!(rejected_max, SchedulerError::Capacity);
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    assert_eq!(
        engine.records().len(),
        dispatched,
        "page rejection must occur before backend dispatch"
    );

    submit(vec![7; 128], 1)
        .expect("a full final prompt page plus one output token stays on one page");
    let dispatched = engine.records().len();
    let rejected_prompt = submit(vec![7; 128], 2)
        .expect_err("a full prompt page plus two output tokens needs a second page");
    assert_eq!(rejected_prompt, SchedulerError::Capacity);
    assert_eq!(engine.records().len(), dispatched);
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_scheduler_keeps_default_native_page_behavior() {
    let engine = BatchMockEngine::new(1);
    let backend = batch_backend(&engine, batch_ext());
    let (dir, mut auths, scheduler) = scheduler_with_budget(
        backend,
        &[7],
        512 * 1024 * 1024,
        SchedulerConfig {
            native_kv_pool_bytes: NEMO_KV_PAGE_BYTES,
            ..SchedulerConfig::default()
        },
    );
    let auth = auths.remove(0);
    let result = scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![1, 2],
            10_000,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect("non-GGUF requests must not consume the Nemo page quota");
    assert_eq!(result.output_tokens, 1);
    assert!(!engine.records().is_empty());
    assert_eq!(scheduler.running(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_parked_and_resumed_sessions_replace_page_budget() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7], 7, 2);
    let auth = auths.remove(0);
    let model_id = model_scope_id("halomesh-model");
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_id,
            scheduler.config().tokenizer_fingerprint,
            [0x5A; 16],
        ),
        park_on_finish: true,
    };

    // Turn 1: 2 prompt + 254 max = 255 worst-case KV rows (2 pages), but
    // the first token ends the turn, so only 2 KV rows (1 page) stay parked.
    let turn1_sink = StringSink::default();
    scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            vec![1, 2],
            254,
            session.clone(),
            &turn1_sink,
        )
        .expect("turn 1 parks");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );

    scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![7, 8],
            767,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect("six remaining pages fit beside the parked actual page");
    let before = engine.records().len();
    let over_parked = scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![7, 8],
            768,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect_err("parked session page must remain charged");
    assert_eq!(over_parked, SchedulerError::Capacity);
    assert_eq!(engine.records().len(), before);
    assert_eq!(scheduler.running(), 1);

    // Turn 2 resumes parked history [1, 2, 1000] with 5 pages of worst-case KV.
    let mut prompt = vec![1, 2];
    prompt.extend(turn1_sink.token_ids.lock().expect("ids").iter().copied());
    prompt.extend([9, 9]);
    assert_eq!(prompt.len(), 5);
    scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            prompt,
            635,
            session.clone(),
            &StringSink::default(),
        )
        .expect("turn 2 resumes");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES,
        "resumed lease must replace the parked lease"
    );

    let before = engine.records().len();
    let over_resumed = scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![7, 8],
            768,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect_err("resumed parked page must remain charged");
    assert_eq!(over_resumed, SchedulerError::Capacity);
    assert_eq!(engine.records().len(), before);
    scheduler
        .submit_batch(
            &auth,
            7,
            "halomesh-model",
            vec![7, 8],
            767,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect("six remaining pages fit");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "nemo-nano")]
#[test]
fn nano_rechecks_access_after_armor_burst() {
    enum Event {
        RevokeDuringStage,
        ShutdownDuringAdmission,
        RevokeDuringBurst,
        Allow,
    }
    use Event::*;
    for event in [
        ShutdownDuringAdmission,
        RevokeDuringStage,
        RevokeDuringBurst,
        Allow,
    ] {
        let mut engine = BatchMockEngine::new(2);
        let (entered, paused) = std::sync::mpsc::channel();
        let (resume, wait) = std::sync::mpsc::channel();
        if matches!(event, RevokeDuringStage | ShutdownDuringAdmission) {
            engine.prepare = Some(PrepareGate {
                stage: matches!(event, RevokeDuringStage),
                entered,
                resume: Mutex::new(wait),
            });
        }
        let backend = nemo_backend(&engine, batch_ext());
        let dir = temp_dir("nano-burst");
        let keys =
            Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
        let key = keys.add_key(Some(7), false, false).unwrap();
        let auth = keys.verify(&key.raw_key).unwrap();
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(600_000 + NEMO_SEQ_STATE_BYTES, 500_000, 100_000).unwrap(),
        ));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget.clone(),
            backend.clone(),
            SchedulerConfig {
                model_arch: ModelArch::NemoChonk,
                native_kv_pool_bytes: NEMO_KV_PAGE_BYTES * 2,
                ..SchedulerConfig::default()
            },
        ));
        let gate = scheduler.fabric_gate_arc();
        let burst =
            (!matches!(event, RevokeDuringStage)).then(|| gate.try_acquire_burst().unwrap());
        let (sink, rx) = submit_async_request(&scheduler, &auth, 7, vec![9, 8], 2, None, None);
        let timeout = Duration::from_secs(5);
        if engine.prepare.is_some() {
            paused.recv_timeout(timeout).expect("preparation barrier");
        } else {
            let deadline = Instant::now() + timeout;
            while engine.samples.lock().unwrap().is_empty() {
                assert!(Instant::now() < deadline, "worker failed to admit prompt");
                std::thread::yield_now();
            }
        }
        assert!(engine.records().is_empty());
        match event {
            RevokeDuringStage | RevokeDuringBurst => assert!(keys.revoke(auth.key_id).unwrap()),
            ShutdownDuringAdmission => backend.begin_shutdown(),
            Allow => (),
        }
        drop(burst);
        if engine.prepare.is_some() {
            resume.send(()).unwrap();
        }
        let result = rx.recv_timeout(Duration::from_secs(5)).expect("completion");
        assert_eq!(gate.decode_active(), 0);
        if matches!(event, ShutdownDuringAdmission) {
            assert_eq!(
                result.unwrap_err(),
                SchedulerError::Backend(BackendError::Unavailable)
            );
            assert!(engine.records().is_empty());
            assert!(sink.token_ids.lock().unwrap().is_empty());
        } else {
            assert_eq!(budget.lock().unwrap().kv_used(), 0);
            if matches!(event, Allow) {
                assert_eq!(result.unwrap().output_tokens, 2);
                assert_eq!(sink.token_ids.lock().unwrap().len(), 2);
            } else {
                let records = engine.records();
                let slots: Vec<_> = records
                    .iter()
                    .flat_map(|step| &step.slots)
                    .map(|s| (s.seq_id, s.kind))
                    .collect();
                assert_eq!(
                    slots,
                    [(1, HM_STEP_KIND_CANCEL)],
                    "revoked job reached inference or leaked"
                );
                assert!(sink.token_ids.lock().unwrap().is_empty());
                assert_eq!(
                    result.unwrap_err(),
                    SchedulerError::Backend(BackendError::KeyRevoked)
                );
            }
        }
        drop(scheduler);
        drop(backend);
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
    }
}

#[cfg(feature = "nemo-nano")]
#[test]
fn nemo_rechecks_replacement_after_retiring_parked_owner() {
    for expected in [
        BackendError::Unavailable,
        BackendError::KeyRevoked,
        BackendError::Cancelled,
    ] {
        let (permit, steps) = std::sync::mpsc::channel();
        let mut engine = BatchMockEngine::new(3);
        engine.step_gate = Some(Mutex::new(steps));
        engine.block_cancels();
        let backend = nemo_backend(&engine, batch_ext());
        let dir = temp_dir("retire-owner");
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let key = keys.add_key(Some(7), false, false).expect("key");
        let auth = keys.verify(&key.raw_key).expect("auth");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(600_000 + 3 * NEMO_SEQ_STATE_BYTES, 500_000, 100_000).unwrap(),
        ));
        let scheduler = Scheduler::new(
            keys.clone(),
            budget.clone(),
            backend.clone(),
            SchedulerConfig {
                model_arch: ModelArch::NemoChonk,
                native_kv_pool_bytes: NEMO_KV_PAGE_BYTES * 3,
                ..SchedulerConfig::default()
            },
        );
        let peer = keys.add_key(Some(8), false, false).expect("peer");
        let peer = keys.verify(&peer.raw_key).expect("peer auth");
        permit.send(()).unwrap();
        let session = nemo_session(&scheduler, &auth, true);
        scheduler
            .submit_batch_with_session(
                &auth,
                7,
                "nemochonk",
                vec![1, 2],
                1,
                session.clone(),
                &StringSink::default(),
            )
            .expect("park first turn");
        let submit = |who: &AuthContext, session, count| {
            let cancel = Arc::new(AtomicBool::new(false));
            let (tx, rx) = std::sync::mpsc::channel();
            scheduler
                .submit_async_with_images(
                    who,
                    who.user_id,
                    "nemochonk",
                    vec![9, 8],
                    count,
                    SamplingParams::default(),
                    false,
                    None,
                    None,
                    cancel.clone(),
                    Vec::new(),
                    session,
                    None,
                    Arc::new(StringSink::default()),
                    Box::new(move |result| {
                        let _ = tx.send(result);
                    }),
                )
                .expect("queue turn");
            (cancel, rx)
        };
        // Hold the first decode until the replacement is already queued.
        let active = (expected != BackendError::Unavailable).then(|| {
            let pending = submit(&peer, None, 3);
            permit.send(()).unwrap();
            engine.wait_for_steps(2);
            pending
        });
        let (cancel, rx) = submit(&auth, Some(session), 1);
        drop(permit);
        let release = engine.wait_for_cancel_step();
        let at_cancel = engine.records().len();
        let follower = (expected == BackendError::Unavailable).then(|| submit(&peer, None, 1).1);
        match expected {
            BackendError::Cancelled => {
                active.as_ref().unwrap().0.store(true, Ordering::Release);
                cancel.store(true, Ordering::Release);
            }
            BackendError::KeyRevoked => {
                // The key table changes before the HTTP purge reaches the worker.
                keys.revoke(peer.key_id).expect("revoke active peer");
                keys.revoke(auth.key_id).expect("revoke");
            }
            BackendError::Unavailable => backend.begin_shutdown(),
            _ => unreachable!(),
        }
        drop(release);
        let result = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("replacement completion");
        let prefills = 1 + usize::from(active.is_some());
        let peer_result = active.map(|(_, rx)| rx).or(follower).map(|rx| {
            rx.recv_timeout(Duration::from_secs(5))
                .expect("peer completion")
        });
        drop(scheduler);
        drop(backend);
        let _ = std::fs::remove_dir_all(dir);
        assert_eq!(
            engine.samples.lock().unwrap().len(),
            prefills,
            "replacement bound sampling after {expected:?}"
        );
        assert_eq!(
            engine
                .records()
                .iter()
                .flat_map(|step| &step.slots)
                .filter(|s| s.kind == HM_STEP_KIND_PREFILL)
                .count(),
            prefills
        );
        assert!(
            engine.records()[at_cancel..]
                .iter()
                .flat_map(|step| &step.slots)
                .all(|slot| slot.kind == HM_STEP_KIND_CANCEL),
            "unexpected dispatch after {expected:?}"
        );
        if let Some(peer_result) = peer_result {
            assert_eq!(
                peer_result.unwrap_err(),
                SchedulerError::Backend(expected.clone())
            );
        }
        assert_eq!(result.unwrap_err(), SchedulerError::Backend(expected));
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
    }
}

#[test]
fn nemo_orphan_cancel_keeps_lease_until_native_frees_sequence() {
    let engine = BatchMockEngine::new(1);
    engine.block_cancels();
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7, 8], 1, 2);
    let auth7 = auths.remove(0);
    let auth8 = auths.remove(0);
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [0x33; 16],
        ),
        park_on_finish: true,
    };
    scheduler
        .submit_batch_with_session(
            &auth7,
            7,
            "halomesh-model",
            vec![1, 2],
            127,
            session,
            &StringSink::default(),
        )
        .expect("parked turn");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );

    let purge_scheduler = scheduler.clone();
    let purge = std::thread::spawn(move || purge_scheduler.purge_user(7));
    let release = engine.wait_for_cancel_step();

    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES,
        "orphan cancel must keep its lease while native cancel is in flight"
    );
    let cancel_probe = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    let probe = scheduler.submit_async_with_images(
        &auth8,
        8,
        "halomesh-model",
        vec![7, 7],
        126,
        SamplingParams::default(),
        false,
        None,
        None,
        cancel_probe.clone(),
        Vec::new(),
        None,
        None,
        Arc::new(StringSink::default()),
        Box::new(move |result| {
            let _ = tx.send(result);
        }),
    );
    let admitted_before_cancel_ack = probe.is_ok();
    if admitted_before_cancel_ack {
        cancel_probe.store(true, Ordering::Release);
    }

    drop(release);
    assert_eq!(purge.join().expect("purge join"), 1);
    if admitted_before_cancel_ack {
        let _ = rx.recv_timeout(Duration::from_secs(5));
    }
    assert!(
        !admitted_before_cancel_ack,
        "native pages must stay charged until the cancel step completes"
    );
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    assert_eq!(scheduler.running(), 0);
    assert!(
        engine
            .records()
            .iter()
            .flat_map(|r| r.slots.iter())
            .any(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 1)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_expired_parked_session_cancels_and_admits_non_session() {
    let engine = BatchMockEngine::new(1);
    let ctx = &engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the test keeps `engine` alive until the backend/scheduler drops.
    let backend: Arc<dyn Backend> = Arc::new(
        unsafe { FfiBackend::new(ctx, batch_mock_step) }
            .with_extensions(batch_ext())
            .with_model_arch(ModelArch::NemoChonk)
            .with_session_config(16, Duration::from_millis(50)),
    );
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7, 8], 1, 2);
    let auth7 = auths.remove(0);
    let auth8 = auths.remove(0);
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [0x66; 16],
        ),
        park_on_finish: true,
    };
    scheduler
        .submit_batch_with_session(
            &auth7,
            7,
            "halomesh-model",
            vec![1, 2],
            1,
            session,
            &StringSink::default(),
        )
        .expect("session turn parks on the one-page pool");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let canceled = engine.records().iter().any(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 1)
        });
        let released = scheduler.running() == 0 && budget.lock().expect("budget").kv_used() == 0;
        if canceled && released {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "TTL-expired parked lease must send native cancel before idle sleep"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    let result = scheduler
        .submit_batch(
            &auth8,
            8,
            "halomesh-model",
            vec![7, 8],
            126,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect("expired parked lease must release its page for non-session traffic");
    assert_eq!(result.output_tokens, 1);
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

unsafe extern "C" fn cancel_fatal_step(
    _ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: engine ABI supplies live batch/callback pointers for this call.
    let batch = unsafe { &*batch };
    let slot = &batch.slots[0];
    if slot.kind == HM_STEP_KIND_CANCEL {
        return -4;
    }
    let event = HmTokenEvent {
        seq_id: slot.seq_id,
        token_id: 7,
        index: 0,
        flags: HM_TOKEN_FLAG_FINAL,
        step_id: batch.step_id,
        text: std::ptr::null(),
        text_len: 0,
        slot_index: 0,
    };
    // SAFETY: `cb`/`cb_ctx` are supplied by the backend for this step.
    let _ = unsafe { cb(cb_ctx, &event) };
    0
}

#[test]
fn nemo_divergent_session_cancel_failure_holds_lease_until_teardown() {
    let engine = TeardownMockEngine {
        destroy_entered: (Mutex::new(false), Condvar::new()),
        destroy_release: (Mutex::new(false), Condvar::new()),
    };
    let ctx = &engine as *const TeardownMockEngine as *mut c_void;
    // SAFETY: `engine` outlives the backend and its teardown thread.
    let backend: Arc<dyn Backend> = Arc::new(
        unsafe { FfiBackend::new(ctx, cancel_fatal_step) }
            .with_model_arch(ModelArch::NemoChonk)
            .with_destroy(teardown_destroy),
    );
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend.clone(), &[7], 2, 2);
    let auth = auths.remove(0);
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [0x78; 16],
        ),
        park_on_finish: true,
    };
    scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            vec![1, 2],
            1,
            session.clone(),
            &StringSink::default(),
        )
        .expect("first turn parks");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );

    let rejected = scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            vec![9; 128],
            128,
            session,
            &StringSink::default(),
        )
        .expect_err("divergent request must fail while the stale sequence is live");
    assert_eq!(rejected, SchedulerError::Capacity);

    let deadline = Instant::now() + Duration::from_secs(3);
    while backend.is_available() {
        assert!(
            Instant::now() < deadline,
            "divergent request must attempt the stale native cancel even when reserve fails"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES,
        "failed native cancel must keep the stale lease charged"
    );

    drop(scheduler);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );
    let teardown = std::thread::spawn(move || drop(backend));
    {
        let (mu, cv) = &engine.destroy_entered;
        let mut entered = mu.lock().expect("destroy_entered");
        while !*entered {
            entered = cv.wait(entered).expect("destroy_entered wait");
        }
    }
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES,
        "stale lease must remain charged while native destroy runs"
    );
    {
        let (mu, cv) = &engine.destroy_release;
        *mu.lock().expect("destroy_release") = true;
        cv.notify_all();
    }
    teardown.join().expect("teardown join");
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        0,
        "native teardown must release the retained stale lease"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_divergent_same_user_session_cancels_stale_and_recovers() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7], 2, 2);
    let auth = auths.remove(0);
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [0x77; 16],
        ),
        park_on_finish: true,
    };
    scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            vec![1, 2],
            1,
            session.clone(),
            &StringSink::default(),
        )
        .expect("first session turn parks one page");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );

    let mut refusals = 0u32;
    let result = loop {
        match scheduler.submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            vec![9; 128],
            128,
            session.clone(),
            &StringSink::default(),
        ) {
            Ok(result) => break result,
            Err(SchedulerError::Capacity) => {
                refusals += 1;
                assert!(
                    refusals <= 1,
                    "divergent session retry must not starve behind the stale parked sequence"
                );
            }
            Err(other) => panic!("unexpected divergent session error: {other:?}"),
        }
    };
    assert_eq!(result.output_tokens, 1);
    let records = engine.records();
    let cancel = records
        .iter()
        .position(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.kind == HM_STEP_KIND_CANCEL && slot.seq_id == 1)
        })
        .expect("stale same-user session must be cancelled natively");
    let prefill = records
        .iter()
        .position(|record| {
            record
                .slots
                .iter()
                .any(|slot| slot.kind == HM_STEP_KIND_PREFILL && slot.seq_id != 1)
        })
        .expect("divergent session request must be dispatched");
    assert!(
        cancel < prefill,
        "native cancel must finish before the divergent request reserves its pages"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn resume_at_nemo_limit(max_seqs: u32, state_slots: u64) {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, auths, scheduler) = scheduler_with_budget(
        backend,
        &[7, 8],
        600_000 + state_slots * NEMO_SEQ_STATE_BYTES,
        SchedulerConfig {
            model_arch: ModelArch::NemoChonk,
            native_kv_pool_bytes: 2 * NEMO_KV_PAGE_BYTES,
            max_seqs,
            ..SchedulerConfig::default()
        },
    );
    let turn = |user: usize, prompt: Vec<u32>, max_tokens, park_on_finish| {
        let auth = &auths[user];
        scheduler.submit_batch_with_session(
            auth,
            auth.user_id,
            "nemochonk",
            prompt,
            max_tokens,
            nemo_session(&scheduler, auth, park_on_finish),
            &StringSink::default(),
        )
    };
    turn(0, vec![1, 2], 1, true).expect("park");
    assert_eq!(scheduler.running(), 1);
    let steps = engine.records().len();
    let mut continuation = vec![1, 2, 1000];
    continuation.resize(128, 9);
    for rejected in [
        turn(1, continuation.clone(), 2, true),
        turn(0, vec![9; 128], 2, true),
        turn(0, continuation.clone(), 130, true),
    ] {
        assert_eq!(
            rejected.expect_err("no matching capacity"),
            SchedulerError::Capacity
        );
    }
    assert_eq!(engine.records().len(), steps);
    assert_eq!(scheduler.running(), 1);
    let resumed = turn(0, continuation, 2, false).expect("reuse the existing slot and state");
    assert_eq!(resumed.cache_hit_tokens, 3);
    assert_eq!(scheduler.running(), 0);
    turn(1, vec![9; 128], 2, false).expect("resources released after cancellation");
    assert_eq!(scheduler.running(), 0);
    std::fs::remove_dir_all(dir).expect("remove test directory");
}

#[test]
fn nemo_resume_at_sequence_limit() {
    resume_at_nemo_limit(1, 2);
}

#[test]
fn nemo_resume_at_full_slot_and_batch_limits() {
    resume_at_batch_limit(2, 2);
}

#[test]
fn nemo_resume_at_batch_limit_with_spare_slot() {
    resume_at_batch_limit(3, 2);
}

#[test]
fn nemo_resume_at_single_token_batch_limit() {
    resume_at_batch_limit(2, 1);
}

fn resume_at_batch_limit(max_seqs: u32, max_batch_tokens: u32) {
    let engine = BatchMockEngine::new(1);
    let (dir, auths, scheduler) = scheduler_with_budget(
        nemo_backend(&engine, batch_ext()),
        &[7, 8],
        600_000 + u64::from(max_seqs) * NEMO_SEQ_STATE_BYTES,
        SchedulerConfig {
            model_arch: ModelArch::NemoChonk,
            native_kv_pool_bytes: 2 * NEMO_KV_PAGE_BYTES,
            max_seqs,
            max_batch_tokens,
            ..SchedulerConfig::default()
        },
    );
    let turn = |auth: &AuthContext, prompt, park| {
        scheduler.submit_batch_with_session(
            auth,
            auth.user_id,
            "nemochonk",
            prompt,
            1,
            nemo_session(&scheduler, auth, park),
            &StringSink::default(),
        )
    };
    for auth in auths.iter().take(max_batch_tokens as usize) {
        turn(auth, vec![1], true).expect("park");
    }
    assert_eq!(scheduler.running(), max_batch_tokens);
    let steps = engine.records().len();
    assert_eq!(
        turn(&auths[0], vec![9], false).expect_err("mismatch"),
        SchedulerError::Capacity
    );
    assert_eq!(engine.records().len(), steps);
    assert_eq!(scheduler.running(), max_batch_tokens);
    let resumed = turn(&auths[0], vec![1, 1000, 9], false).expect("resume at batch limit");
    assert_eq!(resumed.cache_hit_tokens, 2);
    let step = &engine.records()[steps];
    assert_eq!(step.n_slots, 1);
    assert_eq!(step.slots[0].seq_id, 1);
    assert_eq!(step.slots[0].token_count, 1, "leave room for replay");
    assert_eq!(scheduler.running(), max_batch_tokens - 1);
    assert_eq!(scheduler.purge_user(8), (max_batch_tokens - 1) as usize);
    assert_eq!(scheduler.running(), 0);
    std::fs::remove_dir_all(dir).expect("remove test directory");
}

#[test]
fn nemo_resume_at_state_limit() {
    resume_at_nemo_limit(2, 1);
}

#[test]
fn nemo_binds_one_waiting_resume_to_the_existing_state() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7], 1, 1);
    let submit = |prompt, park, completion| {
        submit_nemo_turn(&scheduler, &auths[0], prompt, park, completion)
    };
    let wait = Duration::from_secs(3);
    let (ready, parked) = std::sync::mpsc::channel();
    let (release, blocked) = std::sync::mpsc::channel();
    submit(
        vec![1, 2],
        true,
        Box::new(move |result| {
            ready.send(result).expect("park waiter");
            blocked.recv_timeout(wait).expect("resume queue filled");
        }),
    )
    .expect("park");
    parked
        .recv_timeout(wait)
        .expect("callback")
        .expect("parked");

    let (done, completed) = std::sync::mpsc::channel();
    let first = submit(
        vec![1, 2, 1000, 9],
        false,
        Box::new(move |result| {
            done.send(result).expect("resume waiter");
        }),
    );
    let competing = submit(vec![1, 2, 1000, 8], false, Box::new(|_| {}));
    let running = scheduler.running();
    let charged = budget.lock().expect("budget").kv_used();
    release.send(()).expect("release worker");
    first.expect("one resume may wait");
    assert_eq!(
        competing,
        Err(SchedulerError::Budget(BudgetError::Exhausted))
    );
    assert_eq!(running, 1);
    assert_eq!(charged, NEMO_SEQ_STATE_BYTES);
    let result = completed
        .recv_timeout(wait)
        .expect("callback")
        .expect("resumed");
    assert_eq!(result.cache_hit_tokens, 3);
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    std::fs::remove_dir_all(dir).expect("remove test directory");
}

#[test]
fn nemo_tight_pool_resume_credits_parked_pages() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7], 2, 2);
    let auth = auths.remove(0);
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [0x44; 16],
        ),
        park_on_finish: true,
    };

    let turn1_sink = StringSink::default();
    scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            vec![1, 2],
            127,
            session.clone(),
            &turn1_sink,
        )
        .expect("turn 1 parks one actual page");
    assert_eq!(scheduler.running(), 1);

    let mut prompt = vec![1, 2];
    prompt.extend(turn1_sink.token_ids.lock().expect("ids").iter().copied());
    prompt.resize(128, 9);
    let turn2_sink = StringSink::default();
    scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            prompt.clone(),
            2,
            session.clone(),
            &turn2_sink,
        )
        .expect("two-page resume fits the two-page pool by crediting the parked page");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );

    let before = engine.records().len();
    let mut overflow = prompt;
    overflow.extend(turn2_sink.token_ids.lock().expect("ids").iter().copied());
    overflow.resize(256, 9);
    let rejected = scheduler
        .submit_batch_with_session(
            &auth,
            7,
            "halomesh-model",
            overflow,
            2,
            session,
            &StringSink::default(),
        )
        .expect_err("three-page resume must fail in a two-page pool");
    assert_eq!(rejected, SchedulerError::Capacity);
    assert_eq!(engine.records().len(), before);
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_parked_final_token_shrink_does_not_starve_other_requests() {
    let engine = BatchMockEngine::new(1);
    let backend = nemo_backend(&engine, batch_ext());
    let (dir, mut auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7, 8], 2, 2);
    let auth7 = auths.remove(0);
    let auth8 = auths.remove(0);
    let session = SessionRequest {
        key: SessionKey::new(
            7,
            model_scope_id("halomesh-model"),
            scheduler.config().tokenizer_fingerprint,
            [0x55; 16],
        ),
        park_on_finish: true,
    };
    let turn1_sink = StringSink::default();
    scheduler
        .submit_batch_with_session(
            &auth7,
            7,
            "halomesh-model",
            vec![7; 128],
            128,
            session,
            &turn1_sink,
        )
        .expect("two-page reservation fits, then parks one actual page");
    assert_eq!(turn1_sink.token_ids.lock().expect("ids").len(), 1);
    assert_eq!(scheduler.running(), 1);

    scheduler
        .submit_batch(
            &auth8,
            8,
            "halomesh-model",
            vec![8; 128],
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect("one-page request must not be starved by the parked max_tokens reservation");
    assert_eq!(scheduler.running(), 1);
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        NEMO_SEQ_STATE_BYTES
    );

    let before = engine.records().len();
    let over = scheduler
        .submit_batch(
            &auth8,
            8,
            "halomesh-model",
            vec![8; 128],
            2,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect_err("parked actual page remains charged");
    assert_eq!(over, SchedulerError::Capacity);
    assert_eq!(engine.records().len(), before);
    assert_eq!(scheduler.running(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_scheduler_treats_129264_as_ordinary_and_rejects_images() {
    let engine = BatchMockEngine::new(1);
    let ctx = &engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the test keeps `engine` alive until the backend/scheduler drops.
    let backend: Arc<dyn Backend> = Arc::new(
        unsafe { FfiBackend::new(ctx, batch_mock_step) }
            .with_extensions(batch_ext())
            .with_model_arch(ModelArch::NemoChonk)
            .with_solo_prefill_chunk(8192),
    );
    let config = SchedulerConfig {
        model_arch: ModelArch::NemoChonk,
        ..SchedulerConfig::default()
    };
    let (dir, mut auths, scheduler) =
        scheduler_with_budget(backend, &[7], 512 * 1024 * 1024, config);
    let auth = auths.remove(0);
    let prompt = vec![7u32, IMAGE_TOKEN_ID, 8];
    let result = scheduler
        .submit_batch(
            &auth,
            7,
            "nemochonk",
            prompt.clone(),
            1,
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &StringSink::default(),
        )
        .expect("nemo batch");
    assert_eq!(result.output_tokens, 1);
    let records = engine.records();
    // A completed, unparked sequence must also release its runtime state.
    assert_eq!(records.len(), 2, "{records:?}");
    assert_eq!(records[0].n_slots, 1);
    assert_eq!(records[1].n_slots, 1);
    assert_eq!(records[1].slots[0].kind, HM_STEP_KIND_CANCEL);
    assert_eq!(records[1].slots[0].seq_id, records[0].slots[0].seq_id);
    assert_eq!(records[1].slots[0].token_count, 0);
    assert!(records[1].ring_tokens.is_empty());
    assert_eq!(records[0].slots[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(records[0].slots[0].token_count as usize, prompt.len());
    assert_eq!(
        records[0].ring_tokens, prompt,
        "Nemo token 129264 must stay a single ordinary prefill token"
    );

    let rejected = scheduler
        .submit_batch_with_images(
            &auth,
            7,
            "nemochonk",
            vec![127],
            1,
            SamplingParams::default(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            vec![test_image()],
            &StringSink::default(),
        )
        .expect_err("Nemo image request must be rejected at scheduler admission");
    assert_eq!(rejected, SchedulerError::Invalid);
    assert_eq!(engine.records().len(), 2, "rejected images reached engine");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nemo_scheduler_reserves_native_sequence_state_and_disables_prefix_cache() {
    let config = SchedulerConfig {
        model_arch: ModelArch::NemoChonk,
        ..SchedulerConfig::default()
    };
    assert_eq!(
        active_seq_state_bytes(ModelArch::DeepSeekV4),
        ACTIVE_SEQ_STATE_BYTES
    );
    assert_eq!(
        active_seq_state_bytes(ModelArch::NemoChonk),
        NEMO_SEQ_STATE_BYTES
    );
    #[cfg(not(feature = "nemo-nano"))]
    const NEMO_SEQ_STATE_EXPECTED: u64 = 118_407_168;
    #[cfg(feature = "nemo-nano")]
    const NEMO_SEQ_STATE_EXPECTED: u64 = 56_852_480;
    assert_eq!(NEMO_SEQ_STATE_BYTES, NEMO_SEQ_STATE_EXPECTED);

    for (kv_limit, accepted) in [
        (NEMO_SEQ_STATE_BYTES - 1, false),
        (NEMO_SEQ_STATE_BYTES, true),
    ] {
        let engine = BatchMockEngine::new(1);
        let ctx = &engine as *const BatchMockEngine as *mut c_void;
        // SAFETY: the test keeps `engine` alive until the backend/scheduler drops.
        let backend: Arc<dyn Backend> = Arc::new(
            unsafe { FfiBackend::new(ctx, batch_mock_step) }
                .with_extensions(batch_ext())
                .with_model_arch(ModelArch::NemoChonk)
                .with_prefix_cache(true),
        );
        assert!(!backend.supports_prefix_cache());
        assert!(!backend.uses_live_prefix_cache());
        let node_budget = 500_000 + 100_000 + kv_limit;
        let (dir, mut auths, scheduler) = scheduler_with_budget(backend, &[7], node_budget, config);
        let auth = auths.remove(0);
        let submit = || {
            scheduler.submit_batch(
                &auth,
                7,
                "nemochonk",
                vec![7u32, 8],
                1,
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                &StringSink::default(),
            )
        };
        if accepted {
            submit().expect("exact native active state cost must fit");
            // Completion must return the lease so an identical request fits again.
            submit().expect("lease must be released after completion");
            assert_eq!(scheduler.running(), 0);
        } else {
            assert_eq!(
                submit().expect_err("one byte short must fail closed"),
                SchedulerError::Budget(BudgetError::Exhausted)
            );
            assert_eq!(scheduler.running(), 0);
            assert!(
                engine.records().is_empty(),
                "rejected request reached engine"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn nemo_scheduler_s8_reserves_eight_native_sequence_states() {
    let kv_limit = 8 * NEMO_SEQ_STATE_BYTES;
    let engine = BatchMockEngine::new(4).with_first_step_delay(Duration::from_millis(300));
    let ctx = &engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the test keeps `engine` alive until the backend/scheduler drops.
    let backend: Arc<dyn Backend> = Arc::new(
        unsafe { FfiBackend::new(ctx, batch_mock_step) }
            .with_extensions(batch_ext())
            .with_model_arch(ModelArch::NemoChonk)
            .with_prefix_cache(true),
    );
    let dir = temp_dir("nemo-s8");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let created = keys.add_key(Some(7), false, false).expect("key");
    let auth = keys.verify(&created.raw_key).expect("auth");
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(500_000 + 100_000 + kv_limit, 500_000, 100_000).expect("budget"),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys,
        budget.clone(),
        backend,
        SchedulerConfig {
            model_arch: ModelArch::NemoChonk,
            ..SchedulerConfig::default()
        },
    ));

    let mut completions = Vec::new();
    for _ in 0..8 {
        let (_sink, rx) =
            submit_async_request(&scheduler, &auth, 7, vec![1, 2, 3, 4], 4, None, None);
        completions.push(rx);
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while scheduler.running() < 8 {
        assert!(
            Instant::now() < deadline,
            "eight active sequences did not reach the scheduler"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        budget.lock().expect("budget").kv_used(),
        8 * NEMO_SEQ_STATE_BYTES
    );
    let ninth = scheduler.submit_batch(
        &auth,
        7,
        "nemochonk",
        vec![1, 2, 3, 4],
        4,
        false,
        None,
        None,
        Arc::new(AtomicBool::new(false)),
        &StringSink::default(),
    );
    assert_eq!(
        ninth.expect_err("ninth sequence must exceed the S8 budget"),
        SchedulerError::Budget(BudgetError::Exhausted)
    );
    for rx in completions {
        rx.recv_timeout(Duration::from_secs(10))
            .expect("completion")
            .expect("result");
    }
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "nemo-nano")]
#[tokio::test]
async fn nano_http_three_streams_deliver_content_before_completion() {
    use futures_util::FutureExt;
    use halomesh_control_plane::http::AppState;
    use halomesh_control_plane::metrics::Metrics;
    use halomesh_control_plane::prefix::{PrefixCache, PrefixCoalescer};
    use halomesh_control_plane::tokenizer::HfTokenizer;
    use halomesh_control_plane::wire::build_prompt;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::time::timeout;

    unsafe extern "C" fn require_token_ids(_ctx: *mut c_void, mode: u32) -> i32 {
        if mode == 1 { 0 } else { -1 }
    }

    unsafe extern "C" fn destroy(ctx: *mut c_void) {
        // SAFETY: the backend owns one Arc from into_raw until its worker joins.
        drop(unsafe { Arc::from_raw(ctx.cast::<BatchMockEngine>()) });
    }

    async fn next_event(
        lines: &mut tokio::io::Lines<BufReader<TcpStream>>,
        text: &mut String,
    ) -> Option<serde_json::Value> {
        loop {
            let line = lines
                .next_line()
                .await
                .unwrap()
                .expect("SSE closed before [DONE]");
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                return None;
            }
            let event: serde_json::Value = serde_json::from_str(data).unwrap();
            assert!(event["error"].is_null());
            let delta = &event["choices"][0]["delta"];
            assert!(
                delta["reasoning_content"]
                    .as_str()
                    .is_none_or(str::is_empty)
            );
            if let Some(chunk) = delta["content"].as_str() {
                text.push_str(chunk);
            }
            return Some(event);
        }
    }

    const TOKENS: u32 = 12;
    let shard = std::env::var("HALOMESH_GGUF_TEST_SHARD0").expect("Nano tokenizer shard");
    let tokenizer = Arc::new(HfTokenizer::from_gguf_shard(shard).unwrap());
    let (permit, steps) = std::sync::mpsc::channel();
    let mut engine = BatchMockEngine::new(TOKENS);
    engine.step_gate = Some(Mutex::new(steps));
    let engine = Arc::new(engine);
    let ctx = Arc::into_raw(engine.clone()).cast_mut().cast();
    // SAFETY: the owned Arc keeps all callbacks valid even on test failure.
    let backend = unsafe { FfiBackend::new(ctx, batch_mock_step) }
        .with_destroy(destroy)
        .with_extensions(FfiExtensions {
            set_text_mode: Some(require_token_ids),
            ..batch_ext()
        })
        .with_text_mode(true)
        .with_eos_token_id(tokenizer.eos_token_id().unwrap())
        .with_model_arch(ModelArch::NemoChonk)
        .with_mixed_batch(true)
        .with_max_batch_seqs(3);
    let dir = temp_dir("nano-three-streams");
    let keys = Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).unwrap());
    let user = keys.add_key(Some(61), false, false).unwrap();
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(600_000 + 3 * NEMO_SEQ_STATE_BYTES, 500_000, 100_000).unwrap(),
    ));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget.clone(),
        Arc::new(backend),
        SchedulerConfig {
            model_arch: tokenizer.arch(),
            tokenizer_fingerprint: tokenizer.hash(),
            native_kv_pool_bytes: NEMO_KV_PAGE_BYTES * 12,
            ..SchedulerConfig::default()
        },
    ));
    let app = build_router(AppState {
        keys,
        cache: Arc::new(Mutex::new(PrefixCache::new(budget.clone()))),
        coalescer: Arc::new(PrefixCoalescer::new()),
        scheduler: scheduler.clone(),
        armor: Arc::new(UnavailableArmor),
        audio: Arc::new(UnavailableAudio),
        metrics: Arc::new(Metrics::new()),
        tokenizer: tokenizer.clone(),
        config: AppConfig::default(),
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown, stop) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop.await;
            })
            .await
            .unwrap();
    });

    let clients = async move {
        let mut streams = Vec::new();
        for i in 1..=3 {
            let body = serde_json::json!({
                "model":"halomesh-model","messages":[{"role":"user","content":format!("Reply to {i}")}],
                "stream":true,"stream_options":{"include_usage":true},"max_tokens":TOKENS,"temperature":0
            }).to_string();
            let plan =
                build_prompt(&tokenizer, &serde_json::from_str(&body).unwrap(), false).unwrap();
            let mut socket = TcpStream::connect(addr).await.unwrap();
            // HTTP/1.0 keeps SSE lines free of chunk framing.
            let request = format!(
                "POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                user.raw_key,
                body.len()
            );
            socket.write_all(request.as_bytes()).await.unwrap();
            let mut lines = BufReader::new(socket).lines();
            assert!(lines.next_line().await.unwrap().unwrap().contains(" 200 "));
            while !lines.next_line().await.unwrap().unwrap().is_empty() {}
            streams.push((lines, plan.tokens.len(), String::new()));
        }
        // Admit late arrivals, then freeze generation before any sequence can finish.
        for _ in 0..4 {
            permit.send(()).unwrap();
        }
        let mut first = HashSet::new();
        for (lines, _, text) in &mut streams {
            while text.is_empty() {
                let event = next_event(lines, text).await.expect("premature [DONE]");
                assert!(event["choices"][0]["finish_reason"].is_null() && event["usage"].is_null());
            }
            assert!(first.insert(text.clone()));
        }
        // Closing the channel also releases the worker on panic or timeout.
        drop(permit);
        for (index, (mut lines, prompt, mut text)) in streams.into_iter().enumerate() {
            let before = text.len();
            let mut stopped = false;
            let mut usage = None;
            let mut at_stop = None;
            while let Some(event) = next_event(&mut lines, &mut text).await {
                if stopped {
                    assert_eq!(Some(text.len()), at_stop);
                    assert!(event["usage"].is_object());
                }
                if !event["choices"][0]["finish_reason"].is_null() {
                    assert!(!stopped);
                    assert_eq!(event["choices"][0]["finish_reason"], "stop");
                    stopped = true;
                    at_stop = Some(text.len());
                }
                if !event["usage"].is_null() {
                    assert!(stopped && usage.is_none());
                    usage = Some(event["usage"].clone());
                }
            }
            while let Some(line) = lines.next_line().await.unwrap() {
                assert!(line.is_empty(), "unexpected data after DONE");
            }
            assert!(text.len() > before);
            let base = (index as u32 + 1) * 1000;
            assert_eq!(
                text,
                tokenizer
                    .decode(&(base..base + TOKENS).collect::<Vec<_>>())
                    .unwrap()
            );
            let usage = usage.unwrap();
            assert_eq!(usage["prompt_tokens"], prompt);
            assert_eq!(usage["completion_tokens"], TOKENS);
            assert_eq!(usage["total_tokens"], prompt + TOKENS as usize);
            assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
        }
    };
    let deadline = Duration::from_secs(5);
    let result = timeout(
        deadline,
        std::panic::AssertUnwindSafe(clients).catch_unwind(),
    )
    .await;
    shutdown.send(()).unwrap();
    timeout(deadline, server).await.unwrap().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    result
        .expect("three clients must see content before generation resumes")
        .unwrap();
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    drop(scheduler);
    assert_eq!(Arc::strong_count(&engine), 1);
    let records = engine.records();
    assert!(
        records
            .iter()
            .any(|b| b.n_slots == 3 && b.slots.iter().all(|s| s.kind == HM_STEP_KIND_DECODE))
    );
    let cancelled: HashSet<_> = records
        .iter()
        .flat_map(|b| &b.slots)
        .filter(|s| s.kind == HM_STEP_KIND_CANCEL)
        .map(|s| s.seq_id)
        .collect();
    assert_eq!(cancelled, HashSet::from([1, 2, 3]));
}

#[cfg(feature = "nemo-nano")]
#[test]
fn nano_mixed_prefill_honors_configured_limit_without_splitting() {
    for limit in [16, 64, 256] {
        let engine = BatchMockEngine::new(4);
        let ctx = &engine as *const BatchMockEngine as *mut c_void;
        // SAFETY: the mock outlives the scheduler and all submitted jobs.
        let backend = Arc::new(
            unsafe { FfiBackend::new(ctx, batch_mock_step) }
                .with_extensions(batch_ext())
                .with_model_arch(ModelArch::NemoChonk)
                .with_mixed_batch(true)
                .with_mixed_prefill_chunk(limit)
                .with_max_batch_seqs(3),
        );
        let (dir, auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7], 256, 3);
        let submit =
            |n| submit_async_request(&scheduler, &auths[0], 7, vec![42; n], 4, None, None).1;
        let hold = engine.emitted.lock().unwrap();
        let first = submit(502);
        engine.wait_for_steps(1);
        let over = submit(limit + 1);
        let exact = submit(limit);
        drop(hold);
        for rx in [first, over, exact] {
            assert_eq!(
                rx.recv_timeout(Duration::from_secs(5))
                    .unwrap()
                    .unwrap()
                    .output_tokens,
                4
            );
        }
        let mut prompts = Vec::new();
        for b in engine.records() {
            let mixed = b.slots.iter().any(|s| s.kind == HM_STEP_KIND_DECODE);
            for slot in b.slots {
                if slot.kind == HM_STEP_KIND_PREFILL {
                    assert_eq!(slot.pos, 0);
                    assert_eq!(
                        slot.flags,
                        HM_STEP_FLAG_FIRST_PREFILL | HM_STEP_FLAG_LAST_CHUNK | HM_STEP_FLAG_EMIT
                    );
                    prompts.push((slot.seq_id, usize::from(slot.token_count), mixed));
                }
            }
        }
        drop(scheduler);
        assert_eq!(budget.lock().unwrap().kv_used(), 0);
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(
            prompts,
            [(1, 502, false), (3, limit, true), (2, limit + 1, false)]
        );
    }
}

#[cfg(feature = "nemo-nano")]
#[test]
fn nano_steady_decode_defers_a_whole_prompt_over_the_step_budget() {
    let (permit, steps) = std::sync::mpsc::channel();
    let mut engine = BatchMockEngine::new(6);
    engine.step_gate = Some(Mutex::new(steps));
    let ctx = &engine as *const BatchMockEngine as *mut c_void;
    // SAFETY: the scheduler releases its backend before the mock is dropped.
    let backend = Arc::new(
        unsafe { FfiBackend::new(ctx, batch_mock_step) }
            .with_extensions(batch_ext())
            .with_model_arch(ModelArch::NemoChonk)
            .with_mixed_batch(true)
            .with_latency_budget(halomesh_control_plane::ffi::LatencyBudget {
                step_budget_ms: 64.0,
                min_chunk: 16,
                max_chunk: 512,
            })
            .with_max_batch_seqs(3),
    );
    let (dir, auths, scheduler, budget) = nemo_scheduler_with_pool(backend, &[7], 256, 3);
    let submit = |n| submit_async_request(&scheduler, &auths[0], 7, vec![42; n], 6, None, None).1;
    let first = submit(502);
    permit.send(()).unwrap();
    permit.send(()).unwrap();
    engine.wait_for_steps(2);
    let later = submit(502);
    drop(permit);
    for rx in [first, later] {
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap()
                .output_tokens,
            6
        );
    }
    let mut prefills = Vec::new();
    for b in engine.records() {
        for slot in b.slots.iter().filter(|s| s.kind == HM_STEP_KIND_PREFILL) {
            assert!(!b.slots.iter().any(|s| s.kind == HM_STEP_KIND_DECODE));
            prefills.push((slot.seq_id, slot.token_count));
        }
    }
    assert_eq!(prefills, [(1, 502), (2, 502)]);
    drop(scheduler);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(feature = "nemo-nano")]
#[test]
fn nano_parked_sessions_keep_their_owners_until_release() {
    let engine = BatchMockEngine::new(2);
    let (dir, auths, scheduler, budget) =
        nemo_scheduler_with_pool(nemo_backend(&engine, batch_ext()), &[7, 8, 9, 10], 256, 5);
    let turn = |i: usize, prompt: Vec<u32>, park| {
        let auth = &auths[i];
        scheduler.submit_batch_with_session(
            auth,
            auth.user_id,
            "nemochonk",
            prompt,
            1,
            nemo_session(&scheduler, auth, park),
            &StringSink::default(),
        )
    };
    for i in 0..3 {
        turn(i, vec![1, 2], true).expect("park one owner");
    }
    assert_eq!(scheduler.running(), 3);
    let plain = || {
        submit_async_request(&scheduler, &auths[3], 10, vec![42; 12], 1, None, None)
            .1
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
    };
    let before = engine.records().len();
    let extra = plain();
    assert_eq!(extra.unwrap_err(), SchedulerError::Capacity);
    assert_eq!(engine.records().len(), before);
    assert_eq!(scheduler.running(), 3);
    assert_eq!(budget.lock().unwrap().kv_used(), 3 * NEMO_SEQ_STATE_BYTES);
    // Resuming an existing owner remains valid at capacity.
    let resumed = turn(0, vec![1, 2, 1000, 42], false).expect("resume full set");
    assert_eq!(resumed.cache_hit_tokens, 3);
    plain().expect("replacement prompt after release");
    // A divergent session has to retire the old owner before its replacement.
    turn(3, vec![3, 4], true).expect("fill third owner");
    let start = engine.records().len();
    turn(1, vec![9, 8], false).expect("replace divergent session");
    let records = engine.records();
    assert_eq!(records[start].slots[0].kind, HM_STEP_KIND_CANCEL);
    assert_eq!(records[start].slots[0].seq_id, 2);
    assert_eq!(records[start + 1].slots[0].kind, HM_STEP_KIND_PREFILL);
    assert_eq!(scheduler.running(), 2);
    drop(scheduler);
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ffi_rechecks_cancel_when_replacing_sink() {
    struct CancelOnDrop(Arc<AtomicBool>);
    impl TokenSink for CancelOnDrop {
        fn emit(&self, _: u32, _: &str, _: u32, _: u32) -> bool {
            true
        }
    }
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let engine = BatchMockEngine::new(1);
    let (dir, auths, scheduler, budget) =
        nemo_scheduler_with_pool(nemo_backend(&engine, batch_ext()), &[7], 8, 3);
    let flag = Arc::new(AtomicBool::new(false));
    let submit = |cancel: Arc<AtomicBool>, sink: Arc<dyn TokenSink>| {
        let (tx, rx) = std::sync::mpsc::channel();
        scheduler
            .submit_async_with_images(
                &auths[0],
                7,
                "nemochonk",
                vec![1, 2],
                1,
                SamplingParams::default(),
                false,
                None,
                None,
                cancel,
                Vec::new(),
                None,
                None,
                sink,
                Box::new(move |result| {
                    let _ = tx.send(result);
                }),
            )
            .unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap()
    };
    submit(
        Arc::new(AtomicBool::new(false)),
        Arc::new(CancelOnDrop(flag.clone())),
    )
    .unwrap();
    assert!(!flag.load(Ordering::Acquire));
    let result = submit(flag.clone(), Arc::new(StringSink::default()));
    assert!(flag.load(Ordering::Acquire));
    assert_eq!(
        result.unwrap_err(),
        SchedulerError::Backend(BackendError::Cancelled)
    );
    assert_eq!(
        engine
            .records()
            .iter()
            .flat_map(|r| &r.slots)
            .filter(|s| s.kind == HM_STEP_KIND_PREFILL)
            .count(),
        1
    );
    assert_eq!(budget.lock().unwrap().kv_used(), 0);
    drop(scheduler);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ffi_skipped_mixed_step_preserves_solo_prefill() {
    let mut engine = BatchMockEngine::new(3);
    let (entered, paused) = std::sync::mpsc::channel();
    let (resume, wait) = std::sync::mpsc::channel();
    engine.prepare = Some(PrepareGate {
        stage: true,
        entered,
        resume: Mutex::new(wait),
    });
    let (dir, auth, scheduler) = scheduler_for(batch_backend_opts(&engine, batch_ext(), true, 3));
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, decoder) = std::sync::mpsc::channel();
    scheduler
        .submit_async_with_images(
            &auth,
            7,
            "halomesh-model",
            vec![1, 2],
            3,
            SamplingParams::default(),
            false,
            None,
            None,
            cancel.clone(),
            Vec::new(),
            None,
            None,
            Arc::new(StringSink::default()),
            Box::new(move |result| {
                let _ = tx.send(result);
            }),
        )
        .unwrap();
    let timeout = Duration::from_secs(5);
    paused.recv_timeout(timeout).expect("initial prefill");
    let (_, prompt) = submit_async_request(&scheduler, &auth, 7, vec![3; 4096], 3, None, None);
    resume.send(()).unwrap();
    paused.recv_timeout(timeout).expect("staged mixed prefill");
    let mixed_size = engine.staged.lock().unwrap().last().unwrap().1.len();
    cancel.store(true, Ordering::Release);
    resume.send(()).unwrap();
    paused
        .recv_timeout(timeout)
        .expect("retry after cancellation");
    let retry_size = engine.staged.lock().unwrap().last().unwrap().1.len();
    resume.send(()).unwrap();
    assert!(mixed_size < 4096);
    assert_eq!(retry_size, 4096);
    assert_eq!(
        decoder.recv_timeout(timeout).unwrap().unwrap_err(),
        SchedulerError::Backend(BackendError::Cancelled)
    );
    assert_eq!(
        prompt.recv_timeout(timeout).unwrap().unwrap().output_tokens,
        3
    );
    let records = engine.records();
    let slots: Vec<_> = records.iter().flat_map(|r| &r.slots).collect();
    assert_eq!(
        slots
            .iter()
            .filter(|s| s.seq_id == 2 && s.kind == HM_STEP_KIND_PREFILL)
            .map(|s| s.token_count)
            .collect::<Vec<_>>(),
        [4096]
    );
    assert_eq!(
        slots
            .iter()
            .filter(|s| s.seq_id == 1 && s.kind == HM_STEP_KIND_CANCEL)
            .count(),
        1
    );
    drop(scheduler);
    std::fs::remove_dir_all(dir).unwrap();
}
