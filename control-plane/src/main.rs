//! HaloMesh control-plane binary: one public HTTP listener, no sidecars.

use std::env;
use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

unsafe extern "C" {
    fn _exit(status: std::ffi::c_int) -> !;
}

use axum::serve::ListenerExt;
use halomesh_control_plane::ffi::{
    ArmorGuard, AudioBackend, Backend, DEFAULT_MAX_BATCH_SEQS, DEFAULT_MIXED_PREFILL_CHUNK_MIN,
    DEFAULT_SOLO_PREFILL_CHUNK, DEFAULT_STEP_BUDGET_MS, GGUF_SHARD_COUNT, HM_MAX_BATCH_SEQS,
    HM_MIXED_PREFILL_CHUNK_MAX, HM_MIXED_PREFILL_CHUNK_MIN, HM_STEP_PREFILL_RING_TOKENS,
    LatencyBudget, LiveArmorConfig, LiveArmorGuard, LiveAudioBackend, LiveAudioConfig,
    LiveFabricConfig, LiveFabricLink, LiveRuntimeBackend, LiveRuntimeConfig, MAX_STEP_BUDGET_MS,
    MIN_SOLO_PREFILL_CHUNK, MIN_STEP_BUDGET_MS, UnavailableArmor, UnavailableAudio,
    UnavailableBackend,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{
    DEFAULT_FAIRNESS_LEAD_CAP, DEFAULT_SUFFIX_MAX_K, MAX_FAIRNESS_LEAD_CAP, MAX_SUFFIX_K,
    Scheduler, SchedulerConfig,
};
use halomesh_control_plane::session::{
    DEFAULT_MAX_PARKED_SESSIONS, DEFAULT_SESSION_TTL_SECS, MAX_PARKED_SESSION_CEILING,
    MAX_SESSION_TTL_SECS, session_ttl,
};
use halomesh_control_plane::tokenizer::HfTokenizer;
use halomesh_control_plane::trace_sink::TraceSink;

const DEFAULT_KV_POOL_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const LIVE_LOAD_QUEUE_DEPTH: u32 = 16;
const LIVE_FABRIC_TIMEOUT_MS: u32 = 60_000;
const DEFAULT_MODEL_ID: &str = "halomesh-model";

fn required_env(name: &str) -> Result<String, Box<dyn Error>> {
    env::var(name).map_err(|_| format!("missing required environment variable {name}").into())
}

fn optional_env(name: &str) -> Result<Option<String>, Box<dyn Error>> {
    match env::var(name) {
        Err(env::VarError::NotPresent) => Ok(None),
        Err(env::VarError::NotUnicode(_)) => Err(format!("{name} must be valid UTF-8").into()),
        Ok(raw) if raw.trim().is_empty() => Ok(None),
        Ok(raw) => Ok(Some(raw)),
    }
}

fn configured_env(name: &str) -> Result<Option<String>, Box<dyn Error>> {
    match env::var(name) {
        Err(env::VarError::NotPresent) => Ok(None),
        Err(env::VarError::NotUnicode(_)) => Err(format!("{name} must be valid UTF-8").into()),
        Ok(raw) if raw.trim().is_empty() => Err(format!("{name} must not be empty").into()),
        Ok(raw) => Ok(Some(raw)),
    }
}

fn parse_u64_env(name: &str) -> Result<u64, Box<dyn Error>> {
    let raw = required_env(name)?;
    raw.parse::<u64>()
        .map_err(|_| format!("invalid integer in {name}").into())
}

fn parse_optional_u64_env(name: &str) -> Result<Option<u64>, Box<dyn Error>> {
    match env::var(name) {
        Err(env::VarError::NotPresent) => Ok(None),
        Err(env::VarError::NotUnicode(_)) => Err(format!("{name} must be valid UTF-8").into()),
        Ok(raw) => {
            let value = raw
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("invalid integer in {name}"))?;
            if value == 0 {
                return Err(format!("{name} must be positive").into());
            }
            Ok(Some(value))
        }
    }
}

fn parse_optional_u32_env(name: &str) -> Result<Option<u32>, Box<dyn Error>> {
    match optional_env(name)? {
        None => Ok(None),
        Some(raw) => raw
            .trim()
            .parse::<u32>()
            .map(Some)
            .map_err(|_| format!("invalid integer in {name}").into()),
    }
}

fn parse_bool_env(name: &str) -> Result<Option<bool>, Box<dyn Error>> {
    match env::var(name) {
        Err(env::VarError::NotPresent) => Ok(None),
        Err(env::VarError::NotUnicode(_)) => Err(format!("{name} must be valid UTF-8").into()),
        Ok(raw) => match raw.trim() {
            "1" | "true" => Ok(Some(true)),
            "0" | "false" => Ok(Some(false)),
            other => Err(format!("{name} must be 0 or 1, got {other}").into()),
        },
    }
}

fn parse_max_batch_seqs_env() -> Result<usize, Box<dyn Error>> {
    let Some(value) = parse_optional_u64_env("HALOMESH_MAX_BATCH_SEQS")? else {
        return Ok(DEFAULT_MAX_BATCH_SEQS);
    };
    if !(1..=HM_MAX_BATCH_SEQS as u64).contains(&value) {
        return Err(format!(
            "HALOMESH_MAX_BATCH_SEQS must be in 1..={HM_MAX_BATCH_SEQS}, got {value}"
        )
        .into());
    }
    Ok(value as usize)
}

fn parse_latency_budget_env() -> Result<LatencyBudget, Box<dyn Error>> {
    let step_budget_ms = match parse_optional_u64_env("HALOMESH_STEP_BUDGET_MS")? {
        Some(value) => {
            let value = value as f64;
            if !(MIN_STEP_BUDGET_MS..=MAX_STEP_BUDGET_MS).contains(&value) {
                return Err(format!(
                    "HALOMESH_STEP_BUDGET_MS must be in {MIN_STEP_BUDGET_MS}..={MAX_STEP_BUDGET_MS}, got {value}"
                )
                .into());
            }
            value
        }
        None => DEFAULT_STEP_BUDGET_MS,
    };
    let hard_min = HM_MIXED_PREFILL_CHUNK_MIN as u64;
    let hard_max = HM_MIXED_PREFILL_CHUNK_MAX as u64;
    let legacy_max = parse_optional_u64_env("HALOMESH_MIXED_PREFILL_CHUNK")?;
    let min = match parse_optional_u64_env("HALOMESH_MIXED_PREFILL_CHUNK_MIN")? {
        Some(value) => value,
        None => legacy_max
            .map(|value| {
                value
                    .min(DEFAULT_MIXED_PREFILL_CHUNK_MIN as u64)
                    .max(hard_min)
            })
            .unwrap_or(DEFAULT_MIXED_PREFILL_CHUNK_MIN as u64),
    };
    let max = match parse_optional_u64_env("HALOMESH_MIXED_PREFILL_CHUNK_MAX")? {
        Some(value) => value,
        None => legacy_max.unwrap_or(hard_max),
    };
    if !(hard_min..=hard_max).contains(&min) {
        return Err(format!(
            "HALOMESH_MIXED_PREFILL_CHUNK_MIN must be in {hard_min}..={hard_max}, got {min}"
        )
        .into());
    }
    if !(min..=hard_max).contains(&max) {
        return Err(format!(
            "HALOMESH_MIXED_PREFILL_CHUNK_MAX must be in {min}..={hard_max}, got {max}"
        )
        .into());
    }
    Ok(LatencyBudget {
        step_budget_ms,
        min_chunk: min as usize,
        max_chunk: max as usize,
    }
    .clamped())
}

fn parse_solo_prefill_chunk_env() -> Result<usize, Box<dyn Error>> {
    let Some(value) = parse_optional_u64_env("HALOMESH_SOLO_PREFILL_CHUNK")? else {
        return Ok(DEFAULT_SOLO_PREFILL_CHUNK);
    };
    let min = MIN_SOLO_PREFILL_CHUNK as u64;
    let max = HM_STEP_PREFILL_RING_TOKENS as u64;
    if !(min..=max).contains(&value) {
        return Err(
            format!("HALOMESH_SOLO_PREFILL_CHUNK must be in {min}..={max}, got {value}").into(),
        );
    }
    Ok(value as usize)
}

fn parse_suffix_max_k_env() -> Result<u32, Box<dyn Error>> {
    let Some(value) = parse_optional_u64_env("HALOMESH_CP_SUFFIX_MAX_K")? else {
        return Ok(DEFAULT_SUFFIX_MAX_K);
    };
    if !(1..=MAX_SUFFIX_K as u64).contains(&value) {
        return Err(
            format!("HALOMESH_CP_SUFFIX_MAX_K must be in 1..={MAX_SUFFIX_K}, got {value}").into(),
        );
    }
    Ok(value as u32)
}

fn parse_fairness_lead_cap_env() -> Result<u32, Box<dyn Error>> {
    let Some(value) = parse_optional_u64_env("HALOMESH_FAIRNESS_LEAD_CAP")? else {
        return Ok(DEFAULT_FAIRNESS_LEAD_CAP);
    };
    if !(1..=MAX_FAIRNESS_LEAD_CAP as u64).contains(&value) {
        return Err(format!(
            "HALOMESH_FAIRNESS_LEAD_CAP must be in 1..={MAX_FAIRNESS_LEAD_CAP}, got {value}"
        )
        .into());
    }
    Ok(value as u32)
}

fn parse_session_config_env() -> Result<(usize, std::time::Duration), Box<dyn Error>> {
    let max_parked = match parse_optional_u64_env("HALOMESH_MAX_PARKED_SESSIONS")? {
        Some(value) => {
            if !(1..=MAX_PARKED_SESSION_CEILING as u64).contains(&value) {
                return Err(format!(
                    "HALOMESH_MAX_PARKED_SESSIONS must be in 1..={MAX_PARKED_SESSION_CEILING}, got {value}"
                )
                .into());
            }
            value as usize
        }
        None => DEFAULT_MAX_PARKED_SESSIONS,
    };
    let ttl_secs = match parse_optional_u64_env("HALOMESH_SESSION_TTL_SECS")? {
        Some(value) => {
            if !(1..=MAX_SESSION_TTL_SECS).contains(&value) {
                return Err(format!(
                    "HALOMESH_SESSION_TTL_SECS must be in 1..={MAX_SESSION_TTL_SECS}, got {value}"
                )
                .into());
            }
            value
        }
        None => DEFAULT_SESSION_TTL_SECS,
    };
    Ok((max_parked, session_ttl(ttl_secs)))
}

fn parse_context_env() -> Result<usize, Box<dyn Error>> {
    let Some(value) = parse_optional_u64_env("HALOMESH_MAX_CONTEXT_TOKENS")? else {
        return Ok(1_048_576);
    };
    match value {
        262_144 | 524_288 | 1_048_576 => Ok(value as usize),
        other => Err(format!(
            "HALOMESH_MAX_CONTEXT_TOKENS must be 262144, 524288, or 1048576, got {other}"
        )
        .into()),
    }
}

fn parse_gguf_shards(raw: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let parts: Vec<String> = raw.split(',').map(|part| part.trim().to_owned()).collect();
    if parts.len() != GGUF_SHARD_COUNT {
        return Err(format!(
            "HALOMESH_GGUF_SHARDS must list {GGUF_SHARD_COUNT} target GGUF parts, got {}",
            parts.len()
        )
        .into());
    }
    if parts.iter().any(|part| part.is_empty()) {
        return Err(format!(
            "HALOMESH_GGUF_SHARDS must list {GGUF_SHARD_COUNT} nonempty target GGUF parts"
        )
        .into());
    }
    for (index, part) in parts.iter().enumerate() {
        if parts[..index].iter().any(|other| other == part) {
            return Err(format!(
                "HALOMESH_GGUF_SHARDS must list {GGUF_SHARD_COUNT} distinct target GGUF parts, duplicate {part}"
            )
            .into());
        }
    }
    Ok(parts)
}

fn gguf_shards_env() -> Result<Vec<String>, Box<dyn Error>> {
    let Some(raw) = configured_env("HALOMESH_GGUF_SHARDS")? else {
        return Ok(Vec::new());
    };
    parse_gguf_shards(&raw)
}

fn reject_gguf_legacy_conflicts() -> Result<(), Box<dyn Error>> {
    for name in [
        "HALOMESH_INDEX_PATH",
        "HALOMESH_TEXT_SHARD",
        "HALOMESH_MTP_SHARD",
        "HALOMESH_VISION_SHARD",
        "HALOMESH_TOKENIZER_PATH",
    ] {
        if configured_env(name)?.is_some() {
            return Err(format!("{name} cannot be combined with HALOMESH_GGUF_SHARDS").into());
        }
    }
    if parse_bool_env("HALOMESH_VISION_ENABLED")?.unwrap_or(false) {
        return Err(
            "HALOMESH_VISION_ENABLED cannot be enabled with HALOMESH_GGUF_SHARDS (NemoChonk GGUF path is text-only)"
                .into(),
        );
    }
    if parse_bool_env("HALOMESH_SPEC_ENABLED")?.unwrap_or(false) {
        return Err(
            "HALOMESH_SPEC_ENABLED cannot be enabled with HALOMESH_GGUF_SHARDS (NemoChonk has no external draft verify path)"
                .into(),
        );
    }
    Ok(())
}

fn build_backend(
    tokenizer_path: Option<&str>,
    gguf_shards: &[String],
    kv_pool_bytes: u64,
) -> Result<Arc<dyn Backend>, Box<dyn Error>> {
    let use_gguf = !gguf_shards.is_empty();
    if use_gguf {
        reject_gguf_legacy_conflicts()?;
    }
    let Some(lib_path) = configured_env("HALOMESH_RUNTIME_LIB")? else {
        return Ok(Arc::new(UnavailableBackend));
    };
    let index_path = if use_gguf {
        String::new()
    } else {
        required_env("HALOMESH_INDEX_PATH")?
    };
    let text_shard = if use_gguf {
        String::new()
    } else {
        required_env("HALOMESH_TEXT_SHARD")?
    };
    let mtp_shard = if use_gguf {
        None
    } else {
        configured_env("HALOMESH_MTP_SHARD")?
    };
    let vision_shard = if use_gguf {
        None
    } else {
        configured_env("HALOMESH_VISION_SHARD")?
    };
    let engram_hot_bytes = parse_optional_u64_env("HALOMESH_ENGRAM_HOT_BYTES")?.unwrap_or(0);
    let key_path = required_env("HALOMESH_RDMA_KEY_PATH")?;
    let mut links = Vec::with_capacity(2);
    for index in 0..2 {
        let peer_id = required_env(&format!("HALOMESH_RDMA_PEER_ID{index}"))?
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid integer in HALOMESH_RDMA_PEER_ID{index}"))?;
        let gid_raw = parse_optional_u32_env(&format!("HALOMESH_RDMA_GID{index}"))?.unwrap_or(0);
        let gid_index = u8::try_from(gid_raw)
            .map_err(|_| format!("HALOMESH_RDMA_GID{index} must be in 0..=255"))?;
        links.push(LiveFabricLink {
            dev_name: required_env(&format!("HALOMESH_RDMA_DEV{index}"))?,
            netdev: required_env(&format!("HALOMESH_RDMA_NETDEV{index}"))?,
            local_ip: required_env(&format!("HALOMESH_RDMA_LOCAL_IP{index}"))?,
            peer_ip: required_env(&format!("HALOMESH_RDMA_PEER_IP{index}"))?,
            peer_id,
            gid_index,
            port_num: 1,
        });
    }
    let qps_per_peer = match parse_optional_u32_env("HALOMESH_RDMA_QPS")? {
        Some(0) => return Err("HALOMESH_RDMA_QPS must be positive".into()),
        Some(value) => value,
        None => 2,
    };
    let verify_shards = parse_bool_env("HALOMESH_VERIFY_SHARDS")?.unwrap_or(false);
    let spec_enabled = parse_bool_env("HALOMESH_SPEC_ENABLED")?.unwrap_or(false);
    // Mixed batching is the default; the worker only takes the mixed path when
    // the loaded runtime exposes `hm_engine_stage_prefill_tokens`.
    let mixed_batch = parse_bool_env("HALOMESH_MIXED_BATCH")?.unwrap_or(true);
    let max_batch_seqs = parse_max_batch_seqs_env()?;
    let latency_budget = parse_latency_budget_env()?;
    let solo_prefill_chunk = parse_solo_prefill_chunk_env()?;
    let (session_max_parked, session_ttl) = parse_session_config_env()?;
    let fabric_timeout_ms = parse_optional_u32_env("HALOMESH_RDMA_TIMEOUT_MS")?
        .unwrap_or(LIVE_FABRIC_TIMEOUT_MS)
        .clamp(1_000, 60_000);
    let fabric = LiveFabricConfig {
        node_id: 0,
        qps_per_peer,
        timeout_ms: fabric_timeout_ms,
        key_path,
        links,
        engram_layer1_path: configured_env("HALOMESH_ENGRAM_L1_PATH")?,
        engram_layer14_path: configured_env("HALOMESH_ENGRAM_L14_PATH")?,
        engram_token_map_path: configured_env("HALOMESH_ENGRAM_TOKEN_MAP_PATH")?,
        engram_hot_bytes,
    };
    let config = LiveRuntimeConfig {
        lib_path,
        index_path,
        tokenizer_path: tokenizer_path.unwrap_or("").to_owned(),
        text_shard,
        mtp_shard,
        vision_shard,
        kv_pool_bytes,
        hot_cache_bytes: 0,
        load_queue_depth: LIVE_LOAD_QUEUE_DEPTH,
        verify_shards,
        spec_enabled,
        mixed_batch,
        max_batch_seqs,
        latency_budget,
        solo_prefill_chunk,
        session_max_parked,
        session_ttl,
        fabric,
        gguf_shards: gguf_shards.to_vec(),
    };
    LiveRuntimeBackend::open(&config)
        .map(|backend| Arc::new(backend) as Arc<dyn Backend>)
        .map_err(|err| format!("failed to attach live HaloMesh runtime: {err}").into())
}

fn build_armor() -> Result<Arc<dyn ArmorGuard>, Box<dyn Error>> {
    let Some(lib_path) = configured_env("HALOMESH_ARMOR_LIB")? else {
        return Ok(Arc::new(UnavailableArmor));
    };
    let model_dir = required_env("HALOMESH_ARMOR_MODEL_DIR")?;
    let timeout_ms = parse_optional_u32_env("HALOMESH_ARMOR_TIMEOUT_MS")?.unwrap_or(0);
    let threads = parse_optional_u32_env("HALOMESH_ARMOR_THREADS")?.unwrap_or(0);
    LiveArmorGuard::open(&LiveArmorConfig {
        lib_path,
        model_dir,
        timeout_ms,
        threads,
    })
    .map(|guard| Arc::new(guard) as Arc<dyn ArmorGuard>)
    .map_err(|err| format!("failed to attach live CPU Tool Armor: {err}").into())
}

fn build_audio() -> Result<Arc<dyn AudioBackend>, Box<dyn Error>> {
    let Some(lib_path) = configured_env("HALOMESH_AUDIO_LIB")? else {
        return Ok(Arc::new(UnavailableAudio));
    };
    let model_dir = required_env("HALOMESH_AUDIO_MODEL_DIR")?;
    let npu_backend_lib = configured_env("HALOMESH_AUDIO_NPU_BACKEND")?;
    let device_path = configured_env("HALOMESH_AUDIO_DEVICE")?;
    LiveAudioBackend::open(&LiveAudioConfig {
        lib_path,
        model_dir,
        npu_backend_lib,
        device_path,
    })
    .map(|audio| Arc::new(audio) as Arc<dyn AudioBackend>)
    .map_err(|err| format!("failed to attach live NPU audio worker: {err}").into())
}

fn main() -> Result<(), Box<dyn Error>> {
    // Secure default: bind loopback unless the operator explicitly selects an interface.
    let bind = env::var("HALOMESH_BIND").unwrap_or_else(|_| "127.0.0.1:8080".to_owned());
    let keys_db = env::var("HALOMESH_KEYS_DB").unwrap_or_else(|_| "keys.db".to_owned());
    let pepper = env::var("HALOMESH_PEPPER").unwrap_or_else(|_| "pepper.bin".to_owned());
    let admin_key = required_env("HALOMESH_ADMIN_KEY")?;
    let node_budget = parse_u64_env("HALOMESH_NODE_BUDGET_BYTES")?;
    let backbone = parse_u64_env("HALOMESH_BACKBONE_BYTES")?;
    let drafter = parse_u64_env("HALOMESH_DRAFTER_BYTES")?;
    let gguf_shards = gguf_shards_env()?;
    if !gguf_shards.is_empty() {
        reject_gguf_legacy_conflicts()?;
    }
    let tokenizer_path = if gguf_shards.is_empty() {
        Some(required_env("HALOMESH_TOKENIZER_PATH")?)
    } else {
        None
    };
    let user_quota = parse_optional_u64_env("HALOMESH_USER_KV_QUOTA_BYTES")?;
    let kv_pool_bytes =
        parse_optional_u64_env("HALOMESH_KV_POOL_BYTES")?.unwrap_or(DEFAULT_KV_POOL_BYTES);
    let max_context_tokens = parse_context_env()?;
    let suffix_max_k = parse_suffix_max_k_env()?;
    let fairness_lead_cap = parse_fairness_lead_cap_env()?;
    let backend_timeout_secs = parse_optional_u64_env("HALOMESH_BACKEND_TIMEOUT_SECS")?;
    let served_model =
        configured_env("HALOMESH_MODEL_ID")?.unwrap_or_else(|| DEFAULT_MODEL_ID.to_owned());
    let vision_enabled = configured_env("HALOMESH_VISION_SHARD")?.is_some()
        || parse_bool_env("HALOMESH_VISION_ENABLED")?.unwrap_or(false);

    let tokenizer = Arc::new(match &tokenizer_path {
        Some(path) => HfTokenizer::from_file(path)?,
        None => HfTokenizer::from_gguf_shard(&gguf_shards[0])?,
    });
    let keys = Arc::new(KeyStore::open(&keys_db, &pepper, Some(&admin_key))?);
    let budget = Arc::new(Mutex::new(MemoryBudget::new(
        node_budget,
        backbone,
        drafter,
    )?));
    let quota = match user_quota {
        Some(quota) => quota,
        None => budget
            .lock()
            .map(|guard| (guard.kv_limit() / 4).max(1))
            .unwrap_or(1),
    };
    let cache = Arc::new(Mutex::new(PrefixCache::with_user_quota_for_arch_and_pool(
        budget.clone(),
        quota,
        tokenizer.arch(),
        kv_pool_bytes,
    )?));
    let coalescer = Arc::new(PrefixCoalescer::new());
    // A configured live component must attach cleanly; never fall back to a
    // placeholder when its library, shards, fabric, model, or NPU is missing.
    let trace_sink_cfg = if let Some(sink_url) = configured_env("HALOMESH_TRACE_SINK_URL")? {
        Some((sink_url, configured_env("HALOMESH_TRACE_SINK_TOKEN")?))
    } else {
        None
    };
    let armor = build_armor()?;
    let audio = build_audio()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let backend = build_backend(tokenizer_path.as_deref(), &gguf_shards, kv_pool_bytes)?;
    let monitor_backend = backend.is_available();
    let backend_owner = Arc::clone(&backend);
    let backend_drop_done = backend_owner.drop_signal();
    let backend_weak: Weak<dyn Backend> = Arc::downgrade(&backend);
    let watch_backend: Weak<dyn Backend> = Arc::downgrade(&backend);
    let armor_owner = Arc::clone(&armor);
    let audio_owner = Arc::clone(&audio);
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        backend,
        SchedulerConfig {
            max_context_tokens,
            tokenizer_fingerprint: tokenizer.hash(),
            suffix_max_k,
            fairness_lead_cap,
            model_arch: tokenizer.arch(),
            native_kv_pool_bytes: kv_pool_bytes,
            ..SchedulerConfig::default()
        },
    ));
    let metrics = Arc::new(Metrics::new());
    let mut config = AppConfig::default();
    if let Some(secs) = backend_timeout_secs {
        let timeout = Duration::from_secs(secs);
        config.backend_timeout = timeout;
        config.stream_idle_timeout = config.stream_idle_timeout.max(timeout);
    }
    config.max_context_tokens = max_context_tokens;
    config.max_tokens_limit = config.max_tokens_limit.min(max_context_tokens as u32);
    config.served_model = served_model;
    config.vision_enabled = vision_enabled;
    #[cfg(feature = "private-completion-receipt")]
    {
        config.receipt_sink = halomesh_control_plane::receipt::ReceiptSink::from_env()?;
    }

    let fatal_exit = Arc::new(AtomicBool::new(false));
    let fatal_exit_shutdown = fatal_exit.clone();
    let serve_result: Result<(), Box<dyn Error>> = rt.block_on(async move {
        if let Some((sink_url, sink_token)) = trace_sink_cfg {
            config.trace_sink = Some(
                TraceSink::spawn(&sink_url, sink_token)
                    .map_err(|err| format!("failed to configure trace sink: {err}"))?,
            );
        }
        let state = AppState {
            keys,
            cache,
            coalescer,
            scheduler,
            armor,
            audio,
            metrics,
            tokenizer,
            config,
        };
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind(&bind).await?;
        let listener = listener.tap_io(|stream| {
            stream
                .set_nodelay(true)
                .expect("TCP_NODELAY is required for the streaming gateway");
        });
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let stop_signal = async {
                    #[cfg(unix)]
                    {
                        let mut sigterm = match tokio::signal::unix::signal(
                            tokio::signal::unix::SignalKind::terminate(),
                        ) {
                            Ok(sig) => Some(sig),
                            Err(err) => {
                                eprintln!(
                                    "halomesh-control-plane: failed to register SIGTERM handler: {err}"
                                );
                                None
                            }
                        };
                        let term = async {
                            if let Some(ref mut s) = sigterm {
                                let _ = s.recv().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        };
                        tokio::select! {
                            _ = tokio::signal::ctrl_c() => {}
                            () = term => {}
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = tokio::signal::ctrl_c().await;
                    }
                };
                if monitor_backend {
                    let fatal_watch = async {
                        let mut ticker = tokio::time::interval(Duration::from_millis(500));
                        loop {
                            ticker.tick().await;
                            match watch_backend.upgrade() {
                                Some(active) if !active.is_available() => {
                                    drop(active);
                                    eprintln!(
                                        "halomesh-control-plane: backend entered fatal state; exiting for supervisor restart"
                                    );
                                    fatal_exit_shutdown.store(true, Ordering::Release);
                                    // Bound full shutdown + teardown (above 250 ms flush + 2 s
                                    // runtime drain + 6 s C++ teardown sum) so a wedged client or
                                    // HIP/RDMA driver cannot block systemd recovery.
                                    std::thread::spawn(|| {
                                        std::thread::sleep(Duration::from_secs(12));
                                        eprintln!(
                                            "halomesh-control-plane: shutdown timed out after fatal backend fault; forcing exit"
                                        );
                                        // SAFETY: immediate process termination after bounded teardown grace.
                                        unsafe { _exit(1) };
                                    });
                                    // Allow in-flight HTTP 503 responses to flush before closing listener.
                                    tokio::time::sleep(Duration::from_millis(250)).await;
                                    break;
                                }
                                None => break,
                                _ => {}
                            }
                        }
                    };
                    tokio::select! {
                        () = stop_signal => {}
                        () = fatal_watch => {}
                    }
                } else {
                    stop_signal.await;
                }
            })
            .await?;
        Ok(())
    });

    // Wake any queued/blocked backend calls (such as admin purges) before
    // draining Tokio connection and blocking tasks past axum's drop boundary.
    backend_owner.begin_shutdown();
    rt.shutdown_timeout(Duration::from_secs(2));
    drop(backend_owner);
    drop(armor_owner);
    drop(audio_owner);
    if let Some(done_signal) = backend_drop_done {
        let (mu, cv) = done_signal.as_ref();
        let guard = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let (guard, timeout) = cv
            .wait_timeout_while(guard, Duration::from_secs(7), |finished| !*finished)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if timeout.timed_out() && !*guard {
            eprintln!(
                "halomesh-control-plane: backend teardown still in progress at exit (strong_count={})",
                backend_weak.strong_count()
            );
        }
    } else {
        for _ in 0..200 {
            if backend_weak.strong_count() == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if backend_weak.strong_count() > 0 {
            eprintln!(
                "halomesh-control-plane: backend handle still referenced at exit (strong_count={})",
                backend_weak.strong_count()
            );
        }
    }

    let exit_code = match serve_result {
        Ok(()) => i32::from(fatal_exit.load(Ordering::Acquire)),
        Err(err) => {
            eprintln!("halomesh-control-plane: server error: {err}");
            1
        }
    };
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let _ = std::io::Write::flush(&mut std::io::stderr());
    // SAFETY: Tokio runtime has drained and Backend::drop (hm_engine_destroy)
    // has completed (or reached its bounded timeout); bypass libc atexit so
    // detached background threads cannot race OpenSSL/ROCr finalizers.
    unsafe { _exit(exit_code) };
}

#[cfg(test)]
mod tests {
    use super::parse_gguf_shards;
    use halomesh_control_plane::ffi::GGUF_SHARD_COUNT;

    #[test]
    #[cfg(not(feature = "nemo-nano"))]
    fn gguf_shards_require_six_nonempty_distinct_paths() {
        assert_eq!(GGUF_SHARD_COUNT, 6);
        let parsed =
            parse_gguf_shards(" /a/0.gguf , /a/1.gguf,/a/2.gguf,/a/3.gguf,/a/4.gguf,/a/5.gguf ")
                .expect("valid shards");
        assert_eq!(parsed[0], "/a/0.gguf");
        assert_eq!(parsed[5], "/a/5.gguf");
        for raw in [
            "",
            "   ",
            "/a/0,/a/1",
            "/a/0,/a/1,/a/2,/a/3,/a/4",
            "/a/0,/a/1,/a/2,/a/3,/a/4,/a/5,/a/6",
            "/a/0,,/a/2,/a/3,/a/4,/a/5",
            "/a/0,/a/1,/a/2,/a/3,/a/4,",
            ",/a/1,/a/2,/a/3,/a/4,/a/5",
            "/a/0,/a/0,/a/2,/a/3,/a/4,/a/5",
        ] {
            assert!(parse_gguf_shards(raw).is_err(), "accepted {raw:?}");
        }
    }

    #[test]
    #[cfg(feature = "nemo-nano")]
    fn gguf_shards_require_two_nonempty_distinct_paths() {
        assert_eq!(GGUF_SHARD_COUNT, 2);
        let parsed = parse_gguf_shards(" /a/0.gguf , /a/1.gguf ").expect("valid shards");
        assert_eq!(parsed[0], "/a/0.gguf");
        assert_eq!(parsed[1], "/a/1.gguf");
        assert_eq!(parsed.len(), 2);
        for raw in [
            "",
            "   ",
            "/a/0",
            "/a/0,/a/1,/a/2",
            "/a/0,/a/1,/a/2,/a/3,/a/4,/a/5",
            "/a/0,,/a/1",
            "/a/0,/a/1,",
            ",/a/0,/a/1",
            "/a/0,/a/0",
        ] {
            assert!(parse_gguf_shards(raw).is_err(), "accepted {raw:?}");
        }
    }
}
