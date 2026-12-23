//! HaloMesh control-plane binary: one public HTTP listener, no sidecars.

use std::env;
use std::error::Error;
use std::sync::{Arc, Mutex};

use axum::serve::ListenerExt;
use halomesh_control_plane::ffi::{
    ArmorGuard, AudioBackend, Backend, DEFAULT_MAX_BATCH_SEQS, DEFAULT_MIXED_PREFILL_CHUNK,
    HM_MIXED_PREFILL_CHUNK_MIN, HM_PREFILL_RING_CHUNK, LiveArmorConfig, LiveArmorGuard,
    LiveAudioBackend, LiveAudioConfig, LiveFabricConfig, LiveFabricLink, LiveRuntimeBackend,
    LiveRuntimeConfig, UnavailableArmor, UnavailableAudio, UnavailableBackend,
};
use halomesh_control_plane::http::{AppConfig, AppState, build_router};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;

const DEFAULT_KV_POOL_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const LIVE_LOAD_QUEUE_DEPTH: u32 = 16;
const LIVE_FABRIC_TIMEOUT_MS: u32 = 30_000;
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
    if !(1..=64).contains(&value) {
        return Err(format!("HALOMESH_MAX_BATCH_SEQS must be in 1..=64, got {value}").into());
    }
    Ok(value as usize)
}

fn parse_mixed_prefill_chunk_env() -> Result<usize, Box<dyn Error>> {
    let Some(value) = parse_optional_u64_env("HALOMESH_MIXED_PREFILL_CHUNK")? else {
        return Ok(DEFAULT_MIXED_PREFILL_CHUNK);
    };
    let min = HM_MIXED_PREFILL_CHUNK_MIN as u64;
    let max = HM_PREFILL_RING_CHUNK as u64;
    if !(min..=max).contains(&value) {
        return Err(
            format!("HALOMESH_MIXED_PREFILL_CHUNK must be in {min}..={max}, got {value}").into(),
        );
    }
    Ok(value as usize)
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

fn build_backend(tokenizer_path: &str) -> Result<Arc<dyn Backend>, Box<dyn Error>> {
    let Some(lib_path) = configured_env("HALOMESH_RUNTIME_LIB")? else {
        return Ok(Arc::new(UnavailableBackend));
    };
    let index_path = required_env("HALOMESH_INDEX_PATH")?;
    let text_shard = required_env("HALOMESH_TEXT_SHARD")?;
    let mtp_shard = configured_env("HALOMESH_MTP_SHARD")?;
    let vision_shard = configured_env("HALOMESH_VISION_SHARD")?;
    let kv_pool_bytes =
        parse_optional_u64_env("HALOMESH_KV_POOL_BYTES")?.unwrap_or(DEFAULT_KV_POOL_BYTES);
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
    let mixed_batch = parse_bool_env("HALOMESH_MIXED_BATCH")?.unwrap_or(false);
    let max_batch_seqs = parse_max_batch_seqs_env()?;
    let mixed_prefill_chunk = parse_mixed_prefill_chunk_env()?;
    let fabric = LiveFabricConfig {
        node_id: 0,
        qps_per_peer,
        timeout_ms: LIVE_FABRIC_TIMEOUT_MS,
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
        tokenizer_path: tokenizer_path.to_owned(),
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
        mixed_prefill_chunk,
        fabric,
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

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    // Secure default: bind loopback unless the operator explicitly selects an interface.
    let bind = env::var("HALOMESH_BIND").unwrap_or_else(|_| "127.0.0.1:8080".to_owned());
    let keys_db = env::var("HALOMESH_KEYS_DB").unwrap_or_else(|_| "keys.db".to_owned());
    let pepper = env::var("HALOMESH_PEPPER").unwrap_or_else(|_| "pepper.bin".to_owned());
    let admin_key = required_env("HALOMESH_ADMIN_KEY")?;
    let node_budget = parse_u64_env("HALOMESH_NODE_BUDGET_BYTES")?;
    let backbone = parse_u64_env("HALOMESH_BACKBONE_BYTES")?;
    let drafter = parse_u64_env("HALOMESH_DRAFTER_BYTES")?;
    let tokenizer_path = required_env("HALOMESH_TOKENIZER_PATH")?;
    let user_quota = parse_optional_u64_env("HALOMESH_USER_KV_QUOTA_BYTES")?;
    let max_context_tokens = parse_context_env()?;
    let backend_timeout_secs = parse_optional_u64_env("HALOMESH_BACKEND_TIMEOUT_SECS")?;
    let served_model =
        configured_env("HALOMESH_MODEL_ID")?.unwrap_or_else(|| DEFAULT_MODEL_ID.to_owned());
    let vision_enabled = configured_env("HALOMESH_VISION_SHARD")?.is_some()
        || parse_bool_env("HALOMESH_VISION_ENABLED")?.unwrap_or(false);

    let tokenizer = Arc::new(HfTokenizer::from_file(&tokenizer_path)?);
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
    let cache = Arc::new(Mutex::new(PrefixCache::with_user_quota(
        budget.clone(),
        quota,
    )));
    let coalescer = Arc::new(PrefixCoalescer::new());
    // A configured live component must attach cleanly; never fall back to a
    // placeholder when its library, shards, fabric, model, or NPU is missing.
    let backend = build_backend(&tokenizer_path)?;
    let armor = build_armor()?;
    let audio = build_audio()?;
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        backend,
        SchedulerConfig {
            max_context_tokens,
            tokenizer_fingerprint: tokenizer.hash(),
            ..SchedulerConfig::default()
        },
    ));
    let metrics = Arc::new(Metrics::new());
    let mut config = AppConfig::default();
    if let Some(secs) = backend_timeout_secs {
        let timeout = std::time::Duration::from_secs(secs);
        config.backend_timeout = timeout;
        config.stream_idle_timeout = config.stream_idle_timeout.max(timeout);
    }
    config.max_context_tokens = max_context_tokens;
    config.max_tokens_limit = config.max_tokens_limit.min(max_context_tokens as u32);
    config.served_model = served_model;
    config.vision_enabled = vision_enabled;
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
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
