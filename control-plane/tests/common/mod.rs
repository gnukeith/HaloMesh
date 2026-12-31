#![allow(dead_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use halomesh_control_plane::ffi::{
    ArmorGuard, AudioBackend, Backend, MockBackend, UnavailableArmor, UnavailableAudio,
};
use halomesh_control_plane::http::{AppConfig, AppState};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::metrics::Metrics;
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixCoalescer};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig};
use halomesh_control_plane::tokenizer::HfTokenizer;

static COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn temp_dir(label: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-http-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

static TOKENIZER: LazyLock<Arc<HfTokenizer>> = LazyLock::new(|| {
    let path = std::env::var("HALOMESH_TOKENIZER_PATH")
        .expect("HALOMESH_TOKENIZER_PATH must point at the published tokenizer.json");
    Arc::new(HfTokenizer::from_file(path).expect("test tokenizer.json"))
});

pub fn tokenizer() -> Arc<HfTokenizer> {
    TOKENIZER.clone()
}

pub fn large_budget() -> Arc<Mutex<MemoryBudget>> {
    Arc::new(Mutex::new(
        MemoryBudget::new(512 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
    ))
}

pub fn make_state(
    keys: Arc<KeyStore>,
    backend: Arc<dyn Backend>,
    armor: Arc<dyn ArmorGuard>,
    audio: Arc<dyn AudioBackend>,
    config: AppConfig,
) -> AppState {
    let budget = large_budget();
    let tokenizer = tokenizer();
    let cache = Arc::new(Mutex::new(PrefixCache::new(budget.clone())));
    let scheduler = Arc::new(Scheduler::new(
        keys.clone(),
        budget,
        backend,
        SchedulerConfig {
            tokenizer_fingerprint: tokenizer.hash(),
            ..SchedulerConfig::default()
        },
    ));
    let publisher = halomesh_control_plane::checkpoint_publish::CheckpointPublisher::new(
        cache.clone(),
        keys.clone(),
        64,
    )
    .expect("publisher");
    AppState {
        keys,
        cache,
        publisher,
        coalescer: Arc::new(PrefixCoalescer::new()),
        scheduler,
        armor,
        audio,
        metrics: Arc::new(Metrics::new()),
        tokenizer,
        config,
    }
}

pub fn dechunk(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rest = bytes;
    loop {
        let Some(pos) = rest.windows(2).position(|w| w == b"\r\n") else {
            out.extend_from_slice(rest);
            break;
        };
        let size_text = String::from_utf8_lossy(&rest[..pos]);
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        let Ok(size) = usize::from_str_radix(size_text, 16) else {
            break;
        };
        rest = &rest[pos + 2..];
        if size == 0 {
            break;
        }
        if rest.len() < size {
            out.extend_from_slice(rest);
            break;
        }
        out.extend_from_slice(&rest[..size]);
        rest = &rest[size..];
        if rest.starts_with(b"\r\n") {
            rest = &rest[2..];
        }
    }
    out
}

pub fn default_state(keys: Arc<KeyStore>, backend: Arc<MockBackend>) -> AppState {
    make_state(
        keys,
        backend,
        Arc::new(UnavailableArmor),
        Arc::new(UnavailableAudio),
        AppConfig::default(),
    )
}
