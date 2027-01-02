//! Multi-pack TinyASR model registry and native streaming / file session runners.
//!
//! Architecture & memory invariants:
//! - Models are loaded once at startup into read-only `Arc<Registry>` and shared
//!   across all concurrent sessions without a global lock.
//! - Live streaming (`Session`) uses `live_models` (no `tinypar` attached) AND a
//!   bounded 1.0 s (64 KiB) Silero-VAD silence gate before speech and after long
//!   post-commit pauses, guaranteeing strictly O(1) RAM even across hours of silence
//!   or continuous speech while preserving exact timeline timestamps.
//! - Auto language detection (`language="auto"`) retries up to TinyASR's 30 s LID
//!   window and fails closed rather than silently picking an arbitrary pack.
//! - Multi-pack / `--para` deployments share one bounded `SharedPool` via
//!   `set_parallel_for` so total worker threads never oversubscribe pinned cores.

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufReader, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

use tinyasr::{
    DEFAULT_CONTEXT_SCORE, Event, Models, Options, SAMPLE_RATE, Session, Transcription, Vad,
    VadState,
};

use crate::pcm::StreamingDecoder;
use crate::protocol::{
    StartRequest, StreamMode, TAG_AUDIO, TAG_DONE, TAG_EVENT, TAG_FINISH, TAG_READY,
    format_commit_event, format_done, format_eou_event, format_partial_event, format_ready,
    join_words, read_frame, write_error, write_frame,
};

const LID_LIVE_VOICED_STEP_SAMPLES: usize = 19_200; // 1.2 s of voiced speech per retry
const LID_LIVE_INITIAL_MAX_SAMPLES: usize = 48_000; // 3.0 s before first attempt
const LID_MAX_BUFFER_SAMPLES: usize = 480_000; // 30 s hard cap (tinylid reads at most 30 s)
const VAD_CHUNK: usize = 512; // Silero VAD 32 ms chunk at 16 kHz
const LIVE_STEP_SAMPLES: usize = 640; // 40 ms TinyASR streaming step
const DEFAULT_VAD_ON: f32 = 0.5;
const DEFAULT_VAD_OFF: f32 = 0.35;
/// Bounded 1.0 s pre-roll buffer kept during idle silence (64 KiB of f32).
const PRE_ROLL_SAMPLES: usize = 16_000;
/// Recycle an active `Session` after 5.0 s of unbroken VAD silence so
/// `Session::aud` never accumulates across long pauses.
const IDLE_RECYCLE_SAMPLES: usize = 80_000;
/// Recycle an active `Session` at the next clean sentence pause after 5 minutes
/// of continuous speech so upstream `Decoding::ctx` remains strictly O(1).
const CONTINUOUS_RECYCLE_SAMPLES: u64 = 300 * (SAMPLE_RATE as u64);
/// Hard safety ceiling (20 minutes nonstop with zero pauses) bounding `Decoding::ctx`.
const CONTINUOUS_HARD_RECYCLE_SAMPLES: u64 = 1_200 * (SAMPLE_RATE as u64);

/// Lightweight shared parallel-for worker pool preventing thread oversubscription
/// when multiple packs or `--para` file models are loaded simultaneously.
struct SharedPool {
    inner: Arc<PoolShared>,
    threads: usize,
    workers: Vec<thread::JoinHandle<()>>,
}

struct PoolJob {
    epoch: usize,
    count: usize,
    // Raw erased closure pointer valid strictly while `parallel_for` blocks on `workers_active`.
    task_fn: *const (dyn Fn(usize) + Sync),
    shutdown: bool,
}

// SAFETY: `task_fn` points to a `Sync` closure alive for the entire duration of the
// synchronous `parallel_for` call; worker threads only dereference it while
// `workers_active > 0` before notifying `done_cv`.
unsafe impl Send for PoolJob {}
unsafe impl Sync for PoolJob {}

struct PoolShared {
    call_lock: Mutex<()>,
    state: Mutex<PoolJob>,
    next: AtomicUsize,
    workers_active: AtomicUsize,
    panicked: AtomicBool,
    cv: Condvar,
    done_cv: Condvar,
}

/// Unwind-safe barrier guard ensuring `parallel_for` never returns or unwinds
/// (dropping the borrowed closure) while any worker can still dereference `task_fn`.
struct CallerBarrierGuard<'a> {
    shared: &'a PoolShared,
    count: usize,
}

impl Drop for CallerBarrierGuard<'_> {
    fn drop(&mut self) {
        self.shared.next.store(self.count, Ordering::Release);
        let mut st = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        while self.shared.workers_active.load(Ordering::Acquire) > 0 {
            st = self
                .shared
                .done_cv
                .wait(st)
                .unwrap_or_else(|err| err.into_inner());
        }
    }
}

/// Unwind-safe guard guaranteeing a worker always decrements `workers_active`
/// and wakes the caller barrier even on panic.
struct WorkerEpochGuard<'a> {
    shared: &'a PoolShared,
}

impl Drop for WorkerEpochGuard<'_> {
    fn drop(&mut self) {
        if self.shared.workers_active.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _st = self
                .shared
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            self.shared.done_cv.notify_one();
        }
    }
}

impl SharedPool {
    fn new(threads: usize) -> Arc<Self> {
        let threads = threads.max(1);
        let dummy: &'static (dyn Fn(usize) + Sync) = &|_| {};
        let inner = Arc::new(PoolShared {
            call_lock: Mutex::new(()),
            state: Mutex::new(PoolJob {
                epoch: 0,
                count: 0,
                task_fn: dummy as *const (dyn Fn(usize) + Sync),
                shutdown: false,
            }),
            next: AtomicUsize::new(0),
            workers_active: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(threads.saturating_sub(1));
        for idx in 1..threads {
            let shared = Arc::clone(&inner);
            if let Ok(h) = thread::Builder::new()
                .name(format!("tinyasr-pool-{idx}"))
                .spawn(move || pool_worker_loop(&shared))
            {
                workers.push(h);
            }
        }
        Arc::new(Self {
            inner,
            threads: workers.len() + 1,
            workers,
        })
    }

    fn parallel_for(&self, count: usize, task: &(dyn Fn(usize) + Sync)) {
        if count <= 1 || self.threads <= 1 {
            for i in 0..count {
                task(i);
            }
            return;
        }
        // If another session is already inside the shared pool, run on the caller
        // thread without blocking (matches TinyASR's own single-parallel-step semantics).
        // Recover cleanly from poisoning so a caught panic never degrades the pool to serial.
        let _guard = match self.inner.call_lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                for i in 0..count {
                    task(i);
                }
                return;
            }
        };

        let task_ptr: *const (dyn Fn(usize) + Sync) =
            // SAFETY: lifetime erasure is strictly bounded by `CallerBarrierGuard`,
            // which blocks until `workers_active == 0` on both normal return and unwind.
            unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(task) };
        let worker_count = self.workers.len();

        {
            let mut st = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            self.inner.next.store(0, Ordering::Relaxed);
            self.inner.panicked.store(false, Ordering::Relaxed);
            self.inner
                .workers_active
                .store(worker_count, Ordering::Release);
            st.count = count;
            st.task_fn = task_ptr;
            st.epoch = st.epoch.wrapping_add(1);
        }
        let barrier = CallerBarrierGuard {
            shared: &self.inner,
            count,
        };
        self.inner.cv.notify_all();

        // Calling thread participates in lock-free work stealing.
        loop {
            let idx = self.inner.next.fetch_add(1, Ordering::AcqRel);
            if idx >= count {
                break;
            }
            task(idx);
        }

        // Wait until every worker exits this epoch before `task` leaves scope.
        drop(barrier);
        if self.inner.panicked.load(Ordering::Acquire) {
            panic!("SharedPool worker panicked during parallel_for");
        }
    }
}

impl Drop for SharedPool {
    fn drop(&mut self) {
        {
            let mut st = self
                .inner
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            st.shutdown = true;
            st.epoch = st.epoch.wrapping_add(1);
        }
        self.inner.cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn pool_worker_loop(shared: &PoolShared) {
    let mut last_epoch = 0usize;
    loop {
        let (count, task_ptr) = {
            let mut st = shared.state.lock().unwrap_or_else(|err| err.into_inner());
            while !st.shutdown && st.epoch == last_epoch {
                st = shared.cv.wait(st).unwrap_or_else(|err| err.into_inner());
            }
            if st.shutdown {
                return;
            }
            last_epoch = st.epoch;
            (st.count, st.task_fn)
        };

        let _epoch_guard = WorkerEpochGuard { shared };
        let res = catch_unwind(AssertUnwindSafe(|| {
            loop {
                let idx = shared.next.fetch_add(1, Ordering::AcqRel);
                if idx >= count {
                    break;
                }
                // SAFETY: `CallerBarrierGuard` keeps `task_ptr` alive until
                // `_epoch_guard` decrements `workers_active` to 0.
                let task = unsafe { &*task_ptr };
                task(idx);
            }
        }));
        if res.is_err() {
            shared.panicked.store(true, Ordering::Release);
            shared.next.store(count, Ordering::Release);
        }
    }
}

/// Strictly bounded circular pre-roll buffer keeping at most `PRE_ROLL_SAMPLES`
/// (1.0 s = 64 KiB) of recent audio during silence.
struct PreRollRing {
    buf: Vec<f32>,
    cap: usize,
    head: usize,
    len: usize,
    dropped: u64,
}

impl PreRollRing {
    fn new(cap: usize) -> Self {
        Self {
            buf: vec![0.0; cap.max(1)],
            cap: cap.max(1),
            head: 0,
            len: 0,
            dropped: 0,
        }
    }

    fn push_slice(&mut self, samples: &[f32]) {
        for &s in samples {
            if self.len < self.cap {
                let idx = (self.head + self.len) % self.cap;
                self.buf[idx] = s;
                self.len += 1;
            } else {
                self.buf[self.head] = s;
                self.head = (self.head + 1) % self.cap;
                self.dropped = self.dropped.saturating_add(1);
            }
        }
    }

    fn drain_ordered(&mut self, out: &mut Vec<f32>) -> u64 {
        let offset_samples = self.dropped;
        out.clear();
        out.reserve(self.len);
        let first = (self.cap - self.head).min(self.len);
        out.extend_from_slice(&self.buf[self.head..self.head + first]);
        if self.len > first {
            out.extend_from_slice(&self.buf[..self.len - first]);
        }
        self.dropped = self.dropped.saturating_add(self.len as u64);
        self.head = 0;
        self.len = 0;
        offset_samples
    }

    fn reset_at(&mut self, total_samples_so_far: u64) {
        self.head = 0;
        self.len = 0;
        self.dropped = total_samples_so_far;
    }
}

#[derive(Clone, Debug)]
pub struct RegistryConfig {
    pub model_dir: PathBuf,
    pub packs: Option<Vec<String>>,
    pub vad_path: Option<PathBuf>,
    pub lid_path: Option<PathBuf>,
    pub para_path: Option<PathBuf>,
    pub default_lang: Option<String>,
    pub threads: usize,
    pub default_beam: usize,
}

struct LoadedPack {
    name: String,
    live_models: Models,
    file_models: Option<Models>,
    langs: Vec<String>,
    chunk_ms: u32,
    vad_on: f32,
    vad_off: f32,
}

pub struct Registry {
    packs: Vec<LoadedPack>,
    exact_lang: HashMap<String, (usize, String)>,
    base_lang: HashMap<String, (usize, String)>,
    all_langs: Vec<String>,
    lid: Option<tinyasr::lid::Model>,
    vad: Vad,
    min_vad_on: f32,
    min_vad_off: f32,
    default_lang: Option<String>,
    default_beam: usize,
    threads: usize,
    has_para: bool,
    _shared_pool: Option<Arc<SharedPool>>,
}

/// Parse optional per-pack Silero VAD hysteresis thresholds (`vad_on` / `vad_off`)
/// from a `.tzf` model header, matching upstream TinyASR `TZF7` rules verbatim.
fn read_tzf_vad_thresholds_from_reader<R: Read>(r: &mut R) -> Result<(f32, f32), String> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|e| format!("failed to read TZF magic: {e}"))?;
    let has_text = match &magic {
        b"TZF1" | b"TZF2" => false,
        b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7" => true,
        _ => return Err("unrecognized TinyASR TZF header".to_owned()),
    };
    if !has_text {
        return Ok((DEFAULT_VAD_ON, DEFAULT_VAD_OFF));
    }
    let read_u16 = |r: &mut R| -> Result<usize, String> {
        let mut b = [0u8; 2];
        r.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(u16::from_le_bytes(b) as usize)
    };
    let read_u32 = |r: &mut R| -> Result<usize, String> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(u32::from_le_bytes(b) as usize)
    };
    let read_str = |r: &mut R| -> Result<String, String> {
        let len = read_u16(r)?;
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf).map_err(|e| e.to_string())?;
        String::from_utf8(buf).map_err(|_| "non-UTF-8 string in TZF header".to_owned())
    };
    let cfg_count = read_u32(r)?;
    if cfg_count > 4096 {
        return Err("TZF cfg header exceeds limit".to_owned());
    }
    let mut skip4 = [0u8; 4];
    for _ in 0..cfg_count {
        let _k = read_str(r)?;
        r.read_exact(&mut skip4).map_err(|e| e.to_string())?;
    }
    let text_count = read_u32(r)?;
    if text_count > 4096 {
        return Err("TZF text header exceeds limit".to_owned());
    }
    let mut vad_on_opt: Option<f32> = None;
    let mut vad_off_opt: Option<f32> = None;
    for _ in 0..text_count {
        let k = read_str(r)?;
        let v = read_str(r)?;
        if k == "vad_on" || k == "vad_off" {
            let parsed: f32 = v
                .parse()
                .map_err(|_| format!("invalid TZF {k} threshold '{v}'"))?;
            if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
                return Err(format!("out-of-range TZF {k} threshold {parsed}"));
            }
            if k == "vad_on" {
                vad_on_opt = Some(parsed);
            } else {
                vad_off_opt = Some(parsed);
            }
        }
    }
    let vad_on = vad_on_opt.unwrap_or(DEFAULT_VAD_ON);
    let vad_off = vad_off_opt.unwrap_or_else(|| {
        if vad_on_opt.is_some() {
            vad_on * 0.7
        } else {
            DEFAULT_VAD_OFF
        }
    });
    if vad_off > vad_on {
        return Err(format!(
            "invalid TZF VAD thresholds: vad_off ({vad_off}) > vad_on ({vad_on})"
        ));
    }
    Ok((vad_on, vad_off))
}

fn read_tzf_vad_thresholds(path: &Path) -> Result<(f32, f32), String> {
    let file =
        fs::File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    read_tzf_vad_thresholds_from_reader(&mut reader)
        .map_err(|e| format!("invalid TZF header in {}: {e}", path.display()))
}

fn norm_code(code: &str) -> String {
    code.trim().to_ascii_lowercase().replace('_', "-")
}

impl Registry {
    pub fn load(cfg: &RegistryConfig) -> Result<Self, String> {
        let dir = &cfg.model_dir;
        if !dir.is_dir() {
            return Err(format!(
                "audio model directory does not exist: {}",
                dir.display()
            ));
        }

        let vad_path = cfg
            .vad_path
            .clone()
            .unwrap_or_else(|| dir.join("silero_vad.onnx"));
        if !vad_path.is_file() {
            return Err(format!(
                "missing Silero VAD model at {} (run ops/download-tinyasr.py)",
                vad_path.display()
            ));
        }
        let vad_bytes = fs::read(&vad_path)
            .map_err(|e| format!("failed to read {}: {e}", vad_path.display()))?;
        let vad = Vad::from_onnx(&vad_bytes)
            .map_err(|e| format!("invalid Silero VAD {}: {e}", vad_path.display()))?;

        let para_bytes = match &cfg.para_path {
            Some(path) => {
                let bytes = fs::read(path)
                    .map_err(|e| format!("failed to read tinypar {}: {e}", path.display()))?;
                Some(bytes)
            }
            None => None,
        };

        let pack_paths = discover_packs(dir, cfg.packs.as_deref())?;
        if pack_paths.is_empty() {
            return Err(format!(
                "no .tzf TinyASR packs found in {} (run ops/download-tinyasr.py)",
                dir.display()
            ));
        }

        let threads = cfg.threads.clamp(1, 64);
        let default_beam = cfg.default_beam.clamp(1, 8);

        // When >1 ASR model instance is loaded (multiple packs or `--para` file copy),
        // share one bounded worker pool so concurrent sessions cannot oversubscribe
        // the pinned physical cores. Single-pack deployments use TinyASR's native
        // adaptive-spin pool directly.
        let use_shared_pool = threads > 1 && (pack_paths.len() > 1 || para_bytes.is_some());
        let shared_pool = use_shared_pool.then(|| SharedPool::new(threads));

        let mut packs = Vec::with_capacity(pack_paths.len());
        let mut exact_lang = HashMap::new();
        let mut base_lang = HashMap::new();
        let mut all_langs: Vec<String> = Vec::new();

        for path in pack_paths {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pack")
                .to_owned();
            let mut live_models = Models::load_file(&path, &vad_path)
                .map_err(|e| format!("failed to load TinyASR pack {}: {e}", path.display()))?;
            if let Some(ref pool) = shared_pool {
                let p = Arc::clone(pool);
                live_models.set_parallel_for(threads, move |n, task| p.parallel_for(n, task));
            } else {
                live_models.set_threads(threads);
            }

            let file_models = if let Some(ref pbytes) = para_bytes {
                let mut fm = Models::load_file(&path, &vad_path).map_err(|e| {
                    format!("failed to load file-mode pack {}: {e}", path.display())
                })?;
                fm.set_para(Some(pbytes))
                    .map_err(|e| format!("failed to attach tinypar to {name}: {e}"))?;
                if let Some(ref pool) = shared_pool {
                    let p = Arc::clone(pool);
                    fm.set_parallel_for(threads, move |n, task| p.parallel_for(n, task));
                } else {
                    fm.set_threads(threads);
                }
                Some(fm)
            } else {
                None
            };

            let langs: Vec<String> = live_models.langs().into_iter().map(str::to_owned).collect();
            let chunk_ms = live_models.chunk_ms();
            let (vad_on, vad_off) = read_tzf_vad_thresholds(&path)?;
            let pack_idx = packs.len();

            for code in &langs {
                let norm = norm_code(code);
                exact_lang
                    .entry(norm.clone())
                    .or_insert_with(|| (pack_idx, code.clone()));
                if let Some(base) = norm.split('-').next() {
                    base_lang
                        .entry(base.to_owned())
                        .or_insert_with(|| (pack_idx, code.clone()));
                }
                if !all_langs.iter().any(|existing| norm_code(existing) == norm) {
                    all_langs.push(code.clone());
                }
            }

            packs.push(LoadedPack {
                name,
                live_models,
                file_models,
                langs,
                chunk_ms,
                vad_on,
                vad_off,
            });
        }

        let lid_candidate = cfg
            .lid_path
            .clone()
            .unwrap_or_else(|| dir.join("tinylid.bin"));
        let lid = if lid_candidate.is_file() {
            let mut model = tinyasr::lid::Model::from_file(&lid_candidate)
                .map_err(|e| format!("failed to load tinylid {}: {e}", lid_candidate.display()))?;
            model
                .set_vad(&vad_bytes)
                .map_err(|e| format!("failed to attach VAD to tinylid: {e}"))?;
            if let Some(ref pool) = shared_pool {
                let p = Arc::clone(pool);
                model.set_parallel_for(threads, move |n, task| p.parallel_for(n, task));
            } else {
                model.set_threads(threads);
            }
            Some(model)
        } else if cfg.lid_path.is_some() {
            return Err(format!(
                "configured tinylid model missing: {}",
                lid_candidate.display()
            ));
        } else {
            None
        };

        let default_lang = match &cfg.default_lang {
            Some(lang) if lang.eq_ignore_ascii_case("auto") => None,
            Some(lang) => {
                let norm = norm_code(lang);
                let resolved = exact_lang
                    .get(&norm)
                    .or_else(|| base_lang.get(&norm))
                    .map(|(_, code)| code.clone())
                    .ok_or_else(|| {
                        format!(
                            "default language '{lang}' is not supported by loaded packs ({})",
                            all_langs.join(", ")
                        )
                    })?;
                Some(resolved)
            }
            None => None,
        };

        let min_vad_on = packs
            .iter()
            .map(|p| p.vad_on)
            .fold(DEFAULT_VAD_ON, f32::min);
        let min_vad_off = packs
            .iter()
            .map(|p| p.vad_off)
            .fold(DEFAULT_VAD_OFF, f32::min)
            .min(min_vad_on);

        let reg = Self {
            packs,
            exact_lang,
            base_lang,
            all_langs,
            lid,
            vad,
            min_vad_on,
            min_vad_off,
            default_lang,
            default_beam,
            threads,
            has_para: para_bytes.is_some(),
            _shared_pool: shared_pool,
        };
        reg.prewarm();
        Ok(reg)
    }

    fn prewarm(&self) {
        let silence = [0.0f32; 640];
        for pack in &self.packs {
            if let Some(lang) = pack.langs.first()
                && let Ok(mut session) = Session::new(
                    &pack.live_models,
                    lang,
                    Options {
                        beam: 1,
                        low_cpu: false,
                        ..Default::default()
                    },
                )
            {
                let _ = session.push(&silence);
                let _ = session.finish();
            }
        }
    }

    pub fn languages(&self) -> &[String] {
        &self.all_langs
    }

    pub fn chunk_ms(&self) -> u32 {
        self.packs.first().map_or(320, |p| p.chunk_ms)
    }

    pub fn has_lid(&self) -> bool {
        self.lid.is_some()
    }

    pub fn has_para(&self) -> bool {
        self.has_para
    }

    pub fn default_lang(&self) -> Option<&str> {
        self.default_lang.as_deref()
    }

    pub fn default_beam(&self) -> usize {
        self.default_beam
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn pack_names(&self) -> Vec<&str> {
        self.packs.iter().map(|p| p.name.as_str()).collect()
    }

    pub fn resolve_language(&self, requested: &str) -> Result<(usize, String), String> {
        let trimmed = requested.trim();
        if trimmed.is_empty() || trimmed.contains([',', ';', ' ', '|', '+']) {
            return Err(format!(
                "language must be a single code or 'auto'; loaded languages: {}",
                self.all_langs.join(", ")
            ));
        }
        let norm = norm_code(trimmed);
        if let Some((idx, code)) = self.exact_lang.get(&norm) {
            return Ok((*idx, code.clone()));
        }
        if let Some(base) = norm.split('-').next()
            && let Some((idx, code)) = self.base_lang.get(base)
        {
            return Ok((*idx, code.clone()));
        }
        Err(format!(
            "unsupported language '{trimmed}'; loaded languages: {}",
            self.all_langs.join(", ")
        ))
    }

    /// Resolve an initial language choice before audio arrives:
    /// - `Ok((Some((pack, lang)), _))`: ready immediately with 0 ms LID wait
    /// - `Ok((None, explicit_auto))`: defer to `tinylid` auto-detection
    pub fn plan_language(
        &self,
        requested: Option<&str>,
    ) -> Result<(Option<(usize, String)>, bool), String> {
        match requested {
            Some(lang) if lang.eq_ignore_ascii_case("auto") => {
                if self.lid.is_some() {
                    Ok((None, true))
                } else {
                    Err("language='auto' requires tinylid.bin in model directory".to_owned())
                }
            }
            Some(lang) => self.resolve_language(lang).map(|r| (Some(r), false)),
            None => {
                if let Some(def) = &self.default_lang {
                    self.resolve_language(def).map(|r| (Some(r), false))
                } else if self.all_langs.len() == 1 {
                    self.resolve_language(&self.all_langs[0])
                        .map(|r| (Some(r), false))
                } else if self.lid.is_some() {
                    Ok((None, false))
                } else {
                    Err(format!(
                        "language is required when multiple languages are loaded without tinylid ({})",
                        self.all_langs.join(", ")
                    ))
                }
            }
        }
    }

    /// Run `tinylid` over `pcm_16k`. Returns `Ok(Some(...))` only when `tinylid`
    /// positively identifies one of the loaded languages; never guesses `packs[0]`.
    pub fn try_detect_language(&self, pcm_16k: &[f32]) -> Option<(usize, String)> {
        let lid = self.lid.as_ref()?;
        if pcm_16k.is_empty() {
            return None;
        }
        let candidates: Vec<&str> = self.all_langs.iter().map(String::as_str).collect();
        let (lang, _prob) = lid.detect(pcm_16k, &candidates)?;
        self.resolve_language(&lang).ok()
    }

    /// Final language resolution when LID reaches 30 s or end-of-audio.
    /// Fails closed unless `tinylid` succeeded or an explicit `default_lang` was
    /// configured and caller did not explicitly ask for `"auto"`.
    pub fn finalize_detected_language(
        &self,
        pcm_16k: &[f32],
        explicit_auto: bool,
    ) -> Result<(usize, String), String> {
        if let Some(resolved) = self.try_detect_language(pcm_16k) {
            return Ok(resolved);
        }
        if !explicit_auto
            && let Some(def) = &self.default_lang
            && let Ok(resolved) = self.resolve_language(def)
        {
            return Ok(resolved);
        }
        Err(format!(
            "could not identify spoken language among loaded packs ({}); pass an explicit language code",
            self.all_langs.join(", ")
        ))
    }

    pub fn open_live_session(
        &self,
        pack_idx: usize,
        lang: &str,
        beam: usize,
        low_cpu: bool,
        prompt: Option<&str>,
    ) -> Result<Session<'_>, String> {
        let pack = &self.packs[pack_idx];
        let mut session = Session::new(
            &pack.live_models,
            lang,
            Options {
                beam: beam.clamp(1, 8),
                low_cpu,
                ..Default::default()
            },
        )?;
        if let Some(text) = prompt
            && !text.trim().is_empty()
        {
            session.set_context(&[(text, 1.5)], DEFAULT_CONTEXT_SCORE);
        }
        Ok(session)
    }

    pub fn open_file_transcription(
        &self,
        pack_idx: usize,
        lang: &str,
        beam: usize,
        prompt: Option<&str>,
    ) -> Result<Transcription<'_>, String> {
        let pack = &self.packs[pack_idx];
        let models = pack.file_models.as_ref().unwrap_or(&pack.live_models);
        let mut tx = Transcription::new(models, lang, beam.clamp(1, 8))?;
        if let Some(text) = prompt
            && !text.trim().is_empty()
        {
            tx.set_context(&[(text, 1.5)], DEFAULT_CONTEXT_SCORE);
        }
        Ok(tx)
    }

    /// Run one streaming session (`live` or `file`) over a connected stream pair.
    pub fn handle_session<R: Read, W: Write>(
        &self,
        start: StartRequest,
        reader: &mut R,
        writer: &mut W,
        frame_buf: &mut Vec<u8>,
        shutdown: &AtomicBool,
    ) -> io::Result<()> {
        let (planned, explicit_auto) = match self.plan_language(start.language.as_deref()) {
            Ok(p) => p,
            Err(msg) => {
                let _ = write_error(writer, "bad_request", &msg);
                return Ok(());
            }
        };
        let beam = start.beam.unwrap_or(self.default_beam);
        match start.mode {
            StreamMode::Live => self.run_live_session(
                start,
                planned,
                explicit_auto,
                beam,
                reader,
                writer,
                frame_buf,
                shutdown,
            ),
            StreamMode::File => self.run_file_session(
                start,
                planned,
                explicit_auto,
                beam,
                reader,
                writer,
                frame_buf,
                shutdown,
            ),
        }
    }

    fn vad_thresholds_for(&self, known_lang: Option<&(usize, String)>) -> (f32, f32) {
        match known_lang {
            Some((pack_idx, _)) => (self.packs[*pack_idx].vad_on, self.packs[*pack_idx].vad_off),
            None => (self.min_vad_on, self.min_vad_off),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_live_session<R: Read, W: Write>(
        &self,
        start: StartRequest,
        planned: Option<(usize, String)>,
        explicit_auto: bool,
        beam: usize,
        reader: &mut R,
        writer: &mut W,
        frame_buf: &mut Vec<u8>,
        shutdown: &AtomicBool,
    ) -> io::Result<()> {
        let mut decoder = StreamingDecoder::new(start.format, start.sample_rate, start.channels);
        let mut pcm_buf: Vec<f32> = Vec::with_capacity(8192);
        let mut total_samples: u64 = 0;
        let mut committed_segments: u64 = 0;
        let mut known_lang: Option<(usize, String)> = planned;

        // Emit initial READY frame immediately (either concrete language or "auto").
        if let Some((pack_idx, ref lang)) = known_lang {
            let ready = format_ready(lang, self.packs[pack_idx].chunk_ms);
            write_frame(writer, TAG_READY, ready.as_bytes())?;
        } else {
            let ready = format_ready("auto", self.chunk_ms());
            write_frame(writer, TAG_READY, ready.as_bytes())?;
        }

        enum LiveState<'a> {
            /// Bounded 64 KiB pre-roll ring + Silero VAD hysteresis while no speech is active.
            /// Processes audio in 32 ms chunks so arbitrarily large incoming frames never drop speech.
            Idle {
                ring: PreRollRing,
                vad_state: VadState,
                vad_tail: Vec<f32>,
                v_on: bool,
            },
            /// Buffering voiced speech for `tinylid` when `language="auto"`.
            Detecting {
                buf: Vec<f32>,
                offset_samples: u64,
                vad_state: VadState,
                vad_offset: usize,
                v_on: bool,
                voiced_samples: usize,
                next_try_voiced: usize,
                initial_attempt_done: bool,
            },
            /// Active TinyASR streaming `Session` with exact `u64` sample offset and
            /// bounded lifetime recycling for both silence pauses and continuous speech.
            Active {
                session: Box<Session<'a>>,
                offset_samples: u64,
                session_samples: u64,
                vad_state: VadState,
                vad_tail: Vec<f32>,
                v_on: bool,
                quiet_samples: usize,
                open_empty: bool,
            },
        }

        let mut state = LiveState::Idle {
            ring: PreRollRing::new(PRE_ROLL_SAMPLES),
            vad_state: VadState::new(),
            vad_tail: Vec::with_capacity(VAD_CHUNK * 2),
            v_on: false,
        };

        loop {
            if shutdown.load(Ordering::Relaxed) {
                let _ = write_error(writer, "unavailable", "audio worker shutting down");
                return Ok(());
            }
            let tag = match read_frame(reader, frame_buf) {
                Ok(Some(tag)) => tag,
                Ok(None) => return Ok(()),
                Err(err) if err.kind() == io::ErrorKind::ConnectionAborted => {
                    let _ = write_error(writer, "unavailable", "audio worker shutting down");
                    return Ok(());
                }
                Err(err) if err.kind() == io::ErrorKind::TimedOut => {
                    let _ = write_error(writer, "timeout", "audio session idle timeout");
                    return Ok(());
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                    ) =>
                {
                    let _ = write_error(writer, "bad_request", &err.to_string());
                    return Ok(());
                }
                Err(err) => return Err(err),
            };
            match tag {
                TAG_AUDIO => {
                    pcm_buf.clear();
                    if let Err(msg) = decoder.push(frame_buf, &mut pcm_buf) {
                        let _ = write_error(writer, "bad_request", &msg);
                        return Ok(());
                    }
                    if pcm_buf.is_empty() {
                        continue;
                    }

                    // Process incoming PCM incrementally so multi-second frames never
                    // overwrite the 1.0 s pre-roll ring or skip mid-frame recycles.
                    let mut cursor = 0usize;
                    while cursor < pcm_buf.len() {
                        let (vad_on, vad_off) = self.vad_thresholds_for(known_lang.as_ref());
                        match &mut state {
                            LiveState::Idle {
                                ring,
                                vad_state,
                                vad_tail,
                                v_on,
                            } => {
                                let need = VAD_CHUNK.saturating_sub(vad_tail.len()).max(1);
                                let take = need.min(pcm_buf.len() - cursor);
                                let sub = &pcm_buf[cursor..cursor + take];
                                cursor += take;
                                total_samples = total_samples.saturating_add(take as u64);

                                ring.push_slice(sub);
                                vad_tail.extend_from_slice(sub);
                                let mut speech_detected = false;
                                while vad_tail.len() >= VAD_CHUNK {
                                    let p = self.vad.chunk(vad_state, &vad_tail[..VAD_CHUNK]);
                                    vad_tail.drain(..VAD_CHUNK);
                                    *v_on = p > vad_on || (*v_on && p > vad_off);
                                    if *v_on {
                                        speech_detected = true;
                                    }
                                }
                                if speech_detected {
                                    let mut pre = Vec::new();
                                    let offset_samples = ring.drain_ordered(&mut pre);
                                    if let Some((pack_idx, ref lang)) = known_lang {
                                        let mut session = match self.open_live_session(
                                            pack_idx,
                                            lang,
                                            beam,
                                            start.low_cpu,
                                            start.prompt.as_deref(),
                                        ) {
                                            Ok(s) => Box::new(s),
                                            Err(msg) => {
                                                let _ = write_error(writer, "bad_request", &msg);
                                                return Ok(());
                                            }
                                        };
                                        let offset_s =
                                            (offset_samples as f64) / (SAMPLE_RATE as f64);
                                        let events = session.push(&pre);
                                        let flags = emit_session_events(
                                            writer,
                                            events,
                                            offset_s,
                                            &mut committed_segments,
                                        )?;
                                        state = LiveState::Active {
                                            session,
                                            offset_samples,
                                            session_samples: pre.len() as u64,
                                            vad_state: VadState::new(),
                                            vad_tail: Vec::with_capacity(VAD_CHUNK * 2),
                                            v_on: true,
                                            quiet_samples: 0,
                                            open_empty: flags.open_empty.unwrap_or(false),
                                        };
                                    } else {
                                        let mut det_vad = VadState::new();
                                        let mut det_on = false;
                                        let mut voiced = 0usize;
                                        let mut voff = 0usize;
                                        while voff + VAD_CHUNK <= pre.len() {
                                            let p = self
                                                .vad
                                                .chunk(&mut det_vad, &pre[voff..voff + VAD_CHUNK]);
                                            det_on = p > vad_on || (det_on && p > vad_off);
                                            if det_on {
                                                voiced += VAD_CHUNK;
                                            }
                                            voff += VAD_CHUNK;
                                        }
                                        state = LiveState::Detecting {
                                            buf: pre,
                                            offset_samples,
                                            vad_state: det_vad,
                                            vad_offset: voff,
                                            v_on: det_on,
                                            voiced_samples: voiced,
                                            next_try_voiced: LID_LIVE_VOICED_STEP_SAMPLES,
                                            initial_attempt_done: false,
                                        };
                                    }
                                }
                            }
                            LiveState::Detecting {
                                buf,
                                offset_samples,
                                vad_state,
                                vad_offset,
                                v_on,
                                voiced_samples,
                                next_try_voiced,
                                initial_attempt_done,
                            } => {
                                let take = LIVE_STEP_SAMPLES.min(pcm_buf.len() - cursor);
                                let sub = &pcm_buf[cursor..cursor + take];
                                cursor += take;
                                total_samples = total_samples.saturating_add(take as u64);

                                buf.extend_from_slice(sub);
                                while *vad_offset + VAD_CHUNK <= buf.len() {
                                    let p = self.vad.chunk(
                                        vad_state,
                                        &buf[*vad_offset..*vad_offset + VAD_CHUNK],
                                    );
                                    *v_on = p > vad_on || (*v_on && p > vad_off);
                                    if *v_on {
                                        *voiced_samples += VAD_CHUNK;
                                    }
                                    *vad_offset += VAD_CHUNK;
                                }
                                let at_cap = buf.len() >= LID_MAX_BUFFER_SAMPLES;
                                let initial_trigger = !*initial_attempt_done
                                    && buf.len() >= LID_LIVE_INITIAL_MAX_SAMPLES;
                                let should_try = *voiced_samples >= *next_try_voiced
                                    || initial_trigger
                                    || at_cap;
                                if should_try {
                                    let detected = if at_cap {
                                        match self.finalize_detected_language(buf, explicit_auto) {
                                            Ok(pair) => Some(pair),
                                            Err(msg) => {
                                                let _ = write_error(writer, "bad_request", &msg);
                                                return Ok(());
                                            }
                                        }
                                    } else {
                                        *initial_attempt_done = true;
                                        *next_try_voiced = (*voiced_samples)
                                            .saturating_add(LID_LIVE_VOICED_STEP_SAMPLES);
                                        self.try_detect_language(buf)
                                    };
                                    if let Some((pack_idx, lang)) = detected {
                                        let buffered = std::mem::take(buf);
                                        let off_samples = *offset_samples;
                                        let off_s = (off_samples as f64) / (SAMPLE_RATE as f64);
                                        let mut session = match self.open_live_session(
                                            pack_idx,
                                            &lang,
                                            beam,
                                            start.low_cpu,
                                            start.prompt.as_deref(),
                                        ) {
                                            Ok(s) => Box::new(s),
                                            Err(msg) => {
                                                let _ = write_error(writer, "internal", &msg);
                                                return Ok(());
                                            }
                                        };
                                        known_lang = Some((pack_idx, lang.clone()));
                                        let ready =
                                            format_ready(&lang, self.packs[pack_idx].chunk_ms);
                                        write_frame(writer, TAG_READY, ready.as_bytes())?;
                                        let events = session.push(&buffered);
                                        let flags = emit_session_events(
                                            writer,
                                            events,
                                            off_s,
                                            &mut committed_segments,
                                        )?;
                                        state = LiveState::Active {
                                            session,
                                            offset_samples: off_samples,
                                            session_samples: buffered.len() as u64,
                                            vad_state: VadState::new(),
                                            vad_tail: Vec::with_capacity(VAD_CHUNK * 2),
                                            v_on: *v_on,
                                            quiet_samples: 0,
                                            open_empty: flags.open_empty.unwrap_or(false),
                                        };
                                    }
                                }
                            }
                            LiveState::Active {
                                session,
                                offset_samples,
                                session_samples,
                                vad_state,
                                vad_tail,
                                v_on,
                                quiet_samples,
                                open_empty,
                            } => {
                                let take = LIVE_STEP_SAMPLES.min(pcm_buf.len() - cursor);
                                let sub = &pcm_buf[cursor..cursor + take];
                                cursor += take;
                                total_samples = total_samples.saturating_add(take as u64);
                                *session_samples = session_samples.saturating_add(take as u64);

                                let offset_s = (*offset_samples as f64) / (SAMPLE_RATE as f64);
                                let events = session.push(sub);
                                let flags = emit_session_events(
                                    writer,
                                    events,
                                    offset_s,
                                    &mut committed_segments,
                                )?;
                                if let Some(empty) = flags.open_empty {
                                    *open_empty = empty;
                                }

                                vad_tail.extend_from_slice(sub);
                                while vad_tail.len() >= VAD_CHUNK {
                                    let p = self.vad.chunk(vad_state, &vad_tail[..VAD_CHUNK]);
                                    vad_tail.drain(..VAD_CHUNK);
                                    *v_on = p > vad_on || (*v_on && p > vad_off);
                                    if *v_on {
                                        *quiet_samples = 0;
                                    } else {
                                        *quiet_samples = quiet_samples.saturating_add(VAD_CHUNK);
                                    }
                                }

                                // Recycle the active `Session` to keep both `Session::aud` and
                                // upstream `Decoding::ctx` strictly O(1) across hours of silence
                                // OR hours of continuous speech:
                                // 1) 5 s of unbroken VAD silence,
                                // 2) clean sentence-end commit pause after 5 min of speech, or
                                // 3) 20 min nonstop hard ceiling with zero pauses.
                                let should_recycle = *quiet_samples >= IDLE_RECYCLE_SAMPLES
                                    || (*session_samples >= CONTINUOUS_RECYCLE_SAMPLES
                                        && flags.saw_commit
                                        && !*v_on
                                        && *open_empty)
                                    || *session_samples >= CONTINUOUS_HARD_RECYCLE_SAMPLES;
                                if should_recycle {
                                    let mut ring = PreRollRing::new(PRE_ROLL_SAMPLES);
                                    ring.reset_at(total_samples);
                                    let prev = std::mem::replace(
                                        &mut state,
                                        LiveState::Idle {
                                            ring,
                                            vad_state: VadState::new(),
                                            vad_tail: Vec::with_capacity(VAD_CHUNK * 2),
                                            v_on: false,
                                        },
                                    );
                                    if let LiveState::Active {
                                        mut session,
                                        offset_samples,
                                        ..
                                    } = prev
                                    {
                                        let off_s = (offset_samples as f64) / (SAMPLE_RATE as f64);
                                        let tail_events = session.finish();
                                        let _ = emit_session_events(
                                            writer,
                                            tail_events,
                                            off_s,
                                            &mut committed_segments,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                }
                TAG_FINISH => {
                    pcm_buf.clear();
                    if let Err(msg) = decoder.finish(&mut pcm_buf) {
                        let _ = write_error(writer, "bad_request", &msg);
                        return Ok(());
                    }
                    if !pcm_buf.is_empty() {
                        total_samples = total_samples.saturating_add(pcm_buf.len() as u64);
                    }
                    let mut final_lang = known_lang
                        .as_ref()
                        .map(|(_, l)| l.clone())
                        .unwrap_or_else(|| "auto".to_owned());
                    match state {
                        LiveState::Idle { .. } => {
                            if explicit_auto && known_lang.is_none() {
                                let _ = write_error(
                                    writer,
                                    "bad_request",
                                    "could not identify spoken language (no speech detected for language='auto'); pass an explicit language code",
                                );
                                return Ok(());
                            }
                        }
                        LiveState::Active {
                            mut session,
                            offset_samples,
                            ..
                        } => {
                            let offset_s = (offset_samples as f64) / (SAMPLE_RATE as f64);
                            if !pcm_buf.is_empty() {
                                let ev = session.push(&pcm_buf);
                                let _ = emit_session_events(
                                    writer,
                                    ev,
                                    offset_s,
                                    &mut committed_segments,
                                )?;
                            }
                            let ev = session.finish();
                            let _ =
                                emit_session_events(writer, ev, offset_s, &mut committed_segments)?;
                        }
                        LiveState::Detecting {
                            mut buf,
                            offset_samples,
                            ..
                        } => {
                            buf.extend_from_slice(&pcm_buf);
                            let (pack_idx, lang) =
                                match self.finalize_detected_language(&buf, explicit_auto) {
                                    Ok(pair) => pair,
                                    Err(msg) => {
                                        let _ = write_error(writer, "bad_request", &msg);
                                        return Ok(());
                                    }
                                };
                            let off_s = (offset_samples as f64) / (SAMPLE_RATE as f64);
                            let mut session = match self.open_live_session(
                                pack_idx,
                                &lang,
                                beam,
                                start.low_cpu,
                                start.prompt.as_deref(),
                            ) {
                                Ok(s) => s,
                                Err(msg) => {
                                    let _ = write_error(writer, "internal", &msg);
                                    return Ok(());
                                }
                            };
                            let ready = format_ready(&lang, self.packs[pack_idx].chunk_ms);
                            write_frame(writer, TAG_READY, ready.as_bytes())?;
                            if !buf.is_empty() {
                                let ev = session.push(&buf);
                                let _ = emit_session_events(
                                    writer,
                                    ev,
                                    off_s,
                                    &mut committed_segments,
                                )?;
                            }
                            let ev = session.finish();
                            let _ =
                                emit_session_events(writer, ev, off_s, &mut committed_segments)?;
                            final_lang = lang;
                        }
                    }
                    let audio_ms = total_samples.saturating_mul(1000) / (SAMPLE_RATE as u64);
                    let done = format_done(&final_lang, audio_ms, committed_segments);
                    write_frame(writer, TAG_DONE, done.as_bytes())?;
                    return Ok(());
                }
                _ => {
                    let _ = write_error(
                        writer,
                        "bad_request",
                        "unexpected frame tag in live session",
                    );
                    return Ok(());
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_file_session<R: Read, W: Write>(
        &self,
        start: StartRequest,
        planned: Option<(usize, String)>,
        explicit_auto: bool,
        beam: usize,
        reader: &mut R,
        writer: &mut W,
        frame_buf: &mut Vec<u8>,
        shutdown: &AtomicBool,
    ) -> io::Result<()> {
        let mut decoder = StreamingDecoder::new(start.format, start.sample_rate, start.channels);
        let mut pcm_buf: Vec<f32> = Vec::with_capacity(16_384);
        let mut total_samples: u64 = 0;
        let mut committed_segments: u64 = 0;

        enum FileState<'a> {
            Active {
                lang: String,
                tx: Box<Transcription<'a>>,
            },
            Detecting {
                buf: Vec<f32>,
            },
        }

        let mut state = match planned {
            Some((pack_idx, lang)) => {
                let tx = match self.open_file_transcription(
                    pack_idx,
                    &lang,
                    beam,
                    start.prompt.as_deref(),
                ) {
                    Ok(tx) => Box::new(tx),
                    Err(msg) => {
                        let _ = write_error(writer, "bad_request", &msg);
                        return Ok(());
                    }
                };
                let ready = format_ready(&lang, self.packs[pack_idx].chunk_ms);
                write_frame(writer, TAG_READY, ready.as_bytes())?;
                FileState::Active { lang, tx }
            }
            None => {
                let ready = format_ready("auto", self.chunk_ms());
                write_frame(writer, TAG_READY, ready.as_bytes())?;
                FileState::Detecting {
                    buf: Vec::with_capacity(65_536),
                }
            }
        };

        loop {
            if shutdown.load(Ordering::Relaxed) {
                let _ = write_error(writer, "unavailable", "audio worker shutting down");
                return Ok(());
            }
            let tag = match read_frame(reader, frame_buf) {
                Ok(Some(tag)) => tag,
                Ok(None) => return Ok(()),
                Err(err) if err.kind() == io::ErrorKind::ConnectionAborted => {
                    let _ = write_error(writer, "unavailable", "audio worker shutting down");
                    return Ok(());
                }
                Err(err) if err.kind() == io::ErrorKind::TimedOut => {
                    let _ = write_error(writer, "timeout", "audio session idle timeout");
                    return Ok(());
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                    ) =>
                {
                    let _ = write_error(writer, "bad_request", &err.to_string());
                    return Ok(());
                }
                Err(err) => return Err(err),
            };
            match tag {
                TAG_AUDIO => {
                    pcm_buf.clear();
                    if let Err(msg) = decoder.push(frame_buf, &mut pcm_buf) {
                        let _ = write_error(writer, "bad_request", &msg);
                        return Ok(());
                    }
                    if pcm_buf.is_empty() {
                        continue;
                    }
                    total_samples = total_samples.saturating_add(pcm_buf.len() as u64);
                    match &mut state {
                        FileState::Active { tx, .. } => {
                            tx.push(&pcm_buf);
                            drain_transcription(writer, tx, &mut committed_segments)?;
                        }
                        FileState::Detecting { buf } => {
                            buf.extend_from_slice(&pcm_buf);
                            if buf.len() >= LID_MAX_BUFFER_SAMPLES {
                                let buffered = std::mem::take(buf);
                                let (pack_idx, lang) = match self
                                    .finalize_detected_language(&buffered, explicit_auto)
                                {
                                    Ok(pair) => pair,
                                    Err(msg) => {
                                        let _ = write_error(writer, "bad_request", &msg);
                                        return Ok(());
                                    }
                                };
                                let mut tx = match self.open_file_transcription(
                                    pack_idx,
                                    &lang,
                                    beam,
                                    start.prompt.as_deref(),
                                ) {
                                    Ok(tx) => Box::new(tx),
                                    Err(msg) => {
                                        let _ = write_error(writer, "internal", &msg);
                                        return Ok(());
                                    }
                                };
                                let ready = format_ready(&lang, self.packs[pack_idx].chunk_ms);
                                write_frame(writer, TAG_READY, ready.as_bytes())?;
                                tx.push(&buffered);
                                drain_transcription(writer, &mut tx, &mut committed_segments)?;
                                state = FileState::Active { lang, tx };
                            }
                        }
                    }
                }
                TAG_FINISH => {
                    pcm_buf.clear();
                    if let Err(msg) = decoder.finish(&mut pcm_buf) {
                        let _ = write_error(writer, "bad_request", &msg);
                        return Ok(());
                    }
                    if !pcm_buf.is_empty() {
                        total_samples = total_samples.saturating_add(pcm_buf.len() as u64);
                    }
                    let final_lang = match state {
                        FileState::Active { lang, mut tx } => {
                            if !pcm_buf.is_empty() {
                                tx.push(&pcm_buf);
                            }
                            tx.finish();
                            drain_transcription(writer, &mut tx, &mut committed_segments)?;
                            lang
                        }
                        FileState::Detecting { mut buf } => {
                            buf.extend_from_slice(&pcm_buf);
                            let (pack_idx, lang) =
                                match self.finalize_detected_language(&buf, explicit_auto) {
                                    Ok(pair) => pair,
                                    Err(msg) => {
                                        let _ = write_error(writer, "bad_request", &msg);
                                        return Ok(());
                                    }
                                };
                            let mut tx = match self.open_file_transcription(
                                pack_idx,
                                &lang,
                                beam,
                                start.prompt.as_deref(),
                            ) {
                                Ok(tx) => tx,
                                Err(msg) => {
                                    let _ = write_error(writer, "internal", &msg);
                                    return Ok(());
                                }
                            };
                            let ready = format_ready(&lang, self.packs[pack_idx].chunk_ms);
                            write_frame(writer, TAG_READY, ready.as_bytes())?;
                            if !buf.is_empty() {
                                tx.push(&buf);
                            }
                            tx.finish();
                            drain_transcription(writer, &mut tx, &mut committed_segments)?;
                            lang
                        }
                    };
                    let audio_ms = total_samples.saturating_mul(1000) / (SAMPLE_RATE as u64);
                    let done = format_done(&final_lang, audio_ms, committed_segments);
                    write_frame(writer, TAG_DONE, done.as_bytes())?;
                    return Ok(());
                }
                _ => {
                    let _ = write_error(
                        writer,
                        "bad_request",
                        "unexpected frame tag in file session",
                    );
                    return Ok(());
                }
            }
        }
    }

    /// Local helper for CLI `bench`: stream PCM in fixed frames and collect timings.
    pub fn bench_live(
        &self,
        lang: &str,
        pcm_16k: &[f32],
        frame_samples: usize,
        beam: usize,
        low_cpu: bool,
    ) -> Result<BenchLiveStats, String> {
        let (pack_idx, resolved_lang) = self.resolve_language(lang)?;
        let mut session = self.open_live_session(pack_idx, &resolved_lang, beam, low_cpu, None)?;
        let mut frame_us = Vec::with_capacity(pcm_16k.len() / frame_samples.max(1) + 1);
        let mut first_partial_audio_ms: Option<f64> = None;
        let mut first_partial_proc_ms: Option<f64> = None;
        let mut committed_text = String::new();
        let mut committed_segments = 0u64;
        let mut partial_events = 0u64;
        let mut eou_events = 0u64;

        let t_all = Instant::now();
        let mut fed = 0usize;
        for chunk in pcm_16k.chunks(frame_samples.max(1)) {
            let t0 = Instant::now();
            let events = session.push(chunk);
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            let cum_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            frame_us.push(elapsed_us);
            fed += chunk.len();
            for ev in events {
                match ev {
                    Event::Partial { open, tail } => {
                        partial_events += 1;
                        if first_partial_audio_ms.is_none()
                            && (!open.is_empty() || !tail.is_empty())
                        {
                            first_partial_audio_ms =
                                Some((fed as f64) * 1000.0 / (SAMPLE_RATE as f64));
                            first_partial_proc_ms = Some(cum_ms);
                        }
                    }
                    Event::Commit(words) => {
                        let text = join_words(&words);
                        if !text.is_empty() {
                            if !committed_text.is_empty()
                                && !committed_text.ends_with(|c: char| c.is_whitespace())
                                && !words.first().is_some_and(|w| w.join)
                            {
                                committed_text.push(' ');
                            }
                            committed_text.push_str(&text);
                            committed_segments += 1;
                        }
                    }
                    Event::Eou { .. } => eou_events += 1,
                    Event::Replace(words) => {
                        committed_text = join_words(&words);
                    }
                }
            }
        }
        let t_fin = Instant::now();
        let fin_events = session.finish();
        let finish_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
        for ev in fin_events {
            if let Event::Commit(words) = ev {
                let text = join_words(&words);
                if !text.is_empty() {
                    if !committed_text.is_empty()
                        && !committed_text.ends_with(|c: char| c.is_whitespace())
                        && !words.first().is_some_and(|w| w.join)
                    {
                        committed_text.push(' ');
                    }
                    committed_text.push_str(&text);
                    committed_segments += 1;
                }
            }
        }
        let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
        let audio_secs = (pcm_16k.len() as f64) / (SAMPLE_RATE as f64);

        frame_us.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            if frame_us.is_empty() {
                return 0.0;
            }
            let idx = ((frame_us.len() - 1) as f64 * p).round() as usize;
            frame_us[idx] / 1000.0
        };
        Ok(BenchLiveStats {
            audio_secs,
            total_ms,
            x_realtime: if total_ms > 0.0 {
                audio_secs / (total_ms / 1000.0)
            } else {
                0.0
            },
            frame_p50_ms: pct(0.50),
            frame_p95_ms: pct(0.95),
            frame_p99_ms: pct(0.99),
            frame_max_ms: pct(1.0),
            finish_ms,
            first_partial_audio_ms,
            first_partial_proc_ms,
            partial_events,
            committed_segments,
            eou_events,
            text: committed_text,
        })
    }

    pub fn bench_file(
        &self,
        lang: &str,
        pcm_16k: &[f32],
        beam: usize,
    ) -> Result<(f64, f64, String), String> {
        let (pack_idx, resolved_lang) = self.resolve_language(lang)?;
        let mut tx = self.open_file_transcription(pack_idx, &resolved_lang, beam, None)?;
        let t0 = Instant::now();
        let mut out = String::new();
        for chunk in pcm_16k.chunks(16_000) {
            tx.push(chunk);
            for words in tx.by_ref() {
                let text = join_words(&words);
                if !text.is_empty() {
                    if !out.is_empty()
                        && !out.ends_with(|c: char| c.is_whitespace())
                        && !words.first().is_some_and(|w| w.join)
                    {
                        out.push(' ');
                    }
                    out.push_str(&text);
                }
            }
        }
        tx.finish();
        for words in tx {
            let text = join_words(&words);
            if !text.is_empty() {
                if !out.is_empty()
                    && !out.ends_with(|c: char| c.is_whitespace())
                    && !words.first().is_some_and(|w| w.join)
                {
                    out.push(' ');
                }
                out.push_str(&text);
            }
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let audio_secs = (pcm_16k.len() as f64) / (SAMPLE_RATE as f64);
        let xrt = if total_ms > 0.0 {
            audio_secs / (total_ms / 1000.0)
        } else {
            0.0
        };
        Ok((total_ms, xrt, out))
    }
}

pub struct BenchLiveStats {
    pub audio_secs: f64,
    pub total_ms: f64,
    pub x_realtime: f64,
    pub frame_p50_ms: f64,
    pub frame_p95_ms: f64,
    pub frame_p99_ms: f64,
    pub frame_max_ms: f64,
    pub finish_ms: f64,
    pub first_partial_audio_ms: Option<f64>,
    pub first_partial_proc_ms: Option<f64>,
    pub partial_events: u64,
    pub committed_segments: u64,
    pub eou_events: u64,
    pub text: String,
}

struct EmitFlags {
    saw_commit: bool,
    open_empty: Option<bool>,
}

fn emit_session_events<W: Write>(
    writer: &mut W,
    events: Vec<Event>,
    offset_s: f64,
    committed_segments: &mut u64,
) -> io::Result<EmitFlags> {
    let mut flags = EmitFlags {
        saw_commit: false,
        open_empty: None,
    };
    for ev in events {
        match ev {
            Event::Commit(words) => {
                let text = join_words(&words);
                if !text.is_empty() {
                    *committed_segments = committed_segments.saturating_add(1);
                    flags.saw_commit = true;
                    let json = format_commit_event("commit", &words, &text, offset_s);
                    write_frame(writer, TAG_EVENT, json.as_bytes())?;
                }
            }
            Event::Replace(words) => {
                let text = join_words(&words);
                let json = format_commit_event("replace", &words, &text, offset_s);
                write_frame(writer, TAG_EVENT, json.as_bytes())?;
            }
            Event::Partial { open, tail } => {
                flags.open_empty = Some(open.is_empty() && tail.is_empty());
                let json = format_partial_event(&open, &tail, offset_s);
                write_frame(writer, TAG_EVENT, json.as_bytes())?;
            }
            Event::Eou { at, p } => {
                let json = format_eou_event((at as f64) + offset_s, p);
                write_frame(writer, TAG_EVENT, json.as_bytes())?;
            }
        }
    }
    Ok(flags)
}

fn drain_transcription<W: Write>(
    writer: &mut W,
    tx: &mut Transcription<'_>,
    committed_segments: &mut u64,
) -> io::Result<()> {
    for words in tx.by_ref() {
        let text = join_words(&words);
        if !text.is_empty() {
            *committed_segments = committed_segments.saturating_add(1);
            let json = format_commit_event("commit", &words, &text, 0.0);
            write_frame(writer, TAG_EVENT, json.as_bytes())?;
        }
    }
    Ok(())
}

fn discover_packs(dir: &Path, explicit: Option<&[String]>) -> Result<Vec<PathBuf>, String> {
    if let Some(names) = explicit {
        let mut out = Vec::with_capacity(names.len());
        for raw in names {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
                return Err(format!("invalid pack name '{trimmed}'"));
            }
            let file_name = if trimmed.ends_with(".tzf") {
                trimmed.to_owned()
            } else {
                format!("{trimmed}.tzf")
            };
            let path = dir.join(&file_name);
            if !path.is_file() {
                return Err(format!(
                    "configured TinyASR pack not found: {}",
                    path.display()
                ));
            }
            out.push(path);
        }
        return Ok(out);
    }

    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read model dir {}: {e}", dir.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to inspect model dir entry: {e}"))?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("tzf"))
        {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preroll_ring_stays_bounded_and_tracks_dropped_offset() {
        let mut ring = PreRollRing::new(4);
        ring.push_slice(&[1.0, 2.0]);
        ring.push_slice(&[3.0, 4.0, 5.0, 6.0]);
        let mut out = Vec::new();
        let offset = ring.drain_ordered(&mut out);
        assert_eq!(offset, 2);
        assert_eq!(out, vec![3.0, 4.0, 5.0, 6.0]);
        assert_eq!(ring.dropped, 6);
    }

    #[test]
    fn shared_pool_runs_every_task_exactly_once() {
        let pool = SharedPool::new(4);
        let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
        pool.parallel_for(64, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        for (i, h) in hits.iter().enumerate() {
            assert_eq!(h.load(Ordering::Relaxed), 1, "task {i} count");
        }
    }

    #[test]
    fn shared_pool_concurrent_callers_and_panic_unwind_safety() {
        let pool = SharedPool::new(4);

        // Concurrent callers fall back cleanly to inline execution without blocking.
        thread::scope(|scope| {
            for _ in 0..4 {
                let p = Arc::clone(&pool);
                scope.spawn(move || {
                    for _ in 0..20 {
                        let sum = AtomicUsize::new(0);
                        p.parallel_for(32, &|i| {
                            sum.fetch_add(i, Ordering::Relaxed);
                        });
                        assert_eq!(sum.load(Ordering::Relaxed), 31 * 32 / 2);
                    }
                });
            }
        });

        // Panic inside task must unwind safely without UAF or deadlock, leaving pool reusable.
        let panic_res = catch_unwind(AssertUnwindSafe(|| {
            let local_data = Box::new([42usize; 16]);
            pool.parallel_for(16, &|i| {
                let _ = local_data[i];
                if i == 3 {
                    panic!("injected task panic");
                }
            });
        }));
        assert!(panic_res.is_err());

        // Subsequent normal call must still execute in parallel across pool workers (not degraded to serial).
        // Use bounded synchronization so the first thread waits for a second distinct thread
        // before finishing, making worker participation 100% deterministic under load.
        let ok_count = AtomicUsize::new(0);
        let seen_threads = Mutex::new(std::collections::HashSet::new());
        let seen_cv = Condvar::new();
        pool.parallel_for(64, &|_| {
            ok_count.fetch_add(1, Ordering::Relaxed);
            let mut guard = seen_threads.lock().unwrap();
            guard.insert(thread::current().id());
            if guard.len() >= 2 {
                seen_cv.notify_all();
            } else {
                let deadline = Instant::now() + std::time::Duration::from_secs(2);
                while guard.len() < 2 {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    let (g, _) = seen_cv.wait_timeout(guard, rem).unwrap();
                    guard = g;
                }
            }
        });
        assert_eq!(ok_count.load(Ordering::Relaxed), 64);
        assert!(
            seen_threads.lock().unwrap().len() >= 2,
            "SharedPool must keep parallel worker participation after panic recovery"
        );
    }

    #[test]
    fn read_tzf_vad_thresholds_parses_default_and_tzf7_overrides() {
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let tzf2 = b"TZF2";
        assert_eq!(
            read_tzf_vad_thresholds_from_reader(&mut &tzf2[..]).unwrap(),
            (0.5, 0.35)
        );

        let mut tzf7 = Vec::new();
        tzf7.extend_from_slice(b"TZF7");
        tzf7.extend_from_slice(&1u32.to_le_bytes());
        push_str(&mut tzf7, "chunk");
        tzf7.extend_from_slice(&16i32.to_le_bytes());
        tzf7.extend_from_slice(&2u32.to_le_bytes());
        push_str(&mut tzf7, "vad_on");
        push_str(&mut tzf7, "0.10");
        push_str(&mut tzf7, "vad_off");
        push_str(&mut tzf7, "0.06");
        let (on, off) = read_tzf_vad_thresholds_from_reader(&mut &tzf7[..]).unwrap();
        assert!((on - 0.10).abs() < 1e-6);
        assert!((off - 0.06).abs() < 1e-6);

        let mut tzf7_on = Vec::new();
        tzf7_on.extend_from_slice(b"TZF7");
        tzf7_on.extend_from_slice(&0u32.to_le_bytes());
        tzf7_on.extend_from_slice(&1u32.to_le_bytes());
        push_str(&mut tzf7_on, "vad_on");
        push_str(&mut tzf7_on, "0.20");
        let (on2, off2) = read_tzf_vad_thresholds_from_reader(&mut &tzf7_on[..]).unwrap();
        assert!((on2 - 0.20).abs() < 1e-6);
        assert!((off2 - 0.14).abs() < 1e-6);
    }
}
