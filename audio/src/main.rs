//! Isolated TinyASR native-streaming audio worker (`halomesh-audio-tinyasr`).
//!
//! Runs `TelegramMessenger/TinyASR` (native published INT4 `.tzf` weights with
//! AVX-512 VNNI / AVX2 SIMD kernels on CPU, zero GPU contention) behind a private
//! (`0600`) Unix domain socket so the MIT-licensed `control-plane` stays cleanly
//! decoupled from GPL-3.0-or-later code and isolated from audio worker faults.

mod pcm;
mod protocol;
mod registry;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use pcm::StreamingDecoder;
use protocol::{
    AudioFormat, TAG_PING, TAG_PONG, TAG_START, format_pong, parse_start_request, read_frame,
    write_error, write_frame,
};
use registry::{Registry, RegistryConfig};

const DEFAULT_THREADS: usize = 4;
const DEFAULT_BEAM: usize = 4;
const DEFAULT_MAX_SESSIONS: usize = 16;
const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 180;
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const READ_POLL_SLICE: Duration = Duration::from_millis(500);

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: i32) {
    SHUTDOWN.store(true, Ordering::SeqCst);
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn umask(mask: u32) -> u32;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
    fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u8) -> i32;
}

#[cfg(target_os = "linux")]
fn wait_listener_readable(listener: &UnixListener, timeout_ms: i32) {
    const POLLIN: i16 = 0x0001;
    let mut pfd = PollFd {
        fd: listener.as_raw_fd(),
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: `pfd` points to one valid PollFd entry for `listener`'s open fd.
    unsafe {
        let _ = poll(&mut pfd, 1, timeout_ms);
    }
}

#[cfg(not(target_os = "linux"))]
fn wait_listener_readable(_listener: &UnixListener, _timeout_ms: i32) {
    thread::yield_now();
}

#[cfg(target_os = "linux")]
fn install_signal_handlers() {
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    // SAFETY: `handle_signal` only stores an `AtomicBool`, which is async-signal-safe.
    unsafe {
        signal(SIGINT, handle_signal);
        signal(SIGTERM, handle_signal);
    }
}

#[cfg(not(target_os = "linux"))]
fn install_signal_handlers() {}

#[cfg(target_os = "linux")]
fn apply_cpu_affinity(spec: &str) -> Result<Vec<usize>, String> {
    let cpus = parse_cpu_list(spec)?;
    let mut mask = [0u8; 128];
    for &cpu in &cpus {
        if cpu >= mask.len() * 8 {
            return Err(format!("CPU index {cpu} exceeds 1024-CPU mask"));
        }
        mask[cpu / 8] |= 1u8 << (cpu % 8);
    }
    // SAFETY: `mask` is a valid 128-byte Linux cpu_set_t buffer; pid 0 means calling thread.
    let rc = unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) };
    if rc != 0 {
        return Err(format!(
            "sched_setaffinity({spec}) failed: {}",
            io::Error::last_os_error()
        ));
    }
    Ok(cpus)
}

#[cfg(not(target_os = "linux"))]
fn apply_cpu_affinity(_spec: &str) -> Result<Vec<usize>, String> {
    Err("CPU affinity pinning is only supported on Linux".to_owned())
}

/// Restrict the calling thread (and TinyASR's inherited compute pool) to at
/// most one logical CPU per physical core within the process's existing allowed
/// cpuset. Prevents SMT siblings from contending on shared AVX-512 VNNI pipes.
#[cfg(target_os = "linux")]
fn pin_distinct_physical_cores(min_cores: usize) -> Option<Vec<usize>> {
    let mut current = [0u8; 128];
    // SAFETY: `current` is a valid 128-byte Linux cpu_set_t buffer; pid 0 is current thread.
    if unsafe { sched_getaffinity(0, current.len(), current.as_mut_ptr()) } != 0 {
        return None;
    }
    let mut allowed = Vec::new();
    for cpu in 0..(current.len() * 8) {
        if (current[cpu / 8] & (1u8 << (cpu % 8))) != 0 {
            allowed.push(cpu);
        }
    }
    if allowed.len() <= min_cores {
        return None;
    }
    let mut distinct = Vec::new();
    let mut seen_primary = Vec::new();
    for &cpu in &allowed {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let primary = fs::read_to_string(&path)
            .ok()
            .and_then(|s| parse_cpu_list(s.trim()).ok())
            .and_then(|list| list.into_iter().next())
            .unwrap_or(cpu);
        if !seen_primary.contains(&primary) {
            seen_primary.push(primary);
            distinct.push(cpu);
        }
    }
    if distinct.len() >= min_cores && distinct.len() < allowed.len() {
        let mut mask = [0u8; 128];
        for &cpu in &distinct {
            mask[cpu / 8] |= 1u8 << (cpu % 8);
        }
        // SAFETY: `mask` is a subset of the process's own allowed cpuset.
        if unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) } == 0 {
            return Some(distinct);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn pin_distinct_physical_cores(_min_cores: usize) -> Option<Vec<usize>> {
    None
}

fn parse_cpu_list(spec: &str) -> Result<Vec<usize>, String> {
    let mut cpus = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let start: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid CPU range start in '{part}'"))?;
            let end: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid CPU range end in '{part}'"))?;
            if end < start || end - start > 1024 {
                return Err(format!("invalid CPU range '{part}'"));
            }
            cpus.extend(start..=end);
        } else {
            let cpu: usize = part
                .parse()
                .map_err(|_| format!("invalid CPU index '{part}'"))?;
            cpus.push(cpu);
        }
    }
    if cpus.is_empty() {
        return Err("CPU affinity list is empty".to_owned());
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus)
}

struct SessionTracker {
    active: Mutex<usize>,
    drained: Condvar,
}

impl SessionTracker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active: Mutex::new(0),
            drained: Condvar::new(),
        })
    }

    fn try_acquire(self: &Arc<Self>, max: usize) -> Option<SessionPermit> {
        let mut count = self.active.lock().expect("session tracker lock");
        if *count >= max {
            return None;
        }
        *count += 1;
        Some(SessionPermit {
            tracker: Arc::clone(self),
        })
    }

    fn wait_drained(&self, timeout: Duration) -> usize {
        let deadline = Instant::now() + timeout;
        let mut count = self.active.lock().expect("session tracker lock");
        while *count > 0 {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, res) = self
                .drained
                .wait_timeout(count, rem)
                .expect("session drain wait");
            count = next;
            if res.timed_out() {
                break;
            }
        }
        *count
    }
}

struct SessionPermit {
    tracker: Arc<SessionTracker>,
}

impl Drop for SessionPermit {
    fn drop(&mut self) {
        let mut count = self.tracker.active.lock().expect("session tracker lock");
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.tracker.drained.notify_all();
        }
    }
}

struct SocketCleanup(PathBuf);

impl Drop for SocketCleanup {
    fn drop(&mut self) {
        if let Ok(meta) = fs::symlink_metadata(&self.0)
            && meta.file_type().is_socket()
        {
            let _ = fs::remove_file(&self.0);
        }
    }
}

/// Bind the private `0600` Unix socket. Must be invoked single-threaded before
/// `Registry::load` starts any compute pool threads so `umask` cannot race.
fn bind_private_socket(path: &Path) -> Result<(UnixListener, SocketCleanup), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create socket directory {}: {e}", parent.display()))?;
    }
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_socket() {
            fs::remove_file(path)
                .map_err(|e| format!("cannot remove stale socket {}: {e}", path.display()))?;
        } else {
            return Err(format!(
                "refusing to overwrite non-socket path: {}",
                path.display()
            ));
        }
    }

    #[cfg(target_os = "linux")]
    let listener = {
        // SAFETY: invoked strictly single-threaded before `Registry::load` spawns pool threads.
        let prev = unsafe { umask(0o177) };
        let res = UnixListener::bind(path);
        // SAFETY: restores the prior process umask.
        unsafe { umask(prev) };
        res.map_err(|e| format!("failed to bind Unix socket {}: {e}", path.display()))?
    };

    #[cfg(not(target_os = "linux"))]
    let listener = UnixListener::bind(path)
        .map_err(|e| format!("failed to bind Unix socket {}: {e}", path.display()))?;

    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("failed to chmod 0600 {}: {e}", path.display()))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to set listener nonblocking: {e}"))?;
    Ok((listener, SocketCleanup(path.to_path_buf())))
}

/// Reader wrapper that breaks out of blocking reads promptly when `SHUTDOWN`
/// is set while still enforcing the full configured per-frame idle timeout.
struct ShutdownAwareReader {
    inner: UnixStream,
    idle_timeout: Duration,
}

impl Read for ShutdownAwareReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let start = Instant::now();
        loop {
            if SHUTDOWN.load(Ordering::Relaxed) {
                // Use `ConnectionAborted` (never `Interrupted`, which `read_exact` retries,
                // and distinct from `TimedOut` so real idle timeouts terminate the session).
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "audio worker shutting down",
                ));
            }
            match self.inner.read(buf) {
                Ok(n) => return Ok(n),
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    if start.elapsed() >= self.idle_timeout {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "audio session idle timeout",
                        ));
                    }
                    continue;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err),
            }
        }
    }
}

fn handle_client(
    mut stream: UnixStream,
    registry: Arc<Registry>,
    idle_timeout: Duration,
    _permit: SessionPermit,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(READ_POLL_SLICE.min(idle_timeout)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let reader_sock = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut reader = ShutdownAwareReader {
        inner: reader_sock,
        idle_timeout,
    };
    let mut frame_buf = Vec::with_capacity(64 * 1024);

    loop {
        if SHUTDOWN.load(Ordering::Relaxed) {
            return;
        }
        let tag = match read_frame(&mut reader, &mut frame_buf) {
            Ok(Some(tag)) => tag,
            Ok(None) => return,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                ) =>
            {
                let _ = write_error(&mut stream, "bad_request", &err.to_string());
                return;
            }
            Err(_) => return,
        };
        match tag {
            TAG_PING => {
                let pong = format_pong(
                    registry.chunk_ms(),
                    registry.languages(),
                    registry.has_lid(),
                    registry.has_para(),
                    registry.default_lang(),
                    registry.threads(),
                );
                if write_frame(&mut stream, TAG_PONG, pong.as_bytes()).is_err() {
                    return;
                }
            }
            TAG_START => {
                let start = match parse_start_request(&frame_buf) {
                    Ok(s) => s,
                    Err(msg) => {
                        let _ = write_error(&mut stream, "bad_request", &msg);
                        return;
                    }
                };
                let _ = registry.handle_session(
                    start,
                    &mut reader,
                    &mut stream,
                    &mut frame_buf,
                    &SHUTDOWN,
                );
                return;
            }
            _ => {
                let _ = write_error(
                    &mut stream,
                    "bad_request",
                    "first frame must be PING or START",
                );
                return;
            }
        }
    }
}

fn validate_usize_bound(name: &str, v: usize, min: usize, max: usize) -> Result<usize, String> {
    if v < min || v > max {
        return Err(format!("{name} must be in {min}..={max}, got {v}"));
    }
    Ok(v)
}

fn parse_env_usize(name: &str, default: usize, min: usize, max: usize) -> Result<usize, String> {
    match env::var(name) {
        Ok(raw) if !raw.trim().is_empty() => {
            let v: usize = raw
                .trim()
                .parse()
                .map_err(|_| format!("{name} must be an integer, got '{raw}'"))?;
            validate_usize_bound(name, v, min, max)
        }
        _ => Ok(default),
    }
}

fn load_registry_from_args_and_env(
    model_dir: PathBuf,
    packs: Option<Vec<String>>,
    default_lang: Option<String>,
    threads: usize,
    beam: usize,
    para_path: Option<PathBuf>,
) -> Result<Registry, String> {
    let t0 = Instant::now();
    let cfg = RegistryConfig {
        model_dir,
        packs,
        vad_path: env::var_os("HALOMESH_AUDIO_VAD_PATH").map(PathBuf::from),
        lid_path: env::var_os("HALOMESH_AUDIO_LID_PATH").map(PathBuf::from),
        para_path: para_path.or_else(|| env::var_os("HALOMESH_AUDIO_PARA_PATH").map(PathBuf::from)),
        default_lang,
        threads,
        default_beam: beam,
    };
    let reg = Registry::load(&cfg)?;
    eprintln!(
        "tinyasr loaded {} pack(s) [{}] langs=[{}] lid={} para={} threads={} beam={} in {:.1} ms",
        reg.pack_names().len(),
        reg.pack_names().join(","),
        reg.languages().join(","),
        reg.has_lid(),
        reg.has_para(),
        reg.threads(),
        reg.default_beam(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(reg)
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let mut socket_path = env::var("HALOMESH_AUDIO_SOCKET")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/halomesh-audio.sock"));
    let mut model_dir = env::var("HALOMESH_AUDIO_MODEL_DIR").ok().map(PathBuf::from);
    let mut packs: Option<Vec<String>> = env::var("HALOMESH_AUDIO_PACKS")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.split(',').map(|x| x.trim().to_owned()).collect());
    let mut default_lang = env::var("HALOMESH_AUDIO_DEFAULT_LANG")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut threads = parse_env_usize("HALOMESH_AUDIO_THREADS", DEFAULT_THREADS, 1, 64)?;
    let mut beam = parse_env_usize("HALOMESH_AUDIO_BEAM", DEFAULT_BEAM, 1, 8)?;
    let mut max_sessions =
        parse_env_usize("HALOMESH_AUDIO_MAX_SESSIONS", DEFAULT_MAX_SESSIONS, 1, 128)?;
    let mut idle_timeout_secs = parse_env_usize(
        "HALOMESH_AUDIO_IDLE_TIMEOUT_SECS",
        DEFAULT_IDLE_TIMEOUT_SECS as usize,
        5,
        86_400,
    )? as u64;
    let mut affinity = env::var("HALOMESH_AUDIO_CPU_AFFINITY")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut para_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--socket" => {
                i += 1;
                socket_path = PathBuf::from(args.get(i).ok_or("--socket needs a path")?);
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--model-dir needs a path")?,
                ));
            }
            "--packs" => {
                i += 1;
                let s = args.get(i).ok_or("--packs needs a comma-separated list")?;
                packs = Some(s.split(',').map(|x| x.trim().to_owned()).collect());
            }
            "--default-lang" => {
                i += 1;
                default_lang = Some(args.get(i).ok_or("--default-lang needs a code")?.clone());
            }
            "--threads" => {
                i += 1;
                let raw: usize = args
                    .get(i)
                    .ok_or("--threads needs an integer")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
                threads = validate_usize_bound("--threads", raw, 1, 64)?;
            }
            "--beam" => {
                i += 1;
                let raw: usize = args
                    .get(i)
                    .ok_or("--beam needs an integer")?
                    .parse()
                    .map_err(|_| "invalid --beam")?;
                beam = validate_usize_bound("--beam", raw, 1, 8)?;
            }
            "--max-sessions" => {
                i += 1;
                let raw: usize = args
                    .get(i)
                    .ok_or("--max-sessions needs an integer")?
                    .parse()
                    .map_err(|_| "invalid --max-sessions")?;
                max_sessions = validate_usize_bound("--max-sessions", raw, 1, 128)?;
            }
            "--idle-timeout-secs" => {
                i += 1;
                let raw: usize = args
                    .get(i)
                    .ok_or("--idle-timeout-secs needs an integer")?
                    .parse()
                    .map_err(|_| "invalid --idle-timeout-secs")?;
                idle_timeout_secs =
                    validate_usize_bound("--idle-timeout-secs", raw, 5, 86_400)? as u64;
            }
            "--cpu-affinity" => {
                i += 1;
                affinity = Some(
                    args.get(i)
                        .ok_or("--cpu-affinity needs a CPU list")?
                        .clone(),
                );
            }
            "--para" => {
                i += 1;
                para_path = Some(PathBuf::from(args.get(i).ok_or("--para needs a path")?));
            }
            other => return Err(format!("unknown serve argument: {other}")),
        }
        i += 1;
    }

    let model_dir =
        model_dir.ok_or("model directory required (--model-dir or HALOMESH_AUDIO_MODEL_DIR)")?;

    if let Some(ref spec) = affinity {
        let cpus = apply_cpu_affinity(spec)?;
        eprintln!("tinyasr pinned worker affinity to CPUs {:?}", cpus);
    } else if let Some(cpus) = pin_distinct_physical_cores(threads) {
        eprintln!(
            "tinyasr auto-pinned to {} distinct physical cores (no SMT collision): {:?}",
            cpus.len(),
            cpus
        );
    }

    install_signal_handlers();
    // Bind socket BEFORE loading models so `umask` executes strictly single-threaded.
    let (listener, _cleanup) = bind_private_socket(&socket_path)?;
    let registry = Arc::new(load_registry_from_args_and_env(
        model_dir,
        packs,
        default_lang,
        threads,
        beam,
        para_path,
    )?);
    eprintln!(
        "halomesh-audio-tinyasr listening on {} (mode 0600, max_sessions={})",
        socket_path.display(),
        max_sessions
    );

    let tracker = SessionTracker::new();
    let idle_timeout = Duration::from_secs(idle_timeout_secs);

    while !SHUTDOWN.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                let Some(permit) = tracker.try_acquire(max_sessions) else {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    let _ = write_error(
                        &mut stream,
                        "unavailable",
                        "audio worker at maximum concurrent sessions",
                    );
                    continue;
                };
                let reg = Arc::clone(&registry);
                if let Err(err) = thread::Builder::new()
                    .name("tinyasr-session".to_owned())
                    .spawn(move || handle_client(stream, reg, idle_timeout, permit))
                {
                    eprintln!("failed to spawn session thread: {err}");
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                wait_listener_readable(&listener, 250);
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                eprintln!("accept error: {err}");
                wait_listener_readable(&listener, 100);
            }
        }
    }
    let remaining = tracker.wait_drained(SHUTDOWN_DRAIN_TIMEOUT);
    eprintln!("halomesh-audio-tinyasr shutting down (active sessions remaining={remaining})");
    Ok(())
}

fn load_audio_file_16k(path: &Path) -> Result<Vec<f32>, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut dec = StreamingDecoder::new(AudioFormat::Wav, 16_000, 1);
    let mut pcm = Vec::with_capacity(bytes.len() / 2);
    dec.push(&bytes, &mut pcm)?;
    dec.finish(&mut pcm)?;
    Ok(pcm)
}

#[cfg(target_os = "linux")]
fn current_rss_kib() -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?;
            return kb.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn current_rss_kib() -> Option<u64> {
    None
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut model_dir = env::var("HALOMESH_AUDIO_MODEL_DIR").ok().map(PathBuf::from);
    let mut wav_path: Option<PathBuf> = None;
    let mut lang = "en".to_owned();
    let mut threads_list = vec![1usize, 2, 4, 6, 8];
    let mut beams = vec![1usize, 4];
    let mut frame_ms: usize = 40;
    let mut repeat: usize = 1;
    let mut runs: usize = 5;
    let mut low_cpu = false;
    let mut affinity: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--model-dir needs a path")?,
                ));
            }
            "--wav" => {
                i += 1;
                wav_path = Some(PathBuf::from(args.get(i).ok_or("--wav needs a path")?));
            }
            "--lang" => {
                i += 1;
                lang = args.get(i).ok_or("--lang needs a code")?.clone();
            }
            "--threads" => {
                i += 1;
                let s = args.get(i).ok_or("--threads needs comma list")?;
                threads_list = s
                    .split(',')
                    .map(|v| {
                        v.trim()
                            .parse::<usize>()
                            .map_err(|_| "invalid --threads list".to_owned())
                            .and_then(|n| validate_usize_bound("--threads", n, 1, 64))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--beams" => {
                i += 1;
                let s = args.get(i).ok_or("--beams needs comma list")?;
                beams = s
                    .split(',')
                    .map(|v| {
                        v.trim()
                            .parse::<usize>()
                            .map_err(|_| "invalid --beams list".to_owned())
                            .and_then(|n| validate_usize_bound("--beams", n, 1, 8))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--frame-ms" => {
                i += 1;
                let n = args
                    .get(i)
                    .ok_or("--frame-ms needs integer")?
                    .parse()
                    .map_err(|_| "invalid --frame-ms")?;
                frame_ms = validate_usize_bound("--frame-ms", n, 10, 1_000)?;
            }
            "--repeat" => {
                i += 1;
                let n = args
                    .get(i)
                    .ok_or("--repeat needs integer")?
                    .parse()
                    .map_err(|_| "invalid --repeat")?;
                repeat = validate_usize_bound("--repeat", n, 1, 1_000)?;
            }
            "--runs" => {
                i += 1;
                let n = args
                    .get(i)
                    .ok_or("--runs needs integer")?
                    .parse()
                    .map_err(|_| "invalid --runs")?;
                runs = validate_usize_bound("--runs", n, 1, 100)?;
            }
            "--low-cpu" => low_cpu = true,
            "--cpu-affinity" => {
                i += 1;
                affinity = Some(args.get(i).ok_or("--cpu-affinity needs CPU list")?.clone());
            }
            other => return Err(format!("unknown bench argument: {other}")),
        }
        i += 1;
    }

    let model_dir =
        model_dir.ok_or("model directory required (--model-dir or HALOMESH_AUDIO_MODEL_DIR)")?;
    if let Some(ref spec) = affinity {
        apply_cpu_affinity(spec)?;
    } else if let Some(cpus) =
        pin_distinct_physical_cores(threads_list.iter().copied().max().unwrap_or(1))
    {
        eprintln!(
            "tinyasr bench auto-pinned to {} distinct physical cores: {:?}",
            cpus.len(),
            cpus
        );
    }

    let base_pcm = match wav_path {
        Some(ref p) => load_audio_file_16k(p)?,
        None => {
            let mut s = Vec::with_capacity(160_000);
            for i in 0..160_000usize {
                let t = (i as f32) / 16_000.0;
                let active = (t % 3.0) < 2.2;
                let v = if active {
                    let env = 0.25 * (1.0 + (2.0 * std::f32::consts::PI * 3.5 * t).sin());
                    let f0 = 140.0 + 40.0 * (2.0 * std::f32::consts::PI * 0.7 * t).sin();
                    env * (0.6 * (2.0 * std::f32::consts::PI * f0 * t).sin()
                        + 0.3 * (2.0 * std::f32::consts::PI * 2.0 * f0 * t).sin()
                        + 0.1 * (2.0 * std::f32::consts::PI * 3.0 * f0 * t).sin())
                } else {
                    0.0
                };
                s.push(v);
            }
            s
        }
    };
    let mut pcm = Vec::with_capacity(base_pcm.len() * repeat.max(1));
    for _ in 0..repeat.max(1) {
        pcm.extend_from_slice(&base_pcm);
    }
    let frame_samples = (frame_ms.max(10) * 16).max(160);
    println!(
        "Benchmark audio: {:.2} s ({} samples, frame={} ms, runs={})",
        pcm.len() as f64 / 16_000.0,
        pcm.len(),
        frame_ms,
        runs
    );

    for &threads in &threads_list {
        let rss_before = current_rss_kib().unwrap_or(0);
        let reg = load_registry_from_args_and_env(
            model_dir.clone(),
            None,
            Some(lang.clone()),
            threads,
            4,
            None,
        )?;
        let rss_loaded = current_rss_kib().unwrap_or(0);

        for &beam in &beams {
            let _ = reg.bench_live(&lang, &pcm, frame_samples, beam, low_cpu)?;
            let mut live_xrt = Vec::with_capacity(runs);
            let mut live_p50 = Vec::with_capacity(runs);
            let mut live_p95 = Vec::with_capacity(runs);
            let mut live_p99 = Vec::with_capacity(runs);
            let mut live_max = Vec::with_capacity(runs);
            let mut live_fin = Vec::with_capacity(runs);
            let mut file_xrt = Vec::with_capacity(runs);
            let mut last_text = String::new();
            let mut first_partial_ms: Option<f64> = None;
            let mut first_partial_proc_ms: Option<f64> = None;
            let mut partial_events = 0u64;

            for _ in 0..runs.max(1) {
                let st = reg.bench_live(&lang, &pcm, frame_samples, beam, low_cpu)?;
                live_xrt.push(st.x_realtime);
                live_p50.push(st.frame_p50_ms);
                live_p95.push(st.frame_p95_ms);
                live_p99.push(st.frame_p99_ms);
                live_max.push(st.frame_max_ms);
                live_fin.push(st.finish_ms);
                if first_partial_ms.is_none() {
                    first_partial_ms = st.first_partial_audio_ms;
                    first_partial_proc_ms = st.first_partial_proc_ms;
                }
                partial_events = st.partial_events;
                last_text = st.text;

                let (_f_ms, f_xrt, _f_text) = reg.bench_file(&lang, &pcm, beam)?;
                file_xrt.push(f_xrt);
            }
            let median = |mut v: Vec<f64>| -> f64 {
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let rss_after = current_rss_kib().unwrap_or(0);
            println!(
                "threads={threads:<2} beam={beam} | live: {:6.1}x RT (frame p50={:.3}ms p95={:.3}ms p99={:.3}ms max={:.2}ms fin={:.2}ms ttfp_audio={:?}ms ttfp_proc={:?}ms partials={partial_events}) | file: {:6.1}x RT | rss: {:.1}->{:.1}->{:.1} MiB | chars={}",
                median(live_xrt),
                median(live_p50),
                median(live_p95),
                median(live_p99),
                median(live_max),
                median(live_fin),
                first_partial_ms,
                first_partial_proc_ms,
                median(file_xrt),
                rss_before as f64 / 1024.0,
                rss_loaded as f64 / 1024.0,
                rss_after as f64 / 1024.0,
                last_text.chars().count(),
            );
            if !last_text.is_empty() {
                let preview: String = last_text.chars().take(120).collect();
                println!("  transcript: {preview:?}");
            }
        }
    }
    Ok(())
}

fn cmd_transcribe(args: &[String]) -> Result<(), String> {
    let mut model_dir = env::var("HALOMESH_AUDIO_MODEL_DIR").ok().map(PathBuf::from);
    let mut wav_path: Option<PathBuf> = None;
    let mut lang: Option<String> = None;
    let mut mode = "live".to_owned();
    let mut threads = parse_env_usize("HALOMESH_AUDIO_THREADS", DEFAULT_THREADS, 1, 64)?;
    let mut beam = parse_env_usize("HALOMESH_AUDIO_BEAM", DEFAULT_BEAM, 1, 8)?;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(args.get(i).ok_or("--model-dir needs path")?));
            }
            "--wav" => {
                i += 1;
                wav_path = Some(PathBuf::from(args.get(i).ok_or("--wav needs path")?));
            }
            "--lang" => {
                i += 1;
                lang = Some(args.get(i).ok_or("--lang needs code")?.clone());
            }
            "--mode" => {
                i += 1;
                mode = args.get(i).ok_or("--mode needs live|file")?.clone();
            }
            "--threads" => {
                i += 1;
                let raw: usize = args
                    .get(i)
                    .ok_or("--threads needs integer")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
                threads = validate_usize_bound("--threads", raw, 1, 64)?;
            }
            "--beam" => {
                i += 1;
                let raw: usize = args
                    .get(i)
                    .ok_or("--beam needs integer")?
                    .parse()
                    .map_err(|_| "invalid --beam")?;
                beam = validate_usize_bound("--beam", raw, 1, 8)?;
            }
            other => return Err(format!("unknown transcribe argument: {other}")),
        }
        i += 1;
    }

    let model_dir =
        model_dir.ok_or("model directory required (--model-dir or HALOMESH_AUDIO_MODEL_DIR)")?;
    let wav_path = wav_path.ok_or("--wav <path> is required")?;
    let reg = load_registry_from_args_and_env(model_dir, None, lang.clone(), threads, beam, None)?;
    let pcm = load_audio_file_16k(&wav_path)?;
    let resolved_lang = match reg.plan_language(lang.as_deref())? {
        (Some((_, code)), _) => code,
        (None, explicit_auto) => reg.finalize_detected_language(&pcm, explicit_auto)?.1,
    };
    if mode == "file" {
        let (ms, xrt, text) = reg.bench_file(&resolved_lang, &pcm, beam)?;
        println!("{text}");
        eprintln!(
            "file mode: lang={resolved_lang} audio={:.2}s elapsed={ms:.1}ms ({xrt:.1}x RT)",
            pcm.len() as f64 / 16_000.0
        );
    } else {
        let st = reg.bench_live(&resolved_lang, &pcm, 640, beam, false)?;
        println!("{}", st.text);
        eprintln!(
            "live mode: lang={resolved_lang} audio={:.2}s elapsed={:.1}ms ({:.1}x RT) frame_p50={:.3}ms frame_p99={:.3}ms commits={} eou={}",
            st.audio_secs,
            st.total_ms,
            st.x_realtime,
            st.frame_p50_ms,
            st.frame_p99_ms,
            st.committed_segments,
            st.eou_events
        );
    }
    Ok(())
}

fn usage() -> &'static str {
    "Usage:\n  halomesh-audio-tinyasr serve --model-dir <dir> [--socket <path>] [--packs a,b] [--default-lang en] [--threads 4] [--beam 4] [--max-sessions 16] [--cpu-affinity 12-15]\n  halomesh-audio-tinyasr transcribe --model-dir <dir> --wav <file.wav> [--lang en|auto] [--mode live|file] [--threads 4] [--beam 4]\n  halomesh-audio-tinyasr bench --model-dir <dir> [--wav <file.wav>] [--lang en] [--threads 1,2,4,6,8] [--beams 1,4] [--repeat 1] [--runs 5]\n"
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("serve") => cmd_serve(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("transcribe") => cmd_transcribe(&args[1..]),
        _ => {
            eprint!("{}", usage());
            process::exit(2);
        }
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpu_list_handles_ranges_and_dedup() {
        assert_eq!(parse_cpu_list("12-15").unwrap(), vec![12, 13, 14, 15]);
        assert_eq!(parse_cpu_list("4, 0-2, 2").unwrap(), vec![0, 1, 2, 4]);
        assert!(parse_cpu_list("").is_err());
        assert!(parse_cpu_list("5-2").is_err());
    }

    #[test]
    fn session_tracker_enforces_cap_and_drains_cleanly() {
        let tracker = SessionTracker::new();
        let p1 = tracker.try_acquire(2).expect("permit 1");
        let p2 = tracker.try_acquire(2).expect("permit 2");
        assert!(tracker.try_acquire(2).is_none());
        drop(p1);
        let p3 = tracker.try_acquire(2).expect("permit 3");
        drop(p2);
        drop(p3);
        assert_eq!(tracker.wait_drained(Duration::from_millis(50)), 0);
    }

    #[test]
    fn validate_usize_bound_enforces_limits() {
        assert!(validate_usize_bound("--max-sessions", 0, 1, 128).is_err());
        assert!(validate_usize_bound("--threads", 128, 1, 64).is_err());
        assert_eq!(validate_usize_bound("--beam", 4, 1, 8).unwrap(), 4);
    }
}
