//! Non-blocking background trace forwarder for DFly2 / DSpark distillation.
//!
//! Captures completed chat, thinking, and tool-call turns (including exact
//! prompt and completion token IDs) and forwards them over HTTP/1.1 to a
//! dedicated collector host off the inference path. `try_emit` never blocks or
//! fails an inference request.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

const QUEUE_CAPACITY: usize = 256;
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_PROMPT_PREVIEW_BYTES: usize = 2048;
const DELIVERY_TRACE_SCHEMA: &str = "delivery-trace/1";

static MONOTONIC_ORIGIN: OnceLock<Instant> = OnceLock::new();

/// Process-wide monotonic nanosecond clock. Every gateway timeline field and
/// canonical `delivery-trace/1` event shares this single origin.
pub fn monotonic_now_ns() -> u64 {
    monotonic_ns_at(Instant::now())
}

/// Convert an `Instant` from the same monotonic clock to the shared timeline base.
pub fn monotonic_ns_at(instant: Instant) -> u64 {
    let origin = MONOTONIC_ORIGIN.get_or_init(Instant::now);
    instant
        .saturating_duration_since(*origin)
        .as_nanos()
        .min(u128::from(u64::MAX))
        .max(1) as u64
}

fn cas_mark(slot: &AtomicU64, ns: u64) -> bool {
    slot.compare_exchange(0, ns.max(1), Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

/// Monotonic-ns timeline for one gateway request. All fields use `u64`
/// nanoseconds with `0` meaning unset. Track-specific phase marks (Track C
/// Armor/prefix marks, etc.) live in `extras` keyed by their exact field name.
#[derive(Debug)]
pub struct RequestTimeline {
    arrival_ns: AtomicU64,
    enqueued_ns: AtomicU64,
    first_scheduled_ns: AtomicU64,
    first_token_ns: AtomicU64,
    done_ns: AtomicU64,
    eof_ns: AtomicU64,
    prompt_tokens: AtomicU64,
    extras: Mutex<BTreeMap<String, serde_json::Value>>,
    delivery: Option<Arc<DeliveryTraceSink>>,
    stream_id: String,
    arm: Option<String>,
    stream_started: AtomicBool,
    stream_ended: AtomicBool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TimelineSnapshot {
    pub arrival_ns: u64,
    pub enqueued_ns: u64,
    pub first_scheduled_ns: u64,
    pub first_token_ns: u64,
    pub done_ns: u64,
    pub eof_ns: u64,
    pub queue_wait_ns: u64,
    pub queued_ttft_ns: u64,
    pub prefill_wait_ns: u64,
}

impl RequestTimeline {
    pub fn new(
        delivery: Option<Arc<DeliveryTraceSink>>,
        stream_id: impl Into<String>,
        arrival_ns: u64,
        arm: Option<String>,
    ) -> Arc<Self> {
        Arc::new(Self {
            arrival_ns: AtomicU64::new(arrival_ns.max(1)),
            enqueued_ns: AtomicU64::new(0),
            first_scheduled_ns: AtomicU64::new(0),
            first_token_ns: AtomicU64::new(0),
            done_ns: AtomicU64::new(0),
            eof_ns: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            extras: Mutex::new(BTreeMap::new()),
            delivery,
            stream_id: stream_id.into(),
            arm,
            stream_started: AtomicBool::new(false),
            stream_ended: AtomicBool::new(false),
        })
    }

    pub fn stream_id(&self) -> &str {
        &self.stream_id
    }

    pub fn set_prompt_tokens(&self, tokens: u64) {
        self.prompt_tokens.store(tokens, Ordering::Release);
    }

    pub fn arrival_ns(&self) -> u64 {
        self.arrival_ns.load(Ordering::Acquire)
    }

    pub fn first_token_ns(&self) -> u64 {
        self.first_token_ns.load(Ordering::Acquire)
    }

    pub fn delivery_enabled(&self) -> bool {
        self.delivery.is_some()
    }

    pub fn stream_started(&self) -> bool {
        self.stream_started.load(Ordering::Acquire)
    }

    pub fn mark_enqueued(&self, ns: u64) -> bool {
        cas_mark(&self.enqueued_ns, ns)
    }

    pub fn mark_enqueued_now(&self) -> bool {
        self.mark_enqueued(monotonic_now_ns())
    }

    pub fn mark_first_scheduled(&self, ns: u64) -> bool {
        let first = cas_mark(&self.first_scheduled_ns, ns);
        if first && self.delivery.is_some() {
            self.emit_stream_start();
        }
        first
    }

    pub fn mark_first_scheduled_now(&self) -> bool {
        self.mark_first_scheduled(monotonic_now_ns())
    }

    pub fn mark_first_token(&self, ns: u64) -> bool {
        let first = cas_mark(&self.first_token_ns, ns);
        if first && self.delivery.is_some() {
            self.emit_stream_start();
        }
        first
    }

    pub fn mark_first_token_now(&self) -> bool {
        self.mark_first_token(monotonic_now_ns())
    }

    /// Record one committed token event (also marks `first_token_ns` once).
    /// Timing-only traces omit raw token IDs unless the sink was explicitly
    /// opened in opt-in raw-ID mode.
    pub fn record_token(&self, token_id: u32, index: u32, ns: u64) {
        let ns = ns.max(1);
        self.mark_first_token(ns);
        if let Some(delivery) = &self.delivery {
            let event = if delivery.raw_token_ids() {
                serde_json::json!({
                    "schema": DELIVERY_TRACE_SCHEMA,
                    "type": "token",
                    "stream_id": self.stream_id,
                    "t_ns": ns,
                    "committed": true,
                    "token_id": token_id,
                    "index": index,
                })
            } else {
                serde_json::json!({
                    "schema": DELIVERY_TRACE_SCHEMA,
                    "type": "token",
                    "stream_id": self.stream_id,
                    "t_ns": ns,
                    "committed": true,
                    "index": index,
                })
            };
            delivery.try_emit(&event);
        }
    }

    pub fn mark_done(&self, ns: u64) -> bool {
        cas_mark(&self.done_ns, ns)
    }

    pub fn mark_done_now(&self) -> bool {
        self.mark_done(monotonic_now_ns())
    }

    /// Record a first-write-wins phase mark (nanoseconds) by exact field name.
    pub fn mark_phase(&self, name: &str) -> u64 {
        let ns = monotonic_now_ns();
        self.mark_phase_at(name, ns);
        ns
    }

    pub fn mark_phase_at(&self, name: &str, ns: u64) {
        if let Ok(mut extras) = self.extras.lock() {
            extras
                .entry(name.to_owned())
                .or_insert_with(|| serde_json::Value::from(ns.max(1)));
        }
    }

    /// Record a first-write-wins non-timestamp phase value (e.g. `armor_verdict`).
    pub fn mark_phase_value(&self, name: &str, value: serde_json::Value) {
        if let Ok(mut extras) = self.extras.lock() {
            extras.entry(name.to_owned()).or_insert(value);
        }
    }

    pub fn phase_ns(&self, name: &str) -> Option<u64> {
        self.extras.lock().ok()?.get(name)?.as_u64()
    }

    pub fn snapshot(&self) -> TimelineSnapshot {
        let arrival_ns = self.arrival_ns.load(Ordering::Acquire);
        let enqueued_ns = self.enqueued_ns.load(Ordering::Acquire);
        let first_scheduled_ns = self.first_scheduled_ns.load(Ordering::Acquire);
        let first_token_ns = self.first_token_ns.load(Ordering::Acquire);
        let done_ns = self.done_ns.load(Ordering::Acquire);
        let eof_ns = self.eof_ns.load(Ordering::Acquire);
        let queue_wait_ns = if enqueued_ns > 0 && first_scheduled_ns > 0 {
            first_scheduled_ns.saturating_sub(enqueued_ns)
        } else {
            0
        };
        let queued_ttft_ns = if arrival_ns > 0 && first_token_ns > 0 {
            first_token_ns.saturating_sub(arrival_ns)
        } else {
            0
        };
        let prefill_wait_ns = if first_scheduled_ns > 0 && first_token_ns > 0 {
            first_token_ns.saturating_sub(first_scheduled_ns)
        } else {
            0
        };
        TimelineSnapshot {
            arrival_ns,
            enqueued_ns,
            first_scheduled_ns,
            first_token_ns,
            done_ns,
            eof_ns,
            queue_wait_ns,
            queued_ttft_ns,
            prefill_wait_ns,
        }
    }

    pub fn extras(&self) -> BTreeMap<String, serde_json::Value> {
        let mut out = self
            .extras
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        let snap = self.snapshot();
        out.insert("queue_wait_ns".to_owned(), snap.queue_wait_ns.into());
        out.insert("queued_ttft_ns".to_owned(), snap.queued_ttft_ns.into());
        out.insert("prefill_wait_ns".to_owned(), snap.prefill_wait_ns.into());
        if snap.enqueued_ns > 0 && snap.first_token_ns > 0 {
            out.insert(
                "enqueue_to_first_token_ns".to_owned(),
                snap.first_token_ns.saturating_sub(snap.enqueued_ns).into(),
            );
        }
        if snap.done_ns > 0 && snap.eof_ns > 0 {
            out.insert(
                "done_to_eof_ns".to_owned(),
                snap.eof_ns.saturating_sub(snap.done_ns).into(),
            );
        }
        out
    }

    fn emit_stream_start(&self) {
        let Some(delivery) = &self.delivery else {
            return;
        };
        if self.stream_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let arrival_ns = self.arrival_ns.load(Ordering::Acquire);
        let enqueued_ns = self.enqueued_ns.load(Ordering::Acquire);
        let meta: serde_json::Map<String, serde_json::Value> = self
            .extras
            .lock()
            .map(|guard| guard.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let event = serde_json::json!({
            "schema": DELIVERY_TRACE_SCHEMA,
            "type": "stream_start",
            "stream_id": self.stream_id,
            "arm": self.arm,
            "arrival_ns": arrival_ns,
            "enqueued_ns": (enqueued_ns > 0).then_some(enqueued_ns),
            "prompt_tokens": self.prompt_tokens.load(Ordering::Acquire),
            "meta": serde_json::Value::Object(meta),
        });
        delivery.try_emit(&event);
    }

    /// Mark `eof_ns` and emit the canonical `stream_end` event once.
    pub fn finish_stream(&self, completion_tokens: u64, finish_reason: &str, eof_ns: u64) {
        cas_mark(&self.eof_ns, eof_ns);
        self.emit_stream_end(completion_tokens, finish_reason);
    }

    fn emit_stream_end(&self, completion_tokens: u64, finish_reason: &str) {
        let Some(delivery) = &self.delivery else {
            return;
        };
        self.emit_stream_start();
        if self.stream_ended.swap(true, Ordering::AcqRel) {
            return;
        }
        let snap = self.snapshot();
        let extras: serde_json::Map<String, serde_json::Value> =
            self.extras().into_iter().collect();
        let event = serde_json::json!({
            "schema": DELIVERY_TRACE_SCHEMA,
            "type": "stream_end",
            "stream_id": self.stream_id,
            "done_ns": (snap.done_ns > 0).then_some(snap.done_ns),
            "eof_ns": snap.eof_ns,
            "first_scheduled_ns": (snap.first_scheduled_ns > 0).then_some(snap.first_scheduled_ns),
            "first_token_ns": (snap.first_token_ns > 0).then_some(snap.first_token_ns),
            "queue_wait_ns": snap.queue_wait_ns,
            "queued_ttft_ns": snap.queued_ttft_ns,
            "prefill_wait_ns": snap.prefill_wait_ns,
            "completion_tokens": completion_tokens,
            "finish_reason": finish_reason,
            "dropped_events": delivery.dropped(),
            "extras": serde_json::Value::Object(extras),
        });
        delivery.try_emit(&event);
    }

    /// Close an aborted in-flight stream so canonical traces stay complete.
    pub fn finish_on_drop(&self) {
        if self.delivery.is_some()
            && self.stream_started.load(Ordering::Acquire)
            && !self.stream_ended.load(Ordering::Acquire)
        {
            let now = monotonic_now_ns();
            cas_mark(&self.eof_ns, now);
            self.emit_stream_end(0, "incomplete");
        }
    }
}

impl Drop for RequestTimeline {
    fn drop(&mut self) {
        self.finish_on_drop();
    }
}

enum WriterMsg {
    Line(String),
    Flush(SyncSender<()>),
    Shutdown(SyncSender<()>),
}

/// File abstraction for the delivery-trace writer so tests can stall writes
/// and prove forced process exit stays independent of a wedged writer.
trait TraceFile: Write + Send {
    fn sync_all(&self) -> std::io::Result<()>;
}

impl TraceFile for std::fs::File {
    fn sync_all(&self) -> std::io::Result<()> {
        std::fs::File::sync_all(self)
    }
}

/// Spawn a watchdog that calls `on_timeout` after `grace` without touching any
/// delivery-trace writer. The fatal shutdown path uses this so a stalled trace
/// writer can never delay forced `_exit`; an unfinished trace stays uncertified.
pub fn spawn_forced_exit_watchdog(grace: Duration, on_timeout: impl FnOnce() + Send + 'static) {
    std::thread::spawn(move || {
        std::thread::sleep(grace);
        on_timeout();
    });
}

/// Non-blocking background writer for canonical `delivery-trace/1` JSONL.
/// Events are serialized on the caller thread and handed to a bounded channel;
/// `try_emit` drops rather than blocking the inference path.
pub struct DeliveryTraceSink {
    tx: SyncSender<WriterMsg>,
    dropped: Arc<AtomicU64>,
    writer: Mutex<Option<JoinHandle<()>>>,
    closed: AtomicBool,
    raw_token_ids: bool,
    path: String,
}

impl fmt::Debug for DeliveryTraceSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeliveryTraceSink")
            .field("path", &self.path)
            .field("dropped", &self.dropped.load(Ordering::Relaxed))
            .field("raw_token_ids", &self.raw_token_ids)
            .finish()
    }
}

impl DeliveryTraceSink {
    /// Open a new private (0600, exclusive create) delivery trace file and
    /// spawn its background writer. Raw completion token IDs are omitted from
    /// canonical timing traces unless `raw_token_ids` is explicitly enabled,
    /// and the mode is recorded in the `run_start.controls` flags.
    pub fn spawn(
        path: &str,
        run_id: &str,
        arm: Option<&str>,
        suffix_store_state: &str,
        raw_token_ids: bool,
        expected_streams: Option<u32>,
    ) -> Result<Arc<Self>, String> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|err| format!("create delivery trace {path}: {err}"))?;
        Self::spawn_with_writer(
            std::io::BufWriter::new(file),
            path,
            run_id,
            arm,
            suffix_store_state,
            raw_token_ids,
            expected_streams,
        )
    }

    fn spawn_with_writer<W: TraceFile + 'static>(
        mut writer: std::io::BufWriter<W>,
        path: &str,
        run_id: &str,
        arm: Option<&str>,
        suffix_store_state: &str,
        raw_token_ids: bool,
        expected_streams: Option<u32>,
    ) -> Result<Arc<Self>, String> {
        let pinned = match suffix_store_state {
            "pinned" => Some(true),
            "unpinned" | "cleared" => Some(false),
            _ => None,
        };
        let run_start = serde_json::json!({
            "schema": DELIVERY_TRACE_SCHEMA,
            "type": "run_start",
            "run_id": run_id,
            "arm": arm,
            "expected_streams": expected_streams,
            "controls": {
                "raw_token_ids": raw_token_ids,
                "token_ids": if raw_token_ids { "raw" } else { "omitted" },
                "suffix_store": {
                    "state": suffix_store_state,
                    "pinned": pinned,
                    "note": "HALOMESH_DELIVERY_TRACE_PATH",
                }
            }
        });
        let line = serde_json::to_string(&run_start)
            .map_err(|err| format!("serialize delivery run_start: {err}"))?;
        writeln!(writer, "{line}").map_err(|err| format!("write delivery trace {path}: {err}"))?;
        writer
            .flush()
            .map_err(|err| format!("flush delivery trace {path}: {err}"))?;
        let (tx, rx) = sync_channel::<WriterMsg>(4096);
        let dropped = Arc::new(AtomicU64::new(0));
        let dropped_writer = dropped.clone();
        let run_id_owned = run_id.to_owned();
        let handle = std::thread::Builder::new()
            .name("halomesh-delivery-trace".to_owned())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        WriterMsg::Line(line) => {
                            if writeln!(writer, "{line}").is_err() {
                                break;
                            }
                            let _ = writer.flush();
                        }
                        WriterMsg::Flush(ack) => {
                            let _ = writer.flush();
                            let _ = ack.send(());
                        }
                        WriterMsg::Shutdown(ack) => {
                            let _ = writer.flush();
                            let _ = ack.send(());
                            break;
                        }
                    }
                }
                let _ = writer.flush();
                let run_end = serde_json::json!({
                    "schema": DELIVERY_TRACE_SCHEMA,
                    "type": "run_end",
                    "run_id": run_id_owned,
                    "dropped_events": dropped_writer.load(Ordering::Relaxed),
                });
                if let Ok(line) = serde_json::to_string(&run_end) {
                    let _ = writeln!(writer, "{line}");
                }
                let _ = writer.flush();
                let _ = writer.get_ref().sync_all();
            })
            .map_err(|err| format!("spawn delivery trace writer: {err}"))?;
        Ok(Arc::new(Self {
            tx,
            dropped,
            writer: Mutex::new(Some(handle)),
            closed: AtomicBool::new(false),
            raw_token_ids,
            path: path.to_owned(),
        }))
    }

    pub fn try_emit<T: Serialize>(&self, event: &T) {
        if self.closed.load(Ordering::Acquire) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        match serde_json::to_string(event) {
            Ok(line) => {
                if self.tx.try_send(WriterMsg::Line(line)).is_err() {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(_) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Flush all queued lines and wait for the writer to reach disk.
    pub fn flush(&self) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let (ack_tx, ack_rx) = sync_channel(0);
        if self.tx.send(WriterMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }

    /// Deterministically drain, write the final `run_end`, fsync, and join the
    /// writer thread. Idempotent across repeated or concurrent callers.
    pub fn shutdown(&self) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            let (ack_tx, ack_rx) = sync_channel(0);
            if self.tx.send(WriterMsg::Shutdown(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
        }
        let mut guard = self.writer.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(handle) = guard.take() {
            let _ = handle.join();
        }
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    pub fn raw_token_ids(&self) -> bool {
        self.raw_token_ids
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

impl Drop for DeliveryTraceSink {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TracePayload {
    pub request_id: String,
    pub ts_ms: u64,
    pub model: String,
    pub user_id: u32,
    pub stream: bool,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    pub ttft_ms: u64,
    pub arrival_ns: u64,
    pub enqueued_ns: u64,
    pub first_scheduled_ns: u64,
    pub first_token_ns: u64,
    pub done_ns: u64,
    pub eof_ns: u64,
    pub queue_wait_ns: u64,
    pub queued_ttft_ns: u64,
    pub prefill_wait_ns: u64,
    pub extras: BTreeMap<String, serde_json::Value>,
    pub decode_tok_s: f64,
    pub has_tools_declared: bool,
    pub prompt_token_ids: Vec<u32>,
    pub completion_token_ids: Vec<u32>,
    pub prompt_preview: String,
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<TraceToolCall>,
    pub messages: serde_json::Value,
    pub tools: serde_json::Value,
    pub sampling: TraceSampling,
}

#[derive(Debug, Clone)]
struct ParsedHttpUrl {
    host_header: String,
    connect_addr: String,
    path: String,
}

fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl, String> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .ok_or_else(|| format!("HALOMESH_TRACE_SINK_URL must start with http://, got {trimmed}"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/api/ingest"),
    };
    if authority.is_empty() || authority.contains('@') || authority.contains(' ') {
        return Err(format!(
            "invalid authority in HALOMESH_TRACE_SINK_URL: {trimmed}"
        ));
    }
    let connect_addr = if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedHttpUrl {
        host_header: authority.to_owned(),
        connect_addr,
        path: if path.is_empty() {
            "/api/ingest".to_owned()
        } else {
            path.to_owned()
        },
    })
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn truncate_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_owned()
}

pub fn prompt_preview_from_messages(messages: &serde_json::Value) -> String {
    let Some(arr) = messages.as_array() else {
        return String::new();
    };
    for msg in arr.iter().rev() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role != "user" {
            continue;
        }
        if let Some(s) = msg.get("content").and_then(|v| v.as_str())
            && !s.trim().is_empty()
        {
            return truncate_utf8(s.trim(), MAX_PROMPT_PREVIEW_BYTES);
        }
        if let Some(parts) = msg.get("content").and_then(|v| v.as_array()) {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            if !out.trim().is_empty() {
                return truncate_utf8(out.trim(), MAX_PROMPT_PREVIEW_BYTES);
            }
        }
    }
    String::new()
}

pub struct TraceSink {
    tx: mpsc::Sender<TracePayload>,
    sent: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
    failed: Arc<AtomicU64>,
}

impl std::fmt::Debug for TraceSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceSink")
            .field("sent", &self.sent.load(Ordering::Relaxed))
            .field("dropped", &self.dropped.load(Ordering::Relaxed))
            .field("failed", &self.failed.load(Ordering::Relaxed))
            .finish()
    }
}

impl TraceSink {
    /// Spawn a background HTTP forwarder on the current Tokio runtime.
    pub fn spawn(url: &str, token: Option<String>) -> Result<Arc<Self>, String> {
        let parsed = parse_http_url(url)?;
        let clean_token = token.and_then(|t| {
            let trimmed = t.trim().to_owned();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });
        let (tx, mut rx) = mpsc::channel::<TracePayload>(QUEUE_CAPACITY);
        let sent = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicU64::new(0));
        let sent_bg = sent.clone();
        let failed_bg = failed.clone();

        tokio::spawn(async move {
            while let Some(payload) = rx.recv().await {
                match post_json(&parsed, clean_token.as_deref(), &payload).await {
                    Ok(()) => {
                        sent_bg.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(err) => {
                        let count = failed_bg.fetch_add(1, Ordering::Relaxed) + 1;
                        if count <= 5 || count.is_multiple_of(50) {
                            eprintln!(
                                "halomesh-control-plane: trace sink delivery failed ({count}): {err}"
                            );
                        }
                    }
                }
            }
        });

        Ok(Arc::new(Self {
            tx,
            sent,
            dropped,
            failed,
        }))
    }

    /// Non-blocking handoff; drops the trace if the background queue is full.
    pub fn try_emit(&self, payload: TracePayload) {
        if self.tx.try_send(payload).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn counts(&self) -> (u64, u64, u64) {
        (
            self.sent.load(Ordering::Relaxed),
            self.dropped.load(Ordering::Relaxed),
            self.failed.load(Ordering::Relaxed),
        )
    }
}

async fn post_json(
    target: &ParsedHttpUrl,
    token: Option<&str>,
    payload: &TracePayload,
) -> Result<(), String> {
    let body = serde_json::to_vec(payload).map_err(|e| format!("serialize trace: {e}"))?;
    let mut header = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        target.path,
        target.host_header,
        body.len()
    );
    if let Some(tok) = token {
        header.push_str("Authorization: Bearer ");
        header.push_str(tok);
        header.push_str("\r\n");
    }
    header.push_str("\r\n");

    let send_future = async {
        let mut stream = TcpStream::connect(&target.connect_addr)
            .await
            .map_err(|e| format!("connect {}: {e}", target.connect_addr))?;
        let _ = stream.set_nodelay(true);
        stream
            .write_all(header.as_bytes())
            .await
            .map_err(|e| format!("write header: {e}"))?;
        stream
            .write_all(&body)
            .await
            .map_err(|e| format!("write body: {e}"))?;
        stream.flush().await.map_err(|e| format!("flush: {e}"))?;

        let mut resp_buf = [0u8; 256];
        let n = stream
            .read(&mut resp_buf)
            .await
            .map_err(|e| format!("read status: {e}"))?;
        let line = std::str::from_utf8(&resp_buf[..n])
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("");
        if line.contains(" 200 ") || line.contains(" 201 ") || line.contains(" 202 ") {
            Ok(())
        } else {
            Err(format!("unexpected trace sink response: {line}"))
        }
    };

    tokio::time::timeout(IO_TIMEOUT, send_future)
        .await
        .map_err(|_| "trace sink timed out".to_owned())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn trace_sink_posts_bearer_and_exact_token_ids() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = sock.read(&mut chunk).await.expect("read");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdr = std::str::from_utf8(&buf[..pos]).expect("utf8");
                    let cl: usize = hdr
                        .lines()
                        .find_map(|l| l.strip_prefix("Content-Length: "))
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or(0);
                    if buf.len() >= pos + 4 + cl {
                        break;
                    }
                }
            }
            sock.write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .expect("write");
            String::from_utf8(buf).expect("utf8")
        });

        let url = format!("http://{addr}/api/ingest");
        let sink = TraceSink::spawn(&url, Some("secret-token".to_owned())).expect("spawn");
        sink.try_emit(TracePayload {
            request_id: "req-42".to_owned(),
            ts_ms: 1_700_000_000_000,
            model: "deepseek-v4.1-flash-1214".to_owned(),
            user_id: 3,
            stream: true,
            finish_reason: "stop".to_owned(),
            prompt_tokens: 4,
            cached_tokens: 2,
            completion_tokens: 3,
            reasoning_tokens: 1,
            ttft_ms: 210,
            arrival_ns: 1_000,
            enqueued_ns: 1_100,
            first_scheduled_ns: 1_350,
            first_token_ns: 1_500,
            done_ns: 2_000,
            eof_ns: 2_100,
            queue_wait_ns: 250,
            queued_ttft_ns: 500,
            prefill_wait_ns: 150,
            extras: BTreeMap::from([("armor_verdict_ns".to_owned(), 1_900u64.into())]),
            decode_tok_s: 42.5,
            has_tools_declared: false,
            prompt_token_ids: vec![1, 2, 3, 4],
            completion_token_ids: vec![10, 11, 12],
            prompt_preview: "hello".to_owned(),
            reasoning_content: "think".to_owned(),
            content: "world".to_owned(),
            tool_calls: vec![],
            messages: serde_json::json!([{"role":"user","content":"hello"}]),
            tools: serde_json::json!([]),
            sampling: TraceSampling {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                seed: None,
            },
        });

        let raw = server.await.expect("server");
        assert!(raw.contains("POST /api/ingest HTTP/1.1"));
        assert!(raw.contains("Authorization: Bearer secret-token"));
        assert!(raw.contains("\"prompt_token_ids\":[1,2,3,4]"));
        assert!(raw.contains("\"completion_token_ids\":[10,11,12]"));
        assert!(raw.contains("\"arrival_ns\":1000"));
        assert!(raw.contains("\"queue_wait_ns\":250"));
        assert!(raw.contains("\"queued_ttft_ns\":500"));
        assert!(raw.contains("\"armor_verdict_ns\":1900"));
    }

    #[test]
    fn monotonic_clock_is_non_decreasing_and_converts_instants() {
        let a = monotonic_now_ns();
        let instant = Instant::now();
        let b = monotonic_now_ns();
        assert!(b >= a);
        let converted = monotonic_ns_at(instant);
        assert!(converted >= 1);
        assert!(converted <= b.saturating_add(1));
    }

    #[test]
    fn timeline_derives_queue_wait_queued_ttft_and_prefill_wait() {
        let timeline = RequestTimeline::new(None, "req-1", 1_000, None);
        timeline.set_prompt_tokens(37);
        assert!(timeline.mark_enqueued(1_100));
        assert!(!timeline.mark_enqueued(1_200));
        assert!(timeline.mark_first_scheduled(1_400));
        assert!(!timeline.mark_first_scheduled(1_500));
        assert!(timeline.mark_first_token(1_650));
        assert!(!timeline.mark_first_token(1_700));
        assert!(timeline.mark_done(2_000));
        assert!(!timeline.mark_done(2_100));
        timeline.mark_phase_at("prefix_verify_start_ns", 900);
        timeline.mark_phase_at("prefix_verify_start_ns", 950);
        timeline.mark_phase_value("armor_verdict", serde_json::json!("allow"));
        let snap = timeline.snapshot();
        assert_eq!(snap.arrival_ns, 1_000);
        assert_eq!(snap.enqueued_ns, 1_100);
        assert_eq!(snap.first_scheduled_ns, 1_400);
        assert_eq!(snap.first_token_ns, 1_650);
        assert_eq!(snap.done_ns, 2_000);
        assert_eq!(snap.eof_ns, 0);
        assert_eq!(snap.queue_wait_ns, 300);
        assert_eq!(snap.queued_ttft_ns, 650);
        assert_eq!(snap.prefill_wait_ns, 250);
        let extras = timeline.extras();
        assert_eq!(extras["queue_wait_ns"], 300);
        assert_eq!(extras["queued_ttft_ns"], 650);
        assert_eq!(extras["prefill_wait_ns"], 250);
        assert_eq!(extras["enqueue_to_first_token_ns"], 550);
        assert_eq!(extras["prefix_verify_start_ns"], 900);
        assert_eq!(extras["armor_verdict"], "allow");
        assert_eq!(timeline.phase_ns("prefix_verify_start_ns"), Some(900));
    }

    #[test]
    fn timeline_marks_are_zero_until_observed() {
        let timeline = RequestTimeline::new(None, "req-2", 500, None);
        let snap = timeline.snapshot();
        assert_eq!(snap.arrival_ns, 500);
        assert_eq!(snap.enqueued_ns, 0);
        assert_eq!(snap.queue_wait_ns, 0);
        assert_eq!(snap.queued_ttft_ns, 0);
        assert_eq!(snap.prefill_wait_ns, 0);
    }

    #[test]
    fn delivery_trace_writes_canonical_events_for_analyzer() {
        let path = std::env::temp_dir().join(format!(
            "halomesh-delivery-trace-test-{}-{}.jsonl",
            std::process::id(),
            monotonic_now_ns()
        ));
        let path_str = path.to_str().expect("utf8 path").to_owned();
        let sink = DeliveryTraceSink::spawn(
            &path_str,
            "run-test",
            Some("max8"),
            "unknown",
            false,
            Some(1),
        )
        .expect("spawn");
        let timeline =
            RequestTimeline::new(Some(sink.clone()), "req-9", 1_000, Some("max8".to_owned()));
        timeline.set_prompt_tokens(83);
        timeline.mark_phase_at("prefix_verify_start_ns", 900);
        timeline.mark_phase_at("prefix_verify_end_ns", 950);
        assert!(timeline.mark_enqueued(1_000));
        assert!(timeline.mark_first_scheduled(1_300));
        timeline.record_token(123, 0, 1_500);
        timeline.record_token(124, 1, 1_800);
        timeline.mark_phase_at("armor_verdict_ns", 1_900);
        timeline.mark_phase_value("armor_verdict", serde_json::json!("allow"));
        assert!(timeline.mark_done(2_000));
        timeline.finish_stream(2, "stop", 2_100);
        timeline.finish_stream(2, "stop", 2_200);
        sink.flush();

        let text = std::fs::read_to_string(&path).expect("read trace");
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("json line"))
            .collect();
        assert_eq!(
            lines.len(),
            5,
            "run_start + stream_start + 2 tokens + stream_end"
        );
        assert_eq!(lines[0]["schema"], "delivery-trace/1");
        assert_eq!(lines[0]["type"], "run_start");
        assert_eq!(lines[0]["controls"]["suffix_store"]["state"], "unknown");
        assert_eq!(lines[0]["controls"]["raw_token_ids"], false);
        assert_eq!(lines[1]["type"], "stream_start");
        assert_eq!(lines[1]["stream_id"], "req-9");
        assert_eq!(lines[1]["arrival_ns"], 1_000);
        assert_eq!(lines[1]["enqueued_ns"], 1_000);
        assert_eq!(lines[1]["prompt_tokens"], 83);
        assert_eq!(lines[1]["meta"]["prefix_verify_start_ns"], 900);
        assert_eq!(lines[2]["type"], "token");
        assert_eq!(lines[2]["t_ns"], 1_500);
        assert_eq!(lines[2]["committed"], true);
        assert_eq!(lines[2]["index"], 0);
        assert!(
            lines[2].get("token_id").is_none(),
            "default timing trace must omit raw token IDs"
        );
        assert_eq!(lines[3]["t_ns"], 1_800);
        assert!(lines[3].get("token_id").is_none());
        assert_eq!(lines[4]["type"], "stream_end");
        assert_eq!(lines[4]["done_ns"], 2_000);
        assert_eq!(lines[4]["eof_ns"], 2_100);
        assert_eq!(lines[4]["completion_tokens"], 2);
        assert_eq!(lines[4]["finish_reason"], "stop");
        assert_eq!(lines[4]["first_scheduled_ns"], 1_300);
        assert_eq!(lines[4]["first_token_ns"], 1_500);
        assert_eq!(lines[4]["queue_wait_ns"], 300);
        assert_eq!(lines[4]["queued_ttft_ns"], 500);
        assert_eq!(lines[4]["prefill_wait_ns"], 200);
        assert_eq!(lines[4]["extras"]["armor_verdict"], "allow");
        assert_eq!(lines[4]["extras"]["armor_verdict_ns"], 1_900);
        assert_eq!(lines[4]["dropped_events"], 0);
        let mode = std::os::unix::fs::PermissionsExt::mode(
            &std::fs::metadata(&path).expect("meta").permissions(),
        );
        assert_eq!(mode & 0o777, 0o600, "trace file must be private 0600");
        sink.shutdown();
        sink.shutdown();
        let text = std::fs::read_to_string(&path).expect("read trace");
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("json line"))
            .collect();
        assert_eq!(lines.len(), 6, "shutdown appends one run_end");
        assert_eq!(lines[5]["type"], "run_end");
        assert_eq!(lines[5]["run_id"], "run-test");
        assert_eq!(lines[5]["dropped_events"], 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn delivery_trace_drops_unstarted_requests_without_polluting_streams() {
        let path = std::env::temp_dir().join(format!(
            "halomesh-delivery-trace-drop-test-{}-{}.jsonl",
            std::process::id(),
            monotonic_now_ns()
        ));
        let path_str = path.to_str().expect("utf8 path").to_owned();
        let sink = DeliveryTraceSink::spawn(&path_str, "run-drop", None, "unknown", false, Some(1))
            .expect("spawn");
        {
            let timeline = RequestTimeline::new(Some(sink.clone()), "rejected", 1_000, None);
            timeline.mark_phase_at("prefix_verify_start_ns", 900);
        }
        sink.flush();
        let text = std::fs::read_to_string(&path).expect("read trace");
        assert_eq!(text.lines().count(), 1, "only run_start is written");
        sink.shutdown();
        let text = std::fs::read_to_string(&path).expect("read trace");
        assert_eq!(
            text.lines().count(),
            2,
            "run_start + run_end after shutdown"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn delivery_trace_raw_token_ids_require_explicit_opt_in_and_new_file() {
        let path = std::env::temp_dir().join(format!(
            "halomesh-delivery-trace-raw-test-{}-{}.jsonl",
            std::process::id(),
            monotonic_now_ns()
        ));
        let path_str = path.to_str().expect("utf8 path").to_owned();
        let sink = DeliveryTraceSink::spawn(&path_str, "run-raw", None, "unknown", true, Some(1))
            .expect("spawn raw");
        let timeline = RequestTimeline::new(Some(sink.clone()), "req-raw", 1_000, None);
        timeline.record_token(321, 0, 1_500);
        timeline.finish_stream(1, "stop", 1_600);
        sink.shutdown();
        let text = std::fs::read_to_string(&path).expect("read trace");
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("json line"))
            .collect();
        assert_eq!(lines[0]["controls"]["raw_token_ids"], true);
        assert_eq!(lines[0]["controls"]["token_ids"], "raw");
        let token = lines
            .iter()
            .find(|line| line["type"] == "token")
            .expect("token event");
        assert_eq!(token["token_id"], 321);
        assert_eq!(token["index"], 0);
        let mode = std::os::unix::fs::PermissionsExt::mode(
            &std::fs::metadata(&path).expect("meta").permissions(),
        );
        assert_eq!(mode & 0o777, 0o600);

        // A pre-existing path must be rejected rather than truncated.
        let err = DeliveryTraceSink::spawn(&path_str, "run-raw-2", None, "unknown", true, Some(1))
            .expect_err("existing trace path must be rejected");
        assert!(err.contains("create delivery trace"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    #[derive(Default)]
    struct StallGate {
        stalled: AtomicBool,
        released: (Mutex<bool>, std::sync::Condvar),
    }

    impl StallGate {
        fn stall(&self) {
            self.stalled.store(true, Ordering::Release);
        }

        fn release(&self) {
            let (lock, cv) = &self.released;
            let mut guard = lock.lock().unwrap_or_else(|err| err.into_inner());
            *guard = true;
            cv.notify_all();
        }

        fn wait_if_stalled(&self) {
            if !self.stalled.load(Ordering::Acquire) {
                return;
            }
            let (lock, cv) = &self.released;
            let mut guard = lock.lock().unwrap_or_else(|err| err.into_inner());
            while !*guard {
                guard = cv.wait(guard).unwrap_or_else(|err| err.into_inner());
            }
        }
    }

    struct StallingWriter {
        gate: Arc<StallGate>,
    }

    impl Write for StallingWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.gate.wait_if_stalled();
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.gate.wait_if_stalled();
            Ok(())
        }
    }

    impl TraceFile for StallingWriter {
        fn sync_all(&self) -> std::io::Result<()> {
            self.gate.wait_if_stalled();
            Ok(())
        }
    }

    #[test]
    fn stalled_writer_blocks_shutdown_but_not_forced_exit_watchdog() {
        let gate = Arc::new(StallGate::default());
        let writer = StallingWriter { gate: gate.clone() };
        let path = std::env::temp_dir().join(format!(
            "halomesh-delivery-trace-stall-test-{}-{}.jsonl",
            std::process::id(),
            monotonic_now_ns()
        ));
        let path_str = path.to_str().expect("utf8 path").to_owned();
        let sink = DeliveryTraceSink::spawn_with_writer(
            std::io::BufWriter::new(writer),
            &path_str,
            "run-stall",
            None,
            "unknown",
            false,
            Some(1),
        )
        .expect("spawn stalled sink");
        gate.stall();
        let timeline = RequestTimeline::new(Some(sink.clone()), "req-stall", 1_000, None);
        timeline.record_token(7, 0, 1_500);
        timeline.finish_stream(1, "stop", 1_600);
        std::thread::sleep(Duration::from_millis(50));
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let sink_bg = sink.clone();
        let shutdown = std::thread::spawn(move || {
            sink_bg.shutdown();
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(Duration::from_millis(150)).is_err(),
            "shutdown must block while the trace writer is stalled"
        );
        let (exit_tx, exit_rx) = std::sync::mpsc::channel();
        spawn_forced_exit_watchdog(Duration::from_millis(20), move || {
            let _ = exit_tx.send(());
        });
        exit_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("forced-exit watchdog must fire while the writer is stalled");
        gate.release();
        shutdown.join().expect("shutdown thread");
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("shutdown completes after the writer is released");
        let _ = std::fs::remove_file(&path);
    }
}
