//! MIT-licensed Unix-socket client for the isolated HaloMesh TinyASR worker.
//!
//! Keeps `control-plane` completely free of GPL dependencies while supporting
//! full-duplex native streaming (`Session`) and chunked long-audio file
//! transcription (`Transcription`) over a private local Unix domain socket
//! (`HMA1` binary framing, zero temp-file staging, zero global serialization lock).

use std::future::Future;
use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bytes::Bytes;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::UnixStream as AsyncUnixStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

pub const DEFAULT_MAX_AUDIO_BODY_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_MAX_AUDIO_INFLIGHT_BYTES: usize = 512 * 1024 * 1024;
pub const DEFAULT_MAX_AUDIO_TEXT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_IPC_FRAME_BYTES: usize = 4 * 1024 * 1024;
const EXPECTED_PROTOCOL_VERSION: u64 = 1;
const READY_PROBE_TIMEOUT: Duration = Duration::from_millis(250);
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
const CHANNEL_CAPACITY: usize = 32;

const TAG_PING: u8 = 0x01;
const TAG_START: u8 = 0x02;
const TAG_AUDIO: u8 = 0x03;
const TAG_FINISH: u8 = 0x04;

const TAG_PONG: u8 = 0x81;
const TAG_READY: u8 = 0x82;
const TAG_EVENT: u8 = 0x83;
const TAG_DONE: u8 = 0x84;
const TAG_ERROR: u8 = 0x8F;

/// Aborts a spawned Tokio task immediately when dropped, ensuring disconnected
/// clients cannot leave orphaned background IPC pumps or upload feeders running.
pub struct AbortOnDrop(pub JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Owns the background reader/writer pump tasks for an active `AudioStreamSession`.
pub struct StreamTaskGuard {
    _handles: Vec<AbortOnDrop>,
}

impl StreamTaskGuard {
    pub fn empty() -> Self {
        Self {
            _handles: Vec::new(),
        }
    }

    fn new(writer: JoinHandle<()>, reader: JoinHandle<()>) -> Self {
        Self {
            _handles: vec![AbortOnDrop(writer), AbortOnDrop(reader)],
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioResult {
    pub text: String,
    pub language: Option<String>,
    pub duration_ms: Option<u64>,
    pub segments: Vec<Value>,
}

impl AudioResult {
    pub fn from_text(text: String) -> Self {
        Self {
            text,
            language: None,
            duration_ms: None,
            segments: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    Unavailable,
    BadRequest(String),
    TooLarge(String),
    Unsupported(String),
    Failed(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioStreamMode {
    Live,
    File,
}

impl AudioStreamMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::File => "file",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioInputFormat {
    Pcm16Le,
    F32Le,
    Wav,
}

impl AudioInputFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16Le => "pcm16le",
            Self::F32Le => "f32le",
            Self::Wav => "wav",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("pcm16le")
            || trimmed.eq_ignore_ascii_case("pcm16")
            || trimmed.eq_ignore_ascii_case("pcm")
        {
            Ok(Self::Pcm16Le)
        } else if trimmed.eq_ignore_ascii_case("f32le")
            || trimmed.eq_ignore_ascii_case("f32")
            || trimmed.eq_ignore_ascii_case("float32")
        {
            Ok(Self::F32Le)
        } else if trimmed.eq_ignore_ascii_case("wav") {
            Ok(Self::Wav)
        } else if trimmed.len() <= 32 {
            Err(format!(
                "unsupported audio format '{trimmed}' (expected wav, pcm16le, or f32le)"
            ))
        } else {
            Err("unsupported audio format (expected wav, pcm16le, or f32le)".to_owned())
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioStreamConfig {
    pub mode: AudioStreamMode,
    pub format: AudioInputFormat,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: Option<String>,
    pub beam: Option<usize>,
    pub low_cpu: bool,
    pub prompt: Option<String>,
}

impl Default for AudioStreamConfig {
    fn default() -> Self {
        Self {
            mode: AudioStreamMode::Live,
            format: AudioInputFormat::Pcm16Le,
            sample_rate: 16_000,
            channels: 1,
            language: None,
            beam: None,
            low_cpu: false,
            prompt: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioTranscribeRequest {
    pub user_id: u32,
    pub model: String,
    pub filename: String,
    pub bytes: Bytes,
    pub format: AudioInputFormat,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: Option<String>,
    pub beam: Option<usize>,
    pub prompt: Option<String>,
    pub max_text_bytes: usize,
    pub include_segments: bool,
}

pub enum AudioStreamInput {
    Audio(Bytes),
    Finish,
    /// Same as `Finish`, keeping an arbitrary RAII guard (such as an upload memory
    /// lease) alive until every preceding `Audio` slice has been written and dropped.
    FinishWithGuard(Box<dyn std::any::Any + Send>),
}

#[derive(Debug, Clone)]
pub enum AudioStreamOutput {
    /// Raw JSON text frame ready to forward to WebSocket clients with zero re-encoding.
    Json(String),
    /// Parsed commit segment metadata for SSE / batch accumulation.
    Commit {
        text: String,
        leading_join: bool,
        raw_json: String,
        words: Value,
    },
    Replace {
        text: String,
        raw_json: String,
        words: Value,
    },
    Done {
        language: Option<String>,
        audio_ms: Option<u64>,
        raw_json: String,
    },
    Error(AudioError),
}

pub struct AudioStreamSession {
    pub tx: mpsc::Sender<AudioStreamInput>,
    pub rx: mpsc::Receiver<AudioStreamOutput>,
    pub initial_ready_json: String,
    pub guard: StreamTaskGuard,
}

pub type AudioFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait AudioBackend: Send + Sync {
    fn transcribe(
        &self,
        user_id: u32,
        model: &str,
        filename: &str,
        bytes: &[u8],
    ) -> Result<AudioResult, AudioError>;

    /// Async transcription entry point. Live Unix-socket backends override this
    /// so large audio uploads stream directly over async I/O without blocking
    /// Tokio worker threads or touching `memfd`.
    fn transcribe_async<'a>(
        &'a self,
        req: AudioTranscribeRequest,
    ) -> AudioFuture<'a, Result<AudioResult, AudioError>>
    where
        Self: 'static,
    {
        Box::pin(async move { self.transcribe(req.user_id, &req.model, &req.filename, &req.bytes) })
    }

    /// Whether `transcribe_async` runs natively on Tokio without blocking.
    fn is_async_native(&self) -> bool {
        false
    }

    /// Open a full-duplex native streaming session (`live` or `file` mode).
    fn open_stream<'a>(
        &'a self,
        _config: AudioStreamConfig,
    ) -> AudioFuture<'a, Result<AudioStreamSession, AudioError>> {
        Box::pin(async {
            Err(AudioError::Unsupported(
                "audio backend does not support native streaming".to_owned(),
            ))
        })
    }

    /// Whether an audio backend is configured to accept requests (used by HTTP
    /// endpoints so a transient worker restart never permanently latches 503).
    fn is_configured(&self) -> bool {
        self.is_available()
    }

    /// Synchronous health observation hint.
    fn is_available(&self) -> bool {
        true
    }

    /// Live async readiness probe used by `/ready` to reflect current worker
    /// connectivity accurately across stops and restarts.
    fn check_ready<'a>(&'a self) -> AudioFuture<'a, bool> {
        let ok = self.is_available();
        Box::pin(async move { ok })
    }
}

/// Fail-closed audio backend when no TinyASR worker socket is configured.
pub struct UnavailableAudio;

impl AudioBackend for UnavailableAudio {
    fn transcribe(
        &self,
        _user_id: u32,
        _model: &str,
        _filename: &str,
        _bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        Err(AudioError::Unavailable)
    }

    fn open_stream<'a>(
        &'a self,
        _config: AudioStreamConfig,
    ) -> AudioFuture<'a, Result<AudioStreamSession, AudioError>> {
        Box::pin(async { Err(AudioError::Unavailable) })
    }

    fn is_configured(&self) -> bool {
        false
    }

    fn is_available(&self) -> bool {
        false
    }
}

#[derive(Clone, Debug)]
pub struct UnixAudioConfig {
    pub socket_path: PathBuf,
    pub connect_timeout: Duration,
    pub max_text_bytes: usize,
}

impl UnixAudioConfig {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            connect_timeout: Duration::from_secs(5),
            max_text_bytes: DEFAULT_MAX_AUDIO_TEXT_BYTES,
        }
    }
}

#[derive(Serialize)]
struct WireStart<'a> {
    mode: &'static str,
    format: &'static str,
    sample_rate: u32,
    channels: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    beam: Option<usize>,
    low_cpu: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt: Option<&'a str>,
}

/// Full-duplex async Unix-socket client for `halomesh-audio-tinyasr`.
pub struct UnixAudioBackend {
    socket_path: PathBuf,
    connect_timeout: Duration,
    max_text_bytes: usize,
    healthy: Arc<AtomicBool>,
}

impl UnixAudioBackend {
    /// Validate the socket and verify the TinyASR worker answers `PING` with
    /// matching protocol version before accepting traffic.
    pub fn open(config: &UnixAudioConfig) -> Result<Self, String> {
        if config.socket_path.as_os_str().is_empty() {
            return Err("audio Unix socket path must not be empty".to_owned());
        }
        probe_sync(&config.socket_path, config.connect_timeout)?;
        Ok(Self {
            socket_path: config.socket_path.clone(),
            connect_timeout: config.connect_timeout,
            max_text_bytes: config.max_text_bytes.max(1024),
            healthy: Arc::new(AtomicBool::new(true)),
        })
    }

    /// Async variant of [`Self::open`] that probes the worker without blocking
    /// a Tokio runtime thread.
    pub async fn open_async(config: &UnixAudioConfig) -> Result<Self, String> {
        if config.socket_path.as_os_str().is_empty() {
            return Err("audio Unix socket path must not be empty".to_owned());
        }
        probe_async(&config.socket_path, config.connect_timeout).await?;
        Ok(Self {
            socket_path: config.socket_path.clone(),
            connect_timeout: config.connect_timeout,
            max_text_bytes: config.max_text_bytes.max(1024),
            healthy: Arc::new(AtomicBool::new(true)),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }
}

fn validate_pong_payload(body: &[u8]) -> Result<(), String> {
    let val: Value = serde_json::from_slice(body)
        .map_err(|_| "TinyASR worker PONG response is not valid JSON".to_owned())?;
    let ver = val
        .get("version")
        .and_then(Value::as_u64)
        .ok_or_else(|| "TinyASR worker PONG missing protocol version".to_owned())?;
    if ver != EXPECTED_PROTOCOL_VERSION {
        return Err(format!(
            "TinyASR worker protocol version mismatch: expected {EXPECTED_PROTOCOL_VERSION}, got {ver}"
        ));
    }
    Ok(())
}

async fn probe_async(path: &Path, timeout: Duration) -> Result<(), String> {
    let mut stream = tokio::time::timeout(timeout, AsyncUnixStream::connect(path))
        .await
        .map_err(|_| {
            format!(
                "timed out connecting to TinyASR worker at {}",
                path.display()
            )
        })?
        .map_err(|err| {
            format!(
                "cannot connect to TinyASR worker at {}: {err}",
                path.display()
            )
        })?;
    tokio::time::timeout(timeout, write_frame_async(&mut stream, TAG_PING, &[]))
        .await
        .map_err(|_| "TinyASR worker PING write timed out".to_owned())?
        .map_err(|err| format!("TinyASR worker PING write failed: {err}"))?;
    let mut buf = Vec::with_capacity(256);
    let tag = tokio::time::timeout(timeout, read_frame_async(&mut stream, &mut buf))
        .await
        .map_err(|_| "TinyASR worker PING read timed out".to_owned())?
        .map_err(|err| format!("TinyASR worker PING read failed: {err}"))?
        .ok_or_else(|| "TinyASR worker closed during PING".to_owned())?;
    if tag != TAG_PONG {
        return Err(format!(
            "TinyASR worker returned unexpected handshake tag 0x{tag:02x}"
        ));
    }
    validate_pong_payload(&buf)
}

fn probe_sync(path: &Path, timeout: Duration) -> Result<(), String> {
    let mut stream = StdUnixStream::connect(path).map_err(|err| {
        format!(
            "cannot connect to TinyASR worker at {}: {err}",
            path.display()
        )
    })?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let header = [TAG_PING, 0, 0, 0, 0];
    stream
        .write_all(&header)
        .map_err(|err| format!("TinyASR worker PING write failed: {err}"))?;
    let mut resp_hdr = [0u8; 5];
    stream
        .read_exact(&mut resp_hdr)
        .map_err(|err| format!("TinyASR worker PING read failed: {err}"))?;
    let tag = resp_hdr[0];
    let len = u32::from_le_bytes([resp_hdr[1], resp_hdr[2], resp_hdr[3], resp_hdr[4]]) as usize;
    if len > MAX_IPC_FRAME_BYTES {
        return Err("TinyASR worker PING response exceeded frame limit".to_owned());
    }
    let mut body = vec![0u8; len];
    if len > 0 {
        stream
            .read_exact(&mut body)
            .map_err(|err| format!("TinyASR worker PING body read failed: {err}"))?;
    }
    if tag != TAG_PONG {
        return Err(format!(
            "TinyASR worker returned unexpected handshake tag 0x{tag:02x}"
        ));
    }
    validate_pong_payload(&body)
}

async fn write_frame_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    tag: u8,
    payload: &[u8],
) -> io::Result<()> {
    if payload.len() > MAX_IPC_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "audio IPC frame exceeds size cap",
        ));
    }
    let len = (payload.len() as u32).to_le_bytes();
    let header = [tag, len[0], len[1], len[2], len[3]];
    writer.write_all(&header).await?;
    if !payload.is_empty() {
        writer.write_all(payload).await?;
    }
    Ok(())
}

async fn read_frame_async<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> io::Result<Option<u8>> {
    let mut header = [0u8; 5];
    let mut got = 0usize;
    while got < header.len() {
        let n = reader.read(&mut header[got..]).await?;
        if n == 0 {
            if got == 0 {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated audio worker frame header",
            ));
        }
        got += n;
    }
    let tag = header[0];
    let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]) as usize;
    if len > MAX_IPC_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "audio worker frame exceeds size cap",
        ));
    }
    buf.resize(len, 0);
    if len > 0 {
        reader.read_exact(buf).await?;
    }
    Ok(Some(tag))
}

fn parse_worker_error(bytes: &[u8]) -> AudioError {
    let Ok(val) = serde_json::from_slice::<Value>(bytes) else {
        return AudioError::Failed("audio worker returned malformed error frame".to_owned());
    };
    let code = val
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("internal");
    let msg = val
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("audio worker error")
        .to_owned();
    match code {
        "bad_request" => AudioError::BadRequest(msg),
        "unavailable" => AudioError::Unavailable,
        _ => AudioError::Failed(msg),
    }
}

fn validate_ready_frame(raw_json: String) -> Result<String, AudioError> {
    let val: Value = serde_json::from_str(&raw_json).map_err(|_| {
        AudioError::Failed("audio worker READY frame was not valid JSON".to_owned())
    })?;
    if val.get("type").and_then(Value::as_str) != Some("ready") {
        return Err(AudioError::Failed(
            "audio worker READY frame had unexpected type".to_owned(),
        ));
    }
    let version = val
        .get("version")
        .and_then(Value::as_u64)
        .ok_or_else(|| AudioError::Failed("audio worker READY frame missing version".to_owned()))?;
    if version != EXPECTED_PROTOCOL_VERSION {
        return Err(AudioError::Failed(format!(
            "audio worker READY protocol version mismatch: expected {EXPECTED_PROTOCOL_VERSION}, got {version}"
        )));
    }
    if val.get("language").and_then(Value::as_str).is_none()
        || val.get("chunk_ms").and_then(Value::as_u64).is_none()
    {
        return Err(AudioError::Failed(
            "audio worker READY frame missing language or chunk_ms".to_owned(),
        ));
    }
    Ok(raw_json)
}

fn parse_done_frame(raw_json: String) -> Result<AudioStreamOutput, AudioError> {
    let parsed: Value = serde_json::from_str(&raw_json).map_err(|_| {
        AudioError::Failed("audio worker emitted malformed JSON DONE frame".to_owned())
    })?;
    if parsed.get("type").and_then(Value::as_str) != Some("done") {
        return Err(AudioError::Failed(
            "audio worker DONE frame missing type 'done'".to_owned(),
        ));
    }
    let language = parsed
        .get("language")
        .and_then(Value::as_str)
        .ok_or_else(|| AudioError::Failed("audio worker DONE frame missing language".to_owned()))?
        .to_owned();
    let audio_ms = parsed
        .get("audio_ms")
        .and_then(Value::as_u64)
        .ok_or_else(|| AudioError::Failed("audio worker DONE frame missing audio_ms".to_owned()))?;
    if parsed
        .get("committed_segments")
        .and_then(Value::as_u64)
        .is_none()
    {
        return Err(AudioError::Failed(
            "audio worker DONE frame missing committed_segments".to_owned(),
        ));
    }
    Ok(AudioStreamOutput::Done {
        language: (!language.is_empty()).then_some(language),
        audio_ms: Some(audio_ms),
        raw_json,
    })
}

fn classify_event_frame(raw_json: String) -> Result<AudioStreamOutput, AudioError> {
    let val: Value = serde_json::from_str(&raw_json)
        .map_err(|_| AudioError::Failed("audio worker emitted malformed JSON event".to_owned()))?;
    let kind = val
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| AudioError::Failed("audio worker event missing 'type' field".to_owned()))?;
    match kind {
        "commit" => {
            let text = val
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    AudioError::Failed("audio worker commit event missing 'text'".to_owned())
                })?
                .to_owned();
            let words = val.get("words").cloned().unwrap_or_else(|| json!([]));
            let leading_join = val
                .get("join")
                .and_then(Value::as_bool)
                .or_else(|| {
                    words
                        .as_array()
                        .and_then(|arr| arr.first())
                        .and_then(|w| w.get("join"))
                        .and_then(Value::as_bool)
                })
                .unwrap_or(false);
            Ok(AudioStreamOutput::Commit {
                text,
                leading_join,
                raw_json,
                words,
            })
        }
        "replace" => {
            let text = val
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    AudioError::Failed("audio worker replace event missing 'text'".to_owned())
                })?
                .to_owned();
            let words = val.get("words").cloned().unwrap_or_else(|| json!([]));
            Ok(AudioStreamOutput::Replace {
                text,
                raw_json,
                words,
            })
        }
        "partial" | "eou" => Ok(AudioStreamOutput::Json(raw_json)),
        other => Err(AudioError::Failed(format!(
            "audio worker emitted unknown event type '{other}'"
        ))),
    }
}

impl UnixAudioBackend {
    async fn connect_and_start(
        &self,
        config: AudioStreamConfig,
    ) -> Result<AudioStreamSession, AudioError> {
        let connect = tokio::time::timeout(
            self.connect_timeout,
            AsyncUnixStream::connect(&self.socket_path),
        )
        .await;
        let mut stream = match connect {
            Ok(Ok(stream)) => {
                self.healthy.store(true, Ordering::Relaxed);
                stream
            }
            Ok(Err(_)) | Err(_) => {
                self.healthy.store(false, Ordering::Relaxed);
                return Err(AudioError::Unavailable);
            }
        };

        let wire_start = WireStart {
            mode: config.mode.as_str(),
            format: config.format.as_str(),
            sample_rate: config.sample_rate,
            channels: config.channels,
            language: config.language.as_deref(),
            beam: config.beam,
            low_cpu: config.low_cpu,
            prompt: config.prompt.as_deref(),
        };
        let payload = serde_json::to_vec(&wire_start)
            .map_err(|err| AudioError::Failed(format!("failed to encode audio start: {err}")))?;

        write_frame_async(&mut stream, TAG_START, &payload)
            .await
            .map_err(|_| {
                self.healthy.store(false, Ordering::Relaxed);
                AudioError::Unavailable
            })?;

        let mut buf = Vec::with_capacity(4096);
        let first_tag = match tokio::time::timeout(
            self.connect_timeout,
            read_frame_async(&mut stream, &mut buf),
        )
        .await
        {
            Ok(Ok(Some(tag))) => tag,
            Ok(Ok(None)) => {
                self.healthy.store(false, Ordering::Relaxed);
                return Err(AudioError::Unavailable);
            }
            Ok(Err(err)) => {
                return Err(AudioError::Failed(format!(
                    "audio worker handshake failed: {err}"
                )));
            }
            Err(_) => return Err(AudioError::Unavailable),
        };

        if first_tag == TAG_ERROR {
            return Err(parse_worker_error(&buf));
        }
        if first_tag != TAG_READY {
            return Err(AudioError::Failed(format!(
                "unexpected handshake frame tag 0x{first_tag:02x}"
            )));
        }
        let initial_ready_raw = String::from_utf8(buf.clone())
            .map_err(|_| AudioError::Failed("audio worker READY frame was not UTF-8".to_owned()))?;
        let initial_ready_json = validate_ready_frame(initial_ready_raw)?;

        let (mut read_half, mut write_half) = stream.into_split();
        let (in_tx, mut in_rx) = mpsc::channel::<AudioStreamInput>(CHANNEL_CAPACITY);
        let (out_tx, out_rx) = mpsc::channel::<AudioStreamOutput>(CHANNEL_CAPACITY);

        let writer_handle = tokio::spawn(async move {
            while let Some(msg) = in_rx.recv().await {
                match msg {
                    AudioStreamInput::Audio(bytes) => {
                        for chunk in bytes.chunks(MAX_IPC_FRAME_BYTES) {
                            if write_frame_async(&mut write_half, TAG_AUDIO, chunk)
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                    AudioStreamInput::Finish => {
                        let _ = write_frame_async(&mut write_half, TAG_FINISH, &[]).await;
                        let _ = write_half.shutdown().await;
                        return;
                    }
                    AudioStreamInput::FinishWithGuard(guard) => {
                        let _ = write_frame_async(&mut write_half, TAG_FINISH, &[]).await;
                        let _ = write_half.shutdown().await;
                        drop(guard);
                        return;
                    }
                }
            }
            let _ = write_half.shutdown().await;
        });

        let healthy = Arc::clone(&self.healthy);
        let reader_handle = tokio::spawn(async move {
            let mut rbuf = Vec::with_capacity(16 * 1024);
            loop {
                match read_frame_async(&mut read_half, &mut rbuf).await {
                    Ok(Some(TAG_READY)) => {
                        let Ok(text) = String::from_utf8(rbuf.clone()) else {
                            let _ = out_tx
                                .send(AudioStreamOutput::Error(AudioError::Failed(
                                    "audio worker emitted non-UTF-8 READY frame".to_owned(),
                                )))
                                .await;
                            return;
                        };
                        match validate_ready_frame(text) {
                            Ok(ready_json) => {
                                if out_tx
                                    .send(AudioStreamOutput::Json(ready_json))
                                    .await
                                    .is_err()
                                {
                                    return;
                                }
                            }
                            Err(err) => {
                                let _ = out_tx.send(AudioStreamOutput::Error(err)).await;
                                return;
                            }
                        }
                    }
                    Ok(Some(TAG_EVENT)) => {
                        let Ok(text) = String::from_utf8(rbuf.clone()) else {
                            let _ = out_tx
                                .send(AudioStreamOutput::Error(AudioError::Failed(
                                    "audio worker emitted non-UTF-8 event".to_owned(),
                                )))
                                .await;
                            return;
                        };
                        match classify_event_frame(text) {
                            Ok(ev) => {
                                if out_tx.send(ev).await.is_err() {
                                    return;
                                }
                            }
                            Err(err) => {
                                let _ = out_tx.send(AudioStreamOutput::Error(err)).await;
                                return;
                            }
                        }
                    }
                    Ok(Some(TAG_DONE)) => {
                        let Ok(raw_json) = String::from_utf8(rbuf.clone()) else {
                            let _ = out_tx
                                .send(AudioStreamOutput::Error(AudioError::Failed(
                                    "audio worker emitted non-UTF-8 DONE frame".to_owned(),
                                )))
                                .await;
                            return;
                        };
                        match parse_done_frame(raw_json) {
                            Ok(done) => {
                                let _ = out_tx.send(done).await;
                            }
                            Err(err) => {
                                let _ = out_tx.send(AudioStreamOutput::Error(err)).await;
                            }
                        }
                        return;
                    }
                    Ok(Some(TAG_ERROR)) => {
                        let err = parse_worker_error(&rbuf);
                        if matches!(err, AudioError::Unavailable) {
                            healthy.store(false, Ordering::Relaxed);
                        }
                        let _ = out_tx.send(AudioStreamOutput::Error(err)).await;
                        return;
                    }
                    Ok(Some(_)) => {
                        let _ = out_tx
                            .send(AudioStreamOutput::Error(AudioError::Failed(
                                "unexpected frame from audio worker".to_owned(),
                            )))
                            .await;
                        return;
                    }
                    Ok(None) => {
                        // Reaching EOF before `TAG_DONE` always indicates abnormal worker termination.
                        healthy.store(false, Ordering::Relaxed);
                        let _ = out_tx
                            .send(AudioStreamOutput::Error(AudioError::Failed(
                                "audio worker disconnected before completing stream".to_owned(),
                            )))
                            .await;
                        return;
                    }
                    Err(err) => {
                        healthy.store(false, Ordering::Relaxed);
                        let _ = out_tx
                            .send(AudioStreamOutput::Error(AudioError::Failed(format!(
                                "audio worker read error: {err}"
                            ))))
                            .await;
                        return;
                    }
                }
            }
        });

        Ok(AudioStreamSession {
            tx: in_tx,
            rx: out_rx,
            initial_ready_json,
            guard: StreamTaskGuard::new(writer_handle, reader_handle),
        })
    }
}

pub fn append_segment_text(
    dst: &mut String,
    segment: &str,
    leading_join: bool,
    max_bytes: usize,
) -> Result<(), AudioError> {
    if segment.is_empty() {
        return Ok(());
    }
    let needs_space = !leading_join
        && !dst.is_empty()
        && !dst.ends_with(|c: char| c.is_whitespace())
        && !segment.starts_with(|c: char| c.is_whitespace());
    let add_len = segment.len() + usize::from(needs_space);
    if dst.len().saturating_add(add_len) > max_bytes {
        return Err(AudioError::TooLarge(format!(
            "transcript exceeds configured limit of {max_bytes} bytes; use WebSocket streaming (/v1/audio/transcriptions/stream) or raise HALOMESH_AUDIO_MAX_TEXT_BYTES"
        )));
    }
    if needs_space {
        dst.push(' ');
    }
    dst.push_str(segment);
    Ok(())
}

impl AudioBackend for UnixAudioBackend {
    fn transcribe(
        &self,
        _user_id: u32,
        _model: &str,
        _filename: &str,
        _bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        Err(AudioError::Unsupported(
            "UnixAudioBackend runs natively via transcribe_async".to_owned(),
        ))
    }

    fn is_async_native(&self) -> bool {
        true
    }

    fn transcribe_async<'a>(
        &'a self,
        req: AudioTranscribeRequest,
    ) -> AudioFuture<'a, Result<AudioResult, AudioError>> {
        Box::pin(async move {
            if req.bytes.is_empty() {
                return Err(AudioError::BadRequest("audio upload is empty".to_owned()));
            }
            let max_text = req.max_text_bytes.min(self.max_text_bytes).max(1024);
            let include_segments = req.include_segments;
            let mut session = self
                .connect_and_start(AudioStreamConfig {
                    mode: AudioStreamMode::File,
                    format: req.format,
                    sample_rate: req.sample_rate,
                    channels: req.channels,
                    language: req.language,
                    beam: req.beam,
                    low_cpu: false,
                    prompt: req.prompt,
                })
                .await?;

            // Guard aborts the feeder immediately if this future is cancelled or returns early.
            let tx = session.tx;
            let bytes = req.bytes;
            let _feeder = AbortOnDrop(tokio::spawn(async move {
                let mut offset = 0usize;
                while offset < bytes.len() {
                    let end = (offset + STREAM_CHUNK_BYTES).min(bytes.len());
                    if tx
                        .send(AudioStreamInput::Audio(bytes.slice(offset..end)))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    offset = end;
                }
                let _ = tx.send(AudioStreamInput::Finish).await;
            }));

            let mut text = String::new();
            let mut segments = Vec::new();
            let mut segment_bytes = 0usize;
            let max_segment_bytes = max_text.saturating_mul(4).max(64 * 1024);
            let mut language = None;
            let mut duration_ms = None;
            let mut saw_done = false;

            while let Some(ev) = session.rx.recv().await {
                match ev {
                    AudioStreamOutput::Commit {
                        text: piece,
                        leading_join,
                        raw_json,
                        words,
                    } => {
                        append_segment_text(&mut text, &piece, leading_join, max_text)?;
                        if include_segments {
                            segment_bytes = segment_bytes.saturating_add(raw_json.len());
                            if segment_bytes > max_segment_bytes {
                                return Err(AudioError::TooLarge(format!(
                                    "verbose_json segment metadata exceeds configured limit of {max_segment_bytes} bytes; use response_format=json or streaming mode"
                                )));
                            }
                            segments.push(json!({"text": piece, "words": words}));
                        }
                    }
                    AudioStreamOutput::Replace {
                        text: full,
                        raw_json,
                        words,
                    } => {
                        if full.len() > max_text {
                            return Err(AudioError::TooLarge(format!(
                                "transcript exceeds configured limit of {max_text} bytes"
                            )));
                        }
                        text = full;
                        if include_segments {
                            if raw_json.len() > max_segment_bytes {
                                return Err(AudioError::TooLarge(format!(
                                    "verbose_json segment metadata exceeds configured limit of {max_segment_bytes} bytes"
                                )));
                            }
                            segment_bytes = raw_json.len();
                            segments = vec![json!({"text": text, "words": words})];
                        }
                    }
                    AudioStreamOutput::Done {
                        language: lang,
                        audio_ms,
                        ..
                    } => {
                        language = lang;
                        duration_ms = audio_ms;
                        saw_done = true;
                        break;
                    }
                    AudioStreamOutput::Error(err) => {
                        return Err(err);
                    }
                    AudioStreamOutput::Json(_) => {}
                }
            }
            if !saw_done {
                return Err(AudioError::Failed(
                    "audio worker closed before completing transcription".to_owned(),
                ));
            }
            Ok(AudioResult {
                text,
                language,
                duration_ms,
                segments,
            })
        })
    }

    fn open_stream<'a>(
        &'a self,
        config: AudioStreamConfig,
    ) -> AudioFuture<'a, Result<AudioStreamSession, AudioError>> {
        Box::pin(async move { self.connect_and_start(config).await })
    }

    fn is_configured(&self) -> bool {
        true
    }

    fn is_available(&self) -> bool {
        self.socket_path.exists() && self.healthy.load(Ordering::Relaxed)
    }

    fn check_ready<'a>(&'a self) -> AudioFuture<'a, bool> {
        Box::pin(async move {
            let ok = probe_async(&self.socket_path, READY_PROBE_TIMEOUT)
                .await
                .is_ok();
            self.healthy.store(ok, Ordering::Relaxed);
            ok
        })
    }
}

/// Infer input audio format from explicit form field, WAV magic header, or filename.
pub fn infer_audio_format(
    explicit: Option<&str>,
    filename: &str,
    bytes: &[u8],
) -> Result<AudioInputFormat, String> {
    if let Some(raw) = explicit {
        return AudioInputFormat::parse(raw);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Ok(AudioInputFormat::Wav);
    }
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".f32") || lower.ends_with(".f32le") {
        Ok(AudioInputFormat::F32Le)
    } else if lower.ends_with(".pcm") || lower.ends_with(".raw") || lower.ends_with(".s16le") {
        Ok(AudioInputFormat::Pcm16Le)
    } else {
        Ok(AudioInputFormat::Wav)
    }
}

pub fn sse_audio_event(event_name: &str, payload: &Value) -> Bytes {
    let body = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_owned());
    Bytes::from(format!("event: {event_name}\ndata: {body}\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_segment_text_enforces_limit_spacing_and_cjk_join() {
        let mut out = String::new();
        append_segment_text(&mut out, "Hello,", false, 128).unwrap();
        append_segment_text(&mut out, "world.", false, 128).unwrap();
        assert_eq!(out, "Hello, world.");
        append_segment_text(&mut out, "\n\nNext", true, 128).unwrap();
        assert_eq!(out, "Hello, world.\n\nNext");

        // CJK commits flagged with `leading_join = true` must never get a stray space.
        let mut cjk = String::new();
        append_segment_text(&mut cjk, "你好", true, 128).unwrap();
        append_segment_text(&mut cjk, "世界", true, 128).unwrap();
        assert_eq!(cjk, "你好世界");

        assert!(matches!(
            append_segment_text(&mut out, "overflow", false, 20),
            Err(AudioError::TooLarge(_))
        ));
    }

    #[test]
    fn infer_audio_format_detects_wav_and_raw_pcm() {
        assert_eq!(
            infer_audio_format(None, "clip.bin", b"RIFF\x24\x00\x00\x00WAVEfmt ").unwrap(),
            AudioInputFormat::Wav
        );
        assert_eq!(
            infer_audio_format(None, "mic.pcm", b"\x00\x00").unwrap(),
            AudioInputFormat::Pcm16Le
        );
        assert_eq!(
            infer_audio_format(Some("f32le"), "mic.bin", b"").unwrap(),
            AudioInputFormat::F32Le
        );
        assert!(infer_audio_format(Some("mp9"), "a.mp9", b"").is_err());
    }

    #[test]
    fn classify_event_frame_rejects_malformed_and_preserves_join() {
        assert!(classify_event_frame("not json".to_owned()).is_err());
        assert!(classify_event_frame("{}".to_owned()).is_err());
        assert!(classify_event_frame(r#"{"type":"commit"}"#.to_owned()).is_err());
        // READY is invalid on TAG_EVENT (must use TAG_READY / validate_ready_frame).
        assert!(
            classify_event_frame(
                r#"{"type":"ready","version":1,"language":"en","chunk_ms":320}"#.to_owned()
            )
            .is_err()
        );
        match classify_event_frame(
            r#"{"type":"commit","text":"世界","join":true,"words":[{"text":"世","join":true}]}"#
                .to_owned(),
        )
        .unwrap()
        {
            AudioStreamOutput::Commit {
                text, leading_join, ..
            } => {
                assert_eq!(text, "世界");
                assert!(leading_join);
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        // Strict READY & DONE schema checks.
        assert!(
            validate_ready_frame(
                r#"{"type":"ready","version":1,"language":"en","chunk_ms":320}"#.to_owned()
            )
            .is_ok()
        );
        assert!(
            validate_ready_frame(
                r#"{"type":"ready","version":2,"language":"en","chunk_ms":320}"#.to_owned()
            )
            .is_err()
        );
        assert!(
            validate_ready_frame(r#"{"type":"ready","language":"en","chunk_ms":320}"#.to_owned())
                .is_err()
        );
        assert!(
            parse_done_frame(
                r#"{"type":"done","language":"en","audio_ms":1000,"committed_segments":1}"#
                    .to_owned()
            )
            .is_ok()
        );
        assert!(parse_done_frame(r#"{"language":"en","audio_ms":1000}"#.to_owned()).is_err());
        assert!(parse_done_frame(r#"{"type":"done","language":"en"}"#.to_owned()).is_err());
    }
}
