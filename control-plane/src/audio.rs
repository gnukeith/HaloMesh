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

pub const DEFAULT_MAX_AUDIO_BODY_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_MAX_AUDIO_TEXT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_IPC_FRAME_BYTES: usize = 4 * 1024 * 1024;
const STREAM_CHUNK_BYTES: usize = 64 * 1024;
const CHANNEL_CAPACITY: usize = 64;

const TAG_PING: u8 = 0x01;
const TAG_START: u8 = 0x02;
const TAG_AUDIO: u8 = 0x03;
const TAG_FINISH: u8 = 0x04;

const TAG_PONG: u8 = 0x81;
const TAG_READY: u8 = 0x82;
const TAG_EVENT: u8 = 0x83;
const TAG_DONE: u8 = 0x84;
const TAG_ERROR: u8 = 0x8F;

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
        match raw.trim().to_ascii_lowercase().as_str() {
            "pcm16le" | "pcm16" | "pcm" => Ok(Self::Pcm16Le),
            "f32le" | "f32" | "float32" => Ok(Self::F32Le),
            "wav" => Ok(Self::Wav),
            other => Err(format!(
                "unsupported audio format '{other}' (expected wav, pcm16le, or f32le)"
            )),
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
}

#[derive(Debug)]
pub enum AudioStreamInput {
    Audio(Bytes),
    Finish,
}

#[derive(Debug, Clone)]
pub enum AudioStreamOutput {
    /// Raw JSON text frame ready to forward to WebSocket clients with zero re-encoding.
    Json(String),
    /// Parsed event metadata for SSE / batch accumulation.
    Commit {
        text: String,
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

    fn is_available(&self) -> bool {
        true
    }

    fn supports_prefix_cache(&self) -> bool {
        true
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
    /// Validate the socket and verify the TinyASR worker answers `PING` before
    /// accepting traffic (fail closed on missing or unhealthy worker).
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
    Ok(())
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
    Ok(())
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

fn classify_event_frame(raw_json: String) -> AudioStreamOutput {
    if let Ok(val) = serde_json::from_str::<Value>(&raw_json)
        && let Some(kind) = val.get("type").and_then(Value::as_str)
    {
        match kind {
            "commit" => {
                let text = val
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let words = val.get("words").cloned().unwrap_or_else(|| json!([]));
                return AudioStreamOutput::Commit {
                    text,
                    raw_json,
                    words,
                };
            }
            "replace" => {
                let text = val
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let words = val.get("words").cloned().unwrap_or_else(|| json!([]));
                return AudioStreamOutput::Replace {
                    text,
                    raw_json,
                    words,
                };
            }
            _ => {}
        }
    }
    AudioStreamOutput::Json(raw_json)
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
        let initial_ready_json = String::from_utf8(buf.clone())
            .map_err(|_| AudioError::Failed("audio worker READY frame was not UTF-8".to_owned()))?;

        let (mut read_half, mut write_half) = stream.into_split();
        let (in_tx, mut in_rx) = mpsc::channel::<AudioStreamInput>(CHANNEL_CAPACITY);
        let (out_tx, out_rx) = mpsc::channel::<AudioStreamOutput>(CHANNEL_CAPACITY);

        // Writer pump: forwards incoming PCM/WAV chunks and Finish to the worker.
        tokio::spawn(async move {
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
                }
            }
            let _ = write_half.shutdown().await;
        });

        // Reader pump: forwards worker events immediately as they arrive.
        let healthy = Arc::clone(&self.healthy);
        tokio::spawn(async move {
            let mut rbuf = Vec::with_capacity(16 * 1024);
            loop {
                match read_frame_async(&mut read_half, &mut rbuf).await {
                    Ok(Some(TAG_READY)) => {
                        if let Ok(text) = String::from_utf8(rbuf.clone())
                            && out_tx.send(AudioStreamOutput::Json(text)).await.is_err()
                        {
                            return;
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
                        if out_tx.send(classify_event_frame(text)).await.is_err() {
                            return;
                        }
                    }
                    Ok(Some(TAG_DONE)) => {
                        let raw_json = String::from_utf8(rbuf.clone())
                            .unwrap_or_else(|_| "{\"type\":\"done\"}".to_owned());
                        let parsed = serde_json::from_str::<Value>(&raw_json).ok();
                        let language = parsed
                            .as_ref()
                            .and_then(|v| v.get("language"))
                            .and_then(Value::as_str)
                            .map(str::to_owned);
                        let audio_ms = parsed
                            .as_ref()
                            .and_then(|v| v.get("audio_ms"))
                            .and_then(Value::as_u64);
                        let _ = out_tx
                            .send(AudioStreamOutput::Done {
                                language,
                                audio_ms,
                                raw_json,
                            })
                            .await;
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
                    Ok(None) => return,
                    Err(err) => {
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
        })
    }
}

pub fn append_segment_text(
    dst: &mut String,
    segment: &str,
    max_bytes: usize,
) -> Result<(), AudioError> {
    if segment.is_empty() {
        return Ok(());
    }
    let needs_space = !dst.is_empty()
        && !dst.ends_with(|c: char| c.is_whitespace())
        && !segment.starts_with(|c: char| c.is_whitespace());
    let add_len = segment.len() + usize::from(needs_space);
    if dst.len().saturating_add(add_len) > max_bytes {
        return Err(AudioError::Failed(format!(
            "transcript exceeds configured limit of {max_bytes} bytes; use streaming mode for unbounded transcripts"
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

            // Feed uploaded audio in 64 KiB chunks concurrently while draining decoded commits.
            let tx = session.tx;
            let bytes = req.bytes;
            let feeder = tokio::spawn(async move {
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
            });

            let mut text = String::new();
            let mut segments = Vec::new();
            let mut language = None;
            let mut duration_ms = None;
            let mut saw_done = false;

            while let Some(ev) = session.rx.recv().await {
                match ev {
                    AudioStreamOutput::Commit {
                        text: piece, words, ..
                    } => {
                        append_segment_text(&mut text, &piece, max_text)?;
                        segments.push(json!({"text": piece, "words": words}));
                    }
                    AudioStreamOutput::Replace {
                        text: full, words, ..
                    } => {
                        if full.len() > max_text {
                            return Err(AudioError::Failed(format!(
                                "transcript exceeds configured limit of {max_text} bytes"
                            )));
                        }
                        text = full;
                        segments = vec![json!({"text": text, "words": words})];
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
                        feeder.abort();
                        return Err(err);
                    }
                    AudioStreamOutput::Json(_) => {}
                }
            }
            let _ = feeder.await;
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

    fn is_available(&self) -> bool {
        self.socket_path.exists() && self.healthy.load(Ordering::Relaxed)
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
    fn append_segment_text_enforces_limit_and_spacing() {
        let mut out = String::new();
        append_segment_text(&mut out, "Hello,", 128).unwrap();
        append_segment_text(&mut out, "world.", 128).unwrap();
        assert_eq!(out, "Hello, world.");
        append_segment_text(&mut out, "\n\nNext", 128).unwrap();
        assert_eq!(out, "Hello, world.\n\nNext");
        assert!(append_segment_text(&mut out, "overflow", 20).is_err());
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
}
