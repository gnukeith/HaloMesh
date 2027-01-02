//! Audio stream contracts: explicit backend capabilities, bounded scheduling
//! budgets, request validation, cancellation, and node worker calls.
//!
//! Audio never uses the LLM RDMA fabric. Remote peers are addressed over
//! dedicated non-PFC TCP/mTLS only; local workers use local IPC handles. Any
//! missing capability fails closed instead of falling back to plaintext,
//! unpaced execution, or CPU/GPU inference.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use super::{AudioError, AudioResult};

/// Sticky audio pool width: one XDNA 2 NPU worker per node.
pub const AUDIO_CLUSTER_NODES: usize = 3;
pub const AUDIO_SAMPLE_RATE: u32 = 16_000;
/// Hard 35 s utterance cap (samples at 16 kHz).
pub const AUDIO_MAX_SESSION_SAMPLES: u32 = AUDIO_SAMPLE_RATE * 35;
/// Hard 35 s PCM cap (up to 4 B/sample for F32 input).
pub const AUDIO_MAX_STREAM_BYTES: usize = 35 * AUDIO_SAMPLE_RATE as usize * 4;
pub const AUDIO_MAX_CHUNK_BYTES: usize = 1024 * 1024;
pub const AUDIO_MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;
/// 1% displacement ceiling of the measured 243.60 GB/s node DRAM bandwidth.
pub const AUDIO_GPU_ACTIVE_DRAM_CAP_BYTES_PER_SEC: u64 = 2_436_000_000;
pub const AUDIO_BULK_THRESHOLD_MS: u64 = 10_000;
pub const AUDIO_DEFAULT_MAX_QUEUE_DEPTH: usize = 32;
pub const AUDIO_DEFAULT_MAX_SESSIONS: usize = 256;
pub const AUDIO_DEFAULT_MAX_STREAMS_PER_USER: usize = 2;
pub const AUDIO_MAX_IDLE_BURST_COLUMNS: u8 = 8;

/// Audio transport classes. There is deliberately no RDMA or plaintext TCP
/// variant; audio must never replace or share the LLM lossless RDMA fabric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioTransportKind {
    LocalIpc,
    TcpMtls,
}

impl AudioTransportKind {
    pub fn parse(raw: &str) -> Result<Self, AudioRouteError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "local" | "local_ipc" => Ok(Self::LocalIpc),
            "tcp_mtls" | "mtls" => Ok(Self::TcpMtls),
            other => Err(AudioRouteError::InsecureTransport(format!(
                "unsupported audio transport {other:?}; audio permits only local IPC or non-PFC TCP/mTLS (RDMA and plaintext TCP are forbidden)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalIpc => "local_ipc",
            Self::TcpMtls => "tcp_mtls",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptMode {
    #[default]
    Verbatim,
    Clean,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AudioOptions {
    /// Lowercase two-letter language code; `None` means auto-detect.
    pub language: Option<String>,
    pub transcript_mode: TranscriptMode,
}

impl AudioOptions {
    pub fn validate(&self) -> Result<(), AudioRouteError> {
        if let Some(language) = &self.language {
            let bytes = language.as_bytes();
            if bytes.len() != 2 || !bytes.iter().all(u8::is_ascii_lowercase) {
                return Err(AudioRouteError::InvalidRequest(format!(
                    "audio language must be a lowercase two-letter code or omitted for auto-detect, got {language:?}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioPowerMode {
    Dpm0,
    Dpm7,
}

/// Explicit per-dispatch scheduling request validated against worker
/// capabilities. The worker/plugin is responsible for applying the requested
/// DPM/columns and DRAM budget; no hardware register is touched by the control
/// plane itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioSchedule {
    pub power_mode: AudioPowerMode,
    pub columns: u8,
    pub max_bytes_per_sec: Option<u64>,
}

/// Worker-advertised capabilities. Missing or malformed capabilities fail
/// closed; they are never inferred from defaults.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioCapabilities {
    pub native_bf16: bool,
    pub sessions: bool,
    pub zero_copy_bo: bool,
    pub batch_decode: bool,
    pub ctc_spec_max_k: u32,
    pub power_pacing: bool,
    pub dpm0_columns: u8,
    pub gpu_active_dram_bytes_per_sec: u64,
    pub idle_burst_columns: u8,
    pub transport: AudioTransportKind,
    pub mtls_verified: bool,
}

impl AudioCapabilities {
    pub fn validate(&self, expected_transport: AudioTransportKind) -> Result<(), AudioRouteError> {
        if !self.native_bf16 {
            return Err(AudioRouteError::CapabilityMissing(
                "native BF16 operands are required (no BFP16/quantized fallback)".to_owned(),
            ));
        }
        if !self.sessions {
            return Err(AudioRouteError::CapabilityMissing(
                "stateful audio sessions are required".to_owned(),
            ));
        }
        if self.transport != expected_transport {
            return Err(AudioRouteError::CapabilityMissing(format!(
                "worker reports transport {}, route requires {}",
                self.transport.as_str(),
                expected_transport.as_str()
            )));
        }
        if expected_transport == AudioTransportKind::TcpMtls && !self.mtls_verified {
            return Err(AudioRouteError::CapabilityMissing(
                "verified mTLS peer identity is required for audio TCP".to_owned(),
            ));
        }
        if !self.power_pacing {
            return Err(AudioRouteError::CapabilityMissing(
                "DPM0/column power pacing is required".to_owned(),
            ));
        }
        if !(1..=2).contains(&self.dpm0_columns) {
            return Err(AudioRouteError::CapabilityMissing(format!(
                "GPU-active DPM0 column count must be 1 or 2, got {}",
                self.dpm0_columns
            )));
        }
        if self.gpu_active_dram_bytes_per_sec == 0 {
            return Err(AudioRouteError::CapabilityMissing(
                "GPU-active DRAM traffic budget is required".to_owned(),
            ));
        }
        if self.gpu_active_dram_bytes_per_sec > AUDIO_GPU_ACTIVE_DRAM_CAP_BYTES_PER_SEC {
            return Err(AudioRouteError::CapabilityMissing(format!(
                "GPU-active DRAM budget {} B/s exceeds the {} B/s policy cap",
                self.gpu_active_dram_bytes_per_sec, AUDIO_GPU_ACTIVE_DRAM_CAP_BYTES_PER_SEC
            )));
        }
        if !(1..=AUDIO_MAX_IDLE_BURST_COLUMNS).contains(&self.idle_burst_columns) {
            return Err(AudioRouteError::CapabilityMissing(format!(
                "idle burst column count must be in 1..={AUDIO_MAX_IDLE_BURST_COLUMNS}, got {}",
                self.idle_burst_columns
            )));
        }
        if self.ctc_spec_max_k != 0 {
            super::audio_resync::causal_verify_k(self.ctc_spec_max_k as usize)
                .map_err(|error| AudioRouteError::CapabilityMissing(error.to_owned()))?;
        }
        Ok(())
    }

    pub fn schedule(&self, active_gpu_slots: u32) -> Result<AudioSchedule, AudioRouteError> {
        self.validate(self.transport)?;
        if active_gpu_slots > 0 {
            Ok(AudioSchedule {
                power_mode: AudioPowerMode::Dpm0,
                columns: self.dpm0_columns,
                max_bytes_per_sec: Some(
                    self.gpu_active_dram_bytes_per_sec
                        .min(AUDIO_GPU_ACTIVE_DRAM_CAP_BYTES_PER_SEC),
                ),
            })
        } else {
            Ok(AudioSchedule {
                power_mode: AudioPowerMode::Dpm7,
                columns: self.idle_burst_columns,
                max_bytes_per_sec: None,
            })
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioRouteError {
    Unavailable,
    CapabilityMissing(String),
    InsecureTransport(String),
    Busy(String),
    Cancelled,
    InvalidRequest(String),
    NodeFailed(String),
    Worker(String),
}

impl fmt::Display for AudioRouteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable => write!(f, "audio pool is unavailable"),
            Self::CapabilityMissing(reason) => write!(f, "audio capability missing: {reason}"),
            Self::InsecureTransport(reason) => write!(f, "insecure audio transport: {reason}"),
            Self::Busy(reason) => write!(f, "audio pool busy: {reason}"),
            Self::Cancelled => write!(f, "audio request was cancelled"),
            Self::InvalidRequest(reason) => write!(f, "invalid audio request: {reason}"),
            Self::NodeFailed(reason) => write!(f, "audio node failed: {reason}"),
            Self::Worker(reason) => write!(f, "audio worker failed: {reason}"),
        }
    }
}

impl std::error::Error for AudioRouteError {}

impl From<AudioRouteError> for AudioError {
    fn from(error: AudioRouteError) -> Self {
        match error {
            AudioRouteError::Unavailable => AudioError::Unavailable,
            other => AudioError::Failed(format!("audio route: {other}")),
        }
    }
}

/// Bounded upload request. Bytes are reference-counted to avoid copying staged
/// audio on each hop.
#[derive(Debug, Clone)]
pub struct AudioRequest {
    pub user_id: u32,
    pub session_id: Option<u64>,
    pub model: String,
    pub filename: String,
    pub bytes: Bytes,
    pub options: AudioOptions,
}

impl AudioRequest {
    pub fn validate(&self) -> Result<(), AudioRouteError> {
        if self.bytes.is_empty() {
            return Err(AudioRouteError::InvalidRequest(
                "audio upload is empty".to_owned(),
            ));
        }
        if self.bytes.len() > AUDIO_MAX_UPLOAD_BYTES {
            return Err(AudioRouteError::InvalidRequest(format!(
                "audio upload exceeds {} bytes",
                AUDIO_MAX_UPLOAD_BYTES
            )));
        }
        if self.model.trim().is_empty() || self.model.len() > 128 {
            return Err(AudioRouteError::InvalidRequest(
                "audio model name must be 1..=128 bytes".to_owned(),
            ));
        }
        if self.filename.trim().is_empty() || self.filename.len() > 255 {
            return Err(AudioRouteError::InvalidRequest(
                "audio filename must be 1..=255 bytes".to_owned(),
            ));
        }
        self.options.validate()
    }

    /// Classify uploads longer than 10 s as bulk so they use the isolated bulk
    /// lane instead of blocking interactive voice sessions.
    pub fn is_bulk(&self) -> bool {
        wav_duration_ms(&self.bytes).is_some_and(|ms| ms > AUDIO_BULK_THRESHOLD_MS)
    }
}

#[derive(Debug, Clone)]
pub struct AudioStreamChunk {
    pub chunk_seq: u32,
    pub pcm: Bytes,
    pub sample_count: u32,
}

impl AudioStreamChunk {
    pub fn validate(&self) -> Result<(), AudioRouteError> {
        if self.pcm.is_empty() {
            return Err(AudioRouteError::InvalidRequest(
                "audio chunk is empty".to_owned(),
            ));
        }
        if self.pcm.len() > AUDIO_MAX_CHUNK_BYTES {
            return Err(AudioRouteError::InvalidRequest(format!(
                "audio chunk exceeds {} bytes",
                AUDIO_MAX_CHUNK_BYTES
            )));
        }
        if self.sample_count == 0 {
            return Err(AudioRouteError::InvalidRequest(
                "audio chunk sample count must be positive".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioStreamHandle {
    pub user_id: u32,
    pub session_id: u64,
    pub generation: u64,
}

#[derive(Debug, Clone, Default)]
pub struct AudioCancellation {
    flag: Arc<AtomicBool>,
}

impl AudioCancellation {
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
}

pub struct AudioNodeTranscribe<'a> {
    pub user_id: u32,
    pub session_id: Option<u64>,
    pub model: &'a str,
    pub filename: &'a str,
    pub bytes: &'a [u8],
    pub options: &'a AudioOptions,
    pub schedule: AudioSchedule,
}

pub struct AudioNodeSessionJob<'a> {
    pub user_id: u32,
    pub session_id: u64,
    pub options: &'a AudioOptions,
    pub schedule: AudioSchedule,
}

pub struct AudioNodeChunkJob<'a> {
    pub user_id: u32,
    pub session_id: u64,
    pub chunk_seq: u32,
    pub pcm: &'a [u8],
    pub sample_count: u32,
    pub schedule: AudioSchedule,
}

/// One node-local audio worker (local IPC or remote TCP/mTLS). The pool
/// serializes normal calls per node through a bounded FIFO queue; implementations
/// must honor the explicit `AudioSchedule` or fail closed. `cancel_session` may
/// be invoked concurrently with queued/in-flight work and must tolerate that.
pub trait AudioNodeWorker: Send + Sync {
    fn capabilities(&self) -> AudioCapabilities;

    fn transcribe(&self, job: &AudioNodeTranscribe<'_>) -> Result<AudioResult, AudioRouteError>;

    fn open_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError>;

    fn push_chunk(&self, job: &AudioNodeChunkJob<'_>) -> Result<(), AudioRouteError>;

    fn finish_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<String, AudioRouteError>;

    fn cancel_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError>;
}

/// Per-handle call gate for legacy synchronous FFI workers whose C handle is
/// not thread-safe. Each node owns its gate; there is no gateway-global lock.
pub struct AudioWorkerGate {
    inner: Mutex<()>,
}

pub struct AudioWorkerGuard<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
}

impl AudioWorkerGate {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(()),
        }
    }

    pub fn enter(&self) -> Result<AudioWorkerGuard<'_>, String> {
        self.inner
            .lock()
            .map(|guard| AudioWorkerGuard { _guard: guard })
            .map_err(|_| "audio worker lock poisoned".to_owned())
    }
}

impl Default for AudioWorkerGate {
    fn default() -> Self {
        Self::new()
    }
}

/// Parse the duration of a RIFF/WAVE upload from its `fmt ` byte rate and
/// `data` chunk size. Returns `None` for non-WAV or malformed/truncated data;
/// callers classify those as interactive rather than rejecting the upload.
pub fn wav_duration_ms(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut offset = 12usize;
    let mut byte_rate = 0u32;
    while offset.checked_add(8)? <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        let data_start = offset + 8;
        if id == b"fmt " {
            if size < 16 || data_start.checked_add(16)? > bytes.len() {
                return None;
            }
            byte_rate = u32::from_le_bytes(bytes[data_start + 8..data_start + 12].try_into().ok()?);
        } else if id == b"data" {
            if byte_rate == 0 {
                return None;
            }
            let available = bytes.len().saturating_sub(data_start) as u64;
            let declared = size as u64;
            let data_bytes = if declared == 0 || declared == u64::from(u32::MAX) {
                available
            } else {
                declared.min(available)
            };
            return Some(data_bytes.saturating_mul(1000) / u64::from(byte_rate));
        }
        let advance = size.checked_add(size & 1)?;
        offset = data_start.checked_add(advance)?;
        if offset > bytes.len() {
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_caps() -> AudioCapabilities {
        AudioCapabilities {
            native_bf16: true,
            sessions: true,
            zero_copy_bo: true,
            batch_decode: true,
            ctc_spec_max_k: 8,
            power_pacing: true,
            dpm0_columns: 2,
            gpu_active_dram_bytes_per_sec: 1_200_000_000,
            idle_burst_columns: 8,
            transport: AudioTransportKind::LocalIpc,
            mtls_verified: false,
        }
    }

    #[test]
    fn capabilities_fail_closed_and_bound_active_schedule() {
        let caps = valid_caps();
        caps.validate(AudioTransportKind::LocalIpc)
            .expect("valid caps");
        let active = caps.schedule(1).expect("active schedule");
        assert_eq!(active.power_mode, AudioPowerMode::Dpm0);
        assert_eq!(active.columns, 2);
        assert_eq!(active.max_bytes_per_sec, Some(1_200_000_000));
        let idle = caps.schedule(0).expect("idle schedule");
        assert_eq!(idle.power_mode, AudioPowerMode::Dpm7);
        assert_eq!(idle.columns, 8);
        assert_eq!(idle.max_bytes_per_sec, None);
    }

    #[test]
    fn invalid_or_missing_capabilities_are_rejected() {
        let mut missing_bf16 = valid_caps();
        missing_bf16.native_bf16 = false;
        assert!(matches!(
            missing_bf16.validate(AudioTransportKind::LocalIpc),
            Err(AudioRouteError::CapabilityMissing(_))
        ));
        let mut too_many_columns = valid_caps();
        too_many_columns.dpm0_columns = 3;
        assert!(
            too_many_columns
                .validate(AudioTransportKind::LocalIpc)
                .is_err()
        );
        let mut no_pacing = valid_caps();
        no_pacing.power_pacing = false;
        assert!(no_pacing.schedule(1).is_err());
        let mut over_budget = valid_caps();
        over_budget.gpu_active_dram_bytes_per_sec = AUDIO_GPU_ACTIVE_DRAM_CAP_BYTES_PER_SEC + 1;
        assert!(over_budget.validate(AudioTransportKind::LocalIpc).is_err());
        let mut naive_ctc = valid_caps();
        naive_ctc.ctc_spec_max_k = 1;
        assert!(naive_ctc.validate(AudioTransportKind::LocalIpc).is_err());
        let mut unauthenticated = valid_caps();
        unauthenticated.transport = AudioTransportKind::TcpMtls;
        unauthenticated.mtls_verified = false;
        assert!(
            unauthenticated
                .validate(AudioTransportKind::TcpMtls)
                .is_err()
        );
    }

    #[test]
    fn transport_never_accepts_rdma_or_plain_tcp() {
        assert_eq!(
            AudioTransportKind::parse("tcp_mtls"),
            Ok(AudioTransportKind::TcpMtls)
        );
        assert_eq!(
            AudioTransportKind::parse("local"),
            Ok(AudioTransportKind::LocalIpc)
        );
        for rejected in ["rdma", "roce", "tcp", "plain_tcp", "udp"] {
            assert!(
                matches!(
                    AudioTransportKind::parse(rejected),
                    Err(AudioRouteError::InsecureTransport(_))
                ),
                "{rejected} must be rejected"
            );
        }
    }

    #[test]
    fn language_and_upload_validation_is_strict() {
        let mut options = AudioOptions {
            language: Some("en".to_owned()),
            ..AudioOptions::default()
        };
        assert!(options.validate().is_ok());
        for bad in ["", "EN", "eng", "auto", "e1"] {
            options.language = Some(bad.to_owned());
            assert!(options.validate().is_err(), "{bad:?} must be rejected");
        }
        options.language = None;
        assert!(options.validate().is_ok());
        let request = AudioRequest {
            user_id: 1,
            session_id: None,
            model: "audio-model".to_owned(),
            filename: "clip.wav".to_owned(),
            bytes: Bytes::from_static(b"RIFF"),
            options: AudioOptions::default(),
        };
        assert!(request.validate().is_ok());
        let empty = AudioRequest {
            bytes: Bytes::new(),
            ..request.clone()
        };
        assert!(empty.validate().is_err());
    }

    #[test]
    fn wav_classification_detects_long_uploads() {
        fn wav(seconds: u32) -> Vec<u8> {
            let data = AUDIO_SAMPLE_RATE * 2 * seconds;
            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&(36u32 + data).to_le_bytes());
            out.extend_from_slice(b"WAVEfmt ");
            out.extend_from_slice(&16u32.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&AUDIO_SAMPLE_RATE.to_le_bytes());
            out.extend_from_slice(&(AUDIO_SAMPLE_RATE * 2).to_le_bytes());
            out.extend_from_slice(&2u16.to_le_bytes());
            out.extend_from_slice(&16u16.to_le_bytes());
            out.extend_from_slice(b"data");
            out.extend_from_slice(&data.to_le_bytes());
            out.resize(out.len() + data as usize, 0);
            out
        }
        assert_eq!(wav_duration_ms(&wav(4)), Some(4_000));
        assert_eq!(wav_duration_ms(&wav(35)), Some(35_000));
        assert_eq!(wav_duration_ms(b"not a wav"), None);
        let bulk = AudioRequest {
            user_id: 1,
            session_id: None,
            model: "m".to_owned(),
            filename: "long.wav".to_owned(),
            bytes: Bytes::from(wav(11)),
            options: AudioOptions::default(),
        };
        assert!(bulk.is_bulk());
        let short = AudioRequest {
            bytes: Bytes::from(wav(4)),
            ..bulk
        };
        assert!(!short.is_bulk());
    }

    #[test]
    fn chunk_and_cancellation_bounds() {
        let chunk = AudioStreamChunk {
            chunk_seq: 0,
            pcm: Bytes::from(vec![0u8; 320]),
            sample_count: 160,
        };
        assert!(chunk.validate().is_ok());
        let empty = AudioStreamChunk {
            pcm: Bytes::new(),
            ..chunk
        };
        assert!(empty.validate().is_err());
        let cancellation = AudioCancellation::default();
        assert!(!cancellation.is_cancelled());
        cancellation.cancel();
        assert!(cancellation.is_cancelled());
    }
}
