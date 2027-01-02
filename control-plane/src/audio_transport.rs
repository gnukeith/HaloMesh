//! Framed non-PFC audio TCP/mTLS transport and remote NPU worker client.
//!
//! Audio peer links always run over kernel TCP with mutual TLS (DSCP 0 / TC0,
//! never PFC and never the LLM RoCE v2 fabric). Certificates are verified
//! against an explicit CA bundle and a client certificate/key pair is required.
//! Missing or malformed TLS material fails closed; there is no plaintext TCP or
//! RDMA fallback.

use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use base64::Engine as _;
use rustls::pki_types::{
    CertificateDer, PrivateKeyDer, PrivatePkcs1KeyDer, PrivatePkcs8KeyDer, PrivateSec1KeyDer,
    ServerName,
};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde::{Deserialize, Serialize};

use super::AudioResult;
use super::audio_stream::*;

const AUDIO_RPC_MAGIC: [u8; 4] = *b"HMA1";
const AUDIO_RPC_VERSION: u8 = 1;
const AUDIO_FRAME_REQUEST: u8 = 1;
const AUDIO_FRAME_RESPONSE: u8 = 2;
const AUDIO_FRAME_HEADER_LEN: usize = 4 + 1 + 1 + 2 + 8 + 4;
const AUDIO_META_LEN_BYTES: usize = 4;
const AUDIO_TLS_FILE_MAX_BYTES: u64 = 1024 * 1024;
const AUDIO_RPC_MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
const AUDIO_RPC_MIN_FRAME_BYTES: usize = 1024;
const AUDIO_CONNECT_TIMEOUT_MAX: Duration = Duration::from_secs(30);
const AUDIO_IO_TIMEOUT_MAX: Duration = Duration::from_secs(120);

#[derive(Clone, Debug)]
pub struct RemoteMtlsConfig {
    /// `host:port`; schemes such as `rdma://` or `tcp://` are rejected.
    pub address: String,
    /// Expected server DNS name / IP for certificate verification.
    pub server_name: String,
    pub ca_cert_path: std::path::PathBuf,
    pub client_cert_path: std::path::PathBuf,
    pub client_key_path: std::path::PathBuf,
    pub connect_timeout: Duration,
    pub io_timeout: Duration,
    pub max_frame_bytes: usize,
}

impl RemoteMtlsConfig {
    pub fn validate(&self) -> Result<(), AudioRouteError> {
        let address = self.address.trim();
        if address.is_empty() || address.contains("://") {
            return Err(AudioRouteError::InsecureTransport(
                "audio peer address must be a bare host:port for TCP/mTLS".to_owned(),
            ));
        }
        if self.server_name.trim().is_empty() {
            return Err(AudioRouteError::InsecureTransport(
                "audio mTLS server name is required".to_owned(),
            ));
        }
        if self.connect_timeout.is_zero() || self.connect_timeout > AUDIO_CONNECT_TIMEOUT_MAX {
            return Err(AudioRouteError::InvalidRequest(format!(
                "audio connect timeout must be in 1ms..={}s",
                AUDIO_CONNECT_TIMEOUT_MAX.as_secs()
            )));
        }
        if self.io_timeout.is_zero() || self.io_timeout > AUDIO_IO_TIMEOUT_MAX {
            return Err(AudioRouteError::InvalidRequest(format!(
                "audio I/O timeout must be in 1ms..={}s",
                AUDIO_IO_TIMEOUT_MAX.as_secs()
            )));
        }
        if self.max_frame_bytes < AUDIO_RPC_MIN_FRAME_BYTES
            || self.max_frame_bytes > AUDIO_RPC_MAX_FRAME_BYTES
        {
            return Err(AudioRouteError::InvalidRequest(format!(
                "audio frame limit must be in {AUDIO_RPC_MIN_FRAME_BYTES}..={AUDIO_RPC_MAX_FRAME_BYTES} bytes"
            )));
        }
        for (label, path) in [
            ("CA certificate", &self.ca_cert_path),
            ("client certificate", &self.client_cert_path),
            ("client private key", &self.client_key_path),
        ] {
            if path.as_os_str().is_empty() {
                return Err(AudioRouteError::InsecureTransport(format!(
                    "audio mTLS {label} path is required"
                )));
            }
        }
        Ok(())
    }
}

/// Request metadata carried in the JSON portion of an audio RPC frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AudioRpcRequest {
    Capabilities,
    Transcribe {
        user_id: u32,
        session_id: Option<u64>,
        model: String,
        filename: String,
        options: AudioOptions,
        schedule: AudioSchedule,
    },
    SessionOpen {
        user_id: u32,
        session_id: u64,
        options: AudioOptions,
        schedule: AudioSchedule,
    },
    SessionPush {
        user_id: u32,
        session_id: u64,
        chunk_seq: u32,
        sample_count: u32,
        schedule: AudioSchedule,
    },
    SessionFinish {
        user_id: u32,
        session_id: u64,
        schedule: AudioSchedule,
    },
    SessionCancel {
        user_id: u32,
        session_id: u64,
        schedule: AudioSchedule,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioRpcResponse {
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub capabilities: Option<AudioCapabilities>,
}

#[cfg(test)]
impl AudioRpcResponse {
    fn ok() -> Self {
        Self {
            ok: true,
            error: None,
            text: None,
            capabilities: None,
        }
    }

    fn error(message: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: Some(message.into()),
            text: None,
            capabilities: None,
        }
    }
}

/// One decoded audio RPC frame. `meta` is JSON; `raw` is bounded PCM/audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioFrame {
    pub kind: u8,
    pub request_id: u64,
    pub meta: Vec<u8>,
    pub raw: Vec<u8>,
}

pub fn write_audio_frame<W: Write>(
    writer: &mut W,
    kind: u8,
    request_id: u64,
    meta: &[u8],
    raw: &[u8],
    max_payload_bytes: usize,
) -> Result<(), AudioRouteError> {
    let payload_len = AUDIO_META_LEN_BYTES
        .checked_add(meta.len())
        .and_then(|len| len.checked_add(raw.len()))
        .ok_or_else(|| AudioRouteError::InvalidRequest("audio frame length overflow".to_owned()))?;
    if payload_len > max_payload_bytes || payload_len > u32::MAX as usize {
        return Err(AudioRouteError::InvalidRequest(format!(
            "audio frame payload {payload_len} exceeds limit {max_payload_bytes}"
        )));
    }
    let meta_len = u32::try_from(meta.len())
        .map_err(|_| AudioRouteError::InvalidRequest("audio frame meta overflow".to_owned()))?;
    let mut header = [0u8; AUDIO_FRAME_HEADER_LEN];
    header[0..4].copy_from_slice(&AUDIO_RPC_MAGIC);
    header[4] = AUDIO_RPC_VERSION;
    header[5] = kind;
    header[6..8].copy_from_slice(&0u16.to_be_bytes());
    header[8..16].copy_from_slice(&request_id.to_be_bytes());
    header[16..20].copy_from_slice(&(payload_len as u32).to_be_bytes());
    writer
        .write_all(&header)
        .and_then(|()| writer.write_all(&meta_len.to_be_bytes()))
        .and_then(|()| writer.write_all(meta))
        .and_then(|()| writer.write_all(raw))
        .and_then(|()| writer.flush())
        .map_err(|err| AudioRouteError::NodeFailed(format!("audio frame write failed: {err}")))
}

pub fn write_audio_frame_message<W: Write, M: Serialize>(
    writer: &mut W,
    kind: u8,
    request_id: u64,
    message: &M,
    raw: &[u8],
    max_payload_bytes: usize,
) -> Result<(), AudioRouteError> {
    let meta = serde_json::to_vec(message)
        .map_err(|err| AudioRouteError::Worker(format!("audio RPC encode failed: {err}")))?;
    write_audio_frame(writer, kind, request_id, &meta, raw, max_payload_bytes)
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buffer: &mut [u8]) -> Result<bool, AudioRouteError> {
    let mut filled = 0usize;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => {
                return Err(AudioRouteError::NodeFailed(
                    "audio frame ended mid-header".to_owned(),
                ));
            }
            Ok(count) => filled += count,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(AudioRouteError::NodeFailed(format!(
                    "audio frame read failed: {err}"
                )));
            }
        }
    }
    Ok(true)
}

pub fn read_audio_frame<R: Read>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<Option<AudioFrame>, AudioRouteError> {
    let mut header = [0u8; AUDIO_FRAME_HEADER_LEN];
    if !read_exact_or_eof(reader, &mut header)? {
        return Ok(None);
    }
    if header[0..4] != AUDIO_RPC_MAGIC {
        return Err(AudioRouteError::InsecureTransport(
            "audio TCP peer did not send the TLS audio RPC framing magic".to_owned(),
        ));
    }
    if header[4] != AUDIO_RPC_VERSION {
        return Err(AudioRouteError::Worker(format!(
            "unsupported audio RPC version {}",
            header[4]
        )));
    }
    let kind = header[5];
    if kind != AUDIO_FRAME_REQUEST && kind != AUDIO_FRAME_RESPONSE {
        return Err(AudioRouteError::Worker(format!(
            "unknown audio RPC frame kind {kind}"
        )));
    }
    if u16::from_be_bytes([header[6], header[7]]) != 0 {
        return Err(AudioRouteError::Worker(
            "unsupported audio RPC flags".to_owned(),
        ));
    }
    let request_id = u64::from_be_bytes(header[8..16].try_into().expect("8-byte id"));
    let payload_len =
        u32::from_be_bytes(header[16..20].try_into().expect("4-byte length")) as usize;
    if payload_len > max_payload_bytes {
        return Err(AudioRouteError::InvalidRequest(format!(
            "audio frame payload {payload_len} exceeds limit {max_payload_bytes}"
        )));
    }
    if payload_len < AUDIO_META_LEN_BYTES {
        return Err(AudioRouteError::Worker(
            "audio frame payload is shorter than its meta length".to_owned(),
        ));
    }
    let mut payload = vec![0u8; payload_len];
    reader.read_exact(&mut payload).map_err(|err| {
        AudioRouteError::NodeFailed(format!("audio frame payload read failed: {err}"))
    })?;
    let meta_len =
        u32::from_be_bytes(payload[0..4].try_into().expect("4-byte meta length")) as usize;
    let meta_end = AUDIO_META_LEN_BYTES
        .checked_add(meta_len)
        .filter(|end| *end <= payload.len())
        .ok_or_else(|| {
            AudioRouteError::Worker("audio frame meta length out of range".to_owned())
        })?;
    Ok(Some(AudioFrame {
        kind,
        request_id,
        meta: payload[AUDIO_META_LEN_BYTES..meta_end].to_vec(),
        raw: payload[meta_end..].to_vec(),
    }))
}

struct FramedMtlsTransport {
    stream: StreamOwned<ClientConnection, TcpStream>,
    max_payload_bytes: usize,
    next_request_id: AtomicU64,
}

impl fmt::Debug for FramedMtlsTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FramedMtlsTransport")
            .field("max_payload_bytes", &self.max_payload_bytes)
            .finish_non_exhaustive()
    }
}

impl FramedMtlsTransport {
    fn connect(config: &RemoteMtlsConfig) -> Result<Self, AudioRouteError> {
        config.validate()?;
        let client_config = build_client_tls_config(config)?;
        let address = config.address.trim();
        let mut resolved: Vec<SocketAddr> = address
            .to_socket_addrs()
            .map_err(|err| {
                AudioRouteError::NodeFailed(format!("resolve audio peer failed: {err}"))
            })?
            .collect();
        resolved.sort_by_key(|addr| addr.is_ipv6());
        let target = resolved
            .into_iter()
            .find(|addr| addr.port() != 0 && !addr.ip().is_unspecified())
            .ok_or_else(|| {
                AudioRouteError::InsecureTransport(
                    "audio peer address resolved to no usable unicast endpoint".to_owned(),
                )
            })?;
        let tcp = TcpStream::connect_timeout(&target, config.connect_timeout).map_err(|err| {
            AudioRouteError::NodeFailed(format!("audio TCP connect failed: {err}"))
        })?;
        tcp.set_nodelay(true).map_err(|err| {
            AudioRouteError::NodeFailed(format!("audio TCP_NODELAY failed: {err}"))
        })?;
        tcp.set_read_timeout(Some(config.io_timeout))
            .map_err(|err| {
                AudioRouteError::NodeFailed(format!("audio read timeout failed: {err}"))
            })?;
        tcp.set_write_timeout(Some(config.io_timeout))
            .map_err(|err| {
                AudioRouteError::NodeFailed(format!("audio write timeout failed: {err}"))
            })?;
        let server_name =
            ServerName::try_from(config.server_name.trim().to_owned()).map_err(|_| {
                AudioRouteError::InsecureTransport(
                    "invalid audio mTLS server name for certificate verification".to_owned(),
                )
            })?;
        let conn = ClientConnection::new(client_config, server_name).map_err(|err| {
            AudioRouteError::InsecureTransport(format!("audio mTLS client init failed: {err}"))
        })?;
        let mut stream = StreamOwned::new(conn, tcp);
        {
            let StreamOwned { conn, sock } = &mut stream;
            while conn.is_handshaking() {
                conn.complete_io(sock).map_err(|err| {
                    AudioRouteError::NodeFailed(format!("audio TCP/mTLS handshake failed: {err}"))
                })?;
            }
        }
        Ok(Self {
            stream,
            max_payload_bytes: config.max_frame_bytes,
            next_request_id: AtomicU64::new(0),
        })
    }

    fn request(
        &mut self,
        request: &AudioRpcRequest,
        raw: &[u8],
    ) -> Result<AudioRpcResponse, AudioRouteError> {
        let request_id = self
            .next_request_id
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        if request_id == 0 {
            return Err(AudioRouteError::Worker(
                "audio RPC request id exhausted".to_owned(),
            ));
        }
        write_audio_frame_message(
            &mut self.stream,
            AUDIO_FRAME_REQUEST,
            request_id,
            request,
            raw,
            self.max_payload_bytes,
        )?;
        let frame = read_audio_frame(&mut self.stream, self.max_payload_bytes)?
            .ok_or(AudioRouteError::Unavailable)?;
        if frame.kind != AUDIO_FRAME_RESPONSE || frame.request_id != request_id {
            return Err(AudioRouteError::Worker(
                "audio RPC response id/kind mismatch".to_owned(),
            ));
        }
        serde_json::from_slice::<AudioRpcResponse>(&frame.meta)
            .map_err(|err| AudioRouteError::Worker(format!("audio RPC decode failed: {err}")))
    }
}

#[allow(deprecated)] // rustls' ring provider is the offline-pinned cache; no aws-lc-rs download.
fn ring_provider() -> std::sync::Arc<rustls::crypto::CryptoProvider> {
    std::sync::Arc::new(rustls::crypto::ring::default_provider())
}

fn build_client_tls_config(
    config: &RemoteMtlsConfig,
) -> Result<std::sync::Arc<ClientConfig>, AudioRouteError> {
    let ca_der = load_pem_file(&config.ca_cert_path, &["CERTIFICATE"])?;
    let cert_der = load_pem_file(&config.client_cert_path, &["CERTIFICATE"])?;
    let key_der = load_private_key(&config.client_key_path)?;
    let ca_certs: Vec<CertificateDer<'static>> = ca_der
        .into_iter()
        .map(
            |(label, der)| -> Result<CertificateDer<'static>, AudioRouteError> {
                if label != "CERTIFICATE" {
                    return Err(AudioRouteError::InsecureTransport(
                        "CA bundle must contain only CERTIFICATE blocks".to_owned(),
                    ));
                }
                Ok(CertificateDer::from(der))
            },
        )
        .collect::<Result<_, _>>()?;
    let client_certs: Vec<CertificateDer<'static>> = cert_der
        .into_iter()
        .map(|(_, der)| CertificateDer::from(der))
        .collect();
    if ca_certs.is_empty() || client_certs.is_empty() {
        return Err(AudioRouteError::InsecureTransport(
            "audio mTLS trust and client certificate chains must be non-empty".to_owned(),
        ));
    }
    let mut roots = RootCertStore::empty();
    for cert in ca_certs {
        roots.add(cert).map_err(|err| {
            AudioRouteError::InsecureTransport(format!("invalid audio CA: {err}"))
        })?;
    }
    let provider = ring_provider();
    let builder = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|err| AudioRouteError::InsecureTransport(format!("TLS versions: {err}")))?;
    let client = builder
        .with_root_certificates(roots)
        .with_client_auth_cert(client_certs, key_der)
        .map_err(|err| AudioRouteError::InsecureTransport(format!("audio mTLS identity: {err}")))?;
    Ok(std::sync::Arc::new(client))
}

fn decode_pem_blocks(data: &str) -> Result<Vec<(String, Vec<u8>)>, AudioRouteError> {
    let mut blocks = Vec::new();
    let mut lines = data.lines();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        let Some(label) = trimmed
            .strip_prefix("-----BEGIN ")
            .and_then(|rest| rest.strip_suffix("-----"))
        else {
            continue;
        };
        if label.contains("ENCRYPTED") {
            return Err(AudioRouteError::InsecureTransport(format!(
                "encrypted PEM block {label:?} is not supported"
            )));
        }
        let end_marker = format!("-----END {label}-----");
        let mut encoded = String::new();
        let mut closed = false;
        for body_line in lines.by_ref() {
            let body_trimmed = body_line.trim();
            if body_trimmed == end_marker {
                closed = true;
                break;
            }
            if body_trimmed.starts_with("-----BEGIN ") {
                return Err(AudioRouteError::InsecureTransport(
                    "nested/truncated PEM block".to_owned(),
                ));
            }
            encoded.push_str(body_trimmed);
        }
        if !closed {
            return Err(AudioRouteError::InsecureTransport(format!(
                "PEM block {label:?} is not terminated"
            )));
        }
        let der = base64::engine::general_purpose::STANDARD
            .decode(encoded.as_bytes())
            .map_err(|err| {
                AudioRouteError::InsecureTransport(format!("invalid PEM base64: {err}"))
            })?;
        if der.is_empty() {
            return Err(AudioRouteError::InsecureTransport(
                "empty PEM block".to_owned(),
            ));
        }
        blocks.push((label.to_owned(), der));
    }
    Ok(blocks)
}

fn load_pem_file(
    path: &Path,
    allowed_labels: &[&str],
) -> Result<Vec<(String, Vec<u8>)>, AudioRouteError> {
    let text = read_bounded_file(path, None)?;
    let text = String::from_utf8(text).map_err(|_| {
        AudioRouteError::InsecureTransport(format!("PEM file {} is not UTF-8", path.display()))
    })?;
    let blocks = decode_pem_blocks(&text)?;
    if blocks.is_empty() {
        return Err(AudioRouteError::InsecureTransport(format!(
            "PEM file {} contains no blocks",
            path.display()
        )));
    }
    for (label, _) in &blocks {
        if !allowed_labels.contains(&label.as_str()) {
            return Err(AudioRouteError::InsecureTransport(format!(
                "unexpected PEM block {label:?} in {}",
                path.display()
            )));
        }
    }
    Ok(blocks)
}

fn load_private_key(path: &Path) -> Result<PrivateKeyDer<'static>, AudioRouteError> {
    let text = read_bounded_file(path, Some(0o077))?;
    let text = String::from_utf8(text).map_err(|_| {
        AudioRouteError::InsecureTransport(format!(
            "client key {} is not UTF-8 PEM",
            path.display()
        ))
    })?;
    let blocks = decode_pem_blocks(&text)?;
    let (label, der) = blocks.into_iter().next().ok_or_else(|| {
        AudioRouteError::InsecureTransport(format!(
            "client key {} contains no PEM block",
            path.display()
        ))
    })?;
    match label.as_str() {
        "PRIVATE KEY" => Ok(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(der))),
        "EC PRIVATE KEY" => Ok(PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(der))),
        "RSA PRIVATE KEY" => Ok(PrivateKeyDer::Pkcs1(PrivatePkcs1KeyDer::from(der))),
        other => Err(AudioRouteError::InsecureTransport(format!(
            "unsupported client key PEM label {other:?}"
        ))),
    }
}

fn read_bounded_file(
    path: &Path,
    forbidden_mode_mask: Option<u32>,
) -> Result<Vec<u8>, AudioRouteError> {
    let metadata = fs::metadata(path).map_err(|err| {
        AudioRouteError::InsecureTransport(format!(
            "cannot read audio mTLS file {}: {err}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(AudioRouteError::InsecureTransport(format!(
            "audio mTLS path {} is not a regular file",
            path.display()
        )));
    }
    if metadata.len() > AUDIO_TLS_FILE_MAX_BYTES {
        return Err(AudioRouteError::InsecureTransport(format!(
            "audio mTLS file {} exceeds {AUDIO_TLS_FILE_MAX_BYTES} bytes",
            path.display()
        )));
    }
    #[cfg(unix)]
    if let Some(mask) = forbidden_mode_mask {
        use std::os::unix::fs::PermissionsExt;
        let mode = metadata.permissions().mode() & 0o777;
        if mode & mask != 0 {
            return Err(AudioRouteError::InsecureTransport(format!(
                "audio client key {} must not be group/world accessible (mode {mode:o})",
                path.display()
            )));
        }
    }
    fs::read(path).map_err(|err| {
        AudioRouteError::InsecureTransport(format!(
            "cannot read audio mTLS file {}: {err}",
            path.display()
        ))
    })
}

/// Remote NPU audio worker over a persistent framed non-PFC TCP/mTLS link.
pub struct RemoteMtlsWorker {
    transport: Mutex<Option<FramedMtlsTransport>>,
    capabilities: AudioCapabilities,
}

impl fmt::Debug for RemoteMtlsWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteMtlsWorker")
            .field("capabilities", &self.capabilities)
            .finish_non_exhaustive()
    }
}

impl RemoteMtlsWorker {
    pub fn open(config: RemoteMtlsConfig) -> Result<Self, AudioRouteError> {
        let mut transport = FramedMtlsTransport::connect(&config)?;
        let response = transport.request(&AudioRpcRequest::Capabilities, &[])?;
        if !response.ok {
            return Err(AudioRouteError::Worker(response.error.unwrap_or_else(
                || "remote audio worker rejected capabilities query".to_owned(),
            )));
        }
        let capabilities = response.capabilities.ok_or_else(|| {
            AudioRouteError::CapabilityMissing(
                "remote audio worker returned no capability declaration".to_owned(),
            )
        })?;
        capabilities.validate(AudioTransportKind::TcpMtls)?;
        Ok(Self {
            transport: Mutex::new(Some(transport)),
            capabilities,
        })
    }

    fn call(
        &self,
        request: AudioRpcRequest,
        raw: &[u8],
    ) -> Result<AudioRpcResponse, AudioRouteError> {
        let mut guard = self.transport.lock().map_err(|_| {
            AudioRouteError::Worker("remote audio transport lock poisoned".to_owned())
        })?;
        let Some(transport) = guard.as_mut() else {
            return Err(AudioRouteError::Unavailable);
        };
        let response = match transport.request(&request, raw) {
            Ok(response) => response,
            Err(error) => {
                // A broken session-bearing link is never silently reconnected.
                *guard = None;
                return Err(error);
            }
        };
        if !response.ok {
            return Err(AudioRouteError::Worker(response.error.unwrap_or_else(
                || "remote audio worker rejected request".to_owned(),
            )));
        }
        Ok(response)
    }
}

impl AudioNodeWorker for RemoteMtlsWorker {
    fn capabilities(&self) -> AudioCapabilities {
        self.capabilities.clone()
    }

    fn transcribe(&self, job: &AudioNodeTranscribe<'_>) -> Result<AudioResult, AudioRouteError> {
        let response = self.call(
            AudioRpcRequest::Transcribe {
                user_id: job.user_id,
                session_id: job.session_id,
                model: job.model.to_owned(),
                filename: job.filename.to_owned(),
                options: job.options.clone(),
                schedule: job.schedule,
            },
            job.bytes,
        )?;
        Ok(AudioResult {
            text: response.text.ok_or_else(|| {
                AudioRouteError::Worker("remote audio worker returned no transcript".to_owned())
            })?,
        })
    }

    fn open_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
        self.call(
            AudioRpcRequest::SessionOpen {
                user_id: job.user_id,
                session_id: job.session_id,
                options: job.options.clone(),
                schedule: job.schedule,
            },
            &[],
        )?;
        Ok(())
    }

    fn push_chunk(&self, job: &AudioNodeChunkJob<'_>) -> Result<(), AudioRouteError> {
        self.call(
            AudioRpcRequest::SessionPush {
                user_id: job.user_id,
                session_id: job.session_id,
                chunk_seq: job.chunk_seq,
                sample_count: job.sample_count,
                schedule: job.schedule,
            },
            job.pcm,
        )?;
        Ok(())
    }

    fn finish_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<String, AudioRouteError> {
        let response = self.call(
            AudioRpcRequest::SessionFinish {
                user_id: job.user_id,
                session_id: job.session_id,
                schedule: job.schedule,
            },
            &[],
        )?;
        response.text.ok_or_else(|| {
            AudioRouteError::Worker("remote audio worker returned no session transcript".to_owned())
        })
    }

    fn cancel_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
        self.call(
            AudioRpcRequest::SessionCancel {
                user_id: job.user_id,
                session_id: job.session_id,
                schedule: job.schedule,
            },
            &[],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;
    use std::thread;
    use std::time::Duration;

    use ring::rand::SystemRandom;
    use ring::signature::{Ed25519KeyPair, KeyPair};
    use rustls::ServerConfig;
    use rustls::server::WebPkiClientVerifier;

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "halomesh-audio-transport-{label}-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("temp dir");
        path
    }

    fn der_len(len: usize) -> Vec<u8> {
        if len < 0x80 {
            vec![len as u8]
        } else if len <= 0xff {
            vec![0x81, len as u8]
        } else {
            vec![0x82, (len >> 8) as u8, len as u8]
        }
    }

    fn tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        out.extend(der_len(content.len()));
        out.extend_from_slice(content);
        out
    }

    fn seq(parts: &[Vec<u8>]) -> Vec<u8> {
        let mut content = Vec::new();
        for part in parts {
            content.extend_from_slice(part);
        }
        tlv(0x30, &content)
    }

    fn oid(bytes: &[u8]) -> Vec<u8> {
        tlv(0x06, bytes)
    }

    fn integer(bytes: &[u8]) -> Vec<u8> {
        let mut value = bytes.to_vec();
        if value.first().is_some_and(|byte| byte & 0x80 != 0) {
            value.insert(0, 0);
        }
        tlv(0x02, &value)
    }

    fn name(cn: &str) -> Vec<u8> {
        let atv = seq(&[oid(&[0x55, 0x04, 0x03]), tlv(0x0c, cn.as_bytes())]);
        seq(&[tlv(0x31, &atv)])
    }

    fn ed25519_alg() -> Vec<u8> {
        seq(&[oid(&[0x2b, 0x65, 0x70])])
    }

    fn utctime(value: &str) -> Vec<u8> {
        tlv(0x17, value.as_bytes())
    }

    fn extension(oid_bytes: &[u8], critical: bool, value: &[u8]) -> Vec<u8> {
        let mut parts = vec![oid(oid_bytes)];
        if critical {
            parts.push(tlv(0x01, &[0xff]));
        }
        parts.push(tlv(0x04, value));
        seq(&parts)
    }

    struct TestCert {
        cert_pem: String,
        key_pem: String,
        cert_der: CertificateDer<'static>,
        key_der: PrivateKeyDer<'static>,
    }

    fn pem(label: &str, der: &[u8]) -> String {
        let encoded = base64::engine::general_purpose::STANDARD.encode(der);
        let mut out = format!("-----BEGIN {label}-----\n");
        for chunk in encoded.as_bytes().chunks(64) {
            out.push_str(std::str::from_utf8(chunk).expect("ascii"));
            out.push('\n');
        }
        out.push_str(&format!("-----END {label}-----\n"));
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cert(
        issuer_cn: &str,
        issuer_key: &Ed25519KeyPair,
        subject_cn: &str,
        subject_key: &Ed25519KeyPair,
        subject_pkcs8: &[u8],
        is_ca: bool,
        eku_oid: Option<&[u8]>,
        san: Option<&str>,
        serial: u8,
    ) -> TestCert {
        let public = subject_key.public_key().as_ref();
        let spki = seq(&[ed25519_alg(), tlv(0x03, &[&[0u8][..], public].concat())]);
        let mut extensions = Vec::new();
        if is_ca {
            extensions.push(extension(
                &[0x55, 0x1d, 0x13],
                true,
                &seq(&[tlv(0x01, &[0xff])]),
            ));
            extensions.push(extension(
                &[0x55, 0x1d, 0x0f],
                true,
                &[0x03, 0x02, 0x01, 0x06],
            ));
        } else {
            extensions.push(extension(&[0x55, 0x1d, 0x13], true, &seq(&[])));
            extensions.push(extension(
                &[0x55, 0x1d, 0x0f],
                true,
                &[0x03, 0x02, 0x07, 0x80],
            ));
        }
        if let Some(eku) = eku_oid {
            extensions.push(extension(&[0x55, 0x1d, 0x25], false, &seq(&[oid(eku)])));
        }
        if let Some(dns) = san {
            extensions.push(extension(
                &[0x55, 0x1d, 0x11],
                false,
                &seq(&[tlv(0x82, dns.as_bytes())]),
            ));
        }
        let tbs = seq(&[
            tlv(0xa0, &integer(&[2])),
            integer(&[serial]),
            ed25519_alg(),
            name(issuer_cn),
            seq(&[utctime("250101000000Z"), utctime("491231235959Z")]),
            name(subject_cn),
            spki,
            tlv(0xa3, &seq(&extensions)),
        ]);
        let signature = issuer_key.sign(&tbs);
        let cert = seq(&[
            tbs,
            ed25519_alg(),
            tlv(0x03, &[&[0u8][..], signature.as_ref()].concat()),
        ]);
        // Return the subject key pair for CA generation; caller's subject_key
        // was unused because key generation happens here.
        TestCert {
            cert_pem: pem("CERTIFICATE", &cert),
            key_pem: pem("PRIVATE KEY", subject_pkcs8),
            cert_der: CertificateDer::from(cert),
            key_der: PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(subject_pkcs8.to_vec())),
        }
    }

    fn write_file(path: &Path, contents: &str, mode: Option<u32>) {
        fs::write(path, contents).expect("write");
        #[cfg(unix)]
        if let Some(mode) = mode {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(mode)).expect("chmod");
        }
    }

    struct TestPki {
        dir: PathBuf,
        ca_cert: PathBuf,
        ca_der: CertificateDer<'static>,
        server: TestCert,
        client: TestCert,
    }

    fn make_pki(label: &str) -> TestPki {
        let dir = temp_dir(label);
        let ca_pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("ca key");
        let ca_key = Ed25519KeyPair::from_pkcs8(ca_pkcs8.as_ref()).expect("ca pair");
        let ca = build_cert(
            "halomesh-audio-test-ca",
            &ca_key,
            "halomesh-audio-test-ca",
            &ca_key,
            ca_pkcs8.as_ref(),
            true,
            None,
            None,
            1,
        );
        let server_pkcs8 =
            Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("server key");
        let server_key = Ed25519KeyPair::from_pkcs8(server_pkcs8.as_ref()).expect("server pair");
        let server = build_cert(
            "halomesh-audio-test-ca",
            &ca_key,
            "audio-server",
            &server_key,
            server_pkcs8.as_ref(),
            false,
            Some(&[0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]),
            Some("localhost"),
            2,
        );
        let client_pkcs8 =
            Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("client key");
        let client_key = Ed25519KeyPair::from_pkcs8(client_pkcs8.as_ref()).expect("client pair");
        let client = build_cert(
            "halomesh-audio-test-ca",
            &ca_key,
            "audio-client",
            &client_key,
            client_pkcs8.as_ref(),
            false,
            Some(&[0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x02]),
            None,
            3,
        );
        let ca_cert = dir.join("ca.pem");
        let server_cert = dir.join("server.pem");
        let server_key = dir.join("server.key");
        let client_cert = dir.join("client.pem");
        let client_key = dir.join("client.key");
        write_file(&ca_cert, &ca.cert_pem, Some(0o644));
        write_file(&server_cert, &server.cert_pem, Some(0o644));
        write_file(&server_key, &server.key_pem, Some(0o600));
        write_file(&client_cert, &client.cert_pem, Some(0o644));
        write_file(&client_key, &client.key_pem, Some(0o600));
        TestPki {
            dir,
            ca_cert,
            ca_der: ca.cert_der,
            server,
            client,
        }
    }

    fn remote_config(pki: &TestPki, addr: SocketAddr) -> RemoteMtlsConfig {
        RemoteMtlsConfig {
            address: addr.to_string(),
            server_name: "localhost".to_owned(),
            ca_cert_path: pki.ca_cert.clone(),
            client_cert_path: pki.dir.join("client.pem"),
            client_key_path: pki.dir.join("client.key"),
            connect_timeout: Duration::from_secs(2),
            io_timeout: Duration::from_secs(2),
            max_frame_bytes: AUDIO_RPC_MAX_FRAME_BYTES,
        }
    }

    fn server_config(pki: &TestPki) -> Arc<ServerConfig> {
        let mut roots = RootCertStore::empty();
        roots
            .add(pki.ca_der.clone())
            .expect("add ca to server roots");
        let provider = crate::ffi::audio_transport::ring_provider();
        let verifier =
            WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
                .build()
                .expect("client verifier");
        let config = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("versions")
            .with_client_cert_verifier(verifier)
            .with_single_cert(
                vec![pki.server.cert_der.clone()],
                pki.server.key_der.clone_key(),
            )
            .expect("server cert");
        Arc::new(config)
    }

    fn test_caps() -> AudioCapabilities {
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
            transport: AudioTransportKind::TcpMtls,
            mtls_verified: true,
        }
    }

    fn spawn_server(
        listener: TcpListener,
        config: Arc<ServerConfig>,
        max_payload: usize,
    ) -> thread::JoinHandle<()> {
        thread::spawn(move || {
            let Ok((tcp, _)) = listener.accept() else {
                return;
            };
            let _ = tcp.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = tcp.set_write_timeout(Some(Duration::from_secs(2)));
            let Ok(conn) = rustls::ServerConnection::new(config) else {
                return;
            };
            let mut stream = StreamOwned::new(conn, tcp);
            while let Ok(Some(frame)) = read_audio_frame(&mut stream, max_payload) {
                let response = match serde_json::from_slice::<AudioRpcRequest>(&frame.meta) {
                    Ok(AudioRpcRequest::Capabilities) => {
                        let mut ok = AudioRpcResponse::ok();
                        ok.capabilities = Some(test_caps());
                        ok
                    }
                    Ok(AudioRpcRequest::Transcribe { .. }) => {
                        let mut ok = AudioRpcResponse::ok();
                        ok.text = Some(format!("remote:{}", frame.raw.len()));
                        ok
                    }
                    Ok(AudioRpcRequest::SessionOpen { .. }) => AudioRpcResponse::ok(),
                    Ok(AudioRpcRequest::SessionPush { .. }) => AudioRpcResponse::ok(),
                    Ok(AudioRpcRequest::SessionFinish { session_id, .. }) => {
                        let mut ok = AudioRpcResponse::ok();
                        ok.text = Some(format!("session-{session_id}"));
                        ok
                    }
                    Ok(AudioRpcRequest::SessionCancel { .. }) => AudioRpcResponse::ok(),
                    Err(err) => AudioRpcResponse::error(format!("bad request: {err}")),
                };
                if write_audio_frame_message(
                    &mut stream,
                    AUDIO_FRAME_RESPONSE,
                    frame.request_id,
                    &response,
                    &[],
                    max_payload,
                )
                .is_err()
                {
                    break;
                }
            }
        })
    }

    #[test]
    fn remote_mtls_worker_completes_capabilities_transcribe_and_sessions() {
        let pki = make_pki("ok");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = spawn_server(listener, server_config(&pki), AUDIO_RPC_MAX_FRAME_BYTES);
        let worker = RemoteMtlsWorker::open(remote_config(&pki, addr)).expect("mTLS worker open");
        assert_eq!(worker.capabilities(), test_caps());
        let options = AudioOptions::default();
        let schedule = test_caps().schedule(1).expect("active schedule");
        let result = worker
            .transcribe(&AudioNodeTranscribe {
                user_id: 7,
                session_id: None,
                model: "audio-model",
                filename: "clip.wav",
                bytes: b"RIFFdata",
                options: &options,
                schedule,
            })
            .expect("transcribe");
        assert_eq!(result.text, "remote:8");
        worker
            .open_session(&AudioNodeSessionJob {
                user_id: 7,
                session_id: 99,
                options: &options,
                schedule,
            })
            .expect("open session");
        worker
            .push_chunk(&AudioNodeChunkJob {
                user_id: 7,
                session_id: 99,
                chunk_seq: 0,
                pcm: b"pcm",
                sample_count: 160,
                schedule,
            })
            .expect("push");
        let text = worker
            .finish_session(&AudioNodeSessionJob {
                user_id: 7,
                session_id: 99,
                options: &options,
                schedule,
            })
            .expect("finish");
        assert_eq!(text, "session-99");
        worker
            .cancel_session(&AudioNodeSessionJob {
                user_id: 7,
                session_id: 99,
                options: &options,
                schedule,
            })
            .expect("cancel");
        server.join().expect("server join");
        let _ = fs::remove_dir_all(&pki.dir);
    }

    #[test]
    fn plaintext_tcp_untrusted_or_missing_client_identity_fails_closed() {
        let pki = make_pki("reject");
        // Plain TCP peer that never speaks TLS.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let plain = thread::spawn(move || {
            if let Ok((mut tcp, _)) = listener.accept() {
                let _ = tcp.write_all(b"not tls\n");
            }
        });
        let error = RemoteMtlsWorker::open(remote_config(&pki, addr)).expect_err("plain TCP");
        assert!(
            matches!(error, AudioRouteError::NodeFailed(_)),
            "plain TCP must fail TLS handshake: {error}"
        );
        plain.join().expect("plain join");

        // Missing client key file fails closed before connecting.
        let mut missing = remote_config(&pki, addr);
        missing.client_key_path = pki.dir.join("missing.key");
        let error = RemoteMtlsWorker::open(missing).expect_err("missing key");
        assert!(matches!(error, AudioRouteError::InsecureTransport(_)));

        // World-readable client key is rejected.
        let mut bad_mode = remote_config(&pki, addr);
        let bad_key = pki.dir.join("bad-mode.key");
        write_file(&bad_key, &pki.client.key_pem, Some(0o644));
        bad_mode.client_key_path = bad_key;
        let error = RemoteMtlsWorker::open(bad_mode).expect_err("key mode");
        assert!(matches!(error, AudioRouteError::InsecureTransport(_)));

        // Client certificate from an unrelated CA is rejected by server mTLS verifier.
        let other = make_pki("other");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = spawn_server(listener, server_config(&pki), AUDIO_RPC_MAX_FRAME_BYTES);
        let mut cross_ca = remote_config(&pki, addr);
        cross_ca.client_cert_path = other.dir.join("client.pem");
        cross_ca.client_key_path = other.dir.join("client.key");
        let error = RemoteMtlsWorker::open(cross_ca).expect_err("untrusted client");
        assert!(
            matches!(error, AudioRouteError::NodeFailed(_)),
            "mTLS must reject untrusted client: {error}"
        );
        server.join().expect("server join");
        let _ = fs::remove_dir_all(&pki.dir);
        let _ = fs::remove_dir_all(&other.dir);
    }

    #[test]
    fn config_rejects_rdma_plaintext_and_invalid_limits() {
        let pki = make_pki("config");
        let mut config = remote_config(&pki, "127.0.0.1:1".parse().expect("addr"));
        config.address = "rdma://127.0.0.1:9000".to_owned();
        assert!(matches!(
            config.validate(),
            Err(AudioRouteError::InsecureTransport(_))
        ));
        let mut config = remote_config(&pki, "127.0.0.1:1".parse().expect("addr"));
        config.address = "tcp://127.0.0.1:9000".to_owned();
        assert!(matches!(
            config.validate(),
            Err(AudioRouteError::InsecureTransport(_))
        ));
        let mut config = remote_config(&pki, "127.0.0.1:1".parse().expect("addr"));
        config.max_frame_bytes = 1;
        assert!(config.validate().is_err());
        let mut config = remote_config(&pki, "127.0.0.1:1".parse().expect("addr"));
        config.io_timeout = Duration::ZERO;
        assert!(config.validate().is_err());
        assert!(AudioTransportKind::parse("roce").is_err());
        let _ = fs::remove_dir_all(&pki.dir);
    }

    #[test]
    fn frame_roundtrip_bounds_and_magic_are_enforced() {
        let mut buffer = Vec::new();
        write_audio_frame(&mut buffer, AUDIO_FRAME_REQUEST, 9, b"{}", b"raw", 64)
            .expect("write frame");
        let frame = read_audio_frame(&mut &buffer[..], 64)
            .expect("read frame")
            .expect("frame");
        assert_eq!(
            frame,
            AudioFrame {
                kind: AUDIO_FRAME_REQUEST,
                request_id: 9,
                meta: b"{}".to_vec(),
                raw: b"raw".to_vec(),
            }
        );
        assert!(read_audio_frame(&mut &buffer[..], 8).is_err());
        assert!(
            write_audio_frame(&mut Vec::new(), AUDIO_FRAME_REQUEST, 1, b"{}", b"raw", 2).is_err()
        );
        let mut bad_magic = buffer.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            read_audio_frame(&mut &bad_magic[..], 64),
            Err(AudioRouteError::InsecureTransport(_))
        ));
        assert!(
            read_audio_frame(&mut &[][..], 64)
                .expect("clean EOF")
                .is_none()
        );
        assert_eq!(
            decode_pem_blocks(&pem("CERTIFICATE", b"cert"))
                .expect("pem")
                .len(),
            1
        );
        let truncated = format!("-----BEGIN {}-----\nAAAA", "PRIVATE KEY");
        assert!(decode_pem_blocks(&truncated).is_err());
    }

    #[test]
    fn wrong_server_name_and_wrong_ca_fail_handshake() {
        let pki = make_pki("sni");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = spawn_server(listener, server_config(&pki), AUDIO_RPC_MAX_FRAME_BYTES);
        let mut config = remote_config(&pki, addr);
        config.server_name = "wrong.example".to_owned();
        let error = RemoteMtlsWorker::open(config).expect_err("wrong server name");
        assert!(matches!(error, AudioRouteError::NodeFailed(_)));
        server.join().expect("server join");

        let other = make_pki("untrusted-ca");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = spawn_server(listener, server_config(&other), AUDIO_RPC_MAX_FRAME_BYTES);
        let mut config = remote_config(&pki, addr);
        config.ca_cert_path = pki.ca_cert.clone();
        // Server presents a certificate signed by `other`, client trusts `pki`.
        let error = RemoteMtlsWorker::open(config).expect_err("untrusted server");
        assert!(matches!(error, AudioRouteError::NodeFailed(_)));
        server.join().expect("server join");
        let _ = fs::remove_dir_all(&pki.dir);
        let _ = fs::remove_dir_all(&other.dir);
    }
}
