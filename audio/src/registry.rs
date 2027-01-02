//! Multi-pack TinyASR model registry and native streaming / file session runners.
//!
//! Architecture & memory invariants:
//! - Models are loaded once at startup into read-only `Arc<Registry>` and shared
//!   across all concurrent sessions without a global lock.
//! - Live streaming (`Session`) uses `live_models` (no `tinypar` attached) so
//!   TinyASR never accumulates `committed` history in RAM across multi-hour streams.
//! - Chunked file transcription (`Transcription`) uses TinyASR's bounded sliding
//!   window (~2-3 MiB RAM even for hour-long recordings) and emits each decoded
//!   piece immediately as a `commit` event.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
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

const LID_LIVE_VOICED_TARGET_SAMPLES: usize = 19_200; // 1.2 s of voiced speech at 16 kHz
const LID_LIVE_MAX_BUFFER_SAMPLES: usize = 48_000; // 3.0 s hard cap before locking language
const LID_FILE_MAX_BUFFER_SAMPLES: usize = 480_000; // 30 s window (tinylid reads at most 30 s)
const VAD_CHUNK: usize = 512; // Silero VAD 32 ms chunk at 16 kHz
const VAD_SPEECH_THRESHOLD: f32 = 0.5;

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
    /// Separate `Models` instance with `tinypar` bound ONLY when paragraphing is
    /// explicitly enabled, keeping live `Session` memory strictly O(1).
    file_models: Option<Models>,
    langs: Vec<String>,
    chunk_ms: u32,
}

pub struct Registry {
    packs: Vec<LoadedPack>,
    exact_lang: HashMap<String, (usize, String)>,
    base_lang: HashMap<String, (usize, String)>,
    all_langs: Vec<String>,
    lid: Option<tinyasr::lid::Model>,
    vad: Vad,
    default_lang: Option<String>,
    default_beam: usize,
    threads: usize,
    has_para: bool,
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

        let threads = cfg.threads.max(1);
        let default_beam = cfg.default_beam.clamp(1, 8);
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
            live_models.set_threads(threads);

            let file_models = if let Some(ref pbytes) = para_bytes {
                let mut fm = Models::load_file(&path, &vad_path).map_err(|e| {
                    format!("failed to load file-mode pack {}: {e}", path.display())
                })?;
                fm.set_para(Some(pbytes))
                    .map_err(|e| format!("failed to attach tinypar to {name}: {e}"))?;
                fm.set_threads(threads);
                Some(fm)
            } else {
                None
            };

            let langs: Vec<String> = live_models.langs().into_iter().map(str::to_owned).collect();
            let chunk_ms = live_models.chunk_ms();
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
            model.set_threads(threads);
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

        let reg = Self {
            packs,
            exact_lang,
            base_lang,
            all_langs,
            lid,
            vad,
            default_lang,
            default_beam,
            threads,
            has_para: para_bytes.is_some(),
        };
        reg.prewarm();
        Ok(reg)
    }

    /// Spin up TinyASR's internal thread pool once at startup on the pinned
    /// affinity mask so the very first user audio frame has zero cold-pool jitter.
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
    /// - `Ok(Some((pack, lang)))`: ready immediately with 0 ms LID wait
    /// - `Ok(None)`: defer to `tinylid` auto-detection on initial speech
    pub fn plan_language(
        &self,
        requested: Option<&str>,
    ) -> Result<Option<(usize, String)>, String> {
        match requested {
            Some(lang) if lang.eq_ignore_ascii_case("auto") => {
                if self.lid.is_some() {
                    Ok(None)
                } else if let Some(def) = &self.default_lang {
                    self.resolve_language(def).map(Some)
                } else if self.all_langs.len() == 1 {
                    self.resolve_language(&self.all_langs[0]).map(Some)
                } else {
                    Err("language='auto' requires tinylid.bin in model directory".to_owned())
                }
            }
            Some(lang) => self.resolve_language(lang).map(Some),
            None => {
                if let Some(def) = &self.default_lang {
                    self.resolve_language(def).map(Some)
                } else if self.all_langs.len() == 1 {
                    self.resolve_language(&self.all_langs[0]).map(Some)
                } else if self.lid.is_some() {
                    Ok(None)
                } else {
                    Err(format!(
                        "language is required when multiple languages are loaded without tinylid ({})",
                        self.all_langs.join(", ")
                    ))
                }
            }
        }
    }

    pub fn detect_language(&self, pcm_16k: &[f32]) -> (usize, String) {
        if let Some(lid) = &self.lid
            && !pcm_16k.is_empty()
        {
            let candidates: Vec<&str> = self.all_langs.iter().map(String::as_str).collect();
            if let Some((lang, _prob)) = lid.detect(pcm_16k, &candidates)
                && let Ok(resolved) = self.resolve_language(&lang)
            {
                return resolved;
            }
        }
        if let Some(def) = &self.default_lang
            && let Ok(resolved) = self.resolve_language(def)
        {
            return resolved;
        }
        (0, self.packs[0].langs[0].clone())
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
    ) -> std::io::Result<()> {
        let planned = match self.plan_language(start.language.as_deref()) {
            Ok(p) => p,
            Err(msg) => {
                let _ = write_error(writer, "bad_request", &msg);
                return Ok(());
            }
        };
        let beam = start.beam.unwrap_or(self.default_beam);
        match start.mode {
            StreamMode::Live => {
                self.run_live_session(start, planned, beam, reader, writer, frame_buf)
            }
            StreamMode::File => {
                self.run_file_session(start, planned, beam, reader, writer, frame_buf)
            }
        }
    }

    fn run_live_session<R: Read, W: Write>(
        &self,
        start: StartRequest,
        planned: Option<(usize, String)>,
        beam: usize,
        reader: &mut R,
        writer: &mut W,
        frame_buf: &mut Vec<u8>,
    ) -> std::io::Result<()> {
        let mut decoder = StreamingDecoder::new(start.format, start.sample_rate, start.channels);
        let mut pcm_buf: Vec<f32> = Vec::with_capacity(8192);
        let mut total_samples: u64 = 0;
        let mut committed_segments: u64 = 0;

        enum LiveState<'a> {
            Active {
                lang: String,
                session: Box<Session<'a>>,
            },
            Detecting {
                buf: Vec<f32>,
                vad_state: VadState,
                vad_offset: usize,
                voiced_samples: usize,
            },
        }

        let mut state = match planned {
            Some((pack_idx, lang)) => {
                let session = match self.open_live_session(
                    pack_idx,
                    &lang,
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
                let ready = format_ready(&lang, self.packs[pack_idx].chunk_ms);
                write_frame(writer, TAG_READY, ready.as_bytes())?;
                LiveState::Active { lang, session }
            }
            None => {
                let ready = format_ready("auto", self.chunk_ms());
                write_frame(writer, TAG_READY, ready.as_bytes())?;
                LiveState::Detecting {
                    buf: Vec::with_capacity(LID_LIVE_MAX_BUFFER_SAMPLES),
                    vad_state: VadState::new(),
                    vad_offset: 0,
                    voiced_samples: 0,
                }
            }
        };

        loop {
            let Some(tag) = read_frame(reader, frame_buf)? else {
                // Peer disconnected before explicit finish.
                return Ok(());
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
                        LiveState::Active { session, .. } => {
                            let events = session.push(&pcm_buf);
                            emit_session_events(writer, events, &mut committed_segments)?;
                        }
                        LiveState::Detecting {
                            buf,
                            vad_state,
                            vad_offset,
                            voiced_samples,
                        } => {
                            buf.extend_from_slice(&pcm_buf);
                            while *vad_offset + VAD_CHUNK <= buf.len() {
                                let p = self
                                    .vad
                                    .chunk(vad_state, &buf[*vad_offset..*vad_offset + VAD_CHUNK]);
                                if p > VAD_SPEECH_THRESHOLD {
                                    *voiced_samples += VAD_CHUNK;
                                }
                                *vad_offset += VAD_CHUNK;
                            }
                            if *voiced_samples >= LID_LIVE_VOICED_TARGET_SAMPLES
                                || buf.len() >= LID_LIVE_MAX_BUFFER_SAMPLES
                            {
                                let buffered = std::mem::take(buf);
                                let (pack_idx, lang) = self.detect_language(&buffered);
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
                                let ready = format_ready(&lang, self.packs[pack_idx].chunk_ms);
                                write_frame(writer, TAG_READY, ready.as_bytes())?;
                                let events = session.push(&buffered);
                                emit_session_events(writer, events, &mut committed_segments)?;
                                state = LiveState::Active { lang, session };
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
                        LiveState::Active { lang, mut session } => {
                            if !pcm_buf.is_empty() {
                                let ev = session.push(&pcm_buf);
                                emit_session_events(writer, ev, &mut committed_segments)?;
                            }
                            let ev = session.finish();
                            emit_session_events(writer, ev, &mut committed_segments)?;
                            lang
                        }
                        LiveState::Detecting { mut buf, .. } => {
                            buf.extend_from_slice(&pcm_buf);
                            let (pack_idx, lang) = self.detect_language(&buf);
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
                                emit_session_events(writer, ev, &mut committed_segments)?;
                            }
                            let ev = session.finish();
                            emit_session_events(writer, ev, &mut committed_segments)?;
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
                        "unexpected frame tag in live session",
                    );
                    return Ok(());
                }
            }
        }
    }

    fn run_file_session<R: Read, W: Write>(
        &self,
        start: StartRequest,
        planned: Option<(usize, String)>,
        beam: usize,
        reader: &mut R,
        writer: &mut W,
        frame_buf: &mut Vec<u8>,
    ) -> std::io::Result<()> {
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
            let Some(tag) = read_frame(reader, frame_buf)? else {
                return Ok(());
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
                            if buf.len() >= LID_FILE_MAX_BUFFER_SAMPLES {
                                let buffered = std::mem::take(buf);
                                let (pack_idx, lang) = self.detect_language(&buffered);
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
                            let (pack_idx, lang) = self.detect_language(&buf);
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
        let mut first_partial_compute_ms: Option<f64> = None;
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
                            first_partial_compute_ms = Some(elapsed_us / 1000.0);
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
            first_partial_compute_ms,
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
    pub first_partial_compute_ms: Option<f64>,
    pub partial_events: u64,
    pub committed_segments: u64,
    pub eou_events: u64,
    pub text: String,
}

fn emit_session_events<W: Write>(
    writer: &mut W,
    events: Vec<Event>,
    committed_segments: &mut u64,
) -> std::io::Result<()> {
    for ev in events {
        match ev {
            Event::Commit(words) => {
                let text = join_words(&words);
                if !text.is_empty() {
                    *committed_segments = committed_segments.saturating_add(1);
                    let json = format_commit_event("commit", &words, &text);
                    write_frame(writer, TAG_EVENT, json.as_bytes())?;
                }
            }
            Event::Replace(words) => {
                let text = join_words(&words);
                let json = format_commit_event("replace", &words, &text);
                write_frame(writer, TAG_EVENT, json.as_bytes())?;
            }
            Event::Partial { open, tail } => {
                let json = format_partial_event(&open, &tail);
                write_frame(writer, TAG_EVENT, json.as_bytes())?;
            }
            Event::Eou { at, p } => {
                let json = format_eou_event(at, p);
                write_frame(writer, TAG_EVENT, json.as_bytes())?;
            }
        }
    }
    Ok(())
}

fn drain_transcription<W: Write>(
    writer: &mut W,
    tx: &mut Transcription<'_>,
    committed_segments: &mut u64,
) -> std::io::Result<()> {
    for words in tx.by_ref() {
        let text = join_words(&words);
        if !text.is_empty() {
            *committed_segments = committed_segments.saturating_add(1);
            let json = format_commit_event("commit", &words, &text);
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
