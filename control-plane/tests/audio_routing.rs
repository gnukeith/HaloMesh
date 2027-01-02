use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;

use halomesh_control_plane::ffi::audio_resync::{
    CausalAlnumResync, causal_verify_k, normalize_alphanumeric, word_error_rate,
};
use halomesh_control_plane::ffi::audio_route::{
    AudioNodeSpec, AudioPoolBackend, AudioPoolConfig, placement_score,
};
use halomesh_control_plane::ffi::audio_stream::{
    AudioCapabilities, AudioNodeChunkJob, AudioNodeSessionJob, AudioNodeTranscribe,
    AudioNodeWorker, AudioOptions, AudioPowerMode, AudioRequest, AudioRouteError, AudioSchedule,
    AudioStreamChunk, AudioTransportKind, TranscriptMode,
};
use halomesh_control_plane::ffi::{AudioBackend, AudioError, AudioResult};

fn caps(transport: AudioTransportKind) -> AudioCapabilities {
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
        transport,
        mtls_verified: transport == AudioTransportKind::TcpMtls,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Transcribe {
        node: &'static str,
        schedule: AudioSchedule,
        language: Option<String>,
        mode: TranscriptMode,
    },
    Finish {
        node: &'static str,
        session_id: u64,
    },
}

struct MockNode {
    name: &'static str,
    capabilities: AudioCapabilities,
    calls: Mutex<Vec<Call>>,
    chunks: Mutex<Vec<(u64, u32)>>,
    cancels: Mutex<Vec<(u32, u64)>>,
    fail: AtomicBool,
}

impl MockNode {
    fn new(name: &'static str, capabilities: AudioCapabilities) -> Self {
        Self {
            name,
            capabilities,
            calls: Mutex::new(Vec::new()),
            chunks: Mutex::new(Vec::new()),
            cancels: Mutex::new(Vec::new()),
            fail: AtomicBool::new(false),
        }
    }
}

impl AudioNodeWorker for MockNode {
    fn capabilities(&self) -> AudioCapabilities {
        self.capabilities.clone()
    }

    fn transcribe(&self, job: &AudioNodeTranscribe<'_>) -> Result<AudioResult, AudioRouteError> {
        if self.fail.load(Ordering::Acquire) {
            return Err(AudioRouteError::NodeFailed("npu fault".to_owned()));
        }
        self.calls.lock().expect("calls").push(Call::Transcribe {
            node: self.name,
            schedule: job.schedule,
            language: job.options.language.clone(),
            mode: job.options.transcript_mode,
        });
        Ok(AudioResult {
            text: format!("{}:{}", self.name, job.bytes.len()),
        })
    }

    fn open_session(&self, _job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
        Ok(())
    }

    fn push_chunk(&self, job: &AudioNodeChunkJob<'_>) -> Result<(), AudioRouteError> {
        self.chunks
            .lock()
            .expect("chunks")
            .push((job.session_id, job.chunk_seq));
        Ok(())
    }

    fn finish_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<String, AudioRouteError> {
        self.calls.lock().expect("calls").push(Call::Finish {
            node: self.name,
            session_id: job.session_id,
        });
        Ok(format!("{}:session-{}", self.name, job.session_id))
    }

    fn cancel_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
        self.cancels
            .lock()
            .expect("cancels")
            .push((job.user_id, job.session_id));
        Ok(())
    }
}

fn make_pool(
    config: AudioPoolConfig,
    transport: AudioTransportKind,
) -> (AudioPoolBackend, [Arc<MockNode>; 3]) {
    let nodes = [
        Arc::new(MockNode::new("npu-a", caps(transport))),
        Arc::new(MockNode::new("npu-b", caps(transport))),
        Arc::new(MockNode::new("npu-c", caps(transport))),
    ];
    let specs = nodes
        .iter()
        .map(|node| AudioNodeSpec {
            node_id: node.name.to_owned(),
            transport,
            worker: node.clone(),
        })
        .collect();
    let pool = AudioPoolBackend::open(specs, config).expect("pool open");
    (pool, nodes)
}

fn request(user_id: u32, bytes: &[u8], options: AudioOptions) -> AudioRequest {
    AudioRequest {
        user_id,
        session_id: None,
        model: "audio-model".to_owned(),
        filename: "clip.wav".to_owned(),
        bytes: Bytes::copy_from_slice(bytes),
        options,
    }
}

#[test]
fn sticky_three_npu_routing_and_missing_capability_fail_closed() {
    let (pool, _nodes) = make_pool(AudioPoolConfig::default(), AudioTransportKind::LocalIpc);
    assert_eq!(pool.node_count(), 3);
    assert_eq!(pool.node_ids(), vec!["npu-a", "npu-b", "npu-c"]);
    let mut handles = Vec::new();
    for session in 0..7u64 {
        handles.push(
            pool.open_stream(
                100 + session as u32,
                session,
                AudioOptions {
                    language: Some("en".to_owned()),
                    transcript_mode: TranscriptMode::Verbatim,
                },
            )
            .expect("open stream"),
        );
    }
    let pinned: Vec<usize> = handles
        .iter()
        .map(|handle| pool.pinned_node(handle).expect("pinned"))
        .collect();
    assert_eq!(pinned, vec![0, 1, 2, 0, 1, 2, 0]);
    for handle in &handles {
        pool.push_chunk(
            handle,
            AudioStreamChunk {
                chunk_seq: 0,
                pcm: Bytes::from_static(&[7u8; 320]),
                sample_count: 160,
            },
        )
        .expect("push");
    }
    let finished = pool.finish_stream(&handles[0]).expect("finish");
    assert_eq!(finished.text, "npu-a:session-0");

    // Missing node capability, wrong node count, and RDMA/plain transport all
    // fail closed at pool construction.
    let mut bad_caps = caps(AudioTransportKind::LocalIpc);
    bad_caps.power_pacing = false;
    let bad = Arc::new(MockNode::new("bad", bad_caps));
    let specs = vec![
        AudioNodeSpec {
            node_id: "bad".to_owned(),
            transport: AudioTransportKind::LocalIpc,
            worker: bad,
        },
        AudioNodeSpec {
            node_id: "b".to_owned(),
            transport: AudioTransportKind::LocalIpc,
            worker: Arc::new(MockNode::new("b", caps(AudioTransportKind::LocalIpc))),
        },
        AudioNodeSpec {
            node_id: "c".to_owned(),
            transport: AudioTransportKind::LocalIpc,
            worker: Arc::new(MockNode::new("c", caps(AudioTransportKind::LocalIpc))),
        },
    ];
    assert!(matches!(
        AudioPoolBackend::open(specs, AudioPoolConfig::default()),
        Err(AudioRouteError::CapabilityMissing(_))
    ));
    assert!(matches!(
        AudioPoolBackend::open(Vec::new(), AudioPoolConfig::default()),
        Err(AudioRouteError::CapabilityMissing(_))
    ));
    assert!(matches!(
        AudioTransportKind::parse("rdma"),
        Err(AudioRouteError::InsecureTransport(_))
    ));
    assert!(matches!(
        AudioTransportKind::parse("tcp"),
        Err(AudioRouteError::InsecureTransport(_))
    ));
    assert_eq!(placement_score(3, 2, 50), 3 * 50 + 2 * 100 + 50);
}

#[test]
fn tenant_isolation_quota_ordering_and_cancellation_are_preserved() {
    let (pool, nodes) = make_pool(
        AudioPoolConfig {
            max_streams_per_user: 2,
            ..AudioPoolConfig::default()
        },
        AudioTransportKind::LocalIpc,
    );
    let handle = pool
        .open_stream(10, 42, AudioOptions::default())
        .expect("open");
    let foreign = halomesh_control_plane::ffi::audio_stream::AudioStreamHandle {
        user_id: 11,
        ..handle
    };
    assert!(matches!(
        pool.push_chunk(
            &foreign,
            AudioStreamChunk {
                chunk_seq: 0,
                pcm: Bytes::from_static(&[1, 2, 3]),
                sample_count: 160,
            }
        ),
        Err(AudioRouteError::InvalidRequest(_))
    ));
    assert!(matches!(
        pool.finish_stream(&foreign),
        Err(AudioRouteError::InvalidRequest(_))
    ));
    assert!(matches!(
        pool.cancel_stream(&foreign),
        Err(AudioRouteError::InvalidRequest(_))
    ));
    assert!(matches!(
        pool.push_chunk(
            &handle,
            AudioStreamChunk {
                chunk_seq: 1,
                pcm: Bytes::from_static(&[1, 2, 3]),
                sample_count: 160,
            }
        ),
        Err(AudioRouteError::InvalidRequest(_))
    ));
    pool.push_chunk(
        &handle,
        AudioStreamChunk {
            chunk_seq: 0,
            pcm: Bytes::from_static(&[1, 2, 3]),
            sample_count: 160,
        },
    )
    .expect("ordered chunk 0");
    pool.push_chunk(
        &handle,
        AudioStreamChunk {
            chunk_seq: 1,
            pcm: Bytes::from_static(&[1, 2, 3]),
            sample_count: 160,
        },
    )
    .expect("ordered chunk 1");
    let second = pool
        .open_stream(10, 43, AudioOptions::default())
        .expect("second stream");
    assert!(matches!(
        pool.open_stream(10, 44, AudioOptions::default()),
        Err(AudioRouteError::Busy(_))
    ));
    pool.cancel_stream(&handle).expect("cancel");
    assert!(
        nodes
            .iter()
            .any(|node| node.cancels.lock().expect("cancels").contains(&(10, 42)))
    );
    assert!(
        pool.finish_stream(&handle).is_err(),
        "cancelled stream cannot finish"
    );
    pool.open_stream(10, 44, AudioOptions::default())
        .expect("cancelled stream releases quota");
    let _ = second;
    // The other tenant can reuse the same session id without observing the
    // first tenant's stream.
    pool.open_stream(11, 42, AudioOptions::default())
        .expect("tenant-scoped session id");
}

#[test]
fn scheduling_budget_and_explicit_options_flow_to_worker() {
    let (pool, nodes) = make_pool(AudioPoolConfig::default(), AudioTransportKind::LocalIpc);
    pool.set_active_gpu_slots(1);
    let options = AudioOptions {
        language: Some("en".to_owned()),
        transcript_mode: TranscriptMode::Clean,
    };
    let audio = Arc::new(pool);
    let backend: Arc<dyn AudioBackend> = audio.clone();
    let result = backend
        .transcribe_with_options(request(7, b"audio-bytes", options.clone()))
        .expect("transcribe");
    assert_eq!(result.text, "npu-a:11");
    let calls = nodes[0].calls.lock().expect("calls");
    let Some(Call::Transcribe {
        schedule,
        language,
        mode,
        ..
    }) = calls.last()
    else {
        panic!("transcribe call missing");
    };
    assert_eq!(schedule.power_mode, AudioPowerMode::Dpm0);
    assert!((1..=2).contains(&schedule.columns));
    assert_eq!(schedule.max_bytes_per_sec, Some(1_200_000_000));
    assert_eq!(language.as_deref(), Some("en"));
    assert_eq!(*mode, TranscriptMode::Clean);
    drop(calls);

    audio.set_active_gpu_slots(0);
    let result = backend
        .transcribe_with_options(request(7, b"audio-bytes", options))
        .expect("transcribe idle");
    assert!(result.text.ends_with(":11"));
    let idle_schedule = nodes
        .iter()
        .filter_map(|node| {
            node.calls
                .lock()
                .expect("calls")
                .iter()
                .rev()
                .find_map(|call| match call {
                    Call::Transcribe { schedule, .. } => Some(*schedule),
                    Call::Finish { .. } => None,
                })
        })
        .next()
        .expect("idle transcribe call");
    assert_eq!(idle_schedule.power_mode, AudioPowerMode::Dpm7);
    assert_eq!(idle_schedule.columns, 8);
    assert_eq!(idle_schedule.max_bytes_per_sec, None);

    // Legacy backends without explicit options fail closed rather than
    // silently dropping language/mode.
    struct Legacy;
    impl AudioBackend for Legacy {
        fn transcribe(
            &self,
            _user_id: u32,
            _model: &str,
            _filename: &str,
            _bytes: &[u8],
        ) -> Result<AudioResult, AudioError> {
            Ok(AudioResult {
                text: "legacy".to_owned(),
            })
        }
    }
    let error = Legacy
        .transcribe_with_options(request(7, b"x", AudioOptions::default()))
        .expect_err("legacy must fail closed");
    assert!(matches!(error, AudioError::Failed(_)));
}

#[test]
fn causal_alphanumeric_resync_public_api_beats_naive_and_keeps_zero_wer() {
    let decoder = [
        "▁Hey",
        ",",
        "▁I",
        "▁don",
        "'",
        "t",
        "▁think",
        "▁we",
        "▁should",
        "▁deploy",
        "▁that",
        "▁change",
        "▁today",
        ".",
    ];
    let ctc = [
        "▁hey",
        "▁i",
        "▁dont",
        "▁think",
        "▁we",
        "▁should",
        "▁deploy",
        "▁that",
        "▁change",
        "▁today",
    ];
    let vocab = ["▁Hey", "▁I"];
    assert_eq!(normalize_alphanumeric("Hey, I don't!"), "heyidont");
    assert!(causal_verify_k(1).is_err());
    assert_eq!(causal_verify_k(8), Ok(8));

    let mut resync = CausalAlnumResync::new(ctc);
    let mut index = 0usize;
    let mut causal_passes = 0usize;
    let mut output = Vec::new();
    while index < decoder.len() {
        let draft = resync.next_draft(8, true, |token| vocab.contains(&token));
        causal_passes += 1;
        let mut matched = 0usize;
        for (offset, candidate) in draft.iter().enumerate() {
            if index + offset >= decoder.len() || candidate != decoder[index + offset] {
                break;
            }
            matched += 1;
        }
        let emitted = (matched + 1).min(decoder.len() - index);
        output.extend_from_slice(&decoder[index..index + emitted]);
        resync.observe_emitted(&decoder[index..index + emitted]);
        index += emitted;
    }
    assert_eq!(output, decoder);
    let transcript: String = output
        .iter()
        .map(|token| token.replace('▁', " "))
        .collect::<Vec<_>>()
        .join("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(
        word_error_rate(
            "Hey, I don't think we should deploy that change today.",
            &transcript
        ),
        0.0
    );

    // Naive cursor stepping stalls on case and punctuation and takes more
    // passes; production resync must not use it.
    let mut naive_cursor = 0usize;
    let mut naive_index = 0usize;
    let mut naive_passes = 0usize;
    while naive_index < decoder.len() {
        let end = (naive_cursor + 7).min(ctc.len());
        let draft = &ctc[naive_cursor.min(ctc.len())..end];
        naive_passes += 1;
        let mut matched = 0usize;
        for (offset, candidate) in draft.iter().enumerate() {
            if naive_index + offset >= decoder.len() || *candidate != decoder[naive_index + offset]
            {
                break;
            }
            matched += 1;
        }
        let emitted = (matched + 1).min(decoder.len() - naive_index);
        naive_cursor += emitted;
        naive_index += emitted;
    }
    assert!(
        causal_passes < naive_passes,
        "causal={causal_passes} naive={naive_passes}"
    );
}
