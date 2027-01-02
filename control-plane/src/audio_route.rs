//! Sticky 3-NPU audio routing with bounded per-node queues, tenant-scoped
//! sessions, cancellation, bulk-upload isolation, and explicit capability
//! budgeting.
//!
//! There is no gateway-global audio call lock. Each node serializes its own
//! worker through a bounded FIFO queue; different NPU nodes execute
//! concurrently. Streaming sessions are pinned to the node selected at open and
//! are never migrated after a node failure.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

use bytes::Bytes;

use super::audio_stream::*;
use super::{AudioBackend, AudioError, AudioResult};

/// Fixed-point placement score matching `active_streams + 2 * active_bulk +
/// ewma_queue_ms / 50` scaled by 50.
pub fn placement_score(active_streams: u32, active_bulk: u32, ewma_queue_ms: u32) -> u64 {
    u64::from(active_streams) * 50 + u64::from(active_bulk) * 100 + u64::from(ewma_queue_ms)
}

#[derive(Clone, Debug)]
pub struct AudioPoolConfig {
    pub max_queue_depth: usize,
    pub max_sessions: usize,
    pub max_streams_per_user: usize,
}

impl Default for AudioPoolConfig {
    fn default() -> Self {
        Self {
            max_queue_depth: AUDIO_DEFAULT_MAX_QUEUE_DEPTH,
            max_sessions: AUDIO_DEFAULT_MAX_SESSIONS,
            max_streams_per_user: AUDIO_DEFAULT_MAX_STREAMS_PER_USER,
        }
    }
}

pub struct AudioNodeSpec {
    pub node_id: String,
    pub transport: AudioTransportKind,
    pub worker: Arc<dyn AudioNodeWorker>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum QueuePriority {
    Control,
    Interactive,
    Bulk,
}

struct QueueEntry {
    id: u64,
    priority: QueuePriority,
    cancel: Arc<AtomicBool>,
}

struct NodeQueueState {
    control: VecDeque<QueueEntry>,
    interactive: VecDeque<QueueEntry>,
    bulk: VecDeque<QueueEntry>,
    running: bool,
    closed: bool,
    next_id: u64,
}

impl NodeQueueState {
    fn waiting_len(&self) -> usize {
        self.control.len() + self.interactive.len() + self.bulk.len()
    }

    fn outstanding_len(&self) -> usize {
        self.waiting_len() + usize::from(self.running)
    }

    fn push(&mut self, entry: QueueEntry) {
        match entry.priority {
            QueuePriority::Control => self.control.push_back(entry),
            QueuePriority::Interactive => self.interactive.push_back(entry),
            QueuePriority::Bulk => self.bulk.push_back(entry),
        }
    }

    fn peek_id(&self) -> Option<u64> {
        self.control
            .front()
            .or_else(|| self.interactive.front())
            .or_else(|| self.bulk.front())
            .map(|entry| entry.id)
    }

    fn pop_next(&mut self) -> Option<QueueEntry> {
        self.control
            .pop_front()
            .or_else(|| self.interactive.pop_front())
            .or_else(|| self.bulk.pop_front())
    }

    fn remove_id(&mut self, id: u64) {
        self.control.retain(|entry| entry.id != id);
        self.interactive.retain(|entry| entry.id != id);
        self.bulk.retain(|entry| entry.id != id);
    }

    fn prune_cancelled(&mut self) -> bool {
        let before = self.waiting_len();
        self.control
            .retain(|entry| !entry.cancel.load(Ordering::Acquire));
        self.interactive
            .retain(|entry| !entry.cancel.load(Ordering::Acquire));
        self.bulk
            .retain(|entry| !entry.cancel.load(Ordering::Acquire));
        self.waiting_len() != before
    }
}

struct NodeQueue {
    max_depth: usize,
    state: Mutex<NodeQueueState>,
    cv: Condvar,
}

struct NodeLease {
    queue: Arc<NodeQueue>,
}

impl Drop for NodeLease {
    fn drop(&mut self) {
        let mut state = self
            .queue
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.running = false;
        self.queue.cv.notify_all();
    }
}

impl NodeQueue {
    fn new(max_depth: usize) -> Self {
        Self {
            max_depth,
            state: Mutex::new(NodeQueueState {
                control: VecDeque::new(),
                interactive: VecDeque::new(),
                bulk: VecDeque::new(),
                running: false,
                closed: false,
                next_id: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn acquire(
        self: &Arc<Self>,
        priority: QueuePriority,
        cancel: Arc<AtomicBool>,
    ) -> Result<NodeLease, AudioRouteError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.closed {
            return Err(AudioRouteError::Unavailable);
        }
        if priority != QueuePriority::Control && state.outstanding_len() >= self.max_depth {
            return Err(AudioRouteError::Busy(format!(
                "audio node queue depth {} reached",
                self.max_depth
            )));
        }
        let id = state.next_id;
        state.next_id = state.next_id.wrapping_add(1);
        state.push(QueueEntry {
            id,
            priority,
            cancel: Arc::clone(&cancel),
        });
        loop {
            if priority != QueuePriority::Control && cancel.load(Ordering::Acquire) {
                state.remove_id(id);
                self.cv.notify_all();
                return Err(AudioRouteError::Cancelled);
            }
            if state.closed {
                state.remove_id(id);
                self.cv.notify_all();
                return Err(AudioRouteError::Unavailable);
            }
            if !state.running && state.peek_id() == Some(id) {
                state.pop_next();
                state.running = true;
                return Ok(NodeLease {
                    queue: Arc::clone(self),
                });
            }
            if state.prune_cancelled() {
                self.cv.notify_all();
                continue;
            }
            state = self
                .cv
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn wake(&self) {
        // Take the queue lock before notifying so a concurrent `acquire`
        // cannot check its cancellation flag and then sleep on a lost wake.
        let _state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.cv.notify_all();
    }

    fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.closed = true;
        self.cv.notify_all();
    }

    #[cfg(test)]
    fn stats(&self) -> (usize, bool) {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (state.waiting_len(), state.running)
    }
}

struct Node {
    index: usize,
    node_id: String,
    worker: Arc<dyn AudioNodeWorker>,
    capabilities: AudioCapabilities,
    queue: Arc<NodeQueue>,
    healthy: AtomicBool,
}

impl Node {
    fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    fn schedule(&self, active_gpu_slots: u32) -> Result<AudioSchedule, AudioRouteError> {
        if !self.is_healthy() {
            return Err(AudioRouteError::Unavailable);
        }
        self.capabilities.schedule(active_gpu_slots)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct NodeLoad {
    active_streams: u32,
    active_short: u32,
    active_bulk: u32,
    ewma_queue_ms: u32,
}

impl NodeLoad {
    fn interactive(&self) -> u32 {
        self.active_streams.saturating_add(self.active_short)
    }

    fn score(&self) -> u64 {
        placement_score(self.interactive(), self.active_bulk, self.ewma_queue_ms)
    }

    fn update_ewma(&mut self, sample_ms: u32) {
        let sample = u64::from(sample_ms).min(u64::from(u32::MAX) / 8);
        self.ewma_queue_ms = ((u64::from(self.ewma_queue_ms) * 7 + sample) / 8) as u32;
    }
}

#[derive(Default)]
struct StreamProgress {
    next_seq: u32,
    chunks: u32,
    samples: u32,
    bytes: usize,
    finished: bool,
}

struct StreamState {
    handle: AudioStreamHandle,
    node_index: usize,
    options: AudioOptions,
    cancel: Arc<AtomicBool>,
    progress: Mutex<StreamProgress>,
}

struct PoolState {
    sessions: HashMap<(u32, u64), Arc<StreamState>>,
    user_counts: HashMap<u32, usize>,
    loads: Vec<NodeLoad>,
    next_generation: u64,
}

pub struct AudioPoolBackend {
    nodes: Vec<Arc<Node>>,
    config: AudioPoolConfig,
    state: Mutex<PoolState>,
    active_gpu_slots: AtomicU32,
    closed: AtomicBool,
}

impl AudioPoolBackend {
    pub fn open(
        specs: Vec<AudioNodeSpec>,
        config: AudioPoolConfig,
    ) -> Result<Self, AudioRouteError> {
        if specs.len() != AUDIO_CLUSTER_NODES {
            return Err(AudioRouteError::CapabilityMissing(format!(
                "audio pool requires exactly {AUDIO_CLUSTER_NODES} NPU nodes, got {}",
                specs.len()
            )));
        }
        if config.max_queue_depth == 0
            || config.max_sessions == 0
            || config.max_streams_per_user == 0
        {
            return Err(AudioRouteError::InvalidRequest(
                "audio pool limits must be positive".to_owned(),
            ));
        }
        let mut ids = HashSet::new();
        let mut nodes = Vec::with_capacity(specs.len());
        for (index, spec) in specs.into_iter().enumerate() {
            if spec.node_id.trim().is_empty() || spec.node_id.len() > 64 {
                return Err(AudioRouteError::InvalidRequest(
                    "audio node id must be 1..=64 bytes".to_owned(),
                ));
            }
            if !ids.insert(spec.node_id.clone()) {
                return Err(AudioRouteError::InvalidRequest(format!(
                    "duplicate audio node id {:?}",
                    spec.node_id
                )));
            }
            let capabilities = spec.worker.capabilities();
            capabilities.validate(spec.transport)?;
            nodes.push(Arc::new(Node {
                index,
                node_id: spec.node_id,
                worker: spec.worker,
                capabilities,
                queue: Arc::new(NodeQueue::new(config.max_queue_depth)),
                healthy: AtomicBool::new(true),
            }));
        }
        Ok(Self {
            nodes,
            config,
            state: Mutex::new(PoolState {
                sessions: HashMap::new(),
                user_counts: HashMap::new(),
                loads: vec![NodeLoad::default(); AUDIO_CLUSTER_NODES],
                next_generation: 0,
            }),
            active_gpu_slots: AtomicU32::new(0),
            closed: AtomicBool::new(false),
        })
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn node_ids(&self) -> Vec<&str> {
        self.nodes
            .iter()
            .map(|node| node.node_id.as_str())
            .collect()
    }

    pub fn set_active_gpu_slots(&self, active_slots: u32) {
        self.active_gpu_slots.store(active_slots, Ordering::Release);
    }

    pub fn active_gpu_slots(&self) -> u32 {
        self.active_gpu_slots.load(Ordering::Acquire)
    }

    pub fn set_node_healthy(
        &self,
        node_index: usize,
        healthy: bool,
    ) -> Result<(), AudioRouteError> {
        let Some(node) = self.nodes.get(node_index) else {
            return Err(AudioRouteError::InvalidRequest(format!(
                "audio node index {node_index} out of range"
            )));
        };
        node.healthy.store(healthy, Ordering::Release);
        if !healthy {
            for node in &self.nodes {
                node.queue.wake();
            }
        }
        Ok(())
    }

    pub fn node_health(&self) -> Vec<bool> {
        self.nodes.iter().map(|node| node.is_healthy()).collect()
    }

    pub fn pinned_node(&self, handle: &AudioStreamHandle) -> Result<usize, AudioRouteError> {
        Ok(self.session_for(handle)?.node_index)
    }

    pub fn open_stream(
        &self,
        user_id: u32,
        session_id: u64,
        options: AudioOptions,
    ) -> Result<AudioStreamHandle, AudioRouteError> {
        self.ensure_open()?;
        options.validate()?;
        let (handle, stream, node_index) = {
            let mut state = self.lock_state()?;
            let key = (user_id, session_id);
            if state.sessions.contains_key(&key) {
                return Err(AudioRouteError::InvalidRequest(
                    "audio stream session is already active".to_owned(),
                ));
            }
            if state.sessions.len() >= self.config.max_sessions {
                return Err(AudioRouteError::Busy(
                    "audio session capacity reached".to_owned(),
                ));
            }
            let user_active = state.user_counts.get(&user_id).copied().unwrap_or(0);
            if user_active >= self.config.max_streams_per_user {
                return Err(AudioRouteError::Busy(
                    "per-user audio stream quota reached".to_owned(),
                ));
            }
            let node_index = choose_node(&self.nodes, &state, false)?;
            let generation = state.next_generation.checked_add(1).ok_or_else(|| {
                AudioRouteError::Worker("audio stream generation overflow".to_owned())
            })?;
            state.next_generation = generation;
            let handle = AudioStreamHandle {
                user_id,
                session_id,
                generation,
            };
            let stream = Arc::new(StreamState {
                handle,
                node_index,
                options,
                cancel: Arc::new(AtomicBool::new(false)),
                progress: Mutex::new(StreamProgress::default()),
            });
            state.sessions.insert(key, Arc::clone(&stream));
            *state.user_counts.entry(user_id).or_insert(0) += 1;
            state.loads[node_index].active_streams += 1;
            (handle, stream, node_index)
        };
        if let Err(error) = self.dispatch_session_open(&stream, node_index) {
            stream.cancel.store(true, Ordering::Release);
            self.release_session(&handle);
            self.note_node_error(node_index, &error);
            return Err(error);
        }
        Ok(handle)
    }

    fn dispatch_session_open(
        &self,
        stream: &Arc<StreamState>,
        node_index: usize,
    ) -> Result<(), AudioRouteError> {
        let node = &self.nodes[node_index];
        let schedule = node.schedule(self.active_gpu_slots())?;
        let _lease = node
            .queue
            .acquire(QueuePriority::Interactive, Arc::clone(&stream.cancel))?;
        if !node.is_healthy() {
            return Err(AudioRouteError::Unavailable);
        }
        let job = AudioNodeSessionJob {
            user_id: stream.handle.user_id,
            session_id: stream.handle.session_id,
            options: &stream.options,
            schedule,
        };
        node.worker.open_session(&job)
    }

    pub fn push_chunk(
        &self,
        handle: &AudioStreamHandle,
        chunk: AudioStreamChunk,
    ) -> Result<(), AudioRouteError> {
        self.ensure_open()?;
        chunk.validate()?;
        let stream = self.session_for(handle)?;
        let node = &self.nodes[stream.node_index];
        let mut progress = stream
            .progress
            .lock()
            .map_err(|_| AudioRouteError::Worker("audio stream state lock poisoned".to_owned()))?;
        if stream.cancel.load(Ordering::Acquire) {
            return Err(AudioRouteError::Cancelled);
        }
        if progress.finished {
            return Err(AudioRouteError::InvalidRequest(
                "audio stream is already finished".to_owned(),
            ));
        }
        if chunk.chunk_seq != progress.next_seq {
            return Err(AudioRouteError::InvalidRequest(format!(
                "audio chunk sequence out of order: expected {}, got {}",
                progress.next_seq, chunk.chunk_seq
            )));
        }
        let new_samples = progress
            .samples
            .checked_add(chunk.sample_count)
            .filter(|samples| *samples <= AUDIO_MAX_SESSION_SAMPLES)
            .ok_or_else(|| {
                AudioRouteError::InvalidRequest("audio stream exceeds 35 s sample cap".to_owned())
            })?;
        let new_bytes = progress
            .bytes
            .checked_add(chunk.pcm.len())
            .filter(|bytes| *bytes <= AUDIO_MAX_STREAM_BYTES)
            .ok_or_else(|| {
                AudioRouteError::InvalidRequest("audio stream exceeds 35 s PCM byte cap".to_owned())
            })?;
        let schedule = node.schedule(self.active_gpu_slots())?;
        let lease = node
            .queue
            .acquire(QueuePriority::Interactive, Arc::clone(&stream.cancel))?;
        if !node.is_healthy() {
            return Err(AudioRouteError::Unavailable);
        }
        if stream.cancel.load(Ordering::Acquire) {
            return Err(AudioRouteError::Cancelled);
        }
        let job = AudioNodeChunkJob {
            user_id: handle.user_id,
            session_id: handle.session_id,
            chunk_seq: chunk.chunk_seq,
            pcm: &chunk.pcm,
            sample_count: chunk.sample_count,
            schedule,
        };
        let result = node.worker.push_chunk(&job);
        drop(lease);
        match result {
            Ok(()) if stream.cancel.load(Ordering::Acquire) => Err(AudioRouteError::Cancelled),
            Ok(()) => {
                progress.next_seq += 1;
                progress.chunks += 1;
                progress.samples = new_samples;
                progress.bytes = new_bytes;
                Ok(())
            }
            Err(error) => {
                self.note_node_error(stream.node_index, &error);
                Err(error)
            }
        }
    }

    pub fn finish_stream(
        &self,
        handle: &AudioStreamHandle,
    ) -> Result<AudioResult, AudioRouteError> {
        self.ensure_open()?;
        let stream = self.session_for(handle)?;
        let node = &self.nodes[stream.node_index];
        let mut progress = stream
            .progress
            .lock()
            .map_err(|_| AudioRouteError::Worker("audio stream state lock poisoned".to_owned()))?;
        if stream.cancel.load(Ordering::Acquire) {
            return Err(AudioRouteError::Cancelled);
        }
        if progress.finished {
            return Err(AudioRouteError::InvalidRequest(
                "audio stream is already finished".to_owned(),
            ));
        }
        if progress.chunks == 0 {
            return Err(AudioRouteError::InvalidRequest(
                "audio stream has no chunks".to_owned(),
            ));
        }
        let schedule = node.schedule(self.active_gpu_slots())?;
        let lease = node
            .queue
            .acquire(QueuePriority::Interactive, Arc::clone(&stream.cancel))?;
        if !node.is_healthy() {
            return Err(AudioRouteError::Unavailable);
        }
        if stream.cancel.load(Ordering::Acquire) {
            return Err(AudioRouteError::Cancelled);
        }
        let job = AudioNodeSessionJob {
            user_id: handle.user_id,
            session_id: handle.session_id,
            options: &stream.options,
            schedule,
        };
        let result = node.worker.finish_session(&job);
        drop(lease);
        match result {
            Ok(_) if stream.cancel.load(Ordering::Acquire) => {
                self.release_session(handle);
                Err(AudioRouteError::Cancelled)
            }
            Ok(text) => {
                progress.finished = true;
                drop(progress);
                self.release_session(handle);
                Ok(AudioResult { text })
            }
            Err(error) => {
                self.note_node_error(stream.node_index, &error);
                Err(error)
            }
        }
    }

    pub fn cancel_stream(&self, handle: &AudioStreamHandle) -> Result<(), AudioRouteError> {
        self.ensure_open()?;
        let stream = self.session_for(handle)?;
        stream.cancel.store(true, Ordering::Release);
        self.release_session(handle);
        let node = &self.nodes[stream.node_index];
        node.queue.wake();
        let schedule = node.capabilities.schedule(self.active_gpu_slots())?;
        let job = AudioNodeSessionJob {
            user_id: handle.user_id,
            session_id: handle.session_id,
            options: &stream.options,
            schedule,
        };
        // Out-of-band cancellation must not wait behind queued or in-flight
        // work. The cancellation token was already raised and the node queue
        // woken above; `cancel_session` implementations are Sync and must
        // tolerate a concurrent call.
        let result = node.worker.cancel_session(&job);
        if let Err(error) = &result {
            self.note_node_error(stream.node_index, error);
        }
        result
    }

    pub fn transcribe_routed(
        &self,
        request: &AudioRequest,
    ) -> Result<AudioResult, AudioRouteError> {
        self.ensure_open()?;
        request.validate()?;
        let bulk = request.is_bulk();
        let priority = if bulk {
            QueuePriority::Bulk
        } else {
            QueuePriority::Interactive
        };
        let node_index = {
            let mut state = self.lock_state()?;
            let node_index = choose_node(&self.nodes, &state, bulk)?;
            if bulk {
                state.loads[node_index].active_bulk += 1;
            } else {
                state.loads[node_index].active_short += 1;
            }
            node_index
        };
        let started = Instant::now();
        let node = &self.nodes[node_index];
        let outcome: Result<(AudioResult, u32), AudioRouteError> = (|| {
            let schedule = node.schedule(self.active_gpu_slots())?;
            let lease = node
                .queue
                .acquire(priority, Arc::new(AtomicBool::new(false)))?;
            let waited_ms = started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32;
            if !node.is_healthy() {
                return Err(AudioRouteError::Unavailable);
            }
            let job = AudioNodeTranscribe {
                user_id: request.user_id,
                session_id: request.session_id,
                model: &request.model,
                filename: &request.filename,
                bytes: &request.bytes,
                options: &request.options,
                schedule,
            };
            let result = node.worker.transcribe(&job);
            drop(lease);
            match result {
                Ok(audio) => Ok((audio, waited_ms)),
                Err(error) => {
                    self.note_node_error(node_index, &error);
                    Err(error)
                }
            }
        })();
        if let Ok(mut state) = self.state.lock() {
            let load = &mut state.loads[node_index];
            if bulk {
                load.active_bulk = load.active_bulk.saturating_sub(1);
            } else {
                load.active_short = load.active_short.saturating_sub(1);
            }
            if let Ok((_, waited_ms)) = &outcome {
                load.update_ewma(*waited_ms);
            }
        }
        outcome.map(|(audio, _)| audio)
    }

    fn ensure_open(&self) -> Result<(), AudioRouteError> {
        if self.closed.load(Ordering::Acquire) {
            Err(AudioRouteError::Unavailable)
        } else {
            Ok(())
        }
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, PoolState>, AudioRouteError> {
        self.state
            .lock()
            .map_err(|_| AudioRouteError::Worker("audio pool state lock poisoned".to_owned()))
    }

    fn session_for(&self, handle: &AudioStreamHandle) -> Result<Arc<StreamState>, AudioRouteError> {
        let state = self.lock_state()?;
        let key = (handle.user_id, handle.session_id);
        let Some(stream) = state.sessions.get(&key) else {
            return Err(AudioRouteError::InvalidRequest(
                "audio stream session is not active".to_owned(),
            ));
        };
        if stream.handle.generation != handle.generation {
            return Err(AudioRouteError::InvalidRequest(
                "audio stream handle is stale".to_owned(),
            ));
        }
        Ok(Arc::clone(stream))
    }

    fn release_session(&self, handle: &AudioStreamHandle) -> bool {
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        let key = (handle.user_id, handle.session_id);
        let Some(stream) = state.sessions.get(&key) else {
            return false;
        };
        if stream.handle.generation != handle.generation {
            return false;
        }
        let node_index = stream.node_index;
        state.sessions.remove(&key);
        if let Some(count) = state.user_counts.get_mut(&handle.user_id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.user_counts.remove(&handle.user_id);
            }
        }
        let load = &mut state.loads[node_index];
        load.active_streams = load.active_streams.saturating_sub(1);
        true
    }

    fn note_node_error(&self, node_index: usize, error: &AudioRouteError) {
        if matches!(
            error,
            AudioRouteError::Unavailable | AudioRouteError::NodeFailed(_)
        ) && let Some(node) = self.nodes.get(node_index)
        {
            node.healthy.store(false, Ordering::Release);
        }
    }
}

impl AudioBackend for AudioPoolBackend {
    fn transcribe(
        &self,
        user_id: u32,
        model: &str,
        filename: &str,
        bytes: &[u8],
    ) -> Result<AudioResult, AudioError> {
        let request = AudioRequest {
            user_id,
            session_id: None,
            model: model.to_owned(),
            filename: filename.to_owned(),
            bytes: Bytes::copy_from_slice(bytes),
            options: AudioOptions::default(),
        };
        self.transcribe_routed(&request).map_err(AudioError::from)
    }

    fn transcribe_with_options(&self, request: AudioRequest) -> Result<AudioResult, AudioError> {
        self.transcribe_routed(&request).map_err(AudioError::from)
    }

    fn is_available(&self) -> bool {
        !self.closed.load(Ordering::Acquire) && self.nodes.iter().any(|node| node.is_healthy())
    }
}

impl Drop for AudioPoolBackend {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(mut state) = self.state.lock() {
            for stream in state.sessions.values() {
                stream.cancel.store(true, Ordering::Release);
            }
            state.sessions.clear();
            state.user_counts.clear();
            for load in &mut state.loads {
                *load = NodeLoad::default();
            }
        }
        for node in &self.nodes {
            node.queue.close();
        }
    }
}

fn choose_node(
    nodes: &[Arc<Node>],
    state: &PoolState,
    bulk: bool,
) -> Result<usize, AudioRouteError> {
    let mut best: Option<(usize, (u64, u64, u64))> = None;
    for node in nodes {
        if !node.is_healthy() {
            continue;
        }
        let load = state.loads[node.index];
        let key = if bulk {
            (
                u64::from(load.interactive()),
                u64::from(load.active_bulk),
                u64::from(load.ewma_queue_ms),
            )
        } else {
            (load.score(), 0, 0)
        };
        if best.is_none_or(|(best_index, best_key)| {
            key < best_key || (key == best_key && node.index < best_index)
        }) {
            best = Some((node.index, key));
        }
    }
    best.map(|(index, _)| index)
        .ok_or(AudioRouteError::Unavailable)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use super::*;

    fn valid_caps(transport: AudioTransportKind) -> AudioCapabilities {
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

    struct RecordingWorker {
        node_id: String,
        caps: AudioCapabilities,
        calls: Mutex<Vec<(String, AudioSchedule)>>,
        chunks: Mutex<Vec<(String, u32)>>,
        cancels: Mutex<Vec<(u32, u64)>>,
        fail_with: Option<AudioRouteError>,
    }

    impl RecordingWorker {
        fn new(node_id: &str, caps: AudioCapabilities) -> Self {
            Self {
                node_id: node_id.to_owned(),
                caps,
                calls: Mutex::new(Vec::new()),
                chunks: Mutex::new(Vec::new()),
                cancels: Mutex::new(Vec::new()),
                fail_with: None,
            }
        }
    }

    impl AudioNodeWorker for RecordingWorker {
        fn capabilities(&self) -> AudioCapabilities {
            self.caps.clone()
        }

        fn transcribe(
            &self,
            job: &AudioNodeTranscribe<'_>,
        ) -> Result<AudioResult, AudioRouteError> {
            if let Some(error) = &self.fail_with {
                return Err(error.clone());
            }
            self.calls
                .lock()
                .expect("calls")
                .push((self.node_id.clone(), job.schedule));
            Ok(AudioResult {
                text: format!("{}:{}", self.node_id, job.bytes.len()),
            })
        }

        fn open_session(&self, _job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
            Ok(())
        }

        fn push_chunk(&self, job: &AudioNodeChunkJob<'_>) -> Result<(), AudioRouteError> {
            self.chunks
                .lock()
                .expect("chunks")
                .push((self.node_id.clone(), job.chunk_seq));
            Ok(())
        }

        fn finish_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<String, AudioRouteError> {
            self.calls
                .lock()
                .expect("calls")
                .push((self.node_id.clone(), job.schedule));
            Ok(format!("{}:session-{}", self.node_id, job.session_id))
        }

        fn cancel_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
            self.cancels
                .lock()
                .expect("cancels")
                .push((job.user_id, job.session_id));
            Ok(())
        }
    }

    fn spec(node_id: &str, worker: Arc<dyn AudioNodeWorker>) -> AudioNodeSpec {
        AudioNodeSpec {
            node_id: node_id.to_owned(),
            transport: AudioTransportKind::LocalIpc,
            worker,
        }
    }

    fn pool_with_workers(
        config: AudioPoolConfig,
        workers: [Arc<dyn AudioNodeWorker>; AUDIO_CLUSTER_NODES],
    ) -> AudioPoolBackend {
        let specs = workers
            .into_iter()
            .enumerate()
            .map(|(index, worker)| spec(&format!("npu-{index}"), worker))
            .collect();
        AudioPoolBackend::open(specs, config).expect("pool")
    }

    fn valid_workers() -> [Arc<dyn AudioNodeWorker>; AUDIO_CLUSTER_NODES] {
        [
            Arc::new(RecordingWorker::new(
                "npu-0",
                valid_caps(AudioTransportKind::LocalIpc),
            )),
            Arc::new(RecordingWorker::new(
                "npu-1",
                valid_caps(AudioTransportKind::LocalIpc),
            )),
            Arc::new(RecordingWorker::new(
                "npu-2",
                valid_caps(AudioTransportKind::LocalIpc),
            )),
        ]
    }

    fn request(bytes: &[u8]) -> AudioRequest {
        AudioRequest {
            user_id: 7,
            session_id: None,
            model: "audio-model".to_owned(),
            filename: "clip.wav".to_owned(),
            bytes: Bytes::copy_from_slice(bytes),
            options: AudioOptions::default(),
        }
    }

    #[test]
    fn placement_score_matches_blueprint_formula_scaled() {
        assert_eq!(placement_score(3, 1, 50), 3 * 50 + 100 + 50);
        assert_eq!(placement_score(0, 0, 0), 0);
        let mut load = NodeLoad::default();
        load.update_ewma(0);
        assert_eq!(load.ewma_queue_ms, 0);
        load.update_ewma(80);
        assert_eq!(load.ewma_queue_ms, 10, "one-eighth EWMA");
    }

    #[test]
    fn open_requires_three_capable_nodes_and_fails_closed() {
        let workers = valid_workers();
        let specs: Vec<AudioNodeSpec> = Vec::new();
        assert!(matches!(
            AudioPoolBackend::open(specs, AudioPoolConfig::default()),
            Err(AudioRouteError::CapabilityMissing(_))
        ));
        let mut bad = valid_caps(AudioTransportKind::LocalIpc);
        bad.power_pacing = false;
        let specs = vec![
            spec("a", Arc::new(RecordingWorker::new("a", bad))),
            spec(
                "b",
                Arc::new(RecordingWorker::new(
                    "b",
                    valid_caps(AudioTransportKind::LocalIpc),
                )),
            ),
            spec(
                "c",
                Arc::new(RecordingWorker::new(
                    "c",
                    valid_caps(AudioTransportKind::LocalIpc),
                )),
            ),
        ];
        assert!(matches!(
            AudioPoolBackend::open(specs, AudioPoolConfig::default()),
            Err(AudioRouteError::CapabilityMissing(_))
        ));
        let duplicates = vec![
            spec("dup", workers[0].clone()),
            spec("dup", workers[1].clone()),
            spec("c", workers[2].clone()),
        ];
        assert!(matches!(
            AudioPoolBackend::open(duplicates, AudioPoolConfig::default()),
            Err(AudioRouteError::InvalidRequest(_))
        ));
    }

    #[test]
    fn sticky_placement_follows_3_2_2_and_never_migrates() {
        let workers = valid_workers();
        let pool = pool_with_workers(AudioPoolConfig::default(), workers);
        let mut handles = Vec::new();
        for session in 0..7u64 {
            handles.push(
                pool.open_stream(100 + session as u32, session, AudioOptions::default())
                    .expect("open"),
            );
        }
        let nodes: Vec<usize> = handles
            .iter()
            .map(|handle| pool.pinned_node(handle).expect("pinned"))
            .collect();
        assert_eq!(nodes, vec![0, 1, 2, 0, 1, 2, 0]);
        for handle in &handles {
            let before = pool.pinned_node(handle).expect("pinned");
            pool.push_chunk(
                handle,
                AudioStreamChunk {
                    chunk_seq: 0,
                    pcm: Bytes::from_static(&[0u8; 320]),
                    sample_count: 160,
                },
            )
            .expect("push");
            assert_eq!(pool.pinned_node(handle).expect("pinned"), before);
        }
        pool.set_node_healthy(nodes[0], false).expect("health");
        let result = pool.push_chunk(
            &handles[0],
            AudioStreamChunk {
                chunk_seq: 1,
                pcm: Bytes::from_static(&[0u8; 320]),
                sample_count: 160,
            },
        );
        assert!(
            matches!(result, Err(AudioRouteError::Unavailable)),
            "pinned stream must fail instead of migrating: {result:?}"
        );
        let fresh = pool
            .open_stream(2, 99, AudioOptions::default())
            .expect("fresh session on healthy node");
        assert_ne!(pool.pinned_node(&fresh).expect("pinned"), nodes[0]);
    }

    #[test]
    fn bulk_routes_to_fewest_interactive_and_does_not_block_live_streams() {
        let workers = valid_workers();
        let pool = pool_with_workers(AudioPoolConfig::default(), workers);
        let mut handles = Vec::new();
        for session in 0..5u64 {
            handles.push(
                pool.open_stream(100 + session as u32, session, AudioOptions::default())
                    .expect("open"),
            );
        }
        // Counts after 5 opens: node0=2, node1=2, node2=1; bulk picks node2.
        let bulk = pool
            .transcribe_routed(&request(&[1, 2, 3]))
            .expect("bulk transcribe");
        assert_eq!(bulk.text, "npu-2:3");
        // After the bulk completes, node2 still has the fewest interactive
        // streams (1 vs 2, 2), so the next stream lands there without waiting
        // behind bulk work on another node.
        let next = pool
            .open_stream(200, 100, AudioOptions::default())
            .expect("next stream");
        assert_eq!(pool.pinned_node(&next).expect("pinned"), 2);
        assert_eq!(handles.len(), 5);
        assert_eq!(pool.node_ids(), vec!["npu-0", "npu-1", "npu-2"]);
    }

    #[test]
    fn tenant_isolation_quota_ordering_and_cancellation() {
        let worker = Arc::new(RecordingWorker::new(
            "npu-0",
            valid_caps(AudioTransportKind::LocalIpc),
        ));
        let workers = valid_workers();
        let workers: [Arc<dyn AudioNodeWorker>; AUDIO_CLUSTER_NODES] =
            [worker.clone(), workers[1].clone(), workers[2].clone()];
        let pool = pool_with_workers(
            AudioPoolConfig {
                max_streams_per_user: 2,
                ..AudioPoolConfig::default()
            },
            workers,
        );
        let handle = pool
            .open_stream(10, 42, AudioOptions::default())
            .expect("open");
        assert!(matches!(
            pool.push_chunk(
                &AudioStreamHandle {
                    user_id: 11,
                    ..handle
                },
                AudioStreamChunk {
                    chunk_seq: 0,
                    pcm: Bytes::from_static(&[0u8; 320]),
                    sample_count: 160,
                }
            ),
            Err(AudioRouteError::InvalidRequest(_))
        ));
        assert!(matches!(
            pool.push_chunk(
                &handle,
                AudioStreamChunk {
                    chunk_seq: 1,
                    pcm: Bytes::from_static(&[0u8; 320]),
                    sample_count: 160,
                }
            ),
            Err(AudioRouteError::InvalidRequest(_))
        ));
        assert!(pool.finish_stream(&handle).is_err(), "no chunks yet");
        pool.push_chunk(
            &handle,
            AudioStreamChunk {
                chunk_seq: 0,
                pcm: Bytes::from_static(&[0u8; 320]),
                sample_count: 160,
            },
        )
        .expect("seq 0");
        pool.push_chunk(
            &handle,
            AudioStreamChunk {
                chunk_seq: 1,
                pcm: Bytes::from_static(&[0u8; 320]),
                sample_count: 160,
            },
        )
        .expect("seq 1");
        assert_eq!(
            worker
                .chunks
                .lock()
                .expect("chunks")
                .iter()
                .map(|(_, seq)| *seq)
                .collect::<Vec<_>>(),
            vec![0, 1]
        );
        let second = pool
            .open_stream(10, 43, AudioOptions::default())
            .expect("second stream");
        assert!(matches!(
            pool.open_stream(10, 44, AudioOptions::default()),
            Err(AudioRouteError::Busy(_))
        ));
        assert!(matches!(
            pool.cancel_stream(&AudioStreamHandle {
                user_id: 11,
                ..handle
            }),
            Err(AudioRouteError::InvalidRequest(_))
        ));
        pool.cancel_stream(&handle).expect("cancel");
        assert!(worker.cancels.lock().expect("cancels").contains(&(10, 42)));
        assert!(
            pool.finish_stream(&handle).is_err(),
            "cancelled handle stale"
        );
        // Quota freed immediately on cancel.
        pool.open_stream(10, 44, AudioOptions::default())
            .expect("quota released");
        let _ = second;
    }

    #[test]
    fn scheduling_budget_uses_capabilities_and_active_gpu_hint() {
        let recorded = Arc::new(RecordingWorker::new(
            "npu-0",
            valid_caps(AudioTransportKind::LocalIpc),
        ));
        let workers = valid_workers();
        let workers: [Arc<dyn AudioNodeWorker>; AUDIO_CLUSTER_NODES] =
            [recorded.clone(), workers[1].clone(), workers[2].clone()];
        let pool = pool_with_workers(AudioPoolConfig::default(), workers);
        pool.set_active_gpu_slots(1);
        pool.transcribe_routed(&request(b"abcd"))
            .expect("transcribe");
        let calls = recorded.calls.lock().expect("calls");
        let (_, schedule) = calls.last().expect("recorded");
        assert_eq!(schedule.power_mode, AudioPowerMode::Dpm0);
        assert!((1..=2).contains(&schedule.columns));
        assert_eq!(schedule.max_bytes_per_sec, Some(1_200_000_000));
        drop(calls);
        pool.set_active_gpu_slots(0);
        pool.transcribe_routed(&request(b"abcd"))
            .expect("transcribe");
        let calls = recorded.calls.lock().expect("calls");
        let (_, schedule) = calls.last().expect("recorded");
        assert_eq!(schedule.power_mode, AudioPowerMode::Dpm7);
        assert_eq!(schedule.columns, 8);
        assert_eq!(schedule.max_bytes_per_sec, None);
    }

    #[test]
    fn all_unhealthy_nodes_fail_closed_and_worker_error_is_not_retried() {
        let workers = valid_workers();
        let pool = pool_with_workers(AudioPoolConfig::default(), workers);
        for index in 0..AUDIO_CLUSTER_NODES {
            pool.set_node_healthy(index, false).expect("healthy");
        }
        assert!(!pool.is_available());
        assert!(matches!(
            pool.transcribe_routed(&request(b"x")),
            Err(AudioRouteError::Unavailable)
        ));
        pool.set_node_healthy(0, true).expect("healthy");
        let workers = valid_workers();
        let failing = Arc::new(RecordingWorker {
            fail_with: Some(AudioRouteError::NodeFailed("npu fault".to_owned())),
            ..RecordingWorker::new("npu-0", valid_caps(AudioTransportKind::LocalIpc))
        });
        let workers: [Arc<dyn AudioNodeWorker>; AUDIO_CLUSTER_NODES] =
            [failing, workers[1].clone(), workers[2].clone()];
        let pool = pool_with_workers(AudioPoolConfig::default(), workers);
        assert!(matches!(
            pool.transcribe_routed(&request(b"x")),
            Err(AudioRouteError::NodeFailed(_))
        ));
        assert!(!pool.node_health()[0]);
    }

    struct BlockingWorker {
        caps: AudioCapabilities,
        started: (Mutex<bool>, Condvar),
        release: (Mutex<bool>, Condvar),
        completed: AtomicUsize,
        cancels: Mutex<Vec<(u32, u64)>>,
    }

    impl BlockingWorker {
        fn new() -> Self {
            Self {
                caps: valid_caps(AudioTransportKind::LocalIpc),
                started: (Mutex::new(false), Condvar::new()),
                release: (Mutex::new(false), Condvar::new()),
                completed: AtomicUsize::new(0),
                cancels: Mutex::new(Vec::new()),
            }
        }

        fn wait_started(&self) {
            let mut started = self.started.0.lock().expect("started");
            while !*started {
                started = self.started.1.wait(started).expect("started wait");
            }
        }

        fn release(&self) {
            let mut release = self.release.0.lock().expect("release");
            *release = true;
            self.release.1.notify_all();
        }
    }

    impl AudioNodeWorker for BlockingWorker {
        fn capabilities(&self) -> AudioCapabilities {
            self.caps.clone()
        }

        fn transcribe(
            &self,
            _job: &AudioNodeTranscribe<'_>,
        ) -> Result<AudioResult, AudioRouteError> {
            {
                let mut started = self.started.0.lock().expect("started");
                *started = true;
                self.started.1.notify_all();
            }
            let mut release = self.release.0.lock().expect("release");
            while !*release {
                release = self.release.1.wait(release).expect("release wait");
            }
            self.completed.fetch_add(1, Ordering::AcqRel);
            Ok(AudioResult {
                text: "done".to_owned(),
            })
        }

        fn open_session(&self, _job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
            Ok(())
        }

        fn push_chunk(&self, _job: &AudioNodeChunkJob<'_>) -> Result<(), AudioRouteError> {
            Ok(())
        }

        fn finish_session(
            &self,
            _job: &AudioNodeSessionJob<'_>,
        ) -> Result<String, AudioRouteError> {
            Ok("done".to_owned())
        }

        fn cancel_session(&self, job: &AudioNodeSessionJob<'_>) -> Result<(), AudioRouteError> {
            self.cancels
                .lock()
                .expect("cancels")
                .push((job.user_id, job.session_id));
            Ok(())
        }
    }

    #[test]
    fn cancel_is_prompt_while_node_busy_and_wakes_queued_chunk() {
        let blocking = Arc::new(BlockingWorker::new());
        let workers = valid_workers();
        let workers: [Arc<dyn AudioNodeWorker>; AUDIO_CLUSTER_NODES] =
            [blocking.clone(), workers[1].clone(), workers[2].clone()];
        let pool = Arc::new(pool_with_workers(AudioPoolConfig::default(), workers));
        let handle = pool
            .open_stream(5, 77, AudioOptions::default())
            .expect("open on node 0");
        assert_eq!(pool.pinned_node(&handle).expect("pinned"), 0);
        pool.set_node_healthy(1, false).expect("health");
        pool.set_node_healthy(2, false).expect("health");
        let transcribe_pool = Arc::clone(&pool);
        let transcribe =
            std::thread::spawn(move || transcribe_pool.transcribe_routed(&request(b"busy")));
        blocking.wait_started();
        let push_pool = Arc::clone(&pool);
        let push_handle = handle;
        let push = std::thread::spawn(move || {
            push_pool.push_chunk(
                &push_handle,
                AudioStreamChunk {
                    chunk_seq: 0,
                    pcm: Bytes::from_static(&[0u8; 320]),
                    sample_count: 160,
                },
            )
        });
        while pool.nodes[0].queue.stats().0 < 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        pool.cancel_stream(&handle).expect("prompt cancel");
        assert_eq!(
            push.join().expect("push join"),
            Err(AudioRouteError::Cancelled)
        );
        assert!(blocking.cancels.lock().expect("cancels").contains(&(5, 77)));
        blocking.release();
        transcribe
            .join()
            .expect("transcribe join")
            .expect("transcribed");
    }

    #[test]
    fn bounded_queue_rejects_overflow_and_preserves_fifo() {
        let blocking = Arc::new(BlockingWorker::new());
        let workers = valid_workers();
        let workers: [Arc<dyn AudioNodeWorker>; AUDIO_CLUSTER_NODES] =
            [blocking.clone(), workers[1].clone(), workers[2].clone()];
        let pool = Arc::new(pool_with_workers(
            AudioPoolConfig {
                max_queue_depth: 1,
                ..AudioPoolConfig::default()
            },
            workers,
        ));
        pool.set_node_healthy(1, false).expect("health");
        pool.set_node_healthy(2, false).expect("health");
        let first_pool = Arc::clone(&pool);
        let first = std::thread::spawn(move || first_pool.transcribe_routed(&request(b"first")));
        blocking.wait_started();
        assert!(matches!(
            pool.transcribe_routed(&request(b"overflow")),
            Err(AudioRouteError::Busy(_))
        ));
        blocking.release();
        let result = first.join().expect("join").expect("first result");
        assert_eq!(result.text, "done");
        assert_eq!(blocking.completed.load(Ordering::Acquire), 1);
    }

    #[test]
    fn queue_order_and_cancel_wake_queued_waiter() {
        let queue = Arc::new(NodeQueue::new(3));
        let first = queue
            .acquire(QueuePriority::Interactive, Arc::new(AtomicBool::new(false)))
            .expect("first lease");
        let order = Arc::new(Mutex::new(Vec::new()));
        let first_waiter = {
            let queue = Arc::clone(&queue);
            let order = Arc::clone(&order);
            std::thread::spawn(move || {
                let lease = queue
                    .acquire(QueuePriority::Interactive, Arc::new(AtomicBool::new(false)))
                    .expect("queued lease");
                order.lock().expect("order").push(1usize);
                drop(lease);
            })
        };
        while queue.stats().0 < 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        let second_waiter = {
            let queue = Arc::clone(&queue);
            let order = Arc::clone(&order);
            std::thread::spawn(move || {
                let lease = queue
                    .acquire(QueuePriority::Interactive, Arc::new(AtomicBool::new(false)))
                    .expect("queued lease");
                order.lock().expect("order").push(2usize);
                drop(lease);
            })
        };
        while queue.stats().0 < 2 {
            std::thread::sleep(Duration::from_millis(1));
        }
        // max_depth=3 counts running + waiting, so a third waiting caller is refused.
        assert!(matches!(
            queue.acquire(QueuePriority::Interactive, Arc::new(AtomicBool::new(false))),
            Err(AudioRouteError::Busy(_))
        ));
        drop(first);
        first_waiter.join().expect("first waiter");
        second_waiter.join().expect("second waiter");
        assert_eq!(order.lock().expect("order").clone(), vec![1, 2]);

        let first = queue
            .acquire(QueuePriority::Interactive, Arc::new(AtomicBool::new(false)))
            .expect("first lease");
        let cancel = Arc::new(AtomicBool::new(false));
        let waiter = {
            let queue = Arc::clone(&queue);
            let cancel = Arc::clone(&cancel);
            std::thread::spawn(move || queue.acquire(QueuePriority::Interactive, cancel))
        };
        while queue.stats().0 < 1 {
            std::thread::sleep(Duration::from_millis(1));
        }
        cancel.store(true, Ordering::Release);
        queue.wake();
        assert!(matches!(
            waiter.join().expect("waiter"),
            Err(AudioRouteError::Cancelled)
        ));
        assert_eq!(queue.stats().0, 0);
        drop(first);
    }
}
