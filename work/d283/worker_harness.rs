// D283 independent CPU harness: source-bound mirror of pinned B21 ffi.rs worker loop.
// Mirrors: job queue/wait (1494-1702), lease (scheduler 794-856), expire/park/orphan
// (2853-2896, 3134-3211), drain/execute/pack/send cancels (3214-3359, 3767-3817),
// worker run loop (4513-4732) including the B21 guard at 4699-4701.
// Mode "candidate" has the 3-line guard; "original" omits it (base/src/ffi.rs).
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const HM_STEP_MAX_SLOTS: usize = 256;
const GEN_TOKEN: u32 = 777;

type SessionKey = (u32, u64, [u8; 16]);
type Tx = std::sync::mpsc::Sender<Comp>;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Outcome {
    finish: &'static str,
    parked: bool,
    seq_id: u32,
    output_tokens: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Comp {
    result: Result<Outcome, String>,
    parked: bool,
    seq_id: u32,
}

// ---------- scheduler lease (scheduler.rs 794-856) ----------
#[derive(Debug)]
struct Lease {
    #[allow(dead_code)]
    id: u32,
    running: Arc<Mutex<u32>>,
    held: AtomicBool,
    release_count: AtomicU64,
    released_at: Mutex<Option<Instant>>,
}
impl Lease {
    fn new(id: u32, running: Arc<Mutex<u32>>) -> Self {
        *running.lock().unwrap() += 1;
        Self {
            id,
            running,
            held: AtomicBool::new(true),
            release_count: AtomicU64::new(0),
            released_at: Mutex::new(None),
        }
    }
    fn release(&self) {
        if self.held.swap(false, Ordering::AcqRel) {
            *self.running.lock().unwrap() -= 1;
            self.release_count.fetch_add(1, Ordering::AcqRel);
            *self.released_at.lock().unwrap() = Some(Instant::now());
        }
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.release();
    }
}
static NEXT_LEASE: AtomicU32 = AtomicU32::new(1);

// ---------- engine mock ----------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Prefill,
    Decode,
    Cancel,
}
#[derive(Clone, Debug)]
struct Slot {
    seq_id: u32,
    pos: u32,
    kind: Kind,
}
#[derive(Clone, Debug)]
struct StepRec {
    step_id: u64,
    slots: Vec<Slot>,
    at: Instant,
}
struct EngineInner {
    live: BTreeMap<u32, Instant>,
    steps: Vec<StepRec>,
    cancels: Vec<(u32, u32)>,
    cancel_attempts: Vec<(u32, u32)>,
    duplicates: Vec<(u32, u32)>,
    fail_cancel_next: bool,
    step_delay: Duration,
    next_step_id: u64,
    destroyed: bool,
}
struct Engine {
    inner: Mutex<EngineInner>,
    cv: Condvar,
}
#[derive(Clone, Debug)]
struct EngineSnap {
    live: Vec<u32>,
    steps: Vec<StepRec>,
    cancels: Vec<(u32, u32)>,
    cancel_attempts: Vec<(u32, u32)>,
    duplicates: Vec<(u32, u32)>,
    fail_cancel_next: bool,
    next_step_id: u64,
    destroyed: bool,
}
impl Engine {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(EngineInner {
                live: BTreeMap::new(),
                steps: Vec::new(),
                cancels: Vec::new(),
                cancel_attempts: Vec::new(),
                duplicates: Vec::new(),
                fail_cancel_next: false,
                step_delay: Duration::ZERO,
                next_step_id: 1,
                destroyed: false,
            }),
            cv: Condvar::new(),
        })
    }
    fn snapshot_locked(g: &EngineInner) -> EngineSnap {
        EngineSnap {
            live: g.live.keys().copied().collect(),
            steps: g.steps.clone(),
            cancels: g.cancels.clone(),
            cancel_attempts: g.cancel_attempts.clone(),
            duplicates: g.duplicates.clone(),
            fail_cancel_next: g.fail_cancel_next,
            next_step_id: g.next_step_id,
            destroyed: g.destroyed,
        }
    }
    fn snap(&self) -> EngineSnap {
        Self::snapshot_locked(&self.inner.lock().unwrap())
    }
    fn wait_for<F: Fn(&EngineSnap) -> bool>(&self, timeout: Duration, f: F) -> bool {
        let deadline = Instant::now() + timeout;
        let mut g = self.inner.lock().unwrap();
        loop {
            if f(&Self::snapshot_locked(&g)) {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (ng, _) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = ng;
        }
    }
    fn set_fail_cancel_next(&self, v: bool) {
        self.inner.lock().unwrap().fail_cancel_next = v;
    }
    fn set_step_delay(&self, ms: u64) {
        self.inner.lock().unwrap().step_delay = Duration::from_millis(ms);
    }
    // call_engine_step/send_cancel_only/execute_cancels step semantics:
    // nonfatal status 7 on cancel step consumes fail_cancel_next; step_id
    // advances only on success; cancel removes live seq (duplicate if absent).
    fn step(&self, batch: &[Slot]) -> Result<(), i32> {
        let delay = {
            let mut g = self.inner.lock().unwrap();
            let has_cancel = batch.iter().any(|s| s.kind == Kind::Cancel);
            for s in batch.iter().filter(|s| s.kind == Kind::Cancel) {
                g.cancel_attempts.push((s.seq_id, s.pos));
            }
            if has_cancel && g.fail_cancel_next {
                g.fail_cancel_next = false;
                self.cv.notify_all();
                return Err(7);
            }
            if has_cancel {
                Duration::ZERO
            } else {
                g.step_delay
            }
        };
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        let mut g = self.inner.lock().unwrap();
        let step_id = g.next_step_id;
        for s in batch {
            if s.kind == Kind::Cancel {
                if g.live.remove(&s.seq_id).is_some() {
                    g.cancels.push((s.seq_id, s.pos));
                } else {
                    g.duplicates.push((s.seq_id, s.pos));
                }
            } else {
                g.live.entry(s.seq_id).or_insert_with(Instant::now);
            }
        }
        g.steps.push(StepRec {
            step_id,
            slots: batch.to_vec(),
            at: Instant::now(),
        });
        g.next_step_id += 1;
        self.cv.notify_all();
        Ok(())
    }
    fn clear_live(&self) {
        let mut g = self.inner.lock().unwrap();
        g.live.clear();
        g.destroyed = true;
        self.cv.notify_all();
    }
}

// ---------- queue (ffi.rs 1494-1702) ----------
enum Ctrl {
    DiscardSession {
        key: SessionKey,
    },
    PurgeUser {
        user_id: u32,
        ack: std::sync::mpsc::Sender<Result<usize, (usize, String)>>,
    },
}
struct Job {
    user_id: u32,
    tokens: Vec<u32>,
    max_tokens: u32,
    session: Option<SessionKey>,
    park_on_finish: bool,
    cancel: Arc<AtomicBool>,
    lease: Option<Arc<Lease>>,
    tx: Tx,
}
struct QueueState {
    pending: VecDeque<Job>,
    controls: VecDeque<Ctrl>,
    closed: bool,
}
struct JobQueue {
    state: Mutex<QueueState>,
    cv: Condvar,
}
impl JobQueue {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(QueueState {
                pending: VecDeque::new(),
                controls: VecDeque::new(),
                closed: false,
            }),
            cv: Condvar::new(),
        })
    }
    fn push(&self, job: Job) -> Result<(), (Job, &'static str)> {
        let mut s = self.state.lock().unwrap();
        if s.closed {
            return Err((job, "Unavailable"));
        }
        s.pending.push_back(job);
        self.cv.notify_one();
        Ok(())
    }
    fn push_control(&self, c: Ctrl) -> Result<(), Ctrl> {
        let mut s = self.state.lock().unwrap();
        if s.closed {
            return Err(c);
        }
        s.controls.push_back(c);
        self.cv.notify_one();
        Ok(())
    }
    fn pop_control(&self) -> Option<Ctrl> {
        self.state.lock().unwrap().controls.pop_front()
    }
    fn remove_user_jobs(&self, user: u32) -> Vec<Job> {
        let mut s = self.state.lock().unwrap();
        let mut kept = VecDeque::new();
        let mut out = Vec::new();
        while let Some(j) = s.pending.pop_front() {
            if j.user_id == user {
                out.push(j);
            } else {
                kept.push_back(j);
            }
        }
        s.pending = kept;
        out
    }
    fn pop_matching<F: FnMut(&Job) -> bool>(&self, mut allow: F) -> Option<Job> {
        let mut s = self.state.lock().unwrap();
        if !s.controls.is_empty() {
            return None;
        }
        let idx = s
            .pending
            .iter()
            .position(|j| j.cancel.load(Ordering::Acquire) || allow(j))?;
        s.pending.remove(idx)
    }
    fn take_all(&self) -> Vec<Job> {
        let mut s = self.state.lock().unwrap();
        let jobs: Vec<Job> = s.pending.drain(..).collect();
        while let Some(c) = s.controls.pop_front() {
            if let Ctrl::PurgeUser { ack, .. } = c {
                let _ = ack.send(Err((0, "Unavailable".into())));
            }
        }
        jobs
    }
    fn is_closed(&self) -> bool {
        self.state.lock().unwrap().closed
    }
    fn shutdown(&self) {
        self.state.lock().unwrap().closed = true;
        self.cv.notify_all();
    }
    fn wait_until_work_or_closed(&self, timeout: Option<Duration>, waits: &AtomicU64) -> bool {
        waits.fetch_add(1, Ordering::Relaxed);
        let mut s = self.state.lock().unwrap();
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            if s.closed {
                return true;
            }
            if !s.pending.is_empty() || !s.controls.is_empty() {
                return false;
            }
            match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return s.closed;
                    }
                    let (ng, w) = self.cv.wait_timeout(s, dl - now).unwrap();
                    s = ng;
                    if w.timed_out() {
                        return s.closed;
                    }
                }
                None => {
                    s = self.cv.wait(s).unwrap();
                }
            }
        }
    }
}

// ---------- worker state ----------
#[derive(Clone, Debug)]
struct ParkedSeq {
    seq_id: u32,
    tokens: Vec<u32>, // full input+generated prefix
    last_pos: u32,
    lease: Option<Arc<Lease>>,
    last_used: Instant,
}
struct PendingCancel {
    seq_id: u32,
    pos: u32,
    tx: Tx,
    result: Result<Outcome, String>,
}
impl PendingCancel {
    fn complete(self) {
        let _ = self.tx.send(Comp {
            result: self.result,
            parked: false,
            seq_id: self.seq_id,
        });
    }
    fn fail(self, err: &str) {
        let result = match self.result {
            Ok(_) => Err(err.to_owned()),
            Err(e) => Err(e),
        };
        let _ = self.tx.send(Comp {
            result,
            parked: false,
            seq_id: self.seq_id,
        });
    }
}
struct ActiveSeq {
    job: Job,
    seq_id: u32,
    session_key: Option<SessionKey>,
    park_on_finish: bool,
    cancel: Arc<AtomicBool>,
    tokens: Vec<u32>,
    total_input_len: usize,
    count: u64,
    max_tokens: u32,
    last_pos: u32,
    prefill_done: bool,
    touched_engine: bool,
    #[allow(dead_code)]
    resumed: bool,
    terminal: Option<Result<Outcome, String>>,
}
struct Stats {
    loop_iters: AtomicU64,
    wait_calls: AtomicU64,
    parked_len: AtomicU64,
    orphan_len: AtomicU64,
}
struct Shared {
    queue: Arc<JobQueue>,
    engine: Arc<Engine>,
    broken: Arc<AtomicBool>,
    running: Arc<Mutex<u32>>,
    stats: Arc<Stats>,
    ttl: Duration,
    max_parked: usize,
    mode_candidate: bool,
}
impl Shared {
    fn running(&self) -> u32 {
        *self.running.lock().unwrap()
    }
    fn loop_iters(&self) -> u64 {
        self.stats.loop_iters.load(Ordering::Relaxed)
    }
    fn wait_calls(&self) -> u64 {
        self.stats.wait_calls.load(Ordering::Relaxed)
    }
    fn parked_len(&self) -> u64 {
        self.stats.parked_len.load(Ordering::Relaxed)
    }
    fn orphan_len(&self) -> u64 {
        self.stats.orphan_len.load(Ordering::Relaxed)
    }
}

struct Worker {
    sh: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}
impl Worker {
    fn start(ttl: Duration, max_parked: usize, mode_candidate: bool) -> Self {
        let sh = Arc::new(Shared {
            queue: JobQueue::new(),
            engine: Engine::new(),
            broken: Arc::new(AtomicBool::new(false)),
            running: Arc::new(Mutex::new(0)),
            stats: Arc::new(Stats {
                loop_iters: AtomicU64::new(0),
                wait_calls: AtomicU64::new(0),
                parked_len: AtomicU64::new(0),
                orphan_len: AtomicU64::new(0),
            }),
            ttl,
            max_parked,
            mode_candidate,
        });
        let sh2 = sh.clone();
        let thread = std::thread::Builder::new()
            .name("hm-harness-engine".into())
            .spawn(move || {
                WorkerLoop::new(sh2).run();
            })
            .unwrap();
        Self {
            sh,
            thread: Some(thread),
        }
    }
    fn submit(
        &self,
        user: u32,
        tokens: Vec<u32>,
        max_tokens: u32,
        session: Option<SessionKey>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<std::sync::mpsc::Receiver<Comp>, String> {
        if self.sh.broken.load(Ordering::Acquire) {
            return Err("Unavailable".into());
        }
        let lease = Arc::new(Lease::new(
            NEXT_LEASE.fetch_add(1, Ordering::Relaxed),
            self.sh.running.clone(),
        ));
        let (tx, rx) = std::sync::mpsc::channel();
        let job = Job {
            user_id: user,
            tokens,
            max_tokens,
            session,
            park_on_finish: session.is_some(),
            cancel: cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false))),
            lease: Some(lease),
            tx,
        };
        match self.sh.queue.push(job) {
            Ok(()) => Ok(rx),
            Err((job, err)) => {
                let _ = job.tx.send(Comp {
                    result: Err(err.to_owned()),
                    parked: false,
                    seq_id: 0,
                });
                drop(job);
                Err(err.to_owned())
            }
        }
    }
    fn purge(&self, user: u32) -> Result<usize, (usize, String)> {
        if self.sh.queue.is_closed() || self.sh.broken.load(Ordering::Acquire) {
            return Err((0, "Unavailable".into()));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        if self
            .sh
            .queue
            .push_control(Ctrl::PurgeUser { user_id: user, ack: tx })
            .is_err()
        {
            return Err((0, "Unavailable".into()));
        }
        rx.recv_timeout(Duration::from_secs(3))
            .unwrap_or_else(|_| Err((0, "timeout".into())))
    }
    fn discard(&self, key: SessionKey) {
        let _ = self.sh.queue.push_control(Ctrl::DiscardSession { key });
    }
    fn shutdown(mut self) {
        self.sh.queue.shutdown();
        if let Some(h) = self.thread.take() {
            h.join().expect("worker thread must join cleanly");
        }
        // FfiBackend Drop destroys engine only after join; model destroy now.
        self.sh.engine.clear_live();
    }
}

struct WorkerLoop {
    engine: Arc<Engine>,
    broken: Arc<AtomicBool>,
    queue: Arc<JobQueue>,
    stats: Arc<Stats>,
    ttl: Duration,
    max_parked: usize,
    mode_candidate: bool,
    next_seq_id: u32,
    parked: BTreeMap<SessionKey, ParkedSeq>,
    orphan_cancels: Vec<(u32, u32)>,
    active: Vec<ActiveSeq>,
    pending_cancels: Vec<PendingCancel>,
}
impl WorkerLoop {
    fn new(sh: Arc<Shared>) -> Self {
        Self {
            engine: sh.engine.clone(),
            broken: sh.broken.clone(),
            queue: sh.queue.clone(),
            stats: sh.stats.clone(),
            ttl: sh.ttl,
            max_parked: sh.max_parked.max(1),
            mode_candidate: sh.mode_candidate,
            next_seq_id: 1,
            parked: BTreeMap::new(),
            orphan_cancels: Vec::new(),
            active: Vec::new(),
            pending_cancels: Vec::new(),
        }
    }
    fn observe(&self) {
        self.stats
            .parked_len
            .store(self.parked.len() as u64, Ordering::Relaxed);
        self.stats
            .orphan_len
            .store(self.orphan_cancels.len() as u64, Ordering::Relaxed);
    }
    fn complete_job(seq_id: u32, job: Job, result: Result<Outcome, String>, parked: bool) {
        let _ = job.tx.send(Comp {
            result: result.map(|mut o| {
                o.parked = parked;
                o
            }),
            parked,
            seq_id,
        });
    }
    fn complete_err(job: Job, err: &str) {
        let _ = job.tx.send(Comp {
            result: Err(err.to_owned()),
            parked: false,
            seq_id: 0,
        });
    }
    fn expire_parked(&mut self) {
        let now = Instant::now();
        let ttl = self.ttl;
        let expired: Vec<SessionKey> = self
            .parked
            .iter()
            .filter(|(_, e)| now.saturating_duration_since(e.last_used) >= ttl)
            .map(|(k, _)| *k)
            .collect();
        for key in expired {
            if let Some(entry) = self.parked.remove(&key) {
                self.orphan_cancels.push((entry.seq_id, entry.last_pos));
                drop(entry);
            }
        }
        self.observe();
    }
    fn purge_parked_user(&mut self, user: u32) -> usize {
        let keys: Vec<SessionKey> = self
            .parked
            .iter()
            .filter(|(k, _)| k.0 == user)
            .map(|(k, _)| *k)
            .collect();
        let mut removed = 0;
        for key in keys {
            if let Some(entry) = self.parked.remove(&key) {
                self.orphan_cancels.push((entry.seq_id, entry.last_pos));
                drop(entry);
                removed += 1;
            }
        }
        self.observe();
        removed
    }
    fn discard_parked_key(&mut self, key: SessionKey) -> bool {
        if let Some(entry) = self.parked.remove(&key) {
            self.orphan_cancels.push((entry.seq_id, entry.last_pos));
            drop(entry);
            self.observe();
            true
        } else {
            false
        }
    }
    fn send_cancel_only(&mut self, cancels: &[(u32, u32)]) -> Result<(), String> {
        for chunk in cancels.chunks(HM_STEP_MAX_SLOTS) {
            if self.broken.load(Ordering::Acquire) {
                return Err("Unavailable".into());
            }
            let slots: Vec<Slot> = chunk
                .iter()
                .map(|&(seq, pos)| Slot {
                    seq_id: seq,
                    pos,
                    kind: Kind::Cancel,
                })
                .collect();
            match self.engine.step(&slots) {
                Ok(()) => {}
                Err(status) => {
                    self.broken.store(true, Ordering::Release);
                    return Err(format!("cancel step failed with status {status}"));
                }
            }
        }
        Ok(())
    }
    fn execute_cancels(&mut self) -> Option<String> {
        let mut remaining = std::mem::take(&mut self.pending_cancels);
        let mut first_error: Option<String> = None;
        while !remaining.is_empty() {
            if self.broken.load(Ordering::Acquire) {
                for item in remaining.drain(..) {
                    item.fail("Unavailable");
                }
                return first_error.or(Some("Unavailable".into()));
            }
            let take = remaining.len().min(HM_STEP_MAX_SLOTS);
            let chunk: Vec<PendingCancel> = remaining.drain(..take).collect();
            let slots: Vec<Slot> = chunk
                .iter()
                .map(|i| Slot {
                    seq_id: i.seq_id,
                    pos: i.pos,
                    kind: Kind::Cancel,
                })
                .collect();
            match self.engine.step(&slots) {
                Ok(()) => {
                    for item in chunk {
                        item.complete();
                    }
                }
                Err(status) => {
                    self.broken.store(true, Ordering::Release);
                    let err = format!("cancel step failed with status {status}");
                    if first_error.is_none() {
                        first_error = Some(err.clone());
                    }
                    for item in chunk {
                        item.fail(&err);
                    }
                    for item in remaining.drain(..) {
                        item.fail(&err);
                    }
                    return first_error;
                }
            }
        }
        first_error
    }
    fn park_seq(&mut self, seq: ActiveSeq, outcome: Outcome) {
        let Some(key) = seq.session_key else {
            Self::complete_job(seq.seq_id, seq.job, Ok(outcome), false);
            return;
        };
        let tokens = seq.tokens.clone();
        let total_len = tokens.len();
        let last_pos = total_len.saturating_sub(1) as u32;
        let lease = seq.job.lease.clone();
        let seq_id = seq.seq_id;
        Self::complete_job(seq_id, seq.job, Ok(outcome), true);
        if let Some(old) = self.parked.remove(&key) {
            self.orphan_cancels.push((old.seq_id, old.last_pos));
            drop(old);
        }
        self.expire_parked();
        while self.parked.len() >= self.max_parked {
            let Some(old_key) = self
                .parked
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some(old) = self.parked.remove(&old_key) {
                self.orphan_cancels.push((old.seq_id, old.last_pos));
                drop(old);
            }
        }
        self.parked.insert(
            key,
            ParkedSeq {
                seq_id,
                tokens,
                last_pos,
                lease,
                last_used: Instant::now(),
            },
        );
        self.observe();
    }
    fn drain_terminals(&mut self) {
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].terminal.is_none() {
                i += 1;
                continue;
            }
            let mut seq = self.active.swap_remove(i);
            let result = seq.terminal.take().unwrap();
            let should_park = !self.broken.load(Ordering::Acquire)
                && seq.touched_engine
                && seq.park_on_finish
                && seq.session_key.is_some()
                && matches!(result, Ok(_));
            if should_park {
                let outcome = result.unwrap();
                self.park_seq(seq, outcome);
                continue;
            }
            if seq.touched_engine && !self.broken.load(Ordering::Acquire) {
                let job = seq.job;
                self.pending_cancels.push(PendingCancel {
                    seq_id: seq.seq_id,
                    pos: seq.last_pos,
                    tx: job.tx.clone(),
                    result,
                });
                drop(job);
            } else {
                Self::complete_job(seq.seq_id, seq.job, result, false);
            }
        }
    }
    fn parked_matches(p: &ParkedSeq, tokens: &[u32]) -> bool {
        tokens.len() > p.tokens.len() && tokens[..p.tokens.len()] == p.tokens[..]
    }
    fn admit_pending(&mut self) {
        self.expire_parked();
        while self.active.len() < 256 {
            if self.broken.load(Ordering::Acquire) {
                break;
            }
            if !self.pending_cancels.is_empty() {
                break;
            }
            let Some(job) = self.queue.pop_matching(|_| true) else {
                break;
            };
            if job.cancel.load(Ordering::Acquire) {
                Self::complete_err(job, "Cancelled");
                continue;
            }
            let tokens = job.tokens.clone();
            let session = job.session;
            if let Some(key) = session
                && let Some(parked) = self.parked.remove(&key)
            {
                if Self::parked_matches(&parked, &tokens) {
                    let mut job = job;
                    if let Some(new_lease) = job.lease.take() {
                        new_lease.release();
                    }
                    job.lease = parked.lease.clone();
                    let seq_id = parked.seq_id;
                    let last_pos = parked.tokens.len().saturating_sub(1) as u32;
                    let max_tokens = job.max_tokens;
                    let cancel = job.cancel.clone();
                    let park_on_finish = job.park_on_finish;
                    self.active.push(ActiveSeq {
                        job,
                        seq_id,
                        session_key: session,
                        park_on_finish,
                        cancel,
                        tokens: tokens.clone(),
                        total_input_len: tokens.len(),
                        count: 0,
                        max_tokens,
                        last_pos,
                        prefill_done: false,
                        touched_engine: true,
                        resumed: true,
                        terminal: None,
                    });
                    drop(parked);
                    continue;
                } else {
                    self.orphan_cancels.push((parked.seq_id, parked.last_pos));
                    drop(parked);
                    if self.broken.load(Ordering::Acquire) {
                        Self::complete_err(job, "Unavailable");
                        continue;
                    }
                }
            }
            let seq_id = self.next_seq_id;
            self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);
            let job = job;
            let max_tokens = job.max_tokens;
            let cancel = job.cancel.clone();
            let park_on_finish = job.park_on_finish;
            let total_input_len = tokens.len();
            self.active.push(ActiveSeq {
                job,
                seq_id,
                session_key: session,
                park_on_finish,
                cancel,
                tokens,
                total_input_len,
                count: 0,
                max_tokens,
                last_pos: 0,
                prefill_done: false,
                touched_engine: false,
                resumed: false,
                terminal: None,
            });
        }
        self.observe();
    }
    fn cancel_active_user(&mut self, user: u32) -> usize {
        let mut kept = Vec::new();
        let mut canceled = 0;
        for mut seq in std::mem::take(&mut self.active) {
            if seq.job.user_id != user {
                kept.push(seq);
                continue;
            }
            canceled += 1;
            let result = seq
                .terminal
                .take()
                .unwrap_or_else(|| Err("Cancelled".into()));
            if seq.touched_engine {
                let job = seq.job;
                self.pending_cancels.push(PendingCancel {
                    seq_id: seq.seq_id,
                    pos: seq.last_pos,
                    tx: job.tx.clone(),
                    result,
                });
                drop(job);
            } else {
                Self::complete_job(seq.seq_id, seq.job, result, false);
            }
        }
        self.active = kept;
        canceled
    }
    fn fail_everything(&mut self, err: &str) {
        for seq in self.active.drain(..) {
            Self::complete_job(seq.seq_id, seq.job, Err(err.to_owned()), false);
        }
        for item in self.pending_cancels.drain(..) {
            item.fail(err);
        }
        self.parked.clear();
        self.orphan_cancels.clear();
        self.observe();
    }
    fn run_step_batch(&mut self) {
        let n_active = self.active.len().min(HM_STEP_MAX_SLOTS);
        let mut slots: Vec<Slot> = Vec::with_capacity(HM_STEP_MAX_SLOTS);
        for seq in self.active.iter().take(n_active) {
            let kind = if seq.prefill_done {
                Kind::Decode
            } else {
                Kind::Prefill
            };
            slots.push(Slot {
                seq_id: seq.seq_id,
                pos: seq.last_pos.saturating_add(1),
                kind,
            });
        }
        let room = HM_STEP_MAX_SLOTS.saturating_sub(n_active);
        let take = room.min(self.pending_cancels.len());
        let staged: Vec<PendingCancel> = self.pending_cancels.drain(..take).collect();
        for item in &staged {
            slots.push(Slot {
                seq_id: item.seq_id,
                pos: item.pos,
                kind: Kind::Cancel,
            });
        }
        match self.engine.step(&slots) {
            Ok(()) => {
                for item in staged {
                    item.complete();
                }
                for seq in self.active.iter_mut().take(n_active) {
                    seq.touched_engine = true;
                    seq.prefill_done = true;
                    seq.count += 1;
                    seq.tokens.push(GEN_TOKEN);
                    seq.last_pos = seq.tokens.len().saturating_sub(1) as u32;
                    if seq.count >= u64::from(seq.max_tokens) {
                        seq.terminal = Some(Ok(Outcome {
                            finish: "Length",
                            parked: false,
                            seq_id: seq.seq_id,
                            output_tokens: seq.count,
                        }));
                    }
                }
            }
            Err(status) => {
                let err = format!("kernel backend status {status}");
                for item in staged {
                    self.orphan_cancels.push((item.seq_id, item.pos));
                    item.fail(&err);
                }
                let seqs = std::mem::take(&mut self.active);
                if !self.broken.load(Ordering::Acquire) {
                    let cancels: Vec<(u32, u32)> = seqs
                        .iter()
                        .filter(|s| s.touched_engine)
                        .map(|s| (s.seq_id, s.last_pos))
                        .collect();
                    if !cancels.is_empty() {
                        let _ = self.send_cancel_only(&cancels);
                    }
                }
                for seq in seqs {
                    Self::complete_job(seq.seq_id, seq.job, Err(err.clone()), false);
                }
                self.broken.store(true, Ordering::Release);
            }
        }
    }
    fn run(mut self) {
        loop {
            self.stats.loop_iters.fetch_add(1, Ordering::Relaxed);
            while let Some(ctrl) = self.queue.pop_control() {
                match ctrl {
                    Ctrl::DiscardSession { key } => {
                        self.discard_parked_key(key);
                    }
                    Ctrl::PurgeUser { user_id, ack } => {
                        let was_broken = self.broken.load(Ordering::Acquire);
                        let mut purge_error: Option<String> = None;
                        let mut fail_closed = false;
                        let mut removed = self.purge_parked_user(user_id);
                        let jobs = self.queue.remove_user_jobs(user_id);
                        removed += jobs.len();
                        for j in jobs {
                            Self::complete_err(j, "Cancelled");
                        }
                        removed += self.cancel_active_user(user_id);
                        if !self.pending_cancels.is_empty()
                            && let Some(err) = self.execute_cancels()
                        {
                            if purge_error.is_none() {
                                purge_error = Some(err);
                            }
                            fail_closed = true;
                        }
                        let cancels = std::mem::take(&mut self.orphan_cancels);
                        if !cancels.is_empty()
                            && let Err(err) = self.send_cancel_only(&cancels)
                        {
                            self.orphan_cancels.extend(cancels);
                            if purge_error.is_none() {
                                purge_error = Some(err);
                            }
                            fail_closed = true;
                        }
                        self.observe();
                        if was_broken {
                            if purge_error.is_none() {
                                purge_error = Some("Unavailable".into());
                            }
                            fail_closed = true;
                        }
                        if fail_closed {
                            self.broken.store(true, Ordering::Release);
                        }
                        let _ = ack.send(match purge_error {
                            Some(e) => Err((removed, e)),
                            None => Ok(removed),
                        });
                    }
                }
            }
            if !self.orphan_cancels.is_empty() {
                let cancels = std::mem::take(&mut self.orphan_cancels);
                if self.send_cancel_only(&cancels).is_err() {
                    self.orphan_cancels.extend(cancels);
                    self.broken.store(true, Ordering::Release);
                }
                self.observe();
            }
            self.expire_parked();
            if self.queue.is_closed() {
                self.fail_everything("Unavailable");
                for job in self.queue.take_all() {
                    Self::complete_err(job, "Unavailable");
                }
                return;
            }
            if self.broken.load(Ordering::Acquire) {
                self.fail_everything("Unavailable");
                for job in self.queue.take_all() {
                    Self::complete_err(job, "Unavailable");
                }
                let _ = self
                    .queue
                    .wait_until_work_or_closed(None, &self.stats.wait_calls);
                continue;
            }
            for seq in self.active.iter_mut() {
                if seq.terminal.is_none() && seq.cancel.load(Ordering::Acquire) {
                    seq.terminal = Some(Err("Cancelled".into()));
                }
            }
            self.drain_terminals();
            if self.active.len() < HM_STEP_MAX_SLOTS && self.pending_cancels.is_empty() {
                self.admit_pending();
                if self.broken.load(Ordering::Acquire) {
                    continue;
                }
            }
            if self.active.is_empty() {
                if !self.pending_cancels.is_empty() {
                    if self.execute_cancels().is_some() {
                        self.broken.store(true, Ordering::Release);
                    }
                    continue;
                }
                // B21 candidate guard (ffi.rs 4699-4701)
                if self.mode_candidate && !self.orphan_cancels.is_empty() {
                    continue;
                }
                let timeout = if self.parked.is_empty() {
                    None
                } else {
                    Some(self.ttl.min(Duration::from_secs(1)))
                };
                let _ = self
                    .queue
                    .wait_until_work_or_closed(timeout, &self.stats.wait_calls);
                continue;
            }
            self.run_step_batch();
        }
    }
}

// ---------- tests ----------
struct Tally {
    fails: Vec<String>,
    notes: Vec<String>,
}
impl Tally {
    fn new() -> Self {
        Self {
            fails: Vec::new(),
            notes: Vec::new(),
        }
    }
    fn check(&mut self, cond: bool, msg: impl Into<String>) {
        if !cond {
            self.fails.push(msg.into());
        }
    }
    fn note(&mut self, msg: impl Into<String>) {
        self.notes.push(msg.into());
    }
}

fn session(user: u32, id: u8) -> SessionKey {
    (user, 1, [id; 16])
}
fn tokens(n: usize, base: u32) -> Vec<u32> {
    (0..n as u32).map(|i| base + i).collect()
}
fn park_turn(w: &Worker, user: u32, key: SessionKey, toks: Vec<u32>, max_tokens: u32) -> Comp {
    let rx = w
        .submit(user, toks, max_tokens, Some(key), None)
        .expect("submit park turn");
    rx.recv_timeout(Duration::from_secs(2))
        .expect("park turn completion")
}
fn seq_of(c: &Comp) -> u32 {
    match &c.result {
        Ok(o) => o.seq_id,
        Err(_) => c.seq_id,
    }
}

fn test_idle_expiry_no_submit(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(35);
    let w = Worker::start(ttl, 4, mode);
    let key = session(7, 0xaa);
    let t0 = Instant::now();
    let c1 = park_turn(&w, 7, key, tokens(8, 10), 2);
    t.check(c1.parked && c1.result.as_ref().unwrap().output_tokens == 2, "turn1 parked");
    let seq1 = seq_of(&c1);
    t.check(w.sh.running() == 1, "lease held while parked");
    t.check(w.sh.engine.snap().live == vec![seq1], "seq1 live in engine");
    // Wait past ttl + worker poll; candidate should cancel on its own.
    let cancelled = w
        .sh
        .engine
        .wait_for(Duration::from_millis(260), |s| !s.cancels.is_empty());
    let elapsed = t0.elapsed();
    let snap = w.sh.engine.snap();
    t.check(cancelled, "expired parked seq must cancel while idle with no submit");
    if mode {
        t.check(cancelled, "candidate must cancel expired parked seq with no submit");
        t.check(elapsed >= Duration::from_millis(28), format!("cancel not early: {elapsed:?}"));
        t.check(elapsed <= Duration::from_millis(200), format!("cancel timely: {elapsed:?}"));
        t.check(snap.cancels == vec![(seq1, 9)], format!("cancel pair exact: {:?}", snap.cancels));
        t.check(snap.live.is_empty(), format!("engine seq freed: {:?}", snap.live));
        t.check(w.sh.running() == 0, "lease released after expiry");
        t.check(w.sh.parked_len() == 0 && w.sh.orphan_len() == 0, "parked/orphan empty");
        // No busy spin after cancellation (wait blocked on None).
        let it0 = w.sh.loop_iters();
        let wc0 = w.sh.wait_calls();
        std::thread::sleep(Duration::from_millis(120));
        t.check(w.sh.loop_iters() == it0, format!("idle no spin: loops {} -> {}", it0, w.sh.loop_iters()));
        t.check(w.sh.wait_calls() == wc0, "idle blocked in wait");
        t.check(w.sh.engine.snap().cancels.len() == 1, "exactly-once idle cancel");
        t.note(format!("CANDIDATE idle: cancel_elapsed={elapsed:?} steps={} running={} live={:?} cancels={:?}", w.sh.engine.snap().steps.len(), w.sh.running(), w.sh.engine.snap().live, w.sh.engine.snap().cancels));
    } else {
        // CATCHING CONTROL: original strands orphan while idle; lease already released.
        t.check(!cancelled, "original control expected stranded (no cancel)");
        t.check(snap.cancels.is_empty(), "original no cancel before submit");
        t.check(snap.cancel_attempts.is_empty(), "original no cancel attempt");
        t.check(snap.live == vec![seq1], "original engine owns seq with lease=0");
        t.check(w.sh.running() == 0, "original lease released while seq live");
        t.check(w.sh.orphan_len() == 1, "original orphan queued");
        t.note(format!("ORIGINAL STRAND: elapsed={elapsed:?} live={:?} running={} orphan={} cancels={:?}", snap.live, w.sh.running(), w.sh.orphan_len(), snap.cancels));
        // Waking by submit flushes orphan once before/with new work.
        let mut t2 = park_prefix(&tokens(8, 10), 2);
        t2.extend_from_slice(&[900, 901]);
        let rx2 = w.submit(7, t2, 2, Some(key), None).expect("turn2");
        let c2 = rx2.recv_timeout(Duration::from_secs(2)).expect("turn2 comp");
        t.check(c2.parked, "turn2 parks");
        t.check(seq_of(&c2) != seq1, "expired session cannot resume");
        let s2 = w.sh.engine.snap();
        t.check(s2.cancels == vec![(seq1, 9)], format!("submit wake cancels once: {:?}", s2.cancels));
        t.check(s2.live == vec![seq_of(&c2)], format!("only new live: {:?}", s2.live));
        t.check(w.sh.running() == 1, "one lease after turn2");
    }
    w.shutdown();
    t
}

fn park_prefix(input: &[u32], out_tokens: usize) -> Vec<u32> {
    let mut v = input.to_vec();
    v.extend(std::iter::repeat_n(GEN_TOKEN, out_tokens));
    v
}

fn test_idle_expiry_multiple(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(28);
    let w = Worker::start(ttl, 4, mode);
    let ka = session(7, 0xa1);
    let kb = session(8, 0xb2);
    let ca = park_turn(&w, 7, ka, tokens(6, 1), 1);
    let sa = seq_of(&ca);
    std::thread::sleep(Duration::from_millis(18));
    let cb = park_turn(&w, 8, kb, tokens(6, 2), 1);
    let sb = seq_of(&cb);
    let ok = w.sh.engine.wait_for(Duration::from_millis(300), |s| s.cancels.len() == 2);
    let snap = w.sh.engine.snap();
    t.check(ok && snap.cancels.len() == 2, "both expired parked seqs cancel while idle");
    if mode {
        t.check(ok, "both expired parked seqs cancelled");
        t.check(snap.cancels.contains(&(sa, 6)) && snap.cancels.contains(&(sb, 6)), format!("pairs: {:?}", snap.cancels));
        t.check(snap.cancels.len() == 2, "each once");
        t.check(snap.live.is_empty(), "both engine seqs freed");
        t.check(w.sh.running() == 0, "leases released");
        t.note(format!("CANDIDATE multi: cancels={:?}", snap.cancels));
    } else {
        t.check(!ok && snap.cancels.is_empty(), "original strands both");
        t.check(snap.live.len() == 2 && w.sh.running() == 0, "original both live, leases 0");
    }
    w.shutdown();
    t
}

fn test_long_ttl_poll_cap(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(1050);
    let w = Worker::start(ttl, 2, mode);
    let key = session(7, 0xc3);
    let t0 = Instant::now();
    let c = park_turn(&w, 7, key, tokens(5, 3), 1);
    let s1 = seq_of(&c);
    let ok = w
        .sh
        .engine
        .wait_for(Duration::from_millis(2400), |s| !s.cancels.is_empty());
    let elapsed = t0.elapsed();
    let snap = w.sh.engine.snap();
    t.check(ok, "ttl>1s parked seq must cancel while idle after poll wake");
    if mode {
        // timeout clamped to 1s; first wake at 1.0s (not expired), second at 2.0s (expired).
        t.check(ok, "ttl>1s cancels after clamped poll(s)");
        t.check(elapsed >= Duration::from_millis(950), format!("not early: {elapsed:?}"));
        t.check(elapsed <= Duration::from_millis(2350), format!("bounded: {elapsed:?}"));
        t.check(snap.cancels == vec![(s1, 5)], format!("cancel exact: {:?}", snap.cancels));
        t.check(snap.live.is_empty() && w.sh.running() == 0, "freed + lease0");
        t.note(format!("CANDIDATE long_ttl: cancel_elapsed={elapsed:?} cancels={:?}", snap.cancels));
    } else {
        t.check(!ok, "original strands long-ttl expiry too");
        t.check(snap.cancels.is_empty() && snap.live == vec![s1] && w.sh.running() == 0, "original stranded live/lease0");
    }
    w.shutdown();
    t
}

fn test_active_expiry_and_cancel(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(40);
    let w = Worker::start(ttl, 4, mode);
    w.sh.engine.set_step_delay(18);
    let key = session(7, 0xd4);
    let c1 = park_turn(&w, 7, key, tokens(5, 4), 1);
    let s1 = seq_of(&c1);
    // long non-session job keeps worker active far beyond ttl
    let rx2 = w.submit(8, tokens(4, 50), 18, None, None).expect("active job");
    let cancel_time = {
        let start = Instant::now();
        let ok = w.sh.engine.wait_for(Duration::from_millis(400), |s| !s.cancels.is_empty());
        t.check(ok, "expired seq cancelled during active work");
        start.elapsed()
    };
    let c2 = rx2.recv_timeout(Duration::from_secs(3)).expect("active comp");
    let s2 = match &c2.result {
        Ok(o) => o.seq_id,
        Err(e) => panic!("active failed {e}"),
    };
    let snap = w.sh.engine.snap();
    let mut want = vec![(s1, 5), (s2, (4 + 18 - 1) as u32)];
    want.sort();
    let mut got = snap.cancels.clone();
    got.sort();
    t.check(got == want, format!("active-expiry + finished job cancels once each: {:?}", snap.cancels));
    t.check(snap.live.is_empty(), format!("no seq live after done: {:?}", snap.live));
    t.check(snap.duplicates.is_empty(), "no duplicate cancel");
    t.check(w.sh.running() == 0, "all leases released");
    let cancel_at = snap.steps.iter().find(|st| st.slots.iter().any(|sl| sl.kind == Kind::Cancel && sl.seq_id == s1)).unwrap().at;
    let c2_done_at = snap.steps.iter().filter(|st| st.slots.iter().any(|sl| sl.seq_id == s2 && sl.kind != Kind::Cancel)).last().unwrap().at;
    t.check(cancel_at < c2_done_at, format!("cancel occurred mid-active: {:?} < {:?} (delta from start {:?})", cancel_at, c2_done_at, cancel_time));
    // active request cancellation does exactly one cancel
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let rx3 = w
        .submit(9, tokens(4, 90), 30, None, Some(cancel_flag.clone()))
        .expect("cancel job");
    // wait until it has stepped at least once, then cancel
    let _ = w.sh.engine.wait_for(Duration::from_millis(300), |s| s.steps.iter().any(|st| st.slots.iter().any(|sl| sl.seq_id == 3)));
    cancel_flag.store(true, Ordering::Release);
    let c3 = rx3.recv_timeout(Duration::from_secs(2)).expect("cancel comp");
    t.check(matches!(c3.result, Err(ref e) if e == "Cancelled"), format!("cancel result: {:?}", c3.result));
    let snap = w.sh.engine.snap();
    let c3_id = match c3.seq_id {
        0 => 3,
        x => x,
    };
    t.check(snap.cancels.iter().filter(|&&(s, _)| s == c3_id).count() == 1, format!("active job cancelled once: {:?}", snap.cancels));
    if mode { t.note(format!("CANDIDATE active: cancels={:?}", snap.cancels)); }
    t.check(snap.live.is_empty(), format!("no live after cancel: {:?}", snap.live));
    t.check(w.sh.running() == 0, "lease0 after active cancel");
    t.check(snap.duplicates.is_empty(), "no duplicate");
    w.shutdown();
    t
}

fn test_immediate_reuse_before_expiry(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(300);
    let w = Worker::start(ttl, 4, mode);
    let key = session(7, 0xe5);
    let c1 = park_turn(&w, 7, key, tokens(6, 10), 2);
    let s1 = seq_of(&c1);
    std::thread::sleep(Duration::from_millis(30));
    let mut toks2 = park_prefix(&tokens(6, 10), 2);
    toks2.extend_from_slice(&[100, 101]);
    let rx2 = w.submit(7, toks2.clone(), 2, Some(key), None).expect("submit2");
    let c2 = rx2.recv_timeout(Duration::from_secs(2)).expect("comp2");
    t.check(c2.parked && seq_of(&c2) == s1, format!("resume same seq: {:?}", c2));
    t.check(w.sh.engine.snap().cancels.is_empty(), "resume no cancel");
    t.check(w.sh.running() == 1, "resume keeps one lease");
    t.check(w.sh.engine.snap().live == vec![s1], "same engine seq live");
    // Refresh last_used: sleep past initial t0+ttl deadline but within resumed park ttl.
    std::thread::sleep(Duration::from_millis(275));
    let snap = w.sh.engine.snap();
    // >300ms since initial park, still inside refreshed 300ms window (~330ms).
    t.check(snap.cancels.is_empty(), format!("refresh prevented expiry: cancels {:?}", snap.cancels));
    t.check(snap.live == vec![s1] && w.sh.running() == 1, "still parked live after old deadline");
    let mut toks3 = c2_tokens_after_park(&c2, toks2);
    toks3.extend_from_slice(&[200, 201]);
    let rx3 = w.submit(7, toks3, 2, Some(key), None).expect("submit3");
    let c3 = rx3.recv_timeout(Duration::from_secs(2)).expect("comp3");
    t.check(c3.parked && seq_of(&c3) == s1, "turn3 resumes after refresh");
    t.check(w.sh.engine.snap().cancels.is_empty(), "still no cancel");
    if mode { t.note("CANDIDATE reuse-before-expiry: refreshed park survived old deadline and resumed same seq"); }
    w.shutdown();
    t
}
fn c2_tokens_after_park(_c2: &Comp, mut toks: Vec<u32>) -> Vec<u32> {
    toks.push(GEN_TOKEN);
    toks.push(GEN_TOKEN);
    toks
}

fn test_immediate_reuse_after_expiry(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(40);
    let w = Worker::start(ttl, 4, mode);
    let key = session(7, 0xf6);
    let c1 = park_turn(&w, 7, key, tokens(6, 20), 2);
    let s1 = seq_of(&c1);
    std::thread::sleep(Duration::from_millis(150));
    let snap = w.sh.engine.snap();
    t.check(snap.cancels == vec![(s1, 7)], "expired parked seq must already be cancelled before next submit");
    if mode {
        t.check(snap.cancels == vec![(s1, 7)], "idle expiry already cancelled once");
    } else {
        t.check(snap.cancels.is_empty() && snap.live == vec![s1] && w.sh.running() == 0, "original stranded until submit");
    }
    let mut toks2 = park_prefix(&tokens(6, 20), 2);
    toks2.extend_from_slice(&[500, 501]);
    let rx2 = w.submit(7, toks2, 2, Some(key), None).expect("submit2");
    let c2 = rx2.recv_timeout(Duration::from_secs(2)).expect("comp2");
    let s2 = seq_of(&c2);
    t.check(c2.parked && s2 != s1, "expired session cold-starts new seq");
    let snap = w.sh.engine.snap();
    t.check(snap.cancels == vec![(s1, 7)], format!("old cancelled exactly once on submit path: {:?}", snap.cancels));
    t.check(snap.live == vec![s2], "only new seq live");
    t.check(w.sh.running() == 1, "one lease");
    // ordering: old cancel step before first new prefill/decode step
    let cancel_idx = snap.steps.iter().position(|st| st.slots.iter().any(|sl| sl.kind == Kind::Cancel && sl.seq_id == s1)).unwrap();
    let new_idx = snap.steps.iter().position(|st| st.slots.iter().any(|sl| sl.seq_id == s2 && sl.kind != Kind::Cancel)).unwrap();
    t.check(cancel_idx < new_idx, format!("cancel before new work: {cancel_idx} < {new_idx}"));
    t.note(format!("CANDIDATE reuse-after-expiry: cancel_step={cancel_idx} new_prefill_step={new_idx} cancels={:?}", snap.cancels));
    w.shutdown();
    t
}

fn test_immediate_reuse_race(mode: bool) -> Tally {
    let mut t = Tally::new();
    let offsets = [0u64, 5, 10, 15, 18, 20, 22, 25, 30, 40, 60];
    for (i, off) in offsets.iter().enumerate() {
        let ttl = Duration::from_millis(22);
        let w = Worker::start(ttl, 3, mode);
        let key = session(7, 0x10 + i as u8);
        let c1 = park_turn(&w, 7, key, tokens(5, 30 + i as u32), 1);
        let s1 = seq_of(&c1);
        if *off > 0 {
            std::thread::sleep(Duration::from_millis(*off));
        }
        let mut toks2 = tokens(5, 30 + i as u32);
        toks2.push(GEN_TOKEN);
        toks2.extend_from_slice(&[700, 701]);
        let rx2 = match w.submit(7, toks2, 2, Some(key), None) {
            Ok(r) => r,
            Err(e) => {
                t.check(false, format!("off={off} submit err {e}"));
                w.shutdown();
                continue;
            }
        };
        let c2 = match rx2.recv_timeout(Duration::from_secs(2)) {
            Ok(c) => c,
            Err(e) => {
                t.check(false, format!("off={off} recv err {e}"));
                w.shutdown();
                continue;
            }
        };
        t.check(c2.parked, format!("off={off} parks"));
        let s2 = seq_of(&c2);
        let snap = w.sh.engine.snap();
        let c1_cancels: Vec<_> = snap.cancels.iter().filter(|&&(s, _)| s == s1).collect();
        if s2 == s1 {
            t.check(c1_cancels.is_empty(), format!("off={off} resume must not cancel: {:?}", snap.cancels));
            t.check(snap.live == vec![s1], format!("off={off} resumed live {:?}", snap.live));
        } else {
            t.check(c1_cancels.len() == 1, format!("off={off} cold must cancel old once: {:?}", snap.cancels));
            t.check(snap.live == vec![s2], format!("off={off} only new live {:?}", snap.live));
            // cancel before second non-cancel step of new seq (bounded 1-step race)
            let cancel_idx = snap.steps.iter().position(|st| st.slots.iter().any(|sl| sl.kind == Kind::Cancel && sl.seq_id == s1)).unwrap();
            let new_steps: Vec<usize> = snap.steps.iter().enumerate().filter(|(_, st)| st.slots.iter().any(|sl| sl.seq_id == s2 && sl.kind != Kind::Cancel)).map(|(idx, _)| idx).collect();
            t.check(new_steps.len() >= 2 && cancel_idx < new_steps[1], format!("off={off} ordered cancel {} < second new step {:?}", cancel_idx, new_steps));
        }
        t.check(snap.duplicates.is_empty(), format!("off={off} duplicates {:?}", snap.duplicates));
        t.check(w.sh.running() == 1, format!("off={off} lease count {}", w.sh.running()));
        t.check(snap.live.len() == 1, format!("off={off} live {:?}", snap.live));
        w.shutdown();
    }
    t
}

fn test_capacity_evict_and_mismatch(mode: bool) -> Tally {
    let mut t = Tally::new();
    let w = Worker::start(Duration::from_secs(60), 2, mode);
    let ka = session(7, 1);
    let kb = session(7, 2);
    let kc = session(7, 3);
    let ca = park_turn(&w, 7, ka, tokens(5, 10), 1);
    std::thread::sleep(Duration::from_millis(4));
    let cb = park_turn(&w, 7, kb, tokens(5, 20), 1);
    std::thread::sleep(Duration::from_millis(4));
    let cc = park_turn(&w, 7, kc, tokens(5, 30), 1);
    let (sa, sb, sc) = (seq_of(&ca), seq_of(&cb), seq_of(&cc));
    let ok = w.sh.engine.wait_for(Duration::from_millis(250), |s| !s.cancels.is_empty());
    let snap = w.sh.engine.snap();
    t.check(ok && snap.cancels == vec![(sa, 5)], format!("LRU evict A once: {:?}", snap.cancels));
    t.check(snap.live == vec![sb, sc], format!("B,C live: {:?}", snap.live));
    t.check(w.sh.running() == 2, "two parked leases");
    t.check(snap.duplicates.is_empty(), "no dup");
    // mismatch on B: remove old B, cold new seq, cancel B once
    let mut mism = tokens(5, 999);
    mism.push(42);
    let rx = w.submit(7, mism, 2, Some(kb), None).expect("mismatch");
    let cm = rx.recv_timeout(Duration::from_secs(2)).expect("mismatch comp");
    let sm = seq_of(&cm);
    t.check(cm.parked && sm != sb, "mismatch cold new seq");
    let snap = w.sh.engine.snap();
    t.check(snap.cancels.iter().filter(|&&(s, _)| s == sb).count() == 1, format!("old B cancelled once: {:?}", snap.cancels));
    t.check(snap.live == vec![sc, sm], format!("C + new mismatch live: {:?}", snap.live));
    t.check(w.sh.running() == 2, format!("2 leases after mismatch: {}", w.sh.running()));
    t.check(snap.duplicates.is_empty(), "no dup mismatch");
    if mode { t.note(format!("CANDIDATE evict/mismatch: cancels={:?} live={:?}", snap.cancels, snap.live)); }
    w.shutdown();
    t
}

fn test_purge_success_then_failure(mode: bool) -> Tally {
    let mut t = Tally::new();
    let w = Worker::start(Duration::from_secs(60), 4, mode);
    let ka = session(7, 0x21);
    let kb = session(8, 0x22);
    let ca = park_turn(&w, 7, ka, tokens(5, 1), 1);
    let cb = park_turn(&w, 8, kb, tokens(5, 2), 1);
    let (sa, sb) = (seq_of(&ca), seq_of(&cb));
    let r = w.purge(7);
    t.check(r == Ok(1), format!("purge user7 ok removed1: {r:?}"));
    let snap = w.sh.engine.snap();
    t.check(snap.cancels == vec![(sa, 5)], format!("purge cancel A once: {:?}", snap.cancels));
    t.check(snap.live == vec![sb] && w.sh.running() == 1, "B survives purge");
    // failure isolation: cancel step fails for purge user8
    w.sh.engine.set_fail_cancel_next(true);
    let r2 = w.purge(8);
    t.check(matches!(r2, Err((1, _))), format!("purge failure result: {r2:?}"));
    let snap = w.sh.engine.snap();
    t.check(snap.cancel_attempts.iter().filter(|&&(s, _)| s == sb).count() == 1, format!("one cancel attempt B: {:?}", snap.cancel_attempts));
    t.check(snap.cancels == vec![(sa, 5)], "failed cancel B not counted");
    t.check(w.sh.broken.load(Ordering::Acquire), "fail-closed broken");
    t.check(w.sh.running() == 0, "all leases released on broken");
    let it0 = w.sh.loop_iters();
    std::thread::sleep(Duration::from_millis(120));
    t.check(w.sh.loop_iters() == it0, format!("broken idle no spin: {} -> {}", it0, w.sh.loop_iters()));
    let sub = w.submit(7, tokens(3, 1), 1, None, None);
    t.check(sub.is_err(), "submit rejected after broken");
    // shutdown still clean
    w.shutdown();
    t
}

fn test_closing_idle_and_active(mode: bool) -> Tally {
    let mut t = Tally::new();
    // Idle parked close (after expiry): original has stranded orphan cleared on close; candidate already cancelled.
    let ttl = Duration::from_millis(35);
    let w = Worker::start(ttl, 2, mode);
    let k = session(7, 0x31);
    let c1 = park_turn(&w, 7, k, tokens(5, 7), 1);
    let s1 = seq_of(&c1);
    std::thread::sleep(Duration::from_millis(90));
    let snap = w.sh.engine.snap();
    t.check(snap.cancels == vec![(s1, 5)], "expired parked seq cancelled before close");
    if mode {
        t.check(snap.cancels == vec![(s1, 5)], "candidate pre-close cancel once");
    } else {
        t.check(snap.cancels.is_empty() && snap.live == vec![s1] && w.sh.running() == 0, "original stranded before close");
    }
    let started = Instant::now();
    w.shutdown();
    t.check(started.elapsed() < Duration::from_secs(1), format!("idle close joined: {:?}", started.elapsed()));
    if mode { t.note(format!("CANDIDATE closing_idle: pre_close_cancels={:?}", snap.cancels)); }
    // active + queued close
    let w2 = Worker::start(Duration::from_secs(60), 2, mode);
    w2.sh.engine.set_step_delay(15);
    let rx_a = w2.submit(7, tokens(4, 1), 60, None, None).expect("active");
    let rx_q = w2.submit(8, tokens(4, 2), 2, None, None).expect("queued");
    let _ = w2.sh.engine.wait_for(Duration::from_millis(300), |s| !s.steps.is_empty());
    let started = Instant::now();
    w2.shutdown();
    t.check(started.elapsed() < Duration::from_secs(1), format!("active close joined: {:?}", started.elapsed()));
    let ca = rx_a.recv_timeout(Duration::from_secs(1)).expect("active close comp");
    let cq = rx_q.recv_timeout(Duration::from_secs(1)).expect("queued close comp");
    t.check(matches!(ca.result, Err(ref e) if e == "Unavailable"), format!("active close Unavailable: {:?}", ca.result));
    t.check(matches!(cq.result, Err(ref e) if e == "Unavailable"), format!("queued close Unavailable: {:?}", cq.result));
    t
}

fn test_idle_expiry_cancel_failure(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(35);
    let w = Worker::start(ttl, 3, mode);
    let k = session(7, 0x44);
    let c1 = park_turn(&w, 7, k, tokens(5, 9), 1);
    let s1 = seq_of(&c1);
    w.sh.engine.set_fail_cancel_next(true);
    std::thread::sleep(Duration::from_millis(160));
    let snap = w.sh.engine.snap();
    t.check(snap.cancel_attempts == vec![(s1, 5)], format!("idle expiry must attempt cancel once without submit: {:?}", snap.cancel_attempts));
    if mode {
        t.check(snap.cancel_attempts == vec![(s1, 5)], format!("candidate attempted once: {:?}", snap.cancel_attempts));
        t.check(snap.cancels.is_empty(), "failed cancel not reported success");
        t.check(w.sh.broken.load(Ordering::Acquire), "candidate failed closed broken");
        t.check(w.sh.running() == 0 && w.sh.orphan_len() == 0 && w.sh.parked_len() == 0, "cleaned leases/orphan/parked");
        t.check(snap.live == vec![s1], "engine seq remains on failed cancel (broken)");
        let it0 = w.sh.loop_iters();
        std::thread::sleep(Duration::from_millis(100));
        t.check(w.sh.loop_iters() == it0, format!("no retry spin: {} -> {}", it0, w.sh.loop_iters()));
        let r = w.submit(7, tokens(2, 1), 1, None, None);
        t.check(r.is_err(), "candidate reject after broken");
        t.check(w.sh.engine.snap().cancel_attempts.len() == 1, "no second cancel attempt");
    } else {
        // CATCHING CONTROL: original does nothing while idle after expiry.
        t.check(snap.cancel_attempts.is_empty(), "original no attempt while idle");
        t.check(!w.sh.broken.load(Ordering::Acquire), "original not broken while idle");
        t.check(snap.live == vec![s1] && w.sh.running() == 0 && w.sh.orphan_len() == 1, "original stranded live/lease0/orphan1");
        // Wake via submit: cancel attempt fails, job fails closed Unavailable.
        let rx = w.submit(7, tokens(2, 1), 1, None, None);
        match rx {
            Ok(rx) => {
                let c = rx.recv_timeout(Duration::from_secs(1)).expect("comp after fail");
                t.check(matches!(c.result, Err(ref e) if e == "Unavailable"), format!("woke job failed closed: {:?}", c.result));
            }
            Err(_) => {}
        }
        let snap = w.sh.engine.snap();
        t.check(snap.cancel_attempts == vec![(s1, 5)], format!("original attempted once on wake: {:?}", snap.cancel_attempts));
        t.check(w.sh.broken.load(Ordering::Acquire), "original broken after failed cancel");
        t.check(w.sh.running() == 0, "original lease0");
    }
    w.shutdown();
    t
}


fn test_discard_session(mode: bool) -> Tally {
    let mut t = Tally::new();
    let w = Worker::start(Duration::from_secs(60), 4, mode);
    let k = session(7, 0x55);
    let c = park_turn(&w, 7, k, tokens(5, 11), 1);
    let s1 = seq_of(&c);
    w.discard(k);
    let ok = w.sh.engine.wait_for(Duration::from_millis(250), |s| !s.cancels.is_empty());
    let snap = w.sh.engine.snap();
    t.check(ok && snap.cancels == vec![(s1, 5)], format!("discard cancels once: {:?}", snap.cancels));
    t.check(snap.live.is_empty() && w.sh.running() == 0 && w.sh.parked_len() == 0, "discard frees live+lease");
    w.shutdown();
    t
}

fn test_chunk256_expiry(mode: bool) -> Tally {
    let mut t = Tally::new();
    let ttl = Duration::from_millis(250);
    let w = Worker::start(ttl, 256, mode);
    for i in 0..256u32 {
        let key = (7u32, 1u64, [(i & 0xff) as u8; 16]);
        let c = park_turn(&w, 7, key, vec![10_000 + i], 1);
        if i == 0 {
            t.check(c.parked && seq_of(&c) == 1, "first parked seq 1");
        }
    }
    let mut settled = false;
    for _ in 0..200 {
        if w.sh.parked_len() == 256 && w.sh.running() == 256 {
            settled = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    t.check(settled, format!("256 parked leases: parked={} running={}", w.sh.parked_len(), w.sh.running()));
    let ok = w.sh.engine.wait_for(Duration::from_millis(1200), |s| s.cancels.len() >= 256);
    let snap = w.sh.engine.snap();
    if mode {
        t.check(ok && snap.cancels.len() == 256, format!("all 256 cancelled: {}", snap.cancels.len()));
        t.check(snap.duplicates.is_empty(), "no duplicate");
        t.check(snap.live.is_empty() && w.sh.running() == 0, "all freed/leases0");
        let max_slots = snap.steps.iter().filter(|st| st.slots.iter().any(|s| s.kind == Kind::Cancel)).map(|st| st.slots.len()).max().unwrap_or(0);
        let cancel_steps = snap.steps.iter().filter(|st| st.slots.iter().any(|s| s.kind == Kind::Cancel)).count();
        t.check(max_slots == 256 && cancel_steps == 1, format!("one chunk of 256 cancel slots: steps={cancel_steps} max_slots={max_slots}"));
        t.note(format!("CANDIDATE chunk256: cancel_steps={cancel_steps} cancels={} max_slots={}", snap.cancels.len(), max_slots));
    } else {
        t.check(!ok && snap.cancels.is_empty(), "original strands all 256");
        t.check(snap.live.len() == 256 && w.sh.running() == 0, "original all live lease0");
    }
    w.shutdown();
    t
}

fn source_anchor_check(t: &mut Tally) {
    let base_path = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/b21/base/src/ffi.rs";
    let cand_path = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/b21/candidate/src/ffi.rs";
    let base = std::fs::read_to_string(base_path).expect("base ffi.rs");
    let cand = std::fs::read_to_string(cand_path).expect("candidate ffi.rs");
    let base_l: Vec<&str> = base.lines().collect();
    let cand_l: Vec<&str> = cand.lines().collect();
    let guard = [
        "                if !self.orphan_cancels.is_empty() {",
        "                    continue;",
        "                }",
    ];
    // Candidate: exact lines 4699-4701 (1-based), immediately before timeout at 4702.
    let c4699: Vec<&str> = cand_l[4698..4701].to_vec();
    t.check(c4699 == guard, format!("candidate guard @4699-4701: {:?}", c4699));
    t.check(cand_l[4701].trim_start().starts_with("let timeout = if self.parked.is_empty()"), "candidate timeout line @4702");
    t.check(cand_l[4655].contains("if !self.orphan_cancels.is_empty()"), "top flush @4656");
    t.check(cand_l[4662].contains("self.expire_parked();"), "expire @4663");
    t.check(cand_l[4696].trim() == "continue;" && cand_l[4697].trim() == "}", "candidate pending-cancel continue @4697 + close @4698");
    // Base: no guard anywhere in 4650..4710; line 4699 is timeout.
    let region = &base_l[4649..4710];
    t.check(!region.iter().any(|l| *l == guard[0]), "base has no guard in worker idle region");
    t.check(base_l[4698].trim_start().starts_with("let timeout = if self.parked.is_empty()"), format!("base timeout @4699: {:?}", base_l[4698]));
    t.check(base.lines().count() == cand.lines().count() - 3, format!("line delta +3: base {} cand {}", base.lines().count(), cand.lines().count()));
    t.check(cand_l[4657].contains("self.send_cancel_only(&cancels)"), "candidate flush call @4658");
}

fn main() {
    let mode_arg = std::env::args().nth(1).unwrap_or_else(|| "candidate".into());
    let mode = match mode_arg.as_str() {
        "candidate" => true,
        "original" => false,
        _ => panic!("usage: worker_harness candidate|original"),
    };
    let mut all = Tally::new();
    source_anchor_check(&mut all);
    let tests: Vec<(&str, fn(bool) -> Tally)> = vec![
        ("idle_expiry_no_submit", test_idle_expiry_no_submit),
        ("idle_expiry_multiple", test_idle_expiry_multiple),
        ("long_ttl_poll_cap", test_long_ttl_poll_cap),
        ("active_expiry_and_cancel", test_active_expiry_and_cancel),
        ("immediate_reuse_before_expiry", test_immediate_reuse_before_expiry),
        ("immediate_reuse_after_expiry", test_immediate_reuse_after_expiry),
        ("immediate_reuse_race", test_immediate_reuse_race),
        ("capacity_evict_and_mismatch", test_capacity_evict_and_mismatch),
        ("purge_success_then_failure", test_purge_success_then_failure),
        ("closing_idle_and_active", test_closing_idle_and_active),
        ("idle_expiry_cancel_failure", test_idle_expiry_cancel_failure),
        ("discard_session", test_discard_session),
        ("chunk256_expiry", test_chunk256_expiry),
    ];
    let mut total_fail = 0usize;
    println!("MODE {} source_anchor {}", mode_arg, if all.fails.is_empty() { "PASS" } else { "FAIL" });
    for f in &all.fails {
        println!("  anchor FAIL: {f}");
    }
    total_fail += all.fails.len();
    for (name, func) in tests {
        let t = func(mode);
        if t.fails.is_empty() {
            println!("TEST {name} PASS");
        } else {
            total_fail += t.fails.len();
            println!("TEST {name} FAIL ({}):", t.fails.len());
            for f in &t.fails {
                println!("  FAIL: {f}");
            }
        }
        for n in t.notes {
            println!("  NOTE: {n}");
        }
    }
    println!("SUMMARY mode={mode_arg} failures={total_fail}");
    std::process::exit(if total_fail == 0 { 0 } else { 1 });
}
