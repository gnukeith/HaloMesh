//! Non-blocking software prefix-checkpoint publication.
//!
//! Completion callbacks hand an owned job to a bounded queue; a single
//! background worker performs the cache lock, authorization re-check, page
//! preflight/copy, quota admission, and LRU eviction. Enqueue is O(1) and never
//! waits on the prefix-cache mutex or on page preflight. Jobs are best-effort:
//! dropping a job on queue overflow or shutdown only loses a cache entry, never
//! a response or arithmetic result, and the worker re-checks authorization and
//! the purge fence under the cache lock before inserting.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::keys::{AuthContext, KeyStore};
use crate::prefix::{PrefixCache, PrefixError};

pub const DEFAULT_PUBLISH_QUEUE_CAPACITY: usize = 64;
const IDLE_POLL_SLICE: Duration = Duration::from_millis(5);

/// Owned payload for one asynchronous checkpoint publication.
pub struct PublishJob {
    pub auth: AuthContext,
    pub owner: u32,
    pub model_id: u64,
    pub tok_hash: [u8; 32],
    pub tokens: Vec<u32>,
    pub image_digests: Vec<[u8; 32]>,
    /// Owner purge generation captured when the job was accepted. The worker
    /// rejects the job if the owner's generation advanced before insertion.
    pub purge_epoch: u64,
}

enum PublishWork {
    Publish(PublishJob),
    ReleaseLease { owner: u32, checkpoint_id: u64 },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PublishStats {
    pub queued: u64,
    pub published: u64,
    pub dropped: u64,
    pub rejected: u64,
    pub quota_rejected: u64,
    pub last_publish_ns: u64,
    pub max_publish_ns: u64,
}

struct PublishState {
    closed: AtomicBool,
    pending: AtomicUsize,
    waiters: AtomicUsize,
    idle_lock: Mutex<()>,
    idle: Condvar,
    queued: AtomicU64,
    published: AtomicU64,
    dropped: AtomicU64,
    rejected: AtomicU64,
    quota_rejected: AtomicU64,
    last_publish_ns: AtomicU64,
    max_publish_ns: AtomicU64,
}

impl PublishState {
    fn new() -> Self {
        Self {
            closed: AtomicBool::new(false),
            pending: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            idle_lock: Mutex::new(()),
            idle: Condvar::new(),
            queued: AtomicU64::new(0),
            published: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            quota_rejected: AtomicU64::new(0),
            last_publish_ns: AtomicU64::new(0),
            max_publish_ns: AtomicU64::new(0),
        }
    }

    /// Decrement pending without taking any lock. Completion callbacks reach
    /// this on the full/disconnected rollback path, so it must never wait on
    /// the idle mutex. `notify_all` is called without the lock; `wait_idle`
    /// re-checks on a bounded slice to cover the check-to-wait window.
    fn finish_one(&self) {
        let mut current = self.pending.load(Ordering::Acquire);
        loop {
            let next = current.saturating_sub(1);
            match self
                .pending
                .compare_exchange(current, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    if current <= 1 && self.waiters.load(Ordering::Acquire) > 0 {
                        self.idle.notify_all();
                    }
                    break;
                }
                Err(observed) => current = observed,
            }
        }
    }

    fn finish_all(&self) {
        self.pending.store(0, Ordering::Release);
        if self.waiters.load(Ordering::Acquire) > 0 {
            self.idle.notify_all();
        }
    }
}

enum PublishOutcome {
    Published,
    AuthDenied,
    QuotaExceeded,
    Failed,
    StaleEpoch,
}

pub struct CheckpointPublisher {
    tx: Mutex<Option<SyncSender<PublishWork>>>,
    state: Arc<PublishState>,
}

impl std::fmt::Debug for CheckpointPublisher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckpointPublisher")
            .field("stats", &self.stats())
            .finish()
    }
}

impl CheckpointPublisher {
    /// Spawn the background publisher worker. The worker exits when the last
    /// publisher handle is dropped (or `close` is called).
    pub fn new(
        cache: Arc<Mutex<PrefixCache>>,
        keys: Arc<KeyStore>,
        capacity: usize,
    ) -> Result<Arc<Self>, std::io::Error> {
        let (tx, rx) = mpsc::sync_channel::<PublishWork>(capacity.max(1));
        let state = Arc::new(PublishState::new());
        let worker_state = state.clone();
        std::thread::Builder::new()
            .name("halomesh-checkpoint-publisher".to_owned())
            .spawn(move || publisher_worker(rx, cache, keys, worker_state))?;
        Ok(Arc::new(Self {
            tx: Mutex::new(Some(tx)),
            state,
        }))
    }

    /// Enqueue a publication without blocking. Returns `false` when the queue
    /// is full, the queue lock is contended, or the publisher is closed; the
    /// job is dropped in that case and never waits on any mutex (including on
    /// the full/disconnected rollback path).
    pub fn try_publish(&self, job: PublishJob) -> bool {
        if self.try_enqueue(PublishWork::Publish(job)) {
            self.state.queued.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    /// Hand a checkpoint lease release to the publisher worker without
    /// blocking. Returns `false` when the queue is full, contended, or closed.
    pub fn try_release_lease(&self, owner: u32, checkpoint_id: u64) -> bool {
        self.try_enqueue(PublishWork::ReleaseLease {
            owner,
            checkpoint_id,
        })
    }

    fn try_enqueue(&self, work: PublishWork) -> bool {
        let Ok(guard) = self.tx.try_lock() else {
            self.state.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let Some(tx) = guard.as_ref() else {
            self.state.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        self.state.pending.fetch_add(1, Ordering::AcqRel);
        if tx.try_send(work).is_ok() {
            true
        } else {
            self.state.dropped.fetch_add(1, Ordering::Relaxed);
            self.state.finish_one();
            false
        }
    }

    pub fn stats(&self) -> PublishStats {
        PublishStats {
            queued: self.state.queued.load(Ordering::Relaxed),
            published: self.state.published.load(Ordering::Relaxed),
            dropped: self.state.dropped.load(Ordering::Relaxed),
            rejected: self.state.rejected.load(Ordering::Relaxed),
            quota_rejected: self.state.quota_rejected.load(Ordering::Relaxed),
            last_publish_ns: self.state.last_publish_ns.load(Ordering::Relaxed),
            max_publish_ns: self.state.max_publish_ns.load(Ordering::Relaxed),
        }
    }

    /// Wait until every enqueued job has been processed (or the publisher is
    /// closed). Intended for tests and orderly shutdown checks.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self
            .state
            .idle_lock
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        self.state.waiters.fetch_add(1, Ordering::AcqRel);
        let result = loop {
            if self.state.closed.load(Ordering::Acquire)
                || self.state.pending.load(Ordering::Acquire) == 0
            {
                break true;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break false;
            };
            if remaining.is_zero() {
                break false;
            }
            let slice = remaining.min(IDLE_POLL_SLICE);
            let (next, waited) = self
                .state
                .idle
                .wait_timeout(guard, slice)
                .unwrap_or_else(|err| err.into_inner());
            guard = next;
            if waited.timed_out()
                && Instant::now() >= deadline
                && self.state.pending.load(Ordering::Acquire) > 0
                && !self.state.closed.load(Ordering::Acquire)
            {
                break false;
            }
        };
        self.state.waiters.fetch_sub(1, Ordering::AcqRel);
        result
    }

    /// Stop accepting new jobs and close the queue; a job already running on
    /// the worker finishes, queued publications are dropped, every accepted
    /// lease release is drained and executed, and the worker exits.
    pub fn close(&self) {
        self.state.closed.store(true, Ordering::Release);
        let mut guard = self.tx.lock().unwrap_or_else(|err| err.into_inner());
        guard.take();
        if self.state.waiters.load(Ordering::Acquire) > 0 {
            self.state.idle.notify_all();
        }
    }
}

impl Drop for CheckpointPublisher {
    fn drop(&mut self) {
        self.close();
    }
}

fn publisher_worker(
    rx: mpsc::Receiver<PublishWork>,
    cache: Arc<Mutex<PrefixCache>>,
    keys: Arc<KeyStore>,
    state: Arc<PublishState>,
) {
    while let Ok(work) = rx.recv() {
        match work {
            PublishWork::Publish(job) => {
                if state.closed.load(Ordering::Acquire) {
                    state.dropped.fetch_add(1, Ordering::Relaxed);
                } else {
                    let started = Instant::now();
                    let outcome = publish_now(&cache, &keys, job);
                    let elapsed_ns = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    state.last_publish_ns.store(elapsed_ns, Ordering::Relaxed);
                    state
                        .max_publish_ns
                        .fetch_max(elapsed_ns, Ordering::Relaxed);
                    match outcome {
                        PublishOutcome::Published => {
                            state.published.fetch_add(1, Ordering::Relaxed);
                        }
                        PublishOutcome::AuthDenied
                        | PublishOutcome::Failed
                        | PublishOutcome::StaleEpoch => {
                            state.rejected.fetch_add(1, Ordering::Relaxed);
                        }
                        PublishOutcome::QuotaExceeded => {
                            state.rejected.fetch_add(1, Ordering::Relaxed);
                            state.quota_rejected.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            PublishWork::ReleaseLease {
                owner,
                checkpoint_id,
            } => {
                if let Ok(mut cache) = cache.lock() {
                    let _ = cache.release_checkpoint(owner, checkpoint_id);
                }
            }
        }
        state.finish_one();
    }
    state.finish_all();
}

fn publish_now(cache: &Mutex<PrefixCache>, keys: &KeyStore, job: PublishJob) -> PublishOutcome {
    let Ok(mut cache) = cache.lock() else {
        return PublishOutcome::Failed;
    };
    // Re-check under the cache lock so a completed revoke cannot race an
    // earlier authorization check and repopulate the purged cache.
    if !keys.dispatch_gate(&job.auth, job.owner) {
        return PublishOutcome::AuthDenied;
    }
    // A purge begin or acknowledgment advances the owner's persistent epoch;
    // a job accepted before it must never recreate a pre-purge checkpoint even
    // when another key for the same owner remains valid.
    if cache.owner_purge_epoch(job.owner) != job.purge_epoch {
        return PublishOutcome::StaleEpoch;
    }
    for attempt in 0..=8 {
        match cache.insert_checkpoint_with_images(
            job.owner,
            job.model_id,
            job.tok_hash,
            job.tokens.clone(),
            &job.image_digests,
        ) {
            Ok(_) => return PublishOutcome::Published,
            Err(PrefixError::QuotaExceeded) | Err(PrefixError::Budget(_)) => {
                if attempt == 8 || cache.evict_lru_for(job.owner).ok().flatten().is_none() {
                    return PublishOutcome::QuotaExceeded;
                }
            }
            Err(_) => return PublishOutcome::Failed,
        }
    }
    PublishOutcome::QuotaExceeded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix::{MemoryBudget, PAGE_TOKENS};

    fn test_store(label: &str) -> (Arc<KeyStore>, AuthContext, std::path::PathBuf) {
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "halomesh-publish-unit-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"),
        );
        let added = keys.add_key(Some(31), true, false).expect("add key");
        let auth = AuthContext {
            key_id: added.info.id,
            user_id: 31,
            armor_default: true,
            admin: false,
        };
        (keys, auth, dir)
    }

    #[test]
    fn purge_fence_blocks_queued_publish_until_finished() {
        let (keys, auth, dir) = test_store("purge");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let publisher =
            CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
        let tokens: Vec<u32> = (1..=PAGE_TOKENS as u32).collect();
        let (token, result) = cache.lock().expect("cache").begin_purge_user_token(31);
        assert!(result.is_ok());
        assert!(publisher.try_publish(PublishJob {
            auth: auth.clone(),
            owner: 31,
            model_id: 3,
            tok_hash: [5u8; 32],
            tokens: tokens.clone(),
            image_digests: Vec::new(),
            purge_epoch: cache.lock().expect("cache").owner_purge_epoch(31),
        }));
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        assert_eq!(publisher.stats().published, 0);
        assert_eq!(publisher.stats().rejected, 1);
        assert!(
            cache
                .lock()
                .expect("cache")
                .acquire_prefix(31, 3, [5u8; 32], &tokens)
                .expect("acquire")
                .is_none()
        );

        assert!(
            !cache
                .lock()
                .expect("cache")
                .finish_purge_user(31, token)
                .expect("finish purge")
        );
        assert!(publisher.try_publish(PublishJob {
            auth,
            owner: 31,
            model_id: 3,
            tok_hash: [5u8; 32],
            tokens: tokens.clone(),
            image_digests: Vec::new(),
            purge_epoch: cache.lock().expect("cache").owner_purge_epoch(31),
        }));
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        assert_eq!(publisher.stats().published, 1);
        assert!(
            cache
                .lock()
                .expect("cache")
                .acquire_prefix(31, 3, [5u8; 32], &tokens)
                .expect("acquire")
                .is_some()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn stale_purge_epoch_job_is_rejected_while_fresh_job_publishes() {
        let (keys, _auth, dir) = test_store("epoch");
        let added_sibling = keys.add_key(Some(31), true, false).expect("sibling key");
        let sibling = AuthContext {
            key_id: added_sibling.info.id,
            user_id: 31,
            armor_default: true,
            admin: false,
        };
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let publisher =
            CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
        let tokens: Vec<u32> = (1..=PAGE_TOKENS as u32).collect();
        let stale_epoch = cache.lock().expect("cache").owner_purge_epoch(31);
        let (token, result) = cache.lock().expect("cache").begin_purge_user_token(31);
        assert!(result.is_ok());
        assert!(
            !cache
                .lock()
                .expect("cache")
                .finish_purge_user(31, token)
                .expect("finish purge")
        );
        assert!(
            keys.dispatch_gate(&sibling, 31),
            "sibling key remains valid across the owner purge"
        );
        let epoch_after_ack = cache.lock().expect("cache").owner_purge_epoch(31);
        assert!(epoch_after_ack > stale_epoch);
        assert!(publisher.try_publish(PublishJob {
            auth: sibling.clone(),
            owner: 31,
            model_id: 3,
            tok_hash: [5u8; 32],
            tokens: tokens.clone(),
            image_digests: Vec::new(),
            purge_epoch: stale_epoch,
        }));
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        let stats = publisher.stats();
        assert_eq!(stats.published, 0);
        assert_eq!(stats.rejected, 1, "stale epoch rejection must be counted");
        assert!(
            cache
                .lock()
                .expect("cache")
                .acquire_prefix(31, 3, [5u8; 32], &tokens)
                .expect("acquire")
                .is_none()
        );

        assert!(publisher.try_publish(PublishJob {
            auth: sibling,
            owner: 31,
            model_id: 3,
            tok_hash: [5u8; 32],
            tokens: tokens.clone(),
            image_digests: Vec::new(),
            purge_epoch: epoch_after_ack,
        }));
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        let stats = publisher.stats();
        assert_eq!(stats.published, 1);
        assert_eq!(stats.rejected, 1);
        assert!(
            cache
                .lock()
                .expect("cache")
                .acquire_prefix(31, 3, [5u8; 32], &tokens)
                .expect("acquire")
                .is_some()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn deferred_lease_release_runs_through_publisher_without_blocking() {
        let (keys, auth, dir) = test_store("lease");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let publisher =
            CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
        let tokens: Vec<u32> = (1..=PAGE_TOKENS as u32).collect();
        let epoch = cache.lock().expect("cache").owner_purge_epoch(31);
        assert!(publisher.try_publish(PublishJob {
            auth,
            owner: 31,
            model_id: 3,
            tok_hash: [5u8; 32],
            tokens: tokens.clone(),
            image_digests: Vec::new(),
            purge_epoch: epoch,
        }));
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        let checkpoint_id = {
            let mut guard = cache.lock().expect("cache");
            let hit = guard
                .acquire_prefix(31, 3, [5u8; 32], &tokens)
                .expect("acquire")
                .expect("published checkpoint");
            assert_eq!(guard.checkpoint_refcount(hit.checkpoint_id), Some(1));
            hit.checkpoint_id
        };
        let guard = cache.lock().expect("cache lock");
        let started = Instant::now();
        assert!(publisher.try_release_lease(31, checkpoint_id));
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "lease deferral must not wait on the cache lock"
        );
        drop(guard);
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        assert_eq!(
            cache
                .lock()
                .expect("cache")
                .checkpoint_refcount(checkpoint_id),
            Some(0)
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn try_publish_never_waits_on_contended_queue_lock() {
        let (keys, auth, dir) = test_store("txcontend");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let publisher =
            CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
        let tokens: Vec<u32> = (1..=PAGE_TOKENS as u32).collect();
        let guard = publisher.tx.lock().expect("queue lock");
        let (tx, rx) = mpsc::channel();
        let publisher_bg = publisher.clone();
        let handle = std::thread::spawn(move || {
            let started = Instant::now();
            let accepted = publisher_bg.try_publish(PublishJob {
                auth,
                owner: 31,
                model_id: 3,
                tok_hash: [5u8; 32],
                tokens,
                image_digests: Vec::new(),
                purge_epoch: 0,
            });
            let _ = tx.send((accepted, started.elapsed()));
        });
        let (accepted, elapsed) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("try_publish must not wait for the queue lock");
        handle.join().expect("enqueue thread");
        drop(guard);
        assert!(!accepted);
        assert!(
            elapsed < Duration::from_millis(100),
            "try_publish waited {elapsed:?}"
        );
        assert_eq!(publisher.stats().dropped, 1);
        assert_eq!(publisher.stats().queued, 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn full_queue_rollback_never_waits_on_held_idle_lock() {
        let (keys, auth, dir) = test_store("rollback");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let publisher =
            CheckpointPublisher::new(cache.clone(), keys.clone(), 1).expect("publisher");
        let tokens: Vec<u32> = (1..=PAGE_TOKENS as u32).collect();
        let cache_guard = cache.lock().expect("cache lock");

        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let publisher_hold = publisher.clone();
        let holder = std::thread::spawn(move || {
            let _guard = publisher_hold
                .state
                .idle_lock
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            let _ = locked_tx.send(());
            let _ = release_rx.recv();
        });
        locked_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("idle lock holder");

        let (tx, rx) = mpsc::channel();
        let publisher_bg = publisher.clone();
        let auth_bg = auth.clone();
        let tokens_bg = tokens.clone();
        let enqueue = std::thread::spawn(move || {
            let started = Instant::now();
            let mut accepted = 0usize;
            for _ in 0..8 {
                if publisher_bg.try_publish(PublishJob {
                    auth: auth_bg.clone(),
                    owner: 31,
                    model_id: 3,
                    tok_hash: [5u8; 32],
                    tokens: tokens_bg.clone(),
                    image_digests: Vec::new(),
                    purge_epoch: 0,
                }) {
                    accepted += 1;
                }
            }
            let _ = tx.send((accepted, started.elapsed()));
        });
        let (accepted, elapsed) = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("full-queue rollback must not wait for idle_lock");
        enqueue.join().expect("enqueue thread");
        let _ = release_tx.send(());
        holder.join().expect("idle lock holder");
        drop(cache_guard);
        assert!((1..=2).contains(&accepted), "accepted {accepted}");
        assert!(
            elapsed < Duration::from_millis(200),
            "rollback waited {elapsed:?}"
        );
        assert!(publisher.stats().dropped >= 1);
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn close_drains_accepted_lease_releases_and_drops_queued_publications() {
        let (keys, auth, dir) = test_store("closedrain");
        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let cache = Arc::new(Mutex::new(PrefixCache::new(budget)));
        let publisher =
            CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
        let tokens: Vec<u32> = (1..=PAGE_TOKENS as u32).collect();
        let epoch = cache.lock().expect("cache").owner_purge_epoch(31);
        let publish_job = || PublishJob {
            auth: auth.clone(),
            owner: 31,
            model_id: 3,
            tok_hash: [5u8; 32],
            tokens: tokens.clone(),
            image_digests: Vec::new(),
            purge_epoch: epoch,
        };
        assert!(publisher.try_publish(publish_job()));
        assert!(publisher.wait_idle(Duration::from_secs(5)));
        let checkpoint_id = {
            let mut guard = cache.lock().expect("cache");
            let hit = guard
                .acquire_prefix(31, 3, [5u8; 32], &tokens)
                .expect("acquire")
                .expect("published checkpoint");
            assert_eq!(guard.checkpoint_refcount(hit.checkpoint_id), Some(1));
            hit.checkpoint_id
        };
        let cache_guard = cache.lock().expect("cache lock");
        assert!(publisher.try_release_lease(31, checkpoint_id));
        assert!(publisher.try_publish(publish_job()));
        publisher.close();
        assert!(!publisher.try_publish(publish_job()));
        drop(cache_guard);
        let deadline = Instant::now() + Duration::from_secs(5);
        while cache
            .lock()
            .expect("cache")
            .checkpoint_refcount(checkpoint_id)
            != Some(0)
        {
            assert!(
                Instant::now() < deadline,
                "close must drain accepted ReleaseLease items"
            );
            std::thread::yield_now();
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while publisher.stats().dropped < 2 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let stats = publisher.stats();
        assert_eq!(stats.published, 1, "only the pre-close publication lands");
        assert!(
            stats.dropped >= 2,
            "queued publication and post-close enqueue must be dropped: {stats:?}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
