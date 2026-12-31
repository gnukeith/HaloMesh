use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use halomesh_control_plane::checkpoint_publish::{
    CheckpointPublisher, DEFAULT_PUBLISH_QUEUE_CAPACITY, PublishJob,
};
use halomesh_control_plane::keys::{AuthContext, KeyStore};
use halomesh_control_plane::prefix::{
    CHECKPOINT_BYTES, MemoryBudget, PAGE_PAYLOAD_BYTES, PAGE_TOKENS, PrefixCache,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-publish-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn test_keys(label: &str, user: u32) -> (Arc<KeyStore>, AuthContext, std::path::PathBuf) {
    let dir = temp_dir(label);
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let added = keys.add_key(Some(user), true, false).expect("add key");
    let auth = AuthContext {
        key_id: added.info.id,
        user_id: user,
        armor_default: true,
        admin: false,
    };
    (keys, auth, dir)
}

fn test_cache(quota: Option<u64>) -> Arc<Mutex<PrefixCache>> {
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(512 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
    ));
    let cache = match quota {
        Some(quota) => PrefixCache::with_user_quota(budget, quota),
        None => PrefixCache::new(budget),
    };
    Arc::new(Mutex::new(cache))
}

fn job(auth: AuthContext, owner: u32, tokens: Vec<u32>) -> PublishJob {
    PublishJob {
        auth,
        owner,
        model_id: 7,
        tok_hash: [9u8; 32],
        tokens,
        image_digests: Vec::new(),
        purge_epoch: 0,
    }
}

fn tokens_a() -> Vec<u32> {
    (1..=PAGE_TOKENS as u32).collect()
}

fn tokens_b() -> Vec<u32> {
    (1001..=1000 + PAGE_TOKENS as u32).collect()
}

#[test]
fn enqueue_is_nonblocking_while_cache_lock_is_held_and_publishes_exact_checkpoint() {
    let (keys, auth, dir) = test_keys("nonblock", 42);
    let cache = test_cache(None);
    let publisher =
        CheckpointPublisher::new(cache.clone(), keys.clone(), DEFAULT_PUBLISH_QUEUE_CAPACITY)
            .expect("publisher");
    let tokens = tokens_a();

    let guard = cache.lock().expect("cache lock");
    let (tx, rx) = std::sync::mpsc::channel();
    let publisher_bg = publisher.clone();
    let job_bg = job(auth.clone(), 42, tokens.clone());
    let handle = std::thread::spawn(move || {
        let started = Instant::now();
        let accepted = publisher_bg.try_publish(job_bg);
        let elapsed = started.elapsed();
        let _ = tx.send((accepted, elapsed));
    });
    let (accepted, elapsed) = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("enqueue must not wait for the cache lock");
    handle.join().expect("enqueue thread");
    assert!(accepted);
    assert!(
        elapsed < Duration::from_millis(100),
        "enqueue took {elapsed:?}"
    );
    assert_eq!(publisher.stats().published, 0);
    drop(guard);

    assert!(publisher.wait_idle(Duration::from_secs(5)));
    let stats = publisher.stats();
    assert_eq!(stats.published, 1);
    assert_eq!(stats.rejected, 0);
    assert_eq!(stats.dropped, 0);

    let mut cache_guard = cache.lock().expect("cache lock");
    let hit = cache_guard
        .acquire_prefix(42, 7, [9u8; 32], &tokens)
        .expect("acquire")
        .expect("published checkpoint must hit");
    assert_eq!(hit.matched_tokens, PAGE_TOKENS);
    assert_eq!(hit.page_ids.len(), 1);
    let expected_used = CHECKPOINT_BYTES + PAGE_PAYLOAD_BYTES;
    assert_eq!(
        cache_guard.budget().lock().expect("budget").kv_used(),
        expected_used
    );
    drop(cache_guard);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn background_worker_enforces_quota_fast_fail_and_preserves_eviction_retry() {
    // Quota below the minimum CHECKPOINT_BYTES: fails before page preflight and
    // never allocates pages or charges the budget.
    let (keys, auth, dir) = test_keys("quota-fail", 7);
    let cache = test_cache(Some(CHECKPOINT_BYTES - 1));
    let publisher = CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
    assert!(publisher.try_publish(job(auth.clone(), 7, tokens_a())));
    assert!(publisher.wait_idle(Duration::from_secs(5)));
    let stats = publisher.stats();
    assert_eq!(stats.published, 0);
    assert_eq!(stats.quota_rejected, 1);
    assert_eq!(stats.rejected, 1);
    assert_eq!(
        cache
            .lock()
            .expect("cache")
            .budget()
            .lock()
            .expect("budget")
            .kv_used(),
        0
    );
    assert!(
        cache
            .lock()
            .expect("cache")
            .acquire_prefix(7, 7, [9u8; 32], &tokens_a())
            .expect("acquire")
            .is_none()
    );
    drop(publisher);
    let _ = fs::remove_dir_all(dir);

    // Exactly one page-sized checkpoint fits. A second distinct checkpoint
    // triggers the same 8-retry LRU eviction loop as the synchronous path.
    let (keys, auth, dir) = test_keys("quota-evict", 7);
    let one_checkpoint = CHECKPOINT_BYTES + PAGE_PAYLOAD_BYTES;
    let cache = test_cache(Some(one_checkpoint));
    let publisher = CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
    assert!(publisher.try_publish(job(auth.clone(), 7, tokens_a())));
    assert!(publisher.wait_idle(Duration::from_secs(5)));
    assert_eq!(publisher.stats().published, 1);
    assert!(publisher.try_publish(job(auth.clone(), 7, tokens_b())));
    assert!(publisher.wait_idle(Duration::from_secs(5)));
    let stats = publisher.stats();
    assert_eq!(stats.published, 2);
    assert_eq!(stats.quota_rejected, 0);
    let mut cache_guard = cache.lock().expect("cache");
    assert!(
        cache_guard
            .acquire_prefix(7, 7, [9u8; 32], &tokens_a())
            .expect("acquire a")
            .is_none(),
        "evicted checkpoint must be gone"
    );
    let hit = cache_guard
        .acquire_prefix(7, 7, [9u8; 32], &tokens_b())
        .expect("acquire b")
        .expect("replacement checkpoint must hit");
    assert_eq!(hit.matched_tokens, PAGE_TOKENS);
    assert_eq!(
        cache_guard.budget().lock().expect("budget").kv_used(),
        one_checkpoint
    );
    drop(cache_guard);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn revoked_key_is_rejected_under_cache_lock_by_background_worker() {
    let (keys, auth, dir) = test_keys("revoke", 55);
    let cache = test_cache(None);
    let publisher = CheckpointPublisher::new(cache.clone(), keys.clone(), 8).expect("publisher");
    assert!(keys.revoke(auth.key_id).expect("revoke"));
    assert!(publisher.try_publish(job(auth, 55, tokens_a())));
    assert!(publisher.wait_idle(Duration::from_secs(5)));
    let stats = publisher.stats();
    assert_eq!(stats.published, 0);
    assert_eq!(stats.rejected, 1);
    assert!(
        cache
            .lock()
            .expect("cache")
            .acquire_prefix(55, 7, [9u8; 32], &tokens_a())
            .expect("acquire")
            .is_none()
    );
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn bounded_queue_drops_on_overflow_without_blocking_and_close_is_clean() {
    let (keys, auth, dir) = test_keys("bounded", 9);
    let cache = test_cache(None);
    let publisher = CheckpointPublisher::new(cache.clone(), keys.clone(), 1).expect("publisher");
    let tokens = tokens_a();

    let guard = cache.lock().expect("cache lock");
    let (tx, rx) = std::sync::mpsc::channel();
    let publisher_bg = publisher.clone();
    let auth_bg = auth.clone();
    let tokens_bg = tokens.clone();
    let handle = std::thread::spawn(move || {
        let started = Instant::now();
        let mut accepted = 0usize;
        for _ in 0..8 {
            if publisher_bg.try_publish(job(auth_bg.clone(), 9, tokens_bg.clone())) {
                accepted += 1;
            }
        }
        let _ = tx.send((accepted, started.elapsed()));
    });
    let (accepted, elapsed) = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("bounded enqueue must not block");
    handle.join().expect("enqueue thread");
    drop(guard);
    assert!((1..=2).contains(&accepted), "accepted {accepted}");
    assert!(elapsed < Duration::from_millis(200), "took {elapsed:?}");
    assert!(publisher.wait_idle(Duration::from_secs(5)));
    let stats = publisher.stats();
    assert_eq!(stats.published, accepted as u64);
    assert_eq!(stats.dropped, 8 - accepted as u64);

    publisher.close();
    assert!(!publisher.try_publish(job(auth, 9, tokens)));
    assert!(publisher.wait_idle(Duration::from_millis(10)));
    assert_eq!(publisher.stats().dropped, 9 - accepted as u64);
    let _ = fs::remove_dir_all(dir);
}
