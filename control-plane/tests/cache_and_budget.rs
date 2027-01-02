use std::sync::{Arc, Mutex};
use std::time::Duration;

use halomesh_control_plane::prefix::{
    BudgetError, CHECKPOINT_BYTES, Claim, CoalesceKey, DIVERGENCE_SCOPE_CAP, IMAGE_TOKEN_ID,
    MemoryBudget, NEMO_ACTIVE_STATE_BYTES, NEMO_KV_PAGE_BYTES, NEMO_PAGE_TABLE_HOST_BYTES,
    NEMO_SEQ_STATE_BYTES, PAGE_PAYLOAD_BYTES, PAGE_TOKENS, POOL_KV, PrefixCache, PrefixCoalescer,
    PrefixError, WARM_TOOL_PIN_LIMIT,
};
use halomesh_control_plane::tokenizer::ModelArch;

const TOK: [u8; 32] = [7; 32];

fn cache_with(quota: u64) -> PrefixCache {
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(256 * 1024 * 1024, 1_000_000, 1_000_000).expect("budget"),
    ));
    PrefixCache::with_user_quota(budget, quota)
}

fn kv_used(cache: &PrefixCache) -> u64 {
    cache.budget().lock().expect("budget").kv_used()
}

#[test]
fn boundary_checkpoints_match_any_token_boundary_and_share_pages() {
    let mut cache = cache_with(64 * 1024 * 1024);
    let short: Vec<u32> = (1..=37).collect();
    let cp_short = cache
        .insert_checkpoint(11, 7, TOK, short.clone())
        .expect("insert short");
    let mut longer = short.clone();
    longer.extend(38..=90u32);
    let hit = cache
        .acquire_prefix(11, 7, TOK, &longer)
        .expect("lookup")
        .expect("hit at exact non-page boundary");
    assert_eq!(hit.checkpoint_id, cp_short);
    // A 37-token prompt materializes no 128-token pages; only the aligned
    // materialized prefix counts as a cache hit and the tail is re-prefilled.
    assert_eq!(hit.matched_tokens, 0);
    assert_eq!(hit.cache_hit_tokens, 0);
    assert_eq!(hit.tail_len, 37);
    assert!(hit.page_ids.is_empty());
    assert_eq!(cache.checkpoint_len(cp_short), Some(0));
    assert_eq!(cache.checkpoint_refcount(cp_short), Some(1));
    assert!(cache.release_checkpoint(11, cp_short).expect("release"));
    assert_eq!(cache.checkpoint_refcount(cp_short), Some(0));

    // 300-token checkpoint has two full 128-token pages plus a 44-token tail
    // that must never be reported as materialized cache.
    let long: Vec<u32> = (1000..1300).collect();
    let cp_long = cache
        .insert_checkpoint(11, 7, TOK, long.clone())
        .expect("insert long");
    assert_eq!(cache.checkpoint_len(cp_long), Some(256));
    let hit = cache
        .acquire_prefix(11, 7, TOK, &long)
        .expect("lookup")
        .expect("hit");
    assert_eq!(hit.matched_tokens, 256);
    assert_eq!(hit.cache_hit_tokens, 256);
    assert_eq!(hit.tail_len, 44);
    assert_eq!(hit.page_ids.len(), 2);
    assert!(cache.release_checkpoint(11, cp_long).expect("release"));

    // Two branches sharing a 128-token page reuse that page's bytes.
    let mut left: Vec<u32> = (1000..1128).collect();
    left.extend(2000..2128u32);
    let mut right: Vec<u32> = (1000..1128).collect();
    right.extend(3000..3128u32);
    let pages_before = cache.page_count();
    cache
        .insert_checkpoint(11, 7, TOK, left.clone())
        .expect("insert left");
    cache
        .insert_checkpoint(11, 7, TOK, right.clone())
        .expect("insert right");
    // One extra page per right branch beyond existing long pages; the two
    // branches themselves share the first 128-token page.
    assert_eq!(cache.page_count(), pages_before + 2);
    let left_hit = cache
        .acquire_prefix(11, 7, TOK, &left)
        .expect("lookup")
        .expect("left hit");
    let right_hit = cache
        .acquire_prefix(11, 7, TOK, &right)
        .expect("lookup")
        .expect("right hit");
    assert_eq!(left_hit.page_ids[0], right_hit.page_ids[0]);
    assert_ne!(left_hit.page_ids[1], right_hit.page_ids[1]);
    assert!(cache.release_checkpoint(11, left_hit.checkpoint_id).is_ok());
    assert!(
        cache
            .release_checkpoint(11, right_hit.checkpoint_id)
            .is_ok()
    );

    let expected = cache.checkpoint_count() as u64 * CHECKPOINT_BYTES
        + cache.page_count() as u64 * PAGE_PAYLOAD_BYTES;
    assert_eq!(kv_used(&cache), expected);
    cache.purge_user(11).expect("purge");
    assert_eq!(cache.checkpoint_count(), 0);
    assert_eq!(kv_used(&cache), 0);
}

#[test]
fn refcount_lru_and_warm_tool_pin_cap() {
    let mut cache = cache_with(64 * 1024 * 1024);
    let cp1 = cache
        .insert_checkpoint(21, 5, TOK, vec![1, 2, 3])
        .expect("cp1");
    let cp2 = cache
        .insert_checkpoint(21, 5, TOK, vec![4, 5, 6])
        .expect("cp2");
    let hit = cache
        .acquire_prefix(21, 5, TOK, &[1, 2, 3, 9])
        .expect("lookup")
        .expect("hit");
    assert_eq!(hit.checkpoint_id, cp1);
    let evicted = cache.evict_lru_for(21).expect("evict").expect("something");
    assert_eq!(evicted, cp2);
    assert!(cache.release_checkpoint(21, cp1).expect("release"));
    assert_eq!(cache.pin_warm(21, cp1).expect("warm"), cp1);
    assert_eq!(cache.evict_lru_for(21).expect("evict"), None);
    assert!(cache.release_warm(21, cp1).expect("unwarm"));
    assert_eq!(cache.evict_lru_for(21).expect("evict"), Some(cp1));

    // Warm tool pin cap: pinning a 33rd sequence drops the oldest pin.
    let mut big = cache_with(300 * 1024 * 1024);
    let mut ids = Vec::new();
    for token in 0..=WARM_TOOL_PIN_LIMIT {
        ids.push(
            big.insert_checkpoint(22, 5, TOK, vec![token as u32])
                .expect("insert"),
        );
    }
    for id in &ids {
        big.pin_warm(22, *id).expect("pin warm");
    }
    assert_eq!(big.checkpoint_refcount(ids[0]), Some(0));
    assert_eq!(big.checkpoint_refcount(ids[1]), Some(1));
    assert_eq!(big.evict_lru_for(22).expect("evict"), Some(ids[0]));
}

#[test]
fn per_user_soft_quota_never_evicts_other_users_in_quota_prefix() {
    let quota = CHECKPOINT_BYTES + 1024;
    let mut cache = cache_with(quota);
    let a1 = cache
        .insert_checkpoint(31, 1, TOK, vec![10])
        .expect("A1 fits");
    let second = cache.insert_checkpoint(31, 1, TOK, vec![11]);
    assert_eq!(second, Err(PrefixError::QuotaExceeded));
    let b1 = cache
        .insert_checkpoint(32, 1, TOK, vec![20])
        .expect("B1 fits");
    // A must evict its own checkpoint, never B's in-quota hot prefix.
    let evicted = cache.evict_lru_for(31).expect("evict for A");
    assert_eq!(evicted, Some(a1));
    assert!(cache.contains_complete(32, 1, TOK, &[20]));
    assert_eq!(cache.checkpoint_refcount(b1), Some(0));
    let a2 = cache
        .insert_checkpoint(31, 1, TOK, vec![11])
        .expect("A2 fits after own eviction");
    assert!(cache.contains_complete(31, 1, TOK, &[11]));
    assert!(cache.contains_complete(32, 1, TOK, &[20]));
    // A has no own unpinned page and B is under quota: B is protected.
    let hit = cache
        .acquire_prefix(31, 1, TOK, &[11])
        .expect("lookup")
        .expect("hit");
    assert_eq!(cache.evict_lru_for(31).expect("evict"), None);
    assert!(cache.contains_complete(32, 1, TOK, &[20]));
    cache
        .release_checkpoint(31, hit.checkpoint_id)
        .expect("release");
    let _ = a2;
    let _ = PAGE_TOKENS;
}

#[tokio::test]
async fn same_user_single_flight_coalescing_timeout_and_purge() {
    let coalescer = Arc::new(PrefixCoalescer::new());
    let key = CoalesceKey {
        owner: 44,
        model: 9,
        tokenizer: TOK,
        prefix_hash: [3; 32],
    };
    let Claim::Leader(leader) = coalescer.claim(key) else {
        panic!("first claim must lead");
    };
    let Claim::Waiter(waiter) = coalescer.claim(key) else {
        panic!("second claim must wait");
    };
    let handle = tokio::spawn(async move { waiter.wait(Duration::from_secs(2)).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    leader.finish(true);
    assert!(handle.await.expect("join"));

    let key2 = CoalesceKey {
        prefix_hash: [4; 32],
        ..key
    };
    let Claim::Leader(leader2) = coalescer.claim(key2) else {
        panic!("leader2");
    };
    let Claim::Waiter(waiter2) = coalescer.claim(key2) else {
        panic!("waiter2");
    };
    assert!(!waiter2.wait(Duration::from_millis(20)).await);
    leader2.finish(false);

    let key3 = CoalesceKey {
        prefix_hash: [5; 32],
        ..key
    };
    let Claim::Leader(_leader3) = coalescer.claim(key3) else {
        panic!("leader3");
    };
    let Claim::Waiter(waiter3) = coalescer.claim(key3) else {
        panic!("waiter3");
    };
    let handle = tokio::spawn(async move { waiter3.wait(Duration::from_secs(2)).await });
    tokio::time::sleep(Duration::from_millis(10)).await;
    coalescer.purge_user(44);
    assert!(!handle.await.expect("join"));
}

#[tokio::test]
async fn leader_guard_generation_race_is_terminal() {
    let coalescer = Arc::new(PrefixCoalescer::new());
    let key = CoalesceKey {
        owner: 45,
        model: 9,
        tokenizer: TOK,
        prefix_hash: [8; 32],
    };
    let Claim::Leader(old) = coalescer.claim(key) else {
        panic!("A leader");
    };
    coalescer.purge_user(45);
    let Claim::Leader(new_leader) = coalescer.claim(key) else {
        panic!("B leader after purge");
    };
    // Dropping the stale generation must not remove B's entry.
    drop(old);
    let Claim::Waiter(waiter) = coalescer.claim(key) else {
        panic!("C must be a waiter on B, not a second leader");
    };
    let waiter_task = tokio::spawn(async move { waiter.wait(Duration::from_secs(2)).await });
    tokio::time::sleep(Duration::from_millis(10)).await;
    new_leader.finish(true);
    assert!(waiter_task.await.expect("join"));
}

#[test]
fn page_identity_is_parent_linked_and_cannot_alias_divergent_histories() {
    let mut cache = cache_with(64 * 1024 * 1024);
    let mut first = vec![7u32; 256];
    first[0] = 1;
    let cp_a = cache
        .insert_checkpoint(1, 2, TOK, first.clone())
        .expect("insert A");
    let hit_a = cache
        .acquire_prefix(1, 2, TOK, &first)
        .expect("lookup A")
        .expect("hit A");
    let mut second = vec![7u32; 256];
    second[0] = 2;
    let cp_b = cache
        .insert_checkpoint(1, 2, TOK, second.clone())
        .expect("insert B");
    let hit_b = cache
        .acquire_prefix(1, 2, TOK, &second)
        .expect("lookup B")
        .expect("hit B");
    assert_eq!(hit_a.page_ids.len(), 2);
    assert_eq!(hit_b.page_ids.len(), 2);
    assert_ne!(hit_a.page_ids[0], hit_b.page_ids[0]);
    assert_ne!(
        hit_a.page_ids[1], hit_b.page_ids[1],
        "page 1 must not alias across histories that diverged at page 0"
    );
    assert!(cache.release_checkpoint(1, cp_a).expect("release A"));
    assert!(cache.release_checkpoint(1, cp_b).expect("release B"));
}

#[test]
fn nemo_cache_treats_129264_as_ordinary_and_legacy_keeps_missing_image_digest() {
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(256 * 1024 * 1024, 1_000_000, 1_000_000).expect("budget"),
    ));
    let tokens = vec![IMAGE_TOKEN_ID; 256];
    let nemo_quota = NEMO_ACTIVE_STATE_BYTES + 2 * NEMO_KV_PAGE_BYTES;
    let mut nemo =
        PrefixCache::with_user_quota_for_arch(budget.clone(), nemo_quota, ModelArch::NemoChonk);
    let nemo_cp = nemo
        .insert_checkpoint(7, 2, TOK, tokens.clone())
        .expect("nemo checkpoint");
    let nemo_hit = nemo
        .acquire_prefix(7, 2, TOK, &tokens)
        .expect("nemo lookup")
        .expect("nemo hit");
    assert_eq!(nemo_hit.checkpoint_id, nemo_cp);
    assert_eq!(
        nemo.acquire_prefix_with_images(7, 2, TOK, &tokens, &[[1; 32]]),
        Err(PrefixError::ImagesUnsupported)
    );
    assert_eq!(
        nemo.insert_checkpoint_with_images(7, 2, TOK, tokens.clone(), &[[1; 32]]),
        Err(PrefixError::ImagesUnsupported)
    );

    let mut legacy =
        PrefixCache::with_user_quota_for_arch(budget, 64 * 1024 * 1024, ModelArch::DeepSeekV4);
    let legacy_cp = legacy
        .insert_checkpoint(7, 2, TOK, tokens.clone())
        .expect("legacy missing-image checkpoint");
    let legacy_hit = legacy
        .acquire_prefix(7, 2, TOK, &tokens)
        .expect("legacy lookup")
        .expect("legacy hit");
    assert_eq!(legacy_hit.checkpoint_id, legacy_cp);
    assert!(
        legacy
            .acquire_prefix_with_images(7, 2, TOK, &tokens, &[[1; 32]])
            .expect("legacy lookup with digest")
            .is_none(),
        "legacy missing-image checkpoint must not satisfy a real image digest"
    );
}

#[test]
fn nemo_arch_budget_matches_native_runtime_and_bounds_native_pool() {
    #[cfg(not(feature = "nemo-nano"))]
    const NEMO_KV_PAGE_EXPECTED: u64 = 1_966_080;
    #[cfg(feature = "nemo-nano")]
    const NEMO_KV_PAGE_EXPECTED: u64 = 1_310_720;
    #[cfg(not(feature = "nemo-nano"))]
    const NEMO_ACTIVE_STATE_EXPECTED: u64 = 118_374_400;
    #[cfg(feature = "nemo-nano")]
    const NEMO_ACTIVE_STATE_EXPECTED: u64 = 56_819_712;
    #[cfg(not(feature = "nemo-nano"))]
    const NEMO_SEQ_STATE_EXPECTED: u64 = 118_407_168;
    #[cfg(feature = "nemo-nano")]
    const NEMO_SEQ_STATE_EXPECTED: u64 = 56_852_480;
    assert_eq!(NEMO_KV_PAGE_BYTES, NEMO_KV_PAGE_EXPECTED);
    assert_eq!(NEMO_ACTIVE_STATE_BYTES, NEMO_ACTIVE_STATE_EXPECTED);
    assert_eq!(NEMO_PAGE_TABLE_HOST_BYTES, 32_768);
    assert_eq!(NEMO_SEQ_STATE_BYTES, NEMO_SEQ_STATE_EXPECTED);
    assert_eq!(PAGE_PAYLOAD_BYTES, 113_920);
    assert_eq!(CHECKPOINT_BYTES, 2_729_902);

    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(512 * 1024 * 1024, 1_000_000, 1_000_000).expect("budget"),
    ));
    let mut nemo = PrefixCache::with_user_quota_for_arch_and_pool(
        budget.clone(),
        512 * 1024 * 1024,
        ModelArch::NemoChonk,
        NEMO_KV_PAGE_BYTES * 2,
    )
    .expect("nemo cache");
    let tokens = vec![IMAGE_TOKEN_ID; 256];
    let cp = nemo
        .insert_checkpoint(7, 2, TOK, tokens.clone())
        .expect("nemo checkpoint");
    let expected = NEMO_ACTIVE_STATE_BYTES + 2 * NEMO_KV_PAGE_BYTES;
    assert_eq!(kv_used(&nemo), expected);
    assert_eq!(nemo.user_used_bytes(7), expected);

    // A third native page cannot fit the two-page pool.
    assert_eq!(
        nemo.insert_checkpoint(7, 2, TOK, vec![IMAGE_TOKEN_ID + 1; 128]),
        Err(PrefixError::KvPoolExceeded)
    );
    assert_eq!(nemo.page_count(), 2);
    assert_eq!(kv_used(&nemo), expected);
    assert_eq!(nemo.evict_lru_for(7).expect("evict nemo"), Some(cp));
    assert_eq!(kv_used(&nemo), 0);
    assert!(
        nemo.insert_checkpoint(7, 2, TOK, vec![IMAGE_TOKEN_ID + 1; 128])
            .is_ok()
    );

    // Impossible native pool sizes fail closed.
    assert_eq!(
        PrefixCache::with_user_quota_for_arch_and_pool(
            budget.clone(),
            1,
            ModelArch::NemoChonk,
            NEMO_KV_PAGE_BYTES - 1,
        )
        .err(),
        Some(PrefixError::InvalidKvPool)
    );
    assert_eq!(
        PrefixCache::with_user_quota_for_arch_and_pool(
            budget.clone(),
            1,
            ModelArch::NemoChonk,
            u64::MAX,
        )
        .err(),
        Some(PrefixError::InvalidKvPool)
    );

    // DeepSeek/Spellbreak accounting stays on its original constants.
    let mut legacy = PrefixCache::with_user_quota_for_arch_and_pool(
        budget,
        64 * 1024 * 1024,
        ModelArch::DeepSeekV4,
        4 * 1024 * 1024 * 1024,
    )
    .expect("legacy cache");
    let legacy_cp = legacy
        .insert_checkpoint(9, 2, TOK, vec![IMAGE_TOKEN_ID; 256])
        .expect("legacy checkpoint");
    assert_eq!(
        legacy.user_used_bytes(9),
        CHECKPOINT_BYTES + 2 * PAGE_PAYLOAD_BYTES
    );
    assert_ne!(
        legacy.user_used_bytes(9),
        NEMO_ACTIVE_STATE_BYTES + 2 * NEMO_KV_PAGE_BYTES
    );
    assert_eq!(
        legacy.evict_lru_for(9).expect("evict legacy"),
        Some(legacy_cp)
    );
    assert_eq!(legacy.user_used_bytes(9), 0);
}

#[test]
fn page_identity_binds_tokenizer_and_image_content() {
    let mut cache = cache_with(64 * 1024 * 1024);
    let tokens = vec![129_264u32; 128];
    let digest_a = [1u8; 32];
    let digest_b = [2u8; 32];
    let cp_a = cache
        .insert_checkpoint_with_images(7, 2, TOK, tokens.clone(), &[digest_a])
        .expect("insert A");
    let cp_b = cache
        .insert_checkpoint_with_images(7, 2, TOK, tokens.clone(), &[digest_b])
        .expect("insert B");
    assert_ne!(cp_a, cp_b);
    assert_eq!(cache.page_count(), 2);
    let hit_a = cache
        .acquire_prefix_with_images(7, 2, TOK, &tokens, &[digest_a])
        .expect("lookup")
        .expect("hit A");
    let hit_b = cache
        .acquire_prefix_with_images(7, 2, TOK, &tokens, &[digest_b])
        .expect("lookup")
        .expect("hit B");
    assert_eq!(hit_a.checkpoint_id, cp_a);
    assert_eq!(hit_b.checkpoint_id, cp_b);
    assert_ne!(hit_a.page_ids[0], hit_b.page_ids[0]);
    assert!(
        cache
            .acquire_prefix(7, 2, TOK, &tokens)
            .expect("lookup")
            .is_none()
    );
    assert!(cache.release_checkpoint(7, cp_a).expect("release A"));
    assert!(cache.release_checkpoint(7, cp_b).expect("release B"));
}

#[test]
fn purge_reclaims_live_checkpoint_on_final_release() {
    let mut cache = cache_with(64 * 1024 * 1024);
    let cp = cache
        .insert_checkpoint(51, 1, TOK, vec![1, 2, 3])
        .expect("insert");
    let hit = cache
        .acquire_prefix(51, 1, TOK, &[1, 2, 3])
        .expect("lookup")
        .expect("hit");
    assert_eq!(cache.purge_user(51).expect("purge"), 0);
    assert_eq!(cache.checkpoint_count(), 1);
    assert!(
        cache
            .release_checkpoint(51, hit.checkpoint_id)
            .expect("release")
    );
    assert_eq!(cache.checkpoint_count(), 0);
    assert_eq!(kv_used(&cache), 0);
    let _ = cp;
}

#[test]
fn pending_purge_fence_denies_acquire_until_last_lease_releases() {
    let mut cache = cache_with(64 * 1024 * 1024);
    let cp = cache
        .insert_checkpoint(52, 1, TOK, vec![1, 2, 3])
        .expect("insert");
    let hit = cache
        .acquire_prefix(52, 1, TOK, &[1, 2, 3])
        .expect("lookup")
        .expect("hit");
    assert_eq!(cache.purge_user(52).expect("purge"), 0);
    assert!(cache.is_purge_pending(52));
    assert!(!cache.contains_complete(52, 1, TOK, &[1, 2, 3]));
    assert!(matches!(
        cache.pin_warm(52, cp),
        Err(PrefixError::AccessDenied)
    ));
    assert!(matches!(
        cache.insert_checkpoint(52, 1, TOK, vec![4]),
        Err(PrefixError::AccessDenied)
    ));
    assert!(
        cache
            .acquire_prefix(52, 1, TOK, &[1, 2, 3])
            .expect("fenced lookup")
            .is_none(),
        "pending purge must deny new acquires even while pages are pinned"
    );
    assert!(cache.is_purge_pending(52));
    assert!(
        cache
            .release_checkpoint(52, hit.checkpoint_id)
            .expect("release")
    );
    assert!(!cache.is_purge_pending(52));
    assert_eq!(cache.checkpoint_count(), 0);
    assert_eq!(kv_used(&cache), 0);
    assert!(cache.insert_checkpoint(52, 1, TOK, vec![4]).is_ok());
}

#[tokio::test]
async fn pending_purge_fence_denies_coalescer_claim() {
    let coalescer = PrefixCoalescer::new();
    let key = CoalesceKey {
        owner: 53,
        model: 9,
        tokenizer: TOK,
        prefix_hash: [9; 32],
    };
    coalescer.set_pending_purge(53, true);
    assert!(matches!(coalescer.claim(key), Claim::Denied));
    coalescer.set_pending_purge(53, false);
    assert!(matches!(coalescer.claim(key), Claim::Leader(_)));
}

#[test]
fn divergence_tracker_reports_first_diff_page_and_purges_owner() {
    let mut cache = cache_with(64 * 1024 * 1024);
    let base: Vec<u32> = (0..300u32).collect();
    let first = cache.observe_prefix_divergence(61, 7, TOK, &base, Some(128));
    assert_eq!(first.first_diff_page, -1);
    assert!(!first.diverged_before_system_tools);
    assert_eq!(first.hit_ratio_milli, 0);
    let same = cache.observe_prefix_divergence(61, 7, TOK, &base, Some(128));
    assert_eq!(same.first_diff_page, -1);
    assert!(!same.diverged_before_system_tools);
    assert_eq!(same.hit_ratio_milli, 1000);

    let mut early = base.clone();
    early[3] = 99_999;
    let early_stats = cache.observe_prefix_divergence(61, 7, TOK, &early, Some(128));
    assert_eq!(early_stats.first_diff_page, 0);
    assert!(early_stats.diverged_before_system_tools);
    assert_eq!(early_stats.hit_ratio_milli, 0);

    let mut late = early.clone();
    late[130] = 88_888;
    let late_stats = cache.observe_prefix_divergence(61, 7, TOK, &late, Some(128));
    assert_eq!(late_stats.first_diff_page, 1);
    assert!(!late_stats.diverged_before_system_tools);
    assert_eq!(late_stats.hit_ratio_milli, 500);

    let other_user = cache.observe_prefix_divergence(62, 7, TOK, &base, Some(128));
    assert_eq!(other_user.first_diff_page, -1);
    assert_eq!(cache.divergence_scope_count(), 2);
    cache.purge_user(61).expect("purge");
    assert_eq!(cache.divergence_scope_count(), 1);

    for owner in 100..200u32 {
        cache.observe_prefix_divergence(owner, 7, TOK, &base, Some(128));
    }
    assert_eq!(cache.divergence_scope_count(), DIVERGENCE_SCOPE_CAP);
}

#[test]
fn verified_scalar_bounds_fail_closed_on_overflow_and_invalid_pool() {
    assert_eq!(
        MemoryBudget::new(u64::MAX, u64::MAX, 1),
        Err(BudgetError::BrokenInvariant)
    );
    assert_eq!(
        halomesh_core::budget_try_reserve(u64::MAX, 1, 0, 0, u64::MAX, 1, POOL_KV),
        halomesh_core::REJECT_U64
    );
    assert_eq!(
        halomesh_core::budget_try_reserve(0, 0, 0, 0, 10, 0, POOL_KV),
        halomesh_core::REJECT_U64
    );
    assert_eq!(
        halomesh_core::budget_try_reserve(0, 0, 0, 0, 10, 1, 2),
        halomesh_core::REJECT_U64
    );
    assert_eq!(
        halomesh_core::seq_try_admit(u32::MAX - 2, 5, u32::MAX),
        halomesh_core::REJECT_U32
    );
    assert_eq!(halomesh_core::choose_prefill_chunk(100, 20, 10, 64), 0);
    assert_eq!(halomesh_core::choose_prefill_chunk(100, 4, 64, 32), 32);
    assert_eq!(halomesh_core::choose_prefill_chunk(10, 4, 64, 32), 10);
    assert!(halomesh_core::kv_quota_admit(5, 10, 5, 10, 5));
    assert!(!halomesh_core::kv_quota_admit(5, 10, 5, 10, 6));
    assert!(!halomesh_core::kv_evict_allowed(false, false, false));
    assert!(halomesh_core::kv_evict_allowed(true, false, false));
    assert!(halomesh_core::kv_evict_allowed(false, true, false));
    assert!(!halomesh_core::kv_evict_allowed(true, true, true));
}
