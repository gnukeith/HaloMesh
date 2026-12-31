use std::ffi::c_void;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use halomesh_control_plane::ffi::{
    Backend, DispatchTicket, FfiBackend, FinishReason, HM_ENGINE_ABI_VERSION, HM_KV_PAGE_BYTES,
    HM_KV_PAGE_SLOTS, HmLoadShardsReq, HmStepBatch, HmStepSlot, HmTokenCb, HmTokenEvent,
    MockBackend, RingSink, StringSink, TOKEN_RING_CAP, TokenRing,
};
use halomesh_control_plane::keys::{KeyError, KeyStore};
use halomesh_control_plane::prefix::{MemoryBudget, PrefixCache, PrefixError};
use halomesh_control_plane::scheduler::{Scheduler, SchedulerConfig, SchedulerError};

static COUNTER: AtomicU64 = AtomicU64::new(0);
const TOK: [u8; 32] = [9; 32];

fn temp_dir(label: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-test-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn cross_user_prefix_and_armor_isolation() {
    let dir = temp_dir("isolation");
    let keys = KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys");
    let user_a = keys.add_key(Some(101), true, false).expect("key A");
    let user_b = keys.add_key(Some(202), true, false).expect("key B");
    let ctx_a = keys.verify(&user_a.raw_key).expect("auth A");
    let ctx_b = keys.verify(&user_b.raw_key).expect("auth B");
    assert_eq!(ctx_a.user_id, 101);
    assert_eq!(ctx_b.user_id, 202);
    assert_eq!(halomesh_core::armor_decision(101, 101, true, true), 1);
    assert_eq!(
        halomesh_core::armor_decision(101, 101, ctx_a.armor_default, false),
        2
    );
    assert_eq!(halomesh_core::armor_decision(101, 202, true, false), 0);

    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(64 * 1024 * 1024, 500_000, 100_000).expect("budget"),
    ));
    let mut cache = PrefixCache::new(budget);
    let tokens: Vec<u32> = (0..128).collect();
    let cp = cache
        .insert_checkpoint(101, 7, TOK, tokens.clone())
        .expect("insert A checkpoint");
    assert!(
        cache
            .acquire_prefix(202, 7, TOK, &tokens)
            .expect("lookup B")
            .is_none()
    );
    assert_eq!(
        cache.release_checkpoint(202, cp),
        Err(PrefixError::AccessDenied)
    );
    let hit = cache
        .acquire_prefix(101, 7, TOK, &tokens)
        .expect("lookup A")
        .expect("A hit");
    assert_eq!(hit.checkpoint_id, cp);
    assert_eq!(hit.page_ids.len(), 1);
    assert_eq!(halomesh_core::page_id_owner(hit.page_ids[0]), 101);
    assert!(cache.release_checkpoint(101, cp).expect("release A"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn instant_revocation_prevents_backend_dispatch() {
    let dir = temp_dir("revoke");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let created = keys.add_key(Some(5), true, false).expect("key");
    let auth = keys.verify(&created.raw_key).expect("auth");
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(64 * 1024 * 1024, 500_000, 100_000).expect("budget"),
    ));
    let mock = Arc::new(MockBackend::new());
    let backend: Arc<dyn Backend> = mock.clone();
    let scheduler = Scheduler::new(
        keys.clone(),
        budget.clone(),
        backend,
        SchedulerConfig {
            max_seqs: 2,
            max_batch_tokens: 64,
            prefill_chunk_cap: 32,
            ..SchedulerConfig::default()
        },
    );
    let sink = StringSink::default();
    let cancel = Arc::new(AtomicBool::new(false));
    let first = scheduler
        .submit_batch(
            &auth,
            auth.user_id,
            "test-model",
            vec![1, 2, 3],
            4,
            true,
            None,
            None,
            cancel.clone(),
            &sink,
        )
        .expect("first batch");
    assert_eq!(first.output_tokens, 4);
    assert_eq!(mock.call_count(), 1);
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);

    let cross_user = scheduler.submit_batch(
        &auth,
        999,
        "test-model",
        vec![1, 2, 3],
        4,
        true,
        None,
        None,
        cancel.clone(),
        &sink,
    );
    assert!(matches!(cross_user, Err(SchedulerError::KeyRevoked)));
    assert_eq!(mock.call_count(), 1);

    assert!(keys.revoke(created.info.id).expect("revoke"));
    assert!(keys.verify(&created.raw_key).is_none());
    assert!(!keys.dispatch_gate(&auth, auth.user_id));
    let denied = scheduler.submit_batch(
        &auth,
        auth.user_id,
        "test-model",
        vec![1, 2, 3],
        4,
        true,
        None,
        None,
        cancel,
        &sink,
    );
    assert!(matches!(denied, Err(SchedulerError::KeyRevoked)));
    assert_eq!(mock.call_count(), 1);

    assert_eq!(scheduler.admit_sequences(2), Ok(2));
    assert!(matches!(
        scheduler.admit_sequences(1),
        Err(SchedulerError::Capacity)
    ));
    assert_eq!(scheduler.complete_sequences(2), Ok(0));
    assert_eq!(scheduler.choose_prefill_chunk(100, 4), 32);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deleted_user_id_is_never_reused_and_u32_max_rejected() {
    let dir = temp_dir("monotonic-uid");
    let keys = KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys");
    let first = keys.add_key(None, true, false).expect("first");
    assert_eq!(first.info.user_id, 1);
    assert!(keys.delete(first.info.id).expect("delete first"));
    let second = keys.add_key(None, true, false).expect("second");
    assert_eq!(second.info.user_id, 2);
    assert!(matches!(
        keys.add_key(Some(1), true, false),
        Err(KeyError::InvalidUserId(_))
    ));
    assert!(matches!(
        keys.add_key(Some(0), true, false),
        Err(KeyError::InvalidUserId(_))
    ));
    assert!(matches!(
        keys.add_key(Some(u32::MAX), true, false),
        Err(KeyError::InvalidUserId(_))
    ));
    let reopened =
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("reopen");
    assert!(reopened.delete(second.info.id).expect("delete second"));
    let third = reopened.add_key(None, true, false).expect("third");
    assert_eq!(third.info.user_id, 3);
    let _ = fs::remove_dir_all(&dir);
}

unsafe extern "C" fn fake_step(
    _ctx: *mut c_void,
    batch: *const HmStepBatch,
    cb: HmTokenCb,
    cb_ctx: *mut c_void,
) -> i32 {
    // SAFETY: engine ABI guarantees a live batch pointer for the call.
    let batch = unsafe { &*batch };
    assert_eq!(batch.abi_version, HM_ENGINE_ABI_VERSION);
    assert_eq!(batch.world_size, 3);
    assert_eq!(batch.n_slots, 1);
    if batch.slots[0].kind == 3 {
        return 0;
    }
    assert!(batch.n_inline_tokens > 0);
    let text = b"hello";
    let event = HmTokenEvent {
        seq_id: 1,
        token_id: 7,
        index: 0,
        flags: 3,
        step_id: batch.step_id,
        text: text.as_ptr(),
        text_len: text.len() as u32,
        slot_index: 0,
    };
    // SAFETY: callback pointer and context came from the caller.
    if unsafe { cb(cb_ctx, &event) } != 0 {
        return -2;
    }
    0
}

#[test]
fn ffi_abi_v4_layout_and_streaming_callback() {
    assert_eq!(std::mem::size_of::<HmStepSlot>(), 48);
    assert_eq!(std::mem::offset_of!(HmStepSlot, new_pages), 24);
    assert_eq!(std::mem::offset_of!(HmStepSlot, total_prompt_tokens), 40);
    assert_eq!(std::mem::offset_of!(HmStepSlot, late_flags), 44);
    assert_eq!(std::mem::size_of::<HmStepBatch>(), 13560);
    assert_eq!(std::mem::offset_of!(HmStepBatch, reserved0), 20);
    assert_eq!(std::mem::offset_of!(HmStepBatch, kv_generation), 24);
    assert_eq!(std::mem::offset_of!(HmStepBatch, slots), 248);
    assert_eq!(std::mem::size_of::<HmLoadShardsReq>(), 80);
    assert_eq!(std::mem::offset_of!(HmLoadShardsReq, gguf_paths), 64);
    assert_eq!(std::mem::offset_of!(HmLoadShardsReq, gguf_count), 72);
    let batch = HmStepBatch::empty(1);
    assert_eq!(batch.reserved0, 0);
    assert_eq!(std::mem::offset_of!(HmStepBatch, inline_tokens), 12536);
    assert_eq!(std::mem::size_of::<HmTokenEvent>(), 40);
    assert_eq!(std::mem::offset_of!(HmTokenEvent, slot_index), 36);
    assert!(HM_KV_PAGE_SLOTS as u64 * HM_KV_PAGE_BYTES as u64 <= 4u64 * 1024 * 1024 * 1024);

    let ring = TokenRing::with_text(true);
    let sink = RingSink {
        ring: ring.clone(),
        seq_id: 1,
    };
    assert!(halomesh_control_plane::ffi::TokenSink::emit(
        &sink, 4, "abc", 0, 0
    ));
    halomesh_control_plane::ffi::TokenSink::flush(&sink);
    let mut entries = Vec::new();
    assert_eq!(ring.drain_entries(&mut entries), 1);
    assert_eq!(entries[0].slot.token_id, 4);
    assert_eq!(entries[0].text, "abc");

    // Overflow fails closed without blocking; order is preserved on drain.
    let small = TokenRing::new();
    for index in 0..(TOKEN_RING_CAP as u32 + 1) {
        let _ = small.push_slot(halomesh_control_plane::ffi::TokenSlot {
            seq_id: 9,
            token_id: index,
            index,
            flags: 0,
        });
    }
    assert!(small.overflow.load(Ordering::Acquire));
    let mut drained = Vec::new();
    assert_eq!(small.drain(&mut drained), TOKEN_RING_CAP);
    assert_eq!(drained[0].token_id, 0);
    assert_eq!(
        drained[TOKEN_RING_CAP - 1].token_id,
        TOKEN_RING_CAP as u32 - 1
    );

    let dir = temp_dir("ffi-real");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let created = keys.add_key(Some(12), true, false).expect("key");
    let auth = keys.verify(&created.raw_key).expect("auth");
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(64 * 1024 * 1024, 500_000, 100_000).expect("budget"),
    ));
    // SAFETY: fake_step ignores `ctx`, is thread-safe, checks ABI, and never unwinds.
    let backend: Arc<dyn Backend> =
        Arc::new(unsafe { FfiBackend::new(std::ptr::null_mut(), fake_step) });
    let scheduler = Scheduler::new(keys, budget.clone(), backend, SchedulerConfig::default());
    let sink = StringSink::default();
    let result = scheduler
        .submit_batch(
            &auth,
            auth.user_id,
            "deepseek-v4.1",
            vec![1, 2, 3, 4],
            16,
            true,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            &sink,
        )
        .expect("ffi batch");
    assert_eq!(result.output_tokens, 1);
    assert_eq!(result.finish_reason, FinishReason::Stop);
    assert_eq!(sink.text.lock().expect("text").as_str(), "hello");
    assert_eq!(scheduler.running(), 0);
    assert_eq!(budget.lock().expect("budget").kv_used(), 0);

    assert_eq!(scheduler.reserve_engram_hot_cache(1_000_000), Ok(1_000_000));
    assert_eq!(budget.lock().expect("budget").engram_used(), 1_000_000);
    assert_eq!(scheduler.release_engram_hot_cache(1_000_000), Ok(0));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn admin_metrics_require_admin_key() {
    let dir = temp_dir("admin");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let keys =
        KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), Some(admin_key)).expect("keys");
    let admin = keys.verify(admin_key).expect("admin auth");
    assert!(admin.admin);
    let user = keys.add_key(Some(9), true, false).expect("user");
    let user_ctx = keys.verify(&user.raw_key).expect("user auth");
    assert!(!user_ctx.admin);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn keys_db_permissions_delete_and_persistence() {
    let dir = temp_dir("keystore");
    let db_path = dir.join("keys.db");
    let pepper_path = dir.join("pepper.bin");
    let admin_key = "hm1_admin_key_for_tests_0123456789abcdef";
    let store = KeyStore::open(&db_path, &pepper_path, Some(admin_key)).expect("open");
    let created = store.add_key(Some(77), false, false).expect("add");
    assert_eq!(
        fs::metadata(&db_path)
            .expect("db meta")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert_eq!(
        fs::metadata(&pepper_path)
            .expect("pepper meta")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    let raw_db = fs::read_to_string(&db_path).expect("read db");
    assert!(!raw_db.contains(&created.raw_key));
    assert!(!raw_db.contains("hm1_"));

    let reopened = KeyStore::open(&db_path, &pepper_path, Some(admin_key)).expect("reopen");
    assert_eq!(
        reopened
            .verify(&created.raw_key)
            .expect("verify raw")
            .user_id,
        77
    );
    assert!(reopened.delete(created.info.id).expect("delete"));
    let reopened_after_delete =
        KeyStore::open(&db_path, &pepper_path, Some(admin_key)).expect("reopen deleted");
    assert!(reopened_after_delete.verify(&created.raw_key).is_none());

    fs::set_permissions(&db_path, fs::Permissions::from_mode(0o644)).expect("chmod db");
    let loose_db = KeyStore::open(&db_path, &pepper_path, Some(admin_key));
    assert!(matches!(
        loose_db,
        Err(KeyError::PermissionsTooLoose { .. })
    ));
    fs::set_permissions(&db_path, fs::Permissions::from_mode(0o600)).expect("chmod restore");
    fs::set_permissions(&pepper_path, fs::Permissions::from_mode(0o640)).expect("chmod pepper");
    let loose_pepper = KeyStore::open(&db_path, &pepper_path, Some(admin_key));
    assert!(matches!(
        loose_pepper,
        Err(KeyError::PermissionsTooLoose { .. })
    ));
    let _ = fs::remove_dir_all(&dir);
}

#[allow(dead_code)]
fn _assert_ticket_type(_ticket: &DispatchTicket) {}

#[test]
fn key_epoch_advances_on_credential_mutations() {
    let dir = temp_dir("epoch");
    let keys = KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys");
    let base = keys.epoch();
    let created = keys.add_key(Some(91), true, false).expect("add");
    let after_add = keys.epoch();
    assert!(after_add > base);
    assert!(keys.revoke(created.info.id).expect("revoke"));
    let after_revoke = keys.epoch();
    assert!(after_revoke > after_add);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn revoke_with_user_status_reports_remaining_active_keys() {
    let dir = temp_dir("revoke-status");
    let keys = KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys");
    let first = keys.add_key(Some(92), false, false).expect("first key");
    let second = keys.add_key(Some(92), false, false).expect("second key");
    assert_eq!(
        keys.revoke_with_user_status(first.info.id).expect("revoke"),
        Some((92, true))
    );
    assert_eq!(
        keys.revoke_with_user_status(second.info.id)
            .expect("revoke"),
        Some((92, false))
    );
    assert_eq!(
        keys.revoke_with_user_status(u64::MAX).expect("missing"),
        None
    );
    let _ = fs::remove_dir_all(&dir);
}
