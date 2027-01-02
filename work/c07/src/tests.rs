// C07 - Committed Frontier Ledger tests. Standalone: rustc --test, no cargo.
#![allow(clippy::too_many_arguments)]

#[path = "cfl.rs"]
mod cfl;
use cfl::*;
use std::collections::HashMap;

// Two distinct native token ids that detokenize to identical bytes, as real
// tokenizers have for added, masked or byte-fallback tokens. This is the only
// input class where the byte-exact guard fires and the rendered-prefix guard
// does not.
pub const OPAQUE_A: u32 = 259;
pub const OPAQUE_B: u32 = 260;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

fn owner(n: u32) -> OwnerKey {
    OwnerKey { user_id: 1 + n / 2, key_id: 10 + n as u64, scope: 100 + n as u64, tokenizer: 7, conv: 1 }
}

fn tool_tail(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1 + (i % 250)).collect()
}

#[allow(clippy::too_many_arguments)]
fn build_turn(
    ledger: &mut Ledger,
    model: &mut Model,
    who: OwnerKey,
    prompt: &[u32],
    emitted: &[u32],
    unpublished: u32,
    armor: bool,
    images: u32,
    now: u64,
) -> u32 {
    assert!(ledger.begin(who, armor, images, now));
    ledger.note(who, prompt);
    let seq = model.open(who.scope);
    if prompt.len() > 1 {
        model.seqs.get_mut(&seq).expect("seq").prefix_end =
            (prompt.len() as u32 - 1) / PAGE * PAGE;
    }
    model.prefill(seq, prompt);
    for (i, &t) in emitted.iter().enumerate() {
        model.decode(seq, t, (i as u32) < emitted.len() as u32 - unpublished);
    }
    ledger.note(who, emitted);
    let (processed, _he, total_emitted) = model.parked_state(seq);
    let published = prompt.len() as u32 + (emitted.len() as u32 - unpublished);
    ledger.seal(who, processed, published, total_emitted, now)
}

fn req_for(who: OwnerKey, armor: bool, skew: bool, gen: u64) -> Req {
    Req { owner: who, scope: who.scope, tokenizer: who.tokenizer, armor, images: 0, skew, gen, parked_hit: false }
}

// ------------------------------------------------------------------ controls
#[test]
fn sha256_matches_published_vectors() {
    assert_eq!(
        hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_ne!(sha256(b"a"), sha256(b"b"));
}

#[test]
fn tokenizer_is_non_canonical() {
    let native = vec![32u32, 32];
    assert_eq!(render_engine(&native), b"  ".to_vec());
    assert_eq!(encode(b"  "), vec![TOK_DBLSPACE]);
    assert_ne!(encode(&render_engine(&native)), native);
    // Two distinct native id sequences render to identical bytes.
    assert_eq!(render_engine(&[TOK_DBLSPACE]), render_engine(&native));
    assert_ne!(vec![TOK_DBLSPACE], native);
    // Renderer skew: same ids, different bytes on the API side.
    let ids = vec![TOK_TURN, 65, TOK_TOOL];
    assert_ne!(render_engine(&ids), render_client(&ids, true));
    assert_eq!(render_engine(&ids), render_client(&ids, false));
}

// ------------------------------------------------------------------ frontier
#[test]
fn non_published_final_tokens_never_enter_a_committed_page() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..128).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..300).map(|i| 1 + (i * 3) % 250).collect();
    // processed = 427, published = 378, chained = 384 tokens (3 pages).
    let f = build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 50, true, 0, 1);
    assert_eq!(f, 256, "frontier must be capped by the published prefix");
    let r = &ledger.records[&who];
    assert_eq!(r.frontier, 256);
    assert!(r.frontier <= r.published / PAGE * PAGE);
    assert!(r.frontier <= r.processed / PAGE * PAGE);
    assert_eq!(r.tok_chain.len(), 2);
}

#[test]
fn partial_page_is_never_a_frontier_and_its_memory_is_released() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..128).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..300).map(|i| 1 + (i * 3) % 250).collect();
    build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 50, true, 0, 1);
    // 428 tokens in history, 256 committed: 172 tokens (1.34 pages) are dropped.
    assert_eq!(ledger.retained_bytes(), 2 * LEDGER_PAGE_BYTES);
    assert_eq!(ledger.host_checkpoint_bytes(), 256 * 4 + 2 * 4);
    assert_eq!(ledger.engine_slot_bytes(), PREFIX_SLOT_BYTES);
    assert_eq!(ledger.records[&who].frontier % PAGE, 0);
}

#[test]
fn hold_requires_byte_exact_native_token_ids() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    let f = build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    assert_eq!(f, 640);
    let gen = ledger.records[&who].gen;
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    let plan = ledger.hold(&req_for(who, true, false, gen), &cont, 2).expect("exact hold");
    assert_eq!(plan.attach_at, 640);
    assert_eq!(plan.tail_tokens, 260);
    assert!(ledger.release(who, ledger.records[&who].hold.expect("hold"), 3));

    let mut bad = cont.clone();
    bad[100] = bad[100].wrapping_add(1) % 250 + 1;
    let gen = ledger.records[&who].gen;
    assert!(ledger.hold(&req_for(who, true, false, gen), &bad, 4).is_none());
    assert_eq!(ledger.refusals.get("token_mismatch"), Some(&1));
}

#[test]
fn hold_requires_rendered_prefix_equality_and_only_bites_under_skew() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let mut emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    emitted[10] = TOK_TURN;
    emitted[11] = TOK_TOOL;
    build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    let gen = ledger.records[&who].gen;
    // Byte-exact ids with a non-skewed renderer: rendered equality is implied.
    assert!(ledger.hold(&req_for(who, true, false, gen), &cont, 2).is_some());
    let hold = ledger.records[&who].hold.expect("hold");
    assert!(ledger.release(who, hold, 3));
    // Same ids, API-side renderer that drops the markers: refused.
    let gen = ledger.records[&who].gen;
    assert!(ledger.hold(&req_for(who, true, true, gen), &cont, 4).is_none());
    assert_eq!(ledger.refusals.get("render_mismatch"), Some(&1));
}

#[test]
fn hold_always_leaves_a_tail_token() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    let f = build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let gen = ledger.records[&who].gen;
    assert!(ledger.hold(&req_for(who, true, false, gen), &native[..f as usize], 2).is_none());
    assert_eq!(ledger.refusals.get("no_tail_token"), Some(&1));
    let gen = ledger.records[&who].gen;
    assert!(ledger.hold(&req_for(who, true, false, gen), &native[..f as usize + 1], 3).is_some());
}

#[test]
fn hold_defers_to_the_existing_session_parking_path() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    let parked = Parked { owner: who, total_len: native.len() as u32, tokens: native.clone(), armor: true };
    assert!(parked.matches(who, &cont, true));
    let gen = ledger.records[&who].gen;
    let mut req = req_for(who, true, false, gen);
    req.parked_hit = true;
    assert!(ledger.hold(&req, &cont, 2).is_none(), "must not duplicate parking");
    assert_eq!(ledger.records[&who].state, State::Committed);
    assert!(ledger.records[&who].hold.is_none());
}

#[test]
fn tool_armor_is_preserved() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));

    // Armor opt-out toggled between turns: no reuse across the change.
    let gen = ledger.records[&who].gen;
    assert!(ledger.hold(&req_for(who, false, false, gen), &cont, 2).is_none());
    assert_eq!(ledger.refusals.get("armor_mismatch"), Some(&1));

    // Armor denial kills the frontier outright and cannot be revived.
    ledger.armor_denied(who, 3);
    assert_eq!(ledger.records[&who].state, State::Dead(Death::ArmorDenied));
    assert_eq!(ledger.records[&who].frontier, 0);
    assert_eq!(ledger.retained_bytes(), 0);
    let gen = ledger.records[&who].gen;
    assert!(ledger.hold(&req_for(who, true, false, gen), &cont, 4).is_none());
    // A later turn may start a fresh frontier, but must not inherit the denied one.
    assert!(ledger.begin(who, true, 0, 5));
    let r = &ledger.records[&who];
    assert_eq!(r.frontier, 0);
    assert!(r.tok_chain.is_empty() && r.ren_chain.is_empty());
    assert_eq!(r.state, State::Building);
}

#[test]
fn revocation_is_irreversible() {
    let a = owner(0);
    let b = owner(2);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    build_turn(&mut ledger, &mut model, a, &prompt, &emitted, 0, true, 0, 1);
    build_turn(&mut ledger, &mut model, b, &prompt, &emitted, 0, true, 0, 1);
    assert_eq!(ledger.revoke(a.key_id, 2), 1);
    assert_eq!(ledger.records[&a].state, State::Dead(Death::Revoked));
    assert!(ledger.records[&a].revoked);
    assert_eq!(ledger.records[&b].state, State::Committed, "other tenant untouched");
    assert!(!ledger.begin(a, true, 0, 3));
    assert_eq!(ledger.refusals.get("begin_on_revoked"), Some(&1));
}

#[test]
fn expiry_never_drops_a_held_frontier() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 10);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    let gen = ledger.records[&who].gen;
    assert!(ledger.hold(&req_for(who, true, false, gen), &cont, 2).is_some());
    assert_eq!(ledger.expire(500), 0, "a held frontier must not expire");
    assert_eq!(ledger.records[&who].state, State::Held);
    let hold = ledger.records[&who].hold.expect("hold");
    assert!(ledger.release(who, hold, 501));
    assert_eq!(ledger.expire(600), 1);
    assert_eq!(ledger.records[&who].state, State::Dead(Death::Expired));
}

#[test]
fn generation_transitions_reject_stale_holds() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    let g1 = ledger.records[&who].gen;
    let plan = ledger.hold(&req_for(who, true, false, g1), &cont, 2).expect("hold");
    assert_eq!(plan.gen, g1);
    let hold = ledger.records[&who].hold.expect("hold");
    assert!(ledger.release(who, hold, 3));
    // A new turn moves the generation; the old one must not attach.
    build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 4);
    let g2 = ledger.records[&who].gen;
    assert!(g2 > g1);
    assert!(ledger.hold(&req_for(who, true, false, g1), &cont, 5).is_none());
    assert_eq!(ledger.refusals.get("stale_generation"), Some(&1));
    assert!(ledger.hold(&req_for(who, true, false, g2), &cont, 6).is_some());
}

#[test]
fn cancel_and_purge_are_scoped_to_the_owner() {
    let a = owner(0);
    let b = owner(2);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    build_turn(&mut ledger, &mut model, a, &prompt, &emitted, 0, true, 0, 1);
    build_turn(&mut ledger, &mut model, b, &prompt, &emitted, 0, true, 0, 1);
    ledger.cancel(a, 2);
    assert_eq!(ledger.records[&a].state, State::Dead(Death::Cancelled));
    assert_eq!(ledger.records[&b].state, State::Committed);
    assert_eq!(ledger.purge(b.user_id, 3), 1);
    assert_eq!(ledger.records[&b].state, State::Dead(Death::Purged));
    assert_eq!(ledger.retained_bytes(), 0);
}

#[test]
fn divergence_never_attaches_past_the_first_differing_page() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    let f = build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    assert_eq!(f, 640);
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    let deepest: Vec<u32> = model.cps.iter().map(|c| c.token_end).collect();
    assert!(deepest.contains(&640));
    for d in [0usize, 1, 127, 128, 255, 256, 383, 384, 511, 512, 639, 640, 899] {
        let mut bad = cont.clone();
        bad[d] = bad[d].wrapping_add(1) % 250 + 1;
        let matched = model.find_prefix(who.scope, &bad);
        let expect = deepest.iter().copied().filter(|e| (*e as usize) <= d / 128 * 128).max().unwrap_or(0);
        assert_eq!(matched, expect, "engine attach at divergence d={d}");
        assert!(matched <= (d / 128 * 128) as u32);
        let gen = ledger.records[&who].gen;
        let plan = ledger.hold(&req_for(who, true, false, gen), &bad, 2);
        if d < f as usize {
            assert!(plan.is_none(), "a divergence inside the frontier must refuse (d={d})");
        } else {
            let plan = plan.expect("a divergence past the frontier must still attach");
            assert_eq!(plan.attach_at, f);
            let h = ledger.records[&who].hold.expect("hold");
            assert!(ledger.release(who, h, 3));
        }
    }
}

#[test]
fn engine_slot_pressure_can_only_shallow_the_attach_never_deepen_it() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    let f = build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    assert_eq!(f, 640);
    // Every prefix slot is taken by unrelated scopes: the ledger frontier is an
    // upper bound and the engine prefix index stays the authority.
    model.cps.retain(|c| c.scope != who.scope);
    while model.cps.len() < PREFIX_SLOTS {
        let n = model.cps.len() as u32;
        model.cps.push(Cp {
            scope: who.scope + 1 + n as u64,
            digest: [n as u8; 32],
            pages: 1,
            token_end: PAGE,
        });
    }
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    let gen = ledger.records[&who].gen;
    let plan = ledger.hold(&req_for(who, true, false, gen), &cont, 2).expect("hold");
    assert_eq!(plan.attach_at, 640);
    let (sid, matched) = model.open_attached(who.scope, &cont);
    assert_eq!(matched, 0, "no slot left, so no KV may be claimed");
    assert!(matched <= plan.attach_at);
    assert_eq!(model.seqs[&sid].processed, 0, "KV valid through the attached frontier only");
}

#[test]
fn reference_runtime_captures_nothing_past_prompt_end() {
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut today = Model::new(false);
    let prompt: Vec<u32> = (0..300).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..400).map(|i| 1 + (i * 5) % 250).collect();
    let f = build_turn(&mut ledger, &mut today, who, &prompt, &emitted, 0, true, 0, 1);
    assert_eq!(f, 640, "the ledger still knows the committed frontier");
    let deepest = today.cps.iter().map(|c| c.token_end).max().unwrap_or(0);
    assert_eq!(deepest, 256, "reference-wave8 stops at the prompt-end page");
    let mut native = prompt.clone();
    native.extend_from_slice(&emitted);
    let mut cont = native.clone();
    cont.extend_from_slice(&tool_tail(200));
    assert_eq!(today.find_prefix(who.scope, &cont), 256);
    // Same turn with the proposed contract: the same continuation attaches at 640.
    let mut proposed = Model::new(true);
    let mut ledger2 = Ledger::new(Policy::strict(), 1_000);
    build_turn(&mut ledger2, &mut proposed, who, &prompt, &emitted, 0, true, 0, 1);
    assert_eq!(proposed.find_prefix(who.scope, &cont), 640);
    println!("gap_tokens={} of {}", 640 - 256, cont.len());
}

#[test]
fn memory_accounting_uses_measured_constants() {
    assert_eq!(PREFIX_SLOT_BYTES, 3_137_536);
    assert_eq!(KV_PAGE_BYTES, 113_920);
    assert_eq!(LEDGER_PAGE_BYTES, 64);
    let who = owner(0);
    let mut ledger = Ledger::new(Policy::strict(), 1_000);
    let mut model = Model::new(true);
    let prompt: Vec<u32> = (0..409_600).map(|i| 1 + i % 250).collect();
    let emitted: Vec<u32> = (0..600).map(|i| 1 + (i * 5) % 250).collect();
    let f = build_turn(&mut ledger, &mut model, who, &prompt, &emitted, 0, true, 0, 1);
    assert_eq!(f, 410_112);
    let pages = f as u64 / PAGE as u64;
    assert_eq!(ledger.retained_bytes(), pages * LEDGER_PAGE_BYTES);
    assert_eq!(ledger.host_checkpoint_bytes(), 32_768 * 4 + pages * 4);
    assert_eq!(ledger.engine_slot_bytes(), PREFIX_SLOT_BYTES);
    // KV pages are shared by refcount, so deepening costs no new page bytes.
    assert_eq!(pages * KV_PAGE_BYTES, 364_999_680);
    println!(
        "frontier={f} ledger_bytes={} host_bytes={} slot_bytes={} shared_kv_bytes={}",
        ledger.retained_bytes(),
        ledger.host_checkpoint_bytes(),
        ledger.engine_slot_bytes(),
        pages * KV_PAGE_BYTES
    );
}

// ------------------------------------------------------------------ model test
struct Turn {
    native: Vec<u32>,
    armor: bool,
    images: u32,
}

struct Outstanding {
    owner: OwnerKey,
    hold: u64,
}

#[derive(Default, Clone, Debug)]
struct Stats {
    turns: u32,
    holds_ok: u32,
    holds_refused: u32,
    shortfall: u32,
    max_frontier: u32,
}

fn make_turn(rng: &mut Rng) -> (Vec<u32>, Vec<u32>, u32) {
    let p = match rng.below(3) {
        0 => 0u32,
        1 => 128,
        _ => 300,
    };
    // One turn in four lands the history exactly on a page boundary, so the
    // pending final token sits on the boundary the committed frontier must stop
    // short of.
    let e = if rng.below(4) == 0 {
        let rem = p % PAGE;
        let mut base = (PAGE - rem) % PAGE;
        if base == 0 {
            base = PAGE;
        }
        base + PAGE * rng.below(3) as u32
    } else {
        1 + rng.below(400) as u32
    };
    let u = match rng.below(3) {
        0 => 0,
        1 => 1,
        _ => 50,
    }
    .min(e);
    let prompt: Vec<u32> = (0..p).map(|i| (i * 7 + 3) % 250 + 1).collect();
    let emitted: Vec<u32> = (0..e)
        .map(|_| match rng.below(14) {
            0 => TOK_TURN,
            1 => TOK_TOOL,
            2 | 3 => 32,
            4 => OPAQUE_A,
            5 => OPAQUE_B,
            _ => 1 + rng.below(250) as u32,
        })
        .collect();
    (prompt, emitted, u)
}

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    Exact,
    Mutated,
    Skew,
    WrongIdentity,
    StaleGen,
    Images,
    NoTail,
    ParkedHit,
    ArmorFlip,
    OpaqueSwap,
}

fn run_model(
    policy: Policy,
    seed: u64,
    steps: usize,
    decode_capture: bool,
) -> (Vec<String>, Stats, HashMap<&'static str, u32>) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut ledger = Ledger::new(policy, 5);
    let mut model = Model::new(decode_capture);
    let mut oracle = Oracle::default();
    let mut turns: HashMap<OwnerKey, Turn> = HashMap::new();
    let mut outstanding: Vec<Outstanding> = Vec::new();
    let mut parked: Option<Parked> = None;
    let mut stats = Stats::default();
    let mut now = 1u64;
    let owners: Vec<OwnerKey> = (0..4).map(owner).collect();

    for _ in 0..steps {
        let action = rng.below(16);
        let who = owners[rng.below(4) as usize];
        match action {
            0..=5 => {
                let armor = rng.below(4) != 0;
                let images = if rng.below(8) == 0 { 1 } else { 0 };
                if ledger.begin(who, armor, images, now) {
                    let fresh = &ledger.records[&who];
                    oracle.check(
                        fresh.tok_chain.is_empty() && fresh.ren_chain.is_empty() && fresh.frontier == 0,
                        "frontier_carried_over_from_a_dead_turn",
                    );
                    let (prompt, emitted, u) = make_turn(&mut rng);
                    ledger.note(who, &prompt);
                    let seq = model.open(who.scope);
                    if prompt.len() > 1 {
                        model.seqs.get_mut(&seq).expect("seq").prefix_end =
                            (prompt.len() as u32 - 1) / PAGE * PAGE;
                    }
                    model.prefill(seq, &prompt);
                    for (i, &t) in emitted.iter().enumerate() {
                        model.decode(seq, t, (i as u32) < emitted.len() as u32 - u);
                    }
                    ledger.note(who, &emitted);
                    let (processed, _he, total) = model.parked_state(seq);
                    let published = prompt.len() as u32 + (emitted.len() as u32 - u);
                    let f = ledger.seal(who, processed, published, total, now);
                    stats.turns += 1;
                    stats.max_frontier = stats.max_frontier.max(f);
                    let mut native = prompt.clone();
                    native.extend_from_slice(&emitted);
                    if rng.below(2) == 0 {
                        parked = Some(Parked {
                            owner: who,
                            total_len: native.len() as u32,
                            tokens: native.clone(),
                            armor,
                        });
                    }
                    turns.insert(who, Turn { native, armor, images });
                }
            }
            6..=10 => {
                let variant = match action {
                    6 | 7 => Variant::Exact,
                    8 => Variant::Mutated,
                    9 => Variant::Skew,
                    _ => match rng.below(7) {
                        0 => Variant::WrongIdentity,
                        1 => Variant::StaleGen,
                        2 => Variant::NoTail,
                        3 => Variant::Images,
                        4 => Variant::ArmorFlip,
                        5 => Variant::OpaqueSwap,
                        _ => Variant::ParkedHit,
                    },
                };
                let Some(t) = turns.get(&who) else { continue };
                let rec = match ledger.records.get(&who) {
                    Some(r) => r.clone(),
                    None => continue,
                };
                let mut cont = t.native.clone();
                cont.extend_from_slice(&tool_tail(200));
                let mut req = req_for(who, t.armor, false, rec.gen);
                req.images = t.images;
                match variant {
                    Variant::Exact => {}
                    Variant::Mutated => {
                        let d = rng.below(t.native.len().max(1) as u64) as usize;
                        cont[d] = cont[d].wrapping_add(1) % 250 + 1;
                    }
                    Variant::Skew => req.skew = true,
                    Variant::WrongIdentity => req.scope = who.scope + 1,
                    Variant::StaleGen => req.gen = rec.gen.saturating_sub(1),
                    Variant::Images => req.images = 1,
                    Variant::NoTail => cont.truncate(rec.frontier as usize),
                    Variant::ParkedHit => req.parked_hit = true,
                    Variant::ArmorFlip => req.armor = !t.armor,
                    Variant::OpaqueSwap => {
                        let limit = (rec.frontier as usize).min(cont.len().saturating_sub(1));
                        if let Some(d) =
                            (0..limit).find(|&i| cont[i] == OPAQUE_A || cont[i] == OPAQUE_B)
                        {
                            cont[d] = if cont[d] == OPAQUE_A { OPAQUE_B } else { OPAQUE_A };
                        }
                    }
                }
                if variant != Variant::ParkedHit {
                    req.parked_hit = parked
                        .as_ref()
                        .map_or(false, |p| p.matches(who, &cont, t.armor));
                }
                let skew = req.skew;
                let req_gen = req.gen;
                let req_scope = req.scope;
                let req_tok = req.tokenizer;
                let req_armor = req.armor;
                let req_images = req.images;
                let req_parked = req.parked_hit;
                let plan = ledger.hold(&req, &cont, now);
                match plan {
                    Some(plan) => {
                        stats.holds_ok += 1;
                        let pages = (plan.attach_at / PAGE) as usize;
                        let mut tok = [0u8; 32];
                        let mut ren = [0u8; 32];
                        for n in 0..pages {
                            let page = &cont[n * PAGE as usize..(n + 1) * PAGE as usize];
                            tok = chain_page(&tok, page);
                            ren = chain_bytes(&ren, &render_client(page, skew));
                        }
                        oracle.check(!matches!(rec.state, State::Dead(_)), "held_a_dead_frontier");
                        oracle.check(rec.frontier == plan.attach_at, "attach_not_at_committed_frontier");
                        oracle.check((plan.attach_at as usize) < cont.len(), "attach_without_tail_token");
                        oracle.check(rec.tok_chain.last() == Some(&tok), "attached_without_byte_exact_ids");
                        oracle.check(
                            rec.ren_chain.last() == Some(&ren),
                            "attached_without_rendered_prefix_equality",
                        );
                        oracle.check(req_gen == rec.gen, "attached_on_stale_generation");
                        oracle.check(
                            req_scope == who.scope && req_tok == who.tokenizer,
                            "attached_for_wrong_identity",
                        );
                        oracle.check(rec.armor == req_armor, "attached_across_armor_change");
                        oracle.check(
                            req_images == 0 && !cont.contains(&IMAGE_TOKEN),
                            "attached_with_images",
                        );
                        oracle.check(
                            !outstanding.iter().any(|o| o.owner == who),
                            "double_hold",
                        );
                        oracle.check(!req_parked, "duplicated_existing_parking");
                        let (sid, matched) = model.open_attached(who.scope, &cont);
                        oracle.check(matched <= plan.attach_at, "engine_kv_past_committed_frontier");
                        oracle.check(model.seqs[&sid].processed == matched, "attached_position");
                        if matched < plan.attach_at {
                            stats.shortfall += 1;
                        }
                        let hold = ledger.records[&who].hold.expect("hold id");
                        outstanding.push(Outstanding { owner: who, hold });
                    }
                    None => {
                        stats.holds_refused += 1;
                        oracle.check(
                            ledger.records.get(&who).map(|r| r.hold) == Some(rec.hold),
                            "refusal_mutated_the_hold",
                        );
                    }
                }
            }
            11 => {
                if !outstanding.is_empty() {
                    let i = rng.below(outstanding.len() as u64) as usize;
                    let o = outstanding.remove(i);
                    oracle.check(ledger.release(o.owner, o.hold, now), "release_failed");
                }
            }
            12 => {
                ledger.cancel(who, now);
                outstanding.retain(|o| o.owner != who);
            }
            13 => {
                ledger.purge(who.user_id, now);
                outstanding.retain(|o| o.owner.user_id != who.user_id);
            }
            14 => {
                if rng.below(4) == 0 {
                    ledger.revoke(who.key_id, now);
                    outstanding.retain(|o| o.owner.key_id != who.key_id);
                } else {
                    ledger.expire(now);
                }
            }
            _ => match rng.below(2) {
                0 => {
                    ledger.armor_denied(who, now);
                    outstanding.retain(|o| o.owner != who);
                }
                _ => {
                    ledger.supersede(who, now);
                    outstanding.retain(|o| o.owner != who);
                }
            },
        }
        now += 1;
        oracle.audit(&ledger);
        for o in &outstanding {
            let ok = match ledger.records.get(&o.owner) {
                Some(r) => r.state == State::Held && r.hold == Some(o.hold),
                None => false,
            };
            oracle.check(ok, "outstanding_hold_lost");
        }
    }
    (oracle.violations, stats, ledger.refusals)
}

#[test]
fn strict_policy_has_zero_violations() {
    let mut total = Stats::default();
    let mut violations = 0usize;
    let mut refusals: HashMap<&'static str, u32> = HashMap::new();
    for seed in 1..=12u64 {
        let (v, s, r) = run_model(Policy::strict(), seed, 300, true);
        violations += v.len();
        total.turns += s.turns;
        total.holds_ok += s.holds_ok;
        total.holds_refused += s.holds_refused;
        total.shortfall += s.shortfall;
        total.max_frontier = total.max_frontier.max(s.max_frontier);
        for (k, n) in r {
            *refusals.entry(k).or_insert(0) += n;
        }
        if !v.is_empty() {
            println!("seed {seed} violations: {:?}", &v[..v.len().min(5)]);
        }
    }
    println!("strict: turns={} holds_ok={} holds_refused={} shortfall={} max_frontier={}",
        total.turns, total.holds_ok, total.holds_refused, total.shortfall, total.max_frontier);
    let mut keys: Vec<_> = refusals.iter().collect();
    keys.sort_by_key(|(k, _)| **k);
    println!("refusals: {:?}", keys);
    assert_eq!(violations, 0, "strict policy must satisfy every invariant");
    assert!(total.turns > 100, "model must exercise real turns");
    assert!(total.holds_ok > 20, "model must exercise real attaches");
}

#[test]
fn every_guard_catches_its_bug_class() {
    let mut rows: Vec<(String, usize, u32, u32)> = Vec::new();
    for (name, policy) in mutations() {
        let mut violations = 0usize;
        let mut holds_ok = 0u32;
        let mut turns = 0u32;
        for seed in 1..=12u64 {
            let (v, s, _r) = run_model(policy, seed, 300, true);
            violations += v.len();
            holds_ok += s.holds_ok;
            turns += s.turns;
        }
        rows.push((name.to_owned(), violations, turns, holds_ok));
    }
    rows.sort_by_key(|r| r.0.clone());
    for (name, violations, turns, holds_ok) in &rows {
        println!("mutation {name:<24} violations={violations:<6} turns={turns:<5} holds_ok={holds_ok}");
        assert!(
            *violations > 0,
            "mutation {name} was not caught by the oracle"
        );
    }
}

#[test]
fn engine_refusals_never_attach_past_the_ledger_frontier() {
    // Under slot pressure the engine can refuse a capture; the ledger frontier is
    // then an upper bound, and the engine attach must land at or below it.
    let (v, s, _r) = run_model(Policy::strict(), 99, 400, true);
    assert!(v.is_empty(), "strict policy must stay clean: {:?}", &v[..v.len().min(5)]);
    println!("shortfall_events={} of holds_ok={}", s.shortfall, s.holds_ok);
}
