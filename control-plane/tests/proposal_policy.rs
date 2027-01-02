use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use halomesh_control_plane::dcut::{
    CalibratedLatency, DcutAllocator, DcutConfig, DcutOwnerHint, DcutOwnerInput, LatencyError,
    LatencyPoint, RooflineLatencyConfig, StepLatencyModel, geom_tau, u_gamma80, u_ind,
    u_kappa_live, worst_case_union,
};
use halomesh_control_plane::factor_spec::{
    FactorSpecRule, IMAGE_TOKEN_ID, MAX_DRAFT_TOKENS, MAX_MARKER_TOKENS, MODEL_VOCAB,
    PublicDsmlFactorCatalog,
};
use halomesh_control_plane::ffi::{Backend, MockBackend};
use halomesh_control_plane::keys::KeyStore;
use halomesh_control_plane::prefix::MemoryBudget;
use halomesh_control_plane::proposal_cascade::{
    CascadeError, HaloFlashProposal, ProposalCascade, ProposalCascadeConfig, ProposalTier,
    VerifyMode, public_dsml_catalog,
};
use halomesh_control_plane::scheduler::{DrrPlanner, PendingUserWork, Scheduler, SchedulerConfig};
use halomesh_control_plane::suffix15::{OWNER_SUFFIX_CAP, OwnerSuffixStore};
use halomesh_control_plane::symbol_trie::{
    OwnerScope, SymbolEntry, SymbolSource, SymbolTrie, SymbolTrieConfig, SymbolTrieError,
};
use halomesh_control_plane::wire::DSML;

fn byte_tokens(text: &str) -> Vec<u32> {
    text.bytes().map(|byte| u32::from(byte) + 1000).collect()
}

fn byte_encoder(text: &str) -> Option<Vec<u32>> {
    Some(byte_tokens(text))
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn owner_scope(user_id: u32, hash: u64) -> OwnerScope {
    OwnerScope::new(user_id, hash).expect("nonzero scope")
}

fn cascade_with_public_dsml() -> ProposalCascade {
    let mut cascade = ProposalCascade::new(ProposalCascadeConfig {
        suffix_limit: 512,
        ..ProposalCascadeConfig::default()
    });
    cascade.install_public_dsml(public_dsml_catalog(byte_encoder));
    cascade
}

fn symbol_entry(file_id: u64, tokens: &[u32], priority: u16) -> SymbolEntry {
    SymbolEntry {
        file_id,
        tokens: tokens.to_vec(),
        source: SymbolSource::AstIdentifier,
        priority,
    }
}

fn temp_dir(label: &str) -> std::path::PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "halomesh-proposal-policy-{label}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

#[test]
fn public_dsml_factor_catalog_is_token_aligned_and_validated() {
    let catalog = public_dsml_catalog(byte_encoder);
    assert_eq!(catalog.len(), 5);
    let calls_marker = format!("<{DSML} calls>\n");
    let calls_continuation = format!("<{DSML} invoke name=\"");
    let span = catalog
        .match_tail(&byte_tokens(&calls_marker), 512)
        .expect("public calls span");
    assert_eq!(span.tokens, byte_tokens(&calls_continuation));
    assert_eq!(span.priority, 80);
    assert_eq!(span.matched_marker, byte_tokens(&calls_marker).len());

    let mut rules = PublicDsmlFactorCatalog::new();
    rules
        .push_rule(FactorSpecRule {
            marker_tokens: vec![1, 2],
            draft_tokens: vec![10],
            priority: 10,
        })
        .expect("rule");
    rules
        .push_rule(FactorSpecRule {
            marker_tokens: vec![2],
            draft_tokens: vec![20],
            priority: 10,
        })
        .expect("rule");
    assert_eq!(
        rules.match_tail(&[1, 2], 8).expect("longer marker").tokens,
        vec![10]
    );
    rules
        .push_rule(FactorSpecRule {
            marker_tokens: vec![1, 2],
            draft_tokens: vec![11],
            priority: 20,
        })
        .expect("rule");
    assert_eq!(
        rules
            .match_tail(&[1, 2], 8)
            .expect("higher priority")
            .tokens,
        vec![11]
    );

    assert!(
        rules
            .push_rule(FactorSpecRule {
                marker_tokens: vec![],
                draft_tokens: vec![1],
                priority: 0,
            })
            .is_err()
    );
    assert!(
        rules
            .push_rule(FactorSpecRule {
                marker_tokens: vec![IMAGE_TOKEN_ID],
                draft_tokens: vec![1],
                priority: 0,
            })
            .is_err()
    );
    assert!(
        rules
            .push_rule(FactorSpecRule {
                marker_tokens: vec![MODEL_VOCAB],
                draft_tokens: vec![1],
                priority: 0,
            })
            .is_err()
    );
    assert!(
        rules
            .push_rule(FactorSpecRule {
                marker_tokens: vec![1; MAX_MARKER_TOKENS + 1],
                draft_tokens: vec![1],
                priority: 0,
            })
            .is_err()
    );
    assert!(
        rules
            .push_rule(FactorSpecRule {
                marker_tokens: vec![1],
                draft_tokens: vec![1; MAX_DRAFT_TOKENS + 1],
                priority: 0,
            })
            .is_err()
    );

    let calls_marker_text = format!("<{DSML} calls>\n");
    let unaligned = public_dsml_catalog(|text| {
        if text == calls_marker_text {
            Some(vec![5, 6])
        } else if text == format!("{calls_marker_text}<{DSML} invoke name=\"") {
            Some(vec![5, 7, 8])
        } else {
            byte_encoder(text)
        }
    });
    assert_eq!(unaligned.len(), 4);
    assert!(
        !unaligned
            .rules()
            .iter()
            .any(|rule| rule.marker_tokens == vec![5, 6]),
        "a merged/misaligned seam must be omitted, never approximated"
    );
}

#[test]
fn symbol_trie_is_scoped_purged_bounded_and_rollback_safe() {
    let config = SymbolTrieConfig {
        max_scopes: 2,
        max_symbols_per_scope: 3,
        max_symbol_tokens: 8,
    };
    let mut trie = SymbolTrie::new(config);
    let scope_a = owner_scope(7, 0xAAAA);
    let scope_b = owner_scope(8, 0xAAAA);
    let scope_c = owner_scope(7, 0xBBBB);
    assert_eq!(OwnerScope::new(7, 0), None);

    let entries = vec![
        symbol_entry(1, &[10, 11, 12], 5),
        SymbolEntry {
            file_id: 1,
            tokens: vec![10, 11, 13],
            source: SymbolSource::LspCompletion,
            priority: 10,
        },
        symbol_entry(1, &[20, 21], 1),
    ];
    assert_eq!(trie.set_file_symbols(scope_a, 1, &entries).unwrap(), 3);
    let first = trie
        .complete(scope_a, &[99, 10, 11], 8)
        .expect("completion");
    assert_eq!(first.tokens, vec![13]);
    assert_eq!(first.source, SymbolSource::LspCompletion);
    assert_eq!(first.matched_tokens, 2);
    // Repeated requests are read-only and identical.
    assert_eq!(
        trie.complete(scope_a, &[99, 10, 11], 8),
        Some(first.clone())
    );
    assert_eq!(
        trie.complete(scope_a, &[20], 8).expect("completion").tokens,
        vec![21]
    );
    assert!(trie.complete(scope_a, &[10, 11, 13], 8).is_none());
    assert!(
        trie.complete(scope_a, &[10, 11, IMAGE_TOKEN_ID], 8)
            .is_none()
    );
    assert_eq!(
        trie.complete(scope_a, &[10, 11, IMAGE_TOKEN_ID, 20], 8)
            .expect("post-boundary")
            .tokens,
        vec![21]
    );
    assert!(trie.complete(scope_b, &[10, 11], 8).is_none());
    assert!(trie.complete(scope_c, &[10, 11], 8).is_none());

    // Failed replacement is atomic: old symbols remain, new file is absent.
    let too_many = vec![symbol_entry(2, &[30, 31], 1), symbol_entry(2, &[40], 1)];
    assert_eq!(
        trie.set_file_symbols(scope_a, 2, &too_many),
        Err(SymbolTrieError::TooManySymbols)
    );
    assert!(trie.complete(scope_a, &[10, 11], 8).is_some());
    assert!(trie.complete(scope_a, &[30], 8).is_none());
    let invalid = vec![symbol_entry(2, &[IMAGE_TOKEN_ID], 1)];
    assert_eq!(
        trie.set_file_symbols(scope_a, 2, &invalid),
        Err(SymbolTrieError::InvalidTokens)
    );
    assert_eq!(
        trie.set_file_symbols(scope_a, 2, &[symbol_entry(2, &[], 1)]),
        Err(SymbolTrieError::InvalidShape)
    );
    assert!(trie.complete(scope_a, &[10, 11], 8).is_some());

    // Capacity and purge are owner/scope isolated.
    assert_eq!(
        trie.set_file_symbols(scope_c, 1, &[symbol_entry(1, &[50], 1)]),
        Ok(1)
    );
    let scope_d = owner_scope(9, 0xCCCC);
    assert_eq!(
        trie.set_file_symbols(scope_d, 1, &[symbol_entry(1, &[60], 1)]),
        Err(SymbolTrieError::TooManyScopes)
    );
    assert!(trie.purge_scope(scope_a));
    assert!(trie.complete(scope_a, &[10, 11], 8).is_none());
    assert!(trie.complete(scope_c, &[50], 8).is_none());
    assert_eq!(
        trie.set_file_symbols(scope_a, 1, &[symbol_entry(1, &[10], 1)]),
        Ok(1)
    );
    assert_eq!(trie.purge_scope_hash(0xAAAA), 1);
    assert_eq!(trie.purge_user(7), 1);
    assert!(trie.complete(scope_a, &[10], 8).is_none());
    assert!(trie.complete(scope_b, &[10, 11], 8).is_none());
}

#[test]
fn exact_suffix15_matches_owner_store_score_rollback_and_purge() {
    let mut store = OwnerSuffixStore::new();
    let mut history: Vec<u32> = (1..=8).collect();
    history.extend(42..=49);
    store.append_span(0x1111, &history);
    let tail: Vec<u32> = (1..=8).collect();

    let first = store.query(0x1111, &tail, 8, 512, 6).expect("match");
    assert_eq!(first.drafts, (42..=49).collect::<Vec<_>>());
    assert_eq!(first.lcp, 8);
    let expected_score = (8u64 << 40) | (8u64 << 28) | (8u64 << 20) | (1u64 << 14);
    assert_eq!(first.score, expected_score);
    // Read-only query: repeated requests do not mutate the ring.
    assert_eq!(store.query(0x1111, &tail, 8, 512, 6), Some(first.clone()));
    assert_eq!(store.scope_count(), 1);

    let capped = store.query(0x1111, &tail, 8, 3, 6).expect("capped");
    assert_eq!(capped.drafts, vec![42, 43, 44]);
    assert_eq!(capped.lcp, 8);
    assert_eq!(
        capped.score,
        (8u64 << 40) | (3u64 << 28) | (8u64 << 20) | (1u64 << 14)
    );
    assert!(store.query(0x1111, &tail, 8, 512, 9).is_none());
    assert!(store.query(0x2222, &tail, 8, 512, 6).is_none());
    assert!(store.query(0, &tail, 8, 512, 6).is_none());

    // A second owner is separate and survives the first owner's purge.
    store.append_span(0x2222, &history);
    store.append_span(0x2222, &[60, 61, 62, 63, 64, 65]);
    assert_eq!(
        store
            .query(0x1111, &[1, 2, 3, 4, 5, 6, 7, 8, 42, 43], 8, 8, 6)
            .expect("continuation after the longer observed prefix")
            .drafts,
        (44..=49).collect::<Vec<_>>()
    );
    let mut expected_second: Vec<u32> = (42..=49).collect();
    expected_second.extend(60..=65);
    assert_eq!(
        store
            .query(0x2222, &[1, 2, 3, 4, 5, 6, 7, 8], 8, 512, 6)
            .expect("second owner")
            .drafts,
        expected_second
    );
    assert!(store.purge(0x1111));
    assert!(!store.has_scope(0x1111));
    assert!(store.has_scope(0x2222));
    assert!(!store.purge(0));

    // Bounded LRU: three scopes with a two-scope limit evict the stalest.
    let mut small = OwnerSuffixStore::with_max_scopes(2);
    small.append(1, 100);
    small.append(2, 200);
    small.append(1, 101);
    small.append(3, 300);
    assert!(small.has_scope(1));
    assert!(!small.has_scope(2));
    assert!(small.has_scope(3));
    assert_eq!(small.scope_count(), 2);
    assert_eq!(OWNER_SUFFIX_CAP, 32_768);
    small.clear_all();
    assert_eq!(small.scope_count(), 0);
}

#[test]
fn four_tier_cascade_is_ordered_verified_scoped_and_rollback_safe() {
    let mut cascade = cascade_with_public_dsml();
    let scope = owner_scope(7, 0x7777);
    cascade.register_scope(scope).expect("register");
    assert_eq!(
        cascade.register_scope(owner_scope(8, 0x7777)),
        Err(CascadeError::ScopeConflict { scope_hash: 0x7777 })
    );

    // Tier 0: public DSML FactorSpec span.
    let calls_marker = format!("<{DSML} calls>\n");
    let calls_draft = format!("<{DSML} invoke name=\"");
    let halo = HaloFlashProposal::new(vec![5, 6, 7], vec![900, 800, 700]).expect("halo");
    let factor = cascade
        .propose(scope, &byte_tokens(&calls_marker), 32, Some(&halo))
        .expect("factor proposal");
    assert_eq!(factor.tier(), Some(ProposalTier::FactorSpec));
    assert_eq!(factor.drafts(), byte_tokens(&calls_draft).as_slice());
    assert_eq!(factor.sources(), &[ProposalTier::FactorSpec]);
    assert!(factor.skip_neural_drafter());
    assert!(factor.requires_target_verification());
    assert_eq!(factor.verify_mode(), VerifyMode::OneHot);

    // Short Tier-0 prefix (2 tokens) feeds the HaloFlash slots, still OneHot.
    cascade
        .add_public_dsml_rule(FactorSpecRule {
            marker_tokens: vec![900, 901],
            draft_tokens: vec![902, 903],
            priority: 100,
        })
        .expect("short rule");
    let short = cascade
        .propose(scope, &[900, 901], 6, Some(&halo))
        .expect("short factor");
    assert_eq!(short.tier(), Some(ProposalTier::FactorSpec));
    assert_eq!(short.drafts(), &[902, 903, 5, 6, 7]);
    assert_eq!(short.fixed_prefix_len(), 2);
    assert_eq!(
        short.sources(),
        &[ProposalTier::FactorSpec, ProposalTier::HaloFlash2OneHot]
    );
    assert!(!short.skip_neural_drafter());
    assert_eq!(short.verify_mode(), VerifyMode::OneHot);

    // Tier 1: per-owner AST/LSP symbol trie.
    cascade
        .set_file_symbols(scope, 1, &[symbol_entry(1, &[10, 11, 12], 10)])
        .expect("symbols");
    let symbol = cascade
        .propose(scope, &[10, 11], 8, None)
        .expect("symbol proposal");
    assert_eq!(symbol.tier(), Some(ProposalTier::SymbolTrie));
    assert_eq!(symbol.drafts(), &[12]);
    assert_eq!(symbol.fixed_prefix_len(), 1);
    assert_eq!(symbol.verify_mode(), VerifyMode::OneHot);

    // Tier 2: exact suffix15, after committed target-verified tokens.
    let mut history: Vec<u32> = (1..=8).collect();
    history.extend(42..=49);
    cascade.commit_tokens(scope, &history).expect("commit");
    let suffix = cascade
        .propose(scope, &(1..=8).collect::<Vec<_>>(), 16, Some(&halo))
        .expect("suffix proposal");
    assert_eq!(suffix.tier(), Some(ProposalTier::Suffix15));
    assert_eq!(suffix.drafts(), (42..=49).collect::<Vec<_>>());
    assert_eq!(suffix.fixed_prefix_len(), 8);
    assert!(suffix.skip_neural_drafter());
    assert_eq!(suffix.verify_mode(), VerifyMode::OneHot);

    // Tier 3: HaloFlash-2 deterministic path is still target-verified OneHot.
    let halo_only = cascade
        .propose(scope, &[9_000], 8, Some(&halo))
        .expect("halo proposal");
    assert_eq!(halo_only.tier(), Some(ProposalTier::HaloFlash2OneHot));
    assert_eq!(halo_only.drafts(), &[5, 6, 7]);
    assert_eq!(halo_only.fixed_prefix_len(), 0);
    assert!(halo_only.requires_target_verification());
    assert_eq!(halo_only.verify_mode(), VerifyMode::OneHot);
    let truncated = cascade
        .propose(scope, &[9_000], 2, Some(&halo))
        .expect("truncated halo");
    assert_eq!(truncated.drafts(), &[5, 6]);

    // Proposal is read-only: repeated/rollback requests are identical.
    let before = cascade
        .propose(scope, &(1..=8).collect::<Vec<_>>(), 16, None)
        .expect("before");
    assert_eq!(
        cascade
            .propose(scope, &(1..=8).collect::<Vec<_>>(), 16, None)
            .expect("repeat"),
        before
    );
    let zero = cascade
        .propose(scope, &[9_000], 0, Some(&halo))
        .expect("zero quota");
    assert!(zero.drafts().is_empty());
    assert_eq!(zero.tier(), None);
    assert!(zero.requires_target_verification());

    // Invalid HaloFlash drafts fail closed.
    assert!(matches!(
        HaloFlashProposal::new(vec![1; 16], vec![]),
        Err(CascadeError::InvalidHaloDraft(_))
    ));
    assert!(matches!(
        HaloFlashProposal::new(vec![IMAGE_TOKEN_ID], vec![]),
        Err(CascadeError::InvalidHaloDraft(_))
    ));
    assert!(matches!(
        HaloFlashProposal::new(vec![MODEL_VOCAB], vec![]),
        Err(CascadeError::InvalidHaloDraft(_))
    ));
    assert!(matches!(
        HaloFlashProposal::new(vec![1, 2], vec![1000]),
        Err(CascadeError::InvalidHaloDraft(_))
    ));
    assert!(matches!(
        HaloFlashProposal::new(vec![1], vec![1001]),
        Err(CascadeError::InvalidHaloDraft(_))
    ));

    // Image boundaries never match or draft across the boundary.
    cascade
        .commit_tokens(scope, &[IMAGE_TOKEN_ID])
        .expect("image boundary");
    assert!(
        cascade
            .propose(scope, &(1..=8).collect::<Vec<_>>(), 16, None)
            .expect("after boundary")
            .drafts()
            .is_empty()
    );

    // Scope purge removes only the target owner/scope.
    let other = owner_scope(8, 0x8888);
    cascade.register_scope(other).expect("other");
    let mut other_history: Vec<u32> = (1..=8).collect();
    other_history.extend([70, 71, 72, 73, 74, 75, 76, 77]);
    cascade
        .commit_tokens(other, &other_history)
        .expect("other commit");
    assert_eq!(
        cascade
            .propose(other, &(1..=8).collect::<Vec<_>>(), 16, None)
            .expect("other suffix")
            .drafts(),
        &other_history[8..]
    );
    assert_eq!(cascade.purge_user(7), 1);
    assert_eq!(
        cascade.propose(scope, &[10, 11], 8, None),
        Err(CascadeError::InvalidScope)
    );
    assert_eq!(
        cascade
            .propose(other, &(1..=8).collect::<Vec<_>>(), 16, None)
            .expect("other survives")
            .drafts(),
        &other_history[8..]
    );

    let purged_scope = owner_scope(9, 0x9999);
    cascade.register_scope(purged_scope).expect("purged scope");
    let mut purged_history: Vec<u32> = (1..=8).collect();
    purged_history.extend([80, 81, 82, 83, 84, 85, 86, 87]);
    cascade
        .commit_tokens(purged_scope, &purged_history)
        .expect("purged commit");
    assert_eq!(
        cascade
            .propose(purged_scope, &(1..=8).collect::<Vec<_>>(), 16, None)
            .expect("purged suffix")
            .drafts(),
        &purged_history[8..]
    );
    assert!(cascade.purge_scope(purged_scope));
    assert_eq!(
        cascade.propose(purged_scope, &(1..=8).collect::<Vec<_>>(), 16, None),
        Err(CascadeError::InvalidScope)
    );
    assert_eq!(cascade.purge_scope_hash(0x8888), 1);
    assert_eq!(
        cascade.propose(other, &(1..=8).collect::<Vec<_>>(), 16, None),
        Err(CascadeError::InvalidScope)
    );
}

#[test]
fn seven_owner_scopes_are_isolated_repeatable_and_purge_clean() {
    let mut cascade = cascade_with_public_dsml();
    let scopes: Vec<OwnerScope> = (1..=7)
        .map(|user_id| owner_scope(user_id, 0x1000 + u64::from(user_id)))
        .collect();
    let mut expected: Vec<Vec<u32>> = Vec::new();
    for (index, scope) in scopes.iter().enumerate() {
        let mut history: Vec<u32> = (1..=8).collect();
        let continuation: Vec<u32> = (0..8)
            .map(|offset| 100 + (index as u32 + 1) * 10 + offset)
            .collect();
        history.extend(&continuation);
        cascade.commit_tokens(*scope, &history).expect("commit");
        expected.push(continuation);
    }
    let tail: Vec<u32> = (1..=8).collect();
    for _ in 0..3 {
        for (index, scope) in scopes.iter().enumerate() {
            let outcome = cascade
                .propose(*scope, &tail, 16, None)
                .expect("owner proposal");
            assert_eq!(outcome.tier(), Some(ProposalTier::Suffix15));
            assert_eq!(outcome.drafts(), expected[index].as_slice());
            assert_eq!(outcome.verify_mode(), VerifyMode::OneHot);
        }
    }
    let removed = cascade.purge_user(3);
    assert_eq!(removed, 1);
    assert_eq!(
        cascade.propose(scopes[2], &tail, 16, None),
        Err(CascadeError::InvalidScope)
    );
    for (index, scope) in scopes.iter().enumerate() {
        if index == 2 {
            continue;
        }
        assert_eq!(
            cascade
                .propose(*scope, &tail, 16, None)
                .expect("peer survives")
                .drafts(),
            expected[index].as_slice()
        );
    }
}

#[test]
fn sampled_rng_invariance_and_rollback_never_consult_or_mutate_proposals() {
    let scope = owner_scope(7, 0x9090);
    let tail: Vec<u32> = (1..=8).collect();
    let halo = HaloFlashProposal::new(vec![5, 6, 7], vec![900, 800, 700]).expect("halo");
    let config = DcutConfig {
        max_total_rows: 576,
        t_cap_us: 1_000_000,
        fairness_floor_milli_tps: 0,
        max_k_cap: 15,
        latency: StepLatencyModel::calibrated(vec![
            LatencyPoint {
                total_rows: 7,
                step_us: 87_200,
            },
            LatencyPoint {
                total_rows: 42,
                step_us: 360_700,
            },
            LatencyPoint {
                total_rows: 112,
                step_us: 915_100,
            },
        ])
        .expect("calibrated"),
    };
    let owners: Vec<DcutOwnerInput> = (1..=7)
        .map(|user_id| {
            DcutOwnerInput::new(user_id, 1, 15).with_acceptance(if user_id.is_multiple_of(2) {
                900
            } else {
                720
            })
        })
        .collect();
    let mut baseline: Option<(Vec<u32>, Vec<u32>, u64)> = None;
    for seed in [1u64, 7, 42, u64::MAX] {
        let mut cascade = cascade_with_public_dsml();
        cascade.register_scope(scope).expect("register");
        let mut history: Vec<u32> = (1..=8).collect();
        history.extend(42..=49);
        cascade.commit_tokens(scope, &history).expect("commit");
        let mut rng = SplitMix64(seed);
        let _noise: Vec<u64> = (0..32).map(|_| rng.next()).collect();
        let outcome = cascade
            .propose(scope, &tail, 16, Some(&halo))
            .expect("proposal");
        let allocation = DcutAllocator::new(config.clone()).allocate(&owners);
        let ks: Vec<u32> = allocation.owners.iter().map(|owner| owner.k_star).collect();
        assert_eq!(outcome.verify_mode(), VerifyMode::OneHot);
        assert!(outcome.requires_target_verification());
        assert_eq!(
            outcome.sources(),
            &[ProposalTier::Suffix15],
            "RNG noise must not alter tier selection"
        );
        let record = (outcome.drafts().to_vec(), ks, allocation.predicted_step_us);
        if let Some(expected) = &baseline {
            assert_eq!(
                &record, expected,
                "proposal/allocation changed with RNG seed {seed}"
            );
        } else {
            baseline = Some(record);
        }
        // Target sampling uses the RNG, but a rejected round never mutates the
        // proposal stores; committing only sampled target tokens is explicit.
        let sample = rng.next() % 129_280;
        assert_eq!(
            cascade
                .propose(scope, &tail, 16, Some(&halo))
                .expect("repeat"),
            outcome
        );
        // Sampled acceptance may differ, but both accepted tokens and image
        // boundary handling remain target-driven and explicit.
        let accepted = if sample.is_multiple_of(2) {
            vec![42, 43]
        } else {
            Vec::new()
        };
        if !accepted.is_empty() {
            cascade
                .commit_tokens(scope, &accepted)
                .expect("commit accepted");
        }
    }
}

#[test]
fn roofline_anchors_and_calibrated_latency_validation() {
    assert!((u_gamma80(&[0; 7]) - 32.37).abs() < 0.05);
    assert!((u_gamma80(&[5; 7]) - 109.86).abs() < 0.05);
    assert!((u_kappa_live(&[5; 7]) - 103.341).abs() < 1e-6);
    assert!((u_kappa_live(&[5]) - 22.734).abs() < 1e-6);
    assert!((u_gamma80(&[5]) - 22.562_432_662_319_253).abs() < 1e-9);
    assert!((worst_case_union(&[5; 7]) - 109.86).abs() < 0.05);
    assert!((1.0 - 22.734 / u_ind(6) - 0.3434).abs() < 5e-4);
    assert!((geom_tau(5, 0.35) - 1.535_6).abs() < 0.01);
    let roofline = RooflineLatencyConfig::conservative();
    let ms = roofline.predict_ms(&[3, 3, 3, 5, 5, 5, 5]);
    assert!(
        (ms - 145.27).abs() < 0.5,
        "A1 conservative fair step was 145.27 ms, got {ms}"
    );

    assert_eq!(CalibratedLatency::new(vec![]), Err(LatencyError::Empty));
    assert_eq!(
        CalibratedLatency::new(vec![LatencyPoint {
            total_rows: 0,
            step_us: 1
        }]),
        Err(LatencyError::ZeroRows)
    );
    assert_eq!(
        CalibratedLatency::new(vec![LatencyPoint {
            total_rows: 1,
            step_us: 0
        }]),
        Err(LatencyError::ZeroStep)
    );
    assert_eq!(
        CalibratedLatency::new(vec![
            LatencyPoint {
                total_rows: 7,
                step_us: 87_200
            },
            LatencyPoint {
                total_rows: 7,
                step_us: 90_000
            }
        ]),
        Err(LatencyError::DuplicateRows)
    );
    let too_many: Vec<LatencyPoint> = (1..=65)
        .map(|rows| LatencyPoint {
            total_rows: rows,
            step_us: u64::from(rows),
        })
        .collect();
    assert_eq!(
        CalibratedLatency::new(too_many),
        Err(LatencyError::TooManyPoints)
    );
    let mut calibration = StepLatencyModel::calibrated(vec![
        LatencyPoint {
            total_rows: 7,
            step_us: 87_200,
        },
        LatencyPoint {
            total_rows: 42,
            step_us: 360_700,
        },
        LatencyPoint {
            total_rows: 112,
            step_us: 915_100,
        },
    ])
    .expect("calibrated");
    assert_eq!(
        calibration.calibration.predict_us(7),
        Some(87_200),
        "M1 target-only"
    );
    assert_eq!(calibration.calibration.predict_us(42), Some(360_700));
    assert_eq!(calibration.calibration.predict_us(112), Some(915_100));
    calibration.observe_step(42, 355_000);
    assert_eq!(calibration.calibration.predict_us(42), Some(355_000));
    assert_eq!(calibration.calibration.points().len(), 3);
    let hybrid = StepLatencyModel::calibrated(vec![LatencyPoint {
        total_rows: 7,
        step_us: 1,
    }])
    .expect("calibrated")
    .with_roofline(RooflineLatencyConfig::conservative());
    assert_eq!(hybrid.predict_us(&[0; 7]), roofline.predict_us(&[0; 7]));
}

#[test]
fn moe_dcut_k0_wins_with_actual_m1_m6_m16_and_poor_early_tau() {
    // Prior 7-owner measured points: M1=87.2 ms, M6=360.7 ms, M16=915.1 ms
    // with an early drafter validation tau of 1.539; K=0 must win.
    let config = DcutConfig {
        max_total_rows: 576,
        t_cap_us: 1_000_000,
        fairness_floor_milli_tps: 0,
        max_k_cap: 15,
        latency: StepLatencyModel::calibrated(vec![
            LatencyPoint {
                total_rows: 7,
                step_us: 87_200,
            },
            LatencyPoint {
                total_rows: 42,
                step_us: 360_700,
            },
            LatencyPoint {
                total_rows: 112,
                step_us: 915_100,
            },
        ])
        .expect("calibrated"),
    };
    let owners: Vec<DcutOwnerInput> = (1..=7)
        .map(|user_id| DcutOwnerInput::new(user_id, 1, 15).with_acceptance(350))
        .collect();
    let allocation = DcutAllocator::new(config).allocate(&owners);
    assert!(
        allocation.used_target_only,
        "poor early drafter must select K=0"
    );
    assert_eq!(allocation.total_rows, 7);
    assert_eq!(allocation.predicted_step_us, 87_200);
    assert!(allocation.owners.iter().all(|owner| owner.k_star == 0));
    let expected_rate = (1_000_000u128 * 1_000 / 87_200) as u64;
    assert_eq!(allocation.target_only_rate_milli_tps, expected_rate);
    assert_eq!(allocation.min_rate_milli_tps, expected_rate);
    assert!(allocation.p99_ok);
    let tau5 = geom_tau(5, 0.35);
    assert!((tau5 - 1.539).abs() < 0.01, "tau={tau5}");
    let m6_rate_milli = (tau5 / 0.3607 * 1000.0) as u64;
    let m16_rate_milli = (geom_tau(15, 0.35) / 0.9151 * 1000.0) as u64;
    assert!(m6_rate_milli < expected_rate);
    assert!(m16_rate_milli < expected_rate);
}

#[test]
fn moe_dcut_asymmetric_seven_users_respects_floor_cap_and_rows() {
    let roles = [0.72, 0.72, 0.76, 0.90, 0.90, 0.97, 0.97];
    let owners: Vec<DcutOwnerInput> = roles
        .iter()
        .enumerate()
        .map(|(index, p)| {
            DcutOwnerInput::new(index as u32 + 1, 1, 15).with_acceptance((p * 1000.0) as u32)
        })
        .collect();
    let config = DcutConfig {
        max_total_rows: 576,
        t_cap_us: 150_000,
        fairness_floor_milli_tps: 15_000,
        max_k_cap: 15,
        latency: StepLatencyModel::conservative(),
    };
    let allocation = DcutAllocator::new(config).allocate(&owners);
    assert!(
        !allocation.used_target_only,
        "fair seven-user allocation should speculate"
    );
    assert!(
        allocation.p99_ok,
        "predicted {} us",
        allocation.predicted_step_us
    );
    assert!(
        allocation.fairness_ok,
        "min rate {}",
        allocation.min_rate_milli_tps
    );
    assert!(allocation.min_rate_milli_tps >= 15_000);
    assert!(allocation.total_rows <= 576);
    assert_eq!(allocation.owners.len(), 7);
    let max_k = allocation.owners.iter().map(|o| o.k_star).max().unwrap();
    let min_k = allocation.owners.iter().map(|o| o.k_star).min().unwrap();
    assert!(
        max_k > min_k,
        "MoE-Dcut must allocate asymmetric K_i: {allocation:?}"
    );
    let rows: u32 = allocation.owners.iter().map(|o| o.rows).sum();
    assert_eq!(rows, allocation.total_rows);
    assert_eq!(
        allocation.total_rows,
        allocation.owners.iter().map(|o| o.k_star + 1).sum::<u32>()
    );
    assert!(allocation.aggregate_rate_milli_tps >= allocation.min_rate_milli_tps);
}

#[test]
fn dcut_uses_explicit_confidence_trajectories_and_owner_bounds() {
    let config = DcutConfig {
        max_total_rows: 576,
        t_cap_us: 150_000,
        fairness_floor_milli_tps: 0,
        max_k_cap: 15,
        latency: StepLatencyModel::conservative(),
    };
    let owners = vec![
        DcutOwnerInput::new(1, 1, 15).with_confidence(vec![900; 15]),
        DcutOwnerInput::new(2, 1, 15).with_confidence(vec![300; 15]),
        DcutOwnerInput::new(3, 1, 15).with_confidence(vec![1000; 3]),
    ];
    let allocation = DcutAllocator::new(config).allocate(&owners);
    assert!(allocation.p99_ok);
    assert!(allocation.total_rows <= 576);
    assert!(
        allocation.owners[0].k_star > allocation.owners[1].k_star,
        "higher confidence must receive a larger asymmetric K_i: {allocation:?}"
    );
    assert!(allocation.owners[2].k_star <= 3);
    assert!(
        allocation.owners[0].expected_tokens_scaled > allocation.owners[1].expected_tokens_scaled
    );
}

#[test]
fn scheduler_dcut_hook_bounds_progress_across_repeated_seven_user_rounds() {
    let roles = [0.72, 0.72, 0.76, 0.90, 0.90, 0.97, 0.97];
    let work: Vec<PendingUserWork> = (0usize..7)
        .map(|index| PendingUserWork {
            user_id: index as u32 + 1,
            pending_prefill_tokens: 0,
            active_decodes: 1,
            acceptance_permille: (roles[index] * 1000.0) as u32,
            coalesced_tool_prefill: false,
        })
        .collect();
    let hints: Vec<DcutOwnerHint> = roles
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let confidence = (p * 1000.0) as u16;
            DcutOwnerHint::new(index as u32 + 1)
                .with_max_drafts(15)
                .with_confidence(vec![confidence; 15])
                .with_acceptance((p * 1000.0) as u32)
        })
        .collect();
    let config = DcutConfig {
        max_total_rows: 576,
        t_cap_us: 150_000,
        fairness_floor_milli_tps: 15_000,
        max_k_cap: 15,
        latency: StepLatencyModel::conservative(),
    };
    let mut planner = DrrPlanner::with_lead_cap(256, 5);
    let mut totals: HashMap<u32, u64> = HashMap::new();
    for _ in 0..20 {
        let (plan, allocation) = planner.plan_with_dcut(&work, 4096, 512, 8, &config, &hints);
        assert!(allocation.p99_ok);
        assert!(allocation.fairness_ok);
        assert_eq!(plan.len(), 7);
        assert!(plan.iter().all(|entry| entry.decode_rows >= 1));
        assert!(plan.iter().all(|entry| entry.k_star <= 8));
        for entry in &plan {
            *totals.entry(entry.user_id).or_insert(0) += u64::from(entry.decode_rows);
        }
    }
    let min_total = totals.values().copied().min().unwrap();
    let max_total = totals.values().copied().max().unwrap();
    assert!(
        max_total <= min_total + 5,
        "bounded progress violated: totals={totals:?}"
    );
    assert!(totals.values().all(|total| *total >= 20));
}

#[test]
fn scheduler_hook_and_purge_clear_scoped_proposal_state() {
    let dir = temp_dir("purge");
    let keys =
        Arc::new(KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("keys"));
    let budget = Arc::new(Mutex::new(
        MemoryBudget::new(64 * 1024 * 1024, 500_000, 100_000).expect("budget"),
    ));
    let backend: Arc<dyn Backend> = Arc::new(MockBackend::new());
    let scheduler = Scheduler::new(
        keys,
        budget,
        backend,
        SchedulerConfig {
            max_batch_tokens: 4096,
            ..SchedulerConfig::default()
        },
    );
    let scope = owner_scope(7, 0xCAFE);
    // The scheduler's proposal cascade is the owner-scoped purge boundary.
    {
        let mut proposals = scheduler.proposals().lock().expect("proposals");
        proposals.register_scope(scope).expect("register");
        let mut history: Vec<u32> = (1..=8).collect();
        history.extend([42, 43, 44, 45, 46, 47, 48, 49]);
        proposals.commit_tokens(scope, &history).expect("commit");
        let tail: Vec<u32> = (1..=8).collect();
        let outcome = proposals.propose(scope, &tail, 16, None).expect("propose");
        assert_eq!(outcome.tier(), Some(ProposalTier::Suffix15));
        assert_eq!(outcome.verify_mode(), VerifyMode::OneHot);
    }
    let work: Vec<PendingUserWork> = (1..=7)
        .map(|user_id| PendingUserWork {
            user_id,
            pending_prefill_tokens: 0,
            active_decodes: 1,
            acceptance_permille: 900,
            coalesced_tool_prefill: false,
        })
        .collect();
    let hints: Vec<DcutOwnerHint> = (1..=7)
        .map(|user_id| {
            DcutOwnerHint::new(user_id)
                .with_max_drafts(8)
                .with_acceptance(900)
        })
        .collect();
    let config = DcutConfig {
        max_total_rows: 576,
        t_cap_us: 150_000,
        fairness_floor_milli_tps: 10_000,
        max_k_cap: 8,
        latency: StepLatencyModel::conservative(),
    };
    let (plan, allocation) = scheduler.plan_ragged_batch_with_dcut(&work, &config, &hints);
    assert_eq!(plan.len(), 7);
    assert!(allocation.p99_ok);
    assert!(plan.iter().all(|entry| entry.k_star <= 8));
    assert!(scheduler.purge_user(7) >= 1);
    {
        let proposals = scheduler.proposals().lock().expect("proposals");
        let tail: Vec<u32> = (1..=8).collect();
        assert_eq!(
            proposals.propose(scope, &tail, 16, None),
            Err(CascadeError::InvalidScope)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dcut_zero_active_owners_and_row_budget_fail_closed() {
    let config = DcutConfig {
        max_total_rows: 1,
        ..DcutConfig::default()
    };
    let owners = vec![
        DcutOwnerInput::new(1, 2, 15).with_acceptance(900),
        DcutOwnerInput::new(2, 0, 15).with_acceptance(900),
    ];
    let allocation = DcutAllocator::new(config).allocate(&owners);
    assert!(allocation.used_target_only);
    assert_eq!(allocation.owners[0].k_star, 0);
    assert_eq!(allocation.owners[0].rows, 2);
    assert_eq!(allocation.owners[1].rows, 0);
    assert_eq!(allocation.owners[1].rate_milli_tps, 0);
    let empty = DcutAllocator::new(DcutConfig::default()).allocate(&[]);
    assert!(empty.owners.is_empty());
    assert_eq!(empty.total_rows, 0);
    assert!(empty.used_target_only);
}
