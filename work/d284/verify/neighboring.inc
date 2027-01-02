static void test_dspine2_runtime_and_lossless() {
    // 1. Distributed Top-K merge: ties, single-rank concentration, NaN/sentinel filtering.
    {
        constexpr uint32_t rows = 2, k = 16;
        std::vector<uint32_t> rids(3 * rows * k, UINT32_MAX);
        std::vector<float> rvals(3 * rows * k, -INFINITY);
        // Row 0: all 16 winners live on rank 2, with deliberate equal-score ties across ranks.
        for (uint32_t i = 0; i < k; ++i) {
            rids[0 * rows * k + 0 * k + i] = 100 + i;
            rvals[0 * rows * k + 0 * k + i] = (i == 0) ? 5.0f : float(i) * 0.1f;
            rids[1 * rows * k + 0 * k + i] = 50 + i;
            rvals[1 * rows * k + 0 * k + i] = (i == 0) ? 5.0f : float(i) * 0.05f;
            rids[2 * rows * k + 0 * k + i] = 200 + i;
            rvals[2 * rows * k + 0 * k + i] = 10.0f + float(i);
        }
        // Row 1: exact 3-way tie at score 7.0 -> lower global ID (10 < 20 < 30) must win first.
        rids[0 * rows * k + 1 * k + 0] = 30; rvals[0 * rows * k + 1 * k + 0] = 7.0f;
        rids[1 * rows * k + 1 * k + 0] = 10; rvals[1 * rows * k + 1 * k + 0] = 7.0f;
        rids[2 * rows * k + 1 * k + 0] = 20; rvals[2 * rows * k + 1 * k + 0] = 7.0f;
        rids[2 * rows * k + 1 * k + 1] = 99; rvals[2 * rows * k + 1 * k + 1] = NAN;

        std::vector<uint32_t> oids(rows * k);
        std::vector<float> ovals(rows * k);
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, oids.data(), ovals.data());
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(oids[i] == 200 + (k - 1 - i));
            CHECK(ovals[i] == 10.0f + float(k - 1 - i));
        }
        CHECK(oids[k + 0] == 10 && oids[k + 1] == 20 && oids[k + 2] == 30);
        CHECK(oids[k + 3] == UINT32_MAX && !std::isfinite(ovals[k + 3]));
    }
    // Pass-1 K=1024 distributed merge against brute-force reference.
    {
        constexpr uint32_t k = kDspine2Pass1TopK;
        std::vector<uint32_t> rids(3 * k);
        std::vector<float> rvals(3 * k);
        std::vector<std::pair<float, uint32_t>> ref;
        Rng rng(0x5150D592ULL);
        for (uint32_t r = 0; r < 3; ++r) {
            for (uint32_t i = 0; i < k; ++i) {
                uint32_t id = r * 43104u + i * 7u;
                float v = float((rng.next() % 20001u)) * 0.001f - 10.0f;
                rids[r * k + i] = id;
                rvals[r * k + i] = v;
                ref.push_back({v, id});
            }
        }
        std::sort(ref.begin(), ref.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<uint32_t> oids(k);
        std::vector<float> ovals(k);
        dspine2_merge_topk(rids.data(), rvals.data(), 1, k, k, oids.data(), ovals.data(), true);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(oids[i] == ref[i].second && ovals[i] == ref[i].first);
        }
        // Unordered greedy mode must retain the exact same winner set and original score bits.
        std::vector<uint32_t> u_ids(k);
        std::vector<float> u_vals(k);
        dspine2_merge_topk(rids.data(), rvals.data(), 1, k, k, u_ids.data(), u_vals.data(), false);
        std::vector<std::pair<float, uint32_t>> got_u;
        got_u.reserve(k);
        for (uint32_t i = 0; i < k; ++i) got_u.push_back({u_vals[i], u_ids[i]});
        std::sort(got_u.begin(), got_u.end(), [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(got_u[i].second == ref[i].second && got_u[i].first == ref[i].first);
        }
        // Signed-zero bit preservation (-0.0f vs +0.0f) + boundary tie breaking + peek_slot null check.
        CHECK(hm_rdma_engine_peek_slot(nullptr) == UINT32_MAX);
        std::vector<uint32_t> zids(3 * k, UINT32_MAX);
        std::vector<float> zvals(3 * k, -INFINITY);
        for (uint32_t r = 0; r < 3; ++r) {
            for (uint32_t i = 0; i < k; ++i) {
                zids[r * k + i] = r * 43104u + i;
                zvals[r * k + i] = ((i + r) & 1u) ? -0.0f : 0.0f;
            }
        }
        dspine2_merge_topk(zids.data(), zvals.data(), 1, k, k, oids.data(), ovals.data(), true);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(oids[i] == i);
            uint32_t bits = 0, exp_bits = (i & 1u) ? 0x80000000u : 0x00000000u;
            std::memcpy(&bits, &ovals[i], sizeof(bits));
            CHECK(bits == exp_bits);
        }
        // Signed-zero test in unordered mode: must retain all k=1024 exact IDs and sign bits.
        std::fill(u_ids.begin(), u_ids.end(), UINT32_MAX);
        std::fill(u_vals.begin(), u_vals.end(), -INFINITY);
        dspine2_merge_topk(zids.data(), zvals.data(), 1, k, k, u_ids.data(), u_vals.data(), false);
        std::vector<uint8_t> seen(k, 0);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(u_ids[i] < k);
            CHECK(!seen[u_ids[i]]);
            seen[u_ids[i]] = 1;
            uint32_t bits = 0, exp_bits = (u_ids[i] & 1u) ? 0x80000000u : 0x00000000u;
            std::memcpy(&bits, &u_vals[i], sizeof(bits));
            CHECK(bits == exp_bits);
        }
    }

    // 2. DSpine2 batch, M=9 verify plan, deferred wire roundtrip, sparse-Q mode, and workspace.
    {
        CHECK(decode_shape(9, 16) >= 0 && decode_shape(9, 16) == decode_shape(9, 17));
        CHECK(ops::pair_end(16, 4) == 9 && ops::pair_end(17, 4) == 8);
        Dspine2Batch db{};
        CHECK(!db.add({0, 0, 10, 0, 16}, nullptr, nullptr));
        CHECK(!db.add({0, 9, 10, 0, 16}, nullptr, nullptr));
        CHECK(db.add({0, 8, 10, 0, 16}, nullptr, nullptr));
        CHECK(db.size == 1 && db.rows() == 8);

        SampleParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.top_k = 20;
        CHECK(spec_verify_mode(sp, false, 0, 9, 0, 8) == SpecVerifyMode::Lossless);
        CHECK(spec_verify_mode(sp, false, 0, 9, 0, 7) == SpecVerifyMode::Missing);

        // Deferred M=9 plan serialization round-trip; M=10 deferred must fail closed.
        StepPlan p;
        p.step_id = 42;
        p.spec_verify = 1;
        SlotMeta sm{};
        sm.seq_id = 7;
        sm.pos = 128;
        sm.token_count = 9;
        sm.kind = 0;
        sm.flags = 1;
        sm.deferred = true;
        sm.sp.flags = 1;
        p.slots.push_back(sm);
        for (uint32_t j = 0; j < 9; ++j) {
            RowPlan rp{};
            rp.seq_id = 7;
            rp.abs_pos = 128 + j;
            rp.token_id = j == 0 ? 100u : 0u;
            rp.slot_index = 0;
            rp.flags = 3;
            p.rows.push_back(rp);
        }
        std::vector<uint32_t> words;
        CHECK(plan_build_words(p, words) == HM_ENGINE_OK);
        StepPlan parsed;
        plan_parse_words(words, parsed);
        CHECK(parsed.slots.size() == 1 && parsed.slots[0].token_count == 9 &&
              parsed.slots[0].deferred);

        p.slots[0].token_count = 10;
        p.rows.push_back(p.rows.back());
        p.rows.back().abs_pos = 137;
        CHECK(plan_build_words(p, words) == HM_ENGINE_OK);
        plan_parse_words(words, parsed);
        CHECK(parsed.slots.empty()); // Fail-closed above kMaxDraftBlock + 1.

        // DSpine2 plan_drafts grants 8 drafts solo and workspace allocates exact DSpine2 buffers.
        Engine e;
        e.cfg.kv_pool_bytes = 64ull * HM_KV_PAGE_BYTES;
        e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
        e.w.dspine2->tail_gate_proj.rows = 1728;
        e.suffix_limit = 0;
        SeqState s;
        s.slot = 0;
        s.seq_id = 1;
        s.processed = 256;
        s.sp.flags = 1;
        s.sp.temperature = 0.f;
        DraftRequest req{&s, 55};
        DraftBatch b;
        CHECK(plan_drafts(e, {&req, 1}, 1, b) == HM_ENGINE_OK);
        CHECK(b.size == 1 && b.rows == 8 && b.slots[0].count == 8);

        // Filtered sampled DSpine2 must NOT reserve 7.89 MiB of unused dense pending_q_probs.
        SeqState s_filt;
        s_filt.slot = 1;
        s_filt.seq_id = 2;
        s_filt.processed = 256;
        s_filt.sp.flags = 1;
        s_filt.sp.temperature = 0.7f;
        s_filt.sp.top_p = 0.95f;
        DraftRequest req_filt{&s_filt, 55};
        DraftBatch b_filt;
        CHECK(plan_drafts(e, {&req_filt, 1}, 1, b_filt) == HM_ENGINE_OK);
        CHECK(b_filt.size == 1 && b_filt.rows == 8 && s_filt.pending_q_probs.capacity() == 0);

        // Mixed-layer routed HMU2 classification, unpacking, and uniform-layer preservation.
        {
            std::vector<uint8_t> u2_blob(56 + 64, 0);
            std::memcpy(u2_blob.data(), "HMU2", 4);
            uint32_t ver = 1;
            uint64_t logical = 256, n_codes = 16, n_pages = 0, n_masks = 0, n_vals = 0;
            uint8_t pal[4] = {120, 121, 122, 123};
            std::memcpy(u2_blob.data() + 4, &ver, 4);
            std::memcpy(u2_blob.data() + 8, &logical, 8);
            std::memcpy(u2_blob.data() + 16, pal, 4);
            std::memcpy(u2_blob.data() + 24, &n_codes, 8);
            std::memcpy(u2_blob.data() + 32, &n_pages, 8);
            std::memcpy(u2_blob.data() + 40, &n_masks, 8);
            std::memcpy(u2_blob.data() + 48, &n_vals, 8);
            for (size_t i = 0; i < 64; ++i) u2_blob[56 + i] = 0xE4u; // 0,1,2,3 repeated -> 120..123
            std::vector<uint8_t> expected_raw(256);
            for (size_t i = 0; i < 256; ++i) expected_raw[i] = pal[i & 3u];

            std::vector<IndexTensor> mix_idx(3);
            // Layer 0 (mixed): expert 0 is ue8m0_2bit, expert 1 is raw.
            mix_idx[0].section = HM_HMIDX_SECTION_DSPINE2;
            mix_idx[0].layer = 0;
            mix_idx[0].dtype = DType::E8M0;
            mix_idx[0].storage = HM_HMIDX_STORAGE_UE8M0_2BIT;
            mix_idx[0].name = "mtp.0.ffn.experts.0.w1.scale";
            mix_idx[0].logical_len = 256;
            mix_idx[0].stored_len = u2_blob.size();

            mix_idx[1] = mix_idx[0];
            mix_idx[1].storage = HM_HMIDX_STORAGE_RAW;
            mix_idx[1].name = "mtp.0.ffn.experts.1.w1.scale";
            mix_idx[1].stored_len = 256;

            // Layer 1 (uniform): expert 0 is ue8m0_2bit.
            mix_idx[2] = mix_idx[0];
            mix_idx[2].layer = 1;
            mix_idx[2].name = "mtp.1.ffn.experts.0.w1.scale";

            const LayerU2Table u2_ok = compute_layer_u2_ok(mix_idx);
            CHECK(!layer_allows_u2(u2_ok, mix_idx[0]));
            CHECK(!layer_allows_u2(u2_ok, mix_idx[1]));
            CHECK(layer_allows_u2(u2_ok, mix_idx[2]));
            CHECK(tensor_side_bytes(mix_idx[0], layer_allows_u2(u2_ok, mix_idx[0])) == 256);
            CHECK(tensor_side_bytes(mix_idx[2], layer_allows_u2(u2_ok, mix_idx[2])) == 0);

            alignas(64) uint8_t side_buf[512]{};
            TensorSide side{side_buf, side_buf, sizeof(side_buf)};
            std::vector<uint8_t> scratch;
            TensorRef tr_mixed{}, tr_uniform{};
            CHECK(side.bind(mix_idx[0], u2_blob.data(), u2_blob.data(), scratch, tr_mixed,
                            layer_allows_u2(u2_ok, mix_idx[0])));
            CHECK(tr_mixed.scales2.codes == nullptr);
            CHECK(tr_mixed.ptr == side_buf);
            CHECK(std::memcmp(tr_mixed.ptr, expected_raw.data(), 256) == 0);

            CHECK(side.bind(mix_idx[2], u2_blob.data(), u2_blob.data(), scratch, tr_uniform,
                            layer_allows_u2(u2_ok, mix_idx[2])));
            CHECK(tr_uniform.scales2.codes != nullptr);
            CHECK(tr_uniform.ptr == u2_blob.data());
        }

        WorkspaceBytes wb = workspace_layout(e);
        CHECK(wb.arena > 0);
        std::vector<uint8_t> dummy_ws(256);
        e.ws = dummy_ws.data();
        workspace_layout(e);
        CHECK(e.main_hidden != nullptr && e.dfly_staged == nullptr && e.mtp_ring == nullptr);
        CHECK(e.dfly_hidden != nullptr && e.dfly_picks != nullptr && e.dfly_window != nullptr);
        CHECK(e.dspine2_u_state != nullptr && e.dspine2_cand_ids != nullptr &&
              e.dspine2_cand_vals != nullptr && e.dspine2_tail_gh != nullptr &&
              e.dspine2_tail_uh != nullptr && e.dspine2_tail_rms != nullptr &&
              e.dspine2_swa_tmp != nullptr);
        e.ws = nullptr;
    }

    // 3. Analytical exactness proof of sparse-Q rejection sampling with top_k + top_p target.
    {
        constexpr int V = 64;
        float t_logits[V], d_logits[16];
        uint32_t d_ids[16];
        for (int i = 0; i < V; ++i) t_logits[i] = float((i * 17) % 23) * 0.25f - 2.0f;
        for (int i = 0; i < 16; ++i) {
            d_ids[i] = uint32_t((i * 3) % V); // Partial overlap + disjoint support.
            d_logits[i] = float((i * 11) % 19) * 0.3f - 1.5f;
        }
        std::vector<double> P, Q_sub;
        build_distribution(t_logits, V, 0.7f, 20u, 0.95f, P);
        build_distribution(d_logits, 16, 0.7f, 20u, 0.95f, Q_sub);
        std::vector<double> Q(V, 0.0);
        for (int i = 0; i < 16; ++i) Q[d_ids[i]] = Q_sub[i];
        double accept_mass = 0.0, res_mass = 0.0;
        std::vector<double> res(V, 0.0);
        for (int t = 0; t < V; ++t) {
            accept_mass += std::min(P[t], Q[t]);
            res[t] = std::max(0.0, P[t] - Q[t]);
            res_mass += res[t];
        }
        CHECK(std::fabs((1.0 - accept_mass) - res_mass) < 1e-12);
        for (int t = 0; t < V; ++t) {
            double emitted = std::min(P[t], Q[t]) +
                             (res_mass > 0.0 ? (1.0 - accept_mass) * (res[t] / res_mass) : 0.0);
            CHECK(std::fabs(emitted - P[t]) < 1e-12);
        }

        // Regression (P1.1): SparseQRow stores double probabilities so extreme-temperature
        // tails (below float min_subnormal ~1.4e-45) stay exact and non-zero.
        static_assert(sizeof(SeqState::SparseQRow::probs[0]) == sizeof(double));
        SeqState::SparseQRow sq{};
        float sharp_logits[4] = {0.0f, -6.0f, -10.0f, -15.0f};
        std::vector<double> sharp_q;
        build_distribution(sharp_logits, 4, 0.1f, 0u, 1.0f, sharp_q);
        sq.count = 4;
        for (uint32_t i = 0; i < 4; ++i) {
            sq.ids[i] = 100u + i;
            sq.probs[i] = sharp_q[i];
        }
        // exp(-15 / 0.1) = exp(-150) ~= 7.17e-66: flushes to 0.0f in float, exact in double.
        CHECK(float(sq.probs[3]) == 0.0f);
        CHECK(sq.probs[3] > 0.0 && sq.probs[3] < 1e-60);
    }

    // 4. Regression (P2.3 & P0.1): invalid candidate filtering and prefix window layout bounds.
    {
        uint32_t r_ids[3 * 4] = {
            10, UINT32_MAX, UINT32_MAX, UINT32_MAX,
            20, 30, UINT32_MAX, UINT32_MAX,
            UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
        };
        float r_vals[3 * 4] = {
            -50.0f, -INFINITY, NAN, 0.0f,
            -100.0f, -25.0f, -INFINITY, -INFINITY,
            0.0f, 10.0f, NAN, -INFINITY,
        };
        uint32_t out_ids[4]{};
        float out_vals[4]{};
        dspine2_merge_topk(r_ids, r_vals, 1, 4, 4, out_ids, out_vals);
        CHECK(out_ids[0] == 30u && out_vals[0] == -25.0f);
        CHECK(out_ids[1] == 10u && out_vals[1] == -50.0f);
        CHECK(out_ids[2] == 20u && out_vals[2] == -100.0f);
        CHECK(out_ids[3] == UINT32_MAX && out_vals[3] == -INFINITY);

        for (unsigned stage = 0; stage < 3u; ++stage) {
            CHECK(size_t(37u + stage + 1u) * kWindow * kWindowBytes <= kSpecSnapWinBytes);
        }
        CHECK(kPrefixDflyWindow + kDflyWindowBytes <= prefix_bytes(true));
    }
}
static void test_dspine2_early_stop_and_resolve_compact() {
    Engine e;
    e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
    SeqState s0;
    s0.seq_id = 101;
    s0.slot = 0;
    s0.emitted = 5;
    s0.sp = {0.f, 1.f, 0, 123, 0, 0, 1};

    // Greedy top-1 probability: peaked vs flat vs ties + sentinel filtering.
    const uint32_t ids[5] = {42u, 17u, UINT32_MAX, 9u, 99u};
    const float peaked[5] = {10.f, 0.f, 99.f, 0.f, NAN};
    uint32_t tok = 0;
    double prob = 0.0;
    CHECK(dspine2_select_token(e, s0, ids, peaked, 5, true, 1, 0, nullptr, &tok, &prob) ==
          HM_ENGINE_OK);
    CHECK(tok == 42u && prob > 0.999 && prob <= 1.0);

    const float tied[5] = {2.f, 2.f, 10.f, 2.f, INFINITY};
    CHECK(dspine2_select_token(e, s0, ids, tied, 5, true, 1, 0, nullptr, &tok, &prob) ==
          HM_ENGINE_OK);
    CHECK(tok == 9u && std::fabs(prob - (1.0 / 3.0)) < 1e-9);

    // Sampled probability must match the sparse-Q entry stored for the sampled token.
    s0.sp.temperature = 0.8f;
    s0.sp.top_p = 1.f;
    s0.sp.top_k = 0;
    SeqState::SparseQRow sparse{};
    const float sampled_scores[5] = {3.f, 2.5f, 100.f, 1.f, -INFINITY};
    CHECK(dspine2_select_token(e, s0, ids, sampled_scores, 5, false, 7, 2, &sparse, &tok, &prob) ==
          HM_ENGINE_OK);
    CHECK(sparse.count == 3u && prob > 0.0 && prob <= 1.0);
    bool found = false;
    for (uint32_t i = 0; i < sparse.count; ++i) {
        if (sparse.ids[i] == tok) {
            CHECK(std::fabs(sparse.probs[i] - prob) < 1e-12);
            found = true;
        }
    }
    CHECK(found);

    // Solo deferred compaction: offered 8 drafts, DSpine2 early-stops at 2 (sampled mode).
    e.suffix_limit = 512;
    e.slot_seq.assign(4, nullptr);
    SeqState seq[3];
    for (unsigned i = 0; i < 3; ++i) {
        seq[i].seq_id = 300 + i;
        seq[i].slot = int(i);
        seq[i].processed = 12 + i;
        seq[i].emitted = 2;
        seq[i].sp = {0.7f, 0.95f, 40, 55 + i, 0, 0, 1};
        e.slot_seq[i] = &seq[i];
        e.seqs[seq[i].seq_id] = &seq[i];
    }
    seq[0].offer = {5, 111u, 8u, seq[0].sp};
    StepPlan solo;
    solo.step_id = 6;
    solo.spec_verify = 1;
    solo.slots.push_back({seq[0].seq_id, seq[0].processed, 9u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 9; ++j)
        solo.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 111u, 0, 0, UINT32_MAX, 3u});
    auto short_sampled = +[](Engine &engine, const DraftBatch &batch, uint64_t step) {
        CHECK(step == 5 && batch.size == 1 && batch.slots[0].count == 8);
        auto &s = *engine.slot_seq[batch.slots[0].slot];
        s.pending_drafts[0] = 201u;
        s.pending_drafts[1] = 202u;
        s.pending_draft_count = 2;
        s.pending_q_sparse.resize(2);
        for (unsigned k = 0; k < 2; ++k) {
            s.pending_q_sparse[k].count = 1;
            s.pending_q_sparse[k].ids[0] = 201u + k;
            s.pending_q_sparse[k].probs[0] = 1.0;
        }
        return HM_ENGINE_OK;
    };
    CHECK(resolve_drafts(e, solo, *short_sampled) == HM_ENGINE_OK);
    CHECK(!solo.slots[0].deferred && solo.slots[0].token_count == 3u && solo.rows.size() == 3u);
    CHECK(solo.rows[0].token_id == 111u && solo.rows[1].token_id == 201u && solo.rows[2].token_id == 202u);
    CHECK(solo.spec_drafts[0] == 201u && solo.spec_drafts[1] == 202u);
    for (unsigned j = 2; j < 10; ++j) CHECK(solo.spec_drafts[j] == 0u);
    CHECK(seq[0].pending_q_sparse.size() == 2u);

    // Negative: non-DSpine2 (dfly) must reject shortened draft counts.
    e.w.dspine2.reset();
    e.w.dfly = std::make_unique<ModelWeights::DflyW>();
    seq[0].pending_draft_count = 0;
    seq[0].pending_q_sparse.clear();
    seq[0].offer = {5, 111u, 8u, seq[0].sp};
    StepPlan bad_dfly;
    bad_dfly.step_id = 6;
    bad_dfly.spec_verify = 1;
    bad_dfly.slots.push_back({seq[0].seq_id, seq[0].processed, 9u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 9; ++j)
        bad_dfly.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 111u, 0, 0, UINT32_MAX, 3u});
    CHECK(resolve_drafts(e, bad_dfly, *short_sampled) == HM_ENGINE_E_PROTOCOL);
    e.w.dfly.reset();
    e.w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();

    // Negative: sampled sparse-Q size mismatch must be rejected.
    seq[0].pending_draft_count = 0;
    seq[0].pending_q_sparse.clear();
    seq[0].offer = {5, 111u, 8u, seq[0].sp};
    StepPlan bad_sparse;
    bad_sparse.step_id = 6;
    bad_sparse.spec_verify = 1;
    bad_sparse.slots.push_back({seq[0].seq_id, seq[0].processed, 9u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 9; ++j)
        bad_sparse.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 111u, 0, 0, UINT32_MAX, 3u});
    auto mismatch_sparse = +[](Engine &engine, const DraftBatch &batch, uint64_t) {
        auto &s = *engine.slot_seq[batch.slots[0].slot];
        s.pending_drafts[0] = 201u;
        s.pending_drafts[1] = 202u;
        s.pending_draft_count = 2;
        s.pending_q_sparse.resize(8); // forgot to trim
        return HM_ENGINE_OK;
    };
    CHECK(resolve_drafts(e, bad_sparse, *mismatch_sparse) == HM_ENGINE_E_PROTOCOL);

    // Multi-slot mixed batch: prefill (2 rows) + deferred DSpine2 (offered 6 -> shortened to 2)
    // + template-seeded decode (3 rows) + deferred DSpine2 (offered 4 -> full 4) + cancel slot.
    seq[0].pending_draft_count = 0;
    seq[0].pending_q_sparse.clear();
    seq[0].sp.temperature = 0.f;
    seq[1].sp.temperature = 0.f;
    seq[2].sp.temperature = 0.f;
    seq[0].offer = {9, 401u, 6u, seq[0].sp};
    seq[2].offer = {9, 403u, 4u, seq[2].sp};
    StepPlan mix;
    mix.step_id = 10;
    mix.spec_verify = 1;
    mix.flags = kPrefillRing;
    mix.slots.push_back({399u, 0u, 2u, 1, 1, {}, {0.f, 1.f, 0, 0, 0, 0, 0}, 2, 0, 0, 0, false});
    mix.rows.push_back({399u, 0u, 50u, 0, 0, UINT32_MAX, 1u});
    mix.rows.push_back({399u, 1u, 51u, 0, 0, UINT32_MAX, 3u});
    mix.slots.push_back({seq[0].seq_id, seq[0].processed, 7u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 7; ++j)
        mix.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 401u, 0, 1, UINT32_MAX, 3u});
    mix.slots.push_back({seq[1].seq_id, seq[1].processed, 3u, 0, 0, {}, seq[1].sp, 0, 0, HM_DRAFT_SOURCE_TEMPLATE, 0, false});
    mix.rows.push_back({seq[1].seq_id, seq[1].processed, 402u, 0, 2, UINT32_MAX, 3u});
    mix.rows.push_back({seq[1].seq_id, seq[1].processed + 1, 601u, 0, 2, UINT32_MAX, 3u});
    mix.rows.push_back({seq[1].seq_id, seq[1].processed + 2, 602u, 0, 2, UINT32_MAX, 3u});
    mix.spec_drafts[9] = 601u;
    mix.spec_drafts[10] = 602u;
    mix.slots.push_back({seq[2].seq_id, seq[2].processed, 5u, 0, 0, {}, seq[2].sp, 0, 0, 0, 0, true});
    for (unsigned j = 0; j < 5; ++j)
        mix.rows.push_back({seq[2].seq_id, seq[2].processed + j, j ? 0u : 403u, 0, 3, UINT32_MAX, 3u});
    mix.slots.push_back({400u, 0u, 0u, 3, 0, {}, {}, 0, 0, 0, 0, false});
    CHECK(valid_spec_batch(mix));

    auto multi_runner = +[](Engine &engine, const DraftBatch &batch, uint64_t step) {
        CHECK(step == 9 && batch.size == 2);
        auto &a = *engine.slot_seq[batch.slots[0].slot];
        auto &b = *engine.slot_seq[batch.slots[1].slot];
        a.pending_drafts[0] = 701u;
        a.pending_drafts[1] = 702u;
        a.pending_draft_count = 2;
        a.pending_q_deterministic = true;
        for (unsigned k = 0; k < 4; ++k) b.pending_drafts[k] = 801u + k;
        b.pending_draft_count = 4;
        b.pending_q_deterministic = true;
        return HM_ENGINE_OK;
    };
    CHECK(resolve_drafts(e, mix, *multi_runner) == HM_ENGINE_OK);
    CHECK(valid_spec_batch(mix));
    CHECK(mix.rows.size() == 13u);
    CHECK(mix.slots[0].token_count == 2u && mix.slots[1].token_count == 3u &&
          mix.slots[2].token_count == 3u && mix.slots[3].token_count == 5u &&
          mix.slots[4].token_count == 0u);
    CHECK(mix.spec_drafts[2] == 701u && mix.spec_drafts[3] == 702u && mix.spec_drafts[4] == 0u);
    CHECK(mix.spec_drafts[5] == 601u && mix.spec_drafts[6] == 602u && mix.spec_drafts[7] == 0u);
    CHECK(mix.spec_drafts[8] == 801u && mix.spec_drafts[9] == 802u &&
          mix.spec_drafts[10] == 803u && mix.spec_drafts[11] == 804u && mix.spec_drafts[12] == 0u);
    for (unsigned j = 13; j < 20; ++j) CHECK(mix.spec_drafts[j] == 0u);

    // Sampled Pass-1 prefix lengths: all-stop-at-zero, asymmetric slots, threshold equality,
    // disabled threshold, and complete invariance to RNG seed.
    {
        seq[0].sp = {1.0f, 1.0f, 0, 11, 0, 0, 1};
        seq[1].sp = {1.0f, 1.0f, 0, 22, 0, 0, 1};
        Dspine2Batch db{};
        db.size = 2;
        db.slots[0] = {8u, 10u, 0u, 12u, nullptr, nullptr};
        db.slots[1] = {8u, 20u, 1u, 13u, nullptr, nullptr};
        constexpr uint32_t k = 4u;
        std::vector<uint32_t> mids(size_t(2) * kDspine2Block * k, UINT32_MAX);
        std::vector<float> mvals(size_t(2) * kDspine2Block * k, -INFINITY);
        auto set_row = [&](uint32_t b, uint32_t j, float s0, float s1) {
            const size_t off = (size_t(b) * kDspine2Block + j) * k;
            mids[off + 0] = 5u;
            mids[off + 1] = 6u;
            mvals[off + 0] = s0;
            mvals[off + 1] = s1;
        };
        // Slot 0: exact 50/50 split on slot 0 (max_p = 0.5), exact 1.0 on slots 1..7.
        set_row(0, 0, 0.f, 0.f);
        for (uint32_t j = 1; j < 8; ++j) set_row(0, j, 100.f, 0.f);
        // Slot 1: exact 1.0 on all 8 slots.
        for (uint32_t j = 0; j < 8; ++j) set_row(1, j, 100.f, 0.f);

        uint8_t out_k[kDspine2Slots]{};
        // Exact threshold equality 0.5 == 0.5 continues (slot 0 keeps all 8, slot 1 keeps all 8).
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.5, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 8u && out_k[1] == 8u);
        // Slightly below 1.0 on slot 1 drops cum below 0.5 -> slot 0 stops at 2, slot 1 keeps 8.
        set_row(0, 1, 20.f, 0.f);
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.5, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 2u && out_k[1] == 8u);
        set_row(0, 1, 100.f, 0.f);
        // Slightly above 0.5 -> asymmetric: slot 0 stops at 1, slot 1 keeps 8.
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.500001, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 1u && out_k[1] == 8u);
        // Invariant to RNG seed changes (prefix-only determinism).
        seq[0].sp.seed = 999999ULL;
        uint8_t out_k2[kDspine2Slots]{};
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.500001, out_k2) ==
              HM_ENGINE_OK);
        CHECK(out_k2[0] == out_k[0] && out_k2[1] == out_k[1]);
        // Disabled threshold keeps full counts.
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.0, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 8u && out_k[1] == 8u);
        // All-stop-at-zero when both slots fall below threshold.
        set_row(1, 0, 0.f, 0.f);
        CHECK(dspine2_pass1_prefix_lengths(e, db, mids.data(), mvals.data(), k, 0.6, out_k) ==
              HM_ENGINE_OK);
        CHECK(out_k[0] == 1u && out_k[1] == 1u);

        // Greedy active-mask stopping helper: threshold equality vs 1-ULP below & asymmetric.
        double cum[kDspine2Slots] = {1.0, 1.0};
        double p_eq[kDspine2Slots] = {0.5, 0.9};
        uint32_t mask = 0x3u;
        dspine2_update_greedy_active(2, db, 0, p_eq, 0.5, cum, mask);
        CHECK(mask == 0x3u); // 0.5 == 0.5 continues
        double cum_lo[kDspine2Slots] = {1.0, 1.0};
        double p_lo[kDspine2Slots] = {0.4999999999999999, 0.9};
        uint32_t mask_lo = 0x3u;
        dspine2_update_greedy_active(2, db, 0, p_lo, 0.5, cum_lo, mask_lo);
        CHECK(mask_lo == 0x2u); // slot 0 stops, slot 1 continues
        double p_drop[kDspine2Slots] = {0.1, 0.4};
        dspine2_update_greedy_active(2, db, 1, p_drop, 0.5, cum_lo, mask_lo);
        CHECK(mask_lo == 0x0u); // both stopped
    }

    // 17 -> 16 boundary mixed-batch sampled compaction (14 template rows + 3 learned -> 16 rows).
    {
        seq[0].pending_draft_count = 0;
        seq[0].pending_q_sparse.clear();
        seq[0].sp = {0.7f, 0.95f, 40, 777, 0, 0, 1};
        seq[1].sp = {0.7f, 0.95f, 40, 888, 0, 0, 1};
        seq[0].offer = {15, 501u, 2u, seq[0].sp};
        StepPlan b17;
        b17.step_id = 16;
        b17.spec_verify = 1;
        // Slot 0: 14 template rows (anchor + 13 drafts)
        b17.slots.push_back({seq[1].seq_id, seq[1].processed, 14u, 0, 0, {}, seq[1].sp, 0, 0,
                             HM_DRAFT_SOURCE_TEMPLATE, 0, false});
        for (unsigned j = 0; j < 14; ++j) {
            uint32_t tok_id = 900u + j;
            b17.rows.push_back({seq[1].seq_id, seq[1].processed + j, tok_id, 0, 0, UINT32_MAX, 3u});
            if (j) b17.spec_drafts[j - 1] = tok_id;
        }
        // Slot 1: 3 learned rows (anchor + 2 deferred drafts) -> total 17 rows.
        b17.slots.push_back({seq[0].seq_id, seq[0].processed, 3u, 0, 0, {}, seq[0].sp, 0, 0, 0, 0, true});
        for (unsigned j = 0; j < 3; ++j)
            b17.rows.push_back({seq[0].seq_id, seq[0].processed + j, j ? 0u : 501u, 0, 1, UINT32_MAX, 3u});
        CHECK(b17.rows.size() == 17u && valid_spec_batch(b17));
        auto one_draft_sampled = +[](Engine &engine, const DraftBatch &batch, uint64_t) {
            auto &s = *engine.slot_seq[batch.slots[0].slot];
            s.pending_drafts[0] = 555u;
            s.pending_draft_count = 1;
            s.pending_q_sparse.resize(1);
            s.pending_q_sparse[0].count = 1;
            s.pending_q_sparse[0].ids[0] = 555u;
            s.pending_q_sparse[0].probs[0] = 1.0;
            return HM_ENGINE_OK;
        };
        CHECK(resolve_drafts(e, b17, *one_draft_sampled) == HM_ENGINE_OK);
        CHECK(b17.rows.size() == 16u && valid_spec_batch(b17));
        CHECK(b17.slots[1].token_count == 2u && !b17.slots[1].deferred);
        CHECK(b17.spec_drafts[14] == 555u && b17.spec_drafts[15] == 0u && b17.spec_drafts[16] == 0u);
        CHECK(seq[0].pending_q_sparse.size() == 1u);
    }

    // Simulated 3-rank inline agreement: Rank-0 payload adoption (token + mask override),
    // first/intermediate/final single-rank selection failure propagation, and g=2 cyclic
    // verification row-decision agreement.
    {
        struct AgreePayload {
            uint32_t mask;
            uint32_t toks[kDspine2Slots];
        };
        struct ThreeRankCtx {
            unsigned rank;
            bool reversed;
            hm_engine_status_t st[3];
            AgreePayload payload[3];
        };
        auto run_agree = [](const hm_engine_status_t st[3], const AgreePayload payload[3],
                            hm_engine_status_t out_st[3], AgreePayload out_payload[3]) {
            for (bool reversed : {false, true}) {
                for (unsigned r = 0; r < 3u; ++r) {
                    Engine er;
                    er.cfg.rank = r;
                    ThreeRankCtx ctx{r, reversed, {st[0], st[1], st[2]}, {payload[0], payload[1], payload[2]}};
                    InlinePeers peers{};
                    peers.rank = r;
                    peers.reversed = reversed;
                    peers.custom_ctx = &ctx;
                    peers.custom = +[](void *raw, hm_rdma_inline_exchange_t *ex, uint64_t) {
                        auto *c = static_cast<ThreeRankCtx *>(raw);
                        CHECK(ex->length == sizeof(uint32_t) + sizeof(AgreePayload));
                        for (unsigned peer = 0; peer < 3u; ++peer) {
                            if (peer == c->rank) continue;
                            unsigned link = unsigned(peer > c->rank ? peer - 1u : peer) ^ c->reversed;
                            uint32_t code = uint32_t(c->st[peer]);
                            std::memcpy(ex->peer[link], &code, sizeof(code));
                            std::memcpy(ex->peer[link] + sizeof(code), &c->payload[peer],
                                        sizeof(AgreePayload));
                        }
                        return HM_TRANSPORT_OK;
                    };
                    er.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
                    er.fabric.connected = true;
                    for (unsigned p = 0; p < 3u; ++p)
                        er.fabric.peer_link[p] = p == r ? -1 : int(peers.link(p));
                    AgreePayload agreed{};
                    out_st[r] = dspine2_agree_error_and_payload(
                        er, st[r], &payload[r], sizeof(AgreePayload), &agreed);
                    out_payload[r] = agreed;
                }
                CHECK(out_st[0] == out_st[1] && out_st[1] == out_st[2]);
            }
        };

        // Case A: conflicting rank-local masks/tokens -> all 3 ranks adopt Rank 0 verbatim.
        hm_engine_status_t all_ok[3] = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        AgreePayload p_conflict[3]{};
        p_conflict[0] = {0x2u, {101u, 202u}};
        p_conflict[1] = {0x3u, {999u, 202u}};
        p_conflict[2] = {0x0u, {101u, 888u}};
        hm_engine_status_t res_st[3]{};
        AgreePayload res_p[3]{};
        run_agree(all_ok, p_conflict, res_st, res_p);
        for (unsigned r = 0; r < 3u; ++r) {
            CHECK(res_st[r] == HM_ENGINE_OK);
            CHECK(res_p[r].mask == 0x2u && res_p[r].toks[0] == 101u && res_p[r].toks[1] == 202u);
        }

        // Case B: single-rank selection failure (first/intermediate/final) propagates to all 3 ranks.
        for (unsigned failing_rank : {0u, 1u, 2u}) {
            hm_engine_status_t st_fail[3] = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
            st_fail[failing_rank] = HM_ENGINE_E_HIP;
            run_agree(st_fail, p_conflict, res_st, res_p);
            CHECK(res_st[0] == HM_ENGINE_E_HIP && res_st[1] == HM_ENGINE_E_HIP &&
                  res_st[2] == HM_ENGINE_E_HIP);
        }
        // Mixed error precedence: lowest non-OK status wins identically across all ranks.
        hm_engine_status_t st_mixed[3] = {HM_ENGINE_E_CAPACITY, HM_ENGINE_OK, HM_ENGINE_E_HIP};
        run_agree(st_mixed, p_conflict, res_st, res_p);
        const hm_engine_status_t expected_min =
            std::min(HM_ENGINE_E_CAPACITY, HM_ENGINE_E_HIP);
        CHECK(res_st[0] == expected_min && res_st[1] == expected_min && res_st[2] == expected_min);

        // Case C: Exercise production use_cyclic_spec_verify + cyclic_verify_exchange across
        // g = 1, 2, 3 (including zero-owned ranks, rejection, and per-rank sparse-Q ownership
        // where rank (j % 3) both sampled and verifies draft j).
        {
            // Verify sampled step-owner adoption for j = 1 (Rank 1 owns draft 1, not Rank 0).
            AgreePayload owner1_res[3]{};
            for (unsigned r = 0; r < 3u; ++r) {
                Engine er;
                er.cfg.rank = r;
                ThreeRankCtx ctx{r, false, {all_ok[0], all_ok[1], all_ok[2]},
                                 {p_conflict[0], p_conflict[1], p_conflict[2]}};
                InlinePeers peers{};
                peers.rank = r;
                peers.custom_ctx = &ctx;
                peers.custom = +[](void *raw, hm_rdma_inline_exchange_t *ex, uint64_t) {
                    auto *c = static_cast<ThreeRankCtx *>(raw);
                    for (unsigned peer = 0; peer < 3u; ++peer) {
                        if (peer == c->rank) continue;
                        unsigned link = unsigned(peer > c->rank ? peer - 1u : peer);
                        uint32_t code = uint32_t(c->st[peer]);
                        std::memcpy(ex->peer[link], &code, sizeof(code));
                        std::memcpy(ex->peer[link] + sizeof(code), &c->payload[peer],
                                    sizeof(AgreePayload));
                    }
                    return HM_TRANSPORT_OK;
                };
                er.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
                er.fabric.connected = true;
                for (unsigned p = 0; p < 3u; ++p)
                    er.fabric.peer_link[p] = p == r ? -1 : int(peers.link(p));
                CHECK(dspine2_agree_error_and_payload(er, HM_ENGINE_OK, &p_conflict[r],
                                                      sizeof(AgreePayload), &owner1_res[r],
                                                      1u) == HM_ENGINE_OK);
                CHECK(owner1_res[r].toks[0] == 999u); // Rank 1's sampled token adopted by all 3
            }

            struct RowDec { uint32_t tok, flags; };
            auto run_cyclic_case = [](uint32_t g, uint32_t r0, uint32_t count,
                                      std::span<const RowDec> auth,
                                      const std::vector<uint32_t> &want_emit, bool want_stop) {
                CHECK(auth.size() >= g && g <= 18u);
                for (unsigned r = 0; r < 3u; ++r) {
                    Engine er;
                    er.cfg.rank = r;
                    struct CycCtx {
                        unsigned rank;
                        uint32_t r0, g;
                        std::span<const RowDec> auth;
                    } cctx{r, r0, g, auth};
                    InlinePeers peers{};
                    peers.rank = r;
                    peers.custom_ctx = &cctx;
                    peers.custom = +[](void *raw, hm_rdma_inline_exchange_t *ex, uint64_t) {
                        auto *c = static_cast<CycCtx *>(raw);
                        CHECK(ex->length == ((c->g + 2u) / 3u) * sizeof(RowDec));
                        CHECK(ex->length <= 48u && ex->length <= HM_RDMA_INLINE_MAX_BYTES);
                        for (unsigned p = 0; p < 3u; ++p) {
                            if (p == c->rank) continue;
                            unsigned link = unsigned(p > c->rank ? p - 1u : p);
                            RowDec peer_dec[6]{};
                            for (uint32_t j = 0; j < c->g; ++j)
                                if ((c->r0 + j) % 3u == p) peer_dec[j / 3u] = c->auth[j];
                            std::memcpy(ex->peer[link], peer_dec, ex->length);
                        }
                        return HM_TRANSPORT_OK;
                    };
                    er.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
                    er.fabric.connected = true;
                    for (unsigned p = 0; p < 3u; ++p)
                        er.fabric.peer_link[p] = p == r ? -1 : int(peers.link(p));
                    CHECK(use_cyclic_spec_verify(er, g));
                    CHECK(!use_cyclic_spec_verify(er, 0u));
                    CHECK(!use_cyclic_spec_verify(er, 19u));

                    std::vector<uint32_t> emitted;
                    bool stop = false;
                    uint32_t calls = 0;
                    auto verify_fn = [&](uint32_t j, uint32_t &out_tok,
                                         bool &out_acc) -> hm_engine_status_t {
                        // Production ownership: only rank ((r0 + j) % 3) ever executes row j.
                        CHECK((r0 + j) % 3u == r);
                        ++calls;
                        out_tok = auth[j].tok;
                        out_acc = (auth[j].flags & 1u) != 0u;
                        return (auth[j].flags & 2u) ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
                    };
                    CHECK(cyclic_verify_exchange(er, r0, g, count, 18u, 0u, verify_fn, emitted,
                                                 stop) == HM_ENGINE_OK);
                    uint32_t expected_calls = 0;
                    for (uint32_t j = 0; j < g; ++j)
                        if ((r0 + j) % 3u == r) ++expected_calls;
                    CHECK(calls == expected_calls);
                    CHECK(emitted == want_emit && stop == want_stop);
                }
            };

            // g = 1 (pure bonus row, Ranks 1 & 2 own 0 rows).
            const RowDec g1[3] = {{301u, 0u}, {}, {}};
            run_cyclic_case(1u, 0u, 1u, g1, {301u}, false);
            // g = 2 (1 draft accepted by Rank 0 + bonus from Rank 1; Rank 2 owns 0 rows).
            const RowDec g2_acc[3] = {{555u, 1u}, {777u, 0u}, {}};
            run_cyclic_case(2u, 0u, 2u, g2_acc, {555u, 777u}, false);
            // g = 2 (1 draft rejected by Rank 0 -> stops after row 0, ignores row 1 bonus).
            const RowDec g2_rej[3] = {{556u, 0u}, {777u, 0u}, {}};
            run_cyclic_case(2u, 0u, 2u, g2_rej, {556u}, true);
            // g = 3 (2 drafts owned by Rank 0 & Rank 1 + bonus owned by Rank 2; Rank 1 rejects).
            const RowDec g3_rej[3] = {{111u, 1u}, {222u, 0u}, {333u, 0u}};
            run_cyclic_case(3u, 0u, 3u, g3_rej, {111u, 222u}, true);
            // Non-zero r0 = 1, g = 2: Rank 1 owns r=1, Rank 2 owns r=2, Rank 0 owns 0 rows.
            const RowDec g2_r1[3] = {{444u, 1u}, {555u, 0u}, {}};
            run_cyclic_case(2u, 1u, 3u, g2_r1, {444u, 555u}, false);
            // Candidate B v3: g = 13..18 all stay on cyclic_verify_exchange across 3 ranks.
            for (uint32_t g : {13u, 14u, 15u, 16u, 17u, 18u}) {
                std::vector<RowDec> all_acc(g);
                std::vector<uint32_t> want_all(g);
                for (uint32_t j = 0; j < g; ++j) {
                    all_acc[j] = {1000u + j, j + 1u < g ? 1u : 0u};
                    want_all[j] = 1000u + j;
                }
                run_cyclic_case(g, 0u, g, all_acc, want_all, false);
                std::vector<RowDec> all_cont = all_acc;
                all_cont[g - 1u].flags = 1u;
                run_cyclic_case(g, 1u, g + 1u, all_cont, want_all, false);
                // Reject at row 12 (rank 0 for r0=0) to confirm high-row rejection stops cleanly.
                std::vector<RowDec> rej12 = all_acc;
                rej12[12u].flags = 0u;
                std::vector<uint32_t> want_rej(want_all.begin(), want_all.begin() + 13u);
                run_cyclic_case(g, 0u, g, rej12, want_rej, g > 13u);
            }
        }
    }
}
