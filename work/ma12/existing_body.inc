static void existing_unordered_checks() {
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

}
