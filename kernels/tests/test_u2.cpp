#include "v6_moe.hpp"
#include "../hip/packed.hpp"
#include "../hip/grouped.hpp"
#include <algorithm>

static void parity() {
    // A matrix spans two directory pages, including a partial last page.
    v6::Moe f(3, 160, 256);
    for (unsigned lut : {0x79787776u, 0x797b7a76u}) {
        vector<float> got;
        for (unsigned r = 0; r < f.m; ++r) {
            vector<hm_bf16> x(f.x.begin() + r * f.k, f.x.begin() + (r + 1) * f.k);
            vector<float> y(f.k);
            for (unsigned id = 0; id < 6; ++id) {
                v6::Matrix w[3];
                for (unsigned j = 0; j < 3; ++j) {
                    const auto &raw = f.w[id][j];
                    ref::Scales packed(raw.scales, lut);
                    bool patches = packed.values.size() > 1;
                    if (patches != (lut == 0x797b7a76u)) fail("wrong exception fixture");
                    hm_weights_u2 view{raw.data.data(), {packed.codes.data(), lut,
                        patches ? packed.pages.data() : nullptr,
                        patches ? packed.index.data() : nullptr,
                        patches ? packed.values.data() : nullptr}};
                    if (!hm::valid_u2(view)) fail("valid U2 matrix rejected");
                    w[j].data.assign(view.data, view.data + raw.data.size());
                    for (unsigned i = 0; i < raw.scales.size(); ++i)
                        w[j].scales.push_back(hm::scale2(view.scales, i));
                    Errors{}.exact(w[j].scales, raw.scales);
                }
                ref::expert(x, w[0], w[1], w[2], f.h, false, f.route(r, id), y);
            }
            auto &shared = f.w[6];
            ref::expert(x, shared[0], shared[1], shared[2], f.h, true, 1.f, y);
            got.insert(got.end(), y.begin(), y.end());
        }
        Errors{}.exact(got, f.expected);
    }
}

static void arguments() {
    alignas(16) uint8_t bytes[32]{};
    uint32_t word = 0;
    hm_exceptions entry{};
    for (unsigned flags = 0; flags < 8; ++flags) {
        hm_weights_u2 w{bytes, {&word, 0, flags & 1 ? &word : nullptr,
                              flags & 2 ? &entry : nullptr, flags & 4 ? bytes : nullptr}};
        if (hm::valid_u2(w) != (!flags || flags == 7)) fail("incomplete HMU2 directory");
        ++w.data;
        if (hm::valid_u2(w)) fail("misaligned MXFP4 data");
        w.data = bytes;
        w.scales.codes = nullptr;
        if (hm::valid_u2(w)) fail("missing HMU2 words");
    }
    alignas(16) hm_bf16 x[32]{};
    hm_expert shared[7]{};
    unsigned error = 0, ids[6]{}, offsets[7]{};
    float weights[6]{}, y[32]{};
    hm_context c{nullptr, &error};
    auto count = std::max(hm_moe_grouped_scratch_bytes(1, 32, 32, 6),
                          hm_moe_decode_dedup_scratch_bytes(1, 32, 32, 6, 6));
    vector<uint8_t> scratch(count);
    hm_moe p{x, shared, ids, weights, scratch.data(), y, 1, 32, 32, 6, 1};
    hm_moe_grouped g{x, shared, offsets, ids, weights, scratch.data(), count, y, 1, 32, 32, 6};
    hm_moe_dedup d{x, shared, nullptr, nullptr, nullptr, ids, weights, scratch.data(),
                   count, y, 1, 32, 32, 6, 6};
    for (unsigned offset : {0, 1}) {
        auto *routed = offset ? reinterpret_cast<const hm_expert_u2 *>(bytes + offset) : nullptr;
        if (hm_moe_persistent_fast_u2(c, {p, routed}, 1) != HM_INVALID_ARGUMENT ||
            hm_moe_grouped_prefill_u2(c, {g, routed}) != HM_INVALID_ARGUMENT ||
            hm_moe_decode_dedup_u2(c, {d, routed}) != HM_INVALID_ARGUMENT || error)
            fail("invalid HMU2 descriptor queued");
    }
    alignas(16) float logits[16]{}, bias[6]{}, fused_routes[12]{};
    alignas(16) unsigned fused_ids[12]{};
    hm_expert_u2 routed_ok[6]{};
    size_t d2_bytes = hm_moe_decode_dedup_scratch_bytes(2, 32, 32, 6, 6);
    vector<uint8_t> d2_scratch(d2_bytes);
    hm_moe_dedup d2{x, shared, nullptr, nullptr, nullptr, nullptr, nullptr, d2_scratch.data(),
                    d2_bytes, y, 2, 32, 32, 6, 6};
    auto invalid_fused = [&](hm_status_t s) {
        if (s != HM_INVALID_ARGUMENT || error) fail("invalid fused U2 schedule queued");
    };
    invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, bias, fused_ids, fused_routes, {d2, nullptr}, 0));
    invalid_fused(hm_topk6_dedup_schedule_u2(
        c, logits, bias, fused_ids, fused_routes,
        {d2, reinterpret_cast<const hm_expert_u2 *>(bytes + 1)}, 0));
    invalid_fused(hm_topk6_dedup_schedule_u2(c, nullptr, bias, fused_ids, fused_routes, {d2, routed_ok}, 0));
    invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, nullptr, fused_ids, fused_routes, {d2, routed_ok}, 0));
    invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, bias, nullptr, fused_routes, {d2, routed_ok}, 0));
    invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, bias, fused_ids, nullptr, {d2, routed_ok}, 0));
    invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, bias, fused_ids, fused_routes, {d2, routed_ok}, 2));
    for (unsigned m : {1u, 9u}) {
        auto dm = d2;
        dm.m = m;
        invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, bias, fused_ids, fused_routes, {dm, routed_ok}, 0));
    }
    auto d_topk = d2;
    d_topk.topk = 3;
    invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, bias, fused_ids, fused_routes, {d_topk, routed_ok}, 0));
    auto d_short = d2;
    d_short.scratch_bytes--;
    invalid_fused(hm_topk6_dedup_schedule_u2(c, logits, bias, fused_ids, fused_routes, {d_short, routed_ok}, 0));
}

static void fused_schedule_parity() {
    // Verify fused topk=6 routing + deduplicated schedule + U2 scale decode matches raw bit-for-bit.
    for (unsigned m : {2u, 6u, 7u, 8u}) {
        v6::Moe f(m, 64, 96);
        vector<float> logits(m * 6), bias(6);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned e = 0; e < 6; ++e) {
                logits[r * 6 + e] = float(int((r * 7 + e * 3) % 11) - 5) * 0.5f;
                bias[e] = float((e % 3)) * 0.25f;
            }
        vector<unsigned> ids(m * 6);
        vector<float> routes(m * 6);
        for (unsigned r = 0; r < m; ++r)
            ref::route(logits.data() + r * 6, bias.data(), 6, ids.data() + r * 6, routes.data() + r * 6);
        vector<unsigned> order(m);
        for (unsigned r = 0; r < m; ++r) {
            order[r] = hm::expert_order(ids.data() + r * 6, 6);
            if (order[r] == UINT32_MAX) fail("fused U2 route order invalid");
        }
        vector<hm::ExpertJobs<16>> active;
        for (unsigned j = 0; j < m * 6; ++j)
            if (hm::first_job(ids.data(), j)) {
                hm::ExpertJobs<16> jobs{};
                hm::collect_jobs(jobs, ids.data(), m * 6, j);
                active.push_back(jobs);
            }
        for (unsigned lut : {0x79787776u, 0x797b7a76u}) {
            vector<float> raw_y(m * f.k), u2_y(m * f.k);
            // Reference per-row raw evaluation in ascending expert ID order, shared last.
            for (unsigned r = 0; r < m; ++r) {
                vector<hm_bf16> row_x(f.x.begin() + r * f.k, f.x.begin() + (r + 1) * f.k);
                vector<float> acc(f.k);
                unsigned ord = order[r];
                for (unsigned s = 0; s < 6; ++s, ord >>= 3) {
                    unsigned slot = ord & 7;
                    unsigned id = ids[r * 6 + slot];
                    ref::expert(row_x, f.w[id][0], f.w[id][1], f.w[id][2], f.h, false,
                                routes[r * 6 + slot], acc);
                }
                ref::expert(row_x, f.w[6][0], f.w[6][1], f.w[6][2], f.h, true, 1.f, acc);
                std::copy(acc.begin(), acc.end(), raw_y.begin() + r * f.k);
            }
            // Deduplicated schedule evaluation using U2-unpacked weights + partial reduction.
            vector<vector<float>> partial(m * 7, vector<float>(f.k));
            for (const auto &list : active) {
                v6::Matrix w[3];
                for (unsigned j = 0; j < 3; ++j) {
                    const auto &raw = f.w[list.id][j];
                    ref::Scales packed(raw.scales, lut);
                    bool patches = packed.values.size() > 1;
                    hm_weights_u2 view{raw.data.data(), {packed.codes.data(), lut,
                        patches ? packed.pages.data() : nullptr,
                        patches ? packed.index.data() : nullptr,
                        patches ? packed.values.data() : nullptr}};
                    if (!hm::valid_u2(view)) fail("invalid U2 view in fused schedule");
                    w[j].data = raw.data;
                    for (size_t i = 0; i < raw.scales.size(); ++i)
                        w[j].scales.push_back(hm::scale2(view.scales, i));
                }
                for (unsigned idx = 0; idx < list.count; ++idx) {
                    unsigned job = list.jobs[idx], r = job / 6;
                    vector<hm_bf16> row_x(f.x.begin() + r * f.k, f.x.begin() + (r + 1) * f.k);
                    ref::expert(row_x, w[0], w[1], w[2], f.h, false, routes[job],
                                partial[m + job]);
                }
            }
            for (unsigned r = 0; r < m; ++r) {
                vector<hm_bf16> row_x(f.x.begin() + r * f.k, f.x.begin() + (r + 1) * f.k);
                ref::expert(row_x, f.w[6][0], f.w[6][1], f.w[6][2], f.h, true, 1.f, partial[r]);
                unsigned ord = order[r];
                for (unsigned col = 0; col < f.k; ++col) {
                    float sum = 0.f;
                    unsigned o = ord;
                    for (unsigned s = 0; s < 6; ++s, o >>= 3)
                        sum += partial[m + r * 6 + (o & 7)][col];
                    u2_y[r * f.k + col] = sum + partial[r][col];
                }
            }
            Errors{}.exact(u2_y, raw_y);
        }
    }
}

int main() {
    arguments();
    parity();
    fused_schedule_parity();
}
