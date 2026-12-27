#include "v6_moe.hpp"
#include "../hip/packed.hpp"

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

static void exceptions() {
    for (unsigned s = 0; s <= 255; ++s) {
        uint32_t word = 0xe4e4e4e4, page = 0;
        hm_exceptions mask{0x80000001u, 0};
        uint8_t values[] = {uint8_t(s), 254, 0};
        hm_scales2 plain{&word, 0x7c7b7a00u | s, nullptr, nullptr, nullptr};
        if (hm::plain_scales(plain) != (s >= 2 && s <= 252)) fail("U2 scale dispatch");
        for (unsigned i = 0; i < 16; ++i)
            if (hm::unpack_scale2<false>(plain, i, word) != hm::scale2(plain, i))
                fail("unpatched U2 code mismatch");
        hm_scales2 patched{&word, 0x79787776u, &page, &mask, values};
        if (hm::plain_scales(patched) || hm::unpack_scale2(patched, 0, word) != s ||
            hm::unpack_scale2(patched, 31, word) != 254 || hm::unpack_scale2(patched, 1, word) != 119)
            fail("U2 exception lookup");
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
}

int main() {
    exceptions();
    arguments();
    parity();
}
