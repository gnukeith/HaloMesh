#include "oracle.hpp"
#include "bench_check.hpp"
#include "../hip/packed.hpp"

int main() {
    Errors check;
    // All-one matrices clamp both branches at 10. The routed activation
    // rounds to 25 then E4M3 ties to 24, while the shared one rounds to 96.
    struct Matrix {
        vector<uint8_t> data, scales;
    };
    Matrix routed{vector<uint8_t>(512, 0x22), vector<uint8_t>(32, 127)};
    Matrix shared{vector<uint8_t>(1024, 0x38), {127}};
    vector<hm_bf16> ones(32, ref::bf(1));
    vector<float> result(32);
    for (int i = 0; i < 6; i++) ref::expert(ones, routed, routed, routed, 32, false, .25f, result);
    ref::expert(ones, shared, shared, shared, 32, true, 1, result);
    check.exact(result, vector<float>(32, 32 * (6 * 24 + 96)));
    vector<hm_bf16> words(65536);
    std::iota(words.begin(), words.end(), 0);
    ref::Zip z(words);
    hm_zip3 zip{z.sm.data(), z.planes.data(), z.prefix.data(), z.escape.data(), 120};
    for (unsigned i = 0; i < words.size(); i++) check.compare(hm::unzip(zip, i), words[i]);
    vector<uint8_t> scales(256);
    std::iota(scales.begin(), scales.end(), 0);
    ref::Scales s(scales);
    hm_scales2 lut{s.codes.data(), s.lut, s.pages.data(), s.index.data(), s.values.data()};
    for (unsigned i = 0; i < 256; i++) check.compare(hm::scale2(lut, i), i);
    for (unsigned x = 0; x < 65536; x++) {
        unsigned u = hm::index_bytes(x);
        for (unsigned j = 0; j < 4; j++)
            check.compare(int8_t(u >> (j * 8)), 2 * ref::e2(x >> (j * 4)));
    }
    vector<float> a(32 * 64), b(32 * 32);
    for (unsigned i = 0; i < a.size(); i++) a[i] = float(int(i % 31) - 15) * 0x1p-9f;
    for (unsigned i = 0; i < b.size(); i++) b[i] = float(int(i % 27) - 13) * 0x1p-6f;
    vector<uint8_t> w(32 * 64), scale{121, 122};
    for (unsigned i = 0; i < w.size(); i++) w[i] = i % 127;
    unsigned pages[] = {0, 32};
    vector<hm_exceptions> ex(64);
    ex[0].mask = 0x80000001;
    for (unsigned i = 1; i < 64; i++) ex[i].base = 2;
    hm_bf16 patch[] = {0x8000, 0x3f82, 0};
    auto want = ref::merge(w, scale, a, b, 64);
    want[0] = patch[0];
    want[31] = patch[1];
    hm_mode_a mode{{w.data(), scale.data()}, a.data(), b.data(), pages, ex.data(), patch, 32, 1.f, 2, 64, 3};
    for (unsigned i = 0; i < w.size(); i++)
        check.compare(hm::merged(mode, i / 64, i % 64, 64), want[i]);

    auto invalid = [&](hm_mode_a bad) {
        if (hm::valid_mode(bad, 32, 64)) fail("accepted malformed Mode A");
    };
    auto bad = mode;
    bad.rank = 31;
    invalid(bad);
    bad = mode;
    bad.scale = 2;
    invalid(bad);
    bad = mode;
    bad.page_count = 1;
    invalid(bad);
    auto bad_patch = [&] {
        if (hm::merged(mode, 0, 0, 64) != 0x7fc0) fail("unchecked patch offset");
    };
    pages[0] = UINT32_MAX;
    bad_patch();
    pages[0] = 0;
    ex[0].base = UINT32_MAX;
    bad_patch();
    ex[0].base = 0;
    mode.value_count = 2;
    bad_patch();
    mode.value_count = 3;
    ex[0].mask = UINT32_MAX;
    bad_patch();

    for (unsigned layer : {0, 1, 2, 20, 39})
        for (int j = 0; j < 32; j++)
            check.compare(hm::frequency(layer, j), ref::frequency(layer, j), 0, 2.e-7f);
    check.compare(hm::pool(1, 3, 1000, 1000), 2);
    check.compare(hm::pool(-4, 7, -1000, 0), 7);
    vector<float> kv(1024, 1), gates(1024);
    std::fill_n(kv.begin(), 512, 3.f);
    vector<hm_bf16> norm(512, ref::bf(1));
    check.exact(ref::compress(kv, gates, norm), norm);
    // Equal gates pool these two identical rows exactly. Serial FP32 addition
    // loses enough of the 511 small squares to cross a BF16 midpoint.
    constexpr float large = -0x1.dcp-1f, small = 0x1.12p-5f, gain = 0x1.dp-6f;
    std::fill(kv.begin(), kv.end(), small);
    kv[0] = kv[512] = large;
    norm[0] = ref::bf(gain);
    float mean = (large * large + 511 * small * small) / 512;
    auto expected = ref::bf(large * (1.f / std::sqrt(mean + 1.e-6f)) * gain);
    check.compare(ref::expand(ref::compress(kv, gates, norm)[0]), ref::expand(expected));

    vector<uint8_t> q(32 * 68, 0x77), key(68, 0xff);
    for (int i = 0; i < 32; i++) std::fill_n(q.data() + 68 * i + 64, 4, 127);
    std::fill_n(key.data() + 64, 4, 127);
    vector<float> weights(32, 1);
    check.compare(ref::index(q.data(), key.data(), weights.data()), 0);
    std::fill_n(key.begin(), 64, 0x77);
    check.compare(ref::index(q.data(), key.data(), weights.data()), 32 * 128 * 36);
    vector<float> logits(2048 * 8 + 1, 1);
    logits.back() = -2;
    auto keep = ref::blocks(logits, logits.size());
    check.compare(keep.back(), 1);
    check.compare(keep[2047], 0);
    check.compare(ref::best(logits, 512).back(), 511);

    vector<hm_bf16> query(512), cache(1024, ref::bf(1));
    std::fill_n(cache.begin() + 512, 512, ref::bf(-1));
    vector<int> ids(65, -1);
    ids.front() = 1;
    ids.back() = 0;
    unsigned pos = 0;
    uint16_t tree = 1;
    float sink = 0;
    hm_attention p{
        query.data(), cache.data(), ids.data(), &pos, &sink, &tree, nullptr, 1, 1, 2, 65, 2, 0, {}, nullptr, 0};
    auto out = ref::attention(p);
    check.compare(ref::e4(out[0]) * ref::power(out[512]), .5f);
    tree = 0;
    check.compare(ref::attention(p)[0], 0);
    tree = 3;
    check.compare(ref::attention(p)[0], 0);
    tree = 1;
    query[0] = ref::bf(-1.e35f);
    sink = -1.e36f;
    auto negative = ref::attention(p);
    check.compare(ref::e4(negative[0]) * ref::power(negative[512]), 1);
    sink = 1.e36f;
    check.compare(ref::attention(p)[0], 0);
}
