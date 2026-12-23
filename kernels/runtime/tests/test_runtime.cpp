#include "runtime_internal.hpp"

#include <algorithm>
#include <hip/hip_runtime.h>
#include <filesystem>
#include <span>
#include <optional>
#include <openssl/sha.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace hmrt;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static_assert(sizeof(hm_step_batch_t) == 3576, "step batch size");
static_assert(sizeof(hm_runtime_link_cfg_t) == 40, "link cfg size");
static_assert(sizeof(hm_runtime_fabric_config_t) == 136, "fabric config size");
static_assert(offsetof(hm_runtime_fabric_config_t, links) == 24, "fabric links offset");
static_assert(offsetof(hm_runtime_fabric_config_t, engram_hot_bytes) == 128, "fabric hot offset");
static_assert(sizeof(hm_runtime_image_t) == 32, "image size");
static_assert(sizeof(hm_runtime_sample_params_t) == 40, "sample size");
static_assert(offsetof(hm_runtime_sample_params_t, seed) == 16, "seed offset");
static_assert(offsetof(hm_runtime_sample_params_t, flags) == 32, "flags offset");

static std::vector<uint32_t> encode(Engine &e, const char *text, bool *ok = nullptr) {
    std::vector<uint32_t> ids(512);
    hm_tokenize_req_t req{};
    req.text = reinterpret_cast<const uint8_t *>(text);
    req.text_len = uint32_t(std::strlen(text));
    req.out_ids = ids.data();
    req.out_cap = uint32_t(ids.size());
    hm_tokenize_out_t out{};
    hm_engine_status_t st = tokenizer_encode(e, req, &out);
    if (ok) *ok = st == HM_ENGINE_OK;
    if (st != HM_ENGINE_OK) return {};
    ids.resize(out.out_len);
    return ids;
}

static std::string decode_all(Engine &e, const std::vector<uint32_t> &ids) {
    std::string s;
    for (uint32_t id : ids) s += tokenizer_decode_id(e, id, nullptr);
    return s;
}

static void test_tokenizer() {
    const char *tok_path = std::getenv("HALOMESH_TEST_TOKENIZER_PATH");
    if (!tok_path || !*tok_path) {
        std::fprintf(stderr, "note: skipping tokenizer fixture test (HALOMESH_TEST_TOKENIZER_PATH unset)\n");
        return;
    }
    Engine e;
    CHECK(tokenizer_load(e, tok_path) == HM_ENGINE_OK);
    auto ids = encode(e, "hello world");
    CHECK(ids.size() == 2 && ids[0] == 33310 && ids[1] == 2058);
    CHECK(decode_all(e, ids) == "hello world");
    auto punct = encode(e, "Hello, world!");
    CHECK(punct.size() == 4 && punct[0] == 19923 && punct[1] == 14 && punct[2] == 2058 &&
          punct[3] == 3);
    auto fox = encode(e, "The quick brown fox");
    CHECK(fox.size() == 4 && fox[0] == 671 && fox[1] == 4787 && fox[2] == 13769 &&
          fox[3] == 46012);
    auto a = encode(e, "a");
    CHECK(a.size() == 1 && a[0] == 67);
    auto quick = encode(e, "The quick brown fox jumps over the lazy dog 1234567890.");
    CHECK(!quick.empty());
    CHECK(decode_all(e, quick) == "The quick brown fox jumps over the lazy dog 1234567890.");
    const char *zh = "你好，世界";
    auto z = encode(e, zh);
    CHECK(!z.empty());
    CHECK(decode_all(e, z) == zh);
    auto bos = encode(e, "<\xEF\xBD\x9C" "begin\xE2\x96\x81of\xE2\x96\x81sentence"
                       "\xEF\xBD\x9C>");
    CHECK(bos.size() == 1 && bos[0] == 0);
    auto eos = encode(e, "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence"
                       "\xEF\xBD\x9C>");
    CHECK(eos.size() == 1 && eos[0] == 1);
    /* Capacity failure reports the required size and truncates. */
    uint32_t tiny[2] = {0, 0};
    hm_tokenize_req_t req{};
    req.text = reinterpret_cast<const uint8_t *>("hello world");
    req.text_len = 11;
    req.out_ids = tiny;
    req.out_cap = 1;
    hm_tokenize_out_t out{};
    CHECK(tokenizer_encode(e, req, &out) == HM_ENGINE_E_CAPACITY);
    CHECK(out.truncated == 1 && out.out_len == ids.size());
    CHECK(tokenizer_encode(e, req, &out) == HM_ENGINE_E_CAPACITY);
    /* Incremental detokenizer emits UTF-8 even across split bytes. */
    SeqState seq;
    std::string piece;
    tokenizer_text(e, seq, 67, &piece);
    CHECK(piece == "a");
    const char *last = "a9\U0010ffff!"; // Beyond the last range of every Unicode category.
    piece.clear();
    for (auto id : encode(e, last)) tokenizer_text(e, seq, id, &piece);
    CHECK(piece == last && seq.pending_utf8.empty());
    tokenizer_free(e);
}

static void test_abi_fail_closed() {
    hm_engine_config_t cfg{};
    cfg.abi_version = 1;
    cfg.rank = 0;
    cfg.world_size = 3;
    cfg.kv_pool_bytes = HM_KV_PAGE_BYTES;
    hm_engine_t *eng = nullptr;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_E_ABI);
    cfg.abi_version = HM_ENGINE_ABI_VERSION;
    cfg.world_size = 2;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_E_ABI);
    cfg.world_size = 3;
    cfg.kv_pool_bytes = 10;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_E_INVALID);
    cfg.kv_pool_bytes = HM_KV_PAGE_BYTES;
    CHECK(hm_engine_create(&cfg, &eng) == HM_ENGINE_OK);
    CHECK(eng != nullptr);
    hm_tokenize_req_t treq{};
    treq.text = reinterpret_cast<const uint8_t *>("x");
    treq.text_len = 1;
    hm_tokenize_out_t tout{};
    CHECK(hm_engine_tokenize(eng, &treq, &tout) == HM_ENGINE_E_TOKENIZER);
    hm_load_shards_req_t lreq{};
    hm_load_shards_out_t lout{};
    CHECK(hm_engine_load_shards(eng, &lreq, &lout) == HM_ENGINE_E_INVALID);
    hm_step_batch_t batch{};
    CHECK(hm_engine_step_batch(eng, &batch, nullptr, nullptr) == HM_ENGINE_E_RDMA);
    hm_engine_destroy(eng);
}

static void test_math() {
    CHECK(std::fabs(sqrtsoftplus(0.f) - std::sqrt(std::log(2.f))) < 1e-6f);
    CHECK(std::fabs(sqrtsoftplus(30.f) - std::sqrt(30.f)) < 1e-6f);
    float logits[6] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
    float bias[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t ids[3] = {};
    float weights[3] = {};
    route_topk_ref(logits, bias, 6, 3, ids, weights);
    CHECK(ids[0] == 5 && ids[1] == 4 && ids[2] == 3);
    float raw[3];
    for (int i = 0; i < 3; ++i) raw[i] = sqrtsoftplus(logits[ids[i]]);
    float sum = raw[0] + raw[1] + raw[2] + 1e-20f;
    for (int i = 0; i < 3; ++i)
        CHECK(std::fabs(weights[i] - 1.5f * raw[i] / sum) < 2e-6f);
    float flat[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t tie_ids[2] = {};
    float tie_w[2] = {};
    route_topk_ref(flat, flat, 4, 2, tie_ids, tie_w);
    CHECK(tie_ids[0] == 0 && tie_ids[1] == 1);
    CHECK(std::fabs(tie_w[0] + tie_w[1] - 1.5f) < 1e-5f);
    /* YaRN frequencies: layer 0/1 theta 10000, layers >=2 theta 160000 + ramp. */
    CHECK(yarn_frequency(0, 0) == 1.f);
    CHECK(yarn_frequency(2, 0) == 1.f);
    float f2 = float(1.0 / std::pow(160000.f, 15.f / 32.f));
    CHECK(std::fabs(yarn_frequency(2, 15) - f2) < 1e-6f);
    float f20 = float(1.0 / std::pow(160000.f, 20.f / 32.f));
    float blended = f20 * 0.5f + (f20 / 16.f) * 0.5f;
    CHECK(std::fabs(yarn_frequency(2, 20) - blended) < 1e-6f);
    CHECK(std::fabs(yarn_frequency(2, 31) - float(1.0 / std::pow(160000.f, 31.f / 32.f)) / 16.f) <
          1e-8f);
    float co[32], si[32];
    rope_freq_batch(0, 0, co, si);
    for (int i = 0; i < 32; ++i) CHECK(std::fabs(co[i] - 1.f) < 1e-6f && std::fabs(si[i]) < 1e-6f);
    /* Engram 4-gram hashing and DEAD blocking. */
    uint64_t primes[24], offsets[24];
    engram_primes_offsets(0, primes, offsets);
    int64_t toks[4] = {1, 2, 3, 4};
    uint32_t rows[24] = {};
    engram_hash_row(0, toks, rows);
    for (int col = 0; col < 24; ++col)
        CHECK(rows[col] >= offsets[col] && rows[col] < offsets[col] + primes[col]);
    int64_t dead[4] = {-1, 2, 3, 4};
    uint32_t rows_dead[24] = {};
    engram_hash_row(0, dead, rows_dead);
    int64_t pad[4] = {2, 2, 2, 2};
    uint32_t rows_pad[24] = {};
    engram_hash_row(0, pad, rows_pad);
    for (int col = 0; col < 24; ++col) CHECK(rows_dead[col] == rows_pad[col]);
    /* Vision grid sizing from image_processor.py. */
    int lh = 0, lw = 0, vh = 0, vw = 0;
    CHECK(plan_image_grid(1920, 1080, &lh, &lw, &vh, &vw) == 968);
    CHECK((vh + 2) / 3 == lh && (vw + 2) / 3 == lw);
    CHECK(plan_image_grid(1280, 720, &lh, &lw, &vh, &vw) == 578);
    CHECK(plan_image_grid(1024, 701, &lh, &lw, &vh, &vw) == 444);
}

static void test_sampling() {
    float logits[4] = {1.f, 2.f, 2.f, 0.f};
    Rng rng(1);
    uint32_t tok = 0;
    CHECK(sample_logits(logits, 4, 0.f, 0, 1.f, rng, &tok) == 1 && tok == 1);
    CHECK(sample_logits(logits, 4, 1.f, 1, 1.f, rng, &tok) == 1);
    uint32_t picks[20000];
    float uniform_l[2] = {0.f, 0.f};
    Rng srng(1234567);
    int counts[2] = {0, 0};
    for (int i = 0; i < 20000; ++i) {
        picks[i] = sample_logits(uniform_l, 2, 1.f, 0, 1.f, srng);
        CHECK(picks[i] < 2);
        counts[picks[i]]++;
    }
    CHECK(counts[0] > 9300 && counts[0] < 10700);
    Rng a(99), b(99);
    for (int i = 0; i < 64; ++i)
        CHECK(sample_logits(logits, 4, 1.f, 0, 1.f, a) == sample_logits(logits, 4, 1.f, 0, 1.f, b));
    /* top_p keeps only the dominant token when probability mass exceeds p. */
    Rng trng(5);
    for (int i = 0; i < 64; ++i) CHECK(sample_logits(logits, 4, 1.f, 0, 0.1f, trng) == 1);

    /* Exact parity of hot-set build_distribution & sample_logits vs brute-force full sort. */
    auto ref_dist = [](const float *l, int n, float temp, uint32_t top_k, float top_p,
                       std::vector<double> &out) {
        out.assign(size_t(n), 0.0);
        double inv_t = 1.0 / double(std::max(temp, 1e-5f));
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[size_t(i)] = i;
        std::sort(order.begin(), order.end(), [&](int x, int y) {
            double kx = double(l[x]) * inv_t, ky = double(l[y]) * inv_t;
            return kx != ky ? kx > ky : x < y;
        });
        int keep = (top_k > 0 && int(top_k) < n) ? int(top_k) : n;
        double maxv = double(l[order[0]]) * inv_t;
        if (top_p > 0.f && top_p < 1.f) {
            double s = 0.0;
            std::vector<double> e(static_cast<size_t>(keep));
            for (int i = 0; i < keep; ++i) s += (e[size_t(i)] = std::exp(double(l[order[size_t(i)]]) * inv_t - maxv));
            double cum = 0.0, need = double(top_p) * s;
            for (int i = 0; i < keep; ++i) {
                cum += e[size_t(i)];
                if (cum >= need) { keep = i + 1; break; }
            }
        }
        double s = 0.0;
        for (int i = 0; i < keep; ++i) {
            double w = std::exp(double(l[order[size_t(i)]]) * inv_t - maxv);
            out[size_t(order[size_t(i)])] = w;
            s += w;
        }
        for (double &p : out) p /= s;
    };
    const int nv = 129280;
    std::vector<float> peaked(size_t(nv), -35.f), flat(size_t(nv), 0.f);
    Rng gen(424242);
    for (int i = 0; i < nv; ++i) peaked[size_t(i)] = -25.f + float(gen.uniform01() * 10.0);
    /* Inject realistic top cluster + ties + boundary entries near maxv - 18. */
    peaked[17] = 14.2f; peaked[9001] = 13.8f; peaked[42] = 13.8f;
    peaked[55555] = 12.1f; peaked[120000] = 11.4f; peaked[7] = 3.4f;
    for (int i = 0; i < nv; ++i) flat[size_t(i)] = float(gen.uniform01() * 0.05);
    std::vector<double> got, ref;
    for (const auto &vec : {peaked, flat}) {
        for (auto cfg : std::initializer_list<std::tuple<float, uint32_t, float>>{
                 {0.6f, 0u, 0.95f}, {0.6f, 40u, 0.95f}, {0.6f, 5u, 1.0f}, {0.8f, 0u, 1.0f}}) {
            float t = std::get<0>(cfg), tp = std::get<2>(cfg);
            uint32_t tk = std::get<1>(cfg);
            build_distribution(vec.data(), nv, t, tk, tp, got);
            ref_dist(vec.data(), nv, t, tk, tp, ref);
            double max_diff = 0.0;
            for (int i = 0; i < nv; ++i) max_diff = std::max(max_diff, std::fabs(got[size_t(i)] - ref[size_t(i)]));
            CHECK(max_diff < 1e-12);
            /* Verify sample_logits stays strictly inside the exact ref support. */
            Rng sr(777 + tk);
            for (int k = 0; k < 8; ++k) {
                uint32_t pick = sample_logits(vec.data(), nv, t, tk, tp, sr);
                CHECK(pick < uint32_t(nv) && ref[pick] > 0.0);
            }
        }
    }
}

static void test_index_parse() {
    /* Synthetic V2 .hmidx with one replicated dense tensor. */
    std::string strings;
    auto add_str = [&](const char *s, uint32_t *off, uint32_t *len) {
        *off = uint32_t(strings.size());
        *len = uint32_t(std::strlen(s));
        strings.append(s);
        strings.push_back('\0');
    };
    hm_hmidx_section_t sec{};
    sec.section = HM_HMIDX_SECTION_TEXT;
    uint32_t so = 0, sl = 0;
    add_str("rank0.text.bin", &so, &sl);
    sec.name_offset = so;
    sec.name_len = sl;
    sec.size = 5120 * 2;
    hm_hmidx_tensor_t ten{};
    uint32_t no = 0, nl = 0, fo = 0, fl = 0;
    add_str("norm.weight", &no, &nl);
    add_str("rank0.text.bin", &fo, &fl);
    ten.name_offset = no;
    ten.name_len = nl;
    ten.source_file_offset = fo;
    ten.source_file_len = fl;
    ten.tensor_id = 0;
    ten.layer = UINT32_MAX;
    ten.expert = UINT32_MAX;
    ten.section = 0;
    ten.storage = HM_HMIDX_STORAGE_RAW;
    ten.dtype = HM_HMIDX_DTYPE_BF16;
    ten.axis = HM_HMIDX_AXIS_FULL;
    ten.flags = HM_HMIDX_FLAG_REPLICATED;
    ten.logical_length = 5120 * 2;
    ten.stored_length = 5120 * 2;
    hm_hmidx_header_t h{};
    std::memcpy(h.magic, HM_HMIDX_MAGIC, 4);
    h.version = HM_HMIDX_VERSION;
    h.engine_abi = HM_HMIDX_ENGINE_ABI_VERSION;
    h.rank = 0;
    h.world_size = 3;
    h.digest_alg = HM_HMIDX_DIGEST_SHA256;
    h.section_count = 1;
    h.tensor_count = 1;
    h.section_offset = sizeof(h);
    h.string_offset = sizeof(h) + sizeof(sec) + sizeof(ten);
    h.string_bytes = strings.size();
    h.file_bytes = h.string_offset + h.string_bytes;
    std::string path = "/tmp/halomesh_runtime_test_" + std::to_string(getpid()) + ".hmidx";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(&h), sizeof(h));
        out.write(reinterpret_cast<const char *>(&sec), sizeof(sec));
        out.write(reinterpret_cast<const char *>(&ten), sizeof(ten));
        out.write(strings.data(), std::streamsize(strings.size()));
    }
    IndexFile idx;
    CHECK(parse_index_file(path.c_str(), 0, &idx) == HM_ENGINE_OK);
    CHECK(idx.binary && idx.tensors.size() == 1);
    CHECK(idx.tensors[0].name == "norm.weight");
    CHECK(idx.tensors[0].local_rows == 5120 && idx.tensors[0].local_cols == 1);
    CHECK(idx.tensors[0].logical_len == 10240);
    CHECK(idx.section_sizes[0] == 10240);
    {
        std::ofstream out(path);
        out << R"({
          "rank": 0, "world_size": 3, "sections": {"text": {"size": "400000000"}},
          "tensors": [{"name": "head.weight", "dtype": "BF16", "axis": "row",
             "destination": {"section": "text", "offset": 0, "length": 400000000,
                             "storage": "zipserv3b_bf16", "logical_length": 441384960}}]
        })";
    }
    CHECK(parse_index_file(path.c_str(), 0, &idx) == HM_ENGINE_OK);
    CHECK(!idx.binary && idx.tensors.size() == 1);
    CHECK(idx.tensors[0].storage == HM_HMIDX_STORAGE_ZIPSERV3B &&
          idx.tensors[0].logical_len == 43104ull*5120*2 && idx.tensors[0].stored_len == 400000000);
    std::remove(path.c_str());
    /* Corrupt header fails closed. */
    CHECK(parse_index_file("/tmp/definitely_missing_halomesh_index", 0, &idx) == HM_ENGINE_E_LOAD);
    /* Real V1 rank manifest. */
    const char *mdir = std::getenv("HALOMESH_TEST_MODEL_DIR");
    if (mdir && *mdir) {
        std::string real = std::string(mdir) + "/rank0.manifest.json";
        std::ifstream test(real);
        CHECK(test.good());
        test.close();
        IndexFile mi;
        CHECK(parse_index_file(real.c_str(), 0, &mi) == HM_ENGINE_OK);
        CHECK(!mi.binary && mi.tensors.size() > 90000);
        CHECK(mi.section_sizes[0] > 100000000000ull);
        CHECK(mi.section_sizes[2] > (300ull << 20));
        bool found_embed = false, found_head = false;
        for (const auto &t : mi.tensors) {
            if (t.name == "embed.weight") {
                found_embed = true;
                CHECK(t.local_rows == 129280 && t.local_cols == 1728);
            } else if (t.name == "head.weight") {
                found_head = true;
                CHECK(t.local_rows == 43104 && t.local_cols == 5120);
            }
        }
        CHECK(found_embed && found_head);
    }
}

static void test_engram_asset() {
    const char *path = std::getenv("HALOMESH_TEST_TOKEN_MAP_PATH");
    std::ifstream in(path ? path : HM_TEST_TOKEN_MAP_PATH, std::ios::binary);
    CHECK(in.good());
    in.seekg(0, std::ios::end);
    CHECK(in.tellg() == 129280 * 4);
}

static std::vector<uint8_t> from_hex(const char *h) {
    std::vector<uint8_t> out;
    auto nib = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return c - 'A' + 10;
    };
    for (size_t i = 0; h[i] && h[i + 1]; i += 2)
        out.push_back(uint8_t((nib(h[i]) << 4) | nib(h[i + 1])));
    return out;
}
static void test_packed_unpack() {
    const char *raw_hex =
        "a54dca182530bb1d6d132cded6237b2ed91e3f721fcb1971174494d6493c9d5c3460be31201e69fe"
        "daa0eee8b9997f5c7c2999fdafe593253cd654af4dfad714";
    auto raw = from_hex(raw_hex);
    const char *u2_hex =
        "484d5532010000004000000000000000d61e253c0000000004000000000000000100000000000000"
        "04000000000000003800000000000000000200000400000c0004000000800300020000000000000000"
        "0000000000000000000000efeffdd700000000dfff7ffc1b000000a54dca1830bb1d6d132cde237b2e"
        "d93f721fcb1971174494499d5c3460be312069fedaa0eee8b9997f5c7c2999fdafe59354af4dfad71400";
    auto u2 = from_hex(u2_hex);
    std::vector<uint8_t> got;
    CHECK(storage_unpack(HM_HMIDX_STORAGE_UE8M0_2BIT, u2.data(), u2.size(), 64, got));
    CHECK(got == raw);
    const char *z3_hex =
        "484d5a330200000020000000000000003b0000000000000001000000000000001c00000000000000"
        "254a253b6dac567b593f9f191794491d343e20e9daeeb97f7c99af13bcd4cd57f7feeffff7fffbfff"
        "7fefbff000000009b316026bc475ce496e288ad78b9c063fcd133b852fbcb4bac5ef42900";
    auto z3 = from_hex(z3_hex);
    hm_zip3 view{};
    CHECK(zip3_view(z3.data(), z3.data(), z3.size(), 64, view));
    CHECK(!zip3_view(z3.data(), z3.data()+1, z3.size(), 64, view));
    for (size_t i : {size_t(4), size_t(8), size_t(16), size_t(24), size_t(32), size_t(84), z3.size()-1}) {
        z3[i] ^= (i == 16 ? 0xc4 : 0xff);
        CHECK(!zip3_view(z3.data(), z3.data(), z3.size(), 64, view));
        CHECK(!storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B, z3.data(), z3.size(), 64, got));
        z3[i] ^= (i == 16 ? 0xc4 : 0xff);
    }
    CHECK(storage_unpack(HM_HMIDX_STORAGE_ZIPSERV3B, z3.data(), z3.size(), 64, got));
    CHECK(got == raw);
    uint8_t digest[32];
    uint8_t dummy_byte = 0; blake3_digest(&dummy_byte, 0, digest);
    static const uint8_t empty_digest[32] = {
        0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9,
        0x49, 0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7, 0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f,
        0x32, 0x62};
    CHECK(std::memcmp(digest, empty_digest, 32) == 0);
}

static void test_dfly_shards() {
    const char *dir = std::getenv("HALOMESH_TEST_DFLY2_DIR");
    if (!dir) return;
    for (uint32_t rank = 0; rank < 3; ++rank) {
        std::string base = std::string(dir) + "/rank" + std::to_string(rank) + ".dfly.";
        IndexFile binary, json;
        CHECK(parse_index_file((base + "hmidx").c_str(), rank, &binary) == HM_ENGINE_OK);
        CHECK(parse_index_file((base + "manifest.json").c_str(), rank, &json) == HM_ENGINE_OK);
        CHECK(binary.tensors.size() == 2392 && json.tensors.size() == binary.tensors.size());
        auto by_name = [](auto &x, auto &y) { return x.name < y.name; };
        std::sort(binary.tensors.begin(), binary.tensors.end(), by_name);
        std::sort(json.tensors.begin(), json.tensors.end(), by_name);
        int fd = open((base + "bin").c_str(), O_RDONLY);
        CHECK(fd >= 0);
        size_t bytes = binary.section_sizes[HM_HMIDX_SECTION_DFLY];
        auto *data = static_cast<uint8_t *>(mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0));
        CHECK(data != MAP_FAILED);
        close(fd);
        ModelWeights w;
        size_t packed = 0, correction = 0;
        for (size_t i = 0; i < binary.tensors.size(); ++i) {
            auto &a = binary.tensors[i], &b = json.tensors[i];
            CHECK(a.name == b.name && a.dtype == b.dtype && a.axis == b.axis);
            CHECK(a.local_rows == b.local_rows && a.local_cols == b.local_cols);
            CHECK(a.row_off == b.row_off && a.col_off == b.col_off && a.storage == b.storage);
            CHECK(a.dest_off == b.dest_off && a.stored_len == b.stored_len &&
                  a.logical_len == b.logical_len && !std::memcmp(a.sha, b.sha, 32));
            TensorRef &ref = w.tensors[a.name];
            ref.ptr = data + a.dest_off;
            if (a.storage == HM_HMIDX_STORAGE_ZIPSERV3B) {
                CHECK(zip3_view(ref.ptr, ref.ptr, a.stored_len, a.logical_len, ref.zip3));
                CHECK(ref.zip3.sign_mantissa == ref.ptr + 40);
                ++packed;
            }
            if (a.name.starts_with("model.hidden_correction.") && a.local_cols == 2*kHidden) {
                ++correction;
                std::vector<uint8_t> decoded;
                if (ref.zip3.sign_mantissa)
                    CHECK(storage_unpack(a.storage, ref.ptr, a.stored_len, a.logical_len, decoded));
                else CHECK(a.storage == HM_HMIDX_STORAGE_RAW);
                const auto *raw = decoded.empty() ? ref.ptr : decoded.data();
                for (unsigned row = 0; row < a.local_rows; ++row) {
                    for (unsigned i = 0; i < 2*kHidden; i += 8) {
                        auto v = ops::correction_weights(reinterpret_cast<const uint16_t *>(ref.ptr),
                                                          ref.zip3, row, i%kHidden, i >= kHidden);
                        CHECK(!std::memcmp(&v, raw + (size_t(row)*a.local_cols+i)*2, sizeof(v)));
                    }
                }
            }
        }
        CHECK(correction == 5);
        CHECK(packed == 36);
        CHECK(bind_dfly(w, rank));
        for (auto &layer : w.dfly->layers) CHECK(layer.experts.size() == 128);
        w.tensors.erase("model.layers.2.ffn.experts.127.w2.scale");
        CHECK(!bind_dfly(w, rank));
        CHECK(munmap(data, bytes) == 0);
    }
}

static bool gpu_tests() {
    auto *flag = std::getenv("HALOMESH_TEST_GPU");
    return flag && std::string_view(flag) == "1";
}

namespace oracle {
using Vec = std::vector<float>;
using View = std::span<const float>;
float B(float x) { return bf16_to_f32(f32_to_bf16(x)); }

Vec norm(View x, View w, bool inner) {
    CHECK(w.size() == x.size());
    float sum = 0;
    for (float v : x) sum += v*v;
    float inv = 1.f / std::sqrt(sum / float(x.size()) + 1e-20f);
    Vec y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        y[i] = B(w[i] * (inner ? x[i]*inv : B(x[i]*inv)));
    return y;
}

Vec matvec(View w, View x) {
    CHECK(w.size() % x.size() == 0);
    Vec out(w.size() / x.size());
    for (auto &v : out) {
        float acc[8] = {};
        for (size_t j = 0; j < x.size(); ++j) acc[j%8] += x[j]*w[j];
        for (float a : acc) v += a;
        v = B(v);
        w = w.subspan(x.size());
    }
    return out;
}

// Emulate the split and resume at the actual lane boundaries, using the golden Z and E.
Vec correction_projection(View w, View input) {
    CHECK(input.size() == 2*kHidden && w.size()%input.size() == 0);
    std::vector<uint16_t> packed(input.size());
    std::transform(input.begin(), input.end(), packed.begin(), f32_to_bf16);
    Vec result(w.size()/input.size());
    for (auto &value : result) {
        float lanes[32][4]{};
        for (unsigned half = 0; half < 2; ++half) {
            for (unsigned col = 0; col < kHidden; col += 8) {
                auto i = half*kHidden + col;
                hm::ZipStrip a, b;
                std::memcpy(&a, packed.data()+i, sizeof(a));
                for (unsigned j = 0; j < 8; ++j) b[j] = f32_to_bf16(w[i+j]);
                hm::dense_accumulate(lanes[(col/8)%32], b, a);
            }
        }
        float sums[32];
        for (unsigned i = 0; i < 32; ++i) {
            auto &a = lanes[i];
            sums[i] = (a[0]+a[1])+(a[2]+a[3]);
        }
        for (unsigned mask = 16; mask; mask >>= 1)
            for (unsigned i = 0; i < mask; ++i) sums[i] += sums[i+mask];
        value = B(sums[0]);
        w = w.subspan(input.size());
    }
    return result;
}

void rotate(std::span<float> row, uint32_t pos, bool inverse) {
    for (int i = 0; i < 32; ++i) {
        float angle = float(pos) * yarn_frequency(28, i) * (inverse ? -1.f : 1.f);
        float c = std::cos(angle), s = std::sin(angle);
        float x = row[448+i*2], y = row[449+i*2];
        row[448+i*2] = B(x*c - y*s);
        row[449+i*2] = B(x*s + y*c);
    }
}

Vec read(View q, View keys, float sink, View bias = {}) {
    size_t rows = keys.size() / kHeadDim;
    Vec scores(rows), result(kHeadDim);
    float peak = sink;
    for (size_t r = 0; r < rows; ++r) {
        float dot = 0;
        for (int i = 0; i < kHeadDim; ++i) dot += q[i]*keys[r*kHeadDim+i];
        scores[r] = dot / std::sqrt(512.f) + (bias.empty() ? 0.f : bias[rows-1-r]);
        peak = std::max(peak, scores[r]);
    }
    float sum = std::exp(sink-peak);
    for (auto &s : scores) sum += (s = std::exp(s-peak));
    for (size_t r = 0; r < rows; ++r)
        for (int i = 0; i < kHeadDim; ++i) result[i] += (scores[r]/sum)*keys[r*kHeadDim+i];
    return result;
}

void compare(View actual, View expected, float tolerance) {
    CHECK(actual.size() == expected.size());
    double diff = 0, norm2 = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        double d = actual[i] - expected[i];
        diff += d*d;
        norm2 += expected[i]*expected[i];
    }
    CHECK(norm2 > 0 && std::sqrt(diff / norm2) <= tolerance);
}

std::string text(const std::filesystem::path &file) {
    std::ifstream in(file);
    CHECK(in.good());
    return std::string(std::istreambuf_iterator<char>(in), {});
}

// Reassemble the original (unsharded) CPU reference weights in stored-axis order.
Vec weight(const std::string &dir, IndexFile (&indices)[3], const std::string &name) {
    Vec result;
    for (int r = 0; r < 3; ++r) {
        auto &ts = indices[r].tensors;
        auto it = std::find_if(ts.begin(), ts.end(), [&](auto &t) { return t.name == "model." + name; });
        CHECK(it != ts.end());
        auto &t = *it;
        std::ifstream shard(dir + "/rank" + std::to_string(r) + ".dfly.bin", std::ios::binary);
        std::vector<uint8_t> raw(t.stored_len), unpacked;
        CHECK(shard.seekg(t.dest_off).read(reinterpret_cast<char *>(raw.data()), raw.size()));
        if (t.storage != HM_HMIDX_STORAGE_RAW) {
            CHECK(storage_unpack(t.storage, raw.data(), t.stored_len, t.logical_len, unpacked));
            raw.swap(unpacked);
        }
        result.resize(size_t(t.glob_rows)*t.glob_cols);
        for (size_t i = 0; i < t.local_rows; ++i)
            for (size_t j = 0; j < t.local_cols; ++j) {
                float &v = result[(t.row_off+i)*t.glob_cols + t.col_off+j];
                auto k = i*t.local_cols+j;
                if (t.dtype == DType::F32) std::memcpy(&v, raw.data()+4*k, 4);
                else {
                    uint16_t b;
                    std::memcpy(&b, raw.data()+2*k, 2);
                    v = bf16_to_f32(b);
                }
            }
        if (t.replicated) break;
    }
    return result;
}

// Replay the packed TP slices through the production launches. Keep the CPU
// inputs fixed at each boundary so an upstream rounding change cannot mask a bad index.
struct DeviceOracle {
    Engine e;
    std::vector<void *> buffers;
    unsigned first = 0, heads = 0;
    ~DeviceOracle() {
        ops::set_ctx(nullptr, nullptr);
        for (void *p : buffers) CHECK(hipFree(p) == hipSuccess);
    }
    template<class T> T *alloc(size_t count) {
        void *p = nullptr;
        CHECK(hipMalloc(&p, count*sizeof(T)) == hipSuccess);
        buffers.push_back(p);
        return static_cast<T *>(p);
    }
    template<class T> T *upload(const std::vector<T> &data) {
        auto *p = alloc<T>(data.size());
        CHECK(hipMemcpy(p, data.data(), data.size()*sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
        return p;
    }
    uint16_t *bf(View x) {
        std::vector<uint16_t> bits(x.size());
        std::transform(x.begin(), x.end(), bits.begin(), f32_to_bf16);
        return upload(bits);
    }
    template<class T> std::vector<T> download(const T *p, size_t count) {
        std::vector<T> out(count);
        CHECK(hipMemcpy(out.data(), p, out.size()*sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
        return out;
    }
    void expect(const uint16_t *ptr, View ref, float tolerance = 0) {
        auto bits = download(ptr,ref.size());
        Vec actual(bits.size());
        std::transform(bits.begin(), bits.end(), actual.begin(), bf16_to_f32);
        if (tolerance == 0) CHECK(std::equal(actual.begin(), actual.end(), ref.begin()));
        else compare(actual, ref, tolerance);
    }
    void setup(const std::string &dir, const IndexFile &index, unsigned rank, View z, View hn,
               View context, View picks, unsigned pos, View local, View scores, View sinks) {
        e.device_error = upload(std::vector<uint32_t>{0});
        ops::set_ctx(nullptr, e.device_error);
        e.w.dfly = std::make_unique<ModelWeights::DflyW>();
        auto &w = *e.w.dfly;
        auto &l = w.correction;
        std::ifstream file(dir+"/rank"+std::to_string(rank)+".dfly.bin", std::ios::binary);
        auto tensor = [&](const std::string &suffix) {
            std::string key = "model.hidden_correction."+suffix;
            auto it = std::find_if(index.tensors.begin(), index.tensors.end(),
                                   [&](const auto &t){ return t.name == key; });
            CHECK(it != index.tensors.end());
            std::vector<uint8_t> bytes(it->stored_len);
            CHECK(file.seekg(it->dest_off).read(reinterpret_cast<char *>(bytes.data()), bytes.size()));
            TensorRef ref{};
            ref.rows = it->local_rows;
            ref.row_off = it->row_off;
            ref.ptr = upload(bytes);
            if (it->storage == HM_HMIDX_STORAGE_ZIPSERV3B)
                CHECK(zip3_view(bytes.data(), ref.ptr, bytes.size(), it->logical_len, ref.zip3));
            else CHECK(it->storage == HM_HMIDX_STORAGE_RAW);
            return ref;
        };
        w.gate_proj = tensor("gate_proj.weight");
        w.up_proj = tensor("up_proj.weight");
        w.block_gate = tensor("attention.block_gate.weight");
        l.wkv = tensor("attention.kv_in.weight");
        l.wq_a = tensor("attention.q_in.weight");
        l.sink = tensor("attention.attn_sink");
        w.rel_bias = tensor("attention.block_rel_bias");
        w.gate_bias = tensor("attention.block_gate_bias");
        w.block_sink = tensor("attention.block_sink");
        heads = l.local_heads = l.sink.rows;
        first = l.sink.row_off;
        unsigned width = kKVDim+kQLora+2*w.gate_proj.rows+heads;
        e.moe_f32 = alloc<float>(6*width*32*4);
        e.qr_full = alloc<uint16_t>(kQLora);
        e.comp_in = alloc<uint16_t>(2*w.gate_proj.rows);
        e.comp_key = alloc<uint16_t>(heads);
        e.comp_gate_f32 = alloc<float>(6*heads*646);
        e.kv_full = bf(local);
        e.attn_kv = alloc<uint16_t>(646*kHeadDim);
        e.attn_idx_batch = alloc<int32_t>(6*646);
        e.kv_page_slot_count = e.dfly_kv_page_cap = 6;
        std::vector<uint32_t> table{5,3,1,4,0,2};
        e.page_table_dev = upload(table);
        Vec side(6*kWindow*kHeadDim), window(3*kWindow*kHeadDim);
        std::vector<int32_t> ids(3*kIndexTopK,-1);
        for (unsigned r = 0; r < kIndexTopK; ++r) {
            unsigned t = picks[r];
            CHECK(t < pos);
            ids[2*kIndexTopK+r] = t;
            auto dst = (table[t/kWindow]*kWindow+t%kWindow)*kHeadDim;
            std::copy_n(context.data()+r*kHeadDim, kHeadDim, side.data()+dst);
        }
        for (unsigned r = 0; r < kWindow; ++r)
            std::copy_n(context.data()+(kIndexTopK+r)*kHeadDim, kHeadDim,
                        window.data()+(2*kWindow+(pos+r)%kWindow)*kHeadDim);
        e.dfly_global_kv = bf(side);
        e.dfly_window = bf(window);
        SeqState seq;
        seq.slot = 0;
        seq.dfly_prev_valid = true;
        seq.dfly_prev_topk = upload(ids);
        ops::dfly_context(e, seq, 2, pos);
        expect(e.attn_kv, context);
        expect(e.attn_kv+context.size(), local);
        std::vector<int32_t> mask(6*646);
        CHECK(hipMemcpy(mask.data(), e.attn_idx_batch, mask.size()*4, hipMemcpyDeviceToHost) == hipSuccess);
        for (unsigned i = 0; i < mask.size(); ++i) CHECK(mask[i] == int(i%646));

        // Exercise the noncausal six-row read, including the inverse rotation
        // at each absolute query position and the per-rank sink offset.
        Vec all(context.begin(),context.end()), q, ref;
        all.insert(all.end(),local.begin(),local.end());
        for (unsigned j = 0; j < 6; ++j) {
            for (unsigned h = 0; h < heads; ++h) {
                auto query = local.subspan(j*kHeadDim,kHeadDim);
                q.insert(q.end(),query.begin(),query.end());
                auto out = read(query,all,sinks[first+h]);
                for (auto &v : out) v = B(v);
                rotate(out,pos+j,true);
                ref.insert(ref.end(),out.begin(),out.end());
            }
        }
        e.q_buf = bf(q);
        ops::dfly_attention(e,l,pos);
        expect(e.q_buf,ref,0.002f);
        int widths[3];
        split32_extents(kVocab, widths);
        unsigned n = widths[rank], off = split32_offset(kVocab, rank), k = 1366;
        Vec logits(5*n);
        for (unsigned i = 0; i < 5; ++i)
            std::copy_n(scores.data()+(i+1)*kVocab+off,n,logits.data()+i*n);
        std::vector<uint32_t> actual(5*k+2, UINT32_MAX), expected(n);
        auto *out = upload(actual);
        ops::dfly_shortlist(upload(logits), n, k, out+1);
        CHECK(hipMemcpy(actual.data(),out,actual.size()*4,hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(actual.front() == UINT32_MAX && actual.back() == UINT32_MAX);
        for (unsigned i = 0; i < 5; ++i) {
            const float *s = logits.data()+i*n;
            for (unsigned t = 0; t < n; ++t) expected[t] = t;
            std::partial_sort(expected.begin(), expected.begin()+k, expected.end(), [&](auto a, auto b) {
                return s[a] == s[b] ? a < b : s[a] > s[b];
            });
            auto start = actual.begin()+1+i*k;
            std::sort(start,start+k);
            std::sort(expected.begin(),expected.begin()+k);
            CHECK(std::equal(start,start+k,expected.begin()));
        }
        Vec hidden;
        for (unsigned j = 0; j < 6; ++j) {
            auto row = norm(z.subspan(j*kHidden,kHidden),hn,false);
            hidden.insert(hidden.end(),row.begin(),row.end());
        }
        CHECK(ops::dfly_project(e,bf(hidden),-1) == HM_ENGINE_OK);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
    }
    void project(unsigned j, View emb, View kv, View qi, View gate, View up, View block) {
        ops::set_ctx(nullptr, e.device_error);
        auto &w = *e.w.dfly;
        CHECK(ops::dfly_project(e,bf(emb),j) == HM_ENGINE_OK);
        expect(e.kv_full+j*kKVDim,kv);
        if (!j) return;
        expect(e.qr_full,qi);
        expect(e.comp_in,gate.subspan(w.gate_proj.row_off,w.gate_proj.rows));
        expect(e.comp_in+w.gate_proj.rows,up.subspan(w.up_proj.row_off,w.up_proj.rows));
        expect(e.comp_key,block.subspan(first,heads));
    }
    void correct(unsigned slot, unsigned pos, View keys, View query, View expected) {
        ops::set_ctx(nullptr, e.device_error);
        e.kv_full = bf(keys);
        e.q_buf = bf(query.subspan(first*kHeadDim,heads*kHeadDim));
        ops::dfly_correction(e,slot,pos,e.comp_key);
        expect(e.q_buf,expected.subspan(first*kHeadDim,heads*kHeadDim),0.002f);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
    }
};

void test() {
    const char *dir = std::getenv("HALOMESH_TEST_DFLY2_DIR");
    const char *root = std::getenv("HALOMESH_TEST_DFLY2_ORACLE");
    if (gpu_tests()) {
        CHECK(dir && root && std::getenv("HALOMESH_TEST_TOKENIZER_PATH") &&
              std::getenv("HALOMESH_TEST_MODEL_DIR"));
        hipDeviceProp_t props{};
        CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
        CHECK(std::string_view(props.gcnArchName).substr(0, 7) == HM_TEST_TARGET_ARCH);
    }
    if (!dir || !root) return;
    auto path = std::filesystem::path(root);
    auto summary = text(path/"golden_dfly2_summary.json");
    auto blob = text(path/"golden_dfly2_test.bin");
    auto digest = from_hex("688bc64199464307cd464ff11efaa71abdbad98f7c88ea98a3375d913b96ca2e");
    uint8_t got[32];
    SHA256(reinterpret_cast<const unsigned char *>(blob.data()), blob.size(), got);
    CHECK(!std::memcmp(got, digest.data(), 32));
    auto vector = [&](std::string name, size_t count, bool ids = false) {
        size_t p = summary.find("\""+name+"\":", summary.find("\"vectors\":"));
        CHECK(p != std::string::npos);
        size_t offset, bytes;
        CHECK(std::sscanf(summary.c_str()+summary.find("\"offset\":", p),
                          "\"offset\": %zu, \"nbytes\": %zu", &offset, &bytes) == 2);
        CHECK(bytes == count*(ids ? 4 : 2) && offset <= blob.size() && bytes <= blob.size()-offset);
        Vec result(count);
        for (size_t i = 0; i < count; ++i) {
            uint32_t v = 0;
            std::memcpy(&v, blob.data()+offset+i*(ids ? 4 : 2), ids ? 4 : 2);
            result[i] = ids ? float(v) : bf16_to_f32(uint16_t(v));
        }
        return result;
    };
    IndexFile indices[3];
    for (int r = 0; r < 3; ++r) {
        auto idx = std::string(dir)+"/rank"+std::to_string(r)+".dfly.hmidx";
        CHECK(parse_index_file(idx.c_str(), r, &indices[r]) == HM_ENGINE_OK);
    }
    auto W = [&](const std::string &name) { return weight(dir, indices, name); };
    auto z = vector("final_norm", 6*kHidden);
    auto x = vector("layers.2.collapsed", 6*kHidden);
    auto final_norm = W("final_norm.weight");
    auto prev = vector("prev", 6, true), drafts = vector("drafts", 5, true);
    auto scores = vector("logits", 6*kVocab);
    auto shortlist = vector("base_top4096", 6*4096, true);
    auto top = vector("top5", 30, true);
    auto corrected = vector("corrected", 6*kHidden);
    auto m = vector("delta_mlp", 6*kHidden), y = vector("delta_attn", 6*kHidden);
    CHECK(prev[0] == prev[1] && prev[0] == vector("prompt", 740, true).back());
    for (int j = 0; j < 6; ++j) {
        compare(norm(View(x).subspan(j*kHidden, kHidden), final_norm, false),
                View(z).subspan(j*kHidden, kHidden), 0.001f);
        for (int k = j*kHidden; k < (j+1)*kHidden; ++k)
            CHECK(B(z[k]+B(m[k]+y[k])) == corrected[k]);
        if (!j) continue;
        if (j > 1) CHECK(prev[j] == drafts[j-2]);
        auto first = shortlist.begin()+j*4096;
        std::partial_sort(first, first+5, first+4096, [&](uint32_t a, uint32_t b) {
            float lhs = scores[j*kVocab+a], rhs = scores[j*kVocab+b];
            return lhs == rhs ? a < b : lhs > rhs;
        });
        for (int i = 0; i < 5; ++i) CHECK(first[i] == top[j*5+i]);
        CHECK(first[0] == drafts[j-1]);
    }
    // The fixture omits the shared embedding. Resolve it from the same published target.
    auto *tokenizer = std::getenv("HALOMESH_TEST_TOKENIZER_PATH");
    if (!tokenizer) return;
    auto target = std::filesystem::path(tokenizer).parent_path();
    auto index = text(target/"model.safetensors.index.json");
    size_t p = index.find("\"embed.weight\"");
    CHECK(p != std::string::npos);
    size_t first = index.find('"', index.find(':', p))+1;
    auto file = index.substr(first, index.find('"', first)-first);
    CHECK(file.find('/') == std::string::npos && file.ends_with(".safetensors"));
    std::ifstream embeddings(target/file, std::ios::binary);
    uint64_t header;
    CHECK(embeddings.read(reinterpret_cast<char *>(&header), 8) && header < (16u << 20));
    std::string metadata(header, '\0');
    CHECK(embeddings.read(metadata.data(), header));
    CHECK(metadata.find("\"embed.weight\":{\"dtype\":\"BF16\",\"shape\":[129280,5120],\"data_offsets\":[0,") != std::string::npos);
    auto lookup = [&](uint32_t token) {
        uint16_t row[kHidden];
        CHECK(embeddings.seekg(8+header+size_t(token)*sizeof(row)).read(reinterpret_cast<char *>(row), sizeof(row)));
        Vec v(kHidden);
        std::transform(row, row+kHidden, v.begin(), bf16_to_f32);
        return v;
    };
    auto n = lookup(prev[0]);
    auto u = norm(n, W("mtp_fusion.enorm.weight"), false);
    auto h = norm(vector("target_x_norm", kHidden), W("mtp_fusion.hnorm.weight"), false);
    u.insert(u.end(), h.begin(), h.end());
    auto f = matvec(W("mtp_fusion.eh_proj.weight"), u), gate = W("mtp_fusion.gate");
    for (int i = 0; i < kHidden; ++i) n[i] = B(n[i]+B(f[i]*gate[i]));
    auto fusion = vector("fusion", 6*kHidden);
    compare(n, View(fusion).first(kHidden), 0.01f);
    for (int i = 1; i < 6; ++i) compare(lookup(kNoiseToken), View(fusion).subspan(i*kHidden,kHidden), 0);
    // Isolate routing from the drift of earlier projections using the golden
    // input to each FFN. The bias must affect membership but never route weight.
    for (unsigned layer = 0; layer < 3; ++layer) {
        auto p = "layers."+std::to_string(layer)+".";
        auto pre = vector(p+"pre_ffn",6*kHidden), scale = W(p+"ffn_norm.weight");
        auto weights = W(p+"ffn.gate.weight"), bias = W(p+"ffn.gate.bias");
        auto ids = vector(p+"ffn.ids",18,true), routes = vector(p+"ffn.weights",18);
        Vec logits(6*kMtpExperts);
        for (unsigned r = 0; r < 6; ++r) {
            auto input = norm(View(pre).subspan(r*kHidden,kHidden),scale,false);
            for (unsigned i = 0; i < kMtpExperts; ++i)
                for (unsigned j = 0; j < kHidden; ++j)
                    logits[r*kMtpExperts+i] += weights[i*kHidden+j]*input[j];
            unsigned order[3];
            float values[3];
            route_topk_ref(logits.data()+r*kMtpExperts,bias.data(),kMtpExperts,3,order,values);
            for (unsigned i = 0; i < 3; ++i) {
                CHECK(order[i] == ids[3*r+i]);
                CHECK(B(values[i]) == routes[3*r+i]);
            }
        }
        if (gpu_tests()) {
            DeviceOracle gpu;
            auto *id = gpu.alloc<unsigned>(18);
            auto *route = gpu.alloc<float>(18);
            ops::moe_route(gpu.upload(logits),gpu.upload(bias),nullptr,nullptr,
                           6,kMtpExperts,3,id,route,true);
            unsigned actual[18];
            float values[18];
            CHECK(hipMemcpy(actual,id,sizeof(actual),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(values,route,sizeof(values),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(std::equal(actual,actual+18,ids.begin()));
            CHECK(std::equal(values,values+18,routes.begin()));
        }
    }
    auto hn = W("hidden_correction.hidden_norm.weight"), en = W("hidden_correction.embed_norm.weight");
    auto attn = [&](std::string key) { return W("hidden_correction.attention."+key); };
    auto kv = attn("kv_in.weight"), kn = attn("kv_norm.weight");
    auto qi = attn("q_in.weight"), qn = attn("q_norm.weight"), qb = attn("wq_b.weight");
    auto bg = attn("block_gate.weight"), bias = attn("block_gate_bias"), rel = attn("block_rel_bias");
    auto sink = attn("attn_sink"), bs = attn("block_sink");
    auto wa = attn("wo_a.weight"), wb = attn("wo_b.weight");
    auto keys = vector("block_kv", 6*kHeadDim), context = vector("context.36", 640*kHeadDim);
    auto positions = vector("positions", 6, true);
    auto gate_proj = W("hidden_correction.gate_proj.weight");
    auto up_proj = W("hidden_correction.up_proj.weight");
    auto down_proj = W("hidden_correction.down_proj.weight");
    std::vector<std::unique_ptr<DeviceOracle>> devices;
    if (gpu_tests()) {
        for (unsigned rank = 0; rank < 3; ++rank) {
            auto &d = devices.emplace_back(std::make_unique<DeviceOracle>());
            d->setup(dir,indices[rank],rank,z,hn,context,vector("index.36",512,true),
                     positions[0],vector("layers.2.attn.kv",6*kHeadDim),scores,sink);
            auto anchor = lookup(prev[0]);
            Vec pair = lookup(kNoiseToken);
            pair.insert(pair.end(),anchor.begin(),anchor.end());
            TensorRef embed{};
            embed.ptr = reinterpret_cast<uint8_t *>(d->bf(pair));
            embed.rows = 2;
            embed.cols = kHidden;
            auto *out = d->alloc<uint16_t>(kHidden);
            ops::embed_gather(embed,1,nullptr,out,kHidden,1);
            d->expect(out,anchor);
        }
    }
    auto check_slot = [&](unsigned j, auto project) {
        auto input = norm(View(z).subspan(j*kHidden, kHidden), hn, false);
        auto emb = norm(lookup(prev[j]), en, false);
        input.insert(input.end(), emb.begin(), emb.end());
        auto raw_key = project(kv,input);
        auto key = norm(raw_key, kn, true);
        rotate(key, positions[j], false);
        compare(key, View(keys).subspan(j*kHeadDim, kHeadDim), 0.01f);
        bool device = project == correction_projection && !devices.empty();
        if (!j) {
            if (device) for (auto &d : devices) d->project(j,emb,raw_key,{},{},{},{});
            return;
        }
        auto mid = project(gate_proj, input);
        auto up = project(up_proj, input);
        auto raw_query = project(qi,input), g = project(bg,input);
        if (device) for (auto &d : devices) d->project(j,emb,raw_key,raw_query,mid,up,g);
        for (int i = 0; i < kHidden; ++i)
            mid[i] = B(B(mid[i]/(1.f+std::exp(-mid[i]))) * up[i]);
        compare(matvec(down_proj, mid), View(m).subspan(j*kHidden, kHidden), 0.01f);
        auto q = matvec(qb, norm(raw_query, qn, true));
        Vec rotated(q.size());
        for (unsigned head = 0; head < kHeads; ++head) {
            auto row = std::span(q).subspan(head*kHeadDim, kHeadDim);
            rotate(row, positions[j], false);
            std::copy(row.begin(),row.end(),rotated.begin()+head*kHeadDim);
            auto c = read(row, context, sink[head]);
            auto prefix = read(row, View(keys).first((j+1)*kHeadDim), bs[head], View(rel).subspan(head*16, 16));
            float gain = std::tanh(g[head]+bias[head*16+j]);
            for (int i = 0; i < kHeadDim; ++i) row[i] = B(B(c[i]) + gain*prefix[i]);
            rotate(row, positions[j], true);
        }
        if (device) for (auto &d : devices) d->correct(j,positions[j],keys,rotated,q);
        Vec groups;
        for (int i = 0; i < kOGroups; ++i) {
            auto group = matvec(View(wa).subspan(i*kOLora*kGroupRows, kOLora*kGroupRows),
                                View(q).subspan(i*kGroupRows, kGroupRows));
            groups.insert(groups.end(), group.begin(), group.end());
        }
        compare(matvec(wb, groups), View(y).subspan(j*kHidden, kHidden), 0.025f);
    };
    for (unsigned j = 0; j < kDflyRows; ++j) {
        check_slot(j, matvec);
        check_slot(j, correction_projection);
    }
}
} // namespace oracle

static void test_model_table() {
    const char *model_dir = std::getenv("HALOMESH_TEST_MODEL_DIR");
    if (!model_dir || !*model_dir) {
        std::fprintf(stderr, "note: skipping manifest table fixture test (HALOMESH_TEST_MODEL_DIR unset)\n");
        return;
    }
    static const uint32_t kExpectedCols[3][8] = {
        {0, 3, 6, 10, 13, 17, 20, 23},
        {1, 4, 7, 8, 11, 14, 18, 21},
        {2, 5, 9, 12, 15, 16, 19, 22},
    };
    for (uint32_t rank = 0; rank < 3; ++rank) {
        std::string path = std::string(model_dir) + "/rank" + std::to_string(rank) +
                           ".manifest.json";
        std::ifstream probe(path);
        CHECK(probe.good());
        IndexFile idx;
        CHECK(parse_index_file(path.c_str(), rank, &idx) == HM_ENGINE_OK);
        Engine e;
        e.cfg.rank = rank;
        e.cfg.world_size = 3;
        const uint8_t *dummy = reinterpret_cast<const uint8_t *>(uintptr_t(0x1000));
        bool saw_engram[2] = {false, false};
        for (const auto &t : idx.tensors) {
            TensorRef ref;
            ref.ptr = dummy;
            ref.bytes = t.logical_len;
            ref.dtype = t.dtype;
            ref.axis = t.axis;
            ref.rows = t.local_rows;
            ref.cols = t.local_cols;
            ref.glob_rows = t.glob_rows;
            ref.glob_cols = t.glob_cols;
            ref.row_off = t.row_off;
            ref.col_off = t.col_off;
            ref.replicated = t.replicated;
            ref.scale = t.scale;
            e.w.tensors.emplace(t.name, ref);
            if (t.name == "layers.1.engram.wkv.weight" || t.name == "layers.14.engram.wkv.weight") {
                int li = (t.name == "layers.1.engram.wkv.weight") ? 0 : 1;
                CHECK(t.slice_origins.size() == 8);
                for (int j = 0; j < 8; ++j)
                    CHECK(t.slice_origins[size_t(j)] == kExpectedCols[rank][j] * 256u);
                saw_engram[li] = true;
            }
        }
        CHECK(saw_engram[0] && saw_engram[1]);
        CHECK(build_model_table(e) == HM_ENGINE_OK);
        CHECK(e.w.layers.size() == 43);
        for (int l = 40; l < 43; ++l) {
            const auto &mtp = e.w.layers[l];
            CHECK(mtp.experts_count == 128 && mtp.moe_topk == 3 && mtp.experts.size() == 129);
            CHECK(mtp.sh_w1.dtype == DType::F8 && mtp.sh_w3.dtype == DType::F8 &&
                  mtp.sh_w2.dtype == DType::F8);
            CHECK(mtp.experts[128].w1.data == mtp.sh_w1.ptr &&
                  mtp.experts[128].w2.scales == mtp.sh_s2.ptr);
        }
        CHECK(e.w.layers[0].local_heads == 16 || e.w.layers[0].local_heads == 24);
        CHECK(e.w.mtp_main_proj.col_off == rank * 5120u);
        CHECK(e.w.mtp_main_proj_scale.col_off == rank * 160u);
        CHECK(e.w.markov_embed.col_off == (rank == 0 ? 0u : (rank == 1 ? 96u : 192u)));
        CHECK(e.w.layers[20].comp_wgate.ptr == nullptr);
        Engine target;
        target.cfg.rank = rank;
        target.cfg.world_size = 3;
        target.w.dfly = std::make_unique<ModelWeights::DflyW>();
        target.w.tensors = std::move(e.w.tensors);
        std::erase_if(target.w.tensors, [](auto &entry) { return entry.first.starts_with("mtp."); });
        CHECK(build_model_table(target) == HM_ENGINE_OK && target.w.layers.size() == kLayers);
        CHECK(!target.w.mtp_main_proj.ptr && !target.w.markov_head.ptr);
        /* Wrong rank must fail closed on JSON manifest. */
        IndexFile bad;
        CHECK(parse_index_file(path.c_str(), (rank + 1) % 3, &bad) == HM_ENGINE_E_LOAD);
    }
}

static void test_loader_fail_closed() {
    /* Non-existent index cannot silently succeed. */
    Engine e;
    e.cfg.rank = 0;
    e.cfg.world_size = 3;
    e.cfg.kv_pool_bytes = HM_KV_PAGE_BYTES;
    hm_load_shards_req_t req{};
    hm_load_shards_out_t out{};
    CHECK(load_shards(e, req, &out) == HM_ENGINE_E_INVALID);
}

static void test_image_asset() {
    const char *img_path = std::getenv("HALOMESH_TEST_IMAGE_PATH");
    if (!img_path || !*img_path) {
        std::fprintf(stderr, "note: skipping image fixture test (HALOMESH_TEST_IMAGE_PATH unset)\n");
        return;
    }
    std::ifstream in(img_path, std::ios::binary);
    CHECK(in.good());
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    int lh = 0, lw = 0, vh = 0, vw = 0;
    uint16_t *patches = nullptr;
    CHECK(image_decode_plan(bytes.data(), bytes.size(), "image/jpeg", &lh, &lw, &vh, &vw, &patches));
    CHECK(lh * (lw + 1) + 2 == 189);
    CHECK(patches != nullptr);
    CHECK((vh + 2) / 3 == lh && (vw + 2) / 3 == lw);
    std::free(patches);
    /* Oversized PNG IHDR bomb must be rejected before decode. */
    uint8_t fake_png[24] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                            0, 0, 0, 13, 'I', 'H', 'D', 'R',
                            0x00, 0x01, 0x00, 0x00, /* width 65536 */
                            0x00, 0x01, 0x00, 0x00}; /* height 65536 */
    patches = nullptr;
    CHECK(!image_decode_plan(fake_png, sizeof(fake_png), "image/png", &lh, &lw, &vh, &vw, &patches));
    CHECK(patches == nullptr);
}

static void test_spec_math() {
    /* Rejection sampling with an arbitrary proposal q must reproduce target p exactly. */
    int n = 8;
    float p_logits[8] = {0.1f, -0.2f, 0.7f, 0.0f, -0.5f, 0.3f, -0.1f, 0.2f};
    float q_logits[8] = {-0.3f, 0.5f, 0.1f, 0.25f, 0.0f, -0.4f, 0.6f, -0.2f};
    std::vector<double> p, q, res(n);
    build_distribution(p_logits, n, 1.0f, 0, 1.0f, p);
    build_distribution(q_logits, n, 1.0f, 0, 1.0f, q);
    Rng rng(0x12345678ULL);
    int counts[8] = {};
    const int N = 200000;
    for (int it = 0; it < N; ++it) {
        uint32_t d = sample_distribution(q, rng);
        double u = rng.uniform01();
        uint32_t out;
        if (q[d] > 0 && u * q[d] < p[d]) {
            out = d;
        } else {
            double z = 0;
            for (int t = 0; t < n; ++t) {
                res[t] = p[t] > q[t] ? p[t] - q[t] : 0.0;
                z += res[t];
            }
            out = z > 0 ? sample_distribution(res, rng) : sample_distribution(p, rng);
        }
        ++counts[out];
    }
    for (int t = 0; t < n; ++t) {
        double got = double(counts[t]) / N;
        CHECK(std::fabs(got - p[t]) < 0.006);
    }
    /* Plan serialization round trip including speculative draft fields. */
    StepPlan pl;
    pl.step_id = 0x1122334455667788ULL;
    pl.kv_generation = 7;
    pl.flags = 3;
    pl.n_image_rows = 2;
    pl.spec_verify = 1;
    pl.spec_drafts[0] = 99;
    SlotMeta sm;
    sm.seq_id = 42;
    sm.kind = 1;
    sm.flags = 3;
    sm.sp.temperature = 0.6f;
    sm.sp.top_p = 0.95f;
    sm.sp.top_k = 20;
    sm.sp.seed = 0xabcdef0123456789ULL;
    sm.sp.max_tokens = 128;
    sm.sp.eos_token_id = 1;
    sm.sp.flags = 1;
    pl.slots.push_back(sm);
    RowPlan rp;
    rp.seq_id = 42;
    rp.abs_pos = 17;
    rp.token_id = 1234;
    rp.kind = 2;
    rp.slot_index = 0;
    rp.image_embed_row = 5;
    rp.flags = 3;
    pl.rows.push_back(rp);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(pl, words) == HM_ENGINE_OK);
    StepPlan got;
    plan_parse_words(words, got);
    CHECK(got.step_id == pl.step_id && got.spec_verify == 1 && got.spec_drafts[0] == 99);
    CHECK(got.slots.size() == 1 && got.slots[0].seq_id == 42);
    CHECK(got.slots[0].sp.seed == sm.sp.seed && got.slots[0].sp.top_p == sm.sp.top_p);
    CHECK(got.rows.size() == 1 && got.rows[0].token_id == 1234 &&
          got.rows[0].image_embed_row == 5);
    /* Suffix / n-gram fallback draft. */
    TokenHistory h;
    for (uint32_t j = 0; j < 65531; ++j) h.append(j);
    for (uint32_t j = 0; j < 60; ++j) h.append(70000 + j);
    uint32_t drafts[64] = {};
    for (uint32_t j = 0; j < 12; ++j) {
        h.append(70000 + j);
        CHECK(ngram_draft(h, drafts, 48, 12) == (j == 11 ? 48u : 0u));
    }
    for (uint32_t i = 0; i < 48; ++i) CHECK(drafts[i] == 70012 + i);
    CHECK(ngram_draft(h, drafts, 32, 4) == 32);
    pl.rows.resize(49);
    for (uint32_t i = 0; i < 48; ++i) pl.rows[i+1].token_id = pl.spec_drafts[i] = drafts[i];
    CHECK(plan_build_words(pl, words) == HM_ENGINE_OK);
    plan_parse_words(words, got);
    CHECK(got.rows.size() == 49);
    for (uint32_t i = 0; i < 48; ++i) CHECK(got.spec_drafts[i] == drafts[i]);
    pl.rows.resize(129);
    for (uint32_t i = 0; i < 128; ++i) pl.rows[i+1].token_id = pl.spec_drafts[i] = i+100;
    CHECK(plan_build_words(pl, words) == HM_ENGINE_OK);
    plan_parse_words(words, got);
    CHECK(got.rows.size() == 129 && got.spec_drafts[127] == 227);
    words.pop_back();
    plan_parse_words(words, got);
    CHECK(got.step_id == 0);
    for (uint32_t i = 1; i <= 49; ++i) CHECK(spec_valid_rows(49, i) == i);
    for (uint32_t j = 0; j < 65536; ++j) h.append(j);
    for (uint32_t j = 0; j < 12; ++j) h.append(70000 + j);
    CHECK(ngram_draft(h, drafts, 48, 4) == 0);
}

static void test_suffix_confidence() {
    for (unsigned match = 4; match <= 12; ++match) {
        TokenHistory history;
        for (unsigned i = 0; i < 200; ++i) history.append(i+42);
        for (unsigned i = 0; i < match; ++i) history.append(i+42);
        uint32_t drafts[128];
        unsigned expected = match >= 10 ? 128 : match >= 6 ? 48 : 24;
        for (unsigned limit : {0u, 17u, 48u, 128u, 129u}) {
            unsigned n = ngram_draft(history, drafts, limit, 4);
            CHECK(n == std::min(limit, expected));
            for (unsigned i = 0; i < n; ++i) CHECK(drafts[i] == 42+match+i);
        }
        if (match < 12) CHECK(!ngram_draft(history, drafts, 128, match+1));
    }
}

static void test_mtp_ring_wrap() {
    for (uint32_t start : {0u, 1u, 5u, 126u, 127u, 128u, 129u, 200u, 255u, 256u, 300u}) {
        uint32_t ring[kWindow];
        for (uint32_t p = 0; p <= start; ++p) ring[p % uint32_t(kWindow)] = p;
        DraftBatch::Slot slot{0,5,100,0,start+1};
        auto n = std::min(start+1,unsigned(kWindow));
        CHECK(slot.window() == n);
        for (unsigned i = 0; i < n; ++i) {
            CHECK(slot.key(i) < kWindow);
            CHECK(ring[slot.key(i)] == start+1-n+i);
        }
        for (unsigned i = 0; i < 5; ++i) CHECK(slot.key(n+i) == kWindow+i);
        CHECK(slot.key(n+5) == UINT32_MAX);
    }
}

static void test_moe_buckets() {
    constexpr uint32_t rows = 6, topk = 2, experts = 5;
    uint32_t ids[rows * topk] = {3, 1, 1, 0, 3, 2, 4, 1, 0, 4, 2, 3};
    float routes[rows * topk];
    for (uint32_t i = 0; i < rows * topk; ++i) routes[i] = float(i + 1);
    MoeBucket b = moe_bucket_experts(ids, routes, rows, topk, experts);
    CHECK(b.offsets.size() == experts + 1);
    CHECK(b.offsets[0] == 0 && b.offsets[1] == 2 && b.offsets[2] == 5 && b.offsets[3] == 7 &&
          b.offsets[4] == 10 && b.offsets[5] == 12);
    CHECK(b.job_rows.size() == rows * topk && b.job_routes.size() == rows * topk);
    std::vector<uint8_t> seen(rows * topk, 0);
    for (uint32_t e = 0; e < experts; ++e) {
        uint32_t prev = 0;
        bool first = true;
        for (uint32_t i = b.offsets[e]; i < b.offsets[e + 1]; ++i) {
            uint32_t r = b.job_rows[i];
            if (!first) CHECK(r >= prev);
            prev = r;
            first = false;
            uint32_t idx = uint32_t(b.job_routes[i]) - 1;
            CHECK(idx < rows * topk);
            CHECK(ids[idx] == e);
            CHECK(idx / topk == r);
            CHECK(routes[idx] == b.job_routes[i]);
            CHECK(!seen[idx]);
            seen[idx] = 1;
        }
    }
    for (uint8_t v : seen) CHECK(v == 1);
    MoeBucket empty = moe_bucket_experts(nullptr, nullptr, 0, topk, experts);
    CHECK(empty.offsets.size() == experts + 1 && empty.job_rows.empty() &&
          empty.job_routes.empty());
    for (uint32_t e = 0; e <= experts; ++e) CHECK(empty.offsets[e] == 0);
}

static void test_spec_greedy_flags() {
    SampleParams sp;
    sp.temperature = 0.f;
    CHECK(spec_greedy(sp));
    for (uint32_t rows = 1; rows <= 6; ++rows) {
        CHECK(spec_verify_mode(sp, false, 0, rows) == SpecVerifyMode::Greedy);
        CHECK(spec_verify_mode(sp, true, 0, rows) == SpecVerifyMode::Greedy);
    }
    sp.temperature = -1.f;
    CHECK(spec_greedy(sp));
    sp.temperature = 0.7f;
    CHECK(!spec_greedy(sp));
    /* V = K + 1 rows: only the V - 1 draft rows consume proposal distributions. */
    CHECK(spec_verify_mode(sp, true, 0, 6) == SpecVerifyMode::Missing);
    CHECK(spec_verify_mode(sp, true, 0, 2) == SpecVerifyMode::Missing);
    CHECK(spec_verify_mode(sp, true, 0, 1) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, size_t(5) * kVocab - 1, 6) == SpecVerifyMode::Missing);
    CHECK(spec_verify_mode(sp, false, size_t(5) * kVocab, 6) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, size_t(4) * kVocab - 1, 5) == SpecVerifyMode::Missing);
    CHECK(spec_verify_mode(sp, false, size_t(4) * kVocab, 5) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, 0, 1) == SpecVerifyMode::Lossless);
    CHECK(spec_verify_mode(sp, false, 0, 0) == SpecVerifyMode::Lossless);
}

static void test_batched_spec() {
    Engine e;
    e.adaptive = false;
    std::vector<SeqState> seq(HM_STEP_MAX_SLOTS);
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    batch.step_id = 1;
    for (unsigned i = 0; i < HM_STEP_MAX_SLOTS; ++i) {
        seq[i].seq_id = i+1;
        seq[i].processed = 126+i;
        seq[i].sp.flags = 1;
        seq[i].sp.temperature = 0.f;
        for (unsigned j = 0; j < 128; ++j) seq[i].pending_drafts[j] = 1000*i+j+100;
        e.seqs[i+1] = &seq[i];
        auto &slot = batch.slots[i];
        slot.seq_id = i+1;
        slot.flags = 1;
        slot.token_offset = i;
        slot.token_count = 1;
        batch.inline_tokens[i] = 100+i;
    }
    for (unsigned n : {32u,64u}) {
        batch.n_slots = batch.n_inline_tokens = n;
        StepPlan plan, parsed;
        CHECK(step_plan_build(e,batch,plan) == HM_ENGINE_OK && !plan.spec_verify && plan.rows.size() == n);
        seq[0].pending_draft_count = 1;
        CHECK(step_plan_build(e,batch,plan) == HM_ENGINE_OK && plan.spec_verify && plan.rows.size() == n+1);
        std::vector<uint32_t> words;
        CHECK(plan_build_words(plan,words) == HM_ENGINE_OK);
        plan_parse_words(words,parsed);
        CHECK(parsed.rows.size() == n+1 && parsed.slots.size() == n);
        seq[0].pending_draft_count = 0;
    }
    for (unsigned n = 1; n <= 16; ++n) {
        batch.n_slots = batch.n_inline_tokens = n;
        for (unsigned i = 0; i < n; ++i) seq[i].pending_draft_count = i ? (i == 1 ? 0 : 5) : 128;
        StepPlan plan, got;
        CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK);
        CHECK(plan.spec_verify && plan.rows.size() == (n == 1 ? 129 : 128));
        std::vector<uint32_t> words;
        CHECK(plan_build_words(plan, words) == HM_ENGINE_OK);
        plan_parse_words(words, got);
        CHECK(got.step_id == 1 && got.slots.size() == n && got.rows.size() == plan.rows.size());
        unsigned row = 0;
        for (unsigned i = 0; i < n; ++i) {
            unsigned count = got.slots[i].token_count;
            CHECK(count == (i == 1 ? 1 : i ? 6 : n == 1 ? 129 : 127-6*(n-2)));
            for (unsigned j = 0; j < count; ++j) {
                auto &r = got.rows[row+j];
                CHECK(r.slot_index == i && r.seq_id == i+1 && r.abs_pos == 126+i+j);
                CHECK(r.token_id == (j ? seq[i].pending_drafts[j-1] : batch.inline_tokens[i]));
                if (j) CHECK(got.spec_drafts[row+j-1] == r.token_id);
            }
            row += count;
        }
        CHECK(row == plan.rows.size());
        if (n > 1) {
            words.back() ^= 1;
            plan_parse_words(words, got);
            CHECK(!got.step_id);
        }
    }
    batch.n_slots = batch.n_inline_tokens = 2;
    StepPlan plan;
    seq[0].pending_draft_count = 5;
    seq[1].sp.flags = 0;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK && !plan.spec_verify && plan.rows.size() == 2);
    seq[1].sp.flags = 1;
    seq[1].sp.max_tokens = 3;
    seq[1].pending_draft_count = 5;
    seq[0].pending_draft_count = 5;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK && plan.spec_verify && plan.rows.size() == 9);
    CHECK(plan.slots[0].token_count == 6 && plan.slots[1].token_count == 3);
    for (unsigned a = 1; a <= 6; ++a) {
        for (unsigned b = 1; b <= 3; ++b) {
            uint32_t target[9]{};
            std::copy_n(plan.spec_drafts, 9, target);
            ++target[a-1];
            ++target[6+b-1];
            CHECK(greedy_commit_count(target, plan.spec_drafts, 6, 6, 0) == a);
            CHECK(greedy_commit_count(target+6, plan.spec_drafts+6, 3, 3, 0) == b);
            CHECK(greedy_commit_count(target, plan.spec_drafts, 6, 2, 0) == std::min(2u, a));
            CHECK(greedy_commit_count(target, plan.spec_drafts, 6, 6, target[0]) == 1);
            std::vector<uint32_t> pa{0, UINT32_MAX}, pb{1, UINT32_MAX};
            e.kv_free_pages.clear();
            e.kv_page_refcount.assign(4, 1);
            SpecPages sa(pa, 126, 6), sb(pb, 127, 3);
            pa[1] = 2;
            pb[1] = 3;
            CHECK(sa.rollback(pa, e, a) == (a <= 2));
            CHECK(sb.rollback(pb, e, b) == (b == 1));
            CHECK(e.kv_free_pages.size() == size_t(a <= 2) + size_t(b == 1));
            CHECK(pa[0] == 0 && pb[0] == 1);
        }
    }
    batch.slots[1].seq_id = batch.slots[0].seq_id;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_E_PROTOCOL);
}

static void test_mixed_batch() {
    Engine e;
    e.adaptive = false;
    SeqState states[17];
    hm_step_batch_t b{};
    b.abi_version = HM_ENGINE_ABI_VERSION;
    b.world_size = HM_ENGINE_WORLD_SIZE;
    b.step_id = 1;
    b.flags = 2;
    b.token_ring_slot = 2;
    b.token_ring_offset = 7;
    b.n_slots = 17;
    e.token_ring[2].resize(520);
    for (unsigned i = 0; i < 520; ++i) e.token_ring[2][i] = 400+i;
    for (unsigned i = 0; i < b.n_slots; ++i) {
        auto &s = states[i];
        auto &slot = b.slots[i];
        slot.seq_id = s.seq_id = 100+i;
        e.seqs[s.seq_id] = &s;
        slot.kind = i == 7;
        slot.flags = 1;
        slot.token_offset = i == 7 ? 16 : i-(i > 7);
        slot.token_count = i == 7 ? 32 : 1;
        if (i == 7) continue;
        slot.pos = s.processed = 126+i;
        s.sp.flags = 1;
        s.pending_draft_count = 5;
        for (unsigned j = 0; j < 5; ++j) s.pending_drafts[j] = 1000+10*i+j;
    }
    b.token_ring_count = 48;
    StepPlan plan, decoded;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.spec_verify);
    CHECK(plan.rows.size() == 128 && valid_spec_batch(plan));
    std::vector<uint32_t> words;
    CHECK(plan_build_words(plan,words) == HM_ENGINE_OK);
    plan_parse_words(words,decoded);
    CHECK(decoded.rows.size() == 128 && decoded.slots.size() == 17);
    unsigned offset = 0;
    for (unsigned i = 0; i < b.n_slots; ++i) {
        auto &slot = decoded.slots[i];
        CHECK(slot.token_count == (i == 7 ? 32 : 6));
        for (unsigned j = 0; j < slot.token_count; ++j) {
            auto &row = decoded.rows[offset+j];
            CHECK(row.slot_index == i && row.seq_id == states[i].seq_id);
            CHECK(row.token_id == (i == 7 || j == 0 ? 407+b.slots[i].token_offset+j :
                                    states[i].pending_drafts[j-1]));
            CHECK(row.flags == (i == 7 && j != 31 ? 1u : 3u));
        }
        offset += slot.token_count;
    }
    HeadRows head;
    CHECK(head.build(decoded) && head.size == 97);
    CHECK(head.offset[7] == 42 && head.source[42] == 73);
    CHECK(head.offset[8] == 43 && head.source[43] == 74);
    decoded.rows[43].flags = 3;
    CHECK(!valid_spec_batch(decoded));
    b.slots[7].flags = 0;
    b.slots[7].token_count = 33;
    ++b.token_ring_count;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && plan.rows.size() == 128);
    CHECK(plan.slots.back().token_count == 5 && plan.rows[74].flags == 1);
    CHECK(head.build(plan) && head.size == 95 && head.source[head.offset[8]] == 75);
    b.slots[7].token_count = 256;
    b.token_ring_count = 272;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_OK && !plan.spec_verify && plan.rows.size() == 272);
    CHECK(head.build(plan) && head.size == 16 && head.source[head.offset[8]] == 263);
    --b.token_ring_count;
    CHECK(step_plan_build(e,b,plan) == HM_ENGINE_E_PROTOCOL);
}

static void test_spec_verify_plan() {
    uint32_t drafts[129] = {};
    for (uint32_t i = 0; i < 129; ++i) drafts[i] = i + 10;
    /* Full K = 5 drafts -> V = 6 rows with 5 draft tokens to verify. */
    SpecVerifyPlan full = spec_verify_plan(5, drafts, 100, 0, 0);
    CHECK(full.rows == 6 && full.drafts == 5);
    for (uint32_t i = 0; i < 5; ++i) CHECK(full.draft_tokens[i] == drafts[i]);
    /* Fewer pending drafts shrink V to K + 1. */
    SpecVerifyPlan shortp = spec_verify_plan(3, drafts, 100, 0, 0);
    CHECK(shortp.rows == 4 && shortp.drafts == 3);
    for (uint32_t i = 0; i < 3; ++i) CHECK(shortp.draft_tokens[i] == drafts[i]);
    SpecVerifyPlan capped = spec_verify_plan(129, drafts, 100, 0, 0);
    CHECK(capped.rows == 129 && capped.drafts == 128);
    for (uint32_t i = 0; i < capped.drafts; ++i) CHECK(capped.draft_tokens[i] == drafts[i]);
    CHECK(spec_verify_plan(128, drafts, HM_CONTEXT_MAX-128, 0, 0).drafts == 127);
    /* max_tokens clamp: rows never exceed remaining output budget. */
    CHECK(spec_verify_plan(5, drafts, 100, 0, 1).rows == 1);
    CHECK(spec_verify_plan(5, drafts, 100, 0, 1).drafts == 0);
    CHECK(spec_verify_plan(5, drafts, 100, 1, 4).rows == 3);
    CHECK(spec_verify_plan(5, drafts, 100, 1, 4).drafts == 2);
    CHECK(spec_verify_plan(5, drafts, 100, 1, 5).rows == 4);
    CHECK(spec_verify_plan(5, drafts, 100, 5, 5).rows == 0);
    for (uint32_t max_tokens = 1; max_tokens <= 8; ++max_tokens) {
        for (uint32_t emitted = 0; emitted <= max_tokens; ++emitted) {
            SpecVerifyPlan p = spec_verify_plan(5, drafts, 100, emitted, max_tokens);
            CHECK(p.rows <= max_tokens - emitted);
            CHECK(p.drafts + (p.rows ? 1u : 0u) == p.rows);
        }
    }
    /* HM_CONTEXT_MAX clamp: rows stay inside the context window. */
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 1, 0, 0).rows == 1);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 1, 0, 0).drafts == 0);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 3, 0, 0).rows == 3);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX - 3, 0, 0).drafts == 2);
    CHECK(spec_verify_plan(5, drafts, HM_CONTEXT_MAX, 0, 0).rows == 0);
    /* Partial rejections at draft positions 0..4 commit valid_rows 1..5. */
    for (uint32_t emitted = 1; emitted <= 5; ++emitted) {
        uint32_t valid_rows = spec_valid_rows(6, emitted);
        CHECK(valid_rows == emitted && valid_rows < 6);
    }
    CHECK(spec_valid_rows(6, 6) == 6);
    CHECK(spec_valid_rows(6, 0) == 1);
    CHECK(spec_valid_rows(6, 9) == 6);
}

static void test_dfly_pages() {
    Engine e;
    const char *name = "HALOMESH_DFLY_KV_PAGES";
    auto *old = std::getenv(name);
    std::string saved = old ? old : "";
    CHECK(e.dfly_kv_page_cap == 2048);
    for (unsigned value : {0u, 1u, 2048u, HM_KV_PAGE_SLOTS}) {
        CHECK(setenv(name, std::to_string(value).c_str(), 1) == 0);
        CHECK(runtime_options(e) && e.dfly_kv_page_cap == value);
    }
    for (auto invalid : {"37702", "-1", "3x", ""}) {
        CHECK(setenv(name, invalid, 1) == 0);
        CHECK(!runtime_options(e));
    }
    CHECK((old ? setenv(name, saved.c_str(), 1) : unsetenv(name)) == 0);
    constexpr unsigned cap = 3;
    std::vector<uint16_t> side(cap*kWindow*kKVDim, 0);
    std::vector<uint32_t> table{2, UINT32_MAX, 3};
    SpecPages before(table, 126, 6);
    table[1] = 0;
    for (unsigned t = 126; t < 132; ++t) {
        auto *dst = ops::dfly_global_row(side.data(), cap, table[t/kWindow], t);
        CHECK(dst == side.data()+((t < 128 ? 2*kWindow : 0)+t%128)*512);
        for (unsigned i = 0; i < 512; ++i) dst[i] = uint16_t(t*257+i);
    }
    CHECK(!ops::dfly_global_row(side.data(), cap, table[2], 256));
    CHECK(!ops::dfly_global_row(side.data(), 0, 0, 0));
    e.kv_page_refcount = {1, 0, 1};
    CHECK(before.rollback(table, e, 2));
    CHECK(!ops::dfly_global_row(side.data(), cap, table[1], 128));
    table[1] = acquire_page(e);
    auto *next = ops::dfly_global_row(side.data(), cap, table[1], 128);
    std::fill_n(next, 512, 0x3f81);
    for (unsigned i = 0; i < 512; ++i) {
        CHECK(ops::dfly_global_row(side.data(), cap, table[0], 127)[i] == 127*257+i);
        CHECK(ops::dfly_global_row(side.data(), cap, table[1], 128)[i] == 0x3f81);
    }
}

// Explicit opt-in because the build host and inference nodes use different GPU ISAs.
static void test_dfly_device_pages() {
    if (!gpu_tests()) return;
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    CHECK(std::string_view(props.gcnArchName).substr(0, 7) == HM_TEST_TARGET_ARCH);
    struct Data {
        uint32_t error, table[3], positions[6];
        alignas(16) uint16_t side[2*kWindow*kKVDim], latent[6*kKVDim], local[6*kKVDim];
        int32_t picks[kIndexTopK], indices[kDflyRows*(kIndexTopK+kWindow+kDflyRows)];
        uint16_t kv[(kIndexTopK+kWindow+kDflyRows)*kKVDim];
        uint16_t window[3*kWindow*kKVDim];
        uint8_t packed[3*HM_KV_PAGE_BYTES];
    };
    auto h = std::make_unique<Data>();
    Data *d = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void **>(&d), sizeof(Data)) == hipSuccess);
    Engine e;
    SeqState seq;
    seq.slot = 0;
    seq.dfly_prev_valid = true;
    seq.dfly_prev_topk = d->picks;
    e.kv_page_slot_count = 3;
    e.dfly_kv_page_cap = 2;
    e.dfly_global_kv = d->side;
    e.page_table_dev = d->table;
    e.group_last_dev = d->positions;
    e.comp_latent = d->latent;
    e.attn_kv = d->kv;
    e.attn_idx_batch = d->indices;
    e.kv_pages = d->packed;
    e.kv_full = d->local;
    e.dfly_window = d->window;
    ops::set_ctx(nullptr, &d->error);
    h->table[0] = 1;
    h->table[1] = 0;
    h->table[2] = 2;
    std::fill_n(h->picks, kIndexTopK, -1);
    for (unsigned i = 0; i < 6; ++i) {
        h->positions[i] = h->picks[i] = 126+i;
        for (unsigned j = 0; j < kKVDim; ++j) h->latent[i*kKVDim+j] = uint16_t(0x3001+i*512+j);
    }
    h->picks[6] = 256; // Outside the side pool, zero-packed FP4.
    CHECK(hipMemcpy(d, h.get(), sizeof(Data), hipMemcpyHostToDevice) == hipSuccess);
    ops::dfly_global_kv_store(e, 0, 6);
    ops::dfly_context(e, seq, 0, 257);
    CHECK(hipMemcpy(h.get(), d, sizeof(Data), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(!h->error && !std::memcmp(h->kv, h->latent, sizeof(h->latent)));
    CHECK(h->indices[6] == 6 && h->indices[7] == -1);
    for (unsigned j = 0; j < kKVDim; ++j) CHECK(!h->kv[6*kKVDim+j]);
    // Roll back to 128 and overwrite only the next anchor on its recycled page.
    h->positions[0] = 128;
    std::fill_n(h->latent, kKVDim, 0x3f81);
    std::fill_n(h->picks+3, kIndexTopK-3, -1);
    CHECK(hipMemcpy(d, h.get(), sizeof(Data), hipMemcpyHostToDevice) == hipSuccess);
    ops::dfly_global_kv_store(e, 0, 1);
    ops::dfly_context(e, seq, 0, 129);
    CHECK(hipMemcpy(h.get(), d, sizeof(Data), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(!h->error && h->indices[3] == -1);
    for (unsigned j = 0; j < kKVDim; ++j) {
        CHECK(h->kv[kKVDim+j] == h->latent[kKVDim+j]);
        CHECK(h->kv[2*kKVDim+j] == 0x3f81);
    }
    ops::set_ctx(nullptr, nullptr);
    CHECK(hipFree(d) == hipSuccess);
}

static void test_device_predecessor() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    Engine &e = gpu.e;
    SeqState seq;
    seq.slot = 1;
    e.plan.spec_verify = 1;
    e.plan.rows.resize(16);
    std::vector<unsigned> pos(16);
    std::vector<uint16_t> x(16*kHidden), staged(3*kMaxRows*kKVDim);
    std::vector<int32_t> saved(3*kSpecCompMaxRows*kIndexTopK);
    for (unsigned r = 0; r < 16; ++r) {
        pos[r] = e.plan.rows[r].abs_pos = 119+r;
        std::fill_n(x.data()+r*kHidden,kHidden,r+1);
        for (unsigned i = 0; i < 3; ++i) {
            std::fill_n(staged.data()+(i*kMaxRows+r)*kKVDim,kKVDim,100*i+r+1);
            std::fill_n(saved.data()+(i*kSpecCompMaxRows+r)*kIndexTopK,kIndexTopK,100*i+r);
        }
    }
    e.row_pos_dev = gpu.upload(pos);
    e.x_norm = gpu.upload(x);
    e.dfly_staged = gpu.upload(staged);
    e.dfly_topk_save = gpu.upload(saved);
    seq.dfly_prev_x_norm = gpu.alloc<uint16_t>(kHidden);
    seq.dfly_prev_topk = gpu.alloc<int32_t>(3*kIndexTopK);
    std::vector<uint16_t> ring(2*3*kWindow*kKVDim);
    e.dfly_window = gpu.upload(ring);
    // The second slot starts at row 7. Commit through the wrap and poison the
    // rejected rows with distinct values that must never enter the live ring.
    CHECK(save_predecessor(e,seq,7,3) == HM_ENGINE_OK);
    CHECK(seq.dfly_prev_valid && seq.dfly_prev_pos == 128);
    int32_t picks[3*kIndexTopK];
    uint16_t hidden[kHidden];
    CHECK(hipMemcpy(picks,seq.dfly_prev_topk,sizeof(picks),hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(hidden,seq.dfly_prev_x_norm,sizeof(hidden),hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(ring.data(),e.dfly_window,ring.size()*2,hipMemcpyDeviceToHost) == hipSuccess);
    for (auto v : hidden) CHECK(v == 10);
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned j = 0; j < kIndexTopK; ++j) CHECK(picks[i*kIndexTopK+j] == int(100*i+9));
        for (unsigned t = 0; t < kWindow; ++t) {
            unsigned expected = t == 0 ? 100*i+10 : t >= 126 ? 100*i+t-118 : 0;
            for (unsigned d = 0; d < kKVDim; ++d)
                CHECK(ring[((3+i)*kWindow+t)*kKVDim+d] == expected);
        }
    }
}

static void test_compression_and_pages() {
    for (unsigned start : {0u,1u,126u,127u}) {
        for (unsigned n : {1u,2u,3u,6u,7u,64u,129u,2048u}) {
            unsigned groups = 0;
            for (unsigned i = 0; i < n; ++i)
                if ((start+i)%2) CHECK(ops::pair_end(start,groups++) == i);
            CHECK(groups == (start%2+n)/2);
            CHECK(ops::used_pages(start+n) == 1+(start+n-1)/HM_PAGE_TOKENS);
        }
    }
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    constexpr unsigned stride = kPageTableStride, rows = 17;
    std::vector<unsigned> table(stride);
    for (unsigned i = 0; i < stride; ++i) table[i] = i+11;
    auto *src = gpu.upload(table);
    for (unsigned used : {0u,1u,17u,257u,stride}) {
        auto *dst = gpu.upload(std::vector<unsigned>(rows*stride,UINT32_MAX));
        ops::table_fill_rows(dst,src,rows,stride,used);
        auto got = gpu.download(dst,rows*stride);
        for (unsigned i = 0; i < got.size(); ++i)
            CHECK(got[i] == (i%stride < used ? table[i%stride] : UINT32_MAX));
    }
    constexpr unsigned d = kKVDim;
    std::vector<float> kv(2048*d), gate(kv.size()), state(4*d,-1);
    for (unsigned i = 0; i < kv.size(); ++i) {
        kv[i] = float(i+1);
        gate[i] = -kv[i];
    }
    auto *x = gpu.upload(kv), *y = gpu.upload(gate), *s = gpu.upload(state);
    auto *a = gpu.alloc<float>(kv.size()), *b = gpu.alloc<float>(gate.size());
    unsigned pos = 0;
    for (unsigned n : {1u,1u,3u,6u,7u,2048u,129u,2048u}) {
        ops::compression_step(x,y,n,pos,s,s+2*d,a,b);
        unsigned groups = (pos%2+n)/2;
        auto ka = gpu.download(a,std::max(groups,1u)*2*d);
        auto gb = gpu.download(b,std::max(groups,1u)*2*d);
        unsigned pair = 0;
        for (unsigned r = 0; r < n; ++r, ++pos) {
            std::copy_n(kv.data()+r*d,d,state.data()+(pos%2)*d);
            std::copy_n(gate.data()+r*d,d,state.data()+(2+pos%2)*d);
            if (pos%2) {
                CHECK(std::equal(state.begin(),state.begin()+2*d,ka.begin()+pair*2*d));
                CHECK(std::equal(state.begin()+2*d,state.end(),gb.begin()+pair*2*d));
                ++pair;
            }
        }
        CHECK(pair == groups && gpu.download(s,4*d) == state);
    }
}

static void test_index_heads() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    std::vector<unsigned> positions{0,1,127,2048}, repeated;
    for (auto p : positions) repeated.insert(repeated.end(),kIndexHeads,p);
    constexpr float fp4[] = {0,.5f,1,1.5f,2,3,4,6};
    std::vector<uint16_t> q(repeated.size()*kIndexDim);
    for (unsigned i = 0; i < q.size(); ++i)
        q[i] = f32_to_bf16(fp4[(i+i/kIndexDim)%8]);
    auto *input = gpu.upload(q), *ref = gpu.upload(q);
    auto *out = gpu.alloc<uint8_t>(repeated.size()*68);
    ops::pack_q_index(input,out,positions.size());
    auto packed = gpu.download(out,repeated.size()*68);
    for (unsigned h = 0; h < repeated.size(); ++h) {
        for (unsigned i = 0; i < 64; ++i)
            CHECK(packed[h*68+i] == (2*i+h)%8 + 16*((2*i+h+1)%8));
        for (unsigned i = 64; i < 68; ++i) CHECK(packed[h*68+i] == 127);
    }
    ops::rope_apply_heads(input,gpu.upload(positions),positions.size(),kIndexHeads,kIndexDim,kRopeDim,2);
    ops::rope_apply(ref,gpu.upload(repeated),repeated.size(),kIndexDim,kRopeDim,2,0);
    CHECK(gpu.download(input,q.size()) == gpu.download(ref,q.size()));
}

static void test_hc_projection_and_post() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    constexpr unsigned max_rows = 512, cols = 24;
    std::vector<uint16_t> x(max_rows*kHcDim), input(max_rows*kHidden);
    std::vector<float> weights(cols*kHcDim), mix(max_rows*cols);
    // Unit magnitudes give an exact RMS of one, including the single-row split.
    for (unsigned i = 0; i < x.size(); ++i) x[i] = f32_to_bf16((i%73 < 39) ? 1.f : -1.f);
    for (unsigned i = 0; i < input.size(); ++i) input[i] = f32_to_bf16(float(int(i%41)-20)/16);
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = float(int(i%29)-14)/64;
    for (unsigned i = 0; i < mix.size(); ++i) mix[i] = float(int(i%37)-18)/32;
    auto *dx = gpu.upload(x), *in = gpu.upload(input);
    auto *fn = gpu.upload(weights), *out = gpu.alloc<float>(max_rows*cols);
    auto *tmp = gpu.alloc<float>(max_rows*25*8);
    auto *counts = gpu.upload(std::vector<unsigned>(cols));
    auto *dst = gpu.alloc<uint16_t>(x.size());
    auto *coef = gpu.upload(mix);
    for (unsigned rows : {1u,6u,8u,9u,16u,32u,64u,65u,512u}) {
        ops::hc_proj(dx,fn,cols,rows,0,cols,out,tmp,counts);
        ops::hc_post(in,dx,coef,rows,dst);
        auto y = gpu.download(dst,rows*kHcDim);
        auto proj = gpu.download(out,rows*cols);
        for (unsigned r = 0; r < rows; ++r) {
            auto *p = mix.data()+r*cols;
            for (unsigned c = 0; c < cols; ++c) {
                float ref = 0;
                for (unsigned i = 0; i < kHcDim; ++i)
                    ref += bf16_to_f32(x[r*kHcDim+i])*weights[c*kHcDim+i];
                CHECK(proj[r*cols+c] == ref);
            }
            for (unsigned h = 0; h < 4; ++h)
                for (unsigned d = 0; d < kHidden; ++d) {
                    float ref = 0;
                    for (unsigned j = 0; j < 4; ++j)
                        ref += p[8+j*4+h]*bf16_to_f32(x[(4*r+j)*kHidden+d]);
                    ref += p[4+h]*bf16_to_f32(input[r*kHidden+d]);
                    CHECK(y[(4*r+h)*kHidden+d] == f32_to_bf16(ref));
                }
        }
    }
}

static void test_hc_pre_rmsnorm() {
    for (unsigned stride : {4u, 24u}) {
        float mix[48] = {};
        float *p = mix + stride;
        p[0] = .31f; p[1] = .47f; p[2] = .13f; p[3] = .29f;
        uint16_t ref[kHidden], fused[kHidden];
        float squares[256] = {};
        unsigned rounded = 0;
        for (int i = 0; i < kHidden; ++i) {
            uint16_t x[4];
            for (int j = 0; j < 4; ++j)
                x[j] = f32_to_bf16(float((i*37+j*53)%257-128)/32);
            float v = p[0]*bf16_to_f32(x[0]) + p[1]*bf16_to_f32(x[1]) +
                      p[2]*bf16_to_f32(x[2]) + p[3]*bf16_to_f32(x[3]);
            ref[i] = f32_to_bf16(v);
            rounded += v != bf16_to_f32(ref[i]);
            fused[i] = ops::hc_pre_value(mix+stride, x[0], x[1], x[2], x[3]);
            CHECK(ref[i] == fused[i]);
            float a = bf16_to_f32(ref[i]);
            squares[(i/8)%256] += a*a;
        }
        CHECK(rounded > 4000);
        // Reduce the same eight 32-lane waves as the aligned RMSNorm kernel.
        auto reduce = [](float *v, int count) {
            for (int step = count/2; step; step /= 2)
                for (int i = 0; i < step; ++i) v[i] += v[i+step];
            return v[0];
        };
        float sums[8];
        for (int i = 0; i < 8; ++i) sums[i] = reduce(squares+i*32, 32);
        float inv = 1.f / std::sqrt(reduce(sums, 8)/kHidden + 1e-20f);
        for (int i = 0; i < kHidden; ++i) {
            uint16_t w = f32_to_bf16((i%17 - 8)*.25f);
            CHECK(f32_to_bf16(bf16_to_f32(ref[i])*inv*bf16_to_f32(w)) ==
                  ops::hc_norm_value(fused[i], inv, w));
            auto rounded_x = f32_to_bf16(bf16_to_f32(ref[i])*inv);
            CHECK(ops::dfly_norm_value(fused[i], inv, w) ==
                  f32_to_bf16(bf16_to_f32(rounded_x)*bf16_to_f32(w)));
        }
    }
}

static void test_shared_kv_indices() {
    for (unsigned cr : {0u, 1u, 2u}) {
        for (unsigned start : {0u, 126u, 127u, 729u, 1971u}) {
            unsigned first = start > 127 ? start-127 : 0;
            unsigned end = start+986, span = end-first;
            unsigned groups = cr ? end/cr : 0;
            std::vector<int32_t> unpacked(span+groups);
            for (unsigned i = 0; i < unpacked.size(); ++i)
                unpacked[i] = i == span+17 ? -1 : int(i);
            for (unsigned pos = start; pos < end; ++pos) {
                unsigned windows = std::min(128u, pos+1);
                unsigned n = cr ? (pos+1)/cr : 0;
                unsigned top = std::min(512u, n);
                uint32_t ids[512];
                for (unsigned j = 0; j < top; ++j)
                    ids[j] = j == 13 ? UINT32_MAX : n-j-1;
                for (unsigned c = 0; c < 640; ++c) {
                    int32_t expected = -1;
                    if (c < windows) expected = int(pos+1-windows+c-first);
                    else if (c < windows+top) {
                        unsigned j = c-windows;
                        unsigned group = groups > 512 ? ids[j] : j;
                        if (group != UINT32_MAX && group != 17) expected = int(span+group);
                    }
                    CHECK(ops::shared_kv_index(pos, c, first, span, cr,
                                               groups > 512 ? ids : nullptr, unpacked.data()) == expected);
                }
            }
        }
    }
}

struct InlinePeers {
    uint32_t next = 0, calls = 0;
    uint32_t fail_at = 0;
};

// Replace only the network call. Validate the actual wire bytes and supply two peers.
extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t timeout) {
    auto &peers = *reinterpret_cast<InlinePeers *>(engine);
    CHECK(!timeout && ex->length && ex->length <= 96 && ex->length % 12 == 0);
    if (++peers.calls == peers.fail_at) return HM_TRANSPORT_E_TIMEOUT;
    for (unsigned off = 0; off < ex->length; off += 12) {
        unsigned i = peers.next++;
        double score;
        uint32_t token;
        hm_rdma_unpack_gumbel12(ex->local + off, &score, &token);
        CHECK(score == double(i) - 64.25 && token == 50000 + i);
        hm_rdma_pack_gumbel12(score - (i % 4 == 0), 100 + i, ex->peer[0] + off);
        hm_rdma_pack_gumbel12(score + (i % 4 == 2) - (i % 4 == 0), 90000 + i,
                              ex->peer[1] + off);
    }
    return HM_TRANSPORT_OK;
}

static void test_inline_pick_batch() {
    Engine e;
    float scores[kSpecMaxRows];
    uint32_t tokens[kSpecMaxRows], expected[kSpecMaxRows], chosen[kSpecMaxRows + 1];
    for (unsigned i = 0; i < kSpecMaxRows; ++i) {
        scores[i] = float(i) - 64.25f;
        tokens[i] = 50000 + i;
        constexpr unsigned winners[] = {50000, 100, 90000, 100};
        expected[i] = winners[i % 4] + i;
    }
    CHECK(inline_pick_batch(e, scores, tokens, 1, chosen) == HM_ENGINE_E_RDMA);
    for (unsigned rank = 0; rank < 3; ++rank) {
        hm_rdma_config_t cfg{};
        CHECK(hm_rdma_config_default(&cfg, rank) == HM_TRANSPORT_OK && cfg.inline_bytes == 96);
    }
    InlinePeers peers;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&peers);
    e.fabric.connected = true;
    for (unsigned n : {0u, 1u, 6u, 8u, 9u, 128u, 129u}) {
        peers = {};
        std::fill_n(chosen, n + 1, UINT32_MAX);
        CHECK(inline_pick_batch(e, scores, tokens, n, chosen) == HM_ENGINE_OK);
        CHECK(peers.next == n && peers.calls == (n + 7) / 8);
        CHECK(chosen[n] == UINT32_MAX);
        CHECK(std::equal(chosen, chosen + n, expected));
    }

    uint32_t packed[2 * kSpecMaxRows];
    std::memcpy(packed, tokens, sizeof(tokens));
    std::memcpy(packed + kSpecMaxRows, scores, sizeof(scores));
    e.arg_host_buf = packed;
    StepPlan plan;
    plan.rows.resize(kSpecMaxRows);
    std::copy_n(expected, kSpecMaxDrafts, plan.spec_drafts);
    auto verify = [&](unsigned remaining, unsigned eos, unsigned emitted) {
        peers = {};
        CHECK(greedy_verify_picks(e, plan, remaining, eos) == HM_ENGINE_OK);
        CHECK(peers.calls == (emitted + 7) / 8);
        CHECK(e.emitted_buf.size() == emitted);
        CHECK(std::equal(e.emitted_buf.begin(), e.emitted_buf.end(), expected));
    };
    verify(129, 0, 129);
    verify(9, 0, 9);
    verify(129, expected[7], 8);
    for (unsigned i = 0; i < kSpecMaxDrafts; ++i) {
        ++plan.spec_drafts[i];
        verify(129, 0, i + 1);
        --plan.spec_drafts[i];
    }
    peers = {0, 0, 2};
    CHECK(greedy_verify_picks(e, plan, 129, 0) == HM_ENGINE_E_RDMA && peers.calls == 2);
}

static void test_long_kv_batches() {
    for (unsigned cr : {0u, 1u, 2u}) {
        for (unsigned start : {0u, 96u, 127u, 490u, 1000u, 1046528u}) {
            for (unsigned count = 1; count <= 129; ++count) {
                for (unsigned off = 0; off < count;) {
                    LongKvBatch batch(start + off, count - off, cr);
                    CHECK(batch.rows && batch.rows <= 64 && off + batch.rows <= count);
                    CHECK(batch.slots() <= batch.rows * 640);
                    for (unsigned i = 0; i < batch.rows; ++i) {
                        unsigned row = off + i, pos = start + row;
                        unsigned old_base = row / 32 * 32;
                        unsigned old_rows = std::min(32u, count - old_base);
                        unsigned end = start + old_base + old_rows;
                        CHECK((batch.rows < 16) == (old_rows < 16));
                        CHECK((batch.rows > 16) == (old_rows > 16));
                        CHECK(batch.stride == std::min(end, 128u) +
                              (cr ? std::min(end / cr, 512u) : 0));
                        auto layout = batch.row(i);
                        unsigned windows = std::min(pos + 1, 128u);
                        CHECK(layout.windows == windows);
                        CHECK(layout.picks == (cr ? std::min((pos + 1) / cr, 512u) : 0));
                        CHECK(batch.window_start + layout.window == pos + 1 - windows);
                        CHECK(layout.window + windows <= batch.span);
                        CHECK(layout.selected >= batch.span);
                        CHECK(layout.selected + layout.picks <= batch.slots());
                        if (i) CHECK(batch.row(i - 1).selected + batch.row(i - 1).picks <=
                                     layout.selected);
                    }
                    off += batch.rows;
                }
            }
        }
    }
    LongKvBatch full(1046528, 2048, 1);
    CHECK(full.rows == 64 && full.span == 191 && full.slots() == 32959);
}

static void test_workspace_bounds() {
    CHECK(kAttnBatchRows == 4096 && kMoeGroupedMaxRows == 4096);
    CHECK(kAttnBatchWidth >= 2 * kAttnBatchRows);
    CHECK(hm_moe_grouped_scratch_bytes(4096, kHidden, kMoeInter/3, kExperts) > 0);
    CHECK(index_chunk_rows(1048576, false) >= 32);
    CHECK(index_chunk_rows(1048576, true) == 64);
    CHECK(hm_select_scratch_bytes(32, 1048576, 0) == 33554688);
    CHECK(hm_select_scratch_bytes(32, 1048576, 0) <= kIndexScratchBytes);
    CHECK(kAttnLongRowBatch == 64);
    CHECK(kTmpBf16Bytes >= 64u * 1024u * 1024u);
    StepPlan max_plan;
    max_plan.rows.resize(kMaxRows);
    max_plan.slots.resize(HM_STEP_MAX_SLOTS);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(max_plan, words) == HM_ENGINE_OK && words.size() == kMaxPlanWords);
    CHECK(kSeqPageTableTmpRows == 64);
    CHECK(kSeqPageTableTmpBytes >= 64u * size_t(kPageTableStride) * 4u);
    CHECK(kEngramChunkRows == 256);
    CHECK(hm_moe_decode_dedup_scratch_bytes(kDedupChunkRows, kHidden, kMoeInter/3, kExperts, kTopK));
    CHECK(hm_moe_decode_dedup_scratch_bytes(kDflyRows, kHidden, kMoeInter/3, kMtpExperts, kMtpTopK));
    CHECK(size_t(kEngramChunkRows)*25600*4 <= kRdmaMaxPayload);
    CHECK(kLogitBytes == size_t(129)*43104*4);
    CHECK(kSpecSnapBytes <= 6*1024*1024);
    CHECK(kSpecSnapCompSaveOff >= kSpecSnapWinBytes+kSpecSlots*kSpecSnapCompBytes);
    std::vector<uint8_t> snap(kSpecSnapBytes);
    auto *begin = reinterpret_cast<float *>(snap.data()+kSpecSnapCompSaveOff);
    constexpr unsigned plane = 129*kKVDim;
    for (unsigned i = 0; i < 3; ++i) {
        CHECK(spec_comp_save_kv(snap.data(), i) == begin+i*plane);
        CHECK(spec_comp_save_gate(snap.data(), i) == begin+(3+i)*plane);
    }
    CHECK(reinterpret_cast<uint8_t *>(begin+6*plane) == snap.data()+snap.size());
    CHECK(size_t(kEngramChunkRows) * 25600u * 4u <= kTmpF32Bytes);
    CHECK(kEngramKvBytes >= size_t(kEngramChunkRows) * 25600u * 2u);
    CHECK(kEngramPayloadBytes >= size_t(kEngramChunkRows) * 8u * HM_ENGRAM_ROW_SLOT_BYTES);
    CHECK(kEngramEmbedBytes >= size_t(kEngramChunkRows) * 2048u * 2u);
    CHECK(size_t(kAttnLongRowBatch) * size_t(kWindow + kIndexTopK) * kHeadDim * 2u <=
          kTmpBf16Bytes);
    CHECK(size_t(kApplyWoAChunkRows) * (4096u + 1024u) * 2u <= kTmpBf16Bytes);
    CHECK(size_t(kAttnBatchRows) * (kWindow + kIndexTopK) * 4u == kAttnIdxBatchBytes);
    /* Transport PREFILL_RS_BF16_AG uses the same BF16 RNE rounding as the runtime cast
     * kernel for every finite value and infinity (both canonicalize NaN differently). */
    auto rounding_matches = [](uint32_t u) {
        float f = 0.f;
        std::memcpy(&f, &u, 4);
        return hm_rdma_f32_to_bf16_rne(f) == f32_to_bf16(f);
    };
    const uint32_t fixed[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x00008000u, 0x0000ffffu,
        0x00800000u, 0x3f800000u, 0xbf800000u, 0x3f808000u, 0x3f818000u,
        0x3f807fffu, 0x3f808001u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u,
        0xff800000u};
    for (uint32_t u : fixed) CHECK(rounding_matches(u));
    Rng rng(0x5eed1234ULL);
    for (int i = 0; i < 200000; ++i) {
        uint32_t u = uint32_t(rng.next() >> 32);
        if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) continue;
        CHECK(rounding_matches(u));
    }
}

// Reuse the same executable across pair parity, physical pages and ring wraps.
// Compare packed MLA output with the eager, variable-width path byte for byte.
static void test_device_graphs() {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    Engine &e = gpu.e;
    hipStream_t stream;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    e.stream = stream;
    e.device_error = gpu.upload(std::vector<unsigned>{0});
    ops::set_ctx(stream,e.device_error);
    e.decode = gpu.alloc<DecodeState>(1);
    e.group_last_dev = gpu.alloc<unsigned>(16);
    e.group_start_dev = gpu.alloc<unsigned>(16);
    e.seq_page_table_tmp = gpu.alloc<unsigned>(16*ops::kDecodePages);
    e.row_pos_dev = gpu.alloc<unsigned>(16);
    e.attn_idx = gpu.alloc<int32_t>(656);
    e.attn_idx_batch = gpu.alloc<int32_t>(16*640);
    e.attn_kv = gpu.alloc<uint16_t>(656*kKVDim);
    e.window_tmp = gpu.alloc<uint8_t>(144*kWindowBytes);
    e.dfly_topk_save = gpu.alloc<int32_t>(3*kSpecCompMaxRows*kIndexTopK);
    auto *picks = gpu.alloc<int32_t>(3*kIndexTopK);
    e.kv_page_slot_count = 4;
    std::vector<uint8_t> pages(4*HM_KV_PAGE_BYTES,0x38);
    for (unsigned i = 0; i < pages.size(); ++i)
        if (i%HM_KV_PAGE_BYTES < HM_PAGE_KEY_OFFSET && i%HM_KV_PAGE_BYTES%HM_LATENT_BYTES < 256)
            pages[i] = 17*(1+i/HM_KV_PAGE_BYTES);
    e.kv_pages = gpu.upload(pages);
    auto *tables = gpu.upload(std::vector<unsigned>{3,1,0,2,1,0,2,3});
    std::vector<uint8_t> ring(2*kSpecSnapWinBytes,127);
    for (unsigned i = 0; i < ring.size(); ++i)
        if (i%kWindowBytes < kKVDim) ring[i] = 0x20+(i/19)%30;
    e.window_ring = gpu.upload(ring);
    e.packed_qkv = gpu.upload(std::vector<uint8_t>(ring.begin()+11*kWindowBytes,ring.begin()+27*kWindowBytes));
    constexpr unsigned heads = 24;
    std::vector<uint16_t> query(16*heads*kKVDim);
    for (unsigned i = 0; i < query.size(); ++i) query[i] = f32_to_bf16((int(i%23)-11)/16.f);
    hm_attention a{};
    a.q = gpu.upload(query);
    a.positions = e.row_pos_dev;
    a.kv = e.attn_kv;
    a.indices = e.attn_idx_batch;
    a.sink = gpu.upload(std::vector<float>(heads,0.25f));
    a.heads = heads;
    auto *out = gpu.alloc<uint8_t>(16*heads*kWindowBytes);
    auto *ref = gpu.alloc<uint8_t>(16*heads*kWindowBytes);
    hm_context ctx{stream,e.device_error};
    for (unsigned m : kDecodeRows) for (unsigned layer : {0u,14u,36u}) {
        unsigned cr = compress_ratio(layer), src = layer == 14 ? HM_SOURCE_14 : HM_SOURCE_20;
        unsigned groups = cr == 2 ? (m+1)/2 : m;
        a.m = m;
        a.layer = layer;
        DecodeGraph graph;
        for (unsigned pos : {0u,1u,126u,127u,128u,255u,512u-m}) {
            DecodeState d(pos,m);
            d.table = tables+4*(pos%2);
            d.ring = e.window_ring+(pos%2)*kSpecSnapWinBytes;
            d.picks = picks;
            CHECK(hipMemcpyAsync(e.decode,&d,sizeof(d),hipMemcpyHostToDevice,stream) == hipSuccess);
            unsigned positions[16];
            for (unsigned r = 0; r < m; ++r) positions[r] = pos+r;
            CHECK(hipMemcpyAsync(e.row_pos_dev,positions,4*m,hipMemcpyHostToDevice,stream) == hipSuccess);
            ops::window_build_temp(e.window_tmp,d.ring+layer*kWindow*kWindowBytes,e.packed_qkv,
                                   d.start,pos,m,nullptr,nullptr);
            ops::attention_kv_build(e.window_tmp,d.span,e.kv_pages,d.table,4,src,nullptr,
                                    d.groups(cr),e.attn_kv,e.attn_idx);
            a.width = std::min(pos+m,unsigned(kWindow))+d.groups(cr);
            a.n = d.span+d.groups(cr);
            a.output = ref;
            ops::shared_kv_indices(e.attn_idx_batch,e.row_pos_dev,m,a.width,d.start,d.span,cr,nullptr,e.attn_idx);
            CHECK(hm_sparse_mla(ctx,a) == HM_OK);
            if (!graph.exec) {
                CHECK(graph.begin(stream) == HM_ENGINE_OK);
                if (cr) ops::decode_groups(e,cr,groups);
                ops::decode_gather(e,layer,src,m,layer == 36 ? 2 : -1);
                a.output = out;
                a.width = decode_width(cr);
                a.n = a.width+m-1;
                CHECK(hm_sparse_mla(ctx,a) == HM_OK);
                CHECK(graph.end(stream,HM_ENGINE_OK) == HM_ENGINE_OK);
            }
            CHECK(graph.replay(stream) == HM_ENGINE_OK);
            CHECK(check_device_error(e) == HM_ENGINE_OK);
            std::vector<uint8_t> got(m*heads*kWindowBytes), want(got.size());
            CHECK(hipMemcpy(got.data(),out,got.size(),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(hipMemcpy(want.data(),ref,want.size(),hipMemcpyDeviceToHost) == hipSuccess);
            CHECK(got == want);
            if (cr) {
                unsigned table[64], last[16];
                CHECK(hipMemcpy(table,e.seq_page_table_tmp,groups*16,hipMemcpyDeviceToHost) == hipSuccess);
                CHECK(hipMemcpy(last,e.group_last_dev,groups*4,hipMemcpyDeviceToHost) == hipSuccess);
                for (unsigned i = 0; i < groups; ++i) {
                    bool empty = cr == 2 && m == 1 && !(pos%2);
                    CHECK(last[i] == (empty ? 1 : (pos/cr+i+1)*cr-1));
                    CHECK((table[i*4] == 4) == empty);
                }
            }
            if (layer == 36) {
                auto *ids = m == 1 ? picks+2*kIndexTopK :
                    e.dfly_topk_save+(2*kSpecCompMaxRows+m-1)*kIndexTopK;
                int32_t saved[kIndexTopK];
                CHECK(hipMemcpy(saved,ids,sizeof(saved),hipMemcpyDeviceToHost) == hipSuccess);
                for (unsigned i = 0; i < kIndexTopK; ++i) CHECK(saved[i] == (i < pos+m ? int(i) : -1));
            }
        }
        graph.reset();
        CHECK(!graph.exec && graph.replay(stream) == HM_ENGINE_E_PROTOCOL);
    }
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}

static void test_decode_graphs() {
    bool used[5] = {};
    for (unsigned m = 0; m <= kSpecMaxRows; ++m) {
        int shape = decode_shape(m,0);
        CHECK((shape >= 0) == (m == 1 || m == 6 || m == 8 || m == 12 || m == 16));
        if (shape < 0) continue;
        CHECK(shape < 5 && !used[shape]);
        used[shape] = true;
        CHECK(decode_shape(m,kIndexTopK-m+1) < 0);
        for (unsigned p = 0; p+m <= kIndexTopK; ++p) {
            CHECK(decode_shape(m,p) == shape);
            DecodeState d(p,m);
            CHECK(d.start == (p >= kWindow ? p+1-kWindow : 0u));
            CHECK(d.span == p+m-d.start);
            for (unsigned cr : {0u,1u,2u}) {
                unsigned groups = cr ? (p+m)/cr : 0;
                CHECK(d.groups(cr) == groups);
                unsigned width = decode_width(cr);
                CHECK(width <= kWindow+kIndexTopK);
                CHECK(d.span+groups <= width+m-1);
                std::array<int32_t,kWindow+kIndexTopK+16> index;
                for (unsigned i = 0; i < d.span+groups; ++i) index[i] = int(i);
                for (unsigned r : {0u,m-1}) {
                    unsigned pos = p+r;
                    unsigned win = std::min(pos+1,unsigned(kWindow));
                    unsigned live = win+(cr ? (pos+1)/cr : 0);
                    for (unsigned i = 0; i < width; ++i) {
                        int ref = i < win ? int(pos+1-win-d.start+i)
                                : i < live ? int(d.span+i-win) : -1;
                        CHECK(ops::shared_kv_index(pos,i,d.start,d.span,cr,nullptr,index.data()) == ref);
                    }
                }
            }
        }
    }
    CHECK(decode_shape(1,UINT32_MAX) < 0);
}

static void test_device_draft_batch(const DraftBatch &batch) {
    if (!gpu_tests()) return;
    oracle::DeviceOracle gpu;
    auto &e = gpu.e;
    e.group_start_dev = gpu.alloc<unsigned>(batch.rows);
    e.group_last_dev = gpu.alloc<unsigned>(batch.rows);
    ops::draft_metadata(e,batch);
    auto tokens = gpu.download(e.group_start_dev,batch.rows);
    auto positions = gpu.download(e.group_last_dev,batch.rows);

    // Encode slot, stage and ring index directly into each key. The sequence
    // order differs from the slot order and some sequences wrap the window.
    std::vector<uint16_t> rings(kMaxSeqSlots*kMtpStages*kWindow*kKVDim);
    std::vector<uint16_t> values(batch.rows*kKVDim);
    for (unsigned i = 0; i < rings.size(); ++i) rings[i] = i/kKVDim;
    for (unsigned i = 0; i < values.size(); ++i) values[i] = 0x8000+i/kKVDim;
    e.mtp_ring = reinterpret_cast<uint8_t *>(gpu.upload(rings));
    e.kv_full = gpu.upload(values);
    e.attn_kv = gpu.alloc<uint16_t>(batch.size*batch.width*kKVDim);
    e.attn_idx_batch = gpu.alloc<int32_t>(batch.rows*batch.width);
    for (unsigned stage = 0; stage < kMtpStages; ++stage) {
        ops::draft_context(e,batch,stage);
        auto keys = gpu.download(e.attn_kv,batch.size*batch.width*kKVDim);
        auto ids = gpu.download(e.attn_idx_batch,batch.rows*batch.width);
        for (unsigned i = 0; i < batch.size; ++i) {
            const auto &s = batch.slots[i];
            unsigned n = std::min(s.pos,unsigned(kWindow));
            for (unsigned r = 0; r < s.count; ++r) {
                CHECK(tokens[s.base+r] == (r ? kNoiseToken : s.anchor));
                CHECK(positions[s.base+r] == s.pos+r);
                for (unsigned j = 0; j < batch.width; ++j) {
                    int key = j < n+s.count ? int(i*batch.width+j) : -1;
                    CHECK(ids[(s.base+r)*batch.width+j] == key);
                }
            }
            for (unsigned j = 0; j < n+s.count; ++j) {
                unsigned want = j < n ? (s.slot*kMtpStages+stage)*kWindow+(s.pos-n+j)%kWindow
                                      : 0x8000+s.base+j-n;
                for (unsigned d = 0; d < kKVDim; ++d)
                    CHECK(keys[(i*batch.width+j)*kKVDim+d] == want);
            }
        }
    }
}

static void test_draft_batch() {
    Engine e;
    SeqState seq[16];
    DraftRequest requests[16];
    for (unsigned i = 0; i < 16; ++i) {
        auto &s = seq[i];
        s.slot = int(25-i);
        s.processed = i*31+1;
        s.sp.temperature = 0;
        s.sp.flags = 1;
        s.pending_draft_count = 4;
        s.pending_q_probs.push_back(1);
        requests[i] = {&s,400+i};
    }
    DraftBatch b;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK);
    CHECK(!b.size && !b.rows);
    e.adaptive = false;
    e.dspark_k = 2;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK);
    CHECK(b.size == 16 && b.rows == 32 && b.width == 130);
    for (unsigned i = 0; i < 16; ++i) {
        const auto &s = seq[i];
        auto a = b.slots[i];
        CHECK(a.base == 2*i && a.count == 2 && a.anchor == 400+i && a.slot == 25-i);
        CHECK(a.pos == s.processed && a.key(0) == (a.pos > kWindow ? a.pos%kWindow : 0));
        CHECK(a.key(a.window()) == kWindow && a.key(a.window()+1) == kWindow+1);
        CHECK(a.key(a.window()+2) == UINT32_MAX);
        CHECK(!s.pending_draft_count && s.pending_q_probs.empty() && !s.suffix_hit);
    }
    test_device_draft_batch(b);
    e.adaptive = true;
    e.dspark_k = 5;
    seq[1].ema_accept = 2.19f;
    seq[2].ema_accept = 3.2f;
    seq[3].ema_accept = 2.2f;
    seq[4].sp.max_tokens = 2;
    seq[5].processed = HM_CONTEXT_MAX-1;
    for (unsigned i = 0; i < 60; ++i) seq[6].history.append(i%20);
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK);
    CHECK(!b.size && !b.rows);
    CHECK(seq[6].suffix_hit && seq[6].pending_draft_count == 16 && seq[6].pending_drafts[0] == 0);
    CHECK(plan_drafts(e,{requests,7},7,b) == HM_ENGINE_OK);
    CHECK(b.size == 4 && b.rows == 4 && b.slots[1].slot == 23);
    CHECK(b.slots[2].count == 1 && b.slots[3].count == 1);
    test_device_draft_batch(b);
    CHECK(seq[6].suffix_hit && seq[6].pending_draft_count == 1);
    CHECK(!seq[1].pending_draft_count && !seq[5].pending_draft_count);
    SeqState capped;
    for (unsigned i = 0; i < 16; ++i) capped.observe(2,2);
    CHECK(capped.draft_cap(4,true) == 1);
    capped.observe(2,1);
    capped.observe(2,1);
    CHECK(capped.draft_cap(4,true) == 0);
    seq[0].observe(3,3);
    seq[0].observe(3,3);
    CHECK(seq[0].draft_cap(1,true) == kSpecMaxDrafts);
    CHECK(seq[0].draft_cap(2,true) == 3 && seq[0].draft_cap(3,true) == 2);
    for (unsigned i = 4; i <= 64; ++i) CHECK(seq[0].draft_cap(i,true) == unsigned(i < 8));
    for (int i = 0; i < 6; ++i) seq[0].observe(6,1);
    CHECK(seq[0].draft_cap(8,true) == 0 && seq[0].draft_cap(4,true) == 0);
    e.adaptive = false;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK && b.slots[0].count == 5);
    seq[5].processed = 100;
    seq[4].sp.max_tokens = 0;
    e.suffix_limit = 0;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_OK && b.rows == 80 && b.size == 16);
    CHECK(propose_batch(e,requests,16,1) == HM_ENGINE_E_PROTOCOL);
    requests[0].anchor = kVocab;
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_E_PROTOCOL);
    requests[0] = requests[1];
    CHECK(plan_drafts(e,requests,16,b) == HM_ENGINE_E_PROTOCOL);
}

static void test_engram_worker() {
    Engine e;
    auto gather = [](hm_engram_reader_t *, const hm_engram_tier0_t *, hm_engram_cache_t *,
                     const uint64_t *ids, uint32_t rows, hm_engram_row_t *out, uint64_t) {
        if (*ids == UINT64_MAX) return HM_TRANSPORT_E_IO;
        for (unsigned i = 0; i < rows*8; ++i) {
            std::memset(out[i].payload, int(ids[i]&255), HM_ENGRAM_ROW_SLOT_BYTES);
        }
        return HM_TRANSPORT_OK;
    };
    auto &worker = e.prefetch;
    worker.start(e,gather);
    const void *buffers[2]{};
    for (unsigned n = 0; n < 1000; ++n) {
        auto &job = worker.next();
        unsigned rows = n ? (n%17)+1 : kMaxRows;
        if (n < 2) buffers[n] = job.payloads[0].data();
        CHECK(buffers[n%2] == job.payloads[0].data());
        for (unsigned li = 0; li < 2; ++li)
            for (unsigned i = 0; i < rows*8; ++i) job.ids[li][i] = i+n+li;
        if (n%13 == 1) job.ids[0][0] = UINT64_MAX;
        if (n%13 == 2) job.ids[1][0] = UINT64_MAX;
        worker.post(rows);
        for (unsigned li = 0; li < 2; ++li) {
            bool ok = n%13 != 1 && (!li || n%13 != 2);
            CHECK(job.wait(li) == ok);
            if (ok) CHECK(job.payloads[li][rows*8*HM_ENGRAM_ROW_SLOT_BYTES-1] ==
                          uint8_t(rows*8-1+n+li));
        }
    }
    CHECK(buffers[0] != buffers[1]);
    worker.next();
    worker.post(2);
    worker.stop();
    worker.stop();
    worker.start(e,gather);
    worker.stop();
}

static void test_switches() {
    for (auto name : {"HALOMESH_HIP_GRAPHS", "HALOMESH_BATCH_SPEC_ADAPTIVE", "HALOMESH_GPU_SPIN_SYNC"}) {
        const char *old = std::getenv(name);
        const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
        Engine e;
        for (auto bad : {"", "2", "-1", "true", "0x1", "1 "}) {
            CHECK(setenv(name, bad, 1) == 0);
            CHECK(!runtime_options(e));
        }
        auto enabled = [&] { return std::string_view(name) == "HALOMESH_HIP_GRAPHS" ?
            e.hip_graphs : std::string_view(name) == "HALOMESH_GPU_SPIN_SYNC" ? e.gpu_spin_sync : e.adaptive; };
        CHECK(setenv(name, "1", 1) == 0 && runtime_options(e) && enabled());
        CHECK(setenv(name, "0", 1) == 0 && runtime_options(e) && !enabled());
        CHECK(unsetenv(name) == 0 && runtime_options(e) && enabled());
        if (saved) CHECK(setenv(name, saved->c_str(), 1) == 0);
    }
}

static void test_dspark_options() {
    const char *name = "HALOMESH_DSPARK_K";
    const char *old = std::getenv(name);
    const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;
    Engine engine;
    for (auto invalid : {"", "0", "6", "-1", "3a"}) {
        CHECK(setenv(name, invalid, 1) == 0);
        CHECK(!runtime_options(engine));
    }
    for (unsigned count = 1; count <= 5; ++count) {
        CHECK(setenv(name, std::to_string(count).c_str(), 1) == 0);
        CHECK(runtime_options(engine) && engine.dspark_k == count);
        CHECK(hm_moe_decode_dedup_scratch_bytes(count, kHidden, kMoeInter/3, 128, 3) > 0);
    }
    CHECK(unsetenv(name) == 0);
    Engine defaults;
    CHECK(runtime_options(defaults) && defaults.dspark_k == 5);
    if (saved) CHECK(setenv(name, saved->c_str(), 1) == 0);

    const char *suffix = "HALOMESH_SUFFIX_MAX_K";
    const char *value = std::getenv(suffix);
    const std::optional<std::string> previous = value ? std::optional<std::string>(value) : std::nullopt;
    CHECK(setenv(suffix, "128", 1) == 0);
    CHECK(runtime_options(engine) && engine.suffix_limit == 128);
    CHECK(setenv(suffix, "129", 1) == 0);
    CHECK(!runtime_options(engine));
    CHECK((previous ? setenv(suffix, previous->c_str(), 1) : unsetenv(suffix)) == 0);
}

// Keep HIP copies, events and the real reduction worker. Stand in for two
// zero-valued peers so the oracle needs no NIC or model deployment.
struct LocalReduction {
    std::vector<float> tx;
    std::vector<uint16_t> result;
    unsigned calls = 0;
};
extern "C" hm_transport_status_t __wrap_hm_rdma_engine_acquire_ex(hm_rdma_engine_t *rdma,
        unsigned bytes, unsigned mode, unsigned, unsigned, unsigned, hm_rdma_collective_t *c) {
    auto &local = *reinterpret_cast<LocalReduction *>(rdma);
    bool fp32 = mode == bf16_mode(bytes/4,true);
    CHECK(fp32 || mode == bf16_mode(bytes/4,false));
    local.tx.resize(bytes/4);
    local.result.resize(bytes/4);
    c->payload_bytes = bytes;
    c->mode = mode;
    c->input_bytes = fp32 ? bytes : bytes/2;
    c->output_bytes = bytes/2;
    c->input_dtype = fp32 ? HM_RDMA_DTYPE_FP32 : HM_RDMA_DTYPE_BF16;
    c->output_dtype = HM_RDMA_DTYPE_BF16;
    c->tx = local.tx.data();
    c->result = local.result.data();
    return HM_TRANSPORT_OK;
}
extern "C" hm_transport_status_t __wrap_hm_rdma_engine_allreduce(hm_rdma_engine_t *rdma,
        hm_rdma_collective_t *c) {
    auto &local = *reinterpret_cast<LocalReduction *>(rdma);
    ++local.calls;
    if (c->input_dtype == HM_RDMA_DTYPE_FP32)
        std::transform(local.tx.begin(),local.tx.end(),local.result.begin(),f32_to_bf16);
    else std::memcpy(local.result.data(),c->tx,c->output_bytes);
    return HM_TRANSPORT_OK;
}

struct ReductionOracle : oracle::DeviceOracle {
    LocalReduction local;
    hipStream_t stream;
    hipEvent_t produced, consumed;
    ReductionOracle() {
        CHECK(hipStreamCreate(&stream) == hipSuccess);
        CHECK(hipEventCreate(&produced) == hipSuccess && hipEventCreate(&consumed) == hipSuccess);
        e.stream = stream;
        e.produced = produced;
        e.consumed = consumed;
        e.rdma_zero_copy = false;
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&local);
        e.fabric.connected = true;
        e.device_error = upload(std::vector<unsigned>{0});
        ops::set_ctx(stream,e.device_error);
    }
    ~ReductionOracle() {
        stop_prefill_worker(e);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        CHECK(hipEventDestroy(produced) == hipSuccess && hipEventDestroy(consumed) == hipSuccess);
        CHECK(hipStreamDestroy(stream) == hipSuccess);
    }
};

static void test_multi_attention() {
    for (unsigned cr : {0u,1u,2u}) {
        AttentionBatch batch;
        for (unsigned i = 0; i < 64; ++i) {
            unsigned pos = i*2;
            CHECK(batch.append({i,i,1,pos,int(63-i)},cr));
            const auto &a = batch.entries[i];
            CHECK(a.slot == 63-i && a.span == pos+1 && a.start == 0);
            CHECK(a.groups == (cr ? (pos+1)/cr : 0));
            CHECK(a.offset+a.span+a.groups == batch.keys && batch.width == a.span+a.groups);
        }
        CHECK(!batch.append({0,64,1,0,0},cr));
    }
    AttentionBatch overflow;
    CHECK(!overflow.append({0,0,1,HM_CONTEXT_MAX-1,0},2));
    CHECK(overflow.append({0,0,3,127,0},2));
    CHECK(overflow.append({1,3,2,130,1},2));
    CHECK(overflow.entries[1].start == 3 && overflow.entries[1].span == 129);
    CHECK(overflow.keys == 130+65+129+66 && overflow.width == 194);
    if (!gpu_tests()) return;

    ReductionOracle gpu;
    auto &e = gpu.e;
    constexpr unsigned rows = 6, heads = 16, slots = 3;
    const Run runs[] = {{0,0,1,0,2},{1,1,3,127,0},{2,4,2,130,1}};
    SeqState seq[slots];
    std::vector<unsigned> tables(slots*kPageTableStride,UINT32_MAX), pos;
    for (const auto &r : runs) {
        auto &s = seq[r.seqslot];
        s.slot = r.seqslot;
        s.pages = {unsigned(2*s.slot),unsigned(2*s.slot+1)};
        std::copy_n(s.pages.data(),2,tables.data()+s.slot*kPageTableStride);
        for (unsigned i = 0; i < r.count; ++i) pos.push_back(r.p0+i);
    }
    for (auto &s : seq) e.slot_seq.push_back(&s);
    e.plan.slots.resize(slots);
    e.row_pos_dev = gpu.upload(pos);
    e.page_table_dev = gpu.upload(tables);
    e.seq_page_table_tmp = gpu.alloc<unsigned>(rows*kPageTableStride);
    e.kv_page_slot_count = slots*2;
    e.kv_pages = gpu.alloc<uint8_t>(slots*2*HM_KV_PAGE_BYTES);
    e.comp_state = gpu.alloc<float>(slots*12*kKVDim);
    e.comp_in = gpu.alloc<uint16_t>(rows*kKVDim);
    e.comp_latent = gpu.alloc<uint16_t>(rows*kKVDim);
    e.comp_key = gpu.alloc<uint16_t>(rows*kIndexDim);
    e.comp_kv_f32 = gpu.alloc<float>(rows*kKVDim);
    e.comp_gate_f32 = gpu.alloc<float>(rows*kKVDim);
    e.comp_kv_pairs = gpu.alloc<float>((rows+1)*kKVDim);
    e.comp_gate_pairs = gpu.alloc<float>((rows+1)*kKVDim);
    e.group_start_dev = gpu.alloc<unsigned>(rows);
    e.group_last_dev = gpu.alloc<unsigned>(rows);
    e.topk_pos = gpu.alloc<unsigned>(rows*kIndexTopK);
    e.cand_ids = gpu.alloc<unsigned>(rows*kCandidateBlocks);
    e.qr_full = gpu.alloc<uint16_t>(rows*kQLora);
    e.q_buf = gpu.alloc<uint16_t>(rows*heads*kHeadDim);
    e.kv_full = gpu.alloc<uint16_t>(rows*kKVDim);
    e.packed_qkv = gpu.alloc<uint8_t>(rows*kWindowBytes);
    e.window_tmp = gpu.alloc<uint8_t>((rows+kWindow)*kWindowBytes);
    e.window_ring = gpu.alloc<uint8_t>(slots*kSpecSnapWinBytes);
    e.spec_snap = gpu.alloc<uint8_t>(kSpecSnapBytes);
    e.attn_kv = gpu.alloc<uint16_t>(kAttnBatchWidth*kKVDim);
    e.attn_idx = gpu.alloc<int32_t>(kAttnBatchWidth);
    e.attn_idx_batch = gpu.alloc<int32_t>(rows*(kIndexTopK+kWindow));
    e.attn_packed = gpu.alloc<uint8_t>(rows*heads*kWindowBytes);
    e.attn_out_x = gpu.alloc<uint16_t>(rows*kHidden);
    e.tmp_bf16 = gpu.alloc<uint16_t>(rows*kHidden);
    auto matrix = [&](unsigned n, unsigned k) {
        std::vector<uint16_t> data(n*k);
        for (unsigned i = 0; i < data.size(); ++i)
            data[i] = f32_to_bf16(k == 1 ? 1.f : float(int(i%31)-15)/1024);
        TensorRef w;
        w.ptr = reinterpret_cast<const uint8_t *>(gpu.upload(data));
        w.rows = n;
        w.cols = k;
        w.replicated = true;
        return w;
    };
    ModelWeights::LayerW l{};
    l.local_heads = heads;
    l.n_groups = heads/kHeadsPerGroup;
    l.wq_a = matrix(kQLora,kHidden);
    l.wq_b = matrix(heads*kHeadDim,kQLora);
    l.wkv = l.comp_wkv = l.comp_wgate = matrix(kKVDim,kHidden);
    l.idx_wk = matrix(kIndexDim,kKVDim);
    l.q_norm = l.kv_norm = l.idx_k_norm = l.comp_norm = matrix(kQLora,1);
    l.wo_a = matrix(l.n_groups*kOLora,kGroupRows);
    l.wo_b = matrix(kHidden,l.n_groups*kOLora);
    l.sink.ptr = reinterpret_cast<uint8_t *>(gpu.upload(std::vector<float>(heads)));
    auto *x = reinterpret_cast<const uint16_t *>(matrix(rows,kHidden).ptr);
    std::vector<uint8_t> ring(slots*kSpecSnapWinBytes);
    for (unsigned i = 0; i < ring.size(); ++i)
        ring[i] = i%kWindowBytes < 512 ? 0x28+(i/kWindowBytes)%17 : 127;
    for (int layer : {0,2,20}) {
        auto reset = [&] {
            CHECK(hipMemcpy(e.window_ring,ring.data(),ring.size(),hipMemcpyHostToDevice) == hipSuccess);
            CHECK(hipMemset(e.kv_pages,0x38,slots*2*HM_KV_PAGE_BYTES) == hipSuccess);
            CHECK(hipMemset(e.comp_state,0,slots*12*kKVDim*sizeof(float)) == hipSuccess);
        };
        reset();
        const uint16_t *direct = nullptr;
        e.plan.spec_verify = true;
        CHECK(do_attention_layer(e,l,layer,rows,x,runs,0,&direct,nullptr) == HM_ENGINE_OK);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        auto batched = gpu.download(direct,rows*kHidden);
        auto state = gpu.download(e.comp_state,slots*12*kKVDim);
        auto updated = gpu.download(e.window_ring,ring.size());
        auto pages = gpu.download(e.kv_pages,slots*2*HM_KV_PAGE_BYTES);
        auto saved = gpu.download(e.spec_snap+layer*kWindow*kWindowBytes,rows*kWindowBytes);
        for (const auto &r : runs) {
            if (r.count == 1) continue;
            for (unsigned j = 0; j < r.count; ++j) {
                unsigned p = r.p0+j;
                auto start = (r.seqslot*kLayers+layer)*kWindow+p%kWindow;
                for (unsigned d = 0; d < kWindowBytes; ++d)
                    CHECK(saved[(r.row0+j)*kWindowBytes+d] == (p < kWindow ? 0 : ring[start*kWindowBytes+d]));
            }
        }
        reset();
        e.plan.spec_verify = false;
        for (auto r : runs) {
            unsigned base = r.row0;
            r.row0 = 0;
            CHECK(do_attention_layer(e,l,layer,r.count,x+base*kHidden,{&r,1},base,&direct,nullptr)
                  == HM_ENGINE_OK);
            CHECK(check_device_error(e) == HM_ENGINE_OK);
            auto one = gpu.download(direct,r.count*kHidden);
            CHECK(std::equal(one.begin(),one.end(),batched.begin()+base*kHidden));
        }
        CHECK(gpu.download(e.window_ring,ring.size()) == updated);
        CHECK(gpu.download(e.comp_state,state.size()) == state);
        CHECK(gpu.download(e.kv_pages,pages.size()) == pages);
    }
}

static void test_engram_pipeline() {
    Engine empty;
    TensorRef none;
    EngramPrefetch::Job job;
    CHECK(apply_engram(empty,0,none,none,none,none,257,nullptr,nullptr,job,0) == HM_ENGINE_E_LOAD);
    if (!gpu_tests()) return;
    ReductionOracle gpu;
    auto &e = gpu.e;
    constexpr unsigned rows = 2*kEngramChunkRows+3, base = 7;
    e.eng_reader[0] = reinterpret_cast<hm_engram_reader_t *>(&job);
    e.eng_payload_dev = gpu.alloc<uint8_t>(kEngramPayloadBytes);
    e.eng_embed = gpu.alloc<uint16_t>(kEngramEmbedBytes/2);
    e.eng_kv_bf16 = gpu.alloc<uint16_t>(kEngramKvBytes/2);
    e.tmp_f32 = gpu.alloc<float>(kTmpF32Bytes/4);
    e.row_mask_dev = gpu.upload(std::vector<uint8_t>(rows+base,1));
    auto *x = gpu.upload(std::vector<uint16_t>(rows*kHcDim,f32_to_bf16(1.f)));
    auto *y = gpu.alloc<uint16_t>(rows*kHcDim);
    TensorRef w, scales, norm;
    w.ptr = gpu.upload(std::vector<uint8_t>(25600*2048,0x38));
    scales.ptr = gpu.upload(std::vector<uint8_t>(800*64,116));
    norm.ptr = reinterpret_cast<uint8_t *>(x);
    job.ready[0] = 1;
    job.payloads[0].resize((rows+base)*8*HM_ENGRAM_ROW_SLOT_BYTES);
    for (unsigned i = 0; i < (rows+base)*8; ++i) {
        auto *slot = job.payloads[0].data()+i*HM_ENGRAM_ROW_SLOT_BYTES;
        std::fill_n(slot,256,0x28+(i/8)%23);
        std::fill_n(slot+256,8,127);
    }
    auto execute = [&] {
        CHECK(apply_engram(e,0,w,scales,norm,norm,rows,x,y,job,base) == HM_ENGINE_OK);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        return gpu.download(y,rows*kHcDim);
    };
    e.pingpong = false;
    auto reference = execute();
    CHECK(reference[0] != reference[kEngramChunkRows*kHcDim]);
    e.pingpong = true;
    start_prefill_worker(e);
    CHECK(execute() == reference && gpu.local.calls == 6);
}

static void test_spin_sync() {
    Engine e;
    CHECK(e.gpu_spin_sync && !e.gpu_sync_flag);
    if (!gpu_tests()) return;
    hipStream_t stream;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    e.stream = stream;
    CHECK(init_gpu_sync(e) == HM_ENGINE_OK && e.gpu_sync_flag);
    oracle::DeviceOracle gpu;
    e.tmp_u32 = gpu.alloc<unsigned>(16);
    CHECK(hipHostMalloc(&e.arg_host_buf,64,hipHostMallocCoherent) == hipSuccess);
    CHECK(sync_producer(e,65537) && !e.gpu_sync_seq);
    for (unsigned i = 1; i <= 32; ++i) {
        CHECK(hipMemsetAsync(e.tmp_u32,i,64,stream) == hipSuccess);
        CHECK(readback_args(e,8) == HM_ENGINE_OK);
        CHECK(e.gpu_sync_seq == i && __atomic_load_n(e.gpu_sync_flag,__ATOMIC_ACQUIRE) == i);
        for (unsigned j = 0; j < 16; ++j) CHECK(e.arg_host_buf[j] == i*0x01010101u);
    }
    CHECK(!e.gpu_sync_timeouts);
    e.gpu_spin_sync = false;
    CHECK(sync_producer(e,1) && e.gpu_sync_seq == 32);
    CHECK(hipHostFree(e.arg_host_buf) == hipSuccess);
    CHECK(hipHostFree(e.gpu_sync_flag) == hipSuccess);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}

static void test_prefill_schedule() {
    Engine e;
    uint16_t attention = 0;
    float moe = 0;
    for (bool fp32 : {false, true}) {
        OutputReduction direct, split;
        CHECK(direct.begin(e, kHidden, fp32) == HM_ENGINE_E_RDMA);
        CHECK(direct.begin(e, 4096*kHidden, fp32) == HM_ENGINE_E_RDMA);
        CHECK(split.begin(e, 4096*kHidden+1, fp32, true) == HM_ENGINE_E_CAPACITY);
        // Without a fabric, only the handoff can fail. Compute must still get scratch.
        CHECK(split.begin(e, kHidden, fp32, true) == HM_ENGINE_OK);
        CHECK(split.dest(&attention) == &attention && split.dest(&moe) == &moe);
        CHECK(split.finish(e, fp32 ? static_cast<void *>(&moe) : &attention,
                           &attention, nullptr) == HM_ENGINE_E_RDMA);
    }
    CHECK(e.pingpong_min == 1024 && e.grouped_min == 65);
    e.plan.slots.resize(1);
    e.plan.slots[0].kind = 1;
    CHECK(!split_prefill(e,1023) && split_prefill(e,1024));
    e.pingpong_min = 1;
    CHECK(!split_prefill(e,1) && split_prefill(e,2));
    for (auto name : {"HALOMESH_MOE_GROUPED_MIN_M", "HALOMESH_PREFILL_PINGPONG_MIN"}) {
        auto *old = std::getenv(name);
        std::string saved = old ? old : "";
        bool grouped = std::strcmp(name, "HALOMESH_MOE_GROUPED_MIN_M") == 0;
        for (unsigned n : {0u, 1u, 16u, 17u, 65u, 1024u, 2048u, 4096u, 4097u}) {
            CHECK(setenv(name, std::to_string(n).c_str(), 1) == 0);
            CHECK(runtime_options(e) == (n >= (grouped ? 17u : 1u) && n <= 4096));
        }
        CHECK((old ? setenv(name, saved.c_str(), 1) : unsetenv(name)) == 0);
    }
    for (uint32_t rows : {1024u, 1025u, 1971u, 2048u, 2049u, 4095u, 4096u}) {
        PrefillSchedule schedule{rows, 2};
        CHECK(schedule.begin(0) == 0 && schedule.begin(1) == schedule.count(0));
        CHECK(schedule.count(0) <= kAttnBatchRows && schedule.count(1) <= kAttnBatchRows);
        CHECK(schedule.begin(1) + schedule.count(1) == rows);
        int pending = -1, completed[2] = {-1, -1}, kv_layer = -1, calls = 0;
        auto drain = [&] {
            if (pending >= 0) ++completed[pending];
            pending = -1;
        };
        auto status = schedule.execute([&](int layer, bool ffn, uint32_t b) {
            CHECK(b < 2 && int(b) != pending);
            if (calls) CHECK(pending == int(1-b));
            CHECK(completed[b] == layer*2 + int(ffn) - 1);
            if (!ffn && b == 0) kv_layer = layer;
            if (b == 1) CHECK(kv_layer == layer);
            CHECK(calls++ == layer*4 + int(ffn)*2 + int(b));
            drain();
            pending = int(b);
            return HM_ENGINE_OK;
        });
        drain();
        CHECK(status == HM_ENGINE_OK && calls == 160);
        CHECK(completed[0] == 79 && completed[1] == 79);
        calls = 0;
        status = schedule.execute([&](int, bool, uint32_t) {
            return ++calls == 3 ? HM_ENGINE_E_RDMA : HM_ENGINE_OK;
        });
        CHECK(status == HM_ENGINE_E_RDMA && calls == 3);
    }
}

static void test_spec_window_rollback() {
    std::vector<uint8_t> snap(kSpecSnapWinBytes);
    for (unsigned start = kWindow; start < 2*kWindow; ++start) {
        for (unsigned rows : {128u, 129u}) {
            unsigned layer = start%kLayers;
            auto *base = snap.data() + size_t(layer)*kWindow*kWindowBytes;
            for (unsigned i = 0; i < kWindow; ++i) base[i*kWindowBytes] = 255-i;
            auto *anchor = spec_window_anchor(snap.data(), layer, start, rows);
            if (anchor) *anchor = 1;
            for (unsigned keep = 1; keep <= rows; ++keep) {
                uint8_t ring[kWindow]{}, expected[kWindow]{};
                for (unsigned i = 0; i < kWindow; ++i) ring[i] = expected[i] = 255-i;
                for (unsigned i = 0; i < rows; ++i) {
                    ring[(start+i)%kWindow] = i+1;
                    if (i < keep) expected[(start+i)%kWindow] = i+1;
                }
                for (unsigned i = keep; i < rows; ++i) {
                    unsigned slot = (start+i)%kWindow;
                    ring[slot] = base[slot*kWindowBytes];
                }
                CHECK(!std::memcmp(ring, expected, sizeof(ring)));
            }
        }
    }
}

static void test_prefix_cache() {
    CHECK(hm_engine_attach_prefix(nullptr, 1, 7, nullptr, 0, nullptr) == HM_ENGINE_E_INVALID);
    hm_engine e;
    e.kv_page_slot_count = kPageTableStride;
    init_pages(e);
    std::vector<uint32_t> tokens(385);
    for (unsigned i = 0; i < tokens.size(); ++i) tokens[i] = (i*13)%kVocab;
    auto *s = new SeqState();
    s->pages.assign(kPageTableStride, UINT32_MAX);
    s->prefix.scope = 42;
    CHECK(find_prefix(e, 42, tokens.data(), 385) == kNoPrefix);
    for (unsigned i = 0; i < 3; ++i) {
        s->pages[i] = acquire_page(e);
        CHECK(s->pages[i] == i && e.kv_page_refcount[i] == 1);
        for (unsigned j = 0; j < kWindow; ++j) s->history.append(tokens[i*kWindow+j]);
        CHECK(chain_page(s->prefix.digest, tokens.data()+i*kWindow));
        auto id = reserve_prefix(e, *s);
        CHECK(id != kNoPrefix);
        pin_prefix(e, *s, id);
        e.plan.prefix_pins = 0;
        CHECK(e.kv_page_refcount[i] == 2);
        CHECK(find_prefix(e, 43, tokens.data(), 385) == kNoPrefix);
        CHECK(find_prefix(e, 42+(1ull << 48), tokens.data(), 385) == kNoPrefix);
        CHECK(find_prefix(e, 42, tokens.data(), 385) == id);
        CHECK(find_prefix(e, 42, tokens.data(), (i+1)*128) != id);
    }
    auto id = find_prefix(e, 42, tokens.data(), 385);
    e.fabric_ready = e.load_done = true;
    uint32_t matched = 999;
    CHECK(hm_engine_attach_prefix(&e, 40, 42, tokens.data(), 0, &matched) == HM_ENGINE_E_INVALID);
    CHECK(matched == 0);
    CHECK(hm_engine_attach_prefix(&e, 40, 42, tokens.data(), HM_CONTEXT_MAX+1, &matched) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix(&e, 40, 43, tokens.data(), 385, &matched) == HM_ENGINE_OK && !matched);
    CHECK(hm_engine_attach_prefix(&e, 40, 42, tokens.data(), 385, &matched) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix(&e, 41, 42, tokens.data(), 385, &matched) == HM_ENGINE_OK && matched == 384);
    hm_step_batch_t batch{};
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = 3;
    batch.step_id = 1;
    batch.n_slots = batch.n_inline_tokens = 1;
    batch.inline_tokens[0] = tokens.back();
    auto &slot = batch.slots[0];
    slot.kind = 1;
    slot.flags = 7;
    slot.seq_id = 41;
    slot.token_count = 1;
    auto *waiting = new SeqState();
    waiting->seq_id = 41;
    e.seqs.emplace(41, waiting);
    StepPlan plan, decoded;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_E_PROTOCOL);
    slot.pos = matched;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK);
    std::vector<uint32_t> words;
    CHECK(plan_build_words(plan, words) == HM_ENGINE_OK);
    plan_parse_words(words, decoded);
    CHECK(decoded.step_id && decoded.slots.size() == 1 && decoded.slots[0].pos == 384);
    CHECK(decoded.slots[0].prefix.scope == 42 && decoded.slots[0].prefix.id == id);
    CHECK(decoded.slots[0].prefix.target == 384 && decoded.prefix_pins == (uint64_t(1) << id));
    CHECK(decoded.rows.size() == 1 && decoded.rows[0].abs_pos == 384);
    ++decoded.slots[0].prefix.scope;
    e.plan = decoded;
    CHECK(restore_prefix(e, *waiting, decoded.slots[0]) == HM_ENGINE_E_PROTOCOL);
    batch.n_slots = 2;
    slot.kind = batch.slots[1].kind = 3;
    batch.slots[1].seq_id = 40;
    CHECK(step_plan_build(e, batch, plan) == HM_ENGINE_OK && !plan.prefix_pins);
    CHECK(forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_OK);
    CHECK(e.pending_prefix.empty() && !e.seqs.contains(41));
    CHECK(e.prefixes[id].pages.size() == 3);
    CHECK(e.prefixes[find_prefix(e, 42, tokens.data(), 384)].pages.size() == 2);
    for (unsigned i = 0; i < 384; ++i) {
        ++tokens[i];
        auto hit = find_prefix(e, 42, tokens.data(), 385);
        CHECK((i < 128 && hit == kNoPrefix) || (i >= 128 && hit != kNoPrefix &&
              e.prefixes[hit].pages.size() == i/kWindow));
        --tokens[i];
    }
    seq_reset(e, *s);
    CHECK(e.kv_free_pages.size() == kPageTableStride-3);
    for (unsigned i = 0; i < 2; ++i) {
        auto *attached = new SeqState();
        attached->pages.assign(kPageTableStride, UINT32_MAX);
        share_prefix(e, *attached, id);
        CHECK(attached->processed == 384 && attached->pages[3] == UINT32_MAX);
        CHECK(attached->history.at(383) == tokens[383] && e.kv_page_refcount[2] == 2);
        seq_reset(e, *attached);
        CHECK(e.kv_page_refcount[2] == 1);
    }
    e.plan.prefix_pins = uint64_t(1) << id;
    std::vector<uint32_t> pages;
    for (unsigned i = 0; i < kPageTableStride-3; ++i) pages.push_back(acquire_page(e));
    CHECK(acquire_page(e) == UINT32_MAX);
    CHECK(e.prefixes[id].pages.size() == 3);
    e.plan.prefix_pins = 0;
    for (unsigned i = 0; i < 3; ++i) pages.push_back(acquire_page(e));
    std::sort(pages.begin(), pages.end());
    for (unsigned i = 0; i < kPageTableStride; ++i) {
        CHECK(pages[i] == i && e.kv_page_refcount[i] == 1);
        release_page(e, i);
    }
    CHECK(e.kv_free_pages.size() == kPageTableStride);
    CHECK(find_prefix(e, 42, tokens.data(), 385) == kNoPrefix);
}

static void test_verify_pages(uint32_t rows) {
    Engine e;
    for (uint32_t start : {0u, 80u, 109u, 127u, 128u, HM_CONTEXT_MAX - rows}) {
        for (uint32_t keep = 1; keep <= rows; ++keep) {
            for (bool existing : {false, true}) {
                std::vector<uint32_t> pages(kPageTableStride, UINT32_MAX);
                e.kv_free_pages = {1, 2};
                e.kv_page_refcount = {0, 0, 0, 1};
                auto &free = e.kv_free_pages;
                uint32_t first = start / kWindow, last = (start + rows - 1) / kWindow;
                if (existing) pages[last] = 3;
                SpecPages snapshot(pages, start, rows);
                for (uint32_t idx = first; idx <= last; ++idx) {
                    if (pages[idx] == UINT32_MAX) {
                        pages[idx] = acquire_page(e);
                    }
                }
                bool rejected = !existing && (start + keep - 1) / kWindow < last;
                CHECK(snapshot.rollback(pages, e, keep) == rejected);
                CHECK(pages[first] != UINT32_MAX);
                CHECK((pages[last] == UINT32_MAX) == rejected);
                CHECK(free.size() == 2 - (last - first + 1) + existing + rejected);
                if (rejected) CHECK(free.back() == 1);
            }
        }
    }
}

static void test_eng_hist_rollback() {
    uint32_t map[16];
    for (uint32_t i = 0; i < 16; ++i) map[i] = 100u + i * 3u;
    uint32_t tokens[kSpecMaxRows] = {1, 2, 0, 4, 5, 3};
    uint8_t valid[kSpecMaxRows] = {1, 1, 1, 0, 1, 1};
    for (uint32_t r = 6; r < kSpecMaxRows; ++r) {
        tokens[r] = r % 16;
        valid[r] = r % 7 != 0;
    }
    const int64_t snap[3] = {5, 6, 7};
    int64_t seq_ref[3] = {5, 6, 7};
    int64_t expected[kSpecMaxRows+1][3];
    for (int i = 0; i < 3; ++i) expected[0][i] = snap[i];
    for (uint32_t r = 0; r < kSpecMaxRows; ++r) {
        eng_hist_step(seq_ref, engram_comp_id(tokens[r], valid[r] != 0, map));
        for (int i = 0; i < 3; ++i) expected[r + 1][i] = seq_ref[i];
    }
    for (uint32_t valid_rows = 0; valid_rows <= kSpecMaxRows; ++valid_rows) {
        int64_t hist[3] = {0, 0, 0};
        eng_hist_rollback(hist, snap, tokens, valid, valid_rows, map);
        for (int i = 0; i < 3; ++i) CHECK(hist[i] == expected[valid_rows][i]);
    }
    /* Invalid row produces DEAD (-1); valid row shifts the exact compressed id. */
    int64_t hist[3] = {1, 2, 3};
    eng_hist_rollback(hist, snap, tokens, valid, 1, map);
    CHECK(hist[0] == int64_t(103) && hist[1] == 5 && hist[2] == 6);
    eng_hist_rollback(hist, snap, tokens, valid, 4, map);
    CHECK(hist[0] == -1 && hist[1] == int64_t(100) && hist[2] == int64_t(106));
    CHECK(engram_comp_id(3, true, map) == 109 && engram_comp_id(3, false, map) == -1);
}

static void test_coherent_pool() {
    alignas(4096) uint8_t pool[4096];
    int allocations = 0, releases = 0;
    auto allocate = [&](size_t n) {
        CHECK(n == sizeof(pool));
        ++allocations;
        return pool;
    };
    auto identity = [](void *p) { return p; };
    auto release = [&](void *p) {
        CHECK(p == pool || p == pool+1);
        ++releases;
    };
    CHECK(!coherent_pool(0, allocate, identity, release));
    CHECK(!coherent_pool(4096, [](size_t) { return nullptr; }, identity, release));
    CHECK(allocations == 0 && releases == 0);
    CHECK(coherent_pool(4096, allocate, identity, release) == pool && !releases);
    CHECK(!coherent_pool(4096, allocate, [](void *) { return nullptr; }, release));
    CHECK(!coherent_pool(4096, allocate, [&](void *) { return pool+1; }, release));
    CHECK(!coherent_pool(4096, [&](size_t) { return pool+1; }, identity, release));
    CHECK(allocations == 3 && releases == 3);
}

static void test_shortlist() {
    CHECK(shortlist_key(+0.f, 0) == shortlist_key(-0.f, 0));
    CHECK(shortlist_key(-1.f, 1) > shortlist_key(-1.f, 2));
    CHECK(shortlist_key(-1.f, 43103) > shortlist_key(-2.f, 0));
    CHECK(shortlist_key(1.f, 43103) > shortlist_key(-0.f, 0));
    constexpr uint32_t k = (4096 + 2) / 3;
    for (uint32_t n : {43104u, 43072u}) {
        std::vector<float> logits(n);
        std::vector<uint32_t> order(n);
        std::vector<uint64_t> keys(n);
        for (uint32_t i = 0; i < n; ++i) {
            logits[i] = float(int((i*31) % 97) - 48);
            order[i] = i;
            keys[i] = shortlist_key(logits[i], i);
        }
        std::partial_sort(order.begin(), order.begin()+k, order.end(), [&](auto a, auto b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        std::nth_element(keys.begin(), keys.begin()+k-1, keys.end(), std::greater<>());
        for (uint32_t i = 0; i < n; ++i)
            CHECK((shortlist_key(logits[order[i]], order[i]) >= keys[k-1]) == (i < k));
    }
}

int main() {
    CHECK(kRdmaMaxPayload == 80u * 1024 * 1024);
    CHECK(bf16_mode(4096*kHidden, true) == HM_RDMA_MODE_PREFILL_RS_BF16_AG);
    CHECK(bf16_mode(4096*kHidden, false) == HM_RDMA_MODE_PREFILL_BF16_RS_AG);
    test_coherent_pool();
    test_shortlist();
    CHECK(bf16_mode(16383, true) == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16);
    CHECK(bf16_mode(16384, true) == HM_RDMA_MODE_PREFILL_RS_BF16_AG);
    CHECK(bf16_mode(32767, false) == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16);
    CHECK(bf16_mode(32768, false) == HM_RDMA_MODE_PREFILL_BF16_RS_AG);
    CHECK(HM_STEP_PREFILL_RING_TOKENS == 4096u);
    test_tokenizer();
    test_abi_fail_closed();
    test_math();
    test_sampling();
    test_index_parse();
    test_packed_unpack();
    test_engram_asset();
    test_loader_fail_closed();
    test_dfly_shards();
    oracle::test();
    test_model_table();
    test_image_asset();
    test_spec_math();
    test_suffix_confidence();
    test_mtp_ring_wrap();
    test_moe_buckets();
    test_spec_greedy_flags();
    test_spec_verify_plan();
    test_batched_spec();
    test_mixed_batch();
    test_decode_graphs();
    test_device_graphs();
    test_draft_batch();
    test_engram_worker();
    test_switches();
    test_dspark_options();
    test_multi_attention();
    test_engram_pipeline();
    test_spin_sync();
    test_prefill_schedule();
    test_spec_window_rollback();
    test_prefix_cache();
    for (uint32_t rows : {49u, 128u, 129u}) test_verify_pages(rows);
    test_eng_hist_rollback();
    test_dfly_pages();
    test_dfly_device_pages();
    test_device_predecessor();
    test_compression_and_pages();
    test_index_heads();
    test_hc_projection_and_post();
    test_hc_pre_rmsnorm();
    test_shared_kv_indices();
    test_inline_pick_batch();
    test_long_kv_batches();
    test_workspace_bounds();
    std::printf("runtime_tests: all checks passed\n");
    return 0;
}
