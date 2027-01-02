// Synthetic-fixture harness for the ML5 loader increment.
//
// Builds real safetensors shards with real payload bytes, drives the same
// loader used on the published headers, fetches rank-local spans, and pushes
// the fetched bytes through core numeric operations.  Also drives the failure
// modes and asserts that nothing is published when a shard is rejected.
//
//   test_ml5_loader <scratch-dir>
#include "../src/hm_ml5/hm_ml5_loader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace hml5;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_fail; \
    std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// --------------------------------------------------------------- mini spec --
static const char *kMiniSpec =
    "{\"dim\":12,\"n_layers\":5,\"head_dim\":4,\"hidden_dim\":20,"
    "\"n_heads\":4,\"n_kv_heads\":1,\"vocab_size\":10,\"tied_embeddings\":false,"
    "\"hybrid_layer_pattern\":\"M*EM-\","
    "\"dsa\":{\"n_heads\":3,\"head_dim\":4,\"sharing\":\"off,full,off,off,off\"},"
    "\"moe\":{\"num_experts\":4,\"num_experts_per_tok\":2,\"expert_hidden_dim\":64,"
    "\"expert_latent_dim\":64,\"num_shared_experts\":1},"
    "\"gdp\":{\"n_qk_heads\":4,\"n_v_heads\":4,\"qk_head_dim\":4,\"v_head_dim\":2,"
    "\"num_householder\":3,\"conv_kernel_size\":4},"
    "\"residual\":{\"wide_residual\":{\"num_residuals\":2}},"
    "\"mtp\":{\"n_layers\":1},"
    "\"vision_encoder\":{\"num_hidden_layers\":1,\"hidden_size\":8,"
    "\"intermediate_size\":16,\"num_attention_heads\":2,\"num_channels\":3,"
    "\"patch_size\":2,\"spatial_merge_size\":2}}";

static const char *kMiniSpecTied =
    "{\"dim\":12,\"n_layers\":5,\"head_dim\":4,\"hidden_dim\":20,"
    "\"n_heads\":4,\"n_kv_heads\":1,\"vocab_size\":10,\"tied_embeddings\":true,"
    "\"hybrid_layer_pattern\":\"M*EM-\","
    "\"dsa\":{\"n_heads\":3,\"head_dim\":4,\"sharing\":\"off,full,off,off,off\"},"
    "\"moe\":{\"num_experts\":4,\"num_experts_per_tok\":2,\"expert_hidden_dim\":64,"
    "\"expert_latent_dim\":64,\"num_shared_experts\":1},"
    "\"gdp\":{\"n_qk_heads\":4,\"n_v_heads\":4,\"qk_head_dim\":4,\"v_head_dim\":2,"
    "\"num_householder\":3,\"conv_kernel_size\":4},"
    "\"residual\":{\"wide_residual\":{\"num_residuals\":2}},"
    "\"mtp\":{\"n_layers\":1},"
    "\"vision_encoder\":{\"num_hidden_layers\":1,\"hidden_size\":8,"
    "\"intermediate_size\":16,\"num_attention_heads\":2,\"num_channels\":3,"
    "\"patch_size\":2,\"spatial_merge_size\":2}}";

// ------------------------------------------------------------------ helpers --
struct Ent {
    std::string name, dtype;
    std::vector<uint32_t> shape;
    std::vector<uint8_t> bytes;
};

static uint32_t itemsize_of(const std::string &d) {
    if (d == "BF16") return 2;
    if (d == "F32") return 4;
    return 1;
}

static uint64_t fnv(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ull; }
    return h;
}

static uint16_t f32_to_bf16_exact(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);   // exact for the small integers used here
}
static float bf16_to_f32(uint16_t b) {
    const uint32_t u = ((uint32_t)b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Deterministic small-integer payloads: every partial sum stays exactly
// representable in FP32, so any association order must agree bit for bit.
static void fill_payload(Ent &e) {
    size_t n = 1;
    for (uint32_t s : e.shape) n *= s;
    e.bytes.assign(n * itemsize_of(e.dtype), 0);
    const uint64_t h = fnv(e.name);
    for (size_t i = 0; i < n; ++i) {
        const int v = (int)((h + (uint64_t)i * 7u) % 17u) - 8;   // [-8, 8]
        if (e.dtype == "BF16") {
            const uint16_t b = f32_to_bf16_exact((float)v);
            std::memcpy(&e.bytes[i * 2], &b, 2);
        } else if (e.dtype == "F32") {
            const float f = (float)v;
            std::memcpy(&e.bytes[i * 4], &f, 4);
        } else {
            e.bytes[i] = (uint8_t)((h + i) & 0xFF);
        }
    }
}

static bool write_all(const std::string &path, const std::vector<uint8_t> &blob) {
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t w = std::fwrite(blob.data(), 1, blob.size(), f);
    std::fclose(f);
    return w == blob.size();
}

static void put_u64(std::vector<uint8_t> *b, uint64_t v) {
    for (int k = 0; k < 8; ++k) b->push_back((uint8_t)((v >> (8 * k)) & 0xFF));
}

// Writes a safetensors container.  declared_len < 0 means "use the real
// header length".  pad_odd appends one space so 8+header_len becomes odd.
static bool write_raw(const std::string &path, long long declared_len,
                      const std::string &header_json, const std::vector<uint8_t> &payload,
                      int pad) {
    std::string h = header_json;
    if (pad == 1) while (h.size() % 8 != 0) h += ' ';
    else if (pad == 2) while (((8 + h.size()) % 2) == 0) h += ' ';
    std::vector<uint8_t> blob;
    put_u64(&blob, declared_len < 0 ? (uint64_t)h.size() : (uint64_t)declared_len);
    blob.insert(blob.end(), h.begin(), h.end());
    blob.insert(blob.end(), payload.begin(), payload.end());
    return write_all(path, blob);
}

static std::string header_of(const std::vector<Ent> &ents, bool reverse_keys,
                             std::vector<std::pair<uint64_t, uint64_t>> *offs) {
    std::string js = "{";
    uint64_t off = 0;
    offs->clear();
    for (const Ent &e : ents) {
        const uint64_t al = itemsize_of(e.dtype);
        off = (off + al - 1) / al * al;
        offs->emplace_back(off, off + e.bytes.size());
        off += e.bytes.size();
    }
    for (size_t i = 0; i < ents.size(); ++i) {
        const size_t k = reverse_keys ? ents.size() - 1 - i : i;
        if (i) js += ",";
        js += "\"" + ents[k].name + "\":{\"dtype\":\"" + ents[k].dtype + "\",\"shape\":[";
        for (size_t d = 0; d < ents[k].shape.size(); ++d) {
            if (d) js += ",";
            js += std::to_string(ents[k].shape[d]);
        }
        js += "],\"data_offsets\":[" + std::to_string((*offs)[k].first) + "," +
              std::to_string((*offs)[k].second) + "]}";
    }
    js += "}";
    return js;
}

static std::vector<uint8_t> payload_of(const std::vector<Ent> &ents) {
    std::vector<uint8_t> p;
    uint64_t off = 0;
    for (const Ent &e : ents) {
        const uint64_t al = itemsize_of(e.dtype);
        off = (off + al - 1) / al * al;
        while (p.size() < off) p.push_back(0);
        p.insert(p.end(), e.bytes.begin(), e.bytes.end());
        off += e.bytes.size();
    }
    return p;
}

// Header JSON with one entry pointing at another entry's published range.
static std::string header_with_alias(const std::vector<Ent> &ents, size_t src, size_t dst) {
    std::vector<std::pair<uint64_t, uint64_t>> offs;
    header_of(ents, false, &offs);
    std::string js = "{";
    for (size_t i = 0; i < ents.size(); ++i) {
        if (i) js += ",";
        const std::pair<uint64_t, uint64_t> o = (i == dst) ? offs[src] : offs[i];
        js += "\"" + ents[i].name + "\":{\"dtype\":\"" + ents[i].dtype + "\",\"shape\":[";
        for (size_t d = 0; d < ents[i].shape.size(); ++d) {
            if (d) js += ",";
            js += std::to_string(ents[i].shape[d]);
        }
        js += "],\"data_offsets\":[" + std::to_string(o.first) + "," + std::to_string(o.second) + "]}";
    }
    js += "}";
    return js;
}

static bool write_shard(const std::string &path, const std::vector<Ent> &ents, bool reverse_keys) {
    std::vector<std::pair<uint64_t, uint64_t>> offs;
    const std::string js = header_of(ents, reverse_keys, &offs);
    return write_raw(path, -1, js, payload_of(ents), 1);
}

static bool read_range(const std::string &path, uint64_t off, uint64_t len,
                       std::vector<uint8_t> *out) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    out->assign((size_t)len, 0);
    uint64_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, out->data() + done, (size_t)(len - done), (off_t)(off + done));
        if (r <= 0) break;
        done += (uint64_t)r;
    }
    ::close(fd);
    return done == len;
}

// ------------------------------------------------------- expected-table dump --
static std::vector<Ent> base_ents() {
    Loader L;
    L.load_spec_json(kMiniSpec, std::strlen(kMiniSpec));
    L.build_expected();
    std::vector<Ent> out;
    out.reserve(L.tensors.size());
    for (uint32_t id = 0; id < L.tensors.size(); ++id) {
        Ent e;
        e.name = std::string(L.tensor_name(id));
        e.dtype = dtype_name(L.tensors[id].dtype);
        for (uint32_t k = 0; k < L.tensors[id].rank; ++k) e.shape.push_back(L.tensors[id].shape[k]);
        fill_payload(e);
        out.push_back(e);
    }
    return out;
}

struct RunResult { Status st = ST_OK; std::string stage, err; };

static RunResult run_pipeline(const std::string &spec, const std::vector<std::string> &paths,
                              uint32_t ranks, Loader *L) {
    RunResult r;
    auto step = [&](Status s, const char *name) {
        if (s != ST_OK && r.stage.empty()) { r.st = s; r.stage = name; r.err = L->err; }
        return s;
    };
    if (step(L->load_spec_json(spec.data(), spec.size()), "spec") != ST_OK) return r;
    if (step(L->build_expected(), "expected") != ST_OK) return r;
    for (const std::string &p : paths) if (step(L->add_shard(p), "add_shard") != ST_OK) return r;
    if (step(L->parse_all(), "parse") != ST_OK) return r;
    if (step(L->bind_all(), "bind") != ST_OK) return r;
    if (step(L->verify_completeness(), "completeness") != ST_OK) return r;
    if (step(L->shard_ranks(ranks), "shard") != ST_OK) return r;
    if (step(L->verify_spans(), "verify") != ST_OK) return r;
    return r;
}

static std::vector<uint32_t> spans_of(const Loader &L, const std::string &name) {
    std::vector<uint32_t> out;
    const int id = L.find_tensor(name);
    if (id < 0) return out;
    for (uint32_t i = 0; i < L.spans.size(); ++i)
        if (L.spans[i].tensor == (uint32_t)id) out.push_back(i);
    std::sort(out.begin(), out.end(), [&](uint32_t a, uint32_t b) {
        return L.spans[a].rank < L.spans[b].rank;
    });
    return out;
}

// ------------------------------------------------------------------- tests --
static std::string g_dir;

static void negative_parse_tests() {
    std::printf("\n== negative: header and range rejection ==\n");
    const std::string p = g_dir + "/neg.safetensors";

    {   // 1. file shorter than the 8-byte length prefix
        std::vector<uint8_t> b = {1, 2, 3, 4};
        CHECK(write_all(p, b), "write");
        Loader L;
        const std::string spec(kMiniSpec);
        L.load_spec_json(spec.data(), spec.size());
        L.build_expected();
        L.add_shard(p);
        CHECK(L.parse_all() == ST_ERR_SHORT_READ, "want SHORT_READ got %s", status_name(L.st));
    }
    {   // 2. GGUF magic must be rejected outright
        std::vector<uint8_t> b = {'G', 'G', 'U', 'F', 0, 0, 0, 0};
        CHECK(write_all(p, b), "write");
        Loader L;
        const std::string spec(kMiniSpec);
        L.load_spec_json(spec.data(), spec.size());
        L.build_expected();
        L.add_shard(p);
        CHECK(L.parse_all() == ST_ERR_NOT_SAFETENSORS, "want NOT_SAFETENSORS got %s", status_name(L.st));
    }
    {   // 3. implausible declared header length
        CHECK(write_raw(p, 1ll << 40, "{}", {}, false), "write");
        Loader L;
        const std::string spec(kMiniSpec);
        L.load_spec_json(spec.data(), spec.size());
        L.build_expected();
        L.add_shard(p);
        CHECK(L.parse_all() == ST_ERR_HEADER_LEN, "want HEADER_LEN got %s", status_name(L.st));
    }
    {   // 4. declared header longer than the file
        CHECK(write_raw(p, 4096, "{}", {}, false), "write");
        Loader L;
        const std::string spec(kMiniSpec);
        L.load_spec_json(spec.data(), spec.size());
        L.build_expected();
        L.add_shard(p);
        CHECK(L.parse_all() == ST_ERR_HEADER_LEN, "want HEADER_LEN got %s", status_name(L.st));
    }

    // A minimal valid two-tensor shard used as the base for header mutations.
    std::vector<Ent> mini(2);
    mini[0].name = "norm.weight"; mini[0].dtype = "BF16"; mini[0].shape = {12}; fill_payload(mini[0]);
    mini[1].name = "wide_residual_readout.read_logit"; mini[1].dtype = "BF16";
    mini[1].shape = {2}; fill_payload(mini[1]);
    const std::vector<uint8_t> mp = payload_of(mini);

    struct Case { const char *label; std::string json; long long len; bool odd; Status want;
                  size_t payload_bytes = 0; };
    std::vector<Case> cases;
    cases.push_back({"unterminated string", "{\"norm.weight\":\"oops", -1, false, ST_ERR_JSON});
    cases.push_back({"trailing bytes", "{\"a\":1}xyz", -1, false, ST_ERR_JSON});
    cases.push_back({"duplicate key", "{\"a\":1,\"a\":2}", -1, false, ST_ERR_JSON});
    cases.push_back({"root not object", "[1,2]", -1, false, ST_ERR_JSON});
    cases.push_back({"unknown dtype",
        "{\"norm.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[12],\"data_offsets\":[0,24]}}",
        -1, false, ST_ERR_DTYPE});
    cases.push_back({"end before start",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[12],\"data_offsets\":[24,0]}}",
        -1, false, ST_ERR_RANGE});
    cases.push_back({"range != shape bytes",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[12],\"data_offsets\":[0,20]}}",
        -1, false, ST_ERR_RANGE});
    cases.push_back({"overlapping ranges",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[12],\"data_offsets\":[0,24]},"
        "\"wide_residual_readout.read_logit\":{\"dtype\":\"BF16\",\"shape\":[2],"
        "\"data_offsets\":[12,16]}}", -1, false, ST_ERR_OVERLAP});
    cases.push_back({"range past payload",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[12],\"data_offsets\":[0,24]},"
        "\"wide_residual_readout.read_logit\":{\"dtype\":\"BF16\",\"shape\":[2],"
        "\"data_offsets\":[24,28]}}", -1, false, ST_ERR_RANGE, 24});
    cases.push_back({"rank above 4",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1,1,1,1],"
        "\"data_offsets\":[0,2]}}", -1, false, ST_ERR_UNSUPPORTED});
    cases.push_back({"extra published tensor",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[12],\"data_offsets\":[0,24]},"
        "\"bogus.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[24,26]}}",
        -1, false, ST_ERR_EXTRA});
    cases.push_back({"unexpected field",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[12],\"data_offsets\":[0,24],"
        "\"quant\":\"mxfp4\"}}", -1, false, ST_ERR_JSON});
    cases.push_back({"shape differs from expectation",
        "{\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[11],\"data_offsets\":[0,22]}}",
        -1, false, ST_ERR_SHAPE});
    cases.push_back({"dtype differs from expectation",
        "{\"norm.weight\":{\"dtype\":\"F32\",\"shape\":[12],\"data_offsets\":[0,48]}}",
        -1, false, ST_ERR_DTYPE});
    cases.push_back({"misaligned absolute offset", "", -1, true, ST_ERR_ALIGN});

    for (const Case &c : cases) {
        std::string json = c.json;
        if (json.empty()) {
            std::vector<std::pair<uint64_t, uint64_t>> offs;
            json = header_of(mini, false, &offs);
        }
        std::vector<uint8_t> pl = mp;
        if (c.payload_bytes && c.payload_bytes < pl.size()) pl.resize(c.payload_bytes);
        CHECK(write_raw(p, c.len, json, pl, c.odd ? 2 : 1), "write %s", c.label);
        Loader L;
        const std::string spec(kMiniSpec);
        L.load_spec_json(spec.data(), spec.size());
        L.build_expected();
        L.add_shard(p);
        const Status s = L.parse_all();
        CHECK(s == c.want, "%s: want %s got %s (%s)", c.label, status_name(c.want),
              status_name(s), L.err.c_str());
        // Nothing may be published when a shard is rejected.
        CHECK(L.census.published_tensors == 0, "%s: published %llu tensors after failure",
              c.label, (unsigned long long)L.census.published_tensors);
        bool any_seen = false;
        for (const PubTensor &t : L.tensors) if (t.seen) any_seen = true;
        CHECK(!any_seen, "%s: a tensor stayed published after failure", c.label);
    }

    {   // duplicate name across two shards
        const std::string p2 = g_dir + "/neg2.safetensors";
        CHECK(write_shard(p, mini, false), "write");
        CHECK(write_shard(p2, mini, false), "write");
        Loader L;
        const RunResult r = run_pipeline(kMiniSpec, {p, p2}, 3, &L);
        CHECK(r.st == ST_ERR_DUP_NAME, "duplicate name: want DUP_NAME got %s (%s)",
              status_name(r.st), r.err.c_str());
    }
}

static void positive_and_numeric(const std::vector<Ent> &ents) {
    std::printf("\n== positive: fixture, spans, fetch, numeric operations ==\n");
    const std::string a = g_dir + "/fix_a.safetensors";
    const std::string b = g_dir + "/fix_b.safetensors";
    std::vector<Ent> ea, eb;
    for (size_t i = 0; i < ents.size(); ++i) (i % 2 ? eb : ea).push_back(ents[i]);
    CHECK(write_shard(a, ea, false), "write shard a");
    CHECK(write_shard(b, eb, true), "write shard b with reversed key order");

    Loader L;
    const RunResult r = run_pipeline(kMiniSpec, {a, b}, 3, &L);
    CHECK(r.st == ST_OK, "pipeline: %s at %s (%s)", status_name(r.st), r.stage.c_str(), r.err.c_str());
    if (r.st != ST_OK) return;

    CHECK(L.census.expected_tensors == 143, "expected 143 tensors, got %llu",
          (unsigned long long)L.census.expected_tensors);
    CHECK(L.census.published_tensors == L.census.expected_tensors, "published != expected");
    CHECK(L.census.unsupported == 0, "unsupported tensors");
    CHECK(L.census.unused == 15, "vision unused count %llu", (unsigned long long)L.census.unused);
    CHECK(L.groups.size() == 4, "pattern groups %zu", L.groups.size());
    CHECK(L.census.ranks == 3, "ranks");

    // --- hardcoded grammar spot checks, independent of build_expected --------
    struct Spot { const char *name; const char *dtype; std::vector<uint32_t> shape; };
    const std::vector<Spot> spots = {
        {"layers.1.attention.wq.weight", "BF16", {16, 12}},
        {"layers.1.attention.wo.weight", "BF16", {12, 16}},
        {"layers.1.attention.indexer.wq_b.weight", "BF16", {12, 12}},
        {"layers.0.attention.k_conv1d.weight", "BF16", {48, 4}},
        {"layers.1.experts.3.w2.weight", "U8", {64, 32}},
        {"layers.1.experts.3.w2.weight_scale", "U8", {64, 2}},
        {"layers.4.ffn.ffn.w1.weight", "BF16", {20, 12}},
        {"mtp_linear.weight", "BF16", {12, 24}},
        {"vision_encoder.patch_conv.weight", "BF16", {8, 3, 2, 2}},
        {"wide_residual_readout.read_logit", "BF16", {2}},
    };
    for (const Spot &s : spots) {
        const int id = L.find_tensor(s.name);
        CHECK(id >= 0, "spot tensor missing: %s", s.name);
        if (id < 0) continue;
        const PubTensor &t = L.tensors[(uint32_t)id];
        CHECK(std::string(dtype_name(t.dtype)) == s.dtype, "%s dtype %s", s.name, dtype_name(t.dtype));
        CHECK(t.rank == s.shape.size(), "%s rank", s.name);
        for (size_t k = 0; k < s.shape.size() && k < t.rank; ++k)
            CHECK(t.shape[k] == s.shape[k], "%s shape[%zu] %u != %u", s.name, k, t.shape[k], s.shape[k]);
    }

    // --- operation A: BF16 row-split matvec, concatenated across ranks -----
    {
        const std::string W = "layers.1.attention.wq.weight";
        const int id = L.find_tensor(W);
        const PubTensor &t = L.tensors[(uint32_t)id];
        const uint32_t rows = t.shape[0], cols = t.shape[1];
        std::vector<float> x(cols);
        for (uint32_t j = 0; j < cols; ++j) x[j] = (float)((j % 5) + 1) - 2.0f;

        std::vector<float> y(rows, 0.0f);
        std::vector<uint32_t> sp = spans_of(L, W);
        CHECK(sp.size() == 3, "wq spans %zu", sp.size());
        uint32_t row_cursor = 0;
        for (uint32_t si : sp) {
            const Span &s = L.spans[si];
            std::vector<uint8_t> buf((size_t)s.total_bytes);
            uint64_t got = 0;
            const Status fs = L.fetch(si, buf.data(), buf.size(), &got);
            CHECK(fs == ST_OK && got == s.total_bytes, "fetch wq rank %u: %s got %llu/%llu",
                  s.rank, status_name(fs), (unsigned long long)got, (unsigned long long)s.total_bytes);
            CHECK(s.split_axis == 1, "wq split axis %u", s.split_axis);
            CHECK(s.start[0] == row_cursor, "wq rank %u start %u != %u", s.rank, s.start[0], row_cursor);
            CHECK(s.n_heads == 4 && s.head_dim == 4, "wq head geometry");
            for (uint32_t i = 0; i < s.lshape[0]; ++i) {
                float acc = 0.0f;
                for (uint32_t j = 0; j < cols; ++j) {
                    uint16_t b;
                    std::memcpy(&b, &buf[(size_t)i * cols * 2 + j * 2], 2);
                    acc += bf16_to_f32(b) * x[j];
                }
                y[row_cursor + i] = acc;
            }
            row_cursor += s.lshape[0];
        }
        CHECK(row_cursor == rows, "wq rows covered %u != %u", row_cursor, rows);

        std::vector<uint8_t> whole;
        CHECK(read_range(L.shards[t.shard].path, t.abs_lo, t.abs_hi - t.abs_lo, &whole),
              "independent whole-tensor read");
        uint32_t bad = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < cols; ++j) {
                uint16_t b;
                std::memcpy(&b, &whole[(size_t)i * cols * 2 + j * 2], 2);
                acc += bf16_to_f32(b) * x[j];
            }
            if (std::memcmp(&acc, &y[i], 4) != 0) ++bad;
        }
        CHECK(bad == 0, "row-split matvec differs from the whole-tensor reference in %u rows", bad);
        std::printf("  op A row-split matvec  : %u rows x %u cols, ranks %u/%u/%u, bit-exact\n",
                    rows, cols, L.spans[sp[0]].lshape[0], L.spans[sp[1]].lshape[0],
                    L.spans[sp[2]].lshape[0]);
    }

    // --- operation B: BF16 column-split matvec, all-reduced across ranks ----
    {
        const std::string W = "layers.1.attention.wo.weight";
        const int id = L.find_tensor(W);
        const PubTensor &t = L.tensors[(uint32_t)id];
        const uint32_t rows = t.shape[0], cols = t.shape[1];
        std::vector<float> x(cols);
        for (uint32_t j = 0; j < cols; ++j) x[j] = (float)((j % 7) + 1) - 3.0f;

        std::vector<float> y(rows, 0.0f);
        std::vector<uint32_t> sp = spans_of(L, W);
        CHECK(sp.size() == 3, "wo spans %zu", sp.size());
        uint32_t col_cursor = 0;
        for (uint32_t si : sp) {
            const Span &s = L.spans[si];
            CHECK(s.split_axis == 2, "wo split axis %u", s.split_axis);
            CHECK(s.run_count == rows, "wo run count %u != %u", s.run_count, rows);
            CHECK(s.run_stride == (uint64_t)cols * 2, "wo stride %llu", (unsigned long long)s.run_stride);
            CHECK(s.start[1] == col_cursor, "wo col start %u != %u", s.start[1], col_cursor);
            CHECK(s.flags & SP_STRIDED, "wo should be strided");
            std::vector<uint8_t> buf((size_t)s.total_bytes);
            uint64_t got = 0;
            const Status fs = L.fetch(si, buf.data(), buf.size(), &got);
            CHECK(fs == ST_OK && got == s.total_bytes, "fetch wo rank %u: %s", s.rank, status_name(fs));
            for (uint32_t i = 0; i < rows; ++i)
                for (uint32_t j = 0; j < s.lshape[1]; ++j) {
                    uint16_t b;
                    std::memcpy(&b, &buf[(size_t)i * s.lshape[1] * 2 + j * 2], 2);
                    y[i] += bf16_to_f32(b) * x[col_cursor + j];
                }
            col_cursor += s.lshape[1];
        }
        CHECK(col_cursor == cols, "wo cols covered %u != %u", col_cursor, cols);

        std::vector<uint8_t> whole;
        CHECK(read_range(L.shards[t.shard].path, t.abs_lo, t.abs_hi - t.abs_lo, &whole), "read wo");
        uint32_t bad = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < cols; ++j) {
                uint16_t b;
                std::memcpy(&b, &whole[(size_t)i * cols * 2 + j * 2], 2);
                acc += bf16_to_f32(b) * x[j];
            }
            if (std::memcmp(&acc, &y[i], 4) != 0) ++bad;
        }
        CHECK(bad == 0, "column-split matvec differs from the whole-tensor reference in %u rows", bad);
        std::printf("  op B col-split matvec  : %u rows x %u cols, cols/rank %u/%u/%u, %u runs each, bit-exact\n",
                    rows, cols, L.spans[sp[0]].lshape[1], L.spans[sp[1]].lshape[1],
                    L.spans[sp[2]].lshape[1], L.spans[sp[0]].run_count);
    }

    // --- operation C: RMSNorm with a replicated gain ------------------------
    {
        const std::string G = "layers.0.attention_norm.weight";
        const int id = L.find_tensor(G);
        const PubTensor &t = L.tensors[(uint32_t)id];
        const uint32_t n = t.shape[0];
        std::vector<float> x(n);
        for (uint32_t i = 0; i < n; ++i) x[i] = (float)((i % 9) + 1) - 4.0f;
        std::vector<uint32_t> sp = spans_of(L, G);
        CHECK(sp.size() == 3, "replicated norm spans %zu", sp.size());
        std::vector<std::vector<uint8_t>> bufs(sp.size());
        for (size_t k = 0; k < sp.size(); ++k) {
            const Span &s = L.spans[sp[k]];
            CHECK(s.flags & SP_REPLICATED, "norm should be replicated");
            bufs[k].assign((size_t)s.total_bytes, 0);
            uint64_t got = 0;
            CHECK(L.fetch(sp[k], bufs[k].data(), bufs[k].size(), &got) == ST_OK, "fetch norm");
        }
        CHECK(bufs[0] == bufs[1] && bufs[1] == bufs[2], "replicated spans differ across ranks");

        std::vector<uint8_t> whole;
        CHECK(read_range(L.shards[t.shard].path, t.abs_lo, t.abs_hi - t.abs_lo, &whole), "read norm");
        CHECK(whole == bufs[0], "replicated span bytes differ from the published range");

        std::vector<float> out(n);
        float ss = 0.0f;
        for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / (float)n + 1e-5f);
        for (uint32_t i = 0; i < n; ++i) {
            uint16_t b;
            std::memcpy(&b, &bufs[0][i * 2], 2);
            out[i] = x[i] * inv * bf16_to_f32(b);
        }
        uint32_t bad = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint16_t b;
            std::memcpy(&b, &whole[i * 2], 2);
            const float ref = x[i] * inv * bf16_to_f32(b);
            if (std::memcmp(&ref, &out[i], 4) != 0) ++bad;
        }
        CHECK(bad == 0, "RMSNorm with the fetched gain differs in %u elements", bad);
        std::printf("  op C replicated RMSNorm: %u elements, identical bytes on 3 ranks, bit-exact\n", n);
    }

    // --- operation D: MXFP4 scale bytes and expert placement ---------------
    {
        std::map<uint32_t, uint32_t> expert_rank;
        uint32_t scale_spans = 0;
        for (uint32_t si = 0; si < L.spans.size(); ++si) {
            const Span &s = L.spans[si];
            if (s.expert == 0xFFFFFFFFu) continue;
            if (!(s.flags & SP_SCALE)) continue;
            ++scale_spans;
            expert_rank[s.expert] = s.rank;
            CHECK(s.split_axis == 0, "a scale tensor must not be split");
            const PubTensor &t = L.tensors[s.tensor];
            const uint32_t wid = L.bindings[s.tensor].pair;
            const PubTensor &w = L.tensors[wid];
            CHECK(w.shape[0] == t.shape[0], "scale rows != weight rows");
            CHECK((uint64_t)t.shape[1] * 16ull == (uint64_t)w.shape[1],
                  "scale cols %u != weight cols %u / 16", t.shape[1], w.shape[1]);
            std::vector<uint8_t> buf((size_t)s.total_bytes), ref;
            uint64_t got = 0;
            CHECK(L.fetch(si, buf.data(), buf.size(), &got) == ST_OK, "fetch scale");
            CHECK(read_range(L.shards[t.shard].path, t.abs_lo, t.abs_hi - t.abs_lo, &ref), "read scale");
            CHECK(buf == ref, "fetched scale bytes differ from the published range");
        }
        CHECK(scale_spans == 8 * 2, "scale spans %u (want 16)", scale_spans);
        std::map<uint32_t, uint32_t> per_rank;
        for (const auto &kv : expert_rank) ++per_rank[kv.second];
        CHECK(per_rank.size() == 3, "experts are not spread over 3 ranks");
        CHECK(per_rank[0] == 2 && per_rank[1] == 1 && per_rank[2] == 1,
              "nondivisible expert split %u/%u/%u", per_rank[0], per_rank[1], per_rank[2]);
        std::printf("  op D MXFP4 scale bytes : %u scale spans, 1 E8M0 byte per 32 elements, "
                    "experts/rank %u/%u/%u\n", scale_spans, per_rank[0], per_rank[1], per_rank[2]);
    }

    // --- no scale tensor may ever be column split ---------------------------
    for (const Span &s : L.spans)
        CHECK(!(s.split_axis == 2 && (s.flags & SP_SCALE)), "a scale tensor was column split");
}

static void negative_structural(const std::vector<Ent> &ents) {
    std::printf("\n== negative: structural and state rejection ==\n");

    // missing tensor
    {
        std::vector<Ent> e2;
        for (const Ent &e : ents) if (e.name != "norm.weight") e2.push_back(e);
        const std::string p = g_dir + "/miss.safetensors";
        CHECK(write_shard(p, e2, false), "write");
        Loader L;
        const RunResult r = run_pipeline(kMiniSpec, {p}, 3, &L);
        CHECK(r.st == ST_ERR_MISSING, "missing: want MISSING got %s (%s)", status_name(r.st), r.err.c_str());
    }
    // alias with tied_embeddings = false
    {
        int te = -1, oh = -1;
        for (size_t i = 0; i < ents.size(); ++i) {
            if (ents[i].name == "tok_embeddings.weight") te = (int)i;
            if (ents[i].name == "output.weight") oh = (int)i;
        }
        CHECK(te >= 0 && oh >= 0, "alias fixture tensors present");
        const std::string p = g_dir + "/alias.safetensors";
        const std::string js = header_with_alias(ents, (size_t)te, (size_t)oh);
        CHECK(write_raw(p, -1, js, payload_of(ents), 1), "write alias shard");
        Loader L;
        RunResult r = run_pipeline(kMiniSpec, {p}, 3, &L);
        CHECK(r.st == ST_ERR_ALIAS, "alias untied: want ALIAS got %s (%s)", status_name(r.st), r.err.c_str());
        CHECK(L.census.aliases == 2, "alias count %llu", (unsigned long long)L.census.aliases);
        // the same bytes are a valid tied checkpoint
        Loader L2;
        r = run_pipeline(kMiniSpecTied, {p}, 3, &L2);
        CHECK(r.st == ST_OK, "alias tied: want OK got %s at %s (%s)", status_name(r.st),
              r.stage.c_str(), r.err.c_str());
        if (r.st == ST_OK) {
            CHECK(L2.census.aliases == 2, "tied alias count %llu", (unsigned long long)L2.census.aliases);
            uint32_t aliased = 0;
            for (const Span &s : L2.spans) if (s.flags & SP_ALIAS) ++aliased;
            CHECK(aliased == 6, "aliased spans %u (want 6)", aliased);
        }
    }
    // more ranks than split units
    {
        std::vector<Ent> ea, eb;
        for (size_t i = 0; i < ents.size(); ++i) (i % 2 ? eb : ea).push_back(ents[i]);
        const std::string a = g_dir + "/r8a.safetensors", b = g_dir + "/r8b.safetensors";
        write_shard(a, ea, false);
        write_shard(b, eb, false);
        Loader L;
        const RunResult r = run_pipeline(kMiniSpec, {a, b}, 8, &L);
        CHECK(r.st == ST_ERR_SHARD_EMPTY, "8 ranks: want SHARD_EMPTY got %s (%s)",
              status_name(r.st), r.err.c_str());
    }
    // vision must not be silently enabled
    {
        Loader L;
        L.load_spec_json(kMiniSpec, std::strlen(kMiniSpec));
        L.spec.want_vision = true;
        CHECK(L.build_expected() == ST_OK, "build");
        CHECK(L.bind_all() == ST_ERR_VISION_UNSUPPORTED, "want VISION_UNSUPPORTED got %s",
              status_name(L.st));
    }
    // splitting a scale tensor along its block axis is refused
    {
        std::vector<Ent> ea, eb;
        for (size_t i = 0; i < ents.size(); ++i) (i % 2 ? eb : ea).push_back(ents[i]);
        const std::string a = g_dir + "/ov_a.safetensors", b = g_dir + "/ov_b.safetensors";
        write_shard(a, ea, false);
        write_shard(b, eb, false);
        Loader L;
        const RunResult r = run_pipeline(kMiniSpec, {a, b}, 3, &L);
        CHECK(r.st == ST_OK, "override fixture pipeline");
        const int id = L.find_tensor("layers.1.experts.0.w1.weight_scale");
        CHECK(id >= 0, "scale tensor found");
        if (id >= 0)
            CHECK(L.override_own((uint32_t)id, OWN_COL_SPLIT, 2) == ST_ERR_UNSUPPORTED,
                  "scale column split must be refused, got %s", status_name(L.st));
    }
    // a header-only shard publishes ranges but refuses payload access
    {
        std::vector<Ent> ea, eb;
        for (size_t i = 0; i < ents.size(); ++i) (i % 2 ? eb : ea).push_back(ents[i]);
        const std::string a = g_dir + "/ho_a.safetensors", b = g_dir + "/ho_b.safetensors";
        write_shard(a, ea, false);
        std::vector<std::pair<uint64_t, uint64_t>> offs;
        const std::string js = header_of(eb, false, &offs);
        CHECK(write_raw(b, -1, js, {}, 1), "write header-only shard");
        Loader L;
        const RunResult r = run_pipeline(kMiniSpec, {a, b}, 3, &L);
        CHECK(r.st == ST_OK, "header-only pipeline: %s at %s (%s)", status_name(r.st),
              r.stage.c_str(), r.err.c_str());
        if (r.st == ST_OK) {
            CHECK(L.shards[1].header_only, "shard b should be header only");
            uint32_t touched = 0;
            for (uint32_t si = 0; si < L.spans.size(); ++si) {
                if (L.spans[si].shard != 1) continue;
                std::vector<uint8_t> buf((size_t)L.spans[si].total_bytes);
                uint64_t got = 0;
                const Status fs = L.fetch(si, buf.data(), buf.size(), &got);
                CHECK(fs == ST_ERR_STATE && got == 0, "header-only fetch must refuse, got %s",
                      status_name(fs));
                ++touched;
                if (touched > 4) break;
            }
            CHECK(touched > 0, "no span pointed at the header-only shard");
        }
    }
    // a short read during fetch is an error, not a silent partial buffer
    {
        std::vector<Ent> ea, eb;
        for (size_t i = 0; i < ents.size(); ++i) (i % 2 ? eb : ea).push_back(ents[i]);
        const std::string a = g_dir + "/sr_a.safetensors", b = g_dir + "/sr_b.safetensors";
        write_shard(a, ea, false);
        write_shard(b, eb, false);
        Loader L;
        const RunResult r = run_pipeline(kMiniSpec, {a, b}, 3, &L);
        CHECK(r.st == ST_OK, "short-read fixture pipeline");
        if (r.st == ST_OK) {
            uint32_t lo = 0;
            bool have = false;
            for (uint32_t si = 0; si < L.spans.size(); ++si) {
                const Span &s = L.spans[si];
                if (s.shard != 0 || s.run_bytes < 2) continue;
                if (!have || s.file_off < L.spans[lo].file_off) { lo = si; have = true; }
            }
            CHECK(have, "no usable span in shard 0");
            if (have) {
                const uint64_t cut = L.spans[lo].file_off + 1;
                CHECK(::truncate(a.c_str(), (off_t)cut) == 0, "truncate");
                std::vector<uint8_t> buf((size_t)L.spans[lo].total_bytes);
                uint64_t got = 0;
                const Status fs = L.fetch(lo, buf.data(), buf.size(), &got);
                CHECK(fs == ST_ERR_SHORT_READ, "partial read must be SHORT_READ, got %s",
                      status_name(fs));
                CHECK(got == 1, "partial read reported %llu bytes, want 1",
                      (unsigned long long)got);
                bool tested = false;
                for (uint32_t si = 0; si < L.spans.size() && !tested; ++si) {
                    if (L.spans[si].shard != 0 || L.spans[si].file_off < cut) continue;
                    std::vector<uint8_t> b2((size_t)L.spans[si].total_bytes);
                    uint64_t g2 = 0;
                    const Status s2 = L.fetch(si, b2.data(), b2.size(), &g2);
                    CHECK(s2 == ST_ERR_IO && g2 == 0,
                          "a read entirely past the cut must be ERR_IO, got %s/%llu",
                          status_name(s2), (unsigned long long)g2);
                    tested = true;
                }
                CHECK(tested, "no span lay entirely past the cut");
            }
        }
    }
}

int main(int argc, char **argv) {
    g_dir = argc > 1 ? argv[1] : ".";
    const std::vector<Ent> ents = base_ents();
    std::printf("fixture: %zu tensors\n", ents.size());
    uint64_t total = 0;
    for (const Ent &e : ents) total += e.bytes.size();
    std::printf("fixture payload: %llu bytes\n", (unsigned long long)total);

    positive_and_numeric(ents);
    negative_parse_tests();
    negative_structural(ents);

    std::printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
