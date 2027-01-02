// Host-only verification of the two-part NemoChonk Nano GGUF profile.
//
// Build with -DHM_NEMO_NANO=1 (the CMake NEMO_PROFILE define). Shard paths are
// never hardcoded: pass "shard0 shard1 manifest" as argv, or set
// HALOMESH_NANO_GGUF0 / HALOMESH_NANO_GGUF1 / HALOMESH_NANO_MANIFEST. Without
// paths the file-backed checks are skipped and only the pure checks run.
//
// Primary llama.cpp sources for the behaviour pinned here:
//   src-llama-graph.cpp:2591-2595   router bias space (logit vs score)
//   src-models-nemochonk.cpp:16,33  optional decay_min, bias-space key
//   src-models-nemochonk.cpp:404    clamp only when decay_min < 0
//   src-llama-hparams.h:219         ssm_decay_min defaults to 0
#include "../src/nemo_gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

int g_fail = 0;

void check(bool ok, const std::string &name) {
    if (ok) {
        std::printf("ok: %s\n", name.c_str());
    } else {
        std::fprintf(stderr, "FAIL: %s\n", name.c_str());
        ++g_fail;
    }
}

#if HM_NEMO_NANO

bool same_bits(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

void test_grouped_experts() {
    constexpr size_t cols = nemo::kLatent;
    std::array<float, nemo::kTopK> weights;
    std::vector<float> values(cols * nemo::kTopK);
    for (size_t r = 0; r < weights.size(); ++r) {
        weights[r] = float(r + 1) / 37.0f;
        for (size_t i = 0; i < cols; ++i)
            values[r * cols + i] = float(int((r * 19 + i * 31) % 127) - 63) / 3.0f;
    }
    bool exact = true, detects_fusion = false;
    for (size_t i = 0; i < cols; ++i) {
        float ref = weights[0] * values[i], fused = ref;
        for (size_t r = 1; r < weights.size(); ++r) {
            const float x = values[r * cols + i];
            volatile float rounded = weights[r] * x;
            ref += rounded;
            fused = std::fma(weights[r], x, fused);
        }
        exact &= same_bits(nemo::weighted_column(values.data() + i, weights.data()), ref);
        detects_fusion |= !same_bits(ref, fused);
    }
    check(exact && detects_fusion, "grouped experts preserve separate FP32 roundings and order");
    std::fill(values.begin(), values.end(), -0.0f);
    check(same_bits(nemo::weighted_column(values.data(), weights.data()), -0.0f),
          "grouped experts preserve negative zero");
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

bool pread_exact(int fd, void *dst, size_t n, uint64_t off) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, off_t(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += size_t(r);
    }
    return true;
}

bool read_small_file(const std::string &path, std::string &text) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat sb {};
    bool ok = fstat(fd, &sb) == 0 && sb.st_size > 0 && sb.st_size <= 4096;
    if (ok) {
        text.resize(size_t(sb.st_size));
        ok = pread_exact(fd, text.data(), text.size(), 0);
    }
    ::close(fd);
    return ok;
}

bool write_small_file(const std::string &path, const std::string &text) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < text.size()) {
        const ssize_t w = ::write(fd, text.data() + off, text.size() - off);
        if (w <= 0) {
            ::close(fd);
            return false;
        }
        off += size_t(w);
    }
    return ::close(fd) == 0;
}

const char *env_or_null(const char *name) {
    const char *v = std::getenv(name);
    return (v && *v) ? v : nullptr;
}

#endif // HM_NEMO_NANO

// ---------------------------------------------------------------------------
// Checks that must hold in every profile: the shared dtype ids and row_bytes.
// ---------------------------------------------------------------------------
void check_shared_dtypes() {
    check(nemo::kGgufF32 == 0 && nemo::kGgufF16 == 1 && nemo::kGgufQ8_0 == 8 &&
              nemo::kGgufBF16 == 30 && nemo::kGgufMXFP4 == 39,
          "GGUF wire dtype ids are visible in this profile");
    check(nemo::row_bytes(nemo::kGgufF32, 3072) == 12288, "F32 row bytes");
    check(nemo::row_bytes(nemo::kGgufF16, 3072) == 6144, "F16 row bytes");
    check(nemo::row_bytes(nemo::kGgufBF16, 3072) == 6144, "BF16 row bytes");
    check(nemo::row_bytes(nemo::kGgufQ8_0, 3072) == uint64_t(96) * 34, "Q8_0 row bytes");
    check(nemo::row_bytes(nemo::kGgufQ8_0, 32) == 34, "Q8_0 single block is 34 bytes");
    check(nemo::row_bytes(nemo::kGgufQ8_0, 0) == 0 && nemo::row_bytes(nemo::kGgufQ8_0, 31) == 0 &&
              nemo::row_bytes(nemo::kGgufQ8_0, 33) == 0,
          "Q8_0 rows that are not whole blocks are rejected");
    check(nemo::row_bytes(nemo::kGgufMXFP4, 3072) == 0 && nemo::row_bytes(7, 3072) == 0,
          "row_bytes only answers for row-sliced dtypes");
    check(nemo::row_bytes(nemo::kGgufQ8_0, 0xffffffe0u) == uint64_t(0xffffffe0u / 32u) * 34u,
          "Q8_0 row bytes do not overflow 32 bits");
}

#if HM_NEMO_NANO

void check_pinned_constants() {
    check(nemo::kParts == 2 && nemo::kTensors == 1048, "two parts, 1048 tensors");
    check(nemo::kD == 3072 && nemo::kV == 262144 && nemo::kLayers == 40, "pinned model size");
    check(nemo::kHeads == 16 && nemo::kHeadDim == 256 && nemo::kAttnDim == 4096, "attention shape");
    check(nemo::kIdxHeads == 4 && nemo::kIdxDim == 128 && nemo::kIdxProjDim == 512 &&
              nemo::kIdxTopK == 2048,
          "indexer shape");
    check(nemo::kDenseF == 12288 && nemo::kMoeF == 4096 && nemo::kLatent == 768, "FFN shapes");
    check(nemo::kExperts == 512 && nemo::kTopK == 10 && nemo::kHc == 3, "router/hyper-connection");
    check(nemo::kGdpH == 24 && nemo::kGdpD == 128 && nemo::kGdpV == 64 && nemo::kGdpR == 3 &&
              nemo::kGdpConv == 4,
          "recurrent shape");
    check(nemo::kConvCh == 16896, "conv channels");
    check(nemo::kAttnLayers == 8 && nemo::kRecLayers == 32 && nemo::kMoeLayers == 28 &&
              nemo::kDenseLayers == 4,
          "layer composition");
    check(nemo::kRmsEps == 1e-5f && nemo::kIdxEps == 1e-6f && nemo::kRoutedScale == 3.16f,
          "pinned epsilon and routed scale");
    check(nemo::kNemoLoadScratchBytes == uint64_t(4096) * 24 * 17,
          "expert load scratch covers one expert");
}

void check_indexer_scale() {
    const float want = 1.0f / std::sqrt(float(nemo::kIdxDim * nemo::kIdxHeads));
    check(same_bits(nemo::kIdxProjScale, want), "indexer scale is 1/sqrtf(dim*heads), bit exact");
    check(nemo::kIdxProjScale != 1.0f / 32.0f, "indexer scale is not the six-part 1/32");
    check(same_bits(nemo::kAttnScale, 1.0f / std::sqrt(float(nemo::kHeadDim))),
          "attention scale is 1/sqrtf(head_dim)");
}

void check_decay_absent() {
    check(nemo::kDecayMin == 0.0f, "this release has no decay_min");
    const float raw = nemo::softplus_f32(1.0f) * -1.0e6f;
    check(same_bits(nemo::gdn_decay_gate(1.0f, -1.0e6f, nemo::kDecayMin), raw),
          "decay gate is left unclamped");
    check(nemo::gdn_decay_gate(1.0f, -1.0e6f, -20.0f) == -20.0f,
          "the six-part clamp path still exists");
}

void check_mxfp4_layout() {
    // ggml-quants.c dequantize_row_mxfp4: byte j stores columns j and j+16.
    // HaloMesh consumes consecutive pairs, with the even column in the low bits.
    uint8_t raw[4 * 17]{}, data[4 * 16]{}, scales[4]{};
    for (unsigned b = 0; b < 4; ++b) {
        raw[b * 17] = uint8_t(120 + b);
        for (unsigned j = 0; j < 16; ++j)
            raw[b * 17 + 1 + j] = uint8_t(((15 - j) << 4) | ((j + b) & 15));
    }
    nemo::deinterleave_mxfp4_rows(raw, 2, 2, data, scales);
    bool exact = true;
    for (unsigned b = 0; b < 4; ++b) {
        exact &= scales[b] == raw[b * 17];
        for (unsigned i = 0; i < 32; ++i) {
            unsigned expected = raw[b * 17 + 1 + i % 16] >> (4 * (i / 16));
            unsigned actual = data[b * 16 + i / 2] >> (4 * (i % 2));
            exact &= (expected & 15) == (actual & 15);
        }
    }
    check(exact, "Nano MXFP4 preserves every logical column and scale across rows and blocks");
}

void check_router_space() {
    check(!nemo::kRouterBiasOnLogits && std::strcmp(nemo::kRouterBiasSpace, "score") == 0,
          "router bias lives in score space");
    check(nemo::router_select_f32(-10.0f, 4.5399931e-5f, 0.6f) == 4.5399931e-5f + 0.6f,
          "selection adds the bias to the probability");

    const int E = nemo::kExperts, K = nemo::kTopK;
    std::vector<float> logits(E, 0.0f), bias(E, 0.0f);
    logits[3] = -10.0f; // sigmoid ~4.5e-5, so only the bias can lift it
    bias[3] = 0.6f;
    bias[5] = 0.1f;
    std::vector<uint32_t> ids(K, 0);
    std::vector<float> weights(K, 0.0f);
    check(nemo::route_topk_ref(logits.data(), bias.data(), ids.data(), weights.data(),
                               nemo::kRoutedScale),
          "router accepts finite inputs");

    std::vector<float> sig(E), sel(E), logit_sel(E);
    for (int e = 0; e < E; ++e) {
        sig[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        sel[e] = sig[e] + bias[e];
        logit_sel[e] = logits[e] + bias[e];
    }
    std::vector<int> order(E), order_logit(E);
    std::iota(order.begin(), order.end(), 0);
    std::iota(order_logit.begin(), order_logit.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sel[a] > sel[b]; });
    std::stable_sort(order_logit.begin(), order_logit.end(),
                     [&](int a, int b) { return logit_sel[a] > logit_sel[b]; });

    bool ids_ok = true;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        ids_ok = ids_ok && ids[k] == uint32_t(order[k]);
        total += sig[order[k]];
    }
    check(ids_ok, "score-space top-k matches an independent selection");
    check(ids[0] == 3, "score space promotes the biased low-logit expert");
    check(order_logit[0] == 5, "logit space would have selected a different expert");
    bool w_ok = true;
    for (int k = 0; k < K; ++k)
        w_ok = w_ok && same_bits(weights[k],
                                 nemo::route_norm_weight_f32(sig[order[k]], total,
                                                             nemo::kRoutedScale));
    check(w_ok, "weights use the unbiased sigmoid, normalized then scaled");

    std::vector<float> bad(logits);
    bad[0] = INFINITY;
    check(!nemo::route_topk_ref(bad.data(), bias.data(), ids.data(), weights.data(),
                                nemo::kRoutedScale),
          "a non-finite logit is rejected instead of scoring as 1.0");
    std::vector<float> bad_bias(bias);
    bad_bias[0] = NAN;
    check(!nemo::route_topk_ref(logits.data(), bad_bias.data(), ids.data(), weights.data(),
                                nemo::kRoutedScale),
          "a non-finite bias is rejected");
}

void check_schema() {
    const auto &shapes = nemo::layer_shapes();
    int nrec = 0, nattn = 0, nmoe = 0, ndense = 0;
    for (const auto &ls : shapes) {
        nrec += ls.recurrent;
        nattn += ls.attention;
        nmoe += ls.moe;
        ndense += ls.dense;
    }
    check(nrec == nemo::kRecLayers && nattn == nemo::kAttnLayers && nmoe == nemo::kMoeLayers &&
              ndense == nemo::kDenseLayers,
          "pattern composition matches the pinned counts");
    check(nemo::schema_tensor_names().size() == size_t(nemo::kTensors), "schema tensor count");
    check(shapes[0].dense && shapes[1].dense && shapes[38].dense && shapes[39].dense,
          "dense layers are 0, 1, 38, 39");
    check(shapes[2].recurrent && !shapes[2].moe && !shapes[2].dense, "layer 2 has no FFN");
    check(shapes[36].attention && shapes[36].moe, "layer 36 is attention plus MoE");
    check(shapes[3].attention && shapes[3].moe && shapes[7].attention && shapes[7].moe,
          "first attention layers carry MoE");

    const auto binds = nemo::expected_2d_binds();
    auto dtype_of = [&](const char *n) {
        for (const auto &b : binds)
            if (b.name == n) return b.expected_dtype;
        return uint32_t(0xffffffffu);
    };
    check(dtype_of("token_embd.weight") == nemo::kGgufQ8_0, "embedding bind is Q8_0");
    check(dtype_of("output.weight") == nemo::kGgufQ8_0, "output bind is Q8_0");
    check(dtype_of("blk.3.ffn_up_shexp.weight") == nemo::kGgufQ8_0, "shared expert up is Q8_0");
    check(dtype_of("blk.3.ffn_gate_inp.weight") == nemo::kGgufF32, "router gate stays F32");
}

void check_slicing() {
    nemo::TensorMeta t{};
    t.name = "blk.0.attn_q.weight";
    t.dtype = nemo::kGgufQ8_0;
    t.nd = 2;
    t.dims[0] = 3072;
    t.dims[1] = 3072;
    t.abs_off = 1000000;
    t.shard = 0;

    uint32_t rows_covered = 0;
    uint64_t row_bytes_sum = 0;
    bool row_ok = true;
    for (uint32_t r = 0; r < 3; ++r) {
        const auto rs = nemo::plan_slice(t, r, nemo::Split::Row32);
        row_ok = row_ok && rs.rows == 1024 && rs.cols == 3072 && rs.src_row_stride == 1 &&
                 rs.row_off == rows_covered && rs.col_off == 0 &&
                 rs.src_row_bytes == uint64_t(96) * 34 &&
                 rs.bytes == uint64_t(rs.rows) * rs.src_row_bytes &&
                 rs.src_off == t.abs_off + uint64_t(rs.row_off) * rs.src_row_bytes;
        rows_covered += rs.rows;
        row_bytes_sum += rs.bytes;
    }
    check(row_ok, "Row32 slices are contiguous whole-row blocks");
    check(rows_covered == 3072 && row_bytes_sum == uint64_t(3072) * 96 * 34,
          "Row32 tiles the tensor exactly");

    uint32_t cols_covered = 0;
    uint64_t col_bytes_sum = 0;
    bool col_ok = true;
    for (uint32_t r = 0; r < 3; ++r) {
        const auto rs = nemo::plan_slice(t, r, nemo::Split::Col32);
        col_ok = col_ok && rs.rows == 3072 && rs.cols == 1024 && rs.src_row_stride == 0 &&
                 rs.col_off == cols_covered && rs.row_off == 0 &&
                 rs.src_row_bytes == uint64_t(32) * 34 &&
                 rs.src_off == t.abs_off + uint64_t(rs.col_off / 32) * 34 &&
                 rs.bytes == uint64_t(rs.rows) * rs.src_row_bytes;
        cols_covered += rs.cols;
        col_bytes_sum += rs.bytes;
    }
    check(col_ok, "Col32 slices start on whole Q8_0 blocks");
    check(cols_covered == 3072 && col_bytes_sum == uint64_t(3072) * 96 * 34,
          "Col32 tiles the tensor exactly");

    const auto full = nemo::plan_slice(t, 0, nemo::Split::Full);
    check(full.replicated && full.rows == 3072 && full.cols == 3072 &&
              full.src_off == t.abs_off && full.src_row_bytes == uint64_t(96) * 34 &&
              full.bytes == uint64_t(3072) * 96 * 34,
          "Full replication covers the stored tensor");

    nemo::TensorMeta bad = t;
    bad.dims[0] = 3100; // not a whole number of Q8_0 blocks
    check(nemo::plan_slice(bad, 0, nemo::Split::Full).bytes == 0 &&
              nemo::plan_slice(bad, 0, nemo::Split::Row32).bytes == 0 &&
              nemo::plan_slice(bad, 0, nemo::Split::Col32).bytes == 0,
          "a non-block Q8_0 width fails closed");

    nemo::TensorMeta vec{};
    vec.name = "blk.3.exp_probs_b.bias";
    vec.dtype = nemo::kGgufF32;
    vec.nd = 1;
    vec.dims[0] = nemo::kExperts;
    vec.abs_off = 4096;
    vec.shard = 1;
    const auto vs = nemo::plan_slice(vec, 2, nemo::Split::Full);
    check(vs.replicated && vs.rows == 1 && vs.cols == uint32_t(nemo::kExperts) &&
              vs.bytes == uint64_t(nemo::kExperts) * 4 && vs.src_off == vec.abs_off,
          "a replicated 1-D vector is one row of kExperts F32");
}

void check_solo() {
    nemo::NemoArenaAccounting one{}, bad{};
    check(nemo::nemo_arena_accounting(0, one, nemo::Placement::Single) &&
              !nemo::nemo_arena_accounting(1, bad, nemo::Placement::Single) &&
              one.expert_tables == 2 * nemo::kMoeLayers * nemo::kExperts &&
              one.arena_bytes > (49ull << 30) && one.arena_bytes < (50ull << 30),
          "single GPU holds the full Nano and all routed experts");
    static_assert(nemo::kServicePlacement == nemo::Placement::HeadOnly);
    uint64_t total_head = 0;
    for (uint32_t r = 0; r < 3; ++r) {
        nemo::NemoArenaAccounting served{};
        const uint64_t rows = r < 2 ? 87392 : 87360;
        const uint64_t row_bytes = uint64_t(nemo::kD / 32) * 34;
        check(nemo::nemo_arena_accounting(r, served, nemo::kServicePlacement) &&
                  served.expert_tables == one.expert_tables &&
                  served.experts_bytes == one.experts_bytes &&
                  served.bind_count == one.bind_count &&
                  served.binds_bytes + (nemo::kV - rows) * row_bytes == one.binds_bytes &&
                  served.arena_bytes == align_up(served.arena_cursor, nemo::kNemoArenaAlign),
              "each service rank replicates all weights except its exact vocabulary slice");
        total_head += rows;
    }
    check(total_head == nemo::kV && !nemo::nemo_arena_accounting(3, bad, nemo::kServicePlacement),
          "vocabulary covered by exactly three ranks");
    constexpr size_t width = (nemo::kMoeF / 32) * 34;
    std::vector<uint8_t> packed(width * nemo::kD + 2, 0xfd);
    uint8_t row[width];
    for (unsigned y = 0; y < nemo::kD; ++y) {
        for (size_t b = 0; b < width; ++b) row[b] = uint8_t(13 * b + y);
        nemo::pack_shared_down_row(packed.data() + 1, row, y);
    }
    bool exact = packed.front() == 0xfd && packed.back() == 0xfd;
    size_t block = 0;
    for (size_t n : {43u, 43u, 42u}) {
        for (unsigned y = 0; y < nemo::kD; ++y) {
            const auto *p = packed.data() + 1 + (block * nemo::kD + y * n) * 34;
            for (size_t b = 0; b < n * 34; ++b)
                exact &= p[b] == uint8_t(13 * (block * 34 + b) + y);
        }
        block += n;
    }
    check(exact && block == 128, "solo shared down preserves all three exact cluster partitions");
}

void check_accounting() {
    for (uint32_t r = 0; r < 3; ++r) {
        nemo::NemoArenaAccounting acc{};
        check(nemo::nemo_arena_accounting(r, acc), "arena accounting succeeds");
        check(acc.arena_bytes == align_up(acc.arena_cursor, nemo::kNemoArenaAlign),
              "arena size is 2 MiB aligned");
        check(acc.bind_count == nemo::kTensors - 2 * nemo::kMoeLayers,
              "bind count excludes the 3-D expert tables");
        check(acc.expert_tables ==
                  uint32_t(2 * nemo::kMoeLayers * (nemo::kExpertEnd[r] - nemo::kExpertBegin[r])),
              "owned expert table count");
    }
    nemo::NemoArenaAccounting bad{};
    check(!nemo::nemo_arena_accounting(3, bad), "rank 3 is rejected");
    check(nemo::kExpertBegin[0] == 0 && nemo::kExpertEnd[2] == uint32_t(nemo::kExperts) &&
              nemo::kExpertBegin[1] == nemo::kExpertEnd[0] &&
              nemo::kExpertBegin[2] == nemo::kExpertEnd[1],
          "expert ownership is contiguous over all 512 experts");
}

void check_files(const std::array<std::string, nemo::kParts> &paths,
                 const std::string &manifest) {
    nemo::ModelMeta meta;
    std::array<int, nemo::kParts> fds{};
    fds.fill(-1);
    const bool parsed = nemo::parse_gguf(paths, manifest, meta, true, true, &fds);
    check(parsed, "parse_gguf accepts the pinned shards" +
                      (parsed ? std::string() : " (" + meta.error + ")"));
    if (!parsed) {
        bool cleared = true;
        for (int fd : fds) cleared = cleared && fd == -1;
        check(cleared, "a failed parse leaves no owned fds");
        return;
    }
    check(nemo::split_fds_unchanged(fds, meta.split_stamp), "verified fds are unchanged");

    check(meta.tensors.size() == size_t(nemo::kTensors), "parsed tensor count");
    check(uint64_t(meta.tensor_count[0]) + meta.tensor_count[1] == uint64_t(nemo::kTensors),
          "per-shard tensor counts sum to the total");
    check(meta.align == 32, "default 32-byte alignment");
    check(meta.decay_min == 0.0f, "parsed metadata has no decay clamp");
    check(meta.rms_eps == nemo::kRmsEps && meta.idx_eps == nemo::kIdxEps &&
              meta.routed_scale == nemo::kRoutedScale,
          "parsed epsilons and routed scale");
    check(meta.tok.tokens.size() == size_t(nemo::kV) && !meta.tok.merges.empty() &&
              meta.tok.types.size() == size_t(nemo::kV),
          "tokenizer arrays loaded");

    // Structure: every span inside its shard, no overlaps, only alignment gaps,
    // and the last tensor ends exactly at end of file.
    for (uint32_t s = 0; s < nemo::kParts; ++s) {
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        for (const auto &entry : meta.tensors)
            if (entry.second.shard == s)
                spans.push_back({entry.second.abs_off, entry.second.abs_off + entry.second.bytes});
        std::sort(spans.begin(), spans.end());
        bool ok = !spans.empty();
        uint64_t cursor = meta.data_off[s];
        for (const auto &sp : spans) {
            ok = ok && sp.first >= cursor && sp.first < meta.file_size[s] &&
                 sp.second <= meta.file_size[s] && sp.first - cursor < meta.align;
            cursor = sp.second;
        }
        ok = ok && spans.front().first == meta.data_off[s] && cursor == meta.file_size[s];
        check(ok, "shard " + std::to_string(s) + " tensor spans tile the data region");
    }

    // Placement: the three ranks must tile every split tensor and replicate the
    // rest, with Q8_0 slices landing on whole blocks.
    std::unordered_map<std::string, nemo::Split> splits;
    for (const auto &b : nemo::expected_2d_binds()) splits.emplace(b.name, b.split);
    uint64_t per_rank_bytes[3] = {0, 0, 0}, serving_bytes[3]{};
    bool place_ok = true, block_ok = true;
    for (const auto &entry : meta.tensors) {
        const nemo::TensorMeta &t = entry.second;
        if (nemo::is_expert_table_name(t.name)) continue;
        const auto sit = splits.find(t.name);
        const nemo::Split split = sit == splits.end() ? nemo::Split::Full : sit->second;
        uint32_t rows_cov = 0, cols_cov = 0;
        uint64_t bytes_cov = 0;
        for (uint32_t r = 0; r < 3; ++r) {
            const auto rs = nemo::plan_slice(t, r, split);
            if (!rs.bytes || rs.shard != t.shard || rs.src_off < t.abs_off ||
                rs.src_off + rs.bytes > t.abs_off + t.bytes)
                place_ok = false;
            per_rank_bytes[r] += align_up(rs.bytes, 256);
            const auto service = nemo::placed_split(nemo::kServicePlacement, t.name, split);
            place_ok &= service == (t.name == "output.weight" ? nemo::Split::Row32 : nemo::Split::Full);
            serving_bytes[r] += align_up(t.name == "output.weight" ? rs.bytes : t.bytes, 256);
            if (split == nemo::Split::Full) {
                place_ok = place_ok && rs.replicated && rs.src_off == t.abs_off &&
                           rs.bytes == t.bytes;
                bytes_cov = t.bytes;
            } else if (split == nemo::Split::Row32) {
                place_ok = place_ok && rs.src_row_stride == 1 && rs.col_off == 0 &&
                           rs.row_off == rows_cov &&
                           rs.src_row_bytes == nemo::row_bytes(t.dtype, uint32_t(t.dims[0])) &&
                           rs.bytes == uint64_t(rs.rows) * rs.src_row_bytes &&
                           rs.src_off == t.abs_off + uint64_t(rs.row_off) * rs.src_row_bytes;
                rows_cov += rs.rows;
                bytes_cov += rs.bytes;
            } else {
                place_ok = place_ok && rs.src_row_stride == 0 && rs.row_off == 0 &&
                           rs.col_off == cols_cov &&
                           rs.src_row_bytes == nemo::row_bytes(t.dtype, rs.cols) &&
                           rs.bytes == uint64_t(rs.rows) * rs.src_row_bytes &&
                           rs.src_off == t.abs_off + nemo::row_bytes(t.dtype, rs.col_off);
                // Block alignment is measured from the tensor start: GGUF
                // aligns tensors to 32 bytes, not to 34-byte Q8_0 blocks, so
                // the absolute file offset says nothing about block phase.
                if (t.dtype == nemo::kGgufQ8_0 &&
                    (rs.col_off % 32 || rs.cols % 32 || (rs.src_off - t.abs_off) % 34))
                    block_ok = false;
                cols_cov += rs.cols;
            }
        }
        if (split == nemo::Split::Row32)
            place_ok = place_ok && rows_cov == (t.nd == 2 ? t.dims[1] : t.dims[0]) &&
                       bytes_cov == t.bytes;
        if (split == nemo::Split::Col32)
            place_ok = place_ok && cols_cov == t.dims[0];
    }
    bool bind_ok = true;
    for (const auto &b : nemo::expected_2d_binds()) {
        const auto it = meta.tensors.find(b.name);
        bind_ok = bind_ok && it != meta.tensors.end() && it->second.dtype == b.expected_dtype &&
                  it->second.nd == 2 && it->second.dims[0] == b.logical_cols &&
                  it->second.dims[1] == b.logical_rows;
    }
    check(bind_ok, "the bind table matches the file's dtype and shape");
    check(place_ok, "three-rank slices tile or replicate every tensor");
    check(block_ok, "Q8_0 column slices start on whole 34-byte blocks");

    // Experts: contiguous ownership, per-expert file stride, and the last
    // expert ending exactly at the tensor end.
    bool exp_ok = true;
    const auto &shapes = nemo::layer_shapes();
    for (int li = 0; li < nemo::kLayers; ++li) {
        if (!shapes[size_t(li)].moe) continue;
        for (int up = 0; up < 2; ++up) {
            const std::string name = "blk." + std::to_string(li) +
                                     (up ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight");
            const auto it = meta.tensors.find(name);
            if (it == meta.tensors.end()) {
                exp_ok = false;
                continue;
            }
            const nemo::TensorMeta &t = it->second;
            const uint64_t K = t.dims[0], N = t.dims[1], E = t.dims[2];
            const uint64_t B = K / 32;
            const uint64_t raw = N * B * 17;
            exp_ok = exp_ok && t.dtype == nemo::kGgufMXFP4 && t.nd == 3 && E == uint64_t(nemo::kExperts) &&
                     t.bytes == raw * E && t.abs_off + t.bytes <= meta.file_size[t.shard];
            // Each rank owns one contiguous expert range; the three ranges
            // tile the tensor and the last one ends exactly at the tensor end.
            uint64_t expect_begin = t.abs_off;
            for (uint32_t r = 0; r < 3; ++r) {
                const uint32_t e0 = nemo::kExpertBegin[r], e1 = nemo::kExpertEnd[r];
                const uint64_t begin = t.abs_off + uint64_t(e0) * raw;
                const uint64_t end = t.abs_off + uint64_t(e1) * raw;
                exp_ok = exp_ok && e0 < e1 && begin == expect_begin && end > begin;
                expect_begin = end;
            }
            exp_ok = exp_ok && expect_begin == t.abs_off + t.bytes;
        }
    }
    check(exp_ok, "expert tables are owned contiguously and stride correctly");

    // The arena the runtime builds from these slices must equal the exact
    // per-rank accounting, the same equality nemo.cpp enforces at load.
    for (uint32_t r = 0; r < 3; ++r) {
        uint64_t cursor = per_rank_bytes[r];
        const uint32_t nex = nemo::kExpertEnd[r] - nemo::kExpertBegin[r];
        for (int li = 0; li < nemo::kLayers; ++li) {
            if (!shapes[size_t(li)].moe) continue;
            for (int up = 0; up < 2; ++up) {
                const uint64_t K = up ? uint64_t(nemo::kLatent) : uint64_t(nemo::kMoeF);
                const uint64_t N = up ? uint64_t(nemo::kMoeF) : uint64_t(nemo::kLatent);
                const uint64_t dbytes = N * K / 2, sbytes = N * (K / 32);
                for (uint32_t i = 0; i < nex; ++i)
                    cursor += align_up(dbytes, 256) + align_up(sbytes, 256);
            }
        }
        nemo::NemoArenaAccounting acc{};
        const bool ok = nemo::nemo_arena_accounting(r, acc) &&
                        acc.arena_bytes == align_up(cursor, nemo::kNemoArenaAlign) &&
                        acc.binds_bytes == per_rank_bytes[r];
        check(ok, "rank " + std::to_string(r) + " arena accounting matches its slices");
        nemo::NemoArenaAccounting serving{};
        check(nemo::nemo_arena_accounting(r, serving, nemo::kServicePlacement) &&
                  serving.binds_bytes == serving_bytes[r] &&
                  serving.experts_bytes * nex == acc.experts_bytes * nemo::kExperts &&
                  serving.arena_bytes == align_up(serving_bytes[r] + serving.experts_bytes, nemo::kNemoArenaAlign),
              "service arena matches actual full body and per-rank vocabulary bytes");
    }

    // Read real bytes at the planned offsets.
    {
        const auto it = meta.tensors.find("token_embd.weight");
        bool read_ok = it != meta.tensors.end();
        for (uint32_t r = 0; r < 3 && read_ok; ++r) {
            const auto rs = nemo::plan_slice(it->second, r, nemo::Split::Col32);
            uint8_t block[34];
            read_ok = rs.bytes >= 34 && pread_exact(fds[it->second.shard], block, 34, rs.src_off) &&
                      std::isfinite(nemo::f16_to_f32(uint16_t(block[0] | (block[1] << 8))));
        }
        check(read_ok, "each rank reads a decodable Q8_0 block at its embedding slice");
    }
    {
        const auto it = meta.tensors.find("blk.3.exp_probs_b.bias");
        bool ok = it != meta.tensors.end();
        std::vector<float> bias(size_t(nemo::kExperts));
        nemo::RankSlice rs{};
        if (ok) {
            rs = nemo::plan_slice(it->second, 0, nemo::Split::Full);
            ok = rs.replicated && rs.rows == 1 && rs.cols == uint32_t(nemo::kExperts) &&
                 rs.bytes == bias.size() * 4 && it->second.dtype == nemo::kGgufF32 &&
                 pread_exact(fds[it->second.shard], bias.data(), bias.size() * 4, rs.src_off);
        }
        bool finite = ok;
        for (float v : bias) finite = finite && std::isfinite(v);
        check(ok && finite, "the replicated router bias reads as finite F32");
        if (ok) {
            std::vector<float> logits(size_t(nemo::kExperts), 0.25f);
            std::vector<uint32_t> ids(size_t(nemo::kTopK));
            std::vector<float> weights(size_t(nemo::kTopK));
            check(nemo::route_topk_ref(logits.data(), bias.data(), ids.data(), weights.data(),
                                       meta.routed_scale),
                  "the router runs against the real bias");
            bool distinct = true;
            for (size_t k = 1; k < ids.size(); ++k) distinct = distinct && ids[k] != ids[0];
            check(distinct, "selected experts are distinct");
        }
    }

    for (int fd : fds)
        if (fd >= 0) ::close(fd);

    // Negative paths: a manifest that does not match must fail before hashing.
    std::string text;
    if (read_small_file(manifest, text)) {
        std::string tmpl = (std::filesystem::temp_directory_path() / "hm-nano-XXXXXX").string();
        char *dir = mkdtemp(tmpl.data());
        if (dir) {
            const std::string base = std::string(dir) + "/bad.manifest";
            std::string wrong_size = text;
            const size_t last = text.find('\n') - 1;
            wrong_size[last] = wrong_size[last] == '0' ? '1' : '0';
            check(write_small_file(base, wrong_size), "write tampered manifest");
            nemo::ModelMeta m2;
            std::array<int, nemo::kParts> k2{};
            k2.fill(-1);
            const bool rejected = !nemo::parse_gguf(paths, base, m2, true, false, &k2);
            bool cleared = true;
            for (int fd : k2) cleared = cleared && fd == -1;
            check(rejected && cleared, "a size-mismatched manifest is rejected with no fds");

            check(write_small_file(base, text + text), "write over-long manifest");
            nemo::ModelMeta m3;
            k2.fill(-1);
            check(!nemo::parse_gguf(paths, base, m3, true, false, &k2),
                  "a manifest with extra lines is rejected");

            std::string bad_hex = text;
            bad_hex[0] = bad_hex[0] == 'a' ? 'b' : 'a';
            check(write_small_file(base, bad_hex), "write bad-hex manifest");
            nemo::ModelMeta m4;
            k2.fill(-1);
            check(!nemo::parse_gguf(paths, base, m4, true, false, &k2),
                  "a manifest with a changed digest is rejected");

            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        } else {
            check(false, "create scratch directory for negative manifests");
        }
    } else {
        check(false, "read the pinned manifest for negative checks");
    }
}

#endif // HM_NEMO_NANO

} // namespace

int main(int argc, char **argv) {
    check_shared_dtypes();

#if HM_NEMO_NANO
    check_pinned_constants();
    check_indexer_scale();
    check_decay_absent();
    check_mxfp4_layout();
    check_router_space();
    check_schema();
    check_slicing();
    check_accounting();
    check_solo();

    test_grouped_experts();
    std::array<std::string, nemo::kParts> paths;
    std::string manifest;
    if (argc >= 4) {
        for (int i = 0; i < nemo::kParts; ++i) paths[size_t(i)] = argv[1 + i];
        manifest = argv[1 + nemo::kParts];
    } else {
        const char *e0 = env_or_null("HALOMESH_NANO_GGUF0");
        const char *e1 = env_or_null("HALOMESH_NANO_GGUF1");
        const char *em = env_or_null("HALOMESH_NANO_MANIFEST");
        if (e0 && e1 && em) {
            paths[0] = e0;
            paths[1] = e1;
            manifest = em;
        }
    }
    if (manifest.empty()) {
        std::fprintf(stderr,
                     "SKIPPED: file-backed checks need argv <shard0> <shard1> <manifest> or "
                     "HALOMESH_NANO_GGUF0/1 + HALOMESH_NANO_MANIFEST\n");
    } else {
        check_files(paths, manifest);
    }
#else
    (void)argc;
    (void)argv;
    std::fprintf(stderr, "SKIPPED: this is a Nano-profile test; build with -DHM_NEMO_NANO=1\n");
#endif

    if (g_fail) {
        std::fprintf(stderr, "FAILED: %d\n", g_fail);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
