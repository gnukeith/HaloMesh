#include "mtp.hpp"
#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mtp {
namespace {
using namespace nemo;
using hmrt::Engine;
namespace ops = hmrt::ops;

constexpr unsigned MaxHistory = 700, Positions = MaxHistory + 2;
static_assert(HM_NEMO_NANO && Positions <= kIdxTopK && Positions <= hmrt::kMaxRows);
constexpr size_t FileBytes = 3530462432, Data = 19184864, First = 1730460896;

struct Expert {
    uint8_t data[kMoeF * kLatent / 2], scales[kMoeF * kLatent / 32];
    hm_weights view() const { return {data, scales}; }
};
static_assert(sizeof(Expert) == kNemoLoadScratchBytes);

// Exact contiguous block-40 wire layout. Only MXFP4 block interleaving changes in RAM.
constexpr size_t q8(size_t elements) {
    return elements / 32 * 34;
}
struct Weights {
    uint8_t k[q8(kD * kHeadDim)];
    float attn_norm[kD];
    uint8_t o[q8(kAttnDim * kD)], q[q8(kD * kAttnDim)], v[q8(kD * kHeadDim)];
    float bias[kExperts];
    Expert down[kExperts];
    uint8_t shared_down[q8(kMoeF * kD)];
    float gate[kD * kExperts];
    uint8_t latent_down[q8(kD * kLatent)], latent_up[q8(kLatent * kD)];
    float ffn_norm[kD], pre_exp[kD], routed_norm[kLatent];
    Expert up[kExperts];
    uint8_t shared_up[q8(kD * kMoeF)];
    uint8_t indexer[2139136]; // Inactive below kIdxTopK.
    uint8_t eh[q8(2 * kD * kD)];
    float enorm[kD], hnorm[kD], head_norm[kD];
};
static_assert(First + sizeof(Weights) == FileBytes && Data + 2 * q8(size_t(kD) * kV) == First);

bool read_at(int fd, size_t off, void *dst, size_t n) {
    while (n) {
        ssize_t got = pread(fd, dst, n, off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        off += got;
        dst = static_cast<uint8_t *>(dst) + got;
        n -= got;
    }
    return true;
}

bool valid_file(int fd, struct stat &st) {
    uint32_t header[6]{};
    constexpr uint32_t expected[] = {0x46554747, 3, 29, 0, 55, 0};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != FileBytes ||
        !read_at(fd, 0, header, sizeof header) || std::memcmp(header, expected, sizeof header))
        return false;
    // All entries in this pin have four dimensions. Only trusted lengths advance the cursor.
    size_t pos = 19182500;
    auto tensor = [&](const char *name, size_t abs, uint32_t type, uint64_t cols, uint64_t rows = 1,
                      uint64_t planes = 1) {
        const uint64_t len = std::strlen(name), dims[] = {cols, rows, planes, 1}, offset = abs - Data;
        const uint32_t rank = 4;
        uint8_t rec[128];
        const size_t n = 56 + len;
        if (n > sizeof rec || !read_at(fd, pos, rec, n)) return false;
        pos += n;
        auto *p = rec + 8 + len;
        return !std::memcmp(rec, &len, 8) && !std::memcmp(rec + 8, name, len) && !std::memcmp(p, &rank, 4) &&
               !std::memcmp(p + 4, dims, 32) && !std::memcmp(p + 36, &type, 4) &&
               !std::memcmp(p + 40, &offset, 8);
    };
    if (!tensor("output.weight", Data, kGgufQ8_0, kD, kV) ||
        !tensor("token_embd.weight", Data + q8(size_t(kD) * kV), kGgufQ8_0, kD, kV))
        return false;
#define FIELD(name, field, ...) tensor("blk.40." name, First + offsetof(Weights, field), __VA_ARGS__)
    if (!FIELD("attn_k.weight", k, kGgufQ8_0, kD, kHeadDim) ||
        !FIELD("attn_norm.weight", attn_norm, kGgufF32, kD) ||
        !FIELD("attn_output.weight", o, kGgufQ8_0, kAttnDim, kD) ||
        !FIELD("attn_q.weight", q, kGgufQ8_0, kD, kAttnDim) ||
        !FIELD("attn_v.weight", v, kGgufQ8_0, kD, kHeadDim) ||
        !FIELD("exp_probs_b.bias", bias, kGgufF32, kExperts) ||
        !FIELD("ffn_down_exps.weight", down, kGgufMXFP4, kMoeF, kLatent, kExperts) ||
        !FIELD("ffn_down_shexp.weight", shared_down, kGgufQ8_0, kMoeF, kD) ||
        !FIELD("ffn_gate_inp.weight", gate, kGgufF32, kD, kExperts) ||
        !FIELD("ffn_latent_down.weight", latent_down, kGgufQ8_0, kD, kLatent) ||
        !FIELD("ffn_latent_up.weight", latent_up, kGgufQ8_0, kLatent, kD) ||
        !FIELD("ffn_norm.weight", ffn_norm, kGgufF32, kD) ||
        !FIELD("ffn_pre_exp_norm.weight", pre_exp, kGgufF32, kD) ||
        !FIELD("ffn_routed_norm.weight", routed_norm, kGgufF32, kLatent) ||
        !FIELD("ffn_up_exps.weight", up, kGgufMXFP4, kLatent, kMoeF, kExperts) ||
        !FIELD("ffn_up_shexp.weight", shared_up, kGgufQ8_0, kD, kMoeF))
        return false;
    pos = 19184522; // Skip the seven unused sparse indexer entries.
    return FIELD("nextn.eh_proj.weight", eh, kGgufQ8_0, 2 * kD, kD) &&
           FIELD("nextn.enorm.weight", enorm, kGgufF32, kD) &&
           FIELD("nextn.hnorm.weight", hnorm, kGgufF32, kD) &&
           FIELD("nextn.shared_head_norm.weight", head_norm, kGgufF32, kD) && pos == Data - 5;
#undef FIELD
}

struct History {
    uint32_t tokens[Positions + 1], committed;
    unsigned start(const uint32_t *input, unsigned n) const {
        if (committed > n || !std::equal(tokens, tokens + committed, input)) return 0;
        // A repeated call still needs the anchor projection for the first proposal.
        return std::min(committed, n - 1);
    }
};

constexpr unsigned Pages = (Positions + kPageTokens - 1) / kPageTokens;
struct Cache {
    History history;
    uint32_t pos[Positions], slot[Positions], table[Pages], error;
    float gate[kExperts], score;
    alignas(16) uint8_t pages[Pages * kPageBytes];
};
struct Arena {
    Weights w;
    Cache c;
};
Arena *host, *device;
Engine *owner;

void unpack(Weights &w, uint8_t *scratch) {
    auto move = [&](Expert &e, unsigned rows, unsigned cols) {
        std::memcpy(scratch, &e, sizeof e);
        deinterleave_mxfp4_rows(scratch, rows, cols / 32, e.data, e.scales);
    };
    for (auto &e : w.up)
        move(e, kMoeF, kLatent);
    for (auto &e : w.down)
        move(e, kLatent, kMoeF);
}

bool fits(const Engine &e) {
    const auto &w = *e.w.nemo;
    const auto &s = *w.scratch_owner;
    const __uint128_t need = __uint128_t(w.arena_bytes) + w.host_meta_bytes + e.rdma_host_bytes + e.ws_bytes +
                             __uint128_t(e.kv_page_slot_count) * kPageBytes +
                             uint64_t(hmrt::kMaxSeqSlots) * hmrt::kPageTableStride * 4 + 4 +
                             sizeof(hmrt::NemoHost) + s.ag_bytes + kNemoConvBytes + kNemoStateBytes +
                             hmrt::kPageTableStride * 4 + sizeof(Arena);
    return need <= e.memory_budget_bytes;
}
} // namespace

bool reset(Engine &e) {
    if (owner != &e || hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess) return false;
    std::memset(&host->c, 0, sizeof(Cache));
    for (unsigned i = 0; i < Pages; ++i)
        host->c.table[i] = i;
    for (unsigned i = 0; i < Positions; ++i)
        host->c.pos[i] = i;
    return true;
}

bool close(Engine &e) {
    if (!owner) return true;
    if (!reset(e) || hipHostFree(host) != hipSuccess) return false;
    e.memory_budget_bytes += sizeof(Arena);
    host = device = nullptr;
    owner = nullptr;
    return true;
}

bool init(Engine &e, const char *path) {
    auto full = [](const hmrt::TensorRef &w) {
        return w.ptr && w.dtype == hmrt::DType::Q8_0 && w.replicated && w.rows == kV && w.cols == kD &&
               w.bytes == q8(size_t(kD) * kV);
    };
    const auto *w = e.w.nemo.get();
    if (owner || !path || !*path || !w || !w->scratch_owner || !w->scratch_owner->host ||
        !w->scratch_owner->ag_host || w->scratch_owner->ag_bytes < sizeof(Expert) ||
        w->scratch_owner->rows < Positions || !e.stream || !e.device_error || e.cfg.rank ||
        e.cfg.world_size != 1 || !e.seqs.empty() || !full(w->embed) || !full(w->head) || !fits(e))
        return false;
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat before{}, after{};
    void *mem = nullptr, *dev = nullptr;
    if (!valid_file(fd, before) || hipHostMalloc(&mem, sizeof(Arena), hipHostMallocMapped) != hipSuccess) {
        ::close(fd);
        return false;
    }
    host = ::new (mem) Arena;
    owner = &e;
    e.memory_budget_bytes -= sizeof(Arena);
    bool ok = hipHostGetDevicePointer(&dev, mem, 0) == hipSuccess &&
              read_at(fd, First, &host->w, sizeof(Weights)) && !fstat(fd, &after) &&
              after.st_size == before.st_size && after.st_ctim.tv_sec == before.st_ctim.tv_sec &&
              after.st_ctim.tv_nsec == before.st_ctim.tv_nsec;
    if (::close(fd) || !ok || !reset(e)) {
        if (!close(e)) std::fputs("MTP initialization cleanup failed\n", stderr);
        return false;
    }
    device = static_cast<Arena *>(dev);
    unpack(host->w, w->scratch_owner->ag_host);
    return true;
}

namespace {
// The single MTP block has no recurrence before its attention. Catch-up needs
// K/V for all new rows, but only the last query goes through the MoE and head.
bool step(Engine &e, unsigned first, unsigned last, const float *features) {
    const Weights &w = device->w;
    Cache &c = device->c;
    auto &s = *e.w.nemo->scratch_owner;
    auto stream = static_cast<hipStream_t>(e.stream);
    const unsigned rows = last - first + 1;
    constexpr size_t stride = kD * sizeof(float);
    float *en = rows == 1 ? s.streams : s.f32_temp;
    float *hn = rows == 1 ? s.streams + kD : s.cur;
    ops::q8_embed(e.w.nemo->embed, c.history.tokens + first, s.x, rows);
    ops::rmsnorm_f32(s.x, w.enorm, en, rows, kD, kRmsEps);
    // Position zero starts with h=0. All later committed tokens use h[target, t-1].
    const unsigned skip = first == 0;
    if (skip && hipMemsetAsync(hn, 0, stride, stream) != hipSuccess) return false;
    if (rows > skip) ops::rmsnorm_f32(features, w.hnorm, hn + skip * kD, rows - skip, kD, kRmsEps);
    if (rows > 1 && (hipMemcpy2DAsync(s.streams, 2 * stride, en, stride, stride, rows,
                                      hipMemcpyDeviceToDevice, stream) != hipSuccess ||
                     hipMemcpy2DAsync(s.streams + kD, 2 * stride, hn, stride, stride, rows,
                                      hipMemcpyDeviceToDevice, stream) != hipSuccess))
        return false;
    ops::nemo_linear(s.streams, w.eh, s.x, rows, kD, 2 * kD, kD);
    ops::rmsnorm_f32(s.x, w.attn_norm, s.cur, rows, kD, kRmsEps);
    ops::nemo_linear(s.cur, w.k, s.f32_full, rows, kHeadDim, kD, kD);
    ops::nemo_linear(s.cur, w.v, s.f32_full + kHeadDim, rows, kHeadDim, kD, kD);
    // The mandatory index-cache store can read K too. No index selection is reachable.
    ops::kv_store_f16(s.f32_full, s.f32_full + kHeadDim, s.f32_full, kD, c.pages, c.table, c.pos + first,
                      c.slot, rows, 0, kPageBytes);

    const size_t tail = size_t(rows - 1) * kD;
    float *x = s.x + tail;
    ops::rmsnorm_f32(x, w.pre_exp, s.shortcut, 1, kD, kRmsEps);
    ops::f32w_mm(s.shortcut, w.gate, c.gate, 1, kExperts, kD);
    ops::nemo_linear(s.cur + tail, w.q, s.qbuf, 1, kAttnDim, kD, kAttnDim);
    ops::mqa_attention(s.qbuf, c.pages, c.table, c.pos + last, c.slot, nullptr, s.mixed, 1, 0, kPageBytes);
    ops::nemo_linear(s.mixed, w.o, s.f32_full, 1, kD, kAttnDim, kD);
    ops::add_f32_inplace(x, s.f32_full, kD);
    ops::rmsnorm_f32(x, w.ffn_norm, s.cur, 1, kD, kRmsEps);
    ops::nemo_linear(s.cur, w.shared_up, s.mixed, 1, kMoeF, kD, kMoeF);
    ops::relu2_f32_inplace(s.mixed, kMoeF);
    ops::nemo_linear(s.mixed, w.shared_down, s.f32_temp, 1, kD, kMoeF, kD);
    ops::nemo_linear(s.shortcut, w.latent_down, s.mixed, 1, kLatent, kD, kLatent);

    uint32_t ids[kTopK];
    float weights[kTopK];
    if (hipGetLastError() != hipSuccess || !hmrt::sync_producer(e, kExperts) ||
        !route_topk_ref(host->c.gate, host->w.bias, ids, weights, kRoutedScale))
        return false;
    hm_weights up[kTopK], down[kTopK];
    for (int j = 0; j < kTopK; ++j) {
        up[j] = w.up[ids[j]].view();
        down[j] = w.down[ids[j]].view();
    }
    const hm_context ctx{e.stream, e.device_error};
    if (hm_mxfp4_routed_gemv_f32(ctx, s.mixed, up, s.expert_mid, kTopK, kMoeF, kLatent, 0) != HM_OK)
        return false;
    ops::relu2_f32_inplace(s.expert_mid, kTopK * kMoeF);
    if (hm_mxfp4_routed_gemv_f32(ctx, s.expert_mid, down, s.expert_down, kTopK, kLatent, kMoeF, kMoeF) !=
        HM_OK)
        return false;
    ops::weighted_row(s.expert_down, weights, s.routed);
    ops::rmsnorm_f32(s.routed, w.routed_norm, s.mixed, 1, kLatent, kRmsEps);
    ops::nemo_linear(s.mixed, w.latent_up, s.f32_full, 1, kD, kLatent, kD);
    ops::add_f32_inplace(s.f32_temp, s.f32_full, kD);
    ops::add_f32_inplace(x, s.f32_temp, kD);
    ops::rmsnorm_f32(x, w.head_norm, s.head_x, 1, kD, kRmsEps);
    ops::nemo_linear(s.head_x, e.w.nemo->head.ptr, s.head_full, 1, kV, kD, kV);
    ops::logits_local_argmax(s.head_full, 1, kV, 0, c.history.tokens + last + 1, &c.score);
    // The generic argmax error marker is inside Nano's vocabulary. Check the
    // actual device flag and validate the ID before indexing the next embedding.
    return hipGetLastError() == hipSuccess &&
           hipMemcpyAsync(&host->c.error, e.device_error, sizeof(uint32_t), hipMemcpyDeviceToHost, stream) ==
               hipSuccess &&
           hmrt::sync_producer(e, 1) && !host->c.error && std::isfinite(host->c.score) &&
           host->c.history.tokens[last + 1] < kV;
}
} // namespace

bool propose(Engine &e, const uint32_t *tokens, unsigned n, const float *features, uint32_t *out) {
    if (owner != &e || !device || !tokens || !out || !n || n > MaxHistory ||
        (n > 1 && (!features || uintptr_t(features) % 16)) ||
        std::any_of(tokens, tokens + n, [](uint32_t id) { return id >= kV; }))
        return false;
    auto &h = host->c.history;
    unsigned first = h.start(tokens, n);
    h.committed = 0;
    std::copy(tokens + first, tokens + n, h.tokens + first);
    ops::set_ctx(e.stream, e.device_error);
    if (first) features += size_t(first - 1) * kD;
    for (unsigned i = 0; i < 3; ++i) {
        if (!step(e, first, n - 1 + i, features)) {
            device = nullptr; // A failed stream may still own input rows. Only close is safe.
            return false;
        }
        first = n + i;
        features = e.w.nemo->scratch_owner->head_x;
    }
    h.committed = n;
    std::copy_n(h.tokens + n, 3, out);
    return true;
}
} // namespace mtp
