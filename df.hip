#include "kernels/hip/common.hpp"
#include "df.hpp"
#include "runtime_internal.hpp"
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <openssl/sha.h>
#include <sys/stat.h>
#include <unistd.h>

namespace df {
using hmrt::Engine;
namespace ops = hmrt::ops;
using namespace detail;
namespace {
static_assert(HM_NEMO_NANO && D == nemo::kD && Vocab == nemo::kV);
constexpr float Eps = 1e-6f;
constexpr unsigned Span = Limit + Block;
static_assert(Span < 2048);

struct Cache {
    float k[Span * KV], v[Span * KV];
};
struct Scratch {
    Cache cache[Layers];
    uint16_t features[Limit * Features], context[Limit * D];
    float projected[Limit * D], x[Block * D], update[Block * D], coeff[Block * Dyn];
    uint16_t norm[Block * D], input[Block * D], mix[Block * F], attended[Block * Q];
    float query[Block * Q], gate[Block * F], up[Block * F], logits[Block * Vocab],
        cond[Block * Rank];
    uint32_t tokens[Block], ids[Block * Shards * Top], best[Block * Top];
    float vals[Block * Shards * Top], unary[Block * Top];
};
struct Result {
    uint32_t ids[Block - 1], error;
};
struct State {
    Engine *owner;
    void *host, *mapped;
    Scratch *scratch;
    uint32_t history[Limit];
    unsigned cached;
    bool ready;
} state{};
constexpr size_t Pinned = sizeof(Model) + sizeof(Result);
constexpr size_t Bytes = Pinned + sizeof(Scratch);

bool load(int fd, void *memory) {
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != sizeof(Model)) return false;
    auto *data = static_cast<unsigned char *>(memory);
    for (size_t pos = 0; pos < sizeof(Model);) {
        auto got = read(fd, data + pos, sizeof(Model) - pos);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        pos += size_t(got);
    }
    // Check the actual pinned bytes, including all metadata, before using fixed offsets.
    constexpr unsigned char digest[32] = {0x92, 0x83, 0x90, 0xb7, 0x72, 0xc9, 0x5b, 0x05,
                                          0x2c, 0x76, 0xb2, 0x7d, 0x49, 0x7a, 0xc7, 0xe5,
                                          0xba, 0x56, 0x8f, 0x45, 0x56, 0xc1, 0x1d, 0xc4,
                                          0x39, 0x51, 0x7a, 0x38, 0xf5, 0x8b, 0xcf, 0x53};
    unsigned char actual[32];
    return SHA256(data, sizeof(Model), actual) && !std::memcmp(actual, digest, sizeof(actual));
}

__global__ void masks(uint32_t *tokens, unsigned anchor) {
    tokens[threadIdx.x] = threadIdx.x ? 999u : anchor;
}

// Each side combines the current and preceding block row. Both use the
// same projection of the normalized residual. Row zero is left-padded.
template <bool Output> __global__ void convolve(Scratch *s, const uint16_t *base) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    if constexpr (Output)
        s->x[i] += convolution(s->update, base, s->coeff, i, 1);
    else
        s->input[i] = hm::bf16(convolution(s->norm, base, s->coeff, i, 0));
}

__global__ void swiglu(Scratch *s) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    float g = s->gate[i];
    s->mix[i] = hm::bf16((g / (1.f + expf(-g))) * s->up[i]);
}

// One wave normalizes a head in FP32 and rotates matching channels of its two halves.
__global__ void norm_rope(float *x, const uint16_t *weight, unsigned heads, unsigned offset) {
    unsigned head = blockIdx.x, lane = threadIdx.x;
    x += head * H;
    float square = 0;
    for (unsigned i = lane; i < H; i += 32) square = fmaf(x[i], x[i], square);
    float inv = rsqrtf(hm::sum_wave(square) / float(H) + Eps);
    for (unsigned d = lane; d < H / 2; d += 32) {
        float a = x[d] * inv * hm::expand(weight[d]),
              b = x[d + H / 2] * inv * hm::expand(weight[d + H / 2]);
        float sn, cs;
        sincosf(float(offset + head / heads) * frequency[d], &sn, &cs);
        x[d] = a * cs - b * sn;
        x[d + H / 2] = a * sn + b * cs;
    }
}

__global__ void attention(const float *q, const Cache *cache, uint16_t *out, unsigned prefix) {
    __shared__ float scores[Span], partial[8];
    unsigned t = threadIdx.x, lane = t % 32, wave = t / 32, h = blockIdx.x;
    unsigned end = prefix + h / 16 + 1, kv = (h % 16) / 8 * H;
    q += h * H;
    float peak = -INFINITY;
    for (unsigned p = wave; p < end; p += 8) {
        float dot = 0;
        for (unsigned d = lane; d < H; d += 32) dot = fmaf(q[d], cache->k[p * KV + kv + d], dot);
        float z = hm::sum_wave(dot) * rsqrtf(float(H));
        if (!lane) scores[p] = z;
        peak = fmaxf(peak, z);
    }
    if (!lane) partial[wave] = peak;
    hm::sync_lds();
    peak = hm::maximum<32>(lane < 8 ? partial[lane] : -INFINITY);
    hm::sync_lds();
    float total = 0;
    for (unsigned p = t; p < end; p += 256) {
        scores[p] = expf(scores[p] - peak);
        total += scores[p];
    }
    total = hm::sum_wave(total);
    if (!lane) partial[wave] = total;
    hm::sync_lds();
    float denom = hm::sum_wave(lane < 8 ? partial[lane] : 0.f);
    if (t < H) {
        float sum = 0;
        for (unsigned p = 0; p < end; ++p) sum = fmaf(scores[p], cache->v[p * KV + kv + t], sum);
        out[h * H + t] = hm::bf16(sum / denom);
    }
}

// Runtime top-k keys reserve 16 bits for the column. Reduce independent
// vocabulary shards first and order each shortlist by ID for stable ties.
__global__ void order_shards(uint32_t *ids, float *vals) {
    __shared__ uint32_t chosen[Top];
    unsigned t = threadIdx.x, i = blockIdx.x * Top + t;
    unsigned id = ids[i];
    float val = vals[i];
    chosen[t] = id;
    __syncthreads();
    unsigned pos = rank_id(chosen, id);
    ids[blockIdx.x * Top + pos] = id + (blockIdx.x % Shards) * Width;
    vals[blockIdx.x * Top + pos] = val;
}

// Greedy needs only the lattice row conditioned on the preceding winner.
__global__ void select_tokens(const Scratch *s, const Model *w, unsigned anchor, Result *result,
                              uint32_t *error) {
    __shared__ float score[Top];
    __shared__ uint32_t ids[Top], winner;
    unsigned t = threadIdx.x, lane = t % 32;
    // Do not consume a failed shortlist. All lanes must take this exit together.
    if (!t) winner = *error;
    __syncthreads();
    if (winner) {
        if (!t) result->error = winner;
        return;
    }
    for (unsigned row = 0; row < Block - 1; ++row) {
        for (unsigned j = t / 32; j < Top; j += 8) {
            unsigned index = row * Top + j;
            unsigned id = s->ids[row * Shards * Top + s->best[index]];
            float dot = transition(w->prev, w->next, s->cond, anchor, id, row, lane);
            float y = hm::sum_wave(dot) + s->unary[index];
            if (!lane) {
                if (!isfinite(y)) hm::reject(error);
                score[j] = y;
                ids[j] = id;
            }
        }
        __syncthreads();
        if (t < Top) {
            float peak = hm::maximum<32>(score[t]);
            float token = hm::maximum<32>(score[t] == peak ? -float(ids[t]) : -float(Vocab));
            if (!t) {
                winner = unsigned(-token);
                result->ids[row] = winner;
            }
        }
        __syncthreads();
        if (winner >= Vocab) break; // all scores invalid, error already set
        anchor = winner;
    }
    if (!t) result->error = *error;
}
} // namespace

bool close(Engine &e) {
    if (!state.owner) return true;
    if (state.owner != &e) return false;
    state.ready = false;
    auto stream = static_cast<hipStream_t>(e.stream);
    if (!stream) return false;
    bool wiped =
        !state.scratch || hipMemsetAsync(state.scratch, 0, sizeof(Scratch), stream) == hipSuccess;
    if (hipStreamSynchronize(stream) != hipSuccess || !wiped) return false;
    bool ok = true;
    if (state.scratch && hipFree(state.scratch) != hipSuccess)
        ok = false;
    else
        state.scratch = nullptr;
    if (state.host && hipHostFree(state.host) != hipSuccess)
        ok = false;
    else
        state.host = nullptr;
    if (!state.host && !state.scratch) {
        state = {};
        e.memory_budget_bytes += Bytes;
    }
    return ok;
}

bool init(Engine &e, const char *path) {
    auto valid = [](const hmrt::TensorRef &a) {
        return a.ptr && a.replicated && a.dtype == hmrt::DType::Q8_0 && a.rows == Vocab &&
               a.cols == D && a.bytes == size_t(Vocab) * (D / 32) * 34;
    };
    auto *target = e.w.nemo.get();
    if (state.owner || !path || !*path || !e.stream || !e.device_error || e.cfg.world_size != 1 ||
        e.cfg.rank != 0 || !e.seqs.empty() || !target || !target->scratch_owner ||
        !valid(target->embed) || !valid(target->head))
        return false;
    // Reserve the draft for the lifetime of this solo benchmark. The target
    // rechecks its remaining budget at every new sequence.
    const __uint128_t need = __uint128_t(Bytes) + target->arena_bytes + target->host_meta_bytes +
                             e.rdma_host_bytes + e.ws_bytes + e.cfg.kv_pool_bytes +
                             sizeof(hmrt::NemoHost) + target->scratch_owner->ag_bytes +
                             (hmrt::kMaxSeqSlots + 1ull) * hmrt::kPageTableStride * 4 + 4 +
                             nemo::kNemoConvBytes + nemo::kNemoStateBytes;
    if (need > e.memory_budget_bytes) return false;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    state.owner = &e;
    e.memory_budget_bytes -= Bytes;
    bool loaded = hipHostMalloc(&state.host, Pinned, hipHostMallocMapped | hipHostMallocCoherent) ==
                      hipSuccess &&
                  load(fd, state.host);
    if (::close(fd) || !loaded ||
        hipHostGetDevicePointer(&state.mapped, state.host, 0) != hipSuccess ||
        hipMalloc(reinterpret_cast<void **>(&state.scratch), sizeof(Scratch)) != hipSuccess) {
        if (!close(e)) std::fprintf(stderr, "draft resource cleanup failed\n");
        return false;
    }
    state.ready = true;
    return true;
}

void reset() {
    state.cached = 0;
}

bool propose(Engine &e, const uint32_t *tokens, unsigned n, const float *features, uint32_t *out) {
    if (!state.ready || state.owner != &e || !tokens || !n || n > Limit || (!features && n > 1) ||
        !out)
        return false;
    for (unsigned i = 0; i < n; ++i)
        if (tokens[i] >= Vocab) return false;
    unsigned prefix = n - 1, anchor = tokens[prefix];
    unsigned old = reusable(state.history, state.cached, tokens, prefix), count = prefix - old;
    auto *s = state.scratch;
    const auto *w = static_cast<const Model *>(state.mapped);
    auto stream = static_cast<hipStream_t>(e.stream);
    hm_context ctx{e.stream, e.device_error};
    ops::set_ctx(ctx.stream, ctx.device_error);
    // Poison this session on any dispatch or device error. close drains outstanding work.
    state.ready = false;
    auto ok = [] { return hipGetLastError() == hipSuccess; };
    auto mm = [&](const uint16_t *x, const uint16_t *a, float *y, unsigned m, unsigned rows,
                  unsigned k) { return ok() && hm_bf16_gemm(ctx, x, a, y, m, rows, k) == HM_OK; };
    if (count) {
        ops::cast_f32_bf16(features + old * Features, s->features, count * Features);
        if (!mm(s->features, w->fc, s->projected, count, D, Features)) return false;
        ops::rms_norm_f32_bf16(s->projected, w->hidden_norm, s->context, count, D, Eps);
        if (!ok()) return false;
    }
    masks<<<1, Block, 0, stream>>>(s->tokens, anchor);
    if (!ok()) return false;
    ops::q8_embed(e.w.nemo->embed, s->tokens, s->x, Block);
    if (!ok()) return false;
    for (unsigned i = 0; i < Layers; ++i) {
        const auto &l = w->layers[i];
        auto *cache = s->cache + i;
        auto inject = [&](const uint16_t *x, unsigned offset, unsigned rows) {
            if (!mm(x, l.k, cache->k + offset * KV, rows, KV, D) ||
                !mm(x, l.v, cache->v + offset * KV, rows, KV, D))
                return false;
            norm_rope<<<rows * 2, 32, 0, stream>>>(cache->k + offset * KV, l.kn, 2, offset);
            return ok();
        };
        auto input = [&](const uint16_t *norm, const uint16_t *proj, const uint16_t *base) {
            ops::rms_norm_f32_bf16(s->x, norm, s->norm, Block, D, Eps);
            if (!mm(s->norm, proj, s->coeff, Block, Dyn, D)) return false;
            convolve<false><<<Block * D / 256, 256, 0, stream>>>(s, base);
            return ok();
        };
        if (count && !inject(s->context, old, count)) return false;
        if (!input(l.input_norm, l.attn_proj, l.attn_base) || !inject(s->input, prefix, Block) ||
            !mm(s->input, l.q, s->query, Block, Q, D))
            return false;
        norm_rope<<<Block * 16, 32, 0, stream>>>(s->query, l.qn, 16, prefix);
        if (!ok()) return false;
        attention<<<Block * 16, 256, 0, stream>>>(s->query, cache, s->attended, prefix);
        if (!mm(s->attended, l.o, s->update, Block, D, Q)) return false;
        convolve<true><<<Block * D / 256, 256, 0, stream>>>(s, l.attn_base);
        if (!ok() || !input(l.ffn_norm, l.ffn_proj, l.ffn_base) ||
            !mm(s->input, l.gate, s->gate, Block, F, D) || !mm(s->input, l.up, s->up, Block, F, D))
            return false;
        swiglu<<<Block * F / 256, 256, 0, stream>>>(s);
        if (!mm(s->mix, l.down, s->update, Block, D, F)) return false;
        convolve<true><<<Block * D / 256, 256, 0, stream>>>(s, l.ffn_base);
        if (!ok()) return false;
    }
    ops::rms_norm_f32_bf16(s->x, w->norm, s->norm, Block, D, Eps);
    if (!mm(s->norm, w->selector, s->cond, Block, Rank, D)) return false;
    ops::cast_bf16_f32(s->norm, s->x, Block * D);
    if (!ok()) return false;
    // Keep all 16 rows together so each Q8 head block is read only once.
    ops::nemo_linear(s->x, e.w.nemo->head.ptr, s->logits, Block, Vocab, D, Vocab);
    if (!ok()) return false;
    ops::dspine2_topk_local(s->logits + Vocab, (Block - 1) * Shards, Width, 0, Top, s->ids,
                            s->vals);
    if (!ok()) return false;
    order_shards<<<(Block - 1) * Shards, Top, 0, stream>>>(s->ids, s->vals);
    if (!ok()) return false;
    ops::dspine2_topk_local(s->vals, Block - 1, Shards * Top, 0, Top, s->best, s->unary);
    if (!ok()) return false;
    // One mapped result and one stream fence. The host verifier needs all 15 IDs.
    auto result = [](void *base) {
        return reinterpret_cast<Result *>(static_cast<unsigned char *>(base) + sizeof(Model));
    };
    select_tokens<<<1, 256, 0, stream>>>(s, w, anchor, result(state.mapped), ctx.device_error);
    if (!ok() || hipStreamSynchronize(stream) != hipSuccess || result(state.host)->error)
        return false;
    std::memcpy(out, result(state.host)->ids, sizeof(Result::ids));
    std::memcpy(state.history, tokens, prefix * sizeof(uint32_t));
    state.cached = prefix;
    state.ready = true;
    return true;
}
} // namespace df
