#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hmrt {

namespace {
double now_ns() { return double(std::chrono::steady_clock::now().time_since_epoch().count()); }
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
constexpr size_t kNemoAgBytes = size_t(72) << 20;
constexpr size_t kNemoConvBytes = size_t(nemo::kNemoConvBytes);
constexpr size_t kNemoStateBytes = size_t(nemo::kNemoStateBytes);
static_assert(kNemoConvBytes / sizeof(float) ==
              size_t(nemo::kRecLayers) * 3u * size_t(nemo::kConvCh));
static_assert(kNemoStateBytes / sizeof(float) ==
              size_t(nemo::kRecLayers) * size_t(nemo::kGdpH) *
                  size_t(nemo::kGdpD) * size_t(nemo::kGdpD));
constexpr uint64_t kNemoSequenceStateBytes =
    nemo::kNemoConvBytes + nemo::kNemoStateBytes +
    uint64_t(kPageTableStride) * sizeof(uint32_t);

struct NemoWorkspaceLayout {
    uint64_t off_streams = 0, off_x = 0, off_shortcut = 0, off_cur = 0;
#if !HM_NEMO_NANO
    uint64_t off_embed_bf16 = 0;
#endif
    uint64_t off_f32_full = 0, off_f32_temp = 0, off_f32_local = 0;
    uint64_t off_gate_full = 0, off_f32_gate = 0, off_alpha = 0, off_beta = 0;
    uint64_t off_qbuf = 0, off_mixed = 0, off_gdp_out = 0;
    uint64_t off_routed = 0, off_expert_in = 0, off_expert_mid = 0, off_expert_down = 0;
    uint64_t off_expert_rows = 0, off_idx_w = 0, off_idx_topk = 0;
    uint64_t off_idx_scores = 0, off_row_pos = 0, off_row_slot = 0, off_row_tok = 0;
    uint64_t off_runs = 0, off_head_x = 0, off_head_local = 0, off_head_full = 0;
    uint64_t total = 0;
};

NemoWorkspaceLayout nemo_workspace_layout() {
    NemoWorkspaceLayout out;
    const uint64_t rows = uint64_t(kMaxRows);
    uint64_t bytes = 0;
    auto take = [&](uint64_t n) {
        const uint64_t off = align_up(bytes, 256);
        bytes = off + n;
        return off;
    };
    const uint64_t sz_x = rows * nemo::kD * 4;
    const uint64_t sz_row = rows * 4;
    out.off_streams = take(rows * 3 * nemo::kD * 4);
    out.off_x = take(sz_x);
    out.off_shortcut = take(sz_x);
    out.off_cur = take(sz_x);
#if !HM_NEMO_NANO
    out.off_embed_bf16 = take(rows * nemo::kD * 2);
#endif
    out.off_f32_full = take(sz_x);
    out.off_f32_temp = take(sz_x);
    constexpr uint32_t local_cols = ((nemo::kDenseF + 95) / 96) * 32;
    static_assert(nemo::kDenseF >= nemo::kGdpR * nemo::kGdpH * nemo::kGdpD &&
                  nemo::kDenseF >= nemo::kAttnDim && nemo::kDenseF >= nemo::kMoeF);
    static_assert(nemo::kConvCh >= (nemo::kTopK + 1) * nemo::kLatent &&
                  nemo::kConvCh >= nemo::kDenseF);
    out.off_f32_local = take(rows * local_cols * 4);
    out.off_gate_full = take(rows * 512 * 4);
    out.off_f32_gate = take(rows * nemo::kGdpH * nemo::kGdpV * 4);
    out.off_alpha = take(rows * nemo::kGdpH * 4);
    out.off_beta = take(rows * nemo::kGdpH * nemo::kGdpR * 4);
    out.off_qbuf = take(rows * nemo::kAttnDim * 4);
    out.off_mixed = take(rows * nemo::kConvCh * 4);
    out.off_gdp_out = take(rows * nemo::kGdpH * nemo::kGdpV * 4);
    out.off_routed = take(rows * nemo::kLatent * 4);
    out.off_expert_in = take(rows * nemo::kLatent * 4);
    out.off_expert_mid = take(rows * nemo::kMoeF * 4);
    out.off_expert_down = take(rows * nemo::kLatent * 4);
    out.off_expert_rows = take(sz_row);
    out.off_idx_w = take(rows * nemo::kIdxHeads * 4);
    out.off_idx_topk = take(rows * 2048 * 4);
    out.off_idx_scores = take(32ull << 20);
    out.off_row_pos = take(sz_row);
    out.off_row_slot = take(sz_row);
    out.off_row_tok = take(sz_row);
    out.off_runs = take(uint64_t(HM_STEP_MAX_SLOTS) * sizeof(NemoRun));
    out.off_head_x = take(4ull * nemo::kD * 4);
    out.off_head_local = take(4ull * 88000 * 4);
    out.off_head_full = take(4ull * nemo::kV * 4);
    out.total = align_up(bytes, 1ull << 20);
    return out;
}

bool nemo_budget_ok(uint64_t budget, __uint128_t need, const char *stage) {
    if (!budget) {
        std::fprintf(stderr,
                     "halomesh_runtime: nemo %s memory budget missing "
                     "(set HALOMESH_NODE_BUDGET_BYTES)\n",
                     stage);
        return false;
    }
    if (need <= budget) return true;
    const uint64_t shown = need > UINT64_MAX ? UINT64_MAX : uint64_t(need);
    std::fprintf(stderr, "halomesh_runtime: nemo %s memory needs %llu bytes, budget %llu\n",
                 stage, static_cast<unsigned long long>(shown),
                 static_cast<unsigned long long>(budget));
    return false;
}

uint64_t nemo_live_sequence_count(const Engine &e, const SeqState *pending) {
    uint64_t count = 0;
    bool found = false;
    for (const auto &entry : e.seqs) {
        if (entry.second && entry.second->nemo) ++count;
        if (entry.second == pending) found = true;
    }
    if (pending && !pending->nemo && !found) ++count;
    return count;
}

__uint128_t nemo_runtime_base_bytes(const Engine &e) {
    const NemoModel *w = e.w.nemo.get();
    if (!w) return 0;
    __uint128_t total = __uint128_t(w->arena_bytes) + w->host_meta_bytes +
                        e.rdma_host_bytes + e.ws_bytes +
                        __uint128_t(e.kv_page_slot_count) * nemo::kPageBytes +
                        __uint128_t(kMaxSeqSlots) * kPageTableStride * sizeof(uint32_t) + 4u;
    if (w->scratch_owner) {
        if (w->scratch_owner->host) total += sizeof(NemoHost);
        if (w->scratch_owner->ag_host) total += w->scratch_owner->ag_bytes;
    }
    return total;
}
}

uint64_t nemo_workspace_bytes() { return nemo_workspace_layout().total; }

NemoModel::~NemoModel() {
    if (arena_host) {
        if (arena_host_malloc) report_cleanup(hipHostFree(arena_host));
        else {
            if (arena_registered) report_cleanup(hipHostUnregister(arena_host));
            munmap(arena_host, arena_bytes);
        }
    }
    arena_host = nullptr; arena_dev = nullptr; arena_bytes = 0;
}

static bool nemo_alloc_arena(size_t bytes, uint8_t **host, uint8_t **dev, bool *host_malloc,
                             bool *registered) {
    *host = nullptr; *dev = nullptr; *host_malloc = false; *registered = false;
    const size_t align = 2u << 20;
    size_t total = bytes + align;
    void *raw = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return false;
    uintptr_t rawp = reinterpret_cast<uintptr_t>(raw);
    uintptr_t base = (rawp + align - 1) & ~(align - 1);
    if (base > rawp) munmap(raw, base - rawp);
    size_t tail = total - (base - rawp) - bytes;
    if (tail) munmap(reinterpret_cast<void *>(base + bytes), tail);
    madvise(reinterpret_cast<void *>(base), bytes, MADV_HUGEPAGE);
    void *dptr = nullptr;
    if (hipHostRegister(reinterpret_cast<void *>(base), bytes,
                        hipHostRegisterMapped | hipHostRegisterPortable) == hipSuccess) {
        if (hipHostGetDevicePointer(&dptr, reinterpret_cast<void *>(base), 0) == hipSuccess) {
            *host = reinterpret_cast<uint8_t *>(base);
            *dev = static_cast<uint8_t *>(dptr);
            *registered = true;
            return true;
        }
        report_cleanup(hipHostUnregister(reinterpret_cast<void *>(base)));
    }
    munmap(reinterpret_cast<void *>(base), bytes);
    void *m = nullptr;
    if (hipHostMalloc(&m, bytes, hipHostMallocMapped) != hipSuccess) return false;
    if (hipHostGetDevicePointer(&dptr, m, 0) != hipSuccess) {
        report_cleanup(hipHostFree(m));
        return false;
    }
    *host = static_cast<uint8_t *>(m);
    *dev = static_cast<uint8_t *>(dptr);
    *host_malloc = true;
    return true;
}

static bool pread_full(int fd, void *dst, size_t n, uint64_t off) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, off_t(off + got));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        got += size_t(r);
    }
    return true;
}

static TensorRef bind_ref(uint8_t *dev, const nemo::TensorMeta &t, const nemo::RankSlice &rs,
                          int axis, bool replicated) {
    TensorRef tr{};
    tr.ptr = dev;
    tr.bytes = rs.bytes;
    switch (t.dtype) {
    case nemo::kGgufF32: tr.dtype = DType::F32; break;
    case nemo::kGgufBF16: tr.dtype = DType::BF16; break;
    case nemo::kGgufF16: tr.dtype = DType::F16; break;
    case nemo::kGgufQ8_0: tr.dtype = DType::Q8_0; break;
    default: return {};
    }
    tr.axis = axis;
    tr.rows = rs.rows;
    tr.cols = rs.cols;
    tr.glob_rows = rs.glob_rows;
    tr.glob_cols = rs.glob_cols;
    tr.row_off = rs.row_off;
    tr.col_off = rs.col_off;
    tr.replicated = replicated;
    return tr;
}

hm_engine_status_t nemo_load_shards(Engine &e, const hm_load_shards_req_t &req,
                                    hm_load_shards_out_t *out) {
    double t0 = now_ns();
    if (has_legacy_shard_fields(req)) return HM_ENGINE_E_INVALID;
    if (!req.gguf_paths || req.gguf_count != nemo::kParts) return HM_ENGINE_E_INVALID;
    auto model = std::make_unique<NemoModel>();
    std::array<std::string, nemo::kParts> paths;
    for (int i = 0; i < nemo::kParts; ++i) {
        const char *path = req.gguf_paths[i];
        if (!path) return HM_ENGINE_E_INVALID;
        bool nonempty = false;
        for (const char *c = path; *c; ++c)
            if (*c != ' ' && *c != '\t' && *c != '\r' && *c != '\n') {
                nonempty = true;
                break;
            }
        if (!nonempty) return HM_ENGINE_E_INVALID;
        for (int j = 0; j < i; ++j)
            if (std::strcmp(path, req.gguf_paths[j]) == 0) return HM_ENGINE_E_INVALID;
        paths[i] = path;
    }
    const char *manifest_env = std::getenv("HALOMESH_GGUF_MANIFEST");
    const std::string manifest_path = manifest_env ? manifest_env : "";
    if (manifest_path.empty()) {
        std::fprintf(stderr, "halomesh_runtime: nemo GGUF: HALOMESH_GGUF_MANIFEST required\n");
        if (out) out->error_stage = 1;
        return HM_ENGINE_E_LOAD;
    }
    // Verified fds stay open from identity hash through tensor upload.
    std::array<int, nemo::kParts> fds;
    fds.fill(-1);
    if (!nemo::parse_gguf(paths, manifest_path, model->meta, true, true, &fds)) {
        std::fprintf(stderr, "halomesh_runtime: nemo GGUF: %s\n", model->meta.error.c_str());
        if (out) { out->error_stage = 1; }
        return HM_ENGINE_E_LOAD;
    }
    struct FdCloser {
        std::array<int, nemo::kParts> &fds;
        ~FdCloser() {
            for (int &fd : fds)
                if (fd >= 0) { ::close(fd); fd = -1; }
        }
    } close_fds{fds};
    (void)close_fds;
    const auto &meta = model->meta;
    const uint32_t rank = e.cfg.rank;
    const bool solo = HM_NEMO_NANO && e.cfg.world_size == 1;
    if (rank >= 3 || (solo && (rank || e.fabric_ready || e.fabric.connected || e.fabric.rdma)))
        return HM_ENGINE_E_PROTOCOL;
    // Bind table: 2-D/vector slices plus full replicas.
    struct Bind {
        const nemo::TensorMeta *t = nullptr;
        nemo::RankSlice rs{};
        nemo::Split split = nemo::Split::Full;
        uint64_t off = 0;
    };
    std::vector<Bind> binds;
    std::unordered_map<std::string, size_t> bind_idx;
    std::unordered_map<std::string, nemo::Split> split_map;
    for (const auto &b : nemo::expected_2d_binds()) {
        auto it = meta.tensors.find(b.name);
        if (it == meta.tensors.end()) return HM_ENGINE_E_LOAD;
        split_map[it->first] = b.split;
    }
    auto plan_one = [&](const nemo::TensorMeta &t) {
        auto sit = split_map.find(t.name);
        nemo::Split sp = solo || sit == split_map.end() ? nemo::Split::Full : sit->second;
        nemo::RankSlice rs = nemo::plan_slice(t, rank, sp);
        if (!rs.bytes) return false;
        bind_idx[t.name] = binds.size();
        binds.push_back({&t, rs, sp, 0});
        return true;
    };
    for (const auto &[name, t] : meta.tensors) {
        if (nemo::is_expert_table_name(name)) continue;
        if (!plan_one(t)) return HM_ENGINE_E_LOAD;
    }
    struct ExpSpec {
        uint32_t layer;
        bool up;
        const nemo::TensorMeta *t;
        std::vector<uint64_t> data_off, scale_off;
    };
    std::vector<ExpSpec> exps;
    const auto &shapes = nemo::layer_shapes();
    model->expert_begin = nemo::kExpertBegin[rank];
    model->expert_end = solo ? nemo::kExperts : nemo::kExpertEnd[rank];
    const uint32_t nex = model->expert_end - model->expert_begin;
    uint64_t arena_cursor = 0;
    for (auto &b : binds) {
        arena_cursor = align_up(arena_cursor, 256);
        b.off = arena_cursor;
        arena_cursor += align_up(b.rs.bytes, 256);
    }
    for (int li = 0; li < nemo::kLayers; ++li) {
        if (!shapes[li].moe) continue;
        for (int up = 0; up < 2; ++up) {
            std::string name = "blk." + std::to_string(li) + (up ? ".ffn_up_exps.weight"
                                                                 : ".ffn_down_exps.weight");
            auto it = meta.tensors.find(name);
            if (it == meta.tensors.end()) return HM_ENGINE_E_LOAD;
            const auto &t = it->second;
            uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]);
            uint32_t B = K / 32;
            uint64_t dbytes = uint64_t(N) * K / 2, sbytes = uint64_t(N) * B;
            ExpSpec es{uint32_t(li), up != 0, &t, {}, {}};
            es.data_off.resize(nex); es.scale_off.resize(nex);
            for (uint32_t i = 0; i < nex; ++i) {
                arena_cursor = align_up(arena_cursor, 256);
                es.data_off[i] = arena_cursor; arena_cursor += align_up(dbytes, 256);
                es.scale_off[i] = arena_cursor; arena_cursor += align_up(sbytes, 256);
            }
            exps.push_back(std::move(es));
        }
    }
    const uint64_t total = align_up(arena_cursor, 2u << 20);
    nemo::NemoArenaAccounting arena_accounting{};
    if (!nemo::nemo_arena_accounting(rank, arena_accounting, solo) ||
        arena_accounting.arena_bytes != total)
        return HM_ENGINE_E_PROTOCOL;
    if (!e.memory_budget_bytes) {
        std::fprintf(stderr, "halomesh_runtime: nemo load memory budget missing "
                             "(set HALOMESH_NODE_BUDGET_BYTES)\n");
        return HM_ENGINE_E_BUDGET;
    }
    const uint32_t tok_bos = meta.tok.bos, tok_eos = meta.tok.eos, tok_pad = meta.tok.pad;
    bool tok_owned = false;
    struct TokCleanup {
        Engine &e;
        bool &owned;
        TokCleanup(Engine &engine, bool &flag) : e(engine), owned(flag) {}
        ~TokCleanup() { if (owned) tokenizer_free(e); }
    } tok_cleanup(e, tok_owned);
    hm_engine_status_t tst = tokenizer_load_nemo(e, meta.tok);
    if (tst != HM_ENGINE_OK) return tst;
    tok_owned = true;
    const uint64_t tok_bytes = uint64_t(tokenizer_resident_bytes(e));
    const uint64_t meta_tok_bytes = uint64_t(nemo::nemo_tokenizer_meta_bytes(meta.tok));
    const uint64_t model_meta_bytes = uint64_t(nemo::nemo_model_meta_bytes(meta));
    model->meta.tok = nemo::TokenizerMeta{};
    const uint64_t host_meta_bytes = tok_bytes + model_meta_bytes;
    const __uint128_t tok_peak =
        __uint128_t(tok_bytes) + meta_tok_bytes + model_meta_bytes;
    const __uint128_t arena_peak =
        __uint128_t(total) + nemo::kNemoLoadScratchBytes + host_meta_bytes;
    if (!nemo_budget_ok(e.memory_budget_bytes,
                       tok_peak > arena_peak ? tok_peak : arena_peak, "load"))
        return HM_ENGINE_E_BUDGET;
    model->host_meta_bytes = host_meta_bytes;
    if (!nemo_alloc_arena(size_t(total), &model->arena_host, &model->arena_dev,
                          &model->arena_host_malloc, &model->arena_registered)) {
        if (out) out->error_stage = 2;
        return HM_ENGINE_E_HIP;
    }
    model->arena_bytes = size_t(total);
    if (!nemo::split_fds_unchanged(fds, meta.split_stamp)) {
        std::fprintf(stderr, "halomesh_runtime: nemo GGUF shard changed before upload\n");
        return HM_ENGINE_E_LOAD;
    }
    uint64_t nvme = 0;
    std::vector<uint8_t> scratch;
    scratch.reserve(size_t(nemo::kNemoLoadScratchBytes));
    // Copy local slices.
    for (auto &b : binds) {
        const auto &t = *b.t;
        const auto &rs = b.rs;
        uint8_t *dst = model->arena_host + b.off;
#if HM_NEMO_NANO
        if (solo && t.name.ends_with(".ffn_down_shexp.weight")) {
            constexpr size_t width = (nemo::kMoeF / 32) * 34;
            constexpr unsigned chunk = 128;
            static_assert(chunk * width <= nemo::kNemoLoadScratchBytes && nemo::kD % chunk == 0);
            if (rs.bytes != width * nemo::kD || rs.rows != nemo::kD ||
                rs.cols != nemo::kMoeF || t.dtype != nemo::kGgufQ8_0) return HM_ENGINE_E_LOAD;
            scratch.resize(chunk * width);
            for (unsigned y = 0; y < nemo::kD; y += chunk) {
                if (!pread_full(fds[t.shard], scratch.data(), chunk * width, rs.src_off + y * width))
                    return HM_ENGINE_E_LOAD;
                for (unsigned j = 0; j < chunk; ++j)
                    nemo::pack_shared_down_row(dst, scratch.data() + j * width, y + j);
            }
            nvme += rs.bytes;
            continue;
        }
#endif
        if (b.split == nemo::Split::Full || rs.src_row_stride == 1) {
            if (!pread_full(fds[t.shard], dst, rs.bytes, rs.src_off)) return HM_ENGINE_E_LOAD;
            nvme += rs.bytes;
        } else {
            // Column slice: copy local contiguous columns for every row in chunks.
            const uint32_t K = uint32_t(t.dims[0]);
            const uint32_t src_row = nemo::row_bytes(t.dtype, K);
            const uint32_t take = rs.src_row_bytes;
            const uint64_t skip = rs.src_off - t.abs_off;
            if (!take || take > src_row || skip > src_row - take ||
                rs.bytes != uint64_t(rs.rows) * take)
                return HM_ENGINE_E_LOAD;
            const uint32_t chunk = std::max(1u, (1u << 20) / std::max(1u, src_row));
            if (size_t(chunk) * src_row > nemo::kNemoLoadScratchBytes)
                return HM_ENGINE_E_PROTOCOL;
            scratch.resize(size_t(chunk) * src_row);
            for (uint32_t r0 = 0; r0 < rs.rows; r0 += chunk) {
                uint32_t n = std::min(chunk, rs.rows - r0);
                uint64_t src = t.abs_off + uint64_t(r0) * src_row;
                if (!pread_full(fds[t.shard], scratch.data(), size_t(n) * src_row, src))
                    return HM_ENGINE_E_LOAD;
                for (uint32_t r = 0; r < n; ++r)
                    std::memcpy(dst + size_t(r0 + r) * take,
                                scratch.data() + size_t(r) * src_row + skip,
                                take);
                nvme += size_t(n) * src_row;
            }
        }
    }
    // Copy local MXFP4 experts and deinterleave into hm_weights layout.
    model->layers.resize(nemo::kLayers);
    for (auto &l : model->layers) l.experts.resize(nex);
    for (auto &es : exps) {
        const auto &t = *es.t;
        uint32_t K = uint32_t(t.dims[0]), N = uint32_t(t.dims[1]), B = K / 32;
        uint64_t raw = uint64_t(N) * B * 17;
        if (raw > nemo::kNemoLoadScratchBytes) return HM_ENGINE_E_PROTOCOL;
        scratch.resize(size_t(raw));
        for (uint32_t i = 0; i < nex; ++i) {
            uint32_t eid = model->expert_begin + i;
            uint64_t src = t.abs_off + uint64_t(eid) * raw;
            if (!pread_full(fds[t.shard], scratch.data(), size_t(raw), src)) return HM_ENGINE_E_LOAD;
            nvme += raw;
            uint8_t *d = model->arena_host + es.data_off[i];
            uint8_t *sc = model->arena_host + es.scale_off[i];
            nemo::deinterleave_mxfp4_rows(scratch.data(), N, B, d, sc);
            hm_weights w{model->arena_dev + es.data_off[i], model->arena_dev + es.scale_off[i]};
            auto &l = model->layers[es.layer];
            if (es.up) { l.experts[i].w1 = w; l.experts[i].w3 = {}; }
            else l.experts[i].w2 = w;
        }
    }
    if (!nemo::split_fds_unchanged(fds, meta.split_stamp)) {
        std::fprintf(stderr, "halomesh_runtime: nemo GGUF shard changed during upload\n");
        return HM_ENGINE_E_LOAD;
    }
    for (int &fd : fds)
        if (fd >= 0) { ::close(fd); fd = -1; }
    // Bind references.
    std::unordered_map<std::string, TensorRef> refs;
    refs.reserve(binds.size());
    for (auto &b : binds) {
        int axis = b.split == nemo::Split::Row32 ? 1 : (b.split == nemo::Split::Col32 ? 2 : 0);
        refs.emplace(b.t->name, bind_ref(model->arena_dev + b.off, *b.t, b.rs, axis,
                                         b.split == nemo::Split::Full));
    }
    auto get = [&](const std::string &name) -> TensorRef {
        auto it = refs.find(name);
        if (it == refs.end()) {
            std::fprintf(stderr, "halomesh_runtime: nemo missing ref %s\n", name.c_str());
            return {};
        }
        return it->second;
    };
    auto host_bias_off = [&](const std::string &name, const TensorRef &ref,
                             uint64_t *out_off) -> bool {
        auto bi = bind_idx.find(name);
        if (bi == bind_idx.end() || bi->second >= binds.size()) return false;
        const Bind &b = binds[bi->second];
        const uint64_t want = uint64_t(nemo::kExperts) * sizeof(float);
        if (!b.t || b.t->name != name || b.split != nemo::Split::Full || !b.rs.replicated ||
            b.t->dtype != nemo::kGgufF32 || b.rs.rows != 1 ||
            b.rs.cols != uint32_t(nemo::kExperts) || b.rs.bytes != want)
            return false;
        if (ref.dtype != DType::F32 || ref.bytes != want || ref.rows != 1 ||
            ref.cols != uint32_t(nemo::kExperts) || !ref.replicated)
            return false;
        if (!nemo::host_view(model->arena_host, model->arena_dev, model->arena_bytes, b.off,
                             size_t(want), ref.ptr))
            return false;
        *out_off = b.off;
        return true;
    };
    model->embed = get("token_embd.weight");
    model->head = get("output.weight");
#if HM_NEMO_NANO
    // The embedding gather consumes precisely one block-aligned column slice.
    if (model->embed.replicated != solo || model->embed.cols != (solo ? nemo::kD : nemo::kD / 3) ||
        model->embed.col_off != rank * model->embed.cols ||
        model->head.replicated != solo || model->head.glob_rows != nemo::kV)
        return HM_ENGINE_E_LOAD;
#endif
    model->out_norm = get("output_norm.weight");
    model->hc_head = get("hc_head_read.weight");
    int ai = 0;
    for (int li = 0; li < nemo::kLayers; ++li) {
        auto &l = model->layers[li];
        const auto &sh = shapes[li];
        auto p = "blk." + std::to_string(li) + ".";
        l.attn_norm = get(p + "attn_norm.weight");
        l.hc_attn_read = get(p + "hc_attn_read.weight");
        l.hc_attn_write = get(p + "hc_attn_write.weight");
        l.hc_attn_mix = get(p + "hc_attn_mix.weight");
        if (sh.recurrent) {
            l.wq = get(p + "attn_q.weight");
            l.wk = get(p + "attn_k.weight");
            l.wv = get(p + "attn_v.weight");
            l.wo = get(p + "attn_output.weight");
            l.wg = get(p + "attn_gate.weight");
            l.conv = get(p + "ssm_conv1d.weight");
            l.alpha = get(p + "ssm_alpha.weight");
            l.beta = get(p + "ssm_beta.weight");
            l.ssm_a = get(p + "ssm_a.weight");
            l.ssm_dt = get(p + "ssm_dt.bias");
            l.ssm_norm = get(p + "ssm_norm.weight");
        } else {
            l.attn_index = ai++;
            l.aq = get(p + "attn_q.weight");
            l.ak = get(p + "attn_k.weight");
            l.av = get(p + "attn_v.weight");
            l.ao = get(p + "attn_output.weight");
            l.idx_qn_w = get(p + "indexer.q_norm.weight");
            l.idx_qn_b = get(p + "indexer.q_norm.bias");
            l.idx_kn_w = get(p + "indexer.k_norm.weight");
            l.idx_kn_b = get(p + "indexer.k_norm.bias");
            l.idx_qb = get(p + "indexer.attn_q_b.weight");
            l.idx_k = get(p + "indexer.attn_k.weight");
            l.idx_proj = get(p + "indexer.proj.weight");
        }
        l.has_ffn = sh.moe || sh.dense;
        l.moe = sh.moe;
        if (l.has_ffn) {
            l.ffn_norm = get(p + "ffn_norm.weight");
            l.hc_ffn_read = get(p + "hc_ffn_read.weight");
            l.hc_ffn_write = get(p + "hc_ffn_write.weight");
            l.hc_ffn_mix = get(p + "hc_ffn_mix.weight");
            if (sh.moe) {
                l.hc_moe_read = get(p + "hc_moe_read.weight");
                l.pre_exp_norm = get(p + "ffn_pre_exp_norm.weight");
                l.gate = get(p + "ffn_gate_inp.weight");
                l.gate_bias = get(p + "exp_probs_b.bias");
                if (!host_bias_off(p + "exp_probs_b.bias", l.gate_bias, &l.gate_bias_host_off))
                    return HM_ENGINE_E_LOAD;
                l.latent_down = get(p + "ffn_latent_down.weight");
                l.latent_up = get(p + "ffn_latent_up.weight");
                l.routed_norm = get(p + "ffn_routed_norm.weight");
                l.sh_up = get(p + "ffn_up_shexp.weight");
                l.sh_down = get(p + "ffn_down_shexp.weight");
                if (l.sh_up.rows != l.sh_down.cols) return HM_ENGINE_E_LOAD;
            } else {
                l.dense_up = get(p + "ffn_up.weight");
                l.dense_down = get(p + "ffn_down.weight");
            }
        }
    }
    model->nvme_bytes = nvme;
    model->resident_bytes = total;
    if (out) {
        out->resident_bytes = total;
        out->nvme_read_bytes = nvme;
        out->elapsed_ns = uint64_t(now_ns() - t0);
        for (int k = 0; k < 3; ++k) out->per_file_ns[k] = out->elapsed_ns;
        out->files_loaded = nemo::kParts;
        out->verify_ok = 1;
        out->vocab_size = nemo::kV;
        out->eos_token_id = tok_eos;
        out->bos_token_id = tok_bos;
        out->pad_token_id = tok_pad;
    }
    e.w.nemo = std::move(model);
    e.w.loaded = true;
    e.load_done = true;
    tok_owned = false;
    return HM_ENGINE_OK;
}

// ----------------------------- workspace --------------------------------
hm_engine_status_t NemoScratch::allocate_host() {
    if (host || ag_host) return HM_ENGINE_E_PROTOCOL;
    void *p = nullptr;
    if (hipHostMalloc(&p, sizeof(NemoHost), hipHostMallocDefault) != hipSuccess)
        return HM_ENGINE_E_HIP;
    host = ::new (p) NemoHost;
    ag_bytes = kNemoAgBytes;
    if (hipHostMalloc(&p, ag_bytes, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
        return HM_ENGINE_E_HIP;
    ag_host = static_cast<uint8_t *>(p);
    return HM_ENGINE_OK;
}

// Stable counting sort. The destination refers to the original row-major
// local slot, so grouping experts never changes the top-k accumulation order.
bool NemoHost::group_routes(uint32_t rows, uint32_t begin, uint32_t end) {
    if (rows > kMaxRows || begin >= end || end > nemo::kExperts) return false;
    const uint32_t n = rows * nemo::kTopK;
    std::fill_n(offset, end - begin + 1, 0u);
    for (uint32_t i = 0; i < n; ++i) {
        const auto id = ids[i];
        if (id >= nemo::kExperts) return false;
        if (id >= begin && id < end && ++offset[id - begin] > rows) return false;
    }
    uint32_t total = 0;
    for (uint32_t i = 0; i < end - begin; ++i) {
        total += offset[i];
        offset[i] = total;
    }
    offset[end - begin] = total;
    for (uint32_t i = n; i-- > 0;) {
        const auto id = ids[i];
        if (id < begin || id >= end) continue;
        const uint32_t dst = --offset[id - begin];
        expert_rows[dst] = i / nemo::kTopK;
        expert_dest[dst] = --total;
        expert_weights[dst] = weights[i];
    }
    return true;
}

hm_engine_status_t nemo_workspace_init(Engine &e) {
    if (!e.w.nemo || e.w.nemo->scratch_owner || e.stream || e.hip_graphs)
        return HM_ENGINE_E_PROTOCOL;
    const uint64_t pages = e.cfg.kv_pool_bytes / nemo::kPageBytes;
    if (!pages || pages > HM_KV_PAGE_SLOTS) return HM_ENGINE_E_CAPACITY;
    auto &w = *e.w.nemo;
    const NemoWorkspaceLayout layout = nemo_workspace_layout();
    const uint64_t total = layout.total;
    const uint64_t kv_bytes = pages * uint64_t(nemo::kPageBytes);
    const uint64_t table_bytes =
        uint64_t(kMaxSeqSlots) * uint64_t(kPageTableStride) * sizeof(uint32_t);
    const uint64_t host_staging = uint64_t(sizeof(NemoHost)) + kNemoAgBytes;
    const __uint128_t need = __uint128_t(w.arena_bytes) + w.host_meta_bytes +
        e.rdma_host_bytes + kv_bytes + table_bytes + 4u + total + host_staging +
        __uint128_t(nemo_live_sequence_count(e, nullptr)) * kNemoSequenceStateBytes;
    if (!nemo_budget_ok(e.memory_budget_bytes, need, "workspace"))
        return HM_ENGINE_E_BUDGET;
    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) return HM_ENGINE_E_HIP;
    e.stream = stream;
    hipEvent_t event;
    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return HM_ENGINE_E_HIP;
    e.consumed = event;
    if (hipEventCreateWithFlags(&event, hipEventDisableTiming) != hipSuccess) return HM_ENGINE_E_HIP;
    e.produced = event;
    if (hipMalloc(reinterpret_cast<void **>(&e.device_error), 4) != hipSuccess) return HM_ENGINE_E_HIP;
    if (hipMemsetAsync(e.device_error, 0, 4, stream) != hipSuccess) return HM_ENGINE_E_HIP;
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    e.kv_page_slot_count = uint32_t(pages);
    if (hipMalloc(reinterpret_cast<void **>(&e.kv_pages),
                  size_t(e.kv_page_slot_count) * nemo::kPageBytes) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (hipMalloc(reinterpret_cast<void **>(&e.page_table_dev),
                  size_t(kMaxSeqSlots) * kPageTableStride * 4) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (hipMemsetAsync(e.page_table_dev, 0xff, size_t(kMaxSeqSlots) * kPageTableStride * 4,
                       stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    init_pages(e);
    auto ws = std::make_unique<NemoScratch>();
    ws->rows = uint32_t(kMaxRows);
    void *mem = nullptr;
    if (hipMalloc(&mem, size_t(total)) != hipSuccess) return HM_ENGINE_E_HIP;
    e.ws = static_cast<uint8_t *>(mem);
    e.ws_bytes = total;
    auto *base = e.ws;
#define NEMO_SET(field, type) ws->field = reinterpret_cast<type *>(base + layout.off_##field)
    NEMO_SET(streams, float); NEMO_SET(x, float); NEMO_SET(shortcut, float);
    NEMO_SET(cur, float);
#if !HM_NEMO_NANO
    NEMO_SET(embed_bf16, uint16_t);
#endif
    NEMO_SET(f32_full, float); NEMO_SET(f32_temp, float); NEMO_SET(f32_local, float);
    NEMO_SET(gate_full, float); NEMO_SET(f32_gate, float); NEMO_SET(alpha, float);
    NEMO_SET(beta, float); NEMO_SET(qbuf, float);
    NEMO_SET(mixed, float); NEMO_SET(gdp_out, float);
    NEMO_SET(routed, float); NEMO_SET(expert_in, float); NEMO_SET(expert_mid, float);
    NEMO_SET(expert_down, float);
    NEMO_SET(expert_rows, uint32_t);
    NEMO_SET(idx_w, float);
    NEMO_SET(idx_topk, int32_t); NEMO_SET(idx_scores, float);
    NEMO_SET(row_pos, uint32_t); NEMO_SET(row_slot, uint32_t); NEMO_SET(row_tok, uint32_t);
    NEMO_SET(runs, NemoRun); NEMO_SET(head_x, float); NEMO_SET(head_local, float);
    NEMO_SET(head_full, float);
#undef NEMO_SET
    w.scratch_owner = std::move(ws);
    const auto status = w.scratch_owner->allocate_host();
    if (status != HM_ENGINE_OK) return status;
    ops::set_ctx(e.stream, e.device_error);
    return HM_ENGINE_OK;
}

// ---------------------------- sequence state ----------------------------
// Fence every accepted wipe before releasing recurrent buffers or KV pages.
static hm_engine_status_t nemo_wipe_and_fence(Engine &e, const SeqState &s) {
    const auto &ns = *s.nemo;
    auto stream = static_cast<hipStream_t>(e.stream);
    if (!stream) {
        report_cleanup(hipErrorInvalidValue);
        return HM_ENGINE_E_HIP;
    }
    bool ok = true;
    if (e.w.nemo) {
        for (uint32_t page : s.pages) {
            if (page == UINT32_MAX) continue;
            // Nemo has no shared prefix pages. Never wipe a shared or invalid page.
            if (!e.kv_pages || page >= e.kv_page_slot_count ||
                page >= e.kv_page_refcount.size() || e.kv_page_refcount[page] != 1) {
                report_cleanup(hipErrorInvalidValue);
                ok = false;
                continue;
            }
            auto st = hipMemsetAsync(e.kv_pages + size_t(page) * nemo::kPageBytes,
                                     0, nemo::kPageBytes, stream);
            if (st != hipSuccess) { report_cleanup(st); ok = false; }
        }
    }
    if (ns.conv) {
        hipError_t st = hipMemsetAsync(ns.conv, 0, kNemoConvBytes, stream);
        if (st != hipSuccess) { report_cleanup(st); ok = false; }
    }
    if (ns.state) {
        hipError_t st = hipMemsetAsync(ns.state, 0, kNemoStateBytes, stream);
        if (st != hipSuccess) { report_cleanup(st); ok = false; }
    }
    hipError_t fence = hipStreamSynchronize(stream);
    if (fence != hipSuccess) { report_cleanup(fence); ok = false; }
    return ok ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

hm_engine_status_t nemo_seq_init(Engine &e, SeqState &s) {
    if (s.nemo) return HM_ENGINE_E_PROTOCOL;
    if (!e.stream) {
        report_cleanup(hipErrorInvalidValue);
        return HM_ENGINE_E_HIP;
    }
    const uint64_t live = nemo_live_sequence_count(e, &s);
    const __uint128_t need =
        nemo_runtime_base_bytes(e) + __uint128_t(live) * kNemoSequenceStateBytes;
    if (!nemo_budget_ok(e.memory_budget_bytes, need, "sequence"))
        return HM_ENGINE_E_BUDGET;
    auto ns = std::make_unique<NemoSeq>();
    if (hipMalloc(reinterpret_cast<void **>(&ns->conv), kNemoConvBytes) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (!ns->conv) {
        report_cleanup(hipErrorInvalidValue);
        return HM_ENGINE_E_HIP;
    }
    if (hipMalloc(reinterpret_cast<void **>(&ns->state), kNemoStateBytes) != hipSuccess ||
        !ns->state) {
        // The stream has not touched conv; release it synchronously. If even
        // that fails, retain ownership on the sequence as poisoned state.
        if (ns->state) {
            report_cleanup(hipErrorInvalidValue);
            ns->state = nullptr;
        }
        hipError_t st = hipFree(ns->conv);
        if (st == hipSuccess) {
            ns->conv = nullptr;
            return HM_ENGINE_E_HIP;
        }
        report_cleanup(st);
        ns->failed = true;
        s.nemo = ns.release();
        return HM_ENGINE_E_HIP;
    }
    auto stream = static_cast<hipStream_t>(e.stream);
    bool wiped = true;
    hipError_t st = hipMemsetAsync(ns->conv, 0, kNemoConvBytes, stream);
    if (st != hipSuccess) { report_cleanup(st); wiped = false; }
    st = hipMemsetAsync(ns->state, 0, kNemoStateBytes, stream);
    if (st != hipSuccess) { report_cleanup(st); wiped = false; }
    if (wiped) {
        s.nemo = ns.release();
        return HM_ENGINE_OK;
    }
    // A failed zeroing must not expose or reuse unverified memory. Fence any
    // queued wipe, retain both buffers on the sequence, and fail closed.
    hipError_t fence = hipStreamSynchronize(stream);
    if (fence != hipSuccess) report_cleanup(fence);
    ns->failed = true;
    s.nemo = ns.release();
    return HM_ENGINE_E_HIP;
}

hm_engine_status_t nemo_seq_free(Engine &e, SeqState &s) {
    NemoSeq *ns = s.nemo;
    if (!ns) return HM_ENGINE_OK;
    if (!ns->conv && !ns->state) {
        delete ns;
        s.nemo = nullptr;
        return HM_ENGINE_OK;
    }
    if (nemo_wipe_and_fence(e, s) != HM_ENGINE_OK) {
        ns->failed = true;
        return HM_ENGINE_E_HIP;
    }
    bool ok = true;
    if (ns->conv) {
        hipError_t st = hipFree(ns->conv);
        if (st != hipSuccess) { report_cleanup(st); ok = false; }
        else ns->conv = nullptr;
    }
    if (ns->state) {
        hipError_t st = hipFree(ns->state);
        if (st != hipSuccess) { report_cleanup(st); ok = false; }
        else ns->state = nullptr;
    }
    if (!ok) {
        ns->failed = true;
        return HM_ENGINE_E_HIP;
    }
    delete ns;
    s.nemo = nullptr;
    return HM_ENGINE_OK;
}

// ------------------------------ gather ----------------------------------
template <class T>
static hm_engine_status_t nemo_gather(Engine &e, NemoScratch &ws, const T *src,
                                      uint32_t src_stride, uint32_t src_col, uint32_t rows,
                                      uint32_t total, T *dst, uint32_t dst_stride) {
    if (!rows) return HM_ENGINE_OK;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    int sz_i[3];
    split32_extents(int(total), sz_i);
    uint32_t sizes[3] = {uint32_t(sz_i[0]), uint32_t(sz_i[1]), uint32_t(sz_i[2])};
    uint32_t maxsz = std::max(sizes[0], std::max(sizes[1], sizes[2]));
    uint32_t chunk = std::max<uint32_t>(1, uint32_t((16u << 20) / (size_t(maxsz) * sizeof(T))));
    auto stream = static_cast<hipStream_t>(e.stream);
    const uint32_t me = e.cfg.rank;
    for (uint32_t start = 0; start < rows; start += chunk) {
        uint32_t n = std::min(chunk, rows - start);
        size_t offs[3]{}, bytes[3]{}, cur = 0;
        for (int r = 0; r < 3; ++r) {
            offs[r] = cur;
            bytes[r] = size_t(n) * sizes[r] * sizeof(T);
            cur += bytes[r];
        }
        if (cur > ws.ag_bytes) return HM_ENGINE_E_CAPACITY;
        const T *sptr = src + size_t(start) * src_stride + src_col;
        if (hipMemcpy2DAsync(ws.ag_host + offs[me], size_t(sizes[me]) * sizeof(T), sptr,
                             size_t(src_stride) * sizeof(T), size_t(sizes[me]) * sizeof(T), n,
                             hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        if (!sync_producer(e, n)) return HM_ENGINE_E_HIP;
        auto rc = hm_rdma_allgather_bytes(e.fabric.rdma, 0, offs, bytes,
                                          ws.ag_host + offs[me], ws.ag_host);
        if (rc != HM_TRANSPORT_OK) return HM_ENGINE_E_RDMA;
        for (int r = 0; r < 3; ++r) {
            uint32_t co = (r == 0) ? 0 : (r == 1) ? sizes[0] : sizes[0] + sizes[1];
            if (hipMemcpy2DAsync(dst + size_t(start) * dst_stride + co,
                                 size_t(dst_stride) * sizeof(T), ws.ag_host + offs[r],
                                 size_t(sizes[r]) * sizeof(T), size_t(sizes[r]) * sizeof(T), n,
                                 hipMemcpyHostToDevice, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
    }
    return HM_ENGINE_OK;
}

#if HM_NEMO_NANO
static hm_engine_status_t nemo_gather_qkvg(Engine &e, NemoScratch &ws, const NemoLayerW &l,
                                           uint32_t rows) {
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    // Nano's Row32 shards are equal. Each mixed row can hold its own packed
    // shard until the D2H completes, without clobbering later chunks.
    constexpr uint32_t q = nemo::kGdpH * nemo::kGdpD, gate = nemo::kGdpH * nemo::kGdpV;
    constexpr uint32_t packed = (nemo::kConvCh + gate) / 3;
    static_assert(q % 96 == 0 && gate % 96 == 0 && packed <= nemo::kConvCh);
    constexpr size_t pitch = packed * sizeof(float);
    constexpr uint32_t chunk = std::min(kNemoAgBytes, kRdmaMaxPayload) / (3 * pitch);
    static_assert(chunk > 0);
    struct Part { const TensorRef &w; float *dst; uint32_t stride; };
    const Part parts[] = {{l.wq, ws.mixed, nemo::kConvCh},
                          {l.wk, ws.mixed + q, nemo::kConvCh},
                          {l.wv, ws.mixed + q * (1 + nemo::kGdpR), nemo::kConvCh},
                          {l.wg, ws.f32_gate, gate}};
    uint32_t col = 0;
    for (const auto &p : parts) {
        if (!ops::nemo_linear(ws.x, p.w.ptr, ws.mixed + col, rows, p.w.rows, p.w.cols, nemo::kConvCh)) return HM_ENGINE_E_HIP;
        col += p.w.rows;
    }
    auto stream = static_cast<hipStream_t>(e.stream);
    for (uint32_t start = 0; start < rows; start += chunk) {
        const uint32_t n = std::min(chunk, rows - start);
        const size_t bytes = n * pitch;
        if (3 * bytes > ws.ag_bytes) return HM_ENGINE_E_CAPACITY;
        const size_t offsets[] = {0, bytes, 2 * bytes}, sizes[] = {bytes, bytes, bytes};
        auto *local = ws.ag_host + offsets[e.cfg.rank];
        if (hipMemcpy2DAsync(local, pitch, ws.mixed + size_t(start) * nemo::kConvCh,
                             nemo::kConvCh * sizeof(float), pitch, n, hipMemcpyDeviceToHost,
                             stream) != hipSuccess || !sync_producer(e, n)) return HM_ENGINE_E_HIP;
        if (hm_rdma_allgather_bytes(e.fabric.rdma, 0, offsets, sizes, local, ws.ag_host) !=
            HM_TRANSPORT_OK) return HM_ENGINE_E_RDMA;
        const auto *src = ws.ag_host;
        for (const auto &p : parts) {
            float *dst = p.dst + size_t(start) * p.stride;
            const size_t width = p.w.rows * sizeof(float);
            // One row turns the three rank slices into a single pitched copy.
            if (n == 1) {
                if (hipMemcpy2DAsync(dst, width, src, pitch, width, 3, hipMemcpyHostToDevice,
                                     stream) != hipSuccess) return HM_ENGINE_E_HIP;
            } else {
                for (unsigned r = 0; r < 3; ++r)
                    if (hipMemcpy2DAsync(dst + r * p.w.rows, p.stride * sizeof(float),
                                         src + offsets[r], pitch, width, n, hipMemcpyHostToDevice,
                                         stream) != hipSuccess) return HM_ENGINE_E_HIP;
            }
            src += width;
        }
    }
    return HM_ENGINE_OK;
}
#endif

// Exact top-k ordered routed-expert sum. Each rank packs only its owned slot
// products; one existing allgather per row chunk moves them to every rank, then
// the kernel folds slots 0..9 left-to-right without zero-initializing the first
// slot. Reuses existing scratch: mixed tail (local slots), qbuf/head_full
// (gathered chunk), head_x (slot map), ag_host (RDMA staging).
static hm_engine_status_t nemo_ordered_route_reduce(Engine &e, NemoScratch &ws,
                                                    const uint32_t *ids, uint32_t rows) {
    if (!rows) return HM_ENGINE_OK;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    if (rows > ws.rows) return HM_ENGINE_E_CAPACITY;
    const size_t bytes_per_row = size_t(nemo::kTopK) * nemo::kLatent * sizeof(float);
    const size_t head_cap = size_t(4) * nemo::kV * sizeof(float);
    const size_t qbuf_cap = size_t(rows) * nemo::kAttnDim * sizeof(float);
    const size_t map_cap = size_t(4) * nemo::kD * sizeof(float);
    uint32_t chunk_rows = nemo::ordered_route_chunk_rows(ws.ag_bytes);
    chunk_rows = std::min(chunk_rows, uint32_t(map_cap / (nemo::kTopK * sizeof(uint32_t))));
    if (!chunk_rows) return HM_ENGINE_E_CAPACITY;
    float *gathered = nullptr;
    size_t gathered_cap = 0;
    if (rows <= chunk_rows && size_t(rows) * bytes_per_row <= head_cap) {
        chunk_rows = rows;
        gathered = ws.head_full;
        gathered_cap = head_cap;
    } else {
        uint32_t q_rows = nemo::ordered_route_chunk_rows(qbuf_cap);
        if (!q_rows) return HM_ENGINE_E_CAPACITY;
        if (chunk_rows > q_rows) chunk_rows = q_rows;
        if (chunk_rows > rows) chunk_rows = rows;
        gathered = ws.qbuf;
        gathered_cap = qbuf_cap;
    }
    const uint32_t me = e.cfg.rank;
    const float *local_slots = ws.mixed + size_t(rows) * nemo::kLatent;
    if (!ws.host) return HM_ENGINE_E_LOAD;
    auto stream = static_cast<hipStream_t>(e.stream);
    for (uint32_t r0 = 0; r0 < rows; r0 += chunk_rows) {
        uint32_t n = std::min<uint32_t>(chunk_rows, rows - r0);
        uint32_t *map = ws.host->route_map + size_t(r0) * nemo::kTopK;
        nemo::OrderedRouteLayout layout{};
        nemo::ordered_route_layout(ids, rows, r0, n, map, &layout);
        size_t offs[3]{}, bytes[3]{}, cur = 0;
        for (int r = 0; r < 3; ++r) {
            offs[r] = cur;
            bytes[r] = size_t(layout.counts[r]) * nemo::kLatent * sizeof(float);
            cur += bytes[r];
        }
        if (cur > ws.ag_bytes || cur > HM_RDMA_MAX_PAYLOAD_BYTES || cur > gathered_cap)
            return HM_ENGINE_E_CAPACITY;
        const size_t local_off = size_t(layout.local_start[me]) * nemo::kLatent;
        if (bytes[me] &&
            hipMemcpyAsync(ws.ag_host + offs[me], local_slots + local_off, bytes[me],
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        if (!sync_producer(e, n)) return HM_ENGINE_E_HIP;
        auto rc = hm_rdma_allgather_bytes(e.fabric.rdma, 0, offs, bytes,
                                          ws.ag_host + offs[me], ws.ag_host);
        if (rc != HM_TRANSPORT_OK) return HM_ENGINE_E_RDMA;
        if (cur && hipMemcpyAsync(gathered, ws.ag_host, cur, hipMemcpyHostToDevice,
                                  stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        if (hipMemcpyAsync(ws.head_x, map, size_t(n) * nemo::kTopK * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        ops::ordered_route_sum(gathered, reinterpret_cast<const uint32_t *>(ws.head_x),
                               ws.routed + size_t(r0) * nemo::kLatent, n, nemo::kLatent);
    }
    return HM_ENGINE_OK;
}

// F32 activation input, native packed weight: F32 result at dst_stride/dst_col.
static hm_engine_status_t lin_f32x(Engine &e, NemoScratch &ws, const TensorRef &w,
                                   const float *x, uint32_t rows, float *full,
                                   uint32_t dst_stride, uint32_t dst_col) {
    const auto *wp = w.ptr;
    if (w.replicated) {
        if (!ops::nemo_linear(x, wp, full + dst_col, rows, w.rows, w.cols, dst_stride)) return HM_ENGINE_E_HIP;
        return HM_ENGINE_OK;
    }
    if (!ops::nemo_linear(x, wp, ws.f32_local, rows, w.rows, w.cols, w.rows)) return HM_ENGINE_E_HIP;
    return nemo_gather(e, ws, ws.f32_local, w.rows, 0, rows, w.glob_rows, full + dst_col,
                       dst_stride);
}

static hm_engine_status_t lin_f32w(Engine &e, NemoScratch &ws, const TensorRef &w,
                                   const float *x, uint32_t rows, float *full) {
    if (w.replicated) {
        ops::f32w_mm(x, reinterpret_cast<const float *>(w.ptr), full, rows, w.rows, w.cols);
        return HM_ENGINE_OK;
    }
    ops::f32w_mm(x, reinterpret_cast<const float *>(w.ptr), ws.f32_local, rows, w.rows, w.cols);
    return nemo_gather(e, ws, ws.f32_local, w.rows, 0, rows, w.glob_rows, full, w.glob_rows);
}

static hm_engine_status_t nemo_ensure_pages(Engine &e, SeqState &s, uint32_t p0, uint32_t cnt) {
    if (!cnt) return HM_ENGINE_OK;
    if (uint64_t(p0) + cnt > uint64_t(kPageTableStride) * nemo::kPageTokens ||
        (p0 + cnt - 1) / nemo::kPageTokens >= s.pages.size()) return HM_ENGINE_E_CAPACITY;
    for (uint32_t logical = p0 / nemo::kPageTokens; logical <= (p0 + cnt - 1) / nemo::kPageTokens;
         ++logical) {
        if (s.pages[logical] == UINT32_MAX) {
            uint32_t phys = acquire_page(e);
            if (phys == UINT32_MAX) return HM_ENGINE_E_CAPACITY;
            s.pages[logical] = phys;
            ops::store_u32(e.page_table_dev + size_t(s.slot) * kPageTableStride + logical, phys);
        }
    }
    return HM_ENGINE_OK;
}

// ------------------------------ forward ---------------------------------
template<bool Solo>
static hm_engine_status_t execute_nemo(Engine &e, const StepPlan &input, hm_token_cb_t cb,
                                       void *cb_ctx, NemoTrial *trial = nullptr) {
    if (!e.w.nemo || !e.w.nemo->scratch_owner) return HM_ENGINE_E_LOAD;
    auto &w = *e.w.nemo;
    auto &ws = *w.scratch_owner;
    if (&input != &e.plan) e.plan = input;
    auto &plan = e.plan;
    if (!e.pending_prefix.empty() || plan.prefix_pins != PrefixPins{})
        return HM_ENGINE_E_PROTOCOL;
    for (const auto &sm : plan.slots)
        if (sm.prefix.scope || sm.prefix.target || sm.prefix.id != kNoPrefix ||
            sm.prefix.cuts != PrefixCuts{})
            return HM_ENGINE_E_PROTOCOL;
    if (plan.spec_verify) return HM_ENGINE_E_PROTOCOL; // target-only; no MTP/external verify yet
    if (plan.n_image_rows || plan.flags & 4u) return HM_ENGINE_E_INVALID; // text-only GGUF
    if (plan.rows.size() > ws.rows || plan.rows.size() > kMaxRows ||
        plan.slots.size() > HM_STEP_MAX_SLOTS) return HM_ENGINE_E_CAPACITY;
    const uint32_t rows = uint32_t(plan.rows.size());
    const bool verify = Solo && trial && plan.slots[0].kind == 0;
    if (trial) {
        if (!Solo || !trial->features || !trial->journal || (trial->taps != 1 && trial->taps != 5) ||
            !rows || plan.slots.size() != 1 || plan.slots[0].kind > 1 ||
            plan.slots[0].pos > NemoTrial::limit || rows > NemoTrial::limit - plan.slots[0].pos ||
            (verify && rows > NemoTrial::width)) return HM_ENGINE_E_PROTOCOL;
        trial->kept = 0;
        if (verify) {
            auto *s = seq_lookup(e, plan.slots[0].seq_id, false);
            if (!s || !s->nemo || s->finished || s->processed != plan.slots[0].pos ||
                !s->emitted || s->emitted >= s->sp.max_tokens || rows > s->sp.max_tokens - s->emitted ||
                s->history.end != s->processed + 1 || plan.rows[0].token_id != s->history.at(s->processed))
                return HM_ENGINE_E_PROTOCOL;
        }
        for (uint32_t r = 0; r < rows; ++r)
            if (plan.rows[r].slot_index != 0 || plan.rows[r].abs_pos != plan.slots[0].pos + r ||
                (verify && !(plan.rows[r].flags & 2u))) return HM_ENGINE_E_PROTOCOL;
    }
    ops::set_ctx(e.stream, e.device_error);
    auto stream = static_cast<hipStream_t>(e.stream);
    auto capture = [&](unsigned tap) {
        const size_t pitch = size_t(nemo::kD) * sizeof(float);
        auto *dst = trial->features + (size_t(plan.slots[0].pos) * trial->taps + tap) * nemo::kD;
        return hipMemcpy2DAsync(dst, pitch * trial->taps, ws.x, pitch, pitch, rows,
                                hipMemcpyDeviceToDevice, stream) == hipSuccess;
    };
    // Resolve slots and runs.
    for (const auto &sm : plan.slots) {
        if (sm.kind == 3) {
            hm_engine_status_t lookup_st = HM_ENGINE_OK;
            SeqState *s = seq_lookup(e, sm.seq_id, false, &lookup_st);
            if (!s) {
                if (lookup_st != HM_ENGINE_OK) return lookup_st;
                continue;
            }
            auto st = seq_reset(e, *s);
            if (st != HM_ENGINE_OK) return st;
            continue;
        }
        hm_engine_status_t lookup_st = HM_ENGINE_OK;
        SeqState *s = seq_lookup(e, sm.seq_id, true, &lookup_st);
        if (!s) return lookup_st == HM_ENGINE_OK ? HM_ENGINE_E_CAPACITY : lookup_st;
        if (!s->nemo) {
            auto st = nemo_seq_init(e, *s);
            if (st != HM_ENGINE_OK) return st;
        }
        if (s->nemo->failed || !s->nemo->conv || !s->nemo->state) return HM_ENGINE_E_HIP;
        s->sp = sm.sp;
        s->has_sample = true;
    }
    if (!rows) return HM_ENGINE_OK;
    if (!ws.host || !ws.ag_host) return HM_ENGINE_E_LOAD;
    auto &host = *ws.host;
    struct RunH { uint32_t row0, count; SeqState *s; };
    RunH runh[HM_STEP_MAX_SLOTS];
    uint32_t nruns = 0;
    for (uint32_t i = 0; i < rows;) {
        uint32_t si = plan.rows[i].slot_index;
        if (si >= plan.slots.size()) return HM_ENGINE_E_PROTOCOL;
        SeqState *s = seq_lookup(e, plan.slots[si].seq_id, false);
        if (!s || !s->nemo) return HM_ENGINE_E_PROTOCOL;
        if (s->nemo->failed || !s->nemo->conv || !s->nemo->state) return HM_ENGINE_E_HIP;
        const auto &row = plan.rows[i];
        if (row.seq_id != s->seq_id || s->slot < 0 || s->slot >= kMaxSeqSlots)
            return HM_ENGINE_E_PROTOCOL;
        uint32_t j = i + 1;
        while (j < rows && plan.rows[j].slot_index == si) {
            if (plan.rows[j].seq_id != s->seq_id ||
                plan.rows[j].abs_pos != row.abs_pos + (j - i)) return HM_ENGINE_E_PROTOCOL;
            ++j;
        }
        if (nruns >= HM_STEP_MAX_SLOTS) return HM_ENGINE_E_PROTOCOL;
        runh[nruns++] = {i, j - i, s};
        auto st = nemo_ensure_pages(e, *s, row.abs_pos, j - i);
        if (st != HM_ENGINE_OK) return st;
        if (plan.slots[si].kind == 1) {
            for (uint32_t k = 0; k < j - i; ++k) {
                const auto &r = plan.rows[i + k];
                if (r.abs_pos < s->history.end) {
                    if (s->history.at(r.abs_pos) != r.token_id) return HM_ENGINE_E_PROTOCOL;
                } else if (r.abs_pos == s->history.end) {
                    s->history.append(r.token_id, e.suffix_limit != 0);
                } else return HM_ENGINE_E_PROTOCOL;
            }
        }
        i = j;
    }
    uint32_t *pos_h = host.row_pos;
    uint32_t *slot_h = host.row_slot;
    uint32_t *tok_h = host.row_tok;
    NemoRun *run_d = host.runs;
    for (uint32_t r = 0; r < rows; ++r) {
        pos_h[r] = plan.rows[r].abs_pos;
        tok_h[r] = plan.rows[r].token_id;
        if (tok_h[r] >= uint32_t(nemo::kV)) return HM_ENGINE_E_PROTOCOL;
        auto *s = seq_lookup(e, plan.rows[r].seq_id, false);
        if (!s) return HM_ENGINE_E_PROTOCOL;
        slot_h[r] = uint32_t(s->slot);
    }
    for (uint32_t i = 0; i < nruns; ++i) {
        SeqState *s = runh[i].s;
        if (!s || !s->nemo) return HM_ENGINE_E_PROTOCOL;
        if (s->nemo->failed || !s->nemo->conv || !s->nemo->state) return HM_ENGINE_E_HIP;
        run_d[i].row0 = runh[i].row0;
        run_d[i].count = runh[i].count;
        run_d[i].conv = s->nemo->conv;
        run_d[i].state = s->nemo->state;
        run_d[i].journal = verify ? trial->journal : nullptr;
    }
    if (hipMemcpyAsync(ws.row_pos, pos_h, rows * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(ws.row_slot, slot_h, rows * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(ws.row_tok, tok_h, rows * 4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(ws.runs, run_d, nruns * sizeof(NemoRun), hipMemcpyHostToDevice, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    hm_engine_status_t st = HM_ENGINE_OK;
#if HM_NEMO_NANO
    // Keep the exact product of each signed byte and its binary16 scale.
    if constexpr (Solo) {
        ops::q8_embed(w.embed, ws.row_tok, ws.x, rows);
        if (rows > 1)
            for (uint32_t i = 0; i < rows * nemo::kTopK; ++i)
                host.route_map[i] = i * nemo::kLatent;
    } else {
        ops::q8_embed(w.embed, ws.row_tok, ws.f32_local, rows);
        st = nemo_gather(e, ws, ws.f32_local, w.embed.cols, 0, rows, nemo::kD, ws.x, nemo::kD);
        if (st != HM_ENGINE_OK) return st;
    }
#else
    // Embedding: local BF16 columns allgather, exact BF16->F32 cast, repeat streams.
    ops::fill_zero(ws.embed_bf16, size_t(rows) * nemo::kD * 2);
    ops::embed_gather(w.embed, rows, ws.row_tok, ws.embed_bf16, nemo::kD);
    st = nemo_gather(e, ws, ws.embed_bf16, nemo::kD, w.embed.col_off, rows, nemo::kD, ws.embed_bf16,
                     nemo::kD);
    if (st != HM_ENGINE_OK) return st;
    ops::cast_bf16_f32(ws.embed_bf16, ws.x, size_t(rows) * nemo::kD);
#endif
    ops::expand_streams(ws.x, ws.streams, rows);
    hm_context ctx = hm_context{e.stream, e.device_error};
    float *gate_h = host.gate;
    float *head_h = host.head;
    const auto pf = [](const TensorRef &r) { return reinterpret_cast<const float *>(r.ptr); };
    int max_pos_plus = 0;
    for (uint32_t r = 0; r < rows; ++r) max_pos_plus = std::max(max_pos_plus, int(pos_h[r]) + 1);
    // Layers.
    for (int li = 0; li < nemo::kLayers; ++li) {
        auto &L = w.layers[li];
        const auto &sh = nemo::layer_shapes()[li];
        ops::hc_read_norm(ws.streams, pf(L.hc_attn_read), pf(L.attn_norm), ws.x, rows, nemo::kD,
                           nemo::kRmsEps);
        // Logical mixer inputs 5,21,39,57 in the published 72-site pattern.
        if (trial && trial->taps == 5) {
            constexpr int mixers[] = {3, 12, 22, 32};
            for (unsigned tap = 0; tap < 4; ++tap)
                if (li == mixers[tap] && !capture(tap)) return HM_ENGINE_E_HIP;
        }
        if (sh.moe)
            ops::hc_read_norm(ws.streams, pf(L.hc_moe_read), pf(L.pre_exp_norm), ws.shortcut,
                               rows, nemo::kD, nemo::kRmsEps);
        if (sh.recurrent) {
            if (sh.rec_index < 0 || sh.rec_index >= nemo::kRecLayers)
                return HM_ENGINE_E_PROTOCOL;
#if HM_NEMO_NANO
            if constexpr (!Solo) {
                st = nemo_gather_qkvg(e, ws, L, rows);
                if (st != HM_ENGINE_OK) return st;
            } else
#endif
            {
                constexpr uint32_t kQN = nemo::kGdpH * nemo::kGdpD;
                constexpr uint32_t kKN = nemo::kGdpR * kQN;
                st = lin_f32x(e, ws, L.wq, ws.x, rows, ws.mixed, nemo::kConvCh, 0);
                if (st != HM_ENGINE_OK) return st;
                st = lin_f32x(e, ws, L.wk, ws.x, rows, ws.mixed, nemo::kConvCh, kQN);
                if (st != HM_ENGINE_OK) return st;
                st = lin_f32x(e, ws, L.wv, ws.x, rows, ws.mixed, nemo::kConvCh, kQN + kKN);
                if (st != HM_ENGINE_OK) return st;
                st = lin_f32x(e, ws, L.wg, ws.x, rows, ws.f32_gate, nemo::kGdpH * nemo::kGdpV, 0);
                if (st != HM_ENGINE_OK) return st;
            }
            st = lin_f32x(e, ws, L.alpha, ws.x, rows, ws.alpha, nemo::kGdpH, 0);
            if (st != HM_ENGINE_OK) return st;
            st = lin_f32x(e, ws, L.beta, ws.x, rows, ws.beta, nemo::kGdpH * nemo::kGdpR, 0);
            if (st != HM_ENGINE_OK) return st;
            const uint32_t rec_layer = uint32_t(sh.rec_index);
            if (!ops::conv1d_silu(ws.mixed, pf(L.conv), nullptr, ws.runs, nruns, rec_layer)) return HM_ENGINE_E_HIP;
            if (!ops::gdp(ws.mixed, ws.alpha, ws.beta, ws.f32_gate, pf(L.ssm_a), pf(L.ssm_dt),
                      pf(L.ssm_norm), ws.gdp_out, ws.runs, nruns, rec_layer, w.meta.decay_min,
                      nemo::kRmsEps)) return HM_ENGINE_E_HIP;
            st = lin_f32x(e, ws, L.wo, ws.gdp_out, rows, ws.f32_full, nemo::kD, 0);
            if (st != HM_ENGINE_OK) return st;
        } else {
            // Native attention projections: F32 outputs. K/V/index K occupy
            // disjoint columns of f32_full before the F16 cache store.
            constexpr uint32_t kOffV = 256u, kOffIdxK = 512u;
            st = lin_f32x(e, ws, L.ak, ws.x, rows, ws.f32_full, nemo::kD, 0);
            if (st != HM_ENGINE_OK) return st;
            st = lin_f32x(e, ws, L.av, ws.x, rows, ws.f32_full, nemo::kD, kOffV);
            if (st != HM_ENGINE_OK) return st;
            st = lin_f32x(e, ws, L.idx_k, ws.x, rows, ws.f32_full, nemo::kD, kOffIdxK);
            if (st != HM_ENGINE_OK) return st;
            ops::layernorm_f32(ws.f32_full + kOffIdxK, pf(L.idx_kn_w), pf(L.idx_kn_b),
                               ws.f32_full + kOffIdxK, rows, nemo::kIdxDim, nemo::kD,
                               w.meta.idx_eps);
            const bool sparse = max_pos_plus > nemo::kIdxTopK;
            if (sparse) {
                ops::layernorm_f32(ws.x, pf(L.idx_qn_w), pf(L.idx_qn_b), ws.cur, rows, nemo::kD,
                                   nemo::kD, w.meta.idx_eps);
                st = lin_f32x(e, ws, L.idx_qb, ws.cur, rows, ws.qbuf, nemo::kIdxProjDim, 0);
                if (st != HM_ENGINE_OK) return st;
#if HM_NEMO_NANO
                if (!ops::nemo_linear(ws.x, L.idx_proj.ptr, ws.idx_w, rows, nemo::kIdxHeads,
                                  nemo::kD, nemo::kIdxHeads)) return HM_ENGINE_E_HIP;
#else
                ops::f32w_mm(ws.x, pf(L.idx_proj), ws.idx_w, rows, nemo::kIdxHeads, nemo::kD);
#endif
                ops::scale_f32(ws.idx_w, size_t(rows) * nemo::kIdxHeads, nemo::kIdxProjScale);
            }
            ops::kv_store_f16(ws.f32_full, ws.f32_full + kOffV, ws.f32_full + kOffIdxK, nemo::kD,
                              e.kv_pages, e.page_table_dev, ws.row_pos, ws.row_slot, rows,
                              uint32_t(L.attn_index), nemo::kPageBytes);
            if (sparse) {
                const uint32_t nkeys = uint32_t(max_pos_plus);
                uint32_t chunk = std::max<uint32_t>(1, (8u << 20) / nkeys);
                for (uint32_t r0 = 0; r0 < rows; r0 += chunk) {
                    uint32_t cnt = std::min(chunk, rows - r0);
                    ops::index_scores(ws.qbuf, ws.idx_w, e.kv_pages, e.page_table_dev,
                                       ws.row_pos, ws.row_slot, ws.idx_scores, r0, cnt,
                                       uint32_t(L.attn_index), nkeys, nemo::kPageBytes);
                    ops::select_top2048(ws.idx_scores, nkeys, ws.idx_topk + size_t(r0) * 2048,
                                         cnt, e.device_error);
                }
            }
            st = lin_f32x(e, ws, L.aq, ws.x, rows, ws.qbuf, nemo::kAttnDim, 0);
            if (st != HM_ENGINE_OK) return st;
            if (!ops::mqa_attention(ws.qbuf, e.kv_pages, e.page_table_dev, ws.row_pos,
                               ws.row_slot, sparse ? ws.idx_topk : nullptr, ws.mixed, rows,
                               uint32_t(L.attn_index), nemo::kPageBytes)) return HM_ENGINE_E_HIP;
            st = lin_f32x(e, ws, L.ao, ws.mixed, rows, ws.f32_full, nemo::kD, 0);
            if (st != HM_ENGINE_OK) return st;
        }
        ops::hc_write(ws.streams, L.hc_attn_mix.ptr, pf(L.hc_attn_write), ws.f32_full, rows,
                       nemo::kD);
        if (!L.has_ffn) continue;
        ops::hc_read_norm(ws.streams, pf(L.hc_ffn_read), pf(L.ffn_norm), ws.cur, rows, nemo::kD,
                           nemo::kRmsEps);
        if (!sh.moe) {
            st = lin_f32x(e, ws, L.dense_up, ws.cur, rows, ws.mixed, nemo::kDenseF, 0);
            if (st != HM_ENGINE_OK) return st;
            ops::relu2_f32_inplace(ws.mixed, size_t(rows) * nemo::kDenseF);
            st = lin_f32x(e, ws, L.dense_down, ws.mixed, rows, ws.f32_full, nemo::kD, 0);
            if (st != HM_ENGINE_OK) return st;
        } else {
            // Router on pre-attention shortcut.
            st = lin_f32w(e, ws, L.gate, ws.shortcut, rows, ws.gate_full);
            if (st != HM_ENGINE_OK) return st;
            if (hipMemcpyAsync(gate_h, ws.gate_full, size_t(rows) * 512 * 4,
                               hipMemcpyDeviceToHost, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
            if (!sync_producer(e, rows * 512)) return HM_ENGINE_E_HIP;
            const float *bias = static_cast<const float *>(nemo::host_view(
                w.arena_host, w.arena_dev, w.arena_bytes, L.gate_bias_host_off,
                size_t(nemo::kExperts) * sizeof(float), L.gate_bias.ptr));
            if (!bias) return HM_ENGINE_E_LOAD;
            for (uint32_t r = 0; r < rows; ++r) {
                const auto start = size_t(r) * nemo::kTopK;
                if (!nemo::route_topk_ref(gate_h + size_t(r) * nemo::kExperts, bias,
                                          host.ids + start, host.weights + start,
                                          w.meta.routed_scale))
                    return HM_ENGINE_E_PROTOCOL;
            }
            if (!host.group_routes(rows, w.expert_begin, w.expert_end) ||
                L.experts.size() != w.expert_end - w.expert_begin) return HM_ENGINE_E_PROTOCOL;
            st = lin_f32x(e, ws, L.latent_down, ws.shortcut, rows, ws.mixed, nemo::kLatent, 0);
            if (st != HM_ENGINE_OK) return st;
#if HM_NEMO_NANO
            if (Solo && (rows == 1 || verify)) {
                // group_routes checked all IDs and duplicates. The solo rank owns every
                // expert. Project in top-k order directly, without gathers or scatter.
                static_assert(kMaxRows >= nemo::kTopK);
                if (ws.rows < nemo::kTopK || L.experts.size() != nemo::kExperts)
                    return HM_ENGINE_E_CAPACITY;
                // Verification must use the serial GEMV rounding even when
                // several positions select the same expert.
                for (unsigned row = 0; row < rows; ++row) {
                    hm_weights up[nemo::kTopK], down[nemo::kTopK];
                    for (int slot = 0; slot < nemo::kTopK; ++slot) {
                        const auto &expert = L.experts[host.ids[row * nemo::kTopK + slot]];
                        up[slot] = expert.w1;
                        down[slot] = expert.w2;
                    }
                    if (hm_mxfp4_routed_gemv_f32(ctx, ws.mixed + row * nemo::kLatent, up, ws.expert_mid, nemo::kTopK,
                                                  nemo::kMoeF, nemo::kLatent, 0) != HM_OK)
                        return HM_ENGINE_E_HIP;
                    ops::relu2_f32_inplace(ws.expert_mid, size_t(nemo::kTopK) * nemo::kMoeF);
                    if (hm_mxfp4_routed_gemv_f32(ctx, ws.expert_mid, down, ws.expert_down,
                                                  nemo::kTopK, nemo::kLatent, nemo::kMoeF,
                                                  nemo::kMoeF) != HM_OK) return HM_ENGINE_E_HIP;
                    ops::weighted_row(ws.expert_down, host.weights + row * nemo::kTopK,
                                      ws.routed + row * nemo::kLatent);
                }
            } else
#endif
            {
                float *local_slots = ws.mixed + size_t(rows) * nemo::kLatent;
                // The router readback is fenced above. Reuse the consumed logits
                // for three dense device arrays until the next layer, in the same
                // stream. Keep all host sources pinned until its producer fence.
                static_assert(3 * nemo::kTopK <= nemo::kExperts);
                const uint32_t count = host.offset[L.experts.size()];
                if (count > rows * nemo::kTopK) return HM_ENGINE_E_PROTOCOL;
                auto *ri = reinterpret_cast<uint32_t *>(ws.gate_full);
                auto *rd = ri + count;
                auto *rw = ws.gate_full + 2 * count;
                const size_t bytes = size_t(count) * 4;
                if (count &&
                    (hipMemcpyAsync(ri, host.expert_rows, bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                     hipMemcpyAsync(rd, host.expert_dest, bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
                     hipMemcpyAsync(rw, host.expert_weights, bytes, hipMemcpyHostToDevice, stream) != hipSuccess))
                    return HM_ENGINE_E_HIP;
                for (uint32_t ei = 0; ei < L.experts.size(); ++ei) {
                    const uint32_t off = host.offset[ei];
                    const uint32_t m = host.offset[ei + 1] - off;
                    if (!m) continue;
                    ops::gather_rows_f32(ws.mixed, nemo::kLatent, ri + off, m, ws.expert_in);
                    const hm_weights upw = L.experts[ei].w1;
                    const hm_weights dnw = L.experts[ei].w2;
                    hm_status_t hs = m == 1
                        ? hm_mxfp4_gemv_f32(ctx, ws.expert_in, upw, {}, ws.expert_mid, HM_FP32,
                                            nemo::kMoeF, nemo::kLatent)
                        : hm_mxfp4_gemm_wmma_f32(ctx, ws.expert_in, upw, ws.expert_mid, HM_FP32, m,
                                                 nemo::kMoeF, nemo::kLatent);
                    if (hs != HM_OK) return HM_ENGINE_E_HIP;
                    ops::relu2_f32_inplace(ws.expert_mid, size_t(m) * nemo::kMoeF);
                    hs = m == 1
                        ? hm_mxfp4_gemv_f32(ctx, ws.expert_mid, dnw, {}, ws.expert_down, HM_FP32,
                                            nemo::kLatent, nemo::kMoeF)
                        : hm_mxfp4_gemm_wmma_f32(ctx, ws.expert_mid, dnw, ws.expert_down, HM_FP32,
                                                 m, nemo::kLatent, nemo::kMoeF);
                    if (hs != HM_OK) return HM_ENGINE_E_HIP;
                    ops::store_weighted_slots(ws.expert_down, rd + off, rw + off,
                                              local_slots, m, nemo::kLatent);
                }
                if constexpr (Solo) {
                    // All expert outputs are already in row-major top-k order.
                    static_assert(nemo::kAttnDim >= nemo::kTopK);
                    const size_t bytes = size_t(rows) * nemo::kTopK * sizeof(uint32_t);
                    if (hipMemcpyAsync(ws.qbuf, host.route_map, bytes, hipMemcpyHostToDevice,
                                       stream) != hipSuccess) return HM_ENGINE_E_HIP;
                    ops::ordered_route_sum(local_slots, reinterpret_cast<const uint32_t *>(ws.qbuf),
                                           ws.routed, rows, nemo::kLatent);
                } else {
                    st = nemo_ordered_route_reduce(e, ws, host.ids, rows);
                    if (st != HM_ENGINE_OK) return st;
                }
            }
            ops::rmsnorm_f32(ws.routed, pf(L.routed_norm), ws.mixed, rows, nemo::kLatent,
                             nemo::kRmsEps);
            st = lin_f32x(e, ws, L.latent_up, ws.mixed, rows, ws.f32_full, nemo::kD, 0);
            if (st != HM_ENGINE_OK) return st;
#if HM_NEMO_NANO
            if constexpr (Solo) {
                // Keep the three original dot-product lengths and (rank0 + rank1) + rank2.
                static_assert(nemo::kAttnDim >= nemo::kD);
                size_t col = 0;
                for (uint32_t blocks : nemo::kSharedBlocks) {
                    const uint32_t width = blocks * 32;
                    auto *partial = col ? ws.qbuf : ws.f32_temp;
                    const auto *up = L.sh_up.ptr + col * (nemo::kD / 32) * 34;
                    const auto *down = L.sh_down.ptr + (col / 32) * nemo::kD * 34;
                    if (!ops::nemo_linear(ws.cur, up, ws.f32_local, rows, width, nemo::kD, width)) return HM_ENGINE_E_HIP;
                    ops::relu2_f32_inplace(ws.f32_local, size_t(rows) * width);
                    if (!ops::nemo_linear(ws.f32_local, down, partial, rows, nemo::kD, width, nemo::kD)) return HM_ENGINE_E_HIP;
                    if (col) ops::add_f32_inplace(ws.f32_temp, partial, size_t(rows) * nemo::kD);
                    col += width;
                }
            } else
#endif
            {
                // Shared expert: row-split up local, col-split down local, allreduce sum.
                if (!ops::nemo_linear(ws.cur, L.sh_up.ptr,
                                   ws.f32_local, rows, L.sh_up.rows, L.sh_up.cols, L.sh_up.rows)) return HM_ENGINE_E_HIP;
                ops::relu2_f32_inplace(ws.f32_local, size_t(rows) * L.sh_up.rows);
                if (!ops::nemo_linear(ws.f32_local, L.sh_down.ptr,
                                   ws.f32_temp, rows, L.sh_down.rows, L.sh_down.cols, L.sh_down.rows)) return HM_ENGINE_E_HIP;
                st = allreduce_f32(e, ws.f32_temp, rows * nemo::kD);
                if (st != HM_ENGINE_OK) return st;
            }
            ops::add_f32_inplace(ws.f32_full, ws.f32_temp, size_t(rows) * nemo::kD);
        }
        ops::hc_write(ws.streams, L.hc_ffn_mix.ptr, pf(L.hc_ffn_write), ws.f32_full, rows,
                       nemo::kD);
    }
    ops::hc_read_norm(ws.streams, pf(w.hc_head), pf(w.out_norm), ws.x, rows, nemo::kD,
                       nemo::kRmsEps);
    if (trial && !capture(trial->taps - 1)) return HM_ENGINE_E_HIP;
    st = check_device_error(e);
    if (st != HM_ENGINE_OK) return st;
    // Emitting rows + head + host sampling.
    TokenSink sink{e, cb, cb_ctx};
    uint32_t emitted = 0;
    for (uint32_t r = 0; r < rows; ++r)
        if (plan.rows[r].flags & 2u) host.emit[emitted++] = r;
    const auto &head_w = w.head;
    bool done = false;
    for (uint32_t e0 = 0; !done && e0 < emitted; e0 += NemoHost::kHeadChunk) {
        const uint32_t cnt = std::min(NemoHost::kHeadChunk, emitted - e0);
        const auto *rid = host.emit + e0;
        if (hipMemcpyAsync(ws.expert_rows, rid, cnt * 4, hipMemcpyHostToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        ops::gather_rows_f32(ws.x, nemo::kD, ws.expert_rows, cnt, ws.head_x);
        if constexpr (Solo) {
            if (!ops::nemo_linear(ws.head_x, head_w.ptr, ws.head_full, cnt, nemo::kV, nemo::kD, nemo::kV)) return HM_ENGINE_E_HIP;
        } else {
            if (!ops::nemo_linear(ws.head_x, head_w.ptr,
                               ws.head_local, cnt, head_w.rows, head_w.cols, head_w.rows)) return HM_ENGINE_E_HIP;
            st = nemo_gather(e, ws, ws.head_local, head_w.rows, 0, cnt, head_w.glob_rows, ws.head_full,
                             head_w.glob_rows);
            if (st != HM_ENGINE_OK) return st;
        }
        if (hipMemcpyAsync(head_h, ws.head_full, size_t(cnt) * nemo::kV * 4,
                           hipMemcpyDeviceToHost, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        if constexpr (Solo) {
            if (hipGetLastError() != hipSuccess ||
                hipMemcpyAsync(&host.head_error, e.device_error, sizeof(host.head_error),
                               hipMemcpyDeviceToHost, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        if (!sync_producer(e, cnt)) return HM_ENGINE_E_HIP;
        if constexpr (Solo) {
            if (host.head_error) return HM_ENGINE_E_HIP;
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t r = rid[i];
            SeqState *s = seq_lookup(e, plan.rows[r].seq_id, false);
            if (!s) return HM_ENGINE_E_PROTOCOL;
            const SampleParams &sp = s->sp;
            uint32_t token = 0;
            if (!(sp.temperature > 0.f)) {
                token = sample_logits(head_h + size_t(i) * nemo::kV, nemo::kV, 0.f, 0, 1.f,
                                      s->rng);
            } else {
                const uint32_t offset = verify ? r : 0;
                Rng rng = filtered_rng(sp.seed, plan.step_id + offset, s->seq_id, s->emitted + offset);
                token = sample_logits(head_h + size_t(i) * nemo::kV, nemo::kV,
                                      sp.temperature, sp.top_k, sp.top_p, rng);
            }
            if (token >= uint32_t(nemo::kV)) return HM_ENGINE_E_PROTOCOL;
            if (verify) {
                const uint32_t next = r + 1 < rows ? plan.rows[r + 1].token_id : UINT32_MAX;
                done = !trial->take(r, token, next, rows, sp.eos_token_id);
                if (done) break;
            } else {
                sink.emit(*s, plan.rows[r].slot_index, token);
            }
        }
    }
    if (verify) {
        if (!trial->kept || trial->kept > rows) return HM_ENGINE_E_PROTOCOL;
        auto &s = *runh[0].s;
        if (trial->kept < rows) {
            const auto *snap = trial->journal + (trial->kept - 1) * NemoTrial::stride;
            const uint32_t live = s.processed + trial->kept;
            if (hipMemcpyAsync(s.nemo->state, snap, kNemoStateBytes, hipMemcpyDeviceToDevice, stream) != hipSuccess ||
                hipMemcpyAsync(s.nemo->conv, snap + kNemoStateBytes / 4, kNemoConvBytes,
                               hipMemcpyDeviceToDevice, stream) != hipSuccess ||
                hipMemsetAsync(trial->features + size_t(live) * trial->taps * nemo::kD, 0,
                               size_t(rows - trial->kept) * trial->taps * nemo::kD * 4, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
            // Wipe rejected rows, including any new page. Pages remain private
            // to this sequence and are wiped a second time on reset.
            for (unsigned page = live / nemo::kPageTokens;
                 page <= (s.processed + rows - 1) / nemo::kPageTokens; ++page) {
                const uint32_t id = s.pages[page];
                if (id >= e.kv_page_slot_count || id >= e.kv_page_refcount.size() ||
                    e.kv_page_refcount[id] != 1) return HM_ENGINE_E_PROTOCOL;
                const unsigned start = page == live / nemo::kPageTokens ? live % nemo::kPageTokens : 0;
                bool ok = true;
                nemo::scrub_page_tail(e.kv_pages + size_t(id) * nemo::kPageBytes, start,
                    [&](uint8_t *p, size_t n) { if (hipMemsetAsync(p, 0, n, stream) != hipSuccess) ok = false; });
                if (!ok) return HM_ENGINE_E_HIP;
            }
        }
        if (hipGetLastError() != hipSuccess || check_device_error(e) != HM_ENGINE_OK)
            return HM_ENGINE_E_HIP;
        s.processed += trial->kept;
        for (unsigned i = 0; i < trial->kept; ++i) sink.emit(s, 0, trial->picks[i]);
        return sink.status;
    }
    for (uint32_t i = 0; i < nruns; ++i) runh[i].s->processed += runh[i].count;
    st = check_device_error(e);
    if (st != HM_ENGINE_OK) return st;
    return sink.status;
}

hm_engine_status_t nemo_forward_execute(Engine &e, const StepPlan &input, hm_token_cb_t cb,
                                        void *cb_ctx) {
    if (!e.load_done || !e.fabric_ready) return HM_ENGINE_E_RDMA;
    if (e.cfg.world_size == 1) return HM_ENGINE_E_PROTOCOL;
    return execute_nemo<false>(e, input, cb, cb_ctx);
}

#if HM_NEMO_NANO
// Explicit single-device qualification only. A failed cluster cannot enter here.
hm_engine_status_t nemo_solo_step(Engine &e, const StepPlan &plan, hm_token_cb_t cb, void *ctx, NemoTrial *trial) {
    if (!e.load_done || !e.w.nemo || !e.w.nemo->scratch_owner || !e.stream ||
        e.cfg.world_size != 1 || e.cfg.rank || e.fabric_ready || e.fabric_fatal ||
        e.fabric.connected || e.fabric.rdma || e.w.nemo->expert_begin ||
        e.w.nemo->expert_end != nemo::kExperts || !e.w.nemo->embed.replicated ||
        !e.w.nemo->head.replicated || plan.slots.size() != 1 || plan.rows.empty() ||
        !plan.step_id || plan.step_id != e.last_step_id + 1) return HM_ENGINE_E_PROTOCOL;
    auto status = execute_nemo<true>(e, plan, cb, ctx, trial);
    if (status == HM_ENGINE_OK)
        e.last_step_id = plan.step_id + (trial && trial->kept ? trial->kept - 1 : 0);
    else e.fabric_fatal = true;
    return status;
}
#endif

} // namespace hmrt
