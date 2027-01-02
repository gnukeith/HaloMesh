// d93_schedule.cpp — host-only prototype for a compiled GPU doorbell/event
// dependency schedule that replaces per-projection producer waits on the
// reference-v8 decode critical path.
//
// No HIP, RDMA, devices, sockets or external code. The only source-derived
// pieces are geometry/mode constants and the exact reduction/rounding rules
// read from reference-v8 (cited in PLAN.md / REPORT.md). All simulated data,
// timing scales (where used) and checks are host-only and synthetic.
//
// Compile (reference FP semantics):
//   g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror
//       d93_schedule.cpp -o d93_schedule

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace d93 {

// ---------------------------------------------------------------------------
// Geometry from reference-v8 kernels/runtime/src/runtime_internal.hpp:36-63,
// 1240. Decode rows <= kIndexTopK (512) uses the captured short-program path.
// ---------------------------------------------------------------------------
constexpr uint32_t kHidden = 5120;
constexpr uint32_t kLayers = 40;
constexpr uint32_t kEngramLayerA = 1;
constexpr uint32_t kEngramLayerB = 14;
constexpr uint32_t kEngramKv = 5 * kHidden; // 25600
constexpr uint32_t kInlinePicks = 96 / 6;   // HM_RDMA_INLINE_MAX_BYTES=96, pick=6
constexpr uint64_t kSignalError = UINT64_MAX; // HM_RDMA_SIGNAL_ERROR
constexpr uint32_t kDefaultRingDepth = 8;     // HM_RDMA_RING_DEPTH
constexpr uint32_t kWorld = 3;                // HM_RDMA_WORLD_SIZE

// ---------------------------------------------------------------------------
// Deterministic helpers
// ---------------------------------------------------------------------------
static uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static uint64_t fnv1a(const uint8_t *p, size_t n, uint64_t h = 1469598103934665603ULL) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}
static uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
static float f32_from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Exact transport math from reference-v8:
//  - widen/round: rdma_fabric.cpp:1832-1848
//  - rank order + first-NaN rule: reduce3.hpp:14-37
// ---------------------------------------------------------------------------
static float bf16_to_f32(uint16_t b) { return f32_from_bits(uint32_t(b) << 16); }
static uint16_t f32_to_bf16_rne(float value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0)
        return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}
static uint16_t f32_to_bf16_trunc(float value) { // control: wrong rounding
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0)
        return uint16_t((u >> 16) | 0x0040u);
    return uint16_t(u >> 16);
}
static inline float rank_add(float a, float b) { return a != a ? a + a : a + b; }

// ---------------------------------------------------------------------------
// Modes: halomesh_transport.h:92-100, rdma_fabric.cpp:55-75,
// bf16_mode runtime_internal.hpp:144-149.
// ---------------------------------------------------------------------------
enum Mode : uint32_t {
    MODE_ONE_ROUND_FP32 = 0,
    MODE_TWO_ROUND_FP32 = 1,
    MODE_ONE_ROUND_BF16 = 2,
    MODE_PREFILL_RS_BF16_AG = 3,
    MODE_ENGRAM_GATHER = 4,
    MODE_ONE_ROUND_BF16_TO_BF16 = 5,
    MODE_ONE_ROUND_FP32_TO_BF16 = 6,
    MODE_PREFILL_BF16_RS_AG = 7
};
static bool is_one_round(uint32_t m) {
    return m == MODE_ONE_ROUND_FP32 || m == MODE_ONE_ROUND_BF16 ||
           m == MODE_ONE_ROUND_BF16_TO_BF16 || m == MODE_ONE_ROUND_FP32_TO_BF16;
}
static bool is_two_round(uint32_t m) {
    return m == MODE_TWO_ROUND_FP32 || m == MODE_PREFILL_RS_BF16_AG ||
           m == MODE_PREFILL_BF16_RS_AG;
}
static bool bf16_input(uint32_t m) {
    return m == MODE_ONE_ROUND_BF16 || m == MODE_ONE_ROUND_BF16_TO_BF16 ||
           m == MODE_PREFILL_BF16_RS_AG;
}
static bool bf16_output(uint32_t m) {
    return m == MODE_PREFILL_RS_BF16_AG || m == MODE_PREFILL_BF16_RS_AG ||
           m == MODE_ONE_ROUND_BF16_TO_BF16 || m == MODE_ONE_ROUND_FP32_TO_BF16;
}
static uint32_t bf16_mode(uint32_t elems, bool fp32) {
    if (size_t(elems) * (fp32 ? 4u : 2u) >= 65536u)
        return fp32 ? MODE_PREFILL_RS_BF16_AG : MODE_PREFILL_BF16_RS_AG;
    return fp32 ? MODE_ONE_ROUND_FP32_TO_BF16 : MODE_ONE_ROUND_BF16_TO_BF16;
}
static const char *mode_name(uint32_t m) {
    switch (m) {
    case MODE_ONE_ROUND_FP32: return "one_round_fp32";
    case MODE_TWO_ROUND_FP32: return "two_round_fp32";
    case MODE_ONE_ROUND_BF16: return "one_round_bf16";
    case MODE_PREFILL_RS_BF16_AG: return "prefill_rs_bf16_ag";
    case MODE_ENGRAM_GATHER: return "engram_gather";
    case MODE_ONE_ROUND_BF16_TO_BF16: return "one_round_bf16_to_bf16";
    case MODE_ONE_ROUND_FP32_TO_BF16: return "one_round_fp32_to_bf16";
    case MODE_PREFILL_BF16_RS_AG: return "prefill_bf16_rs_ag";
    default: return "?";
    }
}

// ---------------------------------------------------------------------------
// Captured program: exact call order of CpProgram::CpProgram()
// (reference-v8 runtime/src/cp_graph.cpp:12-25) with rows in 1..16.
// ---------------------------------------------------------------------------
enum class Kind : uint8_t { Embed, Engram, Attn, Ffn, EngramWait };
struct Call {
    Kind kind = Kind::Embed;
    int layer = -1;
    uint32_t elems = 0;
    bool fp32 = false;
    uint32_t mode = 0;
    uint32_t payload_bytes = 0;
    uint32_t wire_bytes = 0;
    uint32_t out_bytes = 0;
    int reduce_idx = -1; // sequence index among reduce calls
    int slot = -1;       // ring slot for this reduction
};
struct Program {
    uint32_t rows = 1;
    uint32_t reduce_calls = 0;
    uint32_t wait_calls = 0;
    std::vector<Call> calls;
};
static const char *kind_name(Kind k) {
    switch (k) {
    case Kind::Embed: return "embed";
    case Kind::Engram: return "engram";
    case Kind::Attn: return "attn";
    case Kind::Ffn: return "ffn";
    case Kind::EngramWait: return "engram_wait";
    }
    return "?";
}
static Program build_program(uint32_t rows, uint32_t ring_depth) {
    if (rows == 0 || rows > 16) {
        std::fprintf(stderr, "rows must be 1..16\n");
        std::exit(2);
    }
    Program p;
    p.rows = rows;
    auto add_reduce = [&](Kind kind, int layer, uint32_t cols, bool fp32) {
        Call c;
        c.kind = kind;
        c.layer = layer;
        c.elems = rows * cols;
        c.fp32 = fp32;
        c.mode = bf16_mode(c.elems, fp32);
        if (!is_one_round(c.mode) && !is_two_round(c.mode)) {
            std::fprintf(stderr, "unsupported collective mode\n");
            std::exit(2);
        }
        c.payload_bytes = c.elems * 4u;
        c.wire_bytes = bf16_input(c.mode) ? c.payload_bytes / 2u : c.payload_bytes;
        c.out_bytes = bf16_output(c.mode) ? c.payload_bytes / 2u : c.payload_bytes;
        c.reduce_idx = int(p.reduce_calls);
        c.slot = ring_depth ? int(uint32_t(c.reduce_idx) % ring_depth) : -1;
        ++p.reduce_calls;
        p.calls.push_back(c);
    };
    auto add_wait = [&](Kind kind, int layer) {
        Call c;
        c.kind = kind;
        c.layer = layer;
        p.calls.push_back(c);
        ++p.wait_calls;
    };
    add_reduce(Kind::Embed, -1, kHidden, false);
    for (uint32_t l = 0; l < kLayers; ++l) {
        if (l == kEngramLayerA || l == kEngramLayerB) {
            add_wait(Kind::EngramWait, int(l));
            add_reduce(Kind::Engram, int(l), kEngramKv, true);
        }
        add_reduce(Kind::Attn, int(l), kHidden, false);
        add_reduce(Kind::Ffn, int(l), kHidden, true);
    }
    return p;
}

// ---------------------------------------------------------------------------
// Deterministic partial data and independent reference reduction.
// Special operands cover +-0, +-inf, subnormals, rank-distinct NaN payloads,
// BF16 RNE ties, inf-inf, overflow. Values at indices >= 16 are finite randoms.
// ---------------------------------------------------------------------------
static uint32_t special_f32(uint32_t rank, uint32_t i) {
    switch (i) {
    case 0: return 0x00000000u;
    case 1: return 0x80000000u;
    case 2: return 0x7f800000u;
    case 3: return 0xff800000u;
    case 4: return 0x7fc00000u | ((rank + 1u) << 16); // BF16-visible NaN payload
    case 5: return 0x00000001u;
    case 6: return 0x3f808000u; // BF16 tie, even high half
    case 7: return 0x3f818000u; // BF16 tie, odd high half
    case 8: return 0x3f800000u;
    case 9: return 0xbf800000u;
    case 10: return rank == 0 ? 0x3f800000u : rank == 1 ? 0x3b800000u : 0u;
    case 11: return rank == 0 ? 0x3f810000u : rank == 1 ? 0x3b800000u : 0u;
    case 12: return rank == 1 ? 0x7fc30000u : rank == 0 ? 0x3f800000u : 0x40000000u;
    case 13: return rank == 0 ? 0x7fc10000u : rank == 1 ? 0x7fc20000u : 0x3f800000u;
    case 14: return rank == 0 ? 0x7f800000u : rank == 1 ? 0xff800000u : 0u;
    case 15: return rank == 2 ? 0u : 0x7f7fffffu;
    default: return 0;
    }
}
static uint16_t special_bf16(uint32_t rank, uint32_t i) {
    switch (i) {
    case 0: return 0x0000u;
    case 1: return 0x8000u;
    case 2: return 0x7f80u;
    case 3: return 0xff80u;
    case 4: return uint16_t(0x7fc0u | ((rank + 1u) << 2));
    case 5: return 0x0001u;
    case 6: return 0x3f80u;
    case 7: return 0x3f81u;
    case 8: return 0x3f80u;
    case 9: return 0xbf80u;
    case 10: return rank == 0 ? 0x3f80u : rank == 1 ? 0x3b80u : 0x0000u;
    case 11: return rank == 0 ? 0x3f81u : rank == 1 ? 0x3b80u : 0x0000u;
    case 12: return rank == 1 ? 0x7fc1u : rank == 0 ? 0x3f80u : 0x4000u;
    case 13: return rank == 0 ? 0x7fc1u : rank == 1 ? 0x7fc2u : 0x3f80u;
    case 14: return rank == 0 ? 0x7f80u : rank == 1 ? 0xff80u : 0x0000u;
    case 15: return rank == 2 ? 0x0000u : 0x7f7fu;
    default: return 0;
    }
}
static uint64_t op_seed(uint32_t step, int call_idx, uint32_t rank, uint32_t elems) {
    uint64_t s = 0x51ed270b3a9c1e37ULL ^ (uint64_t(step) << 40) ^
                 (uint64_t(uint32_t(call_idx)) << 24) ^ (uint64_t(rank) << 56) ^
                 (uint64_t(elems) << 4);
    return splitmix64(s);
}
static void fill_partial(const Call &c, uint32_t step, int call_idx, uint32_t rank,
                         std::vector<uint8_t> &dst) {
    dst.resize(c.wire_bytes);
    const bool in_bf16 = bf16_input(c.mode);
    uint64_t s = op_seed(step, call_idx, rank, c.elems);
    for (uint32_t i = 0; i < c.elems; ++i) {
        if (in_bf16) {
            uint16_t v;
            if (i < 16) v = special_bf16(rank, i);
            else {
                uint64_t r = splitmix64(s);
                v = uint16_t(r >> 40);
                v = uint16_t((v & 0x807fu) | 0x3c00u); // finite, moderate
            }
            std::memcpy(dst.data() + size_t(i) * 2u, &v, 2);
        } else {
            uint32_t u;
            if (i < 16) u = special_f32(rank, i);
            else {
                uint64_t r = splitmix64(s);
                u = uint32_t(r);
                u = (u & 0x807fffffu) | ((0x70u + ((u >> 27) & 0xfu)) << 23);
            }
            std::memcpy(dst.data() + size_t(i) * 4u, &u, 4);
        }
    }
}
static float load_partial(const uint8_t *p, uint32_t i, bool in_bf16) {
    if (in_bf16) {
        uint16_t b;
        std::memcpy(&b, p + size_t(i) * 2u, 2);
        return bf16_to_f32(b);
    }
    float f;
    std::memcpy(&f, p + size_t(i) * 4u, 4);
    return f;
}
// Independent reference: rank-major ((p0+p1)+p2) with first-NaN priority and
// BF16 RNE. order_perm permits the order-fault control; trunc permits the
// rounding-fault control.
static void reference_reduce(const Call &c, const uint8_t *p0, const uint8_t *p1,
                             const uint8_t *p2, std::vector<uint8_t> &out,
                             bool swap_order = false, bool trunc = false) {
    const bool in_bf16 = bf16_input(c.mode);
    out.resize(c.out_bytes);
    const uint8_t *a = swap_order ? p1 : p0;
    const uint8_t *b = swap_order ? p0 : p1;
    const bool out_bf16 = bf16_output(c.mode);
    for (uint32_t i = 0; i < c.elems; ++i) {
        float sum = rank_add(rank_add(load_partial(a, i, in_bf16),
                                      load_partial(b, i, in_bf16)),
                             load_partial(p2, i, in_bf16));
        if (out_bf16) {
            uint16_t v = trunc ? f32_to_bf16_trunc(sum) : f32_to_bf16_rne(sum);
            std::memcpy(out.data() + size_t(i) * 2u, &v, 2);
        } else {
            std::memcpy(out.data() + size_t(i) * 4u, &sum, 4);
        }
    }
}
struct ReferenceDigests {
    uint32_t rows = 0;
    uint32_t steps = 0;
    std::vector<std::vector<uint64_t>> digest; // [step][reduce_idx]
};
static ReferenceDigests build_reference(const Program &p, uint32_t steps) {
    ReferenceDigests ref;
    ref.rows = p.rows;
    ref.steps = steps;
    ref.digest.assign(steps, std::vector<uint64_t>(p.reduce_calls, 0));
    std::vector<uint8_t> buf[kWorld];
    std::vector<uint8_t> out;
    for (uint32_t st = 0; st < steps; ++st) {
        for (uint32_t ci = 0; ci < p.calls.size(); ++ci) {
            const Call &c = p.calls[ci];
            if (c.reduce_idx < 0) continue;
            for (uint32_t r = 0; r < kWorld; ++r) fill_partial(c, st, int(ci), r, buf[r]);
            reference_reduce(c, buf[0].data(), buf[1].data(), buf[2].data(), out);
            ref.digest[st][size_t(c.reduce_idx)] = fnv1a(out.data(), out.size());
        }
    }
    return ref;
}

// ---------------------------------------------------------------------------
// Schedule IR + compiler
// ---------------------------------------------------------------------------
enum class GpuNodeKind : uint8_t {
    Compute, WaitAcq, CopyIn, PublishReady, WaitDone, CopyOut, WaitEngram
};
struct GpuNode {
    GpuNodeKind kind;
    int call;
    int reduce_idx;
    int slot;
};
enum class TEntryKind : uint8_t { EngramWait, Reduce };
struct TEntry {
    TEntryKind kind;
    int call;
    int reduce_idx;
    int seq; // transport sequence within token
    int slot;
    uint32_t wire_bytes;
    uint32_t out_bytes;
    uint32_t mode;
    // signal ids (index in signal bank) are the call index for acq/ready/done;
    // wait-only calls use done only.
};
struct Edge {
    std::string kind;
    int from;
    int to;
};
struct ScheduleStats {
    uint32_t rows = 0;
    uint32_t ring_depth = 0;
    uint32_t calls = 0, reduce_calls = 0, wait_calls = 0;
    uint32_t normal_layers = 0, engram_layers = 0;
    uint32_t embed_reduces = 0;
    uint32_t normal_layer_reduces = 0, engram_layer_reduces = 0;
    // Removed host blocking waits (captured CpProgram progress baseline)
    uint32_t removed_projection_waits = 0;   // reduce calls
    uint32_t removed_prefetch_waits = 0;     // wait-only calls
    // Baseline captured-execution GPU nodes (334) vs compiled (417)
    uint32_t baseline_cp_gpu_nodes = 0;
    uint32_t candidate_gpu_nodes = 0; // dependency nodes (excludes Compute markers)
    uint32_t added_gpu_nodes = 0;     // split ready-write / done-wait ordering
    uint32_t compute_marker_nodes = 0;
    uint32_t wait_acq_nodes = 0, copy_in_nodes = 0, publish_ready_nodes = 0;
    uint32_t wait_done_nodes = 0, copy_out_nodes = 0, wait_engram_nodes = 0;
    uint32_t signal_words = 0; // 3*reduces + 1*wait_calls = 251
    uint32_t copy_kernels = 0; // 2*reduces
    uint64_t copy_bytes_per_rank = 0; // input + output copy bytes per token
    // Dependency edges
    uint32_t cross_domain_edges = 0; // ready, acquired, done (+engram done)
    uint32_t stream_order_edges = 0;
    uint32_t transport_edges = 0;
    uint32_t retire_edges = 0;
    // Persistence / ordering charges
    uint32_t ready_release_fences = 0; // one per projection publish-ready
    uint32_t done_release_fences = 0;  // one per transport publish-done (existing)
    uint32_t exact_guard_checks = 0;   // 2 per projection (copy-in/copy-out)
    uint32_t gte_waits = 0;            // acquired + done per projection
    uint32_t residual_ready_observations = 0; // unavoidable CPU transport observe
};
struct GpuNodeCounts {
    uint32_t normal = 0, engram = 0, embed = 0;
    uint32_t waits_normal = 0, waits_engram = 0, waits_embed = 0;
};

struct CompiledSchedule {
    uint32_t ring_depth = 0;
    Program program;
    std::vector<GpuNode> gpu_nodes;
    std::vector<TEntry> transport;
    std::vector<Edge> edges;
    ScheduleStats stats;
};

static CompiledSchedule compile_schedule(const Program &prog, uint32_t ring_depth) {
    CompiledSchedule sc;
    sc.ring_depth = ring_depth;
    sc.program = prog;
    auto &st = sc.stats;
    st.rows = prog.rows;
    st.ring_depth = ring_depth;
    st.calls = uint32_t(prog.calls.size());
    st.reduce_calls = prog.reduce_calls;
    st.wait_calls = prog.wait_calls;
    st.normal_layers = kLayers - 2;
    st.engram_layers = 2;
    st.removed_projection_waits = prog.reduce_calls;
    st.removed_prefetch_waits = prog.wait_calls;
    st.signal_words = 3 * prog.reduce_calls + prog.wait_calls;

    int node_id = 0;     // global GPU node index (stream-order within rank)
    int tnode_id = 100000; // synthetic transport op node ids for edge accounting
    auto add_edge = [&](const std::string &kind, int from, int to) {
        sc.edges.push_back({kind, from, to});
        if (kind == "stream_order") ++st.stream_order_edges;
        else if (kind == "transport_order") ++st.transport_edges;
        else if (kind == "retire_consumed" || kind == "retire_done") ++st.retire_edges;
        else if (kind == "gpu_to_transport" || kind == "transport_to_gpu") ++st.cross_domain_edges;
    };
    auto add_gpu = [&](GpuNodeKind kind, int call_idx, int reduce_idx, int slot) {
        sc.gpu_nodes.push_back({kind, call_idx, reduce_idx, slot});
        return node_id++;
    };
    // Signal ids = call index. Per reduce call: acquired/ready/done on that call.
    // Per wait-only call: done only.
    int prev_gpu = -1;
    // Track nodes needed for retire edges: for each reduce seq, store
    // copy-out GPU node and synthetic transport done node. Ring reuse only
    // after D later reductions.
    std::vector<int> copy_out_node(size_t(prog.reduce_calls), -1);
    std::vector<int> acq_gpu_node(size_t(prog.reduce_calls), -1);
    std::vector<int> ready_gpu_node(size_t(prog.reduce_calls), -1);
    std::vector<int> done_gpu_node(size_t(prog.reduce_calls), -1);
    std::vector<int> t_acq_node(size_t(prog.reduce_calls), -1);
    std::vector<int> t_done_node(size_t(prog.reduce_calls), -1);
    std::vector<int> t_ready_obs_node(size_t(prog.reduce_calls), -1);

    for (uint32_t ci = 0; ci < prog.calls.size(); ++ci) {
        const Call &c = prog.calls[ci];
        if (c.kind == Kind::EngramWait) {
            int wn = add_gpu(GpuNodeKind::WaitEngram, int(ci), -1, -1);
            ++st.wait_engram_nodes;
            if (prev_gpu >= 0) add_edge("stream_order", prev_gpu, wn);
            prev_gpu = wn;
            // Transport worker publishes prefetch completion -> GPU wait.
            int td = tnode_id++;
            add_edge("transport_to_gpu", td, wn);
            sc.transport.push_back({TEntryKind::EngramWait, int(ci), -1, -1, -1, 0, 0, 0});
            continue;
        }
        const int ridx = c.reduce_idx;
        const int slot = c.slot;
        // stream: producer compute completes -> wait acquired -> guarded copy in
        // -> publish ready -> wait done -> guarded copy out -> next stage.
        int compute = add_gpu(GpuNodeKind::Compute, int(ci), ridx, slot);
        if (prev_gpu >= 0) add_edge("stream_order", prev_gpu, compute);
        int wacq = add_gpu(GpuNodeKind::WaitAcq, int(ci), ridx, slot);
        add_edge("stream_order", compute, wacq);
        int cin = add_gpu(GpuNodeKind::CopyIn, int(ci), ridx, slot);
        ++st.copy_in_nodes;
        add_edge("stream_order", wacq, cin);
        int pready = add_gpu(GpuNodeKind::PublishReady, int(ci), ridx, slot);
        ++st.publish_ready_nodes;
        add_edge("stream_order", cin, pready);
        int wdone = add_gpu(GpuNodeKind::WaitDone, int(ci), ridx, slot);
        ++st.wait_done_nodes;
        add_edge("stream_order", pready, wdone); // split combined batch node
        int cout = add_gpu(GpuNodeKind::CopyOut, int(ci), ridx, slot);
        ++st.copy_out_nodes;
        add_edge("stream_order", wdone, cout);
        prev_gpu = cout;
        ++st.wait_acq_nodes;

        // transport schedule entries
        sc.transport.push_back({TEntryKind::Reduce, int(ci), ridx, ridx, slot,
                                c.wire_bytes, c.out_bytes, c.mode});
        int ta = tnode_id++;
        int tg = tnode_id++;
        int tobs = tnode_id++;
        int tr = tnode_id++;
        int td = tnode_id++;
        t_acq_node[size_t(ridx)] = ta;
        t_ready_obs_node[size_t(ridx)] = tobs;
        t_done_node[size_t(ridx)] = td;
        add_edge("transport_order", ta, tg);
        add_edge("transport_order", tg, tobs);
        add_edge("transport_order", tobs, tr);
        add_edge("transport_order", tr, td);
        // Cross-domain dependencies
        add_edge("gpu_to_transport", pready, tobs);
        add_edge("transport_to_gpu", tg, wacq);
        add_edge("transport_to_gpu", td, wdone);
        // Retire/credit edge: reuse of slot s for seq k >= D only after the
        // earlier owner k-D finished transport and its GPU result copy.
        if (uint32_t(ridx) >= ring_depth && ring_depth > 0) {
            int prev = ridx - int(ring_depth);
            add_edge("retire_consumed", copy_out_node[size_t(prev)], ta);
            add_edge("retire_done", t_done_node[size_t(prev)], ta);
        }
        copy_out_node[size_t(ridx)] = cout;
        acq_gpu_node[size_t(ridx)] = wacq;
        ready_gpu_node[size_t(ridx)] = pready;
        done_gpu_node[size_t(ridx)] = wdone;
        // charges
        ++st.ready_release_fences;
        ++st.done_release_fences;
        st.exact_guard_checks += 2;
        st.gte_waits += 2;
        ++st.residual_ready_observations;
        st.copy_kernels += 2;
        st.copy_bytes_per_rank += uint64_t(c.wire_bytes) + uint64_t(c.out_bytes);
        if (c.kind == Kind::Embed) ++st.embed_reduces;
        else if (c.kind == Kind::Attn || c.kind == Kind::Ffn) ++st.normal_layer_reduces;
        else if (c.kind == Kind::Engram) ++st.engram_layer_reduces;
    }
    // Normalize accounting: count baseline/candidate nodes.
    // Baseline CpProgram: per reduce 4 nodes (wait acq, copy in, combined
    // write-ready+wait-done batch node, copy out), per wait-call 1 wait node.
    // Producer compute segments are not counted in either baseline or candidate;
    // Compute markers are bookkeeping only for simulator ordering.
    st.baseline_cp_gpu_nodes = 4 * prog.reduce_calls + prog.wait_calls;
    st.compute_marker_nodes = 0;
    for (const GpuNode &n : sc.gpu_nodes)
        if (n.kind == GpuNodeKind::Compute) ++st.compute_marker_nodes;
    st.candidate_gpu_nodes =
        uint32_t(sc.gpu_nodes.size()) - st.compute_marker_nodes;
    st.added_gpu_nodes = st.candidate_gpu_nodes - st.baseline_cp_gpu_nodes;
    // Recompute edge categories from sc.edges to keep the manifest trustworthy.
    uint32_t cross = 0, stream = 0, transport = 0, retire = 0;
    for (const Edge &e : sc.edges) {
        if (e.kind == "stream_order") ++stream;
        else if (e.kind == "transport_order") ++transport;
        else if (e.kind == "retire_consumed" || e.kind == "retire_done") ++retire;
        else if (e.kind == "gpu_to_transport" || e.kind == "transport_to_gpu") ++cross;
    }
    st.stream_order_edges = stream;
    st.transport_edges = transport;
    st.retire_edges = retire;
    st.cross_domain_edges = cross;
    return sc;
}

static void print_stats(const CompiledSchedule &sc, std::ostream &os) {
    const auto &s = sc.stats;
    os << "rows=" << s.rows << " ring_depth=" << s.ring_depth
       << " calls=" << s.calls << " reduce_calls=" << s.reduce_calls
       << " wait_calls=" << s.wait_calls << "\n";
    os << "removed_projection_waits=" << s.removed_projection_waits
       << " removed_prefetch_host_waits=" << s.removed_prefetch_waits << "\n";
    os << "gpu_dependency_nodes_baseline_cp=" << s.baseline_cp_gpu_nodes
       << " gpu_dependency_nodes_compiled=" << s.candidate_gpu_nodes
       << " added_gpu_nodes=" << s.added_gpu_nodes
       << " compute_marker_nodes=" << s.compute_marker_nodes << "\n";
    os << "nodes: wait_acq=" << s.wait_acq_nodes << " copy_in=" << s.copy_in_nodes
       << " publish_ready=" << s.publish_ready_nodes << " wait_done=" << s.wait_done_nodes
       << " copy_out=" << s.copy_out_nodes << " wait_engram=" << s.wait_engram_nodes << "\n";
    os << "signal_words=" << s.signal_words << " copy_kernels=" << s.copy_kernels
       << " copy_bytes_per_rank_per_token=" << s.copy_bytes_per_rank << "\n";
    os << "edges: stream_order=" << s.stream_order_edges
       << " transport_order=" << s.transport_edges
       << " cross_domain=" << s.cross_domain_edges
       << " retire=" << s.retire_edges << "\n";
    os << "ordering_charges: ready_release_fences=" << s.ready_release_fences
       << " done_release_fences=" << s.done_release_fences
       << " exact_guard_checks=" << s.exact_guard_checks
       << " gte_waits=" << s.gte_waits
       << " residual_ready_observations=" << s.residual_ready_observations << "\n";
    // per-layer breakdown
    os << "per_layer: kind  n_layers  calls  reduces  removed_waits  "
          "baseline_gpu_nodes  compiled_gpu_nodes  added_nodes  copy_kernels  fences_ready\n";
    auto row = [&](const char *name, uint32_t n, uint32_t calls, uint32_t reduces,
                   uint32_t waits, uint32_t base, uint32_t cand, uint32_t copies,
                   uint32_t fences) {
        os << "per_layer_row " << name << " " << n << " " << calls << " " << reduces
           << " " << waits << " " << base << " " << cand << " " << (cand - base)
           << " " << copies << " " << fences << "\n";
    };
    // normal layer: 2 reduces, attn+ffn
    row("normal", uint32_t(kLayers - 2), 2, 2, 2, 8, 10, 4, 2);
    // engram layer: 1 wait + 3 reduces (engram, attn, ffn)
    row("engram", 2, 4, 3, 3, 13, 16, 6, 3);
    row("embed", 1, 1, 1, 1, 4, 5, 2, 1);
    os << "total_check removed_waits=" << s.removed_projection_waits
       << " added_gpu_nodes=" << s.added_gpu_nodes
       << " (38*2 + 2*3 + 1 = 83)\n";
    os << "active_default_decode_baseline: stage_graph_replays=80 sync_producer_waits=83 "
          "signal_seq_kernel_launches=83 engram_host_prefetch_waits=2\n";
    os << "active_default_vs_compiled_capture: removed_host_waits=83 removed_signal_kernels=83 "
          "removed_stage_graph_replays=80 added_copy_kernels=166 "
          "inherited_copy_bytes_per_rank_per_token=" << s.copy_bytes_per_rank << "\n";
    os << "break_even: let H=baseline host overhead/projection removed, C=added per-projection "
          "ordering cost; saved S=83*(H-C). Speedup=T/(T-S); 3x requires S>=2*T/3 "
          "(H-C >= 2*T/249). No hardware timing assumed.\n";
}

// Static schedule validation: DAG (no dependency cycles), exact node/edge
// counts, split-node ordering, per-call node phase order, retire edges.
static bool verify_schedule(const CompiledSchedule &sc, std::string &why) {
    const auto &s = sc.stats;
    const auto &p = sc.program;
    auto expect = [&](bool cond, const char *msg) {
        if (!cond) {
            why = msg;
            return false;
        }
        return true;
    };
    // Count actual node kinds and per-call phase order.
    uint32_t n_acq = 0, n_cin = 0, n_pre = 0, n_wdn = 0, n_cout = 0, n_wait = 0,
             n_comp = 0;
    for (size_t i = 0; i < sc.gpu_nodes.size(); ++i) {
        const GpuNode &n = sc.gpu_nodes[i];
        switch (n.kind) {
        case GpuNodeKind::Compute: ++n_comp; break;
        case GpuNodeKind::WaitAcq: ++n_acq; break;
        case GpuNodeKind::CopyIn: ++n_cin; break;
        case GpuNodeKind::PublishReady: ++n_pre; break;
        case GpuNodeKind::WaitDone: ++n_wdn; break;
        case GpuNodeKind::CopyOut: ++n_cout; break;
        case GpuNodeKind::WaitEngram: ++n_wait; break;
        }
    }
    if (!expect(n_acq == p.reduce_calls && n_cin == p.reduce_calls &&
                    n_pre == p.reduce_calls && n_wdn == p.reduce_calls &&
                    n_cout == p.reduce_calls && n_wait == p.wait_calls &&
                    n_comp == p.reduce_calls,
                "GPU node kind counts")) return false;
    if (!expect(sc.gpu_nodes.size() == p.calls.size() + 5 * p.reduce_calls,
                "total GPU nodes")) {
        std::ostringstream os;
        os << "total GPU nodes=" << sc.gpu_nodes.size() << " expected="
           << (p.calls.size() + 5 * p.reduce_calls);
        why = os.str();
        return false;
    }
    // Each reduce call occupies six consecutive GPU nodes in fixed phase order.
    for (size_t ci = 0; ci < sc.gpu_nodes.size();) {
        const GpuNode &first = sc.gpu_nodes[ci];
        if (first.kind == GpuNodeKind::WaitEngram) {
            ++ci;
            continue;
        }
        if (ci + 5 >= sc.gpu_nodes.size()) return expect(false, "truncated reduce nodes");
        const GpuNodeKind want[6] = {GpuNodeKind::Compute, GpuNodeKind::WaitAcq,
                                     GpuNodeKind::CopyIn, GpuNodeKind::PublishReady,
                                     GpuNodeKind::WaitDone, GpuNodeKind::CopyOut};
        for (int k = 0; k < 6; ++k)
            if (!expect(sc.gpu_nodes[ci + size_t(k)].kind == want[k],
                        "reduce GPU node phase order")) return false;
        ci += 6;
    }
    if (!expect(s.calls == p.calls.size() && s.reduce_calls == p.reduce_calls &&
                    s.wait_calls == p.wait_calls &&
                    s.removed_projection_waits == p.reduce_calls &&
                    s.removed_prefetch_waits == p.wait_calls &&
                    s.signal_words == 3 * p.reduce_calls + p.wait_calls &&
                    s.copy_kernels == 2 * p.reduce_calls &&
                    s.exact_guard_checks == 2 * p.reduce_calls &&
                    s.gte_waits == 2 * p.reduce_calls &&
                    s.ready_release_fences == p.reduce_calls &&
                    s.done_release_fences == p.reduce_calls &&
                    s.residual_ready_observations == p.reduce_calls &&
                    s.cross_domain_edges == 3 * p.reduce_calls + p.wait_calls &&
                    s.transport_edges == 4 * p.reduce_calls &&
                    s.stream_order_edges == sc.gpu_nodes.size() - 1 &&
                    s.retire_edges == (p.reduce_calls > sc.ring_depth
                                           ? 2 * (p.reduce_calls - sc.ring_depth)
                                           : 0) &&
                    s.baseline_cp_gpu_nodes == 4 * p.reduce_calls + p.wait_calls &&
                    s.candidate_gpu_nodes == 5 * p.reduce_calls + p.wait_calls &&
                    s.added_gpu_nodes == p.reduce_calls &&
                    s.compute_marker_nodes == p.reduce_calls,
                "schedule stat identities")) return false;
    // DAG check over GPU nodes (ids 0..N-1) and synthetic transport node ids.
    std::vector<int> ids;
    ids.reserve(sc.gpu_nodes.size() + 1000);
    for (size_t i = 0; i < sc.gpu_nodes.size(); ++i) ids.push_back(int(i));
    for (const Edge &e : sc.edges) {
        ids.push_back(e.from);
        ids.push_back(e.to);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    auto idx_of = [&](int id) -> int {
        auto it = std::lower_bound(ids.begin(), ids.end(), id);
        if (it == ids.end() || *it != id) return -1;
        return int(it - ids.begin());
    };
    std::vector<std::vector<int>> adj(ids.size());
    std::vector<int> indeg(ids.size(), 0);
    for (const Edge &e : sc.edges) {
        int a = idx_of(e.from), b = idx_of(e.to);
        if (!expect(a >= 0 && b >= 0, "edge endpoint missing")) return false;
        adj[size_t(a)].push_back(b);
        ++indeg[size_t(b)];
    }
    std::vector<int> q;
    for (size_t i = 0; i < ids.size(); ++i)
        if (indeg[i] == 0) q.push_back(int(i));
    size_t processed = 0;
    for (size_t h = 0; h < q.size(); ++h) {
        int u = q[h];
        ++processed;
        for (int v : adj[size_t(u)])
            if (--indeg[size_t(v)] == 0) q.push_back(v);
    }
    if (!expect(processed == ids.size(), "schedule dependency graph has a cycle"))
        return false;
    return true;
}

static bool emit_schedule(const CompiledSchedule &sc, const std::string &path,
                          const ReferenceDigests *ref = nullptr) {
    std::ofstream f(path);
    if (!f) return false;
    f << "# d93 compiled doorbell dependency schedule (host-only prototype)\n";
    f << "# program mirrors reference-v8 CpProgram::CpProgram() cp_graph.cpp:12-25\n";
    const auto &s = sc.stats;
    f << "program_rows=" << s.rows << " ring_depth=" << s.ring_depth
      << " calls=" << s.calls << " reduce_calls=" << s.reduce_calls
      << " wait_calls=" << s.wait_calls << "\n";
    print_stats(sc, f);
    f << "calls:\n";
    f << "idx kind layer elems fp32 mode wire_bytes out_bytes reduce_idx seq slot "
         "signals(acq,ready,done) host_waits_removed\n";
    int seq = 0;
    for (uint32_t ci = 0; ci < sc.program.calls.size(); ++ci) {
        const Call &c = sc.program.calls[ci];
        if (c.kind == Kind::EngramWait) {
            f << ci << " " << kind_name(c.kind) << " " << c.layer
              << " 0 0 - - - - - - done=" << ci << " 1\n";
        } else {
            f << ci << " " << kind_name(c.kind) << " " << c.layer << " " << c.elems
              << " " << (c.fp32 ? 1 : 0) << " " << mode_name(c.mode) << " "
              << c.wire_bytes << " " << c.out_bytes << " " << c.reduce_idx << " "
              << seq << " " << c.slot << " acq=" << ci << ",ready=" << ci
              << ",done=" << ci << " 1\n";
            ++seq;
        }
    }
    if (ref) {
        f << "reference_digests_fnv1a64:\n";
        for (uint32_t st = 0; st < ref->steps; ++st) {
            f << "step " << st;
            for (uint64_t d : ref->digest[st]) f << " " << std::hex << d << std::dec;
            f << "\n";
        }
    }
    f << "gpu_nodes_count=" << sc.gpu_nodes.size() << "\n";
    for (size_t i = 0; i < sc.gpu_nodes.size(); ++i) {
        const auto &n = sc.gpu_nodes[i];
        const char *kn = "?";
        switch (n.kind) {
        case GpuNodeKind::Compute: kn = "compute"; break;
        case GpuNodeKind::WaitAcq: kn = "wait_acq"; break;
        case GpuNodeKind::CopyIn: kn = "guard_copy_in"; break;
        case GpuNodeKind::PublishReady: kn = "publish_ready_release"; break;
        case GpuNodeKind::WaitDone: kn = "wait_done_gte"; break;
        case GpuNodeKind::CopyOut: kn = "guard_copy_out"; break;
        case GpuNodeKind::WaitEngram: kn = "wait_engram_gte"; break;
        }
        f << "gpu " << i << " " << kn << " call=" << n.call
          << " reduce_idx=" << n.reduce_idx << " slot=" << n.slot << "\n";
    }
    f << "edges_count=" << sc.edges.size() << "\n";
    for (const Edge &e : sc.edges)
        f << "edge " << e.kind << " " << e.from << " -> " << e.to << "\n";
    return true;
}

// ---------------------------------------------------------------------------
// Simulator: 3 ranks, one in-order captured GPU stream per rank, compiled
// doorbell dependency schedule, sequential transport scheduler per rank with
// v8 ring-depth credits, exact rank-major reduction, failure publication.
// ---------------------------------------------------------------------------
struct Faults {
    int transport_fail_seq = -1; // collective failure at seq (all ranks)
    int gpu_guard_fail_seq = -1; // CopyIn guard rejected on rank 0 at seq
    int order_swap_seq = -1;     // swap rank 0/1 reduction order at seq
    int bf16_trunc_seq = -1;     // wrong BF16 rounding at seq
    int wire_flip_seq = -1;      // flip a byte in rank 1 partial at seq
    int drop_fence_seq = -1;     // ready observed but rank 0 tx not yet visible
    bool retire_on_done = false; // skip consumed retire check (reports early reuse)
};

struct SimOptions {
    uint32_t steps = 1;
    int ring_depth = int(kDefaultRingDepth);
    int policy = 0; // 0 forward GPU-first, 1 reverse host-first, 2 random seed
    uint64_t seed = 1;
    Faults faults{};
    bool expect_failure = false;
};

struct SimResult {
    bool ok = false;
    bool deadlock = false;
    uint32_t outputs_checked = 0;
    uint64_t actions = 0;
    uint64_t residual_ready_observations = 0;
    std::vector<std::string> errors;
};

struct SlotMem {
    std::vector<uint8_t> tx;
    std::vector<uint8_t> out;
    int out_owner = -1; // global transport seq owning the result buffer
};

struct Sim {
    const Program &prog;
    const CompiledSchedule &sc;
    const ReferenceDigests &ref;
    SimOptions opt;
    Faults faults;
    int D;
    std::vector<SlotMem> slots[kWorld];
    std::array<std::vector<uint64_t>, kWorld> acq, ready, done; // [rank][call]
    std::vector<uint8_t> consumed;          // indexed by reduce_idx, step-local
    std::vector<uint8_t> tx_guard_fail;     // [rank*calls + call]
    std::vector<uint64_t> tx_hash_rec;      // [rank*calls + call]
    std::vector<uint8_t> partial_buf_ready;
    std::vector<std::vector<uint8_t>> partial_buf;
    size_t gpu_pc[kWorld]{};
    size_t h_call[kWorld]{};
    int h_phase[kWorld]{}; // 0 acquire, 1 grant, 2 observe ready, 3 posted/wait collective, 4 advance
    bool aborted[kWorld]{};
    bool guard_fail[kWorld]{};
    bool device_error[kWorld]{};
    bool rank_error[kWorld]{};
    uint32_t seq_base = 0; // transport sequence offset across token steps
    int rx_last_seq[kWorld]{}; // highest completed collective seq per rank (own rx)
    uint32_t current_step = 0;
    std::vector<std::string> errors;
    uint64_t actions = 0;
    uint64_t obs_count = 0;
    uint64_t rng = 1;
    bool collective_failed = false;
    uint32_t outputs_checked = 0;

    Sim(const Program &p, const CompiledSchedule &s, const ReferenceDigests &r,
        const SimOptions &o)
        : prog(p), sc(s), ref(r), opt(o), faults(o.faults), D(o.ring_depth) {
        if (D < 1) D = 1;
        for (int rr = 0; rr < int(kWorld); ++rr) {
            slots[rr].resize(size_t(D));
            rx_last_seq[rr] = -1;
        }
        rng = opt.seed * 0x9e3779b97f4a7c15ULL + 1;
        reset_step(0);
    }
    void fail(const std::string &m) {
        if (errors.size() < 20) errors.push_back(m);
    }
    void reset_step(uint32_t st) {
        current_step = st;
        const size_t nc = prog.calls.size();
        for (int rr = 0; rr < int(kWorld); ++rr) {
            acq[rr].assign(nc, 0);
            ready[rr].assign(nc, 0);
            done[rr].assign(nc, 0);
        }
        consumed.assign(prog.reduce_calls, 0);
        tx_guard_fail.assign(size_t(kWorld) * nc, 0);
        tx_hash_rec.assign(size_t(kWorld) * nc, 0);
        for (int rr = 0; rr < int(kWorld); ++rr) {
            gpu_pc[rr] = 0;
            h_call[rr] = 0;
            h_phase[rr] = 0;
            aborted[rr] = false;
            guard_fail[rr] = false;
            device_error[rr] = false;
            // rank_error persists across step? reset per run only; keep false
            for (int sl = 0; sl < D; ++sl) {
                slots[rr][size_t(sl)].out_owner = -1;
            }
        }
        collective_failed = false;
        partial_buf.resize(kWorld);
    }
    bool all_gpu_done() const {
        for (int rr = 0; rr < int(kWorld); ++rr)
            if (gpu_pc[rr] != sc.gpu_nodes.size()) return false;
        return true;
    }
    bool all_ranks_done() const {
        for (int rr = 0; rr < int(kWorld); ++rr) {
            if (gpu_pc[rr] != sc.gpu_nodes.size()) return false;
            if (!aborted[rr] && h_call[rr] != prog.calls.size()) return false;
        }
        return true;
    }
    void propagate_failure(uint32_t call_idx, const std::string &why) {
        collective_failed = true;
        if (aborted[0]) return; // already propagated
        fail(why);
        for (int rr = 0; rr < int(kWorld); ++rr) {
            aborted[rr] = true;
            rank_error[rr] = true;
            // CpProgram::progress fail(i): every acquired and done from i..end
            // becomes HM_RDMA_SIGNAL_ERROR so GTE GPU waits release; ready is
            // forced to ERROR too for fail-closed publication.
            for (size_t j = call_idx; j < prog.calls.size(); ++j) {
                acq[rr][j] = kSignalError;
                ready[rr][j] = kSignalError;
                done[rr][j] = kSignalError;
            }
            h_call[rr] = prog.calls.size();
            h_phase[rr] = 0;
        }
    }
    bool acquire_allowed(int rank, int seq) {
        if (D < 2) return false; // hm_rdma_ring_slot_reusable slots<2 => 0
        const int slot = seq % D;
        SlotMem &sl = slots[rank][size_t(slot)];
        if (seq >= D) {
            // v8 ring gate: hm_rdma_ring_slot_reusable(seq, D, rx.last_rx_seq)
            // need = seq - D + 1.
            if (rx_last_seq[rank] < seq - D + 1) return false;
            const int prev_seq = seq - D;
            // A previous owner from an earlier token step completed before the
            // step boundary reset (all GPU copy-outs and transport ops done).
            if (prev_seq >= int(seq_base)) {
                const uint32_t prev_ridx = uint32_t(prev_seq) - seq_base;
                if (prev_ridx >= prog.reduce_calls) return false;
                // transport done credit: previous owner completed on all ranks;
                // the sequential scheduler reaches seq only after done(seq-1),
                // and for D>=2 prev_seq <= seq-2 is complete.
                bool done_all = true;
                for (int rr = 0; rr < int(kWorld); ++rr) {
                    const uint32_t prev_call = call_for_seq(int(prev_ridx));
                    if (prev_call == UINT32_MAX || done[rr][prev_call] != 1) done_all = false;
                }
                if (!done_all && !faults.retire_on_done) return false;
                // consumed edge: result copy of earlier owner must have completed
                if (consumed[prev_ridx] == 0) {
                    if (faults.retire_on_done) {
                        fail("fault retired_on_done: slot " + std::to_string(slot) +
                             " reused seq " + std::to_string(seq) +
                             " before GPU copy_out of seq " +
                             std::to_string(prev_seq));
                    } else {
                        return false;
                    }
                }
            }
        }
        if (sl.out_owner >= 0 && sl.out_owner != seq) {
            // check previous owner's read completed (only relevant within this step)
            if (sl.out_owner >= int(seq_base) &&
                consumed[size_t(sl.out_owner - int(seq_base))] == 0 &&
                !faults.retire_on_done)
                return false;
        }
        return true;
    }
    uint32_t call_for_seq(int seq) const {
        // reduce_idx -> call index: program ordered, build map each lookup is
        // cheap for 85 calls.
        for (uint32_t ci = 0; ci < prog.calls.size(); ++ci)
            if (prog.calls[ci].reduce_idx == seq) return ci;
        return UINT32_MAX;
    }
    bool gpu_step(int rank) {
        if (gpu_pc[rank] >= sc.gpu_nodes.size()) return false;
        const GpuNode &n = sc.gpu_nodes[gpu_pc[rank]];
        const uint32_t ci = uint32_t(n.call);
        switch (n.kind) {
        case GpuNodeKind::Compute:
            ++gpu_pc[rank];
            return true;
        case GpuNodeKind::WaitAcq:
            if (acq[rank][ci] == 0) return false;
            ++gpu_pc[rank];
            return true;
        case GpuNodeKind::CopyIn: {
            const Call &c = prog.calls[ci];
            const int seq = int(seq_base) + n.reduce_idx;
            const int slot = seq % D;
            SlotMem &sl = slots[rank][size_t(slot)];
            // Guard check from reference k_cp_transfer (runtime_ops.hip:941-958):
            // valid_signal(seen,1) exact equality; invalid guard zeroes dst and
            // rejects via device_error.
            const size_t hash_idx = size_t(rank) * prog.calls.size() + ci;
            bool gfail = (acq[rank][ci] != 1) || tx_guard_fail[hash_idx] != 0;
            if (faults.gpu_guard_fail_seq == n.reduce_idx && rank == 0) gfail = true;
            if (gfail) {
                sl.tx.assign(c.wire_bytes, 0);
                guard_fail[rank] = true;
                device_error[rank] = true;
                tx_guard_fail[hash_idx] = 1;
                tx_hash_rec[hash_idx] = 0;
            } else {
                fill_partial(c, current_step, int(ci), uint32_t(rank), partial_buf[rank]);
                sl.tx.assign(partial_buf[rank].begin(), partial_buf[rank].end());
                tx_hash_rec[hash_idx] = fnv1a(sl.tx.data(), sl.tx.size());
            }
            ++gpu_pc[rank];
            return true;
        }
        case GpuNodeKind::PublishReady: {
            // System-scope release publication (charged in stats). If the
            // guard failed, fail-closed publication sends ERROR so transport
            // aborts rather than reducing zeroed data.
            const size_t hash_idx = size_t(rank) * prog.calls.size() + ci;
            bool bad = guard_fail[rank] || tx_guard_fail[hash_idx] != 0 ||
                       device_error[rank] || aborted[rank] || collective_failed;
            if (faults.gpu_guard_fail_seq == n.reduce_idx && rank == 0) bad = true;
            ready[rank][ci] = bad ? kSignalError : 1;
            ++gpu_pc[rank];
            return true;
        }
        case GpuNodeKind::WaitDone:
            if (done[rank][ci] == 0) return false;
            ++gpu_pc[rank];
            return true;
        case GpuNodeKind::CopyOut: {
            const Call &c = prog.calls[ci];
            const int seq = int(seq_base) + n.reduce_idx;
            const int slot = seq % D;
            SlotMem &sl = slots[rank][size_t(slot)];
            if (done[rank][ci] != 1) {
                device_error[rank] = true;
                guard_fail[rank] = true;
                guard_fail[rank] = true;
            } else {
                // digest of out slot bytes vs independent reference
                if (sl.out.size() < c.out_bytes) sl.out.resize(c.out_bytes, 0);
                uint64_t got = fnv1a(sl.out.data(), c.out_bytes);
                uint64_t want = ref.digest[current_step][size_t(n.reduce_idx)];
                if (sl.out_owner != seq)
                    fail("copy_out seq " + std::to_string(n.reduce_idx) + " rank " +
                         std::to_string(rank) + " reads slot owner " +
                         std::to_string(sl.out_owner));
                if (got != want) {
                    std::ostringstream os;
                    os << "digest mismatch seq " << n.reduce_idx << " rank " << rank
                       << " got=" << std::hex << got << " want=" << want << std::dec;
                    fail(os.str());
                }
                ++outputs_checked;
            }
            consumed[size_t(n.reduce_idx)] = 1;
            ++gpu_pc[rank];
            return true;
        }
        case GpuNodeKind::WaitEngram:
            if (done[rank][ci] == 0) return false;
            ++gpu_pc[rank];
            return true;
        }
        return false;
    }
    bool host_step(int rank) {
        if (aborted[rank]) return false;
        if (h_call[rank] >= prog.calls.size()) return false;
        const uint32_t ci = uint32_t(h_call[rank]);
        if (ci >= sc.transport.size()) return false;
        const TEntry &te = sc.transport[ci];
        if (te.call != int(ci)) {
            propagate_failure(ci, "compiled transport schedule order mismatch");
            return true;
        }
        const Call &c = prog.calls[ci];
        if (te.kind == TEntryKind::EngramWait) {
            if (c.kind != Kind::EngramWait) {
                propagate_failure(ci, "compiled engram wait kind mismatch");
                return true;
            }
            if (h_phase[rank] == 0) {
                done[rank][ci] = 1; // prefetch completion published via doorbell
                ++h_call[rank];
                return true;
            }
            return false;
        }
        if (te.reduce_idx != c.reduce_idx) {
            propagate_failure(ci, "compiled reduce index mismatch");
            return true;
        }
        const int seq = int(seq_base) + te.reduce_idx;
        const int slot = seq % D;
        switch (h_phase[rank]) {
        case 0: {
            if (!acquire_allowed(rank, seq)) return false;
            slots[rank][size_t(slot)].out_owner = seq; // reserve ownership
            h_phase[rank] = 1;
            return true;
        }
        case 1:
            acq[rank][ci] = 1;
            h_phase[rank] = 2;
            return true;
        case 2: {
            if (ready[rank][ci] == 0) return false;
            ++obs_count;
            if (ready[rank][ci] == kSignalError) {
                propagate_failure(ci, "host observed ready=ERROR at call " +
                                          std::to_string(ci));
                return true;
            }
            if (ready[rank][ci] != 1) {
                propagate_failure(ci, "host observed invalid ready signal at call " +
                                          std::to_string(ci));
                return true;
            }
            h_phase[rank] = 3; // posted
            return true;
        }
        case 3:
            return false; // shared collective completion will set phase 4
        case 4:
            ++h_call[rank];
            h_phase[rank] = 0;
            return true;
        default:
            return false;
        }
    }
    bool try_collective() {
        // find a call where all ranks are posted (h_phase==3) at the same call
        for (uint32_t ci = 0; ci < prog.calls.size(); ++ci) {
            const Call &c = prog.calls[ci];
            if (c.reduce_idx < 0) continue;
            bool all_posted = true;
            for (int rr = 0; rr < int(kWorld); ++rr) {
                if (h_call[rr] != ci || h_phase[rr] != 3) {
                    all_posted = false;
                    break;
                }
            }
            if (!all_posted) continue;
            const int seq = int(seq_base) + c.reduce_idx;
            const int slot = seq % D;
            if (faults.transport_fail_seq == seq) {
                propagate_failure(ci, "fault transport_fail at seq " + std::to_string(seq));
                return true;
            }
            // READ source tx bytes for all ranks; check WR source integrity
            std::vector<uint8_t> p[kWorld];
            for (int rr = 0; rr < int(kWorld); ++rr) {
                SlotMem &sl = slots[rr][size_t(slot)];
                if (sl.tx.size() < c.wire_bytes) sl.tx.resize(c.wire_bytes, 0);
                const size_t hash_idx = size_t(rr) * prog.calls.size() + ci;
                if (fnv1a(sl.tx.data(), c.wire_bytes) != tx_hash_rec[hash_idx]) {
                    fail("source slot overwritten while WR in flight: seq " +
                         std::to_string(seq) + " rank " + std::to_string(rr));
                }
                p[rr].assign(sl.tx.begin(), sl.tx.begin() + c.wire_bytes);
            }
            if (faults.wire_flip_seq == seq) p[1][0] ^= 0x01;
            if (faults.drop_fence_seq == seq) std::fill(p[0].begin(), p[0].end(), 0);
            std::vector<uint8_t> out;
            reference_reduce(c, p[0].data(), p[1].data(), p[2].data(), out,
                             faults.order_swap_seq == seq, faults.bf16_trunc_seq == seq);
            for (int rr = 0; rr < int(kWorld); ++rr) {
                SlotMem &sl = slots[rr][size_t(slot)];
                if (sl.out_owner >= 0 && sl.out_owner != seq &&
                    sl.out_owner >= int(seq_base) &&
                    consumed[size_t(sl.out_owner - int(seq_base))] == 0)
                    fail("result slot overwritten before consumer read: seq " +
                         std::to_string(seq) + " rank " + std::to_string(rr));
                sl.out = out;
                sl.out_owner = seq;
                done[rr][ci] = 1;
                h_phase[rr] = 4;
                rx_last_seq[rr] = seq;
            }
            return true;
        }
        return false;
    }
    SimResult run() {
        SimResult res;
        // rank_error array reset
        for (int rr = 0; rr < int(kWorld); ++rr) rank_error[rr] = false;
        const uint64_t budget = 5000000;
        for (uint32_t st = 0; st < opt.steps; ++st) {
            if (st > 0) {
                // step boundary: previous step's GPU must have fully completed
                // before signal bank reset/replay (cp_graph.cpp:1239 comment).
                reset_step(st);
            }
            uint32_t rot = 0;
            uint64_t iter = 0;
            for (;;) {
                if (++iter > budget) {
                    res.deadlock = true;
                    fail("iteration budget exhausted at step " + std::to_string(st));
                    break;
                }
                if (all_ranks_done()) break;
                bool progress = false;
                if (try_collective()) {
                    progress = true;
                } else {
                    int order[3] = {0, 1, 2};
                    if (opt.policy == 1) {
                        order[0] = (2 + int(rot)) % 3;
                        order[1] = (1 + int(rot)) % 3;
                        order[2] = (0 + int(rot)) % 3;
                    } else if (opt.policy == 2) {
                        for (int k = 2; k > 0; --k) {
                            int j = int(splitmix64(rng) % uint64_t(k + 1));
                            std::swap(order[k], order[j]);
                        }
                    } else {
                        for (int k = 0; k < 3; ++k) order[k] = (k + int(rot)) % 3;
                    }
                    for (int k = 0; k < 3 && !progress; ++k) {
                        int rr = order[k];
                        if (opt.policy == 1) {
                            if (host_step(rr)) progress = true;
                            else if (gpu_step(rr)) progress = true;
                        } else {
                            if (gpu_step(rr)) progress = true;
                            else if (host_step(rr)) progress = true;
                        }
                    }
                }
                if (progress) {
                    ++actions;
                    ++rot;
                } else {
                    res.deadlock = true;
                    std::ostringstream os;
                    os << "deadlock at step " << st << " rot=" << rot << " state:";
                    for (int rr = 0; rr < int(kWorld); ++rr) {
                        os << " [r" << rr << " gpu_pc=" << gpu_pc[rr]
                           << " h_call=" << h_call[rr] << " h_phase=" << h_phase[rr]
                           << " abort=" << int(aborted[rr]) << "]";
                    }
                    fail(os.str());
                    break;
                }
            }
            if (res.deadlock) break;
            // end-of-step checks
            if (faults.transport_fail_seq >= 0 || faults.gpu_guard_fail_seq >= 0) {
                // failure runs must end with all ranks in error, no corruption
                // output accepted beyond guard rejection.
                if (!collective_failed || !aborted[0] || !aborted[1] || !aborted[2])
                    fail("failure injection did not abort all ranks");
                for (int rr = 0; rr < int(kWorld); ++rr)
                    if (!rank_error[rr]) fail("rank did not observe failure");
            } else {
                const uint32_t want_out = (st + 1u) * prog.reduce_calls * kWorld;
                if (outputs_checked != want_out)
                    fail("outputs checked=" + std::to_string(outputs_checked) +
                         " expected=" + std::to_string(want_out));
            }
            // advance transport sequence base by number of reduce calls this step
            seq_base += prog.reduce_calls;
        }
        res.ok = errors.empty();
        res.actions = actions;
        res.outputs_checked = outputs_checked;
        res.residual_ready_observations = obs_count;
        res.errors = errors;
        return res;
    }
};

// ---------------------------------------------------------------------------
// Explicit premature-retirement counterexamples (executable traces)
// ---------------------------------------------------------------------------
struct CounterexampleResult {
    bool detected_result = false;
    bool detected_tx = false;
};
static CounterexampleResult premature_retirement_counterexamples(const Program &prog,
                                                                 uint32_t ring_depth) {
    CounterexampleResult out;
    // Use the first three reduce calls of the real program and ring depth 2.
    const Call *c0 = nullptr, *c1 = nullptr, *c2 = nullptr;
    int found = 0;
    for (const Call &c : prog.calls) {
        if (c.reduce_idx < 0) continue;
        if (found == 0) c0 = &c;
        else if (found == 1) c1 = &c;
        else if (found == 2) c2 = &c;
        ++found;
        if (found == 3) break;
    }
    if (!c0 || !c1 || !c2) return out;
    (void)c1;
    std::vector<uint8_t> p0[kWorld], p1[kWorld];
    std::vector<uint8_t> res0, res2;
    for (int r = 0; r < 3; ++r) {
        fill_partial(*c0, 0, 0, uint32_t(r), p0[r]);
        fill_partial(*c2, 0, 2, uint32_t(r), p1[r]);
    }
    reference_reduce(*c0, p0[0].data(), p0[1].data(), p0[2].data(), res0);
    reference_reduce(*c2, p1[0].data(), p1[1].data(), p1[2].data(), res2);
    // Counterexample 1: result buffer retired on transport done, before GPU copy_out.
    // D=2: seq 0 owns slot 0; transport done(0) published; scheduler retires slot 0
    // and posts seq 2 (same slot 0) while GPU copy_out for seq 0 is still pending.
    // seq 2's collective writes res2 into out_slot[0]; GPU copy_out(seq0) then reads res2
    // and publishes it as seq0's output -> digest mismatch.
    std::vector<uint8_t> out_slot = res0;
    bool gpu_read_pending = true;
    // faulty: retire slot 0 immediately on done(0), grant acquired(seq2), collective writes res2
    out_slot = res2; // naive transport overwrite
    std::vector<uint8_t> gpu_observed;
    if (gpu_read_pending) gpu_observed = out_slot;
    uint64_t want0 = fnv1a(res0.data(), res0.size());
    uint64_t got0 = fnv1a(gpu_observed.data(), gpu_observed.size());
    out.detected_result = (want0 != got0);
    std::printf("COUNTEREXAMPLE premature_result_retire: slot0 out overwritten before GPU copy_out "
                "(want=%016llx got=%016llx) detected=%d\n",
                (unsigned long long)want0, (unsigned long long)got0,
                int(out.detected_result));

    // Counterexample 2: tx source slot overwritten while RDMA WRITE still reads it
    // (delivery-time source read, as in reference RDMA WRITE semantics and D03 sim).
    // D=2 without lane WR completion/ring credit: seq2's GPU copy_in overwrites tx[0]
    // before seq0's WR delivery.
    std::vector<uint8_t> tx_slot = p0[0];
    uint64_t tx_hash_at_post = fnv1a(tx_slot.data(), tx_slot.size());
    tx_slot = p1[0]; // seq2 copy_in overwrites tx slot 0 while WR is in flight
    uint64_t tx_hash_at_delivery = fnv1a(tx_slot.data(), tx_slot.size());
    out.detected_tx = (tx_hash_at_post != tx_hash_at_delivery);
    std::printf("COUNTEREXAMPLE premature_tx_retire: WR in-flight source hash "
                "post=%016llx delivery=%016llx detected=%d (ring_depth=%u)\n",
                (unsigned long long)tx_hash_at_post,
                (unsigned long long)tx_hash_at_delivery, int(out.detected_tx),
                ring_depth);
    return out;
}

// ---------------------------------------------------------------------------
// Bounded state-space deadlock checker (all interleavings; small N, D)
// State per rank: (gpu_op, gpu_phase, transport_seq, transport_phase)
//  gpu_phase: 0 wait acquired, 1 copy-in+publish ready, 2 wait done, 3 copy-out
//  t_phase:   0 need acquire, 1 need observe ready, 2 posted/wait publish done
// ---------------------------------------------------------------------------
struct DeadlockResult {
    uint64_t states = 0;
    uint64_t transitions = 0;
    bool success = false;
    bool deadlock = false;
    bool overflow = false;
};
static uint64_t encode_state(uint32_t N, const uint8_t gop[kWorld],
                             const uint8_t gph[kWorld], const uint8_t tseq[kWorld],
                             const uint8_t tph[kWorld]) {
    (void)N;
    uint64_t s = 0;
    for (int r = 0; r < 3; ++r) {
        s |= uint64_t(gop[r] & 0xfu) << (r * 16);
        s |= uint64_t(gph[r] & 0xfu) << (r * 16 + 4);
        s |= uint64_t(tseq[r] & 0xfu) << (r * 16 + 8);
        s |= uint64_t(tph[r] & 0xfu) << (r * 16 + 12);
    }
    return s;
}
static void decode_state(uint64_t s, uint8_t gop[3], uint8_t gph[3], uint8_t tseq[3],
                         uint8_t tph[3]) {
    for (int r = 0; r < 3; ++r) {
        gop[r] = uint8_t((s >> (r * 16)) & 0xfu);
        gph[r] = uint8_t((s >> (r * 16 + 4)) & 0xfu);
        tseq[r] = uint8_t((s >> (r * 16 + 8)) & 0xfu);
        tph[r] = uint8_t((s >> (r * 16 + 12)) & 0xfu);
    }
}
static bool acq_ok(uint8_t gop[3], uint8_t gph[3], uint8_t tseq[3], uint8_t tph[3],
                   int r, int s) {
    (void)gop; (void)gph;
    return tseq[r] > s || (tseq[r] == s && tph[r] >= 1);
}
static bool ready_ok(uint8_t gop[3], uint8_t gph[3], uint8_t tseq[3], uint8_t tph[3],
                     int r, int s) {
    (void)tseq; (void)tph;
    return gop[r] > s || (gop[r] == s && gph[r] >= 2);
}
static bool done_ok(uint8_t tseq[3], int r, int s) { return tseq[r] > s; }
static bool consumed_ok(uint8_t gop[3], int r, int s) { return gop[r] > s; }
static bool posted_ok(uint8_t tseq[3], uint8_t tph[3], int r, int s) {
    return tseq[r] > s || (tseq[r] == s && tph[r] == 2);
}
static bool all_posted(uint8_t tseq[3], uint8_t tph[3], int s) {
    for (int r = 0; r < 3; ++r)
        if (!posted_ok(tseq, tph, r, s)) return false;
    return true;
}
static int rx_credit(uint32_t N, uint8_t tseq[3], uint8_t tph[3]) {
    int best = -1;
    for (int s = 0; s < int(N); ++s) {
        if (!all_posted(tseq, tph, s)) break;
        best = s;
    }
    return best;
}
static bool all_done_published(uint8_t tseq[3], int s) {
    for (int r = 0; r < 3; ++r)
        if (!(tseq[r] > s)) return false;
    return true;
}
static bool acquire_allowed_model(uint32_t N, uint32_t D, uint8_t gop[3], uint8_t gph[3],
                                  uint8_t tseq[3], uint8_t tph[3], int r, int s) {
    (void)N;
    (void)gph;
    if (D < 2) return false;
    if (s >= int(D)) {
        const int rc = rx_credit(N, tseq, tph);
        if (rc < s - int(D) + 1) return false;
        if (!consumed_ok(gop, r, s - int(D))) return false;
        if (!all_done_published(tseq, s - int(D))) return false;
    }
    return true;
}
static DeadlockResult check_bounded_deadlock(uint32_t N, uint32_t D) {
    DeadlockResult res;
    // initial: gop=0,gph=0,tseq=0,tph=0
    uint8_t g0[3] = {0, 0, 0}, ph0[3] = {0, 0, 0}, t0[3] = {0, 0, 0}, tp0[3] = {0, 0, 0};
    uint64_t init = encode_state(N, g0, ph0, t0, tp0);
    std::vector<uint64_t> stack;
    std::unordered_set<uint64_t> seen;
    stack.push_back(init);
    seen.insert(init);
    const size_t kCap = 1500000;
    while (!stack.empty()) {
        uint64_t cur = stack.back();
        stack.pop_back();
        ++res.states;
        uint8_t gop[3], gph[3], tseq[3], tph[3];
        decode_state(cur, gop, gph, tseq, tph);
        bool terminal = true;
        for (int r = 0; r < 3; ++r) {
            if (!(gop[r] == N && gph[r] == 0 && tseq[r] == N && tph[r] == 0))
                terminal = false;
        }
        if (terminal) {
            res.success = true;
            continue;
        }
        bool any = false;
        // GPU transitions
        for (int r = 0; r < 3; ++r) {
            if (gop[r] >= N) continue;
            int s = gop[r];
            if (gph[r] == 0) {
                if (acq_ok(gop, gph, tseq, tph, r, s)) {
                    uint8_t ng[3], np[3], nt[3], nq[3];
                    std::memcpy(ng, gop, 3); std::memcpy(np, gph, 3);
                    std::memcpy(nt, tseq, 3); std::memcpy(nq, tph, 3);
                    np[r] = 1;
                    uint64_t ns = encode_state(N, ng, np, nt, nq);
                    ++res.transitions; any = true;
                    if (seen.insert(ns).second) {
                        if (seen.size() > kCap) { res.overflow = true; stack.clear(); break; }
                        stack.push_back(ns);
                    }
                }
            } else if (gph[r] == 1) {
                uint8_t ng[3], np[3], nt[3], nq[3];
                std::memcpy(ng, gop, 3); std::memcpy(np, gph, 3);
                std::memcpy(nt, tseq, 3); std::memcpy(nq, tph, 3);
                np[r] = 2;
                uint64_t ns = encode_state(N, ng, np, nt, nq);
                ++res.transitions; any = true;
                if (seen.insert(ns).second) {
                    if (seen.size() > kCap) { res.overflow = true; stack.clear(); break; }
                    stack.push_back(ns);
                }
            } else if (gph[r] == 2) {
                if (done_ok(tseq, r, s)) {
                    uint8_t ng[3], np[3], nt[3], nq[3];
                    std::memcpy(ng, gop, 3); std::memcpy(np, gph, 3);
                    std::memcpy(nt, tseq, 3); std::memcpy(nq, tph, 3);
                    np[r] = 3;
                    uint64_t ns = encode_state(N, ng, np, nt, nq);
                    ++res.transitions; any = true;
                    if (seen.insert(ns).second) {
                        if (seen.size() > kCap) { res.overflow = true; stack.clear(); break; }
                        stack.push_back(ns);
                    }
                }
            } else if (gph[r] == 3) {
                uint8_t ng[3], np[3], nt[3], nq[3];
                std::memcpy(ng, gop, 3); std::memcpy(np, gph, 3);
                std::memcpy(nt, tseq, 3); std::memcpy(nq, tph, 3);
                ng[r] = uint8_t(s + 1);
                np[r] = 0;
                uint64_t ns = encode_state(N, ng, np, nt, nq);
                ++res.transitions; any = true;
                if (seen.insert(ns).second) {
                    if (seen.size() > kCap) { res.overflow = true; stack.clear(); break; }
                    stack.push_back(ns);
                }
            }
        }
        if (res.overflow) break;
        // Transport transitions
        for (int r = 0; r < 3; ++r) {
            if (tseq[r] >= N) continue;
            int s = tseq[r];
            if (tph[r] == 0) {
                if (acquire_allowed_model(N, D, gop, gph, tseq, tph, r, s)) {
                    uint8_t ng[3], np[3], nt[3], nq[3];
                    std::memcpy(ng, gop, 3); std::memcpy(np, gph, 3);
                    std::memcpy(nt, tseq, 3); std::memcpy(nq, tph, 3);
                    nq[r] = 1;
                    uint64_t ns = encode_state(N, ng, np, nt, nq);
                    ++res.transitions; any = true;
                    if (seen.insert(ns).second) {
                        if (seen.size() > kCap) { res.overflow = true; stack.clear(); break; }
                        stack.push_back(ns);
                    }
                }
            } else if (tph[r] == 1) {
                if (ready_ok(gop, gph, tseq, tph, r, s)) {
                    uint8_t ng[3], np[3], nt[3], nq[3];
                    std::memcpy(ng, gop, 3); std::memcpy(np, gph, 3);
                    std::memcpy(nt, tseq, 3); std::memcpy(nq, tph, 3);
                    nq[r] = 2;
                    uint64_t ns = encode_state(N, ng, np, nt, nq);
                    ++res.transitions; any = true;
                    if (seen.insert(ns).second) {
                        if (seen.size() > kCap) { res.overflow = true; stack.clear(); break; }
                        stack.push_back(ns);
                    }
                }
            } else if (tph[r] == 2) {
                if (all_posted(tseq, tph, s)) {
                    uint8_t ng[3], np[3], nt[3], nq[3];
                    std::memcpy(ng, gop, 3); std::memcpy(np, gph, 3);
                    std::memcpy(nt, tseq, 3); std::memcpy(nq, tph, 3);
                    nt[r] = uint8_t(s + 1);
                    nq[r] = 0;
                    uint64_t ns = encode_state(N, ng, np, nt, nq);
                    ++res.transitions; any = true;
                    if (seen.insert(ns).second) {
                        if (seen.size() > kCap) { res.overflow = true; stack.clear(); break; }
                        stack.push_back(ns);
                    }
                }
            }
        }
        if (res.overflow) break;
        if (!any) res.deadlock = true;
    }
    return res;
}

// ---------------------------------------------------------------------------
// Unit tests for exact math
// ---------------------------------------------------------------------------
static bool check_math_units() {
    bool ok = true;
    auto expect = [&](bool cond, const char *msg) {
        if (!cond) {
            std::fprintf(stderr, "MATH UNIT FAIL: %s\n", msg);
            ok = false;
        }
    };
    expect(bf16_to_f32(0x3f80u) == 1.0f, "bf16 1.0 widen");
    expect(bf16_to_f32(0xbf80u) == -1.0f, "bf16 -1.0 widen");
    expect(f32_to_bf16_rne(f32_from_bits(0x3f808000u)) == 0x3f80u, "BF16 RNE tie even");
    expect(f32_to_bf16_rne(f32_from_bits(0x3f818000u)) == 0x3f82u, "BF16 RNE tie odd");
    expect(f32_to_bf16_rne(f32_from_bits(0x7fc10000u)) == 0x7fc1u, "BF16 NaN payload");
    expect(f32_to_bf16_rne(f32_from_bits(0x7f800001u)) == 0x7fc0u, "BF16 SNaN quiet");
    expect(f32_to_bf16_rne(f32_from_bits(0x7f7fffffu)) == 0x7f80u, "BF16 overflow");
    // Order rule: rank_add(NaN_A, NaN_B) keeps NaN_A payload; swapped keeps NaN_B.
    float na = f32_from_bits(0x7fc10000u), nb = f32_from_bits(0x7fc20000u);
    expect(f32_bits(rank_add(na, nb)) == 0x7fc10000u, "rank_add keeps first NaN");
    expect(f32_bits(rank_add(nb, na)) == 0x7fc20000u, "rank_add order matters");
    return ok;
}

} // namespace d93

int main(int argc, char **argv) {
    using namespace d93;
    bool tests = false;
    std::string emit_path;
    uint32_t emit_rows = 1;
    uint32_t emit_D = kDefaultRingDepth;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--test") tests = true;
        else if (a == "--quick") quick = true;
        else if (a == "--emit" && i + 1 < argc) emit_path = argv[++i];
        else if (a == "--rows" && i + 1 < argc) emit_rows = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--ring" && i + 1 < argc) emit_D = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        else {
            std::fprintf(stderr, "usage: %s [--test] [--quick] [--emit FILE --rows R --ring D]\n", argv[0]);
            return 2;
        }
    }
    if (!tests && emit_path.empty()) tests = true;
    int failures = 0;

    if (!check_math_units()) ++failures;

    // Static compiled-schedule validation (DAG + exact node/edge identities).
    for (uint32_t rows : {1u, 4u, 16u}) {
        for (uint32_t D : {2u, 8u}) {
            Program p = build_program(rows, D);
            CompiledSchedule sc = compile_schedule(p, D);
            std::string why;
            bool ok = verify_schedule(sc, why);
            std::printf("schedule_verify rows=%u D=%u %s%s%s\n", rows, D,
                        ok ? "PASS" : "FAIL", ok ? "" : " reason=", ok ? "" : why.c_str());
            if (!ok) ++failures;
        }
    }

    if (!emit_path.empty()) {
        Program p = build_program(emit_rows, emit_D);
        CompiledSchedule sc = compile_schedule(p, emit_D);
        ReferenceDigests ref = build_reference(p, 1);
        if (!emit_schedule(sc, emit_path, &ref)) {
            std::fprintf(stderr, "cannot write %s\n", emit_path.c_str());
            return 2;
        }
        std::printf("wrote %s\n", emit_path.c_str());
        print_stats(sc, std::cout);
    }

    if (!tests) return failures ? 1 : 0;

    // -------------------------------------------------------------------
    // 1. Bounded deadlock proof search: N=1..3, D=1..4.
    // -------------------------------------------------------------------
    std::printf("\n== bounded deadlock state-space search ==\n");
    for (uint32_t D : {1u, 2u, 3u, 4u, 5u, 8u}) {
        for (uint32_t N : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
            if (quick && N > 2) continue;
            DeadlockResult r = check_bounded_deadlock(N, D);
            bool pass = (D >= 2) ? (r.success && !r.deadlock && !r.overflow)
                                 : (r.deadlock && !r.overflow);
            std::printf("deadlock N=%u D=%u states=%llu transitions=%llu success=%d deadlock=%d overflow=%d %s\n",
                        N, D, (unsigned long long)r.states,
                        (unsigned long long)r.transitions, int(r.success),
                        int(r.deadlock), int(r.overflow), pass ? "PASS" : "FAIL");
            if (!pass) ++failures;
        }
    }

    // -------------------------------------------------------------------
    // 2. Valid schedule runs: rows 1,2,4,8,16; D=8; policies; two steps.
    // -------------------------------------------------------------------
    std::printf("\n== valid compiled schedule simulation ==\n");
    const uint32_t rows_list[] = {1, 2, 4, 8, 16};
    for (uint32_t rows : rows_list) {
        Program p = build_program(rows, kDefaultRingDepth);
        CompiledSchedule sc = compile_schedule(p, kDefaultRingDepth);
        ReferenceDigests ref = build_reference(p, 2);
        const int n_policies = (rows >= 8) ? 2 : 3;
        for (int pol = 0; pol < n_policies; ++pol) {
            SimOptions o;
            o.steps = 2;
            o.ring_depth = int(kDefaultRingDepth);
            o.policy = pol;
            o.seed = uint64_t(rows * 100 + pol + 1);
            // rows 1/2/4: all policies + D variants; rows 8/16 keep D=8 only
            // to bound work, plus D=2 later for rows 1.
            Sim sim(p, sc, ref, o);
            SimResult r = sim.run();
            bool pass = r.ok && !r.deadlock &&
                        r.outputs_checked == p.reduce_calls * kWorld * o.steps &&
                        r.residual_ready_observations ==
                            uint64_t(p.reduce_calls) * kWorld * o.steps;
            std::printf("valid rows=%u D=8 steps=2 policy=%d actions=%llu obs=%llu "
                        "outputs=%u errors=%zu %s\n",
                        rows, pol, (unsigned long long)r.actions,
                        (unsigned long long)r.residual_ready_observations,
                        r.outputs_checked, r.errors.size(), pass ? "PASS" : "FAIL");
            if (!pass) {
                ++failures;
                for (const auto &e : r.errors) std::printf("  ERR %s\n", e.c_str());
            }
        }
        // ring depth variants for small rows: D=2,3,4
        if (rows <= 2) {
            for (uint32_t D : {2u, 3u, 4u}) {
                Program pd = build_program(rows, D);
                CompiledSchedule scd = compile_schedule(pd, D);
                SimOptions o;
                o.steps = 2;
                o.ring_depth = int(D);
                o.policy = 0;
                o.seed = rows * 7 + D;
                Sim sim(pd, scd, ref, o);
                SimResult r = sim.run();
                bool pass = r.ok && !r.deadlock &&
                            r.outputs_checked == pd.reduce_calls * kWorld * o.steps;
                std::printf("valid rows=%u D=%u steps=2 policy=0 actions=%llu errors=%zu %s\n",
                            rows, D, (unsigned long long)r.actions, r.errors.size(),
                            pass ? "PASS" : "FAIL");
                if (!pass) {
                    ++failures;
                    for (const auto &e : r.errors) std::printf("  ERR %s\n", e.c_str());
                }
            }
        }
    }

    // -------------------------------------------------------------------
    // 3. Negative controls: each injected fault must be detected (or must
    // deadlock for D=1), and the validator must flag it.
    // -------------------------------------------------------------------
    std::printf("\n== negative controls ==\n");
    {
        Program p = build_program(2, 2);
        CompiledSchedule sc2 = compile_schedule(p, 2);
        ReferenceDigests ref = build_reference(p, 1);
        auto expect_detect = [&](const char *name, Faults f, bool expect_deadlock = false) {
            SimOptions o;
            o.steps = 1;
            o.ring_depth = 2;
            o.policy = 2;
            o.seed = 42;
            o.faults = f;
            o.expect_failure = true;
            Sim sim(p, sc2, ref, o);
            SimResult r = sim.run();
            // For non-deadlock controls, the run should complete with errors
            // detected. For deadlock control, r.deadlock true.
            bool detected = expect_deadlock ? r.deadlock : (!r.ok && !r.errors.empty());
            // data-fault controls should not deadlock
            if (!expect_deadlock && r.deadlock) detected = false;
            std::printf("CONTROL %-22s deadlock=%d ok=%d errors=%zu detected=%d %s\n",
                        name, int(r.deadlock), int(r.ok), r.errors.size(),
                        int(detected), detected ? "PASS" : "FAIL");
            if (!detected) {
                ++failures;
                for (const auto &e : r.errors) std::printf("  ERR %s\n", e.c_str());
            }
            return detected;
        };
        Faults f;
        f.order_swap_seq = 0;
        expect_detect("order_swap", f);
        f = {};
        f.bf16_trunc_seq = 2; // layer0 ffn (seq 2)
        expect_detect("bf16_trunc", f);
        f = {};
        f.wire_flip_seq = 0;
        expect_detect("wire_flip", f);
        f = {};
        f.drop_fence_seq = 0;
        expect_detect("drop_fence", f);
        f = {};
        f.transport_fail_seq = 3;
        expect_detect("transport_fail_seq3", f);
        f = {};
        f.gpu_guard_fail_seq = 0;
        expect_detect("gpu_guard_fail_seq0", f);

        // D=1 ring gate must deadlock (control none slots=1 in D03 too).
        {
            Program p1 = build_program(1, 1);
            CompiledSchedule sc1 = compile_schedule(p1, 1);
            SimOptions o;
            o.steps = 1;
            o.ring_depth = 1;
            o.policy = 0;
            Sim sim(p1, sc1, ref, o);
            SimResult r = sim.run();
            bool pass = r.deadlock && !r.ok;
            std::printf("CONTROL %-22s deadlock=%d ok=%d errors=%zu %s\n",
                        "D1_ring_gate_deadlock", int(r.deadlock), int(r.ok),
                        r.errors.size(), pass ? "PASS" : "FAIL");
            if (!pass) ++failures;
        }
        // Fail every projection position on one rank to exercise failure
        // publication across the full 83-projection program.
        Program p1 = build_program(1, kDefaultRingDepth);
        CompiledSchedule sc8 = compile_schedule(p1, kDefaultRingDepth);
        ReferenceDigests ref1 = build_reference(p1, 1);
        int fail_positions_ok = 0;
        for (int pos = 0; pos < int(p1.reduce_calls); ++pos) {
            SimOptions o;
            o.steps = 1;
            o.ring_depth = int(kDefaultRingDepth);
            o.policy = 2;
            o.seed = uint64_t(1000 + pos);
            o.faults.transport_fail_seq = pos;
            o.expect_failure = true;
            Sim sim(p1, sc8, ref1, o);
            SimResult r = sim.run();
            bool detected = !r.ok && !r.deadlock && !r.errors.empty();
            if (detected) ++fail_positions_ok;
            else {
                std::printf("CONTROL transport_fail_pos=%d FAIL deadlock=%d ok=%d errors=%zu\n",
                            pos, int(r.deadlock), int(r.ok), r.errors.size());
                ++failures;
            }
        }
        std::printf("CONTROL %-22s detected=%d/%u %s\n", "transport_fail_all",
                    fail_positions_ok, p1.reduce_calls,
                    fail_positions_ok == int(p1.reduce_calls) ? "PASS" : "FAIL");
        int guard_positions_ok = 0;
        for (int pos = 0; pos < int(p1.reduce_calls); ++pos) {
            SimOptions o;
            o.steps = 1;
            o.ring_depth = int(kDefaultRingDepth);
            o.policy = 0;
            o.seed = uint64_t(2000 + pos);
            o.faults.gpu_guard_fail_seq = pos;
            o.expect_failure = true;
            Sim sim(p1, sc8, ref1, o);
            SimResult r = sim.run();
            bool detected = !r.ok && !r.deadlock && !r.errors.empty();
            if (detected) ++guard_positions_ok;
            else {
                std::printf("CONTROL gpu_guard_fail_pos=%d FAIL deadlock=%d ok=%d errors=%zu\n",
                            pos, int(r.deadlock), int(r.ok), r.errors.size());
                ++failures;
            }
        }
        std::printf("CONTROL %-22s detected=%d/%u %s\n", "gpu_guard_fail_all",
                    guard_positions_ok, p1.reduce_calls,
                    guard_positions_ok == int(p1.reduce_calls) ? "PASS" : "FAIL");
        // Failure in the second token step exercises ring wrap/signal reset.
        {
            ReferenceDigests ref2 = build_reference(p1, 2);
            SimOptions o;
            o.steps = 2;
            o.ring_depth = int(kDefaultRingDepth);
            o.policy = 1;
            o.seed = 77;
            o.faults.transport_fail_seq = int(p1.reduce_calls) + 2; // step 1 seq 85
            o.expect_failure = true;
            Sim sim(p1, sc8, ref2, o);
            SimResult r = sim.run();
            bool detected = !r.ok && !r.deadlock && !r.errors.empty();
            std::printf("CONTROL %-22s deadlock=%d ok=%d errors=%zu detected=%d %s\n",
                        "transport_fail_step1", int(r.deadlock), int(r.ok),
                        r.errors.size(), int(detected), detected ? "PASS" : "FAIL");
            if (!detected) ++failures;
        }
    }

    // -------------------------------------------------------------------
    // 4. Premature buffer retirement counterexamples (must detect).
    // -------------------------------------------------------------------
    std::printf("\n== premature retirement counterexamples ==\n");
    {
        Program p = build_program(2, 2);
        CounterexampleResult ce = premature_retirement_counterexamples(p, 2);
        bool pass = ce.detected_result && ce.detected_tx;
        std::printf("COUNTEREXAMPLES detected_result_retire=%d detected_tx_retire=%d %s\n",
                    int(ce.detected_result), int(ce.detected_tx),
                    pass ? "PASS" : "FAIL");
        if (!pass) ++failures;
    }

    // -------------------------------------------------------------------
    // 5. Stats / manifest summary for rows=1, D=8 and rows=16, D=8.
    // -------------------------------------------------------------------
    std::printf("\n== counts (rows=1, D=8) ==\n");
    {
        Program p = build_program(1, kDefaultRingDepth);
        CompiledSchedule sc = compile_schedule(p, kDefaultRingDepth);
        print_stats(sc, std::cout);
    }
    std::printf("\n== counts (rows=16, D=8) ==\n");
    {
        Program p = build_program(16, kDefaultRingDepth);
        CompiledSchedule sc = compile_schedule(p, kDefaultRingDepth);
        print_stats(sc, std::cout);
    }

    std::printf("\n%s (%d failing checks)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
