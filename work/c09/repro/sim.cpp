// CPU stub harness for the HaloMesh dist-index path (one variant per binary).
// Exercises the VERBATIM extracted production text of index_queries_dist,
// YocoPlan::YocoPlan, YocoPlan::late_dead, stamp_frame_status, validate_block_list,
// pack_frame, validate_chunk_frames, chunk_count and build_chunk_plan.
// No HIP, no device, no network, no listening socket.
#include "sim.hpp"
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>

hm_engine_status_t run_variant(Engine &, unsigned, unsigned, unsigned, unsigned, unsigned,
                               unsigned, unsigned, bool, unsigned, const AttentionBatch *,
                               unsigned, const void *);
void *make_plan_variant(const StepPlan &, unsigned, unsigned, bool);
bool late_dead_variant(const void *, unsigned, unsigned);
size_t kHostScratchWords_variant();
uint32_t kPad_variant();
uint32_t boundary_variant(uint32_t, uint32_t);

// ---------------------------------------------------------------- stream model
struct Op {
    bool two_d = false;
    void *dst = nullptr;
    const void *src = nullptr;
    size_t n = 0, dpitch = 0, spitch = 0, width = 0, height = 0;
    hipMemcpyKind kind = hipMemcpyDefault;
    uint64_t src_hash = 0, dst_hash = 0;
    bool src_host = false, dst_host = false;
    const char *what = "";
};
struct Stream {
    std::vector<Op> pending;
    bool deferred = true;
    uint64_t syncs = 0, ops1 = 0, ops2 = 0;
    uint64_t d2h_bytes = 0, h2d_bytes = 0, d2d_bytes = 0;
    std::vector<std::string> hazards;
};
struct Region { uintptr_t lo, hi; bool host; };
static std::vector<Region> g_regions;

static bool is_host(const void *p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (const auto &r : g_regions)
        if (a >= r.lo && a < r.hi) return r.host;
    return false;
}
static uint64_t fnv(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static void mix(uint64_t &h, uint64_t v) { h ^= v; h *= 1099511628211ull; }
static uint64_t hash_op_src(const Op &o) {
    if (!o.two_d) return fnv(static_cast<const uint8_t *>(o.src), o.n);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < o.height; ++i)
        mix(h, fnv(static_cast<const uint8_t *>(o.src) + i * o.spitch, o.width));
    return h;
}
static uint64_t hash_op_dst(const Op &o) {
    if (!o.two_d) return fnv(static_cast<uint8_t *>(o.dst), o.n);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < o.height; ++i)
        mix(h, fnv(static_cast<uint8_t *>(o.dst) + i * o.dpitch, o.width));
    return h;
}
static void exec_op(const Op &o) {
    if (!o.two_d) { std::memcpy(o.dst, o.src, o.n); return; }
    for (size_t i = 0; i < o.height; ++i)
        std::memcpy(static_cast<uint8_t *>(o.dst) + i * o.dpitch,
                    static_cast<const uint8_t *>(o.src) + i * o.spitch, o.width);
}
static void drain(Stream *s) {
    for (auto &o : s->pending) {
        if (o.src_host && hash_op_src(o) != o.src_hash)
            s->hazards.push_back(std::string("in-flight source overwritten by host: ") + o.what);
        if (o.dst_host && hash_op_dst(o) != o.dst_hash)
            s->hazards.push_back(std::string("in-flight destination overwritten by host: ") + o.what);
        exec_op(o);
    }
    s->pending.clear();
}
static hipError_t push(Stream *s, Op o) {
    o.src_host = is_host(o.src);
    o.dst_host = is_host(o.dst);
    o.src_hash = hash_op_src(o);
    o.dst_hash = hash_op_dst(o);
    const size_t bytes = o.two_d ? o.width * o.height : o.n;
    if (o.kind == hipMemcpyDeviceToHost) s->d2h_bytes += bytes;
    else if (o.kind == hipMemcpyHostToDevice) s->h2d_bytes += bytes;
    else if (o.kind == hipMemcpyDeviceToDevice) s->d2d_bytes += bytes;
    if (o.two_d) ++s->ops2; else ++s->ops1;
    s->pending.push_back(o);
    if (!s->deferred) drain(s);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t n, hipMemcpyKind k, hipStream_t st) {
    Op o; o.dst = dst; o.src = src; o.n = n; o.kind = k; o.what = "1D";
    return push(static_cast<Stream *>(st), o);
}
hipError_t hipMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                            size_t width, size_t height, hipMemcpyKind k, hipStream_t st) {
    Op o; o.two_d = true; o.dst = dst; o.src = src; o.dpitch = dpitch; o.spitch = spitch;
    o.width = width; o.height = height; o.kind = k; o.what = "2D";
    return push(static_cast<Stream *>(st), o);
}
hipError_t hipStreamSynchronize(hipStream_t st) {
    Stream *s = static_cast<Stream *>(st);
    ++s->syncs;
    drain(s);
    return hipSuccess;
}

// ---------------------------------------------------------------- world
// Every injected error in this spec set is detected AFTER an allgather, so all
// three ranks always perform the same number of barrier phases. No abort path is
// used: aborting on a non-OK return made the other ranks' outcomes race-dependent
// and hid real differences. A 20 s timeout turns a genuine deadlock into a
// reported hazard instead of a hang.
static bool g_deadlock = false;
struct Barrier {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0, gen = 0;
    bool wait() {
        std::unique_lock<std::mutex> lk(mu);
        const int g = gen;
        if (++arrived == 3) { arrived = 0; ++gen; cv.notify_all(); return true; }
        if (!cv.wait_for(lk, std::chrono::seconds(20), [&] { return gen != g; })) {
            g_deadlock = true;
            return false;
        }
        return true;
    }
};
struct Rank {
    Engine eng;
    std::vector<uint8_t> gather;
    std::vector<uint32_t> topk, cand, scratch;
    uint32_t dev_err = 0;
    SeqState seq;
    Stream stream;
    uint64_t wire_digest = 0;
    size_t wire_count = 0;
};
struct World {
    Rank ranks[HM_RDMA_WORLD_SIZE];
    StepPlan plan;
    std::vector<uint8_t> stage[HM_RDMA_WORLD_SIZE];
    Barrier barrier;
    void *yoco = nullptr;
};
static World *g_world = nullptr;

namespace hmrt {
hm_engine_status_t index_queries_chunk(Engine &, hm_context, unsigned, unsigned, unsigned, unsigned,
                                       unsigned, unsigned, bool, bool, unsigned,
                                       const AttentionBatch *, unsigned) {
    return HM_ENGINE_OK;  // device IDs are pre-populated by the harness
}
hm_engine_status_t allgather_index_chunk(Engine &lane, const size_t offsets[HM_RDMA_WORLD_SIZE],
                                         const size_t bytes[HM_RDMA_WORLD_SIZE],
                                         uint8_t *wire_buf) {
    World &w = *g_world;
    const unsigned me = lane.cfg.rank;
    if (!wire_buf || !lane.fabric_ok || me >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_RDMA;
    size_t total = 0;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (!bytes[r] || (offsets[r] % sizeof(uint32_t)) || (bytes[r] % sizeof(uint32_t)) ||
            offsets[r] > kGatherBytes || bytes[r] > kGatherBytes - offsets[r] ||
            bytes[r] > kGatherBytes - total)
            return HM_ENGINE_E_PROTOCOL;
        total += bytes[r];
    }
    for (unsigned a = 0; a < HM_RDMA_WORLD_SIZE; ++a)
        for (unsigned b = a + 1u; b < HM_RDMA_WORLD_SIZE; ++b)
            if (offsets[a] < offsets[b] + bytes[b] && offsets[b] < offsets[a] + bytes[a])
                return HM_ENGINE_E_PROTOCOL;
    Stream *s = static_cast<Stream *>(lane.stream);
    if (!s->pending.empty())
        s->hazards.push_back("allgather read gather_buf while device work was still pending");
    w.stage[me].assign(wire_buf + offsets[me], wire_buf + offsets[me] + bytes[me]);
    if (!w.barrier.wait()) return HM_ENGINE_E_RDMA;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (r == me) continue;
        std::memcpy(wire_buf + offsets[r], w.stage[r].data(), bytes[r]);
    }
    if (!w.barrier.wait()) return HM_ENGINE_E_RDMA;
    Rank &R = w.ranks[me];
    mix(R.wire_digest, fnv(wire_buf, total));
    mix(R.wire_digest, total);
    ++R.wire_count;
    return HM_ENGINE_OK;
}
} // namespace hmrt

// ---------------------------------------------------------------- specs
struct Spec {
    const char *name;
    bool candidates;
    unsigned cr;
    unsigned total_rows;
    bool use_yoco;
    bool yoco_dead;
    int dev_err_rank;
    uint32_t dev_err;
    int bad_page_rank;
    int corrupt_tok_rank;
    int corrupt_blk_rank;
    unsigned calls;
};
static uint32_t row_len(uint32_t row) { return 1u + (row * 37u) % 512u; }

struct Outcome {
    hm_engine_status_t ret[HM_RDMA_WORLD_SIZE]{};
    bool fatal[HM_RDMA_WORLD_SIZE]{};
    std::string err;
    uint64_t wire_digest[HM_RDMA_WORLD_SIZE]{};
    size_t wire_count[HM_RDMA_WORLD_SIZE]{};
    uint64_t topk_digest[HM_RDMA_WORLD_SIZE]{};
    uint64_t cand_digest[HM_RDMA_WORLD_SIZE]{};
    uint64_t syncs = 0, ops1 = 0, ops2 = 0, d2h = 0, h2d = 0, d2d = 0;
    std::vector<std::string> hazards;
    uint64_t digest = 0;
};

static std::string g_cap_path = "repro/stderr.cap";
static int g_cap_saved = -1, g_cap_fd = -1;
static void cap_begin() {
    std::fflush(stderr);
    g_cap_saved = ::dup(2);
    g_cap_fd = ::open(g_cap_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    ::dup2(g_cap_fd, 2);
}
static std::string cap_end() {
    std::fflush(stderr);
    ::dup2(g_cap_saved, 2);
    ::close(g_cap_saved);
    ::close(g_cap_fd);
    std::string raw;
    FILE *f = std::fopen(g_cap_path.c_str(), "rb");
    if (f) { char b[4096]; size_t n; while ((n = std::fread(b, 1, sizeof b, f)) > 0) raw.append(b, n); std::fclose(f); }
    // Each rank writes its own stderr in production, so the interleaving here is
    // not observable. Sort the lines to make the digest order-independent.
    std::vector<std::string> lines;
    size_t at = 0;
    while (at < raw.size()) {
        const size_t nl = raw.find('\n', at);
        if (nl == std::string::npos) { lines.push_back(raw.substr(at)); break; }
        lines.push_back(raw.substr(at, nl - at));
        at = nl + 1;
    }
    std::sort(lines.begin(), lines.end());
    std::string out;
    for (auto &l : lines) { out += l; out += '\n'; }
    return out;
}

static Outcome run_spec(const Spec &sp, bool deferred) {
    World w;
    g_world = &w;
    g_regions.clear();
    g_deadlock = false;
    w.plan = StepPlan{};
    w.plan.slots.resize(1);
    w.plan.slots[0].kind = 1;
    w.plan.slots[0].total_prompt_tokens = sp.yoco_dead ? 4096u : 512u;
    w.plan.slots[0].late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
    w.plan.rows.resize(sp.total_rows);
    for (unsigned i = 0; i < sp.total_rows; ++i) {
        const uint32_t len = row_len(i);
        w.plan.rows[i].abs_pos = len * sp.cr - 1u;
        w.plan.rows[i].kind = 0;
        w.plan.rows[i].flags = 0;
    }
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        Rank &R = w.ranks[r];
        R.gather.assign(hmrt::kGatherBytes, 0);
        R.scratch.assign(kHostScratchWords_variant(), 0u);
        R.topk.assign(size_t(sp.total_rows) * hmrt::kIndexTopK, kPad_variant());
        R.cand.assign(size_t(sp.total_rows) * hmrt::kCandidateBlocks, kPad_variant());
        for (unsigned i = 0; i < sp.total_rows; ++i) {
            const uint32_t len = row_len(i);
            for (uint32_t t = 0; t < len && t < 512u; ++t) R.topk[size_t(i) * 512u + t] = t;
            const uint32_t nb = (len + 7u) / 8u;
            for (uint32_t b = 0; b < nb && b < 2048u; ++b) R.cand[size_t(i) * 2048u + b] = b;
        }
        if (int(r) == sp.corrupt_tok_rank) {
            const unsigned row = boundary_variant(sp.total_rows, r);
            R.topk[size_t(row) * 512u] = 999999u;
        }
        if (int(r) == sp.corrupt_blk_rank) {
            const unsigned row = boundary_variant(sp.total_rows, r);
            R.cand[size_t(row) * 2048u] = 999999u;
        }
        R.seq.pages.assign(64, 0u);
        R.dev_err = (int(r) == sp.dev_err_rank) ? sp.dev_err : 0u;
        R.eng.owner = nullptr;
        R.eng.plan = w.plan;
        R.eng.cfg.world_size = HM_RDMA_WORLD_SIZE;
        R.eng.cfg.rank = r;
        R.eng.gather_buf = R.gather.data();
        R.eng.device_error = &R.dev_err;
        R.eng.stream = &R.stream;
        R.eng.topk_pos = R.topk.data();
        R.eng.cand_ids = R.cand.data();
        R.eng.slot_seq.assign(hmrt::kMaxSeqSlots, nullptr);
        R.eng.slot_seq[0] = &R.seq;
        R.eng.kv_page_slot_count = (int(r) == sp.bad_page_rank) ? 0u : 64u;
        R.eng.dist_idx_buf = R.scratch;
        R.eng.fabric_fatal.store(false);
        R.eng.fabric_ok = true;
        R.stream.deferred = deferred;
        g_regions.push_back({reinterpret_cast<uintptr_t>(R.gather.data()),
                             reinterpret_cast<uintptr_t>(R.gather.data()) + R.gather.size(), true});
        g_regions.push_back({reinterpret_cast<uintptr_t>(R.scratch.data()),
                             reinterpret_cast<uintptr_t>(R.scratch.data()) + R.scratch.size() * 4u, true});
        g_regions.push_back({reinterpret_cast<uintptr_t>(R.topk.data()),
                             reinterpret_cast<uintptr_t>(R.topk.data()) + R.topk.size() * 4u, false});
        g_regions.push_back({reinterpret_cast<uintptr_t>(R.cand.data()),
                             reinterpret_cast<uintptr_t>(R.cand.data()) + R.cand.size() * 4u, false});
        g_regions.push_back({reinterpret_cast<uintptr_t>(&R.dev_err),
                             reinterpret_cast<uintptr_t>(&R.dev_err) + 4u, false});
    }
    w.yoco = sp.use_yoco ? make_plan_variant(w.plan, 0u, 0u, true) : nullptr;

    Outcome out;
    cap_begin();
    std::vector<std::thread> th;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        th.emplace_back([&, r] {
            Rank &R = w.ranks[r];
            hm_engine_status_t st = HM_ENGINE_OK;
            for (unsigned c = 0; c < sp.calls && st == HM_ENGINE_OK; ++c)
                st = run_variant(R.eng, sp.candidates ? 20u : 2u, 0u, 0u, sp.total_rows,
                                 sp.total_rows * sp.cr, sp.cr, sp.total_rows * sp.cr, sp.candidates,
                                 4096u, nullptr, 0u, w.yoco);
            out.ret[r] = st;
            out.fatal[r] = R.eng.fabric_fatal.load();
        });
    }
    for (auto &t : th) t.join();
    out.err = cap_end();

    out.digest = 1469598103934665603ull;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        Rank &R = w.ranks[r];
        out.wire_digest[r] = R.wire_digest;
        out.wire_count[r] = R.wire_count;
        out.topk_digest[r] = fnv(reinterpret_cast<const uint8_t *>(R.topk.data()), R.topk.size() * 4u);
        out.cand_digest[r] = fnv(reinterpret_cast<const uint8_t *>(R.cand.data()), R.cand.size() * 4u);
        out.syncs += R.stream.syncs;
        out.ops1 += R.stream.ops1;
        out.ops2 += R.stream.ops2;
        out.d2h += R.stream.d2h_bytes;
        out.h2d += R.stream.h2d_bytes;
        out.d2d += R.stream.d2d_bytes;
        for (auto &h : R.stream.hazards) out.hazards.push_back(h);
        if (g_deadlock) out.hazards.push_back("barrier deadlock (allgather phase mismatch)");
        mix(out.digest, uint64_t(out.ret[r]));
        mix(out.digest, out.fatal[r] ? 1u : 0u);
        mix(out.digest, out.wire_digest[r]);
        mix(out.digest, out.wire_count[r]);
        mix(out.digest, out.topk_digest[r]);
        mix(out.digest, out.cand_digest[r]);
    }
    mix(out.digest, fnv(reinterpret_cast<const uint8_t *>(out.err.data()), out.err.size()));
    mix(out.digest, out.hazards.size());
    return out;
}

// The chunk index in the diagnostic line legitimately changes when c05-r2 shrinks
// the wire (fewer chunks). Normalise it so the rest of the line can be compared
// byte for byte across wire modes.
static std::string normalize_chunk(const std::string &s) {
    std::string out;
    size_t at = 0;
    while (at < s.size()) {
        const size_t p = s.find("chunk=", at);
        if (p == std::string::npos) { out.append(s, at, std::string::npos); break; }
        out.append(s, at, p + 6 - at);
        size_t q = p + 6;
        while (q < s.size() && (std::isdigit(static_cast<unsigned char>(s[q])) || s[q] == '/')) ++q;
        out.append("C/N");
        at = q;
    }
    return out;
}

static bool same_all(const Outcome &a, const Outcome &b) {
    if (a.digest != b.digest) return false;
    if (a.syncs != b.syncs || a.ops1 != b.ops1 || a.ops2 != b.ops2) return false;
    if (a.d2h != b.d2h || a.h2d != b.h2d || a.d2d != b.d2d) return false;
    return true;
}

int main(int argc, char **argv) {
    if (argc > 1) g_cap_path = argv[1];
    const std::string vname = argc > 2 ? argv[2] : "variant";
    const Spec specs[] = {
        {"half_ok",            false, 2, 601, false, false, -1, 0, -1, -1, -1, 1},
        {"half_two_calls",     false, 2, 601, false, false, -1, 0, -1, -1, -1, 2},
        {"l20_live_ok",        true,  1, 601, true,  false, -1, 0, -1, -1, -1, 1},
        {"l20_live_two_calls", true,  1, 601, true,  false, -1, 0, -1, -1, -1, 2},
        {"l20_dead_ok",        true,  1, 601, true,  true,  -1, 0, -1, -1, -1, 1},
        {"l20_dead_two_calls", true,  1, 601, true,  true,  -1, 0, -1, -1, -1, 2},
        {"l20_dead_blkviol",   true,  1, 601, true,  true,  -1, 0, -1, -1,  0, 1},
        {"l20_live_blkviol",   true,  1, 601, true,  false, -1, 0, -1, -1,  0, 1},
        {"l20_live_tokviol",   true,  1, 601, true,  false, -1, 0, -1,  1, -1, 1},
        {"l20_dead_tokviol",   true,  1, 601, true,  true,  -1, 0, -1,  1, -1, 1},
        {"half_dev_nonfinite", false, 2, 601, false, false,  0, 3, -1, -1, -1, 1},
        {"half_dev_badpage",   false, 2, 601, false, false,  0, 1, -1, -1, -1, 1},
        {"half_dev_fatal",     false, 2, 601, false, false,  0, 7, -1, -1, -1, 1},
        {"half_page_invalid",  false, 2, 601, false, false, -1, 0,  2, -1, -1, 1},
        {"l20_dead_dev_fatal", true,  1, 601, true,  true,   0, 7, -1, -1, -1, 1},
        {"l20_live_dev_fatal", true,  1, 601, true,  false,  0, 7, -1, -1, -1, 1},
    };
    const unsigned n_specs = sizeof(specs) / sizeof(specs[0]);
    int intra_fail = 0;

    for (unsigned s = 0; s < n_specs; ++s) {
        const Spec &sp = specs[s];
        const Outcome d = run_spec(sp, true);
        const Outcome i = run_spec(sp, false);
        const bool eq = same_all(d, i);
        const bool nohaz = d.hazards.empty();
        if (!eq || !nohaz) ++intra_fail;
        std::printf("SPEC %s cand=%d cr=%u rows=%u yoco=%d dead=%d calls=%u\n",
                    sp.name, int(sp.candidates), sp.cr, sp.total_rows, int(sp.use_yoco),
                    int(sp.yoco_dead), sp.calls);
        const std::string errn = normalize_chunk(d.err);
        std::string errtxt = d.err;
        for (auto &ch : errtxt) if (ch == '\n') ch = '|';
        std::printf("V %s ret=%d,%d,%d fatal=%d,%d,%d wire=%016llx,%016llx,%016llx "
                    "wn=%zu,%zu,%zu topk=%016llx,%016llx,%016llx cand=%016llx,%016llx,%016llx "
                    "err=%016llx errn=%016llx haz=%zu sync=%llu c1=%llu c2=%llu d2h=%llu "
                    "h2d=%llu d2d=%llu eq=%d nohaz=%d dig=%016llx errtxt=%s\n",
                    vname.c_str(),
                    int(d.ret[0]), int(d.ret[1]), int(d.ret[2]),
                    int(d.fatal[0]), int(d.fatal[1]), int(d.fatal[2]),
                    (unsigned long long)d.wire_digest[0], (unsigned long long)d.wire_digest[1],
                    (unsigned long long)d.wire_digest[2],
                    d.wire_count[0], d.wire_count[1], d.wire_count[2],
                    (unsigned long long)d.topk_digest[0], (unsigned long long)d.topk_digest[1],
                    (unsigned long long)d.topk_digest[2],
                    (unsigned long long)d.cand_digest[0], (unsigned long long)d.cand_digest[1],
                    (unsigned long long)d.cand_digest[2],
                    (unsigned long long)fnv(reinterpret_cast<const uint8_t *>(d.err.data()),
                                             d.err.size()),
                    (unsigned long long)fnv(reinterpret_cast<const uint8_t *>(errn.data()),
                                             errn.size()),
                    d.hazards.size(),
                    (unsigned long long)d.syncs, (unsigned long long)d.ops1,
                    (unsigned long long)d.ops2, (unsigned long long)d.d2h,
                    (unsigned long long)d.h2d, (unsigned long long)d.d2d,
                    int(eq), int(nohaz), (unsigned long long)d.digest, errtxt.c_str());
        for (auto &h : d.hazards) std::printf("HAZARD %s %s\n", sp.name, h.c_str());
    }
    std::printf("INTRA_FAIL=%d\n", intra_fail);
    return intra_fail ? 1 : 0;
}
