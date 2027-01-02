// work/y10/test/test_y10.cpp
// Source-bound CPU differential for Y10: Pass-1 ships and merges only rows at
// depth < max_count. The staging block, the AllGather call and
// dspine2_merge_topk are extracted verbatim from the engine source by
// extract.py, so this test cannot drift from what would ship.
#include "y10_extracted.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace y10shim {
StageTrace g_trace{};
}

namespace {

constexpr uint32_t kBlock = y10shim::kDspine2Block;
constexpr uint32_t kVocab = 129280u;
constexpr uint32_t kPoisonId = 0xDEADBEEFu;
constexpr uint32_t kPoisonValBits = 0x7FC0DEADu;
constexpr uint32_t kGuardId = 0xC0FFEE11u;
constexpr uint32_t kGuardValBits = 0x7FC0BEEFu;
constexpr uint32_t kStagePad = 0x5Au;

uint64_t g_checks = 0;
uint64_t g_fails = 0;

void check(bool ok, const char *what, const char *detail) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        if (g_fails <= 40) std::printf("FAIL [%s] %s\n", what, detail);
    }
}

uint64_t sm64(uint64_t &s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
float u2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Per-row candidate generator. Flavor 4 is a fully invalid row, flavor 5 forces
// the >= 2^31 fallback path, flavor 6 keeps <= 8 valid entries (n_valid <= 64).
void fill_row(uint32_t *ids, float *vals, uint32_t k, uint64_t &seed, int flavor) {
    static const uint32_t kZeros[6] = {0x00000000u, 0x80000000u, 0x00000001u,
                                       0x80000001u, 0x3f800000u, 0xbf800000u};
    for (uint32_t i = 0; i < k; ++i) {
        const uint64_t r = sm64(seed);
        uint32_t id = uint32_t(r % kVocab);
        float v = (float(int32_t((r >> 20) % 8001u)) - 4000.f) / 1000.f;
        switch (flavor) {
        case 1: v = float(int32_t((r >> 20) % 8u)); break;
        case 2: v = u2f(kZeros[(r >> 20) % 6u]); break;
        case 3:
            if ((r >> 20) % 3u == 0u) id = UINT32_MAX;
            if ((r >> 20) % 5u == 1u) v = u2f(0x7f800000u);
            if ((r >> 20) % 5u == 2u) v = u2f(0x7fc00000u);
            break;
        case 4: id = UINT32_MAX; v = -INFINITY; break;
        case 5: id = 0x80000000u + uint32_t((r >> 20) % 1024u); v = float(int32_t((r >> 20) % 17u)); break;
        case 6: if (i >= 8u) { id = UINT32_MAX; v = -INFINITY; } break;
        default: break;
        }
        if (id == kPoisonId) id = 0u;
        ids[i] = id;
        vals[i] = v;
    }
}

struct Case {
    uint32_t bs;
    uint32_t counts[16];
    uint32_t k;
    bool ordered;
    uint64_t seed;
    const char *name;
};

struct Result {
    uint64_t live_row_mismatch = 0;
    uint64_t dead_row_written = 0;
    uint64_t guard_written = 0;
    uint64_t stage_mismatch = 0;
    uint64_t trace_errors = 0;
    uint64_t call_errors = 0;
    bool ok() const {
        return !live_row_mismatch && !dead_row_written && !guard_written && !stage_mismatch &&
               !trace_errors && !call_errors;
    }
};

struct RefOut {
    std::vector<uint32_t> ids;
    std::vector<float> vals;
    uint32_t max_count = 0;
    uint32_t rows = 0;
    size_t p1_n = 0;
    std::vector<std::vector<uint8_t>> stage;
    std::vector<std::vector<uint32_t>> dev_ids;
    std::vector<std::vector<float>> dev_vals;
};

// Runs the reference (unpatched) staging + AllGather call + merge for the case.
RefOut build_reference(const Case &c) {
    RefOut o;
    const uint32_t bs = c.bs;
    const uint32_t rows = bs * kBlock;
    const uint32_t k = c.k;
    o.rows = rows;
    o.p1_n = size_t(rows) * k;
    for (uint32_t b = 0; b < bs; ++b) o.max_count = std::max(o.max_count, c.counts[b]);

    o.dev_ids.assign(3, std::vector<uint32_t>(o.p1_n));
    o.dev_vals.assign(3, std::vector<float>(o.p1_n));
    uint64_t seed = c.seed;
    for (uint32_t r = 0; r < 3; ++r)
        for (uint32_t row = 0; row < rows; ++row) {
            int flavor = int(sm64(seed) % 7u);
            if (flavor == 4 && (sm64(seed) % 4u)) flavor = 0;
            fill_row(&o.dev_ids[r][size_t(row) * k], &o.dev_vals[r][size_t(row) * k], k, seed,
                     flavor);
        }

    const size_t stage_bytes = o.p1_n * 8u;
    o.stage.assign(3, std::vector<uint8_t>(stage_bytes, kStagePad));
    std::vector<uint32_t> rids(3 * o.p1_n);
    std::vector<float> rvals(3 * o.p1_n);
    for (uint32_t r = 0; r < 3; ++r) {
        y10shim::Engine e;
        e.dspine2_pkt_local_pin = o.stage[r].data();
        e.dspine2_cand_ids = o.dev_ids[r].data();
        e.dspine2_cand_vals = o.dev_vals[r].data();
        y10shim::g_trace = y10shim::StageTrace{};
        y10shim::refimpl::call_rec() = y10shim::CallRec{};
        const auto st = y10shim::refimpl::p1_stage(e, bs, rows, o.max_count, k);
        if (st != y10shim::HM_ENGINE_OK) std::printf("ref stage returned %d\n", int(st));
        std::memcpy(&rids[size_t(r) * o.p1_n], o.stage[r].data(), o.p1_n * sizeof(uint32_t));
        std::memcpy(&rvals[size_t(r) * o.p1_n], o.stage[r].data() + o.p1_n * sizeof(uint32_t),
                    o.p1_n * sizeof(float));
    }
    const size_t guard = o.p1_n + size_t(kBlock) * k;
    o.ids.assign(guard, kPoisonId);
    o.vals.assign(guard, u2f(kPoisonValBits));
    y10shim::refimpl::merge(rids.data(), rvals.data(), rows, k, k, o.ids.data(), o.vals.data(),
                            c.ordered, 0u, 0u);
    return o;
}

// Runs the patched staging, checks the produced packet and descriptor, then
// merges with the arguments the patched source actually passed.
Result run_patched(const Case &c, const RefOut &ref) {
    Result res;
    const uint32_t bs = c.bs;
    const uint32_t rows = ref.rows;
    const uint32_t k = c.k;
    const uint32_t max_count = ref.max_count;
    const size_t p1_n = ref.p1_n;
    const bool trim = max_count && max_count < kBlock;
    const uint32_t live_rows_exp = trim ? bs * max_count : rows;
    const size_t live_n_exp = size_t(live_rows_exp) * k;
    const size_t stage_bytes = p1_n * 8u;

    std::vector<std::vector<uint8_t>> stage(3, std::vector<uint8_t>(stage_bytes, kStagePad));
    std::vector<uint32_t> rids(3 * live_n_exp);
    std::vector<float> rvals(3 * live_n_exp);
    std::vector<uint8_t> exp(stage_bytes);

    for (uint32_t r = 0; r < 3; ++r) {
        y10shim::Engine e;
        e.dspine2_pkt_local_pin = stage[r].data();
        e.dspine2_cand_ids = ref.dev_ids[r].data();
        e.dspine2_cand_vals = ref.dev_vals[r].data();
        y10shim::g_trace = y10shim::StageTrace{};
        y10shim::newimpl::call_rec() = y10shim::CallRec{};
        const auto st = y10shim::newimpl::p1_stage(e, bs, rows, max_count, k);
        if (st != y10shim::HM_ENGINE_OK) ++res.trace_errors;

        const y10shim::StageTrace &t = y10shim::g_trace;
        if (t.sync_calls != 1 || t.sync_count != unsigned(p1_n)) ++res.trace_errors;
        if (t.memcpy_calls + t.memcpy2d_calls != 2) ++res.trace_errors;
        if (t.d2h_bytes != live_n_exp * 8u) ++res.trace_errors;
        if (trim) {
            if (t.memcpy2d_calls != 2 || t.memcpy_calls != 0) ++res.trace_errors;
            if (t.last_width != live_n_exp / bs * 4u || t.last_dpitch != t.last_width ||
                t.last_spitch != size_t(kBlock) * k * 4u || t.last_height != bs)
                ++res.trace_errors;
        } else {
            if (t.memcpy2d_calls != 0 || t.memcpy_calls != 2) ++res.trace_errors;
        }

        std::fill(exp.begin(), exp.end(), uint8_t(kStagePad));
        const uint32_t per_group = trim ? max_count : kBlock;
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 0; j < per_group; ++j) {
                const size_t srow = (size_t(b) * kBlock + j) * k;
                const size_t drow = (size_t(b) * per_group + j) * k;
                std::memcpy(exp.data() + drow * 4u, &ref.dev_ids[r][srow], size_t(k) * 4u);
                std::memcpy(exp.data() + live_n_exp * 4u + drow * 4u, &ref.dev_vals[r][srow],
                            size_t(k) * 4u);
            }
        if (std::memcmp(exp.data(), stage[r].data(), stage_bytes) != 0) ++res.stage_mismatch;

        std::memcpy(&rids[size_t(r) * live_n_exp], stage[r].data(), live_n_exp * sizeof(uint32_t));
        std::memcpy(&rvals[size_t(r) * live_n_exp], stage[r].data() + live_n_exp * sizeof(uint32_t),
                    live_n_exp * sizeof(float));
    }

    const y10shim::CallRec &cr = y10shim::newimpl::call_rec();
    if (!cr.called || cr.rows != live_rows_exp || cr.k != k || cr.ordered != false ||
        cr.already_synced != true || cr.period != (trim ? max_count : 0u) ||
        cr.gap != (trim ? kBlock - max_count : 0u))
        ++res.call_errors;

    const size_t out_n = p1_n;
    const size_t guard = out_n + size_t(kBlock) * k;
    std::vector<uint32_t> ids(guard, kPoisonId);
    std::vector<float> vals(guard, u2f(kPoisonValBits));
    for (size_t i = out_n; i < guard; ++i) {
        ids[i] = kGuardId;
        vals[i] = u2f(kGuardValBits);
    }
    y10shim::newimpl::merge(rids.data(), rvals.data(), cr.rows, k, k, ids.data(), vals.data(),
                            c.ordered, cr.period, cr.gap);

    for (uint32_t b = 0; b < bs; ++b)
        for (uint32_t j = 0; j < kBlock; ++j) {
            const size_t row = size_t(b) * kBlock + j;
            const size_t base = row * k;
            if (j < max_count) {
                if (std::memcmp(&ids[base], &ref.ids[base], size_t(k) * 4u) != 0 ||
                    std::memcmp(&vals[base], &ref.vals[base], size_t(k) * 4u) != 0)
                    ++res.live_row_mismatch;
            } else {
                for (uint32_t i = 0; i < k; ++i)
                    if (ids[base + i] != kPoisonId || f2u(vals[base + i]) != kPoisonValBits) {
                        ++res.dead_row_written;
                        break;
                    }
            }
        }
    for (size_t i = out_n; i < guard; ++i)
        if (ids[i] != kGuardId || f2u(vals[i]) != kGuardValBits) ++res.guard_written;
    return res;
}

// Negative control: merge the patched packet with a deliberately wrong argument
// or a deliberately wrong packet, and require the differential to notice.
Result run_mutated(const Case &c, const RefOut &ref, int mutation) {
    Result res;
    const uint32_t bs = c.bs;
    const uint32_t k = c.k;
    const uint32_t max_count = ref.max_count;
    const size_t p1_n = ref.p1_n;
    const bool trim = max_count && max_count < kBlock;
    const uint32_t per_group = trim ? max_count : kBlock;
    uint32_t live_rows = trim ? bs * max_count : ref.rows;
    uint32_t period = trim ? max_count : 0u;
    uint32_t gap = trim ? kBlock - max_count : 0u;
    const uint32_t src_pitch_groups = kBlock;

    switch (mutation) {
    case 1: period = 0u; break;
    case 2: gap = kBlock; break;
    case 3: gap = 0u; break;
    case 4: if (live_rows) --live_rows; break;
    // Old call arguments against the new packed packet: a half-revert or a mixed
    // revision that skipped the preflight bit. Identity mapping keeps it in bounds.
    case 5: live_rows = ref.rows; period = 0u; gap = 0u; break;
    default: break;
    }

    const size_t live_n = size_t(live_rows) * k;
    std::vector<uint32_t> rids(3 * live_n);
    std::vector<float> rvals(3 * live_n);
    for (uint32_t r = 0; r < 3; ++r)
        for (uint32_t b = 0; b < bs; ++b)
            for (uint32_t j = 0; j < per_group; ++j) {
                const size_t srow = (size_t(b) * src_pitch_groups + j) * k;
                const size_t drow = (size_t(b) * per_group + j) * k;
                if (drow + k > live_n) continue;
                std::memcpy(&rids[size_t(r) * live_n + drow], &ref.dev_ids[r][srow], size_t(k) * 4u);
                std::memcpy(&rvals[size_t(r) * live_n + drow], &ref.dev_vals[r][srow],
                            size_t(k) * 4u);
            }

    const size_t out_n = p1_n;
    const size_t guard = 3u * out_n + size_t(kBlock) * k;
    std::vector<uint32_t> ids(guard, kPoisonId);
    std::vector<float> vals(guard, u2f(kPoisonValBits));
    for (size_t i = out_n; i < guard; ++i) {
        ids[i] = kGuardId;
        vals[i] = u2f(kGuardValBits);
    }
    y10shim::newimpl::merge(rids.data(), rvals.data(), live_rows, k, k, ids.data(), vals.data(),
                            c.ordered, period, gap);

    for (uint32_t b = 0; b < bs; ++b)
        for (uint32_t j = 0; j < kBlock; ++j) {
            const size_t base = (size_t(b) * kBlock + j) * k;
            if (j < max_count) {
                if (std::memcmp(&ids[base], &ref.ids[base], size_t(k) * 4u) != 0 ||
                    std::memcmp(&vals[base], &ref.vals[base], size_t(k) * 4u) != 0)
                    ++res.live_row_mismatch;
            } else {
                for (uint32_t i = 0; i < k; ++i)
                    if (ids[base + i] != kPoisonId || f2u(vals[base + i]) != kPoisonValBits) {
                        ++res.dead_row_written;
                        break;
                    }
            }
        }
    for (size_t i = out_n; i < guard; ++i)
        if (ids[i] != kGuardId || f2u(vals[i]) != kGuardValBits) ++res.guard_written;
    return res;
}

// ---------------------------------------------------------------- read closure
struct ReadStats {
    uint64_t reads = 0;
    uint32_t max_depth = 0;
    uint64_t violations = 0;
    uint32_t max_count = 0;
};

void read_row(ReadStats &s, uint32_t b, uint32_t j) {
    (void)b;
    ++s.reads;
    if (j > s.max_depth) s.max_depth = j;
    if (j >= s.max_count) ++s.violations;
}

// Transcription of every Pass-1 consumer of dspine2_merged_{ids,vals}_pin:
// slot-0 selection, sampled prefix stopping and tail candidate packing.
void model_consumers(ReadStats &s, uint32_t bs, const uint32_t *counts, const uint32_t *target_k,
                     bool sampled, double min_cum_prob, uint64_t &seed) {
    for (uint32_t b = 0; b < bs; ++b) read_row(s, b, 0u);
    if (sampled && min_cum_prob > 0.0) {
        for (uint32_t b = 0; b < bs; ++b) {
            double cum = 1.0;
            for (uint32_t j = 0; j < counts[b]; ++j) {
                read_row(s, b, j);
                cum *= 0.05 + double(sm64(seed) % 1000u) / 1000.0 * 0.95;
                if (cum < min_cum_prob) break;
            }
        }
    }
    uint32_t eff = 0;
    for (uint32_t b = 0; b < bs; ++b) eff = std::max(eff, target_k[b]);
    for (uint32_t j = 1; j < eff; ++j)
        for (uint32_t b = 0; b < bs; ++b) read_row(s, b, j);
}

} // namespace

int main(int argc, char **argv) {
    const bool quick = (argc > 1 && std::strcmp(argv[1], "--quick") == 0);
    uint64_t seed = 0x5eed1234abcdULL;

    // ---- exhaustive-ish shape sweep -----------------------------------------
    uint64_t cases = 0, exact = 0;
    uint64_t bytes_ref = 0, bytes_new = 0;
    const uint32_t ks[] = {8u, 16u, 64u, 128u};
    for (uint32_t k : ks) {
        for (uint32_t bs = 1; bs <= 16; ++bs) {
            for (uint32_t variant = 0; variant < (quick ? 4u : 12u); ++variant) {
                Case c{};
                c.bs = bs;
                c.k = k;
                c.ordered = (variant % 3u) == 2u;
                c.seed = seed;
                seed = sm64(seed);
                for (uint32_t b = 0; b < bs; ++b) {
                    if (variant == 0) c.counts[b] = 1u;
                    else if (variant == 1) c.counts[b] = kBlock;
                    else if (variant == 2) c.counts[b] = 1u + uint32_t(sm64(seed) % kBlock);
                    else c.counts[b] = 1u + uint32_t(sm64(seed) % kBlock);
                    seed = sm64(seed);
                }
                const RefOut ref = build_reference(c);
                const Result r = run_patched(c, ref);
                ++cases;
                if (r.ok()) ++exact;
                char detail[160];
                std::snprintf(detail, sizeof(detail), "k=%u bs=%u max_count=%u", k, bs,
                              ref.max_count);
                check(r.ok(), "shape sweep", detail);
                bytes_ref += ref.p1_n * 8u;
                bytes_new += size_t(ref.max_count && ref.max_count < kBlock
                                        ? bs * ref.max_count
                                        : ref.rows) * k * 8u;
            }
        }
    }

    // ---- full-size k = 1024 -------------------------------------------------
    for (uint32_t bs : {1u, 2u, 4u, 8u, 16u}) {
        for (uint32_t mc : {1u, 4u, 8u}) {
            Case c{};
            c.bs = bs;
            c.k = 1024u;
            c.ordered = false;
            c.seed = seed;
            seed = sm64(seed);
            for (uint32_t b = 0; b < bs; ++b) c.counts[b] = mc;
            const RefOut ref = build_reference(c);
            const Result r = run_patched(c, ref);
            ++cases;
            if (r.ok()) ++exact;
            char detail[160];
            std::snprintf(detail, sizeof(detail), "k=1024 bs=%u max_count=%u", bs, mc);
            check(r.ok(), "full-size", detail);
        }
    }

    // ---- negative controls --------------------------------------------------
    // At bs == 1 the packed layout and the output layout coincide, so the row-mapping
    // mutations are provably no-ops there; the controls are only discriminating for bs >= 2.
    uint64_t nc_detected = 0, nc_total = 0;
    for (uint32_t bs : {2u, 3u, 8u, 16u}) {
        for (uint32_t mc : {1u, 2u, 4u, 7u}) {
            Case c{};
            c.bs = bs;
            c.k = 32u;
            c.ordered = false;
            c.seed = seed;
            seed = sm64(seed);
            for (uint32_t b = 0; b < bs; ++b) c.counts[b] = mc;
            const RefOut ref = build_reference(c);
            for (int m = 1; m <= 5; ++m) {
                const Result r = run_mutated(c, ref, m);
                ++nc_total;
                const bool detected = !r.ok();
                if (detected) ++nc_detected;
                char detail[160];
                std::snprintf(detail, sizeof(detail), "mutation=%d bs=%u max_count=%u", m, bs, mc);
                check(detected, "negative control must fail", detail);
            }
        }
    }

    // ---- read closure -------------------------------------------------------
    uint64_t read_cases = 0, read_violations = 0, reads = 0;
    uint32_t worst_depth = 0;
    for (uint32_t bs = 1; bs <= 16; ++bs) {
        for (uint32_t variant = 0; variant < (quick ? 8u : 40u); ++variant) {
            uint32_t counts[16], target_k[16];
            uint32_t max_count = 0;
            for (uint32_t b = 0; b < bs; ++b) {
                counts[b] = 1u + uint32_t(sm64(seed) % kBlock);
                if (variant == 0) counts[b] = kBlock;
                if (variant == 1) counts[b] = 1u;
                max_count = std::max(max_count, counts[b]);
                target_k[b] = 1u + uint32_t(sm64(seed) % counts[b]);
                if (variant == 2) target_k[b] = counts[b];
                seed = sm64(seed);
            }
            for (int sampled = 0; sampled < 2; ++sampled)
                for (double mcp : {0.0, 0.3, 0.9}) {
                    ReadStats s{};
                    s.max_count = max_count;
                    model_consumers(s, bs, counts, target_k, sampled != 0, mcp, seed);
                    ++read_cases;
                    read_violations += s.violations;
                    reads += s.reads;
                    worst_depth = std::max(worst_depth, s.max_depth);
                    char detail[160];
                    std::snprintf(detail, sizeof(detail), "bs=%u max_count=%u sampled=%d mcp=%.1f",
                                  bs, max_count, sampled, mcp);
                    check(s.violations == 0, "read closure", detail);
                }
        }
    }
    {
        // Negative control: a consumer that reads depth max_count must be caught.
        ReadStats s{};
        s.max_count = 4u;
        read_row(s, 0u, 4u);
        check(s.violations == 1, "read-closure negative control", "depth == max_count must trip");
    }
    {
        // Negative control for the load-bearing assumption eff_max_count <= max_count:
        // a target_k larger than count[b] must be caught by the same closure check.
        ReadStats s{};
        s.max_count = 3u;
        const uint32_t counts[2] = {3u, 2u};
        const uint32_t target_k[2] = {4u, 2u};
        model_consumers(s, 2u, counts, target_k, false, 0.0, seed);
        check(s.violations > 0, "eff_max_count > max_count must be caught",
              "target_k[b] > count[b]");
    }

    std::printf("cases=%llu exact=%llu\n", (unsigned long long)cases,
                (unsigned long long)exact);
    std::printf("negative_controls=%llu detected=%llu\n", (unsigned long long)nc_total,
                (unsigned long long)nc_detected);
    std::printf("read_closure cases=%llu reads=%llu worst_depth=%u violations=%llu\n",
                (unsigned long long)read_cases, (unsigned long long)reads, worst_depth,
                (unsigned long long)read_violations);
    std::printf("staged_bytes reference=%llu patched=%llu ratio=%.4f\n",
                (unsigned long long)bytes_ref, (unsigned long long)bytes_new,
                bytes_ref ? double(bytes_new) / double(bytes_ref) : 0.0);
    std::printf("checks=%llu fails=%llu\n", (unsigned long long)g_checks,
                (unsigned long long)g_fails);
    return g_fails ? 1 : 0;
}
