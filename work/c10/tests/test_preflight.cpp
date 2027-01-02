// C10 preflight identity tests.
//
// Everything under test is verbatim source: the two fabric identity functions and the
// two barrier rejection predicates are extracted line-for-line from the pinned
// engine.cpp (and from the C10 delta), and the frame planner / packer / validator is
// each variant's own dist_index.hpp. Test A re-reads the pinned files and proves the
// compiled-in text is byte-identical to them, so no reimplementation can hide here.
#include "shim.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// The C10 dist_index.hpp at global scope: the verbatim fixed preflight function
// references dist_idx::wire_identity().
#include "../src/dist_index.hpp"
#include "generated/sources.hpp"

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
        }                                                                        \
    } while (0)

std::string read_slice(const char *path, unsigned first_line, unsigned count) {
    std::ifstream in(path);
    std::string line, out;
    unsigned n = 0;
    while (std::getline(in, line)) {
        ++n;
        if (n < first_line) continue;
        if (n >= first_line + count) break;
        out += line;
        out += '\n';
    }
    return out;
}

std::string read_whole(const char *path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// The two peers of rank r, in link order.
unsigned peer_rank(unsigned r, int p) {
    unsigned other = 0;
    for (unsigned k = 0; k < 3u && p >= 0; ++k) {
        if (k == r) continue;
        if (p == 0) { other = k; break; }
        --p;
    }
    return other;
}

// ---------------------------------------------------------------------------
void test_extracts_are_verbatim() {
    std::printf("[A] compiled-in code is verbatim from the pinned sources\n");
    CHECK(kExtractCount == 44u);
    unsigned bad = 0;
    for (unsigned i = 0; i < kExtractCount; ++i) {
        const ExtractRecord &r = kExtracts[i];
        const std::string slice = read_slice(r.origin, r.first_line, r.line_count);
        if (slice != r.text) {
            ++bad;
            std::printf("  FAIL extract %s differs from %s:%u+%u\n", r.name, r.origin,
                        r.first_line, r.line_count);
        }
    }
    CHECK(bad == 0u);
    std::printf("  %u/%u extracts byte-identical to their origin slice\n", kExtractCount - bad,
                kExtractCount);
}

// ---------------------------------------------------------------------------
void test_geometry_4096() {
    std::printf("[B] 4096 rows at layer 20: full frame vs dead-wire frame\n");
    const FrameGeom full = base_geom(4096u, true);
    const FrameGeom dead = c09_geom(4096u, false);
    CHECK(full.planned && dead.planned);
    CHECK(full.rounds == 5u);
    CHECK(dead.rounds == 1u);
    CHECK(full.stride_words == 2561u);
    CHECK(dead.stride_words == 513u);
    CHECK(full.per_rank_cap == 341u);
    CHECK(dead.per_rank_cap == 1703u);
    CHECK(full.row_count[0] == 341u);
    CHECK(dead.row_count[0] == 1366u);
    CHECK(full.row_count[1] == 341u);
    CHECK(dead.row_count[1] == 1365u);
    CHECK(dead.row_count[2] == 1365u);
    CHECK(full.byte_offsets[1] != dead.byte_offsets[1]);
    CHECK(full.byte_lengths[1] != dead.byte_lengths[1]);
    CHECK(!base_honours_dead_blocks());
    CHECK(c09_honours_dead_blocks());
    CHECK(c10_honours_dead_blocks());
    // A build that cannot publish a half-stride frame ignores the request entirely.
    CHECK(base_geom(4096u, false).rounds == 5u);
    CHECK(base_geom(4096u, false).stride_words == 2561u);
    // The C10 delta changes no geometry at all.
    CHECK(c10_geom(4096u, false).rounds == dead.rounds);
    CHECK(c10_geom(4096u, false).stride_words == dead.stride_words);
    CHECK(c10_geom(4096u, true).rounds == full.rounds);
    CHECK(c10_geom(4096u, true).byte_offsets[2] == full.byte_offsets[2]);
    std::printf("  full: %u rounds, %u words/row, cap %u, chunk0 %u rows/rank\n", full.rounds,
                full.stride_words, full.per_rank_cap, full.row_count[0]);
    std::printf("  dead: %u rounds, %u words/row, cap %u, chunk0 %u rows/rank\n", dead.rounds,
                dead.stride_words, dead.per_rank_cap, dead.row_count[0]);
}

// ---------------------------------------------------------------------------
void test_prefix_silent_acceptance() {
    std::printf("[C] pre-fix: base and C09 pass an identical preflight and readiness\n");
    // Root cause: the pinned engine.cpp is byte-identical in both revisions.
    const std::string base_engine = read_whole(
        "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09/base/runtime/src/engine.cpp");
    const std::string cand_engine = read_whole(
        "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09/candidate/runtime/src/engine.cpp");
    CHECK(!base_engine.empty());
    CHECK(base_engine == cand_engine);

    hmrt::Engine e;
    e.dist_index = true;
    const uint32_t mode_pinned = hm_prefix::fabric_preflight_mode(e);
    const uint32_t sig_pinned = hm_prefix::fabric_readiness_signature(e);
    // Both ranks run the same function on the same option state, so both words match.
    const uint32_t peer[2] = {hm_common::kCmdReady, mode_pinned};
    CHECK(hm_common::preflight_reject(peer, mode_pinned) == HM_ENGINE_OK);
    const uint32_t ph[5] = {hm_common::kCmdReady, 4u, sig_pinned, 0u, 0u};
    const hm_common::ReadinessCfg cfg{4u};
    CHECK(hm_common::readiness_reject(ph, cfg, sig_pinned) == HM_ENGINE_OK);

    // ... while the frames they would exchange are incompatible.
    CHECK(base_geom(4096u, false).rounds != c09_geom(4096u, false).rounds);
    CHECK(base_geom(4096u, false).stride_words != c09_geom(4096u, false).stride_words);
    std::printf("  preflight word 0x%08x identical on base and C09; frames differ 5 vs 1 rounds\n",
                mode_pinned);
}

// ---------------------------------------------------------------------------
void test_fixed_fails_closed() {
    std::printf("[D] post-fix: every mixed-rank permutation is rejected at the preflight\n");
    hmrt::Engine e;
    e.dist_index = true;
    const uint32_t mode_pinned = hm_prefix::fabric_preflight_mode(e);
    const uint32_t mode_fixed = hm_fixed::fabric_preflight_mode(e);
    CHECK(mode_pinned != mode_fixed);
    // The delta touches exactly bits 4..15 and nothing else.
    CHECK((mode_fixed ^ mode_pinned) == (dist_idx::wire_identity() << 4));
    CHECK(((mode_fixed ^ mode_pinned) & ~0xfff0u) == 0u);
    CHECK(dist_idx::wire_identity() != 0u);
    CHECK(dist_idx::wire_identity() != dist_idx::wire_identity_without_dead_blocks());

    unsigned mixed_masks = 0, uniform_masks = 0;
    for (unsigned mask = 0; mask < 8u; ++mask) {
        uint32_t words[3]{};
        bool mixed = false;
        for (unsigned r = 0; r < 3u; ++r) {
            words[r] = (mask >> r & 1u) ? mode_fixed : mode_pinned;
            for (unsigned q = 0; q < r; ++q)
                if (words[q] != words[r]) mixed = true;
        }
        unsigned rejected = 0, protocol = 0;
        for (unsigned r = 0; r < 3u; ++r) {
            hm_engine_status_t st = HM_ENGINE_OK;
            for (int p = 0; p < 2 && st == HM_ENGINE_OK; ++p) {
                const uint32_t peer[2] = {hm_common::kCmdReady, words[peer_rank(r, p)]};
                st = hm_common::preflight_reject(peer, words[r]);
            }
            if (st != HM_ENGINE_OK) ++rejected;
            if (st == HM_ENGINE_E_PROTOCOL) ++protocol;
        }
        if (mixed) {
            ++mixed_masks;
            CHECK(rejected == 3u);
            CHECK(protocol == 3u);
        } else {
            ++uniform_masks;
            CHECK(rejected == 0u);
        }
        std::printf("  ranks base=%u c10=%u  %s  rejected=%u/3\n",
                    3u - unsigned(__builtin_popcount(mask)), unsigned(__builtin_popcount(mask)),
                    mixed ? "mixed  " : "uniform", rejected);
    }
    CHECK(mixed_masks == 6u);
    CHECK(uniform_masks == 2u);
    // Reverse rollback is symmetric: a c10 rank rejects a base peer and vice versa.
    const uint32_t base_peer[2] = {hm_common::kCmdReady, mode_pinned};
    const uint32_t c10_peer[2] = {hm_common::kCmdReady, mode_fixed};
    CHECK(hm_common::preflight_reject(base_peer, mode_fixed) == HM_ENGINE_E_PROTOCOL);
    CHECK(hm_common::preflight_reject(c10_peer, mode_pinned) == HM_ENGINE_E_PROTOCOL);
}

// ---------------------------------------------------------------------------
void test_same_version_and_options() {
    std::printf("[E] same-version compatibility and option disagreement\n");
    hmrt::Engine e;
    e.dist_index = true;
    // Uniform base and uniform C10 both accept.
    const uint32_t pinned = hm_prefix::fabric_preflight_mode(e);
    const uint32_t fixed = hm_fixed::fabric_preflight_mode(e);
    const uint32_t self_pinned[2] = {hm_common::kCmdReady, pinned};
    const uint32_t self_fixed[2] = {hm_common::kCmdReady, fixed};
    CHECK(hm_common::preflight_reject(self_pinned, pinned) == HM_ENGINE_OK);
    CHECK(hm_common::preflight_reject(self_fixed, fixed) == HM_ENGINE_OK);

    // Each preflight option bit still discriminates, in both revisions.
    struct Bit { const char *name; int which; };
    const Bit bits[] = {{"dfly", 0}, {"dspine2", 1}, {"vision", 2}, {"engram_allgather", 3}};
    for (const Bit &b : bits) {
        hmrt::Engine on = e, off = e;
        if (b.which == 0) on.w.dfly = true;
        if (b.which == 1) on.w.dspine2 = true;
        if (b.which == 2) on.w.tensors["vision.patch_embed.proj.weight"] = 1;
        if (b.which == 3) on.engram_allgather_embed = true;
        CHECK(hm_prefix::fabric_preflight_mode(on) != hm_prefix::fabric_preflight_mode(off));
        CHECK(hm_fixed::fabric_preflight_mode(on) != hm_fixed::fabric_preflight_mode(off));
        // The delta must not change which option bits are compared.
        CHECK((hm_prefix::fabric_preflight_mode(on) ^ hm_prefix::fabric_preflight_mode(off)) ==
              (hm_fixed::fabric_preflight_mode(on) ^ hm_fixed::fabric_preflight_mode(off)));
    }
    // dist_index is negotiated at the readiness barrier, not the preflight one. The
    // delta must leave that exactly as it was.
    hmrt::Engine d_on = e, d_off = e;
    d_on.dist_index = true;
    d_off.dist_index = false;
    CHECK(hm_prefix::fabric_preflight_mode(d_on) == hm_prefix::fabric_preflight_mode(d_off));
    CHECK(hm_fixed::fabric_preflight_mode(d_on) == hm_fixed::fabric_preflight_mode(d_off));
    CHECK(hm_prefix::fabric_readiness_signature(d_on) !=
          hm_prefix::fabric_readiness_signature(d_off));
    CHECK(hm_fixed::fabric_readiness_signature(d_on) != hm_fixed::fabric_readiness_signature(d_off));
    // The readiness signature is untouched by the delta.
    CHECK(hm_prefix::fabric_readiness_signature(e) == hm_fixed::fabric_readiness_signature(e));
}

// ---------------------------------------------------------------------------
void test_schema_size() {
    std::printf("[F] schema size: the preflight record stays 8 bytes\n");
    const std::string pinned_rec = kBarrierRecordPinned;
    const std::string fixed_rec = kBarrierRecordFixed;
    CHECK(pinned_rec.find("uint32_t pre[2] = {kCmdReady, mode_bits};") != std::string::npos);
    CHECK(fixed_rec.find("uint32_t pre[2] = {kCmdReady, mode_bits};") != std::string::npos);
    CHECK(fixed_rec.find("ex.length = sizeof(pre);") != std::string::npos);
    CHECK(sizeof(uint32_t) * 2u == 8u);
    CHECK(8u <= HM_RDMA_INLINE_MAX_BYTES);
    // The record construction itself, compiled from the pinned and the patched source.
    hmrt::Engine e;
    e.dist_index = true;
    CHECK(hm_barrier::preflight_record_pinned(e) == 8u);
    CHECK(hm_barrier::preflight_record_fixed(e) == 8u);
    // Why it must not grow: the real readiness predicate requires an exact length match,
    // so a 12-byte record would never become ready against an 8-byte peer and the
    // barrier would degrade into a 30 s wait_links timeout.
    hm_rdma_inline_state_t st{};
    hm_xport::hm_rdma_inline_init(&st, HM_RDMA_INLINE_MAX_BYTES);
    const uint32_t tag = hm_xport::hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 0, 0, 0);
    CHECK(hm_xport::hm_rdma_inline_accept(&st, tag, 8u) == HM_TRANSPORT_OK);
    CHECK(hm_xport::hm_rdma_inline_ready(&st, 0u, 8u) == 1);
    CHECK(hm_xport::hm_rdma_inline_ready(&st, 0u, 12u) == 0);
    CHECK(hm_xport::hm_rdma_inline_ready(&st, 0u, 4u) == 0);
    CHECK(hm_xport::hm_rdma_inline_consume(&st, 0u) == HM_TRANSPORT_OK);
    std::printf("  record 8 B, cap %u B; a 12 B expectation is never ready against an 8 B peer\n",
                HM_RDMA_INLINE_MAX_BYTES);
}

// ---------------------------------------------------------------------------
constexpr uint32_t ref_digest() {
    const uint32_t fields[] = {0x484D4C32u, 1u, 3u, 512u, 2048u, 513u, 2561u, 1703u, 341u, 7u};
    uint32_t h = 2166136261u;
    for (uint32_t f : fields)
        for (unsigned b = 0; b < 4u; ++b) h = (h ^ ((f >> (8u * b)) & 0xffu)) * 16777619u;
    return h;
}
static_assert(ref_digest() == dist_idx::wire_digest(),
              "wire_digest must be the little-endian byte FNV-1a of the contract fields");

void test_endianness() {
    std::printf("[G] endianness: the identity depends on values, not on host byte order\n");
    // Compile-time: the digest is a pure function of the contract values.
    CHECK(dist_idx::wire_digest() == ref_digest());
    // A memcpy-based identity would have published a different value on a big-endian
    // host. Show that the naive scheme really is host-order dependent.
    const uint32_t fields[] = {0x484D4C32u, 1u, 3u, 512u, 2048u, 513u, 2561u, 1703u, 341u, 7u};
    uint8_t be[sizeof(fields)];
    for (unsigned i = 0; i < 10u; ++i)
        for (unsigned b = 0; b < 4u; ++b)
            be[i * 4u + b] = uint8_t(fields[i] >> (8u * (3u - b)));
    uint32_t naive[10];
    std::memcpy(naive, be, sizeof(naive));
    uint32_t h = 2166136261u;
    for (uint32_t f : naive)
        for (unsigned b = 0; b < 4u; ++b) h = (h ^ ((f >> (8u * b)) & 0xffu)) * 16777619u;
    CHECK(h != dist_idx::wire_digest());
    std::printf("  shift-based 0x%08x, naive big-endian-memory 0x%08x (would differ per host)\n",
                dist_idx::wire_digest(), h);
}

// ---------------------------------------------------------------------------
void test_future_collision() {
    std::printf("[H] two features bumping the same shared version\n");
    hmrt::Engine e;
    e.dist_index = true;
    const uint32_t mode_pinned = hm_prefix::fabric_preflight_mode(e);
    auto bump = [](uint32_t mode, uint32_t version) {
        return (mode & ~(0xffu << 16)) | (version << 16);
    };
    // Naive scheme: both revisions claim "version 8" and nothing else changes, so the
    // preflight word collides even though the frame contracts differ.
    const uint32_t naive_a = bump(mode_pinned, 8u);
    const uint32_t naive_b = bump(mode_pinned, 8u);
    CHECK(naive_a == naive_b);
    const uint32_t peer[2] = {hm_common::kCmdReady, naive_a};
    CHECK(hm_common::preflight_reject(peer, naive_b) == HM_ENGINE_OK);
    CHECK(base_geom(4096u, false).rounds != c09_geom(4096u, false).rounds);

    // Fixed scheme: the field is derived from the contract, so contracts stay distinct
    // no matter what the shared version says.
    const uint32_t id_full = dist_idx::wire_identity(dist_idx::wire_digest(0u));
    const uint32_t id_dead = dist_idx::wire_identity();
    const uint32_t id_other = dist_idx::wire_identity(
        dist_idx::wire_digest(dist_idx::wire_caps(), dist_idx::kWorldSize, dist_idx::kTopTokens,
                              dist_idx::kTopBlocks, 513u, 2562u, 1703u, 341u,
                              dist_idx::kStatusMask));
    CHECK(id_full != id_dead);
    CHECK(id_dead != id_other);
    CHECK(id_full != id_other);
    std::printf("  naive v8 collision 0x%08x == 0x%08x; identities %u / %u / %u all differ\n",
                naive_a, naive_b, id_full, id_dead, id_other);
}

// ---------------------------------------------------------------------------
void test_cross_build_frames() {
    std::printf("[I] cross-build frames through the real packer and validator\n");
    std::vector<uint8_t> wire;
    std::vector<uint32_t> lengths;

    // A C09 dead-wire frame (half stride, 1 round) read by a base full-stride receiver.
    CHECK(c09_produce(4096u, false, false, wire, lengths));
    const uint32_t st_base = base_validate(4096u, true, wire, lengths);
    const uint32_t st_c09 = c09_validate(4096u, false, wire, lengths);
    std::printf("  C09 dead-wire frame -> base full-stride receiver: status=0x%x\n", st_base);
    std::printf("  C09 dead-wire frame -> C09 dead-wire receiver:  status=0x%x\n", st_c09);
    CHECK(st_c09 == 0u);

    // The structural hazard is the round count, which validate_chunk_frames cannot see:
    // it derives every expectation from the receiver's own plan.
    CHECK(base_geom(4096u, true).rounds != c09_geom(4096u, false).rounds);

    // Sweep row counts and record what a mismatched receiver actually returns.
    const uint32_t rows[] = {4u, 8u, 64u, 341u, 342u, 1024u, 1366u, 1367u, 2048u, 4096u, 8192u};
    unsigned accepted = 0, rejected = 0;
    for (uint32_t r : rows) {
        std::vector<uint8_t> w;
        std::vector<uint32_t> l;
        if (!c09_produce(r, false, false, w, l)) { std::printf("  rows=%u produce failed\n", r); continue; }
        const uint32_t s = base_validate(r, true, w, l);
        if (s == 0u) ++accepted; else ++rejected;
        std::printf("  rows=%-5u base full-stride receiver on a C09 dead-wire frame: 0x%x\n", r, s);
    }
    std::printf("  mismatched-receiver sweep: %u rejected, %u silently accepted\n", rejected,
                accepted);

    // Negative control: the shared block validator rejects a corrupted list.
    std::vector<uint32_t> blks(dist_idx::kTopBlocks);
    for (uint32_t j = 0; j < dist_idx::kTopBlocks; ++j) blks[j] = j < 512u ? j : dist_idx::kPad;
    CHECK(dist_idx::validate_block_list(blks.data(), 4096u));
    blks[0] = dist_idx::kPad;
    CHECK(!dist_idx::validate_block_list(blks.data(), 4096u));

    // And a corrupted full frame is rejected by its own build.
    CHECK(c09_produce(4096u, true, true, wire, lengths));
    CHECK(c09_validate(4096u, true, wire, lengths) != 0u);
}

// ---------------------------------------------------------------------------
void test_collective_cannot_detect_mismatch() {
    std::printf("[J] the exchange path itself cannot see the mismatch\n");
    const FrameGeom full = base_geom(4096u, true);
    const FrameGeom dead = c09_geom(4096u, false);
    // allgather_index_chunk validates each rank's own table for bounds, word alignment
    // and overlap. Both tables pass it, so the exchange proceeds with different
    // offsets, different byte counts and a different number of rounds.
    CHECK(hm_collective::gather_tables_valid(full.byte_offsets, full.byte_lengths) ==
          HM_ENGINE_OK);
    CHECK(hm_collective::gather_tables_valid(dead.byte_offsets, dead.byte_lengths) ==
          HM_ENGINE_OK);
    CHECK(full.byte_offsets[1] != dead.byte_offsets[1]);
    CHECK(full.byte_lengths[1] != dead.byte_lengths[1]);
    CHECK(full.rounds != dead.rounds);
    // A genuinely malformed table is still rejected, so the check is live.
    size_t bad_offsets[3] = {0u, 0u, 0u};
    size_t bad_bytes[3] = {4u, 4u, 4u};
    CHECK(hm_collective::gather_tables_valid(bad_offsets, bad_bytes) == HM_ENGINE_E_PROTOCOL);
    std::printf("  base table total %zu B in %u rounds; C09 dead table total %zu B in %u rounds;"
                " both pass local validation\n",
                full.total_bytes, full.rounds, dead.total_bytes, dead.rounds);
}

// ---------------------------------------------------------------------------
void test_dead_wire_reachability() {
    std::printf("[K] the dead-wire frame shape is reachable for a real prefill slice\n");
    CHECK(hm_yoco::kLayers == 40);
    CHECK(hm_yoco::kWindow == 128);
    CHECK(hm_yoco::kCompactIndexLayer == 24);
    CHECK(hm_yoco::YocoPlan::begin(hm_yoco::kCompactIndexLayer, 409600u) == 407552u);

    // Solo text prefill, prompt of 409,600 tokens, step starting at 100,000 covering
    // 4096 rows, no emitting row and no cut in this slice.
    hm_yoco::YocoPlan y{};
    y.p0 = 100000u;
    y.endpoints[0] = 409600u;
    y.size = 1u;
    CHECK(y.active());
    CHECK(y.late_dead(0u, 4096u));
    // forward.cpp:756-758 turns that into wire_blocks == false, so this slice
    // publishes a half-stride frame in a single round.
    CHECK(c09_geom(4096u, false).rounds == 1u);
    // The same slice stays live once an endpoint the rows still reach is present.
    y.endpoints[0] = 104096u;
    CHECK(!y.late_dead(0u, 4096u));
    // dist_idx::eligible for this step at layer 20 (cr == 1).
    CHECK((100000u + 4096u) / 1u >= dist_idx::kMinGroups);
    CHECK(4096u >= dist_idx::kPrefillMinRows && 4096u <= dist_idx::kMaxBatchRows);
    std::printf("  p0=100000 rows=4096 endpoint=409600 -> late_dead=true, 1 round at 513 words/row\n");
}

}  // namespace

int main() {
    std::printf("C10 preflight identity tests\n\n");
    test_extracts_are_verbatim();
    test_geometry_4096();
    test_prefix_silent_acceptance();
    test_fixed_fails_closed();
    test_same_version_and_options();
    test_schema_size();
    test_endianness();
    test_future_collision();
    test_cross_build_frames();
    test_collective_cannot_detect_mismatch();
    test_dead_wire_reachability();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
