// D75/F04 CPU host prototype: minimal first-divergence capture and replay for
// one synthetic focal row under fixed non-spec vs K3 paired cases.
//
// Grounding (read-only ../reference-wave8, v3d control plane + v7b kernels):
//   - StepPlan / draft verification rows: engine.cpp:1592-1630,1773-1800;
//     spec.cpp:202-215; forward.cpp:2749-2769.
//   - Head rows / greedy argmax / tie-break and merge: runtime_internal.hpp:867-891;
//     runtime_ops.hip:1585-1630; collectives.cpp:808-858; forward.cpp:2200-2277,2976-3038.
//   - Graph gates: forward.cpp:1581-1591; runtime_internal.hpp:1197-1203;
//     multirun_ffn_graph.hpp:179-223.
//   - HC projection reductions: runtime_ops.hip:75-87,155-219,479-521,584-592,4928-4960.
//   - FP8 projection reductions: linear.hip:203-253,351-409,591-678,2533-2743.
//   - Prefix stored/restored projected hidden row: prefix.cpp:763-808.
//   - Archive helper formats.hpp (hm::bf16/expand/fp8/scale/dense_accumulate).
//
// This is a synthetic host witness and capture/replay protocol, not a device
// measurement, not a full model emulation and not a historical conclusion.
// All prompt/identity fields below are synthetic constants; no real prompt, ID,
// weights, logs, or paths are read or emitted.

#include "formats.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef NDEBUG
#error "D75 prototype requires assertions"
#endif
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
static_assert(sizeof(uint16_t) == 2 && sizeof(uint32_t) == 4);

namespace {

constexpr unsigned kHidden = 5120;
constexpr unsigned kHcChunks = kHidden * 4 / 8; // 2560 chunks of 8 values
constexpr uint32_t kIndexTopK = 512;
constexpr uint32_t kSyntheticHeadTokens[8] = {11, 23, 37, 41, 53, 67, 79, 97};
constexpr uint32_t kFocalToken = 1001;
constexpr uint32_t kFocalPos = 192;
constexpr uint64_t kSyntheticHistoryTag = 0x1111222233334444ull;
constexpr uint64_t kSyntheticWeightsTag = 0x5555666677778888ull;
constexpr uint32_t kTinyBits = 0x33000000u; // FP32 2^-25
constexpr uint32_t kFp8TinyBf16 = 0x3300u;  // BF16 2^-25
constexpr uint16_t kBf16One = 0x3f80u;

// Synthetic fixture unchanged across paired captures; the identity tags are not
// derived from any real data and are only comparability tokens.
constexpr const char *kSchema = "hm-first-divergence/1";
constexpr const char *kDtype = "fp8_qkv_fp8_woa";
constexpr const char *kFixture = "synthetic_cancel_v1";

// ----------------------------- small utilities -----------------------------

uint64_t fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}
uint64_t fnv1a(const std::string &s) {
    return fnv1a(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}
uint64_t fnv1a(const std::vector<uint8_t> &v) {
    return fnv1a(v.data(), v.size());
}

std::string hex_bytes(const std::vector<uint8_t> &b) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(b.size() * 2);
    for (size_t i = 0; i < b.size(); ++i) {
        out[2 * i] = kHex[b[i] >> 4];
        out[2 * i + 1] = kHex[b[i] & 15];
    }
    return out;
}
int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
bool parse_hex_bytes(std::string_view s, std::vector<uint8_t> &out) {
    if (s.size() % 2 || s.size() > 4096) return false;
    out.resize(s.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
        int hi = hex_nibble(s[2 * i]), lo = hex_nibble(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}
std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}
std::string hex32(uint32_t v) {
    char buf[9];
    std::snprintf(buf, sizeof(buf), "%08x", static_cast<unsigned>(v));
    return buf;
}
std::string scalar_hex(unsigned width, uint32_t v) {
    if (width == 4) return hex32(v);
    char buf[5];
    std::snprintf(buf, sizeof(buf), "%04x", static_cast<unsigned>(v & 0xffffu));
    return buf;
}

uint32_t read_u32_le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}
uint16_t read_u16_le(const uint8_t *p) {
    return uint16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}
void append_bf16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back(uint8_t(v & 0xff));
    out.push_back(uint8_t(v >> 8));
}
void append_f32(std::vector<uint8_t> &out, float f) {
    uint32_t u = hm::bits(f);
    out.push_back(uint8_t(u & 0xff));
    out.push_back(uint8_t((u >> 8) & 0xff));
    out.push_back(uint8_t((u >> 16) & 0xff));
    out.push_back(uint8_t((u >> 24) & 0xff));
}

unsigned parse_unsigned(const std::string &s, unsigned max_value) {
    if (s.empty() || s.size() > 9) throw std::runtime_error("bad unsigned");
    unsigned v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') throw std::runtime_error("bad unsigned");
        v = v * 10 + unsigned(c - '0');
    }
    if (v > max_value) throw std::runtime_error("unsigned out of range");
    return v;
}
uint64_t parse_hex64(const std::string &s) {
    if (s.size() != 16) throw std::runtime_error("bad 64-bit hex");
    uint64_t v = 0;
    for (char c : s) {
        int n = hex_nibble(c);
        if (n < 0) throw std::runtime_error("bad 64-bit hex");
        v = (v << 4) | uint64_t(n);
    }
    return v;
}
uint32_t parse_hex32(const std::string &s) {
    if (s.size() != 8) throw std::runtime_error("bad 32-bit hex");
    uint32_t v = 0;
    for (char c : s) {
        int n = hex_nibble(c);
        if (n < 0) throw std::runtime_error("bad 32-bit hex");
        v = (v << 4) | uint32_t(n);
    }
    return v;
}

// --- exact source-order host reductions for the synthetic fixture ----

// Descending XOR tree; lane 0 of hm::sum_wave<32> has the same pairing/order.
template <size_t N> float desc_tree(std::array<float, N> v) {
    static_assert((N & (N - 1)) == 0, "power of two");
    for (size_t d = N / 2; d; d /= 2)
        for (size_t i = 0; i < d; ++i) v[i] += v[i + d];
    return v[0];
}

// Sparse HC fixture: all-one expanded embedding (sum of squares exactly 20480),
// weight column 0 nonzero at chunk starts 0, 320, 640 with 1, -1, 2^-25.
// k_hc_proj_split<1> uses block_sum + sequential 8-part total;
// rows >= 2 use the 32-lane sum_wave + eight-part tree (same for split_r2..8 and
// k_hc_proj_rows<2>/finish). See runtime_ops.hip:75-87,155-219,4935-4960.
float hc_dot_raw(unsigned rows) {
    std::array<float, kHcChunks> w{};
    w[0] = 1.0f;
    w[320] = -1.0f;
    w[640] = 0x1p-25f;
    if (rows == 1) {
        std::array<float, 8> partial{};
        for (unsigned split = 0; split < 8; ++split) {
            std::array<float, 8> waves{};
            for (unsigned wave = 0; wave < 8; ++wave) {
                std::array<float, 32> lanes{};
                unsigned start = split * 320 + wave * 32;
                unsigned end = (split + 1) * 320;
                for (unsigned lane = 0; lane < 32; ++lane)
                    for (unsigned i = start + lane; i < end; i += 256)
                        lanes[lane] = std::fma(1.0f, w[i], lanes[lane]);
                waves[wave] = desc_tree(lanes);
            }
            partial[split] = desc_tree(waves); // block_sum over 8 warps
        }
        float sum = 0.0f;
        for (float v : partial) sum += v; // sequential, runtime_ops.hip:211-214
        return sum;
    }
    std::array<float, 8> partial{};
    for (unsigned split = 0; split < 8; ++split) {
        std::array<float, 32> lanes{};
        unsigned start = split * 32;
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned i = start + lane; i < kHcChunks; i += 256)
                lanes[lane] = std::fma(1.0f, w[i], lanes[lane]);
        partial[split] = desc_tree(lanes);
    }
    return desc_tree(partial);
}

float hc_mix(unsigned rows) {
    float dot = hc_dot_raw(rows);
    // All-one expanded input: ss/kHcDim = 20480/20480 = 1 exactly; +1e-20f
    // rounds to 1.0f and rsqrtf(1.0f) is exactly 1.0f.
    float inv = 1.0f / std::sqrt(1.0f + 1e-20f);
    assert(inv == 1.0f);
    return dot * inv;
}

// Sparse FP8 group fixture from the same construction as cycle/a64/repro.cpp:
// units activation per first three 32-channel groups, E4M3 +1/-1/+1, UE8M0
// 127/127/102, column 0, no stagger offset.
float fp8_group_value(unsigned b) {
    if (b > 2) return 0.0f;
    const float sx = hm::activation_scale(1.0f);
    const float a = hm::expand(hm::round_e4m3(hm::inverse_activation_scale(sx)));
    const uint8_t code = b == 1 ? 0xb8u : 0x38u;
    const uint8_t scale_code = b == 2 ? 102u : 127u;
    return a * hm::fp8(code) * sx * hm::scale(scale_code);
}

// Q_A/KV (blocks=160, Waves=8) and Q_B (blocks=40, Waves=4): m==1 is GEMV
// 32-lane descending tree; m>=2 is small_gemm<EightBit, Waves, Bands> ascending
// wave partials (linear.hip:203-253,351-409,591-678). Bands changes row coverage only.
uint16_t fp8_proj_qkv(unsigned rows, unsigned blocks) {
    assert(blocks == 160 || blocks == 40);
    const unsigned waves = blocks >= 64 ? 8 : 4;
    if (rows == 1) {
        std::array<float, 32> lanes{};
        for (unsigned b = 0; b < blocks; ++b) lanes[b % 32] += fp8_group_value(b);
        return hm::bf16(desc_tree(lanes));
    }
    std::array<float, 8> partial{};
    for (unsigned b = 0; b < blocks; ++b) partial[b % waves] += fp8_group_value(b);
    float sum = 0.0f;
    for (unsigned w = 0; w < waves; ++w) sum += partial[w];
    return hm::bf16(sum);
}

// WO_A: grouped FP8 (blocks=4096/32=128, kOLora=1024). rows==1 uses grouped
// GEMV; rows 2..16 use grouped_fp8_rows (descending tree, shuffle path for M=8
// has the same order); rows 17..32 use grouped_fp8_tile<8,2> ascending wave
// partials (linear.hip:2533-2660,2664-2743; forward.cpp:173-187).
uint16_t fp8_proj_wo_a(unsigned rows) {
    assert(rows >= 1 && rows <= 32);
    if (rows <= 16) {
        std::array<float, 32> lanes{};
        for (unsigned b = 0; b < 128; ++b) lanes[b % 32] += fp8_group_value(b);
        return hm::bf16(desc_tree(lanes));
    }
    std::array<float, 8> partial{};
    for (unsigned b = 0; b < 128; ++b) partial[b % 8] += fp8_group_value(b);
    float sum = 0.0f;
    for (unsigned w = 0; w < 8; ++w) sum += partial[w];
    return hm::bf16(sum);
}

// Exact dense_rows reduction over kHidden BF16 elements (32 lanes, four FMA
// chains, descending wave tree). With one nonzero weight the result is exact
// on every launch path (rows <= 16 row dots and rows > 16 WMMA sparse case).
float dense_row_dot(const std::array<uint16_t, kHidden> &x,
                    const std::array<uint16_t, kHidden> &w) {
    std::array<float, 32> lanes{};
    for (unsigned lane = 0; lane < 32; ++lane) {
        float acc[4]{};
        for (unsigned i = 8 * lane; i < kHidden; i += 256)
            hm::dense_accumulate(acc, w.data() + i, x.data() + i);
        lanes[lane] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    return desc_tree(lanes);
}

// Port mapping for the synthetic focal hidden projection slice x_norm[0..7]:
//   0 hc_mix, 1 FP8 Q_A/KV stored, 2 FP8 Q_B stored, 3 FP8 WO_A stored, 4..7 zero.
// Head logits are a synthetic BF16 dense projection of that slice:
// token 11 -> 0; token 23 -> port 0; token 37 -> port 3; token 41 -> port 1;
// token 53 -> port 2; tokens 67/79/97 -> 0. This mapping makes a changed
// projection reach top-2/winner only through the declared tie rule.
constexpr int kHeadPortForTokenIndex[8] = {-1, 0, 3, 1, 2, -1, -1, -1};

uint32_t synthetic_anchor_token(unsigned slot) {
    return slot == 0 ? kFocalToken : kFocalToken + 64u * slot;
}

std::array<float, 8> head_logits_from_ports(const std::array<uint16_t, 8> &ports) {
    std::array<uint16_t, kHidden> x{};
    for (unsigned i = 0; i < 8; ++i) x[i] = ports[i];
    std::array<float, 8> logits{};
    for (unsigned t = 0; t < 8; ++t) {
        std::array<uint16_t, kHidden> w{};
        if (kHeadPortForTokenIndex[t] >= 0)
            w[kHeadPortForTokenIndex[t]] = kBf16One;
        float v = dense_row_dot(x, w);
        assert(std::isfinite(v));
        logits[t] = v;
    }
    return logits;
}

struct WinnerRec {
    uint32_t token = 0;
    uint32_t top1_bits = 0;
    uint32_t top2_token = 0;
    uint32_t top2_bits = 0;
    uint32_t ties = 0;
};

// Matches k_logits_argmax (runtime_ops.hip:1591-1626): greater value wins;
// exact equality picks lower token ID. Non-finite logits are rejected upstream
// by store()/hm::reject in the source and asserted finite here.
WinnerRec compute_winner(const std::array<float, 8> &logits) {
    float bv = -std::numeric_limits<float>::infinity();
    uint32_t bt = UINT32_MAX;
    for (unsigned i = 0; i < 8; ++i) {
        float v = logits[i];
        assert(std::isfinite(v));
        uint32_t t = kSyntheticHeadTokens[i];
        if (v > bv || (v == bv && t < bt)) {
            bv = v;
            bt = t;
        }
    }
    assert(bt != UINT32_MAX);
    float second = -std::numeric_limits<float>::infinity();
    uint32_t second_t = UINT32_MAX;
    uint32_t ties = 0;
    for (unsigned i = 0; i < 8; ++i) {
        float v = logits[i];
        uint32_t t = kSyntheticHeadTokens[i];
        if (v == bv) ++ties;
        if (t == bt) continue;
        if (v > second || (v == second && t < second_t)) {
            second = v;
            second_t = t;
        }
    }
    assert(second_t != UINT32_MAX);
    return WinnerRec{bt, hm::bits(bv), second_t, hm::bits(second), ties};
}

// ----------------------------- capture model -----------------------------

enum class Mode { NonSpec, K3 };
enum class Injection {
    None,
    EmbedBit,
    HcFp32LowBit,
    HcVisibleTiny,
    StoredProjectionTiny,
    RestoreOnlyTiny,
    LogitLowOnly,
    LogitTieJoin,
    CacheHitOnly,
    GraphOff,
};

struct Scenario {
    Mode mode = Mode::NonSpec;
    unsigned sessions = 2;
    uint64_t history_tag = kSyntheticHistoryTag;
    uint64_t weights_tag = kSyntheticWeightsTag;
    uint32_t focal_token = kFocalToken;
    uint32_t focal_pos = kFocalPos;
    bool graph_opt = true;
    bool active_capture = false;
    Injection inject = Injection::None;
};

struct WriteOptions {
    std::string truncate_after; // stop after this state, no winner/trailer
    bool metadata_only = false; // stop after scalar fields, no states/trailer
    bool omit_trailer = false;  // write states+winner, no END/checksum
    std::string drop_state;     // omit a required state (layout test)
};

struct State {
    std::string name;
    std::string kind;
    uint32_t count = 0;
    std::vector<uint8_t> bytes;
    uint64_t digest = 0;
};

struct Capture {
    std::map<std::string, std::string> f;
    std::vector<State> states;
    WinnerRec winner{};
    bool has_winner = false;
};

struct StateSchema {
    const char *name;
    const char *kind;
    uint32_t count;
};
constexpr StateSchema kStateSchema[] = {
    {"embed_expand_bf16", "bf16", 16},
    {"hc_mix_fp32", "fp32", 1},
    {"fp8_q_a_kv_stored_bf16", "bf16", 1},
    {"fp8_q_b_stored_bf16", "bf16", 1},
    {"fp8_wo_a_stored_bf16", "bf16", 1},
    {"x_norm_live_fp32", "fp32", 8},
    {"x_norm_live_bf16", "bf16", 8},
    {"x_norm_stored_bf16", "bf16", 8},
    {"x_norm_restored_bf16", "bf16", 8},
    {"head_logits_fp32", "fp32", 8},
};
constexpr size_t kStateCount = sizeof(kStateSchema) / sizeof(kStateSchema[0]);

const std::vector<std::string> &expected_keys() {
    static const std::vector<std::string> keys = {
        "schema", "mode", "sessions", "dtype", "fixture", "tier1",
        "focal_slot", "focal_row", "focal_pos", "focal_token", "history_tag",
        "weights_tag", "draft_grant", "head_tokens",
        "schedule.slots", "schedule.rows", "schedule.spec_verify",
        "schedule.runs", "schedule.run_counts", "schedule.slot0_token_count",
        "schedule.row0_slot", "schedule.row0_pos", "schedule.row0_token",
        "schedule.row0_flags", "schedule.row_order_tag",
        "graph.opt_hip", "graph.opt_mr_ffn", "graph.eligible", "graph.shape",
        "graph.mode", "graph.mr_ffn_eligible", "graph.mr_ffn_deny",
        "graph.mr_ffn_key",
        "cache.mode", "cache.active_capture", "cache.hit_tokens",
        "cache.stored_present", "cache.restore_present",
        "row_shape.m", "row_shape.launch_original", "row_shape.launch_offset",
        "row_shape.projection_launch", "row_shape.padded",
        "row_shape.hc_launch", "row_shape.hc_order",
        "row_shape.fp8_q_a_launch", "row_shape.fp8_q_a_order",
        "row_shape.fp8_q_b_launch", "row_shape.fp8_q_b_order",
        "row_shape.fp8_wo_a_launch", "row_shape.fp8_wo_a_order",
        "row_shape.head_launch", "row_shape.head_order",
        "row_shape.head_batch_rows",
    };
    return keys;
}

State make_bf16_state(const std::string &name, const std::vector<uint16_t> &v) {
    State s;
    s.name = name;
    s.kind = "bf16";
    s.count = uint32_t(v.size());
    s.bytes.reserve(v.size() * 2);
    for (uint16_t x : v) append_bf16(s.bytes, x);
    s.digest = fnv1a(s.bytes);
    return s;
}
State make_f32_state(const std::string &name, const std::vector<float> &v) {
    State s;
    s.name = name;
    s.kind = "fp32";
    s.count = uint32_t(v.size());
    s.bytes.reserve(v.size() * 4);
    for (float x : v) append_f32(s.bytes, x);
    s.digest = fnv1a(s.bytes);
    return s;
}

unsigned grouped_rows_template(unsigned rows) {
    if (rows <= 8) return rows;
    return rows == 9 ? 9 : 16; // dispatch_rows / default<16> for rows 10..16
}

std::pair<bool, std::string> mr_ffn_status(unsigned runs, unsigned slots, unsigned rows,
                                          unsigned verify, unsigned per_row_count,
                                          bool graph_opt, bool active_capture) {
    if (!graph_opt) return {false, "disabled"};
    if (runs != slots || !(runs == 2u || runs == 4u || runs == 8u))
        return {false, "bad_runs"};
    if (rows < 2u || rows > 8u * 9u) return {false, "bad_rows"};
    if (rows >= 65u) return {false, "grouped_path"};
    if (active_capture) return {false, "active_capture"};
    if (!verify && per_row_count > 1u) return {false, "verify_mismatch"};
    return {true, "ok"};
}

Capture build_capture(const Scenario &s) {
    if (s.mode == Mode::K3 && s.sessions > 8) throw std::runtime_error("sessions > 8 unsupported");
    if (s.mode == Mode::NonSpec && s.sessions > 8) throw std::runtime_error("sessions > 8 unsupported");
    if (s.sessions == 0) throw std::runtime_error("sessions must be positive");
    if (s.focal_token >= 129280u) throw std::runtime_error("focal token out of vocab");
    const bool k3 = s.mode == Mode::K3;
    const unsigned per = k3 ? 4u : 1u;
    const unsigned rows = s.sessions * per;
    const bool graph_opt = s.graph_opt && s.inject != Injection::GraphOff;

    Capture c;
    c.f["schema"] = kSchema;
    c.f["mode"] = k3 ? "k3" : "non_spec";
    c.f["sessions"] = std::to_string(s.sessions);
    c.f["dtype"] = kDtype;
    c.f["fixture"] = kFixture;
    c.f["tier1"] = "off";
    c.f["focal_slot"] = "0";
    c.f["focal_row"] = "0";
    c.f["focal_pos"] = std::to_string(s.focal_pos);
    c.f["focal_token"] = std::to_string(s.focal_token);
    c.f["history_tag"] = hex64(s.history_tag);
    c.f["weights_tag"] = hex64(s.weights_tag);
    c.f["draft_grant"] = k3 ? "3" : "0";
    {
        std::string ht;
        for (unsigned i = 0; i < 8; ++i) {
            if (i) ht += ",";
            ht += std::to_string(kSyntheticHeadTokens[i]);
        }
        c.f["head_tokens"] = ht;
    }

    // Row order digest: slot index, absolute position, synthetic token, flags.
    uint64_t row_hash = 14695981039346656037ull;
    auto feed32 = [&](uint32_t v) {
        for (int sh = 0; sh < 32; sh += 8) {
            uint8_t b = uint8_t((v >> sh) & 0xff);
            row_hash ^= b;
            row_hash *= 1099511628211ull;
        }
    };
    for (unsigned slot = 0; slot < s.sessions; ++slot) {
        const uint32_t anchor = slot == 0 ? s.focal_token : synthetic_anchor_token(slot);
        for (unsigned k = 0; k < per; ++k) {
            const uint32_t tok = k == 0 ? anchor : anchor + k;
            feed32(slot);
            feed32(s.focal_pos + k);
            feed32(tok);
            feed32(3u); // RowPlan.flags = emit|logits (1u|2u)
        }
    }

    c.f["schedule.slots"] = std::to_string(s.sessions);
    c.f["schedule.rows"] = std::to_string(rows);
    c.f["schedule.spec_verify"] = k3 ? "1" : "0";
    c.f["schedule.runs"] = std::to_string(s.sessions);
    {
        std::string counts;
        for (unsigned i = 0; i < s.sessions; ++i) {
            if (i) counts += ",";
            counts += std::to_string(per);
        }
        c.f["schedule.run_counts"] = counts;
    }
    c.f["schedule.slot0_token_count"] = std::to_string(per);
    c.f["schedule.row0_slot"] = "0";
    c.f["schedule.row0_pos"] = std::to_string(s.focal_pos);
    c.f["schedule.row0_token"] = std::to_string(s.focal_token);
    c.f["schedule.row0_flags"] = "3";
    c.f["schedule.row_order_tag"] = hex64(row_hash);

    const bool graph_eligible = graph_opt && s.sessions == 1 &&
                                (k3 ? 1u : 0u) == (rows > 1 ? 1u : 0u) &&
                                !s.active_capture;
    // graph_eligible above is the source guard shape for our single-slot case:
    // runs.size()==1 && slots.size()==1 && kind==0 && spec_verify==(rows>1)
    // && no captures && replicated_decode.
    const int graph_shape =
        graph_eligible ? (rows >= 1 && rows <= 16 && uint64_t(s.focal_pos) + rows <= kIndexTopK
                              ? int(rows - 1)
                              : -1)
                       : -1;
    const auto mr = mr_ffn_status(s.sessions, s.sessions, rows, k3 ? 1u : 0u, per,
                                  graph_opt, s.active_capture);
    c.f["graph.opt_hip"] = graph_opt ? "on" : "off";
    c.f["graph.opt_mr_ffn"] = "on";
    c.f["graph.eligible"] = graph_eligible ? "1" : "0";
    c.f["graph.shape"] = std::to_string(graph_shape);
    c.f["graph.mode"] = graph_shape >= 0 ? "graph" : "eager";
    c.f["graph.mr_ffn_eligible"] = mr.first ? "1" : "0";
    c.f["graph.mr_ffn_deny"] = mr.second;
    if (mr.first) {
        std::string counts;
        for (unsigned i = 0; i < s.sessions; ++i) {
            if (i) counts += ",";
            counts += std::to_string(per);
        }
        c.f["graph.mr_ffn_key"] = "runs=" + std::to_string(s.sessions) +
                                  ";rows=" + std::to_string(rows) +
                                  ";verify=" + std::to_string(k3 ? 1 : 0) +
                                  ";counts=" + counts;
    } else {
        c.f["graph.mr_ffn_key"] = "none";
    }

    const uint32_t cache_hit = s.inject == Injection::CacheHitOnly ? 128u : 0u;
    c.f["cache.mode"] = "prefix_roundtrip";
    c.f["cache.active_capture"] = s.active_capture ? "1" : "0";
    c.f["cache.hit_tokens"] = std::to_string(cache_hit);
    c.f["cache.stored_present"] = "1";
    c.f["cache.restore_present"] = "1";

    const unsigned grouped_template = grouped_rows_template(rows);
    c.f["row_shape.m"] = std::to_string(rows);
    c.f["row_shape.launch_original"] = std::to_string(rows);
    c.f["row_shape.launch_offset"] = "0";
    c.f["row_shape.projection_launch"] = std::to_string(rows);
    c.f["row_shape.padded"] = "0";
    c.f["row_shape.hc_launch"] =
        rows == 1 ? "split_r1" : (rows <= 8 ? "split_r" + std::to_string(rows)
                                            : (rows <= 64 ? "rows_finish" : "prefill"));
    c.f["row_shape.hc_order"] = rows == 1 ? "block_sum_seq8" : "tree8_wave32";
    c.f["row_shape.fp8_q_a_launch"] =
        rows == 1 ? "gemv32" : (rows <= 16 ? "small_gemm_w8_bands1" : "small_gemm_w8_bands2");
    c.f["row_shape.fp8_q_a_order"] = rows == 1 ? "gemv32_tree" : "small_gemm_w8_partial";
    c.f["row_shape.fp8_q_b_launch"] =
        rows == 1 ? "gemv32" : (rows <= 16 ? "small_gemm_w4_bands1" : "small_gemm_w4_bands2");
    c.f["row_shape.fp8_q_b_order"] = rows == 1 ? "gemv32_tree" : "small_gemm_w4_partial";
    c.f["row_shape.fp8_wo_a_launch"] =
        rows == 1 ? "grouped_gemv32"
                  : (rows <= 16 ? "grouped_rows_m" + std::to_string(grouped_template)
                                : "grouped_tile_w8_bands2");
    c.f["row_shape.fp8_wo_a_order"] =
        rows <= 16 ? "grouped_tree_tiles32" : "grouped_tile_w8_partial";
    c.f["row_shape.head_launch"] = "logits_local_argmax";
    c.f["row_shape.head_order"] = rows <= 16 ? "row_dot_4chain_wave" : "wmma_k16_sequential";
    c.f["row_shape.head_batch_rows"] = std::to_string(rows);

    // ---- synthetic numeric chain (all downstream values are derived) ----
    std::array<uint16_t, 16> embed{};
    embed.fill(kBf16One);
    if (s.inject == Injection::EmbedBit) embed[0] ^= 0x0001u;

    float hc = hc_mix(rows);
    if (s.inject == Injection::HcFp32LowBit) hc = hm::real(hm::bits(hc) ^ 1u);
    if (s.inject == Injection::HcVisibleTiny) hc = hm::real(kTinyBits);

    const uint16_t qa = fp8_proj_qkv(rows, 160);
    const uint16_t qb = fp8_proj_qkv(rows, 40);
    const uint16_t wo = fp8_proj_wo_a(rows);

    std::array<float, 8> ports{};
    ports[0] = hc;
    ports[1] = hm::expand(qa);
    ports[2] = hm::expand(qb);
    ports[3] = hm::expand(wo);
    for (unsigned i = 4; i < 8; ++i) ports[i] = 0.0f;

    std::array<uint16_t, 8> live_bf16{};
    for (unsigned i = 0; i < 8; ++i) live_bf16[i] = hm::bf16(ports[i]);
    std::array<uint16_t, 8> stored_bf16 = live_bf16;
    if (s.inject == Injection::StoredProjectionTiny) stored_bf16[0] = kFp8TinyBf16;
    std::array<uint16_t, 8> restored_bf16 = stored_bf16;
    if (s.inject == Injection::RestoreOnlyTiny) restored_bf16[0] = kFp8TinyBf16;

    std::array<float, 8> logits = head_logits_from_ports(restored_bf16);
    if (s.inject == Injection::LogitLowOnly)
        logits[7] = hm::real(0x00000001u); // low positive subnormal on token 97
    if (s.inject == Injection::LogitTieJoin)
        logits[1] = hm::real(kTinyBits); // token 23 joins the max tie

    c.states.push_back(make_bf16_state("embed_expand_bf16",
                                       std::vector<uint16_t>(embed.begin(), embed.end())));
    c.states.push_back(make_f32_state("hc_mix_fp32", {hc}));
    c.states.push_back(make_bf16_state("fp8_q_a_kv_stored_bf16", {qa}));
    c.states.push_back(make_bf16_state("fp8_q_b_stored_bf16", {qb}));
    c.states.push_back(make_bf16_state("fp8_wo_a_stored_bf16", {wo}));
    c.states.push_back(make_f32_state("x_norm_live_fp32", std::vector<float>(ports.begin(), ports.end())));
    c.states.push_back(make_bf16_state("x_norm_live_bf16",
                                       std::vector<uint16_t>(live_bf16.begin(), live_bf16.end())));
    c.states.push_back(make_bf16_state("x_norm_stored_bf16",
                                       std::vector<uint16_t>(stored_bf16.begin(), stored_bf16.end())));
    c.states.push_back(make_bf16_state("x_norm_restored_bf16",
                                       std::vector<uint16_t>(restored_bf16.begin(), restored_bf16.end())));
    c.states.push_back(make_f32_state("head_logits_fp32", std::vector<float>(logits.begin(), logits.end())));
    c.winner = compute_winner(logits);
    c.has_winner = true;
    return c;
}

std::string serialize(const Capture &c, const WriteOptions &opt) {
    std::vector<std::string> body;
    body.push_back("HMFD1");
    for (const auto &key : expected_keys())
        body.push_back(key + " " + c.f.at(key));
    if (opt.metadata_only) {
        std::string out;
        for (const auto &line : body) out += line + "\n";
        return out;
    }
    for (const auto &st : c.states) {
        if (!opt.drop_state.empty() && st.name == opt.drop_state) continue;
        body.push_back("state " + st.name + " " + st.kind + " " + std::to_string(st.count) +
                       " " + hex64(st.digest) + " " + hex_bytes(st.bytes));
        if (!opt.truncate_after.empty() && st.name == opt.truncate_after)
            return [&] {
                std::string out;
                for (const auto &line : body) out += line + "\n";
                return out;
            }();
    }
    if (!opt.truncate_after.empty()) throw std::runtime_error("unknown truncate state");
    body.push_back("winner token=" + std::to_string(c.winner.token) +
                   " top1_token=" + std::to_string(c.winner.token) +
                   " top1_bits=" + hex32(c.winner.top1_bits) +
                   " top2_token=" + std::to_string(c.winner.top2_token) +
                   " top2_bits=" + hex32(c.winner.top2_bits) +
                   " ties=" + std::to_string(c.winner.ties));
    std::string payload;
    for (const auto &line : body) payload += line + "\n";
    if (opt.omit_trailer) return payload;
    const uint64_t sum = fnv1a(payload);
    return payload + "END\nchecksum " + hex64(sum) + "\n";
}

void write_file(const std::string &path, const std::string &data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!out) throw std::runtime_error("write failed " + path);
}

std::string read_file(const std::string &path, size_t max_bytes, bool &too_big) {
    too_big = false;
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (data.size() > max_bytes) too_big = true;
    return data;
}

// ----------------------------- capture parser -----------------------------

enum class PStatus { Ok, Truncated, Corrupt, Invalid, Incomparable };

struct ParseOutcome {
    PStatus status = PStatus::Invalid;
    std::string reason;
    Capture capture;
};

std::vector<std::string> split_lines(const std::string &data, bool &trailing_newline) {
    std::vector<std::string> lines;
    std::string cur;
    for (char ch : data) {
        if (ch == '\n') {
            lines.push_back(cur);
            cur.clear();
        } else {
            cur += ch;
        }
    }
    trailing_newline = cur.empty();
    if (!cur.empty()) lines.push_back(cur);
    return lines;
}

bool parse_winner_line(const std::string &line, WinnerRec &w, bool &ok) {
    ok = false;
    std::istringstream in(line);
    std::string tag;
    if (!(in >> tag) || tag != "winner") return false;
    std::string tok_s, top1_s, top1b_s, top2_s, top2b_s, ties_s;
    if (!(in >> tok_s >> top1_s >> top1b_s >> top2_s >> top2b_s >> ties_s)) return false;
    std::string extra;
    if (in >> extra) return false;
    auto field = [](const std::string &s, const char *name, std::string &out) {
        std::string prefix = std::string(name) + "=";
        if (s.rfind(prefix, 0) != 0) return false;
        out = s.substr(prefix.size());
        return true;
    };
    std::string tok_v, top1_v, top1b_v, top2_v, top2b_v, ties_v;
    if (!field(tok_s, "token", tok_v) || !field(top1_s, "top1_token", top1_v) ||
        !field(top1b_s, "top1_bits", top1b_v) || !field(top2_s, "top2_token", top2_v) ||
        !field(top2b_s, "top2_bits", top2b_v) || !field(ties_s, "ties", ties_v))
        return false;
    try {
        w.token = parse_unsigned(tok_v, 129279);
        const uint32_t top1 = parse_unsigned(top1_v, 129279);
        if (top1 != w.token) return false;
        w.top1_bits = parse_hex32(top1b_v);
        w.top2_token = parse_unsigned(top2_v, 129279);
        w.top2_bits = parse_hex32(top2b_v);
        w.ties = parse_unsigned(ties_v, 8);
    } catch (const std::exception &) {
        return false;
    }
    ok = true;
    return true;
}

ParseOutcome load_capture(const std::string &path) {
    ParseOutcome out;
    bool too_big = false;
    std::string data;
    try {
        data = read_file(path, 1u << 20, too_big);
    } catch (const std::exception &e) {
        out.status = PStatus::Invalid;
        out.reason = e.what();
        return out;
    }
    if (too_big) {
        out.status = PStatus::Invalid;
        out.reason = "file exceeds 1 MiB bound";
        return out;
    }
    if (data.empty()) {
        out.status = PStatus::Truncated;
        out.reason = "empty capture";
        return out;
    }
    for (unsigned char ch : data) {
        if (ch == 0 || (ch < 0x20 && ch != '\n' && ch != '\t') || ch >= 0x7f) {
            out.status = PStatus::Invalid;
            out.reason = "non-printable byte in capture";
            return out;
        }
    }
    if (data.size() < 6 || data.compare(0, 6, "HMFD1\n") != 0) {
        if (std::string_view(data).substr(0, std::min<size_t>(data.size(), 6)) ==
            std::string_view("HMFD1\n").substr(0, std::min<size_t>(data.size(), 6))) {
            out.status = PStatus::Truncated;
            out.reason = "truncated magic";
        } else {
            out.status = PStatus::Invalid;
            out.reason = "bad magic";
        }
        return out;
    }
    bool trailing_newline = false;
    std::vector<std::string> lines = split_lines(data, trailing_newline);
    if (lines.empty() || lines[0] != "HMFD1") {
        out.status = PStatus::Invalid;
        out.reason = "bad header";
        return out;
    }
    if (!trailing_newline) {
        out.status = PStatus::Truncated;
        out.reason = "incomplete final line";
        return out;
    }
    // Remove trailing empty line produced by final newline.
    if (!lines.empty() && lines.back().empty()) lines.pop_back();

    size_t end_idx = lines.size();
    for (size_t i = 1; i < lines.size(); ++i) {
        if (lines[i] == "END") {
            end_idx = i;
            break;
        }
    }
    if (end_idx == lines.size()) {
        out.status = PStatus::Truncated;
        out.reason = "missing END/checksum trailer";
        return out;
    }
    if (end_idx + 1 >= lines.size()) {
        out.status = PStatus::Truncated;
        out.reason = "missing checksum after END";
        return out;
    }
    if (end_idx + 2 != lines.size()) {
        out.status = PStatus::Invalid;
        out.reason = "records after checksum";
        return out;
    }
    {
        size_t prefix_bytes = 0;
        for (size_t i = 0; i <= end_idx; ++i) prefix_bytes += lines[i].size() + 1;
        // Bytes before the END line only.
        prefix_bytes -= lines[end_idx].size() + 1;
        const uint64_t got = fnv1a(reinterpret_cast<const uint8_t *>(data.data()), prefix_bytes);
        const std::string &cs = lines[end_idx + 1];
        if (cs.rfind("checksum ", 0) != 0) {
            out.status = PStatus::Invalid;
            out.reason = "malformed checksum line";
            return out;
        }
        uint64_t want = 0;
        try {
            want = parse_hex64(cs.substr(9));
        } catch (const std::exception &) {
            out.status = PStatus::Invalid;
            out.reason = "malformed checksum";
            return out;
        }
        if (got != want) {
            out.status = PStatus::Corrupt;
            out.reason = "file checksum mismatch";
            return out;
        }
    }

    Capture cap;
    try {
        for (size_t i = 1; i < end_idx; ++i) {
            const std::string &line = lines[i];
            if (line.rfind("state ", 0) == 0) {
                std::istringstream in(line);
                std::string tag, name, kind, digest_s, hex_s, extra;
                unsigned count = 0;
                if (!(in >> tag >> name >> kind >> count >> digest_s >> hex_s) || (in >> extra))
                    throw std::runtime_error("malformed state line");
                State st;
                st.name = name;
                st.kind = kind;
                st.count = count;
                if (kind != "bf16" && kind != "fp32") throw std::runtime_error("bad state kind");
                const unsigned width = kind == "bf16" ? 2u : 4u;
                if (count == 0 || count > 64 || hex_s.size() != size_t(count) * width * 2)
                    throw std::runtime_error("bad state length");
                if (!parse_hex_bytes(hex_s, st.bytes)) throw std::runtime_error("bad hex bytes");
                st.digest = parse_hex64(digest_s);
                if (fnv1a(st.bytes) != st.digest) {
                    out.status = PStatus::Corrupt;
                    out.reason = "state digest mismatch";
                    return out;
                }
                for (const auto &old : cap.states)
                    if (old.name == st.name) throw std::runtime_error("duplicate state");
                cap.states.push_back(st);
            } else if (line.rfind("winner ", 0) == 0) {
                if (cap.has_winner) throw std::runtime_error("duplicate winner");
                bool ok = false;
                WinnerRec w{};
                if (!parse_winner_line(line, w, ok) || !ok)
                    throw std::runtime_error("malformed winner line");
                cap.winner = w;
                cap.has_winner = true;
            } else {
                const size_t sp = line.find(' ');
                if (sp == std::string::npos || sp == 0)
                    throw std::runtime_error("malformed field line");
                const std::string key = line.substr(0, sp);
                const std::string val = line.substr(sp + 1);
                if (val.empty()) throw std::runtime_error("empty field value");
                if (cap.f.contains(key)) throw std::runtime_error("duplicate field");
                cap.f.emplace(key, val);
            }
        }
    } catch (const std::exception &e) {
        out.status = PStatus::Invalid;
        out.reason = e.what();
        return out;
    }

    // Required scalar keys exactly; strict allowlist catches tamper/shape drift.
    for (const auto &key : expected_keys())
        if (!cap.f.contains(key)) {
            out.status = PStatus::Invalid;
            out.reason = "missing field " + key;
            return out;
        }
    for (const auto &[key, val] : cap.f) {
        (void)val;
        if (std::find(expected_keys().begin(), expected_keys().end(), key) == expected_keys().end()) {
            out.status = PStatus::Invalid;
            out.reason = "unknown field " + key;
            return out;
        }
    }

    // Header / option validation.
    bool fields_ok = true;
    std::string field_err;
    auto need = [&](bool cond, const char *msg) {
        if (fields_ok && !cond) {
            fields_ok = false;
            field_err = msg;
        }
    };
    try {
        const std::string &schema = cap.f.at("schema");
        need(schema == kSchema, "schema mismatch");
        const std::string &mode = cap.f.at("mode");
        need(mode == "non_spec" || mode == "k3", "bad mode");
        const unsigned sessions = parse_unsigned(cap.f.at("sessions"), 8);
        need(sessions >= 1 && sessions <= 8, "bad sessions");
        need(cap.f.at("dtype") == kDtype, "dtype mismatch");
        need(cap.f.at("fixture") == kFixture, "fixture mismatch");
        need(cap.f.at("tier1") == "off", "tier1 mismatch");
        need(parse_unsigned(cap.f.at("focal_slot"), 0) == 0, "focal_slot");
        need(parse_unsigned(cap.f.at("focal_row"), 0) == 0, "focal_row");
        need(parse_unsigned(cap.f.at("focal_pos"), 1000000) <= 1000000, "focal_pos");
        need(parse_unsigned(cap.f.at("focal_token"), 129279) < 129280, "focal_token");
        (void)parse_hex64(cap.f.at("history_tag"));
        (void)parse_hex64(cap.f.at("weights_tag"));
        const unsigned grant = parse_unsigned(cap.f.at("draft_grant"), 3);
        need(mode == "k3" ? grant == 3 : grant == 0, "draft_grant/mode");
        // Head token list exact synthetic schema.
        {
            std::stringstream hs(cap.f.at("head_tokens"));
            std::string item;
            std::vector<uint32_t> toks;
            while (std::getline(hs, item, ',')) toks.push_back(parse_unsigned(item, 129279));
            bool tok_ok = toks.size() == 8;
            for (unsigned i = 0; i < toks.size() && i < 8; ++i)
                tok_ok &= toks[i] == kSyntheticHeadTokens[i];
            need(tok_ok, "head_tokens schema mismatch");
        }
    } catch (const std::exception &) {
        fields_ok = false;
        field_err = "field parse error";
    }
    if (!fields_ok) {
        out.status = PStatus::Invalid;
        out.reason = field_err;
        return out;
    }

    // Complete file must contain the exact ordered state layout and winner.
    bool layout_ok = cap.has_winner && cap.states.size() == kStateCount;
    std::string layout_err;
    if (cap.states.size() != kStateCount) {
        layout_err = "state count " + std::to_string(cap.states.size());
    } else {
        for (size_t i = 0; i < kStateCount; ++i) {
            const auto &st = cap.states[i];
            if (st.name != kStateSchema[i].name || st.kind != kStateSchema[i].kind ||
                st.count != kStateSchema[i].count) {
                layout_ok = false;
                layout_err = "state layout differs at index " + std::to_string(i) + " (" + st.name +
                             ")";
                break;
            }
        }
    }
    if (!cap.has_winner) layout_err = "missing winner record";
    if (!layout_ok) {
        out.status = PStatus::Incomparable;
        out.reason = "layout: " + layout_err;
        return out;
    }

    // Recompute greedy winner from captured logits; reject inconsistent records.
    {
        const State &hl = cap.states[9];
        std::array<float, 8> logits{};
        for (unsigned i = 0; i < 8; ++i) {
            uint32_t u = read_u32_le(hl.bytes.data() + size_t(i) * 4);
            float f = hm::real(u);
            if (!std::isfinite(f)) {
                out.status = PStatus::Corrupt;
                out.reason = "non-finite captured logit";
                return out;
            }
            logits[i] = f;
        }
        const WinnerRec expect = compute_winner(logits);
        if (expect.token != cap.winner.token || expect.top1_bits != cap.winner.top1_bits ||
            expect.top2_token != cap.winner.top2_token ||
            expect.top2_bits != cap.winner.top2_bits || expect.ties != cap.winner.ties) {
            out.status = PStatus::Corrupt;
            out.reason = "winner record inconsistent with head_logits_fp32";
            return out;
        }
    }

    out.status = PStatus::Ok;
    out.capture = std::move(cap);
    return out;
}

// ----------------------------- comparison -----------------------------

struct BitDiff {
    bool valid = false;
    std::string state;
    unsigned byte_index = 0;
    unsigned scalar_index = 0;
    unsigned bit_index = 0;
    std::string a_scalar;
    std::string b_scalar;
};

BitDiff first_state_bit_diff(const State &a, const State &b) {
    BitDiff d;
    if (a.bytes == b.bytes) return d;
    d.valid = true;
    d.state = a.name;
    const unsigned width = a.kind == "fp32" ? 4u : 2u;
    size_t byte = 0;
    while (byte < a.bytes.size() && a.bytes[byte] == b.bytes[byte]) ++byte;
    d.byte_index = unsigned(byte);
    d.scalar_index = unsigned(byte / width);
    const size_t off = size_t(d.scalar_index) * width;
    uint32_t av = width == 4 ? read_u32_le(a.bytes.data() + off)
                             : uint32_t(read_u16_le(a.bytes.data() + off));
    uint32_t bv = width == 4 ? read_u32_le(b.bytes.data() + off)
                             : uint32_t(read_u16_le(b.bytes.data() + off));
    d.a_scalar = scalar_hex(width, av);
    d.b_scalar = scalar_hex(width, bv);
    uint32_t x = av ^ bv;
    assert(x != 0);
    d.bit_index = unsigned(__builtin_ctz(x));
    return d;
}

struct PairResult {
    PStatus status = PStatus::Invalid;
    std::string status_name = "INVALID";
    std::string verdict = "INVALID";
    std::string reason;
    bool comparable = false;
    std::string pair_label;
    bool schedule_diff = false, graph_diff = false, cache_diff = false;
    bool row_shape_diff = false, numeric_diff = false, winner_changed = false;
    bool cache_integrity_broken = false;
    bool digest_agreement = true;
    std::vector<std::string> schedule_fields;
    std::vector<std::string> graph_fields;
    std::vector<std::string> cache_fields;
    std::vector<std::string> row_shape_fields;
    bool has_first = false;
    BitDiff first;
    std::string first_stored;
    bool first_stored_valid = false;
    bool persisted_stored = false, persisted_restored = false;
    bool head_logits_equal = false;
    bool dispatch_order_diff = false, dispatch_launch_diff = false;
    std::string dispatch_a, dispatch_b;
    bool live_eq_stored_a = false, live_eq_stored_b = false;
    bool stored_eq_restored_a = false, stored_eq_restored_b = false;
    WinnerRec winner_a{}, winner_b{};
    std::vector<std::string> unequal_states;
};

bool same_bytes(const State &a, const State &b) { return a.bytes == b.bytes; }

void collect_field_diffs(const Capture &a, const Capture &b, const std::string &prefix,
                         std::vector<std::string> &out) {
    for (const auto &key : expected_keys()) {
        if (key.rfind(prefix, 0) != 0) continue;
        if (a.f.at(key) != b.f.at(key)) out.push_back(key.substr(prefix.size()));
    }
}

const State &state_named(const Capture &c, const char *name) {
    for (const auto &st : c.states)
        if (st.name == name) return st;
    throw std::runtime_error(std::string("missing state ") + name);
}

void classify_dispatch(const Capture &a, const Capture &b, const BitDiff &d, PairResult &r) {
    const std::string &name = d.state;
    auto set_pair = [&](const char *akey, const char *bkey, const char *aord, const char *bord) {
        const std::string &la = a.f.at(akey), &lb = b.f.at(bkey);
        const std::string &oa = a.f.at(aord), &ob = b.f.at(bord);
        r.dispatch_launch_diff = (la != lb);
        r.dispatch_order_diff = (oa != ob);
        r.dispatch_a = oa + "/" + la;
        r.dispatch_b = ob + "/" + lb;
    };
    if (name == "hc_mix_fp32") {
        set_pair("row_shape.hc_launch", "row_shape.hc_launch", "row_shape.hc_order",
                 "row_shape.hc_order");
    } else if (name == "fp8_q_a_kv_stored_bf16") {
        set_pair("row_shape.fp8_q_a_launch", "row_shape.fp8_q_a_launch",
                 "row_shape.fp8_q_a_order", "row_shape.fp8_q_a_order");
    } else if (name == "fp8_q_b_stored_bf16") {
        set_pair("row_shape.fp8_q_b_launch", "row_shape.fp8_q_b_launch",
                 "row_shape.fp8_q_b_order", "row_shape.fp8_q_b_order");
    } else if (name == "fp8_wo_a_stored_bf16") {
        set_pair("row_shape.fp8_wo_a_launch", "row_shape.fp8_wo_a_launch",
                 "row_shape.fp8_wo_a_order", "row_shape.fp8_wo_a_order");
    } else if (name == "head_logits_fp32") {
        set_pair("row_shape.head_launch", "row_shape.head_launch", "row_shape.head_order",
                 "row_shape.head_order");
        r.dispatch_launch_diff =
            r.dispatch_launch_diff || a.f.at("row_shape.head_batch_rows") !=
                                           b.f.at("row_shape.head_batch_rows");
        r.dispatch_a = a.f.at("row_shape.head_order") + "/rows=" +
                       a.f.at("row_shape.head_batch_rows");
        r.dispatch_b = b.f.at("row_shape.head_order") + "/rows=" +
                       b.f.at("row_shape.head_batch_rows");
    } else {
        r.dispatch_a = "no_kernel_dispatch";
        r.dispatch_b = "no_kernel_dispatch";
    }
}

PairResult analyze_pair(const Capture &a, const Capture &b) {
    PairResult r;
    r.status = PStatus::Ok;
    r.status_name = "OK";
    r.comparable = true;
    r.pair_label = a.f.at("mode") + "/" + a.f.at("sessions") + " vs " + b.f.at("mode") + "/" +
                   b.f.at("sessions");

    // Pairing contract: same logical focal identity, same session count, same
    // dtype/fixture/options; mode may be non_spec vs k3 or same-mode control.
    auto incomparable = [&](const std::string &why) {
        r.status = PStatus::Incomparable;
        r.status_name = "INCOMPARABLE";
        r.verdict = "INCOMPARABLE";
        r.reason = why;
        r.comparable = false;
        return r;
    };
    const bool mode_a_k3 = a.f.at("mode") == "k3";
    const bool mode_b_k3 = b.f.at("mode") == "k3";
    const bool mode_pair = (mode_a_k3 != mode_b_k3) ||
                           (a.f.at("mode") == b.f.at("mode"));
    if (!mode_pair || a.f.at("draft_grant") != (mode_a_k3 ? "3" : "0") ||
        b.f.at("draft_grant") != (mode_b_k3 ? "3" : "0")) {
        r.status = PStatus::Invalid;
        r.status_name = "INVALID";
        r.verdict = "INVALID";
        r.reason = "mode/draft_grant contract";
        r.comparable = false;
        return r;
    }
    static const char *kIdentityKeys[] = {
        "schema", "dtype", "fixture", "tier1", "focal_slot", "focal_row",
        "focal_pos", "focal_token", "history_tag", "weights_tag", "head_tokens", "sessions",
    };
    for (const char *key : kIdentityKeys)
        if (a.f.at(key) != b.f.at(key)) return incomparable(std::string(key) + " differs");

    collect_field_diffs(a, b, "schedule.", r.schedule_fields);
    collect_field_diffs(a, b, "graph.", r.graph_fields);
    collect_field_diffs(a, b, "cache.", r.cache_fields);
    collect_field_diffs(a, b, "row_shape.", r.row_shape_fields);
    r.schedule_diff = !r.schedule_fields.empty();
    r.graph_diff = !r.graph_fields.empty();
    r.cache_diff = !r.cache_fields.empty();
    r.row_shape_diff = !r.row_shape_fields.empty();

    r.live_eq_stored_a = same_bytes(state_named(a, "x_norm_live_bf16"),
                                   state_named(a, "x_norm_stored_bf16"));
    r.live_eq_stored_b = same_bytes(state_named(b, "x_norm_live_bf16"),
                                   state_named(b, "x_norm_stored_bf16"));
    r.stored_eq_restored_a = same_bytes(state_named(a, "x_norm_stored_bf16"),
                                        state_named(a, "x_norm_restored_bf16"));
    r.stored_eq_restored_b = same_bytes(state_named(b, "x_norm_stored_bf16"),
                                        state_named(b, "x_norm_restored_bf16"));
    r.cache_integrity_broken = !r.live_eq_stored_a || !r.live_eq_stored_b ||
                               !r.stored_eq_restored_a || !r.stored_eq_restored_b;
    if (r.cache_integrity_broken) r.cache_diff = true;

    std::array<bool, kStateCount> state_equal{};
    for (size_t i = 0; i < kStateCount; ++i) {
        const State &sa = a.states[i], &sb = b.states[i];
        const bool dig_eq = sa.digest == sb.digest;
        const bool bytes_eq = same_bytes(sa, sb);
        if (dig_eq != bytes_eq) {
            r.digest_agreement = false;
            r.status = PStatus::Corrupt;
            r.status_name = "CORRUPT";
            r.verdict = "CORRUPT";
            r.reason = "digest screening disagrees with direct byte comparison at " + sa.name;
            r.comparable = false;
            return r;
        }
        state_equal[i] = bytes_eq;
        if (!bytes_eq) {
            r.unequal_states.push_back(sa.name);
            if (!r.has_first) {
                r.has_first = true;
                r.first = first_state_bit_diff(sa, sb);
            }
        }
    }
    r.head_logits_equal = state_equal[9];
    static const char *kStoredNames[] = {
        "fp8_q_a_kv_stored_bf16", "fp8_q_b_stored_bf16",
        "fp8_wo_a_stored_bf16", "x_norm_stored_bf16",
    };
    for (size_t i = 0; i < kStateCount; ++i) {
        const std::string &nm = a.states[i].name;
        bool is_stored = false;
        for (const char *n : kStoredNames)
            if (nm == n) is_stored = true;
        if (is_stored && !state_equal[i]) {
            r.first_stored = nm;
            r.first_stored_valid = true;
            break;
        }
    }
    r.persisted_stored = r.first_stored_valid;
    for (const char *n : kStoredNames)
        if (!same_bytes(state_named(a, n), state_named(b, n))) r.persisted_stored = true;
    r.persisted_restored = !state_equal[8];
    r.numeric_diff = r.has_first;

    // Head logits state is index 9; winners were validated against it on load.
    r.winner_a = a.winner;
    r.winner_b = b.winner;
    r.winner_changed = r.winner_a.token != r.winner_b.token;

    if (!r.numeric_diff) {
        if (r.winner_changed) {
            r.status = PStatus::Corrupt;
            r.status_name = "CORRUPT";
            r.verdict = "CORRUPT";
            r.reason = "winner changed with no unequal state";
            r.comparable = false;
            return r;
        }
        r.verdict = (r.schedule_diff || r.graph_diff || r.cache_diff || r.row_shape_diff)
                        ? "NO_NUMERIC_DIFFERENCE"
                        : "IDENTICAL";
        return r;
    }

    // Attribute the earliest unequal state. Inputs are equal when all prior
    // states are equal (true by construction of first); embed_expand is the
    // external operand boundary and therefore an input difference.
    const std::string &first_name = r.first.state;
    if (first_name == "embed_expand_bf16") {
        r.verdict = "FIRST_DIFFERENCE_INPUT";
    } else if (first_name == "x_norm_stored_bf16" && state_equal[6]) {
        r.verdict = "FIRST_DIFFERENCE_CACHE_STORAGE";
    } else if (first_name == "x_norm_restored_bf16" && state_equal[7]) {
        r.verdict = "FIRST_DIFFERENCE_CACHE_RESTORE";
    } else {
        bool any_bf16_diff = false;
        for (size_t i = 0; i < kStateCount; ++i)
            if (!state_equal[i] && a.states[i].kind == "bf16") any_bf16_diff = true;
        const bool first_is_fp32 = r.first.state.find("fp32") != std::string::npos;
        if (first_is_fp32 && !any_bf16_diff && r.head_logits_equal && !r.winner_changed) {
            r.verdict = "FIRST_DIFFERENCE_TRANSIENT";
        } else {
            classify_dispatch(a, b, r.first, r);
            const bool head_input_equal = state_equal[8]; // restored projection is head input
            const bool inputs_equal =
                first_name != "head_logits_fp32" || head_input_equal;
            if (r.dispatch_order_diff && inputs_equal)
                r.verdict = "FIRST_DIFFERENCE_DISPATCH_ATTRIBUTABLE";
            else
                r.verdict = "FIRST_DIFFERENCE_UNEXPLAINED";
        }
    }
    return r;
}

std::string format_state_diff(const BitDiff &d) {
    if (!d.valid) return "none";
    std::ostringstream os;
    os << d.state << " scalar=" << d.scalar_index << " bit=" << d.bit_index
       << " byte=" << d.byte_index << " a=" << d.a_scalar << " b=" << d.b_scalar;
    return os.str();
}

void print_fields(const char *label, const std::vector<std::string> &fields) {
    std::cout << label << "=" << (fields.empty() ? "none" : "");
    if (!fields.empty()) {
        for (size_t i = 0; i < fields.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << fields[i];
        }
    }
    std::cout << "\n";
}

void print_result(const PairResult &r) {
    std::cout << "status: " << r.status_name << "\n";
    if (!r.reason.empty()) std::cout << "reason: " << r.reason << "\n";
    std::cout << "verdict: " << r.verdict << "\n";
    if (!r.comparable) {
        std::cout << "comparable: no\n";
        std::cout << "note: no comparison or winner conclusion\n";
        return;
    }
    std::cout << "comparable: yes\n";
    std::cout << "pair: " << r.pair_label << "\n";
    std::string cls;
    auto add_cls = [&](const char *x) {
        if (!cls.empty()) cls += ", ";
        cls += x;
    };
    if (r.schedule_diff) add_cls("SCHEDULE_DIFF");
    if (r.graph_diff) add_cls("GRAPH_DIFF");
    if (r.cache_diff) add_cls("CACHE_DIFF");
    if (r.row_shape_diff) add_cls("ROW_SHAPE_DIFF");
    if (r.numeric_diff) add_cls("NUMERICAL_DIFF");
    if (r.winner_changed) add_cls("WINNER_CHANGED");
    std::cout << "classification: " << (cls.empty() ? "NONE" : cls) << "\n";
    print_fields("schedule_diff_fields", r.schedule_fields);
    print_fields("graph_diff_fields", r.graph_fields);
    print_fields("cache_diff_fields", r.cache_fields);
    print_fields("row_shape_diff_fields", r.row_shape_fields);
    std::cout << "first_unequal_state: "
              << (r.has_first ? format_state_diff(r.first) : "none") << "\n";
    std::cout << "first_unequal_stored_projection: "
              << (r.first_stored_valid ? r.first_stored : "none") << "\n";
    std::cout << "unequal_states: ";
    if (r.unequal_states.empty()) std::cout << "none";
    else {
        for (size_t i = 0; i < r.unequal_states.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << r.unequal_states[i];
        }
    }
    std::cout << "\n";
    if (r.has_first) {
        std::cout << "dispatch_order_diff: " << (r.dispatch_order_diff ? "yes" : "no");
        if (!r.dispatch_a.empty()) std::cout << " a=" << r.dispatch_a << " b=" << r.dispatch_b;
        std::cout << "\n";
        std::cout << "dispatch_launch_diff: " << (r.dispatch_launch_diff ? "yes" : "no") << "\n";
    }
    std::cout << "persisted_to_stored_projection: " << (r.persisted_stored ? "yes" : "no") << "\n";
    std::cout << "persisted_to_restored: " << (r.persisted_restored ? "yes" : "no") << "\n";
    std::cout << "cache_integrity_broken: " << (r.cache_integrity_broken ? "yes" : "no") << "\n";
    std::cout << "checkpoint_live_eq_stored: a=" << (r.live_eq_stored_a ? "yes" : "no")
              << " b=" << (r.live_eq_stored_b ? "yes" : "no") << "\n";
    std::cout << "checkpoint_stored_eq_restored: a=" << (r.stored_eq_restored_a ? "yes" : "no")
              << " b=" << (r.stored_eq_restored_b ? "yes" : "no") << "\n";
    std::cout << "head_logits_equal: " << (r.head_logits_equal ? "yes" : "no") << "\n";
    std::cout << "winner: token_a=" << r.winner_a.token << " token_b=" << r.winner_b.token
              << " changed=" << (r.winner_changed ? "yes" : "no")
              << " top1_a=" << hex32(r.winner_a.top1_bits) << " top1_b=" << hex32(r.winner_b.top1_bits)
              << " top2_a=" << r.winner_a.top2_token << ":" << hex32(r.winner_a.top2_bits)
              << " top2_b=" << r.winner_b.top2_token << ":" << hex32(r.winner_b.top2_bits)
              << " ties_a=" << r.winner_a.ties << " ties_b=" << r.winner_b.ties << "\n";
    std::cout << "digest_agreement: " << (r.digest_agreement ? "yes" : "no") << "\n";
}

PairResult compare_files(const std::string &path_a, const std::string &path_b) {
    ParseOutcome pa = load_capture(path_a);
    ParseOutcome pb = load_capture(path_b);
    auto failed = [&](PStatus st, const std::string &why, const std::string &name) {
        PairResult r;
        r.status = st;
        r.status_name = name;
        r.verdict = name;
        r.reason = why;
        r.comparable = false;
        return r;
    };
    if (pa.status == PStatus::Truncated || pb.status == PStatus::Truncated) {
        const ParseOutcome &bad = pa.status == PStatus::Truncated ? pa : pb;
        return failed(PStatus::Truncated, bad.reason, "TRUNCATED");
    }
    if (pa.status == PStatus::Corrupt || pb.status == PStatus::Corrupt) {
        const ParseOutcome &bad = pa.status == PStatus::Corrupt ? pa : pb;
        return failed(PStatus::Corrupt, bad.reason, "CORRUPT");
    }
    if (pa.status == PStatus::Incomparable || pb.status == PStatus::Incomparable) {
        const ParseOutcome &bad = pa.status == PStatus::Incomparable ? pa : pb;
        return failed(PStatus::Incomparable, bad.reason, "INCOMPARABLE");
    }
    if (pa.status != PStatus::Ok || pb.status != PStatus::Ok) {
        const ParseOutcome &bad = pa.status != PStatus::Ok ? pa : pb;
        return failed(PStatus::Invalid, bad.reason, "INVALID");
    }
    return analyze_pair(pa.capture, pb.capture);
}

// ----------------------------- selftest -----------------------------

struct CheckFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};
void check(bool cond, const std::string &msg) {
    if (!cond) throw CheckFailure(msg);
}
void check_contains(const std::string &s, const std::string &needle, const std::string &ctx) {
    if (s.find(needle) == std::string::npos)
        throw CheckFailure(ctx + ": expected [" + needle + "] in [" + s + "]");
}

struct TempDir {
    std::string path;
    TempDir() {
        char tmpl[] = "/tmp/d75-selftest-XXXXXX";
        char *p = mkdtemp(tmpl);
        if (!p) throw CheckFailure("mkdtemp failed");
        path = p;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

std::string corrupt_winner_checksum(const std::string &path) {
    bool too_big = false;
    std::string data = read_file(path, 1u << 20, too_big);
    const size_t end_pos = data.find("\nEND\n");
    if (end_pos == std::string::npos) throw CheckFailure("no END");
    std::string body = data.substr(0, end_pos + 1);
    const size_t wpos = body.find("winner token=");
    if (wpos == std::string::npos) throw CheckFailure("no winner line");
    // Rewrite token=... and top1_token=... to a lower token while keeping the
    // recomputed file checksum, so only winner/logit consistency can catch it.
    const std::string from = "winner token=";
    size_t tok_begin = wpos + from.size();
    size_t tok_end = body.find(' ', tok_begin);
    body.replace(tok_begin, tok_end - tok_begin, "11");
    const std::string top1 = "top1_token=";
    size_t t1 = body.find(top1, wpos);
    size_t t1b = t1 + top1.size();
    size_t t1e = body.find(' ', t1b);
    body.replace(t1b, t1e - t1b, "11");
    return body + "END\nchecksum " + hex64(fnv1a(body)) + "\n";
}

int run_selftest(const std::string &dir_override) {
    TempDir tmp;
    const std::string dir = dir_override.empty() ? tmp.path : dir_override;
    if (!dir_override.empty()) std::filesystem::create_directories(dir);
    auto path = [&](const std::string &name) { return dir + "/" + name; };

    // Fixture checks from independent hand calculation (cycle/a64 values).
    check(hc_dot_raw(1) == 0x1p-25f, "hc one-row raw dot must be 2^-25");
    check(hm::bits(hc_dot_raw(1)) == kTinyBits, "hc one-row raw bits");
    for (unsigned m : {2u, 4u, 8u, 16u, 32u}) {
        check(hm::bits(hc_dot_raw(m)) == 0u, "hc multi-row raw dot must be zero");
        check(hm::bits(hc_mix(m)) == 0u, "hc multi-row mix must be zero");
    }
    check(hm::bits(hc_mix(1)) == kTinyBits, "hc one-row mix bits");
    check(fp8_proj_qkv(1, 160) == 0x0000u, "FP8 Q_A/KV M=1 gemv tree");
    check(fp8_proj_qkv(4, 160) == kFp8TinyBf16, "FP8 Q_A/KV M=4 small gemm");
    check(fp8_proj_qkv(1, 40) == 0x0000u, "FP8 Q_B M=1 gemv tree");
    check(fp8_proj_qkv(4, 40) == kFp8TinyBf16, "FP8 Q_B M=4 small gemm");
    check(fp8_proj_wo_a(1) == 0x0000u, "FP8 WO_A M=1 grouped gemv");
    check(fp8_proj_wo_a(16) == 0x0000u, "FP8 WO_A M=16 grouped rows");
    check(fp8_proj_wo_a(17) == kFp8TinyBf16, "FP8 WO_A M=17 tile");
    check(fp8_proj_wo_a(32) == kFp8TinyBf16, "FP8 WO_A M=32 tile");

    auto cap_path = [&](const std::string &name, const Scenario &s,
                        const WriteOptions &opt = {}) {
        const std::string p = path(name);
        write_file(p, serialize(build_capture(s), opt));
        return p;
    };
    auto run_pair = [&](const std::string &name, const std::string &pa, const std::string &pb) {
        std::ostringstream oss;
        std::streambuf *old = std::cout.rdbuf(oss.rdbuf());
        PairResult r = compare_files(pa, pb);
        print_result(r);
        std::cout.rdbuf(old);
        const std::string out = oss.str();
        write_file(path(name + ".out"), out);
        return std::make_pair(r, out);
    };

    int passed = 0;
    auto ok = [&](const std::string &name) {
        ++passed;
        std::cout << "PASS " << name << "\n";
    };

    // 1. Same-input self replay is identical.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        const std::string p1 = cap_path("self_a.cap", a);
        const std::string p2 = cap_path("self_b.cap", a);
        auto [r, out] = run_pair("self", p1, p2);
        check(r.status == PStatus::Ok && r.verdict == "IDENTICAL", "self identical");
        check(!r.has_first && !r.winner_changed, "self no diff/winner");
        check(r.winner_a.token == 41, "self winner 41");
        check(r.schedule_fields.empty() && r.graph_fields.empty() && r.cache_fields.empty() &&
                  r.row_shape_fields.empty(),
              "self metadata equal");
        ok("same_input_identical");
    }

    // 2. Same-input placebo: non-spec N=2 (M=2) vs K3 N=2 (M=8). Schedule,
    // graph key and row shape differ; arithmetic orders match; no numeric diff.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.mode = Mode::K3;
        const std::string pa = cap_path("placebo2_a.cap", a);
        const std::string pb = cap_path("placebo2_b.cap", b);
        auto [r, out] = run_pair("placebo2", pa, pb);
        check(r.status == PStatus::Ok, "placebo2 ok");
        check(r.verdict == "NO_NUMERIC_DIFFERENCE", "placebo2 verdict");
        check(!r.has_first && !r.numeric_diff, "placebo2 no numeric diff");
        check(r.schedule_diff && r.graph_diff && r.row_shape_diff, "placebo2 metadata diffs");
        check(!r.cache_diff && !r.cache_integrity_broken, "placebo2 cache equal");
        check(r.winner_a.token == 41 && r.winner_b.token == 41 && !r.winner_changed,
              "placebo2 winner 41");
        check_contains(out, "classification: SCHEDULE_DIFF, GRAPH_DIFF, ROW_SHAPE_DIFF",
                       "placebo2 classification");
        ok("placebo_n2_non_spec_vs_k3");
    }

    // 3. Same-input placebo N=4 (M=4 vs M=16).
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 4;
        Scenario b = a;
        b.mode = Mode::K3;
        const std::string pa = cap_path("placebo4_a.cap", a);
        const std::string pb = cap_path("placebo4_b.cap", b);
        auto [r, out] = run_pair("placebo4", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "NO_NUMERIC_DIFFERENCE", "placebo4 verdict");
        check(!r.has_first && r.winner_a.token == 41 && r.winner_b.token == 41,
              "placebo4 no diff");
        ok("placebo_n4_non_spec_vs_k3");
    }

    // 4. Natural paired N=1: M=1 vs M=4. First unequal HC, dispatch order
    // differs, stored/restored differ, winner flips 23 -> 41.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 1;
        Scenario b = a;
        b.mode = Mode::K3;
        const std::string pa = cap_path("n1_a.cap", a);
        const std::string pb = cap_path("n1_b.cap", b);
        auto [r, out] = run_pair("n1", pa, pb);
        check(r.status == PStatus::Ok, "n1 ok");
        check(r.verdict == "FIRST_DIFFERENCE_DISPATCH_ATTRIBUTABLE", "n1 verdict");
        check(r.has_first && r.first.state == "hc_mix_fp32" && r.first.scalar_index == 0 &&
                  r.first.a_scalar == "33000000" && r.first.b_scalar == "00000000" &&
                  r.first.byte_index == 3 && r.first.bit_index == 24,
              "n1 first hc");
        check(r.dispatch_order_diff && r.dispatch_launch_diff, "n1 hc dispatch");
        check(r.first_stored_valid && r.first_stored == "fp8_q_a_kv_stored_bf16",
              "n1 first stored");
        check(r.persisted_stored && r.persisted_restored, "n1 persistence");
        check(r.live_eq_stored_a && r.live_eq_stored_b && r.stored_eq_restored_a &&
                  r.stored_eq_restored_b,
              "n1 checkpoint integrity");
        check(!r.head_logits_equal && r.winner_changed, "n1 winner changed");
        check(r.winner_a.token == 23 && r.winner_b.token == 41, "n1 winner ids");
        check(r.graph_diff, "n1 graph shape/key differs");
        check(r.schedule_diff && r.row_shape_diff, "n1 metadata diffs");
        check_contains(out,
                       "first_unequal_state: hc_mix_fp32 scalar=0 bit=24 byte=3 a=33000000 b=00000000",
                       "n1 output first");
        check_contains(out, "winner: token_a=23 token_b=41 changed=yes", "n1 output winner");
        ok("natural_n1_non_spec_vs_k3");
    }

    // 5. Natural paired N=8: M=8 vs M=32. First unequal FP8 WO_A (16/17
    // threshold), dispatch order differs, winner flips 41 -> 37.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 8;
        Scenario b = a;
        b.mode = Mode::K3;
        const std::string pa = cap_path("n8_a.cap", a);
        const std::string pb = cap_path("n8_b.cap", b);
        auto [r, out] = run_pair("n8", pa, pb);
        check(r.status == PStatus::Ok, "n8 ok");
        check(r.verdict == "FIRST_DIFFERENCE_DISPATCH_ATTRIBUTABLE", "n8 verdict");
        check(r.has_first && r.first.state == "fp8_wo_a_stored_bf16" &&
                  r.first.a_scalar == "0000" && r.first.b_scalar == "3300",
              "n8 first wo_a");
        check(r.dispatch_order_diff, "n8 wo_a order");
        check(r.first_stored_valid && r.first_stored == "fp8_wo_a_stored_bf16",
              "n8 first stored");
        check(r.winner_a.token == 41 && r.winner_b.token == 37 && r.winner_changed,
              "n8 winner ids");
        check(r.persisted_stored && r.persisted_restored, "n8 persistence");
        check_contains(out, "winner: token_a=41 token_b=37 changed=yes", "n8 output winner");
        ok("natural_n8_non_spec_vs_k3");
    }

    // 6. Controlled transient: FP32 low bit in hc_mix rounds away at BF16.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.inject = Injection::HcFp32LowBit;
        const std::string pa = cap_path("transient_a.cap", a);
        const std::string pb = cap_path("transient_b.cap", b);
        auto [r, out] = run_pair("transient", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "FIRST_DIFFERENCE_TRANSIENT",
              "transient verdict");
        check(r.has_first && r.first.state == "hc_mix_fp32" && r.first.bit_index == 0,
              "transient first");
        check(!r.first_stored_valid && !r.persisted_stored && !r.persisted_restored,
              "transient not persisted");
        check(r.head_logits_equal && !r.winner_changed && r.winner_a.token == 41 &&
                  r.winner_b.token == 41,
              "transient winner equal");
        check_contains(out, "first_unequal_stored_projection: none", "transient output");
        ok("inject_transient_fp32_rounds_away");
    }

    // 7. Controlled visible HC divergence on N=2 placebo: dispatch launch differs
    // but arithmetic order matches, so attribution must be rejected; it persists
    // through stored/restored/head/winner (41 -> 23).
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.mode = Mode::K3;
        b.inject = Injection::HcVisibleTiny;
        const std::string pa = cap_path("hcvis_a.cap", a);
        const std::string pb = cap_path("hcvis_b.cap", b);
        auto [r, out] = run_pair("hcvis", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "FIRST_DIFFERENCE_UNEXPLAINED",
              "hcvis verdict unexplained");
        check(r.has_first && r.first.state == "hc_mix_fp32", "hcvis first");
        check(r.dispatch_launch_diff && !r.dispatch_order_diff, "hcvis dispatch no order diff");
        check(r.persisted_stored && r.persisted_restored && r.winner_changed,
              "hcvis persistence");
        check(r.winner_a.token == 41 && r.winner_b.token == 23, "hcvis winner");
        ok("inject_hc_visible_attribution_rejected");
    }

    // 8. Controlled stored projection (checkpoint) bit: live equal, stored and
    // restored differ, head/winner follow; classified cache storage, not arithmetic.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.inject = Injection::StoredProjectionTiny;
        const std::string pa = cap_path("stored_a.cap", a);
        const std::string pb = cap_path("stored_b.cap", b);
        auto [r, out] = run_pair("stored", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "FIRST_DIFFERENCE_CACHE_STORAGE",
              "stored verdict");
        check(r.has_first && r.first.state == "x_norm_stored_bf16", "stored first");
        check(!r.live_eq_stored_b && r.stored_eq_restored_b, "stored integrity b");
        check(r.live_eq_stored_a && r.stored_eq_restored_a, "stored integrity a");
        check(r.cache_diff && !r.dispatch_order_diff, "stored cache classification");
        check(r.persisted_stored && r.persisted_restored && r.winner_changed,
              "stored persistence");
        check(r.winner_a.token == 41 && r.winner_b.token == 23, "stored winner");
        ok("inject_stored_projection_bit");
    }

    // 9. Controlled restore-only bit: stored equal, restored differs -> cache restore.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.inject = Injection::RestoreOnlyTiny;
        const std::string pa = cap_path("restore_a.cap", a);
        const std::string pb = cap_path("restore_b.cap", b);
        auto [r, out] = run_pair("restore", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "FIRST_DIFFERENCE_CACHE_RESTORE",
              "restore verdict");
        check(r.has_first && r.first.state == "x_norm_restored_bf16", "restore first");
        check(r.live_eq_stored_b && !r.stored_eq_restored_b, "restore integrity");
        check(r.winner_a.token == 41 && r.winner_b.token == 23 && r.winner_changed,
              "restore winner");
        ok("inject_restore_only_bit");
    }

    // 10. Head logit difference that does not change the winner: rejected as
    // greedy causality (same inputs/order; unexplained numerical head diff).
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.inject = Injection::LogitLowOnly;
        const std::string pa = cap_path("logitlow_a.cap", a);
        const std::string pb = cap_path("logitlow_b.cap", b);
        auto [r, out] = run_pair("logitlow", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "FIRST_DIFFERENCE_UNEXPLAINED",
              "logitlow verdict");
        check(r.has_first && r.first.state == "head_logits_fp32" && r.first.scalar_index == 7 &&
                  r.first.a_scalar == "00000000" && r.first.b_scalar == "00000001",
              "logitlow first scalar 7");
        check(!r.head_logits_equal && !r.winner_changed, "logitlow winner unchanged");
        check(r.winner_a.token == 41 && r.winner_b.token == 41, "logitlow ids");
        check(!r.dispatch_order_diff && !r.dispatch_launch_diff, "logitlow no dispatch diff");
        ok("inject_logit_no_winner_change");
    }

    // 11. Tie join: lower token 23 joins max value 2^-25; top1 bits unchanged,
    // ties 2 -> 3, winner flips 41 -> 23 under lower-ID tie rule.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.inject = Injection::LogitTieJoin;
        const std::string pa = cap_path("tie_a.cap", a);
        const std::string pb = cap_path("tie_b.cap", b);
        auto [r, out] = run_pair("tie", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "FIRST_DIFFERENCE_UNEXPLAINED",
              "tie verdict");
        check(r.has_first && r.first.state == "head_logits_fp32" && r.first.scalar_index == 1,
              "tie first");
        check(!r.head_logits_equal && r.winner_changed, "tie winner changed");
        check(r.winner_a.token == 41 && r.winner_b.token == 23, "tie winner ids");
        check(r.winner_a.top1_bits == r.winner_b.top1_bits, "tie top1 bits unchanged");
        check(r.winner_a.ties == 2 && r.winner_b.ties == 3, "tie count");
        // Same tie rule across a synthetic three-rank merge (collectives.cpp:848).
        auto merge = [](float score, uint32_t token, float other_score, uint32_t other_token,
                        bool &picked_other) {
            float best = score;
            uint32_t winner = token;
            if (other_score > best || (other_score == best && other_token < winner)) {
                best = other_score;
                winner = other_token;
                picked_other = true;
            } else {
                picked_other = false;
            }
            (void)best;
            return winner;
        };
        bool picked = false;
        check(merge(hm::real(kTinyBits), 41, hm::real(kTinyBits), 23, picked) == 23 && picked,
              "tie merge lower token");
        ok("inject_tie_join_and_merge_rule");
    }

    // 12. External operand bit difference: inputs already differ -> no dispatch
    // attribution; downstream stays equal (operand record only).
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.inject = Injection::EmbedBit;
        const std::string pa = cap_path("embed_a.cap", a);
        const std::string pb = cap_path("embed_b.cap", b);
        auto [r, out] = run_pair("embed", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "FIRST_DIFFERENCE_INPUT",
              "embed verdict");
        check(r.has_first && r.first.state == "embed_expand_bf16" &&
                  r.first.a_scalar == "3f80" && r.first.b_scalar == "3f81",
              "embed bit");
        check(!r.dispatch_order_diff && !r.persisted_stored && !r.winner_changed,
              "embed no downstream");
        ok("inject_embed_operand_rejects_attribution");
    }

    // 13. Graph-only control N=1 non-spec: same numbers/winner, graph metadata
    // changes (graph -> eager because hip_graphs option off).
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 1;
        Scenario b = a;
        b.inject = Injection::GraphOff;
        const std::string pa = cap_path("graph_a.cap", a);
        const std::string pb = cap_path("graph_b.cap", b);
        auto [r, out] = run_pair("graph", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "NO_NUMERIC_DIFFERENCE",
              "graph verdict");
        check(r.graph_diff && !r.schedule_diff && !r.cache_diff && !r.row_shape_diff,
              "graph only");
        check(!r.has_first && !r.winner_changed, "graph no numeric");
        check_contains(out, "classification: GRAPH_DIFF", "graph classification");
        ok("graph_only_control");
    }

    // 14. Cache-metadata-only control (prefix hit token count) and active-capture
    // control: no numeric difference, cache/graph metadata distinguished.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.inject = Injection::CacheHitOnly;
        const std::string pa = cap_path("cache_a.cap", a);
        const std::string pb = cap_path("cache_b.cap", b);
        auto [r, out] = run_pair("cache", pa, pb);
        check(r.status == PStatus::Ok && r.verdict == "NO_NUMERIC_DIFFERENCE",
              "cache verdict");
        check(r.cache_diff && !r.graph_diff && !r.schedule_diff && !r.row_shape_diff,
              "cache only");
        check(!r.has_first && !r.winner_changed, "cache no numeric");

        Scenario c = a;
        c.active_capture = true;
        const std::string pc = cap_path("captureflag_a.cap", a);
        const std::string pd = cap_path("captureflag_b.cap", c);
        auto [r2, out2] = run_pair("captureflag", pc, pd);
        check(r2.status == PStatus::Ok && r2.verdict == "NO_NUMERIC_DIFFERENCE",
              "active capture verdict");
        check(r2.cache_diff && r2.graph_diff && !r2.has_first, "active capture metadata");
        ok("cache_metadata_control");
    }

    // 15. Truncated histories: stop after a boundary, omit trailer, or cut bytes.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.mode = Mode::K3;
        const std::string full_b = cap_path("trunc_full_b.cap", b);
        WriteOptions trunc;
        trunc.truncate_after = "fp8_q_b_stored_bf16";
        const std::string pa = cap_path("trunc_a.cap", a, trunc);
        auto [r, out] = run_pair("trunc", pa, full_b);
        check(r.status == PStatus::Truncated && r.verdict == "TRUNCATED", "trunc status");
        check(!r.comparable && !r.has_first, "trunc no comparison");
        check_contains(out, "note: no comparison or winner conclusion", "trunc note");

        WriteOptions metatrunc;
        metatrunc.metadata_only = true;
        const std::string pm = cap_path("metatrunc.cap", a, metatrunc);
        auto [r2, out2] = run_pair("metatrunc", pm, full_b);
        check(r2.status == PStatus::Truncated && r2.verdict == "TRUNCATED", "meta trunc");

        WriteOptions notrailer;
        notrailer.omit_trailer = true;
        const std::string pn = cap_path("notrailer.cap", a, notrailer);
        auto [r3, out3] = run_pair("notrailer", pn, full_b);
        check(r3.status == PStatus::Truncated && r3.verdict == "TRUNCATED", "omit trailer");

        // Byte-truncated complete capture (cut inside a line).
        bool too_big = false;
        std::string full_a = read_file(cap_path("bytefull.cap", a), 1u << 20, too_big);
        full_a.resize(full_a.size() * 2 / 3);
        const std::string pbyte = path("bytetrunc.cap");
        write_file(pbyte, full_a);
        auto [r4, out4] = run_pair("bytetrunc", pbyte, full_b);
        check(r4.status == PStatus::Truncated && r4.verdict == "TRUNCATED", "byte trunc");
        ok("truncated_histories");
    }

    // 16. Incomparable histories: identity mismatch, session mismatch, layout drop.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        Scenario b = a;
        b.history_tag = 0x9999aaaabbbbccccull;
        const std::string pa = cap_path("inc_a.cap", a);
        const std::string pb = cap_path("inc_hist.cap", b);
        auto [r, out] = run_pair("inc_hist", pa, pb);
        check(r.status == PStatus::Incomparable && r.verdict == "INCOMPARABLE",
              "history mismatch");
        check_contains(out, "history_tag differs", "history reason");

        Scenario c = a;
        c.weights_tag = 0xddddeeeeffff0000ull;
        const std::string pc = cap_path("inc_weights.cap", c);
        auto [r2, out2] = run_pair("inc_weights", pa, pc);
        check(r2.status == PStatus::Incomparable && r2.verdict == "INCOMPARABLE",
              "weights mismatch");

        Scenario d = a;
        d.sessions = 4;
        const std::string pd = cap_path("inc_sessions.cap", d);
        auto [r3, out3] = run_pair("inc_sessions", pa, pd);
        check(r3.status == PStatus::Incomparable && r3.verdict == "INCOMPARABLE",
              "sessions mismatch");

        Scenario e = a;
        e.focal_pos = 193;
        const std::string pe = cap_path("inc_pos.cap", e);
        auto [r4, out4] = run_pair("inc_pos", pa, pe);
        check(r4.status == PStatus::Incomparable && r4.verdict == "INCOMPARABLE",
              "pos mismatch");

        WriteOptions drop;
        drop.drop_state = "x_norm_stored_bf16";
        const std::string pf = cap_path("inc_layout.cap", a, drop);
        auto [r5, out5] = run_pair("inc_layout", pa, pf);
        check(r5.status == PStatus::Incomparable && r5.verdict == "INCOMPARABLE",
              "layout mismatch");
        check_contains(out5, "layout:", "layout reason");
        ok("incomparable_histories");
    }

    // 17. Corruption: file checksum mismatch and winner/logit inconsistency.
    {
        Scenario a;
        a.mode = Mode::NonSpec;
        a.sessions = 2;
        const std::string pa = cap_path("corrupt_a.cap", a);
        const std::string full_b = cap_path("corrupt_full_b.cap", a);
        bool too_big = false;
        std::string data = read_file(pa, 1u << 20, too_big);
        // Flip one hex character in a state line without fixing the file checksum.
        size_t sp = data.find("state hc_mix_fp32 fp32 1 ");
        check(sp != std::string::npos, "find state line");
        size_t hex_begin = data.find(' ', sp + std::string("state hc_mix_fp32 fp32 1 ").size());
        // Actually digest follows count, then space then hex; find 5th space after state.
        size_t pos = sp;
        for (int i = 0; i < 5; ++i) pos = data.find(' ', pos + 1);
        check(pos != std::string::npos && pos + 1 < data.size(), "find hex position");
        hex_begin = pos + 1;
        data[hex_begin] = data[hex_begin] == '0' ? '1' : '0';
        const std::string pbad = path("corrupt_checksum.cap");
        write_file(pbad, data);
        auto [r, out] = run_pair("corrupt_checksum", pbad, full_b);
        check(r.status == PStatus::Corrupt && r.verdict == "CORRUPT", "checksum corrupt");

        // Winner inconsistency with a correctly recomputed file checksum.
        const std::string pwin = path("corrupt_winner.cap");
        write_file(pwin, corrupt_winner_checksum(pa));
        auto [r2, out2] = run_pair("corrupt_winner", pwin, full_b);
        check(r2.status == PStatus::Corrupt && r2.verdict == "CORRUPT", "winner corrupt");
        check_contains(out2, "winner record inconsistent", "winner corrupt reason");
        ok("corrupt_capture_rejected");
    }

    std::cout << "SELFTEST PASS " << passed << " groups\n";
    return 0;
}

// ----------------------------- CLI -----------------------------

Mode parse_mode(const std::string &s) {
    if (s == "non_spec" || s == "nonspec") return Mode::NonSpec;
    if (s == "k3") return Mode::K3;
    throw std::runtime_error("mode must be non_spec or k3");
}
Injection parse_injection(const std::string &s) {
    static const std::pair<const char *, Injection> table[] = {
        {"none", Injection::None},
        {"embed_bit", Injection::EmbedBit},
        {"hc_fp32_lowbit", Injection::HcFp32LowBit},
        {"hc_visible_tiny", Injection::HcVisibleTiny},
        {"stored_projection_tiny", Injection::StoredProjectionTiny},
        {"restore_only_tiny", Injection::RestoreOnlyTiny},
        {"logit_low_only", Injection::LogitLowOnly},
        {"logit_tie_join", Injection::LogitTieJoin},
        {"cache_hit_only", Injection::CacheHitOnly},
        {"graph_off", Injection::GraphOff},
    };
    for (const auto &[name, inj] : table)
        if (s == name) return inj;
    throw std::runtime_error("unknown injection " + s);
}

void usage() {
    std::cout
        << "usage:\n"
        << "  d75_first_divergence selftest [--dir DIR]\n"
        << "  d75_first_divergence capture --mode non_spec|k3 --sessions N --out FILE\n"
        << "      [--inject NAME] [--graph-off] [--truncate-after STATE] [--omit-trailer]\n"
        << "      [--metadata-only] [--drop-state STATE] [--history-tag HEX] [--weights-tag HEX]\n"
        << "      [--pos P] [--token T]\n"
        << "  d75_first_divergence replay FILE_A FILE_B\n";
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 2) {
            usage();
            return 2;
        }
        const std::string cmd = argv[1];
        if (cmd == "selftest") {
            std::string dir;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
                else throw std::runtime_error("bad selftest option " + arg);
            }
            return run_selftest(dir);
        }
        if (cmd == "capture") {
            Scenario s;
            WriteOptions opt;
            std::string out_path;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                auto value = [&]() -> std::string {
                    if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
                    return argv[++i];
                };
                if (arg == "--mode") s.mode = parse_mode(value());
                else if (arg == "--sessions") s.sessions = parse_unsigned(value(), 8);
                else if (arg == "--out") out_path = value();
                else if (arg == "--inject") s.inject = parse_injection(value());
                else if (arg == "--graph-off") s.graph_opt = false;
                else if (arg == "--history-tag") s.history_tag = parse_hex64(value());
                else if (arg == "--weights-tag") s.weights_tag = parse_hex64(value());
                else if (arg == "--pos") s.focal_pos = parse_unsigned(value(), 1000000);
                else if (arg == "--token") s.focal_token = parse_unsigned(value(), 129279);
                else if (arg == "--truncate-after") opt.truncate_after = value();
                else if (arg == "--omit-trailer") opt.omit_trailer = true;
                else if (arg == "--metadata-only") opt.metadata_only = true;
                else if (arg == "--drop-state") opt.drop_state = value();
                else throw std::runtime_error("bad capture option " + arg);
            }
            if (out_path.empty()) throw std::runtime_error("--out required");
            if (s.sessions == 0) s.sessions = 1;
            if (s.inject == Injection::GraphOff) s.graph_opt = false;
            write_file(out_path, serialize(build_capture(s), opt));
            std::cout << "captured " << out_path << "\n";
            return 0;
        }
        if (cmd == "replay") {
            if (argc != 4) throw std::runtime_error("replay requires two files");
            PairResult r = compare_files(argv[2], argv[3]);
            print_result(r);
            return r.status == PStatus::Ok ? 0 : 1;
        }
        usage();
        return 2;
    } catch (const CheckFailure &e) {
        std::cout << "SELFTEST FAIL: " << e.what() << "\n";
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
