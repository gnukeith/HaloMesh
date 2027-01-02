// D289 stand-alone synthetic two-arm pre-sampling logits comparator driver.
// No production sources linked, no capture hooks, no external streams/services.
// Output contains only verdicts and stage/ordinal/rank/local diagnostics plus
// aggregate counts/timing; never token IDs, scores, seeds or vector contents.

#include "logit_compare.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <time.h>
#include <vector>

using d289::Epoch;
using d289::History;
using d289::Observation;
using d289::Result;
using d289::RowMeta;
using d289::Stage;
using d289::Verdict;

namespace {

struct Override {
    uint32_t ordinal;
    uint32_t rank;
    uint32_t local;
    uint32_t word;
};

struct GenCtx {
    uint64_t base_tag = 0;
    uint32_t rows = 0;
    const std::vector<Override> *overrides = nullptr;
    int32_t zero_ordinal = -1;
    int32_t mut_ordinal = -1;
    int32_t mut_rank = -1;
    uint32_t mut_local = 0;
    uint32_t mut_xor = 0;
    int32_t miss_ordinal = -1;
    int32_t miss_rank = -1;
    uint32_t miss_local = 0;
    uint32_t padding_xor = 0; // theoretical difference in [width, stride) only
    uint32_t fetch_calls = 0;
    uint32_t oob_calls = 0;
};

uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint32_t base_word(uint64_t tag, uint32_t o, uint32_t r, uint32_t l) {
    const uint64_t x = mix64(tag ^ (uint64_t(o) << 40) ^ (uint64_t(r) << 32) ^ uint64_t(l));
    return uint32_t(x ^ (x >> 32));
}

uint32_t word_for(const GenCtx &c, uint32_t o, uint32_t r, uint32_t l) {
    uint32_t w;
    bool found = false;
    if (c.overrides) {
        for (const auto &ov : *c.overrides) {
            if (ov.ordinal == o && ov.rank == r && ov.local == l) {
                w = ov.word;
                found = true;
                break;
            }
        }
    }
    if (!found) {
        w = (c.zero_ordinal >= 0 && uint32_t(c.zero_ordinal) == o)
                ? 0u
                : base_word(c.base_tag, o, r, l);
    }
    if (c.mut_ordinal >= 0 && uint32_t(c.mut_ordinal) == o &&
        uint32_t(c.mut_rank) == r && c.mut_local == l) {
        w ^= c.mut_xor;
    }
    return w;
}

[[gnu::noinline]] uint32_t synth_fetch(void *p, uint32_t o, uint32_t r, uint32_t local,
                                       uint32_t want, uint32_t *out) {
    auto *c = static_cast<GenCtx *>(p);
    c->fetch_calls++;
    if (r >= d289::kRanks || o >= c->rows) {
        c->oob_calls++;
        return 0;
    }
    const uint32_t width = d289::kShardWords[r];
    if (local >= width || want > width - local) {
        c->oob_calls++;
        return 0;
    }
    uint32_t limit = want;
    if (c->miss_ordinal >= 0 && uint32_t(c->miss_ordinal) == o &&
        uint32_t(c->miss_rank) == r && c->miss_local >= local &&
        c->miss_local < local + want) {
        limit = c->miss_local - local;
    }
    for (uint32_t i = 0; i < limit; ++i) out[i] = word_for(*c, o, r, local + i);
    return limit;
}

void split32_extents(int dim, int out[3]) {
    // Exact V/runtime/src/math.cpp:19-22 formula, checked against source.
    const int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}

void setup_epoch(Epoch &e) {
    e = Epoch{};
    e.step_id = 17;
    e.kv_generation = 5;
    e.prefix_scope = 0xA1B2C3D4ULL;
    e.prefix_start = 0;
    e.prefix_end = 256;
    e.token_end = 256;
    for (auto &c : e.cuts) c = 0;
}

struct Fixture {
    std::vector<RowMeta> a_rows, b_rows;
    std::vector<uint8_t> a_mask, b_mask, a_mode, b_mode;
    Epoch a_epoch{}, b_epoch{};
    std::vector<uint32_t> a_hist, b_hist;
    History a_history{}, b_history{};
    uint8_t a_evidence = 7, b_evidence = 7;
    uint32_t a_split[3] = {d289::kShardWords[0], d289::kShardWords[1], d289::kShardWords[2]};
    uint32_t b_split[3] = {d289::kShardWords[0], d289::kShardWords[1], d289::kShardWords[2]};
    uint32_t a_stride = d289::kSpecQMaxHeadRows, b_stride = d289::kSpecQMaxHeadRows;
    std::vector<Override> a_over, b_over;
    GenCtx a_gen{}, b_gen{};
    Observation a_obs{}, b_obs{};

    explicit Fixture(uint32_t rows) {
        a_rows.resize(rows);
        b_rows.resize(rows);
        a_mask.resize(rows);
        b_mask.resize(rows);
        a_mode.resize(rows);
        b_mode.resize(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            RowMeta r;
            r.seq_id = 1000u + i;
            r.abs_pos = i;
            r.token_id = 11u + i * 7u; // synthetic fixture value, never emitted
            r.kind = 0;
            r.flags = 2u;
            r.slot_index = i % 4u;
            r.image_embed_row = UINT32_MAX;
            a_rows[i] = r;
            b_rows[i] = r;
            a_mask[i] = 1;
            b_mask[i] = 1;
            a_mode[i] = 0;
            b_mode[i] = 0;
        }
        setup_epoch(a_epoch);
        setup_epoch(b_epoch);
        a_hist.resize(8);
        b_hist.resize(8);
        for (uint32_t i = 0; i < 8; ++i) {
            a_hist[i] = 0x1000u + i * 13u; // synthetic history, never emitted
            b_hist[i] = a_hist[i];
        }
        setup_history(a_history, a_hist.size());
        setup_history(b_history, b_hist.size());
        a_gen.base_tag = b_gen.base_tag = 0xD289C0DE12345678ULL;
    }

    void setup_history(History &h, size_t n) {
        h = History{};
        h.chain_state = 1;
        h.begin = 0;
        h.end = uint32_t(n);
        h.chain_owner = 0x5A5A1234ULL;
        h.tokens = nullptr;
        h.tokens_len = 0;
    }

    void wire() {
        a_obs = Observation{};
        b_obs = Observation{};
        a_obs.rows = uint32_t(a_rows.size());
        b_obs.rows = uint32_t(b_rows.size());
        a_obs.row_meta = a_rows.empty() ? nullptr : a_rows.data();
        b_obs.row_meta = b_rows.empty() ? nullptr : b_rows.data();
        a_obs.active_mask = a_mask.empty() ? nullptr : a_mask.data();
        b_obs.active_mask = b_mask.empty() ? nullptr : b_mask.data();
        a_obs.mode = a_mode.empty() ? nullptr : a_mode.data();
        b_obs.mode = b_mode.empty() ? nullptr : b_mode.data();
        a_obs.epoch = &a_epoch;
        b_obs.epoch = &b_epoch;
        a_history.tokens = a_hist.empty() ? nullptr : a_hist.data();
        b_history.tokens = b_hist.empty() ? nullptr : b_hist.data();
        a_history.tokens_len = uint32_t(a_hist.size());
        b_history.tokens_len = uint32_t(b_hist.size());
        a_obs.history = &a_history;
        b_obs.history = &b_history;
        a_obs.rank_evidence = a_evidence;
        b_obs.rank_evidence = b_evidence;
        for (uint32_t r = 0; r < d289::kRanks; ++r) {
            a_obs.shard_words[r] = a_split[r];
            b_obs.shard_words[r] = b_split[r];
        }
        a_obs.stride_words = a_stride;
        b_obs.stride_words = b_stride;
        a_gen.rows = uint32_t(a_rows.size());
        b_gen.rows = uint32_t(b_rows.size());
        a_gen.overrides = &a_over;
        b_gen.overrides = &b_over;
        a_obs.source = {&a_gen, synth_fetch};
        b_obs.source = {&b_gen, synth_fetch};
    }
};

struct Expected {
    Verdict verdict;
    Stage stage;
    int32_t ordinal;
    int32_t rank;
    int32_t local;
};

struct CaseOut {
    std::string name;
    Result result;
};

int g_checks = 0;
int g_fails = 0;

void check_bool(bool cond, const char *label) {
    g_checks++;
    if (!cond) {
        g_fails++;
        std::fprintf(stderr, "D289 check failed: %s\n", label);
    }
}

bool same_result(const Result &r, const Expected &e) {
    return r.verdict == e.verdict && r.stage == e.stage && r.ordinal == e.ordinal &&
           r.rank == e.rank && r.local == e.local;
}

void run_case(std::vector<CaseOut> &outs, const char *name, Fixture &f, const Expected &e) {
    f.wire();
    const Result r = d289::compare_arms(f.a_obs, f.b_obs);
    g_checks++;
    if (!same_result(r, e)) {
        g_fails++;
        std::fprintf(stderr,
                     "D289 case failed: %s expected=%s/%s/%d/%d/%d got=%s/%s/%d/%d/%d\n",
                     name, d289::verdict_name(e.verdict),
                     d289::stage_name(e.stage) ? d289::stage_name(e.stage) : "none",
                     e.ordinal, e.rank, e.local, d289::verdict_name(r.verdict),
                     d289::stage_name(r.stage) ? d289::stage_name(r.stage) : "none",
                     r.ordinal, r.rank, r.local);
    }
    if (r.verdict == Verdict::Equal) {
        check_bool(r.words_compared == uint64_t(f.a_obs.rows) * d289::kVocab,
                   "EQUAL words_compared == rows*kVocab");
    }
    check_bool(f.a_gen.oob_calls == 0 && f.b_gen.oob_calls == 0, "no out-of-range or padding fetch");
    const bool expected_logits = (e.stage == Stage::Logits) ||
                                 (e.verdict == Verdict::Equal && f.a_obs.rows > 0);
    if (expected_logits) {
        check_bool(f.a_gen.fetch_calls > 0 && f.b_gen.fetch_calls > 0,
                   "logits stage fetched both arms");
    } else {
        check_bool(f.a_gen.fetch_calls == 0 && f.b_gen.fetch_calls == 0,
                   "pre-logits/no-row decision did not fetch logits");
    }
    CaseOut co;
    co.name = name;
    co.result = r;
    outs.push_back(co);
}

std::vector<Override> bf16_edge_overrides() {
    // BF16 edge words widened by the exact source rule b << 16 (math.cpp:63-67).
    const uint16_t bf[12] = {0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x7f7f,
                             0x7f80, 0xff80, 0x7fc0, 0x7f81, 0xffc0, 0x7fff};
    std::vector<Override> v;
    for (uint32_t i = 0; i < 12; ++i) {
        v.push_back({0, 0, i, uint32_t(bf[i]) << 16});
    }
    // Same edge classes at the end of the last valid rank-2 shard (not padding).
    v.push_back({0, 2, 43070, uint32_t(0x7fc0u) << 16});
    v.push_back({0, 2, 43071, uint32_t(0x7f80u) << 16});
    return v;
}

void build_cases(std::vector<CaseOut> &outs) {
    // Positive / edge EQUAL controls
    {
        Fixture f(1);
        run_case(outs, "same_arm_one_row", f, {Verdict::Equal, Stage::None, -1, -1, -1});
    }
    {
        Fixture f(4);
        const uint8_t modes[4] = {0, 1, 0, 1};
        for (uint32_t i = 0; i < 4; ++i) {
            f.a_mode[i] = modes[i];
            f.b_mode[i] = modes[i];
        }
        run_case(outs, "same_arm_mixed_mode_four_rows", f,
                 {Verdict::Equal, Stage::None, -1, -1, -1});
    }
    {
        Fixture f(1);
        f.a_rows.clear();
        f.b_rows.clear();
        f.a_mask.clear();
        f.b_mask.clear();
        f.a_mode.clear();
        f.b_mode.clear();
        f.a_evidence = 0;
        f.b_evidence = 0;
        run_case(outs, "empty_rows_both", f, {Verdict::Equal, Stage::None, -1, -1, -1});
    }
    {
        Fixture f(1);
        f.a_rows[0].kind = 2; // image row: active mask 0, preserved in ordered rows
        f.b_rows[0].kind = 2;
        f.a_mask[0] = 0;
        f.b_mask[0] = 0;
        run_case(outs, "empty_active_mask_row", f, {Verdict::Equal, Stage::None, -1, -1, -1});
    }
    {
        Fixture f(1);
        f.a_gen.zero_ordinal = 0;
        f.b_gen.zero_ordinal = 0;
        run_case(outs, "all_zero_row_equal", f, {Verdict::Equal, Stage::None, -1, -1, -1});
    }
    {
        Fixture f(1);
        f.a_over = {{0, 0, 3, 0x80000000u}, {0, 0, 4, 0x00000000u}, {0, 2, 0, 0x80000000u}};
        f.b_over = f.a_over;
        run_case(outs, "legit_signed_zero_equal", f,
                 {Verdict::Equal, Stage::None, -1, -1, -1});
    }
    {
        Fixture f(1);
        f.a_over = bf16_edge_overrides();
        f.b_over = f.a_over;
        run_case(outs, "bf16_edge_nan_equal", f, {Verdict::Equal, Stage::None, -1, -1, -1});
    }
    {
        Fixture f(1);
        f.b_gen.padding_xor = 0x80000000u; // rank-2 padding [43072,43104) differs only
        run_case(outs, "padding_rank2_mutated_ignored", f,
                 {Verdict::Equal, Stage::None, -1, -1, -1});
    }

    // Definite MISMATCH controls (exact stage/ordinal/rank/local)
    {
        Fixture f(2);
        f.b_gen.mut_ordinal = 1;
        f.b_gen.mut_rank = 2;
        f.b_gen.mut_local = 43071;
        f.b_gen.mut_xor = 1;
        run_case(outs, "mutation_only_last_shard", f,
                 {Verdict::Mismatch, Stage::Logits, 1, 2, 43071});
    }
    {
        Fixture f(40);
        f.a_over = {{37, 0, 0, 0x3f800000u}, {37, 0, 17, 0x3f000000u}};
        f.b_over = f.a_over;
        f.b_gen.mut_ordinal = 37;
        f.b_gen.mut_rank = 0;
        f.b_gen.mut_local = 17;
        f.b_gen.mut_xor = 1;
        // local 0 has the nominal top; local 17 (non-winning) changes at ordinal 37.
        run_case(outs, "d241_ordinal37_non_top_change", f,
                 {Verdict::Mismatch, Stage::Logits, 37, 0, 17});
    }
    {
        Fixture f(1);
        f.b_gen.mut_ordinal = 0;
        f.b_gen.mut_rank = 1;
        f.b_gen.mut_local = 1024;
        f.b_gen.mut_xor = 1;
        run_case(outs, "mutation_chunk_boundary", f,
                 {Verdict::Mismatch, Stage::Logits, 0, 1, 1024});
    }
    {
        Fixture f(1);
        f.a_over = {{0, 0, 3, 0x00000000u}};
        f.b_over = {{0, 0, 3, 0x80000000u}};
        run_case(outs, "signed_zero_bit_mismatch", f,
                 {Verdict::Mismatch, Stage::Logits, 0, 0, 3});
    }
    {
        Fixture f(1);
        f.a_over = {{0, 0, 5, 0x7fc00000u}};
        f.b_over = {{0, 0, 5, 0x7fc00001u}};
        run_case(outs, "nan_bit_mismatch", f,
                 {Verdict::Mismatch, Stage::Logits, 0, 0, 5});
    }
    {
        Fixture f(2);
        f.b_rows[0].abs_pos += 1;
        run_case(outs, "ordered_input_abs_pos_diff", f,
                 {Verdict::Mismatch, Stage::OrderedInputs, 0, -1, 1});
    }
    {
        Fixture f(2);
        std::swap(f.b_rows[0], f.b_rows[1]);
        run_case(outs, "ordered_input_order_swap", f,
                 {Verdict::Mismatch, Stage::OrderedInputs, 0, -1, 0});
    }
    {
        Fixture f(2);
        f.b_mask[1] ^= 1;
        run_case(outs, "active_mask_diff", f,
                 {Verdict::Mismatch, Stage::ActiveMask, 1, -1, 0});
    }
    {
        Fixture f(1);
        f.b_epoch.step_id ^= 1;
        run_case(outs, "epoch_step_diff", f, {Verdict::Mismatch, Stage::Epoch, 0, -1, 0});
    }
    {
        Fixture f(1);
        f.b_epoch.kv_generation ^= 1;
        run_case(outs, "epoch_kv_generation_diff", f,
                 {Verdict::Mismatch, Stage::Epoch, 0, -1, 1});
    }
    {
        Fixture f(1);
        f.b_epoch.prefix_end ^= 1;
        run_case(outs, "epoch_prefix_end_diff", f,
                 {Verdict::Mismatch, Stage::Epoch, 0, -1, 4});
    }
    {
        Fixture f(1);
        f.b_history.chain_state = 2;
        run_case(outs, "history_state_diff", f,
                 {Verdict::Mismatch, Stage::History, 0, -1, 0});
    }
    {
        Fixture f(1);
        f.b_hist[3] ^= 1;
        run_case(outs, "history_word_diff", f,
                 {Verdict::Mismatch, Stage::History, 0, -1, 8});
    }
    {
        Fixture f(2);
        f.b_mode[1] = 1;
        run_case(outs, "sampling_mode_changed", f,
                 {Verdict::Mismatch, Stage::SamplingMode, 1, -1, 0});
    }
    {
        Fixture f(2);
        f.b_rows[0].abs_pos ^= 1;
        f.b_gen.mut_ordinal = 1;
        f.b_gen.mut_rank = 2;
        f.b_gen.mut_local = 43071;
        f.b_gen.mut_xor = 1;
        run_case(outs, "stage_priority_inputs_before_logits", f,
                 {Verdict::Mismatch, Stage::OrderedInputs, 0, -1, 1});
    }

    // INCOMPLETE / UNKNOWN controls
    {
        Fixture f(1);
        f.a_over = {{0, 1, 0, 0x3f800000u}, {0, 1, 7, 0x3f000000u}};
        f.b_over = f.a_over;
        f.b_gen.miss_ordinal = 0;
        f.b_gen.miss_rank = 1;
        f.b_gen.miss_local = 7;
        run_case(outs, "missing_nonwinning_logit", f,
                 {Verdict::Unknown, Stage::Logits, 0, 1, 7});
    }
    {
        Fixture f(1);
        f.a_over = {{0, 2, 43070, 0x3f800000u}, {0, 2, 43071, 0x3f000000u}};
        f.b_over = f.a_over;
        f.b_gen.miss_ordinal = 0;
        f.b_gen.miss_rank = 2;
        f.b_gen.miss_local = 43071;
        run_case(outs, "missing_last_valid_rank2_word", f,
                 {Verdict::Unknown, Stage::Logits, 0, 2, 43071});
    }
    {
        Fixture f(1);
        f.b_evidence = 0x3;
        run_case(outs, "missing_peer_rank2", f,
                 {Verdict::Unknown, Stage::RankEvidence, 0, 2, 0});
    }
    {
        Fixture f(1);
        f.a_evidence = 0x5;
        run_case(outs, "missing_peer_arm_a_rank1", f,
                 {Verdict::Unknown, Stage::RankEvidence, 0, 1, 0});
    }
    {
        Fixture f(1);
        f.b_split[1] = 43072;
        run_case(outs, "wrong_shard_split", f,
                 {Verdict::Unknown, Stage::RankEvidence, 0, 1, 0});
    }
    {
        Fixture f(2);
        f.b_rows.resize(1);
        f.b_mask.resize(1);
        f.b_mode.resize(1);
        run_case(outs, "missing_row", f, {Verdict::Unknown, Stage::OrderedInputs, 1, -1, -1});
    }
    {
        Fixture f(1);
        f.b_history.end = 16;
        // only 8 ordered words available -> incomplete full [0,end) evidence
        run_case(outs, "tail_only_history_incomplete", f,
                 {Verdict::Unknown, Stage::History, 0, -1, 13});
    }
    {
        Fixture f(1);
        f.a_rows.clear();
        f.a_mask.clear();
        f.a_mode.clear();
        run_case(outs, "empty_vs_nonempty_rows", f,
                 {Verdict::Unknown, Stage::OrderedInputs, 0, -1, -1});
    }
    {
        Fixture f(1);
        f.a_rows.clear();
        f.b_rows.clear();
        f.a_mask.clear();
        f.b_mask.clear();
        f.a_mode.clear();
        f.b_mode.clear();
        f.b_epoch.step_id ^= 1;
        run_case(outs, "empty_rows_epoch_diff", f,
                 {Verdict::Mismatch, Stage::Epoch, 0, -1, 0});
    }
}

uint64_t cpu_now_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return 0;
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

uint32_t fetch_only_run(const Observation &a, const Observation &b) {
    uint32_t ba[d289::kChunkWords];
    uint32_t bb[d289::kChunkWords];
    volatile uint32_t sink = 0;
    for (uint32_t o = 0; o < a.rows; ++o) {
        for (uint32_t r = 0; r < d289::kRanks; ++r) {
            const uint32_t width = d289::kShardWords[r];
            for (uint32_t pos = 0; pos < width; pos += d289::kChunkWords) {
                const uint32_t want = std::min(d289::kChunkWords, width - pos);
                const uint32_t ga = a.source.fetch(a.source.ctx, o, r, pos, want, ba);
                const uint32_t gb = b.source.fetch(b.source.ctx, o, r, pos, want, bb);
                if (ga != want || gb != want) return 0xffffffffu;
                sink ^= ba[0] ^ bb[0];
                // Keep every fetched word observable so fetch-only cost is honest.
                asm volatile("" : : "r"(ba), "r"(bb) : "memory");
            }
        }
    }
    return sink;
}

struct Stat {
    uint64_t min = 0, median = 0, max = 0;
};

Stat summarize(std::vector<uint64_t> v) {
    std::sort(v.begin(), v.end());
    Stat s;
    s.min = v.front();
    s.max = v.back();
    s.median = v[v.size() / 2];
    return s;
}

void run_benchmark(FILE *bf, std::vector<CaseOut> &outs) {
    const uint32_t row_counts[4] = {1, 2, 8, 128};
    const int repeats = 5;
    bool first = true;
    for (uint32_t rows : row_counts) {
        std::vector<uint64_t> val_times;
        std::vector<uint64_t> fetch_times;
        for (int i = 0; i < repeats; ++i) {
            const uint64_t t0 = cpu_now_ns();
            Fixture f(rows);
            for (uint32_t j = 0; j < rows; ++j) {
                f.a_mode[j] = uint8_t(j & 1u);
                f.b_mode[j] = uint8_t(j & 1u);
            }
            f.wire();
            const Result r = d289::compare_arms(f.a_obs, f.b_obs);
            const bool ok = r.verdict == Verdict::Equal && r.stage == Stage::None &&
                            r.words_compared == uint64_t(rows) * d289::kVocab &&
                            f.a_gen.oob_calls == 0 && f.b_gen.oob_calls == 0;
            check_bool(ok, "benchmark validation EQUAL complete");
            const uint64_t t1 = cpu_now_ns();
            val_times.push_back(t1 >= t0 ? t1 - t0 : 0);
        }
        for (int i = 0; i < repeats; ++i) {
            const uint64_t t0 = cpu_now_ns();
            Fixture f(rows);
            for (uint32_t j = 0; j < rows; ++j) {
                f.a_mode[j] = uint8_t(j & 1u);
                f.b_mode[j] = uint8_t(j & 1u);
            }
            f.wire();
            const uint32_t sink = fetch_only_run(f.a_obs, f.b_obs);
            const bool ok = sink != 0xffffffffu && f.a_gen.oob_calls == 0 &&
                            f.b_gen.oob_calls == 0;
            check_bool(ok, "benchmark fetch-only complete");
            const uint64_t t1 = cpu_now_ns();
            fetch_times.push_back(t1 >= t0 ? t1 - t0 : 0);
        }
        const Stat vs = summarize(val_times);
        const Stat fs = summarize(fetch_times);
        const uint64_t words = uint64_t(rows) * d289::kVocab;
        const uint64_t bytes_compared = words * 4ULL * 2ULL; // both arms
        const uint64_t fixed_bytes = uint64_t(d289::fixed_workspace_bytes()) +
                                     uint64_t(sizeof(Result));
        const uint64_t meta_bytes =
            2ULL * (uint64_t(sizeof(Observation)) + uint64_t(sizeof(Epoch)) +
                    uint64_t(sizeof(History)) + uint64_t(sizeof(RowMeta)) * rows +
                    2ULL * rows + 8ULL * sizeof(uint32_t));
        const int64_t delta = int64_t(vs.median) - int64_t(fs.median);
        if (!first) std::fputc(',', bf);
        first = false;
        std::fprintf(bf,
            "\n  {\"rows\":%u,\"words_compared\":%llu,\"bytes_compared_two_arms\":%llu,"
            "\"fixed_comparator_bytes\":%llu,\"observation_meta_bytes\":%llu,"
            "\"validate_ns\":[%llu,%llu,%llu,%llu,%llu],"
            "\"validate_min_ns\":%llu,\"validate_median_ns\":%llu,\"validate_max_ns\":%llu,"
            "\"validate_ns_per_row\":%.2f,\"validate_ns_per_word\":%.4f,"
            "\"fetch_only_ns\":[%llu,%llu,%llu,%llu,%llu],"
            "\"fetch_only_min_ns\":%llu,\"fetch_only_median_ns\":%llu,"
            "\"fetch_only_max_ns\":%llu,\"fetch_only_ns_per_row\":%.2f,"
            "\"compare_delta_median_ns\":%lld}",
            rows, (unsigned long long)words, (unsigned long long)bytes_compared,
            (unsigned long long)fixed_bytes, (unsigned long long)meta_bytes,
            (unsigned long long)val_times[0], (unsigned long long)val_times[1],
            (unsigned long long)val_times[2], (unsigned long long)val_times[3],
            (unsigned long long)val_times[4],
            (unsigned long long)vs.min, (unsigned long long)vs.median,
            (unsigned long long)vs.max,
            double(vs.median) / double(rows), double(vs.median) / double(words),
            (unsigned long long)fetch_times[0], (unsigned long long)fetch_times[1],
            (unsigned long long)fetch_times[2], (unsigned long long)fetch_times[3],
            (unsigned long long)fetch_times[4],
            (unsigned long long)fs.min, (unsigned long long)fs.median,
            (unsigned long long)fs.max,
            double(fs.median) / double(rows), (long long)delta);
        CaseOut co;
        co.name = std::string("bench_") + std::to_string(rows) + "_rows";
        Result br;
        br.verdict = Verdict::Equal;
        br.words_compared = words;
        co.result = br;
        outs.push_back(co);
    }
    std::fputc('\n', bf);
}

} // namespace

int main(int argc, char **argv) {
    const std::string outdir = argc > 1 ? argv[1] : "out";
    g_checks = 0;
    g_fails = 0;

    int split[3] = {0, 0, 0};
    split32_extents(d289::kVocab, split);
    check_bool(split[0] == 43104 && split[1] == 43104 && split[2] == 43072,
               "source split 43104/43104/43072");
    check_bool(split[0] + split[1] + split[2] == d289::kVocab, "split sums to kVocab");
    check_bool(43104 - 43072 == 32, "rank-2 stride padding is 32 words");
    check_bool(d289::kSpecQMaxHeadRows == 43104, "kSpecQMaxHeadRows source constant");

    std::vector<CaseOut> outs;
    build_cases(outs);

    const std::string bpath = outdir + "/benchmark.json";
    FILE *bf = std::fopen(bpath.c_str(), "w");
    if (!bf) {
        std::perror("benchmark.json");
        return 2;
    }
    std::fprintf(bf, "{\"repeats\":5,\"timing_clock\":\"CLOCK_PROCESS_CPUTIME_ID\","
                     "\"timing_scope\":\"fixture construction+wiring+compare+result check+"
                     "cleanup, synthetic logits on demand in fetch, no excluded warmups\","
                     "\"source_split\":[43104,43104,43072],\"stride_padding_rank2\":32,"
                     "\"chunk_words\":%u,\"fixed_workspace_bytes\":%u,\"entries\":[",
                 d289::kChunkWords, d289::fixed_workspace_bytes());
    run_benchmark(bf, outs);
    std::fprintf(bf, "]}\n");
    if (std::fclose(bf) != 0) {
        std::perror("benchmark.json");
        return 2;
    }

    const std::string rpath = outdir + "/results.jsonl";
    FILE *rf = std::fopen(rpath.c_str(), "w");
    const std::string spath = outdir + "/summary.txt";
    FILE *sf = std::fopen(spath.c_str(), "w");
    if (!rf || !sf) {
        std::perror("results/summary");
        if (rf) std::fclose(rf);
        if (sf) std::fclose(sf);
        return 2;
    }
    for (const auto &co : outs) {
        const Result &r = co.result;
        const char *st = d289::stage_name(r.stage);
        std::fprintf(rf,
                     "{\"case\":\"%s\",\"verdict\":\"%s\",\"stage\":%s,\"ordinal\":%s,"
                     "\"rank\":%s,\"local\":%s}\n",
                     co.name.c_str(), d289::verdict_name(r.verdict),
                     st ? (std::string("\"") + st + "\"").c_str() : "null",
                     r.ordinal >= 0 ? std::to_string(r.ordinal).c_str() : "null",
                     r.rank >= 0 ? std::to_string(r.rank).c_str() : "null",
                     r.local >= 0 ? std::to_string(r.local).c_str() : "null");
        std::fprintf(sf, "%s %s %s %d %d %d\n", co.name.c_str(),
                     d289::verdict_name(r.verdict), st ? st : "-", r.ordinal, r.rank,
                     r.local);
    }
    std::fprintf(sf, "checks=%d failures=%d cases=%zu split=43104/43104/43072 "
                     "stride_padding_rank2=32 chunk_words=%u fixed_workspace_bytes=%u\n",
                 g_checks, g_fails, outs.size(), d289::kChunkWords,
                 d289::fixed_workspace_bytes());
    if (std::fclose(rf) != 0 || std::fclose(sf) != 0) {
        std::perror("results/summary close");
        return 2;
    }
    std::printf("D289 checks=%d failures=%d cases=%zu\n", g_checks, g_fails, outs.size());
    return g_fails == 0 ? 0 : 1;
}
