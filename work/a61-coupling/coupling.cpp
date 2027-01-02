#include "runtime_internal.hpp"
#include "native.inc"
#include <cassert>
#include <cstdio>
#include <sched.h>

using namespace hmrt;
using Id = uint32_t;
using Word = uint64_t;
using Row = std::array<float, 12>;
using Tokens = std::vector<Id>;
constexpr Word gamma_step = 0x9e3779b97f4a7c15ULL;
constexpr SampleParams plain{}, filtered{1.f, 1.f, 12}, greedy{0.f};

struct Key {
    Word seed, step;
    Id seq, pos;
    bool operator==(const Key &) const = default;
};

struct Draw {
    Id token;
    Key key;
    Word before, after;
    bool operator==(const Draw &) const = default;
};

Key ledger(Word seed, Id seq, Id pos, bool gaps) {
    return {seed, 19ull + pos + (gaps ? (pos + seq % 3) / 3 : 0), seq, pos};
}

int sizes[3];
Id global_id(Id i) {
    return i % 4 + (i >= 4 ? sizes[0] : 0) + (i >= 8 ? sizes[1] : 0);
}

// One logical row per native launch, with the first four IDs of each rank active.
Draw pick(const Row &x, SampleParams sp, Key key, Id physical_row = 0) {
    auto [seed, step, seq, pos] = key;
    if (!(sp.temperature > 0))
        return {Id(std::max_element(x.begin(), x.end()) - x.begin()), key, 0, 0};
    if (sp.top_k || (sp.top_p > 0 && sp.top_p < 1)) {
        auto rng = filtered_rng(seed, step, seq, pos);
        Word before = rng.state;
        Id t = sample_logits(x.data(), x.size(), sp.temperature, sp.top_k, sp.top_p, rng);
        assert(rng.state == before + gamma_step);
        return {t, key, before, rng.state};
    }
    Word counter = mix64(seed ^ (step * gamma_step) ^ (Word(seq) << 32) ^ pos)
                 ^ (Word(pos) * 0x517cc1b727220a95ULL);
    float inv = 1.f / std::max(sp.temperature, 1e-5f);
    float best = -INFINITY;
    Id token = UINT32_MAX;
    for (Id i = 0; i < x.size(); ++i) {
        Word h = mix64(seed ^ (counter * gamma_step) ^ (Word(i / 4) << 48)
                       ^ (Word(physical_row) << 32) ^ global_id(i));
        float score = x[i] * inv + gumbel_noise(h);
        if (score > best) {
            token = i;
            best = score;
        }
    }
    assert(std::isfinite(best));
    return {token, key, counter, counter};
}

Row logits(const Tokens &prefix, Id seq, float perturb = 0) {
    Word h = seq;
    for (Id token : prefix) h = mix64(h + token);
    Row x;
    for (Id i = 0; i < x.size(); ++i) {
        Word z = mix64(h + i);
        x[i] = float(int(z % 129) - 64) / 32.f
             + perturb * (float(int((z >> 16) % 129) - 64) / 64.f);
    }
    return x;
}

void objections() {
    Row flat{};
    int compressed = 0, skipped = 0, batched = 0, reordered = 0;
    for (Word seed = 0; seed < 512; ++seed) {
        auto a = ledger(seed, 1, 1, false);
        auto b = a;
        --b.step;
        compressed += pick(flat, plain, a).token != pick(flat, plain, b).token;
        skipped += pick(flat, filtered, a).token != pick(flat, filtered, b).token;
        batched += pick(flat, plain, a).token != pick(flat, plain, a, 1).token;
        Row tied{};
        tied[8] = 0x1p-22f;
        reordered += pick(flat, filtered, a).token != pick(tied, filtered, a).token;
    }
    assert(compressed && skipped && batched && reordered);
    std::printf("different tokens /512 step-G=%d step-CDF=%d row-G=%d reordered-CDF=%d\n",
                compressed, skipped, batched, reordered);
}

// Sequential oracle owns no draft state. Compare every boundary, including a
// subsequent draw even when token or context limits stop the current block.
void parity() {
    int streams = 0, blocks = 0, compared = 0, eos_stops = 0, truncated = 0;
    std::array<int, 9> matched{};
    const SampleParams modes[]{greedy, plain, filtered, {.7f, .75f, 5}, {.05f, .9f, 0},
                               {1e-7f, 1.f, 9}, {1.f, 1.f, 1}};
    for (auto sp : modes)
    for (Id k = 0; k <= 8; ++k)
    for (Id seq : {1u, 2u, 91u})
    for (Word seed = 0; seed < 48; ++seed) {
        ++streams;
        const Id cap = 1 + seed % 21, room = 1 + (seed * 7) % 23;
        const Id eos = seed % 4 ? 0 : 1;
        auto key = [&](Id pos) { return ledger(seed, seq, pos, seed % 2); };
        Tokens truth;
        std::vector<Draw> oracle;
        for (Id pos = 0; pos <= std::min(cap, room); ++pos) {
            oracle.push_back(pick(logits(truth, seq), sp, key(pos)));
            truth.push_back(oracle.back().token);
        }
        Tokens committed, kv;
        Id cursor = 0;
        while (cursor < std::min(cap, room)) {
            ++blocks;
            Id depth = seed % 5 ? k : (k + cursor + seq) % 9;
            Tokens proposed, tentative = committed;
            std::vector<Row> rows;
            for (Id r = 0; r <= depth; ++r) {
                rows.push_back(logits(tentative, seq));
                if (r == depth) break;
                auto draft = pick(logits(tentative, seq, seed % 3 ? .5f : 0.f),
                                  sp, key(cursor + r)).token;
                // Identical proposals up to one forced mismatch.
                if (seed % 3 == 0 && r == (seed / 3) % 9) draft = (draft + 1) % 12;
                proposed.push_back(draft);
                tentative.push_back(draft);
            }
            auto plan = spec_verify_plan(depth, proposed.data(), HM_CONTEXT_MAX - room + cursor,
                                         cursor, cap);
            assert(plan.rows == std::min({depth + 1, room - cursor, cap - cursor}));
            truncated += plan.rows < depth + 1;
            // Input row zero is the previous token. The last output is still
            // pending at the next boundary, even if it matched a draft.
            kv.push_back(cursor ? committed.back() : UINT32_MAX);
            kv.insert(kv.end(), plan.draft_tokens.begin(), plan.draft_tokens.end());
            Tokens out;
            auto status = verify_one_hot(plan.draft_tokens, cap - cursor, eos, out,
                [&](Id r, Id *token) {
                    Draw y = pick(rows.at(r), sp, key(cursor + r));
                    assert(y == oracle.at(cursor + r));
                    ++compared;
                    *token = y.token;
                    return HM_ENGINE_OK;
                });
            assert(status == HM_ENGINE_OK && !out.empty());
            Id equal = 0;
            while (equal < plan.drafts && proposed[equal] == truth[cursor + equal]
                   && (!eos || truth[cursor + equal] != eos)) ++equal;
            assert(out.size() == equal + 1);
            ++matched[equal];
            kv.resize(cursor + spec_valid_rows(plan.rows, out.size()));
            committed.insert(committed.end(), out.begin(), out.end());
            cursor += out.size();
            assert(kv.size() == cursor && kv.front() == UINT32_MAX);
            assert(std::equal(kv.begin() + 1, kv.end(), truth.begin()));
            assert(std::equal(committed.begin(), committed.end(), truth.begin()));
            assert(pick(logits(committed, seq), sp, key(cursor)) == oracle.at(cursor));
            if (eos && out.back() == eos) {
                ++eos_stops;
                break;
            }
        }
    }
    assert(eos_stops && truncated);
    std::printf("streams=%d blocks=%d outputs=%d eos=%d truncated=%d continued=%d lengths=",
                streams, blocks, compared, eos_stops, truncated, blocks);
    for (int n : matched) {
        assert(n);
        std::printf(" %d", n);
    }
    std::puts("");
}

void opportunity(SampleParams sp, const char *name, float delta) {
    constexpr int n = 16384;
    std::array<bool, n> live;
    live.fill(true);
    double independent = 1, maximal = 1, mean_i = 1, mean_m = 1, mean_s = 1;
    std::printf("%s delta=%g", name, delta);
    for (Id depth = 0; depth < 4; ++depth) {
        Row p = logits({depth}, 3), q = logits({depth}, 3, delta);
        if (delta < 0) {
            for (Id i = 0; i < p.size(); ++i) {
                p[i] = i * 0x1p-20f;
                q[i] = -p[i];
            }
        }
        std::array<int, 12> pc{}, qc{};
        int same = 0, reached = 0, survived = 0;
        for (int seed = 0; seed < n; ++seed) {
            auto key = ledger(seed, 3, depth, true);
            auto a = pick(p, sp, key).token, b = pick(q, sp, key).token;
            ++pc[a];
            ++qc[b];
            same += a == b;
            reached += live[seed];
            live[seed] = live[seed] && a == b;
            survived += live[seed];
        }
        int overlap = 0, dot = 0;
        for (Id i = 0; i < p.size(); ++i) {
            overlap += std::min(pc[i], qc[i]);
            dot += pc[i] * qc[i];
        }
        assert(same <= overlap);
        if (delta == 0) assert(same == n);
        if (depth == 0) std::printf(" first(I,S,M)=%.5f,%.5f,%.5f cond=",
                                    double(dot)/(n*n), double(same)/n, double(overlap)/n);
        if (reached) std::printf(" %.5f", double(survived)/reached);
        else std::printf(" NA");
        independent *= double(dot)/(n*n);
        maximal *= double(overlap)/n;
        mean_i += independent;
        mean_m += maximal;
        mean_s += double(survived)/n;
    }
    std::printf(" E(I,S,M)=%.5f,%.5f,%.5f\n", mean_i, mean_s, mean_m);
}

// Independent full-width oracle. Use the original host dispatch with CPU
// substitutes only at the device and collective boundaries.
namespace full {
struct Engine {
    struct { Id rank = 0; } cfg;
    std::vector<float> p_raw_buf = std::vector<float>(kVocab);
    Id tmp_u32[2]{};
};
namespace ops {
void logits_local_argmax(const float *x, Id rows, Id n, Id offset, Id *token, float *) {
    assert(rows == 1 && n == kVocab && offset == 0);
    *token = std::max_element(x, x+n) - x;
}
void logits_local_gumbel(const float *x, Id rows, Id n, Id offset, float inv, Word seed,
                         Word step, Id me, Id *token, float *) {
    assert(rows == 1 && n == kVocab && offset == 0 && me == 0);
    float best = -INFINITY;
    *token = UINT32_MAX;
    for (Id rank = 0, t = 0; rank < 3; ++rank) {
        for (int c = 0; c < sizes[rank]; ++c, ++t) {
            Rng hash(0);
            // splitmix permits a zero input while the Rng constructor substitutes it.
            hash.state = seed ^ (step * gamma_step) ^ (Word(rank) << 48) ^ t;
            float s = x[t] * inv + gumbel_noise(hash.next());
            if (s > best || (s == best && t < *token)) {
                best = s;
                *token = t;
            }
        }
    }
}
}
hm_engine_status_t readback_pick(Engine &e, Id *out) {
    *out = e.tmp_u32[0];
    return HM_ENGINE_OK;
}
hm_engine_status_t gather_full_logits(Engine &, const float *x, Id n, Id offset, float *out) {
    assert(offset == 0 && n == kVocab);
    std::copy_n(x, n, out);
    return HM_ENGINE_OK;
}
hm_engine_status_t agree_token(Engine &, Id t) {
    return t < kVocab ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
}
#include "sample_row.inc"

void compare() {
    Engine e;
    std::vector<float> x(kVocab, -1024.f);
    int tested = 0;
    for (auto sp : {plain, greedy, filtered, SampleParams{.7f, .8f, 5},
                    SampleParams{.05f, .95f, 0}, SampleParams{.001f, 1.f, 12}}) {
        for (Word seed = 0; seed < 12; ++seed) {
            sp.seed = seed;
            Row row = seed ? logits({Id(seed)}, 3) : Row{};
            for (Id i = 0; i < row.size(); ++i) x[global_id(i)] = row[i];
            auto key = ledger(seed, 3, seed, true);
            Id t;
            auto status = sample_row(e, x.data(), kVocab, 0, sp, key.step, key.seq, key.pos, &t);
            assert(status == HM_ENGINE_OK && t == global_id(pick(row, sp, key).token));
            ++tested;
        }
    }
    std::printf("full-width dispatch comparisons=%d\n", tested);
}
}

// Simulate three streams parked at a nonzero output index. A null batch
// advances only the global step. Drafts predict contiguous steps, then each
// scheduled stream samples once with its actual key, ignoring stale guesses.
void interleaved() {
    constexpr Id start = 37;
    int draws = 0, stale = 0, rejected = 0;
    for (auto sp : {plain, filtered}) {
        std::array<Tokens, 3> serial, emitted, drafts;
        std::array<Word, 3> predicted{};
        for (Word step = 120; step < 200; ++step) {
            if (step % 7 == 0) continue;
            for (Id j = 0; j < 3; ++j) {
                Id i = (step + j) % 3;
                if ((i + step) % 5 == 0) continue;
                Id seq = 51 + i;
                Key ordinary{77, step, seq, start + Id(serial[i].size())};
                auto ref = pick(logits(serial[i], seq), sp, ordinary);
                serial[i].push_back(ref.token);
            }
            for (Id i = 0; i < 3; ++i) {
                if ((i + step) % 5 == 0) continue;
                Id seq = 51 + i, pos = start + emitted[i].size();
                if (drafts[i].empty()) {
                    Tokens prefix = emitted[i];
                    predicted[i] = step;
                    for (Id r = 0; r < 4; ++r) {
                        Id t = pick(logits(prefix, seq), sp, {77, step+r, seq, pos+r}).token;
                        drafts[i].push_back(t);
                        prefix.push_back(t);
                    }
                }
                stale += predicted[i]++ != step;
                auto y = pick(logits(emitted[i], seq), sp, {77, step, seq, pos});
                if (drafts[i].front() != y.token) {
                    drafts[i].clear();
                    ++rejected;
                } else {
                    drafts[i].erase(drafts[i].begin());
                }
                emitted[i].push_back(y.token);
                ++draws;
            }
            assert(serial == emitted);
        }
    }
    assert(stale && rejected);
    std::printf("interleaved draws=%d stale predictions=%d rejected=%d\n", draws, stale, rejected);
}

int main() {
    cpu_set_t cpus;
    assert(sched_getaffinity(0, sizeof(cpus), &cpus) == 0);
    assert(CPU_COUNT(&cpus) == 1 && CPU_ISSET(3, &cpus));
    split32_extents(kVocab, sizes);
    assert(spec_verify_plan(0, nullptr, HM_CONTEXT_MAX, 0, 0).rows == 0);
    assert(spec_verify_plan(0, nullptr, 0, 7, 7).rows == 0);
    full::compare();
    objections();
    parity();
    interleaved();
    for (float delta : {0.f, .125f, .5f, 2.f, -1.f}) {
        opportunity(plain, "G", delta);
        opportunity(filtered, "CDF", delta);
    }
}
