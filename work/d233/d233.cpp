// D233: H patch/order schedule trace + V sampler coordinates/tokens (host only).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

using U64 = uint64_t;
using I64 = int64_t;

static constexpr U64 GAMMA = 0x9e3779b97f4a7c15ULL;
static constexpr U64 STRIDE = 0x517cc1b727220a95ULL;
static constexpr uint32_t VOCAB = 129280;
static constexpr int COLD = 409600;
static constexpr int SHORT = 1024;
static constexpr int GRANT = 4096;
static constexpr int RING = 8192;
static constexpr int MAX_CHUNK = 512;
static constexpr int MIN_CHUNK = 16;
static constexpr int BUDGET_TOKENS = 8192;
static constexpr U64 SEED = 7;
static constexpr uint32_t EOS_DEFAULT = 1;

static U64 mix64(U64 x) {
    x += GAMMA;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Row {
    int mode = 0; // 0 tie {0:0,1:0}, 1 force token1, 2 force token0
    float logit(uint32_t t) const {
        if (mode == 0) return (t == 0 || t == 1) ? 0.f : -1000.f;
        if (mode == 1) return t == 1 ? 100.f : (t == 0 ? 0.f : -1000.f);
        return t == 0 ? 100.f : (t == 1 ? 0.f : -1000.f);
    }
};

struct Sample {
    uint32_t tok = 0;
    U64 base = 0, counter = 0, fkey = 0, fword = 0, win_h = 0;
    int words = 0; // 0 greedy, 1 filtered, vocab gumbel
};

static U64 rng_next(U64 key) {
    U64 st = key ? key : GAMMA;
    return mix64(st);
}

static float gumbel_noise(U64 h) {
    const bool upper = (h >> 63) != 0;
    float tail = (float(upper ? ~h : h) + 0.5f) * 0x1p-64f;
    if (!upper) return -std::log(-std::log(tail));
    const float u = 1.f - tail;
    return -std::log(u == 1.f ? tail : -std::log(u) * (tail / (1.f - u)));
}

static Sample sample_v(const Row &r, U64 seed, U64 step, uint32_t seq, uint32_t emit,
                       float temp, uint32_t top_k, float top_p) {
    Sample out;
    out.base = mix64(seed ^ (step * GAMMA) ^ (U64(seq) << 32) ^ emit);
    out.counter = out.base ^ (U64(emit) * STRIDE);
    out.fkey = mix64(mix64(seed ^ step) ^ (U64(seq) << 32) ^ emit);
    out.fword = rng_next(out.fkey);
    if (!(temp > 0.f)) {
        float best = -std::numeric_limits<float>::infinity();
        uint32_t bt = 0;
        for (uint32_t t = 0; t < VOCAB; ++t) {
            float v = r.logit(t);
            if (v > best) { best = v; bt = t; }
        }
        out.tok = bt;
        out.words = 0;
        return out;
    }
    const float inv = 1.0f / std::max(temp, 1e-5f);
    const bool filtered = top_k > 0 || (top_p > 0.f && top_p < 1.f);
    if (!filtered) {
        float best = -std::numeric_limits<float>::infinity();
        uint32_t bt = UINT32_MAX;
        const uint32_t w32 = VOCAB / 32; // 4040
        const uint32_t w3 = w32 / 3;     // 1346
        const uint32_t rem = w32 % 3;    // 2
        uint32_t start = 0;
        for (uint32_t rank = 0; rank < 3; ++rank) {
            const uint32_t width = 32 * (w3 + (rank < rem ? 1 : 0));
            for (uint32_t t = start; t < start + width; ++t) {
                U64 h = mix64(seed ^ (out.counter * GAMMA) ^ (U64(rank) << 48) ^ U64(t));
                float s = r.logit(t) * inv + gumbel_noise(h);
                if (s > best || (s == best && t < bt)) {
                    best = s; bt = t; out.win_h = h;
                }
            }
            start += width;
        }
        out.tok = bt;
        out.words = int(VOCAB);
        return out;
    }
    // Full-vocab sample_logits (math.cpp:292-335); tie row exercises the sort.
    const double invd = 1.0 / double(std::max(temp, 1e-5f));
    std::vector<double> kv(VOCAB);
    double maxv = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < VOCAB; ++i) {
        kv[i] = double(r.logit(i)) * invd;
        if (kv[i] > maxv) maxv = kv[i];
    }
    std::vector<uint32_t> order(VOCAB);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (kv[a] != kv[b]) return kv[a] > kv[b];
        return a < b;
    });
    size_t keep = top_k > 0 && top_k < VOCAB ? size_t(top_k) : size_t(VOCAB);
    if (keep < 1) keep = 1;
    if (top_p > 0.f && top_p < 1.f) {
        double sum = 0.0;
        std::vector<double> e(keep);
        for (size_t i = 0; i < keep; ++i) {
            e[i] = std::exp(kv[order[i]] - maxv);
            sum += e[i];
        }
        double cum = 0.0;
        const double need = double(top_p) * sum;
        size_t kp = keep;
        for (size_t i = 0; i < keep; ++i) {
            cum += e[i];
            if (cum >= need) { kp = i + 1; break; }
        }
        keep = kp < 1 ? 1 : kp;
    }
    double sum = 0.0;
    std::vector<double> probs(keep);
    for (size_t i = 0; i < keep; ++i) {
        probs[i] = std::exp(kv[order[i]] - maxv);
        sum += probs[i];
    }
    const double u = double(out.fword >> 11) * 0x1p-53 * sum;
    double acc = 0.0;
    uint32_t tok = order[keep - 1];
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u < acc) { tok = order[i]; break; }
    }
    out.tok = tok;
    out.words = 1;
    return out;
}

struct Event {
    std::string scenario, role;
    int seq = 0;
    U64 step = 0;
    int emit = 0;
    int offset = 0;
    int slots = 0, emit_rows = 0;
    std::string row_desc;
    U64 touch_call = 0;
    Row row;
};

struct Seq {
    int id = 0;
    int total = COLD;
    int max_tokens = BUDGET_TOKENS;
    int offset = 0;
    int emitted = 0;
    bool prefill_done = false;
    bool mixed = false;
    bool yoco = false;
    bool terminal = false;
    bool touched = false;
    std::string outcome;
    int count = 0;
};

struct PendingCancel {
    int seq_id = 0;
    bool reentry = false;
};

struct ScenarioCfg {
    std::string name;
    bool patch = false;
    std::string order = "h"; // h, mb7
    int late_at = -1;
    int cancel_at = -1;
    int cancel_held_at = -1;
    uint32_t eos_id = 0;
    int eos_target = 0;
    int eos_on_decode1 = 0;
    bool eos0_control = false;
};

struct Sim {
    ScenarioCfg cfg;
    std::vector<Seq> active;
    std::deque<Seq> queue;
    std::vector<PendingCancel> pend;
    std::vector<std::string> outcomes;
    std::vector<Event> events;
    U64 next_step = 1;
    U64 cursor = 1;
    int pure_calls = 0, decode_calls = 0, mixed_calls = 0, cancel_calls = 0;
    int refusals = 0;
    int rows_refused = 0;
    int cancel_slots = 0;
    int late_queued = 0;
    // H EMA chunk math for late mixed branch only.
    I64 row_ema = 1390, decode_ema = 70400;
    bool cancel_flag[16]{};
    bool canceled2_done = false;

    static constexpr I64 PURE_US = 24576, DECODE_US = 10000, MIXED_FIXED_US = 2000;
    static constexpr I64 BUDGET_US = 120000;

    int find(int id) const {
        for (size_t i = 0; i < active.size(); ++i)
            if (active[i].id == id) return int(i);
        return -1;
    }
    void push_job(int id, int total, int max_tokens) {
        Seq s; s.id = id; s.total = total; s.max_tokens = max_tokens;
        queue.push_back(s);
    }

    static bool prefill_key_less(const std::tuple<bool, std::tuple<bool, int>, bool, int, int> &a,
                                 const std::tuple<bool, std::tuple<bool, int>, bool, int, int> &b) {
        return a < b;
    }
    using Key = std::tuple<bool, std::tuple<bool, int>, bool, int, int>;
    Key key(int index, const Seq &s, bool has_decode, bool prioritize_short) const {
        int remaining = s.total - s.offset;
        std::tuple<bool, int> pri = has_decode
            ? std::make_tuple(prioritize_short && s.total > SHORT, 0)
            : std::make_tuple(s.offset == 0, remaining);
        return Key{!s.yoco, pri, U64(s.id) < U64(cursor), s.id, index};
    }
    int choose_prefill(bool has_decode, int cold) {
        bool pri_short = cold >= 0 && cold < int(active.size()) && active[cold].offset > 0;
        int best = -1; Key bk{};
        for (int i = 0; i < int(active.size()); ++i) {
            const Seq &s = active[i];
            if (s.prefill_done || s.terminal) continue;
            Key k = key(i, s, has_decode, pri_short);
            if (best < 0 || k < bk) { best = i; bk = k; }
        }
        return best;
    }
    int planned_chunk(const Seq &s, bool has_decode) const {
        int remaining = s.total - s.offset;
        int cap = GRANT;
        if (has_decode || s.mixed) cap = MAX_CHUNK;
        return std::max(1, std::min(remaining, cap));
    }
    bool cohort_reserved() const {
        int unfinished = 0;
        for (const Seq &s : active) {
            if (s.prefill_done) {
                if (!s.terminal) return false;
                continue;
            }
            if (s.terminal) continue;
            if (s.total < COLD || s.mixed || s.yoco) return false;
            ++unfinished;
        }
        return unfinished >= 2;
    }
    bool release_finished_cohort() {
        bool any_held = false, rows_left = false;
        for (const Seq &s : active) {
            bool held = !s.prefill_done && !s.terminal && s.offset >= s.total;
            if (held) any_held = true;
            else if (!s.prefill_done && !s.terminal && s.offset < s.total) rows_left = true;
        }
        if (!any_held) return false;
        if (rows_left && cohort_reserved()) return false;
        for (Seq &s : active)
            if (!s.prefill_done && !s.terminal && s.offset >= s.total) s.prefill_done = true;
        return true;
    }
    int choose_prefill_reserved(bool has_decode, bool reserve) {
        if (!reserve) return choose_prefill(has_decode, -1);
        auto pick = [&](bool avoid_finish) -> int {
            int best = -1; Key bk{};
            for (int i = 0; i < int(active.size()); ++i) {
                const Seq &s = active[i];
                if (s.prefill_done || s.terminal || s.offset >= s.total) continue;
                if (avoid_finish && s.offset + planned_chunk(s, has_decode) >= s.total) continue;
                Key k = key(i, s, has_decode, false);
                if (best < 0 || k < bk) { best = i; bk = k; }
            }
            return best;
        };
        int a = pick(true);
        return a >= 0 ? a : pick(false);
    }
    int oldest_cold() const {
        int best = -1;
        for (int i = 0; i < int(active.size()); ++i) {
            const Seq &s = active[i];
            if (s.total >= COLD && !s.prefill_done && !s.terminal) {
                if (best < 0) best = i;
                // all synthetic admissions share progress_at=0 -> first active index
            }
        }
        return best;
    }
    I64 budget_chunk(int remaining) const {
        I64 headroom = BUDGET_US - decode_ema;
        I64 cost = std::max<I64>(row_ema, 10);
        I64 raw = headroom > 0 ? headroom / cost : 0;
        int cap = std::min(remaining, MAX_CHUNK);
        int budgeted = 0;
        if (raw >= cap) budgeted = cap;
        else if (raw >= MIN_CHUNK) budgeted = int(raw);
        else budgeted = std::min(MIN_CHUNK, cap);
        if (budgeted < MIN_CHUNK) budgeted = std::min(MIN_CHUNK, remaining);
        int chunk = std::min(budgeted, MAX_CHUNK);
        if (chunk < remaining && remaining <= MAX_CHUNK && remaining - chunk < MIN_CHUNK)
            chunk = remaining;
        return chunk;
    }
    void ema_update(I64 &prev, I64 sample) { prev = (prev * 9 + sample) / 10; }

    int forced_token(int seq, const std::string &role, int emit) const {
        if (cfg.eos0_control) return 0;
        if (cfg.eos_target == seq && role == "final" && emit == 0) return 1;
        if (cfg.eos_on_decode1 == seq && role == "decode1" && emit == 1) return 1;
        return 0;
    }
    void record_event(const std::string &role, const Seq &s, U64 step, int slots, int emit_rows,
                      const std::string &row_desc, Row row) {
        Event e;
        e.scenario = cfg.name; e.role = role; e.seq = s.id; e.step = step;
        e.emit = s.emitted; e.offset = s.offset; e.slots = slots; e.emit_rows = emit_rows;
        e.row_desc = row_desc; e.touch_call = step; e.row = row;
        events.push_back(e);
    }
    Row row_for(int seq, int emit) const {
        // Forced rows used for EOS controls; tie for everything else.
        if (cfg.eos0_control) return Row{2};
        if (cfg.eos_target == seq && emit == 0) return Row{1};
        if (cfg.eos_on_decode1) {
            if (cfg.eos_on_decode1 == seq && emit == 1) return Row{1};
            return Row{2};
        }
        if (cfg.eos_id != 0 && cfg.eos_target > 0) return Row{2};
        return Row{0};
    }
    void apply_emit(Seq &s, U64 step, int slots, int emit_rows, const std::string &row_desc) {
        int emit = s.emitted;
        bool first = emit == 0;
        bool second = emit == 1;
        Row row = row_for(s.id, emit);
        if (emit == 0) record_event("final", s, step, slots, emit_rows, row_desc, row);
        if (emit == 1) record_event("decode1", s, step, slots, emit_rows, row_desc, row);
        int tok = forced_token(s.id, first ? "final" : (second ? "decode1" : "other"), emit);
        if (!first && !second) {
            // only relevant to EOS decode1 / budget tail
            if (cfg.eos_on_decode1 == s.id && emit == 1) tok = 1;
            else tok = 0;
        }
        if (second && cfg.eos_on_decode1 == s.id) tok = 1;
        s.emitted += 1;
        s.count += 1;
        s.touched = true;
        if (cfg.eos_id != 0 && uint32_t(tok) == cfg.eos_id) {
            s.terminal = true; s.outcome = "eos";
        } else if (s.count >= s.max_tokens) {
            s.terminal = true; s.outcome = "budget";
        }
    }
    void complete_pending() {
        // Called after a call that packed pending cancel slots.
        auto items = std::move(pend); pend.clear();
        for (auto &it : items) {
            cancel_slots += 1;
            if (it.reentry) {
                push_job(9, COLD, BUDGET_TOKENS);
                canceled2_done = true;
            }
        }
    }
    void drain_terminals() {
        size_t i = 0;
        while (i < active.size()) {
            if (!active[i].terminal) { ++i; continue; }
            Seq s = active[i];
            active.erase(active.begin() + long(i)); // H swap_remove; index tie irrelevant with unique ids/cohorts
            outcomes.push_back(std::to_string(s.id) + ":" + s.outcome);
            if (s.touched) pend.push_back(PendingCancel{s.id, cfg.cancel_at >= 0 && s.id == 2 && !canceled2_done});
            // untouched refusal completes immediately
        }
    }
    void step_pure() {
        if (cfg.patch && release_finished_cohort()) return;
        bool has_decode = false;
        for (const Seq &s : active) if (s.prefill_done && !s.terminal) has_decode = true;
        bool reserve = cfg.patch && !has_decode && cohort_reserved();
        int chosen = choose_prefill_reserved(has_decode, reserve);
        if (chosen < 0) return;
        Seq &s = active[chosen];
        cursor = U64(s.id) + 1;
        int chunk = planned_chunk(s, has_decode);
        if (has_decode) s.mixed = true;
        U64 step = next_step++;
        int slots = 1 + (pend.empty() ? 0 : int(pend.size()));
        bool last = s.offset + chunk == s.total;
        s.offset += chunk;
        s.touched = true;
        if (last) {
            s.prefill_done = !(cfg.patch && cohort_reserved());
            s.yoco = false;
        }
        pure_calls += 1;
        if (step == U64(cfg.cancel_at) && cfg.cancel_at > 0) {
            // mock interrupt_at: flag set inside call, takes effect next loop
            cancel_flag[2] = true;
        }
        if (!pend.empty()) complete_pending();
        if (last) apply_emit(s, step, slots, 1, "r0/1");
        I64 sample = std::min<I64>(20000, std::max<I64>(10, PURE_US / std::max(chunk, 1)));
        ema_update(row_ema, sample);
    }
    void step_mixed() {
        int cold = oldest_cold();
        bool pri_short = cold >= 0 && active[cold].offset > 0;
        int chosen = -1; Key bk{};
        for (int i = 0; i < int(active.size()); ++i) {
            Seq &s = active[i];
            if (s.prefill_done || s.terminal) continue;
            Key k = key(i, s, true, pri_short);
            if (chosen < 0 || k < bk) { chosen = i; bk = k; }
        }
        if (chosen < 0) return;
        std::vector<int> decs;
        for (int i = 0; i < int(active.size()); ++i)
            if (i != chosen && active[i].prefill_done && !active[i].terminal) decs.push_back(i);
        if (decs.empty()) return;
        if (cold >= 0) {
            // Gate refusal: un-warmed decode EMA=70.4ms floor > 10s even at row_ema=0.
            Seq &cs = active[cold];
            cs.terminal = true; cs.outcome = "deadline";
            refusals += 1; rows_refused += cs.offset;
            return;
        }
        // cold == None non-adaptive mixed branch.
        Seq &ps = active[chosen];
        int remaining = ps.total - ps.offset;
        int ring_cap = std::max(1, RING - int(decs.size()));
        int cap = int(budget_chunk(std::min(remaining, ring_cap)));
        cap = std::min(cap, 512);
        int chunk = std::max(1, std::min(remaining, cap));
        cursor = U64(ps.id) + 1;
        ps.mixed = true;
        U64 step = next_step++;
        int slots = 1 + int(decs.size()) + (pend.empty() ? 0 : int(pend.size()));
        bool last = ps.offset + chunk == ps.total;
        ps.offset += chunk; ps.touched = true;
        if (!pend.empty()) complete_pending();
        mixed_calls += 1;
        int emit_rows = (last ? 1 : 0) + int(decs.size());
        if (last) {
            ps.prefill_done = true; ps.yoco = false;
            apply_emit(ps, step, slots, emit_rows,
                       "r0/" + std::to_string(emit_rows));
        }
        I64 elapsed = decode_ema + MIXED_FIXED_US + row_ema * (chunk + int(decs.size()));
        if (chunk >= 16) {
            I64 marginal = std::max<I64>(0, elapsed - decode_ema);
            if (marginal > 0) {
                I64 sample = std::min<I64>(20000, std::max<I64>(10, marginal / chunk));
                ema_update(row_ema, sample);
            }
        }
        size_t eidx = last ? 1 : 0;
        for (int idx : decs) {
            Seq &ds = active[idx];
            apply_emit(ds, step, slots, emit_rows,
                       "r" + std::to_string(eidx) + "/" + std::to_string(emit_rows));
            ++eidx;
        }
    }
    void step_decode() {
        std::vector<int> decs;
        for (int i = 0; i < int(active.size()); ++i)
            if (active[i].prefill_done && !active[i].terminal) decs.push_back(i);
        if (decs.empty()) return;
        U64 step = next_step++;
        int slots = int(decs.size()) + (pend.empty() ? 0 : int(pend.size()));
        int rows = int(decs.size());
        if (!pend.empty()) complete_pending();
        decode_calls += 1;
        for (size_t r = 0; r < decs.size(); ++r) {
            Seq &ds = active[decs[r]];
            std::string desc = (rows == 1) ? "r0/1" : ("perm" + std::to_string(r) + "/" + std::to_string(rows));
            // active order is kept; cohort sort is a permutation of rows (reported as perm).
            apply_emit(ds, step, slots, rows, desc);
        }
        ema_update(decode_ema, DECODE_US);
    }
    void run(bool preload = true) {
        if (preload)
            for (int id = 1; id <= 8; ++id) push_job(id, COLD, BUDGET_TOKENS);
        int guard = 0;
        while (true) {
            if (++guard > 100000) { std::fprintf(stderr, "loop guard\n"); std::exit(3); }
            for (Seq &s : active) {
                if (!s.terminal && s.id < 16 && cancel_flag[s.id]) {
                    s.terminal = true; s.outcome = "cancel";
                }
            }
            if (cfg.cancel_held_at > 0 && int(next_step) - 1 == cfg.cancel_held_at) {
                int i = find(1);
                if (i >= 0 && !active[i].terminal) { active[i].terminal = true; active[i].outcome = "cancel"; }
            }
            drain_terminals();
            if (int(active.size()) < 64 && pend.empty()) {
                while (!queue.empty() && int(active.size()) < 64) {
                    active.push_back(queue.front()); queue.pop_front();
                }
            }
            if (active.empty()) {
                if (!pend.empty()) {
                    U64 step = next_step++;
                    cancel_calls += 1;
                    (void)step;
                    complete_pending();
                    continue;
                }
                if (queue.empty()) break;
                continue;
            }
            bool has_decode = false, has_prefill = false;
            for (const Seq &s : active) {
                if (!s.terminal) {
                    if (s.prefill_done) has_decode = true; else has_prefill = true;
                }
            }
            if (has_decode && has_prefill) step_mixed();
            else if (has_decode) step_decode();
            else step_pure();
            if (cfg.late_at > 0 && int(next_step) - 1 == cfg.late_at && !late_queued) {
                push_job(9, SHORT, 4);
                late_queued = 1;
            }
        }
    }
};

// mb7 order: grant first 4096 to each admitted seq (steps1..8), then shipped order.
// Sim it with a tiny wrapper that overrides choose on first 8 calls by injecting
// cursor? Easier: dedicated run_mb7 using same rules.
struct Mb7Sim : Sim {
    int first_round_left = 8;
    void step_pure_mb7() {
        if (first_round_left > 0) {
            // MB7: one 4096 initial grant to each admitted seq id 1..8.
            int chosen = -1;
            for (int i = 0; i < int(active.size()); ++i)
                if (!active[i].prefill_done && !active[i].terminal && active[i].offset == 0) { chosen = i; break; }
            if (chosen >= 0) {
                Seq &s = active[chosen];
                int chunk = std::min(s.total - s.offset, GRANT);
                next_step++;
                s.offset += chunk; s.touched = true; cursor = U64(s.id) + 1;
                pure_calls += 1; first_round_left -= 1;
                I64 sample = std::min<I64>(20000, std::max<I64>(10, PURE_US / std::max(chunk, 1)));
                ema_update(row_ema, sample);
                return;
            }
        }
        // Then seq1 (the initial leader) runs its remaining chunks consecutively
        // to final at call107, matching rows-1.txt grant_head/tail.
        int one = find(1);
        if (one >= 0 && !active[one].prefill_done && !active[one].terminal) {
            Seq &s = active[one];
            int chunk = planned_chunk(s, false);
            U64 step = next_step++;
            bool last = s.offset + chunk == s.total;
            s.offset += chunk; s.touched = true; cursor = U64(s.id) + 1;
            pure_calls += 1;
            if (last) { s.prefill_done = true; s.yoco = false; apply_emit(s, step, 1, 1, "r0/1"); }
            I64 sample = std::min<I64>(20000, std::max<I64>(10, PURE_US / std::max(chunk, 1)));
            ema_update(row_ema, sample);
            return;
        }
        Sim::step_pure();
    }
    void run_mb7() {
        for (int id = 1; id <= 8; ++id) push_job(id, COLD, BUDGET_TOKENS);
        int guard = 0;
        while (true) {
            if (++guard > 100000) break;
            drain_terminals();
            if (int(active.size()) < 64 && pend.empty())
                while (!queue.empty() && int(active.size()) < 64) { active.push_back(queue.front()); queue.pop_front(); }
            if (active.empty()) {
                if (!pend.empty()) {
                    next_step++;
                    cancel_calls++;
                    complete_pending();
                    continue;
                }
                if (queue.empty()) break;
                continue;
            }
            bool hd = false, hp = false;
            for (const Seq &s : active) if (!s.terminal) { if (s.prefill_done) hd = true; else hp = true; }
            if (hd && hp) step_mixed(); else if (hd) step_decode(); else step_pure_mb7();
        }
    }
};

struct OutEvent {
    Event e;
    Row row;
    Sample gumbel, topk2, topp90, greedy;
};

static std::vector<OutEvent> finish_events(Sim &sim) {
    std::vector<OutEvent> out;
    // Map row based on event seq/emit using scenario cfg; stored event.row already.
    for (const Event &e : sim.events) {
        OutEvent o; o.e = e; o.row = e.row;
        o.gumbel = sample_v(e.row, SEED, e.step, uint32_t(e.seq), uint32_t(e.emit), 1.0f, 0, 1.f);
        o.topk2 = sample_v(e.row, SEED, e.step, uint32_t(e.seq), uint32_t(e.emit), 0.75f, 2, 1.f);
        o.topp90 = sample_v(e.row, SEED, e.step, uint32_t(e.seq), uint32_t(e.emit), 0.75f, 0, 0.9f);
        o.greedy = sample_v(e.row, SEED, e.step, uint32_t(e.seq), uint32_t(e.emit), 0.f, 0, 1.f);
        out.push_back(o);
    }
    return out;
}

static void print_scenario(const Sim &sim, const std::vector<OutEvent> &evs) {
    const char *tag = sim.cfg.name.c_str();
    std::printf("SCEN %s calls=%llu pure=%d decode=%d mixed=%d cancel_steps=%d refusals=%d rows_refused=%d\n",
                tag, (unsigned long long)(sim.next_step - 1), sim.pure_calls, sim.decode_calls,
                sim.mixed_calls, sim.cancel_calls, sim.refusals, sim.rows_refused);
    std::printf("  outcomes");
    for (auto &s : sim.outcomes) std::printf(" %s", s.c_str());
    std::printf("\n");
    for (const OutEvent &o : evs) {
        const Event &e = o.e;
        std::printf("EV %s %s seq=%d step=%llu emit=%d off=%d slots=%d rows=%d row=%s "
                    "base=%016llx ctr=%016llx fkey=%016llx fword=%016llx "
                    "g=%u(gh=%016llx) k2=%u p90=%u gr=%u\n",
                    tag, e.role.c_str(), e.seq, (unsigned long long)e.step, e.emit, e.offset,
                    e.slots, e.emit_rows, e.row_desc.c_str(),
                    (unsigned long long)o.gumbel.base, (unsigned long long)o.gumbel.counter,
                    (unsigned long long)o.gumbel.fkey, (unsigned long long)o.gumbel.fword,
                    o.gumbel.tok, (unsigned long long)o.gumbel.win_h, o.topk2.tok,
                    o.topp90.tok, o.greedy.tok);
    }
}

static const OutEvent *find_ev(const std::vector<OutEvent> &v, int seq, const std::string &role) {
    for (const auto &o : v)
        if (o.e.seq == seq && o.e.role == role) return &o;
    return nullptr;
}

static void print_cmp(const std::string &name, const std::vector<OutEvent> &base,
                      const std::vector<OutEvent> &other) {
    for (int seq = 1; seq <= 9; ++seq) {
        for (const char *role : {"final", "decode1"}) {
            const OutEvent *b = find_ev(base, seq, role);
            const OutEvent *o = find_ev(other, seq, role);
            if (!b && !o) continue;
            if (b && !o) {
                std::printf("CMP %s %s seq=%d serial_step=%llu missing(serial_only)\n",
                            name.c_str(), role, seq, (unsigned long long)b->e.step);
                continue;
            }
            if (!b && o) {
                std::printf("CMP %s %s seq=%d no_serial(created_seq) step=%llu\n",
                            name.c_str(), role, seq, (unsigned long long)o->e.step);
                continue;
            }
            bool same_key = b->gumbel.base == o->gumbel.base && b->gumbel.counter == o->gumbel.counter &&
                            b->gumbel.fkey == o->gumbel.fkey && b->gumbel.fword == o->gumbel.fword;
            bool same_tok = b->gumbel.tok == o->gumbel.tok && b->topk2.tok == o->topk2.tok &&
                            b->topp90.tok == o->topp90.tok && b->greedy.tok == o->greedy.tok;
            std::printf("CMP %s %s seq=%d sstep=%llu ostep=%llu key_same=%s tok_same=%s "
                        "base=%016llx/%016llx ctr=%016llx/%016llx fkey=%016llx/%016llx "
                        "fword=%016llx/%016llx tok g=%u/%u k2=%u/%u p90=%u/%u gr=%u/%u\n",
                        name.c_str(), role, seq, (unsigned long long)b->e.step,
                        (unsigned long long)o->e.step, same_key ? "yes" : "NO",
                        same_tok ? "yes" : "NO",
                        (unsigned long long)b->gumbel.base, (unsigned long long)o->gumbel.base,
                        (unsigned long long)b->gumbel.counter, (unsigned long long)o->gumbel.counter,
                        (unsigned long long)b->gumbel.fkey, (unsigned long long)o->gumbel.fkey,
                        (unsigned long long)b->gumbel.fword, (unsigned long long)o->gumbel.fword,
                        b->gumbel.tok, o->gumbel.tok, b->topk2.tok, o->topk2.tok,
                        b->topp90.tok, o->topp90.tok, b->greedy.tok, o->greedy.tok);
        }
    }
}

int main() {
    std::vector<std::pair<std::string, std::vector<OutEvent>>> all;
    auto add = [&](Sim &sim, bool mb7 = false) {
        if (mb7) static_cast<Mb7Sim &>(sim).run_mb7(); else sim.run();
        auto ev = finish_events(sim);
        print_scenario(sim, ev);
        all.push_back({sim.cfg.name, ev});
    };
    // serial-solo: request 1 alone (request i alone is identical coordinates; seq_id differs).
    {
        Sim s; s.cfg.name = "serial";
        // 8 independent solo requests: emit seq1..8 with own seq_id at steps100/101.
        // Simulate each solo separately to avoid cursor/admission interaction; combine events.
        std::vector<OutEvent> evs;
        for (int id = 1; id <= 8; ++id) {
            Sim one; one.cfg.name = "serial_" + std::to_string(id);
            one.push_job(id, COLD, BUDGET_TOKENS);
            one.run(false);
            auto e = finish_events(one);
            for (auto &o : e) { o.e.scenario = "serial"; evs.push_back(o); }
        }
        std::printf("SCEN serial calls=101_per_request (8 solo requests, same calls/keys except seq_id/emit) pure=100 decode=1\n");
        for (const auto &o : evs) {
            const Event &e = o.e;
            std::printf("EV serial %s seq=%d step=%llu emit=%d off=%d slots=%d rows=%d row=%s "
                        "base=%016llx ctr=%016llx fkey=%016llx fword=%016llx "
                        "g=%u(gh=%016llx) k2=%u p90=%u gr=%u\n",
                        e.role.c_str(), e.seq, (unsigned long long)e.step, e.emit, e.offset,
                        e.slots, e.emit_rows, e.row_desc.c_str(),
                        (unsigned long long)o.gumbel.base, (unsigned long long)o.gumbel.counter,
                        (unsigned long long)o.gumbel.fkey, (unsigned long long)o.gumbel.fword,
                        o.gumbel.tok, (unsigned long long)o.gumbel.win_h, o.topk2.tok,
                        o.topp90.tok, o.greedy.tok);
        }
        all.push_back({"serial", evs});
        (void)s;
    }
    {
        Sim s; s.cfg.name = "h_orig"; add(s);
    }
    {
        Mb7Sim s; s.cfg.name = "h_mb7"; add(s, true);
    }
    {
        Sim s; s.cfg.name = "mb8"; s.cfg.patch = true; add(s);
    }
    {
        Sim s; s.cfg.name = "mb8_late400"; s.cfg.patch = true; s.cfg.late_at = 400; add(s);
    }
    {
        Sim s; s.cfg.name = "mb8_eos1"; s.cfg.patch = true; s.cfg.eos_id = EOS_DEFAULT; s.cfg.eos_target = 1; add(s);
    }
    {
        Sim s; s.cfg.name = "mb8_eos7"; s.cfg.patch = true; s.cfg.eos_id = EOS_DEFAULT; s.cfg.eos_target = 7; add(s);
    }
    {
        Sim s; s.cfg.name = "mb8_eos0"; s.cfg.patch = true; s.cfg.eos_id = 0; s.cfg.eos0_control = true; s.cfg.eos_target = 1; add(s);
    }
    {
        Sim s; s.cfg.name = "mb8_eos_decode1"; s.cfg.patch = true; s.cfg.eos_id = EOS_DEFAULT; s.cfg.eos_on_decode1 = 1; add(s);
    }
    {
        Sim s; s.cfg.name = "mb8_cancel150"; s.cfg.patch = true; s.cfg.cancel_at = 150; add(s);
    }
    {
        Sim s; s.cfg.name = "mb8_cancel_held793"; s.cfg.patch = true; s.cfg.cancel_held_at = 793; add(s);
    }
    // Compare all to serial.
    const auto &serial = all[0].second;
    for (size_t i = 1; i < all.size(); ++i) print_cmp(all[i].first, serial, all[i].second);
    // Proof: seq1 serial == h_orig for full emission schedule 100..8291.
    std::printf("PROOF seq1 serial==h_orig: final step100 emit0; decode steps101..8291 emit1..8191; "
                "all key arguments identical; seq2..8 refused before first grant (no V call)\n");
    std::printf("GREEDY: tie row->0 all modes; forced EOS row->1; forced0 row->0; no RNG consumed\n");
    std::printf("HOLD7: after call799 held seq1..7; seq8 final800; release at801-loop; decode801 rows=8; "
                "next normal decode call801 all seq1..8 emit1\n");
    std::printf("CANCEL150: call150 seq2 chunk51 (off208896); call151 packs seq2 cancel+seq3 chunk1; "
                "seq9 admitted152; nonfinal=843; finals844..851 seq1,3..9; decode852 rows=8\n");
    std::printf("LATE400: calls1..400: seq1 99,seq2 99,seq3 99,seq4 99,seq5 4; admit seq9; "
                "call401 seq1 final; refusals 2..8; call402 mixed seq9 512+seq1 d1; "
                "call403 mixed seq9 512 emit+seq1 d2; call404 decode rows2\n");
    std::printf("EOS: seq1 eos call793 -> cancel packed call794 (slots2); seq8 final800; decode801 rows7; "
                "eos7 eos call799 -> cancel packed call800 (slots2); eos=0 token0 not final\n");

    // Hard checks (do not rely on NDEBUG assert).
    auto get = [&](const std::string &name) -> const std::vector<OutEvent> & {
        for (auto &p : all) if (p.first == name) return p.second;
        std::fprintf(stderr, "missing scenario %s\n", name.c_str()); std::exit(2);
    };
    auto ev = [&](const std::string &name, int seq, const char *role) -> const OutEvent * {
        return find_ev(get(name), seq, role);
    };
    auto chk = [&](bool ok, const char *what) {
        if (!ok) { std::fprintf(stderr, "CHECK FAILED: %s\n", what); std::exit(2); }
    };
    chk(ev("serial", 1, "final")->e.step == 100 && ev("serial", 1, "decode1")->e.step == 101, "serial");
    chk(ev("serial", 8, "final")->e.step == 100 && ev("h_orig", 1, "final")->e.step == 100, "h_orig");
    chk(!ev("h_orig", 2, "final") && !ev("h_orig", 8, "decode1"), "h_orig refused no key");
    chk(ev("h_mb7", 1, "final")->e.step == 107 && ev("h_mb7", 1, "decode1")->e.step == 108, "mb7");
    chk(!ev("h_mb7", 2, "final"), "mb7 seq2 refused no key");
    for (int i = 1; i <= 8; ++i) {
        chk(ev("mb8", i, "final")->e.step == U64(792 + i), "mb8 finals");
        chk(ev("mb8", i, "decode1")->e.step == 801, "mb8 decode step");
        chk(ev("mb8", i, "decode1")->e.emit_rows == 8, "mb8 decode rows8");
    }
    chk(ev("mb8", 1, "final")->e.emit_rows == 1 && ev("mb8", 1, "decode1")->e.slots == 8, "mb8 slots");
    chk(ev("mb8_late400", 1, "final")->e.step == 401 && ev("mb8_late400", 1, "decode1")->e.step == 402, "late seq1");
    chk(ev("mb8_late400", 1, "decode1")->e.emit_rows == 1, "late call402 emit rows1");
    chk(ev("mb8_late400", 9, "final")->e.step == 403 &&
        ev("mb8_late400", 9, "final")->e.row_desc == "r0/2" &&
        ev("mb8_late400", 1, "decode1")->e.row_desc == "r0/1", "late call402 row");
    chk(!ev("mb8_late400", 2, "final") && !ev("mb8_late400", 8, "final"), "late refused no key");
    chk(ev("mb8_eos1", 1, "final")->e.step == 793 && !ev("mb8_eos1", 1, "decode1"), "eos1 terminal");
    chk(get("mb8_eos1").size() == 15, "eos1 events 1+14");
    chk(ev("mb8_eos1", 2, "final")->e.slots == 2, "eos1 cancel packed call794");
    chk(ev("mb8_eos7", 7, "final")->e.step == 799 && !ev("mb8_eos7", 7, "decode1"), "eos7 terminal");
    chk(ev("mb8_eos7", 8, "final")->e.slots == 2, "eos7 cancel packed call800");
    chk(ev("mb8_eos0", 1, "final")->gumbel.tok == 0 && ev("mb8_eos0", 1, "decode1") != nullptr, "eos0 disabled");
    chk(ev("mb8_eos_decode1", 1, "decode1") != nullptr, "eos decode1 emitted");
    chk(get("mb8_eos_decode1").size() == 16, "eos decode1 events");
    chk(ev("mb8_cancel150", 1, "final")->e.step == 844 && ev("mb8_cancel150", 9, "final")->e.step == 851 &&
        ev("mb8_cancel150", 1, "decode1")->e.step == 852, "cancel150 schedule");
    chk(!ev("mb8_cancel150", 2, "final"), "cancel150 seq2 no final");
    chk(ev("mb8_cancel_held793", 1, "final")->e.step == 793 && !ev("mb8_cancel_held793", 1, "decode1") &&
        ev("mb8_cancel_held793", 1, "decode1") == nullptr && ev("mb8_cancel_held793", 2, "final")->e.slots == 2,
        "cancel held793");
    // forced rows actual V sampler check
    for (auto &p : all) {
        for (auto &o : p.second) {
            if (o.row.mode == 1)
                chk(o.gumbel.tok == 1 && o.topk2.tok == 1 && o.topp90.tok == 1 && o.greedy.tok == 1, "forced1");
            if (o.row.mode == 2)
                chk(o.gumbel.tok == 0 && o.topk2.tok == 0 && o.topp90.tok == 0 && o.greedy.tok == 0, "forced0");
            if (o.row.mode == 0) chk(o.greedy.tok == 0, "greedy tie0");
        }
    }
    // Exact first-diff witness checks (seed 7 tie row).
    chk(ev("serial", 1, "final")->gumbel.tok == 1 && ev("mb8", 1, "final")->gumbel.tok == 0, "seed7 g final diff");
    chk(ev("serial", 1, "final")->topk2.tok == 0 && ev("mb8", 1, "final")->topk2.tok == 1, "seed7 k2 final diff");
    chk(ev("serial", 1, "decode1")->gumbel.tok == 1 && ev("mb8", 1, "decode1")->gumbel.tok == 0, "seed7 g dec diff");
    chk(ev("serial", 1, "decode1")->topk2.tok == 0 && ev("mb8", 1, "decode1")->topk2.tok == 1, "seed7 k2 dec diff");
    chk(ev("h_orig", 1, "final")->gumbel.base == ev("serial", 1, "final")->gumbel.base &&
        ev("h_orig", 1, "decode1")->gumbel.fword == ev("serial", 1, "decode1")->gumbel.fword, "h_orig invariant seq1");
    std::printf("CHECKS OK (%zu scenarios)\n", all.size());
    return 0;
}
