#include "host.inc"
#include <deque>
#include <optional>

constexpr Id cap = 8, width = 4, eos = kVocab - 1;
enum Scenario { normal, cancel, stop, reject };
enum Method { ordinary, immediate, deferred };
enum Fault { clean, evict, position, prefix, identity, sampler, role, shape };

struct Context {
    Id seq, pos, epoch, mode;
    Word seed;
    Tokens history;
    bool target = true;
    bool operator==(const Context &) const = default;
};
struct Entry {
    Context ctx;
    Word predicted;
    std::vector<float> row;
    std::optional<Id> draft;
    bool usable(const Context &now) const {
        return ctx == now && row.size() == kVocab;
    }
};

void identity_check() {
    Context c{1, 1, 1, 0, 0, {42}};
    Entry test{c, 2, std::vector<float>(kVocab), {}};
    assert(test.usable(c));
    ++c.epoch;
    assert(!test.usable(c));
}

constexpr SampleParams modes[]{greedy, plain, {.85f, .90f, 7}};
using Values = std::vector<float>;

Values target_row(const Context &c, Scenario test) {
    Values row(kVocab, -1024.f);
    auto x = logits(c.history, c.seq);
    for (Id i = 0; i < x.size(); ++i) row[global_id(i)] = x[i];
    if (test == stop && c.seq == 1 && c.pos == 2) row[eos] = 1024.f;
    return row;
}

struct Stream {
    Context ctx{};
    Tokens inputs, delivered;
    std::vector<Key> keys;
    enum { waiting, active, cancelled, closed, ended, limited } status = waiting;
    bool operator==(const Stream &) const = default;
};
struct Event {
    Word step;
    Id seq, slot, pos, token, flags;
    enum { accepted, rejected, suppressed } result;
    bool operator==(const Event &) const = default;
};
using Streams = std::array<Stream, 2>;
struct Trace {
    Streams streams;
    std::vector<Event> events;
    std::vector<Streams> batches;
};
struct Work {
    int groups{}, rows{}, draws{}, singles{}, hits{}, stale{}, mismatches{}, wasted{}, drafts{};
    int fallback{}, invalid{}, skipped{}, pending_cancel_extra{}, dual{}, single{};
    size_t peak{};
};
using Queue = std::deque<Entry>;

void inject(Queue &q, Fault fault, Work &work) {
    auto &e = q.front();
    switch (fault) {
        case clean: break;
        case evict: work.wasted += q.size(); q.clear(); break;
        case position: ++e.ctx.pos; break;
        case prefix: e.ctx.history.front() ^= 1; break;
        case identity: ++e.ctx.epoch; break;
        case sampler: e.ctx.mode = (e.ctx.mode + 1) % 3; break;
        case role: e.ctx.target = false; break;
        case shape: e.row.pop_back(); break;
    }
}

Trace simulate(Method method, Scenario test, Id mode, Word seed, float delta,
               Work &w, Fault fault = clean) {
    Trace trace{};
    auto &[a, b] = trace.streams;
    std::array<Queue, 2> cache;
    full::Engine engine;
    auto sp = modes[mode];
    sp.seed = seed;
    sp.eos_token_id = eos;
    auto discard = [&](Queue &q) {
        w.wasted += q.size();
        q.clear();
    };
    Word step = 0;
    auto serve = [&](Id i, Id slot, bool prefill) {
        Stream &s = trace.streams[i];
        auto &c = s.ctx;
        Queue &q = cache[i];
        if (prefill) {
            assert(s.status == Stream::waiting);
            c = {i+1, 0, Id(test)+1, mode, seed, {100+i}};
            s.status = Stream::active;
        }
        assert(s.status == Stream::active);
        bool offered = !q.empty();
        if (fault != clean && offered) {
            inject(q, fault, w);
            fault = clean;
        }
        if (!q.empty() && !q.front().usable(c)) {
            discard(q);
            ++w.invalid;
        }
        bool hit = !q.empty();
        if (!hit) {
            // Eviction and invalid entries take a single ordinary step.
            Id n = method == ordinary || prefill || offered ? 1 : std::min(width, cap - c.pos);
            w.fallback += offered && n == 1;
            ++w.groups;
            w.rows += n;
            w.singles += n == 1;
            Context tentative = c;
            for (Id r = 0; r < n; ++r) {
                q.push_back({tentative, step+r, target_row(tentative, test), {}});
                if (r+1 == n) break;
                Key key{seed, step+r, c.seq, tentative.pos};
                auto draft = global_id(pick(logits(tentative.history, c.seq, delta), sp, key).token);
                ++w.drafts;
                q.back().draft = draft;
                tentative.history.push_back(draft);
                ++tentative.pos;
            }
            w.peak = std::max(w.peak, cache[0].size()+cache[1].size());
        } else ++w.hits;

        do {
            const auto &entry = q.front();
            assert(entry.usable(c));
            if (method == deferred && hit) {
                auto expected = target_row(c, test);  // Verification only, never sampled.
                assert(std::memcmp(expected.data(), entry.row.data(), kVocab * sizeof(float)) == 0);
            }
            Word draw_step = method == immediate ? entry.predicted : step;
            w.stale += method == deferred && step != entry.predicted;
            Id token;
            auto result_code = full::sample_row(engine, entry.row.data(), kVocab, 0, sp,
                                                draw_step, c.seq, c.pos, &token);
            assert(result_code == HM_ENGINE_OK);
            ++w.draws;
            s.keys.push_back({sp.seed, draw_step, c.seq, c.pos});
            bool mismatch = entry.draft && *entry.draft != token;
            w.mismatches += mismatch;

            auto result = Event::accepted;
            if (s.status == Stream::closed) {
                result = Event::suppressed;
                ++w.skipped;
            } else if (test == reject && !i && c.pos == 2) {
                result = Event::rejected;
                s.status = Stream::closed;
            } else s.delivered.push_back(token);
            Id flags = (c.pos == 0) | ((token == eos) << 1) | (prefill << 3);
            trace.events.push_back({step, c.seq, slot, c.pos, token, flags, result});
            w.pending_cancel_extra += test == cancel && !i && c.pos >= 2;
            // Only the previous pending input becomes processed. All future
            // state lives in private entries, so rollback discards the suffix.
            if (method == ordinary) s.inputs.push_back(c.history.back());
            else s.inputs = entry.ctx.history;
            q.pop_front();
            c.history.push_back(token);
            ++c.pos;
            if (token == eos || c.pos == cap) {
                if (s.status != Stream::closed)
                    s.status = token == eos ? Stream::ended : Stream::limited;
                discard(q);
            }
            if (mismatch) discard(q);
        } while (method == immediate && !q.empty());
        if (s.status == Stream::closed) discard(q);
    };

    while (b.status == Stream::waiting || a.status == Stream::active || b.status == Stream::active) {
        ++step;
        assert(step <= 24);
        if (a.status == Stream::waiting) serve(0, 0, true);
        else if (a.ctx.pos < 2) serve(0, 0, false);
        else if (test == cancel && a.status == Stream::active) {
            a.status = Stream::cancelled;
            discard(cache[0]);
        } else if (b.status == Stream::waiting) serve(1, 0, true);
        else if (a.status == Stream::active && b.status == Stream::active) {
            Id choice = (a.delivered.back() ^ b.delivered.back() ^ step) & 3;
            serve(choice & 1, 0, false);
            if (choice & 2) {
                ++w.dual;
                serve(1 - (choice & 1), 1, false);
            } else ++w.single;
        } else serve(b.status == Stream::active, 0, false);
        for (const auto &s : trace.streams) {
            assert(s.inputs.size() == s.ctx.pos);
            assert(std::equal(s.inputs.begin(), s.inputs.end(), s.ctx.history.begin()));
        }
        trace.batches.push_back(trace.streams);
    }
    assert(cache[0].empty() && cache[1].empty() && fault == clean);
    assert(w.rows == w.draws + w.wasted);
    return trace;
}

struct Comparison {
    int runs{}, delivered{}, history{}, callbacks{}, keys{}, states{}, order{};
    void record(const Trace &ref, const Trace &other) {
        auto same = [&](auto field) {
            for (Id i = 0; i < 2; ++i)
                if (field(ref.streams[i]) != field(other.streams[i])) return false;
            return true;
        };
        ++runs;
        delivered += same([](auto &s) { return s.delivered; });
        history += same([](auto &s) { return s.ctx.history; });
        callbacks += ref.events == other.events;
        order += std::equal(ref.events.begin(), ref.events.end(), other.events.begin(), other.events.end(),
            [](Event a, Event b) { return a.step == b.step && a.seq == b.seq &&
                                         a.slot == b.slot && a.pos == b.pos; });
        keys += same([](auto &s) { return s.keys; });
        states += ref.batches == other.batches;
    }
    void exact() const {
        assert(delivered == runs && history == runs && callbacks == runs &&
               keys == runs && states == runs && order == runs);
    }
};

int main() {
    identity_check();
    cpu_set_t cpus;
    assert(sched_getaffinity(0, sizeof(cpus), &cpus) == 0);
    assert(CPU_COUNT(&cpus) == 1 && CPU_ISSET(3, &cpus));
    split32_extents(kVocab, sizes);
    auto report = [](const char *name, Comparison x, Work w) {
        std::printf("%s n=%d delivery=%d engine=%d events=%d order=%d keys=%d states=%d "
                    "groups=%d rows=%d draws=%d singles=%d hits=%d stale=%d mismatch=%d "
                    "waste=%d drafts=%d invalid=%d fallback=%d suppressed=%d extra=%d dual=%d solo=%d peak=%zu\n",
                    name, x.runs, x.delivered, x.history, x.callbacks, x.order, x.keys, x.states,
                    w.groups, w.rows, w.draws, w.singles, w.hits, w.stale, w.mismatches, w.wasted,
                    w.drafts, w.invalid, w.fallback, w.skipped, w.pending_cancel_extra, w.dual, w.single,
                    w.peak * sizeof(float) * kVocab);
    };
    constexpr float deltas[]{0, .5f, 2};
    Work base{}, now[3]{}, later[3]{}, misses{};
    Comparison block[3]{}, cached[3]{}, controls{}, by_case[4]{}, by_mode[3]{};
    for (Id mode = 0; mode < 3; ++mode)
    for (Word seed = 0; seed < 8; ++seed)
    for (auto scenario : {normal, cancel, stop, reject}) {
        auto ref = simulate(ordinary, scenario, mode, seed, 0, base);
        const auto &[a, b] = ref.streams;
        assert(b.ctx.pos == cap && b.delivered.size() == cap);
        if (scenario == normal) assert(a.ctx.pos == cap && a.delivered.size() == cap);
        if (scenario == cancel) assert(a.status == Stream::cancelled && a.ctx.pos == 2);
        if (scenario == stop) assert(a.status == Stream::ended && a.ctx.pos == 3);
        if (scenario == reject) assert(a.status == Stream::closed && a.ctx.pos == 3 && a.delivered.size() == 2);
        for (Id d = 0; d < 3; ++d) {
            auto fast = simulate(immediate, scenario, mode, seed, deltas[d], now[d]);
            block[d].record(ref, fast);
            by_case[scenario].record(ref, fast);
            by_mode[mode].record(ref, fast);
            cached[d].record(ref, simulate(deferred, scenario, mode, seed, deltas[d], later[d]));
            cached[d].exact();
        }
        if (scenario == normal && !seed) {
            for (auto fault : {evict, position, prefix, identity, sampler, role, shape}) {
                int before = misses.invalid;
                controls.record(ref, simulate(deferred, normal, mode, seed, 0, misses, fault));
                assert(misses.invalid == before + (fault != evict));
                assert(misses.fallback == controls.runs);
                controls.exact();
            }
        }
    }
    std::printf("ordinary cases=96 groups=%d rows=%d draws=%d dual=%d solo=%d\n",
                base.groups, base.rows, base.draws, base.dual, base.single);
    assert(base.dual && base.single && base.rows == base.draws && base.draws == base.groups);
    for (Id d = 0; d < 3; ++d) {
        std::printf("delta=%g\n", deltas[d]);
        report("immediate", block[d], now[d]);
        report("deferred", cached[d], later[d]);
        assert(cached[d].runs == 96 && later[d].draws == base.draws && later[d].wasted &&
               later[d].stale && later[d].hits && later[d].groups + later[d].hits == base.draws);
        assert(block[d].callbacks < 96 && block[d].keys < 96 && block[d].delivered < 96);
    }
    assert(now[0].pending_cancel_extra && now[0].skipped);
    assert(by_mode[0].delivered > by_mode[0].order && by_mode[1].delivered < by_mode[1].runs);
    assert(controls.runs == 21 && misses.invalid == 18);
    report("faults", controls, misses);
    std::puts("breakdown: normal cancel eos reject greedy gumbel filtered");
    for (auto x : {by_case[normal], by_case[cancel], by_case[stop], by_case[reject],
                   by_mode[0], by_mode[1], by_mode[2]})
        std::printf("immediate n=%d delivery=%d engine=%d events=%d order=%d keys=%d states=%d\n",
                    x.runs, x.delivered, x.history, x.callbacks, x.order, x.keys, x.states);
}
