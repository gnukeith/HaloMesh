// ME6 harness: ME2's normed layer-0 input -> A120's per-head Projected inputs.
// Uses M's loader, ME2's read_norm and A120's candidate unchanged.
#include "me6_join.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

using namespace hml5;
using me6::Word;

namespace {

bool want(int argc, char **argv, int *i, const char *flag, std::string *out) {
    if (*i + 1 < argc && std::string_view(argv[*i]) == flag) {
        *out = argv[++*i];
        return true;
    }
    return false;
}

void put(std::vector<unsigned char> &b, const void *p, std::size_t n) {
    const unsigned char *s = static_cast<const unsigned char *>(p);
    b.insert(b.end(), s, s + n);
}
void put32(std::vector<unsigned char> &b, std::uint32_t v) { put(b, &v, 4); }
void put64(std::vector<unsigned char> &b, std::uint64_t v) { put(b, &v, 8); }

void write_file(const std::string &path, const std::vector<unsigned char> &b) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char *>(b.data()), std::streamsize(b.size()));
    if (!out.flush()) throw std::runtime_error("write failed " + path);
}

std::uint32_t rank_of(const me6::Geometry &g, std::uint32_t head) {
    for (std::uint32_t r = 0; r < g.ranks; ++r)
        if (head >= g.rank[r].head_first && head < g.rank[r].head_first + g.rank[r].head_count)
            return r;
    throw std::runtime_error("head outside every rank");
}

void write_geometry(const std::string &path, const me6::Geometry &g) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << "dim=" << g.dim << " heads=" << g.heads << " qk_dim=" << g.qk_dim
        << " v_dim=" << g.v_dim << " slots=" << g.slots << " conv_k=" << g.conv_k
        << " ranks=" << g.ranks << " channels=" << g.channels << "\n";
    for (std::uint32_t r = 0; r < g.ranks; ++r) {
        const me6::RankGeom &rg = g.rank[r];
        out << "rank=" << r << " head_first=" << rg.head_first << " head_count=" << rg.head_count
            << " q_base=" << rg.q_base << " k_base=" << rg.k_base << " v_base=" << rg.v_base
            << " g_base=" << rg.g_base << " qkv_rows=" << rg.qkv_rows << " d_base=" << rg.d_base
            << " b_base=" << rg.b_base << " db_rows=" << rg.db_rows << " qc_base=" << rg.qc_base
            << " kc_base=" << rg.kc_base << " vc_base=" << rg.vc_base
            << " conv_rows=" << rg.conv_rows << "\n";
    }
    for (const me6::TensorSpans *t : {&g.wq, &g.wk, &g.wv, &g.gate, &g.decay, &g.beta, &g.qconv,
                                      &g.kconv, &g.vconv, &g.onorm, &g.alog, &g.dtbias}) {
        out << "tensor=" << t->name << " rows=" << t->rows << " cols=" << t->cols
            << " heads=" << t->heads << " head_dim=" << t->head_dim << " unit=" << t->unit;
        for (const me6::SpanInfo &i : t->by_rank)
            out << " r" << i.rank << ":" << i.row0 << "+" << i.lrows << "/" << i.head_first << "+"
                << i.head_count;
        out << "\n";
    }
    if (!out.flush()) throw std::runtime_error("write failed " + path);
}

void write_words(const std::string &path, const std::vector<Word> &w) {
    std::vector<unsigned char> b;
    b.reserve(w.size() * 2);
    if (!w.empty()) put(b, w.data(), w.size() * 2);
    write_file(path, b);
}

}  // namespace

int main(int argc, char **argv) try {
    std::string params, fixture, outdir, mutant, alt, selftest;
    std::vector<std::string> headers;
    bool describe = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--describe") { describe = true; continue; }
        if (want(argc, argv, &i, "--params", &params)) continue;
        if (want(argc, argv, &i, "--fixture", &fixture)) continue;
        if (want(argc, argv, &i, "--out", &outdir)) continue;
        if (want(argc, argv, &i, "--mutant", &mutant)) continue;
        if (want(argc, argv, &i, "--alt", &alt)) continue;
        if (want(argc, argv, &i, "--selftest", &selftest)) continue;
        if (a == "--headers") {
            for (int k = i + 1; k < argc; ++k) headers.emplace_back(argv[k]);
            i = argc;
            continue;
        }
        throw std::runtime_error("unknown argument " + std::string(a));
    }
    if (params.empty() || headers.empty()) throw std::runtime_error("--params and --headers required");

    me6::Cfg cfg;
    if (!mutant.empty()) {
        if (mutant == "head-offby-one") cfg.head_offby_one = true;
        else if (mutant == "slot-reverse") cfg.slot_reverse = true;
        else if (mutant == "conv-slot-reverse") cfg.conv_slot_reverse = true;
        else if (mutant == "decay-beta-swap") cfg.decay_beta_swap = true;
        else if (mutant == "stale-stream") { cfg.stale_stream = true; cfg.guard = false; }
        else if (mutant == "ties-away") cfg.ties_away = true;
        else throw std::runtime_error("unknown mutant");
    }
    if (!alt.empty()) {
        if (alt == "fma") cfg.fma = true;
        else if (alt == "taps-reverse") cfg.taps_reverse = true;
        else throw std::runtime_error("unknown alternate");
    }

    Loader l;
    auto check = [&](Status status) {
        if (status != ST_OK) throw std::runtime_error(std::string(status_name(status)) + " " + l.err);
    };
    check(l.load_spec_file(params));
    check(l.build_expected());
    for (const std::string &h : headers) check(l.add_shard(h));
    check(l.parse_all());
    check(l.bind_all());
    check(l.verify_completeness());
    check(l.shard_ranks(3));
    check(l.verify_spans());
    if (l.census.payload_bytes_present) throw std::runtime_error("expected header-only captures");

    const me6::Geometry geo = me6::derive_geometry(l);
    if (describe) {
        std::printf("dim=%u heads=%u qk_dim=%u v_dim=%u slots=%u conv_k=%u ranks=%u channels=%u\n",
                    geo.dim, geo.heads, geo.qk_dim, geo.v_dim, geo.slots, geo.conv_k, geo.ranks,
                    geo.channels);
        for (std::uint32_t r = 0; r < geo.ranks; ++r)
            std::printf("rank=%u heads=%u+%u qkv_rows=%u db_rows=%u conv_rows=%u\n", r,
                        geo.rank[r].head_first, geo.rank[r].head_count, geo.rank[r].qkv_rows,
                        geo.rank[r].db_rows, geo.rank[r].conv_rows);
        return 0;
    }
    if (fixture.empty() || outdir.empty()) throw std::runtime_error("--fixture and --out required");

    const me6::Fixture fx = me6::load_fixture(fixture, l.spec.n_residuals, geo.dim);

    if (!selftest.empty()) {
        // Each case must throw; a case that returns normally is a failure.
        std::string message;
        try {
            if (selftest == "identity") {
                me6::Cfg c;
                c.stale_stream = true;
                c.guard = true;
                me6::run(l, fx, c);
            } else if (selftest == "position") {
                const me6::Joined j = me6::run(l, fx, cfg);
                // Replaying the last record at its own position must fail: the
                // cursor has already advanced past it.
                std::vector<gdp_fixture::State> state(geo.heads);
                for (std::uint32_t p = 0; p < j.tokens; ++p)
                    for (std::uint32_t h = 0; h < geo.heads; ++h)
                        state[h] = gdp_fixture::candidate(j.params[h], j.records[p][h].projected,
                                                          state[h], p)
                                       .state;
                gdp_fixture::candidate(j.params[0], j.records[j.tokens - 1][0].projected, state[0],
                                       j.tokens - 1);
            } else {
                throw std::runtime_error("unknown selftest");
            }
        } catch (const std::exception &e) {
            message = e.what();
        }
        if (message.empty()) {
            std::fprintf(stderr, "selftest %s did not fail\n", selftest.c_str());
            return 3;
        }
        std::printf("selftest %s refused: %s\n", selftest.c_str(), message.c_str());
        return 0;
    }

    const me6::Joined j = me6::run(l, fx, cfg);
    write_geometry(outdir + "/geometry.txt", j.geo);
    write_words(outdir + "/normed.bin", j.normed);

    std::vector<unsigned char> b;
    put32(b, 0x3645504Du);  // "MPE6"
    put32(b, j.geo.heads);
    put32(b, j.tokens);
    put32(b, j.geo.dim);
    put32(b, j.geo.qk_dim);
    put32(b, j.geo.v_dim);
    put32(b, j.geo.slots);
    put32(b, j.geo.conv_k);
    put32(b, j.geo.channels);
    for (std::uint32_t t = 0; t < j.tokens; ++t)
        for (std::uint32_t h = 0; h < j.geo.heads; ++h) {
            const me6::Record &rec = j.records[t][h];
            put32(b, rec.position);
            put64(b, rec.tag);
            put(b, rec.projected.x.data(), std::size_t(j.geo.channels) * 2);
            put(b, rec.projected.z.data(), std::size_t(j.geo.v_dim) * 2);
            put(b, rec.projected.b.data(), std::size_t(j.geo.slots) * 2);
            put(b, &rec.projected.a, 2);
        }
    for (std::uint32_t h = 0; h < j.geo.heads; ++h) {
        const gdp_fixture::Params &p = j.params[h];
        put32(b, rank_of(j.geo, h));
        put32(b, h);
        put(b, p.taps.data(), std::size_t(j.geo.channels) * j.geo.conv_k * 2);
        put(b, &p.log_a, 2);
        put(b, &p.bias, 2);
        put(b, p.weight.data(), std::size_t(j.geo.v_dim) * 2);
    }
    write_file(outdir + "/packed.bin", b);

    std::vector<Word> last;
    for (const auto &v : j.last_output) last.insert(last.end(), v.begin(), v.end());
    write_words(outdir + "/last_output.bin", last);

    std::ofstream sum(outdir + "/summary.txt");
    if (!sum) throw std::runtime_error("cannot write summary");
    sum << "tokens=" << j.tokens << "\n"
        << "heads=" << j.geo.heads << "\n"
        << "joined_records=" << std::uint64_t(j.tokens) * j.geo.heads << "\n"
        << "steps=" << j.steps << "\n"
        << "steps_fnv=" << std::hex << j.steps_fnv << "\n"
        << "normed_fnv=" << me6::fnv(j.normed.data(), j.normed.size() * 2) << "\n"
        << "packed_fnv=" << me6::fnv(b.data(), b.size()) << "\n"
        << "last_output_fnv=" << me6::fnv(last.data(), last.size() * 2) << std::dec << "\n";
    if (!sum.flush()) throw std::runtime_error("write failed summary");
    std::printf("joined_records=%llu steps=%llu steps_fnv=%llx\n",
                static_cast<unsigned long long>(std::uint64_t(j.tokens) * j.geo.heads),
                static_cast<unsigned long long>(j.steps),
                static_cast<unsigned long long>(j.steps_fnv));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
