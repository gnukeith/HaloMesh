#include "../src/graph_resident.hpp"
#include <cstdio>
#include <cstdlib>
#include <set>

using namespace hm::audio::xdna2;
using namespace hm::audio::xdna2::graph;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

int main() {
    ResidentPrograms programs;
    CombinedAudioBinder binder;
    std::string err;
    CHECK(!programs.resolve(binder, err) && programs.ids.empty());
    for (auto b : bucket_table()) {
        const uint32_t m = resident_m[b.index];
        for (auto k : {768u, 1024u})
            for (auto n : {768u, 1024u}) {
                if (k == 1024 && n == 768) continue;
                resident::Matrix a{resident::Family::Encoder, m, k, n};
                CHECK(a.accepts(b.index, b.enc_frames));
                CHECK(!a.accepts((b.index+1)%6, 1) && !a.accepts(b.index, m+1));
            }
    }
    std::array<unsigned, 9> counts{};
    std::set<std::string> keys;
    for (auto key : resident_shapes()) {
        const auto [slot, rows, k, n] = key;
        CHECK(keys.insert(program_name(key)).second);
        counts.at(slot)++;
        const auto m = matrix_spec(key);
        CHECK(m.accepts(slot, 1));
        CHECK(m.b_bytes() == 2 * n * ((k + 63) / 64) * 65);
        CHECK(m.logical_n() == (n == 15104 ? 14965 : n));
        CHECK(slot != 6 || rows == 16);
        CHECK((slot == 8) == (m.family == resident::Family::Bias));
    }
    CHECK((counts == std::array<unsigned, 9>{8,8,8,8,8,8,5,0,48}));
}
