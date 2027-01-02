#include "graph_ring.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>

using namespace hm::audio::xdna2;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

int main() {
    constexpr size_t mb = 1024 * 1024;
    std::unique_ptr<void, decltype(&std::free)> mem(std::aligned_alloc(64, 256 * mb), std::free);
    CHECK(mem);
    std::span<uint16_t> storage(static_cast<uint16_t *>(mem.get()), 128 * mb);
    GraphRing short_ring(storage.subspan(1));
    CHECK(!short_ring.acquire());
    GraphRing ring(storage);
    {
        auto lease = ring.acquire();
        CHECK(lease && !ring.acquire());
        auto check = [&](auto s, size_t offset, size_t bytes) {
            CHECK(s.data() == storage.data() + offset * mb / 2 && s.size_bytes() == bytes);
            s.front() = s.back() = 0xaaaa;
        };
        for (unsigned v : {0, 1}) {
            check(lease->mel(v, 3501), v, 3501 * 128 * 2);
            check(lease->activation(v, 0, 32 * mb), 42 + v * 64, 64 * mb);
            for (unsigned l = 0; l < 4; ++l) {
                check(lease->self(l, v, 4096), 2 + (2*l+v)*4, 4 * mb);
                check(lease->cross(l, v, 438), 34 + 2*l+v, 438 * 1024 * 2);
            }
        }
        CHECK(lease->activation(2, 0, 32).empty());
        CHECK(lease->activation(0, SIZE_MAX, 32).empty());
        CHECK(lease->activation(0, 32 * mb, 1).empty());
        CHECK(lease->activation(0, 1, 32).empty());
        CHECK(lease->mel(1, 3502).empty() && lease->mel(2, 1).empty());
        CHECK(lease->self(4, false, 1).empty() && lease->self(2, true, 4097).empty());
        CHECK(lease->cross(3, true, 439).empty() && lease->cross(0, false, 0).empty());
    }
    auto lease = ring.acquire();
    CHECK(lease && !lease->activation(1, 0, 32 * mb).back());
    CHECK(!lease->self(3, true, 4096).back() && !lease->cross(0, false, 438).front());
    CHECK(!lease->mel(0, 3501).front());
}
