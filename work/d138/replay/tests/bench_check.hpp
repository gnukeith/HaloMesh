#pragma once
#include "reference.hpp"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace {
using std::vector;
[[noreturn]] void fail(const char *msg) {
    std::fprintf(stderr, "%s\n", msg);
    std::puts("{\"correct\": false}");
    std::exit(1);
}
struct Errors {
    float abs = 0, rel = 0;
    const char *name = "verification";
    void compare(float got, float want, float atol = 0, float rtol = 0) {
        float diff = std::abs(got - want);
        abs = std::max(abs, diff);
        rel = std::max(rel, diff / std::max(1.e-20f, std::abs(want)));
        if (!std::isfinite(got) || !std::isfinite(want) || diff > atol + rtol * std::abs(want)) {
            std::fprintf(stderr, "MISMATCH %s got=%.9g want=%.9g abs=%.9g\n", name, got, want,
                         diff);
            fail("numerical mismatch");
        }
    }
    template <class T> void exact(const vector<T> &got, const vector<T> &want) {
        if (got.size() != want.size()) fail("output length mismatch");
        for (size_t i = 0; i < got.size(); i++) {
            if constexpr (std::is_same_v<T, hm_bf16>)
                compare(ref::expand(got[i]), ref::expand(want[i]));
            else
                compare(got[i], want[i]);
            if (got[i] != want[i]) fail("bitwise mismatch");
        }
    }
};

} // namespace
