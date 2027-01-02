// D112 long_mixed dump: writes the complete drain frame stream to a file for
// the requested step count, using the same workload as long_mixed.cpp.
#include "spec_telemetry.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace hmrt::spec_telem;
#define REQUIRE(e) do{if(!(e)){std::fprintf(stderr,"invalid setup line %d\n",__LINE__);std::exit(2);}}while(0)
int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s STEPS OUT.jsonl\n", argv[0]);
        return 2;
    }
    const unsigned steps = (unsigned)std::strtoul(argv[1], nullptr, 10);
    SpecTelemetry t;
    REQUIRE(t.configure(true, 17171717u));
    uint32_t y[9] = {11, 12, 13, 14, 15, 16, 17, 18, 19};
    uint64_t tick = 0;
    for (unsigned j = 0; j < steps; ++j) {
        const unsigned streams = 1 + (j / 4) % 16;
        const unsigned k = 8;
        t.begin_step_at(tick + 1);
        t.begin_plan(streams * (k + 1));
        for (unsigned s = 0; s < streams; ++s) {
            const uint64_t gen = uint64_t(1 + j / 32);
            REQUIRE(t.add_stream(s, k, k + 1, true, DraftSource::DSpine2, gen));
            const unsigned n = 1 + (s + 7 * j) % (k + 1);
            uint32_t out[9];
            std::memcpy(out, y, sizeof(y));
            out[n - 1] = 31;
            const auto obs = observe_verify_decision(y, k, out, n, k + 1, UINT32_MAX, 0, nullptr);
            TokenDelivery delivered{n, 0, 0, 0};
            REQUIRE(t.complete_stream(s, obs, false, gen, &delivered));
        }
        t.add_phase_ns(Phase::Draft, 11000000);
        t.add_phase_ns(Phase::Proposal, 5000000);
        t.add_phase_ns(Phase::Verify, 60050000);
        t.add_phase_ns(Phase::Rollback, 5000000);
        t.exclude_phase_ns(Phase::Verify, 50000);
        tick += 100000000;
        REQUIRE(t.finalize_step(nullptr, j + 1, 0, tick));
    }
    FILE *out = std::fopen(argv[2], "wb");
    REQUIRE(out != nullptr);
    const bool ok = t.emit_drain(out, steps, true);
    std::fclose(out);
    std::printf("steps=%u drain_ok=%d\n", steps, ok ? 1 : 0);
    return ok ? 0 : 1;
}
