// F12 hot-path cost probe: per-token cost of the real TokenSink::emit slice,
// base vs patched, telemetry disabled vs enabled. Host stand-in only: this is
// an instruction-cost indicator, not an engine measurement.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "f12_standin.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace hmrt;

static int noop_cb(void *, const hm_token_event_t *) { return 0; }

int main() {
    Engine e;
    e.cfg.rank = 0;
    e.plan.step_id = 1;
    e.plan.slots.resize(1);
    e.plan.slots[0].seq_id = 9000u;
    SeqState s;
    s.seq_id = 9000u;
    s.history.tokens.reserve(1u << 20);
    TokenSink sink{e, noop_cb, nullptr};
#ifdef F12_TELEM_ON
    if (!e.spec_telemetry.configure(true, 0xF12BEEFULL)) return 2;
#endif
    const int kIters = 200000;
    std::vector<double> samples;
    for (int run = 0; run < 7; ++run) {
        s.emitted = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) sink.emit(s, 0u, uint32_t(i & 0xFF));
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters);
    }
    std::sort(samples.begin(), samples.end());
    std::printf("median_ns_per_emit=%.3f min=%.3f max=%.3f\n", samples[samples.size() / 2],
                samples.front(), samples.back());
    return 0;
}
