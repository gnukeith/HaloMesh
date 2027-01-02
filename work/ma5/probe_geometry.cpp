// ma5 geometry probe. Compiles the shipped v8 headers unmodified on the host and prints the
// values the counterfactual model transcribes. No device, no HIP, no network, one job.
#include <cstdio>
#include <cstdint>
#include <cstddef>
#include <initializer_list>

#include "formats.hpp"
#include "selection.hpp"
#include "grouped.hpp"

int main() {
    const unsigned experts = 384;
    std::printf("sizeof_decode_schedule_16 %zu\n", sizeof(hm::DecodeSchedule<16>));
    std::printf("sizeof_decode_schedule_64 %zu\n", sizeof(hm::DecodeSchedule<64>));
    for (unsigned m = 1; m <= 80; ++m)
        std::printf("m %u rows %u limit %u cap %u sched %zu\n", m,
                    hm::expert_rows(m, experts), hm::tile_limit(m, experts),
                    hm::tile_capacity(m, experts), hm::schedule_bytes(m));
    for (unsigned m : {256u, 1024u, 1025u, 2047u, 2048u, 4096u})
        std::printf("m %u rows %u limit %u cap %u sched %zu\n", m,
                    hm::expert_rows(m, experts), hm::tile_limit(m, experts),
                    hm::tile_capacity(m, experts), hm::schedule_bytes(m));
    // valid_span rejects an expert span longer than m rows and a non-final expert that is not empty
    // at the start of the CSR.
    std::printf("valid_span e0 0 6 65 %d\n", int(hm::valid_span(0, 0, 6, 65, experts)));
    std::printf("valid_span e1 6 7 65 %d\n", int(hm::valid_span(1, 6, 7, 65, experts)));
    std::printf("valid_span e0 0 66 65 %d\n", int(hm::valid_span(0, 0, 66, 65, experts)));
    std::printf("valid_span elast 0 390 65 %d\n", int(hm::valid_span(experts - 1, 0, 390, 65, experts)));
    std::printf("valid_span elast 384 390 65 %d\n", int(hm::valid_span(experts - 1, 384, 390, 65, experts)));
    // expert_order is the shipped reducer order; a duplicate or out-of-range id must reject.
    unsigned ok[6] = {3, 17, 200, 1, 383, 42};
    unsigned dup[6] = {3, 17, 200, 1, 17, 42};
    unsigned bad[6] = {3, 17, 200, 1, 384, 42};
    std::printf("order_ok %u\n", hm::expert_order(ok, experts, 6));
    std::printf("order_dup %u\n", hm::expert_order(dup, experts, 6));
    std::printf("order_bad %u\n", hm::expert_order(bad, experts, 6));
    return 0;
}
