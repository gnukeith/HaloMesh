// compile probe: does the shim + verbatim v8 source build?
#include "y08_shim.hpp"
#include <cstdio>
int main() {
    using namespace hmrt;
    int ext[3];
    split32_extents(kVocab, ext);
    std::printf("vocab extents %d %d %d off1=%d off2=%d\n", ext[0], ext[1], ext[2],
                split32_offset(kVocab, 1), split32_offset(kVocab, 2));
    std::printf("theta(1 stream)=%.17g theta(8)=%.17g theta(16)=%.17g\n",
                dspine2_stream_min_cum_prob(0.30, 1), dspine2_stream_min_cum_prob(0.30, 8),
                dspine2_stream_min_cum_prob(0.30, 16));
    Engine e;
    SeqState s;
    const uint32_t ids[3] = {5u, 6u, 7u};
    const float sc[3] = {1.f, 3.f, 2.f};
    uint32_t tok = 0;
    double p = 0.0;
    hm_engine_status_t st = dspine2_select_token(e, s, ids, sc, 3, true, 1, 1, nullptr, &tok, &p);
    std::printf("select st=%u tok=%u p=%.17g\n", st, tok, p);
    return 0;
}
