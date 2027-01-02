// d171 CPU host-side overhead of candidate pack/reconstruct (no fabric/sync).
#include "runtime_internal.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace hmrt;
int main() {
    const uint32_t bs = 16, k = 1024, n = bs * k;
    const uint32_t off[3] = {0, 43104, 86208}, rows[3] = {43104, 43104, 43072};
    std::vector<uint32_t> ids(n);
    std::vector<float> dense[3];
    for (int r = 0; r < 3; ++r) dense[r].assign(n, 0.f);
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t h = (uint64_t(i) * 0x9e3779b97f4a7c15ULL) >> 32;
        int r = int(h % 3u);
        ids[i] = off[r] + uint32_t((h >> 8) % rows[r]);
        dense[r][i] = float(int(h & 0xffffu) - 32768) / 131072.f;
    }
    uint8_t tk[16]; for (int b = 0; b < 16; ++b) tk[b] = 8;
    std::vector<float> full(kDspine2MaxScores, 0.f);
    std::vector<float> out(n, 0.f);
    Dspine2GreedyHeadView view{}; for (int r=0;r<3;++r){view.off[r]=off[r];view.rows[r]=rows[r];}
    view.valid=view.agreed=view.capable=true;
    auto run = [&](uint32_t mask, int iters) {
        double plan_ns=0, pack_ns=0, rec_ns=0, digest_ns=0;
        uint32_t cnt[3]{};
        for (int it = 0; it < iters; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            Dspine2GreedyTailPlan pl; dspine2_greedy_step_counts(ids.data(), bs, k, 1, mask, tk, off, rows, cnt);
            dspine2_greedy_step_offsets(cnt, pl);
            auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < 3; ++r) {
                float *mine = pl.bytes[r] ? full.data() + pl.offsets[r] / sizeof(float) : nullptr;
                if (dspine2_greedy_pack(ids.data(), bs, k, 1, mask, tk, off, rows, r, dense[r].data(), mine, cnt[r]) != HM_ENGINE_OK) return;
            }
            auto t2 = std::chrono::steady_clock::now();
            if (dspine2_greedy_reconstruct(ids.data(), bs, k, 1, mask, tk, off, rows, pl, full.data(), out.data()) != HM_ENGINE_OK) return;
            auto t3 = std::chrono::steady_clock::now();
            volatile uint32_t d = dspine2_greedy_layout_digest(pl, view); (void)d;
            auto t4 = std::chrono::steady_clock::now();
            plan_ns += std::chrono::duration<double,std::nano>(t1-t0).count();
            pack_ns += std::chrono::duration<double,std::nano>(t2-t1).count();
            rec_ns += std::chrono::duration<double,std::nano>(t3-t2).count();
            digest_ns += std::chrono::duration<double,std::nano>(t4-t3).count();
        }
        std::printf("bs16 k1024 mask=%04x active=%u: plan=%.0fns pack3=%.0fns reconstruct=%.0fns digest=%.0fns total=%.0fns (bytes=%u)\n",
                    mask, uint32_t(__builtin_popcount(mask)), plan_ns/iters, pack_ns/iters,
                    rec_ns/iters, digest_ns/iters, (plan_ns+pack_ns+rec_ns+digest_ns)/iters,
                    (unsigned)std::accumulate(cnt,cnt+3,0u)*4u);
    };
    run(0xffff, 20000);
    run(0x0fff, 20000);
    run(0x00ff, 20000);
    run(0x000f, 20000);
    // stock comparison: memcpy 64KiB + greedy select scan 16384
    double mem_ns=0, scan_ns=0, red_ns=0;
    const int iters=20000; volatile uint32_t sink=0;
    std::vector<float> res(n);
    for (int it=0; it<iters; ++it) {
        auto t0=std::chrono::steady_clock::now();
        std::memcpy(out.data(), res.data(), n*4);
        auto t1=std::chrono::steady_clock::now();
        uint32_t best=UINT32_MAX; float bv=-INFINITY;
        for (uint32_t i=0;i<n;++i) { float s=out[i]; if (s>bv || (s==bv && ids[i]<best)){bv=s;best=ids[i];} }
        sink ^= best;
        auto t2=std::chrono::steady_clock::now();
        for (uint32_t i=0;i<n;++i) res[i] = dense[0][i] + dense[1][i] + dense[2][i];
        auto t3=std::chrono::steady_clock::now();
        mem_ns += std::chrono::duration<double,std::nano>(t1-t0).count();
        scan_ns += std::chrono::duration<double,std::nano>(t2-t1).count();
        red_ns += std::chrono::duration<double,std::nano>(t3-t2).count();
    }
    std::printf("stock-equivalent host: memcpy64k=%.0fns select_scan=%.0fns scalar_sum=%.0fns\n",
                mem_ns/iters, scan_ns/iters, red_ns/iters);
    return 0;
}
