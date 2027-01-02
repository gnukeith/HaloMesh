#include "schedule.cpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace hmrt;
static int checks = 0;
#define CK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

int main() {
    static_assert(kCompactIndexLayer == 24);
    // monotonic begin across layers for all page edges & samples up to context+rows
    for (uint32_t e = 0; e <= 3u * HM_CONTEXT_MAX / 2; e += (e < 300000 ? 1u : 127u)) {
        uint32_t b24 = YocoPlan::begin(unsigned(kCompactIndexLayer), e);
        for (int layer : kIndexSources) {
            if (layer <= kCandidateLayer) continue;
            uint32_t bl = YocoPlan::begin(unsigned(layer), e);
            CK(bl >= b24);
            if (layer == int(kCompactIndexLayer)) CK(bl == b24);
        }
        if (e >= 8) CK(YocoPlan::begin(24, e) >= YocoPlan::begin(24, e-1) || e % 128 == 0);
    }
    std::mt19937 rng(777);
    const std::vector<uint32_t> Rs = {1,2,127,128,129,2047,2048,4096,8192};
    const std::vector<uint32_t> starts = {0,1,64,100,128,1024,65536};
    const std::vector<uint32_t> totals_off = {0,1,1024,0xFFFFFFFFu};
    int cases = 0;
    for (uint32_t R : Rs) for (uint32_t start : starts) for (int mode = 0; mode < 12; ++mode) {
        StepPlan p;
        p.slots.resize(1);
        auto &s = p.slots[0];
        s.kind = (mode % 7 == 0) ? 0 : (mode % 7 == 1 ? 2 : 1);
        s.late_flags = (mode % 5 == 0) ? 0 : HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        s.total_prompt_tokens = 0;
        if (mode % 4 == 1) s.total_prompt_tokens = start + R;
        if (mode % 4 == 2) s.total_prompt_tokens = start + R + 2048;
        if (mode % 4 == 3) s.total_prompt_tokens = start + R + 8192;
        p.spec_verify = (mode == 11) ? 1 : 0;
        p.n_image_rows = (mode == 10) ? 1 : 0;
        p.rows.resize(R);
        for (uint32_t i = 0; i < R; ++i) {
            p.rows[i].abs_pos = start + i;
            p.rows[i].kind = (mode == 9 && i == R - 1) ? 1 : 0;
            p.rows[i].flags = 0;
            if ((mode % 3 == 2) && (i == 0 || i == R / 2 || i == R - 1)) p.rows[i].flags = 2;
        }
        if (mode == 8) p.slots.push_back(s);
        if (mode == 7) p.slots.clear();
        PrefixCuts cuts{};
        if (mode % 4 >= 1) {
            uint32_t vals[] = {start + R / 4, start + R / 2, start, start + R, start + R + 100, start + R / 2};
            for (unsigned i = 0; i < cuts.size(); ++i) cuts[i] = vals[(i + mode) % 6];
        }
        uint32_t prefix = (mode % 4 == 1) ? start + R / 2 : (mode % 4 == 2) ? start + R : 0;
        bool enabled = (mode != 6);
        YocoPlan y(p, start, prefix, enabled, cuts);
        ++cases;
        const uint32_t Rtot = R + 64;
        std::vector<uint8_t> live24(Rtot, 0), live_all(Rtot, 0);
        for (uint32_t r = 0; r < Rtot; ++r) {
            for (auto span : y.spans(kCompactIndexLayer, r, 1))
                if (!span.kv_only && span.count == 1 && span.first == r) live24[r] = 1;
            for (int layer : kIndexSources) {
                if (layer <= kCandidateLayer) continue;
                if (layer == kCompactIndexLayer) continue;
                for (auto span : y.spans(unsigned(layer), r, 1)) {
                    if (!span.kv_only && span.count == 1 && span.first == r) live_all[r] = 1;
                }
            }
        }
        for (uint32_t r = 0; r < Rtot; ++r) CK(!(live_all[r] && !live24[r]));
        for (uint32_t r = 0; r < Rtot; ++r) {
            CK(!y.late_dead(r, 0));
            bool want_dead = y.active() && !live24[r];
            if (y.late_dead(r, 1) != want_dead) {
                std::fprintf(stderr, "DBG case R=%u start=%u mode=%d pref=%u active=%d r=%u got=%d want=%d\n",
                             R, start, mode, prefix, int(y.active()), r, int(y.late_dead(r,1)), int(want_dead));
            }
            CK(y.late_dead(r, 1) == want_dead);
        }
        std::vector<uint32_t> pre(Rtot + 1, 0);
        for (uint32_t r = 0; r < Rtot; ++r) pre[r+1] = pre[r] + (live24[r] ? 1 : 0);
        for (uint32_t t = 0; t < 40; ++t) {
            uint32_t r = rng() % Rtot;
            uint32_t c = 1 + rng() % (Rtot - r);
            bool want = y.active() && pre[r+c] == pre[r];
            if (y.late_dead(r, c) != want) {
                std::fprintf(stderr, "DBG2 R=%u start=%u mode=%d r=%u c=%u got=%d want=%d\n",
                             R, start, mode, r, c, int(y.late_dead(r,c)), int(want));
            }
            CK(y.late_dead(r, c) == want);
        }
    }
    // forcing adversarial inactive cases
    {
        StepPlan good; good.slots.resize(1); good.slots[0].kind=1;
        good.slots[0].late_flags=HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        good.slots[0].total_prompt_tokens=4096; good.rows.resize(4096);
        auto rejected=[&](const StepPlan &pl, unsigned st, unsigned pf, bool en, const PrefixCuts &c){
            YocoPlan y(pl,st,pf,en,c);
            CK(!y.active()); CK(!y.late_dead(0,0)); CK(!y.late_dead(0,1)); CK(!y.late_dead(0,4096));
        };
        PrefixCuts nc{};
        rejected(good,0,0,false,nc);
        auto p=good; p.slots.clear(); rejected(p,0,0,true,nc);
        p=good; p.slots.emplace_back(); rejected(p,0,0,true,nc);
        for (uint8_t k : {0,2,3,4,255}) { p=good; p.slots[0].kind=k; rejected(p,0,0,true,nc); }
        p=good; p.slots[0].total_prompt_tokens=0; rejected(p,0,0,true,nc);
        p=good; p.slots[0].late_flags=0; rejected(p,0,0,true,nc);
        p=good; p.spec_verify=1; rejected(p,0,0,true,nc);
        p=good; p.n_image_rows=1; rejected(p,0,0,true,nc);
        for (uint8_t k : {1,2,3,4,255}) { p=good; p.rows[7].kind=k; rejected(p,0,0,true,nc); }
    }
    // active with emissions & cuts: every row outside cone dead, inside live
    {
        StepPlan p; p.slots.resize(1); auto &s=p.slots[0];
        s.kind=1; s.late_flags=HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS; s.total_prompt_tokens=69632;
        p.rows.resize(4096); for(uint32_t i=0;i<4096;++i) p.rows[i].abs_pos=65536+i;
        YocoPlan y(p,65536,0,true,PrefixCuts{});
        CK(y.active());
        CK(y.late_dead(0,2048));
        CK(!y.late_dead(0,2049));
        CK(y.late_dead(2048,1)==false);
        CK(!y.late_dead(4095,1));
        CK(y.late_dead(4096,1));
        CK(y.late_dead(4096,1000));
        CK(y.late_dead(0,0)==false);
        CK(YocoPlan::begin(24,69632)==67584);
        // proto test summary
        std::printf("INDEP_YOCO PASS cases=%d checks=%d begin24(69632)=%u\n", cases, checks, YocoPlan::begin(24,69632));
    }
    return 0;
}
