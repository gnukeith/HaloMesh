#include "runtime_internal.hpp"
#include "schedule.cpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace hmrt;
int main() {
    std::mt19937 rng(123456789u);
    unsigned cases = 0, active = 0;
    for (unsigned t = 0; t < 3000; ++t) { if ((t%50)==0) std::fprintf(stderr,"t=%u\n",t);
        unsigned rows = 1 + rng() % 4096;
        unsigned start = rng() % 70000;
        StepPlan p;
        p.slots.resize(1);
        auto &s = p.slots[0];
        s.kind = 1;
        s.late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        s.total_prompt_tokens = start + rows + (rng()%3==0 ? rng()%256 : 0);
        if (rng()%17==0) s.total_prompt_tokens = start ? rng()%(start+rows) : 0;
        if (rng()%23==0) s.total_prompt_tokens = 0;
        p.rows.resize(rows);
        for (unsigned i=0;i<rows;++i) {
            p.rows[i].abs_pos = start + i;
            if ((rng()%200)==0) p.rows[i].flags = 2;
        }
        if (rng()%51==0) p.rows[rng()%rows].kind = 1;
        PrefixCuts cuts{};
        for (unsigned ci=0; ci<kPrefixTargets-1; ++ci) if (rng()%2) cuts[ci] = rng() % (start + rows + 300);
        unsigned prefix = (rng()%2) ? 0 : rng() % (start + rows + 300);
        bool enabled = (rng()%20)!=0;
        YocoPlan y(p, start, prefix, enabled, cuts);
        if (!y.active()) { ++cases; continue; }
        ++active;
        std::vector<unsigned char> live(rows, 0);
        for (int layer : kIndexSources) {
            if (layer <= kCandidateLayer) continue;
            for (auto span : y.spans(layer, 0, rows))
                if (!span.kv_only)
                    for (unsigned r = span.first; r < std::min(rows, span.first+span.count); ++r) live[r]=1;
        }
        std::vector<unsigned> pref(rows+1,0);
        for (unsigned r=0;r<rows;++r) pref[r+1]=pref[r]+live[r];
        for (unsigned r=0;r<rows;++r) {
            bool got = y.late_dead(r,1);
            if (got != (live[r]==0)) {
                std::printf("FAIL single t=%u start=%u rows=%u total=%u prefix=%u r=%u got=%d live=%d cuts=%u,%u,%u\n",t,start,rows,s.total_prompt_tokens,prefix,r,got,live[r],cuts[0],cuts[1],cuts[2]);
                return 1;
            }
        }
        for (unsigned k=0;k<20;++k) {
            unsigned count = 1 + rng()%rows;
            unsigned r = rng()%(rows-count+1);
            bool any = pref[r+count]!=pref[r];
            bool got = y.late_dead(r,count);
            if (got != !any) {
                std::printf("FAIL range t=%u start=%u rows=%u total=%u prefix=%u r=%u count=%u got=%d any=%d\n",t,start,rows,s.total_prompt_tokens,prefix,r,count,got,any);
                return 1;
            }
        }
        // out-of-step tail behavior: spans is empty beyond row range? Compare directly to layer24 non-kv spans with widened count.
        if (rows < 8192) {
            YocoPlan::Spans sp = y.spans(kCompactIndexLayer, 0, rows+64);
            std::vector<unsigned char> live2(rows+64,0);
            for (auto span: sp) if (!span.kv_only) for (unsigned r=span.first;r<std::min<unsigned>(rows+64,span.first+span.count);++r) live2[r]=1;
            std::vector<unsigned> pref2(rows+65,0);
            for (unsigned r=0;r<rows+64;++r) pref2[r+1]=pref2[r]+live2[r];
            for (unsigned k=0;k<10;++k) {
                unsigned count=1+rng()%64; unsigned span_rows=rows+64; unsigned r=rng()%(span_rows-count+1);
                bool any = pref2[r+count]!=pref2[r];
                bool got=y.late_dead(r,count);
                if (got != !any) {
                    std::printf("FAIL tail t=%u start=%u rows=%u total=%u r=%u count=%u got=%d any=%d\n",t,start,rows,s.total_prompt_tokens,r,count,got,any);
                    return 1;
                }
            }
        }
        ++cases;
    }
    std::printf("yoco_random_property: PASS cases=%u active=%u\n", cases, active);
    return 0;
}
