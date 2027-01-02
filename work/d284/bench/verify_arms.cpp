#include "runtime_internal.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace hmrt {
namespace v8arm {
#include "merge_base.inc"
}
namespace y20arm {
#include "merge_y20.inc"
}
namespace y21arm {
#include "merge_y21.inc"
}
namespace y22arm {
#include "merge_y22.inc"
}
}
using namespace hmrt;
static constexpr unsigned L = kDspine2Block;
static const uint32_t poison = 0xdeadc0deu;
static float pf(uint32_t u){ return std::bit_cast<float>(u); }
static unsigned fail_count;
static void fail(const char* why, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f){
    if (fail_count < 20)
        std::fprintf(stderr, "FAIL %s slots=%u k=%u out=%u depth=%u pat=%u ord=%u\n", why,a,b,c,d,e,f);
    ++fail_count;
}
static void fill(std::vector<uint32_t>& id, std::vector<float>& val, unsigned slots, unsigned k, unsigned pat, unsigned rows, unsigned depth) {
    const size_t n = size_t(rows) * k;
    id.resize(3*n); val.resize(3*n);
    unsigned seed = 0x1234567u ^ (pat*257u) ^ (slots*31u) ^ (k*7u) ^ (rows*3u);
    for (unsigned rk=0; rk<3; ++rk) for (unsigned r=0; r<rows; ++r) for (unsigned i=0; i<k; ++i) {
        seed = seed*1664525u + 1013904223u;
        const size_t o = size_t(rk)*n + size_t(r)*k + i;
        uint32_t xid = (seed>>8) % 120000u;
        float v = float(int((seed>>4)%20001u)-10000)*0.001f;
        const bool live = (r % L) < depth;
        switch (pat) {
        case 0: break; // finite ordinary
        case 1: // ties + signed zero
            v = float((i+r)%5u)*0.25f;
            if ((i+r)%17u==0u) v = (i&1u)?-0.0f:0.0f;
            xid %= 31u; break;
        case 2: xid=UINT32_MAX; v=-INFINITY; break; // all sentinel
        case 3: { uint32_t s=1u+(i&0x7fu); std::memcpy(&v,&s,4); break; } // all subnormal
        case 4: if (i==0) { xid=UINT32_MAX; v=-INFINITY; } break; // A162 sentinel at i=0
        case 5: if (i==0) { uint32_t s=1u; std::memcpy(&v,&s,4); } break; // A162 subnormal i=0
        case 6: if (r==0 && i==0) { xid=UINT32_MAX; v=-INFINITY; } break; // single first
        case 7: if (r==rows/2 && i==k/2) v=NAN; break; // single middle NaN
        case 8: if (r==rows-1 && i==k-1) xid=0x80000001u; break; // single last high-id
        case 9: if ((r&1u) && i==0) { xid=UINT32_MAX; v=-INFINITY; } break; // alternating
        case 10: if (live && (i==19u || i==197u || i==k/2)) v=NAN; break; // mixed NaN
        case 11: if (live && r==1 && i==(k>99u?99u:k-1)) xid=0x80000001u; break; // live high-id
        case 12: if (r%L>=depth && i==0) { xid=UINT32_MAX; v=-INFINITY; } break; // dead exceptional
        case 13: if (r%L==L-1u && i==0) { xid=UINT32_MAX; v=-INFINITY; } break; // last row per block
        case 14: if (i==k-1) v=NAN; break; // NaN at last entry each row
        case 15: if (i==k-1) xid=0x80000001u; break; // high id at last entry
        default: break;
        }
        id[o]=xid; val[o]=v;
    }
}
static void run_arm(unsigned arm, const std::vector<uint32_t>& id, const std::vector<float>& val,
                    unsigned rows, unsigned k, unsigned out, unsigned depth, bool ordered,
                    std::vector<uint32_t>& oi, std::vector<float>& ov) {
    switch (arm) {
    case 0: v8arm::dspine2_merge_topk(id.data(),val.data(),rows,k,out,oi.data(),ov.data(),ordered); break;
    case 1: y20arm::dspine2_merge_topk(id.data(),val.data(),rows,k,out,oi.data(),ov.data(),ordered); break;
    case 2: y21arm::dspine2_merge_topk(id.data(),val.data(),rows,k,out,oi.data(),ov.data(),ordered,depth); break;
    case 3: y22arm::dspine2_merge_topk(id.data(),val.data(),rows,k,out,oi.data(),ov.data(),ordered,depth); break;
    }
}
static void reset_out(std::vector<uint32_t>& oi, std::vector<float>& ov) {
    std::fill(oi.begin(), oi.end(), poison);
    for (float &x : ov) x = pf(poison);
}
static void check_case(unsigned slots, unsigned k, unsigned out, unsigned depth, unsigned pat, bool ordered) {
    const unsigned rows = slots * L;
    std::vector<uint32_t> id; std::vector<float> val;
    fill(id,val,slots,k,pat,rows,depth);
    std::vector<std::vector<uint32_t>> oi(4, std::vector<uint32_t>(size_t(rows)*out));
    std::vector<std::vector<float>> ov(4, std::vector<float>(size_t(rows)*out));
    for (unsigned arm=0; arm<4; ++arm) {
        reset_out(oi[arm],ov[arm]);
        run_arm(arm,id,val,rows,k,out,depth,ordered,oi[arm],ov[arm]);
    }
    // v8 vs Y20 all rows (Y20 has no depth skip)
    for (unsigned r=0; r<rows; ++r) {
        if (std::memcmp(oi[0].data()+size_t(r)*out, oi[1].data()+size_t(r)*out, out*4) ||
            std::memcmp(ov[0].data()+size_t(r)*out, ov[1].data()+size_t(r)*out, out*4))
            fail("v8-y20",slots,k,out,depth,pat,ordered);
    }
    // v8 vs Y21/Y22 live rows; dead rows untouched for Y21/Y22
    for (unsigned arm=2; arm<4; ++arm) for (unsigned r=0; r<rows; ++r) {
        if (r%L < depth) {
            if (std::memcmp(oi[0].data()+size_t(r)*out, oi[arm].data()+size_t(r)*out, out*4) ||
                std::memcmp(ov[0].data()+size_t(r)*out, ov[arm].data()+size_t(r)*out, out*4))
                fail(arm==2?"v8-y21":"v8-y22",slots,k,out,depth,pat,ordered);
        } else {
            for (unsigned i=0;i<out;++i) {
                uint32_t vb=0; std::memcpy(&vb,&ov[arm][size_t(r)*out+i],4);
                if (oi[arm][size_t(r)*out+i]!=poison || vb!=poison)
                    fail(arm==2?"dead-y21":"dead-y22",slots,k,out,depth,pat,ordered);
            }
        }
    }
    // Y21 vs Y22 exact on all rows including dead poison
    if (oi[2]!=oi[3] || std::memcmp(ov[2].data(),ov[3].data(),ov[2].size()*4))
        fail("y21-y22",slots,k,out,depth,pat,ordered);
}
static void check_all() {
    const std::pair<unsigned,unsigned> widths[] = {
        {1,1},{2,2},{3,3},{8,8},{16,16},{21,40},{22,64},{22,65},{22,66},
        {64,64},{65,65},{66,66},{1024,1024},{1025,1024},{1024,1025}
    };
    unsigned cases=0;
    for (auto [k,out] : widths) for (bool ord : {false,true}) for (unsigned pat=0; pat<16; ++pat) {
        check_case(3,k,out,8,pat,ord); ++cases;
    }
    for (unsigned slots : {1u,3u,8u}) for (unsigned depth : {1u,4u,8u}) for (bool ord : {false,true}) {
        for (unsigned pat=0; pat<16; ++pat) { check_case(slots,1024,1024,depth,pat,ord); ++cases; }
    }
    for (unsigned slots : {1u,8u}) for (unsigned depth : {1u,8u}) {
        check_case(slots,65,65,depth,12,false); ++cases;
        check_case(slots,22,66,depth,11,false); ++cases;
        check_case(slots,1024,1024,depth,12,true); ++cases;
    }
    std::printf("cases=%u failures=%u\n",cases,fail_count);
    if (fail_count) std::exit(2);
    std::puts("EQUAL-PACKET PASS v8/Y20/Y21/Y22");
}
static void time_cases() {
    using Clock = std::chrono::steady_clock;
    struct Case { const char* name; unsigned slots,k,out,depth,pat; bool ordered; };
    const Case cases[] = {
        {"ordinary",8,1024,1024,8,0,false},
        {"ties",8,1024,1024,8,1,false},
        {"allsentinel",8,1024,1024,8,2,false},
        {"allsubnormal",8,1024,1024,8,3,false},
        {"lastblockexc",8,1024,1024,8,13,false},
        {"alternating",8,1024,1024,8,9,false},
        {"singlefirst",8,1024,1024,8,6,false},
        {"singlemid",8,1024,1024,8,7,false},
        {"singlelast",8,1024,1024,8,8,false},
        {"mixednan",8,1024,1024,8,10,false},
        {"highid",8,1024,1024,8,11,false},
        {"sentinel0",8,1024,1024,8,4,false},
        {"subnormal0",8,1024,1024,8,5,false},
        {"nanlast",8,1024,1024,8,14,false},
        {"highidlast",8,1024,1024,8,15,false},
        {"dead_exc_d4",8,1024,1024,4,12,false},
        {"ordered_k16_1",1,16,16,8,0,true},
        {"ordered_k16_8",8,16,16,8,0,true},
        {"ordered_narrow",8,64,64,8,0,true},
        {"ordered_1024",8,1024,1024,8,0,true},
    };
    std::printf("case,arm,med_us\n");
    for (const Case &c : cases) {
        const unsigned rows = c.slots * (c.k==16u?7u:L);
        const unsigned depth = c.depth;
        std::vector<uint32_t> id; std::vector<float> val;
        fill(id,val,c.slots,c.k,c.pat,rows,depth);
        std::vector<uint32_t> oi(size_t(rows)*c.out);
        std::vector<float> ov(size_t(rows)*c.out);
        std::vector<std::array<double,4>> samples;
        const unsigned blocks = 32;
        std::mt19937 rng(777u + c.k + c.pat + c.slots);
        for (unsigned bi=0; bi<blocks; ++bi) {
            std::array<unsigned,4> seq{0,1,2,3};
            std::shuffle(seq.begin(),seq.end(),rng);
            std::array<double,4> times{};
            for (unsigned pos=0; pos<4; ++pos) {
                const unsigned a = seq[pos];
                auto t0=Clock::now();
                run_arm(a,id,val,rows,c.k,c.out,depth,c.ordered,oi,ov);
                auto t1=Clock::now();
                times[a]=std::chrono::duration<double,std::micro>(t1-t0).count();
            }
            if (bi>=4) samples.push_back(times);
            std::rotate(seq.begin(),seq.begin()+1,seq.end());
        }
        for (unsigned a=0;a<4;++a) {
            std::vector<double> x; x.reserve(samples.size());
            for (auto &s : samples) x.push_back(s[a]);
            std::sort(x.begin(),x.end());
            std::printf("%s,%u,%.2f\n",c.name,a,x[x.size()/2]);
        }
    }
}
int main(int argc, char** argv) {
    if (argc!=2) return 2;
    if (!std::strcmp(argv[1],"check")) { check_all(); return 0; }
    if (!std::strcmp(argv[1],"time")) { time_cases(); return 0; }
    return 2;
}
