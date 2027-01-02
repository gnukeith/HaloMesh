// Standalone CPU check from kernels/runtime. Discard unused HIP entry points.
// c++ -std=c++20 -D__HIP_PLATFORM_AMD__ -Iinclude -Isrc -I../include -I../transport/include
//     -ffunction-sections -fdata-sections tests/test_prefill_shared.cpp src/workspace.cpp
//     -Wl,--gc-sections -o test_prefill_shared
#include "../src/forward.cpp"
#include "../../hip/pages.hpp"
#include <cstdio>
#include <cstdlib>

using namespace hmrt;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)

// Record which rows can share a WMMA tile and which reduction each row uses.
struct Row {
    unsigned peer, keys;
    bool prefill;
    bool operator==(const Row &) const = default;
};

static unsigned trace(Row *out, unsigned pos, unsigned count, unsigned ratio,
                      const SharedAttentionPlan *plan) {
    unsigned launches = 0;
    for (unsigned start = 0; start < count; ++launches) {
        const unsigned m = plan ? plan->launch(pos,count,start,ratio) :
                                  long_attention_rows(pos+start,count-start,ratio);
        CHECK(m && m <= count-start);
        for (unsigned i = 0; i < m; ++i) {
            unsigned peer = (i ^ 1u) < m ? start+(i ^ 1u) : UINT32_MAX;
            out[start+i] = {peer,hm::attention_keys(m,16),m > 16};
        }
        start += m;
    }
    return launches;
}

static void test_launches() {
    Row baseline[kAttnBatchRows], merged[kAttnBatchRows];
    for (unsigned pos : {0u,1u,127u,200u,4096u,65536u}) {
        for (unsigned cr : {1u,2u}) {
            for (unsigned n = 2; n <= kAttnBatchRows; ++n) {
                unsigned keys = n+std::min(pos,127u)+(pos+n)/cr;
                SharedAttentionPlan plan(n,keys,true,false);
                if (keys <= 2*kAttnBatchRows) {
                    CHECK(plan.launch(pos,n,0,cr) == n);
                    continue;
                }
                unsigned old = trace(baseline,pos,n,cr,nullptr);
                unsigned now = trace(merged,pos,n,cr,&plan);
                CHECK(std::equal(baseline,baseline+n,merged));
                CHECK(now <= old);
                if (n == kAttnBatchRows) CHECK(now == 1);
                CHECK(SharedAttentionPlan(n,keys,false,true).launch(pos,n,0,cr) ==
                      long_attention_rows(pos,n,cr));
            }
        }
    }
}

static void test_indices() {
    UnpackedRows lane;
    auto step = [&](unsigned layer, unsigned pos, unsigned rows, unsigned slot = 0) {
        auto reuse = lane.update(layer,slot,pos,rows);
        const unsigned keys = rows+127+(pos+rows)/compress_ratio(layer);
        CHECK(!SharedAttentionPlan(rows,keys,false,reuse).reuse_indices);
        return SharedAttentionPlan(rows,keys,true,reuse).reuse_indices;
    };
    CHECK(!step(2,2048,2048));
    for (unsigned layer = 3; layer < kLayers; ++layer) {
        const bool same = index_owner(layer) == index_owner(layer-1) &&
                          kv_owner(layer) == kv_owner(layer-1) &&
                          compress_ratio(layer) == compress_ratio(layer-1);
        CHECK(step(layer,2048,2048) == same);
    }
    CHECK(!step(20,2048,2048));
    CHECK(!step(21,2176,1920));
    CHECK(step(22,2176,1920));
    CHECK(!step(23,2176,1792));
    CHECK(!step(24,2176,1792));
    CHECK(step(25,2176,1792));
    CHECK(!step(27,2176,1792));
    CHECK(!step(28,2176,1792));
    CHECK(!step(29,2304,1792));
    CHECK(!step(30,2304,1792,1));
    CHECK(step(31,2304,1792,1));
}

int main() {
    test_launches();
    test_indices();
    std::puts("shared prefill launches and index reuse passed");
}
