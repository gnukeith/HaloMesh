// Independent whole-expert test. No GPU API. Use the original kernels as ordinary
// host functions with a full producer pass before emulating the block barrier.
#define main mapper_test_main
#include "d168_mapper_test.cpp"
#undef main
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __syncthreads() do { if (replay_staging) return; } while (false)
#define __fadd_rn replay_add
#define __fmul_rn replay_mul
#define __fmaf_rn replay_mac
#include "dense.hip"
#include "dense2.hip"
#include "d5.hip"
#undef __device__
#undef __global__
#undef __forceinline__
#undef __shared__
#undef __syncthreads
#undef __fadd_rn
#undef __fmul_rn
#undef __fmaf_rn

namespace matched {
using Bytes = std::vector<uint8_t>;
using Words = std::vector<uint32_t>;
using Values = std::vector<float>;
constexpr unsigned N = 1536, G = 224, K = 32 * G;
constexpr size_t raw = N * G * 17u, rec = raw + 128;
constexpr uint32_t guard = 0x7fc00001u;
enum class Path { dense4, dense2, masked, d5, d5_adaptive };
struct Batch {
    unsigned u;
    Bytes panel, tiled;
    Values x, scale;
    Words masks, expected;
    explicit Batch(unsigned slots): u(slots), panel(rec*u), tiled(raw*u),
        x(K*u),scale(G*u),masks(G*u),expected(N*u) {}
};
void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr,"FAILED %s\n",message); std::exit(1); }
}
uint8_t element(const Synth& src, unsigned n, unsigned g, unsigned j) {
    size_t k = size_t(n)*K + g*32 + j;
    return uint8_t((src.weight.at(k/2) >> (4*(k%2))) & 15);
}
// Evaluate every term, even zero inputs. No packed record, mask or kernel
// decoding helper is consulted. Reduction topology is part of this comparison.
float reference(const Synth& src, unsigned n, const float *x, const float *as) {
    constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    float w[8]{};
    for (unsigned g=0; g<G; ++g) {
        float p[4]{};
        for (unsigned j=0; j<32; ++j) {
            unsigned c = element(src,n,g,j), q = (j/2)%4;
            p[q] = std::fma(x[32*g+j], c >= 8 ? -mag[c-8] : mag[c], p[q]);
        }
        unsigned s = src.scale.at(n*G+g);
        require(s != 255, "scale invalid in reference");
        float v = (p[0]+p[1]) + (p[2]+p[3]);
        w[g%8] += (v * as[g]) * std::ldexp(1.0f,int(s)-127);
    }
    return ((w[0]+w[4])+(w[2]+w[6])) + ((w[1]+w[5])+(w[3]+w[7]));
}
void pack(Batch& b, unsigned slot, const Synth& src) {
    using namespace hm_d168;
    ShardMapper mapper(G);
    ShardSpec spec{0,0,G,K};
    Bytes record;
    std::string err;
    require(mapper.map_shard(view_of(src),spec,G,record,err),"unmapped");
    require(record.size()==rec && validate_panel(record,0,N,G,K,G,true,err),"invalid panel");
    std::copy(record.begin(),record.end(),b.panel.begin()+rec*slot);
    Bytes weights(src.weight.size()), scales(src.scale.size());
    auto out = mut_view_of(weights,scales,N,G);
    require(mapper.unmap_shard(record,out,G,spec,err) && weights==src.weight &&
            scales==src.scale,"HMNL inverse");
    auto *dst = b.tiled.data()+slot*raw;
    for (unsigned n=0; n<N; n+=2) for (unsigned g=0; g<G; ++g) {
        uint8_t *tile = dst + (n/64*G+g)*1088;
        tile[n%64] = src.scale[n*G+g];
        tile[n%64+1] = src.scale[(n+1)*G+g];
        for (unsigned j=0;j<32;++j)
            tile[64+32*j+n%64/2] = uint8_t(element(src,n,g,j) | element(src,n+1,g,j)<<4);
    }
    for (size_t i=0; i<weights.size(); ++i) {
        const unsigned row = i/(16*G), g = i/16%G;
        const uint8_t *tile = dst + (row/64*G+g)*1088;
        scales[i/16] = tile[row%64];
        auto code = [&](unsigned j){return (tile[64+j*32+row/2%32] >> (row%2*4))&15;};
        weights[i] = uint8_t(code(i%16*2) | code(i%16*2+1)<<4);
    }
    require(weights==src.weight && scales==src.scale, "D5 inverse");
}
// Generate exactly representable positive E4M3 values including subnormal codes.
// These are synthetic decoded activations, not model outputs.
void init(Batch &b, unsigned pattern) {
    for (unsigned slot=0;slot<b.u;++slot) {
        Rng r{0x172224adeull + 971*slot + pattern};
        Synth src=make_synth(N,G,0x5a17eedull+slot,false);
        src.scale[0]=0;
        pack(b,slot,src);
        for(unsigned g=0;g<G;++g) {
            const size_t a=slot*G+g;
            b.scale[a]=std::ldexp(1.f, int(r.next()%9)-6);
            for(unsigned j=0;j<32;++j) {
                unsigned raw_code=1+r.next()%126;
                unsigned exp=raw_code/8;
                float value=std::ldexp(float((exp?8:0)+raw_code%8),int(exp?exp:1)-10);
                bool live = pattern==0 || (pattern==1 && (r.next()&1)) ||
                    (pattern==2 && (g+slot)%5 && j!=0 && j!=31 && (r.next()%4)==0);
                if(live) b.masks[a]|=1u<<j;
                b.x[32*a+j] = live?value:((g+j)%2 ? -0.f : 0.f);
            }
        }
        for(unsigned n=0;n<N;++n) {
            float y=reference(src,n,b.x.data()+slot*K,b.scale.data()+slot*G);
            require(std::isfinite(y),"nonfinite reference");
            b.expected[slot*N+n]=bits_of(y);
        }
    }
}
uint32_t launch(const Batch &b, Path p, unsigned k=K) {
    if(p==Path::masked) return run_replay<224>(b.panel,b.masks,b.x,b.scale,N,G,k,b.u);
    replay_y.assign(N*b.u+2, float_of(guard));
    auto *y=replay_y.data()+1;
    uint32_t err=0;
    blockDim=Dim{256,1,1};
    gridDim=Dim{N/(p==Path::dense4?128:64),b.u,1};
    for(unsigned s=0;s<b.u;++s) for(unsigned tile=0;tile<gridDim.x;++tile) {
        blockIdx=Dim{tile,s,0};
        for(bool fill: {true,false}) {
            replay_staging=fill;
            for(unsigned thread=0;thread<256;++thread) {
                threadIdx=Dim{thread,0,0};
                if(p==Path::dense4)
                    hm_w2_dense<224>(b.panel.data(),b.x.data(),b.scale.data(),y,N,G,k,&err);
                else if(p==Path::dense2)
                    hm_w2_dense2<224>(b.panel.data(),b.x.data(),b.scale.data(),y,N,G,k,&err);
                else
                    hm_w2_d5_fast8<224>(b.tiled.data(),b.masks.data(),b.x.data(),
                        b.scale.data(),y,N,G,k,p==Path::d5?33:16,&err);
            }
        }
    }
    replay_staging=false;
    return err;
}
size_t mismatch(const Batch& b) {
    require(replay_y.size()==b.expected.size()+2 && bits_of(replay_y.front())==guard &&
            bits_of(replay_y.back())==guard,"output canary");
    size_t bad=0;
    for(size_t i=0;i<b.expected.size();++i) if(bits_of(replay_y[i+1])!=b.expected[i]) {
        if(!bad) std::printf("example row=%zu expected=%08x observed=%08x\n",i,
                             b.expected[i],bits_of(replay_y[i+1]));
        ++bad;
    }
    return bad;
}
constexpr Path all[]={Path::dense4,Path::dense2,Path::masked,Path::d5,Path::d5_adaptive};
void exercise(unsigned u, unsigned pattern) {
    Batch b(u); init(b,pattern);
    size_t live=0;
    for(auto m:b.masks) live+=__builtin_popcount(m);
    std::printf("U=%u pattern=%u live=%zu/%zu bytes HMNL=%zu D5=%zu",u,pattern,live,
                b.x.size(),b.panel.size(),b.tiled.size());
    for(auto path:all) {
        const unsigned err=launch(b,path);
        const size_t diff=mismatch(b);
        std::printf(" p%u=%u/%zu",unsigned(path),err,diff);
        require(!err && !diff,"wrong output or error");
    }
    std::puts(""); std::fflush(stdout);
    if(u==1 && pattern==0) {
        b.masks.back()&=~(1u<<31);
        for(auto p:{Path::masked,Path::d5,Path::d5_adaptive})
            require(launch(b,p)==2,"missed active lane");
        b.masks.back()|=1u<<31;
        for(auto p:all) require(launch(b,p,K-1)==2,"missed nonzero padding");
        b.x.back()=-0.f;
        b.masks.back()&=~(1u<<31);
        auto src=make_synth(N,G,0x5a17eedull,false); src.scale[0]=0;
        for(unsigned n=0;n<N;++n) b.expected[n]=bits_of(reference(src,n,b.x.data(),b.scale.data()));
        for(auto p:all) require(!launch(b,p,K-1) && !mismatch(b),"bad partial tail");
        std::puts("PASS stale mask, hidden live input, partial tail");
    }
    if(u==1 && pattern==3) {
        b.panel.back()^=1; // weight change alone is harmless for a dead group
        require(!launch(b,Path::masked) && !mismatch(b),"dead payload");
        // Distinguish a malformed but finite scale from 0 * infinity.
        b.scale.back()=1.5f;
        for(auto p:all) require(launch(b,p)==hm_nm::scale && !mismatch(b),
                                "missed malformed finite scale in dead group");
        b.scale.back()=1.f;
        b.panel[128+(G-1)*(N*17)+N-1]=255;
        b.tiled[(N/64*G-1)*1088+63]=255;
        for(auto p:all) {
            // 255 decodes to infinity. 0 * infinity must additionally flag
            // the nonfinite result, and the invalid row must stay unwritten.
            require(launch(b,p)==(hm_nm::scale|hm_nm::result),"invalid scale/result flags");
            require(bits_of(replay_y.at(N))==guard && bits_of(replay_y.at(N-1))==0 &&
                    bits_of(replay_y.at(0))==guard && bits_of(replay_y.at(N+1))==guard,
                    "invalid row publication");
        }
        std::puts("PASS dead last group invalid scale in last row, every path");
    }
    if(u==2 && pattern==1) {
        std::swap_ranges(b.panel.begin(),b.panel.begin()+rec,b.panel.begin()+rec);
        std::swap_ranges(b.tiled.begin(),b.tiled.begin()+raw,b.tiled.begin()+raw);
        for(auto p:all) {
            require(launch(b,p)==0,"slot mutation depends on separate binding");
            size_t diff=mismatch(b);
            std::printf("slot inversion path=%u changed=%zu\n",unsigned(p),diff);
            require(diff>0,"missed slot swap");
        }
    }
}
} // namespace matched

