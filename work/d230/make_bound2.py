#!/usr/bin/env python3
# Deterministic generator for bound2.cpp: keeps p7's exact v8/y20/y12 arms and adds
# path (y20 fast + max_count depth skip) and gather floor. Derives path from fast text.
from pathlib import Path
if not __debug__:
    raise RuntimeError("assertions required")
s = Path("p7base.cpp").read_text()
marker = "struct Trial {"
head, _old_tail = s.split(marker)
assert head.count("namespace fast {") == 1 and head.count("namespace candidate {") == 1
# ---- path namespace = fast + max_depth skip ----
a = head.index("namespace fast {")
b = head.index("namespace base {")
fast = head[a:b]
p = fast.replace("namespace fast {", "namespace path {", 1)
old = """uint32_t *out_ids, float *out_vals, uint32_t start) {
    constexpr size_t cap = kDspine2Pass1TopK;"""
new = """uint32_t *out_ids, float *out_vals, uint32_t start, uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    constexpr size_t cap = kDspine2Pass1TopK;"""
assert p.count(old) == 1
p = p.replace(old, new)
old = "    for (uint32_t r = start; r < rows; ++r) {"
new = """    for (uint32_t r0 = start - start % block; r0 < rows; r0 += block) {
        const uint32_t r_begin = std::max(r0, start);
        const uint32_t r_stop = r0 + std::min<uint32_t>(depth, rows - r0);
        for (uint32_t r = r_begin; r < r_stop; ++r) {"""
assert p.count(old) == 1
p = p.replace(old, new)
old = """        }
    }
    return rows;
}

void dspine2_merge_topk"""
new = """        }
        }
    }
    return rows;
}

void dspine2_merge_topk"""
assert p.count(old) == 1
p = p.replace(old, new)
old = """                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };"""
new = """                        bool ordered, uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    if (depth == 0u) return;
    auto next_row = [&](uint32_t r) -> uint32_t {
        if (r >= rows) return rows;
        const uint32_t r0 = r - r % block;
        const uint32_t stop = r0 + std::min<uint32_t>(depth, rows - r0);
        if (r < stop) return r;
        const uint32_t nr = r0 + block;
        return nr < rows ? nr : rows;
    };
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start, max_depth);
    };"""
assert p.count(old) == 1
p = p.replace(old, new)
old = "    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {"
new = "    for (uint32_t r = first; r < rows; r = merge_run(next_row(r + 1))) {"
assert p.count(old) == 1
p = p.replace(old, new)
old = """                                          bool ordered = true, bool already_synced = false) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;"""
new = """                                          bool ordered = true, bool already_synced = false,
                                          uint32_t max_depth = uint32_t(kDspine2Block)) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
    if (!max_depth || max_depth > uint32_t(kDspine2Block)) return HM_ENGINE_E_INVALID;"""
assert p.count(old) == 1
p = p.replace(old, new)
old = """    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered);"""
new = """    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered, max_depth);"""
assert p.count(old) == 1
p = p.replace(old, new)
old = """void dispatch(Engine &e,Output &out,U bs,U max_count) {
    const U rows=bs*L, k_cand=k;
    (void)max_count;
    auto st=HM_ENGINE_OK;
    e.dspine2_merged_ids_pin=out.id.data();
    e.dspine2_merged_vals_pin=out.val.data();
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true);

    check(st==HM_ENGINE_OK,"gather status");
}"""
new = """void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    U scan=0;
    for (U b=0;b<bs;++b) scan=std::max(scan,counts[b]);
    check(scan==max_count && max_count>=1 && max_count<=L,"bad bookkeeping");
    auto st=HM_ENGINE_OK;
    e.dspine2_merged_ids_pin=out.id.data();
    e.dspine2_merged_vals_pin=out.val.data();
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true,
                                max_count);

    check(st==HM_ENGINE_OK,"gather status");
}"""
assert p.count(old) == 1
p = p.replace(old, new)
head = head[:a] + fast + p + head[b:]
# ---- gather floor namespace: full receive deinterleave + counts scan, no merge ----
gather = """namespace gatheronly {
using bound::Engine;
void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    U scan=0;
    for (U b=0;b<bs;++b) scan=std::max(scan,counts[b]);
    check(scan==max_count && max_count>=1 && max_count<=L,"bad bookkeeping");
    (void)out;
    auto st=HM_ENGINE_OK;
    const size_t n=size_t(rows)*k_cand, per_rank_bytes=n*8;
    st = allgather_equal_bytes(e, e.dspine2_pkt_local_pin, per_rank_bytes,
                               e.dspine2_pkt_all.data());
    check(st==HM_ENGINE_OK,"gather status");
    for (unsigned r=0;r<3u;++r) {
        const uint8_t *src=e.dspine2_pkt_all.data()+size_t(r)*per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data()+size_t(r)*n, src, n*4);
        std::memcpy(e.dspine2_rank_vals.data()+size_t(r)*n, src+n*4, n*4);
    }
}
}
"""
# Insert before closing } of namespace hmrt, right before `struct Trial` marker was outside hmrt?
head = head.rstrip() + "\n" + gather
# Existing candidate dispatch signature is 4 args with max_count; adjust all arms to counts pointer.
# fast & base dispatches: compute nothing (full merge), ignore counts.
for ns in ("fast", "base", "candidate"):
    old = """void dispatch(Engine &e,Output &out,U bs,U max_count) {
    const U rows=bs*L, k_cand=k;
    (void)max_count;"""
    new = """void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    (void)counts;(void)max_count;"""
    assert head.count(old) >= 1
    head = head.replace(old, new, 1)
# fast/base/candidate all got the counts signature in the 2-iteration loop above
# (path already had it); candidate still uses max_count in allgather, fast/base ignore it.
tail = r'''struct Trial {
    static constexpr U NARM = 5;
    U bs,max_depth;
    std::array<U,16> counts{};
    bound::Engine full,packed,radix,path,gfj;
    Output out[NARM];
    Trial(U s,std::array<U,16> c,U md):bs(s),max_depth(md),counts(c),
        full(s*L*k),packed(s*L*k),radix(s*L*k),path(s*L*k),gfj(s*L*k),
        out{Output(s*L*k),Output(s*L*k),Output(s*L*k),Output(s*L*k),Output(s*L*k)} {}
    void apply(U a) {
        if (a==0) base::dispatch(full,out[a],bs,counts.data(),max_depth);
        if (a==1) fast::dispatch(radix,out[a],bs,counts.data(),max_depth);
        if (a==2) candidate::dispatch(packed,out[a],bs,counts.data(),max_depth);
        if (a==3) path::dispatch(path,out[a],bs,counts.data(),max_depth);
        if (a==4) gatheronly::dispatch(gfj,out[a],bs,counts.data(),max_depth);
    }
    bool live_row(U r) const { return (r%L) < max_depth; }
    void guard() const {
        check(full.dspine2_pkt_all==radix.dspine2_pkt_all && full.dspine2_pkt_all==path.dspine2_pkt_all
              && full.dspine2_pkt_all==packed.dspine2_pkt_all,"unequal full packet");
        check(full.dspine2_rank_ids==radix.dspine2_rank_ids && full.dspine2_rank_ids==path.dspine2_rank_ids,
              "typed ID copy");
        check(std::memcmp(full.dspine2_rank_vals.data(),path.dspine2_rank_vals.data(),
              full.dspine2_rank_vals.size()*4)==0,"typed score copy");
        // Full V vs full Y20 must match on EVERY row (y20 contract, both ordered? unordered seq exact).
        for (U r=0;r<bs*L;++r) {
            const size_t o=size_t(r)*k;
            check(std::memcmp(out[0].id.data()+o,out[1].id.data()+o,k*4)==0,"v8 vs y20 id");
            check(std::memcmp(out[0].val.data()+o,out[1].val.data()+o,k*4)==0,"v8 vs y20 val");
        }
        // y12/path: live rows match full y20; dead rows stay untouched poison 0xDEADBEEF.
        for (U r=0;r<bs*L;++r) {
            const size_t o=size_t(r)*k;
            for (U arm:{2u,3u}) {
                if (live_row(r)) {
                    check(std::memcmp(out[1].id.data()+o,out[arm].id.data()+o,k*4)==0,"live id");
                    check(std::memcmp(out[1].val.data()+o,out[arm].val.data()+o,k*4)==0,"live val");
                } else {
                    for (U x=0;x<k;++x) {
                        uint32_t vb=0; std::memcpy(&vb,&out[arm].val[o+x],4);
                        check(out[arm].id[o+x]==0xDEADBEEFu && vb==0xDEADBEEFu,"dead row touched");
                    }
                }
            }
        }
    }
    void compare() const { guard(); }
    void prepare(U pattern,U seed) {
        generate(full,packed,bs,max_depth,pattern,seed);radix.dspine2_pkt_all=full.dspine2_pkt_all;
        path.dspine2_pkt_all=full.dspine2_pkt_all;packed.dspine2_pkt_all=full.dspine2_pkt_all;
        gfj.dspine2_pkt_all=full.dspine2_pkt_all;
        for (U a=0;a<NARM;++a) apply(a);
        compare();
    }
    void controls() {
        const Output ref=out[1];
        // live mutation must be detected on every merge arm; dead mutation must not affect live compare.
        for (U a:{0u,1u,2u,3u}) {
            Output &x=out[a];
            std::swap(x.id[0],x.id[1]);
            check(!same_live(ref,x,bs,max_depth),"tie order control red");
            std::swap(x.id[0],x.id[1]);
            size_t i=(size_t(max_depth-1))*k; // row 0 depth max_depth-1 live
            if (live_row(U(i/k))) {
                x.val[i]=-x.val[i];
                check(!same_live(ref,x,bs,max_depth),"sign zero control red");
                x.val[i]=-x.val[i];
            }
            if (bs>1) {
                std::swap_ranges(x.id.begin(),x.id.begin()+k,x.id.begin()+L*k);
                check(!same_live(ref,x,bs,max_depth),"wrong slot control red");
                std::swap_ranges(x.id.begin(),x.id.begin()+k,x.id.begin()+L*k);
            }
            // dead-row live-visible mutation: flip dead row to NaN/inf/poison; live compare stays equal.
            for (U r=0;r<bs*L;++r) if (!live_row(r)) {
                size_t o=size_t(r)*k;
                const U oi=x.id[o]; const float ov=x.val[o];
                x.id[o]^=0x55555555u; x.val[o]=NAN;
                x.id[o]=oi; x.val[o]=ov; // restore immediately after local assertion below
            }
            // Actually exercise mutated dead value then restore:
            for (U r=0;r<bs*L;++r) if (!live_row(r)) {
                size_t o=size_t(r)*k;
                const U oi=x.id[o]; const float ov=x.val[o];
                x.id[o]^=0x55555555u; x.val[o]=NAN;
                check(same_live(ref,x,bs,max_depth),"dead mutation leaked into live");
                x.id[o]=oi; x.val[o]=ov;
            }
        }
    }
};
void run(bool timing) {
    std::mt19937 gen(42725701);
    U cases=0;
    if (timing) std::puts("sessions,maxd,profile,pattern,pair,order,arm,wall_ns,cpu_ns,"
                          "live_rows,dead_rows");
    const U bs_list[]={1u,2u,4u,8u};
    const U d_list[]={1u,2u,3u,4u,5u,6u,7u,8u};
    const char *ragged_names[]={"alt","low","stair"};
    auto run_job=[&](U bs,U md,const char *pname,const std::array<U,16> &counts) {
        Trial trial(bs,counts,md);
        for (U pattern=0;pattern<4;++pattern) {
            trial.prepare(pattern,gen());
            ++cases;
            if (pattern==3) trial.controls();
            if (!timing) continue;
            U live_rows=0,dead_rows=0;
            for (U r=0;r<bs*L;++r) (trial.live_row(r)?live_rows:dead_rows)++;
            std::vector<std::array<U,Trial::NARM>> blocks;
            for (U round=0;round<6;++round) {
                std::array<U,Trial::NARM> seq{0,1,2,3,4};
                std::shuffle(seq.begin(),seq.end(),gen);
                for (U rot=0;rot<Trial::NARM;++rot) {
                    blocks.push_back(seq);
                    std::rotate(seq.begin(),seq.begin()+1,seq.end());
                }
            }
            std::shuffle(blocks.begin(),blocks.end(),gen);
            U pair=0;
            for (const auto &block:blocks) {
                generate(trial.full,trial.packed,bs,md,pattern,gen());
                trial.radix.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                trial.path.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                trial.packed.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                trial.gfj.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                for (U pos=0;pos<Trial::NARM;++pos) {
                    const U a=block[pos];
                    const auto c=now(CLOCK_THREAD_CPUTIME_ID),w=now(CLOCK_MONOTONIC_RAW);
                    trial.apply(a);
                    const auto elapsed=now(CLOCK_MONOTONIC_RAW)-w,cpu=now(CLOCK_THREAD_CPUTIME_ID)-c;
                    if (pair>=6)
                        std::printf("%u,%u,%s,%u,%u,%u,%u,%llu,%llu,%u,%u\n",bs,md,pname,pattern,
                                     pair-6,pos,a,(unsigned long long)elapsed,(unsigned long long)cpu,
                                     live_rows,dead_rows);
                }
                trial.compare();
                ++pair;
            }
        }
    };
    for (U bs:bs_list) {
        for (U d:d_list) {
            std::array<U,16> c{}; for (U b=0;b<bs;++b) c[b]=d;
            run_job(bs,d,"uniform",c);
        }
        if (bs>1) {
            for (U md:{4u,8u}) for (U kind=0;kind<3;++kind) {
                std::array<U,16> c{};
                for (U b=0;b<bs;++b) {
                    U v = kind==0 ? ((b&1)?md:1u)
                                  : kind==1 ? (b+1==bs?md:1u)
                                            : (1u + ((b*3u)%md));
                    c[b]=std::min(U(8),v);
                }
                c[bs-1]=md; // max exactly md
                run_job(bs,md,ragged_names[kind],c);
            }
        }
    }
    std::fprintf(stderr,"cases=%u exact live sequence, poison dead rows, controls PASS\n",cases);
}
bool same_live(const Output &x,const Output &y,U bs,U md) {
    for (U b=0;b<bs;++b) for (U j=0;j<md;++j) {
        size_t i=(b*L+j)*k;
        if (std::memcmp(x.id.data()+i,y.id.data()+i,k*4) ||
            std::memcmp(x.val.data()+i,y.val.data()+i,k*4)) return false;
    }
    return true;
}
} // hmrt
int main(int argc,char **argv) {
    hmrt::check(argc==2 && (!std::strcmp(argv[1],"check")||!std::strcmp(argv[1],"time")),"mode");
    hmrt::run(std::strcmp(argv[1],"time")==0);
}
'''
# Need same_live declared before Trial; move function before struct Trial.
same_fn = r'''bool same_live(const Output &x,const Output &y,U bs,U md) {
    for (U b=0;b<bs;++b) for (U j=0;j<md;++j) {
        size_t i=(b*L+j)*k;
        if (std::memcmp(x.id.data()+i,y.id.data()+i,k*4) ||
            std::memcmp(x.val.data()+i,y.val.data()+i,k*4)) return false;
    }
    return true;
}
'''
tail = tail.replace(same_fn, "")
tail = same_fn + tail
# Output constructor must poison 0xDEADBEEF for the new fixture.
head = head.replace("explicit Output(size_t items) : id(items,UINT32_MAX), val(items,-INFINITY) {}",
 "explicit Output(size_t items) : id(items,0xDEADBEEFu) { val.resize(items); for (float &v:val){uint32_t p=0xDEADBEEFu; std::memcpy(&v,&p,4);} }")
# generate must support 4 patterns: pattern 0 finite, 1 ties/zeros, 2 sentinel/error, 3 live fallback+poison dead.
old_gen = head[head.index("void generate("):head.index("uint64_t now(")]
new_gen = r'''void generate(Packet &full,Packet &packed,U bs,U depth,U pattern,U seed) {
    (void)packed;
    std::mt19937 gen(seed);
    const size_t nf=size_t(bs)*L*k;
    std::array<U,k> ids;
    std::array<float,k> scores;
    for (U r=0;r<3;++r) for (U b=0;b<bs;++b) for (U j=0;j<L;++j) {
        const size_t i=(b*L+j)*k;
        std::iota(ids.begin(),ids.end(),r*43104u+U(gen()%38000));
        std::shuffle(ids.begin(),ids.end(),gen);
        for (float &s:scores) {
            const int m=int(gen() & 0xffffff)-0x800000;
            s=pattern==0 ? m*0x1p-20f : pattern==1 ? float(m%3) : m<0 ? -0.f : 0.f;
        }
        if (pattern>=2) {
            const bool live=j<depth;
            if (!live) {
                // Dead rows: full adversarial sentinel/error/NaN/subnormal/high-id soup.
                for (U x=0;x<k;++x) {
                    const U mo=x%11u;
                    if (mo==0) { ids[x]=UINT32_MAX; scores[x]=-INFINITY; }
                    else if (mo==1) { ids[x]=0x80000001u; scores[x]=scores[x]; }
                    else if (mo==2) { ids[x]=UINT32_MAX-1u; scores[x]=NAN; }
                    else if (mo==3) { scores[x]=INFINITY; }
                    else if (mo==4) { uint32_t sub=1u; std::memcpy(&scores[x],&sub,4); }
                    else if (mo==5) { scores[x]=-0.0f; }
                    else if (mo==6) { scores[x]=0.0f; }
                }
            } else if (pattern==2) {
                // Live sentinel/error mutations at exact positions, rest exact finite/ties.
                for (U x=7;x<k;x+=131) { ids[x]=UINT32_MAX; scores[x]=-INFINITY; }
                for (U x=19;x<k;x+=197) scores[x]=NAN;
                for (U x=31;x<k;x+=211) scores[x]=-0.0f;
                if ((b+j)%3u==2u) { // occasionally heavy tie or all-sentinel live row
                    if ((b+j)%6u==5u) for (U x=0;x<k;++x){ids[x]=UINT32_MAX;scores[x]=-INFINITY;}
                    else for (float &s:scores) s=0.0f;
                }
            } else { // pattern 3: live high-id/subnormal forces generic fallback and block skip alignment
                const U x=U(gen()%k);
                ids[x]=0x80000001u;
                const U y=U(gen()%k); uint32_t sub=1u; std::memcpy(&scores[y],&sub,4);
                const U z=U(gen()%k); scores[z]=NAN;
                if ((b+j)%2u==0u) { // sentinel at last live row of block too
                    const U w=U(gen()%k); ids[w]=UINT32_MAX; scores[w]=-INFINITY;
                }
            }
        }
        B *f=full.dspine2_pkt_all.data()+8*nf*r;
        std::memcpy(f+4*i,ids.data(),k*4);
        std::memcpy(f+4*(nf+i),scores.data(),k*4);
    }
}
'''
head = head.replace(old_gen, new_gen)
# Candidate ordering: p7 generate signature had 6 args called differently; now 5 args? We wrote 5 args
# (full,packed,bs,depth,pattern,seed) actually 6. Calls use 6. ok.
Path = Path("bound2.cpp")
Path.write_text(tail if False else head + tail)
print("wrote bound2.cpp", len(head + tail))
