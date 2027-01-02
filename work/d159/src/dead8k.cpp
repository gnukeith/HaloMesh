#include "schedule.cpp"
#include "dist_index.hpp"
#include "engram_allgather.hpp"
#include "dspine2_save_batch.hpp"
#include "selection.hpp"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
using namespace hmrt;
using U = uint32_t;
constexpr U R = 8192, start = 65536, slot = 2, poison = 0xbad0bad0, T = 512, B = 2048;
void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
struct hmrt::CpProgram::MemoryOps {};
hmrt::CpProgram::~CpProgram() = default;
void hmrt::EngramPrefetch::stop() {}
enum Kind { hipMemcpyDeviceToDevice, hipMemcpyDeviceToHost, hipMemcpyHostToDevice };
using hipStream_t = void *;
constexpr int hipSuccess = 0;
int hipMemcpyAsync(void *, const void *, size_t, Kind, hipStream_t);
int hipMemcpy2DAsync(void *, size_t, const void *, size_t, size_t, size_t, Kind, hipStream_t);
int hipStreamSynchronize(hipStream_t);
#include "index_caller.inc"

struct Trial8 {
    Engine e; SeqState seq; U error=0, layer=20, base=0, rounds=0, scored=0, uploads=0, prod=0, allc=0;
    bool fault=false, fatal=false; std::vector<std::function<void()>> pending;
    std::vector<U> tokens, blocks, lengths, positions, table, tmp_table, wire, queries;
    std::vector<float> weights, scratch;
    Trial8(bool f) : fault(f), tokens((R+1)*T,poison), blocks((R+1)*B,poison), lengths(R),
        positions(R), table((slot+1)*kPageTableStride,poison), tmp_table(R*576), wire(kGatherBytes/4,poison),
        queries(R*32*68/4), weights(R*32), scratch((21<<20)/4) {
        setenv("HALOMESH_DIST_INDEX","1",1);
        check(runtime_options(e), "opt");
        e.cfg.world_size=3; e.cfg.rank=1;
        e.plan.slots.resize(1); auto &s=e.plan.slots[0];
        s.kind=1; s.pos=start; s.token_count=R; s.total_prompt_tokens=start+R+2048;
        s.late_flags=HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        e.plan.rows.resize(R);
        for (U i=0;i<R;++i) e.plan.rows[i].abs_pos=positions[i]=start+i;
        e.slot_seq.resize(kMaxSeqSlots); e.slot_seq[slot]=&seq;
        e.kv_page_slot_count=576;
        for (U i=0;i<e.kv_page_slot_count;++i){ seq.pages.push_back(575-i); table[slot*kPageTableStride+i]=seq.pages.back(); }
        e.page_table_dev=table.data(); e.seq_page_table_tmp=tmp_table.data(); e.row_pos_dev=positions.data();
        e.index_lengths=lengths.data(); e.index_q_packed=queries.data(); e.index_weights=weights.data();
        e.topk_pos=tokens.data(); e.cand_ids=blocks.data(); e.tmp_f32=scratch.data();
        e.tmp_f32_bytes=scratch.size()*4; e.device_error=&error; e.stream=this;
        e.gather_buf=reinterpret_cast<uint8_t*>(wire.data()); e.dist_idx_buf.resize(dist_idx::kHostScratchWords);
    }
    U n() const { return start+R; }
    U lo(U r) const { return dist_idx::boundary(R,r); }
    U tok(U r,U j) const { return r+2*j+20; }
    U blk(U r,U i) const { return i+1==B ? (start+r)/8 : 4*i; }
};
Trial8 *tr;
void hmrt::ops::fill_index_lengths(const U *pos,U cr,U count,U *out){ for(U i=0;i<count;++i) out[i]=(pos[i]+1)/cr; }
void hmrt::ops::fill_identity_topk(const U*,U,U,U*,U*){ check(false,"ident"); }
void hmrt::ops::multi_tables(Engine&,const AttentionBatch*,U,U,U,bool,bool){ check(false,"multi"); }
void hmrt::ops::table_fill_rows(U*,const U*,U,U,U){ check(false,"tmp table used"); }
hm_status_t hm_index_iu8(hm_context,hm_index p){ (void)p; check(false,"compact"); return HM_OK; }
hm_status_t hm_index_iu8_with_maxima(hm_context c,hm_index p,U*max){ (void)max; check(false,"unshared"); return hm_index_iu8(c,p); }
extern "C" hm_status_t hm_index_iu8_shared_with_maxima(hm_context,hm_index p,U*max){
    auto &t=*tr; U off=t.lo(t.e.cfg.rank)+t.scored;
    check(p.m && p.n==t.n() && p.lengths==t.lengths.data()+off && p.pages.source==HM_SOURCE_20, "shared input");
    check(p.pages.table==t.table.data()+slot*kPageTableStride && p.pages.table_stride==t.n()/128, "shared table row0");
    check(p.q==reinterpret_cast<const uint8_t*>(t.queries.data())+size_t(off)*32*68 && p.weights==t.weights.data()+off*32, "shared q/w");
    const U width=(p.n+7)/8, words=p.m*width; check(max && max+words <= reinterpret_cast<U*>(t.scratch.data())+t.scratch.size(), "max bounds");
    for (U i=0;i<p.m;++i) for (U j=0;j<width;++j) max[i*width+j]=0x9e3779b9u*(i+j+1);
    return HM_OK;
}
hm_status_t hm_select_tiled_with_maxima(hm_context,hm_selection p,const U*max){
    auto &t=*tr; U off=t.lo(t.e.cfg.rank)+t.scored, width=(p.n+7)/8;
    check(p.m && off+p.m<=R && p.block_ids==t.blocks.data()+off*B && !p.blocks && !p.candidate_ids, "sel route");
    check(max && p.m*width>0, "sel max");
    auto *out=reinterpret_cast<U*>(p.positions);
    check(out==t.tokens.data()+off*T && p.lengths==t.lengths.data()+off, "sel ptr");
    for (U i=0;i<p.m;++i){ U r=off+i; for(U j=0;j<T;++j) out[i*T+j]=t.tok(r,j);
        for(U j=0;j<B;++j) p.block_ids[i*B+j]=t.blk(r,j);
        if (t.fault && r==t.lo(t.e.cfg.rank+1)-1) { p.block_ids[i*B+B-1]=poison; } }
    t.scored+=p.m; return HM_OK;
}
hm_status_t hm_select_tiled(hm_context c,hm_selection p){ return hm_select_tiled_with_maxima(c,p,nullptr); }
int hipStreamSynchronize(hipStream_t s){ check(s==tr,"stream"); for(auto&c:tr->pending)c(); tr->pending.clear(); return hipSuccess; }
int hipMemcpy2DAsync(void *dst,size_t pitch,const void *src,size_t step,size_t width,size_t height,Kind k,hipStream_t s){
    auto &t=*tr; check(s==&t && k==hipMemcpyDeviceToDevice && height && width==step && width==4*T && pitch==4*(1+T), "2d args");
    dist_idx::ChunkPlan cp{}; check(dist_idx::build_chunk_plan(R,false,t.prod,kGatherBytes,cp),"prod cp");
    check(dst==t.wire.data()+cp.byte_offsets[t.e.cfg.rank]/4 + 1, "2d dst");
    check(src==t.tokens.data()+(cp.row_lo[t.e.cfg.rank])*T, "2d src");
    check(height==cp.row_count[t.e.cfg.rank], "2d height");
    ++t.prod; t.pending.push_back([=]{
        auto *d=static_cast<uint8_t*>(dst); auto *sp=static_cast<const uint8_t*>(src);
        for(size_t i=0;i<height;++i) std::memcpy(d+i*pitch,sp+i*step,width); });
    return hipSuccess;
}
int hipMemcpyAsync(void *dst,const void *src,size_t bytes,Kind k,hipStream_t s){
    auto &t=*tr; check(s==&t && bytes && k!=hipMemcpyDeviceToDevice, "copy");
    t.pending.push_back([=,&t]{
        if(k==hipMemcpyHostToDevice){ ++t.uploads; }
        std::memcpy(dst,src,bytes);
    });
    return hipSuccess;
}
hm_engine_status_t hmrt::allgather_index_chunk(Engine &e,const size_t*off,const size_t*bytes,uint8_t *wire_arg){
    auto &t=*tr; check(wire_arg==e.gather_buf && t.pending.empty(),"pub");
    dist_idx::ChunkPlan cp{}; check(dist_idx::build_chunk_plan(R,false,t.allc,kGatherBytes,cp),"all cp");
    ++t.allc; ++t.rounds;
    const U sw=1+T, me=e.cfg.rank;
    size_t cursor=0;
    for(U rk=0;rk<3;++rk){
        U cnt=cp.row_count[rk]; size_t nw=cnt?size_t(cnt)*sw:1;
        check(off[rk]==cursor*4 && bytes[rk]==nw*4,"span");
        for(U i=0;i<cnt;++i){
            U r=cp.row_lo[rk]+i;
            U *row=&t.wire[cursor+i*sw];
            if(rk==me){
                check(row[0]==0 || row[0]==dist_idx::kStatusProtocol,"status word");
                if(row[0]){
                    for(U j=1;j<sw;++j) check(row[j]==dist_idx::kPad,"status pad");
                } else for(U j=0;j<T;++j) check(row[1+j]==t.tok(r,j),"local tok");
            } else {
                row[0]=0; for(U j=0;j<T;++j) row[1+j]=t.tok(r,j);
            }
        }
        if(!cnt) check(t.wire[cursor]==0,"empty status");
        cursor+=nw;
    }
    return HM_ENGINE_OK;
}
static void run(bool fault){
    Trial8 t(fault); tr=&t;
    const Run whole{0,0,R,start,slot};
    auto yoco=cold_plan(t.e,{&whole,1});
    check(yoco.active() && yoco.late_dead(0,R) && !yoco.late_dead(0,R+1),"all 8192 dead");
    TargetBatch batch(t.e,{&whole,1},0,R);
    auto st=solo_index(t.e,20,batch,yoco);
    hipStreamSynchronize(&t);
    U lo=t.lo(1), hi=t.lo(2);
    if(!fault){
        check(st==HM_ENGINE_OK && !t.e.fabric_fatal && t.rounds==2 && t.prod==2 && t.allc==2 && t.uploads==4,"clean status");
        check(t.scored==hi-lo,"owned scored");
        for(U r=0;r<R;++r){
            for(U j=0;j<T;++j) check(t.tokens[r*T+j]==t.tok(r,j),"tokens full");
            const bool own=r>=lo&&r<hi;
            for(U j=0;j<B;++j) check(t.blocks[r*B+j]==(own?t.blk(r,j):poison),"blocks own/stale");
        }
        check(!t.error,"gpu err");
        std::printf("dead8k clean: rows=%u owners=%u,%u,%u chunks=2 prod=2 allgather=2 peer_uploads=4 tokens_all_exact blocks_own_only\n",
                    R,t.lo(1)-t.lo(0),t.lo(2)-t.lo(1),t.lo(3)-t.lo(2));
    } else {
        check(st==HM_ENGINE_E_HIP && t.e.fabric_fatal && t.rounds==2 && t.prod==2 && t.allc==2 && t.uploads==2,"fault status");
        // chunk0 peer rows token-uploaded for all 3 ranks; chunk1 rows untouched (still poison)
        for(U rk=0;rk<3;++rk){
            U clo=dist_idx::boundary(R,rk), c1=std::min<U>(1703, dist_idx::boundary(R,rk+1)-clo);
            bool own = rk==t.e.cfg.rank;
            for(U i=0;i<c1;++i){ U r=clo+i;
                for(U j=0;j<T;++j) check(t.tokens[r*T+j]==t.tok(r,j),"chunk0 token exact");
            }
            for(U r=clo+1703; r<dist_idx::boundary(R,rk+1); ++r){
                for(U j=0;j<T;++j) check(t.tokens[r*T+j]==(own?t.tok(r,j):poison),"chunk1 own exact / peer stale");
            }
        }
        std::printf("dead8k fault: chunk1 last-owned-row block rejected status=0x4 rounds=2 prod=2 allgather=2 peer_uploads=2 (chunk0 exact, chunk1 untouched)\n");
    }
}
int main() try { run(false); run(true); std::printf("DEAD8K PASS\n"); return 0; }
catch(const std::runtime_error &f){ std::fprintf(stderr,"FAIL dead8k %s\n",f.what()); return 1; }
