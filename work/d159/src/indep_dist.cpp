#include "dist_index.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace hmrt::dist_idx;
static int checks = 0;
#define CK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static void fill_valid_blocks(std::vector<uint32_t>& out, uint32_t len) {
    out.assign(kTopBlocks, kPad);
    const uint32_t nb = (len + 7u) / 8u;
    if (!len) return;
    if (nb <= kTopBlocks) { for (uint32_t i = 0; i < nb; ++i) out[i] = i; }
    else { for (uint32_t i = 0; i + 1u < kTopBlocks; ++i) out[i] = i; out[kTopBlocks-1u] = nb - 1u; }
}

int main() {
    CK(per_rank_cap(false) == 1703u); CK(per_rank_cap(true) == 341u);
    CK(kBlockStageRows == 426u); CK(kPeerSlotWords == 341u * kLayer20IdWords);
    CK(kBlockStageRows >= per_rank_cap(true));
    CK(size_t(kBlockStageRows) * kTopBlocks <= kPeerSlotWords);
    CK(kHostScratchWords == 2u * kPeerSlotWords);
    CK(stride_words(false) == 513u && stride_words(true) == 2561u);
    CK(stride_bytes(false) == 2052u && stride_bytes(true) == 10244u);
    CK(eligible(true,3,2,4,32768,false,false,true));
    CK(!eligible(true,3,2,3,32768,false,false,true));
    CK(eligible(true,3,2,3,32768,false,false,false));
    CK(!eligible(true,3,2,4,32767,false,false,true));
    CK(!eligible(true,2,0,8192,32768,false,false,true));
    CK(!eligible(true,3,3,8192,32768,false,false,true));
    CK(!eligible(true,3,0,8192,32768,true,false,true));
    CK(!eligible(true,3,0,8192,32768,false,true,true));
    CK(!eligible(true,3,0,8193,32768,false,false,true));

    std::vector<uint32_t> rowcounts = {0,1,2,3,4,5,7,8,341,342,682,683,1023,1024,1703,2047,2048,4095,4096,5109,5110,8191,8192,8193};
    for (bool candidates : {false,true}) {
        const size_t sw = stride_words(candidates), sb = stride_bytes(candidates);
        for (uint32_t R : rowcounts) {
            uint32_t nc = chunk_count(R, candidates);
            if (!R || R > kMaxBatchRows) { CK(nc == 0); ChunkPlan bad{}; CK(!build_chunk_plan(R,candidates,0,kDefaultWireCapBytes,bad)); continue; }
            CK(nc >= 1);
            uint32_t all_covered = 0;
            for (uint32_t c = 0; c < nc; ++c) {
                ChunkPlan cp{}; CK(build_chunk_plan(R,candidates,c,kDefaultWireCapBytes,cp));
                size_t cursor = 0; uint32_t covered = 0;
                std::vector<uint8_t> wire(kDefaultWireCapBytes, 0xCD);
                std::vector<uint32_t> len(R), tok(size_t(R)*kTopTokens), blk(size_t(R)*kTopBlocks);
                for (uint32_t r = 0; r < R; ++r) {
                    len[r] = (r * 37u) % 8183u;
                    if (r % 7 == 0 || r % 11 == 0) len[r] = 0;
                    uint32_t n = std::min<uint32_t>(len[r], kTopTokens);
                    for (uint32_t j = 0; j < kTopTokens; ++j) tok[size_t(r)*kTopTokens+j] = j < n ? j : kPad;
                    std::vector<uint32_t> rowb; fill_valid_blocks(rowb, len[r]);
                    std::memcpy(&blk[size_t(r)*kTopBlocks], rowb.data(), kTopBlocks*4);
                }
                for (uint32_t rk = 0; rk < kWorldSize; ++rk) {
                    CK(cp.byte_offsets[rk] == cursor);
                    CK(cp.byte_lengths[rk] == (cp.row_count[rk] ? size_t(cp.row_count[rk])*sb : 4u));
                    CK(cp.byte_offsets[rk] % 4 == 0 && cp.byte_lengths[rk] % 4 == 0);
                    CK(cursor + cp.byte_lengths[rk] <= kDefaultWireCapBytes);
                    CK(cp.row_lo[rk] == boundary(R,rk) + std::min<uint32_t>(c * per_rank_cap(candidates), boundary(R,rk+1)-boundary(R,rk)));
                    CK(cp.row_hi[rk] == cp.row_lo[rk] + cp.row_count[rk]);
                    CK(cp.row_hi[rk] <= boundary(R,rk+1));
                    covered += cp.row_count[rk];
                    std::vector<uint32_t> ref(cp.byte_lengths[rk]/4, 0xEEEEEEEEu);
                    std::vector<uint32_t> trow(size_t(cp.row_count[rk])*kTopTokens), brow(size_t(cp.row_count[rk])*kTopBlocks);
                    for (uint32_t i=0;i<cp.row_count[rk];++i) {
                        uint32_t r = cp.row_lo[rk]+i;
                        std::memcpy(&trow[size_t(i)*kTopTokens], &tok[size_t(r)*kTopTokens], kTopTokens*4);
                        std::memcpy(&brow[size_t(i)*kTopBlocks], &blk[size_t(r)*kTopBlocks], kTopBlocks*4);
                    }
                    CK(pack_frame(candidates, 0u, cp.row_count[rk], trow.data(), candidates?brow.data():nullptr, ref.data(), ref.size()));
                    uint32_t *frame = reinterpret_cast<uint32_t*>(wire.data() + cp.byte_offsets[rk]);
                    if (!cp.row_count[rk]) frame[0] = 0;
                    for (uint32_t i=0;i<cp.row_count[rk];++i) {
                        frame[size_t(i)*sw] = 0xDEAD0000u + i;
                        std::memcpy(frame + size_t(i)*sw + 1, &trow[size_t(i)*kTopTokens], kTopTokens*4);
                        if (candidates) std::memcpy(frame + size_t(i)*sw + 1 + kTopTokens, &brow[size_t(i)*kTopBlocks], kTopBlocks*4);
                    }
                    CK(stamp_frame_status(candidates, cp.row_count[rk], frame, cp.byte_lengths[rk]/4));
                    CK(std::memcmp(ref.data(), frame, cp.byte_lengths[rk]) == 0);
                    cursor += cp.byte_lengths[rk];
                }
                uint32_t exp_chunk = 0;
                for (uint32_t rk=0;rk<kWorldSize;++rk) exp_chunk += cp.row_count[rk];
                CK(covered == exp_chunk);
                all_covered += covered;
                CK(cp.total_bytes == cursor);
                for (uint32_t me = 0; me < kWorldSize; ++me) {
                    PeerOut peers[2]{}; std::vector<uint32_t> p0t(per_rank_cap(candidates)*kTopTokens,0xAAAA), p1t(p0t.size(),0xBBBB), p0b(per_rank_cap(candidates)*kTopBlocks,0xCCCC), p1b(p0b.size(),0xDDDD);
                    for (unsigned p=0;p<2;++p) { peers[p].tokens = p ? p1t.data() : p0t.data(); peers[p].blocks = candidates ? (p ? p1b.data() : p0b.data()) : nullptr; }
                    uint32_t g = validate_chunk_frames(candidates, me, len.data(), cp, wire.data(), kDefaultWireCapBytes, peers);
                    if (g) std::fprintf(stderr, "DBG cand=%d R=%u c=%u me=%u g=0x%x counts=%u,%u,%u\n", int(candidates), R, c, me, g, cp.row_count[0], cp.row_count[1], cp.row_count[2]);
                    CK(g == 0);
                    unsigned pi = 0;
                    for (uint32_t rk = 0; rk < kWorldSize; ++rk) {
                        if (rk == me) continue;
                        auto &dst = peers[pi++];
                        CK(dst.rank == rk && dst.row_lo == cp.row_lo[rk] && dst.row_count == cp.row_count[rk]);
                        for (uint32_t i=0;i<dst.row_count;++i) {
                            uint32_t r = cp.row_lo[rk]+i;
                            CK(std::memcmp(dst.tokens + size_t(i)*kTopTokens, &tok[size_t(r)*kTopTokens], kTopTokens*4) == 0);
                            if (candidates) CK(std::memcmp(dst.blocks + size_t(i)*kTopBlocks, &blk[size_t(r)*kTopBlocks], kTopBlocks*4) == 0);
                        }
                    }
                    if (cp.row_count[me] == 0) continue;
                    for (int kind = 0; kind < 3; ++kind) {
                        if (kind == 2 && !candidates) continue;
                        auto bad = wire;
                        uint32_t *lf = reinterpret_cast<uint32_t*>(bad.data() + cp.byte_offsets[me]);
                        uint32_t ridx = cp.row_count[me] - 1;
                        uint32_t grow = cp.row_lo[me] + ridx;
                        if (kind == 0) lf[size_t(ridx)*sw] = kStatusNonfinite;
                        if (kind == 1) { uint32_t *t = lf + size_t(ridx)*sw + 1; if (len[grow] >= 2) t[1] = t[0]; else { t[0] = 0; t[1] = 0; } }
                        if (kind == 2) { uint32_t *b = lf + size_t(ridx)*sw + 1 + kTopTokens; uint32_t nb=(len[grow]+7)/8; if(nb>=2){b[1]=b[0];} else { b[0]=kTopBlocks; } }
                        uint32_t gg = validate_chunk_frames(candidates, me, len.data(), cp, bad.data(), kDefaultWireCapBytes, peers);
                        if (kind == 0) CK(gg == kStatusNonfinite); else CK(gg & kStatusProtocol);
                    }
                    { // bad length > kMaxContext on corrupt row; peers untouched
                        auto badlen = len; badlen[cp.row_lo[me]] = kMaxContext + 1;
                        std::vector<uint32_t> s0(p0t.size(),0xA1), s1(p1t.size(),0xB2);
                        PeerOut pp[2]{}; for (unsigned p=0;p<2;++p){pp[p].tokens=p?s1.data():s0.data(); pp[p].blocks=candidates?(p?p1b.data():p0b.data()):nullptr;}
                        uint32_t gg = validate_chunk_frames(candidates, me, badlen.data(), cp, wire.data(), kDefaultWireCapBytes, pp);
                        CK(gg & kStatusProtocol);
                        CK(std::all_of(s0.begin(),s0.end(),[](uint32_t x){return x==0xA1;}) && std::all_of(s1.begin(),s1.end(),[](uint32_t x){return x==0xB2;}));
                    }
                }
            }
            CK(all_covered == R);
        }
    }
    {
        ChunkPlan cp{}; CK(!build_chunk_plan(0,true,0,kDefaultWireCapBytes,cp));
        CK(!build_chunk_plan(4,true,99,kDefaultWireCapBytes,cp));
        std::vector<uint32_t> wire(kDefaultWireCapBytes/4,0);
        uint32_t lens[4]={0,0,0,0};
        PeerOut pp[2]{};
        CK(validate_chunk_frames(false,0,nullptr,cp,reinterpret_cast<uint8_t*>(wire.data()),kDefaultWireCapBytes,pp) == kStatusProtocol);
        CK(validate_chunk_frames(false,0,lens,cp,nullptr,kDefaultWireCapBytes,pp) == kStatusProtocol);
        CK(validate_chunk_frames(false,3,lens,cp,reinterpret_cast<uint8_t*>(wire.data()),kDefaultWireCapBytes,pp) == kStatusProtocol);
        CK(build_chunk_plan(4,true,0,kDefaultWireCapBytes,cp));
        cp.byte_lengths[1] += 4;
        CK(validate_chunk_frames(true,0,lens,cp,reinterpret_cast<uint8_t*>(wire.data()),kDefaultWireCapBytes,pp) == kStatusProtocol);
        CK(build_chunk_plan(4,true,0,kDefaultWireCapBytes,cp));
        cp.byte_offsets[2] = 1;
        CK(validate_chunk_frames(true,0,lens,cp,reinterpret_cast<uint8_t*>(wire.data()),kDefaultWireCapBytes,pp) == kStatusProtocol);
        CK(build_chunk_plan(4,true,0,kDefaultWireCapBytes,cp));
        cp.row_hi[0] += 1;
        CK(validate_chunk_frames(true,0,lens,cp,reinterpret_cast<uint8_t*>(wire.data()),kDefaultWireCapBytes,pp) == kStatusProtocol);
        CK(build_chunk_plan(4,true,0,kDefaultWireCapBytes,cp));
        auto bad = wire; uint32_t *f = reinterpret_cast<uint32_t*>(bad.data());
        f[0] = 0x10;
        CK(validate_chunk_frames(true,0,lens,cp,reinterpret_cast<uint8_t*>(bad.data()),kDefaultWireCapBytes,pp) & kStatusProtocol);
        // tiny wire caps
        CK(per_rank_cap(false, 100) == 0 && chunk_count(4,false,100) == 0);
        CK(per_rank_cap(false, 3*stride_bytes(false)) == 1 && chunk_count(4,false,3*stride_bytes(false)) == 2);
        // empty rank frame nonzero status propagates
        CK(build_chunk_plan(1,false,0,kDefaultWireCapBytes,cp));
        std::vector<uint32_t> w2(kDefaultWireCapBytes/4,0), emptytok(kTopTokens,kPad);
        CK(pack_frame(false,0,1,emptytok.data(),nullptr,w2.data(),cp.byte_lengths[0]/4));
        w2[cp.byte_offsets[2]/4] = kStatusBadPage;
        uint32_t l1[1] = {0};
        CK(validate_chunk_frames(false,0,l1,cp,reinterpret_cast<uint8_t*>(w2.data()),kDefaultWireCapBytes,pp) == kStatusBadPage);
    }
    // dead multi-chunk staging (8192 rows half stride => 2 chunks)
    {
        const uint32_t R = 8192;
        CK(chunk_count(R,false) == 2 && chunk_count(R,true) == 9);
        std::vector<uint32_t> len(R), blk(size_t(R)*kTopBlocks), one(kTopBlocks);
        for (uint32_t r=0;r<R;++r) { len[r] = (r%13==0)?0u:1u+((r*17u)%4096u)*8u; fill_valid_blocks(one,len[r]); std::memcpy(&blk[size_t(r)*kTopBlocks],one.data(),kTopBlocks*4); }
        for (uint32_t c=0;c<2;++c) {
            ChunkPlan cp{}; CK(build_chunk_plan(R,false,c,kDefaultWireCapBytes,cp));
            uint32_t expect[3] = {c?1028u:1703u, c?1028u:1703u, c?1027u:1703u};
            for (uint32_t rk=0;rk<kWorldSize;++rk) {
                CK(cp.row_count[rk] == expect[rk]);
                CK(cp.row_lo[rk] == boundary(R,rk) + (c?1703u:0u));
            }
        }
        for (uint32_t rk=0;rk<kWorldSize;++rk) {
            for (int target_kind=0;target_kind<3;++target_kind) {
                uint32_t status=0;
                for (uint32_t c=0;c<2 && !status;++c) {
                    ChunkPlan cp{}; CK(build_chunk_plan(R,false,c,kDefaultWireCapBytes,cp));
                    const uint32_t my = cp.row_count[rk];
                    std::vector<uint32_t> stage(size_t(kBlockStageRows)*kTopBlocks);
                    for (uint32_t done=0; done<my && !status;) {
                        uint32_t m = std::min(kBlockStageRows, my-done);
                        CK(size_t(m)*kTopBlocks <= kPeerSlotWords);
                        std::memcpy(stage.data(), &blk[size_t(cp.row_lo[rk]+done)*kTopBlocks], size_t(m)*kTopBlocks*4);
                        if (target_kind && c==1 && done>0) {
                            uint32_t i = (target_kind==1)? 0 : m-1;
                            stage[size_t(i)*kTopBlocks] = kTopBlocks;
                        }
                        for (uint32_t i=0;i<m && !status;++i)
                            if (!validate_block_list(stage.data()+size_t(i)*kTopBlocks, len[cp.row_lo[rk]+done+i])) status |= kStatusProtocol;
                        done += m;
                    }
                }
                CK(target_kind==0 ? status==0 : status==kStatusProtocol);
            }
            uint32_t st=0; for (uint32_t r=boundary(R,rk);r<boundary(R,rk+1);++r) if(!validate_block_list(&blk[size_t(r)*kTopBlocks],len[r])) st|=kStatusProtocol;
            CK(st==0);
        }
    }
    // validate_block_list adversarial
    {
        std::vector<uint32_t> b;
        for (uint32_t len : {0u,1u,7u,8u,9u,16384u,16385u,20000u,1048576u/8}) {
            fill_valid_blocks(b,len); CK(validate_block_list(b.data(),len));
            auto bad=b; uint32_t nb=(len+7u)/8u;
            if (!len) { bad[kTopBlocks-1]=0; CK(!validate_block_list(bad.data(),len)); }
            else {
                bad[0]=nb; CK(!validate_block_list(bad.data(),len));
                bad=b; bad[kTopBlocks-1]=kPad-1; CK(!validate_block_list(bad.data(),len));
                bad=b; if (nb>1) { bad[1]=0; CK(!validate_block_list(bad.data(),len)); }
                bad=b; if (nb<kTopBlocks) { bad[nb]=0; CK(!validate_block_list(bad.data(),len)); }
                bad=b;
                if (nb <= kTopBlocks) bad[nb-1] = (nb - 1 == (len-1)/8) ? (nb >= 2 ? nb - 2 : 1) : bad[nb-1];
                else bad[kTopBlocks-1] = kTopBlocks - 1;
                CK(!validate_block_list(bad.data(),len));
            }
        }
    }
    // stamp/pack equivalence and error padding
    {
        for (bool cand : {false,true}) for (uint32_t rows : {0u,1u,4u,17u,341u}) {
            size_t sw = stride_words(cand), n = std::max<size_t>(1, size_t(rows)*sw);
            std::vector<uint32_t> toks(size_t(rows)*kTopTokens), blks(size_t(rows)*kTopBlocks), packed(n,0), stamped(n,0x77777777u);
            for (size_t i=0;i<toks.size();++i) toks[i]=uint32_t(i*3);
            for (size_t i=0;i<blks.size();++i) blks[i]=uint32_t(i*5);
            CK(pack_frame(cand,0,rows,toks.data(),cand?blks.data():nullptr,packed.data(),packed.size()));
            for (uint32_t i=0;i<rows;++i) {
                std::memcpy(&stamped[size_t(i)*sw+1], &toks[size_t(i)*kTopTokens], kTopTokens*4);
                if (cand) std::memcpy(&stamped[size_t(i)*sw+1+kTopTokens], &blks[size_t(i)*kTopBlocks], kTopBlocks*4);
            }
            CK(stamp_frame_status(cand,rows,stamped.data(),stamped.size()));
            CK(stamped == packed);
            std::vector<uint32_t> statusframe(n, 0x77777777u);
            CK(pack_frame(cand,kStatusProtocol,rows,nullptr,nullptr,statusframe.data(),statusframe.size()));
            if (rows) for (uint32_t i=0;i<rows;++i) CK(statusframe[size_t(i)*sw]==kStatusProtocol);
            else CK(statusframe[0]==kStatusProtocol);
            CK(!stamp_frame_status(cand,rows,stamped.data(), rows? size_t(rows)*sw-1 : 0));
            CK(!stamp_frame_status(cand,rows,nullptr,n));
            CK(!stamp_frame_status(cand,0,&packed[0],0));
        }
    }
    std::printf("INDEP_DIST PASS checks=%d\n", checks);
    return 0;
}
