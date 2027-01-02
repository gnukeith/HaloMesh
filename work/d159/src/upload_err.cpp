// CPU boundary test. The companion runner includes the actual solo dispatch,
// query functions, option parser and selection sizing without linking a device.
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
constexpr U rows = 2048, start = 65536, slot = 2, poison = 0xbad0bad0;
constexpr U T = 512, B = 2048;
static_assert(kIndexTopK == T && kCandidateBlocks == B);

void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

// These resources are never created by a host-only index invocation.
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

enum class Fault { clean, token, block, mask, stale, omit_token, omit_block, dead };
struct Trial {
    Engine e;
    SeqState seq;
    U error = 0, layer = 0, base = 0, rounds = 0, scored = 0, uploads = 0, hits = 0;
    Fault fault;
    bool distributed = false, status_frame = false;
    std::vector<std::function<void()>> pending;
    std::vector<U> tokens, blocks, lengths, positions, table, tmp_table, wire, queries;
    std::vector<float> weights, scratch;
    std::array<U,T> previous{};
    bool saved = false;
    const uint8_t *mask = nullptr;
    U mask_first = 0, mask_rows = 0;
    void check_mask();

    Trial(const char *setting, U rank, Fault f) : fault(f),
        tokens((2*rows+1)*T,poison), blocks((2*rows+1)*B,poison),
        lengths(rows), positions(2*rows), table((slot+1)*kPageTableStride,poison),
        tmp_table(rows*576), wire(kGatherBytes/4,poison), queries(rows*32*68/4),
        weights(rows*32), scratch((21<<20)/4) {
        check((setting ? setenv("HALOMESH_DIST_INDEX", setting, 1) :
                         unsetenv("HALOMESH_DIST_INDEX")) == 0, "environment");
        check(!e.dist_index && runtime_options(e), "option parser");
        e.cfg.world_size = 3;
        e.cfg.rank = rank;
        e.plan.slots.resize(1);
        auto &s = e.plan.slots.front();
        s.kind = 1;
        s.pos = start;
        s.token_count = 2*rows;
        s.total_prompt_tokens = start + 2*rows;
        s.late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        e.plan.rows.resize(2*rows);
        for (U i = 0; i < 2*rows; ++i) e.plan.rows[i].abs_pos = positions[i] = start+i;
        e.slot_seq.resize(kMaxSeqSlots);
        e.slot_seq[slot] = &seq;
        e.kv_page_slot_count = 576;
        for (U i = 0; i < e.kv_page_slot_count; ++i) {
            seq.pages.push_back(575-i);
            table[slot*kPageTableStride+i] = seq.pages.back();
        }
        e.page_table_dev = table.data();
        e.seq_page_table_tmp = tmp_table.data();
        e.row_pos_dev = positions.data();
        e.index_lengths = lengths.data();
        e.index_q_packed = queries.data();
        e.index_weights = weights.data();
        e.topk_pos = tokens.data();
        e.cand_ids = blocks.data();
        e.tmp_f32 = scratch.data();
        e.tmp_f32_bytes = scratch.size()*4;
        e.device_error = &error;
        e.stream = this;
        if (e.dist_index) {
            e.gather_buf = reinterpret_cast<uint8_t *>(wire.data());
            e.dist_idx_buf.resize(dist_idx::kHostScratchWords);
        }
    }
    bool full() const { return layer == 20 && base == rows; }
    U n() const { return (start+base+rows)/(layer == 2 ? 2 : 1); }
    // 2048 rows split 683/683/682. Rank 2 sends a status-only third full frame.
    U lo(U rank) const { return rank*682 + std::min(rank,2u); }
    U local(U rank) const { return lo(rank+1)-lo(rank); }
    U token(U r, U i) const {
        return layer == 24 ? 8*(r+2*i) : r + 2*i + layer;
    }
    U block(U r, U i) const { return i+1 == B ? (start+r)/8 : r + 2*i; }
    void run(U l, U first, bool enabled, const YocoPlan &yoco);
};
Trial *trial;

void hmrt::ops::fill_index_lengths(const U *pos, U cr, U count, U *out) {
    for (U i=0; i<count; ++i) out[i] = (pos[i]+1)/cr;
}
void hmrt::ops::fill_identity_topk(const U *, U, U, U *, U *) { check(false,"identity"); }
void hmrt::ops::multi_tables(Engine &, const AttentionBatch *, U, U, U, bool, bool) {
    check(false,"batched");
}
void hmrt::ops::table_fill_rows(U *dst, const U *src, U m, U stride, U used) {
    check(src == trial->table.data()+slot*kPageTableStride && stride == used &&
          size_t(m)*stride <= trial->tmp_table.size(), "replicated extent");
    for (U i=0; i<m; ++i) std::copy_n(src,used,dst+i*stride);
}

// The next scoring call reuses the previous mask's scratch. Read every
// byte after the selector has returned and before its storage is recycled.
void Trial::check_mask() {
    if (!mask) return;
    const U width = (n()+7)/8;
    for (U i=0; i<mask_rows; ++i) {
        const U r = mask_first+i;
        const U newest = ((start+r+1)/2-1)/8;
        for (U j=0; j<width; ++j) {
            const bool selected = j == newest || (j < 2*(B-1) && j%2 == r%2);
            check(mask[i*width+j] == selected, "mask");
        }
    }
    mask = nullptr;
}

hm_status_t score(hm_index p, bool shared) {
    auto &t = *trial;
    const U first = t.scored + (t.distributed ? t.lo(t.e.cfg.rank) : 0);
    check(p.m && first+p.m <= rows && p.n == t.n() && p.lengths == t.lengths.data()+first &&
          p.weights == t.weights.data()+first*32 &&
          p.q == reinterpret_cast<uint8_t *>(t.queries.data())+first*32*68, "query slice");
    t.check_mask();
    check(shared == (shared_entry && t.layer != 24), "shared routing");
    const U stride = (start+t.base+rows)/128;
    check(p.pages.table_stride == stride &&
          p.pages.table == (shared ? t.table.data()+slot*kPageTableStride : t.tmp_table.data()) &&
          p.pages.source == (t.layer == 2 ? HM_SOURCE_2 : HM_SOURCE_20), "page descriptor");
    for (U i=0; i<p.m; ++i) {
        const U r = t.base+first+i;
        check(p.lengths[i] == (start+r+1)/(t.layer == 2 ? 2 : 1), "length");
        check(std::equal(t.seq.pages.begin(),t.seq.pages.begin()+stride,
                         p.pages.table+(shared ? 0 : i*stride)), "page values");
        if (t.layer == 24) {
            check(!shared && p.candidate_ids == t.blocks.data()+(t.base+first)*B, "compact input");
            for (U j=0; j<B; ++j)
                check(p.candidate_ids[i*B+j] == t.block(r,j), "compact block");
        } else check(!p.candidate_ids, "dense input");
    }
    return HM_OK;
}
// The dense producer publishes one maxima extent and the dense selector must
// read exactly that pointer, that extent and those words. A producer handed a
// shifted pointer leaves the selector a stale leading word and shifted peaks.
static U *producer_maxima = nullptr;
static U producer_words = 0;
static U peak(U r, U j) { return 0x9e3779b9u*(r+1u) + j; }

static hm_status_t produce(hm_index p, U *maxima) {
    auto &t = *trial;
    const U width = (p.n+7)/8, words = p.m*width;
    const U *lo = reinterpret_cast<const U *>(t.scratch.data());
    check(maxima && !producer_maxima && maxima >= lo &&
          maxima + words <= lo + t.scratch.size(), "producer maxima bounds");
    producer_maxima = maxima;
    producer_words = words;
    const U first = t.scored + (t.distributed ? t.lo(t.e.cfg.rank) : 0);
    for (U i=0; i<p.m; ++i)
        for (U j=0; j<width; ++j) maxima[i*width+j] = peak(t.base+first+i,j);
    return HM_OK;
}

hm_status_t hm_index_iu8(hm_context, hm_index p) { return score(p,false); }
hm_status_t hm_index_iu8_with_maxima(hm_context, hm_index p, U *maxima) {
    const hm_status_t st = score(p,false);
    return st == HM_OK ? produce(p,maxima) : st;
}
extern "C" hm_status_t hm_index_iu8_shared_with_maxima(hm_context, hm_index p, U *maxima) {
    const hm_status_t st = score(p,true);
    return st == HM_OK ? produce(p,maxima) : st;
}

hm_status_t hm_select_tiled_with_maxima(hm_context, hm_selection p, const U *maxima) {
    auto &t = *trial;
    const U first = t.scored + (t.distributed ? t.lo(t.e.cfg.rank) : 0);
    const U offset = t.base+first, width = (p.n+7)/8;
    auto *out = reinterpret_cast<U *>(p.positions);
    check(out == t.tokens.data()+offset*T && p.m && first+p.m <= rows &&
          p.lengths == t.lengths.data()+first && p.n == t.n(), "selection slice");
    check(p.block_ids == (t.layer == 20 ? t.blocks.data()+offset*B : nullptr) &&
          p.candidate_ids == (t.layer == 24 ? t.blocks.data()+offset*B : nullptr), "block routing");
    if (t.layer == 2) {
        check(maxima == reinterpret_cast<U *>(t.scratch.data()) &&
              p.blocks == reinterpret_cast<const uint8_t *>(maxima+p.m*width), "mask routing");
    } else check(!p.blocks, "unexpected mask");
    if (maxima) {
        const U *lo = reinterpret_cast<const U *>(t.scratch.data());
        check(producer_maxima && maxima == producer_maxima && p.m*width == producer_words &&
              maxima >= lo && maxima + producer_words <= lo + t.scratch.size(),
              "maxima handoff");
        for (U i=0; i<p.m; ++i)
            for (U j=0; j<width; ++j)
                check(maxima[i*width+j] == peak(offset+i,j), "maxima contents");
    } else check(!producer_maxima, "maxima handoff");
    producer_maxima = nullptr;
    for (U i=0; i<p.m; ++i) {
        const U r = offset+i;
        for (U j=0; j<T; ++j)
            out[i*T+j] = p.candidate_ids ? p.candidate_ids[i*B+j]*8 : t.token(r,j);
        if (p.block_ids)
            for (U j=0; j<B; ++j) p.block_ids[i*B+j] = t.block(r,j);
        if (p.blocks) {
            auto mask = p.blocks+i*width;
            std::fill_n(mask,width,0);
            for (U j=0; j<B-1; ++j) mask[(r%2)+2*j] = 1;
            mask[(p.lengths[i]-1)/8] = 1;
        }
    }
    // A dead chunk keeps its blocks off the wire, so corrupt the last block of
    // the last owned row: that row is in the second staged slice on every rank
    // and no peer can validate it.
    if (!t.hits && p.block_ids && t.fault == Fault::dead && t.distributed &&
        t.layer == 20 && !t.base && first + p.m == t.lo(t.e.cfg.rank+1)) {
        p.block_ids[p.m*B-1] = poison;
        ++t.hits;
    }
    if (!t.hits && p.blocks && t.fault == Fault::mask) {
        p.blocks[p.m*width-1] ^= 1;
        ++t.hits;
    }
    if (!t.distributed && !t.hits && t.full()) {
        if (t.fault == Fault::token) { ++out[T-2]; ++t.hits; }
        if (t.fault == Fault::block) { ++p.block_ids[B-2]; ++t.hits; }
    }
    t.mask = p.blocks;
    t.mask_first = offset;
    t.mask_rows = p.m;
    t.scored += p.m;
    return HM_OK;
}
hm_status_t hm_select_tiled(hm_context ctx, hm_selection p) {
    return hm_select_tiled_with_maxima(ctx,p,nullptr);
}

// Do not snapshot the host source at submission. An early reuse of either
// staging slot must be visible to the simulated copy on stream completion.
static bool g_fail_sync=false, g_fail_2d=false, g_fail_h2d_tok=false, g_fail_h2d_blk=false, g_fail_d2h_big=false, g_fail_dev_err=false;
int hipStreamSynchronize(hipStream_t stream) {
    check(stream == trial,"stream");
    if (g_fail_sync) return 1;
    for (auto &copy : trial->pending) copy();
    trial->pending.clear();
    return hipSuccess;
}
int hipMemcpy2DAsync(void *dst, size_t pitch, const void *src, size_t step, size_t width,
                     size_t height, Kind kind, hipStream_t stream) {
    auto &t = *trial;
    if (g_fail_2d) return 1;
    check(stream == trial && kind == hipMemcpyDeviceToDevice && height &&
          pitch == 4*(1+T+(t.full()?B:0)) && width == step &&
          (width == 4*T || (t.full() && width == 4*B)), "frame scatter");
    t.pending.push_back([=] {
        for (size_t i=0; i<height; ++i)
            std::memcpy(static_cast<uint8_t *>(dst)+i*pitch,
                        static_cast<const uint8_t *>(src)+i*step,width);
    });
    return hipSuccess;
}

int hipMemcpyAsync(void *dst, const void *src, size_t bytes, Kind kind, hipStream_t stream) {
    auto &t = *trial;
    check(stream == trial && bytes && kind != hipMemcpyDeviceToDevice, "copy");
    if (kind == hipMemcpyDeviceToHost && bytes == 4 && g_fail_dev_err) return 1;
    if (kind == hipMemcpyDeviceToHost && bytes > 1024 && g_fail_d2h_big) return 1;
    if (kind == hipMemcpyHostToDevice) {
        const auto addr = reinterpret_cast<uintptr_t>(dst);
        const bool tok = addr >= reinterpret_cast<uintptr_t>(t.tokens.data()) && addr < reinterpret_cast<uintptr_t>(t.tokens.data()+t.tokens.size());
        if (tok && g_fail_h2d_tok) return 1;
        if (!tok && g_fail_h2d_blk) return 1;
    }
    t.pending.push_back([=,&t] {
        if (kind == hipMemcpyHostToDevice) {
            ++t.uploads;
            const auto addr = reinterpret_cast<uintptr_t>(dst);
            const bool tok = addr >= reinterpret_cast<uintptr_t>(t.tokens.data()) &&
                             addr < reinterpret_cast<uintptr_t>(t.tokens.data()+t.tokens.size());
            if (tok && t.layer == 20 && !t.base && !t.saved) {
                std::memcpy(t.previous.data(),src,T*4);
                t.saved = true;
            }
            if (t.full() && !t.hits) {
                auto *out = static_cast<U *>(dst);
                if (tok && t.fault == Fault::stale) {
                    check(t.saved && std::memcmp(t.previous.data(),src,T*4), "stale source");
                    std::memcpy(dst,src,bytes);
                    std::memcpy(dst,t.previous.data(),T*4);
                    ++t.hits;
                    return;
                }
                if ((tok && t.fault == Fault::omit_token) || (!tok && t.fault == Fault::omit_block)) {
                    ++t.hits;
                    return;
                }
                if ((tok && t.fault == Fault::token) || (!tok && t.fault == Fault::block)) {
                    std::memcpy(dst,src,bytes);
                    ++out[bytes/4-2];
                    ++t.hits;
                    return;
                }
            }
        }
        std::memcpy(dst,src,bytes);
    });
    return hipSuccess;
}

hm_engine_status_t hmrt::allgather_index_chunk(Engine &e, const size_t *offsets,
                                               const size_t *bytes, uint8_t *wire) {
    auto &t = *trial;
    check(t.distributed && t.pending.empty() && wire == e.gather_buf, "publication");
    const U cap = t.full() ? 341 : 1703;
    const U skip = t.rounds++ * cap;
    size_t cursor = 0;
    for (U rank=0; rank<3; ++rank) {
        const U count = std::min(cap,t.local(rank)-std::min(skip,t.local(rank)));
        const U stride = 1+T+(t.full() ? B : 0);
        const U words = count ? count*stride : 1;
        check(offsets[rank] == cursor*4 && bytes[rank] == words*4 &&
              cursor+words <= t.wire.size(), "frame extent");
        auto put = [&](U value) {
            if (rank == e.cfg.rank) {
                // A nonzero status pads the whole frame: one status word per row
                // and pad everywhere else, with no ID payload left readable.
                if (t.status_frame)
                    value = (cursor - offsets[rank]/4) % stride ? dist_idx::kPad
                                                               : dist_idx::kStatusProtocol;
                check(t.wire[cursor] == value,
                      t.status_frame ? "status or padding" : "local frame");
            } else t.wire[cursor] = value;
            ++cursor;
        };
        if (!count) put(0);
        for (U i=0; i<count; ++i) {
            const U r = t.base+t.lo(rank)+skip+i;
            put(0);
            for (U j=0; j<T; ++j) put(t.token(r,j));
            if (t.full()) for (U j=0; j<B; ++j) put(t.block(r,j));
        }
    }
    return HM_ENGINE_OK;
}

void Trial::run(U l, U first, bool enabled, const YocoPlan &yoco) {
    layer = l;
    base = first;
    scored = rounds = uploads = 0;
    distributed = enabled && l != 24;
    const Run whole{0,0,2*rows,start,slot};
    TargetBatch batch(e,{&whole,1},base,rows);
    check(solo_index(e,l,batch,yoco) == HM_ENGINE_OK, "caller status");
    hipStreamSynchronize(this);
    check_mask();
    check(!error && !e.fabric_fatal && scored == (distributed ? local(e.cfg.rank) : rows),
          "selection count");
    check(rounds == (distributed ? (full() ? 3u : 1u) : 0u), "round count");
    const U expected_uploads = full() ? (e.cfg.rank == 2 ? 12 : 10) : 2;
    check(uploads == (distributed ? expected_uploads : 0u), "peer count");
    for (U r=0; r<=2*rows; ++r) {
        const bool current = r >= base && r < base+rows;
        const bool owned = r >= lo(e.cfg.rank) && r < lo(e.cfg.rank+1);
        const bool prior = base && r < rows;
        for (U j=0; j<T; ++j) {
            const U want = current ? token(r,j) : prior ? r+2*j+20 : poison;
            check(tokens[r*T+j] == want, "token");
        }
        const bool written = (prior && (!enabled || owned)) ||
            (current && l != 2 && (base || !enabled || owned));
        for (U j=0; j<B; ++j)
            check(blocks[r*B+j] == (written ? block(r,j) : poison), "block");
    }
}

void exercise(const char *setting, U rank, Fault fault, const char *expected) {
    Trial t(setting,rank,fault);
    trial = &t;
    const bool enabled = setting && *setting == '1';
    check(t.e.dist_index == enabled,"default or override");
    const Run whole{0,0,2*rows,start,slot};
    const auto yoco = cold_plan(t.e,{&whole,1});
    auto spans = yoco.spans(24,0,2*rows);
    check(yoco.active() && spans.size() == 2 && spans.parts[0].kv_only &&
          spans.parts[1].first == rows && spans.parts[1].count == rows &&
          !spans.parts[1].kv_only,"compact cone");
    try {
        t.run(2,0,enabled,yoco);
        t.run(20,0,enabled,yoco);
        t.run(20,rows,enabled,yoco);
        t.run(24,spans.parts[1].first,enabled,yoco);
    } catch (const std::runtime_error &failure) {
        if (!expected || t.hits != 1 || std::strcmp(failure.what(),expected)) throw;
        constexpr const char *names[]{"clean","token","block","mask","stale","omit_token","omit_block","dead"};
        std::printf("mode=%s fault=%s reached=%u rejected=%s\n",
                    setting ? setting : "unset",names[int(fault)],t.hits,expected);
        return;
    }
    check(!expected && !t.hits,"fault survived or was not reached");
}

// The dead chunk's blocks never reach the wire, so a bad last block on the last
// owned row survives only through the folded frame status word.
void exercise_dead(U rank) {
    constexpr U stage_rows = 426; // dist_idx::kBlockStageRows
    Trial t("1",rank,Fault::dead);
    trial = &t;
    const Run whole{0,0,2*rows,start,slot};
    const auto yoco = cold_plan(t.e,{&whole,1});
    check(t.e.dist_index && t.local(rank) > stage_rows, "second staged slice");
    t.distributed = true;
    t.layer = 20;
    t.status_frame = true;
    TargetBatch batch(t.e,{&whole,1},0,rows);
    check(solo_index(t.e,20,batch,yoco) == HM_ENGINE_E_HIP, "dead status");
    hipStreamSynchronize(&t);
    check(t.hits == 1, "dead fault reached");
    check(t.uploads == 0, "dead peer uploads");
    check(t.rounds == 1, "dead rounds");
    check(!t.error && t.e.fabric_fatal, "dead fatal");
    std::printf("dead rank=%u rejected\n",rank);
}

// With DualPipe bound the second half belongs to lane B and production passes
// second=false there. The dist path must match the serial second half exactly.
void exercise_lane() {
    PipeState pipe;
    Trial t("1",1,Fault::clean);
    trial = &t;
    t.e.pipe = &pipe;
    const Run whole{0,0,2*rows,start,slot};
    const auto yoco = cold_plan(t.e,{&whole,1});
    t.run(20,0,true,yoco);
    t.run(20,rows,true,yoco);
    std::printf("lane second-half ok\n");
}


static void error_controls() {
    const Run whole{0,0,2*rows,start,slot};
    // 2D scatter failure before round loop
    {
        Trial t("1",1,Fault::clean); trial=&t;
        t.layer=20; t.base=0; t.scored=0; t.distributed=true;
        auto yoco=cold_plan(t.e,{&whole,1});
        TargetBatch b(t.e,{&whole,1},0,rows);
        g_fail_2d=true;
        auto st=solo_index(t.e,20,b,yoco);
        g_fail_2d=false;
        check(st==HM_ENGINE_E_HIP && t.e.fabric_fatal && t.uploads==0 && t.rounds==0, "2d submit error");
        std::printf("upload-error 2d-submit -> HIP fatal\n");
    }
    // publication fence failure after round0 scatter
    {
        Trial t("1",1,Fault::clean); trial=&t;
        t.layer=20; t.base=0; t.scored=0; t.distributed=true;
        auto yoco=cold_plan(t.e,{&whole,1});
        TargetBatch b(t.e,{&whole,1},0,rows);
        g_fail_sync=true;
        auto st=solo_index(t.e,20,b,yoco);
        g_fail_sync=false;
        check(st==HM_ENGINE_E_HIP && t.e.fabric_fatal && t.uploads==0 && t.rounds==0, "sync fence error");
        std::printf("upload-error sync-fence -> HIP fatal\n");
    }
    // sticky device_error D2H read failure
    {
        Trial t("1",1,Fault::clean); trial=&t;
        t.layer=20; t.base=0; t.scored=0; t.distributed=true;
        auto yoco=cold_plan(t.e,{&whole,1});
        TargetBatch b(t.e,{&whole,1},0,rows);
        g_fail_dev_err=true;
        auto st=solo_index(t.e,20,b,yoco);
        g_fail_dev_err=false;
        check(st==HM_ENGINE_E_HIP && t.e.fabric_fatal && t.uploads==0 && t.rounds==0, "dev err read");
        std::printf("upload-error dev-error-read -> HIP fatal\n");
    }
    // dead chunk staging D2H copy failure (base 0 dead, 683 owned rows)
    {
        Trial t("1",1,Fault::clean); trial=&t;
        t.layer=20; t.base=0; t.scored=0; t.distributed=true;
        auto yoco=cold_plan(t.e,{&whole,1});
        TargetBatch b(t.e,{&whole,1},0,rows);
        g_fail_d2h_big=true;
        auto st=solo_index(t.e,20,b,yoco);
        g_fail_d2h_big=false;
        check(st==HM_ENGINE_E_HIP && t.e.fabric_fatal && t.uploads==0 && t.rounds==0, "dead stage copy error");
        std::printf("upload-error dead-stage-copy -> HIP fatal\n");
    }
    // live full wire peer token H2D failure
    {
        Trial t("1",1,Fault::clean); trial=&t;
        t.layer=20; t.base=rows; t.scored=0; t.distributed=true;
        auto yoco=cold_plan(t.e,{&whole,1});
        TargetBatch b(t.e,{&whole,1},rows,rows);
        g_fail_h2d_tok=true;
        auto st=solo_index(t.e,20,b,yoco);
        g_fail_h2d_tok=false;
        check(st==HM_ENGINE_E_HIP && t.e.fabric_fatal, "token upload error");
        std::printf("upload-error peer-token-h2d -> HIP fatal\n");
    }
    // live full wire peer block H2D failure
    {
        Trial t("1",1,Fault::clean); trial=&t;
        t.layer=20; t.base=rows; t.scored=0; t.distributed=true;
        auto yoco=cold_plan(t.e,{&whole,1});
        TargetBatch b(t.e,{&whole,1},rows,rows);
        g_fail_h2d_blk=true;
        auto st=solo_index(t.e,20,b,yoco);
        g_fail_h2d_blk=false;
        check(st==HM_ENGINE_E_HIP && t.e.fabric_fatal, "block upload error");
        std::printf("upload-error peer-block-h2d -> HIP fatal\n");
    }
}

int main() try {
    for (auto setting : {static_cast<const char *>(nullptr),"0","1"}) {
        for (U rank=0; rank<3; ++rank) exercise(setting,rank,Fault::clean,nullptr);
        exercise(setting,1,Fault::token,"token");
        exercise(setting,1,Fault::block,"block");
        exercise(setting,1,Fault::mask,"mask");
    }
    exercise("1",1,Fault::stale,"token");
    exercise("1",1,Fault::omit_token,"token");
    exercise("1",1,Fault::omit_block,"block");
    exercise("1",1,Fault::clean,nullptr);
    for (U rank=0; rank<3; ++rank) exercise_dead(rank);
    exercise_lane();
    error_controls();
    std::printf("PASS caller shared=%d controls=10 independent faults=12\n",shared_entry);
    return 0;
} catch (const std::runtime_error &failure) {
    std::fprintf(stderr, "FAIL caller %s\n",failure.what());
    return 1;
}
