// Run the prebuilt runtime_tests --fabric-parity on all three target ranks.
// No fake transport, file writes, network discovery, or production API hooks.
#include "runtime_internal.hpp"
#include "worker_config.hpp"

#include <hip/hip_runtime.h>
#include <stdexcept>

namespace {
using namespace hmrt;

void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}
void check(hm_engine_status_t st, const char *what) {
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr,"%s failed (%d)\n",what,int(st));
        throw std::runtime_error(what);
    }
}

struct Trace {
    std::vector<uint8_t> data;
    void record(const void *src, size_t bytes, bool device = true) {
        auto at = data.size();
        data.resize(at+bytes);
        if (device)
            require(hipMemcpy(data.data()+at,src,bytes,hipMemcpyDeviceToHost) == hipSuccess,
                    "device readback");
        else std::memcpy(data.data()+at,src,bytes);
    }
    void compare(const Trace &other, const char *label) const {
        require(data.size() == other.data.size(),"trace length");
        auto diff = std::mismatch(data.begin(),data.end(),other.data.begin());
        if (diff.first != data.end()) {
            std::fprintf(stderr,"%s differs at byte %zu (%u vs %u)\n",label,
                         size_t(diff.first-data.begin()),*diff.first,*diff.second);
            throw std::runtime_error(label);
        }
    }
};
struct Result {
    Trace logits, tokens, checkpoint, ring;
    void compare(const Result &b) const {
        logits.compare(b.logits,"FP32 vocabulary logits");
        tokens.compare(b.tokens,"generated tokens");
        checkpoint.compare(b.checkpoint,"prefix checkpoint");
        ring.compare(b.ring,"window, compressor and drafter state");
    }
};
struct Event {
    unsigned id, index, token = UINT32_MAX;
    unsigned count = 0, limit = 1;
    Trace *logits = nullptr;
    const float *local = nullptr;
    size_t bytes = 0;
    static int callback(void *ptr, const hm_token_event_t *ev) {
        auto &self = *static_cast<Event *>(ptr);
        if (ev->seq_id != self.id || ev->index != self.index+self.count || ev->slot_index != 0 ||
            ev->text || ev->text_len || self.count >= self.limit) return 1;
        // Read before the next draft proposal can reuse the head workspace.
        if (!self.count && self.logits) self.logits->record(self.local,self.bytes);
        ++self.count;
        self.token = ev->token_id;
        return 0;
    }
};

// Hold the normal fabric lock for the whole comparison. Every rank inspects
// its own output before the next step can reuse the projection buffer.
void step(hm_engine &e, hm_step_batch_t &batch, Event &event) {
    batch.abi_version = HM_ENGINE_ABI_VERSION;
    batch.world_size = HM_ENGINE_WORLD_SIZE;
    batch.step_id = e.last_step_id+1;
    batch.n_slots = 1;
    if (!e.cfg.rank) check(step_plan_build(e,batch,e.plan),"build");
    else {
        ops::set_ctx(e.stream,e.device_error);
        clear_device_error(e);
    }
    check(step_plan_broadcast(e,e.plan,!e.cfg.rank),"broadcast");
    require(e.plan.step_id == batch.step_id,"step ID");
    check(forward_execute(e,e.plan,Event::callback,&event),"forward");
    e.last_step_id = batch.step_id;
}

Result prefill(hm_engine &e, const std::vector<unsigned> &tokens, unsigned chunk,
               unsigned scope, unsigned id, unsigned resume, unsigned verify = 0) {
    if (!e.cfg.rank) {
        unsigned matched = 0;
        check(hm_engine_attach_prefix(&e,id,scope,tokens.data(),tokens.size(),&matched),"attach");
        require(matched == resume,"prefix match");
        // Seed all live drafter rows. A one-token limit suppresses new
        // proposals, leaving the target logits available for comparison.
        hm_runtime_sample_params_t sp{};
        sp.seq_id = id;
        sp.flags = sp.max_tokens = 1;
        check(hm_engine_set_seq_sampling(&e,&sp),"sampling");
    }
    Result result;
    Event first{id,0};
    for (unsigned pos = resume; pos < tokens.size();) {
        unsigned n = std::min(chunk,unsigned(tokens.size())-pos);
        auto batch = hm_step_batch_t{};
        batch.flags = kPrefillRing;
        batch.token_ring_count = n;
        auto &s = batch.slots[0];
        s.kind = 1;
        s.seq_id = id;
        s.pos = pos;
        s.flags = (pos == resume ? 2 : 0) | (pos+n == tokens.size() ? 5 : 0);
        s.token_count = n;
        s.late_flags = HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        s.total_prompt_tokens = tokens.size();
        if (!e.cfg.rank)
            check(hm_engine_stage_prefill_tokens(&e,0,tokens.data()+pos,n),"prefill ring");
        step(e,batch,first);
        pos += n;
    }
    auto *seq = seq_lookup(e,id,false);
    require(seq && seq->processed == tokens.size() && seq->emitted == 1,"prefill state");
    auto capture = [&](const Event &event) {
        auto picked = seq->history.at(seq->history.end-1);
        require(picked < kVocab && (e.cfg.rank || picked == event.token),"callback token");
        result.tokens.record(&picked,sizeof(picked),false);
        result.logits.record(e.index_logits,e.w.head_rows*sizeof(float));
        return picked;
    };
    auto anchor = capture(first);
    auto record_state = [&] {
        auto slot = size_t(seq->slot);
        result.ring.record(e.window_ring+slot*kSpecSnapWinBytes,kSpecSnapWinBytes);
        result.ring.record(e.comp_state+slot*12*kKVDim,kSpecSnapCompBytes);
        if (e.w.dfly) {
            result.ring.record(e.dfly_window+slot*kDflyWindowBytes/2,kDflyWindowBytes);
            result.ring.record(seq->dfly_prev_x_norm,kHidden*2);
            result.ring.record(seq->dfly_prev_topk,3*kIndexTopK*4);
        } else result.ring.record(e.mtp_ring+slot*kPrefixMtpBytes,kPrefixMtpBytes);
        result.ring.record(seq->eng_hist,sizeof(seq->eng_hist),false);
    };
    record_state();
    for (unsigned i = 0; i < kPrefixSlots; ++i) {
        const auto &cp = e.prefixes[i];
        if (cp.pages.empty() || cp.key.scope != scope) continue;
        result.checkpoint.record(cp.key.digest.data(),cp.key.digest.size(),false);
        result.checkpoint.record(cp.eng_hist,sizeof(cp.eng_hist),false);
        result.checkpoint.record(e.prefix_data(i),prefix_bytes(bool(e.w.dfly)));
    }
    require(!result.checkpoint.data.empty(),"missing prefix capture");
    if (!e.cfg.rank) {
        hm_runtime_sample_params_t sp{};
        sp.seq_id = id;
        sp.max_tokens = 1+std::max(1u,verify);
        sp.flags = verify != 0;
        check(hm_engine_set_seq_sampling(&e,&sp),"decode sampling");
        if (verify > 1) {
            unsigned drafts[16];
            require(verify <= std::size(drafts),"graph shape");
            for (unsigned i = 0; i+1 < verify; ++i) drafts[i] = 307+13*i;
            check(hm_engine_seed_drafts(&e,id,drafts,verify-1,HM_DRAFT_SOURCE_TEMPLATE),
                  "external verification draft");
        }
    }
    hm_step_batch_t decode{};
    decode.n_inline_tokens = 1;
    decode.inline_tokens[0] = anchor;
    decode.slots[0].seq_id = id;
    decode.slots[0].pos = tokens.size();
    decode.slots[0].flags = decode.slots[0].token_count = 1;
    Event next{id,1};
    if (verify) {
        next.limit = verify;
        next.logits = &result.logits;
        next.local = e.index_logits;
        next.bytes = size_t(verify)*e.w.head_rows*sizeof(float);
    }
    step(e,decode,next);
    if (verify) {
        require(e.plan.rows.size() == verify && e.plan.spec_verify == (verify > 1),"verification size");
        require(seq->emitted > 1 && seq->emitted <= 1+verify &&
                seq->processed == tokens.size()+seq->emitted-1,"committed rows");
        require(e.cfg.rank || seq->emitted == next.count+1,"callback count");
        for (unsigned i = 1; i < seq->emitted; ++i) {
            auto token = seq->history.at(tokens.size()+i);
            result.tokens.record(&token,sizeof(token),false);
        }
        result.tokens.record(&seq->pending_draft_count,sizeof(seq->pending_draft_count),false);
        result.tokens.record(seq->pending_drafts,sizeof(unsigned)*seq->pending_draft_count,false);
        record_state();
    } else {
        require(seq->emitted == 2,"decode state");
        capture(next);
    }
    hm_step_batch_t cancel{};
    cancel.slots[0].seq_id = id;
    cancel.slots[0].kind = 3;
    step(e,cancel,next);
    require(!seq_lookup(e,id,false),"cancel");
    return result;
}

// Check fresh and replayed graphs against eager verification. Vary the
// landing slot and the parity of the first compressed pair between launches.
void compare_graphs(hm_engine &e, std::vector<unsigned> prompt, unsigned scope, unsigned &id) {
    auto limit = e.suffix_limit;
    e.suffix_limit = std::max(15u,limit);
    for (unsigned pos : {257u,258u}) {
        prompt.resize(pos,53);
        for (unsigned rows : kDecodeRows) {
            e.hip_graphs = false;
            auto reference = prefill(e,prompt,4096,scope,++id,256,rows);
            e.hip_graphs = true;
            for (unsigned trial = 0; trial < 3; ++trial)
                reference.compare(prefill(e,prompt,4096,scope,++id,256,rows));
            auto shape = decode_shape(rows,pos);
            require((e.hip_graphs && e.ffn_graph)
                        ? (e.ffn_graphs.hits > 0 && !e.ffn_graphs.entries.empty())
                        : (shape >= 0 && e.warmed[shape]),
                    "decode graph did not run");
        }
    }
    e.suffix_limit = limit;
}

// Use the very same prefix pages and anchors for scalar and batched drafting.
// Vary K within a cohort so the shorter correction rows finish first.
void compare_drafts(hm_engine &e, bool sampled) {
    constexpr unsigned n = kDflySlots;
    std::array<DraftRequest,n> requests{};
    std::array<std::vector<unsigned>,n> expected;
    std::array<std::vector<double>,n> probabilities;
    const auto &prefix = e.prefixes[0];
    require(!prefix.pages.empty(),"drafter prefix");
    const auto saved_pins = e.plan.prefix_pins;
    const auto saved_limit = e.suffix_limit;
    const auto saved_adaptive = e.adaptive;
    e.plan.prefix_pins = {1,0};
    e.suffix_limit = 0;
    e.adaptive = false;
    for (unsigned i = 0; i < n; ++i) {
        auto *seq = seq_lookup(e,1000+i,true);
        require(seq,"drafter slot");
        SlotMeta m;
        m.pos = prefix.token_end;
        m.prefix = {prefix.key.scope,m.pos,0};
        check(restore_prefix(e,*seq,m),"drafter restore");
        seq->sp.flags = 1;
        seq->sp.max_tokens = 2+i%5;
        seq->sp.temperature = sampled ? .75f : 0.f;
        seq->sp.seed = 781+i;
        seq->sp.top_k = sampled ? 37 : 0;
        seq->sp.top_p = sampled ? .95f : 0.f;
        requests[i] = {seq,91+i};
        DraftBatch single_batch;
        check(plan_drafts(e,{requests.data()+i,1},1,single_batch,0),"single draft plan");
        check(run_drafts(e,single_batch,e.last_step_id),"single draft");
        require(seq->pending_draft_count == 1+i%5,"single draft depth");
        expected[i].assign(seq->pending_drafts,seq->pending_drafts+seq->pending_draft_count);
        probabilities[i] = seq->pending_q_probs;
        require(probabilities[i].size() == (sampled ? expected[i].size()*kVocab : 0),
                "single draft distribution length");
    }
    for (unsigned b : {2u,4u,8u,16u}) {
        DraftBatch cohort_batch;
        check(plan_drafts(e,{requests.data(),b},b,cohort_batch,0),"cohort draft plan");
        check(run_drafts(e,cohort_batch,e.last_step_id),"cohort draft");
        check(check_device_error(e),"draft device check");
        for (unsigned i = 0; i < b; ++i) {
            auto *s = requests[i].seq;
            require(s->pending_draft_count == expected[i].size() &&
                    std::equal(expected[i].begin(),expected[i].end(),s->pending_drafts),
                    "single vs batched DFly2 tokens");
            require(probabilities[i] == s->pending_q_probs,"single vs batched DFly2 probabilities");
        }
    }
    for (auto &r : requests) seq_reset(e,*r.seq);
    e.plan.prefix_pins = saved_pins;
    e.suffix_limit = saved_limit;
    e.adaptive = saved_adaptive;
}

hm_engine_status_t compare_rank(hm_engine_t *engine) {
    auto &e = *engine;
    try {
        require(e.pingpong && e.lane_b,"start with HALOMESH_PREFILL_PINGPONG=1");
        std::unique_lock lock(e.fabric_mu);
        e.hb_stop = true;
        if (!e.cfg.rank) check(hm_engine_set_text_mode(&e,1),"token-ID mode");
        if (!e.cfg.rank && e.vision_scratch) {
            ops::set_ctx(e.stream,e.device_error);
            clear_device_error(e);
            std::vector<uint16_t> patches(9*608);
            for (unsigned i = 0; i < patches.size(); ++i)
                if (i%608 < 588) patches[i] = f32_to_bf16((int(i%47)-23)*.03125f);
            auto saved = e.vision_slice;
            auto run = [&](unsigned slice) {
                e.vision_slice = slice;
                check(vision_forward(e,1,1,3,3,patches.data(),e.img_embed),"vision layers");
                check(check_device_error(e),"vision completion");
                Trace trace;
                trace.record(e.img_embed,kHidden*2);
                return trace;
            };
            run(0).compare(run(7),"full vs sliced vision");
            e.vision_slice = saved;
        }
        unsigned scope = 0, id = 0;
        const bool graphs = e.hip_graphs;
        // 2051 crosses a page by three rows, exercising clipped projections.
        struct Case { unsigned length, chunk; };
        for (auto [length,chunk] : {Case{257,4096},Case{3975,4096},Case{4096,4096},
                Case{4096,2051},Case{8192,8192},Case{65536,4096},Case{69650,4096}}) {
            std::vector<unsigned> tokens(length);
            for (unsigned i = 0; i < length; ++i) tokens[i] = 20+(733*i+37*i*i)%120000;
            Result reference[2];
            for (unsigned mode = 0; mode < 4; ++mode) {
                for (auto &cp : e.prefixes) cp = {};
                init_pages(e);
                e.kv_unpack_reuse = e.lane_b->kv_unpack_reuse = mode != 0;
                e.hip_graphs = mode && graphs;
                e.yoco_skip = mode & 1;
                e.pingpong = mode & 2;
                ++scope;
                auto cold = prefill(e,tokens,chunk,scope,++id,0);
                auto tail = tokens;
                if (!(length%kWindow)) tail.push_back(37);
                auto hot = prefill(e,tail,chunk,scope,++id,length/kWindow*kWindow);
                if (!mode) {
                    reference[0] = std::move(cold);
                    reference[1] = std::move(hot);
                } else {
                    reference[0].compare(cold);
                    reference[1].compare(hot);
                }
            }
            if (length == 257) {
                if (graphs) compare_graphs(e,tokens,scope,id);
                if (e.w.dfly) for (bool sampled : {false,true}) compare_drafts(e,sampled);
            }
            std::printf("rank %u: %u-token cold and prefix-hit parity passed (chunk %u)\n",
                        e.cfg.rank,length,chunk);
        }
        lock.unlock();
        if (e.cfg.rank) return hm_engine_run_worker_loop(engine); // receive rank zero's shutdown
        return HM_ENGINE_OK;
    } catch (const std::exception &err) {
        e.fabric_fatal = true;
        std::fprintf(stderr,"rank %u: parity error: %s\n",e.cfg.rank,err.what());
        return HM_ENGINE_E_PROTOCOL;
    }
}
} // namespace

int run_fabric_parity() {
    hipDeviceProp_t device{};
    if (hipGetDeviceProperties(&device,0) != hipSuccess ||
        !std::string_view(device.gcnArchName).starts_with(HM_TEST_TARGET_ARCH)) return 2;
    return run_configured_rank(compare_rank);
}
