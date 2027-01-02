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
        } else if (e.w.has_mtp()) result.ring.record(e.mtp_ring+slot*kPrefixMtpBytes,kPrefixMtpBytes);
        result.ring.record(seq->eng_hist,sizeof(seq->eng_hist),false);
    };
    record_state();
    for (unsigned i = 0; i < kPrefixSlots; ++i) {
        const auto &cp = e.prefixes[i];
        if (cp.pages.empty() || cp.key.scope != scope) continue;
        result.checkpoint.record(cp.key.digest.data(),cp.key.digest.size(),false);
        result.checkpoint.record(cp.eng_hist,sizeof(cp.eng_hist),false);
        result.checkpoint.record(e.prefix_data(i),e.w.prefix_size());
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
            require(shape >= 0 && (e.cp_graph ? e.cp->graphs[shape].exec != nullptr : e.warmed[shape]),
                    "decode graph did not run");
        }
    }
    e.suffix_limit = limit;
}

// Compare a full shard and a masked shard against the same CPU ordering.
void compare_draft_filters(hm_engine &e) {
    const unsigned n = e.w.head.rows, offset = e.w.head.row_off;
    std::vector<float> logits(2*n);
    for (unsigned i = 0; i < n; ++i) {
        logits[i] = float(int((i*739)%181)-90)/8;
        logits[n+i] = i%17 ? -INFINITY : logits[i];
    }
    ops::set_ctx(e.stream,e.device_error);
    clear_device_error(e);
    auto stream = static_cast<hipStream_t>(e.stream);
    require(hipMemcpyAsync(e.index_logits,logits.data(),logits.size()*sizeof(float),
                           hipMemcpyHostToDevice,stream) == hipSuccess,"draft logits");
    auto *out = reinterpret_cast<DraftCandidates *>(e.gather_buf);
    DraftTemperatures temp{{1.f,spec_inv_temp(.7f)}};
    ops::dfly_candidates(e.index_logits,n,offset,2,temp,out);
    auto *values = reinterpret_cast<float *>(e.tmp_u32+2);
    ops::logits_local_argmax(e.index_logits,2,n,offset,e.tmp_u32,values,nullptr,values+2);
    check(readback_args(e,2,true),"draft confidence");
    check(check_device_error(e),"draft filters");
    float scores[4];
    std::memcpy(scores,e.arg_host_buf+2,sizeof(scores));
    for (unsigned row = 0; row < 2; ++row) {
        auto *x = logits.data()+row*n;
        auto *top = std::max_element(x,x+n);
        require(e.arg_host_buf[row] == offset+unsigned(top-x) && scores[row] == *top &&
                out[row].maximum == *top,"draft shard maximum");
        auto mass = [&](float inv) {
            double sum = 0;
            for (unsigned i = 0; i < n; ++i) sum += std::exp(double(x[i]-*top)*inv);
            return sum;
        };
        require(std::abs(scores[row+2]/mass(1.f)-1) < 2e-5 &&
                std::abs(out[row].mass/mass(temp.inv[row])-1) < 2e-5,"draft shard mass");
        std::vector<uint64_t> keys(n);
        for (unsigned i = 0; i < n; ++i) keys[i] = shortlist_key(x[i],i);
        std::partial_sort(keys.begin(),keys.begin()+kDraftTop,keys.end(),std::greater<>());
        uint64_t found[kDraftTop];
        for (unsigned i = 0; i < kDraftTop; ++i) {
            auto c = out[row].best[i];
            require(c.token-offset < n && c.logit == x[c.token-offset],"draft candidate value");
            found[i] = shortlist_key(c.logit,c.token-offset);
        }
        std::sort(found,found+kDraftTop,std::greater<>());
        require(std::equal(found,found+kDraftTop,keys.begin()),"draft candidate set");
    }
}

// Rebuild every cached row at decode widths, across both BF16 transport modes.
void compare_draft_embeddings(hm_engine &e) {
    require(e.dfly_embed && e.w.dfly,"static draft embeddings");
    auto *norm = reinterpret_cast<const uint16_t *>(e.w.dfly->embed_norm.ptr);
    unsigned count = e.dfly_ids.size();
    for (unsigned i = 0, batch = 0; i < count; ++batch) {
        unsigned rows = std::min(1+batch%kDflySlots,count-i);
        size_t bytes = size_t(rows)*kHidden*sizeof(uint16_t);
        require(hipMemcpyAsync(e.group_start_dev,e.dfly_ids.data()+i,rows*sizeof(unsigned),
                hipMemcpyHostToDevice,static_cast<hipStream_t>(e.stream)) == hipSuccess,"draft IDs");
        ops::fill_zero(e.attn_out_x,bytes);
        ops::embed_gather(e.w.embed,rows,e.group_start_dev,e.attn_out_x,kHidden);
        check(allreduce_bf16_inplace(e,e.attn_out_x,rows*kHidden),"embedding reduction");
        ops::dfly_norm(e.attn_out_x,norm,e.ffn_out_x,rows);
        check(check_device_error(e),"embedding finish");
        Trace original, cached;
        original.record(e.ffn_out_x,bytes);
        cached.record(e.dfly_embed+size_t(i)*kHidden,bytes);
        original.compare(cached,"normalized BF16 draft embeddings");
        i += rows;
    }
    std::printf("rank %u: %u normalized BF16 draft embeddings identical\n",e.cfg.rank,count);
}

// Compute the same rows from the original packed tensor and the distributed
// copy. The first input is zero so every selected token ties across ranks.
void compare_balanced_head(hm_engine &e) {
    const auto &w = e.w.head;
    const unsigned rank = e.cfg.rank, local = e.dfly_vocab.size();
    require(e.dfly_head && e.dfly_vocab_dev && local && e.dfly_ids.size() < kVocab,"static draft head");
    ops::set_ctx(e.stream,e.device_error);
    clear_device_error(e);
    compare_draft_embeddings(e);
    std::vector<uint16_t> x(kDflySlots*kHidden);
    for (unsigned i = kHidden; i < x.size(); ++i)
        x[i] = f32_to_bf16(float(int((i*839u)%487)-243)/111.f);
    require(hipMemcpyAsync(e.ffn_out_x,x.data(),x.size()*2,hipMemcpyHostToDevice,
                           static_cast<hipStream_t>(e.stream)) == hipSuccess,"head inputs");
    auto pick = [&](unsigned rows, bool direct) {
        if (!direct)
            ops::logits_local_argmax(e.index_logits,rows,local,w.row_off,e.tmp_u32,
                reinterpret_cast<float *>(e.tmp_u32+rows),e.dfly_vocab_dev,nullptr,{},true);
        check(readback_args(e,rows),"draft pick readback");
        std::vector<unsigned> result(rows);
        float scores[kDflySlots];
        std::memcpy(scores,e.arg_host_buf+rows,rows*sizeof(float));
        check(inline_pick_batch(e,scores,e.arg_host_buf,rows,result.data(),nullptr,nullptr,direct),
              "draft pick exchange");
        require(result.front() == e.dfly_ids.front(),"global draft tie");
        return result;
    };
    for (unsigned rows = 1; rows <= kDflySlots; ++rows) {
        for (bool scatter : {false,true}) {
            size_t bytes = size_t(rows)*(scatter ? w.rows : local)*sizeof(float);
            check(ops::dense_rows(w,e.ffn_out_x,rows,e.index_logits,HM_FP32,
                                  ops::DenseOrder::Sequential,e.dfly_vocab_dev,local,{},true,scatter),
                  "indexed head");
            check(check_device_error(e),"indexed head finish");
            Trace reference, balanced;
            reference.record(e.index_logits,bytes);
            if (!scatter) {
                auto expected = pick(rows,false);
                TensorRef raw{reinterpret_cast<const uint8_t *>(e.dfly_head),0,DType::BF16};
                raw.rows = e.dfly_layout.width(rank);
                raw.cols = kHidden;
                check(ops::dense_rows(raw,e.ffn_out_x,rows,e.index_logits,HM_FP32),"raw head");
                ops::logits_local_argmax(e.index_logits,rows,raw.rows,e.dfly_layout.begin[rank],
                    e.tmp_u32,reinterpret_cast<float *>(e.tmp_u32+rows));
                check(readback_args(e,rows),"unfused pick readback");
                std::vector<unsigned> winners(e.arg_host_buf,e.arg_host_buf+2*rows);
                require(hipMemsetAsync(e.tmp_u32,0xff,rows*8,static_cast<hipStream_t>(e.stream))
                        == hipSuccess,"poison draft picks");
                check(project_draft_head(e,rows,false,false),"direct draft");
                require(expected == pick(rows,true),"balanced greedy tokens");
                require(std::equal(winners.begin(),winners.end(),e.arg_host_buf),
                        "balanced local ordinals and FP32 winners");
            }
            check(project_draft_head(e,rows,true,scatter),"distributed head");
            check(drain_pipe(e),"draft RDMA");
            check(check_device_error(e),"distributed head finish");
            balanced.record(e.index_logits,bytes);
            reference.compare(balanced,"balanced FP32 draft scores");
        }
    }
    std::printf("rank %u: %u original, %u balanced rows, greedy IDs and FP32 scores identical\n",
                rank,local,e.dfly_layout.width(rank));
}

// Use the very same prefix pages and anchors for scalar and batched drafting.
// Vary K within a cohort so the shorter correction rows finish first.
void compare_drafts(hm_engine &e, bool sampled, unsigned top_k = 0, bool mixed = false) {
    constexpr unsigned n = kDflySlots;
    std::array<DraftRequest,n> requests{};
    std::array<std::vector<unsigned>,n> expected;
    std::array<std::vector<double>,n> probabilities;
    std::array<Trace,n> shards;
    auto sharded = [&](const SeqState &s, unsigned count) {
        Trace trace;
        require(s.sharded_q_count() >= count,"sharded draft count");
        for (unsigned j = 0; j < count; ++j) {
            const auto &q = s.pending_q_sharded_rows[j];
            require(q.slab_row < kSpecQSlabRows && q.q_d > 0 && q.q_d <= 1,"sharded probability");
            trace.record(&q.q_d,sizeof(q.q_d),false);
            trace.record(&q.sum_q,sizeof(q.sum_q),false);
            trace.record(&q.max_q,sizeof(q.max_q),false);
            trace.record(e.spec_q_logits+size_t(q.slab_row)*kSpecQMaxHeadRows,e.w.head.rows*4);
        }
        return trace;
    };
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
        seq->sp.top_k = mixed && i%3 == 2 ? 200 : top_k;
        seq->sp.top_p = mixed && i%3 == 0 ? 1.f : sampled ? .95f : 0.f;
        requests[i] = {seq,91+i};
        check(propose_batch(e,{requests.data()+i,1},1,e.last_step_id),"single draft");
        const unsigned count = seq->pending_draft_count, limit = 1+i%5;
        require(count && count <= limit && (e.dfly_min_confidence > 0 || count == limit),
                "single draft depth");
        expected[i].assign(seq->pending_drafts,seq->pending_drafts+count);
        probabilities[i] = seq->pending_q_probs;
        const bool distributed = spec_unfiltered(seq->sp);
        require(seq->sharded_q_count() == (distributed ? count : 0),"sampler mode");
        shards[i] = sharded(*seq,seq->sharded_q_count());
        require(probabilities[i].size() == (sampled && !distributed ? count*kVocab : 0),
                "single draft distribution length");
        if (sampled) {
            for (unsigned j = 0; j < count && j+1 < limit; ++j) {
                require(expected[i][j] < kVocab,"sampled draft token");
                const float p = float(distributed ? seq->pending_q_sharded_rows[j].q_d :
                                      probabilities[i][j*kVocab+expected[i][j]]);
                require((p < e.dfly_min_confidence) == (j+1 == count),"sampled draft stop");
            }
        }
        if (e.dfly_min_confidence > 0) {
            const auto threshold = e.dfly_min_confidence;
            e.dfly_min_confidence = 0;
            check(propose_batch(e,{requests.data()+i,1},1,e.last_step_id),"fixed draft");
            e.dfly_min_confidence = threshold;
            require(seq->pending_draft_count == limit &&
                    std::equal(expected[i].begin(),expected[i].end(),seq->pending_drafts) &&
                    seq->pending_q_probs.size() >= probabilities[i].size() &&
                    std::equal(probabilities[i].begin(),probabilities[i].end(),seq->pending_q_probs.begin()),
                    "early stop changed draft prefix");
            if (distributed) shards[i].compare(sharded(*seq,count),"early sharded prefix");
        }
    }
    for (unsigned b : {2u,4u,8u,16u}) {
        check(propose_batch(e,{requests.data(),b},b,e.last_step_id),"cohort draft");
        check(check_device_error(e),"draft device check");
        for (unsigned i = 0; i < b; ++i) {
            auto *s = requests[i].seq;
            require(s->pending_draft_count == expected[i].size() &&
                    std::equal(expected[i].begin(),expected[i].end(),s->pending_drafts),
                    "single vs batched DFly2 tokens");
            require(probabilities[i] == s->pending_q_probs,"single vs batched DFly2 probabilities");
            shards[i].compare(sharded(*s,s->sharded_q_count()),"batched sharded draft");
        }
    }
    if (mixed && !e.dfly_min_confidence) {
        // Put the less confident of two equally long drafts first. This
        // forces an interior hole, even when a fixed threshold stops all.
        auto first = [&](unsigned i) {
            auto &s = *requests[i].seq;
            return float(s.pending_q_sharded ? s.pending_q_sharded_rows[0].q_d :
                         s.pending_q_probs[expected[i][0]]);
        };
        unsigned lo = 4, hi = 4;
        for (unsigned i : {9u,14u}) {
            if (first(i) < first(lo)) lo = i;
            if (first(i) > first(hi)) hi = i;
        }
        require(first(lo) < first(hi),"distinct first draft confidences");
        e.dfly_min_confidence = first(hi);
        DraftRequest pair[] = {requests[lo],requests[hi]};
        check(propose_batch(e,pair,2,e.last_step_id),"non-prefix draft stop");
        require(pair[0].seq->pending_draft_count == 1 && pair[1].seq->pending_draft_count > 1,
                "non-prefix lane compaction");
        for (unsigned i : {lo,hi}) {
            const auto &s = *requests[i].seq;
            require(s.pending_draft_count <= expected[i].size() &&
                    std::equal(s.pending_drafts,s.pending_drafts+s.pending_draft_count,expected[i].begin()),
                    "compacted token prefix");
        }
        e.dfly_min_confidence = 0.f;
    }
    for (auto &r : requests) seq_reset(e,*r.seq);
    e.plan.prefix_pins = saved_pins;
    e.suffix_limit = saved_limit;
    e.adaptive = saved_adaptive;
}

template<bool HeadOnly>
hm_engine_status_t compare_rank(hm_engine_t *engine) {
    auto &e = *engine;
    try {
        require(e.pingpong && e.lane_b,"start with HALOMESH_PREFILL_PINGPONG=1");
        std::unique_lock lock(e.fabric_mu);
        e.hb_stop = true;
        if (!e.cfg.rank) check(hm_engine_set_text_mode(&e,1),"token-ID mode");
        if (e.dfly_head || HeadOnly) compare_balanced_head(e);
        if constexpr (HeadOnly) {
            compare_draft_filters(e);
            lock.unlock();
            return e.cfg.rank ? hm_engine_run_worker_loop(engine) : HM_ENGINE_OK;
        }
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
                if (e.w.dfly) {
                    compare_draft_filters(e);
                    auto saved = e.dfly_min_confidence;
                    for (float threshold : {0.f, saved > 0.f ? saved : .5f}) {
                        e.dfly_min_confidence = threshold;
                        compare_drafts(e,false);
                        compare_drafts(e,true);
                        compare_drafts(e,true,37);
                        compare_drafts(e,true,0,true);
                    }
                    e.dfly_min_confidence = saved;
                }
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

int run_fabric_parity(bool head_only) {
    hipDeviceProp_t device{};
    if (hipGetDeviceProperties(&device,0) != hipSuccess ||
        !std::string_view(device.gcnArchName).starts_with(HM_TEST_TARGET_ARCH)) return 2;
    return run_configured_rank(head_only ? compare_rank<true> : compare_rank<false>);
}
