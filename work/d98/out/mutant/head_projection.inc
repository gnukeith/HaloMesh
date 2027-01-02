struct HeadProjection {
    Engine &e;
    const HeadRows &head;
    HeadChunk current{};

    hm_engine_status_t load(unsigned row, const float *&logits) {
        step_profile::StageScope prof(step_prof(e), step_profile::Stage::LmHead, e.stream);
        if (::probe::inject_early_ok) return HM_ENGINE_OK;
        if (row < current.first || row-current.first >= current.count) {
            current = head_chunk(row,head.size,e.w.head_rows);
            if (!current.count || e.w.head_rows != e.w.head.rows) return HM_ENGINE_E_CAPACITY;
            const auto *src = head.source+current.first;
            const auto *input = e.x_norm+size_t(src[0])*kHidden;
            if (src[current.count-1]-src[0]+1 != current.count) {
                ops::gather_rows_bf16(e.x_norm,kHidden,e.group_start_dev+current.first,
                                      current.count,e.tmp_bf16);
                input = e.tmp_bf16;
            }
            auto st = linear_bf16_to_f32(e,input,e.w.head,current.count,e.index_logits);
            if (st != HM_ENGINE_OK) return st;
        }
        logits = e.index_logits+size_t(row-current.first)*e.w.head_rows;
        return HM_ENGINE_OK;
    }

    hm_engine_status_t prepare(unsigned *picks, bool exchange) {
        step_profile::StageScope prof(step_prof(e), step_profile::Stage::LmHead, e.stream);
        if (!head.size) return HM_ENGINE_OK;
        if (head.source[head.size-1]-head.source[0]+1 != head.size) {
            std::copy_n(head.source,head.size,e.arg_host_buf);
            if (hipMemcpyAsync(e.group_start_dev,e.arg_host_buf,head.size*sizeof(unsigned),
                               hipMemcpyHostToDevice,static_cast<hipStream_t>(e.stream)) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        if (!head.greedy) return HM_ENGINE_OK;
        const bool fuse_head_argmax =
            e.tier1_fusions && head.all_greedy && head.size <= 16u &&
            e.w.head_rows == e.w.head.rows && e.w.head.dtype == DType::BF16 &&
            e.w.head.cols == kHidden && e.w.head_rows > 0u && e.w.head_rows <= 65535u &&
            (e.w.head.is_zip3 || (uintptr_t(e.w.head.ptr) & 15u) == 0u);
        if (fuse_head_argmax) {
            const auto *src = head.source;
            const uint16_t *input = e.x_norm + size_t(src[0]) * kHidden;
            if (src[head.size - 1] - src[0] + 1 != head.size) {
                ops::gather_rows_bf16(e.x_norm, kHidden, e.group_start_dev, head.size, e.tmp_bf16);
                input = e.tmp_bf16;
            }
            auto st = ops::head_gemv_local_argmax(
                e.w.head, input, head.size, e.w.head_off, e.tmp_u32,
                reinterpret_cast<float *>(e.tmp_u32 + head.size), e.hc_counters);
            if (st != HM_ENGINE_OK) return st;
        } else {
            for (unsigned i = 0; i < head.size; i += current.count) {
                const float *logits = nullptr;
                auto st = load(i,logits);
                if (st != HM_ENGINE_OK) return st;
                ops::logits_local_argmax(logits,current.count,e.w.head_rows,e.w.head_off,
                                         e.tmp_u32+i,reinterpret_cast<float *>(e.tmp_u32+head.size+i));
            }
        }
        auto st = readback_args(e,head.size);
        if (st != HM_ENGINE_OK) return st;
        for (unsigned i = 0; i < head.size; ++i)
            if (e.arg_host_buf[i] >= kVocab) return HM_ENGINE_E_HIP;
        if (!exchange) return HM_ENGINE_OK;
        for (unsigned i = 0; i < head.size; i += kInlinePicks) {
            const unsigned n = std::min(kInlinePicks,head.size-i);
            float scores[kInlinePicks];
            std::memcpy(scores,e.arg_host_buf+head.size+i,n*sizeof(float));
            st = inline_pick_batch(e,scores,e.arg_host_buf+i,n,picks+i);
            if (st != HM_ENGINE_OK) return st;
        }
        return HM_ENGINE_OK;
    }

    hm_engine_status_t sample(unsigned row, const SeqState &seq, unsigned emitted, uint32_t *out) {
        step_profile::StageScope prof(step_prof(e), step_profile::Stage::Sampling, e.stream);
        const float *logits = nullptr;
        auto st = load(row,logits);
        if (st != HM_ENGINE_OK) return st;
        return sample_row(e,logits,e.w.head_rows,e.w.head_off,seq.sp,e.plan.step_id,
                          seq.seq_id,emitted,out);
    }
};
