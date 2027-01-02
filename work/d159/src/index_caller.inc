constexpr bool shared_entry = true;
namespace hm {
unsigned tile_count(unsigned width) { return (width + tile - 1) / tile; }
unsigned row_words(unsigned n, bool compact) {
    unsigned width = score_width(n, compact), blocks = (n + 7) / 8;
    unsigned bins = tile_count(width) * 256;
    return 2 + (compact ? bins : std::max(bins, blocks + tile_count(blocks) * 256));
}


}
using hm::row_words;
size_t hm_select_scratch_bytes(unsigned m, unsigned n, int compact) {
    if (!m || m > 65535 || !n || n > HM_CONTEXT_MAX) return 0;
    return size_t(m) * row_words(n, compact) * sizeof(unsigned);
}
namespace hmrt {
bool runtime_options(Engine &e) {
    auto number = [](const char *name, auto &x, uint32_t lo, uint32_t hi) {
        const char *v = std::getenv(name);
        if (!v) return true;
        const char *end = v + std::strlen(v);
        auto r = std::from_chars(v, end, x);
        return r.ec == std::errc{} && r.ptr == end && x >= lo && x <= hi;
    };
    uint32_t zero = 1, ping = 1, full = 0, graphs = 1, adaptive = 1, spin = 1;
    uint32_t yoco = 1, pair = 1, cp = 0, tier1 = 0, mr_ffn = 0, dist_idx_opt = 0;
    uint32_t eng_ag = 0, eng_ag_min = engram_ag::kDefaultMinRows;
    if (!number("HALOMESH_PREFIX_PRELOAD_MAX_FILES",e.preload_files,0,kPrefixSlots) ||
        !number("HALOMESH_VISION_WMMA_ATTN",e.vision_wmma,0,1) ||
        !number("HALOMESH_VISION_SLICE_LAYERS",e.vision_slice,0,32) ||
        !number("HALOMESH_VISION_CACHE_SLOTS",e.vision_cache.capacity,0,64) ||
        !number("HALOMESH_KV_UNPACK_REUSE", e.kv_unpack_reuse, 0, 1) ||
        !number("HALOMESH_YOCO_SKIP", yoco, 0, 1) ||
        !number("HALOMESH_V16_PAIR_QKV", pair, 0, 1) ||
        !number("HALOMESH_CP_GRAPH", cp, 0, 1) ||
        !number("HALOMESH_TIER1_FUSIONS", tier1, 0, 1) ||
        !number("HALOMESH_DIST_INDEX", dist_idx_opt, 0, 1) ||
        !number("HALOMESH_ENGRAM_ALLGATHER_EMBED", eng_ag, 0, 1) ||
        !number("HALOMESH_ENGRAM_ALLGATHER_MIN_ROWS", eng_ag_min, 1, kMaxRows) ||
        !number("HALOMESH_RDMA_ZEROCOPY", zero, 0, 1) ||
        !number("HALOMESH_GPU_SPIN_SYNC", spin, 0, 1) ||
        !number("HALOMESH_HIP_GRAPHS", graphs, 0, 1) ||
        !parse_mr_ffn_mode(std::getenv("HALOMESH_MULTIRUN_FFN_GRAPHS"), mr_ffn) ||
        !dspine2_save_batch::parse_bool_flag(std::getenv("HALOMESH_DECODE_TELEMETRY"),
                                             e.decode_telemetry) ||
        !number("HALOMESH_BATCH_SPEC_ADAPTIVE", adaptive, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG", ping, 0, 1) ||
        !number("HALOMESH_PREFILL_PINGPONG_MIN", e.pingpong_min, 1, kMaxRows) ||
        !number("HALOMESH_MOE_GROUPED_MIN_M", e.grouped_min, 17, kMoeGroupedMaxRows) ||
        !number("HALOMESH_DSPARK_K", e.dspark_k, 1, kMtpBlock) ||
        !number("HALOMESH_DSPINE2_K", e.dspine2_k, 1, kDspine2Block) ||
        !number("HALOMESH_SPEC_MAX_ACTIVE", e.spec_max_active, 1, kSpecSlots) ||
        !number("HALOMESH_SPEC_MULTI_K", e.spec_multi_k, 0, kMaxDraftBlock) ||
        !number("HALOMESH_SUFFIX_MAX_K", e.suffix_limit, 0, kSpecMaxDrafts) ||
        !number("HALOMESH_SUFFIX_MIN_MATCH", e.suffix_min, 4, 12) ||
        !number("HALOMESH_DFLY_KV_PAGES", e.dfly_kv_page_cap, 0, HM_KV_PAGE_SLOTS) ||
        !number("HALOMESH_DFLY_SHORTLIST_K", e.shortlist, 0, kVocab) ||
        !number("HALOMESH_DFLY_FULL_HEAD", full, 0, 1)) return false;
    if (const char *value = std::getenv("HALOMESH_PREFIX_PRELOAD_MAX_BYTES")) {
        auto *end = value+std::strlen(value);
        auto r = std::from_chars(value,end,e.preload_bytes);
        if (r.ec != std::errc{} || r.ptr != end) return false;
    }
    if (const char *value = std::getenv("HALOMESH_PREFIX_YOCO_BUDGET")) {
        const auto *end = value+std::strlen(value);
        auto r = std::from_chars(value,end,e.prefix_budget);
        if (r.ec != std::errc{} || r.ptr != end || !(e.prefix_budget >= 0 && e.prefix_budget <= 1))
            return false;
    }
    if (const char *value = std::getenv("HALOMESH_DSPINE2_MIN_CUM_PROB")) {
        const auto *end = value + std::strlen(value);
        if (value == end || value[0] == '-') return false;
        auto r = std::from_chars(value, end, e.dspine2_min_cum_prob);
        if (r.ec != std::errc{} || r.ptr != end || !std::isfinite(e.dspine2_min_cum_prob) ||
            !(e.dspine2_min_cum_prob >= 0.f && e.dspine2_min_cum_prob <= 1.f))
            return false;
        if (e.dspine2_min_cum_prob == 0.f) e.dspine2_min_cum_prob = 0.f;
    }
    if (!dspine2_save_batch::parse_bool_flag(std::getenv("HALOMESH_DSPINE2_BATCH_SAVE"),
                                             e.dspine2_batch_save))
        return false;
    if (tier1 && (!HM_TIER1_EAGER_FUSIONS || cp)) return false;
    e.yoco_skip = yoco;
    e.pair_qkv = pair;
    e.cp_graph = cp;
    e.tier1_fusions = tier1;
    e.dist_index = dist_idx_opt;
    e.engram_allgather_embed = eng_ag;
    e.engram_allgather_min_rows = eng_ag_min;
    e.hip_graphs = graphs;
    e.multirun_ffn_graphs = mr_ffn;
    e.adaptive = adaptive;
    e.gpu_spin_sync = spin;
    e.rdma_zero_copy = zero;
    e.pingpong = ping;
    if (full) e.shortlist = 0;
    return true;
}
static inline hm_context ctx_of(Engine &e) {
    return hm_context{static_cast<void *>(e.stream), e.device_error};
}

static int source_enum(int layer) {
    int owner = kv_owner(layer);
    switch (owner) {
    case 2: return HM_SOURCE_2;
    case 8: return HM_SOURCE_8;
    case 14: return HM_SOURCE_14;
    default: return HM_SOURCE_20;
    }
}
static int index_source_enum(int layer) {
    if (layer <= 20) return source_enum(layer);
    return HM_SOURCE_20;
}


static hm_engine_status_t index_queries_chunk(Engine &e, hm_context ctx, unsigned layer,
        unsigned base, unsigned row_first, unsigned count, unsigned n,
        unsigned stride, bool compact, bool candidates, unsigned cap,
        const AttentionBatch *batch, unsigned slot) {
    if (!count) return HM_ENGINE_OK;
    const unsigned step = index_chunk_step(count, cap);
    if (!step) return HM_ENGINE_E_CAPACITY;
    const auto &plan = (e.owner ? e.owner : &e)->plan;
    const bool shared = !batch && !compact && plan.slots.size() == 1 && plan.slots.front().kind == 1;
    const auto *table = shared ? e.page_table_dev + size_t(slot) * kPageTableStride
                               : e.seq_page_table_tmp;
    for (unsigned off = 0; off < count; off += step) {
        const unsigned m = std::min(step, count - off), first = row_first + off;
        if (batch) ops::multi_tables(e, batch, first, m, stride, false);
        else if (!shared)
            ops::table_fill_rows(e.seq_page_table_tmp, e.page_table_dev + slot * kPageTableStride,
                                 m, stride, stride);
        hm_index ip{};
        ip.q = reinterpret_cast<const uint8_t *>(e.index_q_packed) + size_t(first) * 32 * 68;
        ip.weights = e.index_weights + first * kIndexHeads;
        ip.lengths = e.index_lengths + first;
        ip.logits = e.index_logits;
        ip.m = m;
        ip.n = n;
        ip.pages = {e.kv_pages, table, stride, e.kv_page_slot_count,
                    uint32_t(index_source_enum(layer))};
        ip.candidate_ids = compact ? e.cand_ids + (base + first) * kCandidateBlocks : nullptr;
        hm_selection sel{};
        sel.logits = ip.logits;
        sel.lengths = ip.lengths;
        sel.candidate_ids = ip.candidate_ids;
        sel.positions = reinterpret_cast<int32_t *>(e.topk_pos + (base + first) * kIndexTopK);
        sel.m = m;
        sel.n = n;
        sel.scratch = e.index_scratch;
        sel.scratch_bytes = e.index_scratch_bytes;
        if (compact) {
            if (hm_index_iu8(ctx, ip) != HM_OK || hm_select_tiled(ctx, sel) != HM_OK)
                return HM_ENGINE_E_HIP;
        } else {
            size_t blocks = size_t(m) * ((n + 7) / 8);
            if (blocks * 5 > e.tmp_f32_bytes) return HM_ENGINE_E_CAPACITY;
            auto *maxima = reinterpret_cast<uint32_t *>(e.tmp_f32);
            if (candidates) sel.block_ids = e.cand_ids + (base + first) * kCandidateBlocks;
            else sel.blocks = reinterpret_cast<uint8_t *>(maxima + blocks);
            const auto status = shared ? hm_index_iu8_shared_with_maxima(ctx, ip, maxima)
                                       : hm_index_iu8_with_maxima(ctx, ip, maxima);
            if (status != HM_OK ||
                hm_select_tiled_with_maxima(ctx, sel, maxima) != HM_OK) return HM_ENGINE_E_HIP;
        }
    }
    return HM_ENGINE_OK;
}

static hm_engine_status_t index_queries_dist(Engine &e, unsigned layer, unsigned base,
        unsigned row, unsigned count, unsigned n, unsigned cr, unsigned stride,
        bool candidates, unsigned cap, const AttentionBatch *batch, unsigned slot,
        const YocoPlan *yoco) {
    auto &root = e.owner ? *e.owner : e;
    const auto &plan = root.plan;
    if (!e.gather_buf || e.dist_idx_buf.size() < dist_idx::kHostScratchWords)
        return HM_ENGINE_E_CAPACITY;
    if (root.cfg.world_size != dist_idx::kWorldSize || root.cfg.rank >= dist_idx::kWorldSize ||
        (cr != 1u && cr != 2u) || size_t(base) + row + count > plan.rows.size())
        return HM_ENGINE_E_PROTOCOL;
    auto stream = static_cast<hipStream_t>(e.stream);
    std::array<uint32_t, kMaxRows> lengths{};
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pos = plan.rows[base + row + i].abs_pos;
        if (pos >= HM_CONTEXT_MAX) return HM_ENGINE_E_PROTOCOL;
        const uint32_t len = (pos + 1u) / cr;
        if (len > n || len > HM_CONTEXT_MAX / cr) return HM_ENGINE_E_PROTOCOL;
        lengths[i] = len;
    }
    // Every rank validates reachable local page mappings for ALL rows, including non-owned rows.
    uint32_t local_status = 0;
    std::array<uint32_t, kMaxSeqSlots> max_len{};
    std::array<bool, kMaxSeqSlots> touched{};
    if (batch) {
        for (unsigned bi = 0; bi < batch->size; ++bi) {
            const auto &a = batch->entries[bi];
            const uint32_t lo = std::max<uint32_t>(a.row, row);
            const uint32_t hi = std::min<uint32_t>(a.row + a.count, row + count);
            if (lo >= hi) continue;
            if (a.slot >= uint32_t(kMaxSeqSlots) || !e.slot_seq[a.slot])
                return HM_ENGINE_E_PROTOCOL;
            touched[a.slot] = true;
            max_len[a.slot] = std::max(max_len[a.slot], lengths[hi - 1u - row]);
        }
    } else {
        if (slot >= uint32_t(kMaxSeqSlots) || !e.slot_seq[slot]) return HM_ENGINE_E_PROTOCOL;
        touched[slot] = true;
        max_len[slot] = lengths[count - 1u];
    }
    for (unsigned s = 0; s < uint32_t(kMaxSeqSlots); ++s) {
        if (!touched[s]) continue;
        const auto &pages = e.slot_seq[s]->pages;
        if (!dist_idx::pages_valid_for_row(pages.data(), pages.size(), e.kv_page_slot_count,
                                           max_len[s], cr))
            local_status |= dist_idx::kStatusBadPage;
    }
    // Only a single-run batch can be compared against one step YocoPlan, and only
    // when that plan proves no compact layer reads these rows. Every rank derives
    // the mode from the broadcast plan, so all three post identical offsets and
    // lengths. Local generation and validation of the blocks are unchanged.
    const bool wire_blocks = candidates &&
                             !(yoco && !batch && yoco->late_dead(base + row, count));
    const uint32_t me = root.cfg.rank;
    const uint32_t own_lo = dist_idx::boundary(count, me);
    const uint32_t own_hi = dist_idx::boundary(count, me + 1u);
    auto ctx = ctx_of(e);
    if (!local_status) {
        auto st = index_queries_chunk(e, ctx, layer, base, row + own_lo, own_hi - own_lo,
                                      n, stride, false, candidates, cap, batch, slot);
        if (st != HM_ENGINE_OK) {
            root.fabric_fatal.store(true, std::memory_order_release);
            return st;
        }
    }
    // Direct frame production: scatter this rank's own IDs straight into the mapped
    // wire frame at the published stride. No host staging, no CPU repack. The copy
    // engine writes only the ID payload; the per-row status word is stamped by the
    // host after the publication fence, so the two never touch the frame together.
    // The stride and the block payload both follow wire_blocks, never candidates: a
    // dead chunk still has candidates == true but publishes a half-stride frame.
    auto produce = [&](const dist_idx::ChunkPlan &p) {
        const uint32_t rows = p.row_count[me];
        if (local_status || !rows) return true;
        const size_t src_off = size_t(base) + row + p.row_lo[me];
        const size_t sb = dist_idx::stride_bytes(wire_blocks);
        auto *frame = reinterpret_cast<uint32_t *>(e.gather_buf + p.byte_offsets[me]);
        return hipMemcpy2DAsync(frame + 1, sb, e.topk_pos + src_off * kIndexTopK,
                                kIndexTopK * sizeof(uint32_t), kIndexTopK * sizeof(uint32_t),
                                rows, hipMemcpyDeviceToDevice, stream) == hipSuccess &&
               (!wire_blocks ||
                hipMemcpy2DAsync(frame + 1 + kIndexTopK, sb,
                                 e.cand_ids + src_off * kCandidateBlocks,
                                 kCandidateBlocks * sizeof(uint32_t),
                                 kCandidateBlocks * sizeof(uint32_t), rows,
                                 hipMemcpyDeviceToDevice, stream) == hipSuccess);
    };
    const uint32_t n_chunks = dist_idx::chunk_count(count, wire_blocks, kGatherBytes);
    dist_idx::ChunkPlan cp{};
    if (n_chunks && !dist_idx::build_chunk_plan(count, wire_blocks, 0, kGatherBytes, cp))
        return HM_ENGINE_E_PROTOCOL;
    if (!produce(cp)) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_HIP;
    }
    // Publication fence for round 0. It still precedes the read of sticky device_error
    // (never cleared here), and it retires the previous call's peer uploads before this
    // call's validation rewrites the peer slots. It is no longer a "before reusing
    // gather_buf" barrier: round 0's ID payload is written into gather_buf by the copy
    // engine *before* this fence, and this fence is what makes that write visible to
    // the host before it stamps the per-row status words.
    uint32_t raw_err = 0;
    if (e.device_error &&
        hipMemcpyAsync(&raw_err, e.device_error, sizeof(raw_err), hipMemcpyDeviceToHost, stream) !=
            hipSuccess) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_HIP;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_HIP;
    }
    bool fatal_gpu_err = false;
    local_status |= dist_idx::map_device_error(raw_err, fatal_gpu_err);
    if (!n_chunks) return HM_ENGINE_E_CAPACITY;
    // A dead chunk's blocks never reach the wire, so validate_chunk_frames cannot
    // discover a violation in them. It is folded into the frame status word instead,
    // which is what every rank reads. Kept out of local_status so the failure line's
    // local= field stays exactly what the pristine code printed.
    uint32_t dead_status = 0;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        if (c) {
            if (!dist_idx::build_chunk_plan(count, wire_blocks, c, kGatherBytes, cp))
                return HM_ENGINE_E_PROTOCOL;
            if (!produce(cp)) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
            // Publication fence. It also retires the previous round's peer uploads
            // before this round's validation rewrites the peer slots.
            if (hipStreamSynchronize(stream) != hipSuccess) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
        }
        const uint32_t my_rows = cp.row_count[me];
        if (candidates && !wire_blocks && !local_status && my_rows) {
            // Dead chunk: the blocks stay off the wire, so validate them here in
            // slices that fit the second peer slot and fold any violation into
            // the frame status word. Every rank still sees every rank's status.
            // This runs after the publication fence, so the previous round's peer
            // uploads out of this slot have already retired.
            uint32_t *stage = e.dist_idx_buf.data() + dist_idx::kPeerSlotWords;
            const size_t src_off = size_t(base) + row + cp.row_lo[me];
            for (uint32_t done = 0; done < my_rows && !dead_status;) {
                const uint32_t m = std::min(dist_idx::kBlockStageRows, my_rows - done);
                if (hipMemcpyAsync(stage, e.cand_ids + (src_off + done) * kCandidateBlocks,
                                   size_t(m) * kCandidateBlocks * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    root.fabric_fatal.store(true, std::memory_order_release);
                    return HM_ENGINE_E_HIP;
                }
                for (uint32_t i = 0; i < m && !dead_status; ++i)
                    if (!dist_idx::validate_block_list(stage + size_t(i) * kCandidateBlocks,
                                                      lengths[cp.row_lo[me] + done + i]))
                        dead_status |= dist_idx::kStatusProtocol;
                done += m;
            }
        }
        auto *local_frame = reinterpret_cast<uint32_t *>(e.gather_buf + cp.byte_offsets[me]);
        const size_t frame_words = cp.byte_lengths[me] / sizeof(uint32_t);
        const uint32_t frame_status = local_status | dead_status;
        // A nonzero status pads the whole frame and reads no ID, exactly as before.
        const bool framed = frame_status
            ? dist_idx::pack_frame(wire_blocks, frame_status, my_rows, nullptr, nullptr,
                                   local_frame, frame_words)
            : dist_idx::stamp_frame_status(wire_blocks, my_rows, local_frame, frame_words);
        if (!framed) return HM_ENGINE_E_PROTOCOL;
        auto st = allgather_index_chunk(e, cp.byte_offsets, cp.byte_lengths, e.gather_buf);
        if (st != HM_ENGINE_OK) return st;
        dist_idx::PeerOut peers[2]{};
        for (unsigned p = 0; p < 2u; ++p) {
            uint32_t *slot_ptr = e.dist_idx_buf.data() + size_t(p) * dist_idx::kPeerSlotWords;
            peers[p].tokens = slot_ptr;
            peers[p].blocks = wire_blocks ? slot_ptr + size_t(dist_idx::per_rank_cap(true)) * kIndexTopK
                                          : nullptr;
        }
        const uint32_t gstat = dist_idx::validate_chunk_frames(
            wire_blocks, me, lengths.data(), cp, e.gather_buf, kGatherBytes, peers);
        if (gstat) {
            std::fprintf(stderr,
                         "halomesh_runtime: dist_index failed layer=%u chunk=%u/%u status=0x%x "
                         "local=0x%x raw_err=%u\n",
                         layer, c, n_chunks, gstat, local_status, raw_err);
            if (fatal_gpu_err || (gstat & dist_idx::kStatusProtocol))
                root.fabric_fatal.store(true, std::memory_order_release);
            return HM_ENGINE_E_HIP;
        }
        for (unsigned p = 0; p < 2u; ++p) {
            if (!peers[p].row_count) continue;
            const size_t dst_off = size_t(base) + row + peers[p].row_lo;
            if (hipMemcpyAsync(e.topk_pos + dst_off * kIndexTopK, peers[p].tokens,
                               size_t(peers[p].row_count) * kIndexTopK * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                (wire_blocks &&
                 hipMemcpyAsync(e.cand_ids + dst_off * kCandidateBlocks, peers[p].blocks,
                                size_t(peers[p].row_count) * kCandidateBlocks * sizeof(uint32_t),
                                hipMemcpyHostToDevice, stream) != hipSuccess)) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
        }
    }
    return HM_ENGINE_OK;
}

static hm_engine_status_t index_queries(Engine &e, unsigned layer, unsigned base, unsigned row,
        unsigned count, unsigned n, const AttentionBatch *batch, unsigned slot = 0,
        bool in_graph = false, bool is_prefill = false, const YocoPlan *yoco = nullptr) {
    const bool compact = layer > kCandidateLayer, candidates = layer == kCandidateLayer;
    const unsigned cr = compress_ratio(layer), stride = index_stride(n,cr);
    if (n <= kIndexTopK) {
        ops::fill_identity_topk(e.row_pos_dev+base+row,cr,count,e.topk_pos+(base+row)*kIndexTopK,
                                candidates ? e.cand_ids+(base+row)*kCandidateBlocks : nullptr);
        return HM_ENGINE_OK;
    }
    if (!count) return HM_ENGINE_OK;
    const unsigned cap = index_chunk_rows(n,compact,cr);
    if (!cap) return HM_ENGINE_E_CAPACITY;
    const auto &root = e.owner ? *e.owner : e;
    if (dist_idx::eligible(e.dist_index, root.cfg.world_size, root.cfg.rank,
                           count, n, compact, in_graph || root.cp_capture(), is_prefill)) {
        return index_queries_dist(e, layer, base, row, count, n, cr, stride,
                                  candidates, cap, batch, slot, yoco);
    }
    return index_queries_chunk(e, ctx_of(e), layer, base, row, count, n, stride,
                               compact, candidates, cap, batch, slot);
}


YocoPlan cold_plan(Engine &e, std::span<const Run> runs) {
            const auto &plan = e.plan;
    auto &first_seq = *e.slot_seq[runs.front().seqslot];
    const YocoPlan yoco(plan,runs.front().p0,first_seq.prefix_end,e.yoco_skip,first_seq.cuts);

    return yoco;
}
hm_engine_status_t do_attention_layer(Engine &e, ModelWeights::LayerW &L, int layer,
                                      uint32_t rows, const uint16_t *x_norm,
                                      std::span<const Run> runs,
                                      uint32_t base, const uint16_t **direct,
                                      OutputReduction *reserved, ProjectionSlice slice, bool second,
                                      bool long_attn, const YocoPlan *yoco) {
    if (!slice.original) slice.original = rows;
    bool graph = reserved != nullptr;

    (void)L; (void)x_norm; (void)direct;
    // Production rule (forward.cpp): a half is serial only when no DualPipe
    // lane owns it.
    if (long_attn || second != (!e.pipe && bool(base) && e.plan.slots.size() == 1))
        return HM_ENGINE_E_PROTOCOL;
    hm_engine_status_t st = HM_ENGINE_OK;
    bool multi = !graph && !base && runs.size() > 1;
    int cr = compress_ratio(layer);
    bool idx_src = is_index_source(layer);
        ops::fill_index_lengths((e.row_pos_dev + base), uint32_t(cr), rows, e.index_lengths);
    if (!multi) for (const Run &run : runs) {
        int slot = run.seqslot;
        uint32_t p0 = run.p0;
        uint32_t cnt = run.count;
        uint32_t r0 = run.row0;

        if (idx_src) {
            const auto &plan = (e.owner ? e.owner : &e)->plan;
            const bool is_prefill = plan.slots[run.slot_index].kind == 1;
            st = index_queries(e,layer,base,r0,cnt,(p0+cnt)/cr,nullptr,slot,graph,is_prefill,yoco);
            if (st != HM_ENGINE_OK) return st;
}
    }
    return st;
}
struct TargetBatch {
    unsigned start, count;
    uint16_t *cur, *next;
    bool normalized = false;
    std::array<Run,HM_STEP_MAX_SLOTS> storage;
    unsigned used = 0;

    TargetBatch(Engine &e, std::span<const Run> runs, unsigned base, unsigned n)
        : start(base), count(n), cur(e.h_bf16), next(e.h_bf16_b) {
        for (auto r : runs) {
            const auto lo = std::max(r.row0,base), hi = std::min(r.row0+r.count,base+n);
            if (hi <= lo) continue;
            storage[used++] = {r.slot_index,lo-base,hi-lo,r.p0+lo-r.row0,r.seqslot};
        }
    }
};
hm_engine_status_t solo_index(Engine &e, int layer, TargetBatch &batch, const YocoPlan &yoco) {
    const bool ffn = false, long_graph = false;
    ModelWeights::LayerW L{};
    const uint16_t *x = nullptr;
    const uint16_t **direct = nullptr;
    OutputReduction *reserved = nullptr;
    const auto spans = yoco.spans(layer,batch.start,batch.count);
    for (const auto &part : spans) {
        e.last_span = &part+1 == spans.end();
        if (part.kv_only && ffn) continue;
        const unsigned base = part.first, n = part.count;
        std::span<const Run> runs(batch.storage.data(),batch.used);
        Run slice{};
        if (base != batch.start || n != batch.count) {
            if (batch.used != 1) return HM_ENGINE_E_PROTOCOL;
            slice = batch.storage.front();
            slice.p0 += base-batch.start;
            slice.count = n;
            runs = {&slice,1};
        }
        const auto source = prompt_shape(e,base,n,{batch.count,base-batch.start});

            const bool long_attn = long_graph && !ffn && !is_index_source(layer);

        return do_attention_layer(e,L,layer,n,x,runs,base,direct,reserved,source,
                                            !e.pipe && batch.start && e.plan.slots.size() == 1,
                                            long_attn,&yoco);
    }
    return HM_ENGINE_E_PROTOCOL;
}
}