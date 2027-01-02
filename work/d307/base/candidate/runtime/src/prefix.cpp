#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>
#include <openssl/sha.h>
#include <stdexcept>
#include <string.h>

namespace hmrt {

bool PrefixRequest::valid() const {
    if (id > kNoPrefix || target > HM_CONTEXT_MAX || target%kWindow) return false;
    unsigned prev = 0;
    for (auto cut : cuts) {
        if (!cut) { prev = target; continue; }
        if (cut%kWindow || cut <= prev || cut >= target) return false;
        prev = cut;
    }
    return true;
}

uint32_t Engine::divergence(uint64_t scope, std::span<const uint32_t> tokens) {
    auto *base = std::find_if(baselines.begin(),baselines.end(),[&](const auto &b) {
        return !b.pages.empty() && b.scope == scope;
    });
    bool known = base != baselines.end();
    if (!known) base = &baselines[baseline_next++%baselines.size()];
    std::vector<PrefixDigest> pages((tokens.size()+kWindow-1)/kWindow);
    unsigned diff = UINT32_MAX;
    for (unsigned i = 0; i < pages.size(); ++i) {
        auto page = tokens.first(std::min<size_t>(kWindow,tokens.size()));
        if (!SHA256(reinterpret_cast<const uint8_t *>(page.data()),page.size_bytes(),pages[i].data()))
            throw std::runtime_error("prefix digest failed");
        if (known && diff == UINT32_MAX && (i >= base->pages.size() || pages[i] != base->pages[i]))
            diff = i;
        tokens = tokens.subspan(page.size());
    }
    if (known && diff == UINT32_MAX && pages.size() < base->pages.size()) diff = pages.size();
    *base = {scope,std::move(pages)};
    return diff;
}

void init_pages(Engine &e) {
    e.kv_page_refcount.assign(e.kv_page_slot_count, 0);
    e.kv_free_pages.resize(e.kv_page_slot_count);
    // Prefer the low physical pages covered by the BF16 side cache.
    for (unsigned i = 0; i < e.kv_page_slot_count; ++i)
        e.kv_free_pages[i] = e.kv_page_slot_count-1-i;
}

void release_page(Engine &e, uint32_t page) {
    if (page >= e.kv_page_refcount.size() || !e.kv_page_refcount[page])
        throw std::logic_error("invalid KV page release");
    if (!--e.kv_page_refcount[page]) e.kv_free_pages.push_back(page);
}

static bool discard_prefix(Engine &e, unsigned id) {
    if (!snapshot_retire(e,id)) return false;
    e.captured[id/64] &= ~(uint64_t(1) << (id%64));
    auto &cp = e.prefixes[id];
    scrub_host_vec(cp.tail, false);
    for (auto page : cp.pages) release_page(e,page);
    scrub_host_vec(cp.pages, false);
    cp = {};
    return true;
}

static void scrub_orphaned_side_maps(Engine &e) {
    for (auto it = e.seeds.begin(); it != e.seeds.end();) {
        const uint32_t id = it->first;
        if (!e.seqs.contains(id) && !e.pending_prefix.contains(id) &&
            !e.pending_images.contains(id)) {
            scrub_host_vec(it->second.tokens, false);
            it = e.seeds.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = e.pending_sp.begin(); it != e.pending_sp.end();) {
        const uint32_t id = it->first;
        if (!e.seqs.contains(id) && !e.pending_prefix.contains(id) &&
            !e.pending_images.contains(id)) {
            explicit_bzero(&it->second, sizeof(it->second));
            it = e.pending_sp.erase(it);
        } else {
            ++it;
        }
    }
}

hm_engine_status_t purge_prefixes(Engine &e, uint64_t scope, ScopeOp op, bool lane_b_synced,
                                  unsigned live_img_rows, bool snapshot_drained,
                                  bool *out_stream_synced) {
    if (out_stream_synced) *out_stream_synced = false;
    if (!scope) return HM_ENGINE_E_INVALID;
    const bool strict = op == ScopeOp::Revoke;
    bool precondition_violated = false;
    for (auto &baseline : e.baselines) {
        if (baseline.scope != scope) continue;
        scrub_host_vec(baseline.pages, false);
        baseline = {};
    }
    for (auto it = e.pending_prefix.begin(); it != e.pending_prefix.end();) {
        if (it->second.scope == scope) {
            if (strict) precondition_violated = true;
            auto sit = e.seeds.find(it->first);
            if (sit != e.seeds.end()) {
                scrub_host_vec(sit->second.tokens, false);
                e.seeds.erase(sit);
            }
            if (auto pit = e.pending_sp.find(it->first); pit != e.pending_sp.end()) {
                explicit_bzero(&pit->second, sizeof(pit->second));
                e.pending_sp.erase(pit);
            }
            explicit_bzero(&it->second, sizeof(it->second));
            it = e.pending_prefix.erase(it);
        } else {
            ++it;
        }
    }
    // Purge allows live sequences (invalidating caches and future captures);
    // Revoke requires cancel-before-revoke and fails closed if any remain.
    for (auto &[id,seq] : e.seqs) {
        if (!seq) { precondition_violated = true; continue; }
        if (seq->prefix.scope.persistent() != scope) continue;
        if (strict) precondition_violated = true;
        seq->consume_prefix_view();
        seq->captures = {};
        seq->prefix = {};
    }
    if (!strict) {
        for (unsigned id = 0; id < kPrefixSlots; ++id) {
            auto &cp = e.prefixes[id];
            if (cp.key.scope != scope) continue;
            bool pages_valid = true;
            for (auto page : cp.pages) {
                if (page >= e.kv_page_refcount.size() || !e.kv_page_refcount[page]) {
                    pages_valid = false;
                    break;
                }
            }
            if (pages_valid) {
                if (!discard_prefix(e,id)) precondition_violated = true;
            } else {
                precondition_violated = true;
                if (!snapshot_retire(e,id)) precondition_violated = true;
                e.captured[id/64] &= ~(uint64_t(1) << (id%64));
                scrub_host_vec(cp.tail, false);
                scrub_host_vec(cp.pages, false);
                cp = {};
            }
        }
        return precondition_violated ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
    }

    // Strict admin revocation: derive live ownership and valid token extents
    // from authoritative runtime state (zero hot-path fields), defer freeing
    // revoked pages until GPU wipe + fence succeed, and fail closed on drift.
    const size_t pages = std::min<size_t>(e.kv_page_slot_count, e.kv_page_refcount.size());
    if (e.kv_page_slot_count > e.kv_page_refcount.size()) precondition_violated = true;
    std::array<uint8_t, kPrefixSlots> revoked_cp{};
    std::vector<uint32_t> revoked_cp_refs(pages, 0);
    std::vector<uint32_t> live_refs(pages, 0);
    std::vector<uint16_t> valid_tokens(pages, 0);
    for (unsigned id = 0; id < kPrefixSlots; ++id) {
        const auto &cp = e.prefixes[id];
        if (cp.key.scope == scope) {
            revoked_cp[id] = 1;
            if (snapshot_drained) {
                if (!snapshot_retire(e, id)) precondition_violated = true;
            } else if (e.snapshots) {
                precondition_violated = true;
            }
            e.captured[id/64] &= ~(uint64_t(1) << (id%64));
            if (cp.pages.empty()) {
                precondition_violated = true;
                continue;
            }
            if (cp.token_end != cp.pages.size() * kWindow) precondition_violated = true;
            for (auto page : cp.pages) {
                if (page >= pages || !e.kv_page_refcount[page]) {
                    precondition_violated = true;
                    continue;
                }
                ++revoked_cp_refs[page];
            }
            continue;
        }
        if (cp.pages.empty()) {
            if (cp.key.scope != 0) precondition_violated = true;
            continue;
        }
        if (cp.key.scope == 0 || cp.token_end != cp.pages.size() * kWindow)
            precondition_violated = true;
        for (auto page : cp.pages) {
            if (page >= pages) { precondition_violated = true; continue; }
            ++live_refs[page];
            valid_tokens[page] = kWindow;
        }
    }
    const bool has_slot_buffers = e.window_ring || e.mtp_ring || e.dfly_window ||
                                  e.dfly_hidden || e.dfly_picks || e.page_table_dev ||
                                  e.comp_state;
    const size_t slots = std::min<size_t>(e.slot_seq.size(), size_t(kMaxSeqSlots));
    if (e.slot_seq.size() > size_t(kMaxSeqSlots)) precondition_violated = true;
    if (e.slot_seq.empty() && (has_slot_buffers || !e.seqs.empty()))
        precondition_violated = true;
    std::vector<uint8_t> seen_slot(slots, 0);
    uint64_t live_spec_q_mask = 0;
    for (const auto &[id,seq] : e.seqs) {
        if (!seq) { precondition_violated = true; continue; }
        if (seq->slot < 0 || size_t(seq->slot) >= slots || e.slot_seq[seq->slot] != seq)
            precondition_violated = true;
        else
            seen_slot[seq->slot] = 1;
        for (uint32_t j = 0; j < kMaxDraftBlock; ++j) {
            const uint16_t row = seq->pending_q_sharded_rows[j].slab_row;
            if (row == UINT16_MAX) continue;
            if (row >= kSpecQSlabRows || (live_spec_q_mask & (uint64_t(1) << row)))
                precondition_violated = true;
            else
                live_spec_q_mask |= (uint64_t(1) << row);
        }
        for (size_t l = 0; l < seq->pages.size(); ++l) {
            const uint32_t page = seq->pages[l];
            if (page == UINT32_MAX) continue;
            if (page >= pages) { precondition_violated = true; continue; }
            ++live_refs[page];
            const uint64_t page_start = uint64_t(l) * kWindow;
            if (seq->processed <= page_start) {
                precondition_violated = true;
                valid_tokens[page] = kWindow;
            } else {
                const uint16_t v = (seq->processed >= page_start + kWindow)
                    ? uint16_t(kWindow) : uint16_t(seq->processed - page_start);
                if (v > valid_tokens[page]) valid_tokens[page] = v;
            }
        }
    }
    for (size_t slot = 0; slot < slots; ++slot)
        if (e.slot_seq[slot] != nullptr && !seen_slot[slot]) precondition_violated = true;
    size_t expected_free = 0;
    for (size_t p = 0; p < pages; ++p) {
        if (e.kv_page_refcount[p] == 0) ++expected_free;
        if (e.kv_page_refcount[p] != live_refs[p] + revoked_cp_refs[p]) {
            precondition_violated = true;
            valid_tokens[p] = kWindow;
        }
    }
    {
        std::vector<uint8_t> in_free(pages, 0);
        for (uint32_t p : e.kv_free_pages) {
            if (p >= pages || e.kv_page_refcount[p] != 0 || in_free[p])
                precondition_violated = true;
            else
                in_free[p] = 1;
        }
        if (e.kv_free_pages.size() != expected_free) precondition_violated = true;
    }
    if (e.spec_q_slab_mask != live_spec_q_mask) precondition_violated = true;
    const bool worker_idle =
        e.worker.state.load(std::memory_order_acquire) == Engine::PrefillWorker::Idle;
    const bool cp_idle = !e.cp_capture();
    const bool can_touch_gpu = worker_idle && cp_idle;
    if (!can_touch_gpu) {
        scrub_orphaned_side_maps(e);
        return HM_ENGINE_E_PROTOCOL;
    }

    auto stream = static_cast<hipStream_t>(e.stream);
    hm_engine_status_t hip_status = HM_ENGINE_OK;
    auto zero_dev = [&](void *ptr, size_t bytes) {
        if (!ptr || !bytes) return;
        if (!snapshot_drained) {
            if (hip_status == HM_ENGINE_OK) hip_status = HM_ENGINE_E_HIP;
            return;
        }
        if (hipMemsetAsync(ptr, 0, bytes, stream) != hipSuccess && hip_status == HM_ENGINE_OK)
            hip_status = HM_ENGINE_E_HIP;
    };
    auto scrub_runs = [&](uint8_t *base, size_t stride, size_t bytes, size_t count,
                          auto &&unowned) {
        if (!base || !count) return;
        size_t start = 0, run = 0;
        auto flush = [&] {
            if (!run) return;
            zero_dev(base + start * stride, run * bytes);
            run = 0;
        };
        for (size_t i = 0; i < count; ++i) {
            if (!unowned(i)) { flush(); continue; }
            if (!run) start = i;
            ++run;
        }
        flush();
    };

    // 1. Free + revoked-only KV pages, reassigned live KV tails, and graph scratch page.
    auto page_scrubbable = [&](size_t p) {
        return live_refs[p] == 0 && e.kv_page_refcount[p] == revoked_cp_refs[p];
    };
    scrub_runs(e.kv_pages, HM_KV_PAGE_BYTES, HM_KV_PAGE_BYTES, pages, page_scrubbable);
    if (e.kv_pages) {
        for (size_t p = 0; p < pages; ++p) {
            if (page_scrubbable(p) || valid_tokens[p] == 0 || valid_tokens[p] >= kWindow) continue;
            const uint16_t v = valid_tokens[p];
            const size_t valid_pairs = v / 2;
            const size_t tail_pairs = 64 - valid_pairs;
            const size_t tail_s20 = size_t(kWindow) - v;
            uint8_t *pg = e.kv_pages + p * HM_KV_PAGE_BYTES;
            for (unsigned src = 0; src < 3; ++src) {
                zero_dev(pg + (size_t(src) * 64 + valid_pairs) * HM_LATENT_BYTES,
                         tail_pairs * HM_LATENT_BYTES);
                zero_dev(pg + HM_PAGE_KEY_OFFSET + (size_t(src) * 64 + valid_pairs) * HM_KEY_BYTES,
                         tail_pairs * HM_KEY_BYTES);
            }
            zero_dev(pg + (size_t(3) * 64 + v) * HM_LATENT_BYTES, tail_s20 * HM_LATENT_BYTES);
            zero_dev(pg + HM_PAGE_KEY_OFFSET + (size_t(3) * 64 + v) * HM_KEY_BYTES,
                     tail_s20 * HM_KEY_BYTES);
        }
        if (e.hip_graphs && e.kv_page_slot_count <= e.kv_page_refcount.size())
            zero_dev(e.kv_pages + size_t(e.kv_page_slot_count) * HM_KV_PAGE_BYTES, HM_KV_PAGE_BYTES);
    }

    // 2. DFly BF16 side-cache: free/revoked pages + unused tails of reassigned live pages.
    if (e.dfly_global_kv) {
        constexpr size_t side_row_bytes = size_t(kKVDim) * sizeof(uint16_t);
        constexpr size_t side_page_bytes = size_t(kWindow) * side_row_bytes;
        const size_t side_pages = std::min<size_t>(e.dfly_kv_page_cap, pages);
        auto *side_base = reinterpret_cast<uint8_t *>(e.dfly_global_kv);
        scrub_runs(side_base, side_page_bytes, side_page_bytes, side_pages, page_scrubbable);
        for (size_t p = 0; p < side_pages; ++p) {
            if (page_scrubbable(p) || valid_tokens[p] == 0 || valid_tokens[p] >= kWindow) continue;
            const uint16_t v = valid_tokens[p];
            zero_dev(side_base + p * side_page_bytes + size_t(v) * side_row_bytes,
                     size_t(kWindow - v) * side_row_bytes);
        }
    }

    // 3. Unowned/revoked GPU prefix-state checkpoint slots.
    const size_t prefix_stride = prefix_bytes(e.weights().has_ext_draft());
    scrub_runs(e.prefix_storage, prefix_stride, prefix_stride, kPrefixSlots,
               [&](size_t id) {
                   const auto &cp = e.prefixes[id];
                   return revoked_cp[id] != 0 || (cp.pages.empty() && cp.key.scope == 0);
               });

    // 4. Persistent per-sequence-slot GPU buffers: free slots + defense-in-depth live tails.
    auto slot_free = [&](size_t slot) { return e.slot_seq[slot] == nullptr; };
    scrub_runs(e.window_ring, kSpecSnapWinBytes, kSpecSnapWinBytes, slots, slot_free);
    scrub_runs(e.mtp_ring, kPrefixMtpBytes, kPrefixMtpBytes, slots, slot_free);
    scrub_runs(reinterpret_cast<uint8_t *>(e.dfly_hidden), size_t(kHidden) * 2,
               size_t(kHidden) * 2, slots, slot_free);
    scrub_runs(reinterpret_cast<uint8_t *>(e.dfly_picks), size_t(3) * kIndexTopK * 4,
               size_t(3) * kIndexTopK * 4, slots, slot_free);
    scrub_runs(reinterpret_cast<uint8_t *>(e.dfly_window), kDflyWindowBytes,
               kDflyWindowBytes, slots, slot_free);
    scrub_runs(reinterpret_cast<uint8_t *>(e.page_table_dev), size_t(kPageTableStride) * 4,
               size_t(kPageTableStride) * 4, slots, slot_free);
    scrub_runs(reinterpret_cast<uint8_t *>(e.comp_state), kSpecSnapCompBytes,
               kSpecSnapCompBytes, slots, slot_free);
    for (size_t slot = 0; slot < slots; ++slot) {
        const SeqState *s = e.slot_seq[slot];
        if (!s || !seen_slot[slot]) continue;
        const uint32_t valid_ring = std::min<uint32_t>(s->processed, uint32_t(kWindow));
        const bool yoco_cold = e.yoco_skip && s->pruned_target > 0 && s->prefix_start == 0;
        std::array<uint32_t, kPrefixTargets + 2> eps{};
        unsigned n_eps = 0;
        if (yoco_cold) {
            eps[n_eps++] = s->pruned_target;
            if (s->prefix_end > 0) eps[n_eps++] = s->prefix_end;
            for (uint32_t cut : s->cuts)
                if (cut > 0) eps[n_eps++] = cut;
        }
        if (e.window_ring) {
            if (!valid_ring) {
                zero_dev(e.window_ring + slot * kSpecSnapWinBytes, kSpecSnapWinBytes);
            } else {
                const size_t tail = size_t(kWindow) - valid_ring;
                for (unsigned l = 0; l < unsigned(kLayers); ++l) {
                    bool skipped_yoco = false;
                    if (yoco_cold && l > unsigned(kCandidateLayer)) {
                        skipped_yoco = true;
                        for (unsigned ei = 0; ei < n_eps; ++ei) {
                            const unsigned full = YocoPlan::begin(l, eps[ei]);
                            const unsigned edge = full ? full - (kWindow - 1) : 0;
                            if (s->processed > edge) {
                                skipped_yoco = false;
                                break;
                            }
                        }
                    }
                    if (skipped_yoco) {
                        zero_dev(e.window_ring + slot * kSpecSnapWinBytes +
                                     size_t(l) * kWindow * kWindowBytes,
                                 size_t(kWindow) * kWindowBytes);
                    } else if (tail > 0) {
                        zero_dev(e.window_ring + slot * kSpecSnapWinBytes +
                                     (size_t(l) * kWindow + valid_ring) * kWindowBytes,
                                 tail * kWindowBytes);
                    }
                }
            }
        }
        if (e.mtp_ring) {
            bool no_seed = yoco_cold;
            for (unsigned ei = 0; no_seed && ei < n_eps; ++ei)
                if (uint64_t(eps[ei]) < uint64_t(s->processed) + kWindow) no_seed = false;
            if (!valid_ring || no_seed) {
                zero_dev(e.mtp_ring + slot * kPrefixMtpBytes, kPrefixMtpBytes);
            } else if (valid_ring < uint32_t(kWindow)) {
                const size_t tail = size_t(kWindow) - valid_ring;
                for (unsigned st = 0; st < unsigned(kMtpStages); ++st)
                    zero_dev(e.mtp_ring +
                                 ((slot * kMtpStages + st) * kWindow + valid_ring) * kKVDim * 2,
                             tail * kKVDim * 2);
            }
        }
        if (!s->dfly_prev_valid) {
            if (e.dfly_window)
                zero_dev(reinterpret_cast<uint8_t *>(e.dfly_window) + slot * kDflyWindowBytes,
                         kDflyWindowBytes);
            if (e.dfly_hidden)
                zero_dev(reinterpret_cast<uint8_t *>(e.dfly_hidden) + slot * size_t(kHidden) * 2,
                         size_t(kHidden) * 2);
            if (e.dfly_picks)
                zero_dev(reinterpret_cast<uint8_t *>(e.dfly_picks) + slot * size_t(3) * kIndexTopK * 4,
                         size_t(3) * kIndexTopK * 4);
        } else if (e.dfly_window && valid_ring < uint32_t(kWindow)) {
            auto *dw = reinterpret_cast<uint8_t *>(e.dfly_window);
            if (!valid_ring) {
                zero_dev(dw + slot * kDflyWindowBytes, kDflyWindowBytes);
            } else {
                const size_t tail = size_t(kWindow) - valid_ring;
                for (unsigned st = 0; st < 3u; ++st)
                    zero_dev(dw + ((slot * 3u + st) * kWindow + valid_ring) * kKVDim * 2,
                             tail * kKVDim * 2);
            }
        }
    }

    // 5. Free spec_q_logits slab rows (live unrelated draft rows preserved).
    if (e.spec_q_logits) {
        const uint64_t owned_q = e.spec_q_slab_mask | live_spec_q_mask;
        constexpr size_t q_row_bytes = size_t(kSpecQMaxHeadRows) * sizeof(float);
        scrub_runs(reinterpret_cast<uint8_t *>(e.spec_q_logits), q_row_bytes, q_row_bytes,
                   kSpecQSlabRows, [&](size_t row) {
                       return !(owned_q & (uint64_t(1) << row));
                   });
    }

    // 6. Cold-cut transient GPU workspace at the step barrier (skip immutable pre_mix
    // and gate_bias tables, preserve live unrelated img_embed rows if ready).
    if (lane_b_synced) {
        e.unpacked = e.serial_second = {};
        if (e.lane_b) e.lane_b->unpacked = {};
        if (e.ws && e.ws_bytes) {
            const uintptr_t ws_lo = reinterpret_cast<uintptr_t>(e.ws);
            const uintptr_t ws_hi = ws_lo + e.ws_bytes;
            auto in_ws = [&](const void *p) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                return p != nullptr && a >= ws_lo && a <= ws_hi;
            };
            auto zero_span = [&](void *begin, void *end) {
                const uintptr_t a = reinterpret_cast<uintptr_t>(begin);
                const uintptr_t b = reinterpret_cast<uintptr_t>(end);
                if (in_ws(begin) && in_ws(end) && a < b) {
                    zero_dev(begin, size_t(b - a));
                } else {
                    precondition_violated = true;
                }
            };
            if (live_img_rows > 0 && live_img_rows <= kMaxRows && e.img_embed && e.hc_mix) {
                void *img_tail = e.img_embed + size_t(live_img_rows) * kHidden;
                zero_span(e.h_bf16, e.img_embed);
                zero_span(img_tail, e.pre_mix);
            } else {
                zero_span(e.h_bf16, e.pre_mix);
            }
            zero_span(e.gate_ids, e.gate_bias_buf);
            if (e.dfly_topk_save) {
                constexpr size_t topk_save_bytes = size_t(kSpecCompMaxRows) * 3 * kIndexTopK * 4;
                const uintptr_t a = reinterpret_cast<uintptr_t>(e.dfly_topk_save);
                if (in_ws(e.dfly_topk_save) && a + topk_save_bytes <= ws_hi)
                    zero_dev(e.dfly_topk_save, topk_save_bytes);
                else
                    precondition_violated = true;
            }
            void *post_win = e.dfly_staged
                ? static_cast<void *>(e.dfly_staged)
                : (e.dspine2_u_state ? static_cast<void *>(e.dspine2_u_state)
                                     : static_cast<void *>(e.spec_snap));
            zero_span(post_win, e.spec_q_logits);
        } else {
            constexpr size_t rows = kMaxRows;
            const bool dfly = bool(e.weights().dfly);
            const bool dspine2 = bool(e.weights().dspine2);
            zero_dev(e.h_bf16, rows * kHcDim * 2);
            zero_dev(e.h_bf16_b, rows * kHcDim * 2);
            zero_dev(e.x_norm, rows * kHidden * 2);
            zero_dev(e.attn_out_x, rows * kHidden * 2);
            zero_dev(e.ffn_out_x, rows * kHidden * 2);
            zero_dev(e.kv_full, rows * kKVDim * 2);
            zero_dev(e.qr_full, rows * kQLora * 2);
            zero_dev(e.q_buf, rows * 24 * kHeadDim * 2);
            zero_dev(e.attn_packed, rows * 24 * kWindowBytes);
            zero_dev(e.packed_qkv, rows * kWindowBytes);
            zero_dev(e.topk_pos, rows * kIndexTopK * 4);
            zero_dev(e.cand_ids, rows * kCandidateBlocks * 4);
            if (e.main_hidden && !dfly)
                zero_dev(e.main_hidden,
                         rows * (dspine2 ? kDspine2AuxLayers : kMtpLayers) * kHidden * 2);
            zero_dev(e.hc_mix, rows * 24 * 4);
            zero_dev(e.hc_attn24, rows * 24 * 4);
            zero_dev(e.hc_ffn24, rows * 24 * 4);
            zero_dev(e.gate_ids, rows * 6 * 4);
            zero_dev(e.gate_routes, rows * 6 * 4);
            zero_dev(e.gate_logits, rows * kExperts * 4);
            zero_dev(e.moe_f32, rows * kHidden * 4);
            zero_dev(e.index_q_packed, rows * 32 * 68);
            zero_dev(e.index_weights, rows * 32 * 4);
            zero_dev(e.index_lengths, rows * 4);
            zero_dev(e.index_q_bf16, rows * 4096 * 2);
            zero_dev(e.row_pos_dev, rows * 4);
            zero_dev(e.decode, sizeof(DecodeState));
            zero_dev(e.row_token_dev, rows * 4);
            zero_dev(e.row_embed_row_dev, rows * 4);
            zero_dev(e.row_kind_dev, rows);
            zero_dev(e.row_mask_dev, rows);
            zero_dev(e.attn_kv, kAttnKvBytes);
            zero_dev(e.attn_idx, kAttnIdxBytes);
            zero_dev(e.comp_in, rows * kKVDim * 2);
            zero_dev(e.comp_latent, rows * kKVDim * 2);
            zero_dev(e.comp_key, rows * kIndexDim * 2);
            zero_dev(e.comp_kv_f32, rows * kKVDim * 4);
            zero_dev(e.comp_gate_f32, rows * kKVDim * 4);
            zero_dev(e.comp_kv_pairs, rows * kKVDim * 4);
            zero_dev(e.comp_gate_pairs, rows * kKVDim * 4);
            zero_dev(e.group_start_dev, rows * 4);
            zero_dev(e.group_last_dev, rows * 4);
            zero_dev(e.dfly_topk_save, size_t(kSpecCompMaxRows) * 3 * kIndexTopK * 4);
            zero_dev(e.dfly_staged, size_t(3) * rows * kKVDim * 2);
            zero_dev(e.dspine2_u_state,
                     size_t(kDspine2Slots) * kDspine2Block * kDspine2SpineDim * sizeof(float));
            zero_dev(e.dspine2_cand_ids,
                     size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK * sizeof(uint32_t));
            zero_dev(e.dspine2_cand_vals,
                     size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK * sizeof(float));
            if (e.weights().dspine2) {
                const size_t tail_inter = size_t(e.weights().dspine2->tail_gate_proj.rows);
                zero_dev(e.dspine2_tail_gh,
                         size_t(kDspine2Slots) * (kDspine2Block - 1) * tail_inter * 2);
                zero_dev(e.dspine2_tail_uh,
                         size_t(kDspine2Slots) * (kDspine2Block - 1) * tail_inter * 2);
            }
            zero_dev(e.dspine2_tail_rms,
                     size_t(kDspine2Slots) * (kDspine2Block - 1) * sizeof(float));
            zero_dev(e.dspine2_swa_tmp, size_t(3) * kWindow * kKVDim * 2);
            zero_dev(e.spec_snap, kSpecSnapBytes);
            auto scrub_lane_scratch = [&](Engine *lane, Engine *other) {
                if (!lane) return;
                auto uniq = [&](void *p, size_t n, void *p0) {
                    if (p && p != p0) zero_dev(p, n);
                };
                uniq(lane->window_tmp, (kAttnBatchRows + kWindow) * kWindowBytes,
                     other ? other->window_tmp : nullptr);
                uniq(lane->moe_groups, 1u << 20, other ? other->moe_groups : nullptr);
                uniq(lane->moe_grouped_scratch, lane->moe_grouped_scratch_bytes,
                     other ? other->moe_grouped_scratch : nullptr);
                uniq(lane->moe_dedup_scratch, lane->moe_dedup_bytes,
                     other ? other->moe_dedup_scratch : nullptr);
                uniq(lane->moe_counts, kExperts * 4, other ? other->moe_counts : nullptr);
                uniq(lane->moe_offsets, (kExperts + 1) * 4, other ? other->moe_offsets : nullptr);
                uniq(lane->moe_jobs, kMoeGroupedMaxRows * kTopK * 4,
                     other ? other->moe_jobs : nullptr);
                uniq(lane->index_logits, kIndexLogitsBytes, other ? other->index_logits : nullptr);
                uniq(lane->coll_f32, 4u << 20, other ? other->coll_f32 : nullptr);
                uniq(lane->tmp_f32, lane->tmp_f32_bytes, other ? other->tmp_f32 : nullptr);
                uniq(lane->tmp_bf16, lane->tmp_bf16_bytes, other ? other->tmp_bf16 : nullptr);
                uniq(lane->tmp_u32, lane->tmp_u32_bytes, other ? other->tmp_u32 : nullptr);
                uniq(lane->attn_idx_batch, kAttnIdxBatchBytes,
                     other ? other->attn_idx_batch : nullptr);
                uniq(lane->seq_page_table_tmp, kSeqPageTableTmpBytes,
                     other ? other->seq_page_table_tmp : nullptr);
                uniq(lane->hc_counters, 256, other ? other->hc_counters : nullptr);
                uniq(lane->eng_embed, kEngramEmbedBytes, other ? other->eng_embed : nullptr);
                uniq(lane->eng_kv_bf16, kEngramKvBytes, other ? other->eng_kv_bf16 : nullptr);
                uniq(lane->eng_embed_all, kEngramEmbedAllBytes,
                     other ? other->eng_embed_all : nullptr);
                uniq(lane->eng_partial_f32, kEngramPartialF32Bytes,
                     other ? other->eng_partial_f32 : nullptr);
            };
            scrub_lane_scratch(&e, nullptr);
            scrub_lane_scratch(e.lane_b.get(), &e);
        }
    }

    // 7. Unconditional stream fence before scrubbing DMA host staging, releasing
    // revoked checkpoints, or scrubbing coherent RDMA transport pools.
    bool stream_synced = true;
    if (stream || e.fabric.rdma || e.host_gate_ids || e.host_gate_routes || e.host_job_rows ||
        e.host_job_routes || e.attention_batches || e.arg_host_buf ||
        e.prefetch.has_dma_buffers() ||
        e.p_raw_buf.capacity() || e.p_raw_batch_buf.capacity() || e.gather_stage_buf.capacity() ||
        e.dist_idx_buf.capacity() || (e.lane_b && e.lane_b->dist_idx_buf.capacity()) ||
        (e.mr_ffn_graphs && e.mr_ffn_graphs->executable_count()) ||
        e.dspine2_host_stage) {
        if (hipStreamSynchronize(stream) != hipSuccess) {
            stream_synced = false;
            if (hip_status == HM_ENGINE_OK) hip_status = HM_ENGINE_E_HIP;
        }
    }
    if (out_stream_synced) *out_stream_synced = stream_synced;
    const bool dma_safe = stream_synced && lane_b_synced;
    if (dma_safe) {
        constexpr size_t stage_bytes = size_t(kMaxRows) * kTopK * sizeof(uint32_t);
        if (e.host_gate_ids) explicit_bzero(e.host_gate_ids, stage_bytes);
        if (e.host_gate_routes) explicit_bzero(e.host_gate_routes, stage_bytes);
        if (e.host_job_rows) explicit_bzero(e.host_job_rows, stage_bytes);
        if (e.host_job_routes) explicit_bzero(e.host_job_routes, stage_bytes);
        if (e.attention_batches)
            explicit_bzero(e.attention_batches, size_t(2) * kLayers * sizeof(AttentionBatch));
        if (e.arg_host_buf)
            explicit_bzero(e.arg_host_buf, size_t(kMaxRows) * 2 * sizeof(uint32_t));
        if (e.dspine2_host_stage && e.dspine2_host_stage_bytes)
            explicit_bzero(e.dspine2_host_stage, e.dspine2_host_stage_bytes);
    }

    // Release revoked checkpoint pages ONLY after GPU wipe + stream fence succeed.
    if (hip_status == HM_ENGINE_OK && dma_safe) {
        for (unsigned id = 0; id < kPrefixSlots; ++id) {
            if (!revoked_cp[id]) continue;
            auto &cp = e.prefixes[id];
            bool pages_valid = true;
            for (auto page : cp.pages) {
                if (page >= e.kv_page_refcount.size() || !e.kv_page_refcount[page]) {
                    pages_valid = false;
                    break;
                }
            }
            if (pages_valid) {
                if (!discard_prefix(e, id)) precondition_violated = true;
            } else {
                precondition_violated = true;
                scrub_host_vec(cp.tail, false);
                scrub_host_vec(cp.pages, false);
                cp = {};
            }
        }
    } else {
        for (unsigned id = 0; id < kPrefixSlots; ++id) {
            if (!revoked_cp[id]) continue;
            auto &cp = e.prefixes[id];
            scrub_host_vec(cp.tail, false);
            explicit_bzero(cp.eng_hist, sizeof(cp.eng_hist));
        }
    }

    // 8. Shared owner scrubs plan/DMA staging across full retained capacity.
    scrub_host_staging(e, dma_safe);
    if (!e.prefetch.scrub(dma_safe)) precondition_violated = true;
    scrub_orphaned_side_maps(e);
    if (hip_status != HM_ENGINE_OK) return hip_status;
    return precondition_violated ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
}

// A pending rank-zero attach pins its checkpoint on every worker through StepPlan.
// After restore each reader owns page references and the checkpoint is evictable.
static uint32_t reclaim(Engine &e, bool for_write) {
    uint32_t oldest = kNoPrefix;
    for (unsigned id = 0; id < kPrefixSlots; ++id) {
        if (e.plan.pinned(id)) continue;
        const auto &cp = e.prefixes[id];
        if (cp.pages.empty()) {
            if (for_write) return id;
            continue;
        }
        if (oldest == kNoPrefix || cp.used < e.prefixes[oldest].used) oldest = id;
    }
    if (oldest != kNoPrefix && !discard_prefix(e,oldest)) {
        // kNoPrefix means no eligible slot. An unsafe victim must abort this step.
        e.fabric_fatal = true;
        return UINT32_MAX;
    }
    return oldest;
}

uint32_t acquire_page(Engine &e) {
    while (e.kv_free_pages.empty())
        if (reclaim(e, false) >= kNoPrefix) return UINT32_MAX;
    auto page = e.kv_free_pages.back();
    e.kv_free_pages.pop_back();
    e.kv_page_refcount[page] = 1;
    return page;
}

bool chain_page(PrefixDigest &digest, const uint32_t *tokens) {
    std::array<uint8_t, SHA256_DIGEST_LENGTH + kWindow*sizeof(uint32_t)> block;
    std::memcpy(block.data(), digest.data(), digest.size());
    std::memcpy(block.data()+digest.size(), tokens, kWindow*sizeof(uint32_t));
    return SHA256(block.data(), block.size(), digest.data()) != nullptr;
}

uint32_t find_prefix(const Engine &e, uint64_t scope, const uint32_t *tokens, uint32_t count) {
    uint32_t best = kNoPrefix, longest = 0;
    for (const auto &cp : e.prefixes)
        if (cp.key.scope == scope) longest = std::max(longest, uint32_t(cp.pages.size()));
    PrefixKey key{scope};
    for (uint32_t n = 1; n <= longest && n*kWindow < count; ++n) {
        if (!chain_page(key.digest, tokens + (n-1)*kWindow)) return UINT32_MAX;
        for (unsigned id = 0; id < kPrefixSlots; ++id) {
            const auto &cp = e.prefixes[id];
            if (cp.pages.size() == n && cp.key == key) {
                best = id;
                break;
            }
        }
    }
    return best;
}

uint32_t reserve_prefix(Engine &e, const SeqState &s) {
    for (auto &cp : e.prefixes) {
        if (!cp.pages.empty() && cp.key == s.prefix && cp.token_end == s.history.end) {
            cp.used = ++e.prefix_clock;
            return kNoPrefix;
        }
    }
    auto id = reclaim(e, true);
    if (id < kNoPrefix) {
        const uint32_t token_end = s.history.end;
        uint32_t first = std::max(s.history.begin, token_end - std::min(32768u, token_end));
        std::vector<uint32_t> tail;
        tail.reserve(token_end - first);
        for (; first < token_end; ++first) tail.push_back(s.history.at(first));
        auto &cp = e.prefixes[id];
        scrub_host_vec(cp.tail, false);
        cp.tail = std::move(tail);
        cp.key = s.prefix;
        cp.key.scope.open = nullptr;
        cp.token_end = token_end;
        cp.hist_lo = cp.hist_hi = cp.hist_owner = 0;
        cp.hist_end = 0;
        cp.hist_valid = 0;
        if (e.spec_telemetry.synthetic_decisions_enabled() &&
            s.history.chain_state == 1 && s.history.end == token_end &&
            s.history.chain_owner == s.prefix.scope.persistent()) {
            cp.hist_lo = s.history.chain_lo;
            cp.hist_hi = s.history.chain_hi;
            cp.hist_owner = s.history.chain_owner;
            cp.hist_end = token_end;
            cp.hist_valid = 1;
        }
        std::copy_n(s.eng_hist, 3, cp.eng_hist);
        e.plan.pin(id);
    }
    return id;
}

void pin_prefix(Engine &e, const SeqState &s, uint32_t id) {
    auto &cp = e.prefixes[id];
    cp.pages.assign(s.pages.begin(), s.pages.begin()+cp.token_end/kWindow);
    for (auto page : cp.pages) ++e.kv_page_refcount.at(page);
    cp.used = ++e.prefix_clock;
}

void share_prefix(Engine &e, SeqState &s, uint32_t id) {
    auto &cp = e.prefixes[id];
    s.history.reset_ring();
    s.history.begin = s.history.end = cp.token_end-uint32_t(cp.tail.size());
    for (auto token : cp.tail) s.history.append(token, e.suffix_limit != 0, false);
    if (e.spec_telemetry.synthetic_decisions_enabled()) {
        s.history.chain_lo = cp.hist_lo;
        s.history.chain_hi = cp.hist_hi;
        s.history.chain_owner = cp.hist_owner;
        s.history.chain_state = cp.hist_valid ? 1 : 2;
    }
    s.processed = cp.token_end;
    s.prefix = cp.key;
    s.prefix.scope.close();
    std::copy_n(cp.eng_hist, 3, s.eng_hist);
    std::copy(cp.pages.begin(), cp.pages.end(), s.pages.begin());
    for (auto page : cp.pages) ++e.kv_page_refcount.at(page);
    cp.used = ++e.prefix_clock;
}

hm_engine_status_t restore_prefix(Engine &e, SeqState &s, const SlotMeta &slot) {
    const auto &request = slot.prefix;
    const bool synthetic = e.spec_telemetry.synthetic_decisions_enabled();
    s.consume_prefix_view();
    s.prefix.scope.bind(request.scope);
    s.prefix.digest.fill(0);
    s.cuts = request.cuts;
    s.prefix_end = request.target > slot.pos ? request.target : 0;
    const auto id = request.id;
    s.prefix_start = id != kNoPrefix ? slot.pos : 0;
    if (id == kNoPrefix) {
        if (slot.pos != 0) return HM_ENGINE_E_PROTOCOL;
        if (synthetic) {
            s.history.chain_lo = s.history.chain_hi = 0;
            s.history.chain_owner = request.scope;
            s.history.chain_state = (s.history.end || s.history.begin) ? 2u : 0u;
        }
        s.open_prefix_view(slot.pos, slot.token_count, request.target);
        return HM_ENGINE_OK;
    }
    if (id >= kPrefixSlots || !(e.plan.pinned(id)) || s.processed ||
        !slot.pos || slot.pos > request.target) return HM_ENGINE_E_PROTOCOL;
    if (synthetic && (s.history.end || s.history.begin)) return HM_ENGINE_E_PROTOCOL;
    const auto &cp = e.prefixes[id];
    if (cp.key.scope.persistent() != request.scope || cp.pages.size()*kWindow != slot.pos ||
        cp.token_end != slot.pos) return HM_ENGINE_E_PROTOCOL;
    if (synthetic &&
        (!cp.hist_valid || cp.hist_owner != request.scope || cp.hist_end != cp.token_end))
        return HM_ENGINE_E_PROTOCOL;
    share_prefix(e, s, id);
    s.open_prefix_view(slot.pos, slot.token_count, request.target);
    const auto *src = e.prefix_data(id);
    auto stream = static_cast<hipStream_t>(e.stream);
    auto copy = [&](void *dst, size_t offset, size_t bytes) {
        return hipMemcpyAsync(dst, src+offset, bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess;
    };
    if (hipMemcpyAsync(e.page_table_dev + size_t(s.slot)*kPageTableStride, s.pages.data(),
                       cp.pages.size()*4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        !copy(e.window_ring + size_t(s.slot)*kSpecSnapWinBytes, 0, kSpecSnapWinBytes) ||
        !copy(e.comp_state + size_t(s.slot)*3*4*kKVDim, kSpecSnapWinBytes, kSpecSnapCompBytes))
        return HM_ENGINE_E_HIP;
    if (e.w.has_ext_draft()) {
        if (!copy(s.dfly_prev_x_norm, kPrefixDraftOffset, kHidden*2) ||
            !copy(s.dfly_prev_topk, kPrefixDraftOffset+kHidden*2, 3*kIndexTopK*4) ||
            !copy(e.dfly_window + size_t(s.slot)*3*kWindow*kKVDim, kPrefixDflyWindow, kDflyWindowBytes))
            return HM_ENGINE_E_HIP;
        s.dfly_prev_pos = s.processed-1;
        s.dfly_prev_valid = true;
    } else if (!copy(e.mtp_ring + size_t(s.slot)*kPrefixMtpBytes, kPrefixDraftOffset, kPrefixMtpBytes)) {
        return HM_ENGINE_E_HIP;
    }
    return HM_ENGINE_OK;
}

// The window, compression pairs, draft indices and Engram history are captured
// where they are produced. Only the final normalized hidden row is still needed.
hm_engine_status_t capture_prefix(Engine &e, SeqState &s, uint32_t id, uint32_t row) {
    if (e.w.dfly && hipMemcpyAsync(e.prefix_data(id)+kPrefixDraftOffset,
                                  e.x_norm + size_t(row)*kHidden, kHidden*2,
                                  hipMemcpyDeviceToDevice, static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    pin_prefix(e, s, id);
    if (e.snapshots) e.captured[id/64] |= uint64_t(1) << (id%64);
    return HM_ENGINE_OK;
}

} // namespace hmrt
