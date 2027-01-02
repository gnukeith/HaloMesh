#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>
#include <openssl/sha.h>
#include <stdexcept>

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

static void discard_prefix(Engine &e, unsigned id) {
    snapshot_retire(e,id);
    e.captured[id/64] &= ~(uint64_t(1) << (id%64));
    auto &cp = e.prefixes[id];
    for (auto page : cp.pages) release_page(e,page);
    cp = {};
}

void purge_prefixes(Engine &e, uint64_t scope) {
    for (auto &baseline : e.baselines)
        if (baseline.scope == scope) baseline = {};
    std::erase_if(e.pending_prefix,[&](const auto &p) { return p.second.scope == scope; });
    // Active readers keep their own page references. Cancel future capture
    // for this request so a later prefill chunk cannot republish the prefix.
    for (auto &[id,seq] : e.seqs) {
        if (seq->prefix.scope != scope) continue;
        seq->prefix_end = 0;
        seq->cuts = {};
        seq->captures = {};
        seq->prefix = {};
    }
    for (unsigned id = 0; id < kPrefixSlots; ++id)
        if (e.prefixes[id].key.scope == scope) discard_prefix(e,id);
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
    if (oldest != kNoPrefix) discard_prefix(e,oldest);
    return oldest;
}

uint32_t acquire_page(Engine &e) {
    while (e.kv_free_pages.empty())
        if (reclaim(e, false) == kNoPrefix) return UINT32_MAX;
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
    if (id != kNoPrefix) {
        e.plan.pin(id);
        auto &cp = e.prefixes[id];
        cp.key = s.prefix;
        cp.token_end = s.history.end;
        uint32_t first = std::max(s.history.begin,cp.token_end-std::min(32768u,cp.token_end));
        cp.tail.reserve(cp.token_end-first);
        for (; first < cp.token_end; ++first) cp.tail.push_back(s.history.at(first));
        std::copy_n(s.eng_hist, 3, cp.eng_hist);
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
    s.history = {};
    s.history.begin = s.history.end = cp.token_end-uint32_t(cp.tail.size());
    for (auto token : cp.tail) s.history.append(token, e.suffix_limit != 0);
    s.processed = cp.token_end;
    s.prefix = cp.key;
    std::copy_n(cp.eng_hist, 3, s.eng_hist);
    std::copy(cp.pages.begin(), cp.pages.end(), s.pages.begin());
    for (auto page : cp.pages) ++e.kv_page_refcount.at(page);
    cp.used = ++e.prefix_clock;
}

hm_engine_status_t restore_prefix(Engine &e, SeqState &s, const SlotMeta &slot) {
    const auto &request = slot.prefix;
    s.prefix.scope = request.scope;
    s.cuts = request.cuts;
    s.prefix_end = request.target > slot.pos ? request.target : 0;
    const auto id = request.id;
    s.prefix_start = id != kNoPrefix ? slot.pos : 0;
    if (id == kNoPrefix) return slot.pos == 0 ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
    if (id >= kPrefixSlots || !(e.plan.pinned(id)) || s.processed ||
        !slot.pos || slot.pos > request.target) return HM_ENGINE_E_PROTOCOL;
    const auto &cp = e.prefixes[id];
    if (cp.key.scope != request.scope || cp.pages.size()*kWindow != slot.pos ||
        cp.token_end != slot.pos) return HM_ENGINE_E_PROTOCOL;
    share_prefix(e, s, id);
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
    if (e.w.dfly) {
        if (!copy(s.dfly_prev_x_norm, kPrefixDraftOffset, kHidden*2) ||
            !copy(s.dfly_prev_topk, kPrefixDraftOffset+kHidden*2, 3*kIndexTopK*4) ||
            !copy(e.dfly_window + size_t(s.slot)*3*kWindow*kKVDim, kPrefixDflyWindow, kDflyWindowBytes))
            return HM_ENGINE_E_HIP;
        s.dfly_prev_pos = s.processed-1;
        s.dfly_prev_valid = true;
    } else if (e.w.has_mtp() &&
               !copy(e.mtp_ring + size_t(s.slot)*kPrefixMtpBytes, kPrefixDraftOffset, kPrefixMtpBytes)) {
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
