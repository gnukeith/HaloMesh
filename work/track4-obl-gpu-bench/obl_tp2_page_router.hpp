#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace halomesh::track4 {

// Matches kernels/include/halomesh_engine.h error codes.
enum class GStatus : uint32_t {
    Ok = 0,
    Invalid = 1,
    Capacity = 7,
    AuthMismatch = 9,
    NonFinite = 10,
};

inline bool is_known_g_status(uint32_t raw) noexcept {
    switch (static_cast<GStatus>(raw)) {
        case GStatus::Ok:
        case GStatus::Invalid:
        case GStatus::Capacity:
        case GStatus::AuthMismatch:
        case GStatus::NonFinite:
            return true;
        default:
            return false;
    }
}

inline GStatus normalize_g_status(uint32_t raw) noexcept {
    return is_known_g_status(raw) ? static_cast<GStatus>(raw) : GStatus::Invalid;
}

inline constexpr uint32_t kWorldSize = 3u;
inline constexpr uint32_t kDefaultPageTokens = 128u;
inline constexpr uint32_t kDefaultBlockTokens = 8u;
inline constexpr uint32_t kDefaultShortlistK = 2048u;
inline constexpr uint32_t kKvRowBytesG = 528u; // 512 B FP8 KV + 16 B scales
inline constexpr uint32_t kEmptySentinelId = std::numeric_limits<uint32_t>::max();
inline constexpr uint8_t kPoisonByte = 0xDEu;

inline constexpr uint32_t kGIndexFlagOwnsPinnedBlock = 1u << 0;
inline constexpr uint32_t kGIndexFlagEmptyOwner = 1u << 1;

struct ModelDigest {
    std::array<uint8_t, 32> bytes{};
    bool operator==(const ModelDigest &) const = default;
};

struct PlacementRatio {
    std::array<uint64_t, kWorldSize> weights{1, 1, 1};
    const char *name = "equal-stripe";

    static constexpr PlacementRatio equal_stripe() noexcept {
        return PlacementRatio{{1, 1, 1}, "equal-stripe"};
    }

    // Fixed target-tier interleaved ratio from A41 balance-tp2 S=8 cap=110 (11176 / 7472 / 7472).
    // GCD=8 reduces the exact period to 3265 pages (1397 / 934 / 934) per session so S=1 stays balanced.
    static constexpr PlacementRatio balance_tp2_s8_cap110() noexcept {
        return PlacementRatio{{1397, 934, 934}, "balance-tp2-s8-cap110"};
    }

    // Fixed target-tier interleaved ratio from A41 balance-tp2 S=16 cap=122 (19963 / 15996 / 16281).
    static constexpr PlacementRatio balance_tp2_s16_cap122() noexcept {
        return PlacementRatio{{19963, 15996, 16281}, "balance-tp2-s16-cap122"};
    }

    constexpr uint64_t total_weight() const noexcept {
        return weights[0] + weights[1] + weights[2];
    }

    constexpr bool valid() const noexcept {
        constexpr uint64_t kMaxTotal =
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 2);
        uint64_t sum = 0;
        for (uint64_t w : weights) {
            if (w > kMaxTotal - sum) return false;
            sum += w;
        }
        return sum > 0;
    }
};

// Deterministic O(1) hierarchical Bresenham owner schedule for a fixed ratio.
// Preserves exact per-period rank counts without recomputing quotas from live S.
class FixedInterleaver {
public:
    explicit FixedInterleaver(const PlacementRatio &ratio) noexcept : ratio_(ratio) {}

    bool valid() const noexcept { return ratio_.valid(); }

    uint32_t owner_for_index(uint64_t index) const noexcept {
        if (!ratio_.valid()) return 0u;
        const uint64_t total = ratio_.total_weight();
        return owner_for_mod_index(index % total, total);
    }

    uint32_t owner_for_offset(uint64_t base, uint64_t offset) const noexcept {
        if (!ratio_.valid()) return 0u;
        const uint64_t total = ratio_.total_weight();
        const uint64_t b = base % total;
        const uint64_t o = offset % total;
        const uint64_t mod = (b >= total - o) ? (b - (total - o)) : (b + o);
        return owner_for_mod_index(mod, total);
    }

    std::vector<uint32_t> schedule(uint64_t count, uint64_t start_index = 0) const {
        std::vector<uint32_t> out;
        if (!valid()) return out;
        out.reserve(static_cast<size_t>(count));
        const uint64_t total = ratio_.total_weight();
        uint64_t k = start_index % total;
        for (uint64_t i = 0; i < count; ++i) {
            out.push_back(owner_for_mod_index(k, total));
            k = (k + 1u == total) ? 0u : (k + 1u);
        }
        return out;
    }

private:
    // Exact ceil(a * b / m) for m > 0, a <= m, b <= m using portable 64x64->128 math.
    static constexpr uint64_t mul_div_ceil(uint64_t a, uint64_t b, uint64_t m) noexcept {
        const uint64_t a_lo = a & 0xFFFFFFFFull;
        const uint64_t a_hi = a >> 32;
        const uint64_t b_lo = b & 0xFFFFFFFFull;
        const uint64_t b_hi = b >> 32;
        const uint64_t p0 = a_lo * b_lo;
        const uint64_t p1 = a_lo * b_hi;
        const uint64_t p2 = a_hi * b_lo;
        const uint64_t p3 = a_hi * b_hi;
        const uint64_t mid = (p0 >> 32) + (p1 & 0xFFFFFFFFull) + (p2 & 0xFFFFFFFFull);
        uint64_t lo = (p0 & 0xFFFFFFFFull) | (mid << 32);
        uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
        const uint64_t add = m - 1u;
        lo += add;
        if (lo < add) hi += 1u;
        uint64_t rem = hi % m;
        uint64_t q = 0;
        for (int i = 63; i >= 0; --i) {
            const uint64_t bit = (lo >> i) & 1u;
            const bool carry = (rem >> 63) != 0u;
            rem = (rem << 1) | bit;
            if (carry || rem >= m) {
                rem -= m;
                q |= (1ull << i);
            }
        }
        return q;
    }

    uint32_t owner_for_mod_index(uint64_t k, uint64_t total) const noexcept {
        if (ratio_.weights[0] == ratio_.weights[1] && ratio_.weights[1] == ratio_.weights[2]) {
            return static_cast<uint32_t>(k % kWorldSize);
        }
        const uint64_t w0 = ratio_.weights[0];
        const uint64_t w1 = ratio_.weights[1];
        const uint64_t w2 = ratio_.weights[2];
        const uint64_t c0_k = mul_div_ceil(k, w0, total);
        const uint64_t c0_next = mul_div_ceil(k + 1u, w0, total);
        if (c0_next > c0_k) return 0u;
        const uint64_t w12 = w1 + w2;
        if (w12 == 0u) return 0u;
        const uint64_t m = k - c0_k;
        const uint64_t c1_m = mul_div_ceil(m, w1, w12);
        const uint64_t c1_next = mul_div_ceil(m + 1u, w1, w12);
        return (c1_next > c1_m) ? 1u : 2u;
    }

    PlacementRatio ratio_;
};

struct RouterConfig {
    uint32_t page_tokens = kDefaultPageTokens;
    uint32_t block_tokens = kDefaultBlockTokens;
    uint32_t shortlist_k = kDefaultShortlistK;
    uint32_t max_context_tokens = 409600u;
    uint32_t kv_row_bytes = kKvRowBytesG;
    std::array<uint32_t, kWorldSize> rank_page_caps{4096, 4096, 4096};
    PlacementRatio ratio = PlacementRatio::equal_stripe();
    bool allocate_kv_storage = true;
};

struct PageHandle {
    uint32_t owner = 0;
    uint32_t slot = 0;
    uint64_t generation = 0;
    bool operator==(const PageHandle &) const = default;
};

struct PageMeta {
    uint64_t tenant_id = 0;
    ModelDigest model_digest{};
    uint64_t session_id = 0;
    uint32_t logical_page = 0;
    uint32_t owner = 0;
    uint32_t slot = 0;
    uint64_t generation = 1;
    uint32_t refcount = 0;
    uint32_t in_flight_readers = 0;
    uint32_t valid_tokens = 0;
    bool live = false;
    bool poisoned = false;
    bool pending_reclaim = false;
    bool cow_reserved = false;
};

struct SessionBinding {
    uint64_t tenant_id = 0;
    ModelDigest model_digest{};
    uint64_t session_id = 0;
    uint64_t generation = 0;
};

struct SessionState {
    SessionBinding binding{};
    uint32_t seq_len = 0;
    uint64_t placement_phase = 0;
    std::vector<PageHandle> pages;
    bool has_cow_reserve = false;
    PageHandle cow_reserve{};
};

class SingleOwnerPageRouter {
public:
    static GStatus create(const RouterConfig &cfg, SingleOwnerPageRouter &out) {
        if (cfg.page_tokens == 0 || cfg.block_tokens == 0 || cfg.shortlist_k == 0 ||
            cfg.page_tokens % cfg.block_tokens != 0 || cfg.max_context_tokens == 0 ||
            !cfg.ratio.valid()) {
            return GStatus::Invalid;
        }
        SingleOwnerPageRouter router;
        router.cfg_ = cfg;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            const uint32_t cap = cfg.rank_page_caps[r];
            if constexpr (sizeof(size_t) < 8) {
                if (size_t(cap) > std::numeric_limits<size_t>::max() / sizeof(PageMeta)) {
                    return GStatus::Invalid;
                }
            }
            if (size_t(cfg.page_tokens) > std::numeric_limits<size_t>::max() / sizeof(float)) {
                return GStatus::Invalid;
            }
            const size_t score_page_bytes = size_t(cfg.page_tokens) * sizeof(float);
            if (cap > 0 && score_page_bytes > std::numeric_limits<size_t>::max() / cap) {
                return GStatus::Invalid;
            }
            if (cfg.allocate_kv_storage && cfg.kv_row_bytes > 0) {
                if (size_t(cfg.page_tokens) > std::numeric_limits<size_t>::max() / cfg.kv_row_bytes) {
                    return GStatus::Invalid;
                }
                const size_t stride = size_t(cfg.page_tokens) * cfg.kv_row_bytes;
                if (cap > 0 && stride > std::numeric_limits<size_t>::max() / cap) {
                    return GStatus::Invalid;
                }
            }
        }
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            const uint32_t cap = cfg.rank_page_caps[r];
            router.pages_[r].resize(cap);
            router.free_lists_[r].reserve(cap);
            // Push in reverse so slot 0 is allocated first.
            for (uint32_t s = cap; s > 0; --s) {
                const uint32_t slot = s - 1;
                router.pages_[r][slot].owner = r;
                router.pages_[r][slot].slot = slot;
                router.pages_[r][slot].generation = 1;
                router.free_lists_[r].push_back(slot);
            }
            if (cfg.allocate_kv_storage && cfg.kv_row_bytes > 0) {
                const size_t stride = size_t(cfg.page_tokens) * cfg.kv_row_bytes;
                router.kv_storage_[r].assign(size_t(cap) * stride, 0u);
            }
            router.scores_[r].assign(size_t(cap) * cfg.page_tokens, 0.0f);
        }
        out = std::move(router);
        return GStatus::Ok;
    }

    const RouterConfig &config() const noexcept { return cfg_; }

    uint32_t free_pages(uint32_t rank) const noexcept {
        if (rank >= kWorldSize) return 0u;
        return static_cast<uint32_t>(free_lists_[rank].size());
    }

    uint32_t used_pages(uint32_t rank) const noexcept {
        if (rank >= kWorldSize) return 0u;
        return cfg_.rank_page_caps[rank] - free_pages(rank);
    }

    const PageMeta *inspect_page(const PageHandle &h) const noexcept {
        if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return nullptr;
        return &pages_[h.owner][h.slot];
    }

    std::array<uint32_t, kWorldSize> session_owner_counts(const SessionBinding &binding) const noexcept {
        std::array<uint32_t, kWorldSize> counts{0, 0, 0};
        const SessionState *st = find_authorized_session(binding);
        if (!st) return counts;
        for (const PageHandle &h : st->pages) {
            if (h.owner < kWorldSize) counts[h.owner]++;
        }
        return counts;
    }

    GStatus create_session(uint64_t tenant_id, const ModelDigest &model_digest, uint64_t session_id,
                           uint32_t initial_tokens, uint64_t placement_phase,
                           SessionBinding &out_binding) {
        out_binding = {};
        if (sessions_.contains(session_id) || initial_tokens > cfg_.max_context_tokens) {
            return GStatus::Invalid;
        }
        const uint64_t needed_pages_u64 = pages_for_tokens(initial_tokens);
        if (needed_pages_u64 > std::numeric_limits<uint32_t>::max()) {
            return GStatus::Invalid;
        }
        uint64_t total_free = 0;
        for (uint32_t r = 0; r < kWorldSize; ++r) total_free += free_lists_[r].size();
        if (needed_pages_u64 > total_free) {
            return GStatus::Capacity;
        }
        const uint32_t needed_pages = static_cast<uint32_t>(needed_pages_u64);
        FixedInterleaver interleaver(cfg_.ratio);
        const std::vector<uint32_t> owners = interleaver.schedule(needed_pages, placement_phase);

        std::array<uint32_t, kWorldSize> demand{0, 0, 0};
        for (uint32_t owner : owners) demand[owner]++;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            if (demand[r] > free_lists_[r].size()) return GStatus::Capacity;
        }

        const uint64_t sess_gen = next_session_gen_++;
        SessionState st;
        st.binding = SessionBinding{tenant_id, model_digest, session_id, sess_gen};
        st.seq_len = initial_tokens;
        st.placement_phase = placement_phase;
        st.pages.reserve(needed_pages);

        for (uint32_t p = 0; p < needed_pages; ++p) {
            const uint32_t owner = owners[p];
            const uint32_t valid = tokens_in_page(initial_tokens, p);
            st.pages.push_back(alloc_slot(owner, tenant_id, model_digest, session_id, p, valid));
        }

        out_binding = st.binding;
        sessions_.emplace(session_id, std::move(st));
        return GStatus::Ok;
    }

    GStatus write_token(const SessionBinding &binding, uint32_t global_pos, float score,
                        const uint8_t *kv_row_opt) {
        SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (global_pos >= st->seq_len) return GStatus::Invalid;
        const uint32_t lp = global_pos / cfg_.page_tokens;
        const uint32_t off = global_pos % cfg_.page_tokens;
        if (lp >= st->pages.size()) return GStatus::Invalid;
        PageHandle &h = st->pages[lp];
        if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return GStatus::Invalid;
        PageMeta &m = pages_[h.owner][h.slot];
        if (!m.live || m.poisoned || m.pending_reclaim || m.generation != h.generation ||
            m.tenant_id != binding.tenant_id || m.model_digest != binding.model_digest) {
            return GStatus::AuthMismatch;
        }
        if (m.refcount > 1) return GStatus::Capacity; // Must CoW before mutating shared page.
        scores_[h.owner][size_t(h.slot) * cfg_.page_tokens + off] = score;
        if (kv_row_opt && cfg_.allocate_kv_storage && cfg_.kv_row_bytes > 0) {
            uint8_t *dst = kv_ptr(h.owner, h.slot, off);
            std::memcpy(dst, kv_row_opt, cfg_.kv_row_bytes);
        }
        return GStatus::Ok;
    }

    GStatus fork_session(const SessionBinding &src, uint64_t new_session_id,
                         SessionBinding &out_binding) {
        out_binding = {};
        SessionState *parent = find_authorized_session(src);
        if (!parent) return GStatus::AuthMismatch;
        if (sessions_.contains(new_session_id)) return GStatus::Invalid;

        SessionState child;
        child.binding = SessionBinding{src.tenant_id, src.model_digest, new_session_id,
                                       next_session_gen_++};
        child.seq_len = parent->seq_len;
        child.placement_phase = parent->placement_phase;
        child.pages = parent->pages;
        for (const PageHandle &h : child.pages) {
            pages_[h.owner][h.slot].refcount++;
        }
        out_binding = child.binding;
        sessions_.emplace(new_session_id, std::move(child));
        return GStatus::Ok;
    }

    // Reserve a single CoW slot on the tail page's owner rank before mutating a shared tail.
    GStatus reserve_cow_tail(const SessionBinding &binding) {
        SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (st->pages.empty()) return GStatus::Invalid;
        if (st->has_cow_reserve) return GStatus::Ok;
        const PageHandle &tail = st->pages.back();
        if (free_lists_[tail.owner].empty()) return GStatus::Capacity;
        const uint32_t slot = free_lists_[tail.owner].back();
        free_lists_[tail.owner].pop_back();
        PageMeta &m = pages_[tail.owner][slot];
        m.tenant_id = binding.tenant_id;
        m.model_digest = binding.model_digest;
        m.session_id = binding.session_id;
        m.logical_page = static_cast<uint32_t>(st->pages.size() - 1);
        m.refcount = 1;
        m.in_flight_readers = 0;
        m.valid_tokens = 0;
        m.live = false;
        m.poisoned = false;
        m.pending_reclaim = false;
        m.cow_reserved = true;
        st->has_cow_reserve = true;
        st->cow_reserve = PageHandle{tail.owner, slot, m.generation};
        return GStatus::Ok;
    }

    GStatus append_token(const SessionBinding &binding, float score, const uint8_t *kv_row_opt) {
        SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (st->seq_len >= cfg_.max_context_tokens) return GStatus::Capacity;

        const uint32_t global_pos = st->seq_len;
        const uint32_t lp = global_pos / cfg_.page_tokens;
        const uint32_t off = global_pos % cfg_.page_tokens;

        if (off == 0) {
            FixedInterleaver interleaver(cfg_.ratio);
            const uint32_t owner = interleaver.owner_for_offset(st->placement_phase, lp);
            if (free_lists_[owner].empty()) return GStatus::Capacity;
            if (st->has_cow_reserve) {
                PageMeta &rm = pages_[st->cow_reserve.owner][st->cow_reserve.slot];
                rm.refcount = 0;
                rm.cow_reserved = false;
                poison_and_reclaim(rm);
                st->has_cow_reserve = false;
                st->cow_reserve = {};
            }
            PageHandle h = alloc_slot(owner, binding.tenant_id, binding.model_digest,
                                      binding.session_id, lp, 1);
            st->pages.push_back(h);
            st->seq_len++;
            scores_[h.owner][size_t(h.slot) * cfg_.page_tokens] = score;
            if (kv_row_opt && cfg_.allocate_kv_storage && cfg_.kv_row_bytes > 0) {
                std::memcpy(kv_ptr(h.owner, h.slot, 0), kv_row_opt, cfg_.kv_row_bytes);
            }
            return GStatus::Ok;
        }

        if (st->pages.empty()) return GStatus::Invalid;
        PageHandle tail = st->pages.back();
        if (tail.owner >= kWorldSize || tail.slot >= cfg_.rank_page_caps[tail.owner]) {
            return GStatus::Invalid;
        }
        PageMeta &tm = pages_[tail.owner][tail.slot];
        if (tm.refcount > 1) {
            if (!st->has_cow_reserve || st->cow_reserve.owner != tail.owner) {
                return GStatus::Capacity;
            }
            // Promote pre-reserved CoW slot, copy valid prefix, decrement shared page refcount.
            PageHandle fresh = st->cow_reserve;
            if (fresh.owner >= kWorldSize || fresh.slot >= cfg_.rank_page_caps[fresh.owner]) {
                return GStatus::Invalid;
            }
            PageMeta &fm = pages_[fresh.owner][fresh.slot];
            fm.cow_reserved = false;
            fm.live = true;
            fm.valid_tokens = off + 1;
            const size_t src_base = size_t(tail.slot) * cfg_.page_tokens;
            const size_t dst_base = size_t(fresh.slot) * cfg_.page_tokens;
            std::copy_n(scores_[tail.owner].data() + src_base, off,
                        scores_[fresh.owner].data() + dst_base);
            if (cfg_.allocate_kv_storage && cfg_.kv_row_bytes > 0) {
                std::memcpy(kv_ptr(fresh.owner, fresh.slot, 0), kv_ptr(tail.owner, tail.slot, 0),
                            size_t(off) * cfg_.kv_row_bytes);
            }
            st->has_cow_reserve = false;
            st->cow_reserve = {};
            st->pages.back() = fresh;
            release_page_ref(tail);
            tail = fresh;
        } else {
            tm.valid_tokens = off + 1;
        }
        st->seq_len++;
        scores_[tail.owner][size_t(tail.slot) * cfg_.page_tokens + off] = score;
        if (kv_row_opt && cfg_.allocate_kv_storage && cfg_.kv_row_bytes > 0) {
            std::memcpy(kv_ptr(tail.owner, tail.slot, off), kv_row_opt, cfg_.kv_row_bytes);
        }
        return GStatus::Ok;
    }

    GStatus acquire_reader(const SessionBinding &binding, const PageHandle &h,
                           uint64_t &out_reader_token) {
        out_reader_token = 0;
        const SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return GStatus::Invalid;
        PageMeta &m = pages_[h.owner][h.slot];
        if (!m.live || m.poisoned || m.pending_reclaim || m.generation != h.generation ||
            m.tenant_id != binding.tenant_id || m.model_digest != binding.model_digest) {
            return GStatus::AuthMismatch;
        }
        // O(1) session membership check blocks unrelated same-tenant sessions while permitting forks.
        if (m.logical_page >= st->pages.size() || st->pages[m.logical_page] != h) {
            return GStatus::AuthMismatch;
        }
        if (next_reader_token_ == 0) next_reader_token_ = 1;
        const uint64_t token = next_reader_token_++;
        active_readers_.emplace(token, ReaderLease{h, binding});
        m.in_flight_readers++;
        out_reader_token = token;
        return GStatus::Ok;
    }

    GStatus release_reader(const SessionBinding &binding, const PageHandle &h,
                           uint64_t reader_token) {
        if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return GStatus::Invalid;
        PageMeta &m = pages_[h.owner][h.slot];
        auto it = active_readers_.find(reader_token);
        if (reader_token == 0 || it == active_readers_.end()) {
            if (m.generation != h.generation || m.in_flight_readers == 0) return GStatus::Invalid;
            return GStatus::AuthMismatch;
        }
        const ReaderLease &lease = it->second;
        if (lease.handle != h || lease.binding.tenant_id != binding.tenant_id ||
            lease.binding.session_id != binding.session_id ||
            lease.binding.generation != binding.generation ||
            lease.binding.model_digest != binding.model_digest) {
            return GStatus::AuthMismatch;
        }
        if (m.generation != h.generation || m.in_flight_readers == 0) return GStatus::Invalid;
        active_readers_.erase(it);
        m.in_flight_readers--;
        if (m.pending_reclaim && m.refcount == 0 && m.in_flight_readers == 0) {
            poison_and_reclaim(m);
        }
        return GStatus::Ok;
    }

    GStatus release_session(const SessionBinding &binding) {
        SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (st->has_cow_reserve) {
            PageMeta &rm = pages_[st->cow_reserve.owner][st->cow_reserve.slot];
            if (rm.in_flight_readers != 0) return GStatus::Invalid;
            rm.refcount = 0;
            rm.cow_reserved = false;
            poison_and_reclaim(rm);
            st->has_cow_reserve = false;
            st->cow_reserve = {};
        }
        for (const PageHandle &h : st->pages) {
            release_page_ref(h);
        }
        sessions_.erase(binding.session_id);
        return GStatus::Ok;
    }

    GStatus read_score(const SessionBinding &binding, uint32_t global_pos, float &out_score) const {
        out_score = 0.0f;
        const SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (global_pos >= st->seq_len) return GStatus::Invalid;
        const uint32_t lp = global_pos / cfg_.page_tokens;
        const uint32_t off = global_pos % cfg_.page_tokens;
        if (lp >= st->pages.size()) return GStatus::Invalid;
        const PageHandle &h = st->pages[lp];
        if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return GStatus::Invalid;
        const PageMeta &m = pages_[h.owner][h.slot];
        if (!m.live || m.poisoned || m.pending_reclaim || m.generation != h.generation) {
            return GStatus::AuthMismatch;
        }
        out_score = scores_[h.owner][size_t(h.slot) * cfg_.page_tokens + off];
        return GStatus::Ok;
    }

    GStatus read_kv_row(const SessionBinding &binding, uint32_t global_pos,
                        std::vector<uint8_t> &out_row) const {
        out_row.clear();
        if (!cfg_.allocate_kv_storage || cfg_.kv_row_bytes == 0) return GStatus::Invalid;
        const SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (global_pos >= st->seq_len) return GStatus::Invalid;
        const uint32_t lp = global_pos / cfg_.page_tokens;
        const uint32_t off = global_pos % cfg_.page_tokens;
        if (lp >= st->pages.size()) return GStatus::Invalid;
        const PageHandle &h = st->pages[lp];
        if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return GStatus::Invalid;
        const PageMeta &m = pages_[h.owner][h.slot];
        if (!m.live || m.poisoned || m.pending_reclaim || m.generation != h.generation) {
            return GStatus::AuthMismatch;
        }
        out_row.resize(cfg_.kv_row_bytes);
        std::memcpy(out_row.data(), kv_ptr_const(h.owner, h.slot, off), cfg_.kv_row_bytes);
        return GStatus::Ok;
    }

    // Verify physical slot refcount conservation, reader leases, free-list disjointness, and inverse mapping.
    bool verify_inverse_bijection() const noexcept {
        std::array<std::vector<uint32_t>, kWorldSize> ref_counts;
        std::array<std::vector<uint32_t>, kWorldSize> reader_counts;
        std::array<std::vector<bool>, kWorldSize> reserved_marks;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            ref_counts[r].assign(cfg_.rank_page_caps[r], 0u);
            reader_counts[r].assign(cfg_.rank_page_caps[r], 0u);
            reserved_marks[r].assign(cfg_.rank_page_caps[r], false);
        }
        for (const auto &[tok, lease] : active_readers_) {
            (void)tok;
            const PageHandle &h = lease.handle;
            if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return false;
            const PageMeta &m = pages_[h.owner][h.slot];
            if (m.generation != h.generation || (!m.live && !m.pending_reclaim)) return false;
            reader_counts[h.owner][h.slot]++;
        }
        for (const auto &[sid, st] : sessions_) {
            (void)sid;
            if (st.pages.size() != pages_for_tokens(st.seq_len)) return false;
            if (st.has_cow_reserve) {
                const PageHandle &rh = st.cow_reserve;
                if (rh.owner >= kWorldSize || rh.slot >= cfg_.rank_page_caps[rh.owner]) return false;
                if (reserved_marks[rh.owner][rh.slot]) return false;
                const PageMeta &rm = pages_[rh.owner][rh.slot];
                if (!rm.cow_reserved || rm.live || rm.generation != rh.generation) return false;
                reserved_marks[rh.owner][rh.slot] = true;
            }
            for (uint32_t lp = 0; lp < st.pages.size(); ++lp) {
                const PageHandle &h = st.pages[lp];
                if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) return false;
                const PageMeta &m = pages_[h.owner][h.slot];
                if (!m.live || m.poisoned || m.pending_reclaim || m.generation != h.generation ||
                    m.refcount == 0 || m.owner != h.owner || m.slot != h.slot ||
                    m.logical_page != lp) {
                    return false;
                }
                if (m.tenant_id != st.binding.tenant_id || m.model_digest != st.binding.model_digest) {
                    return false;
                }
                ref_counts[h.owner][h.slot]++;
            }
        }
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            std::vector<bool> on_free(cfg_.rank_page_caps[r], false);
            for (uint32_t slot : free_lists_[r]) {
                if (slot >= cfg_.rank_page_caps[r] || on_free[slot]) return false;
                on_free[slot] = true;
                const PageMeta &m = pages_[r][slot];
                if (m.live || m.cow_reserved || m.pending_reclaim || m.refcount != 0 ||
                    m.in_flight_readers != 0 || reader_counts[r][slot] != 0) {
                    return false;
                }
            }
            for (uint32_t slot = 0; slot < cfg_.rank_page_caps[r]; ++slot) {
                const PageMeta &m = pages_[r][slot];
                if (reader_counts[r][slot] != m.in_flight_readers) return false;
                if (m.live) {
                    if (on_free[slot] || reserved_marks[r][slot] || m.pending_reclaim ||
                        m.poisoned || m.refcount == 0 || ref_counts[r][slot] != m.refcount) {
                        return false;
                    }
                } else if (m.cow_reserved) {
                    if (on_free[slot] || !reserved_marks[r][slot] || m.pending_reclaim ||
                        ref_counts[r][slot] != 0) {
                        return false;
                    }
                } else if (m.pending_reclaim) {
                    if (on_free[slot] || m.refcount != 0 || m.in_flight_readers == 0) return false;
                } else if (!on_free[slot]) {
                    return false;
                }
            }
        }
        return true;
    }

    const SessionState *session(const SessionBinding &binding) const noexcept {
        return find_authorized_session(binding);
    }

    // Build per-rank owned pages/score slice for the ordered G shortlist protocol.
    GStatus build_rank_g_index_frame(const SessionBinding &binding, uint32_t rank,
                                     struct GIndexFrame &out_frame) const;

    // Gather KV rows for ascending-ordered winner IDs from their single owners.
    GStatus gather_kv_rows_ordered(const SessionBinding &binding,
                                   const std::vector<uint32_t> &sorted_ids,
                                   std::vector<uint8_t> &out_packed_rows) const {
        out_packed_rows.clear();
        if (!cfg_.allocate_kv_storage || cfg_.kv_row_bytes == 0) return GStatus::Invalid;
        const SessionState *st = find_authorized_session(binding);
        if (!st) return GStatus::AuthMismatch;
        if (sorted_ids.size() > std::numeric_limits<size_t>::max() / cfg_.kv_row_bytes) {
            return GStatus::Invalid;
        }
        out_packed_rows.assign(sorted_ids.size() * cfg_.kv_row_bytes, 0u);
        for (size_t i = 0; i < sorted_ids.size(); ++i) {
            const uint32_t gid = sorted_ids[i];
            if (gid >= st->seq_len) {
                out_packed_rows.clear();
                return GStatus::Invalid;
            }
            if (i > 0 && gid <= sorted_ids[i - 1]) {
                out_packed_rows.clear();
                return GStatus::Invalid;
            }
            const uint32_t lp = gid / cfg_.page_tokens;
            const uint32_t off = gid % cfg_.page_tokens;
            if (lp >= st->pages.size()) {
                out_packed_rows.clear();
                return GStatus::Invalid;
            }
            const PageHandle &h = st->pages[lp];
            if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) {
                out_packed_rows.clear();
                return GStatus::Invalid;
            }
            const PageMeta &m = pages_[h.owner][h.slot];
            if (!m.live || m.poisoned || m.pending_reclaim || m.generation != h.generation) {
                out_packed_rows.clear();
                return GStatus::AuthMismatch;
            }
            std::memcpy(out_packed_rows.data() + i * cfg_.kv_row_bytes,
                        kv_ptr_const(h.owner, h.slot, off), cfg_.kv_row_bytes);
        }
        return GStatus::Ok;
    }

private:
    struct ReaderLease {
        PageHandle handle{};
        SessionBinding binding{};
    };

    uint64_t pages_for_tokens(uint32_t tokens) const noexcept {
        if (tokens == 0) return 0u;
        return (uint64_t(tokens) + uint64_t(cfg_.page_tokens) - 1u) / uint64_t(cfg_.page_tokens);
    }

    uint32_t tokens_in_page(uint32_t total_tokens, uint32_t lp) const noexcept {
        const uint64_t start = uint64_t(lp) * uint64_t(cfg_.page_tokens);
        if (start >= total_tokens) return 0u;
        return static_cast<uint32_t>(std::min<uint64_t>(cfg_.page_tokens, total_tokens - start));
    }

    PageHandle alloc_slot(uint32_t owner, uint64_t tenant_id, const ModelDigest &model_digest,
                          uint64_t session_id, uint32_t logical_page, uint32_t valid_tokens) {
        const uint32_t slot = free_lists_[owner].back();
        free_lists_[owner].pop_back();
        PageMeta &m = pages_[owner][slot];
        m.tenant_id = tenant_id;
        m.model_digest = model_digest;
        m.session_id = session_id;
        m.logical_page = logical_page;
        m.refcount = 1;
        m.in_flight_readers = 0;
        m.valid_tokens = valid_tokens;
        m.live = true;
        m.poisoned = false;
        m.pending_reclaim = false;
        m.cow_reserved = false;
        return PageHandle{owner, slot, m.generation};
    }

    void release_page_ref(const PageHandle &h) {
        PageMeta &m = pages_[h.owner][h.slot];
        if (m.generation != h.generation || m.refcount == 0) return;
        m.refcount--;
        if (m.refcount == 0) {
            if (m.in_flight_readers > 0) {
                m.live = false;
                m.pending_reclaim = true;
            } else {
                poison_and_reclaim(m);
            }
        }
    }

    void poison_and_reclaim(PageMeta &m) {
        if (cfg_.allocate_kv_storage && cfg_.kv_row_bytes > 0) {
            const size_t stride = size_t(cfg_.page_tokens) * cfg_.kv_row_bytes;
            std::memset(kv_storage_[m.owner].data() + size_t(m.slot) * stride, kPoisonByte, stride);
        }
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(scores_[m.owner].data() + size_t(m.slot) * cfg_.page_tokens, cfg_.page_tokens,
                    qnan);
        m.tenant_id = 0;
        m.model_digest = {};
        m.session_id = 0;
        m.logical_page = 0;
        m.valid_tokens = 0;
        m.live = false;
        m.poisoned = true;
        m.pending_reclaim = false;
        m.cow_reserved = false;
        m.generation++;
        free_lists_[m.owner].push_back(m.slot);
    }

    SessionState *find_authorized_session(const SessionBinding &b) noexcept {
        auto it = sessions_.find(b.session_id);
        if (it == sessions_.end()) return nullptr;
        const SessionBinding &e = it->second.binding;
        if (e.tenant_id != b.tenant_id || e.generation != b.generation ||
            e.model_digest != b.model_digest) {
            return nullptr;
        }
        return &it->second;
    }

    const SessionState *find_authorized_session(const SessionBinding &b) const noexcept {
        auto it = sessions_.find(b.session_id);
        if (it == sessions_.end()) return nullptr;
        const SessionBinding &e = it->second.binding;
        if (e.tenant_id != b.tenant_id || e.generation != b.generation ||
            e.model_digest != b.model_digest) {
            return nullptr;
        }
        return &it->second;
    }

    uint8_t *kv_ptr(uint32_t owner, uint32_t slot, uint32_t off) noexcept {
        return kv_storage_[owner].data() +
               (size_t(slot) * cfg_.page_tokens + off) * cfg_.kv_row_bytes;
    }

    const uint8_t *kv_ptr_const(uint32_t owner, uint32_t slot, uint32_t off) const noexcept {
        return kv_storage_[owner].data() +
               (size_t(slot) * cfg_.page_tokens + off) * cfg_.kv_row_bytes;
    }

    RouterConfig cfg_{};
    uint64_t next_session_gen_ = 1;
    uint64_t next_reader_token_ = 1;
    std::array<std::vector<PageMeta>, kWorldSize> pages_;
    std::array<std::vector<uint32_t>, kWorldSize> free_lists_;
    std::array<std::vector<uint8_t>, kWorldSize> kv_storage_;
    std::array<std::vector<float>, kWorldSize> scores_;
    std::map<uint64_t, SessionState> sessions_;
    std::map<uint64_t, ReaderLease> active_readers_;
};

// Canonical float score normalization: reject NaN/Inf, fold -0.0f -> +0.0f.
inline bool canonicalize_score(float raw, float &out) noexcept {
    if (!std::isfinite(raw)) return false;
    out = (raw == 0.0f) ? 0.0f : raw;
    return true;
}

struct ScoreEntry {
    float score = 0.0f;
    uint32_t global_id = kEmptySentinelId;
};

// Descending score, ascending global token ID.
inline bool score_entry_before(const ScoreEntry &a, const ScoreEntry &b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    return a.global_id < b.global_id;
}

// Wire header for g_index shortlist exchange with explicit status word (LN-AUD-A41 Caveat #3).
struct GIndexHeader {
    uint32_t status = static_cast<uint32_t>(GStatus::Ok);
    uint32_t rank_id = 0;
    uint32_t valid_count = 0;
    uint32_t flags = 0;
    uint32_t seq_len = 0;
    uint32_t shortlist_k = 0;
};
static_assert(sizeof(GIndexHeader) == 24, "g_index wire header must be 24 B with zero padding");

struct GIndexFrame {
    GIndexHeader header{};
    std::vector<float> scores;
    std::vector<uint32_t> ids;

    void init_empty(uint32_t rank_id, uint32_t seq_len, uint32_t shortlist_k, GStatus status,
                    uint32_t flags) {
        header = GIndexHeader{static_cast<uint32_t>(status), rank_id, 0u, flags, seq_len,
                              shortlist_k};
        scores.assign(shortlist_k, 0.0f);
        ids.assign(shortlist_k, kEmptySentinelId);
    }
};

namespace gindex_codec {

inline void put_u32_le(uint8_t *dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t get_u32_le(const uint8_t *src) noexcept {
    return static_cast<uint32_t>(src[0]) | (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) | (static_cast<uint32_t>(src[3]) << 24);
}

inline void put_f32_le(uint8_t *dst, float v) noexcept {
    put_u32_le(dst, std::bit_cast<uint32_t>(v));
}

inline float get_f32_le(const uint8_t *src) noexcept {
    return std::bit_cast<float>(get_u32_le(src));
}

} // namespace gindex_codec

// Encode g_index frame in canonical little-endian byte order with zero padding.
inline bool encode_g_index_frame(const GIndexFrame &frame, std::vector<uint8_t> &out_buf) {
    const uint32_t k = frame.header.shortlist_k;
    if (k == 0 || !is_known_g_status(frame.header.status) || frame.scores.size() != k ||
        frame.ids.size() != k) {
        out_buf.clear();
        return false;
    }
    const size_t entry_bytes = sizeof(float) + sizeof(uint32_t);
    if (size_t(k) > (std::numeric_limits<size_t>::max() - sizeof(GIndexHeader)) / entry_bytes) {
        out_buf.clear();
        return false;
    }
    out_buf.assign(sizeof(GIndexHeader) + size_t(k) * entry_bytes, 0u);
    gindex_codec::put_u32_le(out_buf.data() + 0, frame.header.status);
    gindex_codec::put_u32_le(out_buf.data() + 4, frame.header.rank_id);
    gindex_codec::put_u32_le(out_buf.data() + 8, frame.header.valid_count);
    gindex_codec::put_u32_le(out_buf.data() + 12, frame.header.flags);
    gindex_codec::put_u32_le(out_buf.data() + 16, frame.header.seq_len);
    gindex_codec::put_u32_le(out_buf.data() + 20, frame.header.shortlist_k);
    const size_t scores_off = sizeof(GIndexHeader);
    const size_t ids_off = scores_off + size_t(k) * sizeof(float);
    for (uint32_t i = 0; i < k; ++i) {
        gindex_codec::put_f32_le(out_buf.data() + scores_off + size_t(i) * sizeof(float),
                                 frame.scores[i]);
        gindex_codec::put_u32_le(out_buf.data() + ids_off + size_t(i) * sizeof(uint32_t),
                                 frame.ids[i]);
    }
    return true;
}

inline GStatus decode_g_index_frame(const uint8_t *data, size_t len, uint32_t expected_k,
                                    GIndexFrame &out) {
    out = {};
    if (!data || len < sizeof(GIndexHeader) || expected_k == 0) return GStatus::Invalid;
    GIndexHeader hdr{};
    hdr.status = gindex_codec::get_u32_le(data + 0);
    hdr.rank_id = gindex_codec::get_u32_le(data + 4);
    hdr.valid_count = gindex_codec::get_u32_le(data + 8);
    hdr.flags = gindex_codec::get_u32_le(data + 12);
    hdr.seq_len = gindex_codec::get_u32_le(data + 16);
    hdr.shortlist_k = gindex_codec::get_u32_le(data + 20);
    if (!is_known_g_status(hdr.status) || hdr.shortlist_k != expected_k ||
        hdr.rank_id >= kWorldSize || hdr.valid_count > expected_k) {
        return GStatus::Invalid;
    }
    const size_t entry_bytes = sizeof(float) + sizeof(uint32_t);
    if (size_t(expected_k) >
        (std::numeric_limits<size_t>::max() - sizeof(GIndexHeader)) / entry_bytes) {
        return GStatus::Invalid;
    }
    const size_t expected_len = sizeof(GIndexHeader) + size_t(expected_k) * entry_bytes;
    if (len != expected_len) return GStatus::Invalid;

    out.header = hdr;
    out.scores.resize(expected_k);
    out.ids.resize(expected_k);
    const size_t scores_off = sizeof(GIndexHeader);
    const size_t ids_off = scores_off + size_t(expected_k) * sizeof(float);
    for (uint32_t i = 0; i < expected_k; ++i) {
        out.scores[i] = gindex_codec::get_f32_le(data + scores_off + size_t(i) * sizeof(float));
        out.ids[i] = gindex_codec::get_u32_le(data + ids_off + size_t(i) * sizeof(uint32_t));
    }
    return GStatus::Ok;
}

inline GStatus SingleOwnerPageRouter::build_rank_g_index_frame(const SessionBinding &binding,
                                                               uint32_t rank,
                                                               GIndexFrame &out_frame) const {
    out_frame = {};
    if (rank >= kWorldSize) return GStatus::Invalid;
    const SessionState *st = find_authorized_session(binding);
    if (!st) return GStatus::AuthMismatch;

    const uint32_t k = cfg_.shortlist_k;
    const uint32_t seq_len = st->seq_len;
    const uint32_t block_tokens = cfg_.block_tokens;
    const uint32_t blocks_per_page = cfg_.page_tokens / block_tokens;

    if (seq_len == 0) {
        out_frame.init_empty(rank, 0u, k, GStatus::Ok, kGIndexFlagEmptyOwner);
        return GStatus::Ok;
    }

    const uint32_t pin_block = (seq_len - 1u) / block_tokens;
    bool owns_pin = false;
    bool owns_any_token = false;

    struct BlockPeak {
        float peak = 0.0f;
        uint32_t block_id = 0;
        uint32_t page_lp = 0;
        uint32_t block_in_page = 0;
        uint32_t valid_len = 0;
        uint32_t slot = 0;
    };

    std::vector<BlockPeak> non_pin_blocks;
    BlockPeak pin_entry{};

    for (uint32_t lp = 0; lp < st->pages.size(); ++lp) {
        const PageHandle &h = st->pages[lp];
        if (h.owner != rank) continue;
        if (h.owner >= kWorldSize || h.slot >= cfg_.rank_page_caps[h.owner]) {
            return GStatus::Invalid;
        }
        const PageMeta &m = pages_[h.owner][h.slot];
        if (!m.live || m.poisoned || m.pending_reclaim || m.generation != h.generation) {
            return GStatus::AuthMismatch;
        }

        const uint64_t page_start = uint64_t(lp) * uint64_t(cfg_.page_tokens);
        if (page_start >= seq_len) continue;
        const uint32_t page_valid =
            static_cast<uint32_t>(std::min<uint64_t>(cfg_.page_tokens, seq_len - page_start));
        owns_any_token = true;

        const float *ps = scores_[rank].data() + size_t(h.slot) * cfg_.page_tokens;
        for (uint32_t b = 0; b < blocks_per_page; ++b) {
            const uint32_t b_off = b * block_tokens;
            if (b_off >= page_valid) break;
            const uint32_t b_len = std::min(block_tokens, page_valid - b_off);
            const uint32_t global_block = lp * blocks_per_page + b;
            float peak = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t < b_len; ++t) {
                float c = 0.0f;
                if (!canonicalize_score(ps[b_off + t], c)) {
                    // Fail closed immediately on nonfinite unmasked score, even outside top-K.
                    out_frame.init_empty(rank, seq_len, k, GStatus::NonFinite, 0u);
                    return GStatus::NonFinite;
                }
                if (c > peak) peak = c;
            }
            BlockPeak bp{peak, global_block, lp, b, b_len, h.slot};
            if (global_block == pin_block) {
                owns_pin = true;
                pin_entry = bp;
            } else {
                non_pin_blocks.push_back(bp);
            }
        }
    }

    if (!owns_any_token) {
        out_frame.init_empty(rank, seq_len, k, GStatus::Ok, kGIndexFlagEmptyOwner);
        return GStatus::Ok;
    }

    const uint32_t flags = owns_pin ? kGIndexFlagOwnsPinnedBlock : 0u;
    std::sort(non_pin_blocks.begin(), non_pin_blocks.end(),
              [](const BlockPeak &a, const BlockPeak &b) {
                  if (a.peak != b.peak) return a.peak > b.peak;
                  return a.block_id < b.block_id;
              });
    if (non_pin_blocks.size() > k) non_pin_blocks.resize(k);
    if (owns_pin) non_pin_blocks.push_back(pin_entry);

    std::vector<ScoreEntry> candidates;
    candidates.reserve(non_pin_blocks.size() * block_tokens);
    for (const BlockPeak &bp : non_pin_blocks) {
        const float *ps =
            scores_[rank].data() + size_t(bp.slot) * cfg_.page_tokens + bp.block_in_page * block_tokens;
        const uint32_t base_gid = bp.page_lp * cfg_.page_tokens + bp.block_in_page * block_tokens;
        for (uint32_t t = 0; t < bp.valid_len; ++t) {
            float c = 0.0f;
            if (!canonicalize_score(ps[t], c)) {
                out_frame.init_empty(rank, seq_len, k, GStatus::NonFinite, 0u);
                return GStatus::NonFinite;
            }
            candidates.push_back(ScoreEntry{c, base_gid + t});
        }
    }

    std::sort(candidates.begin(), candidates.end(), score_entry_before);
    if (candidates.size() > k) candidates.resize(k);

    out_frame.init_empty(rank, seq_len, k, GStatus::Ok, flags);
    out_frame.header.valid_count = static_cast<uint32_t>(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        out_frame.scores[i] = candidates[i].score;
        out_frame.ids[i] = candidates[i].global_id;
    }
    return GStatus::Ok;
}

// Merge 3 single-owner g_index frames fail-closed and return retained IDs sorted ascending
// by global token ID so gathered KV rows preserve reference attention traversal order.
inline GStatus merge_g_index_frames(const std::array<GIndexFrame, kWorldSize> &frames,
                                    uint32_t expected_seq_len, uint32_t expected_k,
                                    uint32_t expected_pin_owner,
                                    std::vector<uint32_t> &out_ascending_ids,
                                    std::vector<ScoreEntry> *out_ranked_winners = nullptr) {
    out_ascending_ids.clear();
    if (out_ranked_winners) out_ranked_winners->clear();
    if (expected_k == 0) return GStatus::Invalid;

    // First pass: normalize status words and propagate any rank failure across all 3 ranks.
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const GStatus st = normalize_g_status(frames[r].header.status);
        if (st != GStatus::Ok) return st;
    }

    std::array<bool, kWorldSize> seen_rank{false, false, false};
    uint32_t pin_claim_count = 0;
    size_t total_valid_count = 0;
    constexpr uint32_t kKnownFlags = kGIndexFlagOwnsPinnedBlock | kGIndexFlagEmptyOwner;

    // Second pass: validate all frame headers, vector sizes, flags, and sentinels before reserving.
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const GIndexFrame &f = frames[r];
        const GIndexHeader &h = f.header;
        if (h.rank_id >= kWorldSize || seen_rank[h.rank_id] || h.seq_len != expected_seq_len ||
            h.shortlist_k != expected_k || h.valid_count > expected_k ||
            (h.flags & ~kKnownFlags) != 0u ||
            f.scores.size() != expected_k || f.ids.size() != expected_k) {
            return GStatus::Invalid;
        }
        seen_rank[h.rank_id] = true;

        const bool claims_pin = (h.flags & kGIndexFlagOwnsPinnedBlock) != 0u;
        const bool claims_empty = (h.flags & kGIndexFlagEmptyOwner) != 0u;
        if (claims_pin && claims_empty) return GStatus::Invalid;
        if (claims_empty != (h.valid_count == 0u)) return GStatus::Invalid;
        if (claims_pin && h.valid_count == 0u) return GStatus::Invalid;
        if (expected_seq_len > 0 && claims_pin) {
            if (h.rank_id != expected_pin_owner) return GStatus::Invalid;
            pin_claim_count++;
        } else if (expected_seq_len == 0 && claims_pin) {
            return GStatus::Invalid;
        }

        for (uint32_t i = h.valid_count; i < expected_k; ++i) {
            if (f.ids[i] != kEmptySentinelId || std::bit_cast<uint32_t>(f.scores[i]) != 0u) {
                return GStatus::Invalid;
            }
        }
        total_valid_count += h.valid_count;
    }

    if (expected_seq_len > 0 && pin_claim_count != 1u) return GStatus::Invalid;

    std::vector<ScoreEntry> merged;
    merged.reserve(total_valid_count);
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const GIndexFrame &f = frames[r];
        for (uint32_t i = 0; i < f.header.valid_count; ++i) {
            float c = 0.0f;
            if (!canonicalize_score(f.scores[i], c)) return GStatus::NonFinite;
            if (f.ids[i] >= expected_seq_len) return GStatus::Invalid;
            merged.push_back(ScoreEntry{c, f.ids[i]});
        }
    }

    // Reject duplicate global token IDs (violates single-owner invariant).
    std::vector<uint32_t> id_check;
    id_check.reserve(merged.size());
    for (const ScoreEntry &e : merged) id_check.push_back(e.global_id);
    std::sort(id_check.begin(), id_check.end());
    for (size_t i = 1; i < id_check.size(); ++i) {
        if (id_check[i] == id_check[i - 1]) return GStatus::Invalid;
    }

    std::sort(merged.begin(), merged.end(), score_entry_before);
    if (merged.size() > expected_k) merged.resize(expected_k);
    if (out_ranked_winners) *out_ranked_winners = merged;

    out_ascending_ids.reserve(merged.size());
    for (const ScoreEntry &e : merged) out_ascending_ids.push_back(e.global_id);
    // Restore reference attention traversal order before KV gather.
    std::sort(out_ascending_ids.begin(), out_ascending_ids.end());
    return GStatus::Ok;
}

// Reference replicated-G dense top-K (no sharding, exact A37 spec order then ascending replay).
inline GStatus reference_replicated_g_shortlist(const std::vector<float> &scores, uint32_t k,
                                                uint32_t block_tokens,
                                                std::vector<uint32_t> &out_ascending_ids,
                                                std::vector<ScoreEntry> *out_ranked_winners = nullptr) {
    out_ascending_ids.clear();
    if (out_ranked_winners) out_ranked_winners->clear();
    if (k == 0 || block_tokens == 0) return GStatus::Invalid;
    if (scores.empty()) return GStatus::Ok;

    std::vector<float> clean(scores.size(), 0.0f);
    for (size_t i = 0; i < scores.size(); ++i) {
        if (!canonicalize_score(scores[i], clean[i])) return GStatus::NonFinite;
    }

    if (scores.size() > std::numeric_limits<uint32_t>::max()) return GStatus::Invalid;
    const uint32_t n = static_cast<uint32_t>(clean.size());
    const uint64_t n_blocks_u64 =
        (uint64_t(n) + uint64_t(block_tokens) - 1u) / uint64_t(block_tokens);
    if (n_blocks_u64 > std::numeric_limits<uint32_t>::max()) return GStatus::Invalid;
    const uint32_t n_blocks = static_cast<uint32_t>(n_blocks_u64);
    const uint32_t pin_block = (n - 1u) / block_tokens;

    struct Peak {
        float val;
        uint32_t block_id;
    };
    std::vector<Peak> peaks;
    peaks.reserve(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) {
        if (b == pin_block) continue;
        const uint64_t start = uint64_t(b) * uint64_t(block_tokens);
        const uint64_t end = std::min<uint64_t>(start + uint64_t(block_tokens), n);
        float p = -std::numeric_limits<float>::infinity();
        for (uint64_t i = start; i < end; ++i) {
            if (clean[static_cast<size_t>(i)] > p) p = clean[static_cast<size_t>(i)];
        }
        peaks.push_back(Peak{p, b});
    }
    std::sort(peaks.begin(), peaks.end(), [](const Peak &a, const Peak &b) {
        if (a.val != b.val) return a.val > b.val;
        return a.block_id < b.block_id;
    });
    if (peaks.size() > k) peaks.resize(k);
    peaks.push_back(Peak{0.0f, pin_block});

    std::vector<ScoreEntry> entries;
    const size_t reserve_cap =
        (peaks.size() > scores.size() / size_t(block_tokens))
            ? scores.size()
            : peaks.size() * size_t(block_tokens);
    entries.reserve(reserve_cap);
    for (const Peak &pk : peaks) {
        const uint64_t start = uint64_t(pk.block_id) * uint64_t(block_tokens);
        const uint64_t end = std::min<uint64_t>(start + uint64_t(block_tokens), n);
        for (uint64_t i = start; i < end; ++i) {
            entries.push_back(ScoreEntry{clean[static_cast<size_t>(i)], static_cast<uint32_t>(i)});
        }
    }
    std::sort(entries.begin(), entries.end(), score_entry_before);
    if (entries.size() > k) entries.resize(k);
    if (out_ranked_winners) *out_ranked_winners = entries;

    out_ascending_ids.reserve(entries.size());
    for (const ScoreEntry &e : entries) out_ascending_ids.push_back(e.global_id);
    std::sort(out_ascending_ids.begin(), out_ascending_ids.end());
    return GStatus::Ok;
}

// Merge multiple verify-row winner lists into one deduplicated ascending union U_s.
inline std::vector<uint32_t> build_sorted_union_ids(
    const std::vector<std::vector<uint32_t>> &per_row_ids) {
    std::vector<uint32_t> u;
    size_t total = 0;
    for (const auto &v : per_row_ids) total += v.size();
    u.reserve(total);
    for (const auto &v : per_row_ids) u.insert(u.end(), v.begin(), v.end());
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    return u;
}

} // namespace halomesh::track4
