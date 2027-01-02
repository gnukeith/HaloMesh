#ifndef D309_HISTORY_STREAM_ADAPTER_HPP
#define D309_HISTORY_STREAM_ADAPTER_HPP

// D309: exact streaming original-history witness at ordered_inputs/history_state.
// Source edge (f20+D263+D278+D266): SeqState.history ring (capacity 65536) +
// PrefixRequest/checkpoint reuse + appended outputs + emitted/row ordinal +
// authoritative original [0,len) stream.  No digest/suffix equality; fixed chunks.

#include <algorithm>
#include <cstdint>

namespace d309 {

constexpr uint32_t kHeaderWords = 5u;    // state,begin,end,owner_lo,owner_hi
constexpr uint32_t kChunkWords = 1024u;  // 4 KiB per arm, 8 KiB both arms
constexpr uint32_t kRingCapacity = 65536u;
constexpr uint32_t kNoU32 = 0xffffffffu;
constexpr int32_t kNoCoord = -1;

// ---- pinned source-edge fields ----
struct RequestWitness { // original PrefixRequest: scope,target,id,cuts[7]
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoU32;
    uint32_t cuts[7] = {};
};
constexpr uint32_t kRequestFields = 11u;
inline uint32_t request_field(const RequestWitness &r, uint32_t f) {
    switch (f) {
    case 0: return uint32_t(r.scope);
    case 1: return uint32_t(r.scope >> 32);
    case 2: return r.target;
    case 3: return r.id;
    default: return r.cuts[f - 4u];
    }
}

struct ReuseWitness { // actual physical reuse: restored tokens/pages + prefix bounds
    uint32_t reused_tokens = 0; // slot.pos / cp.token_end actually restored
    uint32_t reused_pages = 0;  // cp.pages.size() / s.pages[0..n)
    uint32_t prefix_start = 0, prefix_end = 0;
    const uint32_t *page_ids = nullptr; // exact physical page ids (bounded chunks)
};
constexpr uint32_t kReuseFields = 4u; // reused_tokens,reused_pages,prefix_start,prefix_end

struct AppendTape { // outputs appended after base end (before this ordinal)
    uint32_t begin = 0, count = 0;
    const uint32_t *tokens = nullptr; // exact [begin, begin+count)
};

// Ring snapshot at base_end (shared by all rows of one stream) + row append
// prefix [base_end, base_end+append_count).  Slots p%cap hold p for p<base_end.
struct RingView {
    const uint32_t *base_ring = nullptr;
    uint32_t base_end = 0;
    uint32_t storage_len = 0; // tokens.size() available slots
    uint32_t capacity = kRingCapacity;
    const uint32_t *appended = nullptr;
    uint32_t append_count = 0;
    uint32_t ring_begin = 0, ring_end = 0; // history.begin/end at capture
    uint8_t chain_state = 0;               // D266: 1 exact [0,end)
    uint64_t chain_owner = 0;
};

struct OriginalSource {
    void *ctx = nullptr;
    // Must write min(want,total-pos) words for absolute [pos,pos+want); return written.
    uint32_t (*fetch)(void *ctx, uint32_t pos, uint32_t want, uint32_t *out) = nullptr;
};

struct Witness {
    bool present = false; // observer exists at this edge
    bool fresh = false;   // not stale/invalidated
    bool cancelled = false;
    uint32_t row_ordinal = kNoU32; // plan row ordinal expected by comparator row o
    uint32_t emitted = kNoU32;     // stream emitted ordinal at capture
    uint32_t seq_id = 0;
    RequestWitness req{};
    ReuseWitness reuse{};
    AppendTape append{};
    RingView ring{};
    OriginalSource src{};
    uint32_t len = 0; // authoritative original [0,len) == ring_end
};

struct CaptureInput {
    uint32_t row_ordinal = kNoU32, emitted = kNoU32, seq_id = 0;
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoU32;
    const uint32_t *cuts = nullptr;
    uint32_t reused_tokens = 0, reused_pages = 0, prefix_start = 0, prefix_end = 0;
    const uint32_t *page_ids = nullptr;
    uint32_t append_begin = 0, append_count = 0;
    const uint32_t *append_tokens = nullptr;
    const uint32_t *base_ring = nullptr;
    uint32_t ring_storage_len = 0, ring_capacity = kRingCapacity, base_end = 0;
    uint32_t ring_begin = 0, ring_end = 0, ring_append_count = 0;
    const uint32_t *ring_appended = nullptr;
    uint8_t chain_state = 0;
    uint64_t chain_owner = 0;
};

inline Witness capture_witness(const CaptureInput &in, const OriginalSource &src, uint32_t len,
                               bool present = true, bool fresh = true, bool cancelled = false) {
    Witness w;
    w.present = present;
    w.fresh = fresh;
    w.cancelled = cancelled;
    w.row_ordinal = in.row_ordinal;
    w.emitted = in.emitted;
    w.seq_id = in.seq_id;
    w.req.scope = in.scope;
    w.req.target = in.target;
    w.req.id = in.id;
    for (uint32_t i = 0; i < 7u; ++i) w.req.cuts[i] = in.cuts ? in.cuts[i] : 0u;
    w.reuse.reused_tokens = in.reused_tokens;
    w.reuse.reused_pages = in.reused_pages;
    w.reuse.prefix_start = in.prefix_start;
    w.reuse.prefix_end = in.prefix_end;
    w.reuse.page_ids = in.page_ids;
    w.append.begin = in.append_begin;
    w.append.count = in.append_count;
    w.append.tokens = in.append_tokens;
    w.ring.base_ring = in.base_ring;
    w.ring.base_end = in.base_end;
    w.ring.storage_len = in.ring_storage_len;
    w.ring.capacity = in.ring_capacity ? in.ring_capacity : kRingCapacity;
    w.ring.appended = in.ring_appended;
    w.ring.append_count = in.ring_append_count;
    w.ring.ring_begin = in.ring_begin;
    w.ring.ring_end = in.ring_end;
    w.ring.chain_state = in.chain_state;
    w.ring.chain_owner = in.chain_owner;
    w.src = src;
    w.len = len;
    return w;
}

// ---- result / comparator ----
enum class HVerdict : uint8_t { Equal = 0, Mismatch = 1, Unknown = 2 };

struct HResult {
    HVerdict verdict = HVerdict::Unknown;
    const char *sub = nullptr; // observer/request/reuse/reuse_pages/append/history/ring
    int32_t ordinal = kNoCoord;
    int32_t local = kNoCoord;
    uint64_t words = 0;       // original history words compared
    uint64_t page_words = 0;  // reuse page ids compared
    uint64_t fetch_calls = 0;
    uint64_t fetch_words = 0; // written by both arms
    uint64_t ring_checks = 0;
};

inline const char *hverdict_name(HVerdict v) {
    switch (v) {
    case HVerdict::Equal: return "EQUAL";
    case HVerdict::Mismatch: return "MISMATCH";
    default: return "UNKNOWN";
    }
}

inline HResult h_issue(HVerdict v, const char *sub, int32_t ordinal, int32_t local) {
    HResult r;
    r.verdict = v;
    r.sub = sub;
    r.ordinal = ordinal;
    r.local = local;
    return r;
}

inline bool ring_word(const RingView &r, uint32_t pos, uint32_t &out) {
    if (pos >= r.base_end) {
        const uint32_t idx = pos - r.base_end;
        if (idx >= r.append_count || !r.appended) return false;
        out = r.appended[idx];
        return true;
    }
    const uint32_t slot = pos % r.capacity;
    if (!r.base_ring || slot >= r.storage_len) return false;
    out = r.base_ring[slot];
    return true;
}

inline HResult compare_witness(const Witness &a, const Witness &b, uint32_t expect_ordinal,
                               uint32_t chunk_words = kChunkWords) {
    if (chunk_words == 0u || chunk_words > kChunkWords) chunk_words = kChunkWords;
    const int32_t ord = int32_t(expect_ordinal);

    // 1. unknown / stale observer (never EQUAL)
    if (!a.present || !b.present || !a.fresh || !b.fresh || a.cancelled || b.cancelled)
        return h_issue(HVerdict::Unknown, "observer", ord,
                       (!a.present || !b.present) ? 0 : 2);
    if (a.row_ordinal != expect_ordinal || b.row_ordinal != expect_ordinal ||
        a.row_ordinal != b.row_ordinal)
        return h_issue(HVerdict::Unknown, "observer", ord, 0);
    if (a.emitted != b.emitted) return h_issue(HVerdict::Unknown, "observer", ord, 1);
    if (a.seq_id != b.seq_id) return h_issue(HVerdict::Unknown, "observer", ord, 3);
    if (a.ring.chain_state != 1u || b.ring.chain_state != 1u)
        return h_issue(HVerdict::Unknown, "observer", ord, 4);
    if (!a.src.fetch || !b.src.fetch) return h_issue(HVerdict::Unknown, "observer", ord, 5);
    if (a.len != a.ring.ring_end || b.len != b.ring.ring_end)
        return h_issue(HVerdict::Unknown, "observer", ord, 5);
    auto ring_struct_ok = [](const Witness &w) -> bool {
        const RingView &r = w.ring;
        if (r.capacity != kRingCapacity) return false;
        if (r.ring_begin > r.ring_end || r.base_end > r.ring_end) return false;
        if (uint64_t(r.base_end) + uint64_t(r.append_count) != uint64_t(r.ring_end))
            return false;
        if (r.ring_end > 0u && (r.storage_len == 0u || !r.base_ring)) return false;
        return true;
    };
    if (!ring_struct_ok(a) || !ring_struct_ok(b))
        return h_issue(HVerdict::Unknown, "observer", ord, 6);
    auto app_struct_ok = [](const Witness &w) -> bool {
        if (uint64_t(w.append.begin) + uint64_t(w.append.count) != uint64_t(w.len))
            return false;
        if (w.append.count != w.ring.append_count) return false;
        if (w.append.count > 0u && (!w.append.tokens || !w.ring.appended)) return false;
        return true;
    };
    if (!app_struct_ok(a) || !app_struct_ok(b))
        return h_issue(HVerdict::Unknown, "append", ord, 2);

    HResult out;
    out.verdict = HVerdict::Equal;
    auto stop = [&](HVerdict v, const char *sub, int32_t local) {
        HResult r = out;
        r.verdict = v;
        r.sub = sub;
        r.ordinal = ord;
        r.local = local;
        return r;
    };

    // 2. original request identity/args
    for (uint32_t f = 0; f < kRequestFields; ++f)
        if (request_field(a.req, f) != request_field(b.req, f))
            return stop(HVerdict::Mismatch, "request", int32_t(f));

    // 3. actual physical reuse
    if (a.reuse.reused_tokens != b.reuse.reused_tokens)
        return stop(HVerdict::Mismatch, "reuse", 0);
    if (a.reuse.reused_pages != b.reuse.reused_pages)
        return stop(HVerdict::Mismatch, "reuse", 1);
    if (a.reuse.prefix_start != b.reuse.prefix_start)
        return stop(HVerdict::Mismatch, "reuse", 2);
    if (a.reuse.prefix_end != b.reuse.prefix_end)
        return stop(HVerdict::Mismatch, "reuse", 3);

    uint32_t buf_a[kChunkWords];
    uint32_t buf_b[kChunkWords];
    const uint32_t np = a.reuse.reused_pages;
    if (np > 0u && (!a.reuse.page_ids || !b.reuse.page_ids))
        return stop(HVerdict::Unknown, "reuse", 4);
    for (uint32_t pos = 0; pos < np; pos += chunk_words) {
        const uint32_t want = std::min(chunk_words, np - pos);
        for (uint32_t i = 0; i < want; ++i)
            if (a.reuse.page_ids[pos + i] != b.reuse.page_ids[pos + i])
                return stop(HVerdict::Mismatch, "reuse_pages", int32_t(pos + i));
        out.page_words += want;
    }

    // 4. append span descriptor (tokens compared exactly below)
    if (a.append.begin != b.append.begin)
        return stop(HVerdict::Mismatch, "append", 0);
    if (a.append.count != b.append.count)
        return stop(HVerdict::Mismatch, "append", 1);

    // 5. 5-word history header (same layout as D289/D294: state,begin,end,owner lo/hi)
    const uint32_t ha[kHeaderWords] = {uint32_t(a.ring.chain_state), a.ring.ring_begin,
                                       a.ring.ring_end, uint32_t(a.ring.chain_owner),
                                       uint32_t(a.ring.chain_owner >> 32)};
    const uint32_t hb[kHeaderWords] = {uint32_t(b.ring.chain_state), b.ring.ring_begin,
                                       b.ring.ring_end, uint32_t(b.ring.chain_owner),
                                       uint32_t(b.ring.chain_owner >> 32)};
    for (uint32_t i = 0; i < kHeaderWords; ++i)
        if (ha[i] != hb[i]) return stop(HVerdict::Mismatch, "history", int32_t(i));

    // 6. stream authoritative original [0,len) in fixed chunks; coordinate 5+abs_pos
    const uint32_t start_a = std::max(
        a.ring.ring_begin, a.ring.ring_end > a.ring.capacity ? a.ring.ring_end - a.ring.capacity : 0u);
    const RingView &ra = a.ring;
    for (uint32_t pos = 0; pos < a.len; pos += chunk_words) {
        const uint32_t want = std::min(chunk_words, a.len - pos);
        const uint32_t ga = a.src.fetch(a.src.ctx, pos, want, buf_a);
        const uint32_t gb = b.src.fetch(b.src.ctx, pos, want, buf_b);
        out.fetch_calls += 2u;
        out.fetch_words += uint64_t(ga) + uint64_t(gb);
        if (ga > want || gb > want) return stop(HVerdict::Unknown, "history", int32_t(5u + pos));
        if (ga < want || gb < want) {
            const uint32_t ma = ga < want ? pos + ga : UINT32_MAX;
            const uint32_t mb = gb < want ? pos + gb : UINT32_MAX;
            return stop(HVerdict::Unknown, "history", int32_t(5u + std::min(ma, mb)));
        }
        for (uint32_t i = 0; i < want; ++i) {
            const uint32_t abs = pos + i;
            if (buf_a[i] != buf_b[i])
                return stop(HVerdict::Mismatch, "history", int32_t(5u + abs));
            // pinned appended outputs must equal the source (stale append tape -> UNKNOWN)
            if (abs >= a.append.begin && abs < a.append.begin + a.append.count) {
                const uint32_t off = abs - a.append.begin;
                if (a.append.tokens[off] != buf_a[i])
                    return stop(HVerdict::Unknown, "append", int32_t(2u + off));
                if (b.append.tokens[off] != buf_b[i])
                    return stop(HVerdict::Unknown, "append", int32_t(2u + off));
            }
            // ring snapshot consistency on its visible suffix (history.begin.. and cap)
            if (abs >= start_a) {
                uint32_t wa = 0, wb = 0;
                if (!ring_word(ra, abs, wa))
                    return stop(HVerdict::Unknown, "ring", int32_t(5u + abs));
                if (!ring_word(b.ring, abs, wb))
                    return stop(HVerdict::Unknown, "ring", int32_t(5u + abs));
                if (wa != buf_a[i])
                    return stop(HVerdict::Mismatch, "ring", int32_t(5u + abs));
                if (wb != buf_b[i])
                    return stop(HVerdict::Mismatch, "ring", int32_t(5u + abs));
                out.ring_checks++;
            }
        }
        out.words += want;
    }
    return out;
}

inline constexpr uint32_t fixed_workspace_bytes(uint32_t chunk_words = kChunkWords) {
    return 2u * chunk_words * uint32_t(sizeof(uint32_t));
}

} // namespace d309

#endif
