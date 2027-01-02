// Lossless flat HMF8-Engram (HME8) C/AVX-512 codec and direct-indexed RAM arena.

#include "halomesh_engram_hmf8.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HM_HMF8_X86_SIMD 1
#else
#define HM_HMF8_X86_SIMD 0
#endif

namespace {

constexpr uint32_t kMaxCodeLen = HM_ENGRAM_HMF8_MAX_CODE_LEN;
constexpr uint32_t kExpSyms = HM_ENGRAM_HMF8_EXP_SYMBOLS;
constexpr uint32_t kLut1Size = 1u << kMaxCodeLen;       /* 256 */
constexpr uint32_t kLut10Bits = 10u;
constexpr uint32_t kLut10Size = 1u << kLut10Bits;       /* 1024 */
constexpr uint32_t kLut10Mask = kLut10Size - 1u;        /* 0x3FF */
constexpr uint32_t kSegRows = HM_ENGRAM_HMF8_SEG_ROWS;  /* 65536 */
constexpr uint32_t kMinRowBytes = HM_ENGRAM_HMF8_MIN_ROW_BYTES;
constexpr uint32_t kMaxRowBytes = HM_ENGRAM_HMF8_MAX_ROW_BYTES;

uint64_t mono_now_ns() {
    struct timespec ts {};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(ts.tv_nsec);
}

inline uint16_t read_le16(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_le32(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t read_le64(const uint8_t *p) {
    return static_cast<uint64_t>(read_le32(p)) |
           (static_cast<uint64_t>(read_le32(p + 4)) << 32u);
}

inline void write_le16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void write_le32(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void write_le64(uint8_t *p, uint64_t v) {
    write_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    write_le32(p + 4, static_cast<uint32_t>(v >> 32u));
}

inline uint32_t popcount8(uint8_t mask) {
    uint32_t x = mask;
    uint32_t c = 0;
    while (x != 0u) {
        x &= x - 1u;
        ++c;
    }
    return c;
}

inline uint8_t bit_reverse_len(uint32_t code, uint8_t len) {
    uint8_t rev = 0;
    for (uint8_t b = 0; b < len; ++b) {
        if ((code >> (len - 1u - b)) & 1u) {
            rev |= static_cast<uint8_t>(1u << b);
        }
    }
    return rev;
}

bool cpu_has_avx512() {
#if HM_HMF8_X86_SIMD
    static const bool supported = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl");
    }();
    return supported;
#else
    return false;
#endif
}

/* Exact Package-Merge length-limited Huffman lengths for <=16 symbols, max_len=8. */
bool package_merge_16(const uint64_t hist[kExpSyms], uint8_t out_len[kExpSyms]) {
    std::memset(out_len, 0, kExpSyms);
    struct SymCount {
        uint64_t count;
        uint8_t sym;
    };
    std::vector<SymCount> active;
    active.reserve(kExpSyms);
    for (uint32_t s = 0; s < kExpSyms; ++s) {
        if (hist[s] > 0u) {
            active.push_back({hist[s], static_cast<uint8_t>(s)});
        }
    }
    if (active.empty()) {
        return false;
    }
    std::sort(active.begin(), active.end(), [](const SymCount &a, const SymCount &b) {
        if (a.count != b.count) return a.count < b.count;
        return a.sym < b.sym;
    });
    const size_t n = active.size();
    if (n == 1u) {
        out_len[active[0].sym] = 1u;
        return true;
    }
    struct Pkg {
        unsigned __int128 weight;
        uint32_t sym_counts[kExpSyms];
    };
    std::vector<Pkg> prev;
    std::vector<Pkg> cur;
    for (uint32_t iter = 0; iter < kMaxCodeLen; ++iter) {
        cur.clear();
        cur.reserve(n + prev.size() / 2u);
        for (const auto &sc : active) {
            Pkg p{};
            p.weight = sc.count;
            p.sym_counts[sc.sym] = 1u;
            cur.push_back(p);
        }
        for (size_t j = 0; j + 1u < prev.size(); j += 2u) {
            Pkg p{};
            p.weight = prev[j].weight + prev[j + 1u].weight;
            for (uint32_t s = 0; s < kExpSyms; ++s) {
                p.sym_counts[s] = prev[j].sym_counts[s] + prev[j + 1u].sym_counts[s];
            }
            cur.push_back(p);
        }
        std::stable_sort(cur.begin(), cur.end(),
                         [](const Pkg &a, const Pkg &b) { return a.weight < b.weight; });
        prev.swap(cur);
    }
    const size_t take = 2u * n - 2u;
    if (prev.size() < take) {
        return false;
    }
    uint32_t lens[kExpSyms] = {};
    for (size_t i = 0; i < take; ++i) {
        for (uint32_t s = 0; s < kExpSyms; ++s) {
            lens[s] += prev[i].sym_counts[s];
        }
    }
    uint32_t kraft = 0;
    for (uint32_t s = 0; s < kExpSyms; ++s) {
        if (hist[s] > 0u) {
            if (lens[s] == 0u || lens[s] > kMaxCodeLen) return false;
            out_len[s] = static_cast<uint8_t>(lens[s]);
            kraft += 1u << (kMaxCodeLen - lens[s]);
        }
    }
    return kraft == kLut1Size;
}

/* Decode scale header into out_scales[8] and report header+escape byte count.
 * Enforces canonical zero indices for escaped slots so corrupt headers fail closed. */
bool decode_scales(const uint8_t *src, size_t src_len,
                   const uint8_t scale_lut[HM_ENGRAM_HMF8_SCALE_LUT_LEN],
                   uint8_t out_scales[HM_ENGRAM_SCALE_BYTES],
                   size_t *out_exp_offset) {
    if (src_len < HM_ENGRAM_HMF8_SM_PACKED_BYTES + HM_ENGRAM_HMF8_SCALE_HDR_BYTES) {
        return false;
    }
    const uint16_t s_word = read_le16(src + HM_ENGRAM_HMF8_SM_PACKED_BYTES);
    const uint8_t esc_mask = src[HM_ENGRAM_HMF8_SM_PACKED_BYTES + 2u];
    const uint32_t esc_cnt = popcount8(esc_mask);
    const size_t exp_off =
        HM_ENGRAM_HMF8_SM_PACKED_BYTES + HM_ENGRAM_HMF8_SCALE_HDR_BYTES + esc_cnt;
    if (exp_off > src_len) {
        return false;
    }
    const uint8_t *esc_ptr =
        src + HM_ENGRAM_HMF8_SM_PACKED_BYTES + HM_ENGRAM_HMF8_SCALE_HDR_BYTES;
    uint32_t esc_pos = 0;
    for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
        const uint32_t code = (static_cast<uint32_t>(s_word) >> (2u * j)) & 3u;
        if ((esc_mask >> j) & 1u) {
            if (code != 0u) {
                return false;
            }
            out_scales[j] = esc_ptr[esc_pos++];
        } else {
            out_scales[j] = scale_lut[code];
        }
    }
    *out_exp_offset = exp_off;
    return true;
}

/* Decode 256 exponents (pre-shifted << 3) into exp_buf[256] using the 10-bit
 * multi-symbol LUT + 1-symbol exact tail loop. Verifies exact stream consumption
 * and zero trailing padding bits. */
bool decode_exponents_fast(const hm_engram_hmf8_table_t *table,
                           const uint8_t *exp_src,
                           size_t exp_len,
                           uint8_t exp_buf[HM_ENGRAM_WEIGHT_BYTES + 8u]) {
    if (exp_len < HM_ENGRAM_HMF8_MIN_EXP_BYTES || exp_len > HM_ENGRAM_HMF8_MAX_EXP_BYTES) {
        return false;
    }
    const uint8_t *p = exp_src;
    const uint8_t *const end = exp_src + exp_len;
    uint64_t bitbuf = 0;
    uint32_t nbits = 0;
    uint32_t pos = 0;

    while (pos <= HM_ENGRAM_WEIGHT_BYTES - 4u) {
        if (nbits < kLut10Bits) {
            if (static_cast<size_t>(end - p) >= 8u) {
                uint64_t w = 0;
                std::memcpy(&w, p, sizeof(w));
                const uint32_t adv = (63u - nbits) >> 3u; /* 6 or 7 bytes */
                const uint32_t new_nbits = nbits + (adv << 3u); /* 56..63 */
                bitbuf |= (w << nbits);
                bitbuf &= (1ULL << new_nbits) - 1ULL;
                p += adv;
                nbits = new_nbits;
            } else {
                while (nbits <= 56u && p < end) {
                    bitbuf |= static_cast<uint64_t>(*p++) << nbits;
                    nbits += 8u;
                }
                if (nbits < kLut10Bits) {
                    break;
                }
            }
        }
        const uint32_t idx = static_cast<uint32_t>(bitbuf) & kLut10Mask;
        const uint8_t meta = table->lut10_meta[idx];
        const uint32_t cnt = meta >> 4u;
        const uint32_t used = meta & 0x0Fu;
        if (cnt == 0u) {
            return false;
        }
        std::memcpy(exp_buf + pos, &table->lut10_syms[idx], 4u);
        pos += cnt;
        bitbuf >>= used;
        nbits -= used;
    }

    while (pos < HM_ENGRAM_WEIGHT_BYTES) {
        while (nbits <= 56u && p < end) {
            bitbuf |= static_cast<uint64_t>(*p++) << nbits;
            nbits += 8u;
        }
        const uint32_t idx = static_cast<uint32_t>(bitbuf) & 0xFFu;
        const uint8_t l = table->lut1_len[idx];
        if (l == 0u || l > nbits) {
            return false;
        }
        exp_buf[pos++] = table->lut1_sym[idx];
        bitbuf >>= l;
        nbits -= l;
    }

    /* All bytes consumed, remaining padding < 8 bits and strictly zero. */
    return p == end && nbits < 8u && bitbuf == 0u;
}

#if HM_HMF8_X86_SIMD
__attribute__((target("avx512f,avx512bw,avx512vl")))
void assemble_weights_avx512(const uint8_t *sm_packed,
                             const uint8_t *exp_shifted,
                             uint8_t *out_weights) {
    alignas(16) static constexpr uint8_t kSmLut[16] = {
        0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
        0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87
    };
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i *>(kSmLut));
    const __m512i lut_sm = _mm512_broadcast_i32x4(lut128);
    const __m512i mask_lo = _mm512_set1_epi16(0x000F);
    const __m512i mask_hi = _mm512_set1_epi16(0x0F00);

    for (uint32_t blk = 0; blk < 4u; ++blk) {
        const __m256i sm32 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(sm_packed + blk * 32u));
        const __m512i wide = _mm512_cvtepu8_epi16(sm32);
        const __m512i lo = _mm512_and_si512(wide, mask_lo);
        const __m512i hi = _mm512_and_si512(_mm512_slli_epi16(wide, 4), mask_hi);
        const __m512i nibs = _mm512_or_si512(lo, hi);
        const __m512i sm_bits = _mm512_shuffle_epi8(lut_sm, nibs);
        const __m512i exp_bits = _mm512_loadu_si512(
            reinterpret_cast<const __m512i *>(exp_shifted + blk * 64u));
        const __m512i result = _mm512_or_si512(sm_bits, exp_bits);
        _mm512_storeu_si512(
            reinterpret_cast<__m512i *>(out_weights + blk * 64u), result);
    }
}
#endif

void assemble_weights_scalar(const uint8_t *sm_packed,
                             const uint8_t *exp_shifted,
                             uint8_t *out_weights) {
    for (uint32_t i = 0; i < HM_ENGRAM_HMF8_SM_PACKED_BYTES; ++i) {
        const uint8_t pair = sm_packed[i];
        const uint8_t n0 = pair & 0x0Fu;
        const uint8_t n1 = pair >> 4u;
        out_weights[2u * i] = static_cast<uint8_t>(
            ((n0 & 0x08u) << 4u) | exp_shifted[2u * i] | (n0 & 0x07u));
        out_weights[2u * i + 1u] = static_cast<uint8_t>(
            ((n1 & 0x08u) << 4u) | exp_shifted[2u * i + 1u] | (n1 & 0x07u));
    }
}

/* Aligned arena buffer supporting optional mmap + MADV_HUGEPAGE for large arenas. */
struct ArenaBuffer {
    uint8_t *ptr = nullptr;
    size_t len = 0;
    bool mapped = false;

    ArenaBuffer() = default;
    ArenaBuffer(const ArenaBuffer &) = delete;
    ArenaBuffer &operator=(const ArenaBuffer &) = delete;
    ~ArenaBuffer() { reset(); }

    void reset() {
        if (ptr != nullptr) {
            if (mapped) {
                munmap(ptr, len);
            } else {
                delete[] ptr;
            }
            ptr = nullptr;
            len = 0;
            mapped = false;
        }
    }

    bool allocate(size_t bytes, bool use_thp) {
        reset();
        if (bytes == 0u) {
            return true;
        }
        if (use_thp && bytes >= (2u << 20)) {
            void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
                (void)madvise(p, bytes, MADV_HUGEPAGE);
#endif
                ptr = static_cast<uint8_t *>(p);
                len = bytes;
                mapped = true;
                return true;
            }
        }
        uint8_t *raw = new (std::nothrow) uint8_t[bytes];
        if (!raw) {
            return false;
        }
        ptr = raw;
        len = bytes;
        mapped = false;
        return true;
    }
};

/* Co-located 12-byte directory entry for offset_stride == 8 (1.50 B/row):
 * keeps rel_off and all 8 row-length deltas in one cache line so lookup takes
 * only 2 DRAM loads (directory -> row payload) instead of 3. */
struct Stride8Group {
    uint32_t rel_off;
    uint8_t deltas[8]; /* row_len[i] - kMinRowBytes for i < k, 0 for i >= k */
};
static_assert(sizeof(Stride8Group) == 12u, "Stride8Group must be 12 bytes");

}  // namespace

struct hm_engram_hmf8_arena {
    uint32_t layer_idx = 0;
    uint32_t rank = 0;
    uint32_t ngram_idx = 0;
    uint32_t offset_stride = 1;
    uint64_t local_row_start = 0;
    uint64_t row_count = 0;
    hm_engram_hmf8_table_t table{};
    std::vector<uint64_t> seg_base;
    std::vector<uint32_t> rel_off;        /* used when offset_stride == 1 */
    std::vector<Stride8Group> grp8_dir;   /* used when offset_stride == 8 */
    ArenaBuffer payload;
    uint32_t min_row_bytes = 0;
    uint32_t max_row_bytes = 0;
    std::atomic<uint8_t> ready{0};
};

namespace {

/* Helper to append encoded rows into an arena's directory and payload buffers. */
struct ArenaEncoder {
    uint32_t stride = 1;
    uint32_t groups_per_seg = kSegRows;
    std::vector<uint64_t> seg_base;
    std::vector<uint32_t> rel_off;
    std::vector<Stride8Group> grp8_dir;
    std::vector<uint8_t> payload;
    uint32_t min_row = UINT32_MAX;
    uint32_t max_row = 0;

    /* Pending group staging for stride == 8. */
    uint8_t grp_rows[8][kMaxRowBytes];
    uint16_t grp_lens[8] = {};
    uint32_t grp_fill = 0;
    uint64_t emitted_groups = 0;

    void init(uint64_t row_count, uint32_t offset_stride) {
        stride = offset_stride;
        groups_per_seg = kSegRows / stride;
        const uint64_t num_groups = (row_count + stride - 1u) / stride;
        const uint64_t num_segs = (row_count + kSegRows - 1u) / kSegRows;
        seg_base.reserve(static_cast<size_t>(num_segs + 1u));
        if (stride == 1u) {
            rel_off.reserve(static_cast<size_t>(num_groups));
        } else {
            grp8_dir.reserve(static_cast<size_t>(num_groups));
        }
        payload.reserve(static_cast<size_t>(std::min<uint64_t>(
            row_count * 224ULL, 64ULL << 20)));
        seg_base.push_back(0u);
    }

    bool flush_group() {
        if (grp_fill == 0u) return true;
        const uint64_t cur_seg = emitted_groups / groups_per_seg;
        if (cur_seg >= seg_base.size()) {
            seg_base.push_back(payload.size());
        }
        const uint64_t rel = payload.size() - seg_base[static_cast<size_t>(cur_seg)];
        if (rel > UINT32_MAX) {
            return false;
        }
        if (stride == 1u) {
            rel_off.push_back(static_cast<uint32_t>(rel));
        } else {
            Stride8Group g{};
            g.rel_off = static_cast<uint32_t>(rel);
            for (uint32_t i = 0; i < grp_fill; ++i) {
                const uint32_t delta = grp_lens[i] - kMinRowBytes;
                if (delta > 255u) return false;
                g.deltas[i] = static_cast<uint8_t>(delta);
            }
            grp8_dir.push_back(g);
        }
        for (uint32_t i = 0; i < grp_fill; ++i) {
            payload.insert(payload.end(), grp_rows[i], grp_rows[i] + grp_lens[i]);
        }
        grp_fill = 0u;
        ++emitted_groups;
        return true;
    }

    hm_transport_status_t push_row(const hm_engram_hmf8_table_t *tbl,
                                   const uint8_t raw_payload[HM_ENGRAM_ROW_SLOT_BYTES]) {
        size_t len = 0;
        hm_transport_status_t st = hm_engram_hmf8_encode_row(
            tbl, raw_payload, grp_rows[grp_fill], kMaxRowBytes, &len);
        if (st != HM_TRANSPORT_OK) {
            return st;
        }
        if (len < kMinRowBytes || len > kMaxRowBytes) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        min_row = std::min<uint32_t>(min_row, static_cast<uint32_t>(len));
        max_row = std::max<uint32_t>(max_row, static_cast<uint32_t>(len));
        grp_lens[grp_fill] = static_cast<uint16_t>(len);
        ++grp_fill;
        if (grp_fill == stride) {
            if (!flush_group()) {
                return HM_TRANSPORT_E_CAPACITY;
            }
        }
        return HM_TRANSPORT_OK;
    }

    bool finish() {
        if (!flush_group()) {
            return false;
        }
        seg_base.push_back(payload.size());
        return true;
    }
};

hm_transport_status_t finalize_arena(const hm_engram_hmf8_arena_config_t *config,
                                     uint32_t stride,
                                     const hm_engram_hmf8_table_t &tbl,
                                     ArenaEncoder &enc,
                                     hm_engram_hmf8_arena_t **out_arena) {
    if (!enc.finish()) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    std::unique_ptr<hm_engram_hmf8_arena_t> arena(new (std::nothrow) hm_engram_hmf8_arena());
    if (!arena) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    arena->layer_idx = config->layer_idx;
    arena->rank = config->rank;
    arena->ngram_idx = config->ngram_idx;
    arena->offset_stride = stride;
    arena->local_row_start = config->local_row_start;
    arena->row_count = config->row_count;
    arena->table = tbl;
    arena->seg_base = std::move(enc.seg_base);
    arena->rel_off = std::move(enc.rel_off);
    arena->grp8_dir = std::move(enc.grp8_dir);
    arena->min_row_bytes = enc.min_row == UINT32_MAX ? 0u : enc.min_row;
    arena->max_row_bytes = enc.max_row;
    if (!arena->payload.allocate(enc.payload.size(), config->use_thp != 0)) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    if (!enc.payload.empty()) {
        std::memcpy(arena->payload.ptr, enc.payload.data(), enc.payload.size());
    }
    arena->ready.store(1u, std::memory_order_release);
    *out_arena = arena.release();
    return HM_TRANSPORT_OK;
}

bool validate_arena_config(const hm_engram_hmf8_arena_config_t *config, uint32_t *stride_out) {
    if (config == nullptr || config->row_count == 0u) {
        return false;
    }
    if (config->layer_idx >= HM_ENGRAM_LAYERS || config->rank >= HM_RDMA_WORLD_SIZE) {
        return false;
    }
    if (config->ngram_idx != UINT32_MAX &&
        config->ngram_idx >= HM_ENGRAM_MAX_NGRAM_SIZE - 1u) {
        return false;
    }
    if (config->local_row_start > UINT64_MAX - config->row_count) {
        return false;
    }
    const uint32_t stride = config->offset_stride == 0u ? 1u : config->offset_stride;
    if (stride != 1u && stride != 8u) {
        return false;
    }
    *stride_out = stride;
    return true;
}

bool locate_row_slice(const hm_engram_hmf8_arena_t *arena,
                      uint64_t idx,
                      const uint8_t **src_out,
                      size_t *len_out) {
    const uint32_t stride = arena->offset_stride;
    if (stride == 1u) {
        const uint64_t seg = idx / kSegRows;
        if (seg + 1u >= arena->seg_base.size() || idx >= arena->rel_off.size()) {
            return false;
        }
        const uint64_t g_start = arena->seg_base[static_cast<size_t>(seg)] +
                                 arena->rel_off[static_cast<size_t>(idx)];
        const bool same_seg_next =
            (idx + 1u < arena->rel_off.size()) && ((idx + 1u) / kSegRows == seg);
        const uint64_t g_end =
            same_seg_next
                ? (arena->seg_base[static_cast<size_t>(seg)] +
                   arena->rel_off[static_cast<size_t>(idx + 1u)])
                : arena->seg_base[static_cast<size_t>(seg + 1u)];
        if (g_start > g_end || g_end > arena->payload.len) {
            return false;
        }
        const uint64_t len = g_end - g_start;
        if (len < kMinRowBytes || len > kMaxRowBytes) {
            return false;
        }
        *src_out = arena->payload.ptr + g_start;
        *len_out = static_cast<size_t>(len);
        return true;
    }
    const uint64_t group = idx >> 3u;
    const uint32_t slot = static_cast<uint32_t>(idx & 7u);
    const uint64_t groups_per_seg = kSegRows >> 3u;
    const uint64_t seg = group / groups_per_seg;
    if (seg + 1u >= arena->seg_base.size() || group >= arena->grp8_dir.size()) {
        return false;
    }
    const Stride8Group &g = arena->grp8_dir[static_cast<size_t>(group)];
    uint64_t off = arena->seg_base[static_cast<size_t>(seg)] + g.rel_off;
    for (uint32_t i = 0; i < slot; ++i) {
        off += kMinRowBytes + g.deltas[i];
    }
    const uint64_t len = static_cast<uint64_t>(kMinRowBytes) + g.deltas[slot];
    if (len < kMinRowBytes || len > kMaxRowBytes || off > arena->payload.len ||
        len > arena->payload.len - off) {
        return false;
    }
    *src_out = arena->payload.ptr + off;
    *len_out = static_cast<size_t>(len);
    return true;
}

}  // namespace

extern "C" {

int hm_engram_hmf8_has_avx512(void) {
    return cpu_has_avx512() ? 1 : 0;
}

hm_transport_status_t hm_engram_hmf8_init_table_from_spec(
    const uint8_t scale_lut[HM_ENGRAM_HMF8_SCALE_LUT_LEN],
    const uint8_t exp_len[HM_ENGRAM_HMF8_EXP_SYMBOLS],
    hm_engram_hmf8_table_t *out_table) {
    if (scale_lut == nullptr || exp_len == nullptr || out_table == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    hm_engram_hmf8_table_t tbl{};
    std::memcpy(tbl.scale_lut, scale_lut, HM_ENGRAM_HMF8_SCALE_LUT_LEN);
    std::memset(tbl.scale_map_idx, HM_ENGRAM_HMF8_INVALID_SYM, sizeof(tbl.scale_map_idx));
    for (uint32_t i = 0; i < HM_ENGRAM_HMF8_SCALE_LUT_LEN; ++i) {
        /* Reject duplicate scale_lut entries only if caller needs deterministic map:
         * keep first occurrence so encode/decode remain bijective on top-4 distinct scales. */
        if (tbl.scale_map_idx[scale_lut[i]] == HM_ENGRAM_HMF8_INVALID_SYM) {
            tbl.scale_map_idx[scale_lut[i]] = static_cast<uint8_t>(i);
        }
    }

    struct ActiveSym {
        uint8_t len;
        uint8_t sym;
    };
    ActiveSym active[kExpSyms];
    uint32_t n_active = 0;
    uint32_t kraft = 0;
    for (uint32_t s = 0; s < kExpSyms; ++s) {
        const uint8_t l = exp_len[s];
        if (l > kMaxCodeLen) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        tbl.exp_len[s] = l;
        if (l > 0u) {
            active[n_active++] = {l, static_cast<uint8_t>(s)};
            kraft += 1u << (kMaxCodeLen - l);
        }
    }
    if (n_active == 0u || kraft > kLut1Size) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    if (n_active == 1u) {
        if (active[0].len != 1u) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
    } else if (kraft != kLut1Size) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }

    std::sort(active, active + n_active, [](const ActiveSym &a, const ActiveSym &b) {
        if (a.len != b.len) return a.len < b.len;
        return a.sym < b.sym;
    });

    std::memset(tbl.lut1_sym, HM_ENGRAM_HMF8_INVALID_SYM, sizeof(tbl.lut1_sym));
    std::memset(tbl.lut1_len, 0, sizeof(tbl.lut1_len));

    uint32_t code = 0;
    uint8_t prev_len = active[0].len;
    for (uint32_t i = 0; i < n_active; ++i) {
        const uint8_t l = active[i].len;
        const uint8_t s = active[i].sym;
        if (i > 0u) {
            code = (code + 1u) << (l - prev_len);
        }
        prev_len = l;
        const uint8_t rev = bit_reverse_len(code, l);
        tbl.exp_rev_code[s] = rev;
        const uint32_t step = 1u << l;
        const uint8_t shifted_sym = static_cast<uint8_t>(s << 3u);
        for (uint32_t suf = 0; suf < kLut1Size; suf += step) {
            tbl.lut1_sym[suf | rev] = shifted_sym;
            tbl.lut1_len[suf | rev] = l;
        }
    }

    /* Populate 10-bit multi-symbol LUT (up to 4 symbols per lookup). */
    for (uint32_t idx = 0; idx < kLut10Size; ++idx) {
        uint32_t cur = idx;
        uint32_t used = 0;
        uint32_t packed = 0;
        uint32_t cnt = 0;
        while (cnt < 4u) {
            const uint8_t l = tbl.lut1_len[cur & 0xFFu];
            if (l == 0u || used + l > kLut10Bits) {
                break;
            }
            const uint8_t s = tbl.lut1_sym[cur & 0xFFu];
            packed |= static_cast<uint32_t>(s) << (cnt * 8u);
            cur >>= l;
            used += l;
            ++cnt;
        }
        tbl.lut10_syms[idx] = packed;
        tbl.lut10_meta[idx] = static_cast<uint8_t>((cnt << 4u) | used);
    }

    *out_table = tbl;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_build_table(
    const uint64_t exp_hist[HM_ENGRAM_HMF8_EXP_SYMBOLS],
    const uint64_t scale_hist[256],
    hm_engram_hmf8_table_t *out_table) {
    if (exp_hist == nullptr || scale_hist == nullptr || out_table == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint8_t exp_len[kExpSyms];
    if (!package_merge_16(exp_hist, exp_len)) {
        return HM_TRANSPORT_E_INVALID;
    }
    struct ScaleCount {
        uint64_t count;
        uint8_t scale;
    };
    ScaleCount scales[256];
    for (uint32_t i = 0; i < 256u; ++i) {
        scales[i] = {scale_hist[i], static_cast<uint8_t>(i)};
    }
    std::sort(scales, scales + 256, [](const ScaleCount &a, const ScaleCount &b) {
        if (a.count != b.count) return a.count > b.count;
        return a.scale < b.scale;
    });
    uint8_t scale_lut[HM_ENGRAM_HMF8_SCALE_LUT_LEN];
    for (uint32_t i = 0; i < HM_ENGRAM_HMF8_SCALE_LUT_LEN; ++i) {
        scale_lut[i] = scales[i].scale;
    }
    return hm_engram_hmf8_init_table_from_spec(scale_lut, exp_len, out_table);
}

hm_transport_status_t hm_engram_hmf8_encode_row(
    const hm_engram_hmf8_table_t *table,
    const uint8_t raw_payload[HM_ENGRAM_ROW_SLOT_BYTES],
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len) {
    if (table == nullptr || raw_payload == nullptr || out_buf == nullptr ||
        out_len == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    for (uint32_t p = 0; p < HM_ENGRAM_SLOT_PAD_BYTES; ++p) {
        if (raw_payload[HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES + p] != 0u) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
    }

    uint8_t tmp[kMaxRowBytes];
    for (uint32_t i = 0; i < HM_ENGRAM_HMF8_SM_PACKED_BYTES; ++i) {
        const uint8_t w0 = raw_payload[2u * i];
        const uint8_t w1 = raw_payload[2u * i + 1u];
        const uint8_t n0 = static_cast<uint8_t>(((w0 >> 4u) & 0x08u) | (w0 & 0x07u));
        const uint8_t n1 = static_cast<uint8_t>(((w1 >> 4u) & 0x08u) | (w1 & 0x07u));
        tmp[i] = static_cast<uint8_t>(n0 | (n1 << 4u));
    }

    uint16_t s_word = 0;
    uint8_t esc_mask = 0;
    uint8_t esc_scales[HM_ENGRAM_SCALE_BYTES];
    uint32_t esc_cnt = 0;
    for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
        const uint8_t sv = raw_payload[HM_ENGRAM_WEIGHT_BYTES + j];
        const uint8_t idx = table->scale_map_idx[sv];
        if (idx < HM_ENGRAM_HMF8_SCALE_LUT_LEN) {
            s_word |= static_cast<uint16_t>(static_cast<uint32_t>(idx) << (2u * j));
        } else {
            esc_mask |= static_cast<uint8_t>(1u << j);
            esc_scales[esc_cnt++] = sv;
        }
    }
    write_le16(tmp + HM_ENGRAM_HMF8_SM_PACKED_BYTES, s_word);
    tmp[HM_ENGRAM_HMF8_SM_PACKED_BYTES + 2u] = esc_mask;
    if (esc_cnt > 0u) {
        std::memcpy(
            tmp + HM_ENGRAM_HMF8_SM_PACKED_BYTES + HM_ENGRAM_HMF8_SCALE_HDR_BYTES,
            esc_scales, esc_cnt);
    }

    size_t out_pos =
        HM_ENGRAM_HMF8_SM_PACKED_BYTES + HM_ENGRAM_HMF8_SCALE_HDR_BYTES + esc_cnt;
    uint64_t bitbuf = 0;
    uint32_t nbits = 0;
    for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
        const uint8_t e = static_cast<uint8_t>((raw_payload[i] >> 3u) & 0x0Fu);
        const uint8_t l = table->exp_len[e];
        if (l == 0u || l > kMaxCodeLen) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        bitbuf |= static_cast<uint64_t>(table->exp_rev_code[e]) << nbits;
        nbits += l;
        while (nbits >= 8u) {
            tmp[out_pos++] = static_cast<uint8_t>(bitbuf & 0xFFu);
            bitbuf >>= 8u;
            nbits -= 8u;
        }
    }
    if (nbits > 0u) {
        tmp[out_pos++] = static_cast<uint8_t>(bitbuf & 0xFFu);
    }
    if (out_pos > out_cap) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    std::memcpy(out_buf, tmp, out_pos);
    *out_len = out_pos;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_decode_row_scalar(
    const hm_engram_hmf8_table_t *table,
    const uint8_t *src,
    size_t src_len,
    uint8_t out_payload[HM_ENGRAM_ROW_SLOT_BYTES]) {
    if (table == nullptr || src == nullptr || out_payload == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (src_len < kMinRowBytes || src_len > kMaxRowBytes) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    uint8_t scales[HM_ENGRAM_SCALE_BYTES];
    size_t exp_off = 0;
    if (!decode_scales(src, src_len, table->scale_lut, scales, &exp_off)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    const size_t exp_len = src_len - exp_off;
    if (exp_len < HM_ENGRAM_HMF8_MIN_EXP_BYTES || exp_len > HM_ENGRAM_HMF8_MAX_EXP_BYTES) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    uint8_t exp_buf[HM_ENGRAM_WEIGHT_BYTES];
    const uint8_t *p = src + exp_off;
    const uint8_t *const end = src + src_len;
    uint32_t bitbuf = 0;
    uint32_t nbits = 0;
    for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
        while (nbits < kMaxCodeLen && p < end) {
            bitbuf |= static_cast<uint32_t>(*p++) << nbits;
            nbits += 8u;
        }
        const uint32_t idx = bitbuf & 0xFFu;
        const uint8_t l = table->lut1_len[idx];
        if (l == 0u || l > nbits) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        exp_buf[i] = table->lut1_sym[idx];
        bitbuf >>= l;
        nbits -= l;
    }
    if (p != end || nbits >= 8u || bitbuf != 0u) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    /* Commit output only after full validation passes (zero partial output on error). */
    assemble_weights_scalar(src, exp_buf, out_payload);
    std::memcpy(out_payload + HM_ENGRAM_WEIGHT_BYTES, scales, HM_ENGRAM_SCALE_BYTES);
    std::memset(out_payload + HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES, 0,
                HM_ENGRAM_SLOT_PAD_BYTES);
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_decode_row_avx512(
    const hm_engram_hmf8_table_t *table,
    const uint8_t *src,
    size_t src_len,
    uint8_t out_payload[HM_ENGRAM_ROW_SLOT_BYTES]) {
    if (table == nullptr || src == nullptr || out_payload == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (src_len < kMinRowBytes || src_len > kMaxRowBytes) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    uint8_t scales[HM_ENGRAM_SCALE_BYTES];
    size_t exp_off = 0;
    if (!decode_scales(src, src_len, table->scale_lut, scales, &exp_off)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    alignas(64) uint8_t exp_buf[HM_ENGRAM_WEIGHT_BYTES + 8u];
    if (!decode_exponents_fast(table, src + exp_off, src_len - exp_off, exp_buf)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
#if HM_HMF8_X86_SIMD
    if (cpu_has_avx512()) {
        assemble_weights_avx512(src, exp_buf, out_payload);
    } else {
        assemble_weights_scalar(src, exp_buf, out_payload);
    }
#else
    assemble_weights_scalar(src, exp_buf, out_payload);
#endif
    std::memcpy(out_payload + HM_ENGRAM_WEIGHT_BYTES, scales, HM_ENGRAM_SCALE_BYTES);
    std::memset(out_payload + HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES, 0,
                HM_ENGRAM_SLOT_PAD_BYTES);
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_decode_row(
    const hm_engram_hmf8_table_t *table,
    const uint8_t *src,
    size_t src_len,
    uint8_t out_payload[HM_ENGRAM_ROW_SLOT_BYTES]) {
    return hm_engram_hmf8_decode_row_avx512(table, src, src_len, out_payload);
}

hm_transport_status_t hm_engram_hmf8_arena_build_from_rows(
    const hm_engram_hmf8_arena_config_t *config,
    const uint8_t *raw_rows_272,
    hm_engram_hmf8_arena_t **out_arena) {
    if (out_arena == nullptr || raw_rows_272 == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_arena = nullptr;
    uint32_t stride = 1;
    if (!validate_arena_config(config, &stride)) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (config->row_count > (std::numeric_limits<size_t>::max() / HM_ENGRAM_ROW_SLOT_BYTES)) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    try {
        uint64_t exp_hist[kExpSyms] = {};
        uint64_t scale_hist[256] = {};
        for (uint64_t r = 0; r < config->row_count; ++r) {
            const uint8_t *row = raw_rows_272 + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
            for (uint32_t p = 0; p < HM_ENGRAM_SLOT_PAD_BYTES; ++p) {
                if (row[HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES + p] != 0u) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
            for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
                ++exp_hist[(row[i] >> 3u) & 0x0Fu];
            }
            for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
                ++scale_hist[row[HM_ENGRAM_WEIGHT_BYTES + j]];
            }
        }
        hm_engram_hmf8_table_t tbl{};
        hm_transport_status_t st = hm_engram_hmf8_build_table(exp_hist, scale_hist, &tbl);
        if (st != HM_TRANSPORT_OK) {
            return st;
        }
        ArenaEncoder enc;
        enc.init(config->row_count, stride);
        for (uint64_t r = 0; r < config->row_count; ++r) {
            const uint8_t *row = raw_rows_272 + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
            st = enc.push_row(&tbl, row);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
        }
        return finalize_arena(config, stride, tbl, enc, out_arena);
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

hm_transport_status_t hm_engram_hmf8_arena_load_raw_shard(
    const hm_engram_hmf8_arena_config_t *config,
    const char *shard_path,
    uint64_t timeout_ns,
    hm_engram_hmf8_arena_t **out_arena) {
    if (out_arena == nullptr || shard_path == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_arena = nullptr;
    uint32_t stride = 1;
    if (!validate_arena_config(config, &stride)) {
        return HM_TRANSPORT_E_INVALID;
    }
    struct FdGuard {
        int fd;
        ~FdGuard() {
            if (fd >= 0) close(fd);
        }
    };
    FdGuard guard{open(shard_path, O_RDONLY | O_CLOEXEC)};
    if (guard.fd < 0) {
        return HM_TRANSPORT_E_IO;
    }
    struct stat st_buf {};
    if (fstat(guard.fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size <= 0 ||
        (static_cast<uint64_t>(st_buf.st_size) % HM_ENGRAM_BLOCK_BYTES) != 0u) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    const uint64_t block_count = static_cast<uint64_t>(st_buf.st_size) / HM_ENGRAM_BLOCK_BYTES;
    const uint64_t first_row = config->local_row_start;
    const uint64_t last_row = first_row + config->row_count - 1u;
    const uint64_t first_block = first_row / HM_ENGRAM_ROWS_PER_BLOCK;
    const uint64_t last_block = last_row / HM_ENGRAM_ROWS_PER_BLOCK;
    if (last_block >= block_count) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    const uint64_t start_ns = mono_now_ns();
    const uint64_t timeout = timeout_ns == 0u ? 60000000000ULL : timeout_ns;
    const uint64_t deadline =
        timeout > UINT64_MAX - start_ns ? UINT64_MAX : start_ns + timeout;

    try {
        const uint32_t chunk_blocks = 1024u;
        std::vector<uint8_t> buf(static_cast<size_t>(chunk_blocks) * HM_ENGRAM_BLOCK_BYTES);
        auto read_chunk = [&](uint64_t b0, uint64_t nblocks) -> hm_transport_status_t {
            const size_t want = static_cast<size_t>(nblocks) * HM_ENGRAM_BLOCK_BYTES;
            size_t got = 0;
            while (got < want) {
                ssize_t n = pread(guard.fd, buf.data() + got, want - got,
                                  static_cast<off_t>(b0 * HM_ENGRAM_BLOCK_BYTES + got));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return HM_TRANSPORT_E_IO;
                }
                if (n == 0) {
                    return HM_TRANSPORT_E_SHORT_READ;
                }
                got += static_cast<size_t>(n);
            }
            return HM_TRANSPORT_OK;
        };

        /* Pass 1: validate block/slot pads and collect exact exponent/scale histograms. */
        uint64_t exp_hist[kExpSyms] = {};
        uint64_t scale_hist[256] = {};
        for (uint64_t b0 = first_block; b0 <= last_block; b0 += chunk_blocks) {
            if (mono_now_ns() >= deadline) return HM_TRANSPORT_E_TIMEOUT;
            const uint64_t nblocks = std::min<uint64_t>(chunk_blocks, last_block - b0 + 1u);
            hm_transport_status_t st = read_chunk(b0, nblocks);
            if (st != HM_TRANSPORT_OK) return st;
            for (uint64_t bi = 0; bi < nblocks; ++bi) {
                const uint8_t *blk = buf.data() + static_cast<size_t>(bi) * HM_ENGRAM_BLOCK_BYTES;
                const uint8_t *trail = blk + HM_ENGRAM_ROWS_PER_BLOCK * HM_ENGRAM_ROW_SLOT_BYTES;
                for (uint32_t p = 0; p < HM_ENGRAM_TRAILING_PAD_BYTES; ++p) {
                    if (trail[p] != 0u) return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
            const uint64_t row_begin = std::max(first_row, b0 * HM_ENGRAM_ROWS_PER_BLOCK);
            const uint64_t row_end =
                std::min(last_row + 1u, (b0 + nblocks) * HM_ENGRAM_ROWS_PER_BLOCK);
            for (uint64_t row = row_begin; row < row_end; ++row) {
                const uint64_t block = row / HM_ENGRAM_ROWS_PER_BLOCK;
                const uint64_t slot = row % HM_ENGRAM_ROWS_PER_BLOCK;
                const uint8_t *rp = buf.data() +
                                    static_cast<size_t>(block - b0) * HM_ENGRAM_BLOCK_BYTES +
                                    static_cast<size_t>(slot) * HM_ENGRAM_ROW_SLOT_BYTES;
                for (uint32_t p = 0; p < HM_ENGRAM_SLOT_PAD_BYTES; ++p) {
                    if (rp[HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES + p] != 0u) {
                        return HM_TRANSPORT_E_BAD_LAYOUT;
                    }
                }
                for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
                    ++exp_hist[(rp[i] >> 3u) & 0x0Fu];
                }
                for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
                    ++scale_hist[rp[HM_ENGRAM_WEIGHT_BYTES + j]];
                }
            }
        }

        hm_engram_hmf8_table_t tbl{};
        hm_transport_status_t st = hm_engram_hmf8_build_table(exp_hist, scale_hist, &tbl);
        if (st != HM_TRANSPORT_OK) return st;

        /* Pass 2: encode rows sequentially into flat HME8 arena. */
        ArenaEncoder enc;
        enc.init(config->row_count, stride);
        for (uint64_t b0 = first_block; b0 <= last_block; b0 += chunk_blocks) {
            if (mono_now_ns() >= deadline) return HM_TRANSPORT_E_TIMEOUT;
            const uint64_t nblocks = std::min<uint64_t>(chunk_blocks, last_block - b0 + 1u);
            st = read_chunk(b0, nblocks);
            if (st != HM_TRANSPORT_OK) return st;
            const uint64_t row_begin = std::max(first_row, b0 * HM_ENGRAM_ROWS_PER_BLOCK);
            const uint64_t row_end =
                std::min(last_row + 1u, (b0 + nblocks) * HM_ENGRAM_ROWS_PER_BLOCK);
            for (uint64_t row = row_begin; row < row_end; ++row) {
                const uint64_t block = row / HM_ENGRAM_ROWS_PER_BLOCK;
                const uint64_t slot = row % HM_ENGRAM_ROWS_PER_BLOCK;
                const uint8_t *rp = buf.data() +
                                    static_cast<size_t>(block - b0) * HM_ENGRAM_BLOCK_BYTES +
                                    static_cast<size_t>(slot) * HM_ENGRAM_ROW_SLOT_BYTES;
                st = enc.push_row(&tbl, rp);
                if (st != HM_TRANSPORT_OK) return st;
            }
        }
        return finalize_arena(config, stride, tbl, enc, out_arena);
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

hm_transport_status_t hm_engram_hmf8_arena_lookup(
    const hm_engram_hmf8_arena_t *arena,
    uint64_t local_row,
    uint8_t payload_out[HM_ENGRAM_ROW_SLOT_BYTES],
    int *hit_out) {
    if (arena == nullptr || payload_out == nullptr || hit_out == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (arena->ready.load(std::memory_order_acquire) != 1u ||
        local_row < arena->local_row_start) {
        *hit_out = 0;
        return HM_TRANSPORT_OK;
    }
    const uint64_t idx = local_row - arena->local_row_start;
    if (idx >= arena->row_count) {
        *hit_out = 0;
        return HM_TRANSPORT_OK;
    }
    const uint8_t *src = nullptr;
    size_t src_len = 0;
    if (!locate_row_slice(arena, idx, &src, &src_len)) {
        *hit_out = 0;
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    hm_transport_status_t st =
        hm_engram_hmf8_decode_row(&arena->table, src, src_len, payload_out);
    if (st != HM_TRANSPORT_OK) {
        *hit_out = 0;
        return st;
    }
    *hit_out = 1;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_arena_stats(
    const hm_engram_hmf8_arena_t *arena,
    hm_engram_hmf8_arena_stats_t *out_stats) {
    if (arena == nullptr || out_stats == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->row_count = arena->row_count;
    out_stats->payload_bytes = arena->payload.len;
    out_stats->offset_bytes = arena->offset_stride == 1u
                                  ? arena->rel_off.size() * sizeof(uint32_t)
                                  : arena->grp8_dir.size() * sizeof(Stride8Group);
    out_stats->seg_base_bytes = arena->seg_base.size() * sizeof(uint64_t);
    out_stats->total_bytes = HM_ENGRAM_HMF8_HEADER_BYTES + out_stats->seg_base_bytes +
                             out_stats->offset_bytes + out_stats->payload_bytes;
    out_stats->offset_stride = arena->offset_stride;
    out_stats->min_row_bytes = arena->min_row_bytes;
    out_stats->max_row_bytes = arena->max_row_bytes;
    out_stats->mean_row_bytes =
        arena->row_count > 0u
            ? static_cast<double>(out_stats->total_bytes) /
                  static_cast<double>(arena->row_count)
            : 0.0;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_arena_serialized_size(
    const hm_engram_hmf8_arena_t *arena,
    size_t *out_size) {
    if (arena == nullptr || out_size == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint64_t seg_bytes = static_cast<uint64_t>(arena->seg_base.size()) * sizeof(uint64_t);
    const uint64_t off_bytes =
        arena->offset_stride == 1u
            ? static_cast<uint64_t>(arena->rel_off.size()) * sizeof(uint32_t)
            : static_cast<uint64_t>(arena->grp8_dir.size()) * sizeof(Stride8Group);
    const uint64_t total =
        static_cast<uint64_t>(HM_ENGRAM_HMF8_HEADER_BYTES) + seg_bytes + off_bytes +
        arena->payload.len;
    if (total > std::numeric_limits<size_t>::max()) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    *out_size = static_cast<size_t>(total);
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_arena_serialize(
    const hm_engram_hmf8_arena_t *arena,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_written) {
    if (arena == nullptr || out_buf == nullptr || out_written == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    size_t need = 0;
    hm_transport_status_t st = hm_engram_hmf8_arena_serialized_size(arena, &need);
    if (st != HM_TRANSPORT_OK) return st;
    if (out_cap < need) return HM_TRANSPORT_E_CAPACITY;

    uint8_t hdr[HM_ENGRAM_HMF8_HEADER_BYTES];
    std::memset(hdr, 0, sizeof(hdr));
    write_le32(hdr + 0, HM_ENGRAM_HMF8_MAGIC);
    write_le32(hdr + 4, HM_ENGRAM_HMF8_VERSION);
    write_le32(hdr + 8, arena->layer_idx);
    write_le32(hdr + 12, arena->rank);
    write_le32(hdr + 16, arena->ngram_idx);
    write_le32(hdr + 20, arena->offset_stride);
    write_le64(hdr + 24, arena->local_row_start);
    write_le64(hdr + 32, arena->row_count);
    std::memcpy(hdr + 40, arena->table.scale_lut, HM_ENGRAM_HMF8_SCALE_LUT_LEN);
    for (uint32_t k = 0; k < 8u; ++k) {
        hdr[44u + k] = static_cast<uint8_t>(
            (arena->table.exp_len[2u * k] & 0x0Fu) |
            ((arena->table.exp_len[2u * k + 1u] & 0x0Fu) << 4u));
    }
    write_le32(hdr + 52, static_cast<uint32_t>(arena->seg_base.size() - 1u));
    write_le64(hdr + 56, arena->payload.len);

    size_t pos = 0;
    std::memcpy(out_buf + pos, hdr, sizeof(hdr));
    pos += sizeof(hdr);
    for (uint64_t sb : arena->seg_base) {
        write_le64(out_buf + pos, sb);
        pos += 8u;
    }
    if (arena->offset_stride == 1u) {
        for (uint32_t ro : arena->rel_off) {
            write_le32(out_buf + pos, ro);
            pos += 4u;
        }
    } else {
        for (const Stride8Group &g : arena->grp8_dir) {
            write_le32(out_buf + pos, g.rel_off);
            std::memcpy(out_buf + pos + 4u, g.deltas, 8u);
            pos += 12u;
        }
    }
    if (arena->payload.len > 0u) {
        std::memcpy(out_buf + pos, arena->payload.ptr, arena->payload.len);
        pos += arena->payload.len;
    }
    *out_written = pos;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_hmf8_arena_deserialize(
    const uint8_t *buf,
    size_t buf_len,
    int use_thp,
    hm_engram_hmf8_arena_t **out_arena) {
    if (buf == nullptr || out_arena == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_arena = nullptr;
    if (buf_len < HM_ENGRAM_HMF8_HEADER_BYTES) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    const uint32_t magic = read_le32(buf + 0);
    const uint32_t version = read_le32(buf + 4);
    if (magic != HM_ENGRAM_HMF8_MAGIC || version != HM_ENGRAM_HMF8_VERSION) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    hm_engram_hmf8_arena_config_t cfg{};
    cfg.layer_idx = read_le32(buf + 8);
    cfg.rank = read_le32(buf + 12);
    cfg.ngram_idx = read_le32(buf + 16);
    cfg.offset_stride = read_le32(buf + 20);
    cfg.local_row_start = read_le64(buf + 24);
    cfg.row_count = read_le64(buf + 32);
    cfg.use_thp = use_thp;
    if (cfg.offset_stride != 1u && cfg.offset_stride != 8u) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    uint32_t stride = 0;
    if (!validate_arena_config(&cfg, &stride)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }

    uint8_t scale_lut[HM_ENGRAM_HMF8_SCALE_LUT_LEN];
    std::memcpy(scale_lut, buf + 40, HM_ENGRAM_HMF8_SCALE_LUT_LEN);
    uint8_t exp_len[kExpSyms];
    for (uint32_t k = 0; k < 8u; ++k) {
        exp_len[2u * k] = buf[44u + k] & 0x0Fu;
        exp_len[2u * k + 1u] = (buf[44u + k] >> 4u) & 0x0Fu;
    }
    hm_engram_hmf8_table_t tbl{};
    hm_transport_status_t st = hm_engram_hmf8_init_table_from_spec(scale_lut, exp_len, &tbl);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }

    const uint32_t seg_count = read_le32(buf + 52);
    const uint64_t payload_bytes = read_le64(buf + 56);
    const uint64_t expected_segs = (cfg.row_count + kSegRows - 1u) / kSegRows;
    const uint64_t expected_groups = (cfg.row_count + stride - 1u) / stride;
    if (seg_count != expected_segs || expected_segs == 0u || expected_groups == 0u) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    const unsigned __int128 seg_bytes =
        static_cast<unsigned __int128>(expected_segs + 1u) * sizeof(uint64_t);
    const unsigned __int128 off_bytes =
        static_cast<unsigned __int128>(expected_groups) *
        (stride == 1u ? sizeof(uint32_t) : sizeof(Stride8Group));
    const unsigned __int128 need =
        HM_ENGRAM_HMF8_HEADER_BYTES + seg_bytes + off_bytes + payload_bytes;
    if (need != static_cast<unsigned __int128>(buf_len)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }

    try {
        std::unique_ptr<hm_engram_hmf8_arena_t> arena(new (std::nothrow) hm_engram_hmf8_arena());
        if (!arena) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        arena->layer_idx = cfg.layer_idx;
        arena->rank = cfg.rank;
        arena->ngram_idx = cfg.ngram_idx;
        arena->offset_stride = stride;
        arena->local_row_start = cfg.local_row_start;
        arena->row_count = cfg.row_count;
        arena->table = tbl;
        arena->seg_base.resize(static_cast<size_t>(expected_segs + 1u));

        size_t pos = HM_ENGRAM_HMF8_HEADER_BYTES;
        for (size_t i = 0; i < arena->seg_base.size(); ++i) {
            arena->seg_base[i] = read_le64(buf + pos);
            pos += 8u;
            if (i == 0u && arena->seg_base[i] != 0u) return HM_TRANSPORT_E_BAD_LAYOUT;
            if (i > 0u && arena->seg_base[i] < arena->seg_base[i - 1u]) {
                return HM_TRANSPORT_E_BAD_LAYOUT;
            }
        }
        if (arena->seg_base.back() != payload_bytes) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }

        const uint64_t groups_per_seg = kSegRows / stride;
        if (stride == 1u) {
            arena->rel_off.resize(static_cast<size_t>(expected_groups));
            for (uint64_t g = 0; g < expected_groups; ++g) {
                const uint32_t ro = read_le32(buf + pos);
                pos += 4u;
                arena->rel_off[static_cast<size_t>(g)] = ro;
                const uint64_t seg = g / groups_per_seg;
                const uint64_t seg_len = arena->seg_base[static_cast<size_t>(seg + 1u)] -
                                         arena->seg_base[static_cast<size_t>(seg)];
                if (g % groups_per_seg == 0u) {
                    if (ro != 0u) return HM_TRANSPORT_E_BAD_LAYOUT;
                } else if (ro < arena->rel_off[static_cast<size_t>(g - 1u)]) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
                if (ro > seg_len) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
        } else {
            arena->grp8_dir.resize(static_cast<size_t>(expected_groups));
            for (uint64_t g = 0; g < expected_groups; ++g) {
                Stride8Group entry{};
                entry.rel_off = read_le32(buf + pos);
                std::memcpy(entry.deltas, buf + pos + 4u, 8u);
                pos += 12u;
                arena->grp8_dir[static_cast<size_t>(g)] = entry;
                const uint64_t seg = g / groups_per_seg;
                const uint64_t seg_len = arena->seg_base[static_cast<size_t>(seg + 1u)] -
                                         arena->seg_base[static_cast<size_t>(seg)];
                if (g % groups_per_seg == 0u) {
                    if (entry.rel_off != 0u) return HM_TRANSPORT_E_BAD_LAYOUT;
                } else if (entry.rel_off < arena->grp8_dir[static_cast<size_t>(g - 1u)].rel_off) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
                const uint32_t k = static_cast<uint32_t>(
                    std::min<uint64_t>(8u, cfg.row_count - g * 8u));
                uint64_t grp_sum = 0;
                for (uint32_t i = 0; i < k; ++i) {
                    if (static_cast<uint32_t>(kMinRowBytes) + entry.deltas[i] > kMaxRowBytes) {
                        return HM_TRANSPORT_E_BAD_LAYOUT;
                    }
                    grp_sum += kMinRowBytes + entry.deltas[i];
                }
                for (uint32_t i = k; i < 8u; ++i) {
                    if (entry.deltas[i] != 0u) return HM_TRANSPORT_E_BAD_LAYOUT;
                }
                if (static_cast<uint64_t>(entry.rel_off) + grp_sum > seg_len) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
            /* Verify exact contiguous end of every group. */
            for (uint64_t g = 0; g < expected_groups; ++g) {
                const uint64_t seg = g / groups_per_seg;
                const uint32_t k = static_cast<uint32_t>(
                    std::min<uint64_t>(8u, cfg.row_count - g * 8u));
                uint64_t grp_sum = 0;
                for (uint32_t i = 0; i < k; ++i) grp_sum += kMinRowBytes + arena->grp8_dir[static_cast<size_t>(g)].deltas[i];
                const uint64_t expected_next =
                    (g + 1u < expected_groups && (g + 1u) / groups_per_seg == seg)
                        ? arena->grp8_dir[static_cast<size_t>(g + 1u)].rel_off
                        : (arena->seg_base[static_cast<size_t>(seg + 1u)] -
                           arena->seg_base[static_cast<size_t>(seg)]);
                if (arena->grp8_dir[static_cast<size_t>(g)].rel_off + grp_sum != expected_next) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
        }

        if (!arena->payload.allocate(static_cast<size_t>(payload_bytes), use_thp != 0)) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        if (payload_bytes > 0u) {
            std::memcpy(arena->payload.ptr, buf + pos, static_cast<size_t>(payload_bytes));
        }

        /* Validate every group's row-length boundaries up front so malformed
         * metadata fails closed at deserialize time. */
        uint32_t min_r = UINT32_MAX;
        uint32_t max_r = 0;
        for (uint64_t r = 0; r < cfg.row_count; ++r) {
            const uint8_t *rp = nullptr;
            size_t rlen = 0;
            if (!locate_row_slice(arena.get(), r, &rp, &rlen)) {
                return HM_TRANSPORT_E_BAD_LAYOUT;
            }
            min_r = std::min<uint32_t>(min_r, static_cast<uint32_t>(rlen));
            max_r = std::max<uint32_t>(max_r, static_cast<uint32_t>(rlen));
        }
        arena->min_row_bytes = min_r == UINT32_MAX ? 0u : min_r;
        arena->max_row_bytes = max_r;
        arena->ready.store(1u, std::memory_order_release);
        *out_arena = arena.release();
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

void hm_engram_hmf8_arena_destroy(hm_engram_hmf8_arena_t *arena) {
    delete arena;
}

}  // extern "C"
