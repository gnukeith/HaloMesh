// Lossless BF16 HMB16 (HMB1 Dual-Huffman) & DF11-Lockstep (HMD1) host codec
// and silicon-gate selection helpers.

#include "halomesh_hmb16.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr uint32_t kMaxCodeLen = HM_HMB16_MAX_CODE_LEN; /* 8 */
constexpr uint32_t kLutSize = 1u << kMaxCodeLen;        /* 256 */
constexpr uint16_t kInvalidSym16 = 0xFFFFu;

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

inline uint8_t bit_reverse_len(uint32_t code, uint8_t len) {
    uint8_t rev = 0;
    for (uint8_t b = 0; b < len; ++b) {
        if ((code >> (len - 1u - b)) & 1u) {
            rev |= static_cast<uint8_t>(1u << b);
        }
    }
    return rev;
}

inline uint32_t choose_lanes_per_row(uint32_t cols) {
    const uint32_t blocks_per_row = cols / 32u;
    if (blocks_per_row >= 32u) return 32u;
    if (blocks_per_row >= 8u) return 8u;
    return blocks_per_row;
}

/* Exact Package-Merge length-limited Huffman lengths for K <= 256, max_len = 8. */
template <uint32_t K>
bool package_merge(const uint64_t hist[K], uint8_t out_len[K]) {
    std::memset(out_len, 0, K);
    struct SymCount {
        uint64_t count;
        uint16_t sym;
    };
    std::vector<SymCount> active;
    active.reserve(K);
    for (uint32_t s = 0; s < K; ++s) {
        if (hist[s] > 0u) {
            active.push_back({hist[s], static_cast<uint16_t>(s)});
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
    if (n == kLutSize) {
        /* All 256 symbols active with max_len=8 => unique length-8 code. */
        for (const auto &sc : active) {
            out_len[sc.sym] = static_cast<uint8_t>(kMaxCodeLen);
        }
        return true;
    }
    struct Pkg {
        unsigned __int128 weight;
        std::array<uint8_t, K> sym_counts;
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
            for (uint32_t s = 0; s < K; ++s) {
                p.sym_counts[s] = static_cast<uint8_t>(
                    prev[j].sym_counts[s] + prev[j + 1u].sym_counts[s]);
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
    uint32_t lens[K] = {};
    for (size_t i = 0; i < take; ++i) {
        for (uint32_t s = 0; s < K; ++s) {
            lens[s] += prev[i].sym_counts[s];
        }
    }
    uint32_t kraft = 0;
    for (uint32_t s = 0; s < K; ++s) {
        if (hist[s] > 0u) {
            if (lens[s] == 0u || lens[s] > kMaxCodeLen) return false;
            out_len[s] = static_cast<uint8_t>(lens[s]);
            kraft += 1u << (kMaxCodeLen - lens[s]);
        }
    }
    return kraft == kLutSize;
}

template <uint32_t K>
struct HuffLut {
    uint8_t len[K]{};
    uint8_t rev_code[K]{};
    uint16_t lut_sym[kLutSize]{}; /* kInvalidSym16 = invalid code */
    uint8_t lut_len[kLutSize]{};  /* 0 = invalid code */
    uint8_t max_len = 0;
};

template <uint32_t K>
bool build_huff_lut(const uint8_t lengths[K], HuffLut<K> &out) {
    struct ActiveSym {
        uint8_t l;
        uint16_t s;
    };
    std::vector<ActiveSym> active;
    active.reserve(K);
    uint32_t kraft = 0;
    uint8_t max_l = 0;
    for (uint32_t s = 0; s < K; ++s) {
        const uint8_t l = lengths[s];
        if (l > kMaxCodeLen) return false;
        out.len[s] = l;
        out.rev_code[s] = 0;
        if (l > 0u) {
            active.push_back({l, static_cast<uint16_t>(s)});
            kraft += 1u << (kMaxCodeLen - l);
            if (l > max_l) max_l = l;
        }
    }
    if (active.empty() || kraft > kLutSize) return false;
    if (active.size() == 1u) {
        if (active[0].l != 1u) return false;
    } else if (kraft != kLutSize) {
        return false;
    }
    std::sort(active.begin(), active.end(), [](const ActiveSym &a, const ActiveSym &b) {
        if (a.l != b.l) return a.l < b.l;
        return a.s < b.s;
    });
    for (uint32_t i = 0; i < kLutSize; ++i) {
        out.lut_sym[i] = kInvalidSym16;
        out.lut_len[i] = 0u;
    }
    uint32_t code = 0;
    uint8_t prev_l = active[0].l;
    for (size_t i = 0; i < active.size(); ++i) {
        const uint8_t l = active[i].l;
        const uint16_t s = active[i].s;
        if (i > 0u) {
            code = (code + 1u) << (l - prev_l);
        }
        prev_l = l;
        const uint8_t rev = bit_reverse_len(code, l);
        out.rev_code[s] = rev;
        const uint32_t step = 1u << l;
        for (uint32_t suf = 0; suf < kLutSize; suf += step) {
            out.lut_sym[suf | rev] = s;
            out.lut_len[suf | rev] = l;
        }
    }
    out.max_len = max_l;
    return true;
}

/* Encode one Wave32 lockstep symbol stream for a row group.
 * Lane l handles 32-weight blocks l, l + L, l + 2*L, ... < grp_blocks.
 * Refill rule: whenever avail[l] < 8 before consuming a symbol, emit one uint16_t. */
template <uint32_t K, typename ExtractSym>
bool encode_group_lockstep(const uint16_t *grp_weights,
                           uint32_t grp_blocks,
                           uint32_t lanes,
                           const HuffLut<K> &lut,
                           ExtractSym extract,
                           std::vector<uint16_t> &out_words) {
    std::vector<uint16_t> lane_words[32];
    std::vector<uint8_t> lane_lens[32];
    uint32_t max_steps = 0;

    for (uint32_t l = 0; l < lanes; ++l) {
        uint32_t blk_cnt = 0;
        for (uint32_t b = l; b < grp_blocks; b += lanes) {
            ++blk_cnt;
        }
        const uint32_t m_l = blk_cnt * 32u;
        if (m_l > max_steps) max_steps = m_l;
        lane_lens[l].reserve(m_l);
        uint32_t bitbuf = 0;
        uint32_t nbits = 0;
        for (uint32_t b = l; b < grp_blocks; b += lanes) {
            const uint16_t *bw = grp_weights + static_cast<size_t>(b) * 32u;
            for (uint32_t k = 0; k < 32u; ++k) {
                const uint32_t sym = extract(bw[k]);
                if (sym >= K) return false;
                const uint8_t slen = lut.len[sym];
                if (slen == 0u || slen > kMaxCodeLen) return false;
                lane_lens[l].push_back(slen);
                bitbuf |= static_cast<uint32_t>(lut.rev_code[sym]) << nbits;
                nbits += slen;
                while (nbits >= 16u) {
                    lane_words[l].push_back(static_cast<uint16_t>(bitbuf & 0xFFFFu));
                    bitbuf >>= 16u;
                    nbits -= 16u;
                }
            }
        }
        if (nbits > 0u) {
            lane_words[l].push_back(static_cast<uint16_t>(bitbuf & 0xFFFFu));
        }
    }

    uint32_t avail[32] = {};
    size_t wpos[32] = {};
    for (uint32_t step = 0; step < max_steps; ++step) {
        for (uint32_t l = 0; l < lanes; ++l) {
            if (step >= lane_lens[l].size()) continue;
            if (avail[l] < kMaxCodeLen) {
                const uint16_t w =
                    wpos[l] < lane_words[l].size() ? lane_words[l][wpos[l]++] : 0u;
                out_words.push_back(w);
                avail[l] += 16u;
            }
            const uint8_t slen = lane_lens[l][step];
            if (slen > avail[l]) return false;
            avail[l] -= slen;
        }
    }
    for (uint32_t l = 0; l < lanes; ++l) {
        if (wpos[l] != lane_words[l].size()) {
            return false;
        }
    }
    return true;
}

/* Decode one Wave32 lockstep symbol stream for a row group into out_syms[grp_blocks * 32]. */
template <uint32_t K>
bool decode_group_lockstep(const uint8_t *words_bytes,
                           uint32_t wbegin,
                           uint32_t wend,
                           uint32_t grp_blocks,
                           uint32_t lanes,
                           const HuffLut<K> &lut,
                           uint8_t *out_syms) {
    uint32_t lane_steps[32] = {};
    uint32_t max_steps = 0;
    for (uint32_t l = 0; l < lanes; ++l) {
        uint32_t blk_cnt = 0;
        for (uint32_t b = l; b < grp_blocks; b += lanes) {
            ++blk_cnt;
        }
        lane_steps[l] = blk_cnt * 32u;
        if (lane_steps[l] > max_steps) max_steps = lane_steps[l];
    }

    uint32_t buf[32] = {};
    uint32_t avail[32] = {};
    uint32_t wcur = wbegin;

    for (uint32_t step = 0; step < max_steps; ++step) {
        const uint32_t round = step >> 5u;
        const uint32_t within = step & 31u;
        for (uint32_t l = 0; l < lanes; ++l) {
            if (step >= lane_steps[l]) continue;
            if (avail[l] < kMaxCodeLen) {
                if (wcur >= wend) return false;
                const uint16_t w = read_le16(words_bytes + static_cast<size_t>(wcur) * 2u);
                ++wcur;
                buf[l] |= static_cast<uint32_t>(w) << avail[l];
                avail[l] += 16u;
            }
            const uint32_t idx = buf[l] & 0xFFu;
            const uint8_t slen = lut.lut_len[idx];
            if (slen == 0u || slen > avail[l]) {
                return false;
            }
            const uint16_t sym = lut.lut_sym[idx];
            if (sym >= K) {
                return false;
            }
            const uint32_t blk = round * lanes + l;
            out_syms[static_cast<size_t>(blk) * 32u + within] = static_cast<uint8_t>(sym);
            buf[l] >>= slen;
            avail[l] -= slen;
        }
    }
    if (wcur != wend) {
        return false;
    }
    for (uint32_t l = 0; l < lanes; ++l) {
        if (buf[l] != 0u) {
            return false;
        }
    }
    return true;
}

double entropy_from_hist(const uint64_t *hist, uint32_t k, uint64_t total) {
    if (total == 0u) return 0.0;
    double h = 0.0;
    const double inv = 1.0 / static_cast<double>(total);
    for (uint32_t i = 0; i < k; ++i) {
        if (hist[i] > 0u) {
            const double p = static_cast<double>(hist[i]) * inv;
            h -= p * std::log2(p);
        }
    }
    return h;
}

struct ParsedContainer {
    hm_hmb16_header_info_t info{};
    HuffLut<HM_HMB16_EXP_SYMBOLS> exp_lut{};
    HuffLut<HM_HMB16_LOW4_SYMBOLS> low4_lut{};
    size_t raw_off = 0;
    size_t raw_bytes = 0;
    size_t off_exp_pos = 0;
    size_t off_low4_pos = 0;
    size_t words_exp_pos = 0;
    size_t words_low4_pos = 0;
};

hm_transport_status_t parse_and_validate_container(const uint8_t *blob,
                                                   size_t blob_len,
                                                   ParsedContainer &out) {
    if (blob == nullptr || blob_len < HM_HMB16_HEADER_BYTES) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    const uint32_t magic = read_le32(blob + 0);
    const uint32_t version = read_le32(blob + 4);
    const uint32_t codec_u = read_le32(blob + 8);
    const uint32_t flags = read_le32(blob + 12);
    if (version != HM_HMB16_VERSION || flags != 0u) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    bool is_dual = false;
    if (magic == HM_HMB16_MAGIC_DUAL && codec_u == HM_HMB16_CODEC_DUAL_HUFF) {
        is_dual = true;
    } else if (magic == HM_HMB16_MAGIC_DF11 && codec_u == HM_HMB16_CODEC_DF11_LOCK) {
        is_dual = false;
    } else {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }

    const uint32_t rows = read_le32(blob + 16);
    const uint32_t cols = read_le32(blob + 20);
    const uint32_t rpg = read_le32(blob + 24);
    const uint32_t lanes = read_le32(blob + 28);
    const uint32_t groups = read_le32(blob + 32);
    const uint8_t max_len_exp = blob[36];
    const uint8_t max_len_low4 = blob[37];
    const uint16_t pad16 = read_le16(blob + 38);
    const uint64_t wc_exp = read_le64(blob + 40);
    const uint64_t wc_low4 = read_le64(blob + 48);
    const uint64_t logical_bytes = read_le64(blob + 56);

    if (rows == 0u || cols == 0u || (cols % 32u) != 0u || rpg == 0u || rpg > 64u ||
        pad16 != 0u) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    if (lanes != choose_lanes_per_row(cols)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    const uint64_t exp_groups = (static_cast<uint64_t>(rows) + rpg - 1u) / rpg;
    const unsigned __int128 n_elems = static_cast<unsigned __int128>(rows) * cols;
    if (exp_groups != groups || n_elems * 2u != logical_bytes) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    if (max_len_exp == 0u || max_len_exp > kMaxCodeLen) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    if (is_dual) {
        if (max_len_low4 == 0u || max_len_low4 > kMaxCodeLen) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
    } else {
        if (max_len_low4 != 0u || wc_low4 != 0u) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
    }
    if (wc_exp > UINT32_MAX || wc_low4 > UINT32_MAX) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }

    const size_t tbl_bytes =
        HM_HMB16_EXP_LEN_PACKED_BYTES + (is_dual ? HM_HMB16_LOW4_LEN_PACKED_BYTES : 0u);
    const unsigned __int128 raw_bytes_128 = is_dual ? (n_elems / 2u) : n_elems;
    const unsigned __int128 off_bytes_128 =
        static_cast<unsigned __int128>(groups + 1u) * sizeof(uint32_t);
    const unsigned __int128 need =
        HM_HMB16_HEADER_BYTES + tbl_bytes + raw_bytes_128 +
        off_bytes_128 * (is_dual ? 2u : 1u) +
        static_cast<unsigned __int128>(wc_exp) * 2u +
        static_cast<unsigned __int128>(wc_low4) * 2u;
    if (need != static_cast<unsigned __int128>(blob_len)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }

    uint8_t exp_lens[HM_HMB16_EXP_SYMBOLS];
    const uint8_t *p = blob + HM_HMB16_HEADER_BYTES;
    for (uint32_t i = 0; i < HM_HMB16_EXP_LEN_PACKED_BYTES; ++i) {
        exp_lens[2u * i] = p[i] & 0x0Fu;
        exp_lens[2u * i + 1u] = (p[i] >> 4u) & 0x0Fu;
    }
    if (!build_huff_lut<HM_HMB16_EXP_SYMBOLS>(exp_lens, out.exp_lut) ||
        out.exp_lut.max_len != max_len_exp) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    p += HM_HMB16_EXP_LEN_PACKED_BYTES;

    if (is_dual) {
        uint8_t low4_lens[HM_HMB16_LOW4_SYMBOLS];
        for (uint32_t i = 0; i < HM_HMB16_LOW4_LEN_PACKED_BYTES; ++i) {
            low4_lens[2u * i] = p[i] & 0x0Fu;
            low4_lens[2u * i + 1u] = (p[i] >> 4u) & 0x0Fu;
        }
        if (!build_huff_lut<HM_HMB16_LOW4_SYMBOLS>(low4_lens, out.low4_lut) ||
            out.low4_lut.max_len != max_len_low4) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        p += HM_HMB16_LOW4_LEN_PACKED_BYTES;
    }

    out.raw_off = static_cast<size_t>(p - blob);
    out.raw_bytes = static_cast<size_t>(raw_bytes_128);
    out.off_exp_pos = out.raw_off + out.raw_bytes;
    out.off_low4_pos = out.off_exp_pos + static_cast<size_t>(off_bytes_128);
    out.words_exp_pos =
        out.off_exp_pos + static_cast<size_t>(off_bytes_128 * (is_dual ? 2u : 1u));
    out.words_low4_pos = out.words_exp_pos + static_cast<size_t>(wc_exp * 2u);

    auto check_offsets = [&](size_t pos, uint64_t expected_end) -> bool {
        uint32_t prev = 0;
        for (uint32_t g = 0; g <= groups; ++g) {
            const uint32_t v = read_le32(blob + pos + static_cast<size_t>(g) * 4u);
            if (g == 0u && v != 0u) return false;
            if (g > 0u && v < prev) return false;
            prev = v;
        }
        return static_cast<uint64_t>(prev) == expected_end;
    };
    if (!check_offsets(out.off_exp_pos, wc_exp)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    if (is_dual && !check_offsets(out.off_low4_pos, wc_low4)) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }

    out.info.magic = magic;
    out.info.version = version;
    out.info.codec = static_cast<hm_hmb16_codec_kind_t>(codec_u);
    out.info.rows = rows;
    out.info.cols = cols;
    out.info.rows_per_group = rpg;
    out.info.lanes_per_row = lanes;
    out.info.group_count = groups;
    out.info.max_code_len_exp = max_len_exp;
    out.info.max_code_len_low4 = max_len_low4;
    out.info.word_count_exp = wc_exp;
    out.info.word_count_low4 = wc_low4;
    out.info.logical_bytes = logical_bytes;
    out.info.stored_bytes = blob_len;
    return HM_TRANSPORT_OK;
}

}  // namespace

extern "C" {

hm_transport_status_t hm_hmb16_max_encoded_size(
    uint32_t rows,
    uint32_t cols,
    const hm_hmb16_encode_options_t *opts,
    size_t *out_max_bytes) {
    if (opts == nullptr || out_max_bytes == nullptr || rows == 0u || cols == 0u ||
        (cols % 32u) != 0u) {
        return HM_TRANSPORT_E_INVALID;
    }
    const bool is_dual = opts->codec == HM_HMB16_CODEC_DUAL_HUFF;
    if (!is_dual && opts->codec != HM_HMB16_CODEC_DF11_LOCK) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint32_t rpg =
        opts->rows_per_group == 0u ? HM_HMB16_DEFAULT_ROWS_PER_GROUP : opts->rows_per_group;
    if (rpg > 64u) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint64_t groups = (static_cast<uint64_t>(rows) + rpg - 1u) / rpg;
    const uint32_t lanes = choose_lanes_per_row(cols);
    const unsigned __int128 n = static_cast<unsigned __int128>(rows) * cols;
    /* Worst case per stream: 8 bits/sym = n bytes + at most 2 pad words per lane per group. */
    const unsigned __int128 stream_max =
        n + static_cast<unsigned __int128>(groups) * lanes * 4u;
    const unsigned __int128 raw_bytes = is_dual ? (n / 2u) : n;
    const unsigned __int128 off_bytes =
        static_cast<unsigned __int128>(groups + 1u) * sizeof(uint32_t) * (is_dual ? 2u : 1u);
    const unsigned __int128 tbl_bytes =
        HM_HMB16_EXP_LEN_PACKED_BYTES + (is_dual ? HM_HMB16_LOW4_LEN_PACKED_BYTES : 0u);
    const unsigned __int128 total =
        HM_HMB16_HEADER_BYTES + tbl_bytes + raw_bytes + off_bytes +
        stream_max * (is_dual ? 2u : 1u);
    if (total > std::numeric_limits<size_t>::max()) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    *out_max_bytes = static_cast<size_t>(total);
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_hmb16_encode(
    const uint16_t *bf16_weights,
    uint32_t rows,
    uint32_t cols,
    const hm_hmb16_encode_options_t *opts,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len) {
    if (bf16_weights == nullptr || opts == nullptr || out_buf == nullptr ||
        out_len == nullptr || rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        return HM_TRANSPORT_E_INVALID;
    }
    const bool is_dual = opts->codec == HM_HMB16_CODEC_DUAL_HUFF;
    if (!is_dual && opts->codec != HM_HMB16_CODEC_DF11_LOCK) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint32_t rpg =
        opts->rows_per_group == 0u ? HM_HMB16_DEFAULT_ROWS_PER_GROUP : opts->rows_per_group;
    if (rpg > 64u) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint64_t n64 = static_cast<uint64_t>(rows) * cols;
    if (n64 > (std::numeric_limits<size_t>::max() / 2u)) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    const size_t n = static_cast<size_t>(n64);
    const uint32_t lanes = choose_lanes_per_row(cols);
    const uint32_t groups = static_cast<uint32_t>((static_cast<uint64_t>(rows) + rpg - 1u) / rpg);

    try {
        uint64_t exp_hist[HM_HMB16_EXP_SYMBOLS] = {};
        uint64_t low4_hist[HM_HMB16_LOW4_SYMBOLS] = {};
        for (size_t i = 0; i < n; ++i) {
            const uint16_t u = bf16_weights[i];
            ++exp_hist[(u >> 7u) & 0xFFu];
            if (is_dual) {
                ++low4_hist[u & 0x0Fu];
            }
        }
        uint8_t exp_lens[HM_HMB16_EXP_SYMBOLS];
        if (!package_merge<HM_HMB16_EXP_SYMBOLS>(exp_hist, exp_lens)) {
            return HM_TRANSPORT_E_FATAL;
        }
        HuffLut<HM_HMB16_EXP_SYMBOLS> exp_lut{};
        if (!build_huff_lut<HM_HMB16_EXP_SYMBOLS>(exp_lens, exp_lut)) {
            return HM_TRANSPORT_E_FATAL;
        }
        HuffLut<HM_HMB16_LOW4_SYMBOLS> low4_lut{};
        uint8_t low4_lens[HM_HMB16_LOW4_SYMBOLS] = {};
        if (is_dual) {
            if (!package_merge<HM_HMB16_LOW4_SYMBOLS>(low4_hist, low4_lens)) {
                return HM_TRANSPORT_E_FATAL;
            }
            if (!build_huff_lut<HM_HMB16_LOW4_SYMBOLS>(low4_lens, low4_lut)) {
                return HM_TRANSPORT_E_FATAL;
            }
        }

        std::vector<uint32_t> group_off_exp(groups + 1u, 0u);
        std::vector<uint32_t> group_off_low4(is_dual ? groups + 1u : 0u, 0u);
        std::vector<uint16_t> words_exp;
        std::vector<uint16_t> words_low4;
        words_exp.reserve(n / 4u + groups * lanes);
        if (is_dual) words_low4.reserve(n / 4u + groups * lanes);

        const uint32_t blocks_per_row = cols / 32u;
        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t r0 = g * rpg;
            const uint32_t gr = std::min<uint32_t>(rpg, rows - r0);
            const uint32_t grp_blocks = gr * blocks_per_row;
            const uint16_t *grp_w = bf16_weights + static_cast<size_t>(r0) * cols;

            if (!encode_group_lockstep<HM_HMB16_EXP_SYMBOLS>(
                    grp_w, grp_blocks, lanes, exp_lut,
                    [](uint16_t u) -> uint32_t { return (u >> 7u) & 0xFFu; }, words_exp)) {
                return HM_TRANSPORT_E_FATAL;
            }
            if (words_exp.size() > UINT32_MAX) return HM_TRANSPORT_E_CAPACITY;
            group_off_exp[g + 1u] = static_cast<uint32_t>(words_exp.size());

            if (is_dual) {
                if (!encode_group_lockstep<HM_HMB16_LOW4_SYMBOLS>(
                        grp_w, grp_blocks, lanes, low4_lut,
                        [](uint16_t u) -> uint32_t { return u & 0x0Fu; }, words_low4)) {
                    return HM_TRANSPORT_E_FATAL;
                }
                if (words_low4.size() > UINT32_MAX) return HM_TRANSPORT_E_CAPACITY;
                group_off_low4[g + 1u] = static_cast<uint32_t>(words_low4.size());
            }
        }

        const size_t raw_bytes = is_dual ? (n / 2u) : n;
        const size_t tbl_bytes =
            HM_HMB16_EXP_LEN_PACKED_BYTES + (is_dual ? HM_HMB16_LOW4_LEN_PACKED_BYTES : 0u);
        const size_t off_bytes = (groups + 1u) * sizeof(uint32_t) * (is_dual ? 2u : 1u);
        const size_t total =
            HM_HMB16_HEADER_BYTES + tbl_bytes + raw_bytes + off_bytes +
            words_exp.size() * 2u + words_low4.size() * 2u;

        if (opts->reject_non_shrinking && total >= n * 2u) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        if (total > out_cap) {
            return HM_TRANSPORT_E_CAPACITY;
        }

        uint8_t *dst = out_buf;
        std::memset(dst, 0, HM_HMB16_HEADER_BYTES);
        write_le32(dst + 0, is_dual ? HM_HMB16_MAGIC_DUAL : HM_HMB16_MAGIC_DF11);
        write_le32(dst + 4, HM_HMB16_VERSION);
        write_le32(dst + 8, static_cast<uint32_t>(opts->codec));
        write_le32(dst + 12, 0u);
        write_le32(dst + 16, rows);
        write_le32(dst + 20, cols);
        write_le32(dst + 24, rpg);
        write_le32(dst + 28, lanes);
        write_le32(dst + 32, groups);
        dst[36] = exp_lut.max_len;
        dst[37] = is_dual ? low4_lut.max_len : 0u;
        write_le16(dst + 38, 0u);
        write_le64(dst + 40, words_exp.size());
        write_le64(dst + 48, words_low4.size());
        write_le64(dst + 56, n64 * 2u);
        dst += HM_HMB16_HEADER_BYTES;

        for (uint32_t i = 0; i < HM_HMB16_EXP_LEN_PACKED_BYTES; ++i) {
            dst[i] = static_cast<uint8_t>(
                (exp_lens[2u * i] & 0x0Fu) | ((exp_lens[2u * i + 1u] & 0x0Fu) << 4u));
        }
        dst += HM_HMB16_EXP_LEN_PACKED_BYTES;
        if (is_dual) {
            for (uint32_t i = 0; i < HM_HMB16_LOW4_LEN_PACKED_BYTES; ++i) {
                dst[i] = static_cast<uint8_t>(
                    (low4_lens[2u * i] & 0x0Fu) | ((low4_lens[2u * i + 1u] & 0x0Fu) << 4u));
            }
            dst += HM_HMB16_LOW4_LEN_PACKED_BYTES;
        }

        if (is_dual) {
            for (size_t i = 0; i < n; i += 2u) {
                const uint16_t u0 = bf16_weights[i];
                const uint16_t u1 = bf16_weights[i + 1u];
                const uint8_t n0 = static_cast<uint8_t>(((u0 >> 12u) & 0x08u) | ((u0 >> 4u) & 0x07u));
                const uint8_t n1 = static_cast<uint8_t>(((u1 >> 12u) & 0x08u) | ((u1 >> 4u) & 0x07u));
                dst[i / 2u] = static_cast<uint8_t>(n0 | (n1 << 4u));
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = bf16_weights[i];
                dst[i] = static_cast<uint8_t>(((u >> 8u) & 0x80u) | (u & 0x7Fu));
            }
        }
        dst += raw_bytes;

        for (uint32_t off : group_off_exp) {
            write_le32(dst, off);
            dst += 4u;
        }
        if (is_dual) {
            for (uint32_t off : group_off_low4) {
                write_le32(dst, off);
                dst += 4u;
            }
        }
        for (uint16_t w : words_exp) {
            write_le16(dst, w);
            dst += 2u;
        }
        for (uint16_t w : words_low4) {
            write_le16(dst, w);
            dst += 2u;
        }

        *out_len = total;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

hm_transport_status_t hm_hmb16_inspect(
    const uint8_t *blob,
    size_t blob_len,
    hm_hmb16_header_info_t *out_info) {
    if (blob == nullptr || out_info == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    ParsedContainer parsed;
    hm_transport_status_t st = parse_and_validate_container(blob, blob_len, parsed);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    *out_info = parsed.info;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_hmb16_decode(
    const uint8_t *blob,
    size_t blob_len,
    uint16_t *out_bf16,
    size_t out_elem_cap,
    hm_hmb16_header_info_t *out_info) {
    if (blob == nullptr || out_bf16 == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    ParsedContainer parsed;
    hm_transport_status_t st = parse_and_validate_container(blob, blob_len, parsed);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    const size_t n = static_cast<size_t>(parsed.info.logical_bytes / 2u);
    if (out_elem_cap < n) {
        return HM_TRANSPORT_E_CAPACITY;
    }

    try {
        std::vector<uint16_t> tmp(n, 0u);
        const bool is_dual = parsed.info.codec == HM_HMB16_CODEC_DUAL_HUFF;
        const uint32_t rows = parsed.info.rows;
        const uint32_t cols = parsed.info.cols;
        const uint32_t rpg = parsed.info.rows_per_group;
        const uint32_t lanes = parsed.info.lanes_per_row;
        const uint32_t groups = parsed.info.group_count;
        const uint32_t blocks_per_row = cols / 32u;

        std::vector<uint8_t> grp_exp;
        std::vector<uint8_t> grp_low4;
        const uint8_t *raw_ptr = blob + parsed.raw_off;

        for (uint32_t g = 0; g < groups; ++g) {
            const uint32_t r0 = g * rpg;
            const uint32_t gr = std::min<uint32_t>(rpg, rows - r0);
            const uint32_t grp_blocks = gr * blocks_per_row;
            const size_t grp_elems = static_cast<size_t>(grp_blocks) * 32u;
            const size_t base_elem = static_cast<size_t>(r0) * cols;

            const uint32_t e_begin = read_le32(blob + parsed.off_exp_pos + static_cast<size_t>(g) * 4u);
            const uint32_t e_end = read_le32(blob + parsed.off_exp_pos + static_cast<size_t>(g + 1u) * 4u);
            grp_exp.resize(grp_elems);
            if (!decode_group_lockstep<HM_HMB16_EXP_SYMBOLS>(
                    blob + parsed.words_exp_pos, e_begin, e_end, grp_blocks, lanes,
                    parsed.exp_lut, grp_exp.data())) {
                return HM_TRANSPORT_E_BAD_LAYOUT;
            }

            if (is_dual) {
                const uint32_t l_begin =
                    read_le32(blob + parsed.off_low4_pos + static_cast<size_t>(g) * 4u);
                const uint32_t l_end =
                    read_le32(blob + parsed.off_low4_pos + static_cast<size_t>(g + 1u) * 4u);
                grp_low4.resize(grp_elems);
                if (!decode_group_lockstep<HM_HMB16_LOW4_SYMBOLS>(
                        blob + parsed.words_low4_pos, l_begin, l_end, grp_blocks, lanes,
                        parsed.low4_lut, grp_low4.data())) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
                const uint8_t *sm_p = raw_ptr + base_elem / 2u;
                for (size_t i = 0; i < grp_elems; i += 2u) {
                    const uint8_t pair = sm_p[i / 2u];
                    const uint16_t n0 = pair & 0x0Fu;
                    const uint16_t n1 = pair >> 4u;
                    tmp[base_elem + i] = static_cast<uint16_t>(
                        ((n0 & 0x08u) << 12u) |
                        (static_cast<uint16_t>(grp_exp[i]) << 7u) |
                        ((n0 & 0x07u) << 4u) |
                        (grp_low4[i] & 0x0Fu));
                    tmp[base_elem + i + 1u] = static_cast<uint16_t>(
                        ((n1 & 0x08u) << 12u) |
                        (static_cast<uint16_t>(grp_exp[i + 1u]) << 7u) |
                        ((n1 & 0x07u) << 4u) |
                        (grp_low4[i + 1u] & 0x0Fu));
                }
            } else {
                const uint8_t *sm_p = raw_ptr + base_elem;
                for (size_t i = 0; i < grp_elems; ++i) {
                    const uint16_t sm = sm_p[i];
                    tmp[base_elem + i] = static_cast<uint16_t>(
                        ((sm & 0x80u) << 8u) |
                        (static_cast<uint16_t>(grp_exp[i]) << 7u) |
                        (sm & 0x7Fu));
                }
            }
        }

        std::memcpy(out_bf16, tmp.data(), n * sizeof(uint16_t));
        if (out_info != nullptr) {
            *out_info = parsed.info;
        }
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}

hm_transport_status_t hm_hmb16_select_codec(
    const uint16_t *bf16_weights,
    const hm_hmb16_policy_input_t *input,
    hm_hmb16_policy_decision_t *out_decision) {
    if (bf16_weights == nullptr || input == nullptr || out_decision == nullptr ||
        input->rows == 0u || input->cols == 0u || (input->cols % 32u) != 0u) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint64_t n = static_cast<uint64_t>(input->rows) * input->cols;
    uint64_t exp_hist[HM_HMB16_EXP_SYMBOLS] = {};
    uint64_t low4_hist[HM_HMB16_LOW4_SYMBOLS] = {};
    for (uint64_t i = 0; i < n; ++i) {
        const uint16_t u = bf16_weights[i];
        ++exp_hist[(u >> 7u) & 0xFFu];
        ++low4_hist[u & 0x0Fu];
    }

    uint8_t exp_lens[HM_HMB16_EXP_SYMBOLS];
    uint8_t low4_lens[HM_HMB16_LOW4_SYMBOLS];
    if (!package_merge<HM_HMB16_EXP_SYMBOLS>(exp_hist, exp_lens) ||
        !package_merge<HM_HMB16_LOW4_SYMBOLS>(low4_hist, low4_lens)) {
        return HM_TRANSPORT_E_FATAL;
    }

    uint64_t exp_bits = 0;
    for (uint32_t s = 0; s < HM_HMB16_EXP_SYMBOLS; ++s) {
        exp_bits += exp_hist[s] * exp_lens[s];
    }
    uint64_t low4_bits = 0;
    for (uint32_t s = 0; s < HM_HMB16_LOW4_SYMBOLS; ++s) {
        low4_bits += low4_hist[s] * low4_lens[s];
    }

    /* Best 7-exponent window for exact HMZ3-v2 size formula (A5 section 4.1). */
    uint64_t best_win7 = 0;
    for (uint32_t first = 0; first <= 249u; ++first) {
        uint64_t sum = 0;
        for (uint32_t d = 0; d < 7u; ++d) sum += exp_hist[first + d];
        if (sum > best_win7) best_win7 = sum;
    }
    const uint64_t esc_count = n - best_win7;
    const uint64_t blocks = (n + 31u) / 32u;
    const uint64_t supers = (n + 255u) / 256u;
    const uint64_t est_hmz3_v2 = 40u + n + blocks * 12u + supers * 4u + esc_count + 1u;

    const uint64_t groups =
        (static_cast<uint64_t>(input->rows) + HM_HMB16_DEFAULT_ROWS_PER_GROUP - 1u) /
        HM_HMB16_DEFAULT_ROWS_PER_GROUP;
    const uint64_t est_df11 =
        HM_HMB16_HEADER_BYTES + HM_HMB16_EXP_LEN_PACKED_BYTES + n +
        (groups + 1u) * 4u + (exp_bits + 7u) / 8u;
    const uint64_t est_hmb16 =
        HM_HMB16_HEADER_BYTES + HM_HMB16_EXP_LEN_PACKED_BYTES +
        HM_HMB16_LOW4_LEN_PACKED_BYTES + (n / 2u) +
        (groups + 1u) * 8u + (exp_bits + 7u) / 8u + (low4_bits + 7u) / 8u;

    if (!std::isfinite(input->min_hmb16_gain_over_df11_pct) ||
        input->min_hmb16_gain_over_df11_pct < 0.0 ||
        !std::isfinite(input->min_low4_zero_skew_pct) ||
        input->min_low4_zero_skew_pct < 0.0 ||
        input->min_low4_zero_skew_pct > 100.0) {
        return HM_TRANSPORT_E_INVALID;
    }
    const double min_gain_pct =
        input->min_hmb16_gain_over_df11_pct == 0.0 ? 1.5 : input->min_hmb16_gain_over_df11_pct;
    const double min_skew_pct =
        input->min_low4_zero_skew_pct == 0.0 ? 12.0 : input->min_low4_zero_skew_pct;

    const double p_low4_zero = 100.0 * static_cast<double>(low4_hist[0]) / static_cast<double>(n);
    const double gain_pct =
        est_df11 > 0u
            ? 100.0 * (static_cast<double>(est_df11) - static_cast<double>(est_hmb16)) /
                  static_cast<double>(est_df11)
            : 0.0;
    const bool skew_ok = p_low4_zero >= min_skew_pct;
    const bool size_ok = est_hmb16 < n * 2u && gain_pct >= min_gain_pct;

    hm_hmb16_codec_kind_t picked = HM_HMB16_CODEC_RAW;
    if (input->hmb16_silicon_abba_passed && skew_ok && size_ok) {
        picked = HM_HMB16_CODEC_DUAL_HUFF;
    } else if (input->df11_silicon_abba_passed && est_df11 < n * 2u) {
        picked = HM_HMB16_CODEC_DF11_LOCK;
    } else if (est_hmz3_v2 < n * 2u) {
        picked = HM_HMB16_CODEC_HMZ3_V2;
    }

    std::memset(out_decision, 0, sizeof(*out_decision));
    out_decision->selected = picked;
    out_decision->p_low4_zero_pct = p_low4_zero;
    out_decision->h_exp_bits = entropy_from_hist(exp_hist, HM_HMB16_EXP_SYMBOLS, n);
    out_decision->h_low4_bits = entropy_from_hist(low4_hist, HM_HMB16_LOW4_SYMBOLS, n);
    out_decision->logical_bytes = n * 2u;
    out_decision->est_hmz3_v2_bytes = est_hmz3_v2;
    out_decision->est_df11_bytes = est_df11;
    out_decision->est_hmb16_bytes = est_hmb16;
    out_decision->hmb16_gain_over_df11_pct = gain_pct;
    out_decision->low4_skew_passed = skew_ok ? 1 : 0;
    out_decision->hmb16_eligible_by_size = size_ok ? 1 : 0;
    return HM_TRANSPORT_OK;
}

}  // extern "C"
