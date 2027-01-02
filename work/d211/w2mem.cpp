// D211: independent wave32 global-load issue / segment counter for compiled
// gfx1151 HMNL W2 kernels. CPU-only static/ISA-grounded model; no HIP build.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kLayBase = 0x1000000000ull;
constexpr uint64_t kActBase = 0x2000000000ull;
constexpr uint64_t kAscBase = 0x3000000000ull;
constexpr uint64_t kMskBase = 0x4000000000ull;

enum LoadClass : int { WEIGHT = 0, SCALE = 1, ASC = 2, MASK = 3, ACT = 4, NC = 5 };
const char *kClassName[NC] = {"weight", "scale", "asc", "mask", "act"};

struct Count {
    uint64_t inst = 0, lane_req = 0, lane_B = 0, seg32 = 0, seg128 = 0;
};

void add_count(Count &a, const Count &b) {
    a.inst += b.inst;
    a.lane_req += b.lane_req;
    a.lane_B += b.lane_B;
    a.seg32 += b.seg32;
    a.seg128 += b.seg128;
}

struct Totals {
    Count all;
    std::array<Count, NC> cls{};
    void add(LoadClass c, const Count &b) {
        add_count(all, b);
        add_count(cls[c], b);
    }
};

struct Loader {
    Totals t;

    template <class AddrFn>
    void issue(LoadClass cls, int width, uint32_t active, AddrFn addr_of_lane) {
        if (active == 0u) return; // compiled branch skips the wave instruction
        uint64_t secs[64], lines[64];
        int ns = 0, nl = 0;
        uint64_t lanes = 0, laneB = 0;
        for (int l = 0; l < 32; ++l) {
            if (((active >> l) & 1u) == 0u) continue;
            const uint64_t a = addr_of_lane(l);
            const uint64_t last = a + uint64_t(width - 1);
            for (uint64_t s = a >> 5; s <= (last >> 5); ++s) {
                if (ns < 64) secs[ns++] = s;
            }
            for (uint64_t s = a >> 7; s <= (last >> 7); ++s) {
                if (nl < 64) lines[nl++] = s;
            }
            ++lanes;
            laneB += uint64_t(width);
        }
        auto uniq = [](uint64_t *v, int n) -> uint64_t {
            for (int i = 1; i < n; ++i) {
                const uint64_t x = v[i];
                int j = i;
                while (j > 0 && v[j - 1] > x) {
                    v[j] = v[j - 1];
                    --j;
                }
                v[j] = x;
            }
            int u = 0;
            for (int i = 0; i < n; ++i)
                if (i == 0 || v[i] != v[i - 1]) ++u;
            return uint64_t(u);
        };
        Count c;
        c.inst = 1;
        c.lane_req = lanes;
        c.lane_B = laneB;
        c.seg32 = uniq(secs, ns);
        c.seg128 = uniq(lines, nl);
        t.add(cls, c);
    }
};

enum Pattern { DEAD, ALL_LIVE, SCATTER_LOW, SCATTER_STRIDED, CLUSTER_GROUPS };

const char *pattern_name(Pattern p) {
    switch (p) {
    case DEAD: return "dead";
    case ALL_LIVE: return "all_live";
    case SCATTER_LOW: return "scattered";
    case SCATTER_STRIDED: return "scattered_strided";
    case CLUSTER_GROUPS: return "clustered";
    }
    return "?";
}

uint32_t low_bits(unsigned n) { return n >= 32u ? 0xffffffffu : ((1u << n) - 1u); }

uint32_t strided_bits(unsigned k) {
    if (k == 0u) return 0u;
    if (k >= 32u) return 0xffffffffu;
    uint32_t m = 0u;
    for (unsigned i = 0; i < k; ++i) {
        const unsigned pos = (i * 32u / k) % 32u;
        m |= 1u << pos;
    }
    // k is expected to divide 32 in D211 density cases; preserve exact count.
    while (__builtin_popcount(m) < int(k)) {
        for (unsigned b = 0; b < 32u && __builtin_popcount(m) < int(k); ++b)
            m |= 1u << ((b * 7u) & 31u);
    }
    return m;
}

std::vector<uint32_t> make_masks(uint32_t G, unsigned k, Pattern p) {
    std::vector<uint32_t> m(G, 0u);
    if (p == DEAD || k == 0u) return m;
    if (p == ALL_LIVE) {
        std::fill(m.begin(), m.end(), 0xffffffffu);
        return m;
    }
    if (p == CLUSTER_GROUPS) {
        uint64_t total = uint64_t(G) * uint64_t(k);
        size_t i = 0;
        while (total >= 32u && i < G) {
            m[i++] = 0xffffffffu;
            total -= 32u;
        }
        if (total > 0 && i < G) m[i] = low_bits(unsigned(total));
        return m;
    }
    const uint32_t mask = (p == SCATTER_STRIDED) ? strided_bits(k) : low_bits(k);
    std::fill(m.begin(), m.end(), mask);
    return m;
}

uint64_t total_live(const std::vector<uint32_t> &m) {
    uint64_t n = 0;
    for (uint32_t x : m) n += uint64_t(__builtin_popcount(x));
    return n;
}

struct Meta {
    int vgpr = 0, sgpr = 0, lds = 0, private_seg = 0;
};

std::string squeeze(const std::string &s) {
    std::string out;
    bool in = false;
    for (unsigned char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (in) {
                out.push_back(' ');
                in = false;
            }
        } else {
            out.push_back(char(c));
            in = true;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::vector<std::string> read_norm_lines(const std::string &path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "FAILED open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<std::string> out;
    std::string line;
    while (std::getline(f, line)) out.push_back(squeeze(line));
    return out;
}

bool has_line(const std::vector<std::string> &v, const std::string &needle) {
    for (const auto &l : v)
        if (l.find(needle) != std::string::npos) return true;
    return false;
}

int count_opcode(const std::vector<std::string> &v, const std::string &op) {
    int n = 0;
    for (const auto &l : v) {
        if (l == op) {
            ++n;
        } else if (l.size() > op.size() && l.compare(0, op.size(), op) == 0 &&
                   l[op.size()] == ' ') {
            ++n;
        }
    }
    return n;
}

long long find_meta_int(const std::vector<std::string> &v, const std::string &key,
                        const std::string &file) {
    for (const auto &l : v) {
        const size_t p = l.find(key);
        if (p == std::string::npos) continue;
        size_t q = p + key.size();
        while (q < l.size() && (l[q] == ' ' || l[q] == ':' || l[q] == '\t')) ++q;
        if (q < l.size() && (l[q] == '-' || (l[q] >= '0' && l[q] <= '9'))) {
            char *end = nullptr;
            const long long val = std::strtoll(l.c_str() + q, &end, 10);
            if (end != l.c_str() + q) return val;
        }
    }
    std::fprintf(stderr, "FAILED missing meta %s in %s\n", key.c_str(), file.c_str());
    std::exit(1);
}

Meta audit_isa(const std::string &isa_dir) {
    struct Exp {
        const char *file;
        int b32, u16, u8, d16b16, d16hi8, d16u8, atomic;
        const char *loop_add;
        const char *loop_cmp;
        int vgpr, sgpr, lds;
    };
    const Exp exps[] = {
        {"w2.s", 11, 1, 8, 0, 0, 0, 1, "s_add_i32 s5, s5, 8", "s_cmp_eq_u32 s5, 32", 36, 40, 2048},
        {"dense2.s", 10, 2, 8, 0, 0, 0, 1, "s_add_i32 s30, s30, 8", "s_cmp_eq_u32 s30, 39", 67, 36, 2048},
        {"dense.s", 11, 8, 0, 0, 0, 0, 1, "s_add_i32 s6, s6, 8", "s_cmp_eq_u32 s6, 39", 108, 40, 4096},
        {"d5.s", 11, 0, 0, 2, 8, 9, 1, "s_add_i32 s42, s42, 8", "s_cmp_eq_u32 s42, 32", 49, 49, 2048},
    };
    Meta out[4];
    int idx = 0;
    for (const Exp &e : exps) {
        const std::string path = isa_dir + "/" + e.file;
        const auto lines = read_norm_lines(path);
        const int b32 = count_opcode(lines, "global_load_b32");
        const int u16 = count_opcode(lines, "global_load_u16");
        const int u8 = count_opcode(lines, "global_load_u8");
        const int d16b16 = count_opcode(lines, "global_load_d16_b16");
        const int d16hi8 = count_opcode(lines, "global_load_d16_hi_u8");
        const int d16u8 = count_opcode(lines, "global_load_d16_u8");
        const int atomic = count_opcode(lines, "global_atomic_cmpswap_b32");
        const int store = count_opcode(lines, "global_store_b32");
        const int lds = int(find_meta_int(lines, ".group_segment_fixed_size:", path));
        const int private_seg = int(find_meta_int(lines, ".private_segment_fixed_size:", path));
        const int vgpr_spill = int(find_meta_int(lines, ".vgpr_spill_count:", path));
        const int sgpr_spill = int(find_meta_int(lines, ".sgpr_spill_count:", path));
        const int vgpr = int(find_meta_int(lines, ".vgpr_count:", path));
        const int sgpr = int(find_meta_int(lines, ".sgpr_count:", path));
        const int wave = int(find_meta_int(lines, ".wavefront_size:", path));
        bool ok = b32 == e.b32 && u16 == e.u16 && u8 == e.u8;
        ok = ok && d16b16 == e.d16b16 && d16hi8 == e.d16hi8 && d16u8 == e.d16u8;
        ok = ok && atomic == e.atomic && store == 1;
        ok = ok && lds == e.lds && private_seg == 0 && vgpr_spill == 0 && sgpr_spill == 0;
        ok = ok && vgpr == e.vgpr && sgpr == e.sgpr && wave == 32;
        ok = ok && has_line(lines, ".amdhsa_wavefront_size32 1");
        ok = ok && has_line(lines, ".amdhsa_float_denorm_mode_32 3");
        ok = ok && has_line(lines, e.loop_add) && has_line(lines, e.loop_cmp);
        std::string sym;
        for (const auto &l : lines)
            if (l.rfind(".name:", 0) == 0) sym = l;
        if (!sym.empty()) ok = ok && sym.find("ILi224EE") != std::string::npos;
        std::printf("AUDIT %s status=%s wave_size=%d vgpr=%d sgpr=%d lds=%d private=%d "
                    "spills=%d/%d denorm32=3 loads(b32=%d,u16=%d,u8=%d,d16b16=%d,d16hi8=%d,"
                    "d16u8=%d) store=%d atomic=%d loop_tokens=1\n",
                    e.file, ok ? "PASS" : "FAIL", wave, vgpr, sgpr, lds, private_seg,
                    vgpr_spill, sgpr_spill, b32, u16, u8, d16b16, d16hi8, d16u8, store,
                    atomic);
        if (!ok) {
            std::fprintf(stderr, "FAILED static ISA audit on %s\n", path.c_str());
            std::exit(1);
        }
        out[idx++] = Meta{vgpr, sgpr, lds};
    }
    return out[0]; // caller keeps explicit per-kernel mapping below
}

struct Case {
    std::string section, name, kernel;
    uint32_t N = 1536, G = 224, K_live = 224u * 32u;
    uint32_t threshold = 33;
    Pattern pattern = DEAD;
    unsigned k = 0;
    uint64_t lay_off = 0, asc_off = 0, act_off = 0, mask_off = 0;
    std::vector<uint32_t> masks;
    bool tiny = false;
    bool sparse_lane_scatter = false; // control only
};

bool kernel_is_masked(const std::string &k) {
    return k == "w2" || k == "d5_t33" || k == "d5_t16" || k == "d5";
}

uint32_t kernel_threshold(const Case &c) {
    if (c.kernel == "d5_t16") return 16u;
    if (c.kernel == "d5_t33") return 33u;
    if (c.kernel == "d5") return c.threshold;
    return c.threshold;
}

uint64_t align128(uint64_t x) { return (x + 127ull) & ~127ull; }

Totals run_case(const Case &c) {
    Loader L;
    uint64_t lay = kLayBase + c.lay_off;
    const uint64_t act = kActBase + c.act_off;
    const uint64_t asc = kAscBase + c.asc_off;
    const uint64_t msk = kMskBase + c.mask_off;
    const uint32_t N = c.N, G = c.G;
    const bool is_d5 = c.kernel == "d5_t33" || c.kernel == "d5_t16" || c.kernel == "d5";
    const uint32_t thr = kernel_threshold(c);
    const uint64_t full = 0xffffffffull;

    if (!is_d5) {
        const uint64_t ss = ((uint64_t(N) + 127ull) / 128ull) * 128ull;
        const uint64_t cs = ((uint64_t(N) + 255ull) / 256ull) * 128ull;
        const uint64_t stride = ss + 32ull * cs;
        const uint64_t body = lay + 128ull; // slot 0 HMNL header
        const uint32_t blocks = (c.kernel == "dense")
                                    ? (N + 127u) / 128u
                                    : (N + 63u) / 64u;
        for (uint32_t tile = 0; tile < blocks; ++tile) {
            for (uint32_t wave = 0; wave < 8u; ++wave) {
                for (uint32_t g = wave; g < G; g += 8u) {
                    const uint64_t block = body + uint64_t(g) * stride;
                    const uint32_t mask = (g < c.masks.size()) ? c.masks[g] : 0u;
                    const uint32_t used = (g == G - 1u) ? (c.K_live - 32u * (G - 1u)) : 32u;
                    (void)used;
                    if (c.kernel == "w2") {
                        L.issue(ASC, 4, full, [&](int) { return asc + uint64_t(g) * 4ull; });
                        L.issue(SCALE, 2, full, [&](int l) {
                            return block + uint64_t(tile) * 64ull + uint64_t(2 * l);
                        });
                        L.issue(MASK, 4, full, [&](int) { return msk + uint64_t(g) * 4ull; });
                        bool preserve = false;
                        bool tiny_done = false;
                        for (uint32_t j = 0; j < 32u; ++j) {
                            L.issue(ACT, 4, full, [&](int) {
                                return act + uint64_t(g) * 128ull + uint64_t(j) * 4ull;
                            });
                            const bool live = ((mask >> j) & 1u) != 0u;
                            if (c.tiny && live && j < used && !tiny_done) {
                                // valid tiny activation at this live j; mag < 25<<23
                                preserve = true;
                                tiny_done = true;
                            }
                            if (!live && !preserve) continue;
                            L.issue(WEIGHT, 1, full, [&](int l) {
                                return block + ss + uint64_t(j) * cs +
                                       uint64_t(tile) * 32ull + uint64_t(l);
                            });
                        }
                    } else if (c.kernel == "dense2") {
                        const bool pad_sib = ((blocks & 1u) != 0u) && (tile == blocks - 1u);
                        L.issue(SCALE, 2, full, [&](int l) {
                            return block + uint64_t(tile) * 64ull + uint64_t(2 * l);
                        });
                        if (pad_sib) {
                            L.issue(SCALE, 2, full, [&](int l) {
                                return block + uint64_t(tile) * 64ull + uint64_t(2 * l) + 64ull;
                            });
                        }
                        L.issue(ASC, 4, full, [&](int) { return asc + uint64_t(g) * 4ull; });
                        for (uint32_t j = 0; j < 32u; ++j) {
                            L.issue(ACT, 4, full, [&](int) {
                                return act + uint64_t(g) * 128ull + uint64_t(j) * 4ull;
                            });
                            L.issue(WEIGHT, 1, full, [&](int l) {
                                return block + ss + uint64_t(j) * cs +
                                       uint64_t(tile) * 32ull + uint64_t(l);
                            });
                        }
                    } else { // dense
                        L.issue(ASC, 4, full, [&](int) { return asc + uint64_t(g) * 4ull; });
                        L.issue(SCALE, 4, full, [&](int l) {
                            return block + uint64_t(tile) * 128ull + uint64_t(4 * l);
                        });
                        for (uint32_t j = 0; j < 32u; ++j) {
                            L.issue(ACT, 4, full, [&](int) {
                                return act + uint64_t(g) * 128ull + uint64_t(j) * 4ull;
                            });
                            L.issue(WEIGHT, 2, full, [&](int l) {
                                return block + ss + uint64_t(j) * cs +
                                       uint64_t(tile) * 64ull + uint64_t(2 * l);
                            });
                        }
                    }
                }
            }
        }
        return L.t;
    }

    // D5 packed 1088B-tile layout (slot 0), exact source/assembly address formulas.
    const uint64_t payload = uint64_t(N) * uint64_t(G) * 17ull;
    const uint64_t slot_stride = align128(payload);
    const uint64_t body = lay; // D5 ABI layout has no 128B record header
    (void)slot_stride;
    const uint32_t F = N / 64u;
    const uint32_t te = (N % 64u) & ~1u;
    const bool odd_tail = (N & 1u) != 0u;
    const uint64_t full_rows = uint64_t(F) * 64ull;
    const uint64_t tail_base = full_rows * uint64_t(G) * 17ull;
    const uint64_t odd_base = uint64_t(N - (odd_tail ? 1u : 0u)) * uint64_t(G) * 17ull;
    const uint32_t blocks = (N + 63u) / 64u;
    for (uint32_t tile = 0; tile < blocks; ++tile) {
        const bool full_block = tile < F;
        uint32_t region[32];
        uint32_t cnt_region0 = 0, cnt_region1 = 0;
        for (int l = 0; l < 32; ++l) {
            int r;
            if (full_block) {
                r = 0;
            } else if (2u * uint32_t(l) < te) {
                r = 0;
            } else if (odd_tail && 2u * uint32_t(l) == te) {
                r = 1;
            } else {
                r = 2;
            }
            region[l] = uint32_t(r);
            if (r == 0) ++cnt_region0;
            if (r == 1) ++cnt_region1;
        }
        for (uint32_t wave = 0; wave < 8u; ++wave) {
            for (uint32_t g = wave; g < G; g += 8u) {
                const uint32_t mask = (g < c.masks.size()) ? c.masks[g] : 0u;
                const uint32_t used = (g == G - 1u) ? (c.K_live - 32u * (G - 1u)) : 32u;
                const uint32_t used_mask = (used == 32u) ? 0xffffffffu : low_bits(used);
                const uint32_t masked = mask & used_mask;
                const uint32_t cnt = uint32_t(__builtin_popcount(masked));
                const uint32_t need = (thr < used) ? thr : used;
                const bool dense = (thr <= 32u) && (cnt > 0u) && (cnt >= need);

                // Scale loads happen before the j loop; region0 pair vs region1 odd.
                if (cnt_region0 > 0u) {
                    uint32_t active = 0u;
                    for (int l = 0; l < 32; ++l)
                        if (region[l] == 0u) active |= 1u << l;
                    if (full_block) {
                        L.issue(SCALE, 2, active, [&](int l) {
                            const uint64_t tb =
                                (uint64_t(tile) * uint64_t(G) + uint64_t(g)) * 1088ull;
                            return body + tb + uint64_t(2 * l);
                        });
                    } else {
                        L.issue(SCALE, 2, active, [&](int l) {
                            const uint64_t gb = tail_base + uint64_t(g) * 17ull * uint64_t(te);
                            return body + gb + uint64_t(2 * l);
                        });
                    }
                }
                if (cnt_region1 > 0u) {
                    uint32_t active = 0u;
                    for (int l = 0; l < 32; ++l)
                        if (region[l] == 1u) active |= 1u << l;
                    L.issue(SCALE, 1, active, [&](int) {
                        return body + odd_base + uint64_t(G) * 16ull + uint64_t(g);
                    });
                }

                L.issue(ASC, 4, full, [&](int) { return asc + uint64_t(g) * 4ull; });
                L.issue(MASK, 4, full, [&](int) { return msk + uint64_t(g) * 4ull; });
                bool preserve = false;
                bool tiny_done = false;
                for (uint32_t j = 0; j < 32u; ++j) {
                    L.issue(ACT, 4, full, [&](int) {
                        return act + uint64_t(g) * 128ull + uint64_t(j) * 4ull;
                    });
                    const bool live = ((mask >> j) & 1u) != 0u;
                    bool load = dense;
                    if (!dense) {
                        if (c.tiny && live && j < used && !tiny_done) {
                            preserve = true;
                            tiny_done = true;
                        }
                        load = live || preserve;
                    }
                    if (!load) continue;
                    // Region0 pair bytes and region1 odd nibble bytes are separate
                    // compiled wave instructions, even in the same wave/j.
                    if (cnt_region0 > 0u) {
                        uint32_t active = 0u;
                        for (int l = 0; l < 32; ++l)
                            if (region[l] == 0u) active |= 1u << l;
                        if (active != 0u) {
                            if (full_block) {
                                L.issue(WEIGHT, 1, active, [&](int l) {
                                    const uint64_t tb =
                                        (uint64_t(tile) * uint64_t(G) + uint64_t(g)) * 1088ull;
                                    return body + tb + 64ull + uint64_t(j) * 32ull +
                                           uint64_t(l);
                                });
                            } else {
                                L.issue(WEIGHT, 1, active, [&](int l) {
                                    const uint64_t gb = tail_base + uint64_t(g) * 17ull * uint64_t(te);
                                    const uint64_t pstride = uint64_t(te >> 1u);
                                    return body + gb + uint64_t(te) + uint64_t(j) * pstride +
                                           uint64_t(l);
                                });
                            }
                        }
                    }
                    if (cnt_region1 > 0u) {
                        uint32_t active = 0u;
                        for (int l = 0; l < 32; ++l)
                            if (region[l] == 1u) active |= 1u << l;
                        if (active != 0u) {
                            L.issue(WEIGHT, 1, active, [&](int) {
                                const uint64_t oddp = body + odd_base + uint64_t(g) * 16ull;
                                const uint64_t bo = uint64_t((j >> 3) * 4u + (j & 3u));
                                return oddp + bo;
                            });
                        }
                    }
                }
            }
        }
    }
    return L.t;
}

struct Row {
    Case c;
    Totals t;
    uint64_t live_bits = 0;
    uint64_t native_body = 0, layout_body = 0, record = 0, shared = 0;
    uint64_t live_weight = 0, theory_dense = 0, theory_live = 0;
};

Row evaluate(const Meta &m_unused, const Case &c) {
    (void)m_unused;
    Row r;
    r.c = c;
    r.t = run_case(c);
    r.live_bits = total_live(c.masks);
    const bool is_d5 = c.kernel == "d5_t33" || c.kernel == "d5_t16" || c.kernel == "d5";
    r.native_body = uint64_t(c.N) * uint64_t(c.G) * 17ull;
    if (is_d5) {
        r.layout_body = align128(r.native_body);
        r.record = r.layout_body; // no header read in D5 ABI
    } else {
        const uint64_t ss = ((uint64_t(c.N) + 127ull) / 128ull) * 128ull;
        const uint64_t cs = ((uint64_t(c.N) + 255ull) / 256ull) * 128ull;
        r.layout_body = uint64_t(c.G) * (ss + 32ull * cs);
        r.record = r.layout_body + 128ull;
    }
    r.shared = uint64_t(c.G) * 32ull * 4ull + uint64_t(c.G) * 4ull +
               (kernel_is_masked(c.kernel) ? uint64_t(c.G) * 4ull : 0ull);
    r.live_weight = ((uint64_t(c.N) + 1ull) / 2ull) * r.live_bits;
    r.theory_dense = r.native_body + r.shared;
    r.theory_live = uint64_t(c.N) * uint64_t(c.G) + r.live_weight + r.shared;
    return r;
}

std::array<Meta, 4> audit_meta(const std::string &isa_dir) {
    // audit_isa prints and verifies; recreate metadata table for ledger columns.
    audit_isa(isa_dir);
    std::array<Meta, 4> m{};
    const char *files[4] = {"w2.s", "dense2.s", "dense.s", "d5.s"};
    for (int i = 0; i < 4; ++i) {
        const auto lines = read_norm_lines(isa_dir + "/" + files[i]);
        m[size_t(i)].vgpr = int(find_meta_int(lines, ".vgpr_count:", files[i]));
        m[size_t(i)].sgpr = int(find_meta_int(lines, ".sgpr_count:", files[i]));
        m[size_t(i)].lds = int(find_meta_int(lines, ".group_segment_fixed_size:", files[i]));
        m[size_t(i)].private_seg =
            int(find_meta_int(lines, ".private_segment_fixed_size:", files[i]));
    }
    return m;
}

const Meta &meta_for(const std::string &kernel, const std::array<Meta, 4> &m) {
    if (kernel == "w2") return m[0];
    if (kernel == "dense2") return m[1];
    if (kernel == "dense") return m[2];
    return m[3]; // d5 variants
}

double ratio(uint64_t a, uint64_t b) { return b ? double(a) / double(b) : 0.0; }

void write_row(std::ofstream &o, const Row &r, const Meta &m) {
    const Case &c = r.c;
    const Count &a = r.t.all;
    o << c.section << '\t' << c.name << '\t' << c.kernel << '\t' << c.N << '\t'
      << c.G << '\t' << c.K_live << '\t' << kernel_threshold(c) << '\t'
      << pattern_name(c.pattern) << '\t' << r.live_bits << '\t' << c.lay_off << '\t'
      << c.asc_off << '\t' << c.act_off << '\t' << c.mask_off << '\t' << m.vgpr << '\t'
      << m.sgpr << '\t' << m.lds << '\t' << a.inst << '\t' << a.lane_req << '\t'
      << a.lane_B << '\t' << a.seg32 << '\t' << (a.seg32 * 32ull) << '\t' << a.seg128
      << '\t' << (a.seg128 * 128ull) << '\t' << r.native_body << '\t' << r.layout_body
      << '\t' << r.record << '\t' << r.shared << '\t' << r.live_weight << '\t'
      << r.theory_dense << '\t' << r.theory_live << '\t';
    for (int k = 0; k < NC; ++k)
        o << r.t.cls[k].inst << (k + 1 < NC ? "\t" : "");
    o << '\t';
    for (int k = 0; k < NC; ++k) o << r.t.cls[k].seg32 << (k + 1 < NC ? "\t" : "");
    o << '\t';
    for (int k = 0; k < NC; ++k) o << r.t.cls[k].seg128 << (k + 1 < NC ? "\t" : "");
    char buf[128];
    std::snprintf(buf, sizeof(buf), "\t%.4f\t%.4f\t%.4f", ratio(a.seg32 * 32ull, r.theory_dense),
                  ratio(a.seg128 * 128ull, r.theory_dense),
                  ratio(a.seg32 * 32ull, r.theory_live));
    o << buf << '\n';
}

void print_header(std::ofstream &o) {
    o << "section\tcase\tkernel\tN\tG\tK_live\tthreshold\tpattern\tlive_bits\tlay_off\t"
         "asc_off\tact_off\tmask_off\tvgpr\tsgpr\tlds_B\twave_load_insts\tlane_req\tlane_B\t"
         "seg32\tissued32_B\tseg128\tissued128_B\tnative_body_B\tlayout_body_B\trecord_B\t"
         "shared_unique_B\tlive_weight_B\ttheory_dense_B\ttheory_live_B\t";
    for (int k = 0; k < NC; ++k) o << "inst_" << kClassName[k] << '\t';
    for (int k = 0; k < NC; ++k) o << "seg32_" << kClassName[k] << '\t';
    for (int k = 0; k < NC; ++k) o << "seg128_" << kClassName[k] << (k + 1 < NC ? "\t" : "");
    o << "\tratio32_dense\tratio128_dense\tratio32_live\n";
}

void require(bool ok, const char *msg) {
    if (!ok) {
        std::fprintf(stderr, "FAILED %s\n", msg);
        std::exit(1);
    }
}

void run_controls() {
    // Direct counter controls: expected vs observed segment counts.
    {
        Loader L;
        L.issue(WEIGHT, 1, 0xffffffffu, [&](int l) { return 0x1000ull + uint64_t(l); });
        const Count &a = L.t.all;
        std::printf("CONTROL contiguous_u8 expected=inst1 lanes32 laneB32 seg32=1 seg128=1 "
                    "observed=inst%llu lanes%llu laneB%llu seg32=%llu seg128=%llu status=%s\n",
                    (unsigned long long)a.inst, (unsigned long long)a.lane_req,
                    (unsigned long long)a.lane_B, (unsigned long long)a.seg32,
                    (unsigned long long)a.seg128,
                    (a.inst == 1 && a.lane_req == 32 && a.lane_B == 32 && a.seg32 == 1 &&
                     a.seg128 == 1)
                        ? "PASS"
                        : "FAIL");
        require(a.inst == 1 && a.lane_req == 32 && a.lane_B == 32 && a.seg32 == 1 &&
                    a.seg128 == 1,
                "contiguous_u8 control");
    }
    {
        Loader L;
        L.issue(SCALE, 4, 0xffffffffu, [&](int l) { return 0x2000ull + uint64_t(l) * 4ull; });
        const Count &a = L.t.all;
        const bool ok = a.inst == 1 && a.lane_req == 32 && a.lane_B == 128 && a.seg32 == 4 &&
                        a.seg128 == 1;
        std::printf("CONTROL contiguous_u32 expected=inst1 lanes32 laneB128 seg32=4 seg128=1 "
                    "observed=inst%llu lanes%llu laneB%llu seg32=%llu seg128=%llu status=%s\n",
                    (unsigned long long)a.inst, (unsigned long long)a.lane_req,
                    (unsigned long long)a.lane_B, (unsigned long long)a.seg32,
                    (unsigned long long)a.seg128, ok ? "PASS" : "FAIL");
        require(ok, "contiguous_u32 control");
    }
    {
        Loader L;
        L.issue(ACT, 4, 0xffffffffu, [&](int) { return 0x3000ull; });
        const Count &a = L.t.all;
        const bool ok = a.inst == 1 && a.lane_req == 32 && a.lane_B == 128 && a.seg32 == 1 &&
                        a.seg128 == 1;
        std::printf("CONTROL broadcast_u32 expected=inst1 lanes32 laneB128 seg32=1 seg128=1 "
                    "observed=inst%llu lanes%llu laneB%llu seg32=%llu seg128=%llu status=%s\n",
                    (unsigned long long)a.inst, (unsigned long long)a.lane_req,
                    (unsigned long long)a.lane_B, (unsigned long long)a.seg32,
                    (unsigned long long)a.seg128, ok ? "PASS" : "FAIL");
        require(ok, "broadcast_u32 control");
    }
    {
        // Unaligned broadcast 4B at offset 30 crosses a 32B sector (not 128B line).
        Loader L;
        L.issue(ACT, 4, 0xffffffffu, [&](int) { return 0x4000ull + 30ull; });
        const Count &a = L.t.all;
        const bool ok = a.seg32 == 2 && a.seg128 == 1 && a.lane_B == 128;
        std::printf("CONTROL unaligned_bcast4_off30 expected=seg32=2 seg128=1 laneB=128 "
                    "observed=seg32=%llu seg128=%llu laneB=%llu status=%s\n",
                    (unsigned long long)a.seg32, (unsigned long long)a.seg128,
                    (unsigned long long)a.lane_B, ok ? "PASS" : "FAIL");
        require(ok, "unaligned bcast control");
    }
    {
        // Bijective lane permutation of a full contiguous 32B set: address set and
        // segment count are invariant; lane order is not a coalescing variable.
        auto rev5 = [](int l) {
            int r = 0;
            for (int b = 0; b < 5; ++b)
                if ((l >> b) & 1) r |= 1 << (4 - b);
            return r;
        };
        Loader A, B;
        A.issue(WEIGHT, 1, 0xffffffffu, [&](int l) { return 0x5000ull + uint64_t(l); });
        B.issue(WEIGHT, 1, 0xffffffffu, [&](int l) { return 0x5000ull + uint64_t(rev5(l)); });
        const Count &a = A.t.all, &b = B.t.all;
        const bool ok = a.seg32 == b.seg32 && a.seg128 == b.seg128 && a.lane_req == b.lane_req &&
                        a.lane_B == b.lane_B && a.inst == b.inst && a.lane_B == 32;
        std::printf("CONTROL bijective_lane_perm_invariant expected=seg32=1/1 seg128=1/1 "
                    "laneB=32/32 observed=seg32=%llu/%llu seg128=%llu/%llu laneB=%llu/%llu "
                    "status=%s\n",
                    (unsigned long long)a.seg32, (unsigned long long)b.seg32,
                    (unsigned long long)a.seg128, (unsigned long long)b.seg128,
                    (unsigned long long)a.lane_B, (unsigned long long)b.lane_B,
                    ok ? "PASS" : "FAIL");
        require(ok, "bijective lane permutation control");
    }
    {
        // Negative control: same 32 active lanes and 4B width, but an uncoalesced
        // stride-16B layout permutation spans 512B (16 sectors, 4 lines) vs
        // coalesced 4B-contiguous 128B (4 sectors, 1 line).
        Loader C, U;
        C.issue(SCALE, 4, 0xffffffffu, [&](int l) { return 0x6000ull + uint64_t(l) * 4ull; });
        const auto perm = [](int l) { return (l * 7) & 31; };
        U.issue(SCALE, 4, 0xffffffffu, [&](int l) {
            return 0x6000ull + uint64_t(perm(l)) * 16ull;
        });
        const Count &c = C.t.all, &u = U.t.all;
        const bool ok = c.seg32 == 4 && c.seg128 == 1 && u.seg32 == 16 && u.seg128 == 4 &&
                        c.lane_req == u.lane_req && c.lane_B == u.lane_B &&
                        c.lane_B == 128;
        std::printf("CONTROL neg_uncoalesced_perm expected=coal(seg32=4,seg128=1) "
                    "uncoal(seg32=16,seg128=4) laneB=128/128 "
                    "observed=coal(%llu,%llu) uncoal(%llu,%llu) laneB=%llu/%llu status=%s\n",
                    (unsigned long long)c.seg32, (unsigned long long)c.seg128,
                    (unsigned long long)u.seg32, (unsigned long long)u.seg128,
                    (unsigned long long)c.lane_B, (unsigned long long)u.lane_B,
                    ok ? "PASS" : "FAIL");
        require(ok, "negative uncoalesced permutation control");
    }
    {
        // Lane-subset scatter on 64B contiguous scale window (u16): 4 active lanes
        // clustered in bytes 0..7 touch 1 sector; scattered at bytes 0,16,32,48 touch 2.
        const uint32_t cluster = 0x0fu, scatter = (1u << 0) | (1u << 8) | (1u << 16) | (1u << 24);
        Loader A, B;
        A.issue(SCALE, 2, cluster, [&](int l) { return 0x7000ull + uint64_t(l) * 2ull; });
        B.issue(SCALE, 2, scatter, [&](int l) { return 0x7000ull + uint64_t(l) * 2ull; });
        const Count &a = A.t.all, &b = B.t.all;
        const bool ok = a.seg32 == 1 && b.seg32 == 2 && a.seg128 == 1 && b.seg128 == 1 &&
                        a.lane_req == b.lane_req && a.lane_B == b.lane_B &&
                        a.lane_B == 8;
        std::printf("CONTROL sparse_lane_scatter_scale_u16 expected=cluster(seg32=1,seg128=1) "
                    "scatter(seg32=2,seg128=1) laneB=8/8 "
                    "observed=cluster(%llu,%llu) scatter(%llu,%llu) laneB=%llu/%llu status=%s\n",
                    (unsigned long long)a.seg32, (unsigned long long)a.seg128,
                    (unsigned long long)b.seg32, (unsigned long long)b.seg128,
                    (unsigned long long)a.lane_B, (unsigned long long)b.lane_B,
                    ok ? "PASS" : "FAIL");
        require(ok, "sparse lane scatter control");
    }
}

void selftest_actual(const std::array<Meta, 4> &meta, std::ofstream &o) {
    auto base_case = [](const std::string &kernel, Pattern p, unsigned k) {
        Case c;
        c.section = "selftest";
        c.kernel = kernel;
        c.name = kernel + "_" + pattern_name(p);
        c.pattern = p;
        c.k = k;
        c.masks = make_masks(c.G, k, p);
        if (p == DEAD) std::fill(c.masks.begin(), c.masks.end(), 0u);
        if (p == ALL_LIVE) std::fill(c.masks.begin(), c.masks.end(), 0xffffffffu);
        c.K_live = c.G * 32u;
        return c;
    };
    // Aligned actual-slot expectations grounded in compiled instruction counts.
    Row dense2 = evaluate(meta[1], base_case("dense2", ALL_LIVE, 32));
    Row dense = evaluate(meta[2], base_case("dense", ALL_LIVE, 32));
    Row w2_dead = evaluate(meta[0], base_case("w2", DEAD, 0));
    Row w2_live = evaluate(meta[0], base_case("w2", ALL_LIVE, 32));
    Row d5_dead = evaluate(meta[3], base_case("d5_t33", DEAD, 0));
    Row d5_live = evaluate(meta[3], base_case("d5_t33", ALL_LIVE, 32));
    Row d5_16_half_sc =
        evaluate(meta[3], base_case("d5_t16", SCATTER_LOW, 16));
    Row d5_16_half_cl =
        evaluate(meta[3], base_case("d5_t16", CLUSTER_GROUPS, 16));
    Row d5_33_half_sc =
        evaluate(meta[3], base_case("d5_t33", SCATTER_LOW, 16));

    const uint64_t blocks64 = 24, blocks128 = 12, G = 224;
    const uint64_t gw64 = blocks64 * G, gw128 = blocks128 * G;
    require(dense2.t.all.inst == 66ull * gw64, "dense2 static 66 load instr/group-wave");
    require(dense.t.all.inst == 66ull * gw128, "dense static 66 load instr/group-wave");
    require(w2_dead.t.all.inst == 35ull * gw64, "w2 all-dead static 35 instr/group-wave");
    require(w2_live.t.all.inst == 67ull * gw64, "w2 all-live static 67 instr/group-wave");
    require(dense2.t.all.inst == 2ull * dense.t.all.inst, "dense2 2x dense wave issue");
    require(dense2.t.cls[WEIGHT].seg32 == dense.t.cls[WEIGHT].seg32,
            "dense2/dense weight sector bytes equal");
    require(dense2.t.cls[SCALE].seg32 == dense.t.cls[SCALE].seg32,
            "dense2/dense scale sector bytes equal");
    require(dense2.t.cls[WEIGHT].inst == 2ull * dense.t.cls[WEIGHT].inst,
            "dense2 2x dense weight wave issue");
    require(dense2.t.cls[WEIGHT].seg128 == 2ull * dense.t.cls[WEIGHT].seg128,
            "dense2 2x dense weight line transactions");
    require(dense2.t.all.seg32 == 360192ull && dense2.t.all.seg128 == 354816ull,
            "dense2 aligned sector/line count");
    require(dense.t.all.seg32 == 271488ull && dense.t.all.seg128 == 177408ull,
            "dense aligned sector/line count");
    require(w2_live.t.all.seg32 == 365568ull && w2_live.t.all.seg128 == 360192ull,
            "w2 all-live aligned sector/line count");
    require(w2_dead.t.all.seg32 == 193536ull && w2_dead.t.all.seg128 == 188160ull,
            "w2 all-dead aligned sector/line count");
    require(d5_live.t.all.inst == w2_live.t.all.inst &&
                d5_live.t.all.seg32 == w2_live.t.all.seg32 &&
                d5_live.t.all.seg128 == w2_live.t.all.seg128 &&
                d5_live.t.all.lane_req == w2_live.t.all.lane_req,
            "d5_t33 equals w2 on aligned full-block all-live");
    require(d5_dead.t.all.inst == w2_dead.t.all.inst &&
                d5_dead.t.all.seg32 == w2_dead.t.all.seg32 &&
                d5_dead.t.all.seg128 == w2_dead.t.all.seg128,
            "d5_t33 equals w2 on aligned full-block all-dead");
    require(d5_16_half_sc.t.all.inst == 67ull * gw64,
            "d5_t16 scattered half triggers branchless dense load");
    require(d5_16_half_sc.t.all.inst == d5_33_half_sc.t.all.inst + 16ull * gw64,
            "d5_t16 adds 16 dead-j weight loads at scattered half");
    require(d5_16_half_cl.t.all.inst == d5_33_half_sc.t.all.inst,
            "d5_t16 clustered half does not add dead-j loads");
    std::printf("SELFTEST aligned_actual status=PASS dense2_inst=%llu dense_inst=%llu "
                "w2_dead_inst=%llu w2_live_inst=%llu dense2_seg32=%llu dense_seg32=%llu "
                "d5_16_half_sc=%llu d5_33_half_sc=%llu d5_16_half_cl=%llu\n",
                (unsigned long long)dense2.t.all.inst, (unsigned long long)dense.t.all.inst,
                (unsigned long long)w2_dead.t.all.inst, (unsigned long long)w2_live.t.all.inst,
                (unsigned long long)dense2.t.all.seg32, (unsigned long long)dense.t.all.seg32,
                (unsigned long long)d5_16_half_sc.t.all.inst,
                (unsigned long long)d5_33_half_sc.t.all.inst,
                (unsigned long long)d5_16_half_cl.t.all.inst);
    write_row(o, dense2, meta[1]);
    write_row(o, dense, meta[2]);
    write_row(o, w2_dead, meta[0]);
    write_row(o, w2_live, meta[0]);
    write_row(o, d5_live, meta[3]);
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <isa224-dir> <ledger.tsv>\n", argv[0]);
        return 2;
    }
    const std::string isa_dir = argv[1];
    const std::string out_path = argv[2];
    const auto meta = audit_meta(isa_dir);
    run_controls();

    std::ofstream o(out_path);
    if (!o) {
        std::fprintf(stderr, "FAILED open output %s\n", out_path.c_str());
        return 1;
    }
    print_header(o);
    selftest_actual(meta, o);

    // Keep selftest rows out of the main ledger section? We wrote them under
    // "selftest"; main/edge/align/threshold follow with unique names.
    auto emit = [&](Case c) {
        if (c.masks.empty()) c.masks = make_masks(c.G, c.k, c.pattern);
        if (c.pattern == DEAD) std::fill(c.masks.begin(), c.masks.end(), 0u);
        if (c.pattern == ALL_LIVE) std::fill(c.masks.begin(), c.masks.end(), 0xffffffffu);
        // Normalize last mask to valid K_live tail for generated density cases.
        const uint32_t used = c.K_live - 32u * (c.G - 1u);
        if (used < 32u) c.masks.back() &= low_bits(used);
        Row r = evaluate(meta[0], c);
        write_row(o, r, meta_for(c.kernel, meta));
        return r;
    };

    // Main actual W2 slot ledger (aligned bases; mask percentages exact).
    struct Density {
        unsigned k;
        Pattern p;
        const char *label;
    };
    const Density dens[] = {
        {0, DEAD, "dead"},          {4, SCATTER_LOW, "1_8_scattered"},
        {4, CLUSTER_GROUPS, "1_8_clustered"}, {4, SCATTER_STRIDED, "1_8_strided"},
        {8, SCATTER_LOW, "1_4_scattered"},    {8, CLUSTER_GROUPS, "1_4_clustered"},
        {16, SCATTER_LOW, "1_2_scattered"},   {16, CLUSTER_GROUPS, "1_2_clustered"},
        {32, ALL_LIVE, "all_live"},
    };
    const char *kernels[] = {"w2", "dense2", "dense", "d5_t33", "d5_t16"};
    for (const char *kn : kernels) {
        for (const Density &d : dens) {
            Case c;
            c.section = "actual";
            c.kernel = kn;
            c.name = std::string(kn) + "_" + d.label;
            c.pattern = d.p;
            c.k = d.k;
            c.K_live = c.G * 32u;
            c.masks = make_masks(c.G, d.k, d.p);
            emit(c);
        }
    }

    // Edge: tiny activation preserve-zero with only j=0 live (1/32 density).
    for (const char *kn : {"w2", "dense2", "dense", "d5_t33", "d5_t16"}) {
        Case c;
        c.section = "edge";
        c.kernel = kn;
        c.name = std::string(kn) + "_tiny_live1";
        c.pattern = SCATTER_LOW;
        c.k = 1;
        c.tiny = true;
        c.K_live = c.G * 32u;
        c.masks = make_masks(c.G, 1, SCATTER_LOW);
        emit(c);
    }

    // Edge tails: N=1535 (odd te=62), N=1537 (odd-only te=0), N=1538 (even pair te=2).
    for (uint32_t N : {1535u, 1537u, 1538u}) {
        for (const char *kn : {"w2", "dense2", "dense", "d5_t33", "d5_t16"}) {
            for (Pattern p : {ALL_LIVE, SCATTER_LOW}) {
                Case c;
                c.section = "edge_tailN";
                c.kernel = kn;
                c.N = N;
                c.G = 224;
                c.pattern = p;
                c.k = (p == ALL_LIVE) ? 32u : 4u;
                c.K_live = c.G * 32u;
                char nm[96];
                std::snprintf(nm, sizeof(nm), "%s_N%u_%s", kn, N, pattern_name(p));
                c.name = nm;
                c.masks = make_masks(c.G, c.k, p);
                emit(c);
            }
        }
    }

    // Edge K tail (last group used=1 and used=4) at 1/8 scattered, W2/D5 dense.
    for (uint32_t K : {7137u, 7140u}) {
        for (const char *kn : {"w2", "dense2", "dense", "d5_t33", "d5_t16"}) {
            Case c;
            c.section = "edge_tailK";
            c.kernel = kn;
            c.G = 224;
            c.K_live = K;
            c.pattern = SCATTER_LOW;
            c.k = 4;
            char nm[96];
            std::snprintf(nm, sizeof(nm), "%s_K%u", kn, K);
            c.name = nm;
            c.masks = make_masks(c.G, 4, SCATTER_LOW);
            emit(c);
        }
    }

    // Edge wave tail G=75 (3 waves x10 groups + 5 waves x9 groups).
    for (const char *kn : {"w2", "dense2", "dense", "d5_t33", "d5_t16"}) {
        for (Pattern p : {ALL_LIVE, SCATTER_LOW}) {
            Case c;
            c.section = "edge_waveG75";
            c.kernel = kn;
            c.N = 1536;
            c.G = 75;
            c.K_live = 75u * 32u;
            c.pattern = p;
            c.k = (p == ALL_LIVE) ? 32u : 4u;
            char nm[96];
            std::snprintf(nm, sizeof(nm), "%s_G75_%s", kn, pattern_name(p));
            c.name = nm;
            c.masks = make_masks(c.G, c.k, p);
            emit(c);
        }
    }

    // Edge unaligned layout bases at actual slot (all-live and 1/8 scattered).
    for (const char *kn : {"w2", "dense2", "dense", "d5_t33"}) {
        for (uint64_t off : {1ull, 4ull, 15ull, 16ull, 31ull, 32ull, 64ull, 96ull, 127ull}) {
            Case c;
            c.section = "edge_align";
            c.kernel = kn;
            c.lay_off = off;
            c.pattern = ALL_LIVE;
            c.k = 32;
            c.K_live = c.G * 32u;
            char nm[96];
            std::snprintf(nm, sizeof(nm), "%s_lay%llu_live", kn,
                          (unsigned long long)off);
            c.name = nm;
            c.masks = make_masks(c.G, 32, ALL_LIVE);
            emit(c);
        }
        for (uint64_t off : {1ull, 16ull, 31ull}) {
            Case c;
            c.section = "edge_align";
            c.kernel = kn;
            c.lay_off = off;
            c.pattern = SCATTER_LOW;
            c.k = 4;
            c.K_live = c.G * 32u;
            char nm[96];
            std::snprintf(nm, sizeof(nm), "%s_lay%llu_1_8", kn,
                          (unsigned long long)off);
            c.name = nm;
            c.masks = make_masks(c.G, 4, SCATTER_LOW);
            emit(c);
        }
    }
    // Misaligned shared input pointer stress (lay aligned): each pointer off by 1/2/3.
    for (const char *kn : {"w2", "dense2", "dense", "d5_t33"}) {
        Case c;
        c.section = "edge_align";
        c.kernel = kn;
        c.act_off = 1;
        c.asc_off = 3;
        c.mask_off = 2;
        c.pattern = ALL_LIVE;
        c.k = 32;
        c.K_live = c.G * 32u;
        c.name = std::string(kn) + "_ptr_misaligned_3_2_1";
        c.masks = make_masks(c.G, 32, ALL_LIVE);
        emit(c);
    }

    // D5 dense_threshold sweep: same-percent clustered vs scattered.
    for (uint32_t thr : {4u, 8u, 16u, 17u, 32u, 33u}) {
        for (unsigned k : {4u, 8u, 16u}) {
            for (Pattern p : {SCATTER_LOW, CLUSTER_GROUPS}) {
                Case c;
                c.section = "threshold";
                c.kernel = "d5";
                c.threshold = thr;
                c.pattern = p;
                c.k = k;
                c.K_live = c.G * 32u;
                char nm[128];
                std::snprintf(nm, sizeof(nm), "d5_t%u_k%u_%s", thr, k, pattern_name(p));
                c.name = nm;
                c.masks = make_masks(c.G, k, p);
                emit(c);
            }
        }
    }

    o.flush();
    if (!o) {
        std::fprintf(stderr, "FAILED writing %s\n", out_path.c_str());
        return 1;
    }
    std::printf("LEDGER %s status=PASS rows_written\n", out_path.c_str());
    return 0;
}
