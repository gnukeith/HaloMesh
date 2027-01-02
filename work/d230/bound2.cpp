#include "runtime_internal.hpp"
#include <random>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace hmrt {
#include "merge.inc"
constexpr uint32_t k = kDspine2Pass1TopK, L = kDspine2Block;
static_assert(k == 1024 && L == 8 && sizeof(float) == sizeof(uint32_t));
using U = uint32_t;
using B = uint8_t;
struct Packet {
    std::vector<B> dspine2_pkt_all;
    std::vector<U> dspine2_rank_ids;
    std::vector<float> dspine2_rank_vals;
    explicit Packet(size_t items) : dspine2_pkt_all(24*items),
        dspine2_rank_ids(3*items), dspine2_rank_vals(3*items) {}
};
struct Output {
    std::vector<U> id;
    std::vector<float> val;
    explicit Output(size_t items) : id(items,0xDEADBEEFu) { val.resize(items); for (float &v:val){uint32_t p=0xDEADBEEFu; std::memcpy(&v,&p,4);} }
};
void check(bool v, const char* why) {
    if (!v) { std::fprintf(stderr,"FAIL %s\n",why); std::exit(2); }
}
void packet(Packet &e, U rows, Output &out, bool ordered=false) {
    const size_t n=size_t(rows)*k, per_rank_bytes=n*8;
    U *merged_ids=out.id.data();
    float *merged_vals=out.val.data();
#include "packet.inc"
}
bool same(const Output &x,const Output &y,U bs,U depth) {
    for (U b=0;b<bs;++b) {
        size_t i=b*L*k;
        if (std::memcmp(x.id.data()+i,y.id.data()+i,depth*k*4) ||
            std::memcmp(x.val.data()+i,y.val.data()+i,depth*k*4)) return false;
    }
    return true;
}
void generate(Packet &full,Packet &packed,U bs,U depth,U pattern,U seed) {
    (void)packed;
    std::mt19937 gen(seed);
    const size_t nf=size_t(bs)*L*k;
    std::array<U,k> ids;
    std::array<float,k> scores;
    for (U r=0;r<3;++r) for (U b=0;b<bs;++b) for (U j=0;j<L;++j) {
        const size_t i=(b*L+j)*k;
        std::iota(ids.begin(),ids.end(),r*43104u+U(gen()%38000));
        std::shuffle(ids.begin(),ids.end(),gen);
        for (float &s:scores) {
            const int m=int(gen() & 0xffffff)-0x800000;
            s=pattern==0 ? m*0x1p-20f : pattern==1 ? float(m%3) : m<0 ? -0.f : 0.f;
        }
        if (pattern>=2) {
            const bool live=j<depth;
            if (!live) {
                // Dead rows: full adversarial sentinel/error/NaN/subnormal/high-id soup.
                for (U x=0;x<k;++x) {
                    const U mo=x%11u;
                    if (mo==0) { ids[x]=UINT32_MAX; scores[x]=-INFINITY; }
                    else if (mo==1) { ids[x]=0x80000001u; scores[x]=scores[x]; }
                    else if (mo==2) { ids[x]=UINT32_MAX-1u; scores[x]=NAN; }
                    else if (mo==3) { scores[x]=INFINITY; }
                    else if (mo==4) { uint32_t sub=1u; std::memcpy(&scores[x],&sub,4); }
                    else if (mo==5) { scores[x]=-0.0f; }
                    else if (mo==6) { scores[x]=0.0f; }
                }
            } else if (pattern==2) {
                // Live sentinel/error mutations at exact positions, rest exact finite/ties.
                for (U x=7;x<k;x+=131) { ids[x]=UINT32_MAX; scores[x]=-INFINITY; }
                for (U x=19;x<k;x+=197) scores[x]=NAN;
                for (U x=31;x<k;x+=211) scores[x]=-0.0f;
                if ((b+j)%3u==2u) { // occasionally heavy tie or all-sentinel live row
                    if ((b+j)%6u==5u) for (U x=0;x<k;++x){ids[x]=UINT32_MAX;scores[x]=-INFINITY;}
                    else for (float &s:scores) s=0.0f;
                }
            } else { // pattern 3: live high-id/subnormal forces generic fallback and block skip alignment
                const U x=U(gen()%k);
                ids[x]=0x80000001u;
                const U y=U(gen()%k); uint32_t sub=1u; std::memcpy(&scores[y],&sub,4);
                const U z=U(gen()%k); scores[z]=NAN;
                if ((b+j)%2u==0u) { // sentinel at last live row of block too
                    const U w=U(gen()%k); ids[w]=UINT32_MAX; scores[w]=-INFINITY;
                }
            }
        }
        B *f=full.dspine2_pkt_all.data()+8*nf*r;
        std::memcpy(f+4*i,ids.data(),k*4);
        std::memcpy(f+4*(nf+i),scores.data(),k*4);
    }
}
uint64_t now(clockid_t c) {
    timespec ts{};
    check(clock_gettime(c,&ts)==0,"clock");
    return uint64_t(ts.tv_sec)*1000000000+ts.tv_nsec;
}
// Supply fully received packets. A request to copy, synchronize or change packet geometry fails.
namespace bound {
using hipStream_t=void*;
enum { hipSuccess=0, hipMemcpyDeviceToHost=2 };
struct Engine : Packet {
    using Packet::Packet;
    void *stream=nullptr;
    B token=0;
    B *dspine2_pkt_local_pin=&token;
    U *dspine2_cand_ids=nullptr,*dspine2_merged_ids_pin=nullptr;
    float *dspine2_cand_vals=nullptr,*dspine2_merged_vals_pin=nullptr;
};
int hipMemcpyAsync(void*,const void*,size_t,int,void*){std::abort();}
bool sync_producer(Engine&,U){std::abort();}
hm_engine_status_t allgather_equal_bytes(Engine &e,const void* pin,size_t n,void* all){
    check(pin==&e.token && all==e.dspine2_pkt_all.data() && n*3==e.dspine2_pkt_all.size()
        && e.dspine2_rank_ids.size()*8==3*n,"wrong receive geometry");
    return HM_ENGINE_OK;
}
}
using namespace bound;
namespace fast {

using bound::Engine;
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
    constexpr size_t cap = kDspine2Pass1TopK;
    const size_t n_valid = 3u * size_t(k_per_rank);
    if (k_per_rank > cap || k_out > cap || k_out >= n_valid) return start;
    const size_t stride = size_t(rows) * k_per_rank;
    const size_t keep = k_out;
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    // K: 3*cap inputs, KEEP: cap winners, BND: up to 3*cap boundary keys.
    // Bounded call-scoped selection scratch; wipe the full region on every exit
    // including early exceptional returns and unwind. No persistent selection keys.
    uint64_t scratch[7u * cap];
    struct WipeGuard {
        uint64_t *keys;
        size_t bytes;
        ~WipeGuard() { explicit_bzero(keys, bytes); }
    } wipe{scratch, sizeof(scratch)};
    uint64_t *const K = scratch;
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                const uint32_t exp = raw & 0x7f800000u;
                const uint32_t mant = raw & 0x007fffffu;
                exceptional |= (id >> 31) | uint32_t(exp == 0x7f800000u) |
                               uint32_t(exp == 0u && mant != 0u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
        // Finite subnormals also take the generic path so the actual isfinite slow path
        // sets (or preserves) the host denormal-operand status identically on each toolchain.
        if (exceptional) return r;

        std::memset(hist, 0, sizeof(hist));
        for (size_t i = 0; i < n_valid; ++i) ++hist[K[i] >> 53];
        size_t acc = 0;
        uint32_t cut_b = 0;
        for (; cut_b < 2048u; ++cut_b) {
            if (acc + hist[cut_b] >= keep) break;
            acc += hist[cut_b];
        }
        if (cut_b >= 2048u) return r; // unreachable: sum(hist) == n_valid > keep
        const uint32_t m = hist[cut_b];
        const size_t need_bnd = keep - acc;
        if (m == 0u || need_bnd == 0u) return r; // unreachable: both are >= 1 here

        size_t kc = 0, bc = 0;
        for (size_t i = 0; i < n_valid; ++i) {
            const uint64_t k = K[i];
            const uint32_t b = uint32_t(k >> 53);
            KEEP[kc] = k;
            kc += (b < cut_b);
            BND[bc] = k;
            bc += (b == cut_b);
        }

        if (need_bnd < m) {
            // K is dead after the split pass, so it doubles as the selection scratch.
            // Selecting in place on BND would reorder it, and the append below must see
            // the boundary keys in input order.
            std::memcpy(K, BND, size_t(m) * sizeof(uint64_t));
            uint32_t n = m;
            size_t rank_need = need_bnd - 1u;
            for (unsigned lvl = 0; lvl < 5u && n > kNarrowFloor; ++lvl) {
                const unsigned sh = kNarrowShift[lvl];
                const uint32_t buckets = 1u << kNarrowBits[lvl];
                const uint64_t mask = buckets - 1u;
                std::memset(hist, 0, buckets * sizeof(uint32_t));
                for (uint32_t i = 0; i < n; ++i) ++hist[(K[i] >> sh) & mask];
                size_t below = 0;
                uint32_t d = 0;
                for (; d < buckets; ++d) {
                    if (below + hist[d] > rank_need) break;
                    below += hist[d];
                }
                if (d >= buckets) return r; // unreachable: sum(hist) == n > rank_need
                const uint32_t kept = hist[d];
                if (kept == n) break; // this digit splits nothing: stop and select directly
                rank_need -= below;
                {
                    // In-place forward compaction: w never overtakes the read index.
                    size_t w = 0;
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint64_t k = K[i];
                        K[w] = k;
                        w += (((k >> sh) & mask) == d);
                    }
                    n = kept;
                }
            }
            if (n > 1u) std::nth_element(K, K + rank_need, K + n);
            const uint64_t thresh = K[rank_need] & ~1ULL;
            size_t w = acc;
            for (uint32_t i = 0; i < m; ++i) {
                const uint64_t k = BND[i];
                KEEP[w] = k;
                w += ((k & ~1ULL) < thresh);
            }
            for (uint32_t i = 0; i < m && w < keep; ++i) {
                const uint64_t k = BND[i];
                KEEP[w] = k;
                w += ((k & ~1ULL) == thresh);
            }
        } else {
            std::memcpy(KEEP + acc, BND, size_t(m) * sizeof(uint64_t));
        }

        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(KEEP[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
    }
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
    if (first == rows) return;
    const size_t stride = size_t(rows) * k_per_rank;
    auto pack_key = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = 0;
        std::memcpy(&raw, &val, sizeof(raw));
        const uint32_t neg_zero = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = neg_zero ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | uint64_t(neg_zero);
    };
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    thread_local std::vector<uint64_t> keys;
    thread_local std::vector<uint64_t> keep_buf;
    thread_local std::vector<uint64_t> tmp_buf;
    thread_local std::vector<uint64_t> bnd_buf;
    // Keep V's thread-local scratch ownership/capacity reuse, but track and wipe
    // every written key slot on normal return and unwind so none persist. A row can be
    // shorter than an earlier one, so at exit a high-water mark sits above the logical
    // size: grow each buffer back to its mark first, exactly as scrub_host_vec does, so the
    // wipe only ever touches live, initialized slots. Capacity never shrinks, so these
    // resizes cannot reallocate and cannot throw while unwinding. Bytes beyond the
    // high-water marks were never written by this or prior wiped calls.
    struct TlsWipeGuard {
        std::vector<uint64_t> &keys;
        std::vector<uint64_t> &keep_buf;
        std::vector<uint64_t> &tmp_buf;
        std::vector<uint64_t> &bnd_buf;
        size_t keys_used = 0, keep_used = 0, tmp_used = 0, bnd_used = 0;
        void note() {
            keys_used = std::max(keys_used, keys.size());
            keep_used = std::max(keep_used, keep_buf.size());
            tmp_used = std::max(tmp_used, tmp_buf.size());
            bnd_used = std::max(bnd_used, bnd_buf.size());
        }
        ~TlsWipeGuard() {
            note();
            keys.resize(keys_used);
            keep_buf.resize(keep_used);
            tmp_buf.resize(tmp_used);
            bnd_buf.resize(bnd_used);
            if (keys_used) explicit_bzero(keys.data(), keys_used * sizeof(uint64_t));
            if (keep_used) explicit_bzero(keep_buf.data(), keep_used * sizeof(uint64_t));
            if (tmp_used) explicit_bzero(tmp_buf.data(), tmp_used * sizeof(uint64_t));
            if (bnd_used) explicit_bzero(bnd_buf.data(), bnd_used * sizeof(uint64_t));
            keys.clear();
            keep_buf.clear();
            tmp_buf.clear();
            bnd_buf.clear();
        }
    } tls_wipe{keys, keep_buf, tmp_buf, bnd_buf};
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
        tls_wipe.note();
        keys.clear();
        bool high_id = false;
        uint32_t or_id = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                const uint32_t id = ids[i];
                const float v = vals[i];
                if (id == UINT32_MAX || !std::isfinite(v)) continue;
                if (id >= 0x80000000u) {
                    high_id = true;
                    break;
                }
                or_id |= id;
                keys.push_back(pack_key(v, id));
            }
            if (high_id) break;
        }
        if (high_id) {
            // Fallback for synthetic IDs >= 2^31 (unreachable for vocab/core IDs).
            struct Entry {
                float val;
                uint32_t id;
            };
            std::vector<Entry> fb;
            struct FbWipeGuard {
                std::vector<Entry> &entries;
                ~FbWipeGuard() {
                    if (!entries.empty())
                        explicit_bzero(entries.data(), entries.size() * sizeof(Entry));
                }
            } fb_wipe{fb};
            fb.reserve(max_in);
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i)
                    if (ids[i] != UINT32_MAX && std::isfinite(vals[i])) fb.push_back({vals[i], ids[i]});
            }
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            };
            const size_t keep = std::min<size_t>(k_out, fb.size());
            if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + keep, fb.end(), cmp);
            if (ordered) std::sort(fb.begin(), fb.begin() + keep, cmp);
            for (size_t i = 0; i < keep; ++i) {
                out_ids[size_t(r) * k_out + i] = fb[i].id;
                out_vals[size_t(r) * k_out + i] = fb[i].val;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
            continue;
        }

        const size_t n_valid = keys.size();
        const size_t keep = std::min<size_t>(k_out, n_valid);
        keep_buf.clear();
        if (keep == 0u) {
            // Nothing valid; fill sentinels below.
        } else if (keep == n_valid) {
            keep_buf.assign(keys.begin(), keys.end());
        } else if (n_valid <= 64u) {
            std::nth_element(keys.begin(), keys.begin() + keep, keys.end());
            keep_buf.assign(keys.begin(), keys.begin() + keep);
        } else {
            std::memset(hist, 0, sizeof(hist));
            for (uint64_t k : keys) ++hist[k >> 53];
            size_t acc = 0;
            uint32_t cut_b = 0;
            for (; cut_b < 2048u; ++cut_b) {
                if (acc + hist[cut_b] >= keep) break;
                acc += hist[cut_b];
            }
            const size_t need_bnd = keep - acc;
            bnd_buf.clear();
            for (uint64_t k : keys) {
                const uint32_t b = uint32_t(k >> 53);
                if (b < cut_b)
                    keep_buf.push_back(k);
                else if (b == cut_b)
                    bnd_buf.push_back(k);
            }
            if (need_bnd > 0u && need_bnd < bnd_buf.size()) {
                // Partition at need_bnd - 1 so bnd_buf[need_bnd - 1] is guaranteed to be
                // the exact need_bnd-th smallest key in the boundary bucket.
                std::nth_element(bnd_buf.begin(), bnd_buf.begin() + (need_bnd - 1u), bnd_buf.end());
                if (!ordered) {
                    const uint64_t thresh_cmp = bnd_buf[need_bnd - 1u] & ~1ULL;
                    size_t added = 0;
                    for (uint64_t k : keys) {
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) < thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                    for (uint64_t k : keys) {
                        if (added == need_bnd) break;
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) == thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                } else {
                    keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
                }
            } else {
                keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
            }
        }

        if (ordered && keep > 1u) {
            if (keep <= 64u || or_id >= (1u << 18)) {
                std::sort(keep_buf.begin(), keep_buf.end());
            } else {
                // Exact 5-pass LSD radix sort over active bits:
                // ID bits [1..9] (9b), [10..18] (9b), score desc bits [32..42] (11b),
                // [43..53] (11b), [54..63] (10b).
                tmp_buf.resize(keep);
                uint64_t *src = keep_buf.data();
                uint64_t *dst = tmp_buf.data();
                auto pass = [&](unsigned shift, unsigned bits) {
                    const uint32_t buckets = 1u << bits;
                    const uint64_t mask = uint64_t(buckets - 1u);
                    uint32_t cnt[2048];
                    std::memset(cnt, 0, buckets * sizeof(uint32_t));
                    for (size_t i = 0; i < keep; ++i) ++cnt[(src[i] >> shift) & mask];
                    uint32_t off = 0;
                    for (uint32_t b = 0; b < buckets; ++b) {
                        uint32_t c = cnt[b];
                        cnt[b] = off;
                        off += c;
                    }
                    for (size_t i = 0; i < keep; ++i) {
                        uint64_t k = src[i];
                        dst[cnt[(k >> shift) & mask]++] = k;
                    }
                    std::swap(src, dst);
                };
                pass(1u, 9u);
                pass(10u, 9u);
                pass(32u, 11u);
                pass(43u, 11u);
                pass(54u, 10u);
                if (src != keep_buf.data()) std::memcpy(keep_buf.data(), src, keep * sizeof(uint64_t));
            }
        }

        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(keep_buf[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[size_t(r) * k_out + i] = UINT32_MAX;
            out_vals[size_t(r) * k_out + i] = -INFINITY;
        }
    }
}

hm_engine_status_t dspine2_allgather_topk(Engine &e, const uint32_t *dev_ids,
                                          const float *dev_vals, uint32_t rows, uint32_t k,
                                          uint32_t *merged_ids, float *merged_vals,
                                          bool ordered = true, bool already_synced = false) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
    if (!already_synced) {
        auto stream = static_cast<hipStream_t>(e.stream);
        if (hipMemcpyAsync(e.dspine2_pkt_local_pin, dev_ids, n * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(e.dspine2_pkt_local_pin + n * sizeof(uint32_t), dev_vals,
                           n * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, uint32_t(n)))
            return HM_ENGINE_E_HIP;
    }
    if (e.dspine2_pkt_all.size() < per_rank_bytes * 3u)
        e.dspine2_pkt_all.resize(per_rank_bytes * 3u);
    auto st = allgather_equal_bytes(e, e.dspine2_pkt_local_pin, per_rank_bytes,
                                    e.dspine2_pkt_all.data());
    if (st != HM_ENGINE_OK) return st;

    if (e.dspine2_rank_ids.size() < 3u * n) e.dspine2_rank_ids.resize(3u * n);
    if (e.dspine2_rank_vals.size() < 3u * n) e.dspine2_rank_vals.resize(3u * n);
    for (unsigned r = 0; r < 3u; ++r) {
        const uint8_t *src = e.dspine2_pkt_all.data() + size_t(r) * per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(e.dspine2_rank_vals.data() + size_t(r) * n, src + n * sizeof(uint32_t),
                    n * sizeof(float));
    }
    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered);
    return HM_ENGINE_OK;
}


void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    (void)counts;(void)max_count;
    auto st=HM_ENGINE_OK;
    e.dspine2_merged_ids_pin=out.id.data();
    e.dspine2_merged_vals_pin=out.val.data();
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true);

    check(st==HM_ENGINE_OK,"gather status");
}
}
namespace path {

using bound::Engine;
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start, uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    constexpr size_t cap = kDspine2Pass1TopK;
    const size_t n_valid = 3u * size_t(k_per_rank);
    if (k_per_rank > cap || k_out > cap || k_out >= n_valid) return start;
    const size_t stride = size_t(rows) * k_per_rank;
    const size_t keep = k_out;
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    // K: 3*cap inputs, KEEP: cap winners, BND: up to 3*cap boundary keys.
    // Bounded call-scoped selection scratch; wipe the full region on every exit
    // including early exceptional returns and unwind. No persistent selection keys.
    uint64_t scratch[7u * cap];
    struct WipeGuard {
        uint64_t *keys;
        size_t bytes;
        ~WipeGuard() { explicit_bzero(keys, bytes); }
    } wipe{scratch, sizeof(scratch)};
    uint64_t *const K = scratch;
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r0 = start - start % block; r0 < rows; r0 += block) {
        const uint32_t r_begin = std::max(r0, start);
        const uint32_t r_stop = r0 + std::min<uint32_t>(depth, rows - r0);
        for (uint32_t r = r_begin; r < r_stop; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                const uint32_t exp = raw & 0x7f800000u;
                const uint32_t mant = raw & 0x007fffffu;
                exceptional |= (id >> 31) | uint32_t(exp == 0x7f800000u) |
                               uint32_t(exp == 0u && mant != 0u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
        // Finite subnormals also take the generic path so the actual isfinite slow path
        // sets (or preserves) the host denormal-operand status identically on each toolchain.
        if (exceptional) return r;

        std::memset(hist, 0, sizeof(hist));
        for (size_t i = 0; i < n_valid; ++i) ++hist[K[i] >> 53];
        size_t acc = 0;
        uint32_t cut_b = 0;
        for (; cut_b < 2048u; ++cut_b) {
            if (acc + hist[cut_b] >= keep) break;
            acc += hist[cut_b];
        }
        if (cut_b >= 2048u) return r; // unreachable: sum(hist) == n_valid > keep
        const uint32_t m = hist[cut_b];
        const size_t need_bnd = keep - acc;
        if (m == 0u || need_bnd == 0u) return r; // unreachable: both are >= 1 here

        size_t kc = 0, bc = 0;
        for (size_t i = 0; i < n_valid; ++i) {
            const uint64_t k = K[i];
            const uint32_t b = uint32_t(k >> 53);
            KEEP[kc] = k;
            kc += (b < cut_b);
            BND[bc] = k;
            bc += (b == cut_b);
        }

        if (need_bnd < m) {
            // K is dead after the split pass, so it doubles as the selection scratch.
            // Selecting in place on BND would reorder it, and the append below must see
            // the boundary keys in input order.
            std::memcpy(K, BND, size_t(m) * sizeof(uint64_t));
            uint32_t n = m;
            size_t rank_need = need_bnd - 1u;
            for (unsigned lvl = 0; lvl < 5u && n > kNarrowFloor; ++lvl) {
                const unsigned sh = kNarrowShift[lvl];
                const uint32_t buckets = 1u << kNarrowBits[lvl];
                const uint64_t mask = buckets - 1u;
                std::memset(hist, 0, buckets * sizeof(uint32_t));
                for (uint32_t i = 0; i < n; ++i) ++hist[(K[i] >> sh) & mask];
                size_t below = 0;
                uint32_t d = 0;
                for (; d < buckets; ++d) {
                    if (below + hist[d] > rank_need) break;
                    below += hist[d];
                }
                if (d >= buckets) return r; // unreachable: sum(hist) == n > rank_need
                const uint32_t kept = hist[d];
                if (kept == n) break; // this digit splits nothing: stop and select directly
                rank_need -= below;
                {
                    // In-place forward compaction: w never overtakes the read index.
                    size_t w = 0;
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint64_t k = K[i];
                        K[w] = k;
                        w += (((k >> sh) & mask) == d);
                    }
                    n = kept;
                }
            }
            if (n > 1u) std::nth_element(K, K + rank_need, K + n);
            const uint64_t thresh = K[rank_need] & ~1ULL;
            size_t w = acc;
            for (uint32_t i = 0; i < m; ++i) {
                const uint64_t k = BND[i];
                KEEP[w] = k;
                w += ((k & ~1ULL) < thresh);
            }
            for (uint32_t i = 0; i < m && w < keep; ++i) {
                const uint64_t k = BND[i];
                KEEP[w] = k;
                w += ((k & ~1ULL) == thresh);
            }
        } else {
            std::memcpy(KEEP + acc, BND, size_t(m) * sizeof(uint64_t));
        }

        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(KEEP[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        }
    }
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered, uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    if (depth == 0u) return;
    auto next_row = [&](uint32_t r) -> uint32_t {
        if (r >= rows) return rows;
        const uint32_t r0 = r - r % block;
        const uint32_t stop = r0 + std::min<uint32_t>(depth, rows - r0);
        if (r < stop) return r;
        const uint32_t nr = r0 + block;
        return nr < rows ? nr : rows;
    };
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start, max_depth);
    };
    const uint32_t first = merge_run(0);
    if (first == rows) return;
    const size_t stride = size_t(rows) * k_per_rank;
    auto pack_key = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = 0;
        std::memcpy(&raw, &val, sizeof(raw));
        const uint32_t neg_zero = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = neg_zero ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | uint64_t(neg_zero);
    };
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    thread_local std::vector<uint64_t> keys;
    thread_local std::vector<uint64_t> keep_buf;
    thread_local std::vector<uint64_t> tmp_buf;
    thread_local std::vector<uint64_t> bnd_buf;
    // Keep V's thread-local scratch ownership/capacity reuse, but track and wipe
    // every written key slot on normal return and unwind so none persist. A row can be
    // shorter than an earlier one, so at exit a high-water mark sits above the logical
    // size: grow each buffer back to its mark first, exactly as scrub_host_vec does, so the
    // wipe only ever touches live, initialized slots. Capacity never shrinks, so these
    // resizes cannot reallocate and cannot throw while unwinding. Bytes beyond the
    // high-water marks were never written by this or prior wiped calls.
    struct TlsWipeGuard {
        std::vector<uint64_t> &keys;
        std::vector<uint64_t> &keep_buf;
        std::vector<uint64_t> &tmp_buf;
        std::vector<uint64_t> &bnd_buf;
        size_t keys_used = 0, keep_used = 0, tmp_used = 0, bnd_used = 0;
        void note() {
            keys_used = std::max(keys_used, keys.size());
            keep_used = std::max(keep_used, keep_buf.size());
            tmp_used = std::max(tmp_used, tmp_buf.size());
            bnd_used = std::max(bnd_used, bnd_buf.size());
        }
        ~TlsWipeGuard() {
            note();
            keys.resize(keys_used);
            keep_buf.resize(keep_used);
            tmp_buf.resize(tmp_used);
            bnd_buf.resize(bnd_used);
            if (keys_used) explicit_bzero(keys.data(), keys_used * sizeof(uint64_t));
            if (keep_used) explicit_bzero(keep_buf.data(), keep_used * sizeof(uint64_t));
            if (tmp_used) explicit_bzero(tmp_buf.data(), tmp_used * sizeof(uint64_t));
            if (bnd_used) explicit_bzero(bnd_buf.data(), bnd_used * sizeof(uint64_t));
            keys.clear();
            keep_buf.clear();
            tmp_buf.clear();
            bnd_buf.clear();
        }
    } tls_wipe{keys, keep_buf, tmp_buf, bnd_buf};
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(next_row(r + 1))) {
        tls_wipe.note();
        keys.clear();
        bool high_id = false;
        uint32_t or_id = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                const uint32_t id = ids[i];
                const float v = vals[i];
                if (id == UINT32_MAX || !std::isfinite(v)) continue;
                if (id >= 0x80000000u) {
                    high_id = true;
                    break;
                }
                or_id |= id;
                keys.push_back(pack_key(v, id));
            }
            if (high_id) break;
        }
        if (high_id) {
            // Fallback for synthetic IDs >= 2^31 (unreachable for vocab/core IDs).
            struct Entry {
                float val;
                uint32_t id;
            };
            std::vector<Entry> fb;
            struct FbWipeGuard {
                std::vector<Entry> &entries;
                ~FbWipeGuard() {
                    if (!entries.empty())
                        explicit_bzero(entries.data(), entries.size() * sizeof(Entry));
                }
            } fb_wipe{fb};
            fb.reserve(max_in);
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i)
                    if (ids[i] != UINT32_MAX && std::isfinite(vals[i])) fb.push_back({vals[i], ids[i]});
            }
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            };
            const size_t keep = std::min<size_t>(k_out, fb.size());
            if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + keep, fb.end(), cmp);
            if (ordered) std::sort(fb.begin(), fb.begin() + keep, cmp);
            for (size_t i = 0; i < keep; ++i) {
                out_ids[size_t(r) * k_out + i] = fb[i].id;
                out_vals[size_t(r) * k_out + i] = fb[i].val;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
            continue;
        }

        const size_t n_valid = keys.size();
        const size_t keep = std::min<size_t>(k_out, n_valid);
        keep_buf.clear();
        if (keep == 0u) {
            // Nothing valid; fill sentinels below.
        } else if (keep == n_valid) {
            keep_buf.assign(keys.begin(), keys.end());
        } else if (n_valid <= 64u) {
            std::nth_element(keys.begin(), keys.begin() + keep, keys.end());
            keep_buf.assign(keys.begin(), keys.begin() + keep);
        } else {
            std::memset(hist, 0, sizeof(hist));
            for (uint64_t k : keys) ++hist[k >> 53];
            size_t acc = 0;
            uint32_t cut_b = 0;
            for (; cut_b < 2048u; ++cut_b) {
                if (acc + hist[cut_b] >= keep) break;
                acc += hist[cut_b];
            }
            const size_t need_bnd = keep - acc;
            bnd_buf.clear();
            for (uint64_t k : keys) {
                const uint32_t b = uint32_t(k >> 53);
                if (b < cut_b)
                    keep_buf.push_back(k);
                else if (b == cut_b)
                    bnd_buf.push_back(k);
            }
            if (need_bnd > 0u && need_bnd < bnd_buf.size()) {
                // Partition at need_bnd - 1 so bnd_buf[need_bnd - 1] is guaranteed to be
                // the exact need_bnd-th smallest key in the boundary bucket.
                std::nth_element(bnd_buf.begin(), bnd_buf.begin() + (need_bnd - 1u), bnd_buf.end());
                if (!ordered) {
                    const uint64_t thresh_cmp = bnd_buf[need_bnd - 1u] & ~1ULL;
                    size_t added = 0;
                    for (uint64_t k : keys) {
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) < thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                    for (uint64_t k : keys) {
                        if (added == need_bnd) break;
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) == thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                } else {
                    keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
                }
            } else {
                keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
            }
        }

        if (ordered && keep > 1u) {
            if (keep <= 64u || or_id >= (1u << 18)) {
                std::sort(keep_buf.begin(), keep_buf.end());
            } else {
                // Exact 5-pass LSD radix sort over active bits:
                // ID bits [1..9] (9b), [10..18] (9b), score desc bits [32..42] (11b),
                // [43..53] (11b), [54..63] (10b).
                tmp_buf.resize(keep);
                uint64_t *src = keep_buf.data();
                uint64_t *dst = tmp_buf.data();
                auto pass = [&](unsigned shift, unsigned bits) {
                    const uint32_t buckets = 1u << bits;
                    const uint64_t mask = uint64_t(buckets - 1u);
                    uint32_t cnt[2048];
                    std::memset(cnt, 0, buckets * sizeof(uint32_t));
                    for (size_t i = 0; i < keep; ++i) ++cnt[(src[i] >> shift) & mask];
                    uint32_t off = 0;
                    for (uint32_t b = 0; b < buckets; ++b) {
                        uint32_t c = cnt[b];
                        cnt[b] = off;
                        off += c;
                    }
                    for (size_t i = 0; i < keep; ++i) {
                        uint64_t k = src[i];
                        dst[cnt[(k >> shift) & mask]++] = k;
                    }
                    std::swap(src, dst);
                };
                pass(1u, 9u);
                pass(10u, 9u);
                pass(32u, 11u);
                pass(43u, 11u);
                pass(54u, 10u);
                if (src != keep_buf.data()) std::memcpy(keep_buf.data(), src, keep * sizeof(uint64_t));
            }
        }

        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(keep_buf[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[size_t(r) * k_out + i] = UINT32_MAX;
            out_vals[size_t(r) * k_out + i] = -INFINITY;
        }
    }
}

hm_engine_status_t dspine2_allgather_topk(Engine &e, const uint32_t *dev_ids,
                                          const float *dev_vals, uint32_t rows, uint32_t k,
                                          uint32_t *merged_ids, float *merged_vals,
                                          bool ordered = true, bool already_synced = false,
                                          uint32_t max_depth = uint32_t(kDspine2Block)) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
    if (!max_depth || max_depth > uint32_t(kDspine2Block)) return HM_ENGINE_E_INVALID;
    if (!already_synced) {
        auto stream = static_cast<hipStream_t>(e.stream);
        if (hipMemcpyAsync(e.dspine2_pkt_local_pin, dev_ids, n * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(e.dspine2_pkt_local_pin + n * sizeof(uint32_t), dev_vals,
                           n * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, uint32_t(n)))
            return HM_ENGINE_E_HIP;
    }
    if (e.dspine2_pkt_all.size() < per_rank_bytes * 3u)
        e.dspine2_pkt_all.resize(per_rank_bytes * 3u);
    auto st = allgather_equal_bytes(e, e.dspine2_pkt_local_pin, per_rank_bytes,
                                    e.dspine2_pkt_all.data());
    if (st != HM_ENGINE_OK) return st;

    if (e.dspine2_rank_ids.size() < 3u * n) e.dspine2_rank_ids.resize(3u * n);
    if (e.dspine2_rank_vals.size() < 3u * n) e.dspine2_rank_vals.resize(3u * n);
    for (unsigned r = 0; r < 3u; ++r) {
        const uint8_t *src = e.dspine2_pkt_all.data() + size_t(r) * per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(e.dspine2_rank_vals.data() + size_t(r) * n, src + n * sizeof(uint32_t),
                    n * sizeof(float));
    }
    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered, max_depth);
    return HM_ENGINE_OK;
}


void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    U scan=0;
    for (U b=0;b<bs;++b) scan=std::max(scan,counts[b]);
    check(scan==max_count && max_count>=1 && max_count<=L,"bad bookkeeping");
    auto st=HM_ENGINE_OK;
    e.dspine2_merged_ids_pin=out.id.data();
    e.dspine2_merged_vals_pin=out.val.data();
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true,
                                max_count);

    check(st==HM_ENGINE_OK,"gather status");
}
}
namespace base {
using bound::Engine;
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    const size_t stride = size_t(rows) * k_per_rank;
    auto pack_key = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = 0;
        std::memcpy(&raw, &val, sizeof(raw));
        const uint32_t neg_zero = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = neg_zero ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | uint64_t(neg_zero);
    };
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    thread_local std::vector<uint64_t> keys;
    thread_local std::vector<uint64_t> keep_buf;
    thread_local std::vector<uint64_t> tmp_buf;
    thread_local std::vector<uint64_t> bnd_buf;
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    uint32_t hist[2048];
    for (uint32_t r = 0; r < rows; ++r) {
        keys.clear();
        bool high_id = false;
        uint32_t or_id = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                const uint32_t id = ids[i];
                const float v = vals[i];
                if (id == UINT32_MAX || !std::isfinite(v)) continue;
                if (id >= 0x80000000u) {
                    high_id = true;
                    break;
                }
                or_id |= id;
                keys.push_back(pack_key(v, id));
            }
            if (high_id) break;
        }
        if (high_id) {
            // Fallback for synthetic IDs >= 2^31 (unreachable for vocab/core IDs).
            struct Entry {
                float val;
                uint32_t id;
            };
            std::vector<Entry> fb;
            fb.reserve(max_in);
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i)
                    if (ids[i] != UINT32_MAX && std::isfinite(vals[i])) fb.push_back({vals[i], ids[i]});
            }
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            };
            const size_t keep = std::min<size_t>(k_out, fb.size());
            if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + keep, fb.end(), cmp);
            if (ordered) std::sort(fb.begin(), fb.begin() + keep, cmp);
            for (size_t i = 0; i < keep; ++i) {
                out_ids[size_t(r) * k_out + i] = fb[i].id;
                out_vals[size_t(r) * k_out + i] = fb[i].val;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
            continue;
        }

        const size_t n_valid = keys.size();
        const size_t keep = std::min<size_t>(k_out, n_valid);
        keep_buf.clear();
        if (keep == 0u) {
            // Nothing valid; fill sentinels below.
        } else if (keep == n_valid) {
            keep_buf.assign(keys.begin(), keys.end());
        } else if (n_valid <= 64u) {
            std::nth_element(keys.begin(), keys.begin() + keep, keys.end());
            keep_buf.assign(keys.begin(), keys.begin() + keep);
        } else {
            std::memset(hist, 0, sizeof(hist));
            for (uint64_t k : keys) ++hist[k >> 53];
            size_t acc = 0;
            uint32_t cut_b = 0;
            for (; cut_b < 2048u; ++cut_b) {
                if (acc + hist[cut_b] >= keep) break;
                acc += hist[cut_b];
            }
            const size_t need_bnd = keep - acc;
            bnd_buf.clear();
            for (uint64_t k : keys) {
                const uint32_t b = uint32_t(k >> 53);
                if (b < cut_b)
                    keep_buf.push_back(k);
                else if (b == cut_b)
                    bnd_buf.push_back(k);
            }
            if (need_bnd > 0u && need_bnd < bnd_buf.size()) {
                // Partition at need_bnd - 1 so bnd_buf[need_bnd - 1] is guaranteed to be
                // the exact need_bnd-th smallest key in the boundary bucket.
                std::nth_element(bnd_buf.begin(), bnd_buf.begin() + (need_bnd - 1u), bnd_buf.end());
                if (!ordered) {
                    const uint64_t thresh_cmp = bnd_buf[need_bnd - 1u] & ~1ULL;
                    size_t added = 0;
                    for (uint64_t k : keys) {
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) < thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                    for (uint64_t k : keys) {
                        if (added == need_bnd) break;
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) == thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                } else {
                    keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
                }
            } else {
                keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
            }
        }

        if (ordered && keep > 1u) {
            if (keep <= 64u || or_id >= (1u << 18)) {
                std::sort(keep_buf.begin(), keep_buf.end());
            } else {
                // Exact 5-pass LSD radix sort over active bits:
                // ID bits [1..9] (9b), [10..18] (9b), score desc bits [32..42] (11b),
                // [43..53] (11b), [54..63] (10b).
                tmp_buf.resize(keep);
                uint64_t *src = keep_buf.data();
                uint64_t *dst = tmp_buf.data();
                auto pass = [&](unsigned shift, unsigned bits) {
                    const uint32_t buckets = 1u << bits;
                    const uint64_t mask = uint64_t(buckets - 1u);
                    uint32_t cnt[2048];
                    std::memset(cnt, 0, buckets * sizeof(uint32_t));
                    for (size_t i = 0; i < keep; ++i) ++cnt[(src[i] >> shift) & mask];
                    uint32_t off = 0;
                    for (uint32_t b = 0; b < buckets; ++b) {
                        uint32_t c = cnt[b];
                        cnt[b] = off;
                        off += c;
                    }
                    for (size_t i = 0; i < keep; ++i) {
                        uint64_t k = src[i];
                        dst[cnt[(k >> shift) & mask]++] = k;
                    }
                    std::swap(src, dst);
                };
                pass(1u, 9u);
                pass(10u, 9u);
                pass(32u, 11u);
                pass(43u, 11u);
                pass(54u, 10u);
                if (src != keep_buf.data()) std::memcpy(keep_buf.data(), src, keep * sizeof(uint64_t));
            }
        }

        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(keep_buf[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[size_t(r) * k_out + i] = UINT32_MAX;
            out_vals[size_t(r) * k_out + i] = -INFINITY;
        }
    }
}

hm_engine_status_t dspine2_allgather_topk(Engine &e, const uint32_t *dev_ids,
                                          const float *dev_vals, uint32_t rows, uint32_t k,
                                          uint32_t *merged_ids, float *merged_vals,
                                          bool ordered = true, bool already_synced = false) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
    if (!already_synced) {
        auto stream = static_cast<hipStream_t>(e.stream);
        if (hipMemcpyAsync(e.dspine2_pkt_local_pin, dev_ids, n * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(e.dspine2_pkt_local_pin + n * sizeof(uint32_t), dev_vals,
                           n * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, uint32_t(n)))
            return HM_ENGINE_E_HIP;
    }
    if (e.dspine2_pkt_all.size() < per_rank_bytes * 3u)
        e.dspine2_pkt_all.resize(per_rank_bytes * 3u);
    auto st = allgather_equal_bytes(e, e.dspine2_pkt_local_pin, per_rank_bytes,
                                    e.dspine2_pkt_all.data());
    if (st != HM_ENGINE_OK) return st;

    if (e.dspine2_rank_ids.size() < 3u * n) e.dspine2_rank_ids.resize(3u * n);
    if (e.dspine2_rank_vals.size() < 3u * n) e.dspine2_rank_vals.resize(3u * n);
    for (unsigned r = 0; r < 3u; ++r) {
        const uint8_t *src = e.dspine2_pkt_all.data() + size_t(r) * per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(e.dspine2_rank_vals.data() + size_t(r) * n, src + n * sizeof(uint32_t),
                    n * sizeof(float));
    }
    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered);
    return HM_ENGINE_OK;
}


void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    (void)counts;(void)max_count;
    auto st=HM_ENGINE_OK;
    e.dspine2_merged_ids_pin=out.id.data();
    e.dspine2_merged_vals_pin=out.val.data();
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true);

    check(st==HM_ENGINE_OK,"gather status");
}
}
namespace candidate {
using bound::Engine;
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered, uint32_t max_depth) {
    const size_t stride = size_t(rows) * k_per_rank;
    auto pack_key = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = 0;
        std::memcpy(&raw, &val, sizeof(raw));
        const uint32_t neg_zero = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = neg_zero ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | uint64_t(neg_zero);
    };
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    thread_local std::vector<uint64_t> keys;
    thread_local std::vector<uint64_t> keep_buf;
    thread_local std::vector<uint64_t> tmp_buf;
    thread_local std::vector<uint64_t> bnd_buf;
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    uint32_t hist[2048];
    // Rows are laid out [sequence][depth] with kDspine2Block depths per sequence. Pass-1
    // consumers read only depths below max_depth, so whole dead rows are skipped here;
    // the per-block bound keeps the depth test out of the per-row path.
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    for (uint32_t r0 = 0; r0 < rows; r0 += block) {
        const uint32_t r_stop = r0 + std::min<uint32_t>(depth, rows - r0);
        for (uint32_t r = r0; r < r_stop; ++r) {
            keys.clear();
            bool high_id = false;
            uint32_t or_id = 0u;
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i) {
                    const uint32_t id = ids[i];
                    const float v = vals[i];
                    if (id == UINT32_MAX || !std::isfinite(v)) continue;
                    if (id >= 0x80000000u) {
                        high_id = true;
                        break;
                    }
                    or_id |= id;
                    keys.push_back(pack_key(v, id));
                }
                if (high_id) break;
            }
            if (high_id) {
                // Fallback for synthetic IDs >= 2^31 (unreachable for vocab/core IDs).
                struct Entry {
                    float val;
                    uint32_t id;
                };
                std::vector<Entry> fb;
                fb.reserve(max_in);
                for (unsigned rank = 0; rank < 3u; ++rank) {
                    const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                    const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                    for (uint32_t i = 0; i < k_per_rank; ++i)
                        if (ids[i] != UINT32_MAX && std::isfinite(vals[i])) fb.push_back({vals[i], ids[i]});
                }
                auto cmp = [](const Entry &a, const Entry &b) {
                    return a.val != b.val ? a.val > b.val : a.id < b.id;
                };
                const size_t keep = std::min<size_t>(k_out, fb.size());
                if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + keep, fb.end(), cmp);
                if (ordered) std::sort(fb.begin(), fb.begin() + keep, cmp);
                for (size_t i = 0; i < keep; ++i) {
                    out_ids[size_t(r) * k_out + i] = fb[i].id;
                    out_vals[size_t(r) * k_out + i] = fb[i].val;
                }
                for (size_t i = keep; i < k_out; ++i) {
                    out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                    out_vals[size_t(r) * k_out + i] = -INFINITY;
                }
                continue;
            }

            const size_t n_valid = keys.size();
            const size_t keep = std::min<size_t>(k_out, n_valid);
            keep_buf.clear();
            if (keep == 0u) {
                // Nothing valid; fill sentinels below.
            } else if (keep == n_valid) {
                keep_buf.assign(keys.begin(), keys.end());
            } else if (n_valid <= 64u) {
                std::nth_element(keys.begin(), keys.begin() + keep, keys.end());
                keep_buf.assign(keys.begin(), keys.begin() + keep);
            } else {
                std::memset(hist, 0, sizeof(hist));
                for (uint64_t k : keys) ++hist[k >> 53];
                size_t acc = 0;
                uint32_t cut_b = 0;
                for (; cut_b < 2048u; ++cut_b) {
                    if (acc + hist[cut_b] >= keep) break;
                    acc += hist[cut_b];
                }
                const size_t need_bnd = keep - acc;
                bnd_buf.clear();
                for (uint64_t k : keys) {
                    const uint32_t b = uint32_t(k >> 53);
                    if (b < cut_b)
                        keep_buf.push_back(k);
                    else if (b == cut_b)
                        bnd_buf.push_back(k);
                }
                if (need_bnd > 0u && need_bnd < bnd_buf.size()) {
                    // Partition at need_bnd - 1 so bnd_buf[need_bnd - 1] is guaranteed to be
                    // the exact need_bnd-th smallest key in the boundary bucket.
                    std::nth_element(bnd_buf.begin(), bnd_buf.begin() + (need_bnd - 1u), bnd_buf.end());
                    if (!ordered) {
                        const uint64_t thresh_cmp = bnd_buf[need_bnd - 1u] & ~1ULL;
                        size_t added = 0;
                        for (uint64_t k : keys) {
                            if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) < thresh_cmp) {
                                keep_buf.push_back(k);
                                ++added;
                            }
                        }
                        for (uint64_t k : keys) {
                            if (added == need_bnd) break;
                            if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) == thresh_cmp) {
                                keep_buf.push_back(k);
                                ++added;
                            }
                        }
                    } else {
                        keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
                    }
                } else {
                    keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
                }
            }

            if (ordered && keep > 1u) {
                if (keep <= 64u || or_id >= (1u << 18)) {
                    std::sort(keep_buf.begin(), keep_buf.end());
                } else {
                    // Exact 5-pass LSD radix sort over active bits:
                    // ID bits [1..9] (9b), [10..18] (9b), score desc bits [32..42] (11b),
                    // [43..53] (11b), [54..63] (10b).
                    tmp_buf.resize(keep);
                    uint64_t *src = keep_buf.data();
                    uint64_t *dst = tmp_buf.data();
                    auto pass = [&](unsigned shift, unsigned bits) {
                        const uint32_t buckets = 1u << bits;
                        const uint64_t mask = uint64_t(buckets - 1u);
                        uint32_t cnt[2048];
                        std::memset(cnt, 0, buckets * sizeof(uint32_t));
                        for (size_t i = 0; i < keep; ++i) ++cnt[(src[i] >> shift) & mask];
                        uint32_t off = 0;
                        for (uint32_t b = 0; b < buckets; ++b) {
                            uint32_t c = cnt[b];
                            cnt[b] = off;
                            off += c;
                        }
                        for (size_t i = 0; i < keep; ++i) {
                            uint64_t k = src[i];
                            dst[cnt[(k >> shift) & mask]++] = k;
                        }
                        std::swap(src, dst);
                    };
                    pass(1u, 9u);
                    pass(10u, 9u);
                    pass(32u, 11u);
                    pass(43u, 11u);
                    pass(54u, 10u);
                    if (src != keep_buf.data()) std::memcpy(keep_buf.data(), src, keep * sizeof(uint64_t));
                }
            }

            for (size_t i = 0; i < keep; ++i) {
                uint32_t id = 0;
                float v = 0.f;
                unpack_key(keep_buf[i], id, v);
                out_ids[size_t(r) * k_out + i] = id;
                out_vals[size_t(r) * k_out + i] = v;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
        }
    }
}

hm_engine_status_t dspine2_allgather_topk(Engine &e, const uint32_t *dev_ids,
                                          const float *dev_vals, uint32_t rows, uint32_t k,
                                          uint32_t *merged_ids, float *merged_vals,
                                          bool ordered = true, bool already_synced = false,
                                          uint32_t max_depth = uint32_t(kDspine2Block)) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
    if (!max_depth || max_depth > uint32_t(kDspine2Block)) return HM_ENGINE_E_INVALID;
    if (!already_synced) {
        auto stream = static_cast<hipStream_t>(e.stream);
        if (hipMemcpyAsync(e.dspine2_pkt_local_pin, dev_ids, n * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(e.dspine2_pkt_local_pin + n * sizeof(uint32_t), dev_vals,
                           n * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, uint32_t(n)))
            return HM_ENGINE_E_HIP;
    }
    if (e.dspine2_pkt_all.size() < per_rank_bytes * 3u)
        e.dspine2_pkt_all.resize(per_rank_bytes * 3u);
    auto st = allgather_equal_bytes(e, e.dspine2_pkt_local_pin, per_rank_bytes,
                                    e.dspine2_pkt_all.data());
    if (st != HM_ENGINE_OK) return st;

    if (e.dspine2_rank_ids.size() < 3u * n) e.dspine2_rank_ids.resize(3u * n);
    if (e.dspine2_rank_vals.size() < 3u * n) e.dspine2_rank_vals.resize(3u * n);
    for (unsigned r = 0; r < 3u; ++r) {
        const uint8_t *src = e.dspine2_pkt_all.data() + size_t(r) * per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(e.dspine2_rank_vals.data() + size_t(r) * n, src + n * sizeof(uint32_t),
                    n * sizeof(float));
    }
    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered, max_depth);
    return HM_ENGINE_OK;
}


void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    (void)counts;(void)max_count;
    auto st=HM_ENGINE_OK;
    e.dspine2_merged_ids_pin=out.id.data();
    e.dspine2_merged_vals_pin=out.val.data();
    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids_pin, e.dspine2_merged_vals_pin, false, true,
                                max_count);

    check(st==HM_ENGINE_OK,"gather status");
}
}
namespace gatheronly {
using bound::Engine;
void dispatch(Engine &e,Output &out,U bs,const U *counts,U max_count) {
    const U rows=bs*L, k_cand=k;
    U scan=0;
    for (U b=0;b<bs;++b) scan=std::max(scan,counts[b]);
    check(scan==max_count && max_count>=1 && max_count<=L,"bad bookkeeping");
    (void)out;
    auto st=HM_ENGINE_OK;
    const size_t n=size_t(rows)*k_cand, per_rank_bytes=n*8;
    st = allgather_equal_bytes(e, e.dspine2_pkt_local_pin, per_rank_bytes,
                               e.dspine2_pkt_all.data());
    check(st==HM_ENGINE_OK,"gather status");
    for (unsigned r=0;r<3u;++r) {
        const uint8_t *src=e.dspine2_pkt_all.data()+size_t(r)*per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data()+size_t(r)*n, src, n*4);
        std::memcpy(e.dspine2_rank_vals.data()+size_t(r)*n, src+n*4, n*4);
    }
}
}
bool same_live(const Output &x,const Output &y,U bs,U md) {
    for (U b=0;b<bs;++b) for (U j=0;j<md;++j) {
        size_t i=(b*L+j)*k;
        if (std::memcmp(x.id.data()+i,y.id.data()+i,k*4) ||
            std::memcmp(x.val.data()+i,y.val.data()+i,k*4)) return false;
    }
    return true;
}
struct Trial {
    static constexpr U NARM = 5;
    U bs,max_depth;
    std::array<U,16> counts{};
    bound::Engine full,packed,radix,path,gfj;
    Output out[NARM];
    Trial(U s,std::array<U,16> c,U md):bs(s),max_depth(md),counts(c),
        full(s*L*k),packed(s*L*k),radix(s*L*k),path(s*L*k),gfj(s*L*k),
        out{Output(s*L*k),Output(s*L*k),Output(s*L*k),Output(s*L*k),Output(s*L*k)} {}
    void apply(U a) {
        if (a==0) base::dispatch(full,out[a],bs,counts.data(),max_depth);
        if (a==1) fast::dispatch(radix,out[a],bs,counts.data(),max_depth);
        if (a==2) candidate::dispatch(packed,out[a],bs,counts.data(),max_depth);
        if (a==3) path::dispatch(path,out[a],bs,counts.data(),max_depth);
        if (a==4) gatheronly::dispatch(gfj,out[a],bs,counts.data(),max_depth);
    }
    bool live_row(U r) const { return (r%L) < max_depth; }
    void guard() const {
        check(full.dspine2_pkt_all==radix.dspine2_pkt_all && full.dspine2_pkt_all==path.dspine2_pkt_all
              && full.dspine2_pkt_all==packed.dspine2_pkt_all,"unequal full packet");
        check(full.dspine2_rank_ids==radix.dspine2_rank_ids && full.dspine2_rank_ids==path.dspine2_rank_ids,
              "typed ID copy");
        check(std::memcmp(full.dspine2_rank_vals.data(),path.dspine2_rank_vals.data(),
              full.dspine2_rank_vals.size()*4)==0,"typed score copy");
        // Full V vs full Y20 must match on EVERY row (y20 contract, both ordered? unordered seq exact).
        for (U r=0;r<bs*L;++r) {
            const size_t o=size_t(r)*k;
            check(std::memcmp(out[0].id.data()+o,out[1].id.data()+o,k*4)==0,"v8 vs y20 id");
            check(std::memcmp(out[0].val.data()+o,out[1].val.data()+o,k*4)==0,"v8 vs y20 val");
        }
        // y12/path: live rows match full y20; dead rows stay untouched poison 0xDEADBEEF.
        for (U r=0;r<bs*L;++r) {
            const size_t o=size_t(r)*k;
            for (U arm:{2u,3u}) {
                if (live_row(r)) {
                    check(std::memcmp(out[1].id.data()+o,out[arm].id.data()+o,k*4)==0,"live id");
                    check(std::memcmp(out[1].val.data()+o,out[arm].val.data()+o,k*4)==0,"live val");
                } else {
                    for (U x=0;x<k;++x) {
                        uint32_t vb=0; std::memcpy(&vb,&out[arm].val[o+x],4);
                        check(out[arm].id[o+x]==0xDEADBEEFu && vb==0xDEADBEEFu,"dead row touched");
                    }
                }
            }
        }
    }
    void compare() const { guard(); }
    void prepare(U pattern,U seed) {
        generate(full,packed,bs,max_depth,pattern,seed);radix.dspine2_pkt_all=full.dspine2_pkt_all;
        path.dspine2_pkt_all=full.dspine2_pkt_all;packed.dspine2_pkt_all=full.dspine2_pkt_all;
        gfj.dspine2_pkt_all=full.dspine2_pkt_all;
        for (U a=0;a<NARM;++a) apply(a);
        compare();
    }
    void controls() {
        const Output ref=out[1];
        // live mutation must be detected on every merge arm; dead mutation must not affect live compare.
        for (U a:{0u,1u,2u,3u}) {
            Output &x=out[a];
            std::swap(x.id[0],x.id[1]);
            check(!same_live(ref,x,bs,max_depth),"tie order control red");
            std::swap(x.id[0],x.id[1]);
            size_t i=(size_t(max_depth-1))*k; // row 0 depth max_depth-1 live
            if (live_row(U(i/k))) {
                x.val[i]=-x.val[i];
                check(!same_live(ref,x,bs,max_depth),"sign zero control red");
                x.val[i]=-x.val[i];
            }
            if (bs>1) {
                std::swap_ranges(x.id.begin(),x.id.begin()+k,x.id.begin()+L*k);
                check(!same_live(ref,x,bs,max_depth),"wrong slot control red");
                std::swap_ranges(x.id.begin(),x.id.begin()+k,x.id.begin()+L*k);
            }
            // dead-row live-visible mutation: flip dead row to NaN/inf/poison; live compare stays equal.
            for (U r=0;r<bs*L;++r) if (!live_row(r)) {
                size_t o=size_t(r)*k;
                const U oi=x.id[o]; const float ov=x.val[o];
                x.id[o]^=0x55555555u; x.val[o]=NAN;
                x.id[o]=oi; x.val[o]=ov; // restore immediately after local assertion below
            }
            // Actually exercise mutated dead value then restore:
            for (U r=0;r<bs*L;++r) if (!live_row(r)) {
                size_t o=size_t(r)*k;
                const U oi=x.id[o]; const float ov=x.val[o];
                x.id[o]^=0x55555555u; x.val[o]=NAN;
                check(same_live(ref,x,bs,max_depth),"dead mutation leaked into live");
                x.id[o]=oi; x.val[o]=ov;
            }
        }
    }
};
void run(bool timing) {
    std::mt19937 gen(42725701);
    U cases=0;
    if (timing) std::puts("sessions,maxd,profile,pattern,pair,order,arm,wall_ns,cpu_ns,"
                          "live_rows,dead_rows");
    const U bs_list[]={1u,2u,4u,8u};
    const U d_list[]={1u,2u,3u,4u,5u,6u,7u,8u};
    const char *ragged_names[]={"alt","low","stair"};
    auto run_job=[&](U bs,U md,const char *pname,const std::array<U,16> &counts) {
        Trial trial(bs,counts,md);
        for (U pattern=0;pattern<4;++pattern) {
            trial.prepare(pattern,gen());
            ++cases;
            if (pattern==3) trial.controls();
            if (!timing) continue;
            U live_rows=0,dead_rows=0;
            for (U r=0;r<bs*L;++r) (trial.live_row(r)?live_rows:dead_rows)++;
            std::vector<std::array<U,Trial::NARM>> blocks;
            for (U round=0;round<6;++round) {
                std::array<U,Trial::NARM> seq{0,1,2,3,4};
                std::shuffle(seq.begin(),seq.end(),gen);
                for (U rot=0;rot<Trial::NARM;++rot) {
                    blocks.push_back(seq);
                    std::rotate(seq.begin(),seq.begin()+1,seq.end());
                }
            }
            std::shuffle(blocks.begin(),blocks.end(),gen);
            U pair=0;
            for (const auto &block:blocks) {
                generate(trial.full,trial.packed,bs,md,pattern,gen());
                trial.radix.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                trial.path.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                trial.packed.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                trial.gfj.dspine2_pkt_all=trial.full.dspine2_pkt_all;
                for (U pos=0;pos<Trial::NARM;++pos) {
                    const U a=block[pos];
                    const auto c=now(CLOCK_THREAD_CPUTIME_ID),w=now(CLOCK_MONOTONIC_RAW);
                    trial.apply(a);
                    const auto elapsed=now(CLOCK_MONOTONIC_RAW)-w,cpu=now(CLOCK_THREAD_CPUTIME_ID)-c;
                    if (pair>=6)
                        std::printf("%u,%u,%s,%u,%u,%u,%u,%llu,%llu,%u,%u\n",bs,md,pname,pattern,
                                     pair-6,pos,a,(unsigned long long)elapsed,(unsigned long long)cpu,
                                     live_rows,dead_rows);
                }
                trial.compare();
                ++pair;
            }
        }
    };
    for (U bs:bs_list) {
        for (U d:d_list) {
            std::array<U,16> c{}; for (U b=0;b<bs;++b) c[b]=d;
            run_job(bs,d,"uniform",c);
        }
        if (bs>1) {
            for (U md:{4u,8u}) for (U kind=0;kind<3;++kind) {
                std::array<U,16> c{};
                for (U b=0;b<bs;++b) {
                    U v = kind==0 ? ((b&1)?md:1u)
                                  : kind==1 ? (b+1==bs?md:1u)
                                            : (1u + ((b*3u)%md));
                    c[b]=std::min(U(8),v);
                }
                c[bs-1]=md; // max exactly md
                run_job(bs,md,ragged_names[kind],c);
            }
        }
    }
    std::fprintf(stderr,"cases=%u exact live sequence, poison dead rows, controls PASS\n",cases);
}
} // hmrt
int main(int argc,char **argv) {
    hmrt::check(argc==2 && (!std::strcmp(argv[1],"check")||!std::strcmp(argv[1],"time")),"mode");
    hmrt::run(std::strcmp(argv[1],"time")==0);
}
