#pragma once
// D295 adapter: hand D273 resident leases -> D281 route/dispatch -> checked
// residual consumer. Minimal RowTag/Wire adds the layer/group/epoch/owner and
// consumer lease pin that D204 RowStamp / D243 D5Stamp do not carry, while
// keeping the exact D281 partial accumulation (slot order inside rank:
// dst=fadd(dst,fmul(w,y))) and ME16 F32_F32 Asc rank reduce.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "d273_adapter.hpp"

namespace d295 {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using f32 = float;

enum class Err : u32 {
    Ok = 0,
    Shape,
    RouteMismatch,
    SwappedExpert,
    WrongLayer,
    WrongOwner,
    StaleGen,
    StaleCompletion,
    LeaseInvalid,
    Scale,
    PartialPublish,
};

inline const char* err_name(Err e) {
    switch (e) {
        case Err::Ok: return "ok";
        case Err::Shape: return "shape";
        case Err::RouteMismatch: return "route_mismatch";
        case Err::SwappedExpert: return "swapped_expert";
        case Err::WrongLayer: return "wrong_layer";
        case Err::WrongOwner: return "wrong_owner";
        case Err::StaleGen: return "stale_gen";
        case Err::StaleCompletion: return "stale_completion";
        case Err::LeaseInvalid: return "lease_invalid";
        case Err::Scale: return "scale";
        case Err::PartialPublish: return "partial_publish";
    }
    return "?";
}

struct Status {
    Err e = Err::Ok;
    u32 detail = 0;
    bool ok() const { return e == Err::Ok; }
};

struct Key {
    u32 layer = 10u, group = 8u, epoch = 7u;
};

// One routed slot's provenance handed to dispatch + residual consumer.
struct RowTag {
    u32 gslot = 0, token = 0, k = 0, wslot = 0, z = 0;
    u32 expert = 0, local_rec = 0, rank = 0;
    u32 layer = 0, group = 0, epoch = 0;
    u64 gen = 0, digest = 0;
    const u8* rec_ptr = nullptr;
    const f32* y = nullptr;   // direct (lease) or copied y pointer
};

struct Checks {
    u64 rows = 0, slots = 0, meta_fields = 0, asc_words = 0;
    u64 digest_rows = 0, digest_bytes = 0, route_checks = 0;
    u64 pin_acq = 0, pin_rel = 0;
    void add(const Checks& o) {
        rows += o.rows; slots += o.slots; meta_fields += o.meta_fields;
        asc_words += o.asc_words; digest_rows += o.digest_rows;
        digest_bytes += o.digest_bytes; route_checks += o.route_checks;
        pin_acq += o.pin_acq; pin_rel += o.pin_rel;
    }
};

struct Wire {
    u32 T = 0, topk = 0, N = 0, R = 0;
    u32 layer = 0, group = 0, epoch = 0;
    std::vector<f32> part;      // [R][T][N] FP32 wire partials
    std::vector<RowTag> tags;   // gslot order
    std::vector<d244::Lease> tab_cp;
    std::vector<d254::Lease5> d5_cp;
    std::vector<d254::LeaseHandle> tab_h;
    std::vector<d254::Lease5Handle> d5_h;
    std::vector<u32> pin_wi, pin_r, pin_s;
    bool pins = false;
    u64 wire_bytes() const { return part.size() * 4u; }
    u64 latent_bytes() const { return u64(T) * N * 4u; }
};

inline Status tag_check_gslot(const d187::Plan& p, const Key& key,
                              const RowTag& t, u32 g, Checks* c = nullptr) {
    if (g >= p.total_slots || t.gslot != g) return {Err::RouteMismatch, g};
    const u32 m = g / p.top_k, k = g % p.top_k;
    if (t.token != m || t.k != k) return {Err::RouteMismatch, g};
    if (t.layer != key.layer || t.group != key.group) return {Err::WrongLayer, g};
    if (t.epoch != key.epoch) return {Err::StaleCompletion, g};
    const d187::TokenRoute& tr = p.routes[m];
    if (tr.id.size() != p.top_k || tr.w.size() != p.top_k)
        return {Err::Shape, g};
    const u32 wi = m / p.window_tokens;
    if (wi >= p.windows.size()) return {Err::RouteMismatch, g};
    const d187::WindowPlan& w = p.windows[wi];
    if (m < w.token0) return {Err::RouteMismatch, g};
    const u32 q = (m - w.token0) * p.top_k + k;
    if (q >= w.slots || q >= w.rec.size() || q >= w.slot_z.size())
        return {Err::Shape, g};
    if (t.wslot != q) return {Err::RouteMismatch, g};
    const int32_t rid = tr.id[k];
    if (rid < 0) {
        if (t.expert != 0xFFFFFFFFu || t.rec_ptr != nullptr || t.gen != 0)
            return {Err::RouteMismatch, g};
    } else {
        const u32 ex = u32(rid);
        if (t.expert != ex) return {Err::SwappedExpert, g};
        if (t.rank != d187::expert_rank(ex, p.num_experts, p.ranks))
            return {Err::WrongOwner, g};
        if (w.slot_z[q] == 0xFFFFFFFFu) return {Err::RouteMismatch, g};
        if (t.z != w.slot_z[q]) return {Err::RouteMismatch, g};
        if (t.local_rec != d187::local_rec_of(ex, p.num_experts, p.ranks))
            return {Err::RouteMismatch, g};
        if (t.local_rec != d187::local_rec_of(ex, p.num_experts, p.ranks) ||
            ((t.local_rec << 16) | t.z) != w.rec[q])
            return {Err::RouteMismatch, g};
        if (t.gen == 0 || t.digest == 0 || t.rec_ptr == nullptr)
            return {Err::StaleGen, g};
        if (t.y == nullptr) return {Err::RouteMismatch, g};
    }
    if (c) { ++c->slots; ++c->meta_fields; ++c->route_checks; }
    return {};
}

inline Status wire_check(const d187::Plan& p, const Key& key, const Wire& w,
                         Checks* c = nullptr) {
    if (w.T != p.S || w.topk != p.top_k || w.N != p.N || w.R != p.ranks)
        return {Err::Shape, 1u};
    if (w.layer != key.layer || w.group != key.group)
        return {Err::WrongLayer, 2u};
    if (w.epoch != key.epoch) return {Err::StaleCompletion, 2u};
    if (w.tags.size() != p.total_slots ||
        w.part.size() != size_t(p.ranks) * p.S * p.N)
        return {Err::Shape, 3u};
    for (u32 g = 0; g < p.total_slots; ++g) {
        const Status s = tag_check_gslot(p, key, w.tags[g], g, c);
        if (!s.ok()) return s;
    }
    return {};
}

// Mirror D281 build_partials exactly: rank-partial slot order inside rank,
// dst = fadd(dst, fmul(w, y)), no FMA/rank reassociation.
inline Status dispatch(const d187::Plan& p, const Key& key,
                       const std::vector<RowTag>& tags, Wire& out,
                       Checks& c, u64* mul_count = nullptr,
                       u64* add_count = nullptr) {
    // Keep consumer pins already attached to out; populate part/header/tags.
    out.T = p.S; out.topk = p.top_k; out.N = p.N; out.R = p.ranks;
    out.layer = key.layer; out.group = key.group; out.epoch = key.epoch;
    out.tags = tags;
    out.part.assign(size_t(p.ranks) * p.S * p.N, 0.0f);
    Checks local{};
    Status s = wire_check(p, key, out, &local);
    if (!s.ok()) return s;
    u64 muls = 0, adds = 0;
    for (u32 m = 0; m < p.S; ++m) {
        const d187::TokenRoute& tr = p.routes[m];
        for (u32 k = 0; k < p.top_k; ++k) {
            const u32 g = m * p.top_k + k;
            const u32 r = p.inv_rank[g];
            if (r >= p.ranks) continue;
            const f32 wt = p.inv_weight[g];
            const f32* y = tags[g].y;
            if (!y) return {Err::RouteMismatch, (g << 8) | 1u};
            (void)tr;
            f32* dst = out.part.data() + (size_t(r) * p.S + m) * p.N;
            for (u32 n = 0; n < p.N; ++n) {
                const f32 prod = d187::fmul(wt, y[n]);
                dst[n] = d187::fadd(dst[n], prod);
                ++muls; ++adds;
            }
        }
    }
    if (mul_count) *mul_count += muls;
    if (add_count) *add_count += adds;
    c.add(local);
    return {};
}

// Extract D273 flight stamps (live or Copy snapshot) into tags, verify deep
// record digests, and for persistent mode acquire per-row consumer table/D5
// lease pins validated before dispatch. Copy mode reads the D273 snapshots and
// copies y into copy_y; zero live leases.
inline Status extract_window(d273::Runner& R, size_t wi, u32 rank,
                             const d187::Plan& p, const Key& key,
                             bool persistent, std::vector<RowTag>& tags,
                             std::vector<u8>& seen, std::vector<f32>& copy_y,
                             Wire* pin_dst, Checks& c, u64* copy_bytes) {
    const d187::WindowPlan& w = p.windows[wi];
    d273::Flight& f = R.flight(wi, rank);
    const u32 rows = f.rows;
    if (rows != w.ranks[rank].launch_z.size())
        return {Err::Shape, 1u};
    for (u32 s = 0; s < rows; ++s) {
        const d204::RowStamp& rs = f.hb.st[s];
        const d243::D5Stamp& ds = f.db.st[s];
        RowTag t{};
        t.gslot = rs.gslot; t.token = rs.gslot / p.top_k; t.k = rs.gslot % p.top_k;
        t.wslot = rs.wslot; t.z = rs.z; t.expert = rs.expert;
        t.local_rec = rs.local_rec; t.rank = rank;
        t.layer = key.layer; t.group = key.group; t.epoch = key.epoch;
        t.gen = rs.gen; t.digest = rs.digest;
        ++c.rows; c.meta_fields += 8u; // RowStamp core fields
        if (rs.gen == 0 || ds.gen == 0 || rs.digest == 0 || ds.digest == 0 ||
            rs.expert != ds.expert || rs.local_rec != ds.local_rec)
            return {Err::StaleGen, (s << 8) | 1u};
        if (rs.s != s || ds.s != s || rs.z != ds.z || rs.wslot != ds.wslot ||
            rs.gslot != ds.gslot || rs.expert != ds.expert)
            return {Err::RouteMismatch, (s << 8) | 2u};
        c.meta_fields += 6u;
        const d244::Lease* fcp = nullptr;
        for (const d244::Lease& cp : f.flight_cp)
            if (cp.expert == rs.expert) { fcp = &cp; break; }
        const d244::Lease* mcp = nullptr;
        const d244::Lease* dcp = nullptr;
        for (const d244::Lease& cp : f.mask_cp)
            if (cp.expert == rs.expert) { mcp = &cp; break; }
        for (const d244::Lease& cp : f.dense_cp)
            if (cp.expert == rs.expert) { dcp = &cp; break; }
        const d254::Lease5* d5cp = s < f.d5_cp.size() ? &f.d5_cp[s] : nullptr;
        if (persistent && (!fcp || !mcp || !dcp || !d5cp))
            return {Err::LeaseInvalid, s};
        if (!persistent) {
            // Copy arm: flight/route/D5 leases already released; snapshots are
            // the checked private copy.
            if (f.snap_hmnl.size() < size_t(rows) * d204::kRec ||
                f.snap_d5.size() < size_t(rows) * d243::kD5Rec)
                return {Err::Shape, (s << 8) | 3u};
            const u8* hr = f.snap_hmnl.data() + size_t(s) * d204::kRec;
            const u8* dr = f.snap_d5.data() + size_t(s) * d243::kD5Rec;
            d204::Hdr hh{};
            if (!d204::full_scan(hr, &hh) || hh.digest != rs.digest ||
                hh.rank != rank)
                return {Err::StaleGen, (s << 8) | 4u};
            c.digest_rows += 2u; c.digest_bytes += d204::kRec + d243::kD5Rec;
            if (d185::fnv64(dr, d243::kD5Rec) != ds.digest)
                return {Err::StaleGen, (s << 8) | 5u};
            c.meta_fields += 4u; // copy swap/stable binding fields matched
            t.rec_ptr = hr;
            const size_t base = size_t(rs.gslot) * p.N;
            std::memcpy(copy_y.data() + base, f.bufs.y.data() + size_t(s) * p.N,
                        size_t(p.N) * 4u);
            t.y = copy_y.data() + base;
            if (copy_bytes)
                *copy_bytes += u64(d204::kRec) + u64(d243::kD5Rec) +
                               u64(p.N) * 4u;
        } else {
            const d244::GErr gv = R.lj(rank).table()->validate(*fcp);
            const d244::GErr gvm = R.lj(rank).table()->validate(*mcp);
            const d244::GErr gvd = R.lj(rank).table()->validate(*dcp);
            const d244::GErr gv5 = R.d5(wi, rank).validate(*d5cp);
            if (gv != d244::GErr::Ok || gvm != d244::GErr::Ok ||
                gvd != d244::GErr::Ok || gv5 != d244::GErr::Ok)
                return {Err::LeaseInvalid, (s << 8) | u32(gv5)};
            c.meta_fields += 4u;
            const u8* hr = rs.table_ptr;
            const u8* dr = ds.ptr;
            if (!hr || !dr) return {Err::Shape, (s << 8) | 6u};
            d204::Hdr hh{};
            if (!d204::full_scan(hr, &hh) || hh.digest != rs.digest ||
                hh.rank != rank)
                return {Err::StaleGen, (s << 8) | 7u};
            c.digest_rows += 2u; c.digest_bytes += d204::kRec + d243::kD5Rec;
            if (d185::fnv64(dr, d243::kD5Rec) != ds.digest)
                return {Err::StaleGen, (s << 8) | 8u};
            t.rec_ptr = hr;
            // Consumer lease pin: one table lease on the row's expert slot and
            // one D5 lease on the flight's slot, held through dispatch+tail.
            d254::LeaseHandle th;
            const d244::GErr ae = th.acquire(*R.lj(rank).table(), rank,
                                             u32(f.hb.block_ord), rs.expert);
            if (ae != d244::GErr::Ok)
                return {Err::LeaseInvalid, (s << 8) | 9u};
            d254::Lease5Handle dh;
            const d244::GErr ae5 = dh.acquire(R.d5(wi, rank), s);
            if (ae5 != d244::GErr::Ok)
                return {Err::LeaseInvalid, (s << 8) | 10u};
            if (th.validate() != d244::GErr::Ok ||
                dh.validate() != d244::GErr::Ok)
                return {Err::LeaseInvalid, (s << 8) | 11u};
            if (pin_dst) {
                pin_dst->tab_cp.push_back(th.get());
                pin_dst->d5_cp.push_back(dh.get());
                pin_dst->pin_wi.push_back(u32(wi));
                pin_dst->pin_r.push_back(rank);
                pin_dst->pin_s.push_back(s);
                pin_dst->tab_h.push_back(std::move(th));
                pin_dst->d5_h.push_back(std::move(dh));
            }
            c.pin_acq += 2u;
            t.y = f.bufs.y.data() + size_t(s) * p.N;
        }
        c.asc_words += 224u;
        if (rs.gslot >= tags.size()) return {Err::RouteMismatch, rs.gslot};
        if (seen[rs.gslot]) return {Err::RouteMismatch, (1u << 24) | rs.gslot};
        seen[rs.gslot] = 1;
        const Status ts = tag_check_gslot(p, key, t, rs.gslot);
        if (!ts.ok()) return ts;
        tags[rs.gslot] = t;
    }
    return {};
}

inline Status pins_validate(d273::Runner& R, Wire& w, Checks& c) {
    if (!w.pins) return {};
    if (w.tab_cp.size() != w.d5_cp.size() || w.tab_cp.size() != w.tab_h.size() ||
        w.d5_cp.size() != w.d5_h.size())
        return {Err::LeaseInvalid, 1u};
    for (size_t i = 0; i < w.tab_cp.size(); ++i) {
        const d244::GErr a = R.lj(w.pin_r[i]).table()->validate(w.tab_cp[i]);
        const d244::GErr b = R.d5(w.pin_wi[i], w.pin_r[i]).validate(w.d5_cp[i]);
        if (a != d244::GErr::Ok || b != d244::GErr::Ok)
            return {Err::LeaseInvalid, u32(i)};
        c.meta_fields += 2u;
    }
    return {};
}

inline Status pins_release(d273::Runner& R, Wire& w, Checks& c) {
    if (!w.pins) return {};
    for (size_t i = 0; i < w.tab_h.size(); ++i) {
        if (!w.tab_h[i].active()) return {Err::LeaseInvalid, u32(i)};
        const d244::GErr a = w.tab_h[i].release();
        if (a != d244::GErr::Ok) return {Err::LeaseInvalid, u32(i)};
        ++c.pin_rel;
    }
    for (size_t i = 0; i < w.d5_h.size(); ++i) {
        if (!w.d5_h[i].active()) return {Err::LeaseInvalid, u32(i)};
        const d244::GErr a = w.d5_h[i].release();
        if (a != d244::GErr::Ok) return {Err::LeaseInvalid, u32(i)};
        ++c.pin_rel;
    }
    w.tab_h.clear(); w.d5_h.clear();
    (void)R;
    return {};
}

} // namespace d295
