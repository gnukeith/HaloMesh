#pragma once
// D254: wire D244 generation leases into the actual D185/D204 dispatch join
// and the D207 D5 loader. Host-only C++20; no frozen input is modified.
// d204::Join only reads the d185::Table, so the const table from
// d244::GuardedTable is passed through without exposing mutation; all table
// writes go through d244::LeaseTx.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "d244_lease.hpp"
#include "d204_join.hpp"
#include "d207_d5_loader.hpp"

namespace d254 {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using d244::GErr;

// Movable RAII lease handle: move transfers the single active lease, source
// becomes inactive; destructor releases exactly once. release() is explicit
// and rejects double/moved-from release with LeaseInvalid.
class LeaseHandle {
public:
    LeaseHandle() = default;
    LeaseHandle(d244::GuardedTable& gt, const d244::Lease& l) : gt_(&gt), lease_(l) {}
    LeaseHandle(const LeaseHandle&) = delete;
    LeaseHandle& operator=(const LeaseHandle&) = delete;
    LeaseHandle(LeaseHandle&& o) noexcept : gt_(o.gt_), lease_(o.lease_) {
        o.gt_ = nullptr;
        o.lease_ = d244::Lease{};
    }
    LeaseHandle& operator=(LeaseHandle&& o) noexcept {
        if (this != &o) {
            release_quiet();
            gt_ = o.gt_;
            lease_ = o.lease_;
            o.gt_ = nullptr;
            o.lease_ = d244::Lease{};
        }
        return *this;
    }
    ~LeaseHandle() { release_quiet(); }

    GErr acquire(d244::GuardedTable& gt, u32 rank, u32 bi, u32 expert) {
        release_quiet();
        d244::Lease l;
        const GErr e = gt.acquire(rank, bi, expert, l);
        if (e == GErr::Ok) {
            gt_ = &gt;
            lease_ = l;
        }
        return e;
    }
    GErr release() {
        if (!lease_.active || !gt_) {
            gt_ = nullptr;
            lease_ = d244::Lease{};
            return GErr::LeaseInvalid;
        }
        d244::GuardedTable* gt = gt_;
        const GErr e = gt->release(lease_);
        gt_ = nullptr;
        lease_ = d244::Lease{};
        return e;
    }
    GErr validate() const {
        if (!gt_ || !lease_.active) return GErr::LeaseInvalid;
        return gt_->validate(lease_);
    }
    bool active() const noexcept { return lease_.active && gt_ != nullptr; }
    const d244::Lease& get() const noexcept { return lease_; }

private:
    void release_quiet() noexcept {
        if (gt_ && lease_.active) (void)gt_->release(lease_);
        gt_ = nullptr;
        lease_ = d244::Lease{};
    }
    d244::GuardedTable* gt_ = nullptr;
    d244::Lease lease_{};
};

// Lease-aware D204 checked dispatch join. Acquires one deduplicated table lease
// per owned expert slot before bind_window reads the table, verifies each row
// stamp against its lease, keeps leases through begin/launch, and releases on
// every drain path (success, cancel, error) or destruction.
class LeasedJoin {
public:
    LeasedJoin() = default;
    LeasedJoin(const LeasedJoin&) = delete;
    LeasedJoin& operator=(const LeasedJoin&) = delete;
    LeasedJoin(LeasedJoin&& o) noexcept
        : gt_(o.gt_), rank_(o.rank_), join_(std::move(o.join_)),
          leases_(std::move(o.leases_)) {
        o.gt_ = nullptr;
        o.rank_ = 0;
        o.leases_.clear();
    }
    LeasedJoin& operator=(LeasedJoin&& o) noexcept {
        if (this != &o) {
            release_leases();
            gt_ = o.gt_;
            rank_ = o.rank_;
            join_ = std::move(o.join_);
            leases_ = std::move(o.leases_);
            o.gt_ = nullptr;
            o.rank_ = 0;
            o.leases_.clear();
        }
        return *this;
    }
    ~LeasedJoin() { release_leases(); }

    d204::JStatus open(const d204::Join::Cfg& in, d244::GuardedTable& gt) {
        release_leases();
        if (gt.table().ranks == 0) return {d204::JErr::BadArg, 1u};
        auto j = std::make_unique<d204::Join>();
        d204::Join::Cfg cfg = in;
        cfg.table = const_cast<d185::Table*>(&gt.table());  // Join is read-only on Table
        const d204::JStatus st = j->open(cfg);
        if (!st.ok()) return st;
        gt_ = &gt;
        rank_ = cfg.rank;
        join_ = std::move(j);
        return {};
    }

    d204::JStatus bind_window(const d187::WindowPlan& w, u32 block_id,
                              d204::WindowBinding& out) {
        out = d204::WindowBinding{};
        if (!gt_ || !join_) return {d204::JErr::BadArg, 2u};
        const int bio = gt_->table().block_ord(block_id);
        if (bio < 0) return {d204::JErr::BadArg, 3u};
        const u32 bi = u32(bio);
        release_leases();
        std::vector<u64> keys;
        for (const d187::ExpertRun& er : w.experts) {
            if (er.rank != rank_) continue;
            if (gt_->table().owner(er.expert) != rank_)
                return {d204::JErr::Rank, er.expert};
            const u64 k = d244::slot_key(rank_, bi, er.expert);
            if (std::find(keys.begin(), keys.end(), k) != keys.end()) continue;
            keys.push_back(k);
            d244::Lease l;
            const GErr ge = gt_->acquire(rank_, bi, er.expert, l);
            if (ge != GErr::Ok) {
                release_leases();
                if (ge == GErr::Unpublished)
                    return {d204::JErr::Unpublished, er.expert};
                if (ge == GErr::Busy) return {d204::JErr::Capacity, er.expert};
                return {d204::JErr::Planner, er.expert};
            }
            leases_.emplace_back(*gt_, l);
        }
        const d204::JStatus st = join_->bind_window(w, block_id, out);
        if (!st.ok()) {
            release_leases();
            return st;
        }
        for (u32 s = 0; s < out.rows; ++s) {
            const d204::RowStamp& rs = out.st[s];
            const LeaseHandle* h = find_lease(rs.expert);
            if (!h || !h->active()) {
                release_leases();
                return {d204::JErr::StalePublication, s};
            }
            const d244::Lease& l = h->get();
            if (l.gen != rs.gen || l.ptr != rs.table_ptr || l.digest != rs.digest) {
                release_leases();
                return {d204::JErr::StalePublication, (1u << 24) | s};
            }
        }
        return {};
    }

    d204::JStatus begin_step(const d204::WindowBinding& b, const d187::WindowPlan& w,
                             d204::StepBufs& bufs, hm_w2p::Launch& L,
                             d204::CheckStats* pre = nullptr) {
        if (!gt_ || !join_) return {d204::JErr::BadArg, 4u};
        for (const LeaseHandle& h : leases_) {
            if (h.validate() != GErr::Ok) {
                release_leases();
                return {d204::JErr::StalePublication, 0x100u};
            }
        }
        const d204::JStatus st = join_->begin_step(b, w, bufs, L, pre);
        if (!st.ok()) release_leases();
        return st;
    }

    d204::DrainResult drain_step(u32 epoch, u32 stream_err,
                                 const d204::WindowBinding& b,
                                 const d187::WindowPlan& w,
                                 d204::CheckStats* post = nullptr) {
        d204::DrainResult d{};
        if (!join_) {
            d.post = {d204::JErr::BadArg, 5u};
            release_leases();
            return d;
        }
        d = join_->drain_step(epoch, stream_err, b, w, post);
        release_leases();
        return d;
    }

    hm_w2p::Status cancel(u32 epoch) {
        if (!join_) return hm_w2p::Status{hm_w2p::Code::State, 1u};
        return join_->cancel(epoch);
    }

    d244::GErr release_leases() noexcept {
        GErr first = GErr::Ok;
        for (LeaseHandle& h : leases_) {
            if (!h.active()) continue;
            const GErr e = h.release();
            if (e != GErr::Ok && first == GErr::Ok) first = e;
        }
        leases_.clear();
        return first;
    }

    const LeaseHandle* find_lease(u32 expert) const noexcept {
        for (const LeaseHandle& h : leases_) {
            if (h.active() && h.get().expert == expert) return &h;
        }
        return nullptr;
    }
    d204::Join& join() noexcept { return *join_; }
    const d204::Join& join() const noexcept { return *join_; }
    d244::GuardedTable* table() const noexcept { return gt_; }
    u32 rank() const noexcept { return rank_; }
    std::size_t lease_count() const noexcept { return leases_.size(); }
    bool has_join() const noexcept { return join_ != nullptr; }

private:
    d244::GuardedTable* gt_ = nullptr;
    u32 rank_ = 0;
    std::unique_ptr<d204::Join> join_;
    std::vector<LeaseHandle> leases_;
};

// ---- D207 D5 single-copy loader with generation leases ---------------------
struct Lease5 {
    u64 id = 0, slot = 0, gen = 0, digest = 0;
    const u8* ptr = nullptr;
    u32 expert = 0;
    bool active = false;
};

class LeasedD5;

class Lease5Handle {
public:
    Lease5Handle() = default;
    Lease5Handle(LeasedD5& d5, const Lease5& l);
    Lease5Handle(const Lease5Handle&) = delete;
    Lease5Handle& operator=(const Lease5Handle&) = delete;
    Lease5Handle(Lease5Handle&& o) noexcept;
    Lease5Handle& operator=(Lease5Handle&& o) noexcept;
    ~Lease5Handle();

    GErr acquire(LeasedD5& d5, u32 slot);
    GErr release();
    GErr validate() const;
    bool active() const noexcept { return lease_.active && d5_ != nullptr; }
    const Lease5& get() const noexcept { return lease_; }

private:
    void release_quiet() noexcept;
    LeasedD5* d5_ = nullptr;
    Lease5 lease_{};
};

class LeasedD5 {
public:
    struct LoadResult {
        GErr g = GErr::Ok;
        d207::Err d = d207::Err::Ok;
        bool ok() const noexcept { return g == GErr::Ok && d == d207::Err::Ok; }
    };

    LeasedD5() = default;
    LeasedD5(const LeasedD5&) = delete;
    LeasedD5& operator=(const LeasedD5&) = delete;

    d207::Err bind(const hml5::Loader& L, d207::LayerKey key, u32 rank,
                   u32 capacity, u8* arena, u64 arena_bytes,
                   d207::Allocator* alloc = nullptr, std::string* err = nullptr) {
        if (active_count_ != 0) return d207::Err::BadState;
        return loader_.bind(L, key, rank, capacity, arena, arena_bytes, alloc, err);
    }

    LoadResult load(const hml5::Loader& L, u32 slot, u32 expert, d207::Reader& rd,
                    d207::Stats* st = nullptr, std::string* err = nullptr) {
        if (has_ref(slot)) return {GErr::Busy, d207::Err::Slot};
        const d207::Err e = loader_.load(L, slot, expert, rd, st, err);
        return {GErr::Ok, e};
    }

    GErr zeroize(u32 slot) {
        if (!loader_.bound()) return GErr::TxErr;
        if (slot >= loader_.capacity()) return GErr::BadArg;
        if (has_ref(slot)) return GErr::Busy;
        const d207::Err e = loader_.zeroize(slot);
        return e == d207::Err::Ok ? GErr::Ok : GErr::TxErr;
    }

    GErr acquire(u32 slot, Lease5& out) {
        out = Lease5{};
        const d207::Slot* sl = loader_.slot(slot);
        if (!sl || sl->state != d207::SlotState::Published) return GErr::Unpublished;
        const u8* ptr = loader_.record(slot);
        if (!ptr) return GErr::Unpublished;
        const u32 n = ref_count(slot);
        if (n == 0xffffffffu) return GErr::Busy;
        if (n == 0) refs_.push_back(Ref{slot, 1u});
        else for (Ref& r : refs_) if (r.slot == slot) { ++r.n; break; }
        const u64 id = ++seq_;
        out.id = id; out.slot = slot; out.gen = sl->gen; out.digest = sl->digest;
        out.ptr = ptr; out.expert = sl->expert; out.active = true;
        leases_.push_back(out);
        ++active_count_;
        return GErr::Ok;
    }

    GErr validate(const Lease5& l) const {
        if (!l.active || l.id == 0) return GErr::LeaseInvalid;
        const Lease5* rec = find(l.id);
        if (!rec) return GErr::LeaseInvalid;
        if (rec->slot != l.slot || rec->gen != l.gen || rec->ptr != l.ptr ||
            rec->digest != l.digest || rec->expert != l.expert)
            return GErr::StaleLease;
        const d207::Slot* sl = loader_.slot(l.slot);
        if (!sl) return GErr::StaleLease;
        if (sl->state != d207::SlotState::Published) return GErr::Unpublished;
        if (sl->gen != l.gen || sl->digest != l.digest ||
            sl->expert != l.expert)
            return GErr::StaleLease;
        if (loader_.record(l.slot) != l.ptr) return GErr::StaleLease;
        if (ref_count(l.slot) == 0) return GErr::LeaseInvalid;
        return GErr::Ok;
    }

    GErr release(Lease5& l) {
        if (!l.active || l.id == 0) {
            l = Lease5{};
            return GErr::LeaseInvalid;
        }
        Lease5* rec = find_mut(l.id);
        if (!rec) {
            l = Lease5{};
            return GErr::LeaseInvalid;
        }
        const u32 slot = u32(rec->slot);
        rec->active = false;
        bool removed = false;
        for (std::size_t i = 0; i < refs_.size(); ++i) {
            if (refs_[i].slot != slot) continue;
            if (refs_[i].n == 0) break;
            --refs_[i].n;
            if (refs_[i].n == 0) refs_.erase(refs_.begin() + std::ptrdiff_t(i));
            removed = true;
            break;
        }
        if (!removed) {
            l = Lease5{};
            return GErr::LeaseInvalid;
        }
        if (active_count_ != 0) --active_count_;
        l = Lease5{};
        return GErr::Ok;
    }

    u32 active_leases() const noexcept { return active_count_; }
    u32 refs(u32 slot) const noexcept { return ref_count(slot); }
    const d207::Loader& loader() const noexcept { return loader_; }
    d207::Loader& loader() noexcept { return loader_; }
    const u8* record(u32 slot) const noexcept { return loader_.record(slot); }
    const d207::Slot* slot(u32 s) const noexcept { return loader_.slot(s); }
    u64 publish_count() const noexcept { return loader_.publish_count(); }

private:
    friend class Lease5Handle;
    struct Ref { u32 slot; u32 n; };
    const Lease5* find(u64 id) const noexcept {
        for (const Lease5& l : leases_) if (l.id == id && l.active) return &l;
        return nullptr;
    }
    Lease5* find_mut(u64 id) noexcept {
        for (Lease5& l : leases_) if (l.id == id && l.active) return &l;
        return nullptr;
    }
    u32 ref_count(u32 slot) const noexcept {
        for (const Ref& r : refs_) if (r.slot == slot) return r.n;
        return 0;
    }
    bool has_ref(u32 slot) const noexcept { return ref_count(slot) != 0; }

    d207::Loader loader_;
    u64 seq_ = 0;
    u32 active_count_ = 0;
    std::vector<Ref> refs_;
    std::vector<Lease5> leases_;
};

inline Lease5Handle::Lease5Handle(LeasedD5& d5, const Lease5& l)
    : d5_(&d5), lease_(l) {}
inline Lease5Handle::Lease5Handle(Lease5Handle&& o) noexcept
    : d5_(o.d5_), lease_(o.lease_) {
    o.d5_ = nullptr;
    o.lease_ = Lease5{};
}
inline Lease5Handle& Lease5Handle::operator=(Lease5Handle&& o) noexcept {
    if (this != &o) {
        release_quiet();
        d5_ = o.d5_;
        lease_ = o.lease_;
        o.d5_ = nullptr;
        o.lease_ = Lease5{};
    }
    return *this;
}
inline Lease5Handle::~Lease5Handle() { release_quiet(); }
inline GErr Lease5Handle::acquire(LeasedD5& d5, u32 slot) {
    release_quiet();
    Lease5 l;
    const GErr e = d5.acquire(slot, l);
    if (e == GErr::Ok) {
        d5_ = &d5;
        lease_ = l;
    }
    return e;
}
inline GErr Lease5Handle::release() {
    if (!lease_.active || !d5_) {
        d5_ = nullptr;
        lease_ = Lease5{};
        return GErr::LeaseInvalid;
    }
    LeasedD5* d5 = d5_;
    const GErr e = d5->release(lease_);
    d5_ = nullptr;
    lease_ = Lease5{};
    return e;
}
inline GErr Lease5Handle::validate() const {
    if (!d5_ || !lease_.active) return GErr::LeaseInvalid;
    return d5_->validate(lease_);
}
inline void Lease5Handle::release_quiet() noexcept {
    if (d5_ && lease_.active) (void)d5_->release(lease_);
    d5_ = nullptr;
    lease_ = Lease5{};
}

}  // namespace d254
