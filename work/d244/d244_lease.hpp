#pragma once
// D244: minimal enforced reader-lease wrapper around the actual D185 Table/Tx.
// A reader acquires a lease pinning (rank, block_ord, expert, gen, pointer,
// digest). Publication (commit) and rollback of a committed transaction are
// rejected while any lease on an affected slot is active. Staging/record
// building is unchanged; finalization frees only generations whose readers
// were already excluded by the commit guard.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "d185_bridge.hpp"

namespace d244 {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

enum class GErr : uint32_t {
    Ok = 0,
    BadArg,
    Busy,
    LeaseInvalid,
    StaleLease,
    Unpublished,
    TxErr,
};

inline const char* gerr_name(GErr e) noexcept {
    switch (e) {
        case GErr::Ok: return "ok";
        case GErr::BadArg: return "bad_arg";
        case GErr::Busy: return "busy";
        case GErr::LeaseInvalid: return "lease_invalid";
        case GErr::StaleLease: return "stale_lease";
        case GErr::Unpublished: return "unpublished";
        case GErr::TxErr: return "tx_err";
    }
    return "?";
}

inline u64 slot_key(u32 rank, u32 bi, u32 expert) noexcept {
    return (u64(rank) << 48) | (u64(bi) << 32) | u64(expert);
}

struct Lease {
    u64 key = 0, id = 0, gen = 0, digest = 0;
    const u8* ptr = nullptr;
    u32 rank = 0, bi = 0, expert = 0;
    bool active = false;
};

class GuardedTable {
public:
    d185::Err init(u32 ranks, u32 experts, std::vector<u32> blocks, std::string& err) {
        if (inited_ || active_count_ != 0) { err = "already_initialized_or_leased"; return d185::Err::BadState; }
        const d185::Err e = t_.init(ranks, experts, std::move(blocks), err);
        if (e == d185::Err::Ok) inited_ = true;
        return e;
    }
    const d185::Table& table() const noexcept { return t_; }

    u32 active_leases() const noexcept { return active_count_; }
    u32 refs(u64 key) const noexcept {
        for (const Ref& r : refs_) if (r.key == key) return r.n;
        return 0;
    }

    GErr acquire(u32 rank, u32 bi, u32 expert, Lease& out) {
        out = Lease{};
        if (!inited_) return GErr::BadArg;
        const d185::Slot* sl = t_.slot(rank, bi, expert);
        if (!sl || !sl->published || !sl->rec.p || sl->rec.n == 0) return GErr::Unpublished;
        const u64 k = slot_key(rank, bi, expert);
        u32 n = 0;
        for (const Ref& r : refs_) if (r.key == k) n = r.n;
        if (n == 0xffffffffu) return GErr::Busy;
        bool found = false;
        for (Ref& r : refs_) if (r.key == k) { ++r.n; found = true; break; }
        if (!found) refs_.push_back(Ref{k, 1u});
        const u64 id = ++seq_;
        out.key = k; out.id = id; out.gen = sl->gen; out.digest = d185::get64(sl->rec.p, 64);
        out.ptr = sl->rec.p; out.rank = rank; out.bi = bi; out.expert = expert;
        out.active = true;
        leases_.push_back(out);
        ++active_count_;
        return GErr::Ok;
    }

    GErr validate(const Lease& l) const {
        if (!l.active || l.id == 0) return GErr::LeaseInvalid;
        const Lease* rec = find(l.id);
        if (!rec)
            return GErr::LeaseInvalid;
        if (rec->key != l.key || rec->gen != l.gen || rec->ptr != l.ptr ||
            rec->digest != l.digest || rec->expert != l.expert)
            return GErr::StaleLease;
        const d185::Slot* sl = t_.slot(l.rank, l.bi, l.expert);
        if (!sl) return GErr::StaleLease;
        if (!sl->published || !sl->rec.p) return GErr::Unpublished;
        if (sl->gen != l.gen || sl->rec.p != l.ptr) return GErr::StaleLease;
        if (d185::get64(sl->rec.p, 64) != l.digest) return GErr::StaleLease;
        return GErr::Ok;
    }

    GErr release(Lease& l) {
        if (!l.active || l.id == 0) { l = Lease{}; return GErr::LeaseInvalid; }
        Lease* rec = find_mut(l.id);
        if (!rec) { l = Lease{}; return GErr::LeaseInvalid; }
        const u64 k = rec->key;
        rec->active = false;
        bool removed = false;
        for (std::size_t i = 0; i < refs_.size(); ++i) {
            if (refs_[i].key != k) continue;
            if (refs_[i].n == 0) break;
            --refs_[i].n;
            if (refs_[i].n == 0) { refs_.erase(refs_.begin() + std::ptrdiff_t(i)); }
            removed = true;
            break;
        }
        if (!removed) { l = Lease{}; return GErr::LeaseInvalid; }
        if (active_count_ != 0) --active_count_;
        l = Lease{};
        return GErr::Ok;
    }

    bool any_lease(const std::vector<u64>& keys) const noexcept {
        for (u64 k : keys)
            for (const Ref& r : refs_) if (r.key == k && r.n != 0) return true;
        return false;
    }

private:
    friend class LeaseTx;
    struct Ref { u64 key; u32 n; };
    const Lease* find(u64 id) const noexcept {
        for (const Lease& l : leases_) if (l.id == id && l.active) return &l;
        return nullptr;
    }
    Lease* find_mut(u64 id) noexcept {
        for (Lease& l : leases_) if (l.id == id && l.active) return &l;
        return nullptr;
    }
    d185::Table& table_mut_() noexcept { return t_; }

    d185::Table t_;
    bool inited_ = false;
    u64 seq_ = 0;
    u32 active_count_ = 0;
    std::vector<Ref> refs_;
    std::vector<Lease> leases_;
};

class LeaseTx {
public:
    explicit LeaseTx(GuardedTable& gt) : gt_(&gt) {}
    LeaseTx(const LeaseTx&) = delete;
    LeaseTx& operator=(const LeaseTx&) = delete;
    ~LeaseTx() {
        if (tx_ && tx_->state() == d185::Tx::Committed && gt_->any_lease(keys_))
            tx_->finalize();
    }

    d185::Err stage(const hml5::Loader& L, const d185::ExpertPair& p,
                    const d185::ChunkCfg& cfg, d185::Hooks& hk,
                    d185::Stats* st = nullptr, std::string* err = nullptr) {
        if (!tx_) tx_ = std::make_unique<d185::Tx>(gt_->table_mut_());
        const d185::Err e = tx_->stage_expert(L, p, cfg, hk, st, err);
        if (e == d185::Err::Ok) {
            const int bio = gt_->table().block_ord(p.block);
            if (bio < 0) return d185::Err::BadArg;
            const u64 k = slot_key(p.rank, u32(bio), p.expert);
            bool have = false;
            for (u64 x : keys_) if (x == k) have = true;
            if (!have) keys_.push_back(k);
        }
        return e;
    }

    d185::Tx::State state() const noexcept { return tx_ ? tx_->state() : d185::Tx::Empty; }

    GErr commit() {
        if (!tx_ || tx_->state() != d185::Tx::Staged) return GErr::TxErr;
        if (gt_->any_lease(keys_)) return GErr::Busy;
        return tx_->commit() == d185::Err::Ok ? GErr::Ok : GErr::TxErr;
    }

    GErr rollback() {
        if (!tx_) return GErr::Ok;
        if (tx_->state() == d185::Tx::Committed && gt_->any_lease(keys_)) return GErr::Busy;
        tx_->rollback();
        return GErr::Ok;
    }

    GErr finalize() {
        if (!tx_ || tx_->state() != d185::Tx::Committed) return GErr::TxErr;
        tx_->finalize();
        return GErr::Ok;
    }

private:
    GuardedTable* gt_;
    std::unique_ptr<d185::Tx> tx_;
    std::vector<u64> keys_;
};

}  // namespace d244
