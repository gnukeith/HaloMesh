// CPU-only contract tests for a stock ROCm 7.2 direct-HSA AQL ring.
//
// This file links no HSA or HIP library and never touches a device. It uses
// the installed public headers for ABI/enum values, then drives a deterministic
// model of the packet processor. Model checks cite the documented contract in
// /usr/include/hsa/hsa.h and /usr/include/hsa/hsa_ext_amd.h. All loops have
// explicit tick budgets so a missing peer fails in bounded simulated time.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include "../src/pipeline.hpp"
#include "../src/runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <type_traits>
#include <vector>

namespace {

int checks = 0;
int failures = 0;
#define CHECK(cond)                                                                                \
    do {                                                                                           \
        ++checks;                                                                                  \
        if (!(cond)) {                                                                             \
            ++failures;                                                                            \
            std::fprintf(stderr, "%s:%d CHECK failed: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                                          \
    } while (false)
#define REQ(cond)                                                                                  \
    do {                                                                                           \
        ++checks;                                                                                  \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d REQ failed: %s\n", __FILE__, __LINE__, #cond);             \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

// ---------------------------------------------------------------------------
// 1. Header ABI and documented constants
// ---------------------------------------------------------------------------
static_assert(sizeof(hsa_queue_t) == 40);
static_assert(offsetof(hsa_queue_t, type) == 0);
static_assert(offsetof(hsa_queue_t, features) == 4);
static_assert(offsetof(hsa_queue_t, base_address) == 8);
static_assert(offsetof(hsa_queue_t, doorbell_signal) == 16);
static_assert(offsetof(hsa_queue_t, size) == 24);
static_assert(offsetof(hsa_queue_t, reserved1) == 28);
static_assert(offsetof(hsa_queue_t, id) == 32);
static_assert(sizeof(hsa_kernel_dispatch_packet_t) == 64);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, header) == 0);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, setup) == 2);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, full_header) == 0);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_x) == 4);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, grid_size_x) == 12);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, private_segment_size) == 24);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, group_segment_size) == 28);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, kernel_object) == 32);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, kernarg_address) == 40);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, completion_signal) == 56);
static_assert(sizeof(hsa_amd_vendor_packet_header_t) == 4);
static_assert(sizeof(hsa_amd_barrier_value_packet_t) == 64);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, header) == 0);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, reserved0) == 4);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, signal) == 8);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, value) == 16);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, mask) == 24);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, cond) == 32);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, reserved1) == 36);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, reserved2) == 40);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, reserved3) == 48);
static_assert(offsetof(hsa_amd_barrier_value_packet_t, completion_signal) == 56);
static_assert(offsetof(hsa_amd_vendor_packet_header_t, header) == 0);
static_assert(offsetof(hsa_amd_vendor_packet_header_t, AmdFormat) == 2);
static_assert(offsetof(hsa_amd_vendor_packet_header_t, reserved) == 3);

static_assert(HSA_PACKET_TYPE_VENDOR_SPECIFIC == 0);
static_assert(HSA_PACKET_TYPE_INVALID == 1);
static_assert(HSA_PACKET_TYPE_KERNEL_DISPATCH == 2);
static_assert(HSA_PACKET_TYPE_BARRIER_AND == 3);
static_assert(HSA_PACKET_TYPE_AGENT_DISPATCH == 4);
static_assert(HSA_PACKET_TYPE_BARRIER_OR == 5);
static_assert(HSA_AMD_PACKET_TYPE_BARRIER_VALUE == 2);
static_assert(HSA_QUEUE_TYPE_MULTI == 0);
static_assert(HSA_QUEUE_TYPE_SINGLE == 1);
static_assert(HSA_QUEUE_TYPE_COOPERATIVE == 2);
static_assert(HSA_QUEUE_FEATURE_KERNEL_DISPATCH == 1);
static_assert(HSA_PACKET_HEADER_TYPE == 0);
static_assert(HSA_PACKET_HEADER_BARRIER == 8);
static_assert(HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE == 9);
static_assert(HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE == 11);
static_assert(HSA_PACKET_HEADER_WIDTH_TYPE == 8);
static_assert(HSA_PACKET_HEADER_WIDTH_BARRIER == 1);
static_assert(HSA_PACKET_HEADER_WIDTH_SCACQUIRE_FENCE_SCOPE == 2);
static_assert(HSA_PACKET_HEADER_WIDTH_SCRELEASE_FENCE_SCOPE == 2);
static_assert(HSA_FENCE_SCOPE_NONE == 0);
static_assert(HSA_FENCE_SCOPE_AGENT == 1);
static_assert(HSA_FENCE_SCOPE_SYSTEM == 2);
static_assert(HSA_SIGNAL_CONDITION_EQ == 0);
static_assert(HSA_SIGNAL_CONDITION_NE == 1);
static_assert(HSA_SIGNAL_CONDITION_LT == 2);
static_assert(HSA_SIGNAL_CONDITION_GTE == 3);
static_assert(HSA_WAIT_STATE_BLOCKED == 0);
static_assert(HSA_WAIT_STATE_ACTIVE == 1);
static_assert(HSA_AMD_QUEUE_PRIORITY_LOW == 0);
static_assert(HSA_AMD_QUEUE_PRIORITY_NORMAL == 1);
static_assert(HSA_AMD_QUEUE_PRIORITY_HIGH == 2);
// Large model: hsa_signal_value_t is signed int64_t (hsa.h:1377-1381).
static_assert(std::is_signed_v<hsa_signal_value_t>);
static_assert(sizeof(hsa_signal_value_t) == 8);

constexpr uint16_t pack_header(unsigned type, bool barrier, unsigned acquire_scope,
                               unsigned release_scope) {
    return uint16_t((type & 0xffu) | ((barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER) |
                    ((acquire_scope & 3u) << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                    ((release_scope & 3u) << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}
constexpr unsigned header_type(uint16_t h) { return h & 0xffu; }
constexpr bool header_barrier(uint16_t h) { return (h >> HSA_PACKET_HEADER_BARRIER) & 1u; }
constexpr unsigned header_acquire(uint16_t h) {
    return (h >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) & 3u;
}
constexpr unsigned header_release(uint16_t h) {
    return (h >> HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) & 3u;
}

void test_headers() {
    CHECK(header_type(pack_header(2, true, 1, 2)) == 2);
    CHECK(header_barrier(pack_header(2, true, 1, 2)));
    CHECK(!header_barrier(pack_header(2, false, 1, 2)));
    CHECK(header_acquire(pack_header(2, false, HSA_FENCE_SCOPE_AGENT,
                                      HSA_FENCE_SCOPE_SYSTEM)) == HSA_FENCE_SCOPE_AGENT);
    CHECK(header_release(pack_header(2, false, HSA_FENCE_SCOPE_AGENT,
                                       HSA_FENCE_SCOPE_SYSTEM)) == HSA_FENCE_SCOPE_SYSTEM);
    for (unsigned t = 0; t <= 5; ++t)
        for (bool b : {false, true})
            for (unsigned a = 0; a <= 2; ++a)
                for (unsigned r = 0; r <= 2; ++r) {
                    auto h = pack_header(t, b, a, r);
                    CHECK(header_type(h) == t && header_barrier(h) == b && header_acquire(h) == a &&
                          header_release(h) == r);
                }

    hsa_kernel_dispatch_packet_t d{};
    d.header = pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, true, HSA_FENCE_SCOPE_SYSTEM,
                           HSA_FENCE_SCOPE_SYSTEM);
    d.setup = 1;
    d.workgroup_size_x = 256;
    d.workgroup_size_y = 1;
    d.workgroup_size_z = 1;
    d.grid_size_x = 640;
    d.grid_size_y = 1;
    d.grid_size_z = 1;
    d.group_segment_size = 8224;
    d.kernel_object = 0x123456789abcdef0ull;
    d.completion_signal.handle = 0x44;
    alignas(64) uint8_t bytes[64];
    std::memcpy(bytes, &d, sizeof(d));
    uint16_t hdr = 0, setup = 0, wg[3]{}, rs0 = 0;
    uint32_t grid[3]{};
    uint64_t obj = 0, comp = 0;
    std::memcpy(&hdr, bytes + 0, 2);
    std::memcpy(&setup, bytes + 2, 2);
    std::memcpy(wg, bytes + 4, 6);
    std::memcpy(&rs0, bytes + 10, 2);
    std::memcpy(grid, bytes + 12, 12);
    std::memcpy(&obj, bytes + 32, 8);
    std::memcpy(&comp, bytes + 56, 8);
    CHECK(hdr == d.header && setup == 1);
    CHECK(wg[0] == 256 && wg[1] == 1 && wg[2] == 1 && rs0 == 0);
    CHECK(grid[0] == 640 && grid[1] == 1 && grid[2] == 1);
    CHECK(obj == d.kernel_object && comp == 0x44);

    hsa_amd_barrier_value_packet_t b{};
    b.header.header = pack_header(HSA_PACKET_TYPE_VENDOR_SPECIFIC, false, HSA_FENCE_SCOPE_AGENT,
                                  HSA_FENCE_SCOPE_SYSTEM);
    b.header.AmdFormat = HSA_AMD_PACKET_TYPE_BARRIER_VALUE;
    b.signal.handle = 0x55;
    b.value = 1;
    b.mask = -1;
    b.cond = HSA_SIGNAL_CONDITION_GTE;
    std::memset(bytes, 0, sizeof(bytes));
    std::memcpy(bytes, &b, sizeof(b));
    uint16_t bh = 0, bf = 0;
    uint32_t br = 0, bcond = 0, r1 = 0;
    uint64_t bsig = 0, r2 = ~0ull, r3 = ~0ull, bcomp = ~0ull;
    hsa_signal_value_t bval = 0, bmask = 0;
    std::memcpy(&bh, bytes + 0, 2);
    std::memcpy(&bf, bytes + 2, 2);
    std::memcpy(&br, bytes + 4, 4);
    std::memcpy(&bsig, bytes + 8, 8);
    std::memcpy(&bval, bytes + 16, 8);
    std::memcpy(&bmask, bytes + 24, 8);
    std::memcpy(&bcond, bytes + 32, 4);
    std::memcpy(&r1, bytes + 36, 4);
    std::memcpy(&r2, bytes + 40, 8);
    std::memcpy(&r3, bytes + 48, 8);
    std::memcpy(&bcomp, bytes + 56, 8);
    CHECK(bh == b.header.header && (bf & 0xff) == HSA_AMD_PACKET_TYPE_BARRIER_VALUE &&
          (bf >> 8) == 0);
    CHECK(br == 0 && bsig == 0x55 && bval == 1 && bmask == -1 &&
          bcond == HSA_SIGNAL_CONDITION_GTE);
    CHECK(r1 == 0 && r2 == 0 && r3 == 0 && bcomp == 0);

    // Packet processor comparison: (signal_value & mask) cond value with
    // signed hsa_signal_value_t operands (hsa_ext_amd.h:168-193).
    auto signed_bits = [](uint64_t u) {
        hsa_signal_value_t v;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    };
    auto satisfies = [&](uint64_t raw, hsa_signal_value_t mask, hsa_signal_value_t value,
                         hsa_signal_condition_t cond) {
        auto masked = static_cast<hsa_signal_value_t>(signed_bits(raw) & mask);
        switch (cond) {
        case HSA_SIGNAL_CONDITION_EQ: return masked == value;
        case HSA_SIGNAL_CONDITION_NE: return masked != value;
        case HSA_SIGNAL_CONDITION_LT: return masked < value;
        case HSA_SIGNAL_CONDITION_GTE: return masked >= value;
        }
        return false;
    };
    constexpr uint64_t kError = ~uint64_t(0);  // HM_RDMA_SIGNAL_ERROR
    constexpr hsa_signal_value_t kAll = -1;
    constexpr hsa_signal_value_t kNoSign = std::numeric_limits<hsa_signal_value_t>::max();
    CHECK(satisfies(1, kAll, 1, HSA_SIGNAL_CONDITION_GTE));
    CHECK(!satisfies(0, kAll, 1, HSA_SIGNAL_CONDITION_GTE));
    CHECK(!satisfies(kError, kAll, 1, HSA_SIGNAL_CONDITION_GTE));  // signed -1 < 1
    CHECK(satisfies(kError, kAll, 0, HSA_SIGNAL_CONDITION_NE));
    CHECK(satisfies(kError, kNoSign, 1, HSA_SIGNAL_CONDITION_GTE));
    CHECK(satisfies(1, kAll, 1, HSA_SIGNAL_CONDITION_EQ));
    CHECK(!satisfies(kError, kAll, 1, HSA_SIGNAL_CONDITION_EQ));
    CHECK(satisfies(kError, kAll, 1, HSA_SIGNAL_CONDITION_LT));
}

// ---------------------------------------------------------------------------
// 2. Deterministic HSA signal, queue ownership and AQL processor model
// ---------------------------------------------------------------------------
struct Packet64 {
    alignas(64) uint8_t b[64]{};
};

struct Signal {
    uint64_t bits = 0;
    bool alive = true;
    bool queue_doorbell = false;
};

struct SignalStore {
    std::map<uint64_t, Signal> table;
    uint64_t next = 0x100;
    hsa_signal_value_t value(hsa_signal_t s) const {
        REQ(s.handle != 0 && table.count(s.handle) && table.at(s.handle).alive);
        hsa_signal_value_t v;
        const uint64_t bits = table.at(s.handle).bits;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    uint64_t raw(hsa_signal_t s) const {
        REQ(s.handle != 0 && table.count(s.handle) && table.at(s.handle).alive);
        return table.at(s.handle).bits;
    }
    hsa_signal_t create(int64_t initial) {
        hsa_signal_t s{next++};
        Signal sig;
        std::memcpy(&sig.bits, &initial, sizeof(initial));
        table.emplace(s.handle, sig);
        return s;
    }
    void mark_doorbell(hsa_signal_t s) {
        REQ(table.count(s.handle));
        table.at(s.handle).queue_doorbell = true;
    }
    bool store(hsa_signal_t s, uint64_t bits) {
        if (!s.handle || !table.count(s.handle) || !table.at(s.handle).alive) return false;
        table.at(s.handle).bits = bits;
        return true;
    }
    void store_signed(hsa_signal_t s, int64_t v) {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        REQ(store(s, bits));
    }
    bool destroy(hsa_signal_t s) {
        if (!s.handle || !table.count(s.handle) || !table.at(s.handle).alive ||
            table.at(s.handle).queue_doorbell)
            return false;
        table.at(s.handle).alive = false;
        return true;
    }
};

uint16_t slot_header(const Packet64 &s) {
    uint16_t h = 0;
    std::memcpy(&h, s.b, 2);
    return h;
}
void set_slot_invalid(Packet64 &s) {
    std::memset(s.b, 0, sizeof(s.b));
    uint16_t h = pack_header(HSA_PACKET_TYPE_INVALID, false, HSA_FENCE_SCOPE_NONE,
                             HSA_FENCE_SCOPE_NONE);
    std::memcpy(s.b, &h, 2);
}

// read/retire index advances only on completion, which is stricter than a
// hardware packet processor that may advance when a dispatch is read. The
// contract must never overwrite a slot before completion either way.
struct ModelQueue {
    hsa_queue_t pub{};
    hsa_queue_t ownership_snapshot{};
    std::vector<Packet64> slots;
    uint64_t write_index = 0;
    uint64_t dispatch_index = 0;
    uint64_t retire_index = 0;
    bool active = true;
    bool destroyed = false;
    uint32_t features = 0;
    hsa_amd_queue_priority_t priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    bool priority_set = false;
    hsa_signal_t doorbell{};
    uint64_t doorbell_prev = 0;
    bool doorbell_ever_rung = false;
};

struct RunningKernel {
    uint64_t packet_id = 0;
    uint64_t ready_tick = 0;
    uintptr_t kernarg = 0;
    hsa_signal_t completion{};
    unsigned release_scope = 0;
    unsigned acquire_scope = 0;
};

struct KernargRange {
    uintptr_t lo = 0, hi = 0;
    bool frozen = false;
};

struct DeviceModel {
    SignalStore signals;
    uint64_t now = 0;
    uint64_t next_queue_id = 1;
    int queue_create_calls = 0;
    int queue_destroy_calls = 0;
    int kernels_launched = 0;
    int barriers_released = 0;
    int barriers_blocked_ticks = 0;
    int dropped_on_inactivate = 0;
    int frozen_violations = 0;
    int ownership_violations = 0;
    int order_violations = 0;
    std::vector<std::unique_ptr<ModelQueue>> queues;
    std::map<uint64_t, std::deque<RunningKernel>> running_by_queue;
    std::vector<uint8_t> kernarg_memory;
    uintptr_t kernarg_base = 0;
    size_t kernarg_bytes = 0, kernarg_cursor = 0;
    bool kernarg_hsa_allocated = true;
    std::vector<KernargRange> kernargs;

    ModelQueue &create_queue(uint32_t requested, hsa_queue_type32_t type,
                             uint32_t min_size = 1) {
        ++queue_create_calls;
        REQ(requested > 0 && (requested & (requested - 1)) == 0);
        REQ(type == HSA_QUEUE_TYPE_MULTI || type == HSA_QUEUE_TYPE_SINGLE ||
            type == HSA_QUEUE_TYPE_COOPERATIVE);
        auto q = std::make_unique<ModelQueue>();
        uint64_t actual = std::max<uint64_t>(requested, min_size);
        REQ(actual && (actual & (actual - 1)) == 0);
        q->slots.resize(actual);
        q->pub.type = type;
        q->features = HSA_QUEUE_FEATURE_KERNEL_DISPATCH;
        q->pub.features = q->features;
        q->pub.base_address = q->slots.data();
        q->doorbell = signals.create(0);
        signals.mark_doorbell(q->doorbell);
        q->pub.doorbell_signal = q->doorbell;
        q->pub.size = uint32_t(actual);
        q->pub.reserved1 = 0;
        q->pub.id = next_queue_id++;
        q->ownership_snapshot = q->pub;
        for (auto &s : q->slots) set_slot_invalid(s);
        running_by_queue[q->pub.id] = {};
        ModelQueue *out = q.get();
        queues.push_back(std::move(q));
        return *out;
    }

    bool validate_ownership(ModelQueue &q) {
        // The queue structure is read-only and runtime-allocated; the doorbell
        // signal is managed by the runtime and may not be replaced or destroyed
        // by the application (hsa.h:2305-2347).
        const auto &p = q.pub;
        const auto &s = q.ownership_snapshot;
        if (p.type != s.type || p.features != s.features || p.base_address != s.base_address ||
            p.doorbell_signal.handle != s.doorbell_signal.handle || p.size != s.size ||
            p.reserved1 != 0 || p.id != s.id) {
            ++ownership_violations;
            return false;
        }
        return true;
    }

    bool set_priority(ModelQueue &q, hsa_amd_queue_priority_t p) {
        if (q.destroyed || p > HSA_AMD_QUEUE_PRIORITY_HIGH) return false;
        q.priority = p;
        q.priority_set = true;
        return true;
    }

    bool ring_doorbell(ModelQueue &q, uint64_t id) {
        if (q.destroyed || !q.active) return false;
        // SINGLE queues require monotonically increasing doorbell values;
        // MULTI queues may be updated with any value (hsa.h:2339-2347).
        if (q.pub.type == HSA_QUEUE_TYPE_SINGLE && q.doorbell_ever_rung &&
            id <= q.doorbell_prev) {
            ++order_violations;
            return false;
        }
        if (!signals.store(q.doorbell, id)) return false;
        q.doorbell_prev = id;
        q.doorbell_ever_rung = true;
        return true;
    }

    uintptr_t alloc_kernarg(size_t bytes) {
        if (kernarg_memory.empty()) {
            kernarg_bytes = 256 * 1024;
            kernarg_memory.resize(kernarg_bytes);
            kernarg_base = reinterpret_cast<uintptr_t>(kernarg_memory.data());
        }
        size_t aligned = (kernarg_cursor + 63) & ~size_t(63);
        if (aligned + bytes > kernarg_bytes) REQ(false);
        kernarg_cursor = aligned + bytes;
        uintptr_t at = kernarg_base + aligned;
        kernargs.push_back({at, at + bytes, false});
        return at;
    }
    bool kernarg_is_hsa(uintptr_t p) const {
        return kernarg_hsa_allocated && p >= kernarg_base && p < kernarg_base + kernarg_bytes;
    }
    void set_kernarg_hsa(bool flag) { kernarg_hsa_allocated = flag; }
    bool write_kernarg(uintptr_t p, const void *data, size_t bytes) {
        for (auto &r : kernargs)
            if (p >= r.lo && p < r.hi && r.frozen) {
                ++frozen_violations;
                return false;
            }
        std::memcpy(reinterpret_cast<void *>(p), data, bytes);
        return true;
    }
    void freeze_kernarg(uintptr_t p, bool frozen) {
        for (auto &r : kernargs)
            if (p >= r.lo && p < r.hi) r.frozen = frozen;
    }

    enum class Submit { ok, full, inactive, destroyed, ownership, bad_dispatch, bad_barrier,
                        bad_kernarg, bad_reserved, bad_header, bad_doorbell };
    Submit submit(ModelQueue &q, uint8_t type, uint16_t header, const Packet64 &body,
                  hsa_signal_t completion = {}) {
        if (q.destroyed) return Submit::destroyed;
        if (!q.active) return Submit::inactive;
        if (!validate_ownership(q)) return Submit::ownership;
        if (q.write_index - q.retire_index >= q.pub.size) return Submit::full;
        uint64_t id = q.write_index;
        uint64_t slot = id & (q.pub.size - 1u);
        if (slot >= q.slots.size()) return Submit::bad_header;
        if (slot_header(q.slots[slot]) != HSA_PACKET_TYPE_INVALID) return Submit::bad_header;
        if (type == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
            hsa_kernel_dispatch_packet_t p{};
            std::memcpy(&p, body.b, 64);
            unsigned dims = p.setup & 3u;
            if (dims != 1 || p.workgroup_size_x == 0 || p.workgroup_size_y != 1 ||
                p.workgroup_size_z != 1 || p.grid_size_x == 0 || p.grid_size_y != 1 ||
                p.grid_size_z != 1 || p.grid_size_x < p.workgroup_size_x ||
                p.kernel_object == 0 || p.header != header ||
                header_type(header) != HSA_PACKET_TYPE_KERNEL_DISPATCH)
                return Submit::bad_dispatch;
            if (p.reserved0 != 0 || p.reserved2 != 0) return Submit::bad_reserved;
            auto karg = reinterpret_cast<uintptr_t>(p.kernarg_address);
            if (karg && !kernarg_is_hsa(karg)) return Submit::bad_kernarg;
            if (completion.handle && !signals.table.count(completion.handle))
                return Submit::bad_header;
            if (karg)
                for (auto &r : kernargs)
                    if (karg >= r.lo && karg < r.hi && r.frozen) return Submit::bad_kernarg;
            if (karg) freeze_kernarg(karg, true);
            q.slots[slot] = body;
        } else if (type == HSA_PACKET_TYPE_VENDOR_SPECIFIC) {
            hsa_amd_barrier_value_packet_t b{};
            std::memcpy(&b, body.b, 64);
            if (b.header.AmdFormat != HSA_AMD_PACKET_TYPE_BARRIER_VALUE ||
                b.header.reserved != 0 || b.header.header != header)
                return Submit::bad_barrier;
            if (b.reserved0 != 0 || b.reserved1 != 0 || b.reserved2 != 0 || b.reserved3 != 0)
                return Submit::bad_reserved;
            if (b.cond > HSA_SIGNAL_CONDITION_GTE) return Submit::bad_barrier;
            if (b.signal.handle && !signals.table.count(b.signal.handle))
                return Submit::bad_barrier;
            if (completion.handle && !signals.table.count(completion.handle))
                return Submit::bad_barrier;
            q.slots[slot] = body;
        } else {
            return Submit::bad_header;
        }
        // Publish header last (release), then ring the doorbell.
        uint16_t hdr = header;
        std::memcpy(q.slots[slot].b, &hdr, 2);
        q.write_index = id + 1;
        if (!ring_doorbell(q, q.write_index)) return Submit::bad_doorbell;
        return Submit::ok;
    }

    bool barrier_satisfied(const hsa_amd_barrier_value_packet_t &b) const {
        // signal handle 0 is a satisfied dependency (hsa_ext_amd.h:166-170).
        if (b.signal.handle == 0) return true;
        auto it = signals.table.find(b.signal.handle);
        if (it == signals.table.end() || !it->second.alive) return false;
        hsa_signal_value_t sig;
        const uint64_t bits = it->second.bits;
        std::memcpy(&sig, &bits, sizeof(sig));
        auto masked = static_cast<hsa_signal_value_t>(sig & b.mask);
        switch (b.cond) {
        case HSA_SIGNAL_CONDITION_EQ: return masked == b.value;
        case HSA_SIGNAL_CONDITION_NE: return masked != b.value;
        case HSA_SIGNAL_CONDITION_LT: return masked < b.value;
        case HSA_SIGNAL_CONDITION_GTE: return masked >= b.value;
        }
        return false;
    }

    void complete_signal(hsa_signal_t s) {
        if (!s.handle) return;
        // hsa_ext_amd.h:1740-1742 documents decrement on async-copy
        // completion; the dispatch field docs only name the completion signal.
        // The F6 live gate must confirm the dispatch decrement convention.
        auto v = signals.value(s) - 1;
        signals.store_signed(s, v);
    }

    void retire_ready(ModelQueue &q) {
        auto &run = running_by_queue[q.pub.id];
        while (!run.empty() && run.front().ready_tick <= now) {
            auto k = run.front();
            run.pop_front();
            if (k.kernarg) freeze_kernarg(k.kernarg, false);
            complete_signal(k.completion);
            set_slot_invalid(q.slots[k.packet_id & (q.pub.size - 1u)]);
            q.retire_index++;
        }
    }

    bool step_queue(ModelQueue &q) {
        if (q.destroyed || !q.active || !validate_ownership(q)) return false;
        retire_ready(q);
        auto &run = running_by_queue[q.pub.id];
        if (q.dispatch_index >= q.write_index) return false;
        uint64_t id = q.dispatch_index;
        uint64_t slot = id & (q.pub.size - 1u);
        auto &s = q.slots[slot];
        uint16_t h = slot_header(s);
        unsigned type = header_type(h);
        if (type == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
            if (header_barrier(h)) {
                // Barrier bit: launches only when all preceding packets in
                // this queue are complete (hsa.h:2876-2882).
                if (q.retire_index != id) return false;
            }
            uintptr_t kernarg = 0;
            uint64_t comp = 0;
            std::memcpy(&kernarg, s.b + 40, 8);
            std::memcpy(&comp, s.b + 56, 8);
            if (kernarg && !kernarg_is_hsa(kernarg)) return false;
            RunningKernel k;
            k.packet_id = id;
            k.ready_tick = now + 1;
            k.kernarg = kernarg;
            if (kernarg) freeze_kernarg(kernarg, true);
            k.completion.handle = comp;
            k.acquire_scope = header_acquire(h);
            k.release_scope = header_release(h);
            run.push_back(k);
            ++kernels_launched;
            q.dispatch_index++;
            return true;
        }
        if (type == HSA_PACKET_TYPE_VENDOR_SPECIFIC) {
            hsa_amd_barrier_value_packet_t b{};
            std::memcpy(&b, s.b, 64);
            if (!barrier_satisfied(b)) {
                ++barriers_blocked_ticks;
                return false;
            }
            ++barriers_released;
            RunningKernel k;
            k.packet_id = id;
            k.ready_tick = now + 1;
            k.completion = b.completion_signal;
            k.acquire_scope = header_acquire(h);
            k.release_scope = header_release(h);
            run.push_back(k);
            q.dispatch_index++;
            return true;
        }
        return false;  // INVALID or unsupported type inside the published range
    }

    bool pump(uint64_t max_ticks) {
        for (uint64_t t = 0; t < max_ticks; ++t) {
            bool progress = false;
            for (auto &uq : queues) {
                if (uq->destroyed || !uq->active) continue;
                progress |= step_queue(*uq);
            }
            bool idle = true;
            for (auto &uq : queues)
                if (!uq->destroyed && uq->write_index != uq->retire_index) idle = false;
            if (idle) return true;
            ++now;
            (void)progress;
        }
        return false;
    }

    bool drained(ModelQueue &q) const {
        auto it = running_by_queue.find(q.pub.id);
        return q.write_index == q.retire_index &&
               (it == running_by_queue.end() || it->second.empty());
    }

    bool destroy_queue(ModelQueue &q) {
        if (q.destroyed) return false;
        // Pending packet state becomes undefined on destroy (hsa.h:2455-2461).
        if (!drained(q) && q.active) return false;
        ++queue_destroy_calls;
        // The runtime releases the doorbell signal with the queue; the app
        // was never allowed to destroy or replace it while the queue lived.
        auto &db = signals.table.at(q.doorbell.handle);
        db.queue_doorbell = false;
        if (!signals.destroy(q.doorbell)) return false;
        q.destroyed = true;
        q.active = false;
        return true;
    }

    bool inactivate_queue(ModelQueue &q) {
        // Inactivation aborts pending executions and ignores later packets
        // (hsa.h:2470-2476).
        if (q.destroyed) return false;
        q.active = false;
        auto &run = running_by_queue[q.pub.id];
        dropped_on_inactivate += int(run.size());
        for (auto &k : run)
            if (k.kernarg) freeze_kernarg(k.kernarg, false);
        run.clear();
        // Release kernarg mappings held by queued packets that never launch.
        for (uint64_t id = q.retire_index; id < q.write_index; ++id) {
            uint64_t karg = 0;
            std::memcpy(&karg, q.slots[id & (q.pub.size - 1u)].b + 40, 8);
            if (karg) freeze_kernarg(karg, false);
        }
        dropped_on_inactivate += int(q.write_index - q.retire_index);
        q.retire_index = q.write_index;
        q.dispatch_index = q.write_index;
        return true;
    }
};

struct DispatchSpec {
    uint16_t header = 0;
    uint32_t grid = 1;
    uint16_t workgroup = 256;
    uint32_t group_bytes = 0;
    uint64_t kernel_object = 0x1000;
    uintptr_t kernarg = 0;
    hsa_signal_t completion{};
};
Packet64 make_dispatch(const DispatchSpec &d) {
    hsa_kernel_dispatch_packet_t p{};
    p.header = d.header;
    p.setup = 1;
    p.workgroup_size_x = d.workgroup;
    p.workgroup_size_y = 1;
    p.workgroup_size_z = 1;
    p.grid_size_x = d.grid;
    p.grid_size_y = 1;
    p.grid_size_z = 1;
    p.group_segment_size = d.group_bytes;
    p.kernel_object = d.kernel_object;
    p.kernarg_address = reinterpret_cast<void *>(d.kernarg);
    p.completion_signal = d.completion;
    Packet64 out;
    std::memcpy(out.b, &p, 64);
    return out;
}
struct BarrierSpec {
    uint16_t header = 0;
    hsa_signal_t signal{};
    hsa_signal_value_t value = 1;
    hsa_signal_value_t mask = -1;
    hsa_signal_condition32_t cond = HSA_SIGNAL_CONDITION_GTE;
    hsa_signal_t completion{};
};
Packet64 make_barrier(const BarrierSpec &s) {
    hsa_amd_barrier_value_packet_t b{};
    b.header.header = s.header;
    b.header.AmdFormat = HSA_AMD_PACKET_TYPE_BARRIER_VALUE;
    b.header.reserved = 0;
    b.signal = s.signal;
    b.value = s.value;
    b.mask = s.mask;
    b.cond = s.cond;
    b.completion_signal = s.completion;
    Packet64 out;
    std::memcpy(out.b, &b, 64);
    return out;
}

constexpr hsa_signal_value_t kNoSign = std::numeric_limits<hsa_signal_value_t>::max();
const uint16_t kAgentHdr = pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, false,
                                       HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT);
const uint16_t kSysHdr = pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, false,
                                     HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM);
const uint16_t kVendorHdr = pack_header(HSA_PACKET_TYPE_VENDOR_SPECIFIC, false,
                                        HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT);

} // namespace

// ---------------------------------------------------------------------------
// 3. Tests
// ---------------------------------------------------------------------------
static void test_ownership_and_lifecycle() {
    DeviceModel m;
    auto &qmain = m.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    CHECK(qmain.pub.type == HSA_QUEUE_TYPE_MULTI);
    CHECK(qmain.pub.size == 4096);
    CHECK(qmain.pub.base_address == qmain.slots.data());
    CHECK((reinterpret_cast<uintptr_t>(qmain.pub.base_address) % 64) == 0);
    CHECK(qmain.pub.doorbell_signal.handle != 0);
    CHECK(qmain.pub.reserved1 == 0 && qmain.pub.id >= 1);
    for (auto &s : qmain.slots) CHECK(slot_header(s) == HSA_PACKET_TYPE_INVALID);

    // max(requested, min): code must use the returned queue->size.
    auto &qbumped = m.create_queue(2048, HSA_QUEUE_TYPE_MULTI, 4096);
    CHECK(qbumped.pub.size == 4096);
    CHECK((qbumped.pub.size & (qbumped.pub.size - 1)) == 0);

    auto saved_size = qmain.pub.size;
    qmain.pub.size = 2048;
    CHECK(!m.validate_ownership(qmain));
    qmain.pub.size = saved_size;
    CHECK(m.validate_ownership(qmain));

    // The runtime owns the doorbell signal; app may not destroy/replace it.
    CHECK(!m.signals.destroy(qmain.pub.doorbell_signal));
    auto saved_handle = qmain.pub.doorbell_signal.handle;
    qmain.pub.doorbell_signal.handle = 0xdead;
    CHECK(!m.validate_ownership(qmain));
    qmain.pub.doorbell_signal.handle = saved_handle;
    CHECK(m.validate_ownership(qmain));
    for (auto &s : qmain.slots) CHECK(slot_header(s) == HSA_PACKET_TYPE_INVALID);

    // SINGLE doorbell updates are monotonic; MULTI accepts any value.
    auto &qsingle = m.create_queue(64, HSA_QUEUE_TYPE_SINGLE);
    CHECK(m.ring_doorbell(qsingle, 1));
    CHECK(m.ring_doorbell(qsingle, 2));
    CHECK(!m.ring_doorbell(qsingle, 2));
    CHECK(!m.ring_doorbell(qsingle, 0));
    CHECK(m.order_violations == 2);
    CHECK(m.ring_doorbell(qmain, 1));
    CHECK(m.ring_doorbell(qmain, 1));
    CHECK(m.ring_doorbell(qmain, 0));

    CHECK(m.set_priority(qmain, HSA_AMD_QUEUE_PRIORITY_NORMAL));
    CHECK(m.set_priority(qbumped, HSA_AMD_QUEUE_PRIORITY_HIGH));
    CHECK(!m.set_priority(qbumped, static_cast<hsa_amd_queue_priority_t>(3)));

    // Destroy fails while packets are pending; inactivate drops pending and
    // rejects further submissions, then destroy succeeds.
    auto &qpend = m.create_queue(64, HSA_QUEUE_TYPE_MULTI);
    auto k = make_dispatch({.header = kAgentHdr, .grid = 256});
    CHECK(m.submit(qpend, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, k) ==
          DeviceModel::Submit::ok);
    CHECK(!m.destroy_queue(qpend));
    CHECK(m.inactivate_queue(qpend));
    CHECK(m.dropped_on_inactivate == 1);
    CHECK(m.submit(qpend, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, k) ==
          DeviceModel::Submit::inactive);
    // Packets written after inactivation are ignored by the processor.
    CHECK(m.pump(4));
    CHECK(m.destroy_queue(qpend));
    CHECK(!m.signals.table.at(qpend.pub.doorbell_signal.handle).alive);
    CHECK(!m.set_priority(qpend, HSA_AMD_QUEUE_PRIORITY_HIGH));
    (void)qsingle;
}

static void test_packet_validation() {
    DeviceModel m;
    auto &q = m.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    uintptr_t karg = m.alloc_kernarg(64);
    uint8_t payload[16] = {1, 2, 3, 4};
    CHECK(m.write_kernarg(karg, payload, sizeof(payload)));
    auto good = make_dispatch({.header = kSysHdr, .grid = 2560, .kernarg = karg});
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, good) ==
          DeviceModel::Submit::ok);
    // kernarg must not change while a dispatch referencing it is in flight.
    CHECK(!m.write_kernarg(karg, payload, sizeof(payload)));
    CHECK(m.frozen_violations == 1);
    CHECK(m.pump(10));
    CHECK(m.write_kernarg(karg, payload, sizeof(payload)));

    uint64_t before = q.write_index;
    auto bad = good;
    auto *p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->grid_size_x = 0;
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) != DeviceModel::Submit::ok);
    bad = good;
    p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->workgroup_size_x = 0;
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) != DeviceModel::Submit::ok);
    bad = good;
    p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->grid_size_x = 128;  // smaller than workgroup_size_x
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) != DeviceModel::Submit::ok);
    bad = good;
    p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->grid_size_y = 2;
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) != DeviceModel::Submit::ok);
    bad = good;
    p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->reserved0 = 1;
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) != DeviceModel::Submit::ok);
    bad = good;
    p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->reserved2 = 1;
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) != DeviceModel::Submit::ok);
    bad = good;
    p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->kernarg_address = nullptr;  // NULL kernarg is allowed
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) ==
          DeviceModel::Submit::ok);
    CHECK(m.pump(4));
    auto non_hsa = std::array<uint8_t, 64>{};
    bad = good;
    p = reinterpret_cast<hsa_kernel_dispatch_packet_t *>(bad.b);
    p->kernarg_address = non_hsa.data();
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) ==
          DeviceModel::Submit::bad_kernarg);
    p->kernarg_address = reinterpret_cast<void *>(karg);
    m.set_kernarg_hsa(false);
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, bad) ==
          DeviceModel::Submit::bad_kernarg);
    m.set_kernarg_hsa(true);
    CHECK(q.write_index == before + 1);

    // Barrier-value reserved fields must be zero; AmdFormat must be 2.
    auto sig = m.signals.create(0);
    auto bzero = make_barrier({.header = kVendorHdr, .signal = {}, .value = 1, .mask = -1,
                               .cond = HSA_SIGNAL_CONDITION_GTE});
    before = q.write_index;
    auto badb = make_barrier({.header = kVendorHdr, .signal = sig, .value = 1, .mask = -1,
                              .cond = HSA_SIGNAL_CONDITION_GTE});
    auto *bp = reinterpret_cast<hsa_amd_barrier_value_packet_t *>(badb.b);
    bp->header.AmdFormat = 1;
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, badb) ==
          DeviceModel::Submit::bad_barrier);
    badb = make_barrier({.header = kVendorHdr, .signal = sig, .value = 1, .mask = -1,
                         .cond = HSA_SIGNAL_CONDITION_GTE});
    bp = reinterpret_cast<hsa_amd_barrier_value_packet_t *>(badb.b);
    bp->reserved0 = 1;
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, badb) ==
          DeviceModel::Submit::bad_reserved);
    bp->reserved0 = 0;
    bp->reserved1 = 1;
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, badb) ==
          DeviceModel::Submit::bad_reserved);
    bp->reserved1 = 0;
    bp->reserved2 = 1;
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, badb) ==
          DeviceModel::Submit::bad_reserved);
    bp->reserved2 = 0;
    bp->reserved3 = 1;
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, badb) ==
          DeviceModel::Submit::bad_reserved);
    bp->reserved3 = 0;
    bp->cond = static_cast<hsa_signal_condition32_t>(4);
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, badb) ==
          DeviceModel::Submit::bad_barrier);
    // handle 0 signal is a satisfied dependency; completion 0 is allowed.
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, bzero) ==
          DeviceModel::Submit::ok);
    CHECK(m.pump(4));
    CHECK(q.write_index == before + 1);
    CHECK(m.kernels_launched == 2);
    CHECK(m.barriers_released == 1);
    CHECK(m.destroy_queue(q));
}

static void test_barrier_semantics_and_missing_peer() {
    // Finding: full-mask GTE 1 does not release on HM_RDMA_SIGNAL_ERROR
    // (UINT64_MAX bits = signed -1). The model preserves signed header
    // semantics; the A2 blueprint's "GTE 1 releases on failure" needs either
    // a masked comparison, NE 0, or a positive error sentinel.
    DeviceModel m;
    auto &q = m.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    auto ready = m.signals.create(0);
    auto b_full = make_barrier({.header = kVendorHdr, .signal = ready, .value = 1, .mask = -1,
                                .cond = HSA_SIGNAL_CONDITION_GTE});
    CHECK(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, b_full) ==
          DeviceModel::Submit::ok);
    auto k = make_dispatch({.header = kSysHdr, .grid = 2560});
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, k) ==
          DeviceModel::Submit::ok);
    CHECK(!m.pump(1000));
    CHECK(q.retire_index == 0 && m.kernels_launched == 0);
    CHECK(m.signals.store(ready, HM_RDMA_SIGNAL_ERROR));
    CHECK(!m.pump(1000));
    CHECK(q.retire_index == 0 && m.kernels_launched == 0);  // still blocked: -1 < 1

    // Fix A: mask the sign bit. Error sentinel becomes INT64_MAX >= 1, zero
    // still blocks, and the next kernel's exact check rejects the sentinel.
    DeviceModel mA;
    auto &qa = mA.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    auto ra = mA.signals.create(0);
    auto b_mask = make_barrier({.header = kVendorHdr, .signal = ra, .value = 1, .mask = kNoSign,
                                .cond = HSA_SIGNAL_CONDITION_GTE});
    CHECK(mA.submit(qa, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, b_mask) ==
          DeviceModel::Submit::ok);
    auto ka = make_dispatch({.header = kSysHdr, .grid = 2560});
    CHECK(mA.submit(qa, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, ka) ==
          DeviceModel::Submit::ok);
    CHECK(!mA.pump(10));
    CHECK(mA.signals.store(ra, HM_RDMA_SIGNAL_ERROR));
    CHECK(mA.pump(10));
    CHECK(qa.retire_index == 2 && mA.kernels_launched == 1);
    CHECK(!hmrt::valid_signal(static_cast<uint64_t>(mA.signals.value(ra)), 1));
    CHECK(hmrt::valid_signal(1, 1));
    CHECK(!hmrt::valid_signal(HM_RDMA_SIGNAL_ERROR, HM_RDMA_SIGNAL_ERROR));
    CHECK(!hmrt::valid_signal(0, 0));
    CHECK(mA.destroy_queue(qa));

    // Fix B: cond NE 0 releases on any nonzero value including -1.
    DeviceModel mB;
    auto &qb = mB.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    auto rb = mB.signals.create(0);
    auto b_ne = make_barrier({.header = kVendorHdr, .signal = rb, .value = 0, .mask = -1,
                              .cond = HSA_SIGNAL_CONDITION_NE});
    CHECK(mB.submit(qb, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, b_ne) ==
          DeviceModel::Submit::ok);
    CHECK(!mB.pump(10));
    CHECK(mB.signals.store(rb, HM_RDMA_SIGNAL_ERROR));
    CHECK(mB.pump(10));
    CHECK(qb.retire_index == 1);
    CHECK(mB.destroy_queue(qb));

    // Missing-peer liveness through a graph-like sequence: wait acquired ->
    // TX kernel -> wait peer done -> RX kernel. Peer absent: bounded pump
    // stops at the barrier; abort sentinel releases it; RX kernel's exact
    // guard check rejects. All packets drain and the queue destroys cleanly.
    DeviceModel mc;
    auto &qc = mc.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    auto acquired = mc.signals.create(0);
    auto result = mc.signals.create(0);
    auto wait_acquired = make_barrier({.header = kVendorHdr, .signal = acquired, .value = 1,
                                       .mask = kNoSign, .cond = HSA_SIGNAL_CONDITION_GTE});
    auto k_tx = make_dispatch({.header = kSysHdr, .grid = 2560});
    auto wait_done = make_barrier({.header = kVendorHdr, .signal = result, .value = 1,
                                   .mask = kNoSign, .cond = HSA_SIGNAL_CONDITION_GTE});
    auto k_rx = make_dispatch({.header = kSysHdr, .grid = 2560});
    CHECK(mc.submit(qc, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, wait_acquired) ==
          DeviceModel::Submit::ok);
    CHECK(mc.submit(qc, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, k_tx) ==
          DeviceModel::Submit::ok);
    CHECK(mc.submit(qc, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, wait_done) ==
          DeviceModel::Submit::ok);
    CHECK(mc.submit(qc, HSA_PACKET_TYPE_KERNEL_DISPATCH, kSysHdr, k_rx) ==
          DeviceModel::Submit::ok);
    CHECK(mc.signals.store(acquired, 1));
    CHECK(!mc.pump(100));
    CHECK(qc.retire_index == 2 && mc.kernels_launched == 1);
    CHECK(mc.signals.store(result, HM_RDMA_SIGNAL_ERROR));
    CHECK(mc.pump(20));
    CHECK(qc.retire_index == 4 && mc.kernels_launched == 2);
    CHECK(!hmrt::valid_signal(static_cast<uint64_t>(mc.signals.value(result)), 1));
    CHECK(mc.destroy_queue(qc));
}

static void test_wrap_and_capacity() {
    DeviceModel m;
    auto &q = m.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    for (uint32_t i = 0; i < q.pub.size; ++i) {
        auto k = make_dispatch({.header = kAgentHdr, .grid = 256});
        CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, k) ==
              DeviceModel::Submit::ok);
    }
    CHECK(q.write_index == q.pub.size);
    auto extra = make_dispatch({.header = kAgentHdr, .grid = 256});
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, extra) ==
          DeviceModel::Submit::full);
    CHECK(m.pump(2 * q.pub.size + 16));
    CHECK(q.retire_index == q.write_index);
    CHECK(m.kernels_launched == int(q.pub.size));
    for (auto &s : q.slots) CHECK(slot_header(s) == HSA_PACKET_TYPE_INVALID);

    uint64_t sent = 0;
    for (int batch = 0; batch < 5; ++batch) {
        for (uint32_t i = 0; i < 1000; ++i) {
            auto k = make_dispatch({.header = kAgentHdr, .grid = 256});
            auto r = m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, k);
            REQ(r == DeviceModel::Submit::ok);
            ++sent;
            CHECK(q.write_index == q.pub.size + sent);
        }
        CHECK(m.pump(4000));
    }
    CHECK(sent == 5000);
    CHECK(q.write_index > q.pub.size);
    CHECK(m.kernels_launched == int(q.pub.size) + int(sent));
    CHECK(m.destroy_queue(q));

    // 40-layer step capacity: a 245-packet step needs 245 free slots before
    // submission; a nearly-full ring must drain first, never wrap onto live.
    DeviceModel ms;
    auto &qs = ms.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    constexpr unsigned kStepPackets = hmrt::kCpOps + 160;
    CHECK(kStepPackets < 4096);
    for (unsigned i = 0; i < 4090; ++i) {
        auto k = make_dispatch({.header = kAgentHdr, .grid = 256});
        CHECK(ms.submit(qs, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, k) ==
              DeviceModel::Submit::ok);
    }
    CHECK(qs.pub.size - (qs.write_index - qs.retire_index) == 6);
    bool room = false;
    for (int t = 0; t < 12000 && !room; ++t) {
        ms.pump(1);
        room = qs.pub.size - (qs.write_index - qs.retire_index) >= kStepPackets;
    }
    CHECK(room);
    CHECK(qs.retire_index >= 4090 + kStepPackets - qs.pub.size);
    CHECK(ms.pump(12000));
    CHECK(ms.destroy_queue(qs));
}

struct StepCounters {
    unsigned kernels = 0;
    unsigned barriers = 0;
};

static StepCounters submit_representative_step(DeviceModel &m, ModelQueue &q,
                                               const std::vector<hsa_signal_t> &signals) {
    StepCounters c;
    auto submit_barrier = [&](hsa_signal_t s) {
        auto b = make_barrier({.header = kVendorHdr, .signal = s, .value = 1, .mask = kNoSign,
                               .cond = HSA_SIGNAL_CONDITION_GTE});
        REQ(m.submit(q, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, b) ==
            DeviceModel::Submit::ok);
        ++c.barriers;
    };
    auto submit_kernel = [&](uint16_t hdr) {
        auto k = make_dispatch({.header = hdr, .grid = 2560});
        REQ(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, hdr, k) == DeviceModel::Submit::ok);
        ++c.kernels;
    };
    // 1 initial hidden tick + 40 layers * (4 compute + 2 RDMA syncs) + 2*2
    // Engram syncs = 85 sync points, matching CpProgram::kCpOps, plus 160
    // compute packets matching the four intra-layer super-kernels.
    unsigned sig = 0;
    submit_barrier(signals[sig++]);
    for (int layer = 0; layer < hmrt::kLayers; ++layer) {
        submit_kernel(kAgentHdr);
        submit_kernel(kSysHdr);   // RDMA TX writer: SYSTEM release
        submit_kernel(kSysHdr);   // RDMA result consumer: SYSTEM acquire
        submit_kernel(kAgentHdr);
        submit_barrier(signals[sig++]);
        submit_barrier(signals[sig++]);
        if (layer == 1 || layer == 14) {
            submit_barrier(signals[sig++]);
            submit_barrier(signals[sig++]);
        }
    }
    REQ(c.barriers == hmrt::kCpOps);
    REQ(sig == hmrt::kCpOps);
    REQ(c.kernels == 160);
    return c;
}

static void test_step_wrap_liveness_and_reset() {
    DeviceModel m;
    auto &q = m.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    std::vector<hsa_signal_t> sigs;
    for (unsigned i = 0; i < hmrt::kCpOps; ++i) sigs.push_back(m.signals.create(0));

    const unsigned steps = 20;  // 20 * 245 = 4900 packets, crosses 4096 wrap
    for (unsigned s = 0; s < steps; ++s) {
        bool room = false;
        for (int t = 0; t < 20000 && !room; ++t) {
            room = q.pub.size - (q.write_index - q.retire_index) >= hmrt::kCpOps + 160;
            if (!room) m.pump(1);
        }
        REQ(room);
        uint64_t step_start = q.write_index;
        submit_representative_step(m, q, sigs);
        CHECK(q.write_index - step_start == hmrt::kCpOps + 160);
        // First barrier sees zero signal and blocks; bounded pump makes no
        // retirement beyond what already reached the head.
        CHECK(!m.pump(2));
        // Peers respond; every sync packet then drains in bounded ticks and
        // no slot in the step is overwritten before retirement.
        for (auto s2 : sigs) m.signals.store(s2, 1);
        bool done = false;
        for (int t = 0; t < 20000 && !done; ++t) {
            m.pump(1);
            done = q.retire_index == q.write_index;
        }
        REQ(done);
        // Signals are reset only after the step is fully retired.
        for (auto s2 : sigs) m.signals.store(s2, 0);
        for (auto s2 : sigs) CHECK(m.signals.value(s2) == 0);
    }
    CHECK(q.write_index == uint64_t(steps) * (hmrt::kCpOps + 160));
    CHECK(q.write_index > q.pub.size);
    CHECK(m.kernels_launched == int(steps * 160));
    CHECK(m.barriers_released == int(steps * hmrt::kCpOps));
    CHECK(m.destroy_queue(q));

    // Barrier bit orders packets within one queue, not across queues.
    DeviceModel mc;
    auto &qmain = mc.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    auto &qside = mc.create_queue(4096, HSA_QUEUE_TYPE_MULTI);
    CHECK(mc.set_priority(qside, HSA_AMD_QUEUE_PRIORITY_HIGH));
    auto done_side = mc.signals.create(1);
    auto side = make_dispatch({.header = kAgentHdr, .grid = 256, .completion = done_side});
    auto main = make_dispatch({.header = pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, true,
                                                     HSA_FENCE_SCOPE_AGENT,
                                                     HSA_FENCE_SCOPE_AGENT),
                               .grid = 256});
    CHECK(mc.submit(qside, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, side) ==
          DeviceModel::Submit::ok);
    CHECK(mc.submit(qmain, HSA_PACKET_TYPE_KERNEL_DISPATCH, pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, true, HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT),
                    main) == DeviceModel::Submit::ok);
    // Both queues launch without cross-queue ordering.
    CHECK(mc.step_queue(qmain));
    CHECK(mc.step_queue(qside));
    CHECK(mc.kernels_launched == 2);
    CHECK(mc.signals.value(done_side) == 1);  // not retired yet
    // Wait for qside completion via explicit signal: cond EQ 0 (copy-style
    // dependency waits until completion decrements the signal to zero).
    auto cross = make_barrier({.header = kVendorHdr, .signal = done_side, .value = 0, .mask = -1,
                               .cond = HSA_SIGNAL_CONDITION_EQ});
    CHECK(mc.submit(qmain, HSA_PACKET_TYPE_VENDOR_SPECIFIC, kVendorHdr, cross) ==
          DeviceModel::Submit::ok);
    CHECK(mc.pump(10));
    CHECK(mc.signals.value(done_side) == 0);
    CHECK(qmain.retire_index == qmain.write_index);
    CHECK(qside.retire_index == qside.write_index);
    CHECK(mc.destroy_queue(qmain));
    CHECK(mc.destroy_queue(qside));
}

static void test_barrier_bit_ordering() {
    // Header barrier bit: a dispatch waits for all preceding packets in the
    // same queue; non-barrier dispatches may overlap.
    DeviceModel m;
    auto &q = m.create_queue(64, HSA_QUEUE_TYPE_MULTI);
    const uint16_t bar_hdr = pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, true,
                                         HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT);
    auto a = make_dispatch({.header = kAgentHdr, .grid = 256});
    auto b = make_dispatch({.header = bar_hdr, .grid = 256});
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, a) == DeviceModel::Submit::ok);
    CHECK(m.submit(q, HSA_PACKET_TYPE_KERNEL_DISPATCH, bar_hdr, b) == DeviceModel::Submit::ok);
    CHECK(m.step_queue(q));  // launches A
    CHECK(m.kernels_launched == 1);
    CHECK(!m.step_queue(q));  // B blocked while A is in flight
    CHECK(m.kernels_launched == 1);
    CHECK(!m.pump(1));  // now advances to 1, A not retired yet
    CHECK(m.step_queue(q));  // retire A, then launch B
    CHECK(m.kernels_launched == 2);
    CHECK(m.pump(4));
    CHECK(m.destroy_queue(q));

    // Without the barrier bit, two dispatches launch while the first is
    // still in flight.
    DeviceModel mc;
    auto &q2 = mc.create_queue(64, HSA_QUEUE_TYPE_MULTI);
    auto c = make_dispatch({.header = kAgentHdr, .grid = 256});
    CHECK(mc.submit(q2, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, c) ==
          DeviceModel::Submit::ok);
    CHECK(mc.submit(q2, HSA_PACKET_TYPE_KERNEL_DISPATCH, kAgentHdr, c) ==
          DeviceModel::Submit::ok);
    CHECK(mc.step_queue(q2));
    CHECK(mc.step_queue(q2));
    CHECK(mc.kernels_launched == 2 && q2.retire_index == 0);
    CHECK(mc.pump(4));
    CHECK(mc.destroy_queue(q2));
}

struct EdgePlan {
    unsigned release_scope = HSA_FENCE_SCOPE_SYSTEM;
    unsigned acquire_scope = HSA_FENCE_SCOPE_SYSTEM;
    bool cross_agent = true;
};
static bool valid_edge(const EdgePlan &e) {
    if (e.cross_agent)
        return e.release_scope == HSA_FENCE_SCOPE_SYSTEM &&
               e.acquire_scope == HSA_FENCE_SCOPE_SYSTEM;
    return (e.release_scope == HSA_FENCE_SCOPE_AGENT ||
            e.release_scope == HSA_FENCE_SCOPE_SYSTEM) &&
           e.acquire_scope >= HSA_FENCE_SCOPE_AGENT && e.acquire_scope <= HSA_FENCE_SCOPE_SYSTEM;
}

static void test_fence_scope_contract() {
    // hsa_ext_amd.h:1726-1732: the sender releases to system scope before
    // another agent reads, and the receiver acquires system scope.
    CHECK(valid_edge({HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM, true}));
    CHECK(!valid_edge({HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_SYSTEM, true}));
    CHECK(!valid_edge({HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_SYSTEM, true}));
    CHECK(!valid_edge({HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_AGENT, true}));
    CHECK(valid_edge({HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT, false}));
    CHECK(valid_edge({HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM, false}));
    CHECK(!valid_edge({HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_AGENT, false}));
    auto sys = pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, false, HSA_FENCE_SCOPE_SYSTEM,
                           HSA_FENCE_SCOPE_SYSTEM);
    CHECK(header_acquire(sys) == 2 && header_release(sys) == 2);
    auto ag = pack_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, false, HSA_FENCE_SCOPE_AGENT,
                          HSA_FENCE_SCOPE_AGENT);
    CHECK(header_acquire(ag) == 1 && header_release(ag) == 1);
    auto bar = pack_header(HSA_PACKET_TYPE_VENDOR_SPECIFIC, false, HSA_FENCE_SCOPE_SYSTEM,
                           HSA_FENCE_SCOPE_SYSTEM);
    CHECK(header_type(bar) == HSA_PACKET_TYPE_VENDOR_SPECIFIC && header_acquire(bar) == 2 &&
          header_release(bar) == 2);
}

int main() {
    test_headers();
    test_ownership_and_lifecycle();
    test_packet_validation();
    test_barrier_semantics_and_missing_peer();
    test_wrap_and_capacity();
    test_step_wrap_liveness_and_reset();
    test_barrier_bit_ordering();
    test_fence_scope_contract();
    std::printf("test_aql_ring: checks=%d failures=%d\n", checks, failures);
    return failures ? 1 : 0;
}
