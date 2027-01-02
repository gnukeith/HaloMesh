#pragma once
// D169 HIP wiring: requires built patched w1_relu2_fused_v3_gfx1151.hip and
// w2.hip in the same translation unit/link (w1_launch_fused_bridge and
// hm_w2_nm_fast8_launch). Ordered on one stream; no host sync between W1/W2.
#include <hip/hip_runtime.h>
#include "d169_bridge.hpp"

namespace d169 {

inline hipError_t d169_launch_w1(Ring& ring, uint32_t slot, const Shape& sh,
                                 const Plan& p, const CompactRouteTable& route,
                                 const Bufs& b, hipStream_t stream = nullptr) {
    if (slot >= 2u) return hipErrorInvalidValue;
    RingEpoch& e = ring.s[slot];
    if (e.state != kOpen) return hipErrorInvalidValue;
    // Clear both status words (one 8 B command if caller places them adjacent;
    // two 4 B memsets here remain ordered before W1/W2 on this stream).
    if (hipMemsetAsync(b.w1_err, 0, 4, stream) != hipSuccess)
        return hipGetLastError();
    if (hipMemsetAsync(b.w2_err, 0, 4, stream) != hipSuccess)
        return hipGetLastError();
    // Skipped (-1) rows: zero mid + their masks are unused (rec 0); production
    // has none. Charge each 9.6 KiB async clear only when skipped.
    for (uint32_t s = 0u; s < sh.S; ++s) {
        if ((p.skipped_mask & (1u << s)) == 0u) continue;
        if (hipMemsetAsync(const_cast<uint8_t*>(static_cast<const uint8_t*>(b.mid)) +
                               size_t(s) * sh.Nw1 * 4u,
                           0, size_t(sh.Nw1) * 4u, stream) != hipSuccess)
            return hipGetLastError();
    }
    // rec map is per ring slot: 4*S B H2D ordered before W2 (W1 does not read).
    // Cache lifetime: Plan (host p.rec source) must live until stream drain, and
    // rec_dev/mid/union/y/w1_err/w2_err are ring-slot buffers not reused before drain.
    uint32_t* rec_dev = const_cast<uint32_t*>(static_cast<const uint32_t*>(b.rec));
    if (hipMemcpyAsync(rec_dev, p.rec, size_t(sh.S) * 4u, hipMemcpyHostToDevice,
                       stream) != hipSuccess)
        return hipGetLastError();
    const hipError_t he = w1fused_v3::w1_launch_fused_bridge(
        static_cast<const float*>(b.x), static_cast<const uint8_t*>(b.w1_nib),
        static_cast<const uint8_t*>(b.w1_sc),
        static_cast<const uint32_t*>(b.force_static), &route,
        const_cast<float*>(static_cast<const float*>(b.mid)),
        static_cast<uint32_t*>(b.active), static_cast<uint32_t*>(b.force),
        static_cast<uint32_t*>(b.union_mask), b.w1_err, sh.U, sh.M, sh.Nw1, sh.Kw1,
        sh.top_k, sh.num_experts, stream);
    ring_mark_w1(ring, slot, uint32_t(he == hipSuccess ? 0u : 1u));
    return he;
}

inline hipError_t d169_launch_w2(Ring& ring, uint32_t slot, const Shape& sh,
                                 const Bufs& b, hipStream_t stream = nullptr) {
    if (slot >= 2u) return hipErrorInvalidValue;
    RingEpoch& e = ring.s[slot];
    if (e.state != kW1Q) return hipErrorInvalidValue;
    if (e.cancelled) {
        ring_mark_w2(ring, slot, 0u);  // returns kCancel, leaves W1 in flight
        return hipSuccess;
    }
    uint32_t* rec_dev = const_cast<uint32_t*>(static_cast<const uint32_t*>(b.rec));
    const hipError_t he = hm_w2_nm_fast8_launch(
        static_cast<const uint8_t*>(b.lay),
        static_cast<const uint32_t*>(b.union_mask),
        static_cast<const float*>(b.mid), static_cast<const float*>(b.asc),
        static_cast<float*>(b.y), int(sh.Nw2), int(sh.G), int(sh.Nw1), b.w2_err,
        rec_dev, sh.U, sh.Rlay, sh.S, stream);
    ring_mark_w2(ring, slot, uint32_t(he == hipSuccess ? 0u : 1u));
    return he;
}

// Returns kOk only if fully queued (not cancelled). On a W2 launch failure W1
// is already in flight: caller must still ring_drain before reuse/free.
inline uint32_t d169_submit(Ring& ring, uint32_t slot, const Shape& sh,
                            const Plan& p, const CompactRouteTable& route,
                            const Bufs& b, uint32_t& epoch_out,
                            hipStream_t stream = nullptr) {
    const uint32_t verr = validate_bridge(sh, p, b);
    if (verr != kOk) return verr;
    const uint32_t beg = ring_begin(ring, slot, epoch_out);
    if (beg != kOk) return beg;
    if (d169_launch_w1(ring, slot, sh, p, route, b, stream) != hipSuccess)
        return kLaunch;
    if (d169_launch_w2(ring, slot, sh, b, stream) != hipSuccess) return kLaunch;
    return kOk;
}

}  // namespace d169
