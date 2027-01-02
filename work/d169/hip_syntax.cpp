// Source-only HIP integration compile check under mock HIP (no hipcc/device).
#include "w1_relu2_fused_v3_gfx1151.hip"
#include "w2.hip"
#include "d169_hip.hpp"

int d169_hip_syntax_anchor() {
    d169::Shape sh{};
    d169::Plan p{};
    w1fused_v3::CompactRouteTable rt{};
    d169::Bufs b{};
    d169::Ring r{};
    uint32_t ep = 0u;
    d169::DrainResult dr{};
    return int(sh.S + p.S + rt.entries[0].expert_id + d169::ring_begin(r, 0, ep) +
               d169::ring_cancel(r, 0) + dr.status) +
           int(b.y != nullptr);
}
