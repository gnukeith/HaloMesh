#pragma once
// CPU stand-in for <hip/hip_cooperative_groups.h>. Syntax/type checking only.
namespace cooperative_groups {
struct ShimGrid { void sync() {} };
inline ShimGrid this_grid() { return {}; }
}
