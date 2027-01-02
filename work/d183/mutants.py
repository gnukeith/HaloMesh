#!/usr/bin/env python3
"""Apply one exact literal mutation to w2_dense2.hip (must match once)."""
import sys

src, dst, name = sys.argv[1:4]
s = open(src).read()

MUT = {
    "row_swap": (
        "    partial[wave][lane] = sum[0];\n    partial[wave][lane + 32u] = sum[1];",
        "    partial[wave][lane] = sum[1];\n    partial[wave][lane + 32u] = sum[0];",
    ),
    "finish_col_swap": (
        "    const unsigned col = t / 2u + (t % 2u) * 32u;",
        "    const unsigned col = (t + 32u) & 63u;",
    ),
    "p_tree_flat": (
        "__fadd_rn(__fadd_rn(p[r][0], p[r][1]), __fadd_rn(p[r][2], p[r][3]))",
        "__fadd_rn(__fadd_rn(__fadd_rn(p[r][0], p[r][1]), p[r][2]), p[r][3])",
    ),
    "finish_tree_swap": (
        "__fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]))",
        "__fadd_rn(__fadd_rn(v[0], v[1]), __fadd_rn(v[2], v[3]))",
    ),
    "mul_order": (
        "__fmul_rn(__fmul_rn(v, asc_value), ws)",
        "__fmul_rn(__fmul_rn(v, ws), asc_value)",
    ),
    "drop_tail_j": (
        "if (mag >= 0x7f800000u || (mag != 0u && j >= used))\n                bad |= activity;",
        "if (mag >= 0x7f800000u) { (void)used; bad |= activity; }",
    ),
    "drop_inf_x": (
        "if (mag >= 0x7f800000u || (mag != 0u && j >= used))\n                bad |= activity;",
        "if (mag != 0u && j >= used) bad |= activity;",
    ),
    "drop_asc_mantissa": (
        "if (ab == 0u || ab >= 0x7f800000u ||\n            ((ab & 0x7fffffu) && (ab & (ab - 1u))))",
        "if (ab == 0u || ab >= 0x7f800000u)",
    ),
    "drop_asc_zero": (
        "if (ab == 0u || ab >= 0x7f800000u ||\n            ((ab & 0x7fffffu) && (ab & (ab - 1u))))",
        "if (ab >= 0x7f800000u ||\n            ((ab & 0x7fffffu) && (ab & (ab - 1u))))",
    ),
    "drop_scale_hi": (
        "if ((sc & 0xffu) == 0xffu || (sc >> 8u) == 0xffu)",
        "if ((sc & 0xffu) == 0xffu)",
    ),
    "drop_scale_lo": (
        "if ((sc & 0xffu) == 0xffu || (sc >> 8u) == 0xffu)",
        "if ((sc >> 8u) == 0xffu)",
    ),
    "drop_pad_sib": (
        "const bool pad_sib = (blocks & 1u) != 0u && tile == blocks - 1u;",
        "const bool pad_sib = false; (void)blocks;",
    ),
    "drop_result_check": (
        "    if ((__builtin_bit_cast(uint32_t, z) & 0x7fffffffu) >= 0x7f800000u)\n        return result;",
        "    if (false) return result;",
    ),
    "grid_div128": (
        "const unsigned blocks = unsigned((N + 63) / 64);",
        "const unsigned blocks = unsigned((N + 127) / 128);",
    ),
}
if name not in MUT:
    sys.exit(f"unknown mutant {name}")
old, new = MUT[name]
if s.count(old) != 1:
    sys.exit(f"mutant {name}: expected 1 match, got {s.count(old)}")
open(dst, "w").write(s.replace(old, new, 1))
