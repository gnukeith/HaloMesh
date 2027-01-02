#!/usr/bin/env python3
"""B01 cost models and arrival scenarios.

Every number here is labelled:
  SRC   read from review/reference-wave8 source defaults
  ARCH  derived from the archived unqualified client measurements quoted in the
        cycle brief (context lengths unstated; slowest-stream, not mean)
  HYP   hypothetical, chosen to bracket a regime; not a measurement
"""
from __future__ import annotations

import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import refport as R  # noqa: E402
from refport import MS, US, SEC  # noqa: E402
from sim import Arrival, CostModel  # noqa: E402

# ARCH: archived slowest-session prose rates 22.16/13.89/8.64 tok/s at 2/4/8
# sessions and 39.37 tok/s solo short.  Converted to a step time at T=1.
ARCH_D = {
    1: round(SEC / 39.37),
    2: round(SEC / 22.16),
    4: round(SEC / 13.89),
    8: round(SEC / 8.64),
}
# ARCH: 409,647-token cold first event 385.541 s (stock B8) / 290.384 s (v4b) /
# 283.822 s (v6).  Per-token solo prefill cost, prompt only.
ARCH_SOLO_NS = {
    "stock_b8": round(385_541 * MS / 409_647),
    "v4b": round(290_384 * MS / 409_647),
    "v6": round(283_822 * MS / 409_647),
}
SRC_DECODE_NS = round(R.DEFAULT_DECODE_STEP_MS * MS)
SRC_ROW_NS = round(R.DEFAULT_PREFILL_MS_PER_TOK * MS)

MODELS = {
    # SRC defaults, n-independent decode step, fresh-EMA regime (infeasible floor)
    "src_default": CostModel(
        name="src_default(SRC d=70.4ms flat, r=1.39ms, T=1, solo=ARCH v6)",
        d_table={1: SRC_DECODE_NS, 8: SRC_DECODE_NS},
        r_ns=SRC_ROW_NS, rd_ns=SRC_ROW_NS, f_ns=R.MIXED_FIXED,
        p0_ns=0, p_ns=ARCH_SOLO_NS["v6"], tok_per_step=1),
    # ARCH decode band, same row cost
    "arch_band": CostModel(
        name="arch_band(ARCH d(1/2/4/8)=25.4/45.1/72.0/115.7ms, r=1.39ms, T=1)",
        d_table=ARCH_D, r_ns=SRC_ROW_NS, rd_ns=SRC_ROW_NS, f_ns=R.MIXED_FIXED,
        p0_ns=0, p_ns=ARCH_SOLO_NS["v6"], tok_per_step=1),
    # SRC warm fixture used by the reference's own tests (feasible floor)
    "src_warm": CostModel(
        name="src_warm(SRC fixture d=10ms, r=250us, T=1)",
        d_table={1: 10 * MS, 8: 10 * MS}, r_ns=250 * US, rd_ns=250 * US,
        f_ns=R.MIXED_FIXED, p0_ns=0, p_ns=250 * US, tok_per_step=1),
    # SRC multi-token fixture (feasible floor, T=4)
    "src_spec": CostModel(
        name="src_spec(SRC fixture d=30ms, r=250us, T=4)",
        d_table={1: 30 * MS, 8: 30 * MS}, r_ns=250 * US, rd_ns=250 * US,
        f_ns=R.MIXED_FIXED, p0_ns=0, p_ns=250 * US, tok_per_step=4),
    # HYP: reference decode/row defaults but with K3 full acceptance
    "src_default_k3": CostModel(
        name="src_default_k3(SRC d=70.4ms, r=1.39ms, T=4 HYP)",
        d_table={1: SRC_DECODE_NS, 8: SRC_DECODE_NS}, r_ns=SRC_ROW_NS,
        rd_ns=SRC_ROW_NS, f_ns=R.MIXED_FIXED, p0_ns=0, p_ns=ARCH_SOLO_NS["v6"],
        tok_per_step=4),
    # HYP: optimistic marginal row cost, tests whether eight can ever accumulate
    "opt_r150": CostModel(
        name="opt_r150(HYP d=70.4ms, r=150us, T=4)",
        d_table={1: SRC_DECODE_NS, 8: SRC_DECODE_NS}, r_ns=150 * US,
        rd_ns=150 * US, f_ns=R.MIXED_FIXED, p0_ns=0, p_ns=ARCH_SOLO_NS["v6"],
        tok_per_step=4),
    # HYP: decode-row marginal cost much smaller than prefill-row cost
    "rd_small": CostModel(
        name="rd_small(HYP d=70.4ms, r=1.39ms, rd=50us, T=4)",
        d_table={1: SRC_DECODE_NS, 8: SRC_DECODE_NS}, r_ns=SRC_ROW_NS,
        rd_ns=50 * US, f_ns=R.MIXED_FIXED, p0_ns=0, p_ns=ARCH_SOLO_NS["v6"],
        tok_per_step=4),
}

COLD = R.COLD_PREFILL
OUT = 8_192


def eight_cold_simultaneous(t0=0):
    return [Arrival(at=t0, total=COLD, max_tokens=OUT, prefill_chunk=512,
                    kind="cold") for _ in range(8)]


def eight_cold_plus_eight_warm(t0=0, warm_budget=400_000):
    """Adverse: eight already-decoding streams, then eight cold contexts at once."""
    arr = [Arrival(at=t0, total=1, max_tokens=warm_budget, prefill_chunk=512,
                   kind="decode") for _ in range(8)]
    arr += [Arrival(at=t0, total=COLD, max_tokens=OUT, prefill_chunk=512,
                    kind="cold") for _ in range(8)]
    return arr


def eight_cold_with_staggered_tools(t0=0, tool_every=30 * SEC, n_tools=12,
                                    tool_total=1_024, tool_out=64):
    """Eight cold contexts plus tool returns arriving during accumulation.

    tool_total is the prompt length of each tool return.  The reference's
    short-return preemption threshold is SHORT_PREFILL = 1,024, so 33 and 1,000
    preempt a started cold prefill and 1,024 does not.
    """
    arr = eight_cold_simultaneous(t0)
    for i in range(n_tools):
        arr.append(Arrival(at=t0 + tool_every * (i + 1), total=tool_total,
                           max_tokens=tool_out, prefill_chunk=512, kind="tool"))
    return arr


def eight_cold_with_cancels(t0=0, cancel_at=120 * SEC):
    arr = eight_cold_simultaneous(t0)
    arr[3].cancel_at = t0 + cancel_at
    arr[6].cancel_at = t0 + 2 * cancel_at
    return arr
