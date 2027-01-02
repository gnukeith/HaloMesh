#!/usr/bin/env python3
"""Host synthetic tests for neuron D8 (no upstream code executed)."""
from __future__ import annotations

import ctypes
import math
import struct
import time

import w2_break_even as w

_LIBM = ctypes.CDLL("libm.so.6")
_FMAF = _LIBM.fmaf
_FMAF.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_FMAF.restype = ctypes.c_float


def f32(x: float) -> float:
    return ctypes.c_float(x).value


def fmaf(a: float, b: float, c: float) -> float:
    return _FMAF(f32(a), f32(b), f32(c))


def bits32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def is_nan(x: float) -> bool:
    return (bits32(x) & 0x7F800000) == 0x7F800000 and (bits32(x) & 0x7FFFFF) != 0


def e2m1_decode(nib: int) -> float:
    m = nib & 7
    mag = (m * 0x3F000000) if m < 2 else ((252 + m) << 22)
    sign = (nib & 8) << 28
    return bits_to_f32(mag | sign)


def scale_f32(val: float, e8m0: int) -> float:
    if e8m0 == 0xFF:
        return bits_to_f32(0x7FC00000)
    if e8m0 == 0:
        return f32(f32(val * f32(2.0 ** -64)) * f32(2.0 ** -63))
    return f32(val * bits_to_f32(e8m0 << 23))


def weight_from_panel(nib: int, sc: int) -> float:
    e = 0.0 if nib in (0, 8) else e2m1_decode(nib)
    return scale_f32(e, sc)


def weight_bits_slow(nib: int, sc: int) -> tuple[int, int]:
    m = nib & 7
    mag = (m * 0x3F000000) if m < 2 else ((252 + m) << 22)
    sign = (nib & 8) << 28 if m != 0 else 0
    e = bits_to_f32(mag | sign)
    w_norm = f32(e * bits_to_f32((sc & 0xFF) << 23))
    w_zero = f32(f32(e * f32(2.0 ** -64)) * f32(2.0 ** -63))
    wb = bits32(w_zero) if sc == 0 else bits32(w_norm)
    if sc == 0xFF:
        wb = 0x7FC00000
    err = 0
    if sc == 0xFF:
        err |= 1 << 1
    if (wb & 0x7F800000) == 0x7F800000 and sc != 0xFF:
        err |= 1 << 3
    return wb, err


def weight_fast_bits(nib: int, sc: int) -> int:
    table = [
        0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
        0x40000000, 0x40400000, 0x40800000, 0x40C00000,
        0x00000000, 0xBF000000, 0xBF800000, 0xBFC00000,
        0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000,
    ]
    e = bits_to_f32(table[nib & 15])
    s = bits_to_f32((sc & 0xFF) << 23)
    return bits32(f32(e * s))


def _base_features(**over):
    f = {
        "family": "mxfp4", "variant": "v2",
        "arithmetic": "mxfp4_g_tree_16_8_4_2_1",
        "N": 1536, "K": 2400, "G": 75, "U": 10, "M": 1,
        "top_k": 10, "dense_bytes": 19584000, "sparse_bytes": 10380640,
        "zero_frac": 0.5, "active_pairs": 12000, "active_groups": 750,
        "imbalance_factor": 1.0, "force_any": False, "unsafe_any": False,
        "replay_risk": False, "all_scales_normal": True, "builder_error": False,
        "payload_invertible": True,
    }
    f.update(over)
    return f


def test_decision_determinism_and_prelaunch_only():
    feat = _base_features()
    cfg = {"policy": "zero_threshold", "threshold": 0.5}
    d1 = w.decide(feat, cfg)
    d2 = w.decide(dict(reversed(list(feat.items()))), cfg)
    assert d1 == d2 and d1["arm"] == "sparse"
    # equality at threshold decides sparse
    d_eq = w.decide(_base_features(zero_frac=0.5), cfg)
    assert d_eq["arm"] == "sparse"
    d_lt = w.decide(_base_features(zero_frac=0.499999), cfg)
    assert d_lt["arm"] == "dense"
    # timing fields and unknown fields are rejected as decision inputs
    for bad in ({"dense_ms": 1.0}, {"gated_ms": 1.0}, {"build_ms": 1.0},
                {"speedup": 2.0}, {"measured_ms": 1.0}, {"bogus": 1}):
        try:
            w.decide(_base_features(**bad), cfg)
            raise AssertionError("timing/unknown field accepted")
        except w.RuleError:
            pass
    # modifying a timing-like copy does not change decision (not accepted at all)
    for _ in range(20):
        assert w.decide(feat, cfg) == d1


def test_no_silent_fallback_and_edge_cases():
    feat = _base_features(builder_error=True)
    d = w.decide(feat, {"policy": "zero_threshold", "threshold": 0.0})
    assert d["status"] == "FAILED" and d["arm"] is None
    d2 = w.decide(_base_features(payload_invertible=False),
                  {"policy": "always_dense"})
    assert d2["status"] == "UNSUPPORTED" and d2["arm"] is None
    try:
        w.decide(_base_features(), {"policy": "model_cost"})
        raise AssertionError("missing params accepted")
    except w.RuleError:
        pass
    try:
        w.decide(_base_features(), {"policy": "nope"})
        raise AssertionError("unknown policy accepted")
    except w.RuleError:
        pass
    try:
        w.decide({"family": "mxfp4"}, {"policy": "always_dense"})
        raise AssertionError("missing features accepted")
    except w.RuleError:
        pass
    # empty mask (all zero): sparse has no nibble/scale work but fixed overhead
    route = w.make_route_generic([list(range(10))])
    rows = [bytearray(2400) for _ in range(10)]
    f0 = w.mxfp4_features(route, rows, 2400, 1536, "v2")
    assert f0["active_pairs"] == 0 and f0["active_groups"] == 0
    assert f0["sparse_bytes"] == 10 * 64
    assert f0["zero_frac"] == 1.0
    # full mask
    rows1 = [bytearray([1] * 2400) for _ in range(10)]
    f1 = w.mxfp4_features(route, rows1, 2400, 1536, "v2")
    assert f1["active_pairs"] == 10 * 2400
    assert f1["active_groups"] == 10 * 75
    assert f1["zero_frac"] == 0.0


def test_mask_geometry_and_unsafe_force():
    route = w.make_route_generic([list(range(10))])
    K = 2400
    s = 0.75
    rows_conc = w.masks_shared_pattern_union(route, 1, K, s, "class_concentrated")
    rows_bal = w.masks_shared_pattern_union(route, 1, K, s, "class_balanced")
    fc = w.mxfp4_features(route, rows_conc, K, 1536, "v2")
    fb = w.mxfp4_features(route, rows_bal, K, 1536, "v2")
    # same zero fraction, same active pair count, same active groups, same bytes
    for key in ("zero_frac", "active_pairs", "active_groups",
                "sparse_bytes", "dense_bytes"):
        assert fc[key] == fb[key], (key, fc[key], fb[key])
    assert fc["zero_frac"] == 0.75
    assert fc["imbalance_factor"] > 3.0
    assert 1.0 <= fb["imbalance_factor"] < 1.5
    # unsafe class escalation ORs class bits into every group
    rows = w.make_mid_masks_mxfp4(10, K, 0.85, 0xB0000000)
    clean = w.mxfp4_features(route, rows, K, 1536, "v4")
    unsafe = w.mxfp4_features(route, rows, K, 1536, "v4",
                              unsafe_classes=[0xFFFFFFFF] * 10)
    assert unsafe["active_pairs"] > clean["active_pairs"]
    assert unsafe["active_groups"] == 10 * 75
    # force mask (offline nonfinite weight bits) keeps neurons active at x=0
    rows0 = [bytearray(K) for _ in range(10)]
    force = [[0xFFFFFFFF] * 75 for _ in range(10)]
    ff = w.mxfp4_features(route, rows0, K, 1536, "v4", force_masks=force)
    assert ff["active_pairs"] == 10 * K and ff["force_any"] is True
    assert ff["zero_frac"] == 1.0
    # BF16 union / split concentration invariance
    m_i = w.bf16_activations_masks(7552, 4, 0.75, 0.85)
    m_c = w.bf16_masks_split_concentrated(7552, 4, 0.75, 0.85)
    fi = w.bf16_features(m_i, 7552, 4)
    fcc = w.bf16_features(m_c, 7552, 4)
    for key in ("active_union", "zero_frac", "sparse_bytes", "dense_bytes",
                "token_counts"):
        assert fi[key] == fcc[key], (key, fi[key], fcc[key])
    assert fi["imbalance_factor"] < 1.5
    assert fcc["imbalance_factor"] > 2.0
    # 0.0 and -0.0: -0.0 is active in BF16 mask builder (bits != 0)
    assert w.bf16_features([bytearray([1] + [0] * 127)], 128, 1)["zero_frac"] == 127 / 128


def test_threshold_fit_and_charged_cost_accounting():
    def mk(fam, variant, split, zf, dense, sparse, build, M=1, K=2400,
           T=None, rho=None):
        rec = {
            "family": fam, "variant": variant, "arithmetic": "test",
            "source": "synthetic", "split": split, "M": M, "U": 10,
            "N": 1536 if fam == "mxfp4" else 5632, "K": K,
            "G": K // 32 if fam == "mxfp4" else None, "top_k": 10,
            "s": zf, "rho": rho, "T": T, "active_union": None,
            "dense_bytes": 19584000, "sparse_bytes": int(19584000 * (1 - zf)),
            "t_dense_ms": dense, "t_sparse_ms": sparse + build,
            "t_collect_ms": build, "t_sparse_kernel_ms": sparse,
            "parity_ok": True, "build_err_recorded": True,
            "compat": {}, "raw": {},
        }
        if fam == "bf16":
            rec["active_union"] = int(K * (1 - zf))
        rec["features"] = {
            "family": fam, "variant": variant, "dense_bytes": rec["dense_bytes"],
            "sparse_bytes": rec["sparse_bytes"], "zero_frac": zf,
            "imbalance_factor": 1.0, "force_any": False, "unsafe_any": False,
            "replay_risk": False, "builder_error": False,
            "payload_invertible": True, "U": 10, "K": K,
        }
        return rec

    recs = [
        mk("mxfp4", "v2", "fit", 0.0, 0.30, 0.39, 0.05),
        mk("mxfp4", "v2", "fit", 0.5, 0.30, 0.20, 0.05),
        mk("mxfp4", "v2", "fit", 0.9, 0.30, 0.05, 0.05),
    ]
    # charged: choosing dense costs dense+build; sparse costs sparse+build
    ev = w.eval_records(recs, {"policy": "zero_threshold", "threshold": 0.5},
                        charged=True, decision_ms=0.0)
    p0, p1 = ev["points"][0], ev["points"][1]
    assert p0["arm"] == "dense"
    assert abs(p0["chosen_ms"] - (0.30 + 0.05)) < 1e-12
    assert abs(p0["harm_vs_dense"] - 0.05 / 0.30) < 1e-12
    assert p1["arm"] == "sparse"
    assert abs(p1["chosen_ms"] - (0.20 + 0.05)) < 1e-12
    # decision cost is charged on every mask-aware call
    evd = w.eval_records(recs, {"policy": "zero_threshold", "threshold": 0.5},
                         charged=True, decision_ms=0.01)
    assert abs(evd["points"][0]["chosen_ms"] - (0.30 + 0.05 + 0.01)) < 1e-12
    assert abs(evd["points"][1]["chosen_ms"] - (0.20 + 0.05 + 0.01)) < 1e-12
    # always_dense pays no collection and no decision cost
    eva = w.eval_records(recs, {"policy": "always_dense"}, charged=True,
                         decision_ms=0.10)
    assert all(abs(p["chosen_ms"] - p["dense_ms"]) < 1e-12 for p in eva["points"])
    assert eva["summary"]["max_harm_vs_dense"] == 0.0
    # free mode omits collection on dense arm (diagnostic only)
    evf = w.eval_records(recs, {"policy": "zero_threshold", "threshold": 0.5},
                         charged=False)
    assert abs(evf["points"][0]["chosen_ms"] - 0.30) < 1e-12
    # fit threshold deterministic and selects 0.5 (fit winner at s=0.5)
    ft = w.fit_threshold(recs, "zero_frac", charged=True)
    assert ft["selected"]["threshold"] == 0.5
    assert ft["selected"]["n_sparse"] == 2


def test_model_rule_robust_and_risk():
    params = {
        "mxfp4": {
            "dense": {"a": 0.01, "b": 1.0},
            "sparse_kernel": {"a": 0.01, "b": 1.0},
            "collect": {"a": 0.005, "b": 0.0},
        }
    }
    feat = _base_features(dense_bytes=10_000_000, sparse_bytes=5_000_000)
    cfg = {"policy": "model_cost", "params": params}
    d = w.decide(feat, cfg)
    assert d["arm"] == "sparse" and abs(d["pred_dense_kernel_ms"] - 10.01) < 1e-9
    assert abs(d["pred_collect_ms"] - 0.005) < 1e-12
    # robust margin: ratio 0.8 < 1 but > c_safe(0.2)=0.667 -> dense
    feat2 = _base_features(dense_bytes=10_000_000, sparse_bytes=8_000_000)
    dr = w.decide(feat2, {"policy": "model_robust", "params": params,
                          "c_safe": (1 - 0.2) / (1 + 0.2)})
    assert dr["arm"] == "dense"
    # special risk charges dense equivalent and picks dense
    feat3 = _base_features(sparse_bytes=1_000_000, unsafe_any=True)
    d3 = w.decide(feat3, cfg)
    assert d3["special_extra_ms"] > 0 and d3["arm"] == "dense"
    assert "special_risk" in d3["reason"]


def test_regret_bound_theorem_and_negative_control():
    for delta in (0.0, 0.05, 0.20):
        chk = w.verify_regret_bound(delta)
        assert chk["violations"] == 0, chk
        assert chk["grid_worst_regret"] <= chk["formula_bound"] + 1e-9, chk
        assert chk["bound_matches_boundary"], chk
    rb = w.regret_bound(0.20)
    assert abs(rb["c_safe"] - 0.8 / 1.2) < 1e-15
    assert abs(rb["regret_bound"] - ((1.2 / 0.8) ** 2 - 1)) < 1e-12
    # Negative control: no margin (c=1) lets predicted wins be true slowdowns.
    violations = 0
    delta = 0.20
    for i in range(1, 60):
        ratio = i / 10.0
        if ratio <= 1.0:
            # true S worst case high, true D low
            S_true = ratio / (1.0 - delta)
            D_true = 1.0 / (1.0 + delta)
            if S_true > D_true + 1e-15:
                violations += 1
    assert violations > 0
    rb_nomargin = w.regret_bound(delta, c=1.0)
    assert rb_nomargin["sparse_never_slower_guaranteed"] is False
    # tight bound for R=10% requires ~2.4% model accuracy
    assert 0.02 < (math.sqrt(1.1) - 1) / (math.sqrt(1.1) + 1) < 0.025


def test_arithmetic_contract_preconditions_and_naive_skip_counterexample():
    # MXFP4 fast vs slow decode parity for all normal scales and nibbles.
    for sc in range(1, 253):
        for nib in range(16):
            fb = weight_fast_bits(nib, sc)
            sb, err = weight_bits_slow(nib, sc)
            assert fb == sb, (sc, nib, hex(fb), hex(sb))
            assert err == 0 or (sb & 0x7F800000) == 0x7F800000
    # special scales are detected in the slow path and flagged.
    for sc in (0, 253, 254, 255):
        for nib in (0, 1, 7, 8, 15):
            sb, err = weight_bits_slow(nib, sc)
            if sc == 255:
                assert (sb & 0x7FC00000) == 0x7FC00000 and (err & (1 << 1))
            # fast path is only valid for normal scales; slow path reports bits
            # that can be non-finite or scale-special, hence force/checked rules.
    # Nonfinite weight with x=+0.0: skipping is wrong; force mask protects.
    w_nonfinite = bits_to_f32(0x7F800000)  # +Inf via scale 254 overflow
    w_norm_special = weight_from_panel(7, 254)  # 6 * 2^127 = Inf
    assert not math.isfinite(w_norm_special)
    acc = f32(1.0)
    x = f32(0.0)
    dense = fmaf(w_norm_special, x, acc)
    assert is_nan(dense)
    naive_skip = acc
    assert bits32(naive_skip) != bits32(dense)
    forced_eval = fmaf(w_norm_special, x, acc)
    assert is_nan(forced_eval)
    # Finite positive weight with acc=-0.0 and x=+0.0: skip changes -0 to +0.
    w_pos = f32(2.0)
    acc_neg0 = bits_to_f32(0x80000000)
    dense2 = fmaf(w_pos, x, acc_neg0)
    assert bits32(dense2) == 0x00000000
    assert bits32(acc_neg0) == 0x80000000  # skipped differs
    # replay fixes it exactly
    replay = fmaf(w_pos, x, acc_neg0)
    assert bits32(replay) == bits32(dense2)
    # BF16 expand + zero-skip with force/replay on a small deterministic chain
    def expand_bf16(u: int) -> float:
        return bits_to_f32((u & 0xFFFF) << 16)

    weights = [0x3F80, 0x0000, 0x8000, 0x7F80]  # 1, +0, -0, Inf
    xs = [f32(1.5), f32(0.0), f32(-0.0), f32(0.0)]
    dense_chain = f32(0.0)
    for wu, xv in zip(weights, xs):
        dense_chain = fmaf(expand_bf16(wu), xv, dense_chain)
    assert math.isnan(dense_chain)  # Inf * +0 produces NaN
    # gated skip without force would skip the +0 terms and miss NaN
    gated_naive = f32(0.0)
    for wu, xv in zip(weights, xs):
        if bits32(xv) != 0:
            gated_naive = fmaf(expand_bf16(wu), xv, gated_naive)
    assert bits32(gated_naive) != bits32(dense_chain)
    # force mask for non-finite weight column keeps the zero term evaluated
    gated_forced = f32(0.0)
    force = (weights[3] & 0x7F80) == 0x7F80
    for i, (wu, xv) in enumerate(zip(weights, xs)):
        if bits32(xv) != 0 or (i == 3 and force):
            gated_forced = fmaf(expand_bf16(wu), xv, gated_forced)
    assert is_nan(gated_forced)


def test_mask_replay_against_inputs(inputs):
    if inputs is None:
        return
    ver = w.verify_inputs(inputs)
    assert ver["manifest_pin"] == w.PIN
    recs, _ = w.load_all_records(inputs)
    checks = w.attach_features_and_verify(recs)
    assert checks["mxfp4_bytes_mismatch"] == 0, checks
    assert checks["mxfp4_zero_mismatch"] == 0, checks
    assert checks["bf16_active_mismatch"] == 0, checks
    assert checks["bf16_bytes_mismatch"] == 0, checks
    assert checks["mxfp4_checked"] == 54, checks
    assert checks["bf16_checked"] == 92, checks
    assert all(r["parity_ok"] for r in recs), "parity failure in inputs"


def test_decision_cost_measured():
    feat = _base_features()
    cfg = {"policy": "zero_threshold", "threshold": 0.5}
    t0 = time.perf_counter_ns()
    for _ in range(200):
        w.decide(feat, cfg)
    dt = time.perf_counter_ns() - t0
    assert dt > 0 and dt / 200 < 5_000_000  # <5 ms/call; actual reported

    mc = w.measure_decision_cost(feat, cfg, reps=200)
    assert mc["python_decision_ns_per_call"] > 0


def run_all(inputs=None) -> int:
    tests = [
        ("decision_determinism_prelaunch", lambda: test_decision_determinism_and_prelaunch_only()),
        ("no_silent_fallback_edges", test_no_silent_fallback_and_edge_cases),
        ("mask_geometry_unsafe_force", test_mask_geometry_and_unsafe_force),
        ("threshold_fit_charged_cost", test_threshold_fit_and_charged_cost_accounting),
        ("model_rule_robust_risk", test_model_rule_robust_and_risk),
        ("regret_bound_theorem", test_regret_bound_theorem_and_negative_control),
        ("arithmetic_contract_preconditions",
         test_arithmetic_contract_preconditions_and_naive_skip_counterexample),
        ("decision_cost_measured", test_decision_cost_measured),
    ]
    if inputs is not None:
        tests.append(("inputs_replay_verification",
                      lambda: test_mask_replay_against_inputs(inputs)))
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"SELFTEST_PASS tests={len(tests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
