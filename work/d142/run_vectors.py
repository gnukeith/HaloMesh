# SPDX-License-Identifier: Apache-2.0
"""Run static D1 vectors against native_oracle.py.

Host CPU only, stdlib only. Optional glibc cross-checks (`fmaf`, `tanhf`)
are attempted via ctypes; failures are reported, not hidden.

Usage (from work/d142, under assigned core/lock):
  python3 run_vectors.py
  python3 run_vectors.py --no-libm
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import sys
from pathlib import Path
from typing import Any

import native_oracle as o

PIN = "d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59"
VECTORS_PATH = Path(__file__).with_name("vectors.json")

# Independent literal anchors from source arithmetic / IEEE bit facts.
KNOWN = {
    ("act_y_1_0", "dense_bf16"): "0x3f7f",
    ("act_y_1_0", "routed_bf16"): "0x3f80",
    ("act_y_2_0", "dense_bf16"): "0x407d",
    ("act_y_2_0", "routed_bf16"): "0x407e",
    ("act_y_neg_zero", "dense_bf16"): "0x0000",
    ("act_y_pos_inf", "dense_bf16"): "0x4380",
    ("act_y_neg_inf", "dense_bf16"): "0x0000",
    ("act_y_qnan", "dense_bf16"): "0x7fc0",
    ("deq_code8_sc127_native_neg_zero", "native_bf16"): "0x8000",
    ("deq_code8_sc127_native_neg_zero", "ggml_canonical_bf16"): "0x0000",
    ("deq_code2_sc255_native_inf_vs_qnan", "native_bf16"): "0x7f80",
    ("deq_code2_sc255_native_inf_vs_qnan", "ggml_canonical_bf16"): "0x7fc0",
    ("w2_signed_zero_clearing_skip", "dense_bf16"): "0x0000",
    ("w2_signed_zero_clearing_skip", "naive_skip_zero_bf16"): "0x8000",
    ("w2_signed_zero_weight_native_vs_ggml", "dense_bf16"): "0x8000",
    ("w2_signed_zero_weight_native_vs_ggml", "ggml_canonical_dense_bf16"): "0x0000",
    ("residual_fused_vs_python_update_pos", "fused_bf16"): ["0x4001"],
    ("residual_fused_vs_python_update_pos", "python_fallback_bf16"): ["0x4000"],
    ("accum_order_cancel_order", "seq_fma_bf16"): "0x0000",
    ("accum_order_cancel_order", "reordered_bf16"): "0x3f80",
}


def h32(u: int) -> str:
    return f"0x{u & 0xFFFFFFFF:08x}"


def h16(u: int) -> str:
    return f"0x{u & 0xFFFF:04x}"


def parse_u32(s: str) -> int:
    return int(s, 16) & 0xFFFFFFFF


def parse_u16(s: str) -> int:
    return int(s, 16) & 0xFFFF


def bits_equal(a: int, b: int, nan_ok: bool = True) -> bool:
    if a == b:
        return True
    if nan_ok and o.is_nan_bits(a) and o.is_nan_bits(b):
        return True
    return False


class LibM:
    def __init__(self):
        self.ok = True
        try:
            lib = ctypes.CDLL("libm.so.6")
            self.fmaf = lib.fmaf
            self.fmaf.argtypes = [ctypes.c_float] * 3
            self.fmaf.restype = ctypes.c_float
            self.tanhf = lib.tanhf
            self.tanhf.argtypes = [ctypes.c_float]
            self.tanhf.restype = ctypes.c_float
        except Exception as exc:  # pragma: no cover - depends on host libm
            self.ok = False
            self.error = str(exc)

    def fma_bits(self, ab: int, bb: int, cb: int) -> int:
        a = o.bits_to_f32(ab)
        b = o.bits_to_f32(bb)
        c = o.bits_to_f32(cb)
        r = self.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c))
        return o.f32_to_bits(float(r))

    def tanhf_bits(self, xb: int) -> int:
        x = o.bits_to_f32(xb)
        r = self.tanhf(ctypes.c_float(x))
        return o.f32_to_bits(float(r))


def check_list(errors: list[str], label: str, got: Any, exp: Any):
    if got != exp:
        errors.append(f"{label}: got {got!r} expected {exp!r}")


def eval_vector(v: dict[str, Any], libm: LibM | None) -> tuple[bool, list[str], list[str]]:
    """Return (ok, errors, stats)."""
    errs: list[str] = []
    stats: list[str] = []
    cat = v["category"]
    inputs = v["inputs"]
    exp = v["expect"]
    rivals = v.get("rivals", {})

    if cat == "fma_primitive":
        a, b, c = parse_u32(inputs["a"]), parse_u32(inputs["b"]), parse_u32(inputs["c"])
        got = o.fma32_bits(a, b, c)
        expb = parse_u32(exp["result_f32"])
        if not bits_equal(got, expb):
            errs.append(f"fma result got {h32(got)} expected {h32(expb)}")
        if libm and libm.ok:
            lb = libm.fma_bits(a, b, c)
            if not bits_equal(got, lb):
                errs.append(f"libm fmaf mismatch got {h32(got)} libm {h32(lb)}")
            stats.append("libm_fma")

    elif cat == "activation":
        y = parse_u16(inputs["y_bf16"])
        clamped = o.f32_to_bits(o.bits_to_f32(o.clamped_fp32(y)))
        check_list(errs, "clamped_f32", h32(clamped), exp["clamped_f32"])
        dense = o.dense_activation(y)
        check_list(errs, "dense_bf16", h16(dense), exp["dense_bf16"])
        routed = o.routed_activation(y)
        check_list(errs, "routed_bf16", h16(routed), exp["routed_bf16"])
        f32v = o.dense_activation_f32_research_variant(y)
        check_list(errs, "research_f32", h32(f32v), exp["research_f32"])
        if "dense_plain_relu2_bf16" in exp:
            plain = o.dense_activation_plain_relu2_variant(y)
            check_list(errs, "dense_plain_relu2_bf16", h16(plain), exp["dense_plain_relu2_bf16"])
            if "dense_plain_relu2_differs" in rivals:
                check_list(errs, "rival dense_plain_relu2_differs",
                           plain != dense, rivals["dense_plain_relu2_differs"])
        if "routed_naive_fmax_bf16" in exp:
            nf = o.routed_activation_naive_fmax_variant(y)
            check_list(errs, "routed_naive_fmax_bf16", h16(nf), exp["routed_naive_fmax_bf16"])
            check_list(errs, "rival naive_fmax_differs", nf != routed, rivals["naive_fmax_differs"])
        if libm and libm.ok and not o.is_nan_bits(clamped):
            yf = o.bf16_bits_to_float(y)
            xb = o.f32_to_bits(o.mul32(yf, o.INV_CLAMP_SCALE))
            t = libm.tanhf_bits(xb)
            if not o.is_nan_bits(t):
                c_libm = o.f32_to_bits(o.mul32(o.CLAMP_SCALE, o.bits_to_f32(t)))
                if c_libm != clamped:
                    errs.append(f"libm tanhf clamp mismatch got {h32(clamped)} libm {h32(c_libm)}")
                stats.append("libm_tanh")

    elif cat == "dequant":
        code, sc = inputs["code"], inputs["scale"]
        n = o.dequant_mxfp4_weight_bf16_native(code, sc)
        g = o.dequant_mxfp4_weight_bf16_ggml_canonical(code, sc)
        check_list(errs, "native_bf16", h16(n), exp["native_bf16"])
        check_list(errs, "ggml_canonical_bf16", h16(g), exp["ggml_canonical_bf16"])

    elif cat == "dequant_row_order":
        K = inputs["K"]
        nib = bytes.fromhex(inputs["nibbles_hex"])
        sc = bytes.fromhex(inputs["scales_hex"])
        w = o.dequant_mxfp4_weights_bf16(nib, sc, K)
        got = [h16(w[0]), h16(w[1])]
        check_list(errs, "first_two_bf16", got, exp["first_two_bf16"])
        if "swapped_high_first" in rivals:
            check_list(errs, "rival swapped_high_first", rivals["swapped_high_first"], got[::-1])

    elif cat == "w2_row":
        K = inputs["K"]
        nib = bytes.fromhex(inputs["nibbles_hex"])
        sc = bytes.fromhex(inputs["scales_hex"])
        x = [parse_u32(s) for s in inputs["x_f32"]]
        dense_acc = o.dot_mxfp4_row_seq(nib, sc, x, K, out_bf16=False)
        dense_bf = o.bf16_bits_from_f32_bits(dense_acc)
        check_list(errs, "dense_bf16", h16(dense_bf), exp["dense_bf16"])
        check_list(errs, "dense_acc_f32", h32(dense_acc), exp["dense_acc_f32"])
        if "naive_skip_zero_bf16" in exp or "naive_skip_acc_f32" in exp:
            w_row = o.dequant_mxfp4_weights_bf16(nib, sc, K)
            acc = 0
            for w, xb in zip(w_row, x):
                if (xb & 0x7FFFFFFF) == 0:
                    continue
                acc = o.fma32_bits(o.bf16_bits_to_f32_bits(w), xb, acc)
            if "naive_skip_zero_bf16" in exp:
                check_list(errs, "naive_skip_zero_bf16", h16(o.bf16_bits_from_f32_bits(acc)),
                           exp["naive_skip_zero_bf16"])
            if "naive_skip_acc_f32" in exp:
                check_list(errs, "naive_skip_acc_f32", h32(acc), exp["naive_skip_acc_f32"])
            if "naive_skip_differs" in rivals:
                check_list(errs, "rival naive_skip_differs",
                           o.bf16_bits_from_f32_bits(acc) != dense_bf,
                           rivals["naive_skip_differs"])
        if "ggml_canonical_dense_bf16" in exp:
            ggml_acc = o.dot_mxfp4_row_seq(
                nib, sc, x, K, weights_fn=o.dequant_mxfp4_weight_bf16_ggml_canonical,
                out_bf16=False)
            ggml_bf = o.bf16_bits_from_f32_bits(ggml_acc)
            check_list(errs, "ggml_canonical_dense_bf16", h16(ggml_bf),
                       exp["ggml_canonical_dense_bf16"])
            if "ggml_canonical_differs" in rivals:
                check_list(errs, "rival ggml_canonical_differs", ggml_bf != dense_bf,
                           rivals["ggml_canonical_differs"])
        if "positive_only_skip_bf16" in rivals:
            # skip any lane not strictly positive (including NaN and -0)
            w_row = o.dequant_mxfp4_weights_bf16(nib, sc, K)
            acc = 0
            for w, xb in zip(w_row, x):
                if not (o.bits_to_f32(xb) > 0.0):
                    continue
                acc = o.fma32_bits(o.bf16_bits_to_f32_bits(w), xb, acc)
            got = o.bf16_bits_from_f32_bits(acc)
            check_list(errs, "rival positive_only_skip_bf16", h16(got),
                       rivals["positive_only_skip_bf16"])
            check_list(errs, "rival positive_only_skip_differs", got != dense_bf, True)

    elif cat == "residual":
        streams = [parse_u16(s) for s in inputs["streams_bf16"]]
        upd = parse_u16(inputs["update_bf16"])
        extra = None if inputs["extra_update_bf16"] is None else parse_u16(inputs["extra_update_bf16"])
        wlb = [parse_u32(s) for s in inputs["write_logit_f32"]]
        rlb = [parse_u32(s) for s in inputs["retention_logit_f32"]]
        mf = inputs["max_forget"]
        f = o.wide_write_fused(streams, upd, extra, wlb, rlb, mf)
        p = o.wide_write_python_fallback(streams, upd, extra, wlb, rlb, mf)
        check_list(errs, "fused_bf16", [h16(x) for x in f], exp["fused_bf16"])
        check_list(errs, "python_fallback_bf16", [h16(x) for x in p], exp["python_fallback_bf16"])
        if "fused_vs_fallback_differs" in rivals:
            check_list(errs, "rival fused_vs_fallback_differs", f != p,
                       rivals["fused_vs_fallback_differs"])

    elif cat in ("dense_step", "shared_step"):
        x = [parse_u32(s) for s in inputs["x_f32"]]
        w1 = [[parse_u16(v) for v in row] for row in inputs["w1_rows_bf16"]]
        w2 = [[parse_u16(v) for v in row] for row in inputs["w2_rows_bf16"]]
        streams = [parse_u16(s) for s in inputs["streams_bf16"]]
        wlb = [parse_u32(s) for s in inputs["write_logit_f32"]]
        rlb = [parse_u32(s) for s in inputs["retention_logit_f32"]]
        mf = inputs["max_forget"]
        out = o.dense_mlp_step(x, w1, w2, streams, wlb, rlb, mf, "fused", "dense")
        pyout = o.dense_mlp_step(x, w1, w2, streams, wlb, rlb, mf, "python", "dense")
        check_list(errs, "w1_bf16", [h16(v) for v in out["w1_bf16_bits"]], exp["w1_bf16"])
        check_list(errs, "activation_bf16", [h16(v) for v in out["activation_bf16_bits"]],
                   exp["activation_bf16"])
        check_list(errs, "w2_bf16", [h16(v) for v in out["w2_bf16_bits"]], exp["w2_bf16"])
        check_list(errs, "residual_fused_bf16",
                   [h16(v) for v in out["residual_streams_bf16_bits"]],
                   exp["residual_fused_bf16"])
        check_list(errs, "residual_python_bf16",
                   [h16(v) for v in pyout["residual_streams_bf16_bits"]],
                   exp["residual_python_bf16"])
        # rival routed activation on the same W1 values
        routed_act = [o.routed_activation(v) for v in out["w1_bf16_bits"]]
        routed_w2 = [
            o.dot_bf16_seq(row, [o.bf16_bits_to_f32_bits(v) for v in routed_act])
            for row in w2
        ]
        check_list(errs, "routed_activation_rival_bf16",
                   [h16(v) for v in routed_act], exp["routed_activation_rival_bf16"])
        check_list(errs, "routed_w2_rival_bf16", [h16(v) for v in routed_w2],
                   exp["routed_w2_rival_bf16"])
        if "routed_activation_differs" in rivals:
            check_list(errs, "rival routed_activation_differs",
                       routed_act != out["activation_bf16_bits"],
                       rivals["routed_activation_differs"])
        if "residual_paths_differ" in rivals:
            check_list(errs, "rival residual_paths_differ",
                       out["residual_streams_bf16_bits"] != pyout["residual_streams_bf16_bits"],
                       rivals["residual_paths_differ"])

    elif cat == "routed_step":
        K1, K2 = inputs["K1"], inputs["K2"]
        x = [parse_u32(s) for s in inputs["x_f32"]]
        w1n = [bytes.fromhex(s) for s in inputs["w1_nibbles_hex"]]
        w1s = [bytes.fromhex(s) for s in inputs["w1_scales_hex"]]
        w2n = [bytes.fromhex(s) for s in inputs["w2_nibbles_hex"]]
        w2s = [bytes.fromhex(s) for s in inputs["w2_scales_hex"]]
        out = o.routed_expert_step(x, w1n, w1s, w2n, w2s, K1, K2, "none", "native_bf16_dequant")
        cand = o.routed_expert_step(x, w1n, w1s, w2n, w2s, K1, K2,
                                    "mxfp8_candidate", "native_bf16_dequant")
        check_list(errs, "w1_bf16", [h16(v) for v in out["w1_bf16_bits"]], exp["w1_bf16"])
        check_list(errs, "activation_bf16", [h16(v) for v in out["activation_bf16_bits"]],
                   exp["activation_bf16"])
        check_list(errs, "w2_bf16", [h16(v) for v in out["w2_bf16_bits"]], exp["w2_bf16"])
        q, s = o.mxfp8_quant_candidate(
            [o.bf16_bits_to_f32_bits(v) for v in out["activation_bf16_bits"]]
        )
        check_list(errs, "candidate_qbits", q, exp["candidate_qbits"])
        check_list(errs, "candidate_sbits", s, exp["candidate_sbits"])
        check_list(errs, "candidate_w2_bf16", [h16(v) for v in cand["w2_bf16_bits"]],
                   exp["candidate_w2_bf16"])
        if "candidate_differs_w2" in rivals:
            check_list(errs, "rival candidate_differs_w2",
                       cand["w2_bf16_bits"] != out["w2_bf16_bits"],
                       rivals["candidate_differs_w2"])

    elif cat == "routed_w1_scales":
        K = inputs["K"]
        x = [parse_u32(s) for s in inputs["x_f32"]]
        w1n = [bytes.fromhex(s) for s in inputs["w1_nibbles_hex"]]
        w1s = [bytes.fromhex(s) for s in inputs["w1_scales_hex"]]
        native = [o.dot_mxfp4_row_seq(nib, sc, x, K) for nib, sc in zip(w1n, w1s)]
        ggml = [o.dot_mxfp4_row_seq(nib, sc, x, K,
                                    weights_fn=o.dequant_mxfp4_weight_bf16_ggml_canonical)
                for nib, sc in zip(w1n, w1s)]
        act_n = [o.routed_activation(v) for v in native]
        act_g = [o.routed_activation(v) for v in ggml]
        check_list(errs, "w1_native_bf16", [h16(v) for v in native],
                   exp["w1_native_bf16"])
        check_list(errs, "w1_ggml_canonical_bf16", [h16(v) for v in ggml],
                   exp["w1_ggml_canonical_bf16"])
        check_list(errs, "activation_native_bf16", [h16(v) for v in act_n],
                   exp["activation_native_bf16"])
        check_list(errs, "activation_ggml_bf16", [h16(v) for v in act_g],
                   exp["activation_ggml_bf16"])
        if "w1_special_dequant_differs" in rivals:
            check_list(errs, "rival w1_special_dequant_differs", native != ggml,
                       rivals["w1_special_dequant_differs"])

    elif cat == "accumulation":
        w = [parse_u16(s) for s in inputs["w_bf16"]]
        x = [parse_u32(s) for s in inputs["x_f32"]]
        if "w_bf16_reordered" in inputs:
            wr = [parse_u16(s) for s in inputs["w_bf16_reordered"]]
            xr = [parse_u32(s) for s in inputs["x_f32_reordered"]]
            acc = o.dot_bf16_dense_f32(w, x)
            seq = o.dot_bf16_seq(w, x)
            reo = o.dot_bf16_seq(wr, xr)
            check_list(errs, "seq_fma_f32", h32(acc), exp["seq_fma_f32"])
            check_list(errs, "seq_fma_bf16", h16(seq), exp["seq_fma_bf16"])
            check_list(errs, "reordered_bf16", h16(reo), exp["reordered_bf16"])
            if "order_changes_bf16_output" in rivals:
                check_list(errs, "rival order_changes_bf16_output", seq != reo,
                           rivals["order_changes_bf16_output"])
        else:
            seq = o.dot_bf16_seq(w, x)
            bf = o.dot_bf16_bf16_accum_variant(w, x)
            check_list(errs, "fp32_accum_bf16", h16(seq), exp["fp32_accum_bf16"])
            check_list(errs, "bf16_accum_variant_bf16", h16(bf),
                       exp["bf16_accum_variant_bf16"])
            if "fp32_vs_bf16_accum_differs" in rivals:
                check_list(errs, "rival fp32_vs_bf16_accum_differs", seq != bf,
                           rivals["fp32_vs_bf16_accum_differs"])

    elif cat == "mxfp8_candidate":
        vals = [parse_u32(s) for s in inputs["vals_f32"]]
        q, s = o.mxfp8_quant_candidate(vals)
        check_list(errs, "q_e4m3_bits", q, exp["q_e4m3_bits"])
        check_list(errs, "s_e8m0_bits", s, exp["s_e8m0_bits"])
        dq = o.dequant_mxfp8_candidate(q, s)
        check_list(errs, "dequant_f32", [h32(v) for v in dq], exp["dequant_f32"])

    elif cat == "routed_residual":
        streams = [parse_u16(s) for s in inputs["streams_bf16"]]
        upd = parse_u16(inputs["update_bf16"])
        extra = parse_u16(inputs["extra_update_bf16"])
        wlb = [parse_u32(s) for s in inputs["write_logit_f32"]]
        rlb = [parse_u32(s) for s in inputs["retention_logit_f32"]]
        mf = inputs["max_forget"]
        f = o.wide_write_fused(streams, upd, extra, wlb, rlb, mf)
        p = o.wide_write_python_fallback(streams, upd, extra, wlb, rlb, mf)
        check_list(errs, "fused_bf16", [h16(x) for x in f], exp["fused_bf16"])
        check_list(errs, "python_fallback_bf16", [h16(x) for x in p],
                   exp["python_fallback_bf16"])
        if "fused_vs_fallback_differs" in rivals:
            check_list(errs, "rival fused_vs_fallback_differs", f != p,
                       rivals["fused_vs_fallback_differs"])

    else:
        errs.append(f"unknown category {cat!r}")

    return (len(errs) == 0), errs, stats


def libm_fma_sweep(libm: LibM) -> tuple[int, int, list[str]]:
    """Deterministic cross-check outside vectors."""
    errs: list[str] = []
    count = 0
    state = 0x9E3779B97F4A7C15
    for i in range(256):
        vals = []
        for j in range(3):
            state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
            vals.append((state >> 32) & 0xFFFFFFFF)
        a, b, c = vals
        got = o.fma32_bits(a, b, c)
        lb = libm.fma_bits(a, b, c)
        count += 1
        if not bits_equal(got, lb):
            errs.append(f"fma sweep #{i}: {h32(a)} {h32(b)} {h32(c)} got {h32(got)} libm {h32(lb)}")
            if len(errs) >= 5:
                break
    return count, len(errs), errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-libm", action="store_true", help="skip glibc fmaf/tanhf cross-checks")
    args = ap.parse_args(argv)

    data = json.loads(VECTORS_PATH.read_text())
    if data.get("pin_manifest_sha256") != PIN:
        print("FAIL pin mismatch", file=sys.stderr)
        return 2
    vectors = data["vectors"]
    ids = [v["id"] for v in vectors]
    if len(ids) != len(set(ids)):
        print("FAIL duplicate vector id", file=sys.stderr)
        return 2

    # Verify literal anchors against the static file.
    by_id = {v["id"]: v for v in vectors}
    for (vid, field), want in KNOWN.items():
        got = by_id[vid]["expect"][field]
        if got != want:
            print(f"FAIL anchor {vid}.{field}: got {got!r} want {want!r}", file=sys.stderr)
            return 2

    libm = None if args.no_libm else LibM()
    if libm is not None and not libm.ok:
        print(f"WARN libm unavailable: {libm.error}")
    libm_fma_count = 0
    libm_fma_errs: list[str] = []
    if libm is not None and libm.ok:
        libm_fma_count, _sweep_errors, libm_fma_errs = libm_fma_sweep(libm)

    failures: list[str] = []
    by_cat: dict[str, int] = {}
    rival_checked = 0
    libm_tanh_checks = 0
    vector_libm_fma_checks = 0
    for v in vectors:
        ok, errs, stats = eval_vector(v, libm)
        by_cat[v["category"]] = by_cat.get(v["category"], 0) + 1
        for st in stats:
            if st == "libm_tanh":
                libm_tanh_checks += 1
            elif st == "libm_fma":
                vector_libm_fma_checks += 1
        if v.get("rivals"):
            rival_checked += sum(1 for x in v["rivals"].values() if x is True or isinstance(x, (int, float, str)))
        if not ok:
            failures.append(f"{v['id']}: " + "; ".join(errs))

    failures.extend(libm_fma_errs)

    # Tampered-vector negative control: flipping one expected bit must fail.
    tampered = copy.deepcopy(by_id["act_y_1_0"])
    tampered["expect"]["dense_bf16"] = "0x3f80"  # wrong: equals routed rival
    tok, terrs, _ = eval_vector(tampered, libm)
    tamper_caught = (not tok) and bool(terrs)

    print(f"vectors={len(vectors)} categories={len(by_cat)}")
    print("counts " + " ".join(f"{k}={by_cat[k]}" for k in sorted(by_cat)))
    print(f"rival_checks={rival_checked} tamper_caught={tamper_caught}")
    if libm is not None and libm.ok:
        print(f"libm_checks tanh={libm_tanh_checks} vector_fma={vector_libm_fma_checks} sweep_fma={libm_fma_count}")
    if failures:
        for f in failures[:20]:
            print("FAIL", f, file=sys.stderr)
        print(f"FAILURES={len(failures)}", file=sys.stderr)
        return 1
    if not tamper_caught:
        print("FAIL tamper negative control did not fail", file=sys.stderr)
        return 1
    print("PASS all vectors, negative controls, tamper check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
