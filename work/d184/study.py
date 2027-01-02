#!/usr/bin/env python3
"""D184 discriminating study: ME10 no-replay vs e224 actual body.

All arithmetic goes through oracle.py's exact bit-level primitives.  The script
is deterministic, self-contained, and reads only the assigned Q packets.
"""
import argparse
import copy
import hashlib
import json
import os
import random
import struct
import sys
import time
import resource
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle as o

QDIRS = ("me10", "d167", "d142", "e224")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pins(qroot):
    out = {}
    for name in QDIRS:
        d = Path(qroot) / name
        manifest = d / "manifest.sha256"
        lines = manifest.read_text().splitlines()
        bad = []
        for line in lines:
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            rel = rel.strip()
            got = sha256_file(d / rel)
            if got != digest:
                bad.append(rel)
        out[name] = {
            "manifest_sha256": sha256_file(manifest),
            "entries": len([l for l in lines if l.strip()]),
            "failures": bad,
        }
        if bad:
            raise SystemExit(f"input pin failed for {name}: {bad}")
    return out


def f32_bits_from_float(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def e4m3_bits(code):
    code &= 0xFF
    sign = (code & 0x80) << 24
    m = code & 0x7F
    if m == 0x7F:
        return o.F32_QNAN
    exp = (m >> 3) & 0xF
    frac = m & 7
    val = (frac * (2.0 ** -9)) if exp == 0 else ((8 + frac) * (2.0 ** (exp - 10)))
    return sign | f32_bits_from_float(val)


E4M3_CODES = [e4m3_bits(c) for c in range(0x7F)]


def e4m3_scaled_bits(code, s):
    if (code & 0x7F) == 0x7F:
        return o.F32_QNAN
    return o.mul_exact(e4m3_bits(code), o.e8m0_bits(s))


def bf16_sample_native(rng, allow_negative=False, prefer_tiny=False):
    tiny = [0x0001, 0x0002, 0x0008, 0x0020, 0x0040, 0x007F, 0x0080, 0x0081,
            0x0100, 0x0200, 0x0400, 0x047F]
    safe = [0x0480, 0x0490, 0x0500, 0x1000, 0x2000, 0x3F80, 0x4000, 0x7F7F]
    if rng.random() < (0.75 if prefer_tiny else 0.35):
        w = rng.choice(tiny)
    else:
        w = rng.choice(safe)
    if allow_negative and rng.random() < 0.5:
        w |= 0x8000
    return w


def make_witness():
    """Minimal G=17, K=544, N=1 witness using only native BF16 activation 2^-126."""
    G = 17
    wc = [[0] * 32 for _ in range(G)]
    ws = [127] * G
    act = [[0] * 32 for _ in range(G)]
    asc = [0x3F800000] * G  # 1.0
    mask = [0] * G
    for w in range(8):
        g = w  # term1 = 2^-126 * (-1.5) = -(2^-126 + 2^-127)
        mask[g] = 1
        act[g][0] = 0x00800000  # 2^-126
        wc[g][0] = 11  # E2M1 -1.5
        g = w + 8  # term2 = 2^-126 * (+1.0) = +2^-126
        mask[g] = 1
        act[g][0] = 0x00800000
        wc[g][0] = 2  # E2M1 +1.0
    g = 16
    mask[g] = 0x55  # lanes 0,2,4,6 active
    for q in range(4):
        act[g][2 * q] = 0x00800000
        wc[g][2 * q] = 9  # E2M1 -0.5
    wc[g][1] = 2  # single dead +1 clear lane (j=1, q=0)
    for j in range(3, 32):
        if j % 2 == 1 or j >= 8:
            wc[g][j] = 8  # dead -0: does not clear negative zero
    return {"G": G, "K": 544, "N": 1, "wc": wc, "ws": ws, "act": act,
            "asc": asc, "mask": mask, "K_live": 544}


def run_witness(w):
    out = {"modes": {}}
    for mode in range(4):
        row = {}
        for pol in ("guard", "dense", "noreplay", "liveonly"):
            r = o.actual_body(w["wc"], w["ws"], w["act"], w["asc"], w["mask"],
                              mode, w["K_live"], policy=pol)
            row[pol] = {"bits": None if r["bits"] is None else hex(r["bits"]),
                        "bad": r["bad"], "written": r["written"],
                        "partial": [hex(x) for x in r["partial"]]}
        out["modes"][str(mode)] = row
    # ME10 reader with its own path, for comparison (not the matched body).
    me = {}
    for ftz in (False, True):
        for fma in (False, True):
            ok, bits, err, st = o.me10_read(
                w["act"], [127] * w["G"], w["wc"], w["ws"],
                {"selective": True, "force": [0] * w["G"], "zero_contrib": True,
                 "guard_zero": False, "strict": True, "fma": fma, "ftz": ftz})
            me[f"ftz={int(ftz)},fma={int(fma)}"] = {
                "ok": ok, "bits": None if bits is None else hex(bits),
                "error": err, "stats": st,
            }
    out["me10_reader"] = me
    return out


def minimize(w):
    out = {}
    # Group-prefix minimization over the arranged list.
    pref = []
    for G in range(1, 18):
        wg = {k: (v[:G] if isinstance(v, list) and k in ("wc", "ws", "act", "asc", "mask") else v)
              for k, v in w.items()}
        wg["G"] = G
        wg["K_live"] = G * 32
        mism = []
        for mode in range(3):
            g = o.actual_body(wg["wc"], wg["ws"], wg["act"], wg["asc"], wg["mask"],
                              mode, wg["K_live"], policy="guard")
            n = o.actual_body(wg["wc"], wg["ws"], wg["act"], wg["asc"], wg["mask"],
                              mode, wg["K_live"], policy="noreplay")
            if (g["bits"], g["bad"]) != (n["bits"], n["bad"]):
                mism.append(mode)
        pref.append({"G": G, "K": G * 32, "mismatch_modes": mism})
    out["prefix_scan"] = pref
    # Remove each group (turn it fully dead/inactive).
    rem = []
    for gidx in range(17):
        ww = copy.deepcopy(w)
        ww["wc"][gidx] = [0] * 32
        ww["act"][gidx] = [0] * 32
        ww["mask"][gidx] = 0
        bad = []
        for mode in range(3):
            a = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                              mode, ww["K_live"], policy="guard")
            b = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                              mode, ww["K_live"], policy="noreplay")
            if (a["bits"], a["bad"]) != (b["bits"], b["bad"]):
                bad.append(mode)
        rem.append({"remove_group": gidx, "mismatch_modes": bad})
    out["remove_group"] = rem
    # Remove each of the 20 active nonzero lanes.
    active = []
    for g in range(17):
        for j in range(32):
            if w["act"][g][j] & 0x7FFFFFFF:
                active.append((g, j))
    rem_lanes = []
    for (g, j) in active:
        ww = copy.deepcopy(w)
        ww["act"][g][j] = 0
        ww["mask"][g] &= ~(1 << j)
        bad = []
        for mode in range(3):
            a = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                              mode, ww["K_live"], policy="guard")
            b = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                              mode, ww["K_live"], policy="noreplay")
            if (a["bits"], a["bad"]) != (b["bits"], b["bad"]):
                bad.append(mode)
        rem_lanes.append({"remove_active": [g, j], "mismatch_modes": bad})
    out["remove_active"] = rem_lanes
    # Flip the sole dead clear lane to negative -0: guard no longer clears.
    ww = copy.deepcopy(w)
    ww["wc"][16][1] = 8
    bad = []
    for mode in range(3):
        a = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                          mode, ww["K_live"], policy="guard")
        b = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                          mode, ww["K_live"], policy="noreplay")
        if (a["bits"], a["bad"]) != (b["bits"], b["bad"]):
            bad.append(mode)
    out["flip_dead_clear_negative"] = {"mismatch_modes": bad}
    # Flip dead lane x zero sign? only for an extra control: set j=1 dead x=-0.
    ww = copy.deepcopy(w)
    ww["act"][16][1] = 0x80000000
    bad = []
    for mode in range(3):
        a = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                          mode, ww["K_live"], policy="guard")
        b = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                          mode, ww["K_live"], policy="noreplay")
        if (a["bits"], a["bad"]) != (b["bits"], b["bad"]):
            bad.append(mode)
    out["signed_dead_zero_control"] = {"mismatch_modes": bad}
    out["counts"] = {
        "groups": 17, "K_live": 544, "active_nonzero_lanes": len(active),
        "dead_clear_lanes": 1, "max_active_lanes_in_one_group": 4,
    }
    return out


def validation_matrix(w):
    rows = []

    def add(name, ww, mode=3, me10_cfg=None, notes=""):
        r = o.actual_body(ww["wc"], ww["ws"], ww["act"], ww["asc"], ww["mask"],
                          mode, ww.get("K_live"), policy="guard")
        a = [x for g in ww["act"] for x in g]
        sc = [127] * len(ww["act"])
        ok_mid, err_mid = o.validate_mid_me10(a, sc, 1, len(ww["act"]))
        me_bits = None
        me_ok = ok_mid
        me_err = err_mid
        if ok_mid:
            cfg = {"selective": True, "force": [0] * len(ww["act"]),
                   "zero_contrib": True, "guard_zero": False,
                   "strict": True, "fma": True, "ftz": False}
            if me10_cfg:
                cfg.update(me10_cfg)
            me_ok, me_bits, me_err, _ = o.me10_read(
                ww["act"], sc, ww["wc"], ww["ws"], cfg)
        rows.append({
            "case": name,
            "e224_mode": mode,
            "e224_bad": r["bad"],
            "e224_written": r["written"],
            "e224_bits": None if r["bits"] is None else hex(r["bits"]),
            "me10_validate": ok_mid,
            "me10_validate_err": err_mid,
            "me10_ok": me_ok,
            "me10_read_err": me_err,
            "me10_bits": None if me_bits is None else hex(me_bits),
            "notes": notes,
        })

    add("valid_witness", w, 3)
    add("valid_witness_daz", w, 2)
    # NaN activation at a live lane.
    ww = copy.deepcopy(w)
    ww["act"][0][0] = o.F32_QNAN
    add("nan_activation_live", ww, 3, notes="e224 rejects activity; ME10 validate_mid allows NaN")
    # +Inf activation.
    ww = copy.deepcopy(w)
    ww["act"][0][0] = o.F32_POS_INF
    add("inf_activation_live", ww, 3, notes="both reject, different interface")
    # -0 dead lane.
    ww = copy.deepcopy(w)
    ww["act"][0][1] = o.F32_NEG_ZERO
    add("neg_zero_dead_lane", ww, 3, notes="mag=0 so dead; e224 accepts")
    # -0 live lane.
    ww = copy.deepcopy(w)
    ww["act"][0][1] = o.F32_NEG_ZERO
    ww["mask"][0] |= 2
    add("neg_zero_live_lane", ww, 3, notes="e224 executes live -0; ME10 skips x==0")
    # Negative nonzero input (e224 signed input contract; not native activation).
    ww = copy.deepcopy(w)
    ww["act"][0][0] = 0xBF800000
    add("negative_nonzero_signed_input", ww, 3,
        notes="e224 signed contract accepts; native clamped_relu2 outputs are nonnegative")
    # Nonzero x where mask bit is 0.
    ww = copy.deepcopy(w)
    ww["mask"][0] &= ~1
    add("nonzero_x_with_dead_mask_bit", ww, 3,
        notes="e224 activity error; ME10 computes activity from x!=0")
    # Weight scale 255 in a fully dead group.
    ww = copy.deepcopy(w)
    ww["mask"][16] = 0
    ww["act"][16] = [0] * 32
    ww["ws"][16] = 255
    add("weight_scale_255_dead_group", ww, 3,
        notes="e224 scale error; ME10 force mask turns whole group active and yields NaN")
    # ME10 with explicit force for scale 255 dead group.
    a = [x for g in ww["act"] for x in g]
    force = o.build_force_mask_me10([ww["ws"]], 1, len(ww["act"]))
    ok, bits, err, _ = o.me10_read(
        ww["act"], [127] * len(ww["act"]), ww["wc"], ww["ws"],
        {"selective": True, "force": force, "zero_contrib": True,
         "guard_zero": False, "strict": True, "fma": True, "ftz": False})
    rows[-1]["me10_force_mask"] = [hex(x) for x in force[-1:]]
    rows[-1]["me10_forced_bits"] = None if bits is None else hex(bits)
    rows[-1]["me10_forced_ok"] = ok
    # Invalid asc values (FP32 asc contract of e224; ME10 stores E8M0 uint8).
    for label, aval in [
        ("asc_zero", 0x00000000),
        ("asc_negative", 0xBF800000),
        ("asc_one_and_half", 0x3FC00000),
        ("asc_subnormal_pow2", 0x00400000),
        ("asc_nan", 0x7FC00000),
        ("asc_inf", 0x7F800000),
    ]:
        ww = copy.deepcopy(w)
        ww["asc"][0] = aval
        add(label, ww, 3, notes="e224 asc predicate; ME10 uses E8M0 uint8 codes")
    # Tail bit tests with K_live=31, G=1, N=1.
    base = {
        "G": 1, "K": 32, "N": 1, "K_live": 31,
        "wc": [[0] * 32], "ws": [127], "act": [[0] * 32],
        "asc": [0x3F800000], "mask": [0],
    }
    t = copy.deepcopy(base)
    t["mask"][0] = 0x80000000
    add("tail_mask_bit31_set", t, 3, notes="K_live=31 tail bit rejected by e224")
    t = copy.deepcopy(base)
    t["act"][0][31] = 0x3F800000
    add("tail_nonzero_x_bit31", t, 3, notes="nonzero x at unused tail rejects")
    t = copy.deepcopy(base)
    t["act"][0][31] = 0x80000000
    add("tail_neg_zero_bit31", t, 3, notes="e224 tail accepts -0 with clear mask bit")
    # ME10 validate_mid sc=255 and strict init refusal.
    t = copy.deepcopy(base)
    ok_mid, err_mid = o.validate_mid_me10([0] * 32, [255], 1, 1)
    rows.append({
        "case": "me10_activation_scale_code_255",
        "e224_bad": None, "e224_written": None, "e224_bits": None,
        "me10_validate": ok_mid, "me10_validate_err": err_mid,
        "me10_ok": None, "me10_read_err": None, "me10_bits": None,
        "notes": "ME10 validate_mid rejects activation E8M0 code 255; e224 asc=+inf also scale error",
    })
    for label, di in [("me10_dot_init_neg_zero", 0x80000000),
                      ("me10_dot_init_negative", 0xBF800000)]:
        ok, bits, err, _ = o.me10_read(
            [[0] * 32], [127], [[0] * 32], [127],
            {"selective": True, "force": [0], "strict": True, "dot_init": di})
        rows.append({
            "case": label, "e224_bad": None, "e224_written": None,
            "e224_bits": None, "me10_validate": None,
            "me10_validate_err": None, "me10_ok": ok, "me10_read_err": err,
            "me10_bits": None if bits is None else hex(bits),
            "notes": "ME10 strict selective reader refuses non-+0 init; e224 has fixed +0 init",
        })
    # Result overflow: e224 result flag; ME10 returns nonfinite.
    ov = {
        "G": 1, "K": 32, "N": 1, "K_live": 32,
        "wc": [[7] * 32], "ws": [254], "act": [[0x43800000] * 32],
        "asc": [0x3F800000], "mask": [0xFFFFFFFF],
    }
    add("result_overflow", ov, 3, notes="e224 result flag; ME10 has no result-flag validation")
    return rows


def search_native(qroot, rng):
    results = {}
    # 1) Encoded E4M3 code x + E8M0 asc: guard statically false (x>=2^-9).
    mism_guard_dense = {m: 0 for m in range(4)}
    mism_noreplay = {m: 0 for m in range(4)}
    total = 0
    for t in range(160):
        G = rng.choice([1, 2, 4, 8, 17, 24])
        wc = [[rng.randrange(16) for _ in range(32)] for _ in range(G)]
        ws = [rng.choice([0, 1, 2, 60, 110, 127, 200, 246, 254]) for _ in range(G)]
        act = [[0] * 32 for _ in range(G)]
        asc = []
        mask = []
        for g in range(G):
            s = rng.choice([0, 1, 2, 60, 110, 127, 200, 246, 254])
            asc.append(o.e8m0_bits(s))
            m = 0
            for j in range(32):
                if rng.random() < 0.4:
                    code = rng.randrange(0, 0x7F)
                    act[g][j] = e4m3_bits(code)
                    m |= 1 << j
            mask.append(m)
        for mode in range(4):
            guard = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "guard")
            dense = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "dense")
            no = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "noreplay")
            if (guard["bits"], guard["bad"]) != (dense["bits"], dense["bad"]):
                mism_guard_dense[mode] += 1
            if (guard["bits"], guard["bad"]) != (no["bits"], no["bad"]):
                mism_noreplay[mode] += 1
        total += 1
    results["encoded_e4m3_split"] = {
        "cases": total, "guard_vs_dense": mism_guard_dense,
        "guard_vs_noreplay": mism_noreplay,
    }

    # 2) Native BF16 activation pre-scaled, mixed tiny/safe/dead.
    for label, tiny_only in [("native_bf16_mixed_random", False),
                             ("native_bf16_tiny_random", True)]:
        mism_guard_dense = {m: 0 for m in range(4)}
        mism_noreplay = {m: 0 for m in range(4)}
        total = 0
        example = None
        for t in range(200):
            G = rng.choice([1, 2, 4, 8, 17, 24])
            wc = [[rng.randrange(16) for _ in range(32)] for _ in range(G)]
            ws = [rng.choice([0, 1, 2, 60, 110, 127, 200, 246, 254]) for _ in range(G)]
            act = [[0] * 32 for _ in range(G)]
            asc = [0x3F800000] * G
            mask = []
            for g in range(G):
                m = 0
                for j in range(32):
                    if rng.random() < 0.25:
                        if tiny_only and rng.random() < 0.5:
                            wb = rng.choice([0x0001, 0x0002, 0x0020, 0x0040, 0x007F, 0x0080, 0x0081])
                        else:
                            wb = bf16_sample_native(rng)
                        if wb & 0x7FFF:
                            act[g][j] = o.bf16_to_f32_bits(wb)
                            m |= 1 << j
                # occasionally include dead/live zero lanes
                if rng.random() < 0.3:
                    m |= 1 << rng.randrange(32)
                mask.append(m)
            for mode in range(4):
                guard = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "guard")
                dense = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "dense")
                no = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "noreplay")
                if (guard["bits"], guard["bad"]) != (dense["bits"], dense["bad"]):
                    mism_guard_dense[mode] += 1
                if (guard["bits"], guard["bad"]) != (no["bits"], no["bad"]):
                    mism_noreplay[mode] += 1
                    if mode == 0 and example is None:
                        example = {"case": t, "G": G, "guard": hex(guard["bits"] or 0),
                                   "dense": hex(dense["bits"] or 0),
                                   "noreplay": hex(no["bits"] or 0)}
            total += 1
        results[label] = {
            "cases": total, "guard_vs_dense": mism_guard_dense,
            "guard_vs_noreplay": mism_noreplay, "example_mode0": example,
        }

    # 3) Above-threshold safety sets: BF16 x >= 2^-118, E4M3*scale >= 2^-122,
    #    general FP32 >= 2^-102.
    safe_cases = {}
    for label, thresh_bits, gen_kind in [
        ("bf16_ge_2^-118", 0x04800000, "bf16"),
        ("e4m3_scaled_ge_2^-122", 0x02800000, "e4m3_scaled"),
        ("fp32_ge_2^-102", 0x0C800000, "fp32"),
    ]:
        mism = {m: 0 for m in range(4)}
        total = 0
        for t in range(140):
            G = rng.choice([1, 2, 4, 8, 17, 24])
            wc = [[rng.randrange(16) for _ in range(32)] for _ in range(G)]
            ws = [rng.choice([0, 1, 2, 60, 110, 127, 200, 246, 254]) for _ in range(G)]
            act = [[0] * 32 for _ in range(G)]
            asc = [0x3F800000] * G
            mask = []
            for g in range(G):
                m = 0
                for j in range(32):
                    if rng.random() < 0.2:
                        if gen_kind == "bf16":
                            wb = rng.randrange(0x0480, 0x7F80)
                            xb = o.bf16_to_f32_bits(wb | (0x8000 if rng.random() < 0.2 else 0))
                        elif gen_kind == "e4m3_scaled":
                            while True:
                                code = rng.randrange(0, 0x7F)
                                s = rng.choice([0, 1, 2, 60, 110, 127, 200, 246, 254])
                                xb = e4m3_scaled_bits(code, s)
                                if (xb & 0x7FFFFFFF) >= thresh_bits and (xb & 0x7FFFFFFF) < 0x7F800000:
                                    break
                        else:
                            while True:
                                xb = rng.getrandbits(32)
                                if (xb & 0x7FFFFFFF) >= thresh_bits and (xb & 0x7FFFFFFF) < 0x7F800000:
                                    break
                        if (xb & 0x7FFFFFFF) >= thresh_bits:
                            act[g][j] = xb
                            m |= 1 << j
                mask.append(m)
            for mode in range(4):
                guard = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "guard")
                dense = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "dense")
                no = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "noreplay")
                if (guard["bits"], guard["bad"]) != (dense["bits"], dense["bad"]):
                    mism[mode] += 1
                if (guard["bits"], guard["bad"]) != (no["bits"], no["bad"]):
                    mism[mode] += 1
            total += 1
        safe_cases[label] = {"cases": total, "any_guard_dense_or_noreplay_mismatch": mism}
    results["above_threshold"] = safe_cases

    # 4) Structured adversarial mixed active/inactive groups, native BF16 grid.
    def structured_case(rng, signed=False, G=17):
        wc = [[0] * 32 for _ in range(G)]
        ws = [127] * G
        act = [[0] * 32 for _ in range(G)]
        asc = [0x3F800000] * G
        mask = [0] * G
        sx = 0x80800000 if signed else 0x00800000  # -2^-126 if signed input test
        for w in range(8):
            g = w
            mask[g] = 1
            act[g][0] = sx
            wc[g][0] = 3 if signed else 11   # +1.5 vs -1.5 => term1 negative
            g = w + 8
            mask[g] = 1
            act[g][0] = sx
            wc[g][0] = 10 if signed else 2   # -1.0 vs +1.0 => term2 positive
        for w in range(8):
            g = w + 16
            if g >= G:
                break
            mask[g] = 0x55
            for q in range(4):
                act[g][2 * q] = sx
                wc[g][2 * q] = 1 if signed else 9  # +0.5 vs -0.5 => -2^-127
            # one random dead positive clear lane, all other dead lanes negative
            clear = rng.choice([1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31])
            for j in range(32):
                if (mask[g] >> j) & 1:
                    continue
                wc[g][j] = 8  # -0 does not clear
            wc[g][clear] = rng.choice([0, 1, 2, 3, 4, 5, 6, 7])  # +0..+6 clears
        return wc, ws, act, asc, mask, G

    for label, signed, maxG in [("native_structured_mixed", False, 24),
                                ("signed_structured_mixed", True, 24)]:
        mgd = {m: 0 for m in range(4)}
        mnr = {m: 0 for m in range(4)}
        total = 0
        example = None
        for t in range(160):
            G = rng.choice(list(range(17, maxG + 1)))
            wc, ws, act, asc, mask, G = structured_case(rng, signed=signed, G=G)
            for mode in range(4):
                guard = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "guard")
                dense = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "dense")
                no = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "noreplay")
                if (guard["bits"], guard["bad"]) != (dense["bits"], dense["bad"]):
                    mgd[mode] += 1
                if (guard["bits"], guard["bad"]) != (no["bits"], no["bad"]):
                    mnr[mode] += 1
                    if example is None:
                        example = {
                            "case": t, "G": G, "mode": mode,
                            "guard": None if guard["bits"] is None else hex(guard["bits"]),
                            "dense": None if dense["bits"] is None else hex(dense["bits"]),
                            "noreplay": None if no["bits"] is None else hex(no["bits"]),
                        }
            total += 1
        results[label] = {
            "cases": total, "guard_vs_dense": mgd,
            "guard_vs_noreplay": mnr, "example": example,
            "scope": "structured 2 cancellation groups/wave + random mixed group(s) and clear lane; signed uses x=-2^-126 (e224 signed input, not native activation)",
        }

    # 5) Arbitrary signed FP32 input (e224 signed input contract): mode3 safety.
    mism3 = 0
    mism_flush = 0
    total = 0
    for t in range(180):
        G = rng.choice([1, 2, 8, 17])
        wc = [[rng.randrange(16) for _ in range(32)] for _ in range(G)]
        ws = [rng.choice([0, 1, 2, 127, 246, 254]) for _ in range(G)]
        act = [[0] * 32 for _ in range(G)]
        asc = [0x3F800000] * G
        mask = []
        for g in range(G):
            m = 0
            for j in range(32):
                if rng.random() < 0.25:
                    while True:
                        xb = rng.getrandbits(32)
                        if (xb & 0x7F800000) != 0x7F800000:
                            break
                    act[g][j] = xb
                    m |= 1 << j
            mask.append(m)
        for mode in range(4):
            guard = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "guard")
            dense = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "dense")
            no = o.actual_body(wc, ws, act, asc, mask, mode, G * 32, "noreplay")
            if (guard["bits"], guard["bad"]) != (dense["bits"], dense["bad"]):
                mism_flush += 1
            if (guard["bits"], guard["bad"]) != (no["bits"], no["bad"]):
                if mode == 3:
                    mism3 += 1
                else:
                    mism_flush += 1
        total += 1
    results["signed_fp32_random"] = {
        "cases": total, "mode3_mismatches": mism3,
        "flush_mode_or_guard_dense_mismatches": mism_flush,
    }
    return results


def arithmetic_path_control(rng):
    """Mode3 no-flush, all live: find actual-body vs ME10-reader arithmetic-order/FMA
    disagreement on products that are representable but sum with rounding in different
    association (zero policy is not involved)."""
    vals = {
        "L+": (e4m3_bits(0x7E), 7),   # 448 * 6 = +2688
        "L-": (e4m3_bits(0x7E), 15),  # 448 * -6 = -2688
        "t+": (e4m3_bits(0x01), 2),   # 2^-9 * 1 = +2^-9
        "1+": (e4m3_bits(0x38), 2),   # 1 * 1 = +1
        "0": (0, 0),
    }
    found = []
    for trial in range(1200):
        chains = []
        for _ in range(4):
            arr = [rng.choice(["L+", "L-"]) for _ in range(8)]
            if rng.random() < 0.8:
                arr[rng.randrange(8)] = rng.choice(["t+", "1+", "0"])
            chains.append(arr)
        wc = [[0] * 32]
        act = [[0] * 32]
        mask = [0xFFFFFFFF]
        for j in range(32):
            q = (j // 2) % 4
            c = (j // 8) * 2 + (j % 2)
            xc, w = vals[chains[q][c]]
            act[0][j] = xc
            wc[0][j] = w
            if xc == 0:
                mask[0] &= ~(1 << j)
        actual = o.actual_body(wc, [127], act, [0x3F800000], mask, 3, 32, "guard")
        if actual["bad"] != 0:
            continue
        for fma in (False, True):
            ok, bits, err, _ = o.me10_read(
                act, [127], wc, [127],
                {"selective": False, "force": [0], "zero_contrib": True,
                 "guard_zero": False, "strict": True, "fma": fma, "ftz": False})
            if ok and bits != actual["bits"]:
                found.append({
                    "trial": trial, "G": 1, "fma": fma,
                    "actual_bits": hex(actual["bits"]),
                    "me10_bits": hex(bits),
                    "chains": chains, "wc_flat": wc[0],
                    "act_flat": [hex(x) for x in act[0]], "mask": mask[0],
                    "note": "mode3, all nonzero x live; difference is arithmetic path/order only",
                })
                break
        if len(found) >= 3:
            break
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qroot", default="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    t_start = time.monotonic()
    rng = random.Random(184)
    result = {}
    result["pins"] = verify_pins(args.qroot)
    qp = Path(args.qroot)
    key_files = [
        "me10/me10_w2.hpp", "me10/REPORT.md",
        "d167/REPORT.md", "d167/results.txt",
        "d142/native_oracle.py", "d142/vectors.json",
        "e224/w2.hip", "e224/dense.hip", "e224/d5.hip",
        "e224/test_d169.cpp", "e224/panels.sh", "e224/panels.log",
    ]
    result["source_hashes"] = {rel: sha256_file(qp / rel) for rel in key_files}
    panels_log = (qp / "e224/panels.log").read_text()
    panels_sh = (qp / "e224/panels.sh").read_text()
    dense_hip = (qp / "e224/dense.hip").read_text()
    result["e224_panel_observation"] = {
        "metadata_denorm_mode_32_lines": [i + 1 for i, l in enumerate(panels_log.splitlines())
                                         if "amdhsa_float_denorm_mode_32 3" in l],
        "panels_sh_has_ieee_denorm_flag": ("-fno-gpu-flush-denormals-to-zero" in panels_sh)
                                           or ("fdenormal-fp-math" in panels_sh),
        "dense_hip_states_ieee_flags": ("-fno-gpu-flush-denormals-to-zero" in dense_hip),
        "interpretation": "metadata 3 is emitted without the IEEE-denorm flags dense.hip says are required; host mock g_mode=3 keep-both is not source evidence of hardware mode semantics",
    }

    # Self tests.
    random_mismatches = 0
    edges = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF,
             0x00800000, 0x80800000, 0x3F800000, 0xBF800000,
             0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000,
             0x00400000, 0x80400000, 0x3F000000, 0xBF000000]
    rng_st = random.Random(1840)
    vals = edges + [rng_st.getrandbits(32) for _ in range(400)]
    for _ in range(2500):
        a, b, c = rng_st.choice(vals), rng_st.choice(vals), rng_st.choice(vals)
        if o.add_exact(a, b) != o.frac_add(a, b):
            random_mismatches += 1
        if o.mul_exact(a, b) != o.frac_mul(a, b):
            random_mismatches += 1
        if o.fma_exact(a, b, c) != o.frac_fma(a, b, c):
            random_mismatches += 1
    vec_path = Path(args.qroot) / "d142" / "vectors.json"
    vec = json.loads(vec_path.read_text())
    fma_fails = 0
    fma_checked = 0
    for v in vec["vectors"]:
        if v["category"] == "fma_primitive":
            fma_checked += 1
            inp = v["inputs"]
            got = o.fma_exact(int(inp["a"], 16), int(inp["b"], 16), int(inp["c"], 16))
            if got != int(v["expect"]["result_f32"], 16):
                fma_fails += 1
    act_fails = 0
    act_checked = 0
    for v in vec["vectors"]:
        if v["category"] == "activation":
            act_checked += 1
            y = int(v["inputs"]["y_bf16"], 16)
            if o.routed_activation_bf16(y) != int(v["expect"]["routed_bf16"], 16):
                act_fails += 1
            if o.dense_activation_bf16(y) != int(v["expect"]["dense_bf16"], 16):
                act_fails += 1
    result["selftest"] = {
        "random_fraction_mismatches": random_mismatches,
        "d142_fma_vectors_checked": fma_checked,
        "d142_fma_failures": fma_fails,
        "d142_activation_vectors_checked": act_checked,
        "d142_activation_failures": act_fails,
        "asc_predicate": {
            "1.0": o.asc_bad_actual(0x3F800000),
            "2^-127": o.asc_bad_actual(0x00400000),
            "zero": o.asc_bad_actual(0),
            "-1.0": o.asc_bad_actual(0xBF800000),
            "1.5": o.asc_bad_actual(0x3FC00000),
            "NaN": o.asc_bad_actual(0x7FC00000),
            "+Inf": o.asc_bad_actual(0x7F800000),
            "subnormal_two_bits": o.asc_bad_actual(0x00000003),
        },
    }

    # Native activation reachability for the witness value 2^-126.
    act_reach = {}
    for label, fn in [("routed", o.routed_activation_bf16),
                      ("dense", o.dense_activation_bf16)]:
        y = 0x2000  # BF16 2^-63
        got = fn(y)
        act_reach[label] = {
            "preimage_bf16_y": hex(y),
            "activation_bf16": hex(got),
            "activation_f32": hex(o.bf16_to_f32_bits(got)),
            "equals_2^-126": o.bf16_to_f32_bits(got) == 0x00800000,
        }
    result["native_activation_reachability"] = act_reach

    w = make_witness()
    result["minimal_witness"] = {
        "G": w["G"], "K": w["K"], "N": w["N"], "K_live": w["K_live"],
        "description": "8 waves: term1=-1.5*2^-126, term2=+2^-126; wave0 mixed group active even j=0,2,4,6 (-0.5*2^-126) + dead j=1 (+1), other dead weights -0",
        "run": run_witness(w),
    }
    result["minimization"] = minimize(w)
    result["validation_matrix"] = validation_matrix(w)

    # Fully dead zero-contribution control (ME10's actual rule) vs naive skip.
    wd = copy.deepcopy(w)
    wd["mask"][16] = 0
    wd["act"][16] = [0] * 32
    dead_ctrl = {}
    # ME10 sequential blocks: g0=-1.5*2^-126, g1=+2^-126 -> total -2^-127 then
    # FTZ flushes total to -0; g2 is fully dead and must add +0 to clear it.
    dm = {"G": 3, "wc": [[0] * 32 for _ in range(3)], "ws": [127] * 3,
          "act": [[0] * 32 for _ in range(3)]}
    dm["act"][0][0] = 0x00800000
    dm["wc"][0][0] = 11
    dm["act"][1][0] = 0x00800000
    dm["wc"][1][0] = 2
    for ftz in (False, True):
        ok_t, bits_t, _, _ = o.me10_read(
            dm["act"], [127] * 3, dm["wc"], dm["ws"],
            {"selective": True, "force": [0] * 3, "zero_contrib": True,
             "guard_zero": False, "strict": True, "fma": True, "ftz": ftz})
        ok_f, bits_f, _, _ = o.me10_read(
            dm["act"], [127] * 3, dm["wc"], dm["ws"],
            {"selective": True, "force": [0] * 3, "zero_contrib": False,
             "guard_zero": False, "strict": True, "fma": True, "ftz": ftz})
        dead_ctrl[f"ftz={int(ftz)}"] = {
            "zero_contrib_true_bits": hex(bits_t),
            "zero_contrib_false_bits": hex(bits_f),
            "differ": bits_t != bits_f,
        }
    dead_actual = {}
    for mode in range(4):
        a = o.actual_body(wd["wc"], wd["ws"], wd["act"], wd["asc"], wd["mask"],
                          mode, wd["K_live"], "guard")
        d = o.actual_body(wd["wc"], wd["ws"], wd["act"], wd["asc"], wd["mask"],
                          mode, wd["K_live"], "dense")
        n = o.actual_body(wd["wc"], wd["ws"], wd["act"], wd["asc"], wd["mask"],
                          mode, wd["K_live"], "noreplay")
        dead_actual[str(mode)] = {
            "guard": hex(a["bits"] or 0), "dense": hex(d["bits"] or 0),
            "noreplay": hex(n["bits"] or 0),
            "all_equal": a["bits"] == d["bits"] == n["bits"],
        }
    result["fully_dead_group_control"] = {
        "me10_zero_contrib": dead_ctrl, "actual_body": dead_actual,
    }
    # Same fully inactive group with signed -0 lanes (e224 signed input; native
    # activation outputs +0 but signed zero is accepted by validation).
    wdn = copy.deepcopy(wd)
    wdn["act"][16] = [0x80000000] * 32
    dead_negzero = {}
    for mode in range(4):
        vals = []
        for pol in ("guard", "dense", "noreplay"):
            r = o.actual_body(wdn["wc"], wdn["ws"], wdn["act"], wdn["asc"], wdn["mask"],
                              mode, wdn["K_live"], pol)
            vals.append((r["bits"], r["bad"]))
        dead_negzero[str(mode)] = {
            "guard_dense_noreplay_equal": len(set(vals)) == 1,
            "bits": None if vals[0][0] is None else hex(vals[0][0]),
            "bad": vals[0][1],
        }
    result["fully_dead_negzero_group_control"] = dead_negzero

    # Explicit no-flush signed-subnormal FMA tie control (mode3 expected equal).
    tie = {
        "G": 1, "K": 32, "N": 1, "K_live": 32,
        "wc": [[1] + [0] * 31], "ws": [127],
        "act": [[0x80000001] + [0] * 31],  # -2^-149 * 0.5 = -2^-150 tie -> -0
        "asc": [0x3F800000], "mask": [1],
    }
    tie["wc"][0][1] = 2  # dead +1 clears -0 inside p under guard
    tie_modes = {}
    for mode in range(4):
        g = o.actual_body(tie["wc"], tie["ws"], tie["act"], tie["asc"], tie["mask"],
                          mode, 32, "guard")
        d = o.actual_body(tie["wc"], tie["ws"], tie["act"], tie["asc"], tie["mask"],
                          mode, 32, "dense")
        n = o.actual_body(tie["wc"], tie["ws"], tie["act"], tie["asc"], tie["mask"],
                          mode, 32, "noreplay")
        tie_modes[str(mode)] = {
            "guard": None if g["bits"] is None else hex(g["bits"]),
            "dense": None if d["bits"] is None else hex(d["bits"]),
            "noreplay": None if n["bits"] is None else hex(n["bits"]),
            "all_equal": (g["bits"], g["bad"]) == (d["bits"], d["bad"]) == (n["bits"], n["bad"]),
        }
    result["no_flush_subnormal_tie_control"] = tie_modes

    result["search"] = search_native(args.qroot, rng)
    result["arithmetic_path_control"] = arithmetic_path_control(rng)

    # Compact console report.
    print("pins ok:", {k: v["manifest_sha256"][:12] for k, v in result["pins"].items()})
    print("selftest:", result["selftest"])
    print("activation reach:", act_reach)
    print("minimal witness mode outputs:")
    for mode, row in result["minimal_witness"]["run"]["modes"].items():
        print("  mode", mode,
              "guard", row["guard"]["bits"], row["guard"]["bad"],
              "dense", row["dense"]["bits"], row["dense"]["bad"],
              "noreplay", row["noreplay"]["bits"], row["noreplay"]["bad"])
    print("minimization prefix mismatches:",
          [(x["G"], x["mismatch_modes"]) for x in result["minimization"]["prefix_scan"]])
    print("remove_group mismatches:",
          sum(1 for x in result["minimization"]["remove_group"] if x["mismatch_modes"]))
    print("remove_active mismatches:",
          sum(1 for x in result["minimization"]["remove_active"] if x["mismatch_modes"]))
    print("flip/dead controls:",
          result["minimization"]["flip_dead_clear_negative"],
          result["minimization"]["signed_dead_zero_control"])
    print("fully dead control:", result["fully_dead_group_control"])
    print("no-flush signed subnormal tie:", result["no_flush_subnormal_tie_control"])
    sr = result["search"]
    print("search encoded split guard_vs_noreplay:", sr["encoded_e4m3_split"]["guard_vs_noreplay"])
    print("search structured native guard_vs_noreplay:", sr["native_structured_mixed"]["guard_vs_noreplay"])
    print("search structured signed guard_vs_noreplay:", sr["signed_structured_mixed"]["guard_vs_noreplay"])
    print("search above-threshold mismatches:",
          {k: v["any_guard_dense_or_noreplay_mismatch"] for k, v in sr["above_threshold"].items()})
    print("search signed random:", sr["signed_fp32_random"])
    print("arithmetic path found:", len(result["arithmetic_path_control"]))
    print("e224 panel observation:", result["e224_panel_observation"])
    # Executable invariants and negative-control gate.
    wm = result["minimal_witness"]["run"]["modes"]
    for mode in ("0", "1", "2"):
        assert wm[mode]["guard"]["bits"] == "0x0", wm[mode]
        assert wm[mode]["dense"]["bits"] == "0x0", wm[mode]
        assert wm[mode]["noreplay"]["bits"] == "0x80000000", wm[mode]
        assert wm[mode]["guard"]["bad"] == wm[mode]["dense"]["bad"] == 0
    assert wm["3"]["guard"]["bits"] == wm["3"]["dense"]["bits"] == wm["3"]["noreplay"]["bits"]
    assert [x["G"] for x in result["minimization"]["prefix_scan"] if x["mismatch_modes"]] == [17]
    assert all(not x["mismatch_modes"] for x in result["minimization"]["remove_group"])
    assert all(not x["mismatch_modes"] for x in result["minimization"]["remove_active"])
    assert not result["minimization"]["flip_dead_clear_negative"]["mismatch_modes"]
    assert not result["minimization"]["signed_dead_zero_control"]["mismatch_modes"]
    assert result["minimization"]["counts"]["active_nonzero_lanes"] == 20
    assert result["fully_dead_group_control"]["me10_zero_contrib"]["ftz=1"]["differ"] is True
    assert all(v["all_equal"] for v in result["fully_dead_group_control"]["actual_body"].values())
    assert all(v["guard_dense_noreplay_equal"] for v in result["fully_dead_negzero_group_control"].values())
    search = result["search"]
    assert all(v == 0 for v in search["encoded_e4m3_split"]["guard_vs_noreplay"].values())
    assert all(v == 160 for k, v in search["native_structured_mixed"]["guard_vs_noreplay"].items()
               if k in ("0", "1", "2"))
    assert search["native_structured_mixed"]["guard_vs_noreplay"][3] == 0
    assert all(v == 160 for k, v in search["signed_structured_mixed"]["guard_vs_noreplay"].items()
               if k in ("0", "1", "2"))
    assert search["signed_structured_mixed"]["guard_vs_noreplay"][3] == 0
    assert all(all(x == 0 for x in v["any_guard_dense_or_noreplay_mismatch"].values())
               for v in search["above_threshold"].values())
    assert search["signed_fp32_random"]["mode3_mismatches"] == 0
    assert len(result["arithmetic_path_control"]) >= 1
    vm = {r["case"]: r for r in result["validation_matrix"]}
    assert (vm["nan_activation_live"]["e224_bad"] & 2) != 0
    assert vm["nan_activation_live"]["me10_validate"] is True
    assert (vm["weight_scale_255_dead_group"]["e224_bad"] & 4) != 0
    assert vm["weight_scale_255_dead_group"]["me10_forced_bits"] == "0x7fc00000"
    assert (vm["nonzero_x_with_dead_mask_bit"]["e224_bad"] & 2) != 0
    assert (vm["tail_mask_bit31_set"]["e224_bad"] & 2) != 0
    assert (vm["result_overflow"]["e224_bad"] & 8) != 0
    for bad_asc in ("asc_zero", "asc_negative", "asc_one_and_half", "asc_nan", "asc_inf"):
        assert (vm[bad_asc]["e224_bad"] & 4) != 0, bad_asc
    assert vm["asc_subnormal_pow2"]["e224_bad"] == 0
    result["negative_control_gate"] = True
    result["run_metrics"] = {
        "study_elapsed_s": round(time.monotonic() - t_start, 3),
        "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "python": sys.version.split()[0],
    }
    outpath = Path(args.out)
    outpath.write_text(json.dumps(result, indent=1))
    ce = {
        "N": 1, "G": w["G"], "K": w["K"], "K_live": w["K_live"],
        "asc_bits_hex": [hex(x) for x in w["asc"]],
        "weight_scale_codes": w["ws"],
        "weight_codes": w["wc"],
        "activation_bits_hex": [[hex(x) for x in row] for row in w["act"]],
        "mask_hex": [hex(x) for x in w["mask"]],
        "active_nonzero_lanes": result["minimization"]["counts"]["active_nonzero_lanes"],
        "expected": {
            "modes_0_1_2": {
                "guard_dense_bits": "0x00000000",
                "noreplay_matched_bits": "0x80000000",
                "bad": 0,
            },
            "mode_3": {
                "guard_dense_noreplay_bits": "0x81c00000",
                "bad": 0,
            },
        },
        "note": "Minimal G=17 witness; 8 waves x (term1=-1.5*2^-126, term2=+2^-126) plus mixed group16 with active j=0,2,4,6 (-0.5*2^-126) and dead clear j=1 (+1), other dead weights -0.",
    }
    cepath = Path("counterexample.json")
    cepath.write_text(json.dumps(ce, indent=1))
    print("wrote", outpath, "and", cepath)
    clean = (random_mismatches == 0 and fma_fails == 0 and act_fails == 0)
    if not clean:
        raise SystemExit("oracle self-test failed")
    if not all(act_reach[k]["equals_2^-126"] for k in act_reach):
        raise SystemExit("native activation witness reachability failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
