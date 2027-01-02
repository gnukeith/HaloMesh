#!/usr/bin/env python3
"""me7 independent oracle.

Re-derives every expected byte of the transition from the generated shard and
the declared contract, without the loader, without any rank arithmetic from the
native side, and without reading native output to form an expectation.

  me7_oracle.py <scratch-dir> [--set key=value]...

Index independence: the head-unit column split is recomputed from the published
rule (units // ranks, the first units % ranks ranks take one extra unit,
contiguous), then cross-checked against the native descriptor dump.
Rounding independence: every fp32 operation is rounded with struct, every bf16
rounding uses an explicit tie-to-even branch, and the fused-write multiply-add
is rounded from an exact rational.
"""
import hashlib
import json
import math
import os
import struct
import sys
from fractions import Fraction

E11_EPI_SHA = "d365ab312b7de260f1938eb7319cf3e335234133994353272aedde10f7e64e82"
E11_E10_OUT_SHA = "956d53e04628051400482eaaae4a8fbf9a1d92f7482c15ad3323f8bbca783681"

KNOB_KEYS = ("wo_reduce", "wo_dot", "head_layout", "update_cast", "write_mode",
             "gate_round", "gate_sigmoid", "read_mode", "mix_cast", "norm_mode",
             "rsqrt_mode")

MAX_FORGET = None   # set to f32(0.1) at start-up: params.json, absent from E09's Spec
NORM_EPS = None     # set to f32(1e-5) at start-up: params.json

# ---------------------------------------------------------------- fp32 / bf16


def f32(x):
    """Round a Python double to the nearest fp32 value."""
    if x != x:
        return float("nan")
    if x == float("inf") or x == float("-inf"):
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return float("inf") if x > 0 else float("-inf")


def f32_bits(x):
    if x != x:
        return 0x7FC00000
    if x == float("inf"):
        return 0x7F800000
    if x == float("-inf"):
        return 0xFF800000
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def bf16(x):
    """bf16 round-to-nearest-even of an fp32 value; NaN canonicalised to 0x7fc0."""
    u = f32_bits(x)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    low = u & 0xFFFF
    word = u >> 16
    if low > 0x8000 or (low == 0x8000 and (word & 1)):
        word += 1
    return word & 0xFFFF


def expand(word):
    return struct.unpack("<f", struct.pack("<I", (word & 0xFFFF) << 16))[0]


def sigmoid64(x):
    return f32(1.0 / (1.0 + math.exp(-x)))


def round_f32_exact(q):
    """Round an exact rational to the nearest fp32 value, ties to even."""
    if q == 0:
        return 0.0
    sign = 1.0 if q > 0 else -1.0
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while a < Fraction(2) ** e:
        e -= 1
    while a >= Fraction(2) ** (e + 1):
        e += 1
    quantum = Fraction(2) ** max(e - 23, -149)
    v = a / quantum
    n = v.numerator // v.denominator
    rem = v - n
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2 == 1):
        n += 1
    res = n * quantum
    if res >= Fraction(2) ** 128:
        return sign * float("inf")
    return sign * float(res)


def fma32(a, b, c):
    return round_f32_exact(Fraction(a) * Fraction(b) + Fraction(c))


# ------------------------------------------------------------------ shard io


def read_shard(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    hlen = struct.unpack_from("<Q", blob, 0)[0]
    head = json.loads(blob[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out = {}
    for name, info in head.items():
        if name == "__metadata__":
            continue
        lo, hi = info["data_offsets"]
        out[name] = (info["dtype"], tuple(info["shape"]), blob[base + lo:base + hi])
    return out


def words_of(entry):
    dt, shape, raw = entry
    if dt != "BF16":
        raise SystemExit("expected BF16, got %s" % dt)
    n = len(raw) // 2
    return list(struct.unpack("<%dH" % n, raw))


def read_stage_input(path, magic):
    with open(path, "rb") as fh:
        blob = fh.read()
    if blob[:4] != magic:
        raise SystemExit("bad magic in %s" % path)
    a, b, c = struct.unpack_from("<III", blob, 4)
    words = list(struct.unpack("<%dH" % ((len(blob) - 16) // 2), blob[16:]))
    return a, b, c, words


def pack_run(attn, streams, ffn):
    out = list(attn) + list(streams) + list(ffn)
    return struct.pack("<%dH" % len(out), *out)


# ------------------------------------------------------------------- splitting


def head_split(units, ranks):
    base, rem = units // ranks, units % ranks
    out, cursor = [], 0
    for r in range(ranks):
        n = base + (1 if r < rem else 0)
        out.append((cursor, n))
        cursor += n
    if cursor != units:
        raise SystemExit("split does not cover the units")
    return out


# ----------------------------------------------------------------------- stage


def rank_blocks(wo_full, dims):
    """The dense rank-local blocks the loader would fetch, rebuilt here from the
    published tensor and the ownership rule alone."""
    D, vv, Vd = dims["D"], dims["vv"], dims["Vd"]
    blocks = []
    for head_first, head_count in dims["split"]:
        col0, cols = head_first * Vd, head_count * Vd
        flat = []
        for j in range(D):
            base = j * vv + col0
            flat.extend(wo_full[base:base + cols])
        blocks.append((col0, cols, [expand(w) for w in flat]))
    return blocks


def compute_partials(heads, blocks, dims, layout):
    T, H, Vd, D, vv = dims["T"], dims["H"], dims["Vd"], dims["D"], dims["vv"]
    exact = True
    counted = 0
    partials = []
    for t in range(T):
        x = [0] * vv
        for col in range(vv):
            if layout == "dim-major":
                h, j = col % H, col // H
            else:
                h, j = col // Vd, col % Vd
            x[col] = heads[(t * H + h) * Vd + j]
        xs = [expand(w) for w in x]
        tok = []
        for col0, cols, flat in blocks:
            rows = []
            for j in range(D):
                acc = 0.0
                rowbase = j * cols
                for k in range(cols):
                    a = xs[col0 + k]
                    p = a * flat[rowbase + k]
                    if f32(p) != p:
                        exact = False
                    counted += 1
                    acc = f32(acc + f32(p))
                rows.append(acc)
            tok.append(rows)
        partials.append(tok)
    if counted != T * D * vv:
        raise SystemExit("partial product count %d != %d" % (counted, T * D * vv))
    return partials, exact


def compute_partials_transposed(heads, blocks, dims, layout):
    """The same partials with the rank-local block indexed as [cols][rows]:
    element (j,k) is read from flat index k*rows + j, which stays inside the
    block for every rank."""
    T, H, Vd, D, vv = dims["T"], dims["H"], dims["Vd"], dims["D"], dims["vv"]
    partials = []
    for t in range(T):
        x = [0] * vv
        for col in range(vv):
            if layout == "dim-major":
                h, j = col % H, col // H
            else:
                h, j = col // Vd, col % Vd
            x[col] = heads[(t * H + h) * Vd + j]
        xs = [expand(w) for w in x]
        tok = []
        for col0, cols, flat in blocks:
            rows = []
            for j in range(D):
                acc = 0.0
                for k in range(cols):
                    a = xs[col0 + k]
                    w = flat[k * D + j]
                    acc = f32(acc + f32(a * w))
                rows.append(acc)
            tok.append(rows)
        partials.append(tok)
    return partials


def gate_values(glue, knobs, poison, R):
    wf, rf, rd, wf_raw, rf_raw = [], [], [], [], []
    for s in range(R):
        if poison == "swap-connections":
            wl, rl, dl = glue["ffn_write"][s], glue["ffn_retention"][s], glue["attn_read"][s]
        elif poison == "swap-write-read":
            wl, rl, dl = glue["attn_read"][s], glue["attn_retention"][s], glue["ffn_read"][s]
        else:
            wl, rl, dl = glue["attn_write"][s], glue["attn_retention"][s], glue["ffn_read"][s]
        sw = sigmoid64(expand(wl))
        sr = sigmoid64(-expand(rl))
        wraw = f32(2.0 * sw)
        rraw = f32(1.0 - f32(MAX_FORGET * sr))
        rd.append(sigmoid64(expand(dl)))
        wf_raw.append(wraw)
        rf_raw.append(rraw)
        round_gates = knobs["gate_round"] == "bf16" and poison != "gate-fp32"
        wf.append(expand(bf16(wraw)) if round_gates else wraw)
        rf.append(expand(bf16(rraw)) if round_gates else rraw)
    return wf, rf, rd, wf_raw, rf_raw


def stage(streams_in, partials, glue, knobs, poison, dims):
    T, D, R = dims["T"], dims["D"], dims["R"]
    wf, rf, rd, wf_raw, rf_raw = gate_values(glue, knobs, poison, R)
    attn_out, streams_out, ffn_in = [], [], []
    read_exact = True
    read_counted = 0
    for t in range(T):
        part = partials[t]
        red = []
        for j in range(D):
            p0, p1, p2 = part[0][j], part[1][j], part[2][j]
            if poison == "partial-bf16":
                q0, q1, q2 = expand(bf16(p0)), expand(bf16(p1)), expand(bf16(p2))
                y = f32(f32(q0 + q1) + q2)
            elif knobs["wo_reduce"] == "bf16-elementwise":
                q0, q1, q2 = expand(bf16(p0)), expand(bf16(p1)), expand(bf16(p2))
                y = expand(bf16(f32(expand(bf16(f32(q0 + q1))) + q2)))
            elif knobs["wo_reduce"] == "descending":
                y = f32(f32(p2 + p1) + p0)
            elif knobs["wo_reduce"] == "tree":
                y = f32(p0 + f32(p1 + p2))
            else:
                y = f32(f32(p0 + p1) + p2)
            red.append(y)
            attn_out.append(bf16(y))

        carry = knobs["update_cast"] == "fp32-carry" or poison == "update-fp32"
        new = [0] * (R * D)
        for s in range(R):
            for j in range(D):
                xo = expand(streams_in[(t * R + s) * D + j])
                u = red[j] if carry else expand(attn_out[t * D + j])
                if knobs["write_mode"] == "fused-fp32":
                    keep = f32(xo * rf_raw[s])
                    ns = bf16(fma32(u, wf_raw[s], keep))
                elif knobs["write_mode"] == "op-by-op-bf16":
                    keep = expand(bf16(f32(xo * rf[s])))
                    add = expand(bf16(f32(u * wf[s])))
                    ns = bf16(f32(keep + add))
                else:
                    keep = expand(bf16(f32(xo * rf[s])))
                    ns = bf16(f32(keep + f32(u * wf[s])))
                new[s * D + j] = ns
        streams_out.extend(new)

        mix = [0.0] * D
        for s in range(R):
            fp32_factor = knobs["read_mode"] == "fp32-factor" or poison == "factor-fp32"
            f = rd[s] if fp32_factor else expand(bf16(rd[s]))
            for j in range(D):
                if poison == "stale-read-stream" and s == 1:
                    xs = expand(streams_in[(t * R + s) * D + j])
                else:
                    xs = expand(new[s * D + j])
                p = f * xs
                if f32(p) != p:
                    read_exact = False
                read_counted += 1
                mix[j] = f32(mix[j] + f32(p))

        keep_mix = knobs["mix_cast"] == "fp32" or poison == "mix-fp32"
        xb = [mix[j] if keep_mix else expand(bf16(mix[j])) for j in range(D)]
        v = 0.0
        for j in range(D):
            v = f32(v + f32(xb[j] * xb[j]))
        v = f32(v / float(D))
        if knobs["rsqrt_mode"] == "fp32":
            r = f32(1.0 / f32(math.sqrt(f32(v + NORM_EPS))))
        else:
            r = f32(1.0 / math.sqrt(f32(v + NORM_EPS)))
        round_first = (knobs["norm_mode"] == "round-before-weight"
                       or poison == "norm-round-before-weight")
        for j in range(D):
            scaled = f32(xb[j] * r)
            w = expand(glue["ffn_norm"][j])
            if round_first:
                ffn_in.append(bf16(f32(expand(bf16(scaled)) * w)))
            else:
                ffn_in.append(bf16(f32(scaled * w)))
    if read_counted != T * R * D:
        raise SystemExit("read product count %d != %d" % (read_counted, T * R * D))
    return attn_out, streams_out, ffn_in, read_exact


# ------------------------------------------------------------------- checking


def main():
    global MAX_FORGET, NORM_EPS
    MAX_FORGET = f32(0.1)
    NORM_EPS = f32(1e-5)

    if len(sys.argv) < 2:
        print("usage: me7_oracle.py <scratch-dir> [--set key=value]...")
        return 2
    d = sys.argv[1]
    knobs = {}
    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == "--set" and i + 1 < len(sys.argv):
            k, v = sys.argv[i + 1].split("=", 1)
            knobs[k] = v
            i += 2
        else:
            print("unknown argument %s" % sys.argv[i])
            return 2
    missing = [k for k in KNOB_KEYS if k not in knobs]
    if missing:
        print("oracle refuses: unnamed decisions %s" % ", ".join(missing))
        return 3

    shard = read_shard(os.path.join(d, "me7.safetensors"))
    wo_dt, wo_shape, _ = shard["layers.0.attention.wo.weight"]
    if wo_dt != "BF16" or len(wo_shape) != 2:
        raise SystemExit("unexpected wo descriptor")
    D, vv = wo_shape
    T, H, Vd, heads = read_stage_input(os.path.join(d, "stage_in_heads.bin"), b"M7IH")
    T2, R, D2, streams_in = read_stage_input(os.path.join(d, "stage_in_streams.bin"), b"M7IS")
    if T != T2 or D != D2:
        raise SystemExit("input geometry disagreement")
    if H * Vd != vv:
        raise SystemExit("head geometry does not fill the wo input width")

    ranks = 3
    split = head_split(H, ranks)
    dims = {"T": T, "H": H, "Vd": Vd, "D": D, "vv": vv, "R": R, "split": split}

    wo_full = words_of(shard["layers.0.attention.wo.weight"])
    glue = {
        "attn_read": words_of(shard["layers.0.attention_connection.reader.read_logit"]),
        "attn_write": words_of(shard["layers.0.attention_connection.writer.write_logit"]),
        "attn_retention": words_of(
            shard["layers.0.attention_connection.writer.discount.retention_logit"]),
        "ffn_read": words_of(shard["layers.0.ffn_connection.reader.read_logit"]),
        "ffn_write": words_of(shard["layers.0.ffn_connection.writer.write_logit"]),
        "ffn_retention": words_of(
            shard["layers.0.ffn_connection.writer.discount.retention_logit"]),
        "ffn_norm": words_of(shard["layers.0.ffn_norm.weight"]),
    }
    blocks = rank_blocks(wo_full, dims)

    print("-- oracle geometry --")
    print("D=%d vv=%d heads=%d v_dim=%d tokens=%d residuals=%d ranks=%d"
          % (D, vv, H, Vd, T, R, ranks))
    print("head-unit split from the published rule: %s"
          % ", ".join("r%d heads[%d,%d)" % (r, f, f + n) for r, (f, n) in enumerate(split)))

    with open(os.path.join(d, "native_desc.txt")) as fh:
        desc = fh.read()
    ok_desc = True
    for r, (head_first, head_count) in enumerate(split):
        line = [ln for ln in desc.splitlines() if ln.startswith("wo r%d " % r)]
        if len(line) != 1:
            ok_desc = False
            continue
        ln = line[0]
        for frag in ("local[%d,%d]" % (D, head_count * Vd),
                     "start[0,%d]" % (head_first * Vd),
                     "heads[%d,%d)" % (head_first, head_first + head_count)):
            if frag not in ln:
                ok_desc = False
                print("descriptor mismatch: %s lacks %s" % (ln, frag))
    print("descriptor cross-check: %s" % ("OK" if ok_desc else "MISMATCH"))
    if not ok_desc:
        return 1

    cache = {}

    def partials_for(layout, transposed=False):
        key = (layout, transposed)
        if key not in cache:
            if transposed:
                cache[key] = (compute_partials_transposed(heads, blocks, dims, layout), True)
            else:
                cache[key] = compute_partials(heads, blocks, dims, layout)
        return cache[key]

    base_layout = "dim-major" if knobs["head_layout"] == "dim-major" else "head-major"
    base_partials, dot_exact = partials_for(base_layout)
    attn, streams, ffn, read_exact = stage(streams_in, base_partials, glue, knobs, None, dims)

    failures = []

    def check(name, got, want_words):
        blob = pack_run(*want_words)
        if got != blob:
            failures.append(name)
            print("MISMATCH %s" % name)
            return False
        print("IDENTICAL %s" % name)
        return True

    with open(os.path.join(d, "native_run.bin"), "rb") as fh:
        check("native_run.bin", fh.read(), (attn, streams, ffn))
    for name, want in (("native_attn_out.bin", attn), ("native_streams_out.bin", streams),
                       ("native_ffn_in.bin", ffn)):
        with open(os.path.join(d, name), "rb") as fh:
            got = fh.read()
        wantb = struct.pack("<%dH" % len(want), *want)
        if got != wantb:
            failures.append(name)
            print("MISMATCH %s" % name)
        else:
            print("IDENTICAL %s" % name)
    with open(os.path.join(d, "native_e11_ffn_in.bin"), "rb") as fh:
        got = fh.read()
    wantb = struct.pack("<%dH" % len(ffn), *ffn)
    if got != wantb:
        failures.append("native_e11_ffn_in.bin")
        print("MISMATCH native_e11_ffn_in.bin (E11 interface handoff)")
    else:
        print("IDENTICAL native_e11_ffn_in.bin (E11 interface handoff)")

    print("")
    print("-- oracle-predicted alternates --")
    alt_overrides = {
        "wo_reduce_bf16": {"wo_reduce": "bf16-elementwise"},
        "wo_reduce_descending": {"wo_reduce": "descending"},
        "wo_reduce_tree": {"wo_reduce": "tree"},
        "head_layout_dim_major": {"head_layout": "dim-major"},
        "update_fp32_carry": {"update_cast": "fp32-carry"},
        "write_op_by_op": {"write_mode": "op-by-op-bf16"},
        "write_fused_fp32": {"write_mode": "fused-fp32"},
        "gate_round_fp32": {"gate_round": "fp32"},
        "read_fp32_factor": {"read_mode": "fp32-factor"},
        "mix_fp32": {"mix_cast": "fp32"},
        "norm_round_before_weight": {"norm_mode": "round-before-weight"},
        "rsqrt_fp32": {"rsqrt_mode": "fp32"},
    }
    for name, over in sorted(alt_overrides.items()):
        kk = dict(knobs)
        kk.update(over)
        layout = "dim-major" if kk["head_layout"] == "dim-major" else "head-major"
        p, _ = partials_for(layout)
        a, s, f, _ = stage(streams_in, p, glue, kk, None, dims)
        with open(os.path.join(d, "native_alt_%s.bin" % name), "rb") as fh:
            check("alt " + name, fh.read(), (a, s, f))

    print("")
    print("-- fma alternates, from a checked premise --")
    print("every one of %d wo dot products exactly representable in fp32: %s"
          % (T * D * vv, dot_exact))
    print("every one of %d read products exactly representable in fp32: %s"
          % (T * R * D, read_exact))
    if not (dot_exact and read_exact):
        print("premise FAILS: the fma alternates cannot be predicted as identical")
        failures.append("fma premise")
    else:
        for name in ("wo_dot_fma", "read_fma"):
            with open(os.path.join(d, "native_alt_%s.bin" % name), "rb") as fh:
                check("alt " + name + " (premise-checked)", fh.read(), (attn, streams, ffn))
    if knobs["wo_dot"] == "fma" and not dot_exact:
        print("declared wo_dot=fma without the premise: unsound")
        failures.append("declared fma dot")
    if knobs["read_mode"] == "fma" and not read_exact:
        print("declared read_mode=fma without the premise: unsound")
        failures.append("declared fma read")

    print("")
    print("-- fp32 sigmoid alternate, from a checked margin --")
    margin_ok = True
    for s in range(R):
        for key in ("attn_write", "attn_retention", "ffn_read"):
            x = expand(glue[key][s])
            if key == "attn_retention":
                x = -x
            base = sigmoid64(x)
            words = set()
            for eps in (0.0, 2e-6, -2e-6):
                v = base * (1.0 + eps)
                if key == "attn_write":
                    v = f32(2.0 * v)
                elif key == "attn_retention":
                    v = f32(1.0 - f32(MAX_FORGET * v))
                words.add(bf16(v))
            if len(words) != 1:
                margin_ok = False
                print("gate %s[%d] has no bf16 margin" % (key, s))
    print("gate bf16 margin exceeds any fp32 sigmoid difference: %s" % margin_ok)
    if not margin_ok:
        failures.append("sigmoid margin")
    else:
        with open(os.path.join(d, "native_alt_gate_sigmoid_fp32.bin"), "rb") as fh:
            check("alt gate_sigmoid_fp32 (margin-checked)", fh.read(), (attn, streams, ffn))

    print("")
    print("-- oracle-predicted adversarial controls --")
    for poison in ("stale-read-stream", "swap-connections", "swap-write-read",
                   "head-dim-major", "update-fp32", "gate-fp32", "mix-fp32",
                   "factor-fp32", "partial-bf16", "norm-round-before-weight",
                   "wo-transposed-read"):
        layout = "dim-major" if (poison == "head-dim-major"
                                 or knobs["head_layout"] == "dim-major") else "head-major"
        p, _ = partials_for(layout, poison == "wo-transposed-read")
        a, s, f, _ = stage(streams_in, p, glue, knobs, poison, dims)
        with open(os.path.join(d, "native_poison_%s.bin" % poison), "rb") as fh:
            check("poison " + poison, fh.read(), (a, s, f))

    stale = list(streams_in)
    for t in range(1, T):
        for j in range(D):
            stale[(t * R + 1) * D + j] = streams_in[((t - 1) * R + 1) * D + j]
    p, _ = partials_for(base_layout)
    a, s, f, _ = stage(stale, p, glue, knobs, None, dims)
    with open(os.path.join(d, "native_poison_stale-fixture-stream.bin"), "rb") as fh:
        check("poison stale-fixture-stream", fh.read(), (a, s, f))

    bad = list(streams_in)
    bad[(4 * R + 1) * D + 5] = 0x7FC0
    bad[(4 * R + 1) * D + 6] = 0x7F80
    a, s, f, _ = stage(bad, p, glue, knobs, None, dims)
    with open(os.path.join(d, "native_poison_nonfinite-stream.bin"), "rb") as fh:
        check("poison nonfinite-stream", fh.read(), (a, s, f))

    print("")
    print("-- E11 regression gate (published digests) --")
    for name, want in (("native_e11_gate_epi.bin", E11_EPI_SHA),
                       ("native_e11_gate_e10_out.bin", E11_E10_OUT_SHA)):
        with open(os.path.join(d, name), "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        if got == want:
            print("MATCH      %s" % name)
        else:
            failures.append(name)
            print("MISMATCH   %s got %s want %s" % (name, got, want))

    print("")
    print("-- traffic identities --")
    with open(os.path.join(d, "native_traffic.txt")) as fh:
        lines = fh.read().splitlines()
    vals = {}
    for ln in lines:
        for part in ln.replace("per call:", "").replace("per %d tokens:" % T, "").split():
            if "=" in part:
                k, v = part.split("=")
                vals[k] = int(v)
    want = {
        "weight_bytes": D * vv * 2,
        "head_bytes": T * vv * 2,
        "stream_read": T * R * D * 2,
        "stream_write": T * R * D * 2,
        "stream_reread": T * R * D * 2,
        "reduce": T * ranks * D * 4,
        "out": T * D * 2,
        "tmp": R * 3 * 4 + T * (vv * 2 + ranks * D * 4 + D * 4 + D * 2 + D * 4),
    }
    for k, v in sorted(want.items()):
        if vals.get(k) != v:
            failures.append("traffic " + k)
            print("MISMATCH traffic %s native %s oracle %d" % (k, vals.get(k), v))
        else:
            print("OK traffic %s = %d" % (k, v))

    print("")
    if failures:
        print("ORACLE: %d FAILURES: %s" % (len(failures), ", ".join(failures)))
        return 1
    print("ORACLE: ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
