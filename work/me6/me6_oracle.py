#!/usr/bin/env python3
"""ME6 oracle: generates the fixture, then verifies the bridge independently.

The oracle never reads native output to form an expectation.  It parses the
published safetensors header itself, reads params.json, re-derives the
published row layout, the fused stacking orders, the per-rank head ranges and
the packed per-head map, recomputes ME2's read+norm and every projection word
from the fixture bytes, and only then compares.
"""
import hashlib
import json
import math
import os
import struct
import subprocess
import sys

# ----------------------------------------------------------------- numerics


def f32(x):
    """Round a Python double to the nearest fp32 value (round-to-nearest-even)."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def is_nan_bits(u):
    return (u & 0x7FFFFFFF) > 0x7F800000


def bf16_of(x):
    """Declared bf16 rounding: RNE, NaN canonicalised to 0x7FC0 (ME2 D5)."""
    u = bits(f32(x))
    if is_nan_bits(u):
        return 0x7FC0
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def bf16_ties_away(x):
    u = bits(f32(x))
    if is_nan_bits(u):
        return 0x7FC0
    return ((u + 0x8000) >> 16) & 0xFFFF


def bf16_f(w):
    """Expand a bf16 word to its exact fp32 value."""
    return struct.unpack("<f", struct.pack("<I", (w & 0xFFFF) << 16))[0]


def tie_kind(x):
    """-1 just below a bf16 tie, 0 exactly on it, +1 just above, 2 otherwise."""
    u = bits(f32(x))
    if is_nan_bits(u) or (u & 0x7FFFFFFF) == 0x7F800000:
        return 2
    low = u & 0xFFFF
    if low == 0x8000:
        return 0
    if low == 0x7FFF:
        return -1
    if low == 0x8001:
        return 1
    return 2


# ------------------------------------------------------------------- inputs


def read_header(path):
    """Own safetensors reader: 8-byte little-endian length, then JSON."""
    with open(path, "rb") as fh:
        blob = fh.read()
    n = struct.unpack_from("<Q", blob, 0)[0]
    head = json.loads(blob[8:8 + n].decode("utf-8"))
    return head, len(blob) - 8 - n


class Geometry:
    pass


def derive(public):
    params = json.load(open(os.path.join(public, "params.json"), "rb"))
    gdp = params["gdp"]
    g = Geometry()
    g.dim = params["dim"]
    g.heads = gdp["n_qk_heads"]
    g.qk = gdp["qk_head_dim"]
    g.v = gdp["v_head_dim"]
    g.slots = gdp["num_householder"]
    g.conv_k = gdp["conv_kernel_size"]
    g.eps = f32(params["norm_eps"])
    g.ranks = 3
    g.channels = g.qk + g.slots * (g.qk + g.v)

    hdr_path = os.path.join(public, "flash", "consolidated-00001-header.bin")
    head, payload = read_header(hdr_path)
    if payload != 0:
        raise SystemExit("expected a header-only capture")
    names = {
        "wq": "layers.0.attention.wq.weight",
        "wk": "layers.0.attention.wk.weight",
        "wv": "layers.0.attention.wv.weight",
        "gate": "layers.0.attention.wo_gate.weight",
        "decay": "layers.0.attention.w_decay.weight",
        "beta": "layers.0.attention.w_beta.weight",
        "qconv": "layers.0.attention.q_conv1d.weight",
        "kconv": "layers.0.attention.k_conv1d.weight",
        "vconv": "layers.0.attention.v_conv1d.weight",
        "onorm": "layers.0.attention.o_norm.weight",
        "alog": "layers.0.attention.decay.A_log",
        "dtbias": "layers.0.attention.decay.dt_bias",
    }
    g.names = names
    g.shape = {}
    for key, name in names.items():
        if name not in head:
            raise SystemExit("published header lacks " + name)
        entry = head[name]
        if entry["dtype"] != "BF16":
            raise SystemExit("unexpected dtype for " + name)
        shape = entry["shape"]
        if key in ("onorm", "alog", "dtbias"):
            if len(shape) != 1:
                raise SystemExit("expected a 1-D tensor for " + name)
            g.shape[key] = (shape[0], 1)
        else:
            if len(shape) != 2:
                raise SystemExit("expected a 2-D tensor for " + name)
            g.shape[key] = (shape[0], shape[1])
    # The published shapes must be exactly what the geometry implies.
    expect = {
        "wq": (g.heads * g.qk, g.dim),
        "wk": (g.heads * g.slots * g.qk, g.dim),
        "wv": (g.heads * g.slots * g.v, g.dim),
        "gate": (g.heads * g.v, g.dim),
        "decay": (g.heads, g.dim),
        "beta": (g.heads * g.slots, g.dim),
        "qconv": (g.heads * g.qk, g.conv_k),
        "kconv": (g.heads * g.slots * g.qk, g.conv_k),
        "vconv": (g.heads * g.slots * g.v, g.conv_k),
        "onorm": (g.heads * g.v, 1),
        "alog": (g.heads, 1),
        "dtbias": (g.heads, 1),
    }
    for key, want in expect.items():
        if g.shape[key] != want:
            raise SystemExit("published shape of %s is %s, expected %s"
                             % (names[key], g.shape[key], want))
    g.unit = {
        "wq": g.qk, "wk": g.slots * g.qk, "wv": g.slots * g.v, "gate": g.v,
        "decay": 1, "beta": g.slots, "qconv": g.qk, "kconv": g.slots * g.qk,
        "vconv": g.slots * g.v, "onorm": g.v, "alog": 1, "dtbias": 1,
    }
    # Declared ownership rule, re-implemented: units // ranks, the first
    # units % ranks ranks take one extra unit, contiguous.
    g.head_count = []
    g.head_first = []
    cursor = 0
    base, rem = divmod(g.heads, g.ranks)
    for r in range(g.ranks):
        n = base + (1 if r < rem else 0)
        g.head_first.append(cursor)
        g.head_count.append(n)
        cursor += n
    if cursor != g.heads:
        raise SystemExit("head split does not cover every head")
    return g


# ------------------------------------------------------------ fixture data

NV = 32
VAL = [
    0x3F80, 0xBF80, 0x3F00, 0x3E80, 0x4000, 0xC000, 0x3FC0, 0xBFC0,
    0x4020, 0xC020, 0x3FA0, 0x3F60, 0x3D80, 0xBD80, 0x3C00, 0xBC00,
    0x4100, 0xC100, 0x3E00, 0xBE00, 0x3F40, 0xBF40, 0x4040, 0xC040,
    0x3D00, 0x3B80, 0xBB80, 0x4200, 0xC200, 0x3F20, 0x3FE0, 0xBFE0,
]
if len(set(VAL)) != NV:
    raise SystemExit("value table must be distinct")

# Declared exceptional targets for the exceptional token.  A column is chosen
# only where the norm weight can actually realise the target exactly.
EXC_TOKEN = 3
TARGETS = {
    "A": 0x3F80,   # 1.0
    "C": 0x3B80,   # 2^-8
    "D": 0x3400,   # 2^-23
    "E": 0x0D80,   # 2^-100
    "F": 0x4380,   # 2^8
    "G": 0x0000,   # +0.0
}
ONE = 0x3F80


def support(t, r, dim):
    """Declared synthetic weight: three support columns per published row."""
    base = (r * 733 + t * 17) % dim
    out = []
    for k, off in enumerate((0, 1297, 2917)):
        col = (base + off) % dim
        val = VAL[(r * 7 + (r // dim) * 13 + k * 5 + t * 3) % NV]
        out.append((col, val))
    return out


def tap_word(c, k):
    h = (c * 2654435761 + k * 40503 + 12345) & 0xFFFFFFFF
    sign = (h >> 31) & 1
    exp = 120 + ((h >> 23) % 16)
    man = (h >> 7) & 0x7F
    return (sign << 15) | (exp << 7) | man


def stream_word(t, j):
    h = (t * 2246822519 + j * 3266489917 + 987654321) & 0xFFFFFFFF
    sign = (h >> 31) & 1
    exp = 121 + ((h >> 22) % 8)
    man = (h >> 9) & 0x7F
    return (sign << 15) | (exp << 7) | man


def glue_read_logit():
    return [0x3F00, 0xBF00, 0x3E80]


def glue_norm_weight(dim):
    out = []
    for j in range(dim):
        h = (j * 2654435761 + 777) & 0xFFFFFFFF
        exp = 125 + ((h >> 20) % 4)
        man = (h >> 6) & 0x7F
        out.append((exp << 7) | man)
    return out


# --------------------------------------------------------- ME2's operator


def sigmoid(x):
    return f32(1.0 / (1.0 + math.exp(-x)))


def read_norm(streams, T, R, D, read_logit, norm_weight, eps):
    """ME2's declared contract D1-D6, re-implemented."""
    factor = [bf16_f(bf16_of(sigmoid(v))) for v in read_logit]
    out = []
    r = 0.0
    for t in range(T):
        mix = []
        for j in range(D):
            acc = f32(0.0)
            for s in range(R):
                acc = f32(acc + f32(factor[s] * bf16_f(streams[(t * R + s) * D + j])))
            mix.append(bf16_f(bf16_of(acc)))
        v = f32(0.0)
        for j in range(D):
            v = f32(v + f32(mix[j] * mix[j]))
        v = f32(v / f32(D))
        r = f32(1.0 / math.sqrt(v + eps))
        for j in range(D):
            out.append(bf16_of(f32(f32(mix[j] * r) * norm_weight[j])))
    return out, r


def solve_weight(base, target_word):
    """Pick the bf16 norm weight that makes bf16(base * w) equal the target."""
    if base == 0.0 or not math.isfinite(base):
        return None
    w0 = bf16_of(bf16_f(target_word) / base)
    for cand in (w0, w0 - 1, w0 + 1, w0 - 2, w0 + 2, w0 - 3, w0 + 3):
        if 0 <= cand <= 0xFFFF and bf16_of(f32(f32(base * bf16_f(cand)))) == target_word:
            return cand
    return None


# -------------------------------------------------------------- projection


def project(rows, x, dim, ties_away=False, dense=False, skip=True):
    """Project one normed row through a list of published rows.

    The declared operator folds every column in increasing order.  A column
    whose weight is a structural +0.0 contributes +-0.0 (or NaN when x is not
    finite).  With the accumulator starting at +0.0 under RNE it can never
    become -0.0, so adding +-0.0 never changes it and such a column may be
    skipped exactly; non-finite x columns are always folded.  `skip=False`
    folds every column and is used to check that claim on a sample.
    """
    out = []
    kinds = [0, 0, 0]
    for entries in rows:
        acc = f32(0.0)
        if dense:
            for j in range(dim):
                w = entries[j]
                if skip and w == 0 and math.isfinite(x[j]):
                    continue
                acc = f32(acc + f32(bf16_f(w) * x[j]))
        else:
            for col, w in sorted(entries):
                acc = f32(acc + f32(bf16_f(w) * x[col]))
        k = tie_kind(acc)
        if k < 2:
            kinds[k + 1] += 1
        out.append(bf16_ties_away(acc) if ties_away else bf16_of(acc))
    return out, kinds


# --------------------------------------------------------------- packing


def packed_index(g, kind, slot, i):
    """A120's layout: Q | K0..K2 | V0..V2 (gdp.hpp candidate)."""
    if kind == 0:
        return i
    if kind == 1:
        return g.qk + slot * g.qk + i
    return g.qk + g.slots * g.qk + slot * g.v + i


def fused_index(g, rg, li, kind, slot, i, conv):
    if kind == 0:
        return (rg["qc"] if conv else rg["q"]) + li * g.qk + i
    if kind == 1:
        return (rg["kc"] if conv else rg["k"]) + li * g.slots * g.qk + slot * g.qk + i
    return (rg["vc"] if conv else rg["v"]) + li * g.slots * g.v + slot * g.v + i


def rank_geom(g, r):
    hc = g.head_count[r]
    rg = {"head_first": g.head_first[r], "head_count": hc, "q": 0, "k": hc * g.qk}
    rg["v"] = rg["k"] + hc * g.slots * g.qk
    rg["g"] = rg["v"] + hc * g.slots * g.v
    rg["qkv_rows"] = rg["g"] + hc * g.v
    rg["d"] = 0
    rg["b"] = hc
    rg["db_rows"] = rg["b"] + hc * g.slots
    rg["qc"] = 0
    rg["kc"] = hc * g.qk
    rg["vc"] = rg["kc"] + hc * g.slots * g.qk
    rg["conv_rows"] = rg["vc"] + hc * g.slots * g.v
    return rg


def fnv(data, h=1469598103934665603):
    for byte in data:
        h = ((h ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def tag_row(x):
    return fnv(struct.pack("<%dH" % len(x), *x))


# ------------------------------------------------------------------ bridge


def run_probe(probe, public, headers, fixture, out, extra=()):
    cmd = ([probe, "--params", os.path.join(public, "params.json"), "--fixture", fixture,
            "--out", out] + list(extra) + ["--headers"] + headers)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def read_words(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    return list(struct.unpack("<%dH" % (len(blob) // 2), blob[:len(blob) - len(blob) % 2]))


def parse_packed(path):
    with open(path, "rb") as fh:
        blob = fh.read()
    off = 0

    def u32():
        nonlocal off
        v = struct.unpack_from("<I", blob, off)[0]
        off += 4
        return v

    def u64():
        nonlocal off
        v = struct.unpack_from("<Q", blob, off)[0]
        off += 8
        return v

    def words(n):
        nonlocal off
        v = list(struct.unpack_from("<%dH" % n, blob, off))
        off += 2 * n
        return v

    if u32() != 0x3645504D:
        raise SystemExit("packed magic")
    keys = ("heads", "tokens", "dim", "qk", "v", "slots", "conv_k", "channels")
    head = {k: u32() for k in keys}
    recs = []
    for _ in range(head["tokens"] * head["heads"]):
        recs.append({"position": u32(), "tag": u64(), "x": words(head["channels"]),
                     "z": words(head["v"]), "b": words(head["slots"]), "a": words(1)[0]})
    params = []
    for _ in range(head["heads"]):
        rank = u32()
        h = u32()
        taps = [words(head["conv_k"]) for _ in range(head["channels"])]
        log_a = words(1)[0]
        bias = words(1)[0]
        weight = words(head["v"])
        params.append({"rank": rank, "head": h, "taps": taps, "log_a": log_a, "bias": bias,
                       "weight": weight})
    if off != len(blob):
        raise SystemExit("packed trailing bytes")
    return head, recs, params


def parse_summary(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                out[k] = int(v, 16) if k.endswith("fnv") else int(v)
    return out


# ------------------------------------------------------------------- main


def main():
    work, public, probe = sys.argv[1], sys.argv[2], sys.argv[3]
    g = derive(public)
    headers = sorted(os.path.join(public, "flash", n)
                     for n in os.listdir(os.path.join(public, "flash"))
                     if n.endswith("-header.bin"))
    if len(headers) != 13:
        raise SystemExit("expected 13 header captures")
    T = 4
    D = g.dim

    # ---- fixture -------------------------------------------------------
    streams = []
    for t in range(T):
        row = [stream_word(t, j) for j in range(D)]
        for _ in range(3):
            streams.extend(row)
    read_logit = [bf16_f(w) for w in glue_read_logit()]
    norm_words = glue_norm_weight(D)

    # Solve the norm weight so the exceptional token takes the declared values.
    _, r_exc = read_norm(streams, T, 3, D, read_logit, [bf16_f(w) for w in norm_words], g.eps)
    factor = [bf16_f(bf16_of(sigmoid(v))) for v in read_logit]

    def base_of(j):
        acc = f32(0.0)
        for s in range(3):
            acc = f32(acc + f32(factor[s] * bf16_f(streams[(EXC_TOKEN * 3 + s) * D + j])))
        return f32(bf16_f(bf16_of(acc)) * r_exc)

    cols = {}
    used = set()
    for name, target in TARGETS.items():
        for j in range(100, D):
            if j in used:
                continue
            w = solve_weight(base_of(j), target)
            if w is not None:
                cols[name] = j
                used.add(j)
                norm_words[j] = w
                break
        else:
            raise SystemExit("no column can realise target %s" % name)
    norm_weight = [bf16_f(w) for w in norm_words]
    normed, _ = read_norm(streams, T, 3, D, read_logit, norm_weight, g.eps)
    for name, j in cols.items():
        if normed[EXC_TOKEN * D + j] != TARGETS[name]:
            raise SystemExit("exceptional column %s did not take its target" % name)
    for w in normed:
        if not math.isfinite(bf16_f(w)):
            raise SystemExit("fixture produced a non-finite normed word")

    A, C, D_, E, F, G = (cols[k] for k in ("A", "C", "D", "E", "F", "G"))
    exc_rows = {
        ("wq", 5): [(A, ONE), (C, ONE)],                    # 1 + 2^-8: exact bf16 tie
        ("wq", 6): [(A, ONE), (C, ONE), (D_, ONE)],         # tie + 2^-23: rounds up
        ("wq", 7): [(A, ONE), (C, ONE), (D_, 0xBF80)],      # tie - 2^-23: rounds down
        ("wq", 8): [(E, 0x2180)],                           # 2^-160: fp32 underflow
        ("wq", 9): [(E, 0x2B80)],                           # 2^-140: fp32 subnormal
        ("wq", 10): [(G, 0x8000)],                          # -0.0 * 0.0
        ("wq", 11): [(F, 0x4380)],                          # 2^8 * 2^8 = 65536
    }
    overflow_row = (12, [(F, 0x7F7F)])                      # bf16 max * 2^8 -> inf

    tensors = {}
    order = ["wq", "wk", "wv", "gate", "decay", "beta"]
    for ti, key in enumerate(order):
        rows, cols_ = g.shape[key]
        sparse = []
        for r in range(rows):
            entries = support(ti, r, cols_)
            if (key, r) in exc_rows:
                entries = exc_rows[(key, r)]
            if len({c for c, _ in entries}) != len(entries):
                raise SystemExit("duplicate support column in %s row %d" % (key, r))
            sparse.append(sorted(entries))
        tensors[key] = {"rows": rows, "cols": cols_, "sparse": sparse}
    for key in ("qconv", "kconv", "vconv"):
        rows, cols_ = g.shape[key]
        tensors[key] = {"rows": rows, "cols": cols_,
                        "dense": [[tap_word(r, k) for k in range(cols_)] for r in range(rows)]}
    onorm = [((125 + ((j * 2654435761) % 4)) << 7) | ((j * 97) & 0x7F) for j in range(g.heads * g.v)]
    alog = [0x3F00 + ((h * 37) & 0x3F) for h in range(g.heads)]
    dtbias = [0x3D80 + ((h * 53) & 0x3F) for h in range(g.heads)]
    tensors["onorm"] = {"rows": g.heads * g.v, "cols": 1, "dense": [[w] for w in onorm]}
    tensors["alog"] = {"rows": g.heads, "cols": 1, "dense": [[w] for w in alog]}
    tensors["dtbias"] = {"rows": g.heads, "cols": 1, "dense": [[w] for w in dtbias]}

    def write_fixture(path, streams_words, override=None):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "streams.bin"), "wb") as fh:
            fh.write(struct.pack("<%dH" % len(streams_words), *streams_words))
        glue = glue_read_logit() + norm_words
        with open(os.path.join(path, "glue.bin"), "wb") as fh:
            fh.write(struct.pack("<%dH" % len(glue), *glue))
        blob = struct.pack("<II", 0x3636454D, len(tensors))
        for key in order + ["qconv", "kconv", "vconv", "onorm", "alog", "dtbias"]:
            t = override[key] if override and key in override else tensors[key]
            name = g.names[key].encode()
            blob += struct.pack("<I", len(name)) + name
            sparse = "sparse" in t
            blob += struct.pack("<III", 1 if sparse else 0, t["rows"], t["cols"])
            if sparse:
                for entries in t["sparse"]:
                    blob += struct.pack("<I", len(entries))
                    for col, w in entries:
                        blob += struct.pack("<IH", col, w)
            else:
                flat = [w for row in t["dense"] for w in row]
                blob += struct.pack("<%dH" % len(flat), *flat)
        with open(os.path.join(path, "tensors.bin"), "wb") as fh:
            fh.write(blob)

    fx = os.path.join(work, "fixture")
    write_fixture(fx, streams)

    # ---- expected reference -------------------------------------------
    normed_cache = {}

    def normed_of(streams_words):
        key = id(streams_words)
        if key not in normed_cache:
            normed_cache[key] = read_norm(streams_words, T, 3, D, read_logit, norm_weight,
                                          g.eps)[0]
        return normed_cache[key]

    def expect_pack(streams_words, mutants):
        normed_w = normed_of(streams_words)
        recs = [[None] * g.heads for _ in range(T)]
        params = [None] * g.heads
        kinds = [0, 0, 0]
        for r in range(g.ranks):
            rg = rank_geom(g, r)
            hc = rg["head_count"]
            row0 = {k: g.head_first[r] * g.unit[k] for k in g.unit}
            fused_qkv, fused_db, fused_conv = [], [], []
            for key in ("wq", "wk", "wv", "gate"):
                fused_qkv.extend(tensors[key]["sparse"][row0[key]:row0[key] + hc * g.unit[key]])
            db_order = ("beta", "decay") if mutants.get("decay_beta_swap") else ("decay", "beta")
            for key in db_order:
                fused_db.extend(tensors[key]["sparse"][row0[key]:row0[key] + hc * g.unit[key]])
            for key in ("qconv", "kconv", "vconv"):
                fused_conv.extend(tensors[key]["dense"][row0[key]:row0[key] + hc * g.unit[key]])
            proj_qkv, proj_db = [], []
            for t in range(T):
                x = [bf16_f(w) for w in normed_w[t * D:(t + 1) * D]]
                out, k1 = project(fused_qkv, x, D, mutants.get("ties_away", False))
                out2, k2 = project(fused_db, x, D, mutants.get("ties_away", False))
                proj_qkv.append(out)
                proj_db.append(out2)
                kinds = [a + b for a, b in zip(kinds, k1)]
                kinds = [a + b for a, b in zip(kinds, k2)]
            for li in range(hc):
                head = rg["head_first"] + li
                src = (li + 1) % hc if mutants.get("head_offby_one") else li
                taps = [[0] * g.conv_k for _ in range(g.channels)]
                for kind in range(3):
                    width = g.v if kind == 2 else g.qk
                    nslots = 1 if kind == 0 else g.slots
                    for s in range(nslots):
                        cs = g.slots - 1 - s if mutants.get("conv_slot_reverse") else s
                        for i in range(width):
                            ch = fused_index(g, rg, src, kind, cs, i, True)
                            pc = packed_index(g, kind, s, i)
                            for k in range(g.conv_k):
                                sk = g.conv_k - 1 - k if mutants.get("taps_reverse") else k
                                taps[pc][k] = fused_conv[ch][sk]
                params[head] = {
                    "rank": r, "head": head, "taps": taps,
                    "log_a": alog[row0["alog"] + src],
                    "bias": dtbias[row0["dtbias"] + src],
                    "weight": onorm[row0["onorm"] + src * g.v:row0["onorm"] + src * g.v + g.v],
                }
                for t in range(T):
                    st = t - 1 if (mutants.get("stale_stream") and t > 0) else t
                    x_words = normed_w[st * D:(st + 1) * D]
                    proj = proj_qkv[st]
                    proj2 = proj_db[st]
                    xv = [0] * g.channels
                    for kind in range(3):
                        width = g.v if kind == 2 else g.qk
                        nslots = 1 if kind == 0 else g.slots
                        for s in range(nslots):
                            ps = g.slots - 1 - s if mutants.get("slot_reverse") else s
                            for i in range(width):
                                xv[packed_index(g, kind, s, i)] = proj[
                                    fused_index(g, rg, src, kind, ps, i, False)]
                    recs[t][head] = {
                        "position": t,
                        "tag": tag_row(x_words),
                        "x": xv,
                        "z": proj[rg["g"] + src * g.v:rg["g"] + src * g.v + g.v],
                        "b": proj2[rg["b"] + src * g.slots:rg["b"] + src * g.slots + g.slots],
                        "a": proj2[rg["d"] + src],
                    }
        return normed_w, recs, params, kinds

    ref_normed, ref_recs, ref_params, kinds = expect_pack(streams, {})
    print("geometry dim=%d heads=%d qk=%d v=%d slots=%d conv_k=%d ranks=%d channels=%d"
          % (D, g.heads, g.qk, g.v, g.slots, g.conv_k, g.ranks, g.channels))
    print("fixture tokens=%d streams_words=%d exceptional_cols=%s exceptional_rows=%d"
          % (T, len(streams), sorted(cols.values()), len(exc_rows)))
    print("expected bf16 rounding: below_tie=%d exact_tie=%d above_tie=%d"
          % (kinds[0], kinds[1], kinds[2]))

    # ---- reference run -------------------------------------------------
    out_ref = os.path.join(work, "out_ref")
    os.makedirs(out_ref, exist_ok=True)
    code, so, se = run_probe(probe, public, headers, fx, out_ref)
    if code != 0:
        raise SystemExit("reference run failed: %s %s" % (se, so))
    head, recs, params = parse_packed(os.path.join(out_ref, "packed.bin"))
    if (head["heads"], head["tokens"], head["dim"], head["qk"], head["v"], head["slots"],
            head["conv_k"], head["channels"]) != (g.heads, T, D, g.qk, g.v, g.slots, g.conv_k,
                                                  g.channels):
        raise SystemExit("bridge geometry header mismatch")
    got_normed = read_words(os.path.join(out_ref, "normed.bin"))
    if got_normed != ref_normed:
        raise SystemExit("normed mismatch")
    bad = 0
    for t in range(T):
        for h in range(g.heads):
            want, got = ref_recs[t][h], recs[t * g.heads + h]
            if (want["position"], want["tag"], want["x"], want["z"], want["b"], want["a"]) !=                     (got["position"], got["tag"], got["x"], got["z"], got["b"], got["a"]):
                bad += 1
    if bad:
        raise SystemExit("%d packed records differ" % bad)
    for h in range(g.heads):
        if ref_params[h] != params[h]:
            raise SystemExit("params mismatch at head %d" % h)
    summary = parse_summary(os.path.join(out_ref, "summary.txt"))
    if summary["joined_records"] != T * g.heads or summary["steps"] != T * g.heads:
        raise SystemExit("joined counts wrong: %s" % summary)
    print("reference: joined_records=%d steps=%d steps_fnv=%016x packed_words=%d taps=%d"
          % (summary["joined_records"], summary["steps"], summary["steps_fnv"],
             T * g.heads * (g.channels + g.v + g.slots + 1),
             g.heads * g.channels * g.conv_k))
    for name in ("normed.bin", "packed.bin", "last_output.bin"):
        with open(os.path.join(out_ref, name), "rb") as fh:
            print("sha256 %-16s %s" % (name, hashlib.sha256(fh.read()).hexdigest()))

    # ---- geometry file -------------------------------------------------
    with open(os.path.join(out_ref, "geometry.txt")) as fh:
        glines = fh.read().strip().splitlines()
    first = dict(kv.split("=") for kv in glines[0].split())
    if (int(first["dim"]), int(first["heads"]), int(first["qk_dim"]), int(first["v_dim"]),
            int(first["slots"]), int(first["conv_k"]), int(first["ranks"]),
            int(first["channels"])) != (D, g.heads, g.qk, g.v, g.slots, g.conv_k, g.ranks,
                                        g.channels):
        raise SystemExit("bridge geometry disagrees with the published derivation")
    for r in range(g.ranks):
        rg = rank_geom(g, r)
        want = ("rank=%d head_first=%d head_count=%d q_base=%d k_base=%d v_base=%d g_base=%d "
                "qkv_rows=%d d_base=%d b_base=%d db_rows=%d qc_base=%d kc_base=%d vc_base=%d "
                "conv_rows=%d" % (r, rg["head_first"], rg["head_count"], rg["q"], rg["k"],
                                  rg["v"], rg["g"], rg["qkv_rows"], rg["d"], rg["b"],
                                  rg["db_rows"], rg["qc"], rg["kc"], rg["vc"], rg["conv_rows"]))
        if glines[1 + r] != want:
            raise SystemExit("rank geometry mismatch: got %s want %s" % (glines[1 + r], want))
    print("geometry: bridge and published derivation agree on every rank and tensor")

    # ---- bijection: every native row is consumed exactly once ----------
    seen, seen_db, seen_conv = {}, {}, {}
    for r in range(g.ranks):
        rg = rank_geom(g, r)
        for li in range(rg["head_count"]):
            head = rg["head_first"] + li
            for kind in range(3):
                width = g.v if kind == 2 else g.qk
                nslots = 1 if kind == 0 else g.slots
                for s in range(nslots):
                    for i in range(width):
                        key = (r, fused_index(g, rg, li, kind, s, i, False))
                        if key in seen:
                            raise SystemExit("fused row consumed twice")
                        seen[key] = (head, "x", packed_index(g, kind, s, i))
            for i in range(g.v):
                key = (r, rg["g"] + li * g.v + i)
                if key in seen:
                    raise SystemExit("fused gate row consumed twice")
                seen[key] = (head, "z", i)
            key = (r, rg["d"] + li)
            if key in seen_db:
                raise SystemExit("fused decay row consumed twice")
            seen_db[key] = (head, "a", 0)
            for s in range(g.slots):
                key = (r, rg["b"] + li * g.slots + s)
                if key in seen_db:
                    raise SystemExit("fused beta row consumed twice")
                seen_db[key] = (head, "b", s)
            for kind in range(3):
                width = g.v if kind == 2 else g.qk
                nslots = 1 if kind == 0 else g.slots
                for s in range(nslots):
                    for i in range(width):
                        key = (r, fused_index(g, rg, li, kind, s, i, True))
                        if key in seen_conv:
                            raise SystemExit("fused conv channel consumed twice")
                        seen_conv[key] = (head, packed_index(g, kind, s, i))
    total_rows = sum(rank_geom(g, r)["qkv_rows"] for r in range(g.ranks))
    total_db = sum(rank_geom(g, r)["db_rows"] for r in range(g.ranks))
    total_conv = sum(rank_geom(g, r)["conv_rows"] for r in range(g.ranks))
    if len(seen) != total_rows or len(seen_db) != total_db or len(seen_conv) != total_conv:
        raise SystemExit("packed records do not cover every fused row or channel")
    print("bijection: %d wqkv_gate rows, %d w_decay_beta rows and %d conv1d channels "
          "each consumed exactly once" % (total_rows, total_db, total_conv))

    # ---- the skip rule, checked against a true dense fold ---------------
    sample = [0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 127, 128, 129, 1791, 1792, 1793]
    checked = 0
    for r in range(g.ranks):
        rg = rank_geom(g, r)
        row0 = {k: g.head_first[r] * g.unit[k] for k in g.unit}
        fused = []
        for key in ("wq", "wk", "wv", "gate"):
            fused.extend(tensors[key]["sparse"][row0[key]:row0[key] + hc_rows(g, r, key)])
        picked = [fused[i] for i in sample if i < len(fused)]
        dense_rows = []
        for entries in picked:
            row = [0] * D
            for col, w in entries:
                row[col] = w
            dense_rows.append(row)
        x = [bf16_f(w) for w in ref_normed[EXC_TOKEN * D:(EXC_TOKEN + 1) * D]]
        sparse_out, _ = project(picked, x, D)
        dense_out, _ = project(dense_rows, x, D, dense=True, skip=False)
        if sparse_out != dense_out:
            raise SystemExit("sparse fold disagrees with the dense fold")
        checked += len(picked)
    print("skip rule: %d sampled rows fold identically with every column folded" % checked)

    # ---- the declared exceptional rows must behave as declared -----------
    x_exc = [bf16_f(w) for w in ref_normed[EXC_TOKEN * D:(EXC_TOKEN + 1) * D]]
    want_exc = {
        ("wq", 5): (0, 0x3F80),    # exact tie, rounds to even -> 1.0
        ("wq", 6): (1, 0x3F81),    # one fp32 ulp above the tie -> 1 + 2^-7
        ("wq", 7): (-1, 0x3F80),   # one fp32 ulp below the tie -> 1.0
        ("wq", 8): (2, 0x0000),    # fp32 underflow
        ("wq", 9): (2, 0x0000),    # fp32 subnormal, bf16 underflow
        ("wq", 10): (2, 0x0000),   # -0.0 * 0.0, accumulator stays +0.0
        ("wq", 11): (2, 0x4780),   # 65536 exactly
    }
    for (key, row), (want_kind, want_word) in sorted(want_exc.items()):
        entries = sorted(exc_rows[(key, row)])
        acc = f32(0.0)
        for col, w in entries:
            acc = f32(acc + f32(bf16_f(w) * x_exc[col]))
        if tie_kind(acc) != want_kind or bf16_of(acc) != want_word:
            raise SystemExit("exceptional row %s %d: kind=%d word=%04x, wanted kind=%d word=%04x"
                             % (key, row, tie_kind(acc), bf16_of(acc), want_kind, want_word))
    print("exceptional: 7 declared rows reproduce their declared tie, underflow and zero "
          "behaviour at token %d" % EXC_TOKEN)

    # ---- mutants --------------------------------------------------------
    for m in ("head-offby-one", "slot-reverse", "conv-slot-reverse", "decay-beta-swap",
              "stale-stream", "ties-away"):
        out = os.path.join(work, "out_" + m)
        os.makedirs(out, exist_ok=True)
        code, so, se = run_probe(probe, public, headers, fx, out, ["--mutant", m])
        if code != 0:
            raise SystemExit("mutant %s failed to run: %s" % (m, se))
        _, mrecs, mparams = parse_packed(os.path.join(out, "packed.bin"))
        _, want_recs, want_params, _ = expect_pack(streams, {m.replace("-", "_"): True})
        ok = all(want_recs[t][h] == mrecs[t * g.heads + h]
                 for t in range(T) for h in range(g.heads))
        ok = ok and all(want_params[h] == mparams[h] for h in range(g.heads))
        if not ok:
            raise SystemExit("mutant %s did not reproduce its predicted bytes" % m)
        diff = sum(1 for t in range(T) for h in range(g.heads)
                   if ref_recs[t][h]["x"] != mrecs[t * g.heads + h]["x"]
                   or ref_recs[t][h]["z"] != mrecs[t * g.heads + h]["z"]
                   or ref_recs[t][h]["b"] != mrecs[t * g.heads + h]["b"]
                   or ref_recs[t][h]["a"] != mrecs[t * g.heads + h]["a"])
        diffp = sum(1 for h in range(g.heads)
                    if ref_params[h]["taps"] != mparams[h]["taps"]
                    or ref_params[h]["log_a"] != mparams[h]["log_a"]
                    or ref_params[h]["bias"] != mparams[h]["bias"]
                    or ref_params[h]["weight"] != mparams[h]["weight"])
        ms = parse_summary(os.path.join(out, "summary.txt"))
        if diff == 0 and diffp == 0:
            raise SystemExit("mutant %s is not discriminating" % m)
        print("mutant %-18s records_changed=%3d/%d params_changed=%2d/%d steps_fnv=%016x"
              % (m, diff, T * g.heads, diffp, g.heads, ms["steps_fnv"]))

    # ---- alternates -----------------------------------------------------
    for a in ("fma", "taps-reverse"):
        out = os.path.join(work, "out_alt_" + a)
        os.makedirs(out, exist_ok=True)
        code, so, se = run_probe(probe, public, headers, fx, out, ["--alt", a])
        if code != 0:
            raise SystemExit("alternate %s failed: %s" % (a, se))
        _, arecs, aparams = parse_packed(os.path.join(out, "packed.bin"))
        diff = sum(1 for t in range(T) for h in range(g.heads)
                   if ref_recs[t][h]["x"] != arecs[t * g.heads + h]["x"])
        diffp = sum(1 for h in range(g.heads) if ref_params[h]["taps"] != aparams[h]["taps"])
        print("alternate %-13s packed_channel_words_changed=%d taps_changed=%d"
              % (a, diff, diffp))

    # ---- rejects --------------------------------------------------------
    def reject(name, fixture_dir, extra, expect, want_rc):
        out = os.path.join(work, "out_reject_" + name)
        os.makedirs(out, exist_ok=True)
        code, so, se = run_probe(probe, public, headers, fixture_dir, out, extra)
        if code != want_rc or expect not in (so + se):
            raise SystemExit("reject %s not refused as expected: rc=%d want=%d out=%s err=%s"
                             % (name, code, want_rc, so, se))
        print("reject %-10s %s" % (name, (so + se).strip()))

    # A selftest exits 0 when it correctly refuses; a bridge refusal exits 1.
    reject("identity", fx, ["--selftest", "identity"], "identity:", 0)
    reject("position", fx, ["--selftest", "position"], "position", 0)

    bad_tensors = dict(tensors)
    bad_tensors["wq"] = {"rows": tensors["wq"]["rows"] - 1, "cols": D,
                         "sparse": tensors["wq"]["sparse"][:-1]}
    bad_fx = os.path.join(work, "fixture_bad_geometry")
    write_fixture(bad_fx, streams, bad_tensors)
    reject("geometry", bad_fx, [], "published shape", 1)

    over = dict(tensors)
    over["wq"] = {"rows": tensors["wq"]["rows"], "cols": D,
                  "sparse": list(tensors["wq"]["sparse"])}
    over["wq"]["sparse"][overflow_row[0]] = sorted(overflow_row[1])
    over_fx = os.path.join(work, "fixture_overflow")
    write_fixture(over_fx, streams, over)
    reject("nonfinite", over_fx, [], "nonfinite packed channel", 1)

    bad_streams = list(streams)
    for s in range(3):
        bad_streams[s * D] = 0x7F7F
    bad_fx2 = os.path.join(work, "fixture_stream_max")
    write_fixture(bad_fx2, bad_streams)
    reject("stream-max", bad_fx2, [], "nonfinite packed channel", 1)

    print("ME6 ORACLE: ALL CHECKS PASSED")


def hc_rows(g, r, key):
    return g.head_count[r] * g.unit[key]


if __name__ == "__main__":
    main()
