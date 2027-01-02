"""E2 oracle and harness driver.

Independent of the native code: parses the generated safetensors itself, builds
the residual streams from the raw embedding rows without any loader offset,
span or rank arithmetic, and computes the expected bytes from the declared
contract only.  It never reads native output to form an expectation.
"""
import hashlib
import json
import math
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

work, public, probe = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

# ---------------------------------------------------------------- fp helpers
def f32(x):
    # IEEE round-to-nearest: a finite value above FLT_MAX overflows to infinity,
    # which is what float arithmetic does natively.  struct raises instead.
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.inf if x > 0 else -math.inf

def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]

def bf16_to_f32(b):
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]

def bf16_rne(x):
    u = f32_bits(x)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF

def bf16_ties_away(x):
    u = f32_bits(x)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    return ((u + 0x8000) >> 16) & 0xFFFF

def sigmoid_decl(x):
    return f32(1.0 / (1.0 + math.exp(-float(x))))

EPS = f32(1e-5)
DIM, RESIDUALS = 8, 3

# The double used as an intermediate is innocuous here: for + - * / and sqrt a
# 53-bit intermediate is >= 2*24+2 = 50 bits, so rounding the double result to
# fp32 gives the correctly rounded fp32 result (no double rounding).

# ------------------------------------------------------- declared operator
def operator(streams, read_logit, norm_weight, mutant=None, alt=None):
    """streams: list[T][R][D] bf16 words.  Returns list[T][D] bf16 words."""
    if mutant == "wrong-connection":
        read_logit = READ_LOGIT_FFN
    factors = []
    for s in range(RESIDUALS):
        f = sigmoid_decl(0.0) if mutant == "zero-read" else sigmoid_decl(bf16_to_f32(read_logit[s]))
        if mutant == "scale-all" or (mutant == "scale-first" and s == 0):
            f = f32(2.0 * f)
        factors.append(bf16_to_f32(bf16_rne(f)))
    weight = [0.0] * DIM if mutant == "zero-norm" else [bf16_to_f32(w) for w in norm_weight]
    out = []
    for token in streams:
        mix = []
        for j in range(DIM):
            acc = f32(0.0)
            for k in range(RESIDUALS):
                s = RESIDUALS - 1 - k if mutant == "sum-order" else k
                src = RESIDUALS - 1 - s if mutant == "stream-order" else s
                acc = f32(acc + f32(factors[s] * bf16_to_f32(token[src][j])))
            if mutant == "mix-fp32":
                mix.append(acc)
            elif mutant == "ties-away":
                mix.append(bf16_to_f32(bf16_ties_away(acc)))
            else:
                mix.append(bf16_to_f32(bf16_rne(acc)))
        v = f32(0.0)
        for x in mix:
            v = f32(v + f32(x * x))
        v = f32(v / f32(float(DIM)))
        r = (f32(1.0 / math.sqrt(float(v) + float(EPS))) if alt != "rsqrt"
             else f32(1.0 / f32(math.sqrt(f32(v + EPS)))))
        row = []
        for x, w in zip(mix, weight):
            if alt == "norm":
                row.append(bf16_rne(f32(bf16_to_f32(bf16_rne(f32(x * r))) * w)))
            else:
                row.append(bf16_rne(f32(f32(x * r) * w)))
        out.append(row)
    return out

# ------------------------------------------------------------------ fixture
headers = sorted((public / "flash").glob("*-header.bin"))
assert len(headers) == 13
for f in headers:
    with f.open("rb") as stream:
        assert f.stat().st_size == 8 + int.from_bytes(stream.read(8), "little")
report = subprocess.check_output([probe, "--headers", *headers], cwd=public, timeout=30)
print(report.decode().strip(), flush=True)
assert report == (b"headers=13 tensors=77432 groups=56 spans=79916 "
                  b"embedding_rows 0+87382 87382+87381 174763+87381\n")

cfg = json.loads((public / "params.json").read_bytes())
pattern = cfg["hybrid_layer_pattern"]
assert pattern.startswith("M-")
assert cfg["residual"]["wide_residual"]["num_residuals"] == 3
assert cfg["residual"]["wide_residual"]["wide_embedding"] is False
assert cfg.get("residual_in_fp32", False) is False
assert cfg["tied_embeddings"] is False
cfg.update(dim=DIM, vocab_size=11, n_layers=2, hidden_dim=32, hybrid_layer_pattern="M-")
cfg["gdp"].update(n_qk_heads=3, n_v_heads=3, qk_head_dim=4, v_head_dim=2)
cfg["dsa"]["sharing"] = "off,off"
cfg["mtp"]["n_layers"] = 0
cfg["vision_encoder"].update(num_hidden_layers=0, hidden_size=4, patch_size=2)
(work / "params.json").write_text(json.dumps(cfg))

sizes = {5632: 8, 262144: 11, 22528: 32, 40: 3, 120: 9, 5120: 12, 15360: 36,
         2560: 6, 7680: 18, 2048: 4, 8192: 16, 14: 2, 3: 3, 4: 4}
shapes, mixers, dense, experts = {}, {}, set(), set()
for f in headers:
    for name, info in json.loads(f.read_bytes()[8:]).items():
        if name.startswith("layers."):
            _, index, tail = name.split(".", 2)
            k = int(index)
            if tail == "attention.decay.A_log":
                mixers[k] = "M"
            elif tail == "attention.indexer.weights_proj.weight":
                mixers[k] = "*"
            elif tail == "ffn.ffn.w1.weight":
                dense.add(k)
            elif tail == "gate.weight":
                experts.add(k)
        if name.startswith(("layers.0.", "layers.1.")) or not name.startswith(
                ("layers.", "vision_encoder.transformer.", "mtp_", "__")):
            assert info["dtype"] == "BF16"
            shapes[name] = [sizes[n] for n in info["shape"]]
assert len(shapes) == 33 and shapes["tok_embeddings.weight"] == [11, DIM]
blocks = [m + ("E" if k in experts else "-" if k + 1 in dense else "")
          for k, m in sorted(mixers.items())]
assert "".join(blocks) == pattern
assert Counter(blocks) == {"M-": 4, "M": 12, "*E": 12, "ME": 24}
print("header-derived mixer blocks", len(blocks), dict(Counter(blocks)))

ROWS = [struct.pack("<8H", *[0x3E00 + 8 * i + j for j in range(8)]) for i in range(11)]
ROWS[0] = struct.pack("<8H", 0, 0x8000, 1, 0x807F, 0x80, 0xFF7F, 0x7F7F, 0x3F80)
READ_LOGIT = [bf16_rne(20.0), bf16_rne(0.0), bf16_rne(0.25)]
NORM_WEIGHT = [0x3F40, 0x3F40, 0x3F00, 0x4000, 0x3E80, 0x3FA0, 0x3E80, 0x3FC0]
READ_LOGIT_FFN = [0xBF80, 0xBF80, 0xBF80]  # E1's default fill for the ffn connection


def build_shard(path, read_logit=READ_LOGIT):
    payload, table = bytearray(), {}
    for name, shape in sorted(shapes.items()):
        begin = len(payload)
        if name == "tok_embeddings.weight":
            payload.extend(b"".join(ROWS))
        elif name == "layers.0.attention_connection.reader.read_logit":
            payload.extend(struct.pack("<3H", *read_logit))
        elif name == "layers.0.attention_norm.weight":
            payload.extend(struct.pack("<8H", *NORM_WEIGHT))
        else:
            payload.extend(b"\x80\xbf" * math.prod(shape))
        table[name] = dict(dtype="BF16", shape=shape, data_offsets=[begin, len(payload)])
    raw = json.dumps(table).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return raw, payload


def tensor(path, name):
    """Own safetensors reader: no loader, no offsets, no ranks."""
    blob = path.read_bytes()
    n = int.from_bytes(blob[:8], "little")
    info = json.loads(blob[8:8 + n])[name]
    lo, hi = info["data_offsets"]
    return blob[8 + n + lo:8 + n + hi]


shard = work / "mini.safetensors"
build_shard(shard)
READ_LOGIT_FFN = list(struct.unpack("<3H", tensor(shard, "layers.1.ffn_connection.reader.read_logit")))
read_logit = list(struct.unpack("<3H", tensor(shard, "layers.0.attention_connection.reader.read_logit")))
norm_weight = list(struct.unpack("<8H", tensor(shard, "layers.0.attention_norm.weight")))
embed = tensor(shard, "tok_embeddings.weight")
assert read_logit == READ_LOGIT and norm_weight == NORM_WEIGHT


def rows_of(ids):
    return [[struct.unpack("<8H", embed[16 * i:16 * i + 16])[j] for j in range(DIM)] for i in ids]


def native(args, **kw):
    return subprocess.run([probe, *args], cwd=work, capture_output=True, timeout=20, **kw)


IDS = [10, 4, 3, 7, 8, 0, 8, 1, 9, 6, 5, 2]
LAYER0 = [[r, r, r] for r in rows_of(IDS)]
assert all(LAYER0[t][0] == LAYER0[t][1] == LAYER0[t][2] for t in range(len(LAYER0)))

POSTWRITE = [[[int(h, 16) for h in r] for r in t] for t in (
    [["0x3eb6", "0xbe3c", "0x3e44", "0x3e3c", "0x3ea2", "0xbe04", "0x3e9c", "0xbe58"],
     ["0x3eaa", "0x3da8", "0x3e30", "0xbe3c", "0x3e2c", "0xbe8a", "0xbe1c", "0xbd30"],
     ["0x3e38", "0x3e64", "0x3da8", "0xbcc0", "0x3eb8", "0x3e8c", "0xbde8", "0xbd40"]],
    [["0x3eac", "0x3d60", "0x3e8e", "0xbdb8", "0x3e96", "0x3db8", "0x3eb8", "0x3d50"],
     ["0xbd00", "0xbca0", "0xbe28", "0xbeb4", "0xbeae", "0xbe8c", "0xbca0", "0x3d00"],
     ["0xbda0", "0x3c00", "0xbe8c", "0x3e0c", "0xbdc0", "0xbe8c", "0xbca0", "0x3e60"]],
    [["0xbe98", "0x3e20", "0xbe30", "0xbea8", "0xbe9e", "0xbe14", "0x3e7c", "0x3d80"],
     ["0xbe24", "0x3dc0", "0x3e00", "0xbe00", "0xbebc", "0xbe78", "0xbe04", "0x3c80"],
     ["0x3e58", "0xbe50", "0x3e8a", "0x3d60", "0x3ea4", "0xbda8", "0x3d80", "0x3ea0"]])]
blob = work / "postwrite.bin"
blob.write_bytes(b"".join(struct.pack("<24H", *[w for s in t for w in s]) for t in POSTWRITE))

SETS = {
    "layer0": ([], None),
    "postwrite": (["--streams-file", str(blob)], POSTWRITE),
}


def run_set(name, extra=()):
    args, streams = SETS[name]
    if streams is None:
        return native([*args, *extra, *map(str, IDS)])
    return native([*args, *extra])


def expect_bytes(rows):
    return b"".join(struct.pack("<8H", *r) for r in rows)


def diff_words(a, b):
    return sum(1 for x, y in zip(a, b) for p, q in zip(x, y) if p != q)


# ---------------------------------------------------------------- E1 gate
gate = native(["--stage", "streams", *map(str, IDS)])
assert gate.returncode == 0, gate.stderr
expected_streams = b"".join(ROWS[i] * 3 for i in IDS)
assert gate.stdout == expected_streams, "E1 stream layout changed"
assert hashlib.sha256(gate.stdout).hexdigest() == \
    "43405965fe69c173e10e14de39f9aff529f00f5de6a2f5e1cb77bdc291138733"
print("E1 regression gate reproduced:", len(gate.stdout), "bytes",
      hashlib.sha256(gate.stdout).hexdigest())

# ------------------------------------------------------- reference outputs
summary = {}
for name, (_, streams) in SETS.items():
    src = LAYER0 if streams is None else streams
    want = operator(src, read_logit, norm_weight)
    got = run_set(name)
    assert got.returncode == 0, got.stderr
    assert got.stdout == expect_bytes(want), f"{name}: native and oracle disagree"
    summary[name] = dict(ref=want, sha=hashlib.sha256(got.stdout).hexdigest(),
                         bytes=len(got.stdout))
    print(f"{name} reference exact {len(got.stdout)} bytes", summary[name]["sha"])

# ------------------------------------------------------------------ describe
desc = subprocess.check_output([probe, "--describe"], cwd=work, timeout=20).decode()
print(desc.strip())
assert "layers.0.attention_connection.reader.read_logit" in desc
assert "layers.0.attention_norm.weight" in desc

# tie evidence: at least one lane must be an exact bf16 midpoint with an even
# lower neighbour, otherwise the ties-away mutant cannot be load bearing.
ties = []
for t, token in enumerate(LAYER0):
    for j in range(DIM):
        acc = f32(0.0)
        for s in range(RESIDUALS):
            f = bf16_to_f32(bf16_rne(sigmoid_decl(bf16_to_f32(read_logit[s]))))
            acc = f32(acc + f32(f * bf16_to_f32(token[s][j])))
        if bf16_rne(acc) != bf16_ties_away(acc):
            ties.append((t, IDS[t], j))
assert ties, "fixture has no rounding tie"
print("layer0 exact bf16 rounding ties", len(ties), ties)

# ------------------------------------------- E11 N10's domain, checked here
# E11 records "bf16 x bf16 products are exact in fp32, so fma equals multiply
# then add".  That holds only while the product stays representable.  Exact
# arithmetic on a reachable triple shows the restriction.
from fractions import Fraction as Fr
f_a, x_a, acc = Fr(3) * Fr(2) ** -75, Fr(2) ** -75, Fr(2) ** -149
assert f_a == bf16_to_f32(bf16_rne(float(f_a))) and x_a == bf16_to_f32(bf16_rne(float(x_a)))
prod = f_a * x_a
assert prod < Fr(2) ** -126, "counterexample must sit in the fp32 denormal range"
assert (prod / Fr(2) ** -149).denominator != 1, "product must not be an fp32 denormal"
rounded = Fr(2) * Fr(2) ** -149                      # round-to-nearest-even of prod
mul_then_add = rounded + acc                          # 3 x 2^-149, representable
fused = prod + acc                                    # 2.5 x 2^-149 -> 2 x 2^-149
assert (fused / Fr(2) ** -149) == Fr(5, 2)
assert mul_then_add == Fr(3) * Fr(2) ** -149
print("E11 N10 restricted: bf16 x bf16 is exact in fp32 only while the product is "
      "representable; with f=3*2^-75, x=2^-75, acc=2^-149 multiply-then-add gives "
      "3*2^-149 and a fused multiply-add gives 2*2^-149")

# ------------------------------------------------------------------ mutants
MUTANTS = ["ties-away", "mix-fp32", "stream-order", "sum-order", "scale-all",
           "scale-first", "zero-read", "zero-norm", "wrong-connection"]
# sum-order is reported but not required to differ: whether an accumulation
# order is load bearing depends on the values, not on the wiring.
MUST_DIFFER = set(MUTANTS) - {"sum-order"}
for name, (_, streams) in SETS.items():
    src = LAYER0 if streams is None else streams
    ref = summary[name]["ref"]
    for m in MUTANTS:
        want = operator(src, read_logit, norm_weight, mutant=m)
        got = run_set(name, ["--mutant", m])
        assert got.returncode == 0, got.stderr
        assert got.stdout == expect_bytes(want), f"{name}/{m}: mutant prediction wrong"
        d = diff_words(ref, want)
        if name == "layer0" and m == "stream-order":
            assert d == 0, "identical streams must be permutation invariant"
        elif m in MUST_DIFFER:
            assert d > 0, f"{name}/{m}: mutant not detected"
        print(f"{name:9s} mutant {m:16s} differing words {d}")

# --------------------------------------------------------------- alternates
for name, (_, streams) in SETS.items():
    src = LAYER0 if streams is None else streams
    ref = summary[name]["ref"]
    want = operator(src, read_logit, norm_weight, alt="norm")
    got = run_set(name, ["--alt", "norm"])
    assert got.returncode == 0 and got.stdout == expect_bytes(want)
    assert diff_words(ref, want) > 0, "RMSNorm op order must be load bearing"
    print(f"{name:9s} alternate norm-mode1 differing words {diff_words(ref, want)}")
    for a in ("rsqrt", "fma"):
        got = run_set(name, ["--alt", a])
        assert got.returncode == 0 and got.stdout == expect_bytes(ref), a
        print(f"{name:9s} alternate {a:10s} identical to reference")

# ---------------------------------------------------- data-level zero control
build_shard(shard, read_logit=[0, 0, 0])
got = native([*map(str, IDS)])
want = operator(LAYER0, [0, 0, 0], norm_weight)
assert got.returncode == 0 and got.stdout == expect_bytes(want)
assert diff_words(summary["layer0"]["ref"], want) > 0
print("data-level zeroed read_logit differs from reference")
build_shard(shard)

# --------------------------------------------------------------- rejections
def reject(args, message):
    p = native(args)
    assert p.returncode == 1 and not p.stdout and p.stderr.startswith(message), p.stderr

reject(["3", "-1"], b"invalid ID")
reject(["3", "11"], b"invalid ID")
reject(["--mutant", "nope", "3"], b"unknown mutant")
reject(["--alt", "nope", "3"], b"unknown alternate")
reject(["--streams-file", str(work / "missing.bin")], b"cannot open streams file")
bad = work / "bad.bin"
bad.write_bytes(b"\0" * 46)
reject(["--streams-file", str(bad)], b"stream blob size")
cfg["residual"]["wide_residual"]["num_residuals"] = 0
(work / "params.json").write_text(json.dumps(cfg))
reject(["0"], b"ERR_SPEC")
print("rejections: invalid ids, unknown mutant/alternate, missing and mis-sized "
      "stream blob, zero residual streams")

print("E2 RUN: ALL CHECKS PASSED")
