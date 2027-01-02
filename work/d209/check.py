"""D209: generate synthetic mini fixture and verify the two-stage layer5->layer6 trace."""
from pathlib import Path
import hashlib
import json
import math
import struct
import sys

import numpy as np

cycle = Path(sys.argv[1])
sys.path.insert(0, str(cycle / "compare-v1/me10"))
import me10_oracle as mx

f, b, ex = np.float32, mx.bf16, mx.expand
T, D, R = 6, 64, 3
H, V, I, N, E, K = 32, 256, 128, 8, 8, 3
GH_PUB, GH, GQK, GV, GSL, GC = 40, 8, 128, 64, 3, 4
C = GQK + GSL * (GQK + GV)
assert C == 704

p = json.loads((cycle / "public/params.json").read_bytes())
assert __debug__ and sys.byteorder == "little"
pat = p["hybrid_layer_pattern"]
assert pat[:9] == "M-M-M*EME" and len(pat) == 92
assert p["nope"] == "nope" and p["tied_embeddings"] is False
assert (p["n_heads"], p["head_dim"], p["n_kv_heads"]) == (H, V, 1)
gdp = p["gdp"]
assert (gdp["n_qk_heads"], gdp["n_v_heads"], gdp["qk_head_dim"], gdp["v_head_dim"],
        gdp["num_householder"], gdp["conv_kernel_size"]) == (GH_PUB, GH_PUB, GQK, GV, GSL, GC)
assert gdp["decay"]["activation"] == "softplus" and gdp["decay"]["lower_bound"] == -20.0
dsa = p["dsa"]
assert (dsa["n_heads"], dsa["head_dim"], dsa["topk"], dsa["norm_eps"]) == (N, I, 2048, 1e-6)
assert dsa["fp8_indexer"] and dsa["fp8_kv_cache"] and dsa["sharing"].split(",")[5] == "full"
moe = p["moe"]
assert moe["shortcut_moe_pos1"] and moe["expert_latent_rms_norm"]
assert moe["router_bias_space"] == "logit" and moe["routed_scale"] == 3.16
assert moe["use_load_balancing_bias"] and moe["num_shared_experts"] == 1
assert p["squared_relu_tanh_clamp_scale"] == 16 and p["norm_eps"] == 1e-5
assert p["residual"]["wide_residual"]["num_residuals"] == R
assert p["residual"]["wide_residual"]["retention"]["max_forget"] == 0.1
assert p["residual"]["wide_residual"]["retention"]["init"] == 0.999

if sys.argv[2] == "prepare":
    mini = json.loads(json.dumps(p))
    mini.update(dim=D, n_layers=9, hybrid_layer_pattern="M-M-M*EME",
                vocab_size=128, hidden_dim=256)
    mini["moe"].update(num_experts=E, num_experts_per_tok=K,
                       expert_hidden_dim=D, expert_latent_dim=D)
    mini["gdp"].update(n_qk_heads=GH, n_v_heads=GH)
    mini["dsa"]["sharing"] = ",".join(dsa["sharing"].split(",")[:9])
    mini["mtp"]["n_layers"] = 0
    mini["vision_encoder"].update(num_hidden_layers=0, hidden_size=64,
                                  intermediate_size=64, num_attention_heads=2)
    Path("mini.json").write_text(json.dumps(mini))
    bad = json.loads(json.dumps(mini))
    bad.update(n_layers=8, hybrid_layer_pattern="M-M-M*EE")
    Path("bad.json").write_text(json.dumps(bad))
    sys.exit()

types = {"BF16": np.uint16, "F32": f, "U8": np.uint8}
if sys.argv[2] == "generate":
    entries = [line.split() for line in Path("entries").read_text().splitlines() if line]

    def words(n, name):
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
        idx = np.arange(n, dtype=np.uint64)
        z = (idx + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        return z

    def make(name, dt, shape):
        n = math.prod(shape)
        if dt == "F32":
            if name.startswith(("layers.5.", "layers.7.")):
                z = words(n, name)
                u = (z >> np.uint64(40)).astype(f) / f(16777216.0)
                return (u * f(1.0) - f(0.5)).astype(f).reshape(shape)
            return np.zeros(n, dtype=f).reshape(shape)
        if dt == "U8":
            if name.startswith(("layers.5.", "layers.7.")):
                z = words(n, name)
                if name.endswith("_scale"):
                    return (np.uint8(121) + (z % np.uint64(3)).astype(np.uint8)).reshape(shape)
                return (z & np.uint64(0xFF)).astype(np.uint8).reshape(shape)
            return np.zeros(n, dtype=np.uint8).reshape(shape)
        # BF16
        if not name.startswith(("layers.5.", "layers.7.")):
            return np.zeros(n, dtype=np.uint16).reshape(shape)
        z = words(n, name)
        u = (z >> np.uint64(40)).astype(f) / f(16777216.0)
        vals = (u * f(2.0) - f(1.0)).astype(f)
        if "norm.weight" in name:
            vals = (f(1.0) + vals * f(0.25)).astype(f)
        elif len(shape) == 2:
            scale = f(1.0 / 64.0) if name.endswith("attention.wo.weight") else f(1.0 / 8.0)
            vals = (vals * scale).astype(f)
        return b(vals).astype(np.uint16).reshape(shape)

    fields, data = {}, bytearray()
    # F32 first (4-byte alignment), then BF16 (2-byte), then U8.
    for row in sorted(entries, key=lambda r: (0 if r[1] == "F32" else 1 if r[1] == "BF16" else 2)):
        name, dt = row[0], row[1]
        shape = tuple(int(x) for x in row[2:])
        arr = make(name, dt, shape)
        assert arr.dtype == types[dt] and arr.size == math.prod(shape), name
        start = len(data)
        data.extend(arr.tobytes(order="C"))
        fields[name] = dict(dtype=dt, shape=list(shape), data_offsets=[start, len(data)])
    assert len(data) < 32 * 1024 * 1024, len(data)
    hdr = json.dumps(fields).encode()
    hdr += b" " * (-len(hdr) % 8)
    Path("mini.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(data))
    z = words(T * R * D, "streams")
    u = (z >> np.uint64(40)).astype(f) / f(16777216.0)
    streams = b((u * f(4.0) - f(2.0)).astype(f)).astype(np.uint16).reshape(T, R, D)
    streams.tofile("streams")
    names = [r[0] for r in entries]
    assert "layers.6." not in "\n".join(names) and "layers.8." not in "\n".join(names)
    print("generated", len(fields), "tensors", len(data), "bytes")
    sys.exit()

assert sys.argv[2] == "verify", sys.argv[2]
np.seterr(invalid="raise", over="raise", divide="raise")
raw = Path("mini.safetensors").read_bytes()
start = 8 + int.from_bytes(raw[:8], "little")
fields = json.loads(raw[8:start])
assert len(fields) == 195, len(fields)
assert not any(k.startswith(("layers.6.", "layers.8.")) for k in fields)
W5, W7 = {}, {}
for name, t in fields.items():
    if name.startswith("layers.5.") or name.startswith("layers.7."):
        lo, hi = t["data_offsets"]
        arr = np.frombuffer(raw[start + lo:start + hi], types[t["dtype"]]).reshape(t["shape"])
        (W5 if name.startswith("layers.5.") else W7)[name[9:]] = arr
assert len(W5) == 60 and len(W7) == 62, (len(W5), len(W7))
streams = np.fromfile("streams", np.uint16).reshape(T, R, D)
print("oracle tensors", len(fields), "layer5", len(W5), "layer7", len(W7),
      "input SHA256", hashlib.sha256(streams.tobytes()).hexdigest())


def acc(x):
    return np.add.accumulate(np.concatenate((np.zeros_like(x[..., :1]), x), axis=-1), axis=-1)[..., -1]


def seq0(x):
    z = np.zeros((1,) + x.shape[1:], dtype=f)
    return np.add.accumulate(np.concatenate((z, x), axis=0), axis=0)[-1]


def sig(x):
    return np.asarray(1 / (1 + np.exp(-x.astype(np.float64))), dtype=f)


def dense(W, name, x, splits=None):
    matrix = ex(W[name + ".weight"])
    xv = ex(x)
    if not splits:
        return acc((matrix * xv).astype(f))
    parts = np.split(matrix, splits, axis=1)
    xs = np.split(xv, splits)
    cols = [acc((u * v).astype(f)) for u, v in zip(parts, xs, strict=True)]
    return acc(np.stack(cols, axis=-1).astype(f))


def rms(x, W, name):
    z = ex(x)
    ss = acc((z * z).astype(f))
    inv = f(1 / math.sqrt(float(ss / f(D)) + float(f(1e-5))))
    return b((z * inv * ex(W[name + ".weight"])).astype(f))


def read_norm(W, x, site):
    if site == "shortcut":
        rn, nn = "shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm"
    elif site == "attention":
        rn, nn = "attention_connection.reader.read_logit", "attention_norm"
    else:
        assert site == "ffn"
        rn, nn = "ffn_connection.reader.read_logit", "ffn_norm"
    factors = ex(b(sig(ex(W[rn]))))
    mix = b(acc((ex(x).T * factors).astype(f)))
    return rms(mix, W, nn)


def write_eager(W, x, u, site):
    path = site + "_connection.writer."
    retain = ex(b(f(1) - f(0.1) * sig(-ex(W[path + "discount.retention_logit"]))))
    gate = ex(b(f(2) * sig(ex(W[path + "write_logit"]))))
    keep = ex(b((ex(x) * retain[:, None]).astype(f)))
    return b((keep + ex(u) * gate[:, None]).astype(f))


def index_norm(x, W, name):
    path = "attention.indexer." + name
    z = ex(x)
    avg = acc(z) / f(z.size)
    center = (z - avg).astype(f)
    var = acc((center * center).astype(f))
    inv = f(1 / math.sqrt(float(var / f(z.size)) + float(f(1e-6))))
    return b((center * inv * ex(W[path + ".weight"]) + ex(W[path + ".bias"])).astype(f))


def encode_linear(x):
    blocks = ex(x).reshape(-1, I)
    peak = np.abs(blocks).max(axis=1)
    scale = np.where(peak == 0, f(1), peak / f(448)).astype(f)
    units = (blocks / scale[:, None]).astype(f)
    assert np.isfinite(units).all()
    assert float(np.max(np.abs(units))) <= float(np.nextafter(f(448), f(449)))
    codes = mx.e4m3_encode(np.clip(units, f(-448), f(448)))
    raw_blocks = np.concatenate((scale.view(np.uint8).reshape(-1, 4), codes), axis=1)
    decoded = (mx.e4m3_decode(codes) * scale[:, None]).astype(f).reshape(-1)
    return decoded, raw_blocks


def select_ids(scores, limit):
    ids = [i for i, s in enumerate(scores)
           if sum((z, -j) > (s, -i) for j, z in enumerate(scores)) < limit]
    return np.array(sorted(ids), dtype=np.uint32)


def expert(W, op, x, records):
    codes = mx.dense_codes(W[op + ".weight"], D, D)
    sc = W[op + ".weight_scale"]
    assert np.all(sc < 255)
    a, sa = mx.quant_mxfp8(x, 1, D)
    y = mx.w2_read(codes, sc, D, D, a, sa, mx.Cfg())[0]
    assert np.isfinite(y).all()
    records.extend([(op + ".sc", sa), (op + ".a", a), (op + ".y", y)])
    return y


def moe(W, shortcut, ffn, post, records):
    logits = dense(W, "gate", shortcut)
    down = b(dense(W, "routed_expert_down_proj", shortcut))
    ids, weights = mx.route(logits, W["router_biases"], K, f(3.16))
    records.extend([("logits", logits), ("down", down),
                    ("route_ids", np.array(ids, np.uint32)),
                    ("route_w", np.array(weights, f))])
    total = np.zeros(D, f)
    for e, weight in sorted(zip(ids, weights, strict=True)):
        op = f"experts.{e}."
        y = expert(W, op + "w1", down, records)
        mid = mx.act_routed(y, 16)
        records.append((op + "mid", mid))
        out = b(expert(W, op + "w2", mid, records))
        records.append((op + "out", out))
        total = (total + (weight * ex(out)).astype(f)).astype(f)
    norm = rms(b(total), W, "routed_expert_norm")
    up = b(dense(W, "routed_expert_up_proj", norm))
    pre = b(dense(W, "shared_experts.w1", ffn))
    act = mx.act_shared(ex(pre), 16)
    shared = b(dense(W, "shared_experts.w2", act, [22, 43]))
    update = b((ex(up) + ex(shared)).astype(f))
    out = write_eager(W, post, update, "ffn")
    records.extend([("total", total), ("latent_norm", norm), ("up", up), ("shared_pre", pre),
                    ("shared_mid", act), ("shared", shared), ("update", update), ("post", out)])
    return out


def gdp_token(W7, normed, states, pos, records):
    q = b(dense(W7, "attention.wq", normed))
    k = b(dense(W7, "attention.wk", normed))
    v = b(dense(W7, "attention.wv", normed))
    zall = b(dense(W7, "attention.wo_gate", normed))
    ball = b(dense(W7, "attention.w_beta", normed))
    aall = b(dense(W7, "attention.w_decay", normed))
    qconv = W7["attention.q_conv1d.weight"]
    kconv = W7["attention.k_conv1d.weight"]
    vconv = W7["attention.v_conv1d.weight"]
    onorm = W7["attention.o_norm.weight"]
    alogv = W7["attention.decay.A_log"]
    dtv = W7["attention.decay.dt_bias"]
    outs = []
    for h in range(GH):
        x = np.concatenate([
            q[h * GQK:(h + 1) * GQK],
            k[h * GSL * GQK:(h + 1) * GSL * GQK],
            v[h * GSL * GV:(h + 1) * GSL * GV],
        ]).astype(np.uint16)
        z = zall[h * GV:(h + 1) * GV].astype(np.uint16)
        bh = ball[h * GSL:(h + 1) * GSL].astype(np.uint16)
        ah = aall[h:h + 1].astype(np.uint16)
        taps = np.concatenate([
            qconv[h * GQK:(h + 1) * GQK],
            kconv[h * GSL * GQK:(h + 1) * GSL * GQK],
            vconv[h * GSL * GV:(h + 1) * GSL * GV],
        ], axis=0).astype(np.uint16)
        on = onorm[h * GV:(h + 1) * GV].astype(np.uint16)
        next_state, past, memory = states[h]
        if pos != next_state or pos >= 1048576:
            raise ValueError("position")
        past_f = ex(past)
        xt = ex(x)
        tf = ex(taps)
        u = np.zeros(C, f)
        for ti in range(3):
            u = (u + (past_f[ti] * tf[:, ti]).astype(f)).astype(f)
        u = (u + (xt * tf[:, 3]).astype(f)).astype(f)
        s = (1.0 / (1.0 + np.exp(-u.astype(np.float64)))).astype(f)
        conv = ex(b((u * s).astype(f)))

        def normalize(vec):
            ss = acc((vec * vec).astype(f))
            gain = f(1 / math.sqrt(float(ss) + 1e-6))
            return (vec * gain).astype(f)

        qscaled = normalize(conv[:GQK])
        conv[:GQK] = (qscaled * f(1 / math.sqrt(float(GQK)))).astype(f)
        av = f(ex(ah)[0] + ex(dtv[h:h + 1])[0])
        dt = f(float(max(f(0), av)) + math.log1p(math.exp(-abs(float(av)))))
        expa = f(math.exp(float(ex(alogv[h:h + 1])[0])))
        g = f(-expa * dt)
        decay = f(math.exp(max(-20.0, float(g))))
        m = (memory * decay).astype(f)
        for si in range(GSL):
            kvec = normalize(conv[(si + 1) * GQK:(si + 2) * GQK].copy())
            beta = f(1.0 / (1.0 + math.exp(-float(ex(bh[si:si + 1])[0]))))
            vvec = conv[(GSL + 1) * GQK + si * GV:(GSL + 1) * GQK + (si + 1) * GV]
            delta = seq0((kvec[:, None] * m).astype(f))
            delta = (beta * (vvec - delta)).astype(f)
            m = (m + (kvec[:, None] * delta[None, :]).astype(f)).astype(f)
        y = seq0((conv[:GQK][:, None] * m).astype(f))
        zf = ex(z)
        sz = (1.0 / (1.0 + np.exp(-zf.astype(np.float64)))).astype(f)
        y2 = (ex(b(y)) * (zf * sz).astype(f)).astype(f)
        ss = acc((y2 * y2).astype(f))
        div = f(ss / f(GV))
        gain = f(1 / math.sqrt(float(div) + 1e-5))
        out = b(((y2 * gain).astype(f) * ex(on)).astype(f))
        newpast = np.stack([past[1], past[2], x], axis=0).astype(np.uint16)
        states[h] = (next_state + 1, newpast, m)
        records.extend([(f"h{h}.x", x), (f"h{h}.z", z), (f"h{h}.b", bh),
                        (f"h{h}.a", ah), (f"h{h}.out", out)])
        outs.append(out)
    return np.concatenate(outs).astype(np.uint16)


states = [(0, np.zeros((3, C), np.uint16), np.zeros((GQK, GV), f)) for _ in range(GH)]
records = []
post5_list, post6_list = [], []
for t in range(T):
    xin = streams[t]
    input5 = read_norm(W5, xin, "attention")
    shortcut5 = read_norm(W5, xin, "shortcut")
    q5 = b(dense(W5, "attention.wq", input5))
    k5 = b(dense(W5, "attention.wk", input5))
    v5 = b(dense(W5, "attention.wv", input5))
    iq5 = b(dense(W5, "attention.indexer.wq_b", index_norm(input5, W5, "q_input_norm")))
    ik5 = index_norm(b(dense(W5, "attention.indexer.wk", input5)), W5, "k_norm")
    ws5 = b(dense(W5, "attention.indexer.weights_proj", input5))
    records.extend([("input5", input5), ("q5", q5), ("k5", k5), ("v5", v5),
                    ("iq5", iq5), ("ik5", ik5), ("ws5", ws5)])
    key_deg, key_raw = encode_linear(ik5)
    keys_deg, keys_raw = encode_linear(k5)
    vals_deg, vals_raw = encode_linear(v5)
    records.extend([("key", key_raw.reshape(-1)), ("kblocks", keys_raw.reshape(-1)),
                    ("vblocks", vals_raw.reshape(-1))])
    # cache rows: append current row before scoring (self eligible)
    row_key = key_deg
    row_k = keys_deg
    row_v = vals_deg
    if t == 0:
        cache_rows = []
    cache_rows.append((row_key, row_k, row_v))
    iq_deg = encode_linear(iq5)[0].reshape(N, I)
    scores = np.zeros(t + 1, dtype=f)
    for h in range(N):
        wh = ex(ws5[h:h + 1])[0]
        for r in range(t + 1):
            dot = acc((iq_deg[h] * cache_rows[r][0]).astype(f))
            term = f(f(max(f(0), dot) * wh) * f(1.0 / 32.0))
            scores[r] = f(scores[r] + term)
    ids = select_ids(scores, 2048)
    q5m = ex(q5).reshape(H, V)
    sel = [int(i) for i in ids]
    logits = np.stack([acc((q5m * cache_rows[i][1]).astype(f)) * f(1.0 / 16.0) for i in sel], axis=1)
    peak = logits.max(axis=1, keepdims=True)
    probs = np.exp((logits - peak).astype(np.float64)).astype(f)
    probs = (probs / acc(probs)[:, None]).astype(f)
    vstack = np.stack([cache_rows[i][2] for i in sel], axis=1)
    heads = b(acc((probs[:, None, :] * vstack[None, :, :]).astype(f))).ravel()
    records.extend([("scores", scores), ("ids", ids), ("heads", heads)])
    wo5 = b(dense(W5, "attention.wo", heads, [11 * V, 22 * V]))
    post_attn5 = write_eager(W5, xin, wo5, "attention")
    ffn5 = read_norm(W5, post_attn5, "ffn")
    records.extend([("wo5", wo5), ("post_attn5", post_attn5),
                    ("ffn_in5", ffn5), ("shortcut5", shortcut5)])
    post5 = moe(W5, shortcut5, ffn5, post_attn5, records)
    post5_list.append(post5)

    normed6 = read_norm(W7, post5, "attention")
    shortcut6 = read_norm(W7, post5, "shortcut")
    records.extend([("normed6", normed6), ("shortcut6", shortcut6)])
    heads6 = gdp_token(W7, normed6, states, t, records)
    wo6 = b(dense(W7, "attention.wo", heads6, [3 * GV, 6 * GV]))
    post_attn6 = write_eager(W7, post5, wo6, "attention")
    ffn6 = read_norm(W7, post_attn6, "ffn")
    records.extend([("wo6", wo6), ("post_attn6", post_attn6), ("ffn_in6", ffn6)])
    post6 = moe(W7, shortcut6, ffn6, post_attn6, records)
    post6_list.append(post6)


def rec_bytes(v):
    arr = np.asarray(v)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr.tobytes(order="C")


actual = Path("trace.bin").read_bytes()
offset = 0
for idx, (label, val) in enumerate(records):
    want = rec_bytes(val)
    got = actual[offset:offset + len(want)]
    if got != want:
        k = next((k for k, (u, v) in enumerate(zip(want, got)) if u != v), len(got))
        raise AssertionError((label, idx, offset, k, want[k:k + 8], got[k:k + 8]))
    offset += len(want)
assert offset == len(actual), (offset, len(actual))
print("oracle trace bytes", offset, "records", len(records))

l5_bytes = b"".join(rec_bytes(x) for x in post5_list)
assert Path("layer5_out.bin").read_bytes() == l5_bytes, "layer5 boundary"
out_bytes = b"".join(rec_bytes(x) for x in post6_list)
assert Path("output.bin").read_bytes() == out_bytes, "output"
print("layer5_out SHA256", hashlib.sha256(l5_bytes).hexdigest())
print("output SHA256", hashlib.sha256(out_bytes).hexdigest())

state_bytes = Path("state.bin").read_bytes()
assert len(state_bytes) == GH * (4 + 3 * C * 2 + GQK * GV * 4), len(state_bytes)
off = 0
for h in range(GH):
    nxt, past, memory = states[h]
    want = struct.pack("<I", nxt) + past.astype("<u2").tobytes() + memory.astype("<f4").tobytes()
    assert len(want) == 4 + 3 * C * 2 + GQK * GV * 4
    got = state_bytes[off:off + len(want)]
    if got != want:
        k = next((k for k, (u, v) in enumerate(zip(want, got)) if u != v), len(got))
        raise AssertionError(("state", h, k, want[k:k + 8], got[k:k + 8]))
    off += len(want)
print("state SHA256", hashlib.sha256(state_bytes).hexdigest())
print("base verify OK", "tokens", T, "heads", GH, "experts", E)
print("oracle PASS")
