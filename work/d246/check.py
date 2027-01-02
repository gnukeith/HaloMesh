"""D246 layer-5 sparse mixer CPU miniature: deterministic inputs and independent oracle.

Modes:
  prepare  - assert pinned source declarations are present, no generated files
  generate - write model.bin and streams.bin
  verify   - recompute rows, selections, invariants and checkpoint mixer outputs
             from model.bin/streams.bin and compare byte-for-byte with C++ outputs
"""
from pathlib import Path
import hashlib
import json
import math
import struct
import sys

import numpy as np

F32 = np.float32
T, D, H, V, N, I, LIMIT, RANKS, PAGE = 2051, 64, 4, 256, 4, 128, 2048, 3, 64
CHECKPOINTS = [0, 1, 2, 63, 64, 1023, 2046, 2047, 2048, 2049, 2050]
MAGIC = b"HM246M01"
HDR_FMT = "<10I"
ARRAY_NAMES = (
    "attn_read_logit",
    "attn_norm_weight",
    "wq",
    "wk",
    "wv",
    "wo",
    "idx_qnorm_weight",
    "idx_qnorm_bias",
    "idx_wq_b",
    "idx_wk",
    "idx_weights",
    "idx_knorm_weight",
    "idx_knorm_bias",
)
ARRAY_SHAPES = (
    (3,),
    (D,),
    (H * V, D),
    (V, D),
    (V, D),
    (D, H * V),
    (D,),
    (D,),
    (N * I, D),
    (I, D),
    (N, D),
    (I,),
    (I,),
)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def bf16(x):
    a = np.asarray(x, dtype=F32)
    u = a.view(np.uint32)
    nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return np.where(nan, np.uint32(0x7FC0), r).astype(np.uint16)


def expand(u):
    return (np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(F32)


def acc_last(x, axis=-1):
    return np.add.accumulate(x, axis=axis, dtype=F32)[..., -1]


def sigmoid_decl(x):
    return np.asarray(1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64))), dtype=F32)


def project(w_bf, x_bf):
    # w_bf [out, D], x_bf [D] -> BF16 [out], ordered FP32 dot.
    prod = expand(w_bf).astype(F32) * expand(x_bf).astype(F32)[None, :]
    return bf16(acc_last(prod, axis=1))


def norm_affine(x_bf, w_bf, b_bf):
    x = expand(x_bf).astype(F32)
    avg = F32(acc_last(x) / F32(len(x)))
    d = (x - avg).astype(F32)
    var = F32(acc_last(d * d))
    inv = F32(1.0 / math.sqrt(float(F32(var / F32(len(x)))) + float(F32(1.0e-6))))
    return bf16(((x - avg) * inv) * expand(w_bf) + expand(b_bf))


def rms_norm(x_bf, g_bf):
    x = expand(x_bf).astype(F32)
    ss = F32(acc_last(x * x))
    inv = F32(1.0 / math.sqrt(float(F32(ss / F32(D))) + float(F32(1.0e-5))))
    return bf16((x * inv) * expand(g_bf))


def read_norm(streams_3d, read_logit, norm_weight):
    mix = np.zeros(D, dtype=F32)
    for s in range(3):
        g = expand(bf16(sigmoid_decl(expand(read_logit[s]))))
        mix = (mix + F32(g) * expand(streams_3d[s]).astype(F32)).astype(F32)
    return rms_norm(bf16(mix), norm_weight)


def encode_block(x_bf):
    x = expand(x_bf).astype(F32)
    peak = F32(np.max(np.abs(x)))
    scale = F32(1.0) if peak == 0 else F32(peak / F32(448.0))
    require(np.isfinite(scale) and scale > 0, "cache scale")
    a = (np.abs(x) / scale).astype(F32)
    bits = a.view(np.uint32)
    exp_unbiased = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - 127
    e = np.where(a < F32(0.015625), np.int32(1), exp_unbiased + 7)
    scaled = np.ldexp(a, (10 - e).astype(np.int32)).astype(F32)
    rint = np.rint(scaled).astype(np.int64)
    u = rint + (e.astype(np.int64) - 1) * 8
    u = np.minimum(u, 126)
    sign = ((np.asarray(x_bf, dtype=np.uint32) >> 8) & 128).astype(np.uint8)
    codes = (u.astype(np.uint8) | sign).astype(np.uint8)
    return scale, codes


def decode_block(scale, codes):
    c = np.asarray(codes, dtype=np.uint32) & np.uint32(127)
    mag = np.where(c < 8, c, 8 + (c & 7)).astype(F32)
    sh = np.maximum(1, (c >> np.uint32(3)).astype(np.int32)) - 10
    val = np.ldexp(mag, sh).astype(F32)
    val = np.where((np.asarray(codes, dtype=np.uint32) & np.uint32(128)) != 0, -val, val)
    return (val * F32(scale)).astype(F32)


def read_model(path):
    raw = Path(path).read_bytes()
    require(len(raw) >= 48 and raw[:8] == MAGIC, "model magic")
    hdr = struct.unpack_from(HDR_FMT, raw, 8)
    require(hdr == (1, D, H, V, N, I, T, LIMIT, RANKS, PAGE), "model header")
    off = 48
    out = {}
    for name, shape in zip(ARRAY_NAMES, ARRAY_SHAPES, strict=True):
        n = math.prod(shape)
        require(off + 2 * n <= len(raw), "model length")
        out[name] = np.frombuffer(raw, dtype="<u2", count=n, offset=off).reshape(shape).copy()
        off += 2 * n
    require(off == len(raw), "model trailing bytes")
    return out


def check_contract(cycle):
    p = json.loads((cycle / "public/params.json").read_bytes())
    require(p["dim"] == 5632 and p["n_heads"] == 32 and p["head_dim"] == 256, "params dims")
    require(p["n_kv_heads"] == 1 and p["norm_eps"] == 1e-5 and p["nope"] == "nope", "params glue")
    require(p["hybrid_layer_pattern"][:7] == "M-M-M*E" and p["hybrid_layer_pattern"][5:7] == "*E",
            "layer5 pattern")
    dsa = p["dsa"]
    require((dsa["topk"], dsa["n_heads"], dsa["head_dim"], dsa["norm_eps"]) == (2048, 8, 128, 1e-6),
            "dsa params")
    require(dsa["fp8_indexer"] is True and dsa["fp8_kv_cache"] is True, "fp8 flags")
    require(dsa["sharing"].split(",")[5] == "full", "layer5 sharing")
    model = (cycle / "public/official-model.txt").read_text()
    require("topk_indices_buffer = torch.empty(" in model and "config.index_topk" in model,
            "topk buffer shape")
    require("from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import" in model and
            "MistralSparseMQAAttention" in model, "missing sparse_mqa body")
    loader = (cycle / "e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp").read_text()
    require("pattern position" in loader and "OWN_REPLICATE" in loader and
            "attention.indexer.wq_b.weight" in loader and "attention.wo.weight" in loader,
            "loader bindings")


def generate():
    # Deterministic synthetic weights and streams; no real weights or payloads.
    rng = np.random.default_rng(246)
    fields = {}

    def mat(shape, scale=0.125):
        vals = rng.uniform(-1.0, 1.0, size=math.prod(shape)).astype(F32) * F32(scale)
        fields_key = bf16(vals).reshape(shape)
        return fields_key

    fields["attn_read_logit"] = bf16(rng.uniform(-1.0, 1.0, size=3).astype(F32))
    fields["attn_norm_weight"] = bf16(F32(1.0) + rng.uniform(-0.25, 0.25, size=D).astype(F32) * F32(0.5))
    fields["wq"] = mat((H * V, D), 0.125)
    fields["wk"] = mat((V, D), 0.125)
    fields["wv"] = mat((V, D), 0.125)
    fields["wo"] = mat((D, H * V), 0.125)
    fields["idx_qnorm_weight"] = bf16(F32(1.0) + rng.uniform(-0.25, 0.25, size=D).astype(F32) * F32(0.5))
    fields["idx_qnorm_bias"] = bf16(rng.uniform(-0.25, 0.25, size=D).astype(F32) * F32(0.5))
    fields["idx_wq_b"] = mat((N * I, D), 0.125)
    fields["idx_wk"] = mat((I, D), 0.125)
    fields["idx_weights"] = mat((N, D), 0.125)
    fields["idx_knorm_weight"] = bf16(F32(1.0) + rng.uniform(-0.25, 0.25, size=I).astype(F32) * F32(0.5))
    fields["idx_knorm_bias"] = bf16(rng.uniform(-0.25, 0.25, size=I).astype(F32) * F32(0.5))
    out = bytearray(MAGIC)
    out += struct.pack(HDR_FMT, 1, D, H, V, N, I, T, LIMIT, RANKS, PAGE)
    for name in ARRAY_NAMES:
        arr = np.ascontiguousarray(fields[name], dtype="<u2")
        out += arr.tobytes()
    Path("model.bin").write_bytes(bytes(out))
    streams = rng.uniform(-2.0, 2.0, size=(T, 3, D)).astype(F32)
    streams_bf = bf16(streams)
    require(np.all(np.isfinite(expand(streams_bf))), "stream finite")
    Path("streams.bin").write_bytes(np.ascontiguousarray(streams_bf, dtype="<u2").tobytes())
    print("generated model", len(out), "bytes streams", streams_bf.nbytes, "bytes",
          "model_sha256", hashlib.sha256(out).hexdigest(),
          "streams_sha256", hashlib.sha256(streams_bf.tobytes()).hexdigest())


def rank_range(total, r):
    base, rem = divmod(total, RANKS)
    start = r * base + min(r, rem)
    count = base + (1 if r < rem else 0)
    return start, start + count


def select_prefix(scores, limit):
    scores = np.asarray(scores, dtype=F32)
    require(bool(np.all(np.isfinite(scores))), "nonfinite index score")
    ids = np.argsort(-scores, kind="stable")[: min(limit, len(scores))]
    return np.sort(ids).astype(np.uint32)


def validate_selection(scores, ids, limit):
    n = len(scores)
    k = min(limit, n)
    require(len(ids) == k, "selected count")
    require(bool(np.all(ids[:-1] < ids[1:])), "selected not sorted unique")
    require(bool(np.all(ids < n)), "selected not causal")
    if k == n:
        require(bool(np.array_equal(ids, np.arange(n, dtype=np.uint32))), "full selection")
        return
    selected = np.zeros(n, dtype=bool)
    selected[ids] = True
    thr = np.min(scores[ids])
    greater = scores > thr
    require(int(np.count_nonzero(greater)) <= k, "topk greater count")
    require(bool(np.all(selected[greater])), "topk missing greater")
    equal = np.flatnonzero(scores == thr)
    need = k - int(np.count_nonzero(greater))
    require(len(equal) >= need, "topk tie pool")
    expected_tie = equal[:need]
    got_tie = ids[scores[ids] == thr]
    require(bool(np.array_equal(got_tie, expected_tie)), "topk tie lower position")
    require(int(np.count_nonzero(selected)) == k, "topk selected set")


def verify():
    cycle = Path(sys.argv[1])
    check_contract(cycle)
    contract = Path("contract.txt").read_text()
    require("UNSUPPORTED earliest=sparse_mqa_forward_body_absent" in contract and
            "UNSUPPORTED next=cache_writer_scale_and_eviction_policy_at_2048_2049" in contract,
            "contract markers")
    m = read_model("model.bin")
    streams = np.frombuffer(Path("streams.bin").read_bytes(), dtype="<u2").reshape(T, 3, D)
    require(streams.size * 2 == Path("streams.bin").stat().st_size, "streams size")

    # Independent per-token projections, row encoding and index selection.
    rows_raw = Path("rows.bin").read_bytes()
    require(len(rows_raw) == T * 660, "rows.bin size")
    sel_raw = Path("selected.bin").read_bytes()
    attn_raw = Path("attn.bin").read_bytes()
    require(len(attn_raw) >= 4, "attn.bin")
    attn_count = struct.unpack_from("<I", attn_raw, 0)[0]
    require(attn_count == len(CHECKPOINTS), "attn count")
    attn_off = 4
    attn_expected = {}
    for tok in CHECKPOINTS:
        require(attn_off + 4 + 2 * D <= len(attn_raw), "attn record")
        got_tok = struct.unpack_from("<I", attn_raw, attn_off)[0]
        require(got_tok == tok, "attn token")
        attn_off += 4
        attn_expected[tok] = np.frombuffer(attn_raw, dtype="<u2", count=D, offset=attn_off).copy()
        attn_off += 2 * D
    require(attn_off == len(attn_raw), "attn trailing")

    key_dec = np.empty((T, I), dtype=F32)
    k_dec = np.empty((T, V), dtype=F32)
    v_dec = np.empty((T, V), dtype=F32)
    q_words = np.empty((T, H * V), dtype=np.uint16)
    rows_raw_expected = bytearray()
    sel_pos = 0
    total_selected = 0
    current_included = 0
    boundary = {}
    attn_got = {}
    for t in range(T):
        inp = read_norm(streams[t], m["attn_read_logit"], m["attn_norm_weight"])
        q = project(m["wq"], inp)
        k = project(m["wk"], inp)
        v = project(m["wv"], inp)
        iq_in = norm_affine(inp, m["idx_qnorm_weight"], m["idx_qnorm_bias"])
        iq = project(m["idx_wq_b"], iq_in)
        ik = norm_affine(project(m["idx_wk"], inp), m["idx_knorm_weight"], m["idx_knorm_bias"])
        w = project(m["idx_weights"], inp)
        q_words[t] = q
        kscale, kcodes = encode_block(k[:I])
        kscale2, kcodes2 = encode_block(k[I:])
        vscale, vcodes = encode_block(v[:I])
        vscale2, vcodes2 = encode_block(v[I:])
        kscale_key, kcodes_key = encode_block(ik)
        key_dec[t] = decode_block(kscale_key, kcodes_key)
        k_dec[t, :I] = decode_block(kscale, kcodes)
        k_dec[t, I:] = decode_block(kscale2, kcodes2)
        v_dec[t, :I] = decode_block(vscale, vcodes)
        v_dec[t, I:] = decode_block(vscale2, vcodes2)
        # Row layout matches A148: Pair k, Pair v, Block key.
        row_bytes = (struct.pack("<f", float(kscale)) + kcodes.tobytes() +
                     struct.pack("<f", float(kscale2)) + kcodes2.tobytes() +
                     struct.pack("<f", float(vscale)) + vcodes.tobytes() +
                     struct.pack("<f", float(vscale2)) + vcodes2.tobytes() +
                     struct.pack("<f", float(kscale_key)) + kcodes_key.tobytes())
        require(len(row_bytes) == 660, "row byte layout")
        rows_raw_expected += row_bytes
        # Rank partial score reduction in ascending rank order.
        partials = []
        for r in range(RANKS):
            start, end = rank_range(N, r)
            local = np.zeros(t + 1, dtype=F32)
            for h in range(start, end):
                qs, qc = encode_block(iq[h * I:(h + 1) * I])
                qd = decode_block(qs, qc)
                prod = (key_dec[:t + 1] * qd[None, :]).astype(F32)
                dot = acc_last(prod, axis=1)
                contrib = (np.maximum(F32(0.0), dot) * F32(expand(w[h])) * F32(1.0 / 32.0)).astype(F32)
                local = (local + contrib).astype(F32)
            partials.append(local)
        scores = np.zeros(t + 1, dtype=F32)
        for r in range(RANKS):
            scores = (scores + partials[r]).astype(F32)
        ids = select_prefix(scores, LIMIT)
        validate_selection(scores, ids, LIMIT)
        require(bool(np.all(np.isfinite(scores))), "score finite")
        # Read C++ selected record.
        require(sel_pos + 2 <= len(sel_raw), "selected count read")
        cnt = struct.unpack_from("<H", sel_raw, sel_pos)[0]
        sel_pos += 2
        require(cnt == len(ids), f"selected count token {t}: {cnt} vs {len(ids)}")
        require(sel_pos + 2 * cnt <= len(sel_raw), "selected ids read")
        got_ids = np.frombuffer(sel_raw, dtype="<u2", count=cnt, offset=sel_pos).astype(np.uint32)
        sel_pos += 2 * cnt
        require(bool(np.array_equal(got_ids, ids)), f"selected ids token {t}")
        total_selected += cnt
        inc = bool(np.any(ids == t))
        if inc:
            current_included += 1
        if t in (2047, 2048, 2049, 2050):
            all_ids = np.arange(t + 1, dtype=np.uint32)
            evicted = np.setdiff1d(all_ids, ids, assume_unique=True)
            boundary[t] = (cnt, inc, evicted.tolist(), int(ids[0]), int(ids[-1]))
        if t in CHECKPOINTS:
            # Attention for all ranks/heads at this checkpoint.
            heads_all = np.empty(H * V, dtype=np.uint16)
            rank_partials = []
            for r in range(RANKS):
                hstart, hend = rank_range(H, r)
                for h in range(hstart, hend):
                    qh = expand(q[h * V:(h + 1) * V]).astype(F32)
                    prod = (k_dec[ids] * qh[None, :]).astype(F32)
                    dot = acc_last(prod, axis=1)
                    logits = (dot * F32(1.0 / 16.0)).astype(F32)
                    peak = F32(np.max(logits))
                    ex = np.exp((logits - peak).astype(np.float64)).astype(F32)
                    total = F32(acc_last(ex))
                    weights = (ex / total).astype(F32)
                    wv = np.add.accumulate(weights[:, None] * v_dec[ids], axis=0, dtype=F32)[-1]
                    heads_all[h * V:(h + 1) * V] = bf16(wv)
                # rank wo partial over this rank's head columns
                start, end = rank_range(H, r)
                wcols = expand(m["wo"][:, start * V:end * V]).astype(F32)
                hcols = expand(heads_all[start * V:end * V]).astype(F32)
                p = acc_last((wcols * hcols[None, :]).astype(F32), axis=1)
                rank_partials.append(p.astype(F32))
            y = np.zeros(D, dtype=F32)
            for r in range(RANKS):
                y = (y + rank_partials[r]).astype(F32)
            out = bf16(y)
            require(bool(np.array_equal(out, attn_expected[t])), f"attn token {t}")
            attn_got[t] = out
    require(sel_pos == len(sel_raw), "selected trailing")
    require(bytes(rows_raw_expected) == rows_raw, "rows.bin byte mismatch")
    require(boundary[2047][0] == 2048 and boundary[2047][1] and not boundary[2047][2],
            "boundary 2047")
    require(boundary[2048][0] == 2048 and len(boundary[2048][2]) == 1, "boundary 2048 eviction")
    require(boundary[2049][0] == 2048 and len(boundary[2049][2]) == 2, "boundary 2049 eviction")
    require(boundary[2050][0] == 2048 and len(boundary[2050][2]) == 3, "boundary 2050 eviction")
    # Boundary exact selected IDs must be sorted causal and current inclusion exact.
    for t, (cnt, inc, ev, first, last) in boundary.items():
        require(cnt == 2048 and first <= t and last <= t, "boundary causal")
    print("oracle PASS rows=2051 selected_total", total_selected,
          "current_included", current_included,
          "rows_sha256", hashlib.sha256(rows_raw).hexdigest(),
          "selected_sha256", hashlib.sha256(sel_raw).hexdigest(),
          "attn_sha256", hashlib.sha256(attn_raw).hexdigest())
    for t in sorted(boundary):
        cnt, inc, ev, first, last = boundary[t]
        print(f"oracle BOUNDARY pos={t} rows={t + 1} selected={cnt} current_included={int(inc)} "
              f"evicted={ev} first={first} last={last}")


def main():
    cycle = Path(sys.argv[1])
    mode = sys.argv[2]
    require(sys.byteorder == "little" and __debug__, "host assumptions")
    if mode == "prepare":
        check_contract(cycle)
        print("contract pinned source checks OK")
    elif mode == "generate":
        generate()
    elif mode == "verify":
        verify()
    else:
        raise SystemExit("mode")


if __name__ == "__main__":
    main()
