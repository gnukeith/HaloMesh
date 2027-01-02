"""Full-shape byte accounting for E2's operator and for the layer-0 GDP inputs.

Every number is arithmetic from public/params.json and the E09 ownership rule
(units split as base = units // ranks, the first units % ranks ranks get one
extra unit, contiguous).  None of it is a measurement.
"""
import json
import sys
from pathlib import Path

cfg = json.loads((Path(sys.argv[1]) / "params.json").read_bytes())
D = cfg["dim"]
R = cfg["residual"]["wide_residual"]["num_residuals"]
V = cfg["vocab_size"]
T = int(sys.argv[2])
RANKS = int(sys.argv[3])
g = cfg["gdp"]
H = g["num_householder"]
qk, vv = g["n_qk_heads"] * g["qk_head_dim"], g["n_v_heads"] * g["v_head_dim"]
K = g["conv_kernel_size"]
EPS = cfg["norm_eps"]

print(f"geometry D={D} R={R} V={V} ranks={RANKS} T={T} eps={EPS}")
print(f"gdp heads={g['n_qk_heads']} qk_dim={g['qk_head_dim']} v_dim={g['v_head_dim']} "
      f"householder={H} conv_k={K} qk={qk} vv={vv}")

print("\n-- E2 operator, per token and at T --")
for name, per in (("streams read [T,R,D]", R * D * 2), ("mix [T,D]", D * 2),
                  ("normed written [T,D]", D * 2)):
    print(f"{name:24s} {per:>12d} B/token {per * T:>18d} B at T")
print(f"{'total traffic':24s} {(R + 1) * D * 2:>12d} B/token {(R + 1) * D * 2 * T:>18d} B at T")
print(f"{'glue per rank':24s} {R * 2 + D * 2:>12d} B (read_logit {R * 2} B + norm {D * 2} B, replicated)")


def split(units):
    base, rem = divmod(units, RANKS)
    return [base + (1 if r < rem else 0) for r in range(RANKS)]


def rows_per_rank(units, unit_size):
    return [n * unit_size for n in split(units)]


print("\n-- layer-0 GDP in-projection, fused wqkv_gate (upstream order wq;wk;wv;wo_gate) --")
parts = [("wq", qk, D, g["n_qk_heads"], g["qk_head_dim"], 1),
         ("wk", H * qk, D, g["n_qk_heads"], H * g["qk_head_dim"], 1),
         ("wv", H * vv, D, g["n_v_heads"], H * g["v_head_dim"], 1),
         ("wo_gate", vv, D, g["n_v_heads"], g["v_head_dim"], 1)]
total_rows = [0] * RANKS
total_bytes = [0] * RANKS
for name, rows, cols, units, unit, axis in parts:
    per = rows_per_rank(units, unit)
    for r in range(RANKS):
        total_rows[r] += per[r]
        total_bytes[r] += per[r] * cols * 2
    print(f"{name:9s} published [{rows},{cols}] units={units} unit={unit} "
          f"rows/rank={per} bytes/rank={[p * cols * 2 for p in per]}")
print(f"fused wqkv_gate rows/rank={total_rows} bytes/rank={total_bytes} "
      f"total={sum(total_bytes)} B")

print("\n-- remaining layer-0 GDP weights --")
for name, rows, cols, units, unit, axis in (
        ("wo", D, vv, g["n_v_heads"], g["v_head_dim"], 2),
        ("w_beta", H * g["n_v_heads"], D, g["n_v_heads"], H, 1),
        ("w_decay", g["n_v_heads"], D, g["n_v_heads"], 1, 1),
        ("o_norm", vv, 0, g["n_v_heads"], g["v_head_dim"], 1),
        ("A_log", g["n_v_heads"], 0, g["n_v_heads"], 1, 1),
        ("dt_bias", g["n_v_heads"], 0, g["n_v_heads"], 1, 1)):
    per = rows_per_rank(units, unit)
    if axis == 2:
        b = [p * rows * 2 for p in per]
    else:
        b = [p * (cols * 2 if cols else 2) for p in per]
    print(f"{name:9s} published [{rows},{cols}] units={units} unit={unit} "
          f"local/rank={per} bytes/rank={b}")

print("\n-- fused conv1d (upstream order q;k;v) --")
conv = [("q_conv1d", qk, g["n_qk_heads"], g["qk_head_dim"]),
        ("k_conv1d", H * qk, g["n_qk_heads"], H * g["qk_head_dim"]),
        ("v_conv1d", H * vv, g["n_v_heads"], H * g["v_head_dim"])]
conv_bytes = [0] * RANKS
for name, ch, units, unit in conv:
    per = rows_per_rank(units, unit)
    for r in range(RANKS):
        conv_bytes[r] += per[r] * K * 2
    print(f"{name:9s} published [{ch},{K}] units={units} unit={unit} rows/rank={per}")
print(f"fused conv1d bytes/rank={conv_bytes}")

print("\n-- what E2 hands the mixer, and what is still missing --")
print(f"normed attention input [T,{D}] bf16 = {D * 2} B/token, {D * 2 * T} B at T")
print("first unimplemented GDP input: the fused wqkv_gate row layout "
      "(M binds wq/wk/wv/wo_gate separately, upstream stacks them)")
print("next unimplemented: fused conv1d and w_decay_beta layouts, then the "
      "conv state and the recurrent delta state")
print("state shapes are NOT computable here: MistralGDPAttention.state_shape and "
      "state_dtype are referenced at official-model.txt:838-855 but the class is "
      "not in the supplied excerpts")
print("lower bounds only, from the published geometry: a conv state must hold at "
      f"least (conv_k-1) x (q+k+v channels) = {(K - 1) * (qk + H * qk + H * vv)} values "
      f"per sequence per layer; a delta state must hold at least n_v_heads x v_head_dim "
      f"= {g['n_v_heads'] * g['v_head_dim']} values per sequence per layer")
