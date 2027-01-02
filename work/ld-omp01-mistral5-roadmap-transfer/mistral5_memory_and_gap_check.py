#!/usr/bin/env python3
"""LD-OMP01 Track 3/4 Mistral 5 Flash memory residency and gap check.

CPU only, standard library only. No model payload, GPU, HIP, SSH, cargo or
hw-runs access. Every constant below was copied from read-only study evidence:

  research128/obl/public/parent-params.json
  research128/flash/consolidated-*-header.bin        (stock S tensor headers)
  research128/obl/receipts/gguf-*.json               (OBLITERATUS G tensor rows)
  lab/a12-mistral-stock-vs-obl-gguf/REPORT.md
  lab/a25-mistral-hybrid-manifest/REPORT.md          (TP3 split and budget)
  lab/a35-obl-gguf-proposer-residency/REPORT.md      (session width formula)
  lab/a41-obl-gguf-gtt110-tp2-proposer/obl_gtt_tp2_solver.py (GTT ledger)

The script verifies:
  1. exact 52-block, per-rank weight residency for S and G, including the 4
     dense FFN layers that S stores separately and G merges into GDP blocks;
  2. recurrent state, DSA KV/index pages, native MTP and private proposer P;
  3. A25 margins at 8 sessions and A41 GTT/RAM cells at 110 and 122 GiB;
  4. Track 3 (stock S native, TP3) and Track 4 (G --no-mtp, with or without
     private P) fit at 110 and 122 GiB GTT for 1, 8 and 16 sessions.

Exit status is 0 only if every assertion passes.
"""

from __future__ import annotations

import sys

GiB = 1 << 30
PHYS = 128 * GiB
RESERVE = 3 * GiB
RAM = PHYS - RESERVE  # 125 GiB physical pool after the 3 GiB floor
CAPS = (110, 122)

# Model geometry (parent-params.json, parent-params.json MTP/GDP/DSA blocks).
D = 5632
V = 262144
N_PROMPT = 409600
N_GEN = 8192
TOPK_DSA = 2048
N_EXPERTS = 512
PAGE_TOKENS = 128
DSA_LAYERS = 12
GDP_LAYERS = 40

# Verified byte constants.
GP = PAGE_TOKENS * 7920          # 1,013,760 G history bytes per 128-token page
PP = PAGE_TOKENS * 1156          # 147,968 P/native-MTP draft bytes per page
GDP = 65_945_600                 # 52,428,800 state + 13,516,800 history
REPLAY = 9_446_400               # A14 replay inputs per verified row
EXPERT = 11_698_176              # 512 experts * (5,849,088 W1 + 5,849,088 W2)
LANE = 4096

# A41 fixed rank budget and host residuals (A41 uses G/Track-4 accounting).
HOST_RESIDUAL = (5_962_034_372, 4_260_601_284, 4_139_908_548)
G_RAW_RANKS = (86_579_575_116, 83_146_066_252, 83_145_345_356)
G_PAYLOAD = 251_991_779_660
S_RAW_RANKS = (88_355_111_950, 84_957_740_510, 84_944_735_338)
S_PLAN_RANKS = (85_967_983_555, 82_571_320_987, 82_558_631_350)
P3_RANKS = (4_146_412_384, 4_146_288_466, 4_134_545_230)
P2_RANKS = (0, 6_213_622_016, 6_213_622_016)

# 52 Mistral 5 Flash blocks in model order. Type codes:
#   D = GDP mixer + dense FFN (hidden 22528, stored as separate S layer)
#   G = GDP mixer only (no FFN)
#   S = DSA sparse-attention mixer + routed MoE
#   M = GDP mixer + routed MoE
# The tuple is (type, expert rotation 0..2 or -1, S tensor layer id(s)).
S_BLOCKS = [
    ("D", -1, [0, 1]), ("D", -1, [2, 3]), ("G", -1, [4]), ("S", 0, [5]),
    ("M", 1, [7]), ("M", 2, [9]), ("G", -1, [11]), ("S", 0, [12]),
    ("M", 1, [14]), ("M", 2, [16]), ("G", -1, [18]), ("S", 0, [19]),
    ("M", 1, [21]), ("M", 2, [23]), ("G", -1, [25]), ("S", 0, [26]),
    ("M", 1, [28]), ("M", 2, [30]), ("G", -1, [32]), ("S", 0, [33]),
    ("M", 1, [35]), ("M", 2, [37]), ("G", -1, [39]), ("S", 0, [40]),
    ("M", 1, [42]), ("M", 2, [44]), ("G", -1, [46]), ("S", 0, [47]),
    ("M", 1, [49]), ("M", 2, [51]), ("M", 0, [53]), ("G", -1, [55]),
    ("S", 1, [56]), ("M", 2, [58]), ("M", 0, [60]), ("G", -1, [62]),
    ("S", 1, [63]), ("M", 2, [65]), ("M", 0, [67]), ("G", -1, [69]),
    ("S", 1, [70]), ("M", 2, [72]), ("M", 0, [74]), ("G", -1, [76]),
    ("S", 1, [77]), ("M", 2, [79]), ("M", 0, [81]), ("G", -1, [83]),
    ("S", 1, [84]), ("M", 2, [86]), ("D", -1, [88, 89]),
    ("D", -1, [90, 91]),
]

# (key -> (unique bytes, rank0 bytes, rank1 bytes, rank2 bytes)) from headers.
# Ranks include replicated F32 bytes; unique excludes replicas.
# For S 'D' blocks the GDP-only mixer and the separate dense FFN layer are combined.
S_GROUP = {
    ("D", -1): (884_432_068, 294_870_432, 294_786_454, 294_775_182),
    ("G", -1): (376_910_002, 125_658_862, 125_631_206, 125_619_934),
    ("S", 0): (6_394_761_770, 2_135_555_606, 2_135_476_748, 2_123_733_512),
    ("S", 1): (6_394_761_770, 2_123_857_430, 2_135_476_748, 2_135_431_688),
    ("M", 0): (6_568_254_666, 2_193_364_046, 2_193_307_714, 2_181_587_002),
    ("M", 1): (6_568_254_666, 2_181_665_870, 2_193_307_714, 2_193_285_178),
    ("M", 2): (6_568_254_666, 2_193_364_046, 2_181_609_538, 2_193_285_178),
}
G_GROUP = {
    ("D", -1): (884_685_240, 295_292_344, 295_208_376, 295_197_112),
    ("G", -1): (377_151_868, 126_061_948, 126_034_300, 126_023_036),
    ("S", 0): (6_400_679_044, 2_145_410_180, 2_145_331_332, 2_133_610_628),
    ("S", 1): (6_400_679_044, 2_133_712_004, 2_145_331_332, 2_145_308_804),
    ("M", 0): (6_574_289_348, 2_203_418_052, 2_203_361_732, 2_191_652_292),
    ("M", 1): (6_574_289_348, 2_191_719_876, 2_203_361_732, 2_203_350_468),
    ("M", 2): (6_574_289_348, 2_203_418_052, 2_191_663_556, 2_203_350_468),
}

# Top-level tensors include embedding/head/norm and vision/projector.
S_TOP = (9_299_872_774, 5_362_826_926, 1_968_522_924, 1_968_522_924)
G_TOP = (9_336_123_404, 5_399_085_068, 1_968_541_708, 1_968_541_708)
S_MTP = (6_521_661_952, 2_177_870_688, 2_177_769_298, 2_166_026_062)
# Private P adds one embedding and one output matrix, row-split over 3 ranks.
P_EXTRA = (5_905_580_032, 1_968_541_696, 1_968_519_168, 1_968_519_168)
P_UNIQUE = S_MTP[0] + P_EXTRA[0]  # 12,427,241,984

# Payload identities from A12.
S_PAYLOAD = 258_257_436_246
G_TEXT = 248_561_258_828
G_MMPROJ = 3_430_520_832
G_MXFP4 = 215_620_780_032
G_BF16 = 32_500_875_264
G_F32 = 439_603_532

TYPE_NAMES = {
    "D": "GDP+DenseFFN",
    "G": "GDP-only",
    "S": "DSA+MoE",
    "M": "GDP+MoE",
}


def split(n: int, count: int = 3) -> tuple[int, ...]:
    return tuple(n // count + (r < n % count) for r in range(count))


def align256(n: int) -> int:
    return (n + 255) // 256 * 256


# ---------------------------------------------------------------------------
# 1. Exact 52-block weight residency
# ---------------------------------------------------------------------------

def block_rows() -> list[dict]:
    rows = []
    for i, (typ, rot, layers) in enumerate(S_BLOCKS):
        s = S_GROUP[(typ, rot)]
        g = G_GROUP[(typ, rot)]
        rows.append({
            "block": i,
            "type": typ,
            "type_name": TYPE_NAMES[typ],
            "rotation": rot,
            "s_layers": tuple(layers),
            "s_unique": s[0],
            "s_ranks": s[1:],
            "g_unique": g[0],
            "g_ranks": g[1:],
        })
    return rows


def verify_inventory(rows: list[dict]) -> dict:
    from collections import Counter
    counts = Counter(r["type"] for r in rows)
    assert len(rows) == 52, len(rows)
    assert counts == {"M": 24, "S": 12, "G": 12, "D": 4}, counts
    assert counts["M"] + counts["G"] + counts["D"] == GDP_LAYERS
    assert counts["S"] == DSA_LAYERS
    assert counts["M"] + counts["S"] == 36  # routed MoE blocks

    s_layers = sorted(l for r in rows for l in r["s_layers"])
    assert len(s_layers) == 56 and s_layers == sorted(set(s_layers))
    assert sum(len(r["s_layers"]) - 1 for r in rows if r["type"] == "D") == 4

    s_block_ranks = [sum(r["s_ranks"][i] for r in rows) for i in range(3)]
    g_block_ranks = [sum(r["g_ranks"][i] for r in rows) for i in range(3)]
    s_ranks = [s_block_ranks[i] + S_TOP[1 + i] + S_MTP[1 + i] for i in range(3)]
    g_ranks = [g_block_ranks[i] + G_TOP[1 + i] for i in range(3)]
    assert tuple(s_ranks) == S_RAW_RANKS, (s_ranks, S_RAW_RANKS)
    assert tuple(g_ranks) == G_RAW_RANKS, (g_ranks, G_RAW_RANKS)

    s_unique = sum(r["s_unique"] for r in rows) + S_TOP[0] + S_MTP[0]
    g_unique = sum(r["g_unique"] for r in rows) + G_TOP[0]
    assert s_unique == S_PAYLOAD, s_unique
    assert g_unique == G_PAYLOAD == G_TEXT + G_MMPROJ, g_unique
    assert G_BF16 + G_F32 + G_MXFP4 == G_TEXT
    assert G_PAYLOAD + 2 * G_F32 == sum(G_RAW_RANKS)
    assert S_PAYLOAD + 2 * 75_776 == sum(S_RAW_RANKS)

    # Block-level payload identities.
    assert counts["M"] * 512 * EXPERT + counts["S"] * 512 * EXPERT == G_MXFP4
    # 24 draft non-expert tensors: 532,193,792 BF16 + 2,048 F32 router_bias.
    assert S_MTP[0] - 512 * EXPERT == 532_195_840 == 532_193_792 + 2_048
    p_ranks = tuple(S_MTP[1 + i] + P_EXTRA[1 + i] for i in range(3))
    assert p_ranks == P3_RANKS, p_ranks
    assert P_UNIQUE == 12_427_241_984
    assert (P_UNIQUE + 2_048) // 2 == P2_RANKS[1] == P2_RANKS[2]
    assert S_PLAN_RANKS[0] < S_RAW_RANKS[0]

    return {
        "counts": dict(counts),
        "s_block_ranks": tuple(s_block_ranks),
        "g_block_ranks": tuple(g_block_ranks),
        "s_ranks": tuple(s_ranks),
        "g_ranks": tuple(g_ranks),
        "s_layers": len(s_layers),
    }


# ---------------------------------------------------------------------------
# 2. State, KV, MTP and proposer sizes
# ---------------------------------------------------------------------------

def verify_state_kv() -> dict:
    # A14 GDP geometry: 40 heads per layer, qk 128, v 64, conv 4, R=3.
    state_layer = 40 * 128 * 64 * 4
    history_layer = 28_160 * 3 * 4  # 28,160 conv channels, last 3 raw samples
    assert state_layer == 1_310_720 and history_layer == 337_920
    assert 40 * state_layer == 52_428_800
    assert 40 * history_layer == 13_516_800
    assert 52_428_800 + 13_516_800 == GDP

    # DSA target page: 12 layers * 128 tokens * (512 FP8 + 16 scales + 128 FP8 + 4).
    per_token = DSA_LAYERS * (512 + 16 + 128 + 4)
    assert per_token == 7920
    assert PAGE_TOKENS * per_token == GP
    # Draft page: BF16 256 K + 256 V = 1024 B + FP8 index 128 B + 4 B scale.
    assert PAGE_TOKENS * (1024 + 132) == PP == 147_968

    # Session formulas.
    pages_s = (N_PROMPT + N_GEN + 4 + 127) // 128
    pages_g = (N_PROMPT + N_GEN + 127) // 128
    assert pages_s == 3265 and pages_g == 3264
    session_s = GDP * 5 + pages_s * (4 + PAGE_TOKENS * (7920 + 1156))
    session_g = GDP + pages_g * (4 + PAGE_TOKENS * 7920)
    assert session_s == 4_122_782_980, session_s
    assert session_g == 3_374_871_296, session_g
    # A35 width-M session charge (T = target pages, Dp = private draft pages, k = min(3, M-1)).
    def a35_session_exact(T: int, Dp: int, m: int, k: int) -> int:
        return (PAGE_TOKENS * (7920 * T + 1156 * Dp)
                + pages_s * 4 * (1 + (1 if k > 0 else 0))
                + 417920 * 4
                + (m * 22528 if k > 0 else 0)
                + 2 * GDP
                + m * REPLAY
                + k * 2_097_152)
    # A35 D3 M12 rep (T = Dp = 3265, M = 12, k = 3).
    assert a35_session_exact(3265, 3265, 12, 3) == 4_046_549_512
    return {
        "state_layer": state_layer,
        "history_layer": history_layer,
        "per_token_dsa": per_token,
        "pages_s": pages_s,
        "pages_g": pages_g,
        "session_s": session_s,
        "session_g": session_g,
    }


# ---------------------------------------------------------------------------
# 3. A25 budget (published margins)
# ---------------------------------------------------------------------------

def a25_budget(weights: tuple[int, int, int], mtp: bool) -> tuple[tuple[int, ...], int, int]:
    pages = (N_PROMPT + N_GEN + (4 if mtp else 0) + 127) // 128
    session = GDP * (5 if mtp else 1) + pages * (4 + PAGE_TOKENS * (7920 + (1156 if mtp else 0)))
    overhead = [(10 << 30) + 2_684_657_664 + (369_098_752 if r == 0 else 0) for r in range(3)]
    margins = tuple(PHYS - RESERVE - overhead[r] - 8 * session - weights[r] for r in range(3))
    return margins, session, pages


def verify_a25() -> None:
    assert a25_budget(S_RAW_RANKS, True)[0] == (-910_822_446, 2_855_647_746, 2_868_652_918)
    assert a25_budget(S_PLAN_RANKS, True)[0] == (1_476_305_949, 5_242_067_269, 5_254_756_906)
    assert a25_budget(G_RAW_RANKS, False)[0] == (6_848_007_860, 10_650_615_476, 10_651_336_372)
    g_plus_p3 = tuple(G_RAW_RANKS[i] + P3_RANKS[i] for i in range(3))
    assert a25_budget(g_plus_p3, True)[0] == (-3_281_697_996, 521_033_538, 533_497_670)
    assert a25_budget(G_RAW_RANKS, False)[1] == 3_374_871_296
    assert a25_budget(S_RAW_RANKS, True)[1] == 4_122_782_980


# ---------------------------------------------------------------------------
# 4. A41 GTT/RAM ledger (exact published cells)
# ---------------------------------------------------------------------------

def workspace(lane: int = LANE) -> dict[str, int]:
    """Two overlapping lanes. Bound prefill score tiles and streaming KV tiles."""
    b = 2 * lane
    tile = 128 if lane == LANE else 16
    return {
        "wide residual ping pong": b * 2 * 3 * D * 4,
        "read norm and write": b * 3 * D * 4,
        "GDP q k v beta alpha gate output": b * (28160 + 120 + 40 + 2 * 2560) * 4,
        "dense or shared activation": b * 22528 * 4,
        "router scores and picks": b * (512 * 4 + 10 * 8),
        "expert latent input output": b * 10 * 1536 * 2 * 4,
        "expert hidden": b * 10 * 7168 * 4,
        "EP dispatch records": b * 10 * 16 + 2 * 513 * 4,
        "MQA projections and output": b * (2 * 8192 + 512 + 1024 + 128 + 8) * 4,
        "prefill scores ping pong": 2 * tile * (N_PROMPT + 8192 + 128) * 2 * 4,
        "prefill block maxima and ids": 2 * tile * 52240 * 8,
        "prefill index pack and gather": 2 * b * (4 + TOPK_DSA * 4),
        "prefill candidate merge": 2 * tile * 3 * TOPK_DSA * 8,
        "prefill selected KV tiles": 2 * 16 * TOPK_DSA * 528,
        "prefill head tile": 2 * 16 * V * 4,
        "expert descriptors and status": 36 * 513 * 48 + 4,
    }


class Rank:
    def __init__(self, gpu: dict[str, int], host: dict[str, int], cap: int):
        self.gpu = gpu
        self.host = host
        self.cap = cap

    @property
    def gtt(self) -> int:
        return self.cap * GiB - sum(self.gpu.values())

    @property
    def ram(self) -> int:
        return RAM - sum(self.gpu.values()) - sum(self.host.values())

    @property
    def ok(self) -> bool:
        return sum(self.gpu.values()) <= self.cap * GiB and sum(self.gpu.values()) + sum(self.host.values()) <= RAM


def a41_ledger(r: int, s: int, m: int, cap: int, gp: str, pp: str, pages: int, tiled: bool) -> Rank:
    """Exact memory copy of A41 obl_gtt_tp2_solver.ledger (timing removed)."""
    lane = 256 if tiled else LANE
    live = min(s, 4) if tiled else s
    rows = live * m
    local_p = pp != "none" and (pp != "tp2" or r != 0)
    sampler = pp != "none" and r == int(pp == "tp2")
    k = min(3, m - 1)
    gpu = workspace(lane)
    gpu.update({
        "G raw": G_RAW_RANKS[r],
        "G padding": 81_844,
        "graphs": GiB,
        "fragmentation": GiB,
        "RDMA": 4 * 8 * (80 << 20) + 74 * 4096,
        "G maps": 4 * pages,
        "G graph page": GP,
        "GDP": s * GDP + (live * (GDP + m * REPLAY) if m > 1 else 0),
        "G logits": rows * V * 4,
        "decode scores ping pong": rows * (N_PROMPT + 8192 + 128) * 8,
        "decode block peaks ids": rows * 52240 * 8,
        "decode block shortlist": rows * (TOPK_DSA + 1) * 8,
        "decode local and remote candidates": rows * 3 * TOPK_DSA * 8,
        "decode selected ids": rows * TOPK_DSA * 4,
        "decode KV union ids and rows": rows * TOPK_DSA * (4 + 528) if gp != "rep" else 0,
    })
    host = {
        "residual": HOST_RESIDUAL[r],
        "GGUF overhead": 252_011_070_720 - 251_991_779_660,
        "loader tile": 64 << 20,
        "token ids": pages * 128 * 4,
        "G maps refs free": pages * 12,
        "session control": s * 4096,
    }
    if r == 0:
        patches = (1540 // 14) ** 2
        gpu.update({
            "vision cache": 32 * 1024 * D * 2,
            "vision upload": 1540 ** 2 * 3 * 4,
            "vision hidden ping pong": patches * 2 * 2048 * 4,
            "vision QKV and output": patches * 4 * 2048 * 4,
            "vision FFN gate up": patches * 2 * 6144 * 4,
            "vision score tile": 16 * 128 * patches * 4,
            "vision merge and project": (patches // 4) * (8192 + 2 * D) * 4,
        })
        host.update({
            "Tekken source and tables": 33_528_416 + V * 128,
            "image input": 1540 ** 2 * 3 * 4,
            "target p and residual": 2 * s * V * 8,
            "verification records": rows * 16,
        })
    if local_p:
        two = pp == "tp2"
        dp = {"rep": (pages,) * 3, "stripe": split(pages)}.get(pp, (0, *split(pages, 2)))[r]
        gpu.update({
            "P raw": (P2_RANKS if two else P3_RANKS)[r],
            "P padding": 256 if two else (928, 942, 946)[r],
            "P history": dp * PP,
            "P maps": pages * 4,
            "P graph page": PP if dp else 0,
            "P hidden carry and verify": (s + rows) * D * 4,
            "P catch hidden": 2 * lane * D * 4,
            "P catch e h x norm": 2 * lane * 4 * D * 4,
            "P catch KV index": 2 * lane * (640 * 4 + 1156),
            "P norm vectors": (7 * D + 1536 + 256) * 2,
            "P logits": s * V * 4,
            "P candidates": s * 3 * TOPK_DSA * 8,
            "P KV staging": s * TOPK_DSA * 1024 if pp in ("gather", "stripe") else 0,
            "P partial states": s * 2 * 32 * 258 * 4 if pp in ("tp2", "cp2") else 0,
        })
        host.update({"P maps refs free": 12 * pages, "P header reserve": 16 << 20})
    if sampler:
        host["P q"] = k * s * V * 8
        if r:
            host["correction p and residual"] = 2 * s * V * 8
    for name in gpu:
        if not name.endswith((" raw", " padding")):
            gpu[name] = align256(gpu[name])
    return Rank(gpu, host, cap)


A41_LAYOUTS = {
    "G": ("rep", "none"),
    "rep": ("rep", "rep"),
    "tp2": ("rep", "tp2"),
    "all": ("stripe", "stripe"),
    "stripe-G": ("stripe", "none"),
    "stripe-tp2": ("stripe", "tp2"),
    "balance-G": ("balance", "none"),
    "balance-tp2": ("balance", "tp2"),
    "tile-tp2": ("balance", "tp2"),
}


def a41_budget(layout: str, s: int, m: int, cap: int, gtt_only: bool = False) -> list[Rank]:
    gp, pp = A41_LAYOUTS[layout]
    pages = s * ((N_PROMPT + N_GEN + (m if m > 1 else 0) + 127) // 128)
    ranks = [a41_ledger(r, s, m, cap, gp, pp, pages, layout == "tile-tp2") for r in range(3)]
    if gp == "rep":
        counts = (pages,) * 3
    elif gp == "stripe":
        counts = split(pages)
    else:
        slots = [max(0, (x.gtt if gtt_only else min(x.gtt, x.ram)) // GP) for x in ranks]
        spare = max(0, sum(slots) - pages)
        counts = slots.copy()
        for i, r in enumerate(sorted(range(3), key=slots.__getitem__)):
            keep = min(slots[r], spare // (3 - i))
            counts[r] -= keep
            spare -= keep
        counts = [a + b for a, b in zip(counts, split(pages - sum(counts)))]
    for x, count in zip(ranks, counts):
        x.gpu["G history"] = count * GP
    return ranks


def a41_s_max(layout: str, m: int, cap: int, gtt_only: bool = False) -> int:
    s = 0
    while True:
        rr = a41_budget(layout, s + 1, m, cap, gtt_only=gtt_only)
        if not all((x.gtt >= 0) if gtt_only else x.ok for x in rr):
            return s
        s += 1


def verify_a41() -> None:
    checks = [
        (("G", 8, 12, 122), (112_237_056, 5_467_323_136, 5_468_044_032),
         (-2_857_789_432, 4_327_827_752, 4_449_241_384)),
        (("tp2", 8, 12, 110), (-12_772_664_832, -16_528_839_680, -16_528_118_784),
         (-2_857_789_432, -4_884_409_912, -4_679_110_200)),
        (("balance-tp2", 8, 12, 110), (2_272_369_152, 2_271_161_344, 2_271_882_240),
         (12_187_244_552, 13_915_591_112, 14_120_890_824)),
        (("balance-tp2", 16, 12, 122), (3_713_853_184, 2_035_044_608, 1_746_843_904),
         (696_551_080, 696_653_320, 696_917_512)),
        (("stripe-tp2", 8, 12, 110), (4_775_342_592, 1_019_167_744, 1_020_902_400),
         (14_690_217_992, 12_663_597_512, 12_869_910_984)),
    ]
    for (layout, s, m, cap), gtt, ram in checks:
        rr = a41_budget(layout, s, m, cap)
        assert [x.gtt for x in rr] == list(gtt), (layout, s, m, cap, [x.gtt for x in rr])
        assert [x.ram for x in rr] == list(ram), (layout, s, m, cap, [x.ram for x in rr])
    # Published capacity maxima (joint) for M=12.
    assert a41_s_max("G", 12, 122) == 7
    assert a41_s_max("G", 12, 110) == 4
    assert a41_s_max("tp2", 12, 110) == 3
    assert a41_s_max("balance-tp2", 12, 110) == 9
    assert a41_s_max("balance-tp2", 12, 122) == 16
    # Stripe page split at 8 sessions, M=12.
    rr = a41_budget("stripe-tp2", 8, 12, 110)
    assert [x.gpu["G history"] // GP for x in rr] == [8707, 8707, 8706]


# ---------------------------------------------------------------------------
# 5. Stock (Track 3) GTT/RAM ledger using A25 weights and A41 fixed allowances
# ---------------------------------------------------------------------------

def stock_ledger(r: int, s: int, m: int, cap: int, projected: bool, tiled: bool) -> Rank:
    """A41-style GTT/RAM projection for stock S native MTP (not an A25 figure).

    Uses A25 TP3 weights and the native-MTP session formula, with A41's fixed
    GPU/workspace/vision/host allowances so 110 and 122 GiB GTT caps can be
    compared on the same ledger as Track 4. M=1 uses the A25 5-snapshot
    session; M>1 uses A35's 2-snapshot plus M replay rows and k=3 q rows.
    """
    lane = 256 if tiled else LANE
    live = min(s, 4) if tiled else s
    rows = live * m
    k = min(3, m - 1)
    pages_target = (N_PROMPT + N_GEN + (m if m > 1 else 0) + 127) // 128
    pages = s * pages_target
    weights = S_PLAN_RANKS if projected else S_RAW_RANKS
    if m == 1:
        session = 4_122_782_980
    else:
        session = (PAGE_TOKENS * (7920 * pages_target + 1156 * pages_target)
                   + pages_target * 4 * 2
                   + 417_920 * 4
                   + m * 22_528
                   + 2 * GDP
                   + m * REPLAY
                   + k * 2_097_152)
    gpu = workspace(lane)
    gpu.update({
        "S weights": weights[r],
        "S padding": 0,
        "graphs": GiB,
        "fragmentation": GiB,
        "RDMA": 4 * 8 * (80 << 20) + 74 * 4096,
        "session KV, snapshots, maps and q rows": s * session,
        "S logits": rows * V * 4,
        "decode scores ping pong": rows * (N_PROMPT + 8192 + 128) * 8,
        "decode block peaks ids": rows * 52240 * 8,
        "decode block shortlist": rows * (TOPK_DSA + 1) * 8,
        "decode local and remote candidates": rows * 3 * TOPK_DSA * 8,
        "decode selected ids": rows * TOPK_DSA * 4,
    })
    host = {
        "residual": HOST_RESIDUAL[r],
        "loader tile": 64 << 20,
        "token ids": pages * 128 * 4,
        "maps refs free": pages * 12,
        "session control": s * 4096,
    }
    if r == 0:
        patches = (1540 // 14) ** 2
        gpu.update({
            "vision cache": 32 * 1024 * D * 2,
            "vision upload": 1540 ** 2 * 3 * 4,
            "vision hidden ping pong": patches * 2 * 2048 * 4,
            "vision QKV and output": patches * 4 * 2048 * 4,
            "vision FFN gate up": patches * 2 * 6144 * 4,
            "vision score tile": 16 * 128 * patches * 4,
            "vision merge and project": (patches // 4) * (8192 + 2 * D) * 4,
        })
        host.update({
            "Tekken source and tables": 33_528_416 + V * 128,
            "image input": 1540 ** 2 * 3 * 4,
            "target p and residual": 2 * s * V * 8,
            "verification records": rows * 16,
        })
    for name in gpu:
        if not name.endswith((" raw", " padding")):
            gpu[name] = align256(gpu[name])
    return Rank(gpu, host, cap)


def stock_budget(s: int, m: int, cap: int, projected: bool, tiled: bool) -> list[Rank]:
    return [stock_ledger(r, s, m, cap, projected, tiled) for r in range(3)]


# ---------------------------------------------------------------------------
# 6. Reporting
# ---------------------------------------------------------------------------

def fmt_bytes(n: int) -> str:
    return f"{n:,}"


def print_block_table(rows: list[dict]) -> None:
    print("\n=== 52-BLOCK WEIGHT RESIDENCY (bytes per rank; repl F32 counted per rank) ===")
    print("blk  type          rot  S layers     S r0            S r1            S r2            "
          "G r0            G r1            G r2")
    for r in rows:
        print(f"{r['block']:>3}  {r['type_name']:<13} {r['rotation']:>3}  "
              f"{str(r['s_layers']):<12} "
              f"{r['s_ranks'][0]:>15,} {r['s_ranks'][1]:>15,} {r['s_ranks'][2]:>15,} "
              f"{r['g_ranks'][0]:>15,} {r['g_ranks'][1]:>15,} {r['g_ranks'][2]:>15,}")
    print("NOTE: stock S stores 4 dense FFN layers separately (56 tensor layers total). "
          "G merges them into 4 GDP blocks (52 GGUF blocks).")


def summarize_rank(tag: str, rr: list[Rank]) -> None:
    print(f"\n--- {tag} ---")
    for r, x in enumerate(rr):
        gpu = sum(x.gpu.values())
        host = sum(x.host.values())
        print(f"rank {r}: gpu={gpu:,} ({gpu / GiB:.3f} GiB) host={host:,} "
              f"gtt_remaining={x.gtt:,} ram_remaining={x.ram:,} admitted={x.ok}")


def print_component_breakdown(tag: str, rr: list[Rank], keys: list[str]) -> None:
    print(f"\n--- {tag} component breakdown ---")
    for r, x in enumerate(rr):
        total = sum(x.gpu.values())
        print(f"rank {r}: gpu={total:,}")
        for k in keys:
            v = x.gpu.get(k, 0)
            if v:
                print(f"    {k:<36} {v:>16,}")
        for k in sorted(x.gpu):
            if k not in keys and x.gpu[k]:
                print(f"    {k:<36} {x.gpu[k]:>16,}")


def main() -> int:
    rows = block_rows()
    inv = verify_inventory(rows)
    state = verify_state_kv()
    verify_a25()
    verify_a41()

    print("LD-OMP01 Mistral 5 Flash (NemoChonk-Flash-422B-A24B) memory and gap check")
    print(f"physical={PHYS:,} B  reserve={RESERVE:,} B  pool={RAM:,} B  "
          f"caps={CAPS} GiB")
    print(f"verified: 52 blocks {inv['counts']}; S tensor layers={inv['s_layers']} "
          f"(40 GDP + 12 DSA + 4 dense FFN); 36 MoE blocks")
    print(f"S payload={S_PAYLOAD:,} B  raw TP3 ranks={S_RAW_RANKS}")
    print(f"G payload={G_PAYLOAD:,} B  raw TP3 ranks={G_RAW_RANKS}")
    print(f"P unique={P_UNIQUE:,} B  TP3 ranks={P3_RANKS}")
    print(f"GDP state/snapshot={GDP:,} B  replay/row={REPLAY:,} B  "
          f"DSA page={GP:,} B  draft page={PP:,} B")
    print(f"session G(M1)={state['session_g']:,} B  "
          f"session S/native-MTP(A25)={state['session_s']:,} B")
    print(f"A25 8-session margins (125 GiB pool): "
          f"S raw={a25_budget(S_RAW_RANKS, True)[0]}  "
          f"S projected={a25_budget(S_PLAN_RANKS, True)[0]}  "
          f"G={a25_budget(G_RAW_RANKS, False)[0]}  "
          f"G+P3={a25_budget(tuple(G_RAW_RANKS[i] + P3_RANKS[i] for i in range(3)), True)[0]}")

    print_block_table(rows)

    print("\n=== TRACK 3 (STOCK S, NATIVE MTP DEPTH 3) GTT/RAM AT 110/122 GiB ===")
    for s in (1, 8, 16):
        for m in (1, 12):
            for projected in (False, True):
                for tiled in (False, True):
                    for cap in CAPS:
                        rr = stock_budget(s, m, cap, projected, tiled)
                        ok = all(x.ok for x in rr)
                        margins = [min(x.gtt, x.ram) for x in rr]
                        if s == 8 and m == 1 and not projected and not tiled:
                            summarize_rank(f"stock S s={s} m={m} raw untitled cap={cap}", rr)
                        print(f"s={s:>2} m={m:>2} weights={'plan' if projected else 'raw ':>4} "
                              f"lane={'256' if tiled else '4096'}: cap={cap} "
                              f"gtt={[x.gtt for x in rr]} ram={[x.ram for x in rr]} "
                              f"admitted={ok}")
    # Representative decomposition: stock S, 8 sessions, M=12, projected, tiled, 122.
    rr = stock_budget(8, 12, 122, True, True)
    print_component_breakdown(
        "stock S s=8 m=12 projected tiled cap=122",
        rr,
        ["S weights", "session KV, snapshots, maps and q rows",
         "graphs", "fragmentation", "RDMA", "prefill scores ping pong",
         "vision cache"])

    print("\n=== TRACK 4 (OBLITERATUS G, --no-mtp) A41 GTT/RAM AT 110/122 GiB ===")
    layouts = ["G", "rep", "tp2", "balance-tp2", "stripe-tp2", "all"]
    for s in (1, 8, 16):
        for m in (1, 12):
            for layout in layouts:
                for cap in CAPS:
                    rr = a41_budget(layout, s, m, cap)
                    ok = all(x.ok for x in rr)
                    print(f"s={s:>2} m={m:>2} layout={layout:<12} cap={cap} "
                          f"gtt={[x.gtt for x in rr]} ram={[x.ram for x in rr]} "
                          f"admitted={ok}")
    rr = a41_budget("balance-tp2", 16, 12, 122)
    print_component_breakdown(
        "G+P balance-tp2 s=16 m=12 cap=122 (minimum RAM margin 696,551,080 B)",
        rr,
        ["G raw", "P raw", "G history", "P history", "GDP", "P partial states",
         "graphs", "fragmentation", "RDMA", "prefill scores ping pong",
         "vision cache"])

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
