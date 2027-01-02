"""Independent CPU verification of A06 (409,600 & 524,288 graph/branch audit)
against HaloMesh-dspine2 (b8), eval11 overlay, Candidate A v1, and Candidate A v2.

Run read-only with:
  ulimit -v 524288 && nice -n 19 ionice -c 3 taskset -c 7 \
    python3 -B -m unittest -v work/lh-a06-verified/test_verified_400k.py
"""
import hashlib
import pathlib
import re
import sys
import unittest
from itertools import product

REPO = pathlib.Path("/workspace/HaloMesh-dspine2")
EVAL11_PATCH = pathlib.Path(
    "/workspace/HaloMesh-DSpine-study-20261228/research128/release/clean2/eval11/overlay.patch"
)
CAND_A1_PATCH = pathlib.Path(
    "/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-131k-tier0/cand_a_delta_vs_eval11.patch"
)
CAND_A2_PATCH = pathlib.Path(
    "/workspace/HaloMesh-DSpine-study-20261228/lab/cand-a-v2/cand_a_v2_delta_vs_eval11.patch"
)
ANALYSIS_DIR = pathlib.Path(
    "/workspace/HaloMesh-DSpine-study-20261228/lab/a06-400k-graph-coverage"
)

sys.path.insert(0, str(ANALYSIS_DIR))
import trace_400k_branches as t  # noqa: E402


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def parse_patch_files(text: str) -> dict[str, str]:
    files: dict[str, str] = {}
    cur = None
    buf: list[str] = []
    for line in text.splitlines(True):
        if line.startswith("diff --git "):
            if cur is not None:
                files[cur] = "".join(buf)
            cur = re.match(r"diff --git a/(\S+) b/(\S+)", line).group(2)
            buf = [line]
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        files[cur] = "".join(buf)
    return files


def apply_unified_in_memory(src_text: str, patch_text: str, label: str) -> str:
    src_lines = src_text.splitlines(True)
    out: list[str] = []
    pos = 0
    lines = patch_text.splitlines(True)
    i = 0
    while i < len(lines) and not lines[i].startswith("@@ "):
        i += 1
    while i < len(lines):
        if not lines[i].startswith("@@ "):
            i += 1
            continue
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
        old_start = int(m.group(1))
        old_len = int(m.group(2)) if m.group(2) is not None else 1
        target_pos = old_start - 1 if old_len > 0 else old_start
        out.extend(src_lines[pos:target_pos])
        pos = target_pos
        i += 1
        while i < len(lines) and not lines[i].startswith("@@ "):
            tag, body = lines[i][0], lines[i][1:]
            if tag == " ":
                if src_lines[pos] != body:
                    raise AssertionError(
                        f"{label} context mismatch at line {pos + 1}: {src_lines[pos]!r} vs {body!r}"
                    )
                out.append(src_lines[pos])
                pos += 1
            elif tag == "-":
                if src_lines[pos] != body:
                    raise AssertionError(
                        f"{label} delete mismatch at line {pos + 1}: {src_lines[pos]!r} vs {body!r}"
                    )
                pos += 1
            elif tag == "+":
                out.append(body)
            elif tag != "\\":
                raise AssertionError(f"{label} unexpected diff tag {tag!r}")
            i += 1
    out.extend(src_lines[pos:])
    return "".join(out)


def balanced_chunks(count: int, cap: int) -> list[int]:
    if count <= 0 or cap <= 0:
        raise ValueError("count and cap must be positive")
    n_chunks = (count + cap - 1) // cap
    step = (count + n_chunks - 1) // n_chunks
    out = []
    rem = count
    while rem > 0:
        take = min(step, rem)
        out.append(take)
        rem -= take
    return out


def select_launches_for_chunk(n: int, m: int, compact: bool, version: str = "A") -> int:
    if n <= 512:
        return 1
    if compact:
        return 1
    if t.combined(version, n, m):
        return 1
    # Separate select_pass for tokens and blocks; maxima is pre-emitted so no block_maxima launch.
    # Each pass: 4*(histogram + cutoff) + count_tiles + tile_offsets + scatter_tiles = 11 launches.
    return 22


def moe_path(rows: int, original: int | None = None, has_u2: bool = False, tier1: bool = False) -> str:
    if original is None:
        original = rows
    if original >= 65:
        return "grouped"
    if rows == 1 and original == 1:
        return "persistent_fused" if tier1 else "persistent"
    fused_dedup = (tier1 or not has_u2) and rows >= 2 and original <= 16
    return "dedup_fused" if fused_dedup else "dedup_unfused"


def group_alloc_heads(layer: int, rank: int) -> int:
    special = layer % 3
    return 16 if rank == special else 24


class Verified400k524kChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.e_files = parse_patch_files(EVAL11_PATCH.read_text())
        cls.a1_files = parse_patch_files(CAND_A1_PATCH.read_text())
        cls.a2_files = parse_patch_files(CAND_A2_PATCH.read_text())
        cls.patched_a1: dict[str, str] = {}
        cls.patched_a2: dict[str, str] = {}
        for rel in (
            "kernels/hip/index.hip",
            "kernels/runtime/src/collectives.cpp",
            "kernels/runtime/src/engine.cpp",
            "kernels/runtime/src/forward.cpp",
            "kernels/runtime/src/runtime_internal.hpp",
            "kernels/runtime/src/runtime_ops.hip",
        ):
            b8_text = (REPO / rel).read_text()
            e_text = apply_unified_in_memory(b8_text, cls.e_files[rel], f"E:{rel}") if rel in cls.e_files else b8_text
            cls.patched_a1[rel] = apply_unified_in_memory(e_text, cls.a1_files[rel], f"A1:{rel}")
            cls.patched_a2[rel] = apply_unified_in_memory(e_text, cls.a2_files[rel], f"A2:{rel}")

    def test_patch_digests_and_blob_ids(self) -> None:
        self.assertEqual(
            sha256_file(EVAL11_PATCH),
            "adeb85dc718f163a94e3b5cdc0b06fd4404f3d141e5a69661a8fc6912a7beef8",
        )
        self.assertEqual(
            sha256_file(CAND_A1_PATCH),
            "ea67d56aba69c3e55335aee8070d646ac465358bbbab04f38b1cf89e3a6645b9",
        )
        self.assertEqual(
            sha256_file(CAND_A2_PATCH),
            "9e851b3f960fc7a527a882d7072877f41e7f42559a318a3f3d6cdd9e3b4eaee3",
        )
        self.assertTrue(git_blob_id(self.patched_a1["kernels/runtime/src/forward.cpp"].encode()).startswith("8885afe3f"))
        self.assertTrue(git_blob_id(self.patched_a2["kernels/runtime/src/forward.cpp"].encode()).startswith("c946bdaea"))
        self.assertTrue(git_blob_id(self.patched_a2["kernels/runtime/src/collectives.cpp"].encode()).startswith("554ce2ee7"))
        self.assertTrue(git_blob_id(self.patched_a2["kernels/runtime/src/engine.cpp"].encode()).startswith("02f7f0491"))
        self.assertTrue(git_blob_id(self.patched_a2["kernels/runtime/src/runtime_ops.hip"].encode()).startswith("60d75c651"))
        tr_b8 = (REPO / "kernels/runtime/tests/test_runtime.cpp").read_text()
        tr_a2 = apply_unified_in_memory(tr_b8, self.a2_files["kernels/runtime/tests/test_runtime.cpp"], "A2:test_runtime.cpp")
        self.assertTrue(git_blob_id(tr_a2.encode()).startswith("bb4a629f7"))

    def test_cand_a2_fixes_engram_rollback_and_mirror_store(self) -> None:
        fwd_a1 = self.patched_a1["kernels/runtime/src/forward.cpp"]
        fwd_a2 = self.patched_a2["kernels/runtime/src/forward.cpp"]
        self.assertIn("eng_hist_rollback(s->eng_hist, snap.hist, tok+run.row0, valid+run.row0,", fwd_a1)
        self.assertNotIn("tok+run.row0", fwd_a2)
        self.assertNotIn("valid+run.row0", fwd_a2)
        self.assertIn("rb_tok[r] = row.token_id;", fwd_a2)
        self.assertIn("rb_valid[r] = row.kind == 0 ? 1 : 0;", fwd_a2)
        self.assertIn("eng_hist_rollback(s->eng_hist, snap.hist, rb_tok.data(), rb_valid.data(),", fwd_a2)
        self.assertIn("if (valid_rows > kMaxRows) return HM_ENGINE_E_PROTOCOL;", fwd_a2)

        # Residual hardening note: kDecodeMetaOff is still 64, and there must be zero reads
        # of pos/tok/erow/kind/valid after target_layers() in forward_execute.
        self.assertIn("constexpr size_t kDecodeMetaOff = (sizeof(DecodeState) + 15u) & ~size_t(15u);", fwd_a2)
        after_target = fwd_a2.split("st = target_layers(e,rows,runs,eng_prefetch,yoco);", 1)[1]
        self.assertIsNone(re.search(r"\b(pos|erow|kind|valid)\s*\[|\b(pos|tok|erow|kind|valid)\s*\+", after_target))
        self.assertIsNone(re.search(r"\btok\s*\[", after_target))
        # Also confirm arg_host_buf + 64 still overlaps greedy readback at H >= 17, and
        # arg_host_buf + kMaxRows (byte 32768) overlaps kDecodeMetaOff + 14*rows for rows > 2336.
        self.assertLessEqual(64 + 2336 * 14, 8192 * 4)
        self.assertGreater(64 + 2337 * 14, 8192 * 4)

        # Unconditional device_error_mirror store gated by mirrored != nullptr.
        ops_a1 = self.patched_a1["kernels/runtime/src/runtime_ops.hip"]
        ops_a2 = self.patched_a2["kernels/runtime/src/runtime_ops.hip"]
        col_a2 = self.patched_a2["kernels/runtime/src/collectives.cpp"]
        eng_a2 = self.patched_a2["kernels/runtime/src/engine.cpp"]
        self.assertIn("if (err) {", ops_a1)
        sig_block = ops_a2.split("__global__ void k_signal_seq(", 1)[1].split("\n}\n", 1)[0]
        self.assertNotIn("if (err)", sig_block)
        self.assertIn("__hip_atomic_store(device_error_mirror, err, __ATOMIC_RELAXED,", sig_block)
        self.assertIn("__threadfence_system();", sig_block)
        self.assertIn("__hip_atomic_store(flag,seq,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);", sig_block)
        self.assertIn("mirrored ? e.device_error : nullptr,", col_a2)
        self.assertIn("mirrored ? e.device_error_mirror : nullptr))", col_a2)
        self.assertIn("reinterpret_cast<uint8_t *>(e.gpu_sync_flag) + 64);", eng_a2)
        self.assertIn("explicit_bzero(&s.suffix_stats, sizeof(s.suffix_stats));", eng_a2)

    def test_no_ffn_graphs_and_multistream_bypasses_all_graphs(self) -> None:
        for rel, text in self.patched_a2.items():
            self.assertNotIn("ffn_graphs", text, f"unexpected ffn_graphs in {rel}")
        fwd_a2 = self.patched_a2["kernels/runtime/src/forward.cpp"]
        eng_a2 = self.patched_a2["kernels/runtime/src/engine.cpp"]
        hdr_a2 = self.patched_a2["kernels/runtime/src/runtime_internal.hpp"]
        self.assertIn("std::vector<DecodeGraph> graphs;", hdr_a2)
        self.assertIn("std::vector<DecodeGraph> long_attn_graphs;", hdr_a2)
        self.assertIn("bool ffn_warmed[std::size(kDecodeRows)]{};", hdr_a2)
        self.assertIn("bool long_attn_warmed[std::size(kDecodeRows)]{};", hdr_a2)
        self.assertIn("e.graphs.resize(std::size(kDecodeRows)*2*kLayers*rc.slots);", eng_a2)
        self.assertIn("e.long_attn_graphs.resize(std::size(kDecodeRows)*kLayers*rc.slots);", eng_a2)
        self.assertIn("runs.size() == 1 && e.plan.slots.size() == 1", fwd_a2)
        # Check every target cell for runs in {1, 2, 4, 8} and M in {1, 4, 8, 9, 16}.
        for p, r, m in product((409600, 524288), (1, 2, 4, 8), (1, 4, 8, 9, 16)):
            g = t.graph("A", p, m, r)
            if r == 1:
                self.assertEqual(g, "long")
                # 32 non-indexer attention stages in long_attn_graphs, 40 FFN stages in e.graphs, 8 eager index stages.
                attn_graphed = sum(l not in t.INDEX for l in range(40))
                self.assertEqual(attn_graphed, 32)
            else:
                self.assertEqual(g, "eager", f"expected eager for pos={p}, runs={r}, M={m}")

    def test_131k_only_cliff_in_index_hip(self) -> None:
        idx_a2 = self.patched_a2["kernels/hip/index.hip"]
        self.assertIn("p.n <= 40960u ||", idx_a2)
        self.assertIn("(p.n <= 65536u + HM_TOP_TOKENS && 5u * p.m >= HM_TARGET_WGPS) ||", idx_a2)
        self.assertIn("(p.n <= 131072u + HM_TOP_TOKENS && 10u * p.m >= 3u * HM_TARGET_WGPS) ||", idx_a2)
        self.assertIn("2u * p.m >= HM_TARGET_WGPS", idx_a2)
        # At 409,600 and 524,288, both cr=2 and cr=1 exceed 131,584 for every M in {1, 4, 8, 9, 16}.
        for p, m, cr in product((409600, 524288), (1, 4, 8, 9, 16), (1, 2)):
            n, _ = t.pages(p, m, cr)
            self.assertGreater(n, 131584)
            self.assertFalse(t.combined("A", n, 9))
            self.assertTrue(t.combined("A", n, 10))
        # Boundary verification right around 131K+512.
        self.assertTrue(t.combined("A", 131584, 6))
        self.assertFalse(t.combined("A", 131584, 5))
        self.assertFalse(t.combined("A", 131585, 9))
        self.assertTrue(t.combined("A", 131585, 10))

    def test_524k_l20_63_row_cap_and_multistream_tail_cliff(self) -> None:
        # Exact binding budget at 524,288, M=9 (n=524,297, cr=1, dense).
        costs = t.costs(524297, 1, False)
        budgets = [budget // cost for cost, budget in costs]
        self.assertEqual(budgets, [4096, 127, 63, 71])
        self.assertEqual(min(budgets), 63)
        self.assertEqual(63 * 4 * 524297, 132122844)
        self.assertEqual(64 * 4 * 524297, 134220032)
        self.assertGreater(64 * 4 * 524297, 128 << 20)
        self.assertEqual(64 * 4 * 524288, 128 << 20)
        self.assertEqual(5 * 63 * t.ceildiv(524297, 8), 20644470)
        self.assertLessEqual(20644470, 32 << 20)

        # Greedy vs balanced splits at 524,288 for affected multi-stream shapes.
        cases = [
            # (runs, M, cr, compact, cap, greedy_disp, balanced_chunks, greedy_launches, balanced_launches)
            (8, 9, 1, False, 63, "63:q16:stream,9:q16:tile+tile", [36, 36], 23, 2),
            (8, 8, 1, False, 63, "63:q16:stream,1:q4:tile+tile", [32, 32], 23, 2),
            (4, 16, 1, False, 63, "63:q16:stream,1:q4:tile+tile", [32, 32], 23, 2),
            (8, 12, 1, False, 63, "63:q16:stream,33:q16:stream", [48, 48], 2, 2),
            (8, 16, 1, False, 63, "2x63:q16:stream,2:q4:tile+tile", [43, 43, 42], 24, 3),
            (8, 16, 2, False, 127, "127:q16:stream,1:q4:tile+tile", [64, 64], 23, 2),
            (8, 16, 1, True, 127, "127:q16:reg512,1:q1:reg512", [64, 64], 2, 2),
        ]
        for r, m, cr, compact, cap, greedy_disp, want_bal, g_launches, b_launches in cases:
            rows = r * m
            n, _ = t.pages(524288, m, cr)
            self.assertEqual(t.cap(n, cr, compact), cap)
            self.assertEqual(t.index("A", n, rows, cr, compact), greedy_disp)
            bal = balanced_chunks(rows, cap)
            self.assertEqual(bal, want_bal)
            self.assertEqual(sum(bal), rows)
            self.assertTrue(all(0 < c <= cap for c in bal))
            full, tail = divmod(rows, cap)
            greedy_chunks = ([cap] * full) + ([tail] if tail else [])
            self.assertEqual(len(bal), len(greedy_chunks))
            self.assertEqual(sum(select_launches_for_chunk(n, c, compact) for c in greedy_chunks), g_launches)
            self.assertEqual(sum(select_launches_for_chunk(n, c, compact) for c in bal), b_launches)

        # At 409,600, L20 cap=81 so R=8 M=9 (72) fits in 1 chunk and R=8 M=12/16 keep >= 10 on tail.
        self.assertEqual(t.index("A", 409609, 72, 1), "72:q16:stream")
        self.assertEqual(t.index("A", 409612, 96, 1), "81:q16:stream,15:q16:stream")
        self.assertEqual(t.index("A", 409616, 128, 1), "81:q16:stream,47:q16:stream")

    def test_balanced_chunking_preserves_stream_eligibility(self) -> None:
        for p, r, m, cr in product((409600, 524288), (1, 2, 4, 8), (1, 4, 8, 9, 12, 16), (1, 2)):
            rows = r * m
            n, _ = t.pages(p, m, cr)
            cap = t.cap(n, cr, False)
            bal = balanced_chunks(rows, cap)
            self.assertEqual(sum(bal), rows)
            self.assertTrue(all(0 < c <= cap for c in bal))
            if rows >= 10 and cap >= 20:
                self.assertTrue(all(c >= 10 for c in bal), f"lost stream on p={p} r={r} m={m} cr={cr}: {bal}")

    def test_multistream_pool_and_moe_and_local_heads(self) -> None:
        self.assertEqual(t.pool(409609, 8), (25608, True))
        self.assertEqual(25608 * 113920, 2917263360)
        self.assertEqual(t.pool(524297, 8), (32776, True))
        self.assertEqual(32776 * 113920, 3733841920)
        self.assertEqual(37701 * 113920, 4294897920)
        # MoE fused_dedup cliff at rows=16 vs 17, and grouped cliff at rows=65.
        self.assertEqual(moe_path(16), "dedup_fused")
        self.assertEqual(moe_path(18), "dedup_unfused")
        self.assertEqual(moe_path(64), "dedup_unfused")
        self.assertEqual(moe_path(72), "grouped")
        self.assertEqual(moe_path(128), "grouped")
        # Rank head split: one rank gets 16 heads (h16), two ranks get 24 heads (prefill at rows > 16).
        for layer in range(40):
            hs = sorted(group_alloc_heads(layer, rank) for rank in range(3))
            self.assertEqual(hs, [16, 24, 24])
        self.assertEqual(t.mla(18, 640, 16), "h16")
        self.assertEqual(t.mla(18, 640, 24), "prefill")
        # control-plane allowed context sizes exclude 409600 explicitly.
        main_rs = (REPO / "control-plane/src/main.rs").read_text()
        self.assertIn("262_144 | 524_288 | 1_048_576", main_rs)
        # Streaming wave tie-count safety: max 16 waves * 2048 blocks = 32768 < 65536.
        self.assertLess(16 * 2048, 65536)


if __name__ == "__main__":
    unittest.main()
