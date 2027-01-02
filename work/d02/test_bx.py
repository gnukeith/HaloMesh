"""Controls for the D02 lane. Run: taskset -c 9 python3 -B -m unittest -v"""
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import bx
import cycle_measure as cm
import projection

HERE = Path(__file__).resolve().parent
REPORT_MAIN = {
    "raw": 29894834262,
    "hm": 23062381226,
    "bf": 23081414102,
    "df": 20579376358,
    "best": 20349277536,
}


def synthetic(n_rows, n_cols, centre, spread, seed):
    rng = np.random.default_rng(seed)
    exp = np.clip(rng.normal(centre, spread, n_rows * n_cols).round(), 0, 255)
    exp = exp.astype(np.uint16)
    mant = rng.integers(0, 128, n_rows * n_cols, dtype=np.uint16)
    sign = rng.integers(0, 2, n_rows * n_cols, dtype=np.uint16) << 15
    return (exp << 7) | mant | sign


class TestMeasure(unittest.TestCase):
    """The numpy transcription must equal the cycle script's pure-Python one."""

    def test_matches_cycle_script(self):
        cycle = cm._cycle()
        for n_rows, n_cols, centre, spread in ((16, 5632, 120, 1.2),
                                               (8, 128, 90, 9.0),
                                               (4, 1024, 130, 0.4),
                                               (32, 256, 200, 30.0)):
            words = synthetic(n_rows, n_cols, centre, spread, n_rows + n_cols)
            data = words.astype("<u2").tobytes()
            mine = cm.measure(data, n_cols)
            theirs = cycle.measure(data, n_cols)
            for field in ("rows", "zero", "hm", "csr", "strips", "peak_tile",
                          "df_rows_bytes", "raw_rows", "l2", "lut_used"):
                self.assertEqual(mine[field], getattr(theirs, field),
                                 f"{field} for {n_rows}x{n_cols}")

    def test_sizes_matches_cycle_script(self):
        cycle = cm._cycle()
        words = synthetic(16, 5632, 120, 1.2, 99)
        data = words.astype("<u2").tobytes()
        s = cm.measure(data, 5632)
        self.assertEqual(cm.sizes(16, 5632, s),
                         cycle.sizes(16, 5632, cycle.measure(data, 5632)))


class TestContainer(unittest.TestCase):
    def test_round_trip_shapes(self):
        for n_rows, n_cols in ((1, 32), (3, 512), (8, 5632), (2, 22528),
                               (512, 128), (5, 1536), (7, 96)):
            words = synthetic(n_rows, n_cols, 120, 1.2, n_rows * 7 + n_cols)
            blob = bx.encode(words, n_rows, n_cols)
            self.assertTrue(np.array_equal(bx.decode(blob), words),
                            f"{n_rows}x{n_cols}")

    def test_never_expands_past_raw_plus_header(self):
        for centre, spread in ((120, 1.2), (0, 60.0), (128, 40.0), (255, 0.1)):
            words = synthetic(8, 512, centre, spread, int(centre) + 1)
            blob = bx.encode(words, 8, 512)
            self.assertLessEqual(len(blob), 2 * words.size + 192)

    def test_all_65536_words(self):
        space = np.arange(65536, dtype=np.uint16)
        for n_rows, n_cols in ((128, 512), (512, 128)):
            self.assertTrue(np.array_equal(
                bx.decode(bx.encode(space, n_rows, n_cols)), space))

    def test_rejects_corruption(self):
        words = synthetic(4, 512, 120, 1.2, 5)
        blob = bytearray(bx.encode(words, 4, 512))
        for pos in (bx.HEADER, bx.HEADER + 300, len(blob) - 1):
            trial = bytearray(blob)
            trial[pos] ^= 0x80
            with self.assertRaises(ValueError):
                bx.decode(bytes(trial))

    def test_truncation_rejected(self):
        words = synthetic(4, 512, 120, 1.2, 6)
        blob = bx.encode(words, 4, 512)
        for cut in (0, bx.HEADER - 1, bx.HEADER, len(blob) - 1):
            with self.assertRaises(ValueError):
                bx.decode(blob[:cut])

    def test_digit_packing_round_trips_every_width(self):
        rng = np.random.default_rng(11)
        for bits in range(1, 9):
            codes = rng.integers(0, 1 << bits, size=8 * 64, dtype=np.uint8)
            plane = bx.pack_digits(codes, bits)
            self.assertEqual(len(plane), 64 * bits)
            self.assertTrue(np.array_equal(bx.unpack_digits(plane, bits, 512),
                                           codes))

    def test_escape_index_survives_a_block_with_no_escapes(self):
        words = synthetic(64, 512, 120, 0.3, 21)
        words[0:512] = np.uint16(120 << 7)          # a fully clean block
        blob = bx.encode(words, 64, 512)
        self.assertTrue(np.array_equal(bx.decode(blob), words))
        self.assertGreater(bx.parse(blob)["escapes"], 0)


class TestProjection(unittest.TestCase):
    def test_reproduces_published_totals(self):
        """The cycle's own policy totals must come back exactly."""
        import ledger
        samples = ledger.ledger()
        items = ledger.inventory()
        total = {key: 0 for key in REPORT_MAIN}
        for (scope, role, shape), ts in ledger.groups(items).items():
            if scope != "main":
                continue
            matrix = len(shape) == 2 and shape[1] % 128 == 0
            raw = ts[0]["bytes"]
            for t in ts:
                if not matrix:
                    for key in total:
                        total[key] += raw
                    continue
                n, k = shape
                s = samples.get(t["name"], samples[ts[0]["name"]])
                hm, bf, df = projection.cycle_sizes(n, k, s)
                total["raw"] += raw
                total["hm"] += min(raw, hm) if n >= 64 else raw
                total["bf"] += bf or raw
                total["df"] += df or raw
                total["best"] += min(min(raw, hm if n >= 64 else raw, bf or raw),
                                     df or raw)
        for key, expected in REPORT_MAIN.items():
            self.assertEqual(total[key], expected, key)

    def test_bx16_is_smallest_fixed_width_on_every_class(self):
        """The report's central size claim, checked per role and shape."""
        import ledger
        samples = ledger.ledger()
        items = ledger.inventory()
        checked = 0
        for (scope, role, shape), ts in ledger.groups(items).items():
            if not (len(shape) == 2 and shape[1] % 128 == 0):
                continue
            n, k = shape
            raw = ts[0]["bytes"]
            s = samples[ts[0]["name"]]
            hm, bf, df = projection.cycle_sizes(n, k, s)
            bx_bytes, _, _ = projection.bx_sizes(n, k, s)
            for _ in ts:
                self.assertLess(bx_bytes, raw,
                                f"{scope} {role} {n}x{k}: BX16 vs raw")
                self.assertLess(bx_bytes, min(raw, hm) if n >= 64 else raw,
                                f"{scope} {role} {n}x{k}: BX16 vs HMZ3")
                self.assertLess(bx_bytes, bf or raw,
                                f"{scope} {role} {n}x{k}: BX16 vs BF12")
            checked += 1
        self.assertEqual(checked, 35)

    def test_bx_bound_is_never_optimistic(self):
        """BX16's projection must not beat what the encoder can actually reach."""
        import ledger
        samples = ledger.ledger()
        items = ledger.inventory()
        groups = ledger.groups(items)
        expected = sum(1 for (_, _, shape) in groups
                       if len(shape) == 2 and shape[1] % 128 == 0)
        checked = 0
        for (scope, role, shape), ts in groups.items():
            if not (len(shape) == 2 and shape[1] % 128 == 0):
                continue
            n, k = shape
            s = samples[ts[0]["name"]]
            bx_bytes, (bits, _), _ = projection.bx_sizes(n, k, s)
            times = n // s["rows"]
            esc = (s["hm"] if bits == 3 else s["csr"] + s["zero"]) * times
            worst = bx.layout(n, k, min(bx.block_candidates(k)), bits, esc)["total"]
            self.assertLessEqual(bx_bytes, worst)
            self.assertLessEqual(bx_bytes, bx.raw_size(n, k))
            checked += 1
        self.assertEqual(checked, expected)
        self.assertEqual(checked, 35)


class TestTool(unittest.TestCase):
    def test_selftest(self):
        out = subprocess.run([sys.executable, "-B", "bxtool.py", "--selftest"],
                             cwd=HERE, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("selftest ok", out.stdout)

    def test_stdin_round_trip(self):
        words = synthetic(64, 5632, 120, 1.2, 3)
        out = subprocess.run(
            [sys.executable, "-B", "bxtool.py", "--shape", "64x5632", "--json"],
            cwd=HERE, input=words.astype("<u2").tobytes(),
            capture_output=True)
        self.assertEqual(out.returncode, 0, out.stderr.decode())
        import json
        report = json.loads(out.stdout)
        self.assertTrue(report["bit_exact"])
        self.assertEqual(report["input_sha256"], report["roundtrip_sha256"])
        self.assertLess(report["bx"]["bpw"], 16.0)
        self.assertIsNotNone(report["cycle_codecs"])


if __name__ == "__main__":
    unittest.main()
