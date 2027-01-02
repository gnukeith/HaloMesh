"""F07: does the CE1 false finding survive the full inspect_archive pipeline?
Plus two field-level checks. Synthetic, closed under work/f07/tmp."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from delivery_bounds import SECOND, inspect_archive  # noqa: E402
from f07_blind import case, client_row, fresh, trace_row, write_arm  # noqa: E402

root = fresh("ce1_archive")
a = client_row(start=0, first_event=0, end=20_020_000_000, duration_s=20.01, text="a")
b = client_row(start=0, first_event=5_000_000_000, end=35_020_000_000, duration_s=30.0,
               text="b", ttft_ms=0.0, decode_s=35.02, rate=round(549 / 35.02, 2))
rows = [trace_row("r0", (1, 0), 550, "a"), trace_row("r1", (1, 1), 550, "b")]
write_arm(root, "one", rows, {"concurrent_s2": case([a, b], [20.01, 30.0])})
out = inspect_archive(root)
c = out["cases"][0]
assert c["workload"] == "concurrent" and c["streams"] == 2, c
assert c["windows"] == 2 and c["all_below_floor"] is True, c
assert out["chunk_mismatches"] == 2, out
print(f"[F07] CE1 survives inspect_archive: windows={c['windows']} "
      f"worst_count_upper={c['worst_count_upper']} all_below_floor={c['all_below_floor']} "
      f"chunk_mismatches={out['chunk_mismatches']} (4 chunks vs 550 tokens "
      f"per stream, the exact signature of a non-token first SSE event)")

# unpaired_smaller is structurally always zero
root = fresh("unpaired")
rows, cases = [], {}
for count in (2, 4):
    clients = []
    for idx in range(count):
        text = f"u{count}-{idx}"
        rows.append(trace_row(f"{count}-{idx}", (1, idx), 550, text))
        clients.append(client_row(start=0, first_event=0, end=25 * SECOND,
                                  duration_s=25.0, text=text))
    cases[f"prose_steady_s{count}"] = case(clients, [25.0] * count)
write_arm(root, "one", rows, cases)
pair = inspect_archive(root)["comparisons"][0]
assert pair["unpaired_smaller"] == 0 and pair["unpaired_larger"] == 2, pair
print(f"[F07] unpaired_smaller={pair['unpaired_smaller']} with a strict subset roster; "
      f"the require(left.keys() <= right.keys()) makes this field always 0")
