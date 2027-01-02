import collections
import csv
import json
import pathlib
import statistics
import subprocess
import sys
import tempfile

GATE = pathlib.Path.home() / ".local/share/halomesh/checks/engine-perf-integrity/scripts/perf_gate.py"
path = pathlib.Path(sys.argv[1])
metric = sys.argv[2] if len(sys.argv) > 2 else "direct_us"
baseline = sys.argv[3] if len(sys.argv) > 3 else "y21"
candidate = sys.argv[4] if len(sys.argv) > 4 else "cand"

data = collections.defaultdict(lambda: collections.defaultdict(dict))
with path.open() as f:
    for row in csv.DictReader(f):
        key = (int(row["bs"]), int(row["rows"]), int(row["pat"]), int(row["j"]))
        data[key][row["arm"]][metric] = float(row[metric])

groups = collections.defaultdict(lambda: collections.defaultdict(list))
for (bs, rows, pat, j), arms in data.items():
    if baseline not in arms or candidate not in arms:
        continue
    groups[(bs, rows, pat)]["base"].append(arms[baseline][metric])
    groups[(bs, rows, pat)]["cand"].append(arms[candidate][metric])
    groups[(bs, rows, pat)]["y21"].append(arms["y21"][metric])
    groups[(bs, rows, pat)]["v8"].append(arms["v8"][metric])

print(f"file={path.name} metric={metric} comparison={baseline}->{candidate}")
worst = None
for (bs, rows, pat), vals in sorted(groups.items()):
    base = vals["base"]
    cand = vals["cand"]
    if len(base) != len(cand) or len(base) < 10:
        print(f"FAIL bs={bs} pat={pat} pair-count mismatch {len(base)} vs {len(cand)}")
        continue
    with tempfile.TemporaryDirectory(dir=str(path.parent)) as td:
        a = pathlib.Path(td) / "a.jsonl"
        b = pathlib.Path(td) / "b.jsonl"
        with a.open("w") as fa, b.open("w") as fb:
            for x, y in zip(base, cand):
                common = dict(correct=True, bs=bs, rows=rows, pat=pat, threads=1)
                fa.write(json.dumps(dict(common, us=x)) + "\n")
                fb.write(json.dumps(dict(common, us=y)) + "\n")
        res = subprocess.run(
            ["python3", "-B", str(GATE), "a.jsonl", "b.jsonl", "--metric", "us:lower",
             "--match-keys", "bs,rows,pat,threads", "--min-runs", "10"],
            capture_output=True, text=True, cwd=td)
    line = [ln.strip() for ln in res.stdout.splitlines() if "median " in ln and "change " in ln]
    med_b = statistics.median(base)
    med_c = statistics.median(cand)
    ratio = med_c / med_b
    if worst is None or ratio > worst[0]:
        worst = (ratio, bs, pat)
    if res.returncode not in (0, 3):
        print(f"GATE rc={res.returncode} bs={bs} pat={pat} {med_b:.4f}->{med_c:.4f} ratio={ratio:.4f}")
        print(res.stdout)
        print(res.stderr)
    elif res.returncode == 3:
        print(f"INCONCLUSIVE bs={bs} pat={pat} {med_b:.4f}->{med_c:.4f} ratio={ratio:.4f} {line}")
    else:
        print(f"PASS bs={bs} pat={pat} {med_b:.4f}->{med_c:.4f} ratio={ratio:.4f}")
print(f"worst median ratio {worst}")
