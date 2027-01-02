#!/usr/bin/env python3
"""mf7 control: the producer's compact split-summary delivery spelling.

No capture in this packet exercises it (every summary here fits the 4096-byte
gate with the full field names), so this control rewrites one real split summary
into the exact form spec_telemetry.hpp write_delivery_compact emits:

    delivery {a,r,s,u,n,i,ok}  +  cb  +  phase_scope="batch_nonadd;no_cb"

It then checks the discriminating pair:
  1. compact form, values unchanged   -> both readers must still accept
  2. compact form, accepted +1        -> the repaired reader must reject, and
                                         the base reader must show it silently
                                         skips the whole delivery cross-check

usage: compact_alias_control.py BUILD_DIR CYCLE_DIR
"""
import copy
import importlib.util
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/mf3"
                    "/consumer/validate_frames_v2.py")
V4 = ROOT / "consumer" / "validate_frames_v4.py"


def load_account():
    spec = importlib.util.spec_from_file_location("account_ctl", HERE / "account.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_compact(frame):
    d = frame["delivery"]
    frame["delivery"] = {"a": d["accepted"], "r": d["refused"], "s": d["suppressed"],
                         "u": d["unattempted"], "n": d["streams"],
                         "i": d["incomplete_streams"], "ok": d["ok"]}
    frame["cb"] = frame.pop("callback_ms")
    frame["phase_scope"] = "batch_nonadd;no_cb"


def run(reader, capture, final, out_json):
    p = subprocess.run([sys.executable, str(reader), str(capture), "--final-snapshot",
                        str(final), "--json", str(out_json)],
                       capture_output=True, text=True, timeout=120)
    data = json.loads(pathlib.Path(out_json).read_text())
    return p.returncode, data


def main():
    if len(sys.argv) != 3:
        print("usage: compact_alias_control.py BUILD_DIR CYCLE_DIR", file=sys.stderr)
        return 2
    build = pathlib.Path(sys.argv[1]).resolve()
    out = ROOT / "out" / "compact"
    out.mkdir(parents=True, exist_ok=True)
    account = load_account()

    d, truth, _ = account.run_host(build, "split", 1, "compact")
    frames, _sizes, _n = account.load_capture(d / "capture")
    snapshot = json.loads((d / "final").read_text())

    summaries = [o for o in frames if o.get("event") in ("periodic", "drain")
                 and o.get("aggregate_overflow") == 1]
    if not summaries:
        print("no split summary in the capture; control cannot run", file=sys.stderr)
        return 2

    failures = []
    rows = []
    for tag, delta in (("compact_unchanged", 0), ("compact_accepted_p1", 1)):
        fr = copy.deepcopy(frames)
        for o in fr:
            if o in summaries or (o.get("event") in ("periodic", "drain")
                                  and o.get("aggregate_overflow") == 1):
                if "callback_ms" in o:
                    to_compact(o)
                if delta:
                    o["delivery"]["a"] += delta
        dd = account.dump_coherent(fr, snapshot, out, tag, [])
        rc_b, rep_b = run(BASE, dd / "capture", dd / "final", dd / "base.json")
        rc_v, rep_v = run(V4, dd / "capture", dd / "final", dd / "v4.json")
        acc_v = next(iter(rep_v["accounting"].values()))
        rows.append({"case": tag, "base_verdict": rep_b["verdict"], "base_exit": rc_b,
                     "v4_verdict": rep_v["verdict"], "v4_exit": rc_v,
                     "v4_codes": sorted({f["code"] for f in rep_v["findings"]}),
                     "v4_task_success": rep_v["task_success"],
                     "v4_callback_ms": acc_v["callback_ms"],
                     "v4_callback_source": acc_v["callback_ms_source"],
                     "v4_eligible": rep_v["eligibility"]["performance_eligible"]})
        if tag == "compact_unchanged":
            if rep_v["verdict"] != "clean":
                failures.append(f"{tag}: repaired reader rejected a faithful compact "
                                f"summary: {rep_v['verdict']} {rows[-1]['v4_codes']}")
            if acc_v["callback_ms_source"] != "terminal_frame":
                failures.append(f"{tag}: repaired reader did not read cb from the terminal")
            if rep_v["task_success"] is not None:
                failures.append(f"{tag}: reader reported task success")
        else:
            if rep_b["verdict"] == "clean":
                print("  (base reader accepts the inconsistent compact summary: "
                      "it skips every delivery cross-check)")
            else:
                failures.append(f"{tag}: base reader unexpectedly rejected ({rep_b['verdict']})")
            if rep_v["verdict"] == "clean":
                failures.append(f"{tag}: repaired reader accepted an inconsistent compact summary")

    (ROOT / "out" / "compact_alias_control.json").write_text(
        json.dumps({"rows": rows, "failures": failures}, indent=1))
    for r in rows:
        print(f"{r['case']:<24} base={r['base_verdict']:<7} v4={r['v4_verdict']:<7} "
              f"v4_codes={','.join(r['v4_codes'])[:60]} cb={r['v4_callback_ms']} "
              f"({r['v4_callback_source']}) eligible={r['v4_eligible']}")
    print(f"failures: {len(failures)}")
    for f in failures:
        print("  FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
