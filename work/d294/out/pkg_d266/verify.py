#!/usr/bin/env python3
"""D266 verifier: check base competitor vs patched diagnostics, hashes, size cost."""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "out"


def parse(name):
    res = {}
    checks = fails = None
    for line in (OUT / name).read_text().splitlines():
        if line.startswith("RESULT "):
            _, k, v = line.split(" ", 2)
            res[k] = v
        elif line.startswith("SUMMARY "):
            m = re.search(r"checks=(\d+) fails=(\d+) mode=(\w+)", line)
            if m:
                checks, fails, mode = int(m.group(1)), int(m.group(2)), m.group(3)
    return res, checks, fails


def main():
    p, pc, pf = parse("patched.out")
    b, bc, bf = parse("base.out")
    errs = []

    def ck(cond, msg):
        if not cond:
            errs.append(msg)

    ck(pf == 0 and p.get("summary.fails") == "0", f"patched failures {pf}")
    ck(bf == 0 and b.get("summary.fails") == "0", f"base failures {bf}")
    ck(p.get("meta.mode") == "patched" and b.get("meta.mode") == "base", "modes")
    ck(pc >= 140 and bc >= 120, f"check counts p={pc} b={bc}")

    # Falsifier 1: same-tail collision.
    ck(p.get("cold_33024.same_tail_distinct") == "YES", "patched must distinguish tail")
    ck(b.get("cold_33024.same_tail_distinct") == "NO", "base must collide")
    ck(p.get("cold_33024.cpA_tail") == "32768", "tail retained 32768")
    ck(p.get("cold_33024.restore_row_scope") == str(0xAA01), "restore row scope")
    ck(p.get("cold_33024.restore_row_start") == "33024", "restore row start")

    # Falsifier 2: stale fields clear, parked const owner stays.
    ck(p.get("live_restore.decode_prefix_zero") == "YES", "patched stale clears")
    ck(p.get("live_restore.decode_scope") == "0", "patched scope zero")
    ck(p.get("live_restore.decode_start") == "0", "patched start zero")
    ck(p.get("live_restore.decode_end") == "0", "patched end zero")
    ck(p.get("live_restore.decode_digest_zero") == "YES", "patched digest zero")
    ck(p.get("live_restore.parked_scope") == str(0xA0A0), "patched parked owner")
    ck(p.get("live_restore.new_cp_end") == "33152" and b.get("live_restore.new_cp_end") == "33152",
       "new cp end")
    ck(b.get("live_restore.decode_prefix_zero") == "NO" and
       b.get("live_restore.decode_scope") == str(0xA0A0) and
       b.get("live_restore.decode_start") == "33024", "base stale observed")

    # Falsifier 3: parked replay keeps parked cp end/chain.
    ck(p.get("parked_replay.parked_cp_end") == "33280" and
       b.get("parked_replay.parked_cp_end") == "33280", "parked cp end")

    # Falsifier 4: wrap + rollback accounting/roundtrip.
    ck(p.get("spec_wrap.wrap_cp_tail") == "32768", "wrap tail")
    ck(p.get("spec_wrap.spec_rebuilt") == "9" and p.get("spec_wrap.spec_rolled") == "9",
       "spec accounting")
    ck(b.get("spec_wrap.spec_rebuilt") == "9" and b.get("spec_wrap.spec_rolled") == "9",
       "base spec accounting")
    ck(b.get("spec_wrap.base_tail_only") == "YES", "base tail-only noted")

    # Falsifier 5: owner / unknown origin fail-closed.
    ck(p.get("owner_unknown.cross_owner_key_reject") == "1", "key cross owner")
    ck(p.get("owner_unknown.cross_owner_hist_result") == "REJECT" and
       b.get("owner_unknown.cross_owner_hist_result") == "ACCEPT", "hist owner mismatch")
    ck(p.get("owner_unknown.unknown_origin_result") == "REJECT" and
       b.get("owner_unknown.unknown_origin_result") == "NOT_CHECKED", "unknown origin")
    ck(p.get("owner_unknown.off_cp_on_reject") == "1", "off cp reject on")
    ck(p.get("owner_unknown.ordinary_restore_ok") == "1", "ordinary restore")
    ck(p.get("owner_unknown.late_optin_state") == "UNKNOWN" and
       b.get("owner_unknown.late_optin_state") == "PARTIAL", "late opt-in")
    ck(p.get("owner_unknown.fresh_origin_ok") == "1", "fresh origin")

    # Original checks + ordinary zero chain.
    ck(p.get("controls.protocol_controls") == "OK" and b.get("controls.protocol_controls") == "OK",
       "protocol controls")
    ck(p.get("controls.ordinary_zero_chain") == "1", "ordinary zero chain")

    # Memory cost measured via extraction-equal structs.
    keys = ["TokenHistory", "PrefixCheckpoint", "PrefixKey", "SeqState"]
    deltas = {}
    for k in keys:
        pv = int(p.get(f"controls.sizeof_{k}", -1))
        bv = int(b.get(f"controls.sizeof_{k}", -1))
        ck(pv > 0 and bv > 0, f"size {k}")
        deltas[k] = pv - bv
    ck(deltas == {"TokenHistory": 24, "PrefixCheckpoint": 40, "PrefixKey": 8, "SeqState": 32},
       f"unexpected sizeof deltas {deltas}")
    ck(p.get("controls.kMaxSeqSlots") == "256" and p.get("controls.kPrefixSlots") == "128",
       "cardinality")
    engine_bytes = deltas["PrefixCheckpoint"] * 128 + deltas["SeqState"] * 256
    ck(engine_bytes == 13312, f"engine memory delta {engine_bytes}")

    # Patch audit: three files only, diff matches patched sources.
    patch = (ROOT / "d266.patch").read_text()
    files = re.findall(r"^\+\+\+ b/(\S+)", patch, re.M)
    ck(files == ["runtime/src/runtime_internal.hpp", "runtime/src/prefix.cpp",
                 "runtime/src/spec.cpp"], f"patch files {files}")
    ck("HALOMESH_" not in patch and "getenv" not in patch, "no new env/global switch")

    binding = json.loads((OUT / "binding.json").read_text())
    ck(len(binding["patched"]["funcs"]) == 9 and len(binding["base"]["funcs"]) == 9,
       "binding func count")

    # Ordinary timing sanity only (no speed claim).
    ns = float(p.get("controls.ordinary_append_ns", "nan"))
    ck(ns > 0 and ns < 1e5, f"append timing {ns}")

    result = {
        "patched_checks": pc, "base_checks": bc,
        "sizeof_base": {k: int(b.get(f"controls.sizeof_{k}")) for k in keys},
        "sizeof_patched": {k: int(p.get(f"controls.sizeof_{k}")) for k in keys},
        "sizeof_delta": deltas,
        "engine_worst_case_delta_bytes": engine_bytes,
        "ordinary_append_ns_patched": ns,
        "ordinary_append_ns_base": float(b.get("controls.ordinary_append_ns", "nan")),
        "errors": errs,
    }
    (OUT / "verify.json").write_text(json.dumps(result, indent=2) + "\n")
    if errs:
        for e in errs:
            print("VERIFY_FAIL", e)
        sys.exit(1)
    print(f"VERIFY OK patched_checks={pc} base_checks={bc} "
          f"engine_mem_delta={engine_bytes}B "
          f"append_ns patched={ns:.1f} base={result['ordinary_append_ns_base']:.1f}")


if __name__ == "__main__":
    main()
