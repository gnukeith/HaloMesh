#!/usr/bin/env python3
"""Small executable counterexample for a mistaken compatibility claim.

Mistaken claim being tested:
  "The ds-stock target and the DSpine2 checkpoint share the same 5120/40/129280
   geometry and both expose mtp.0..2 tensors, so a corrected-token native MTP
   proposal can be generated beside DSpine2 (and similarly DFly2) in the v8
   runtime without changing the namespace or workspace contract."

The script binds the actual public inventories with the generated binder name
sets from check_mtp_pairing.py, simulates load_shards' flat w.tensors map, and
checks the current workspace/row contracts. It also includes positive and
negative controls. No weights, GPU, network, or service access.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_mtp_pairing", HERE / "check_mtp_pairing.py")
chk = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(chk)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", type=Path, default=chk.DEFAULT_PUBLIC)
    ap.add_argument("--source", type=Path, default=chk.DEFAULT_SOURCE)
    args = ap.parse_args()

    pub = args.public
    src = chk.Source(args.source)
    c = chk.workspace_constants(src)
    req_mtp = chk.required_target_names(c, include_mtp=True)
    req_ds2 = chk.required_dspine2_names(c)
    req_dfy = chk.required_dfly_names(c)

    stock = set(json.loads((pub / "ds-stock-model.safetensors.index.json").read_text())["weight_map"])
    cons = set(json.loads((pub / "consolidated.safetensors.index.json").read_text())["weight_map"])
    ds2 = set(json.loads((pub / "drafters/dspine2-model.safetensors.index.json").read_text())["weight_map"])
    dfly = set(json.loads((pub / "drafters/dfly2-model.safetensors.index.json").read_text())["weight_map"])

    print("== Claim 1: stock + DSpine2 + native MTP loads in one flat tensor map ==")
    # Simulate load_shards' insertion for the retained-MTP counterfactual.
    # Target tensors are inserted first; external tensors follow. Loader checks
    # every w.tensors.emplace(t.name, tr).second (loader.cpp:2242).
    tensors: dict[str, str] = {}
    for name in sorted(stock):
        tensors[name] = "text/mtp"
    duplicates = []
    for name in sorted(ds2):
        if name in tensors:
            duplicates.append(name)
        else:
            tensors[name] = "dspine2"
    print(f"target keys={len(stock)} dspine2 keys={len(ds2)} duplicate emplace failures={len(duplicates)}")
    print(f"example duplicate key={duplicates[0] if duplicates else None}")
    print(f"dspine2 required names exact={req_ds2 == ds2}; stock target binder exact={not (req_mtp - stock)}")
    assert len(duplicates) == 2392, "expected the 2392 DSpine2/Target namespace collisions"
    print("RESULT: REFUTED. w.tensors.emplace fails at loader.cpp:2242 for 2392 shared keys")
    print("        (all 2392 are DSpine2's mtp.* keys colliding with stock MTP names).")

    print("\n== Claim 2: even after namespacing DSpine2, current code can run corrected-token MTP beside it ==")
    kv = 2048 * c["HM_KV_PAGE_BYTES"]
    ws_mtp = chk.workspace_layout(c, dfly=False, dspine2=False, mtp=True, dual=False, combined=False, kv_pool_bytes=kv)
    ws_dfy = chk.workspace_layout(c, dfly=True, dspine2=False, mtp=False, dual=False, combined=False, kv_pool_bytes=kv)
    ws_ds2 = chk.workspace_layout(c, dfly=False, dspine2=True, mtp=False, dual=False, combined=False, kv_pool_bytes=kv)
    required_ring = ws_mtp["mtp_ring"]
    print(f"current DSpine2 workspace mtp_ring={ws_ds2['mtp_ring']} (DSpark needs {required_ring} bytes)")
    print(f"current DFly2  workspace mtp_ring={ws_dfy['mtp_ring']} main_hidden={ws_dfy['main_hidden']}")
    assert ws_ds2["mtp_ring"] == 0 and ws_dfy["mtp_ring"] == 0
    assert required_ring == 100_663_296
    # Prefix overlap proof using actual intervals.
    po = {
        "hidden": (c["kPrefixDraftOffset"], c["kPrefixDraftOffset"] + c["kHidden"] * 2),
        "picks": (
            c["kPrefixDraftOffset"] + c["kHidden"] * 2,
            c["kPrefixDflyWindow"],
        ),
        "window": (c["kPrefixDflyWindow"], c["kPrefixDflyWindow"] + c["kDflyWindowBytes"]),
        "mtp": (c["kPrefixDraftOffset"], c["kPrefixDraftOffset"] + c["kPrefixMtpBytes"]),
    }
    overlap = lambda a, b: max(0, min(a[1], b[1]) - max(a[0], b[0]))
    ov = overlap(po["mtp"], po["hidden"]) + overlap(po["mtp"], po["picks"]) + overlap(po["mtp"], po["window"])
    print(f"current ext prefix per slot={c['kPrefixDflyWindow'] + c['kDflyWindowBytes']} bytes; MTP write starts at {c['kPrefixDraftOffset']} len {c['kPrefixMtpBytes']}; overlap={ov} bytes")
    assert ov == c["kDflyWindowBytes"] == 393_216
    # main_hidden stride aliasing: 3-layer MTP vs 4-layer DSpine2.
    overlaps = []
    for r in range(2):
        for s in range(3):
            for l in range(4):
                if 3 * r + s == 4 * r + l:
                    overlaps.append((r, s, l, (3 * r + s) * c["kHidden"] * 2))
    print(f"aliased main_hidden block collisions={len(overlaps)}; example={overlaps[:3]}")
    assert len(overlaps) >= 4
    print("forward.cpp:1895 skips MTP capture when has_ext_draft(); spec.cpp:1474-1524 dispatches one drafter only;")
    print("loader.cpp:2059-2060 erases MTP section; workspace.cpp:118 zeroes mtp_ring with any ext drafter.")
    print("RESULT: REFUTED WITHOUT PATCH (workspace, stride, prefix overlapping state, and dispatch).")

    print("\n== Positive control: stock + DFly2 namespace only ==")
    df_dupes = sorted(stock & dfly)
    print(f"stock+DFly2 shared keys={len(df_dupes)} dfly2 binder exact={req_dfy == dfly} stock text+MTP complete={not (req_mtp - stock)}")
    assert not df_dupes and req_dfy == dfly and not (req_mtp - stock)
    print("RESULT: namespace control PASSES (still requires runtime patch; not sufficient).")

    print("\n== Negative control: consolidated target + either drafter/native MTP ==")
    miss = sorted(req_mtp - cons)
    print(f"consolidated missing stock binder names={len(miss)} first={miss[0] if miss else None}")
    assert len(miss) == 96063
    print("RESULT: REFUTED at namespace/projection/stride before any drafter is considered.")

    print("\n== Row-ownership counterexample: rejected row must not seed MTP ring ==")
    rows = chk.row_model(c)
    case = rows["cases"][0]  # reject first draft: rows=4, emitted=1, valid=1
    print(f"case={case['case']} rows={case['rows']} emitted={case['emitted']} valid_rows={case['valid_rows']} rejected_rows={case['rejected_input_rows']}")
    assert case["valid_rows"] == 1 and case["rejected_input_rows"] == [1, 2, 3]
    # A mistaken rule that seeds all count rows would seed row 1 (rejected draft).
    wrong_seed = list(range(case["p0"], case["p0"] + case["rows"]))
    right_seed = case["ring_seed_positions"]
    print(f"wrong seed positions={wrong_seed} vs valid seed positions={right_seed}; difference includes rejected p0+1")
    expected_rejected = {case["p0"] + r for r in case["rejected_input_rows"]}
    assert set(wrong_seed) - set(right_seed) == expected_rejected
    assert rows["multi_committed_only"]["passes"]
    assert rows["mixed_sampled_q"]["spec_verify_mode_missing"]
    print("RESULT: valid-row check discriminates; mixed sampled Q (DSpine2 sparse + DSpark dense) is Missing at spec_verify_mode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
