#!/usr/bin/env python3
"""Y01: are the native MTP / drafter components actually present per checkpoint?

Read-only. Inputs (all inside this assignment's scope):
  ../reference-v8/kernels/runtime/src/loader.cpp
  cycle/public/drafters/dfly2-model.safetensors.index.json
  cycle/public/drafters/dspine2-model.safetensors.index.json

Method: pull every tensor-name expression the loader asks for, expand the
prefix idioms it uses, then test each expanded name against each checkpoint's
weight_map. Nothing is assumed about a checkpoint that is not checked here.
"""
import json, re, sys, collections

LOADER = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src/loader.cpp"
INDEX = {
    "dfly2": "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public/drafters/dfly2-model.safetensors.index.json",
    "dspine2": "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public/drafters/dspine2-model.safetensors.index.json",
}
K_MTP_LAYERS, K_MTP_EXPERTS, K_LAYERS = 3, 128, 40
WANT_TENSORS = {"dfly2": 2392, "dspine2": 2456}   # loader.cpp:2049

src = open(LOADER).read().splitlines()
# attribute each name expression to the enclosing function
func_at = []
cur = "?"
for line in src:
    m = re.match(r"^(?:static\s+)?(?:bool|hm_engine_status_t|void)\s+(\w+)\s*\(", line)
    if m:
        cur = m.group(1)
    func_at.append(cur)

call = re.compile(r'(?:tensor|get|opt)\(\s*([^,)]*(?:\([^)]*\)[^,)]*)*)')
exprs = collections.defaultdict(list)
for i, line in enumerate(src):
    for m in call.finditer(line):
        arg = m.group(1).strip()
        if '"' in arg:
            exprs[func_at[i]].append(arg)

def literals(arg):
    return re.findall(r'"([^"]*)"', arg)

def expand(arg, fn):
    """Expand the loader's prefix idioms into concrete tensor names."""
    lits = literals(arg)
    if not lits:
        return []
    if "std::to_string" not in arg and "+" not in arg:
        return [lits[0]]
    if fn == "dspine2_table":
        if arg.startswith("sb"):
            if "hs" in arg or "std::to_string(h)" in arg:
                return ["selected_prefix_bridge." + lits[0] + str(h) + lits[1] for h in range(2)]
            return ["selected_prefix_bridge." + lits[0]]
        if arg.startswith("ep"):
            return ["mtp.%d.ffn.experts.%d.%s" % (l, e, lits[0])
                    for l in range(K_MTP_LAYERS) for e in range(K_MTP_EXPERTS)]
        if arg.startswith("fp_pre"):
            if "std::to_string(expert)" in arg:
                return ["mtp.%d.ffn.experts.%d.%s" % (l, e, lits[0])
                        for l in range(K_MTP_LAYERS) for e in range(K_MTP_EXPERTS)]
            return ["mtp.%d.ffn.%s" % (l, lits[0]) for l in range(K_MTP_LAYERS)]
        if arg.startswith("p"):
            # dspine2_table binds the fusion / slot-init tensors only at layer 0
            # and the final norm only at layer 2 (loader.cpp:330-345).
            if "std::to_string(j)" in arg:
                return ["mtp.0." + lits[0] + str(j) + (lits[1] if len(lits) > 1 else "")
                        for j in range(7)]
            if any(k in lits[0] for k in ("mtp_fusion.", "slot_conv.", "ctx_slot_init.")):
                return ["mtp.0." + lits[0]]
            if lits[0] == "norm.weight":
                return ["mtp.2." + lits[0]]
            return ["mtp.%d.%s" % (l, lits[0]) for l in range(K_MTP_LAYERS)]
        if "aux_norms" in arg:
            return ["aux_hidden_fusion.aux_norms.%d.weight" % i for i in range(4)]
        return [lits[0]]
    if fn == "build_model_table":
        # the per-layer loop covers text layers and, when no ext draft is
        # configured, the three MTP layers
        if arg.startswith("p"):
            return ["mtp.%d.%s" % (l, lits[0]) for l in range(K_MTP_LAYERS)]
        return [lits[0]]
    return [lits[0]]

report = {}
for fn, args in exprs.items():
    names = set()
    for a in args:
        names.update(expand(a, fn))
    report[fn] = names

for ck, path in INDEX.items():
    wm = json.load(open(path))["weight_map"]
    keys = set(wm)
    print("=== %s: %d tensors (loader wants exactly %d) ===" %
          (ck, len(keys), WANT_TENSORS[ck]))
    print("    count matches loader: %s" % (len(keys) == WANT_TENSORS[ck]))
    for fn in ("dspine2_table", "build_model_table"):
        if fn not in report:
            continue
        need = report[fn]
        if fn == "build_model_table":
            # Only the MTP-side names matter against a drafter checkpoint: they
            # are the ones that would collide with the target's native MTP.
            need = {n for n in need if n.startswith("mtp.")}
        missing = sorted(n for n in need if n not in keys)
        print("    %-18s required=%d present=%d missing=%d" %
              (fn, len(need), len(need) - len(missing), len(missing)))
        for n in missing[:12]:
            print("        MISSING %s" % n)
        if len(missing) > 12:
            print("        ... %d more" % (len(missing) - 12))
    # structural census of what the checkpoint actually carries
    buckets = collections.Counter(".".join(k.split(".")[:2]) for k in keys)
    print("    top-level buckets:")
    for b, n in sorted(buckets.items(), key=lambda x: -x[1])[:14]:
        print("        %-34s %d" % (b, n))
    for probe in ("mtp.0.mtp_fusion.enorm.weight", "mtp.0.slot_conv.slot_embed",
                  "mtp.0.ctx_slot_init.down.weight", "mtp.2.norm.weight",
                  "mtp.0.attn.swa_wkv.weight", "aux_hidden_fusion.down.weight",
                  "selected_prefix_bridge.core_ids", "mtp.0.main_proj.weight",
                  "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight"):
        print("    %-42s %s" % (probe, "present" if probe in keys else "ABSENT"))
    print()
