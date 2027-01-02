#!/usr/bin/env python3
"""Slice the real MF2/MF6 producer units into host .inc files (independent minimal)."""
import pathlib, re, sys

def block(text, pat):
    m = re.search(pat, text, re.M)
    if not m: return None
    i = text.index("{", m.start()); d = 0
    for j in range(i, len(text)):
        if text[j] == "{": d += 1
        elif text[j] == "}":
            d -= 1
            if d == 0: return text[m.start():j+1]
    return None

def region(text, start, end, last=False):
    ms = list(re.finditer(start, text, re.M))
    if not ms: return None
    m = ms[-1] if last else ms[0]
    e = re.search(end, text[m.start():], re.M)
    return None if not e else text[m.start():m.start()+e.end()]

def main():
    tree = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    s = tree / "runtime" / "src"
    eng = (s/"engine.cpp").read_text(); fwd = (s/"forward.cpp").read_text(); intl = (s/"runtime_internal.hpp").read_text()
    flags = []
    def piece(name, code, suf=""):
        if code is None: return "// ABSENT %s\n" % name
        flags.append("MF6_HAS_" + name.upper()); return "// %s\n%s%s\n" % (name, code, suf)
    types = "".join([
        piece("token_sink", block(intl, r"^struct TokenSink \{"), ";"),
        piece("cb_scope", block(fwd, r"^    struct CallbackTimeScope \{"), ";"),
        piece("obs", block(fwd, r"^    struct StreamObservation \{"), ";"),
        piece("step_state", block(eng, r"^struct StepTelemetryState \{"), ";"),
        piece("step_lock", block(eng, r"^struct StepLock \{"), ";"),
    ])
    funcs = "".join([
        piece("emit", block(fwd, r"^void TokenSink::emit\(")),
        piece("run_step", block(eng, r"^hm_engine_status_t run_step\(")),
        piece("abi", block(eng, r"^extern \"C\" HM_RUNTIME_API hm_engine_status_t hm_engine_step_batch\(")),
    ])
    tail = region(fwd, r"^        verify_phase\.stop\(\);", r"^        return finish\(\);")
    plan = region(fwd, r"^    std::span runs\(storage,run_count\);", r"^    /\* Snapshot sequence KV state before a speculative verification batch\. \*/")
    espec = region(fwd, r"^            s->processed \+= valid_rows;", r"^            s->pending_draft_count = 0;")
    eplain = region(fwd, r"^        const auto &meta = plan\.slots\[plan\.rows\[r\]\.slot_index\];",
                    r"^        if \(!meta\.kind\) s->observe\(1, 1\);", last=True)
    (out/"gen_flags.inc").write_text("\n".join("#define %s 1" % f for f in flags) + "\n")
    (out/"gen_types.inc").write_text(types)
    (out/"gen_funcs.inc").write_text(funcs)
    (out/"gen_tail.inc").write_text(tail or "// ABSENT\n")
    (out/"gen_plan.inc").write_text(plan or "// ABSENT\n")
    (out/"gen_emit_spec.inc").write_text(espec or "// ABSENT\n")
    (out/"gen_emit_plain.inc").write_text(eplain or "// ABSENT\n")
    print("extract", tree, " ".join(x[8:] for x in flags), "regions", all([tail,plan,espec,eplain]))
    if not all([tail, plan, espec, eplain]): sys.exit(1)

if __name__ == "__main__": main()
