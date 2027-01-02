#!/usr/bin/env python3
"""Slice real producer source out of a HaloMesh tree into a host harness.

The harness must not reimplement the code under test, so every unit it exercises
is copied verbatim out of the tree being tested. The same script runs against
the unmodified tree and the patched tree, so any behavioural difference is
attributable to the patch alone.

Writes into the output directory:
  gen_flags.inc  - which units were found
  gen_types.inc  - TokenSink, CallbackTimeScope, StepTelemetryState, StepLock
  gen_tail.inc   - the forward completion tail (included inside a function)
  gen_funcs.inc  - TokenSink::emit, run_step, hm_engine_step_batch
"""
import re
import sys
import pathlib


def block(text, start_regex):
    m = re.search(start_regex, text, re.M)
    if not m:
        return None
    i = text.find("{", m.start())
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[m.start():j + 1]
    return None


def region(text, start_regex, end_regex):
    m = re.search(start_regex, text, re.M)
    if not m:
        return None
    e = re.search(end_regex, text[m.start():], re.M)
    if not e:
        return None
    return text[m.start():m.start() + e.end()]


def main():
    tree = pathlib.Path(sys.argv[1])
    outdir = pathlib.Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    src = tree / "runtime" / "src"
    engine = (src / "engine.cpp").read_text()
    forward = (src / "forward.cpp").read_text()
    internal = (src / "runtime_internal.hpp").read_text()

    flags = []

    def piece(name, code, suffix=""):
        if code is None:
            return "// ABSENT: %s\n" % name
        flags.append("MF2_HAS_" + name.upper().replace("::", "_").replace(" ", "_"))
        return "// ---- %s ----\n%s%s\n" % (name, code, suffix)

    types = "".join([
        piece("token_sink", block(internal, r"^struct TokenSink \{"), ";"),
        piece("cb_scope", block(forward, r"^    struct CallbackTimeScope \{"), ";"),
        piece("step_state", block(engine, r"^struct StepTelemetryState \{"), ";"),
        piece("step_lock", block(engine, r"^struct StepLock \{"), ";"),
    ])
    tail = region(forward, r"^        verify_phase\.stop\(\);", r"^        return finish\(\);")
    tail_text = ("// ---- forward completion tail ----\n%s\n" % tail) if tail else \
                "// ABSENT: forward completion tail\n"
    if tail:
        flags.append("MF2_HAS_TAIL")
    funcs = "".join([
        piece("emit", block(forward, r"^void TokenSink::emit\(")),
        piece("run_step", block(engine, r"^hm_engine_status_t run_step\(")),
        piece("abi", block(engine,
              r"^extern \"C\" HM_RUNTIME_API hm_engine_status_t hm_engine_step_batch\(")),
    ])

    (outdir / "gen_flags.inc").write_text(
        "// GENERATED from %s\n%s\n" % (tree, "\n".join("#define %s 1" % f for f in flags)))
    (outdir / "gen_types.inc").write_text("// GENERATED from %s\n%s" % (tree, types))
    (outdir / "gen_tail.inc").write_text("// GENERATED from %s\n%s" % (tree, tail_text))
    (outdir / "gen_funcs.inc").write_text("// GENERATED from %s\n%s" % (tree, funcs))
    print("extracted from %s: %s" % (tree, " ".join(flags)))


if __name__ == "__main__":
    main()
