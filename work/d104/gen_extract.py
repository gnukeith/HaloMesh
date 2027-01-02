#!/usr/bin/env python3
"""Extract exact host dispatch/validation/guard logic from pinned A85 source."""
import pathlib, re, sys

ROOT = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/a85")
idx = (ROOT / "candidate/hip/index.hip").read_text().splitlines()
start = next(i for i, l in enumerate(idx) if l.startswith("template <bool Shared = false>"))
end = next(i for i, l in enumerate(idx) if "hm::bench::index_rows" in l and l.startswith("hm_status_t"))
body = "\n".join(idx[start:end])

# Replace ONLY the HIP launch syntax with a recording call; keep all host
# validation, overlap math, dispatch and template forwarding verbatim.
body, n1 = re.subn(r"index_iu8<<<[^\n]*>>>\(p, c\.device_error\);",
                   "record_iu8(p, rows, width);", body)
tile_re = re.compile(
    r"index_tile<Rows,\s*(true|false),\s*(true|false),\s*MinWaves(?:,\s*Shared)?>\s*"
    r"<<<grid, 256, 0, stream\(c\)>>>\((?:p, maxima|p), c\.device_error\);")
def tile_sub(m):
    compact = m.group(1) == "true"
    emit = m.group(2) == "true"
    shared = "Shared" if (not compact and emit) else "false"
    return (f"record_tile<Rows, {m.group(1)}, {m.group(2)}, MinWaves, {shared}>"
            f"(p, grid);")
body, n2 = tile_re.subn(tile_sub, body)
assert n1 == 1 and n2 == 4, (n1, n2, body)
assert "<<<" not in body

fwd = (ROOT / "candidate/runtime/src/forward.cpp").read_text().splitlines()
g0 = next(i for i, l in enumerate(fwd) if l.strip() == "const auto &plan = (e.owner ? e.owner : &e)->plan;"
          and i > 650)
guard = "\n".join(fwd[g0:g0+2])
assert "const bool shared =" in guard

def defs(src):
    out = []
    for line in src.splitlines():
        m = re.match(r"^hm_status_t (hm_index_iu8\w*)\(", line)
        if m: out.append(m.group(1))
    return out

out = [
    "// generated from pinned candidate/hip/index.hip lines "
    f"{start+1}-{end} and forward.cpp lines {g0+1}-{g0+2}",
    "namespace {",
    body,
    "",
    "static bool guard_shared(GuardEngine &e, const void *batch, bool compact) {",
    guard,
    "    return shared;",
    "}",
    "",
]
(ROOT.parent.parent.parent / "work/d104/extracted.inc")  # sanity no write
dest = pathlib.Path(__file__).with_name("extracted.inc")
dest.write_text("\n".join(out))
print(f"extracted index.hip {start+1}..{end} ({n1} iu8, {n2} tiles); guard forward.cpp {g0+1}..{g0+2}")
print("wrappers:", defs(body))
