#!/usr/bin/env python3
"""Extract exact D266 slices from pinned f20 base and patched copies.

Writes only under out/{base,patched}/ and out/binding.json. Binds source/slice hashes.
"""
import hashlib, json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "out"
CYC = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
F20 = CYC / "pinned" / "f20" / "candidate"
PATCHED = ROOT / "patched"
V = CYC.parent / "reference-v8" / "kernels"
V1 = CYC / "compare-v1"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha(pathlib.Path(p).read_bytes())


def find_anchor(lines, needle, start=0):
    hits = [i for i in range(start, len(lines)) if needle in lines[i]]
    if len(hits) != 1:
        raise SystemExit(f"anchor {needle!r} hits={len(hits)}")
    return hits[0]


def scan_braces(text, open_index):
    depth = 0
    i = open_index
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            if j < 0:
                raise SystemExit("unterminated comment")
            i = j + 2
            continue
        if c in "\"'":
            q = c
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise SystemExit("unbalanced")


def extract_braced(path, anchor, root):
    p = pathlib.Path(path)
    text = p.read_text()
    lines = text.splitlines(keepends=True)
    li = find_anchor(lines, anchor)
    off = sum(len(x) for x in lines[:li])
    oi = text.find("{", off + lines[li].find(anchor))
    if oi < 0:
        raise SystemExit(f"no brace {anchor}")
    end = scan_braces(text, oi)
    m = re.match(r"\s*;", text[end:])
    if m:
        end += m.end()
    slice_text = text[off:end]
    return {
        "path": str(p.relative_to(root)),
        "anchor": anchor,
        "start_line": li + 1,
        "end_line": text.count("\n", 0, end) + 1,
        "sha256_file": sha_file(p),
        "sha256_slice": sha(slice_text.encode()),
        "text": slice_text,
    }


def extract_one(src, types_src, prefix_src, spec_src, outdir, root):
    outdir.mkdir(parents=True, exist_ok=True)
    types = [
        extract_braced(types_src, "struct TokenHistory {", root),
        extract_braced(types_src, "struct PrefixKey {", root),
        extract_braced(types_src, "struct PrefixCheckpoint {", root),
    ]
    if src == "patched":
        types.insert(1, extract_braced(types_src, "struct PrefixScope {", root))
    funcs = [
        extract_braced(spec_src, "static inline uint64_t mix64(uint64_t x)", root),
        extract_braced(prefix_src, "bool PrefixRequest::valid() const", root),
        extract_braced(prefix_src, "bool chain_page(PrefixDigest &digest", root),
        extract_braced(prefix_src, "uint32_t reserve_prefix(Engine &e, const SeqState &s)", root),
        extract_braced(prefix_src, "void pin_prefix(Engine &e, const SeqState &s, uint32_t id)", root),
        extract_braced(prefix_src, "void share_prefix(Engine &e, SeqState &s, uint32_t id)", root),
        extract_braced(prefix_src, "hm_engine_status_t restore_prefix(Engine &e, SeqState &s, const SlotMeta &slot)", root),
        extract_braced(spec_src, "void TokenHistory::grow(uint32_t slot, bool index)", root),
        extract_braced(spec_src, "void TokenHistory::append(uint32_t token, bool index, bool capture_chain)", root),
    ]
    (outdir / "types.inc").write_text("\n\n".join(x["text"].rstrip() for x in types) + "\n")
    (outdir / "funcs.inc").write_text("\n\n".join(x["text"].rstrip() for x in funcs) + "\n")
    return {"src": src, "sources": {"types": sha_file(types_src), "prefix": sha_file(prefix_src),
                                    "spec": sha_file(spec_src)},
            "types": types, "funcs": funcs}


def main():
    OUT.mkdir(exist_ok=True)
    manifest = F20.parent / "manifest.sha256"
    got = sha_file(manifest)
    want = "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a"
    if got != want:
        raise SystemExit(f"f20 manifest hash {got}")
    base = extract_one("base", F20 / "runtime/src/runtime_internal.hpp",
                       F20 / "runtime/src/prefix.cpp", F20 / "runtime/src/spec.cpp",
                       OUT / "base", F20)
    pat = extract_one("patched", PATCHED / "runtime/src/runtime_internal.hpp",
                      PATCHED / "runtime/src/prefix.cpp", PATCHED / "runtime/src/spec.cpp",
                      OUT / "patched", PATCHED)
    # Binding for host SeqState inline lifecycle copied from patched header.
    hdr = (PATCHED / "runtime/src/runtime_internal.hpp").read_text()
    m = re.search(r"void open_prefix_view\(.*?\n    \}\n    void consume_prefix_view\(.*?\n    \}",
                  hdr, re.S)
    if not m:
        raise SystemExit("view methods not found")
    (OUT / "view_methods.inc").write_text(m.group(0) + "\n")
    (OUT / "patched" / "view_methods.inc").write_text(m.group(0) + "\n")
    json.dump({"f20_manifest": got, "base": base, "patched": pat,
               "view_methods_sha": sha(m.group(0).encode())},
              open(OUT / "binding.json", "w"), indent=2)
    print("extracted base+patched")


if __name__ == "__main__":
    main()
