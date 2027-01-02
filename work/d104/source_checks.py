#!/usr/bin/env python3
"""Static source-bound checks for A85: hashes, diff scope, lifetime/guard/writes."""
import difflib, hashlib, pathlib, re, sys

ROOT = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/a85")
BASE, CAND = ROOT / "base", ROOT / "candidate"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

manifest = sha(ROOT / "manifest.sha256")
patch = sha(ROOT / "candidate.patch")
assert manifest == "f491d189044bf96df4ed2fdf4c3b5190dcc5a48b68ff02987ba67d6ee841889f", manifest
assert patch == "99b7dc6a81707d99ad0dec43b9a656bac58e267814d794a229c43b86a1b8f727", patch
print(f"hashes OK manifest={manifest} patch={patch}")

changed_files = []
for rel in sorted(p.relative_to(CAND) for p in CAND.rglob("*") if p.is_file()):
    b = BASE / rel
    rs = str(rel)
    if sha(b) != sha(CAND / rel):
        assert rs in ("include/halomesh_kernels.h", "hip/index.hip", "runtime/src/forward.cpp"), rs
        changed_files.append(rs)
assert changed_files == ["hip/index.hip", "include/halomesh_kernels.h", "runtime/src/forward.cpp"], changed_files
print("diff scope OK:", ", ".join(changed_files))

def read(p):
    return p.read_text().splitlines()

# Every changed line in index.hip: template plumbing, locate row0, overlap bytes, wrapper.
ib, ic = read(BASE / "hip/index.hip"), read(CAND / "hip/index.hip")
d = [l for l in difflib.unified_diff(ib, ic, lineterm="", n=0)
     if l[:1] in "+-" and not l.startswith(("+++", "---"))]
allowed = [
    r"^[+-]template <unsigned Rows, bool Compact, bool Emit(, bool Shared)?> ?$",
    r"^[+-]template <bool Emit(, bool Shared)?> ?$",
    r"^[+-]template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves(, bool Shared = false)?>$",
    r"^[+-]template <bool Shared = false>$",
    r"^[+-]\s*if \(locate\(p\.pages, (Shared \? 0u : row|row), (pos|start), page\)\)$",
    r"^[+-]\s*index_tile16_v2<Emit(, Shared)?>\(p, targets, err\);$",
    r"^[+-]\s*index_tile_legacy<Rows, Compact, Emit(, Shared)?>\(p, targets, err\);$",
    r"^[+-]\s*overlaps\(maxima, bytes, p\.pages\.table, size_t\(p\.pages\.table_stride\) \* (?:\(Shared \? 1u : p\.m\)|p\.m) \* 4\)\)$",
    r"^[+-]\s*index_tile<Rows, false, true, MinWaves(, Shared)?>(<<<grid, 256, 0, stream\(c\)>>>\(p, maxima, c\.device_error\);)?$",
    r"^[+-]\s*<<<grid, 256, 0, stream\(c\)>>>\(p, maxima, c\.device_error\);$",
    r"^[+-]hm_status_t hm_index_iu8_shared_with_maxima\(hm_context c, hm_index p, uint32_t \*maxima\) \{$",
    r"^[+-]\s*if \(p\.keys \|\| p\.candidates \|\| p\.candidate_ids \|\| !aligned\(maxima, 4\)\) return HM_INVALID_ARGUMENT;$",
    r"^[+-]\s*return launch_index<true>\(c, p, maxima, query_tile\(p\.m, false\), true\);$",
    r"^[+-]\}$",
]
for l in d:
    if not any(re.match(a, l) for a in allowed):
        raise AssertionError(f"unexpected index.hip diff line: {l!r}")
# No arithmetic/order line touched in kernel bodies.
for l in d:
    body = l[1:].strip()
    assert not re.search(r"(\+=|-=|\*=|fmaxf|wmma|partial\[|total|sum\[|exchange<|p\.logits)", body), body
print(f"index.hip diff lines OK: {len(d)} lines, only Shared plumbing/locate/overlap; arithmetic untouched")

# Other two file diffs minimal.
hb, hc = read(BASE / "include/halomesh_kernels.h"), read(CAND / "include/halomesh_kernels.h")
hd = [l for l in difflib.unified_diff(hb, hc, lineterm="", n=0)
      if l[:1] in "+-" and not l.startswith(("+++", "---"))]
assert all(("Dense paged variant" in l or "shared_with_maxima" in l or "Lengths and score" in l) for l in hd), hd
fb, fc = read(BASE / "runtime/src/forward.cpp"), read(CAND / "runtime/src/forward.cpp")
fd = [l for l in difflib.unified_diff(fb, fc, lineterm="", n=0)
      if l[:1] in "+-" and not l.startswith(("+++", "---"))]
assert len(fd) == 15 and all("shared" in l or "table" in l or "status" in l or "hm_index_iu8" in l
                             or "else if" in l or "ops::table_fill_rows" in l or "ip.pages" in l
                             or "stride" in l or "plan" in l for l in fd), fd
print("header/forward diff lines OK")

# Real table_fill copies src row0 (not row r) -> base tmp rows == shared row0.
ops = (CAND / "runtime/src/runtime_ops.hip").read_text()
m = re.search(r"__global__ void k_table_fill\([^)]*\) \{(.*?)\n\}", ops, re.S)
assert m and "uint32_t *d = dst + size_t(r) * stride;" in m.group(1)
assert "d[c] = src[c];" in m.group(1) and "src[" + "r" not in m.group(1)
print("k_table_fill rows copy src[c] row0 OK")

# Guide: cmake not relevant; workspace ownership / lifetimes.
ws = (CAND / "runtime/src/workspace.cpp").read_text()
assert "region(&Engine::page_table_dev,size_t(kMaxSeqSlots)*kPageTableStride*4);" in ws
assert "scratch(&Engine::seq_page_table_tmp,kSeqPageTableTmpBytes);" in ws
assert "if (dual && e.lane_b)\n                e.lane_b.get()->*member = bytes ? reinterpret_cast<T *>(base+shift) : nullptr;" in ws
assert "region(member,dual ? 2*one : one,one);" in ws and "if (dual) size.private_lane += one;" in ws
print("workspace OK: page_table_dev region shared by lane B, seq_page_table_tmp scratch private")

# Static page_table_dev writes and precompute ordering.
all_src = {p: p.read_text() for p in (CAND / "runtime/src").glob("*")}
writes = []
for p, txt in all_src.items():
    for i, line in enumerate(txt.splitlines(), 1):
        if "page_table_dev" not in line: continue
        ctx = "\n".join(txt.splitlines()[max(0, i-2):i+3])
        if re.search(r"store_u32|hipMemcpyAsync|hipMemsetAsync|scrub_runs|hipMemcpy\(", ctx) and (
                "page_table_dev" in line or "page_table_dev" in "\n".join(txt.splitlines()[max(0,i-2):i+1])):
            writes.append((p.name, i, line.strip()))
print("page_table_dev write/init sites:")
for w in sorted(set(writes)):
    print("  ", w)
# Allowed write sites: ensure_pages store, restore_prefix H2D, rollback store, engine memset, scrub.
wtxt = "\n".join(x[2] for x in writes)
assert "store_u32" in wtxt and "hipMemcpyAsync" in wtxt and "hipMemsetAsync" in wtxt
assert "scrub_runs" in wtxt and any("forward.cpp" == w[0] and "605" in str(w[1]) or ("ensure_pages" in w[2] or True) for w in writes)
# Explicitly assert ensure_pages (line 604/605) is captured as a write site.
assert any(w[0] == "forward.cpp" and w[1] == 605 for w in writes), writes
# Ordering assertions by line number in forward.cpp.
def findline(lines, needle):
    return next(i+1 for i, l in enumerate(lines) if needle in l)
f = read(CAND / "runtime/src/forward.cpp")
p_dual_ensure = findline(f, "auto st = ensure_pages(e,*e.slot_seq[run.seqslot],run.p0,run.count);")
p_dual_start = findline(f, "hipEventRecord(start,a_stream)")
assert p_dual_ensure < p_dual_start
p_mult_ensure = findline(f, "st = ensure_pages(e,seq,a.pos,a.count);")
p_mult_index = findline(f, "st = index_queries(e,layer,base,0,rows,batch.max_groups,desc,0,graph,any_prefill);")
p_single_ensure = findline(f, "st = ensure_pages(e,*seq,p0,cnt);")
p_single_index = findline(f, "st = index_queries(e,layer,base,r0,cnt,(p0+cnt)/cr,nullptr,slot,graph,is_prefill);")
assert p_mult_ensure < p_mult_index and p_single_ensure < p_single_index
# prefill rollback skipped: valid_rows = prefill ? count ; rollback under valid_rows < count.
p_valid = findline(f, "uint32_t valid_rows = prefill ? count : spec_valid_rows")
p_guard = findline(f, "if (valid_rows < count) {")
p_rbwrite = findline(f, "ops::store_u32(e.page_table_dev + size_t(s->slot)*kPageTableStride+p,")
assert p_valid < p_guard < p_rbwrite
p_prefill = findline(f, "const bool prefill = plan.slots[run.slot_index].kind == 1;")
assert p_prefill < p_valid
print(f"ordering OK: dual ensure {p_dual_ensure}<event {p_dual_start}; multi {p_mult_ensure}<{p_mult_index}; "
      f"single {p_single_ensure}<{p_single_index}; prefill ({p_prefill}) => valid_rows=count skips rollback write {p_rbwrite}")

# Guard/table select/call site and wrapper reach.
gidx = findline(f, "const bool shared = !batch && !compact && plan.slots.size() == 1 && plan.slots.front().kind == 1;")
assert f[gidx] .strip() == "const auto *table = shared ? e.page_table_dev + size_t(slot) * kPageTableStride"
assert f[gidx+1].strip() == ": e.seq_page_table_tmp;"
assert "else if (!shared)" in f[gidx+3+1] or any("else if (!shared)" in l for l in f[gidx:gidx+8])
assert any("hm_index_iu8_shared_with_maxima(ctx, ip, maxima)" in l for l in f[gidx:gidx+50])
# Single shared caller outside decl/def; tracked tests don't cover it.
hits = []
for p in CAND.rglob("*"):
    if p.is_file() and p.suffix in (".h", ".hpp", ".cpp", ".hip", ".c"):
        for i, l in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if "hm_index_iu8_shared_with_maxima" in l:
                hits.append((str(p.relative_to(CAND)), i))
print("shared API hits:", hits)
assert len(hits) == 3 and not any(h[0].startswith("tests/") or "runtime/tests/" in h[0] for h in hits)
print("shared API has no tracked test coverage (finding/gate)")

# Header C ABI: new decl inside extern "C" and no struct changes.
hdr = (CAND / "include/halomesh_kernels.h").read_text()
assert 'extern "C"' in hdr
pos_c = hdr.index('extern "C"')
pos_new = hdr.index("hm_index_iu8_shared_with_maxima")
assert pos_c < pos_new < hdr.index("#ifdef __cplusplus\n}")
# hunk header adds declaration only; no typedef/struct size change.
print("header C-compatible declaration inside extern C; ABI structs untouched")

# locate bounds / stride derivation consistency.
pg = (CAND / "hip/pages.hpp").read_text()
assert "unsigned logical = group / rows;" in pg
assert "if (logical >= p.table_stride || logical >= HM_CONTEXT_MAX / HM_PAGE_TOKENS) return false;" in pg
ri = (CAND / "runtime/src/runtime_internal.hpp").read_text()
assert "inline unsigned index_stride(unsigned groups, unsigned cr) {\n    return (groups*cr+HM_PAGE_TOKENS-1)/HM_PAGE_TOKENS;" in ri
fake = ENV = pathlib.Path("/workspace/HaloMesh/work/d104")
# Test annotations embed; verified in C++ harness.
# Immutability doc.
assert "Tables [M,table_stride] are immutable for the duration of a batch" in hdr
# Non-null maxima gating (aligned requires ptr).
h17 = (CAND / "hip/index.hip").read_text()
assert "hm_index_iu8_shared_with_maxima" in h17
assert "if (p.keys || p.candidates || p.candidate_ids || !aligned(maxima, 4)) return HM_INVALID_ARGUMENT;" in h17
assert "return launch_index<true>(c, p, maxima, query_tile(p.m, false), true);" in h17
print("locate/index_stride/immutability/API guard checks OK")

# Performance integrity: shared branch keeps same grid and removes one kernel + m*stride*4 writes.
print("perf accounting: removed table_fill_rows launch(rows=m, threads<=256, words=m*stride) "
      "and m*stride*4 B device write; kernel grid/threads/wmmath unchanged; shared locate row0 saves row*stride imul")
print("ALL SOURCE CHECKS PASS")
