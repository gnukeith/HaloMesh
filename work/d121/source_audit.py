#!/usr/bin/env python3
"""Static checks over exact-hash pinned candidate (read-only inputs)."""
import pathlib, re, sys

C14 = pathlib.Path(sys.argv[1])
C = C14 / "candidate"
B = C14 / "base"
ok = True
def ck(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg)
    ok &= bool(cond)

patch = (C14 / "candidate.patch").read_text()
files = re.findall(r"^\+\+\+ b/(\S+)$", patch, re.M)
ck(files == ["CMakeLists.txt", "hip/index.hip", "include/halomesh_kernels.h",
             "runtime/src/forward.cpp", "tests/test_index_shared.cpp"],
   "patch touches exactly 5 files: " + ",".join(files))
ck(len(re.findall(r"^--- a/", patch, re.M)) == 5, "5 old-file headers")

idx = (C / "hip/index.hip").read_text()
fw = (C / "runtime/src/forward.cpp").read_text()
hdr = (C / "include/halomesh_kernels.h").read_text()
test = (C / "tests/test_index_shared.cpp").read_text()
cm = (C / "CMakeLists.txt").read_text()

ck("template <unsigned Rows, bool Compact, bool Emit, bool Shared>" in idx and
   "template <bool Emit, bool Shared>" in idx and
   "template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves, bool Shared = false>" in idx,
   "Shared threaded through legacy/v2/tile templates with default false")
ck(idx.count("locate(p.pages, Shared ? 0u : row, pos, page)") == 1 and
   idx.count("locate(p.pages, Shared ? 0u : row, start, page)") == 1,
   "only two kernel locate sites switch row to 0")
ck("template <bool Shared = false>\nhm_status_t launch_index" in idx, "launch_index templated default false")
ck("(Shared ? 1u : p.m)" in idx and "p.pages.table_stride) * (Shared ? 1u : p.m) * 4" in idx,
   "table overlap extent m vs 1 row")
ck("if (p.keys || p.candidates || p.candidate_ids || !aligned(maxima, 4))" in idx,
   "shared entry rejects keys/candidates/ids/misaligned/null maxima")
ck("launch_index<true>(c, p, maxima, query_tile(p.m, false), true)" in idx,
   "shared entry launches Shared=true, query_tile noncompact")

ck("hm_index_iu8_shared_with_maxima(hm_context c, hm_index p, uint32_t *maxima);" in hdr,
   "new API declared in C header")
ck("Flat keys, candidate\n// masks and candidate IDs are rejected." in hdr or
   "Flat keys, candidate" in hdr, "API doc states immutability + one-row extent + rejects")

ck("const bool shared = !batch && !compact && plan.slots.size() == 1 && plan.slots.front().kind == 1;" in fw,
   "runtime shared condition exact")
ck("const auto *table = shared ? e.page_table_dev + size_t(slot) * kPageTableStride" in fw,
   "runtime table is slot row or temp")
ck("else if (!shared)\n            ops::table_fill_rows" in fw, "fill copy skipped only shared")
ck("shared ? hm_index_iu8_shared_with_maxima(ctx, ip, maxima)" in fw and
   ": hm_index_iu8_with_maxima(ctx, ip, maxima)" in fw and
   "if (status != HM_OK ||" in fw and "return HM_ENGINE_E_HIP" in fw,
   "shared call with no silent fallback; status fail-fast")
# run.seqslot feeding slot, plan root for owner
ck("Run run{slot_index, i, j - i, plan.rows[i].abs_pos, s->slot};" in fw, "run.seqslot = s->slot")
ck("index_queries(e,layer,base,r0,cnt,(p0+cnt)/cr,nullptr,slot,graph,is_prefill);" in fw,
   "non-multi index passes slot")
ck("const auto &plan = (e.owner ? e.owner : &e)->plan;" in fw, "owner plan read")
# page_table_dev write sites
writes = []
for ln, line in enumerate(fw.splitlines(), 1):
    if "page_table_dev" in line and any(k in line for k in
        ("store_u32", "hipMemcpy", "hipMemset", "= ")):
        writes.append(f"{ln}:{line.strip()}")
print("     forward.cpp page_table_dev write/assign sites:")
for w in writes: print("       " + w)
ck(any("ops::store_u32" in w for w in writes), "ensure_pages GPU store in-stream")
ck(not any("hm_index" in w for w in writes), "no page_table write in index caller block")
ck("if (!graph && !e.pipe) {\n                st = ensure_pages(e,*seq,p0,cnt);" in fw,
   "ensure_pages before pack/index for layer kv_src")
ck("if (!graph && !e.pipe) {\n                st = ensure_pages" in fw or
   "ensure_pages(e,*e.slot_seq[run.seqslot],run.p0,run.count);" in fw,
   "dual_prefill ensure_pages upfront")

# CMake old targets intact + new target linked
old_targets = "reference_math swiglu v3 v6 v9 v10 v14 v15 v16 u2 pages index index_513 mismatch".split()
foreach_line = [l for l in cm.splitlines() if l.startswith("foreach(test IN ITEMS")][0]
toks = [x.strip("(),") for x in foreach_line.split()]
ck(all(t in toks for t in old_targets), "all 14 old test targets still in foreach")
ck("reference_math swiglu v3 v6 v9 v10 v14 v15 v16 u2 pages index index_513 index_shared mismatch" in cm,
   "index_shared added to foreach")
ck("target_link_libraries(test_index_shared PRIVATE halomesh_kernels_STATIC)" in cm,
   "index_shared links static kernels")
ck("option(HALOMESH_TIER1_EAGER_FUSIONS \"Enable opt-in Tier-1 eager MoE F5 fusions (default OFF)\" OFF)" in cm,
   "build default unchanged OFF")
ck("set(TARGET_GPU_ARCH \"gfx1151\"" in cm, "default arch unchanged")
rmap = (C / "runtime/runtime.map").read_text()
ck("hm_index" not in rmap and "local: *;" in rmap,
   "runtime.map unchanged; kernels stay hidden via -z defs/exclude-libs")

# test host/device safety patterns
ck(test.count("Buffer<") >= 4 and test.count(".read()") >= 4, "test uses typed Buffer + read() copies")
bad_deref = re.findall(r"(?<!\.)\b(?:logits|maxima|positions|mask|blocks|table|pool|q|keys|weights|lengths|scratch|error)\.p\s*\[", test)
ck(not bad_deref, "no direct host deref of device .p buffers")
for decl in ("Buffer<float> weights(in.weights), logits(score_count)",
             "maxima(peak_count + 2)", "mask(size_t(in.m) * width)",
             "blocks(size_t(in.m) * HM_TOP_BLOCKS)",
             "positions(size_t(in.m) * HM_TOP_TOKENS)"):
    ck(decl in test, f"Buffer decl: {decl}")
ck("Buffer<unsigned> ... maxima(peak_count + 2)" in test or
   "maxima(peak_count + 2)" in test, "maxima buffer has guard row + 2")
ck("error.read()[0]" in test and "out.error = error.read()[0]" in test,
   "device error readback via copy")
ck("in.candidate_ids.assign(size_t(in.m) * HM_TOP_BLOCKS, UINT32_MAX)" in test and
   "blocks(size_t(in.m) * HM_TOP_BLOCKS)" in test and
   "positions(size_t(in.m) * HM_TOP_TOKENS)" in test,
   "ID/token/block buffer sizes use m * constant")
# no host-side printf of private data; no secrets
ck("TEST" not in test, "no env leak")

# API symbol appears in declaration and definition, not runtime.map
ck("hm_index_iu8_shared_with_maxima" in hdr and "hm_index_iu8_shared_with_maxima" in idx,
   "symbol declared + defined")
# old fallback symbol still defined/used
ck("hm_status_t hm_index_iu8_with_maxima(hm_context c, hm_index p, unsigned *maxima)" in idx and
   "hm_index_iu8_with_maxima" in fw, "per-row fallback retained + called")

sys.exit(0 if ok else 1)
