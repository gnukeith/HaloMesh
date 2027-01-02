#!/usr/bin/env python3
"""Generate D216 negative controls from the final candidate source."""
import pathlib, shutil

here = pathlib.Path(__file__).resolve().parent
src_dir = here / "combined" / "src"
src = (src_dir / "engram_io.cpp").read_text()
header = (src_dir / "engram_reader.hpp").read_text()
transport = (src_dir / "halomesh_transport.h").read_text()

# 1. Stale staging-slot control: retain the slot index and read staging
#    directly on a hit instead of owning a copy.
start = src.index("void prog_retain_put(")
end = src.index("hm_transport_status_t gather_8col_progressive_impl(", start)
stale_put = """void prog_retain_put(
    hm_engram_reader_t *r,
    uint32_t block_idx,
    const uint8_t *page) {
    if (r->prog_retain_cap == 0) {
        return;
    }
    if (r->prog_block_retain.size() <= block_idx) {
        r->prog_block_retain.resize(
            static_cast<size_t>(block_idx) + 1u, UINT32_MAX);
    }
    r->prog_block_retain[block_idx] = static_cast<uint32_t>(
        (page - r->staging) / HM_ENGRAM_BLOCK_BYTES);
}

"""
stale = src[:start] + stale_put + src[end:]
needle = "r->prog_retain_pages.data() +"
assert stale.count(needle) == 1, stale.count(needle)
stale = stale.replace(
    "r->prog_retain_pages.data() +\n"
    "                            static_cast<size_t>(retain_slot) *\n"
    "                                HM_ENGRAM_BLOCK_BYTES",
    "r->staging +\n"
    "                            static_cast<size_t>(retain_slot) *\n"
    "                                HM_ENGRAM_BLOCK_BYTES",
    1,
)

# 2. Eviction invalidation control: overwrite a cache slot without clearing
#    the previous owner's retain_slot.
evict_needle = "            r->prog_block_retain[old_block] = UINT32_MAX;\n"
assert src.count(evict_needle) == 1
evict = src.replace(evict_needle, "            (void)old_block;\n", 1)

for name, text in (("stale_stage", stale), ("evict_stale", evict)):
    d = here / "mutants" / name / "src"
    d.mkdir(parents=True, exist_ok=True)
    (d / "engram_io.cpp").write_text(text)
    (d / "engram_reader.hpp").write_text(header)
    (d / "halomesh_transport.h").write_text(transport)
    print("wrote", name)
