#!/usr/bin/env python3
"""Apply the mc13 per-chunk streaming change to a private copy of V's Engram
gather. Writes patched/engram_io.cpp and patched/engram_reader.hpp.
Usage: python3 make_patch.py <orig_dir> <patched_dir> <new_gather.inc>"""
import sys, pathlib

orig_dir, out_dir, inc_path = (pathlib.Path(a) for a in sys.argv[1:4])
out_dir.mkdir(parents=True, exist_ok=True)
new_text = inc_path.read_text()

# ---------------------------------------------------------------- reader hpp
h = (orig_dir / "engram_reader.hpp").read_text()

old_block = """    struct ProgBlock {
        uint64_t block;
        uint32_t req_begin;
        uint32_t req_end;
        uint32_t chunk_begin;
        uint32_t chunk_end;
        uint32_t earliest_chunk;
    };
"""
new_block = """    struct ProgBlock {
        uint64_t block;
        uint32_t req_begin;
        uint32_t req_end;
        uint32_t chunk_begin;
        uint32_t chunk_end;
        uint32_t earliest_chunk;
        uint32_t late_head;
    };
    /* A later chunk that references a block whose read is still outstanding.
     * The block is read once; this records the extra requests to scatter and
     * the extra chunk to unblock when that single read completes. */
    struct ProgLateRef {
        uint32_t chunk;
        uint32_t req_begin;
        uint32_t req_end;
        uint32_t next;
    };
"""
assert h.count(old_block) == 1, "ProgBlock anchor"
h = h.replace(old_block, new_block)

old_members = """    std::vector<uint32_t> prog_tmp_chunks;
    std::vector<uint32_t> prog_slot_block;
"""
new_members = """    std::vector<uint32_t> prog_tmp_chunks;
    std::vector<uint32_t> prog_slot_block;
    std::vector<uint32_t> prog_chunk_begin;
    std::vector<uint8_t> prog_block_done;
    std::vector<ProgLateRef> prog_late_refs;
    std::vector<uint64_t> prog_block_keys;
    std::vector<uint32_t> prog_block_vals;
    uint64_t prog_block_mask = 0;
"""
assert h.count(old_members) == 1, "member anchor"
h = h.replace(old_members, new_members)
(out_dir / "engram_reader.hpp").write_text(h)

# ------------------------------------------------------------------- io cpp
src = (orig_dir / "engram_io.cpp").read_text().split("\n")
start = next(i for i, l in enumerate(src)
             if l.startswith("hm_transport_status_t gather_8col_progressive_impl("))
end = next(i for i in range(start, len(src)) if src[i] == "}")
nxt = next(l for l in src[end + 1:] if l.strip())
assert nxt.startswith("}  // namespace"), nxt

new_lines = new_text.rstrip("\n").split("\n")
out = src[:start] + new_lines + src[end + 1:]
(out_dir / "engram_io.cpp").write_text("\n".join(out))
print("replaced lines %d..%d (%d -> %d)" % (start + 1, end + 1,
                                             end - start + 1, len(new_lines)))
