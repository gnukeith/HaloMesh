#!/usr/bin/env python3
"""Derive the up-front-validation and negative-control arms from local copies.
Pinned inputs are never edited; all outputs stay under work/d217."""
from pathlib import Path

base = Path("patched")
up = Path("upfront")
mut = Path("mutant")
for d in (up, mut):
    d.mkdir(exist_ok=True)
    for name in ("engram_io.cpp", "engram_reader.hpp", "halomesh_transport.h"):
        (d / name).write_text((base / name).read_text())

s = (base / "engram_io.cpp").read_text()
anchor = """        const uint64_t block_div =
            static_cast<uint64_t>(HM_ENGRAM_COLS_PER_RANK) * run_chunk;

        if (r == nullptr) {"""
insert = """        const uint64_t block_div =
            static_cast<uint64_t>(HM_ENGRAM_COLS_PER_RANK) * run_chunk;

        /* Up-front validation option: check every row id before any read,
         * callback, sink write or cache lookup. Matches original BAD_LAYOUT
         * zero-read/zero-callback behavior at the cost of one contiguous pass. */
        if (r != nullptr) {
            for (uint32_t idx = 0; idx < total; ++idx) {
                if (local_rows[idx] >= r->row_limit()) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
            }
        }

        if (r == nullptr) {"""
assert anchor in s
(up / "engram_io.cpp").write_text(s.replace(anchor, insert, 1))

old = "page + (req.row % HM_ENGRAM_ROWS_PER_BLOCK) * HM_ENGRAM_ROW_SLOT_BYTES;"
new = "page + ((req.row + 1u) % HM_ENGRAM_ROWS_PER_BLOCK) * HM_ENGRAM_ROW_SLOT_BYTES;"
assert old in s
( mut / "engram_io.cpp").write_text(s.replace(old, new, 1))
