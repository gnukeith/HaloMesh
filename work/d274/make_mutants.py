#!/usr/bin/env python3
"""Generate two negative-control mutants of the D274 retirement index."""
from pathlib import Path
base = Path("d274")
for name in ("mut_stage", "mut_row"):
    d = Path(name)
    d.mkdir(exist_ok=True)
    for f in ("engram_io.cpp", "engram_reader.hpp", "halomesh_transport.h"):
        (d / f).write_text((base / f).read_text())
s = (base / "engram_io.cpp").read_text()
old_stage = """                        if (old_owner != UINT32_MAX) {
                            if (old_owner < r->prog_retire_stage.size() &&
                                r->prog_retire_stage[old_owner] == slot) {
                                r->prog_retire_stage[old_owner] = UINT32_MAX;
                            }
                            r->prog_stage_owner[slot] = UINT32_MAX;
                        }"""
new_stage = """                        if (old_owner != UINT32_MAX) {
                            r->prog_stage_owner[slot] = UINT32_MAX;
                        }"""
assert old_stage in s
(Path("mut_stage") / "engram_io.cpp").write_text(s.replace(old_stage, new_stage, 1))
old_row = "                                    sink.payload(r->prog_retire_rows[off]),"
new_row = """                                    sink.payload(r->prog_retire_rows[off] == 0u
                                                     ? 1u
                                                     : r->prog_retire_rows[off] - 1u),"""
assert old_row in s
(Path("mut_row") / "engram_io.cpp").write_text(s.replace(old_row, new_row, 1))
print("wrote mut_stage mut_row")
