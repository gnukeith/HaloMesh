#!/usr/bin/env python3
"""Extract exact q05 production lines into host-testable inc (no HIP code)."""
import sys, pathlib

src_dir = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
lin = (src_dir / "hip/linear.hip").read_text()


def between(text, a, b):
    i = text.index(a)
    j = text.index(b, i)
    return text[i:j]


scratch = between(lin, "size_t hm_moe_grouped_scratch_bytes", "\nnamespace {")
weights = between(lin, "template <unsigned Rows, unsigned Lanes = 4> struct Tile {",
                  "// The two WMMA halves share one activation scale")
sched = between(lin, "constexpr unsigned grouped_chain = 2;",
                "__global__ void grouped_quant")
tiles = between(lin, "using bench::Panel;", "} // namespace\n\nstatic hm_status_t launch_grouped")
# strip sched from tiles? tiles starts after quant, good.

def tr(s, fetch=False):
    s = s.replace('asm volatile("" : "+v"(t));', '(void)t;')
    s = s.replace("s.mid[i + lane] = ", "(trace_mid(i + lane), s.mid[i + lane]) = ")
    s = s.replace("s.mid[i + lane + 16] = ",
                  "(trace_mid(i + lane + 16), s.mid[i + lane + 16]) = ")
    s = s.replace("s.mid_scale[i / 32] = ",
                  "(trace_mid_scale(i / 32), s.mid_scale[i / 32]) = ")
    if fetch:
        anchor = "size_t i = (size_t(c) * blocks + b) * (EightBit ? 2 : 1) + pos.half;"
        assert anchor in s
        s = s.replace(anchor, anchor + "\n    ++g_fetches;")
    return s


text = ("// AUTO-EXTRACTED from hip/linear.hip -- edit extract.py, not this file\n"
        + scratch + "\n" + tr(weights, True) + "\n" + tr(sched) + "\n" + tr(tiles) + "\n")
out.write_text(text)
print(f"extracted {out}: {len(text)} bytes")
