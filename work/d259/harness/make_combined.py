#!/usr/bin/env python3
"""Generate a combined translation unit: harness template with HM_ARM_SOURCE
inlined as the primary source text. Keeps pinned inputs unmodified."""
import sys
from pathlib import Path

harness = Path(sys.argv[1]).read_text()
source = Path(sys.argv[2]).read_text()
out = Path(sys.argv[3])
needle = "#include HM_ARM_SOURCE"
if needle not in harness:
    raise SystemExit("missing include placeholder")
out.write_text(harness.replace(needle, source, 1))
