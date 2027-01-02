#!/usr/bin/env python3
# Verify pinned y16 inputs and exact forward/reverse application of d166.patch.
from pathlib import Path
from hashlib import sha256
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PIN = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y16")
EXPECT = {
    "manifest.sha256": "f5fa3508e4e0adf921e03919ccaebe478432db94393268a4490575993b49c1db",
    "candidate.patch": "0a006bcc34e71ec1e141ff96fcd4ce4c1dff4c830ac2e42324cc8a146fcb6282",
    "base/runtime/src/dspine2.cpp": "6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab",
    "candidate/runtime/src/dspine2.cpp": "b4258035c1c0ad36772edf84c32331d3175b50c80098d16c2366fa5b98d8eb0f",
}

def sha(p: Path) -> str:
    h = sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

for rel, want in EXPECT.items():
    got = sha(PIN / rel)
    assert got == want, (rel, got, want)
print("pinned y16 key digests PASS:", len(EXPECT), "files", flush=True)

listed = 0
for line in (PIN / "manifest.sha256").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    assert sha(PIN / rel) == digest, rel
    listed += 1
assert listed == 253, listed
print("manifest.sha256 PASS:", listed, "entries", flush=True)

base = PIN / "base"
cand = PIN / "candidate"
bfiles = {str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()}
cfiles = {str(p.relative_to(cand)) for p in cand.rglob("*") if p.is_file()}
assert bfiles == cfiles and len(bfiles) == 126
changed = [rel for rel in sorted(bfiles) if sha(base / rel) != sha(cand / rel)]
assert changed == ["runtime/src/dspine2.cpp"], changed
print("trees: 126 files each; only runtime/src/dspine2.cpp changed", flush=True)

patch = HERE / "d166.patch"
patched = HERE / "runtime/src/dspine2.cpp"
want_patched = "0e3ab731c2068a2ded34a4f269112b2e18fb527aca2fae4786fd73b9cfbbfa66"
assert sha(patched) == want_patched, sha(patched)
with tempfile.TemporaryDirectory(dir=HERE) as d:
    root = Path(d)
    dst = root / "runtime/src/dspine2.cpp"
    dst.parent.mkdir(parents=True)
    shutil.copyfile(cand / "runtime/src/dspine2.cpp", dst)
    cmd = ["git", "apply", "--whitespace=error", str(patch)]
    subprocess.run(cmd[:3] + ["--check"] + cmd[3:], cwd=root, check=True)
    subprocess.run(cmd, cwd=root, check=True)
    assert sha(dst) == want_patched
    subprocess.run(cmd[:3] + ["-R", "--check"] + cmd[3:], cwd=root, check=True)
    subprocess.run(cmd[:3] + ["-R"] + cmd[3:], cwd=root, check=True)
    assert sha(dst) == EXPECT["candidate/runtime/src/dspine2.cpp"]
print("d166.patch forward/reverse exact PASS; patched dspine2", want_patched[:12])
