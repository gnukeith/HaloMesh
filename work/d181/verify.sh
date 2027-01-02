#!/usr/bin/env bash
# d181 manifest/tree/patch replay verification (read-only inputs; scratch under ./tmp)
set -euo pipefail
F16=${F16:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/f16}
WANT_MAN=9888746ae04d9b44c56be8a8544e933c2981927dfc8b8a2479bd6c21559385ef
WANT_PAT=94b6b58cd6e114ef263ad0231a43c2a1a822ec339b2a96747f827b638ae9f1d8
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
echo "manifest $(sha256sum "$F16/manifest.sha256" | awk '{print $1}') want $WANT_MAN"
echo "patch    $(sha256sum "$F16/candidate.patch" | awk '{print $1}') want $WANT_PAT"
python3 - "$F16" <<'PY'
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
man = {}
for line in (root/'manifest.sha256').read_text().splitlines():
    h, p = line.split('  ', 1)
    man[p] = h
bad, miss = [], []
for p, h in man.items():
    f = root/p
    if not f.exists(): miss.append(p); continue
    if hashlib.sha256(f.read_bytes()).hexdigest() != h: bad.append(p)
extra = []
for f in root.rglob('*'):
    if f.is_file():
        rel = str(f.relative_to(root))
        if rel not in ('manifest.sha256', 'candidate.patch', 'apply.log') and rel not in man:
            extra.append(rel)
base = sorted(p[5:] for p in man if p.startswith('base/'))
cand = sorted(p[10:] for p in man if p.startswith('candidate/'))
diff = [p for p in base if man['base/'+p] != man['candidate/'+p]]
print(f"entries={len(man)} bad={len(bad)} missing={len(miss)} extra={len(extra)} same_set={base==cand} diff={diff}")
assert len(man) == 253 and len(base) == 126 and man.get('candidate.patch') == '94b6b58cd6e114ef263ad0231a43c2a1a822ec339b2a96747f827b638ae9f1d8' and not bad and not miss and not extra and base == cand
assert diff == ['runtime/src/forward.cpp', 'runtime/src/spec.cpp']
# patch file line count / additions
patch = (root/'candidate.patch').read_text()
assert patch.count('\n+++ ') == 2 and patch.count('\n@@ ') == 2
PY
rm -rf tmp/replay && mkdir -p tmp/replay/runtime/src tmp/replay_rev/runtime/src
cp "$F16/base/runtime/src/spec.cpp" "$F16/base/runtime/src/forward.cpp" tmp/replay/runtime/src/
patch -s -p1 -d tmp/replay < "$F16/candidate.patch"
for f in spec.cpp forward.cpp; do
  a=$(sha256sum "tmp/replay/runtime/src/$f" | awk '{print $1}')
  b=$(sha256sum "$F16/candidate/runtime/src/$f" | awk '{print $1}')
  echo "replay $f applied=$a candidate=$b match=$([ "$a" = "$b" ] && echo yes || echo NO)"
  [ "$a" = "$b" ]
done
cp "$F16/candidate/runtime/src/spec.cpp" "$F16/candidate/runtime/src/forward.cpp" tmp/replay_rev/runtime/src/
patch -s -R -p1 -d tmp/replay_rev < "$F16/candidate.patch"
for f in spec.cpp forward.cpp; do
  a=$(sha256sum "tmp/replay_rev/runtime/src/$f" | awk '{print $1}')
  b=$(sha256sum "$F16/base/runtime/src/$f" | awk '{print $1}')
  echo "reverse $f rev=$a base=$b match=$([ "$a" = "$b" ] && echo yes || echo NO)"
  [ "$a" = "$b" ]
done
diff -u "$F16/base/runtime/src/spec.cpp" "$F16/candidate/runtime/src/spec.cpp" | sed -n '1,20p' || true
diff -u "$F16/base/runtime/src/forward.cpp" "$F16/candidate/runtime/src/forward.cpp" | sed -n '1,20p' || true
echo "VERIFY_OK"
