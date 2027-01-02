#!/bin/bash
set -u
L=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
P=$L/pinned/q06
A=$L/compare-v1/q06
echo "== pin manifest sha =="
sha256sum $P/manifest.sha256
echo "== candidate.patch sha =="
sha256sum $P/candidate.patch
echo "== manifest entries =="
(cd $P && sha256sum -c manifest.sha256 | awk '{print $NF}' | sort | uniq -c)
echo "entries_present: $(grep -c '  base/' $P/manifest.sha256) base, $(grep -c '  candidate/' $P/manifest.sha256) candidate"
echo "== apply candidate.patch to base =="
T=$(mktemp -d); cp -r $P/base/. $T/; (cd $T && patch -p1 < $P/candidate.patch >/dev/null)
if diff -rq $T $P/candidate >/dev/null; then echo "patch(base)==candidate: OK"; else echo "patch(base)!=candidate: FAIL"; fi
rm -rf $T
echo "== author compare-v1/q06 manifest =="
(cd $A && sha256sum -c manifest.sha256)
echo "== q05->q06 patch vs pinned diff (author q06.patch on q05 candidate) =="
T=$(mktemp -d); cp -r $L/pinned/q05/candidate/. $T/; (cd $T && patch -p1 < $A/q06.patch >/dev/null)
if diff -rq $T $P/candidate >/dev/null; then echo "q05cand+q06.patch==pinned q06 candidate: OK"; else echo "differs"; diff -rq $T $P/candidate; fi
rm -rf $T
echo "== q05 base sha == q06 base =="
diff -rq $L/pinned/q05/base $P/base && echo "base identical: OK"
