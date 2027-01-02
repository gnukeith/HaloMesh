#!/usr/bin/env bash
# C13 review harness: pinned inputs -> candidate + 10 single-behavior mutants.
# CPU core 0, one job, 800 MiB virtual, 16384 block file limit.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
P=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c13
C="$P/candidate"
B="$P/base"
FLAGS=(-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
INC=(-I"$C/runtime/src" -I"$C/runtime/include" -I"$C/include" -I"$C/transport/include" -I"$C/hip")
run() { (ulimit -f 16384; ulimit -v 819200; taskset -c 0 "$@"); }
mkdir -p build evidence mutants
run g++ "${FLAGS[@]}" -I"$B/runtime/src" -c diff/base_dist_tu.cpp -o build/base_dist_tu.o
run g++ "${FLAGS[@]}" "${INC[@]}" -c "$C/runtime/src/schedule.cpp" -o build/schedule_cand.o
run g++ "${FLAGS[@]}" "${INC[@]}" -c diff/c13_diff.cpp -o build/c13_diff_cand.o
run g++ build/c13_diff_cand.o build/schedule_cand.o build/base_dist_tu.o -o build/c13_diff_cand
if run ./build/c13_diff_cand >evidence/candidate.out 2>evidence/candidate.err; then
  echo "candidate: PASS" > evidence/candidate.status
else
  echo "candidate: FAIL" > evidence/candidate.status; tail -5 evidence/candidate.err; exit 1
fi
# Pinned permanent header test against candidate.
run g++ "${FLAGS[@]}" "${INC[@]}" "$C/runtime/tests/test_fabric_preflight.cpp" -o build/test_fabric_cand
run ./build/test_fabric_cand > evidence/test_fabric_preflight.out 2>evidence/test_fabric_preflight.err
echo "candidate pinned test_fabric_preflight: PASS" >> evidence/candidate.status

mk_fabric_mut() { # name python-replacement
  local n="$1" code="$2"
  rm -rf "mutants/$n"; mkdir -p "mutants/$n"
  python3 - "$C/runtime/src/fabric_preflight.hpp" "mutants/$n/fabric_preflight.hpp" "$code" <<'PY'
import sys
src, dst, code = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
exec(code)
open(dst, 'w').write(s)
PY
}
mk_fabric_mut F1_capbit_dropped '
old="kCapabilityDeadBlockElision | (kStage3Revision << kStage3Shift);"
new="(kStage3Revision << kStage3Shift);"
assert old in s; s=s.replace(old,new)'
mk_fabric_mut F2_mode_word_ignored '
old="return words[0] == kCmdReady && words[1] == expected_mode;"
new="(void)expected_mode; return words[0] == kCmdReady;"
assert old in s; s=s.replace(old,new)'
mk_fabric_mut F3_first_peer_only '
old="return peer_matches(first, bytes, expected_mode) &&\n           peer_matches(second, bytes, expected_mode);"
new="(void)second; return peer_matches(first, bytes, expected_mode);"
assert old in s; s=s.replace(old,new)'
mk_fabric_mut F4_capbit_moved '
old="constexpr uint32_t kCapabilityDeadBlockElision = 1u << 4;"
new="constexpr uint32_t kCapabilityDeadBlockElision = 1u << 5;"
assert old in s; s=s.replace(old,new)'

mk_dist_mut() { # name python-replacement
  local n="$1" code="$2"
  rm -rf "mutants/$n"; mkdir -p "mutants/$n"
  python3 - "$C/runtime/src/dist_index.hpp" "mutants/$n/dist_index.hpp" "$code" <<'PY'
import sys
src, dst, code = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
exec(code)
open(dst, 'w').write(s)
PY
}
mk_dist_mut D1_stamp_stride_wrong '
i = s.index("inline bool stamp_frame_status")
head, tail = s[:i], s[i:]
old="const size_t sw = stride_words(candidates);"
assert old in tail; tail=tail.replace(old, "(void)candidates; const size_t sw = stride_words(false);", 1)
s=head+tail'
mk_dist_mut D2_empty_status_dropped '
i = s.index("inline bool stamp_frame_status")
head, tail = s[:i], s[i:]
old="frame[0] = 0u;\n        return true;"
assert old in tail; tail=tail.replace(old, "(void)frame;\n        return true;", 1)
s=head+tail'
mk_dist_mut D3_block_pin_dropped '
old="return !len || blocks[std::min(kTopBlocks, n_blocks) - 1u] == (len - 1u) / 8u;"
assert old in s; s=s.replace(old, "return true;")'

mk_sched_mut() { # name mode(sched only|also header)
  local n="$1" code="$2"
  rm -rf "mutants/$n"; mkdir -p "mutants/$n"
  cp "$C/runtime/src/schedule.cpp" "mutants/$n/schedule.cpp"
  python3 - "mutants/$n/schedule.cpp" "$code" <<'PY'
import sys
p, code = sys.argv[1], sys.argv[2]
s = open(p).read()
exec(code)
open(p,'w').write(s)
PY
}
mk_sched_mut S1_inclusive_bounds '
old="if (hi > begin(kCompactIndexLayer, endpoints[i]) && lo < endpoints[i]) return false;"
new="if (hi >= begin(kCompactIndexLayer, endpoints[i]) && lo <= endpoints[i]) return false;"
assert old in s; s=s.replace(old,new)'
mk_sched_mut S2_candidate_cone '
old="bool YocoPlan::late_dead(unsigned row, unsigned count) const {"
i=s.index(old)
head,tail=s[:i],s[i:]
old2="begin(kCompactIndexLayer, endpoints[i])"
assert old2 in tail; tail=tail.replace(old2,"begin(kCandidateLayer, endpoints[i])",1)
s=head+tail'
mk_sched_mut S3_first_endpoint_only '
old="bool YocoPlan::late_dead(unsigned row, unsigned count) const {"
i=s.index(old)
head,tail=s[:i],s[i:]
old2="for (unsigned i = 0; i < size; ++i)"
assert old2 in tail; tail=tail.replace(old2,"for (unsigned i = 0; i < size && i < 1u; ++i)",1)
s=head+tail'
# S4: layer map drift (mutates shared header + schedule TU consistently)
rm -rf mutants/S4_layer_map_drift; mkdir -p mutants/S4_layer_map_drift
cp "$C/runtime/src/runtime_internal.hpp" mutants/S4_layer_map_drift/runtime_internal.hpp
cp "$C/runtime/src/schedule.cpp" mutants/S4_layer_map_drift/schedule.cpp
python3 - mutants/S4_layer_map_drift/runtime_internal.hpp <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
old="if (layer > kCandidateLayer && layer < first) first = layer;"
new="if (layer > kCandidateLayer && layer > 26 && layer < first) first = layer;"
assert old in s; s=s.replace(old,new); open(p,'w').write(s)
PY

: > evidence/mutants.log
mut_fail=0
for md in mutants/F*; do
  n=$(basename "$md")
  run g++ "${FLAGS[@]}" -I"$md" "${INC[@]}" -c diff/c13_diff.cpp -o build/c13_$n.o
  run g++ build/c13_$n.o build/schedule_cand.o build/base_dist_tu.o -o build/c13_$n
  if run ./build/c13_$n >/dev/null 2>build/$n.err; then
    echo "$n: SURVIVED (BAD)" >> evidence/mutants.log; mut_fail=1
  else
    echo "$n: KILLED: $(grep -m1 '^FAIL' build/$n.err || head -1 build/$n.err)" >> evidence/mutants.log
  fi
  if run g++ "${FLAGS[@]}" -I"$md" "${INC[@]}" "$C/runtime/tests/test_fabric_preflight.cpp" -o build/pt_$n 2>/dev/null; then
    if run ./build/pt_$n >/dev/null 2>build/pt_$n.err; then
      echo "  pinned test_fabric_preflight: SURVIVED (BAD)" >> evidence/mutants.log; mut_fail=1
    else
      echo "  pinned test_fabric_preflight: KILLED: $(grep -m1 'CHECK failed' build/pt_$n.err)" >> evidence/mutants.log
    fi
  fi
done
for md in mutants/D*; do
  n=$(basename "$md")
  run g++ "${FLAGS[@]}" -I"$md" "${INC[@]}" -c diff/c13_diff.cpp -o build/c13_$n.o
  run g++ build/c13_$n.o build/schedule_cand.o build/base_dist_tu.o -o build/c13_$n
  if run ./build/c13_$n >/dev/null 2>build/$n.err; then
    echo "$n: SURVIVED (BAD)" >> evidence/mutants.log; mut_fail=1
  else
    echo "$n: KILLED: $(grep -m1 '^FAIL' build/$n.err || head -1 build/$n.err)" >> evidence/mutants.log
  fi
done
for md in mutants/S1* mutants/S2* mutants/S3*; do
  n=$(basename "$md")
  run g++ "${FLAGS[@]}" "${INC[@]}" -c "$md/schedule.cpp" -o build/sched_$n.o
  run g++ build/c13_diff_cand.o build/sched_$n.o build/base_dist_tu.o -o build/c13_$n
  if run ./build/c13_$n >/dev/null 2>build/$n.err; then
    echo "$n: SURVIVED (BAD)" >> evidence/mutants.log; mut_fail=1
  else
    echo "$n: KILLED: $(grep -m1 '^FAIL' build/$n.err || head -1 build/$n.err)" >> evidence/mutants.log
  fi
done
md=mutants/S4_layer_map_drift; n=S4_layer_map_drift
if run g++ "${FLAGS[@]}" -I"$md" "${INC[@]}" -c diff/c13_diff.cpp -o build/c13_$n.o 2>build/$n.err; then
  run g++ "${FLAGS[@]}" -I"$md" "${INC[@]}" -c "$md/schedule.cpp" -o build/sched_$n.o
  run g++ build/c13_$n.o build/sched_$n.o build/base_dist_tu.o -o build/c13_$n
  if run ./build/c13_$n >/dev/null 2>build/$n.err; then
    echo "$n: SURVIVED (BAD)" >> evidence/mutants.log; mut_fail=1
  else
    echo "$n: KILLED: $(grep -m1 '^FAIL' build/$n.err || head -1 build/$n.err)" >> evidence/mutants.log
  fi
else
  echo "$n: KILLED (compile/static_assert): $(grep -m1 -E 'static assertion|error:' build/$n.err)" >> evidence/mutants.log
fi

cat evidence/mutants.log
sha256sum "$C/runtime/src/fabric_preflight.hpp" "$C/runtime/src/dist_index.hpp" \
  "$C/runtime/src/runtime_internal.hpp" "$C/runtime/src/schedule.cpp" \
  "$C/runtime/src/forward.cpp" "$C/runtime/tests/test_fabric_preflight.cpp" \
  diff/c13_diff.cpp diff/base_dist_tu.cpp > evidence/artifact.sha256
exit $mut_fail
