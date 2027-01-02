#!/usr/bin/env bash
# Link only this opt-in comparison executable against the two dedicated builds.
set -euo pipefail
if [[ $# != 1 || ! -d $1 ]]; then
    echo "usage: CXX=g++ bash armor/tools/build_tp3_rank.sh BUILD_ROOT" >&2
    exit 2
fi
root=$1
armor=$(cd "$(dirname "$0")/.." && pwd)
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fvisibility=hidden -mtune=znver5
       -fno-math-errno -fno-trapping-math -mavx512f -mavx512bw -mavx512vl -mavx512dq
       -mavx512bf16 -mfma -I"$armor/include" -I"$armor/src" -I"$armor/tools"
       -I"$armor/../kernels/transport/include")
if [[ ${SANITIZE:-0} == 1 ]]; then
    flags+=(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
fi
libs=("$root/armor/libhalomesh_armor_roce.a" "$root/armor/libhalomesh_armor_tp3.a"
      "$root/armor/libhalomesh_armor_static.a" "$root/transport/libhalomesh_transport.a"
      -libverbs -lcrypto -fopenmp -pthread)
"${CXX:-g++}" "${flags[@]}" "$armor/tools/tp3_rank.cpp" "${libs[@]}" \
    -Wl,--wrap=hm_rdma_allgather_bytes -o "$root/armor_tp3_rank"
if [[ ${HOST_TESTS:-0} == 1 ]]; then
    "${CXX:-g++}" "${flags[@]}" "$armor/tests/test_tp3_rank.cpp" "${libs[@]}" -o "$root/test_tp3_rank"
fi
