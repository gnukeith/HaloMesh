#!/usr/bin/env bash
# Dev PC only. Never bind a checkout or live model store.
set -euo pipefail
umask 077
image="ghcr.io/rocm/fastflowlm/aie-build@sha256:1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c"
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
out="${1:-$src/build_aot}"
cpu="${AIE_BUILD_CPU:?set AIE_BUILD_CPU to one dev CPU number}"
[[ $EUID != 0 && $cpu =~ ^[0-9]+$ && $# -le 1 ]] || {
    echo "Run rootless with one CPU and an optional new output directory" >&2
    exit 1
}
[[ ! -e $out && ! -L $out ]] || { echo "Output already exists: $out" >&2; exit 1; }

stage="$(mktemp -d "$src/.aot.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
mkdir -m 755 "$stage/work" "$stage/work/"{resident,bias,rowops}
# Parent creates output directories for cleanup after the subordinate UID exits.
mkdir -m 733 "$stage/work/result" "$stage/work/result/resident" "$stage/work/result/resident/abi" \
    "$stage/work/result/resident/abi/"{resident,bias,rowops}
install -m 644 "$src"/../{build_aot.py,iron_bf16_gemm_design.py,gemm_bf16_arg_spec.hpp,gemm_bf16_mac_elem_64.cc} "$stage/work/"
install -m 644 "$src"/../bias/{design.py,bias_abi.hpp} "$stage/work/bias/"
install -m 644 "$src"/../rowops/{design.py,math.hpp,rowops.cc,tables.py,test_rowops.cc} \
    "$src"/../../include/rowops_abi.hpp "$stage/work/rowops/"
install -m 644 "$src"/{Makefile,resident.cc,resident_abi.hpp,topology.py,package.py,test_resident.cc} "$stage/work/resident/"

nice -n 16 taskset -c "$cpu" podman run --rm --pull=never --network=none --cap-drop=all \
    --security-opt=no-new-privileges --pids-limit=96 --read-only --tmpfs /tmp:rw,exec,size=512M \
    --memory=4g -e HOME=/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -v "$stage/work:/work:rw,Z" -w /work "$image" \
    taskset -c "$cpu" bash -ec '
        umask 022
        mkdir -p /tmp/run/{resident,bias,rowops}
        cp *.py *.hpp *.cc /tmp/run/
        for folder in resident bias rowops; do cp "$folder"/* /tmp/run/"$folder"/; done
        cd /tmp/run/resident
        make -j1
        cp build_aot/{resident.json,SHA256SUMS} /work/result/
        cd build_aot/resident
        cp *.xclbin *.switches *.bf16 *.f32 /work/result/resident/
        cp abi/*.hpp /work/result/resident/abi/
        for folder in resident bias rowops; do cp abi/"$folder"/*.hpp /work/result/resident/abi/"$folder"/; done
    '
mkdir -- "$out"
cp -r -- "$stage/work/result/." "$out"
(cd "$out" && sha256sum --check --quiet SHA256SUMS)
