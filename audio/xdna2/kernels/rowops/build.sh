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
mkdir -m 755 "$stage/work"
# The container's subordinate UID can write only below the private 0700 parent.
mkdir -m 733 "$stage/work/result" "$stage/work/result/rowops"
install -m 644 "$src"/{Makefile,design.py,tables.py,package.py,math.hpp,rowops.cc,test_abi.cc,test_rowops.cc} \
    "$src/../../include/rowops_abi.hpp" "$stage/work/"

nice -n 16 taskset -c "$cpu" podman run --rm --pull=never --network=none --cap-drop=all \
    --security-opt=no-new-privileges --pids-limit=96 --read-only --tmpfs /tmp:rw,exec,size=512M \
    --memory=4g -e HOME=/tmp -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -v "$stage/work:/work:rw,Z" -w /work "$image" \
    taskset -c "$cpu" bash -ec '
        umask 022
        mkdir /tmp/run
        cp Makefile *.py *.hpp *.cc /tmp/run/
        cd /tmp/run
        make -j1
        cp rowops/* /work/result/rowops/
        cp rowops.json SHA256SUMS /work/result/
    '
mkdir -- "$out"
cp -r -- "$stage/work/result/." "$out"
(cd "$out" && sha256sum --check --quiet SHA256SUMS)
