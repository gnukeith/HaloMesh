#!/usr/bin/env bash
# Reproducible dev-PC launcher for AOT XCLBIN generation inside the pinned
# FastFlowLM v1.0.17 build container. Does NOT pull or install images implicitly
# unless already present locally (or explicitly pulled by the operator).
set -euo pipefail

PINNED_IMAGE="ghcr.io/rocm/fastflowlm/aie-build@sha256:1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c"
RUNTIME="${CONTAINER_RUNTIME:-podman}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build_aot}"

if ! command -v "${RUNTIME}" >/dev/null 2>&1; then
    echo "Container runtime '${RUNTIME}' not found" >&2
    exit 1
fi

if ! "${RUNTIME}" image exists "${PINNED_IMAGE}"; then
    echo "Pinned image not present locally: ${PINNED_IMAGE}" >&2
    echo "Pull it explicitly on the dev PC before running this recipe." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
USER_ARGS=(--user "$(id -u):$(id -g)")
if [[ "$(basename -- "${RUNTIME}")" == "podman" ]]; then
    USER_ARGS=(--userns=keep-id)
fi

exec "${RUNTIME}" run --rm \
    --network=none \
    "${USER_ARGS[@]}" \
    -v "${SCRIPT_DIR}:/workspace/kernels:ro,z" \
    -v "${OUT_DIR}:/workspace/out:rw,z" \
    -w /workspace/kernels \
    "${PINNED_IMAGE}" \
    make -j1 OUT_DIR=/workspace/out all
