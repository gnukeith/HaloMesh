# Dev-PC AOT XCLBIN build recipe for HaloMesh Pure Native BF16 (mac_elem_64) AIE2p kernels.
#
# Intended to run ONLY inside the pinned FastFlowLM v1.0.17 build container:
#   ghcr.io/rocm/fastflowlm/aie-build@sha256:1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c
# Never run on compute nodes. Zero Chess license required (Peano only).

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c

MLIR_AIE_INSTALL_DIR ?= /opt/mlir-aie/install
PEANO_INSTALL_DIR ?= /opt/peano/llvm-aie
PEANO_CXX := $(PEANO_INSTALL_DIR)/bin/clang++
PYTHON ?= /opt/mlir-aie/ironenv/bin/python3
AIECC ?= $(MLIR_AIE_INSTALL_DIR)/bin/aiecc.py

OUT_DIR ?= build_aot
BUCKETS ?= 1 2 4 8 16 35
ENC_COLS ?= 8
DEC_COLS ?= 4

PEANO_FLAGS := \
	-std=c++20 -O2 -DNDEBUG \
	--target=aie2p-none-unknown-elf \
	-I$(MLIR_AIE_INSTALL_DIR)/include \
	-Wall -Wextra -Werror

AIECC_FLAGS := \
	--aie-generate-xclbin \
	--aie-generate-npu-insts \
	--no-compile-host \
	--no-xchesscc \
	--no-xbridge \
	--peano $(PEANO_INSTALL_DIR)

.PHONY: all verify-toolchain kernel mlir xclbins manifest clean

all: verify-toolchain kernel mlir xclbins manifest

verify-toolchain:
	@test -x "$(PEANO_CXX)" || { echo "Missing Peano compiler at $(PEANO_CXX)" >&2; exit 1; }
	@test -x "$(AIECC)" || { echo "Missing aiecc.py at $(AIECC)" >&2; exit 1; }
	@command -v xclbinutil >/dev/null 2>&1 || { echo "Missing xclbinutil (XRT 2.25.0)" >&2; exit 1; }
	@got="$$("$(PEANO_CXX)" --version 2>&1 | sed -nE 's#.*github\.com/Xilinx/llvm-aie ([0-9a-f]+).*#\1#p' | head -n 1)"; \
	if [[ "$$got" != a36c62b9* ]]; then \
		echo "Peano commit mismatch: got '$${got:-unknown}', expected a36c62b9" >&2; exit 1; \
	fi

$(OUT_DIR):
	mkdir -p $(OUT_DIR)/obj $(OUT_DIR)/mlir $(OUT_DIR)/xclbins

kernel: $(OUT_DIR)
	"$(PEANO_CXX)" $(PEANO_FLAGS) -c gemm_bf16_mac_elem_64.cc -o $(OUT_DIR)/obj/gemm_bf16_mac_elem_64.o

mlir: $(OUT_DIR)
	@for b in $(BUCKETS); do \
		"$(PYTHON)" iron_bf16_gemm_design.py \
			--mode encoder --bucket-s "$$b" --cols $(ENC_COLS) --k-dim 768 \
			--kernel-obj "$(abspath $(OUT_DIR)/obj/gemm_bf16_mac_elem_64.o)" \
			--output "$(OUT_DIR)/mlir/enc_$${b}s.mlir"; \
	done
	"$(PYTHON)" iron_bf16_gemm_design.py \
		--mode dec_one --bucket-s 4 --cols $(DEC_COLS) --k-dim 1024 \
		--kernel-obj "$(abspath $(OUT_DIR)/obj/gemm_bf16_mac_elem_64.o)" \
		--output "$(OUT_DIR)/mlir/dec_one.mlir"

xclbins: kernel mlir
	@for b in $(BUCKETS); do \
		"$(AIECC)" $(AIECC_FLAGS) \
			--xclbin-name="$(OUT_DIR)/xclbins/enc_$${b}s.xclbin" \
			--npu-insts-name="$(OUT_DIR)/xclbins/enc_$${b}s.switches" \
			"$(OUT_DIR)/mlir/enc_$${b}s.mlir"; \
	done
	"$(AIECC)" $(AIECC_FLAGS) \
		--xclbin-name="$(OUT_DIR)/xclbins/dec_one.xclbin" \
		--npu-insts-name="$(OUT_DIR)/xclbins/dec_one.switches" \
		"$(OUT_DIR)/mlir/dec_one.mlir"

manifest: xclbins
	"$(PYTHON)" -c ' \
import hashlib, json, pathlib; \
out = pathlib.Path("$(OUT_DIR)"); \
h = lambda p: hashlib.sha256((out / p).read_bytes()).hexdigest(); \
buckets = []; \
for b in [1, 2, 4, 8, 16, 35]: \
    xp = f"xclbins/enc_{b}s.xclbin"; sp = f"xclbins/enc_{b}s.switches"; \
    buckets.append({"duration_s": b, "xclbin": {"path": xp, "sha256": h(xp)}, "switches": {"path": sp, "sha256": h(sp)}}); \
m = { \
    "fastflowlm_version": "1.0.17", \
    "fastflowlm_commit": "4ea2b6c71d697e6b8514b27a2c655684e220766f", \
    "fastflowlm_license": "MIT", \
    "aie_build_image": "ghcr.io/rocm/fastflowlm/aie-build@sha256:1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c", \
    "xrt_version": "2.25.0", \
    "mlir_aie_commit": "4143812c93bf205250a9b762fb09147410e87558", \
    "peano_version": "22.0.0.2026090201+a36c62b9", \
    "precision": "bf16_mac_elem_64", \
    "buckets": buckets, \
    "dec_one": { \
        "xclbin": {"path": "xclbins/dec_one.xclbin", "sha256": h("xclbins/dec_one.xclbin")}, \
        "switches": {"path": "xclbins/dec_one.switches", "sha256": h("xclbins/dec_one.switches")}, \
    }, \
}; \
(out / "manifest.json").write_text(json.dumps(m, indent=2) + "\n") \
'

clean:
	rm -rf $(OUT_DIR)
