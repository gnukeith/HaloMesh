# Dev only. Run in a fresh directory inside the pinned rootless build image.
.NOTPARALLEL:
.PHONY: all
WARN := -std=c++20 -Wall -Wextra -Werror
RELEASE := $(WARN) -O3 -DNDEBUG
PEANO := /opt/peano/llvm-aie/bin/clang++

all: gemm.o oracle oracle_san
	python3 build_aot.py
	python3 verify_aot.py
	cd build_aot && sha256sum --check --quiet SHA256SUMS

gemm.o: gemm_bf16_mac_elem_64.cc
	$(PEANO) $(RELEASE) --target=aie2p-none-unknown-elf -c $< -o $@

oracle: test_layout.cc gemm_bf16_arg_spec.hpp
	$(CXX) $(RELEASE) $< -o $@

oracle_san: test_layout.cc gemm_bf16_arg_spec.hpp
	$(CXX) $(WARN) -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer $< -o $@
