# Dev build, from a fresh copy staged by build.sh in the pinned image.
.NOTPARALLEL:
.PHONY: all
FLAGS := -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
RELEASE := $(FLAGS) -O3 -DNDEBUG
SAN := $(FLAGS) -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
PEANO := /opt/peano/llvm-aie
all:
	aiecc.py --version | grep -F 4143812c93bf205250a9b762fb09147410e87558
	$(PEANO)/bin/clang++ --version | grep -F a36c62b9
	xclbinutil --version 2>&1 | grep -F 2.25.00
	$(PEANO)/bin/clang++ --target=aie2p-none-unknown-elf $(RELEASE) -c rowops.cc -o rowops.o
	python3 design.py
	aiecc.py -j1 --no-compile-host --no-xchesscc --no-xbridge --peano $(PEANO) \
		--tmpdir=impl --alloc-scheme=basic-sequential --aie-generate-pdi --pdi-name=design.pdi \
		--aie-generate-npu-insts --npu-insts-name=rowops.switches rowops.mlir
	mkdir rowops
	python3 tables.py
	$(CXX) $(RELEASE) test_abi.cc -o test_abi
	./test_abi
	$(CXX) $(RELEASE) test_rowops.cc rowops.cc -o test_rowops
	./test_rowops
	$(CXX) $(SAN) test_abi.cc -o test_abi_san
	./test_abi_san
	$(CXX) $(SAN) test_rowops.cc rowops.cc -o test_rowops_san
	./test_rowops_san
	python3 package.py
	sha256sum -c SHA256SUMS
