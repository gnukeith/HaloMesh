# Dev build, from a fresh copy staged by build.sh in the pinned image.
.NOTPARALLEL:
.PHONY: all
FLAGS := -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
RELEASE := $(FLAGS) -O3 -DNDEBUG
SAN := $(FLAGS) -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
PEANO := /opt/peano/llvm-aie
export PYTHONPATH := ..:$(PYTHONPATH)
all:
	aiecc.py --version | grep -F 4143812c93bf205250a9b762fb09147410e87558
	$(PEANO)/bin/clang++ --version | grep -F a36c62b9
	xclbinutil --version 2>&1 | grep -F 2.25.00
	$(PEANO)/bin/clang++ --target=aie2p-none-unknown-elf $(RELEASE) -c ../rowops/rowops.cc -o rowops.o
	$(PEANO)/bin/clang++ --target=aie2p-none-unknown-elf $(RELEASE) -c resident.cc -o resident.o
	python3 topology.py
	aiecc.py -j1 --no-compile-host --no-xchesscc --no-xbridge --peano $(PEANO) \
		--tmpdir=impl --alloc-scheme=basic-sequential --aie-generate-pdi --pdi-name=design.pdi \
		--aie-generate-npu-insts --npu-insts-name=sample.bin resident.mlir
	mkdir rowops
	python3 ../rowops/tables.py
	$(CXX) $(RELEASE) test_resident.cc -o oracle
	$(CXX) $(SAN) test_resident.cc -o oracle_san
	$(CXX) $(RELEASE) ../rowops/test_rowops.cc ../rowops/rowops.cc -o test_rowops
	./test_rowops
	python3 package.py
	cd build_aot && sha256sum --check --quiet SHA256SUMS
