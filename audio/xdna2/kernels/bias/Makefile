# Only run inside a new copy staged by build.sh.
.NOTPARALLEL:
.PHONY: all
FLAGS := -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
RELEASE := $(FLAGS) -O3 -DNDEBUG
SAN := $(FLAGS) -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
all:
	/opt/peano/llvm-aie/bin/clang++ --target=aie2p-none-unknown-elf $(RELEASE) -c bias.cc -o bias.o
	$(CXX) $(RELEASE) test_bias.cc -o oracle
	$(CXX) $(SAN) test_bias.cc -o oracle_san
	PYTHONPATH=..:$$PYTHONPATH python3 package.py
	cd build_aot && sha256sum --check --quiet SHA256SUMS
