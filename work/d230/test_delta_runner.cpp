#include "runtime_internal.hpp"
#include <random>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "TEST FAIL %s:%d\n", __FILE__, __LINE__); std::exit(2); } } while (0)
namespace hmrt {
struct CpProgram::MemoryOps{};
CpProgram::~CpProgram(){}
void EngramPrefetch::stop(){}
inline uint64_t dspine2_mix64(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;x^=x>>31;return x;}
#include "merge_path.inc"
#include "consumers.inc"
}
using namespace hmrt;
#include "delta_test_func.inc"
int main(){ test_dspine2_y20_skip_depth(); std::puts("D230 y20 skip tests PASS"); }
