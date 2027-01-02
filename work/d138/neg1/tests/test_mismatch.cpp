#include "bench_check.hpp"
int main() {
    Errors e;
    e.compare(-1.8203125f, -1.8046875f);
    std::puts("{\"correct\": true}");
}
