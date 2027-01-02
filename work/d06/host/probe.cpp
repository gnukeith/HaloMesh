#include <cstdio>
#include <cstdint>
#include "formats.hpp"
int main() {
    float sx = hm::activation_scale(1e-4f);
    std::printf("floor scale bits %08x byte %u\n", hm::bits(sx), hm::bits(sx) >> 23);
    std::printf("round_e4m3(1.0f)=%04x expand=%g\n", hm::round_e4m3(1.0f), double(hm::expand(hm::round_e4m3(1.0f))));
    return 0;
}
