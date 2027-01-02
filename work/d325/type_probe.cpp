// D325 expected-reject probe: real ModelWeights::dspine2 is unique_ptr-like,
// so the unpatched gate expression uint32_t(e.w.dspine2) must not compile.
#include <cstdint>
#include <memory>
struct W { std::unique_ptr<int> dspine2; };
int main() {
    W w;
    w.dspine2 = std::make_unique<int>(1);
    return int(uint32_t(w.dspine2));
}
