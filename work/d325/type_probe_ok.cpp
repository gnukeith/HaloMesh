// D325 accept probe: bool(e.w.dspine2) is the required real-type conversion.
#include <cstdint>
#include <memory>
struct W { std::unique_ptr<int> dspine2; };
int main() {
    W w;
    w.dspine2 = std::make_unique<int>(1);
    return int(uint32_t(bool(w.dspine2))) == 1u ? 0 : 1;
}
