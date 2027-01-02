#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <strings.h>
#include <vector>

constexpr int kDspine2Block = 8;
constexpr uint32_t kDspine2Pass1TopK = 1024;

namespace v8 {
#include "v8.inc"
}
namespace y21 {
#include "y21.inc"
}
namespace cand {
#include "cand.inc"
}
