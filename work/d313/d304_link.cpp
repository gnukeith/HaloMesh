// Link translation unit for the unmodified pinned Q/d304/d304.cpp.
// The reference shape constants are used here so clang's
// -Wunused-const-variable under -Werror accepts the unchanged TU, and the
// static_assert pins the declared D304 shapes.
#include <cstdint>
#define main d304_reference_main
#include "d304.cpp"
#undef main
static_assert(d304::D == 5632u && d304::QK_HEAD_DIM == 128u &&
              d304::V_HEAD_DIM == 64u && d304::HOUSEHOLDER == 3u &&
              d304::CONV_K == 4u && d304::HEAD_ROWS == 704u &&
              d304::NQK_HEADS == 40u && d304::NV_HEADS == 40u,
              "D304 declared shapes");
