#include "shim.hpp"

// pinned base: its own dist_index.hpp, wrapped so the three variants can link together.
namespace variant_base {
#include "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09/base/runtime/src/dist_index.hpp"
}

#define VARIANT_NS variant_base
#define VARIANT_TAG base
#define VARIANT_NAME "pinned base"
#define VARIANT_HONOURS false
#include "shim_body.hpp"
