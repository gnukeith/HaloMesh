#include "shim.hpp"

// pinned C09: its own dist_index.hpp, wrapped so the three variants can link together.
namespace variant_c09 {
#include "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09/candidate/runtime/src/dist_index.hpp"
}

#define VARIANT_NS variant_c09
#define VARIANT_TAG c09
#define VARIANT_NAME "pinned C09"
#define VARIANT_HONOURS true
#include "shim_body.hpp"
