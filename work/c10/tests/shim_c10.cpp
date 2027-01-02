#include "shim.hpp"

// C09 + C10 delta: its own dist_index.hpp, wrapped so the three variants can link together.
namespace variant_c10 {
#include "../src/dist_index.hpp"
}

#define VARIANT_NS variant_c10
#define VARIANT_TAG c10
#define VARIANT_NAME "C09 + C10 delta"
#define VARIANT_HONOURS true
#include "shim_body.hpp"
