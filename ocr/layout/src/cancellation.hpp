#pragma once
#include "halomesh_ocr_layout.h"

namespace hm::layout {
// Signal active detections without invalidating another worker's live region lease.
void interrupt(hm_layout_engine_t *engine, uint64_t owner);
}
