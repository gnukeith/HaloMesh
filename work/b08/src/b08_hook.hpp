// B08 hook: the patched allocate_drafts wrapper calls this after the source allocation.
#pragma once
#include <span>

namespace hmrt { struct DraftQuota; }

namespace b08 {

enum { kStageOffer = 1, kStageVerify = 2 };

// Runs the source allocator again with raised limits for cliff-hole streams and keeps a
// change only when no stream loses a draft. `source` is the verbatim source allocator.
void topup(std::span<hmrt::DraftQuota> slots, unsigned budget, unsigned active, int stage,
           void (*source)(std::span<hmrt::DraftQuota>, unsigned));

// True when at least one quota belongs to a stream the source refused only because of the
// concurrency cliff. batch_draft_counts uses it to decide whether an all-zero batch is worth
// allocating at all.
bool any_want(std::span<hmrt::DraftQuota> slots, unsigned active, int stage);

} // namespace b08
