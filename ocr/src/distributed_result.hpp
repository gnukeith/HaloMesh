#pragma once

#include "halomesh_ocr.h"

#include <cstring>

#include <cstdint>
#include <string>
#include <vector>

namespace hm::ocr {

// One result item reconstructed on the coordinator before publication through
// the existing opaque hm_ocr_result_t C ABI.
struct DistributedResultItem {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
    bool has_region = false;
    hm_ocr_layout_region_t region{};

    DistributedResultItem() = default;
    DistributedResultItem(const DistributedResultItem &) = delete;
    DistributedResultItem &operator=(const DistributedResultItem &) = delete;
    DistributedResultItem(DistributedResultItem &&other) noexcept { *this = std::move(other); }
    DistributedResultItem &operator=(DistributedResultItem &&other) noexcept {
        if (this == &other) return *this;
        clear();
        text = std::move(other.text);
        tokens = std::move(other.tokens);
        stats = other.stats;
        has_region = other.has_region;
        region = other.region;
        ::explicit_bzero(&other.stats, sizeof(other.stats));
        ::explicit_bzero(&other.region, sizeof(other.region));
        other.has_region = false;
        return *this;
    }
    ~DistributedResultItem() { clear(); }

    void clear() {
        if (!text.empty()) ::explicit_bzero(text.data(), text.size());
        if (!tokens.empty()) {
            ::explicit_bzero(tokens.data(), tokens.size() * sizeof(int32_t));
        }
        ::explicit_bzero(&stats, sizeof(stats));
        ::explicit_bzero(&region, sizeof(region));
        has_region = false;
        text.clear();
        tokens.clear();
    }
};

// Builds the public opaque result from reading-order-sorted items. Implemented
// beside the existing result definition so no public API signature changes.
hm_ocr_status_t build_distributed_result(std::vector<DistributedResultItem> &items,
                                         hm_ocr_result_t **out, std::string &err);

} // namespace hm::ocr
