#pragma once

#include <cstring>
#include <vector>

namespace hm::ocr {

// Wipe request data on failure and cancellation as well as on normal return.
template<class T>
struct ScrubOnExit {
    std::vector<T> &data;
    ~ScrubOnExit() {
        if (!data.empty()) ::explicit_bzero(data.data(), data.size() * sizeof(T));
    }
};

} // namespace hm::ocr
