#pragma once
#include "v6_moe.hpp"
#include "../hip/grouped.hpp"

namespace v9 {
using std::vector;
struct Routes {
    vector<unsigned> offsets, jobs;
    Routes(const vector<unsigned> &ids, unsigned experts) : offsets(experts + 1), jobs(ids.size()) {
        for (unsigned id : ids) ++offsets[id + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        for (unsigned j = ids.size(); j > 0; --j) jobs[cursor[ids[j - 1]]++] = j - 1;
    }
};

inline void reverse(vector<unsigned> &ids, vector<float> &routes) {
    for (size_t i = 0; i < ids.size(); i += 6) {
        std::reverse(ids.begin() + i, ids.begin() + i + 6);
        std::reverse(routes.begin() + i, routes.begin() + i + 6);
    }
}
} // namespace v9
