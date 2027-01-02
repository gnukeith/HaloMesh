#pragma once
#include "v6_moe.hpp"
#include "../hip/grouped.hpp"
#include <istream>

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

// Every run is shorter than the 81 rows. Assign slots column first so a
// run can cross a slot boundary without selecting an expert twice per row.
inline constexpr unsigned tail_counts[]{65, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 0, 5};
inline constexpr unsigned tail_rows = 81;
static_assert(std::accumulate(std::begin(tail_counts), std::end(tail_counts), 0u) == 6 * tail_rows);
inline vector<unsigned> tail_ids(unsigned experts) {
    vector<unsigned> ids(6 * tail_rows, UINT32_MAX);
    unsigned job = 0;
    for (unsigned i = 0; i < std::size(tail_counts); ++i)
        for (unsigned j = 0; j < tail_counts[i]; ++j, ++job)
            ids.at((job % tail_rows) * 6 + job / tail_rows) = experts - 1 - i;
    return ids;
}

// A native-endian uint32 row count, offsets[385], jobs[6*M], FP32 routes[6*M].
struct RouteTrace {
    unsigned rows = 0;
    vector<unsigned> offsets, jobs;
    vector<float> routes;

    bool read(std::istream &file) {
        if (!file.read(reinterpret_cast<char *>(&rows), sizeof(rows)) || !rows || rows > 65535)
            return false;
        offsets.resize(385);
        jobs.resize(6 * rows);
        routes.resize(6 * rows);
        auto get = [&](auto &v) {
            return bool(file.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(v[0])));
        };
        if (!get(offsets) || !get(jobs) || !get(routes) || file.peek() != EOF || file.bad()) return false;
        vector<unsigned> ids(jobs.size(), UINT32_MAX);
        for (unsigned e = 0; e < 384; ++e) {
            if (!hm::valid_span(e, offsets[e], offsets[e + 1], rows, 384)) return false;
            for (unsigned i = offsets[e]; i < offsets[e + 1]; ++i) {
                unsigned j = jobs[i];
                if (j >= ids.size() || ids[j] != UINT32_MAX || !std::isfinite(routes[j])) return false;
                ids[j] = e;
            }
        }
        for (unsigned i = 0; i < rows; ++i)
            if (hm::expert_order(ids.data() + 6 * i, 384) == UINT32_MAX) return false;
        return true;
    }
};
} // namespace v9
