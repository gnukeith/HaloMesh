#pragma once
#include "weights.hpp"

namespace hm::audio::xdna2 {

// Both uploaders audit the same open inode used by pread.
bool validate_checkpoint_at(const std::string &model_dir, const std::string &path,
                            WeightAuditSummary &, hm::st::Header *, std::string &err);

} // namespace hm::audio::xdna2
