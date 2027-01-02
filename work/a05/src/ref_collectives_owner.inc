bool combine_sharded_softmax_stats(const float local_max[3], const float local_sum[3],
                                   ShardedSoftmaxGlobal &out) {
    float global_max = -INFINITY;
    for (int r = 0; r < 3; ++r) {
        if (std::isnan(local_max[r]) || (std::isinf(local_max[r]) && local_max[r] > 0.f))
            return false;
        if (!std::isfinite(local_sum[r]) || local_sum[r] < 0.f) return false;
        out.local_max[r] = local_max[r];
        out.local_sum[r] = local_sum[r];
        if (local_max[r] > global_max) global_max = local_max[r];
    }
    if (!std::isfinite(global_max)) return false;
    double total = 0.0;
    for (int r = 0; r < 3; ++r) {
        double wr = (local_sum[r] > 0.f && std::isfinite(local_max[r]))
                        ? double(local_sum[r]) * std::exp(double(local_max[r]) - double(global_max))
                        : 0.0;
        out.w[r] = wr;
        total += wr;
    }
    if (!(total > 0.0) || !std::isfinite(total)) return false;
    out.max_v = global_max;
    out.sum_v = total;
    out.draft_logit = -INFINITY;
    out.has_draft = false;
    return true;
}

void select_sharded_owner(const double w[3], const float local_sum[3], double u_unit,
                          int &owner, float &local_target) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) {
                owner = r;
                break;
            }
        }
        rem -= w[r];
    }
    if (owner < 0) {
        owner = last_pos;
        rem = w[owner];
    }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = float(frac * double(local_sum[owner]));
}
