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

bool sample_target_f32_floor(double target, float &out) {
    if (!std::isfinite(target) || target < 0.0 ||
        target > double(std::numeric_limits<float>::max()))
        return false;
    if (target == 0.0) {
        out = 0.0f;
        return true;
    }
    float f = static_cast<float>(target);
    if (double(f) > target) f = std::nextafterf(f, 0.0f);
    out = f;
    return true;
}

hm_engine_status_t select_sharded_owner(const double w[3], const float local_sum[3],
                                        double u_unit, int &owner, float &local_target) {
    if (!std::isfinite(u_unit) || u_unit < 0.0 || u_unit > 1.0) return HM_ENGINE_E_INVALID;
    for (int r = 0; r < 3; ++r) {
        if (!std::isfinite(w[r]) || w[r] < 0.0) return HM_ENGINE_E_INVALID;
        if (!std::isfinite(local_sum[r]) || local_sum[r] < 0.f) return HM_ENGINE_E_INVALID;
        if (w[r] > 0.0 && !(local_sum[r] > 0.f)) return HM_ENGINE_E_INVALID;
    }
    const double total = w[0] + w[1] + w[2];
    if (!(total > 0.0) || !std::isfinite(total)) return HM_ENGINE_E_INVALID;
    double rem = u_unit * total;
    int chosen = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (chosen < 0 && rem < w[r]) {
                chosen = r;
                break;
            }
        }
        rem -= w[r];
    }
    if (chosen < 0) {
        chosen = last_pos;
        rem = w[chosen];
    }
    if (!(w[chosen] > 0.0) || !(local_sum[chosen] > 0.f)) return HM_ENGINE_E_INVALID;
    const double frac = std::clamp(rem / w[chosen], 0.0, 1.0);
    float rounded = 0.f;
    if (!sample_target_f32_floor(frac * double(local_sum[chosen]), rounded))
        return HM_ENGINE_E_INVALID;
    owner = chosen;
    local_target = rounded;
    return HM_ENGINE_OK;
}
