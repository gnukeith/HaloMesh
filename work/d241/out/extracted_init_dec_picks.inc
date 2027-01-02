    if (e.spec_telemetry.enabled()) {
        e.dec_picks.assign(size_t(rows), dec_cap::PickTrace{});
        for (auto &pt : e.dec_picks) {
            for (auto &t : pt.tok) t = UINT32_MAX;
            pt.winner = UINT32_MAX;
        }
    }