#line 1533 "dspine2.cpp"
    Dspine2PrevToks anchor_core{};
    for (uint32_t b = 0; b < bs && all_core; ++b) {
#line 1754 "dspine2.cpp"
                            e.dspine2_cand_ids, e.dspine2_cand_vals);

    const size_t p1_n = size_t(rows) * k_cand;
    if (p1_n > kDspine2MaxP1) return HM_ENGINE_E_CAPACITY;
#line 1771 "dspine2.cpp"
        ops::dspine2_tail_hoist_norm(e.x_norm, bf(d.tail_h_norm), hn_slots, e.dspine2_tail_rms, bs);
        if (snd_rows <= 16u) {
