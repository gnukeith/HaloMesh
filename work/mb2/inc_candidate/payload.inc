#line 1533 "dspine2.cpp"
    const uint32_t bs = batch.size;
    const uint32_t rows = batch.rows();
#line 1754 "dspine2.cpp"
    uint32_t max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) max_count = std::max(max_count, batch.slots[b].count);

    const uint32_t k_cand = kDspine2Pass1TopK;
#line 1771 "dspine2.cpp"
    const bool live_trim = max_count && max_count < kDspine2Block;
    const uint32_t live_rows = live_trim ? bs * max_count : rows;
