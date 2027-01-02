#line 1515 "runtime_internal.hpp"
    uint32_t suffix_limit = 128, suffix_min = 4;
    uint32_t dspark_k = kMtpBlock;
    uint32_t dspine2_k = kDspine2Block;
    float dspine2_min_cum_prob = 0.30f;
    bool dspine2_batch_save = false;
    uint32_t spec_max_active = 3, spec_multi_k = 2;
