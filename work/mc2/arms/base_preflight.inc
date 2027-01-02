static uint32_t fabric_preflight_mode(const Engine &e) {
    return uint32_t(bool(e.w.dfly)) | (uint32_t(bool(e.w.dspine2)) << 1) |
           (uint32_t(e.w.tensors.count("vision.patch_embed.proj.weight") != 0) << 2) |
           (uint32_t(e.engram_allgather_embed) << 3) |
           (7u << 16); /* Stage-3 rev 7: versioned kCmdRevoke admin scrub protocol */
}
