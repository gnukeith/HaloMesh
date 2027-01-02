    /* Verify drafter/vision topology agrees across all 3 ranks before drafter-specific collectives. */
    {
        hm_rdma_inline_exchange_t ex{};
        const uint32_t mode_bits = fabric_preflight_mode(e);
        uint32_t pre[2] = {kCmdReady, mode_bits};
        ex.length = sizeof(pre);
        std::memcpy(ex.local, pre, sizeof(pre));
        st = exchange_inline(e, ex, 30000000000ULL);
        if (st != HM_ENGINE_OK) {
            std::fprintf(stderr, "halomesh_runtime: preflight barrier failed: %d\n", int(st));
            return st;
        }
        for (int p = 0; p < 2; ++p) {
            uint32_t peer[2]{};
            std::memcpy(peer, ex.peer[p], sizeof(peer));
            if (peer[0] != kCmdReady || peer[1] != mode_bits) return HM_ENGINE_E_PROTOCOL;
        }
    }
