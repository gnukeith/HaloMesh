#include "halomesh_audio.h"

#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: halomesh_audio_cli validate MODEL_DIR | probe [DEVICE] [BACKEND]\n");
        return 2;
    }
    char err[512] = {0};
    std::string cmd = argv[1];
    if (cmd == "validate") {
        if (argc != 3) { std::fprintf(stderr, "usage: validate MODEL_DIR\n"); return 2; }
        hm_audio_model_info_t info{};
        hm_audio_status_t st = hm_audio_validate_model(argv[2], &info, err, sizeof(err));
        if (st != HM_AUDIO_OK) {
            std::fprintf(stderr, "validate failed (%d): %s\n", int(st), err);
            return 1;
        }
        std::printf("{\"tensors\": %zu, \"bf16\": %zu, \"i64_counters\": %zu, \"file_size\": %llu, "
                    "\"sample_rate\": %d, \"mel_bins\": %d, \"encoder_layers\": %d, "
                    "\"decoder_layers\": %d, \"max_clip_s\": %.1f}\n",
                    info.total_tensors, info.bf16_tensors, info.i64_counters,
                    (unsigned long long)info.file_size, info.sample_rate, info.mel_bins,
                    info.encoder_layers, info.decoder_layers, info.max_audio_clip_s);
        return 0;
    }
    if (cmd == "probe") {
        const char *dev = argc > 2 ? argv[2] : nullptr;
        const char *lib = argc > 3 ? argv[3] : nullptr;
        hm_audio_status_t st = hm_audio_probe_npu(dev, lib, err, sizeof(err));
        if (st != HM_AUDIO_OK) {
            std::fprintf(stderr, "probe failed (%d): %s\n", int(st), err);
            return 1;
        }
        std::printf("{\"npu\": \"ok\"}\n");
        return 0;
    }
    std::fprintf(stderr, "unknown command\n");
    return 2;
}
