// Link with halomesh_audio_static and -Wl,--wrap=_Znwm. Pass a model fixture directory
// and the test-only mock_npu_backend.so, which reports frame counts and options.
#include "halomesh_audio.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); \
    std::exit(1); } } while (false)

static size_t largest_allocation;

extern "C" void *__real__Znwm(size_t bytes);
extern "C" void *__wrap__Znwm(size_t bytes) {
    largest_allocation = std::max(largest_allocation, bytes);
    return __real__Znwm(bytes);
}

static void record(void *ctx, const char *piece, int index) {
    auto &pieces = *static_cast<std::vector<std::string> *>(ctx);
    CHECK(index == int(pieces.size()));
    pieces.emplace_back(piece);
}

int main(int argc, char **argv) {
    CHECK(argc == 3);
    hm_audio_config_t cfg{argv[1], argv[2], "/dev/null"};
    hm_audio_worker_t *worker = nullptr;
    char err[256]{};
    CHECK(hm_audio_worker_open(&cfg, &worker, err, sizeof(err)) == HM_AUDIO_OK);

    constexpr size_t rate = HM_AUDIO_SAMPLE_RATE;
    std::vector<float> pcm(70 * rate);
    for (size_t i = 0; i < pcm.size(); i += 2 * rate)
        std::fill_n(pcm.data() + i, rate, 0.25f);

    for (size_t packet : {pcm.size(), size_t(997)}) {
        char language[] = "fr";
        hm_audio_options_t tx{language, HM_AUDIO_CLEAN};
        hm_audio_stream_options_t options{};
        options.options = &tx;
        hm_audio_stream_t *stream = nullptr;
        std::vector<std::string> pieces;
        largest_allocation = 0;
        CHECK(hm_audio_stream_begin_ex(worker, &options, record, &pieces, &stream, err,
                                       sizeof(err)) == HM_AUDIO_OK);
        language[0] = 'x';
        for (size_t pos = 0; pos < pcm.size(); pos += packet) {
            const size_t n = std::min(packet, pcm.size() - pos);
            CHECK(hm_audio_stream_push(stream, pcm.data() + pos, n, err, sizeof(err)) == HM_AUDIO_OK);
        }
        // Allow a four-second PCM window, never a second copy of the whole push.
        CHECK(largest_allocation > 0 && largest_allocation <= 4 * rate * sizeof(float));
        CHECK(pieces.size() == 35 && pieces[0] == "F101:fr:1");
        std::string expected = pieces[0];
        for (size_t i = 1; i < pieces.size(); ++i) {
            // Each following utterance starts with 650 ms left after the 350 ms endpoint.
            CHECK(pieces[i] == "F166:fr:1");
            expected += " " + pieces[i];
        }
        char out[512]{};
        size_t used = 0;
        CHECK(hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err)) == HM_AUDIO_OK);
        CHECK(used == expected.size() && expected == out && pieces.size() == 35);
        hm_audio_stream_free(stream);
    }
    hm_audio_worker_close(worker);
}
