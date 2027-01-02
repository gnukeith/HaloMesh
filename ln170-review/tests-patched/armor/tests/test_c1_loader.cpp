#include "c1_fixture.hpp"
#include "tp3_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace {
using namespace hm::tp3;
using Clock = std::chrono::steady_clock;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

using hm::fixture::Fixture;

void check_configs(const Fixture &f) {
    const std::pair<std::string, std::string> invalid[] = {
        {"set_size\":16", "set_size\":1"}, {"set_size\":16", "set_size\":129"},
        {"default", "linear"}, {"default\",\"rope_theta\":10000}", "linear\",\"rope_theta\":10000}"},
        {"7680", "7683"}, {"2048", "4294969344"}, {"0.00001", "0"}, {"0.5", "2"}
    };
    for (auto &[key, bad] : invalid) {
        auto cfg = f.config();
        cfg.replace(cfg.find(key), key.size(), bad);
        f.write_config(cfg);
        std::string single_err, tp_err;
        hm::d1::Model single;
        Tp3Model rank;
        CHECK(single.load(f.dir, 1, false, 32, single_err) == HM_ARMOR_ERR_LOAD);
        CHECK(rank.load_from_safetensors(f.dir, {}, tp_err) == Tp3Status::IoError);
        CHECK(!single_err.empty() && single_err.find("model.safetensors") == std::string::npos);
        CHECK(tp_err == single_err);
    }
}
void check_logits(const Fixture &f, bool shard_vocab) {
    const std::vector<int> ids{1, 5, 6, 9, 14, 0, 13, 12, 8, 2, 7, 15, 3, 11, 10, 4, 5, 6};
    const std::vector<int> question(ids.size(), 0), options{15, 0, 7, 15};
    const std::vector<size_t> slots{17, 0, 17};
    std::vector<float> expected;
    std::string err;
    {
        hm::d1::Model model;
        CHECK(model.load(f.dir, 1, false, 32, err) == HM_ARMOR_OK);
        CHECK(model.config().temp == 1.25);
        hm::d1::GuardTemplate cache;
        CHECK(model.forward_logits(ids, 15, question, slots, options, Clock::time_point::max(),
                                   expected, err, cache) == HM_ARMOR_OK);
        CHECK(expected.size() == 12 && expected[0] != expected[1] && expected[0] != expected[4]);
        CHECK(std::all_of(expected.begin(), expected.end(), [](float x) { return std::isfinite(x); }));
    }
    Tp3Model ranks[3];
    for (uint32_t r = 0; r < 3; ++r) {
        Tp3Config cfg;
        cfg.rank = r;
        cfg.shard_vocab = shard_vocab;
        cfg.max_tokens = 32;
        cfg.transport_kind = Tp3TransportKind::LocalCpuFabric;
        CHECK(ranks[r].load_from_safetensors(f.dir, cfg, err) == Tp3Status::Ok);
        CHECK(ranks[r].config().temp == 1.25);
    }
    size_t bytes = 0;
    for (auto &rank : ranks) bytes += rank.embedding_bytes();
    CHECK(bytes == (shard_vocab ? 1u : 3u) * 16 * 2048 * 2);
    LocalCpuTp3Transport fabric(128);
    std::thread tasks[3];
    std::vector<float> got[3];
    std::string errors[3];
    Tp3Status status[3]{};
    for (int r = 0; r < 3; ++r) {
        tasks[r] = std::thread([&, r] {
            status[r] = ranks[r].forward_logits(ids, 15, question, slots, options,
                Clock::now() + std::chrono::seconds(30), &fabric, got[r], errors[r]);
        });
    }
    for (auto &t : tasks) t.join();
    for (int r = 0; r < 3; ++r) {
        CHECK(status[r] == Tp3Status::Ok && got[r].size() == expected.size());
        CHECK(std::memcmp(expected.data(), got[r].data(), expected.size() * sizeof(float)) == 0);
    }
    std::printf("  synthetic safetensors, 24 layers, 3 ranks x %zu logits: 0 ULP\n", expected.size());
}
} // namespace

int main() try {
    Fixture f;
    check_configs(f);
    write_fixture(f);
    check_logits(f, false);
    check_logits(f, true);
    std::puts("test_c1_loader: ok");
} catch (const std::exception &e) {
    std::fprintf(stderr, "test_c1_loader failed: %s\n", e.what());
    return 1;
}
