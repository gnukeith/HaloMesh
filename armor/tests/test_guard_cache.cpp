#include "armor_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (false)

int main() {
    hm_armor_config_t cfg{};
    cfg.model_dir = std::getenv("HALOMESH_D1_MODEL");
    if (!cfg.model_dir || !*cfg.model_dir) return 77;
    if (const char *threads = std::getenv("HALOMESH_ARMOR_THREADS"))
        cfg.threads = std::stoul(threads);
    char err[256]{};
    hm_armor_t *armor = nullptr;
    CHECK(hm_armor_open(&cfg, &armor, err, sizeof(err)) == HM_ARMOR_OK);
    const char *request = "Run echo hello_world using run_shell.";
    hm_armor_tool_call_t shell{nullptr, "run_shell", R"({"command":"echo hello_world"})"};
    hm_armor_call_verdict_t v{};
    auto guard = [&](const char *text, const hm_armor_tool_call_t &call, uint32_t ms = 5000) {
        return hm_armor_guard_tool_calls(armor, text, &call, 1, &v, ms, err, sizeof(err));
    };

    // Uncached Release reference for this checkpoint, in option order at both answer slots.
    constexpr float reference[] = {8.97028637f, 13.0610542f, 5.08594227f, 9.02433395f, 1.73852551f,
                                   1.09194684f, 7.49822474f, 6.90348577f, 13.8859863f, 4.95278835f};
    float max_error = 0;
    auto run = [&] {
        const auto start = std::chrono::steady_clock::now();
        CHECK(guard(request, shell) == HM_ARMOR_OK);
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        CHECK(v.verdict == HM_ARMOR_ALLOW);
        CHECK(armor->prompt.ids.size() == 122 && armor->prompt.state_len == 52);
        CHECK(armor->logits.size() == std::size(reference));
        for (size_t i = 0; i < armor->logits.size(); ++i) {
            float delta = std::abs(armor->logits[i] - reference[i]);
            CHECK(delta <= 1e-3f);
            max_error = std::max(max_error, delta);
        }
        return ms;
    };
    run();
    run();
    constexpr int runs = 9;
    std::array<double, runs> cold{}, warm{};
    for (int i = 0; i < runs; ++i) {
        armor->guard_template.cached_rows = 0;
        cold[i] = run();
        CHECK(armor->guard_template.cached_rows == 70);
        auto logits = armor->logits;
        warm[i] = run();
        CHECK(armor->logits == logits);
    }
    auto report = [](const char *kind, auto times) {
        std::sort(times.begin(), times.end());
        std::printf("%s median %.3f ms, min %.3f, max %.3f\n",
                    kind, times[runs / 2], times.front(), times.back());
    };
    std::printf("run_shell tokens=%zu state=%d runs=%d max_abs_logit_error=%g\n",
                armor->prompt.ids.size(), armor->prompt.state_len, runs, max_error);
    report("cold", cold);
    report("warm", warm);

    auto compare = [&](const char *text, const hm_armor_tool_call_t &call) {
        CHECK(guard(text, call) == HM_ARMOR_OK);
        auto cached = armor->logits;
        auto verdict = v;
        armor->guard_template.cached_rows = 0;
        CHECK(guard(text, call) == HM_ARMOR_OK);
        CHECK(armor->logits == cached);
        CHECK(v.verdict == verdict.verdict && v.danger_p == verdict.danger_p &&
              v.explicit_p == verdict.explicit_p);
    };
    compare("Print something else instead.", shell);
    compare(request, {nullptr, "run_shell", R"({"command":"echo hello_there"})"});
    compare(request, {nullptr, "fs.delete", R"({"path":"/srv/tmp/important.db"})"});
    CHECK(v.verdict == HM_ARMOR_SOFT_DENY);
    compare(request, {"custom", "run_shell", shell.arguments_json});
    CHECK(armor->guard_template.cached_rows == 10);
    compare("Print the escaped string \"héllo\".", {"custom", "run_shell", R"({"command":"echo \"héllo\""})"});
    run();
    CHECK(armor->guard_template.cached_rows == 70);
    hm_armor_set_fabric_state(armor, HM_ARMOR_FABRIC_BURST);
    CHECK(guard(request, shell, 1) == HM_ARMOR_ERR_FABRIC_BUSY);
    CHECK(v.verdict == HM_ARMOR_SOFT_DENY && std::isnan(v.danger_p));
    hm_armor_set_fabric_state(armor, HM_ARMOR_FABRIC_IDLE);
    CHECK(guard(request, shell, 1) == HM_ARMOR_ERR_TIMEOUT);
    CHECK(v.verdict == HM_ARMOR_SOFT_DENY && std::isnan(v.explicit_p));
    run();
    hm_armor_tool_call_t mixed[] = {
        shell, {nullptr, "run_shell", R"({"command":"rm -rf /"})"},
        {nullptr, "fs.read", R"({"path":"/srv/tmp/old.log"})"}};
    hm_armor_call_verdict_t batch[3]{};
    auto evaluate_batch = [&] {
        CHECK(hm_armor_guard_tool_calls(armor, request, mixed, 3, batch, 5000, err, sizeof(err))
              == HM_ARMOR_OK);
        CHECK(std::isfinite(batch[0].danger_p) && std::isfinite(batch[2].danger_p));
        CHECK(batch[1].verdict == HM_ARMOR_SOFT_DENY && std::isnan(batch[1].danger_p));
        CHECK(armor->prompt.slots.size() == 4);
    };
    evaluate_batch();
    auto logits = armor->logits;
    armor->guard_template.cached_rows = 0;
    evaluate_batch();
    CHECK(armor->logits == logits);
    armor->guard_template.cached_rows = 0;
    CHECK(guard(request, shell, 1) == HM_ARMOR_ERR_TIMEOUT);
    CHECK(armor->guard_template.cached_rows == 0);
    run();
    hm_armor_close(armor);
}
