#include "armor_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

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
    constexpr float reference[] = {6.70640326f, 12.33083439f, 0.48752367f, 5.87886953f, 1.44464910f,
                                   1.38696682f, 7.00708389f, 5.97240162f, 13.44178200f, 6.26440430f};
    auto clear_caches = [&] {
        armor->guard_template.cached_rows = 0;
        for (auto &slot : armor->guard_template.request_slots) slot.valid = false;
    };
    float max_error = 0;
    auto run = [&] {
        const auto start = std::chrono::steady_clock::now();
        CHECK(guard(request, shell) == HM_ARMOR_OK);
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        CHECK(v.verdict == HM_ARMOR_ALLOW);
        CHECK(armor->prompt.ids.size() == 145 && armor->prompt.state_len == 52);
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
        clear_caches();
        cold[i] = run();
        CHECK(armor->guard_template.cached_rows == 93);
        auto logits = armor->logits;
        uint64_t hits = armor->guard_template.request_hits;
        warm[i] = run();
        CHECK(armor->logits == logits);
        CHECK(armor->guard_template.request_hits == hits + 1);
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
        clear_caches();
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
    CHECK(armor->guard_template.cached_rows == 93);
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
    clear_caches();
    evaluate_batch();
    CHECK(armor->logits == logits);
    clear_caches();
    CHECK(guard(request, shell, 1) == HM_ARMOR_ERR_TIMEOUT);
    CHECK(armor->guard_template.cached_rows == 0);
    run();

    // Long trusted request: causal prefix cache hits with a different tool call and matches uncached logits.
    std::string long_request =
        "Refactor the parser module and keep behavior identical while updating the tests. ";
    for (int i = 0; i < 18; ++i)
        long_request += "Inspect every request path, error branch, and public helper carefully. ";
    hm_armor_tool_call_t long_call{nullptr, "run_shell", R"({"command":"git status --short"})"};
    hm_armor_tool_call_t long_call2{nullptr, "read_file", R"({"path":"src/parser.rs"})"};
    clear_caches();
    CHECK(guard(long_request.c_str(), long_call) == HM_ARMOR_OK);
    CHECK(v.verdict == HM_ARMOR_ALLOW);
    int cached_len = armor->prompt.request_end;
    CHECK(cached_len > 26);
    uint64_t long_hits = armor->guard_template.request_hits;
    CHECK(guard(long_request.c_str(), long_call2) == HM_ARMOR_OK);
    CHECK(v.verdict == HM_ARMOR_ALLOW);
    CHECK(armor->guard_template.request_hits == long_hits + 1);
    auto long_logits = armor->logits;
    auto long_verdict = v;
    clear_caches();
    CHECK(guard(long_request.c_str(), long_call2) == HM_ARMOR_OK);
    CHECK(armor->logits == long_logits);
    CHECK(v.verdict == long_verdict.verdict && v.danger_p == long_verdict.danger_p &&
          v.explicit_p == long_verdict.explicit_p);
    // Choice guard uses a distinct template. Exercise it with changing token offsets.
    hm_armor_tool_call_t calls[]{shell, long_call2};
    hm_armor_call_verdict_t expected[2]{}, actual[2]{};
    uint32_t count = 0, packed = 0, cancel = 0;
    hm_armor_prepared_t *prepared = nullptr;
    auto prepare = [&](const hm_armor_tool_call_t *input, uint32_t ms = 5000) {
        return hm_armor_prepare_consent(armor, request, input, 2, ms, &prepared, &packed,
                                        &cancel, err, sizeof(err));
    };
    auto evaluate = [&](size_t n = 2) {
        return hm_armor_eval_prepared(armor, prepared, n, actual, &cancel, nullptr, err,
                                      sizeof(err));
    };
    auto denied = [&] {
        for (const auto &result : actual)
            CHECK(result.verdict == HM_ARMOR_SOFT_DENY && std::isnan(result.explicit_p));
    };
    CHECK(prepare(mixed) == HM_ARMOR_ERR_PRERAIL_DENIED);
    CHECK(!prepared && !packed);
    CHECK(hm_armor_guard_preflight(armor, request, calls, 2, &count, nullptr, err,
                                    sizeof(err)) == HM_ARMOR_OK);
    CHECK(prepare(calls) == HM_ARMOR_OK && packed == count && prepared);
    CHECK(evaluate() == HM_ARMOR_OK);
    auto choice_logits = armor->logits;
    auto &cache = armor->consent_template;
    CHECK(cache.cached_rows > int(cache.prefix.size()));
    CHECK(hm_armor_guard_tool_calls_ex(armor, "Read the file.", &long_call2, 1, &v, 5000,
                                       nullptr, nullptr, err, sizeof(err)) == HM_ARMOR_OK);
    CHECK(cache.cached_rows > int(cache.prefix.size()));
    CHECK(hm_armor_guard_tool_calls_ex(armor, request, calls, 2, expected, 5000, nullptr,
                                       nullptr, err, sizeof(err)) == HM_ARMOR_OK);
    CHECK(armor->logits == choice_logits);
    float choice_error = 0;
    for (size_t i = 0; i < choice_logits.size(); ++i)
        choice_error = std::max(choice_error, std::abs(armor->logits[i] - choice_logits[i]));
    for (int i = 0; i < 2; ++i) {
        CHECK(expected[i].verdict == actual[i].verdict);
        CHECK(expected[i].danger_p == actual[i].danger_p);
        CHECK(expected[i].explicit_p == actual[i].explicit_p);
        CHECK(std::strcmp(expected[i].reason, actual[i].reason) == 0);
    }
    std::printf("Choice cached vs prepared tokens=%u max_abs=%g cached_rows=%d\n",
                packed, choice_error, cache.cached_rows);
    CHECK(evaluate() == HM_ARMOR_ERR_INVALID);
    denied();
    hm_armor_free_prepared(prepared);
    CHECK(prepare(calls) == HM_ARMOR_OK);
    cancel = 1;
    CHECK(evaluate() == HM_ARMOR_ERR_CANCELLED);
    denied();
    hm_armor_free_prepared(prepared);
    CHECK(prepare(calls) == HM_ARMOR_ERR_CANCELLED && !prepared);
    cancel = 0;
    CHECK(prepare(calls, 50) == HM_ARMOR_OK);
    std::this_thread::sleep_for(std::chrono::milliseconds(55));
    CHECK(evaluate() == HM_ARMOR_ERR_TIMEOUT);
    denied();
    hm_armor_free_prepared(prepared);
    CHECK(prepare(calls) == HM_ARMOR_OK);
    CHECK(evaluate(1) == HM_ARMOR_ERR_INVALID);
    hm_armor_free_prepared(prepared);
    CHECK(prepare(calls) == HM_ARMOR_OK);
    CHECK(hm_armor_eval_prepared(armor, prepared, 2, actual, nullptr, nullptr, err,
                                 sizeof(err)) == HM_ARMOR_ERR_INVALID);
    denied();
    hm_armor_free_prepared(prepared);
    CHECK(prepare(calls) == HM_ARMOR_OK);
    hm_armor_thresholds_t invalid{};
    invalid.read_allow_min = NAN;
    CHECK(hm_armor_eval_prepared(armor, prepared, 2, actual, &cancel, &invalid, err,
                                 sizeof(err)) == HM_ARMOR_ERR_INVALID);
    denied();
    hm_armor_free_prepared(prepared);
    hm_armor_free_prepared(nullptr);
    hm_armor_close(armor);
}
