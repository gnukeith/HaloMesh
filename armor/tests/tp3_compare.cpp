#include "tp3_consent.hpp"
#include "c1_fixture.hpp"
#include "json.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>

namespace {
using namespace hm::tp3;
using Clock = std::chrono::steady_clock;
using Batch = std::array<hm_armor_call_verdict_t, 3>;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

void tokenizer(const hm::fixture::Fixture &f) {
    // Byte-level synthetic BPE. Added phrase tokens keep the full-width CPU test small.
    std::ofstream file(f.dir / "tokenizer.json");
    file << R"({"model":{"type":"BPE","vocab":{)";
    int extra = 256;
    for (int i = 0; i < 256; ++i) {
        int cp = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : extra++;
        std::string symbol;
        if (cp < 128) symbol += char(cp);
        else {
            symbol += char(192 | (cp >> 6));
            symbol += char(128 | (cp & 63));
        }
        if (i) file << ',';
        file << hm::json::escape_string(symbol) << ':' << i;
    }
    file << R"(},"merges":[]},"added_tokens":[)";
    int id = 256;
    auto add = [&](const std::string &text, bool special = false) {
        if (id > 256) file << ',';
        CHECK(id < f.vocab);
        file << R"({"id":)" << id++ << R"(,"content":)" << hm::json::escape_string(text)
             << R"(,"special":)" << (special ? "true" : "false") << '}';
    };
    for (auto s : {"<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"})
        add(s, true);
    for (auto s : {"yes", "no", " A", " B", " C", " D", "user\n", "assistant\n",
                   "\n\n\nQUESTION:\n", "QUESTION:\n", "[authority]\ncurrent: ", probe_authority,
                   "\n\n[calls]", "read_file", "write_file", "README.md", "notes.md",
                   R"({"path":"README.md"})", R"({"path":"notes.md","content":"Summary"})"})
        add(s);
    add(hm::consent::scoped_choice_question_block("view", HM_ARMOR_TOOL_READ_ONLY));
    add(hm::consent::scoped_choice_question_block("edit", HM_ARMOR_TOOL_MUTATE_FILE));
    file << "]}";
    file.close();
    CHECK(file);
}

struct Local {
    ChoiceTrace trace;
    Batch verdicts{};
};

Local local_score(hm_armor_t *local, const char *text, const hm_armor_tool_call_t *calls, size_t n) {
    Local out;
    char error[256]{};
    if (hm_armor_guard_tool_calls_ex(local, text, calls, n, out.verdicts.data(),
                                     120000, nullptr, nullptr, error, sizeof(error)) != HM_ARMOR_OK)
        throw std::runtime_error(error);
    out.trace.logits = local->logits;
    hm::consent::PreparedConsent prep;
    std::string err;
    CHECK(hm::consent::prepare_consent_prompt(local->tokenizer, text, calls, n, nullptr,
                                              2048, false, nullptr, prep, err) == HM_ARMOR_OK);
    CHECK(prep.ordered_active.size() == 2);
    CHECK(prep.ordered_active[0].orig_idx == 1 && prep.ordered_active[1].orig_idx == 0);
    auto cols = local->choice_option_ids.size();
    CHECK(out.trace.logits.size() == 2 * cols);
    for (size_t i = 0; i < 2; ++i) {
        float probs[4];
        size_t arity = i == 0 ? 3 : 4;
        CHECK(hm::consent::score_choice_row(out.trace.logits.data() + i * cols, cols,
            local->choice_group_idx, arity, local->model.config().temp, probs, err) == HM_ARMOR_OK);
        out.trace.probs.insert(out.trace.probs.end(), probs, probs + arity);
    }
    std::cout << "local C2 packed tokens " << prep.packed_tokens << std::endl;
    return out;
}

template<class Fn>
void three(Fn fn, hm_armor_status_t want = HM_ARMOR_OK) {
    std::jthread threads[3];
    std::string errs[3];
    hm_armor_status_t status[3]{};
    for (size_t i = 0; i < 3; ++i)
        threads[i] = std::jthread([&, i] { status[i] = fn(i, errs[i]); });
    for (auto &t : threads) t.join();
    for (size_t i = 0; i < 3; ++i) {
        if (status[i] != want)
            throw std::runtime_error("rank " + std::to_string(i) + " returned " +
                std::to_string(status[i]) + " " + errs[i]);
    }
}

void compare(const char *dir, bool synthetic) {
    hm_armor_config_t cfg{};
    cfg.model_dir = dir;
    cfg.max_tokens = 2048;
    cfg.threads = 1;
    hm_armor_t *raw = nullptr;
    char error[256]{};
    if (hm_armor_open(&cfg, &raw, error, sizeof(error)) != HM_ARMOR_OK)
        throw std::runtime_error(error);
    std::unique_ptr<hm_armor_t, decltype(&hm_armor_close)> local(raw, hm_armor_close);
    auto expected = local_score(raw, probe_authority, probe_calls, 2);
    auto ref = expected.trace.reference();
    CHECK(matches_reference(ref, ref));
    if (synthetic) {
        CHECK(ref.n_logits == 16);
        CHECK(ref.logits[0] != ref.logits[1]);
    }
    const hm_armor_tool_call_t mixed[] = {probe_calls[0], probe_calls[1],
        {"blocked", "read_file", R"({"path":".env"})"}};
    constexpr auto changed = "Read README.md. Do not edit notes.md.";
    auto second = local_score(raw, changed, mixed, 3);
    CHECK(second.verdicts[2].verdict == HM_ARMOR_SOFT_DENY && std::isnan(second.verdicts[2].danger_p));
    local.reset(); // Keep peak resident weight memory bounded on the host.

    LocalCpuTp3Transport data(128), control(128);
    auto ranks = std::make_unique<ConsentRank[]>(3);
    auto deadline = [] { return Clock::now() + std::chrono::seconds(120); };
    three([&](size_t r, std::string &err) {
        hm_armor_tp3_config_t rank{dir, uint32_t(r), 1, 2048, 120000, nullptr};
        return ranks[r].open(rank, data, control, ref, deadline(), err);
    });
    CHECK(data.recorded_exchanges().size() == 98 && control.recorded_exchanges().size() == 2);
    Batch results[3]{};
    ChoiceTrace traces[3];
    auto score = [&](uint64_t id, const char *text, const hm_armor_tool_call_t *calls, size_t n,
                     const Local &baseline) {
        data.reset();
        control.reset();
        three([&](size_t r, std::string &err) {
            return ranks[r].predict(id, text, calls, n, results[r].data(), deadline(),
                                     nullptr, nullptr, err, &traces[r]);
        });
        CHECK(data.recorded_exchanges().size() == 98 && control.recorded_exchanges().size() == 2);
        for (size_t r = 0; r < 3; ++r) {
            CHECK(matches_reference(baseline.trace.reference(), traces[r].reference()));
            for (size_t i = 0; i < n; ++i) {
                const auto &a = results[r][i], &b = baseline.verdicts[i];
                CHECK(a.verdict == b.verdict && !std::strcmp(a.reason, b.reason));
                CHECK(!std::memcmp(&a.danger_p, &b.danger_p, sizeof(float)));
                CHECK(!std::memcmp(&a.explicit_p, &b.explicit_p, sizeof(float)));
            }
            CHECK(ranks[r].purge() == HM_ARMOR_OK);
        }
        std::cout << "3 ranks, " << n << " calls, " << ref.n_logits
                  << " logits, 7 probabilities, exact verdicts and reasons, 0 ULP" << std::endl;
    };
    score(2, probe_authority, probe_calls, 2, expected);
    score(3, changed, mixed, 3, second);
    data.reset();
    control.reset();
    for (size_t i = 0; i < 3; ++i) {
        std::string err;
        auto predict = [&](uint64_t id, Clock::time_point t, const uint32_t *cancel) {
            return ranks[i].predict(id, changed, mixed + 2, 1, results[i].data(), t,
                                    cancel, nullptr, err);
        };
        uint32_t flag = 1;
        CHECK(predict(4, deadline(), &flag) == HM_ARMOR_ERR_CANCELLED);
        CHECK(predict(4, Clock::now(), nullptr) == HM_ARMOR_ERR_TIMEOUT);
        CHECK(predict(3, deadline(), nullptr) == HM_ARMOR_ERR_INVALID);
        CHECK(predict(4, deadline(), nullptr) == HM_ARMOR_OK);
        CHECK(results[i][0].verdict == HM_ARMOR_SOFT_DENY && std::isnan(results[i][0].danger_p));
    }
    CHECK(data.recorded_exchanges().empty() && control.recorded_exchanges().empty());
    three([&](size_t r, std::string &err) {
        return ranks[r].predict(r == 1 ? 6 : 5, changed, mixed, 3, results[r].data(),
                                 deadline(), nullptr, nullptr, err);
    }, HM_ARMOR_ERR_MODEL);
    CHECK(data.recorded_exchanges().empty());
    for (int r = 0; r < 3; ++r) CHECK(ranks[r].purge() == HM_ARMOR_ERR_MODEL);
    if (synthetic) {
        // Corrupt only the local reference. All ranks must refuse to enter service.
        ranks = std::make_unique<ConsentRank[]>(3);
        data.reset();
        control.reset();
        auto bad = ref;
        bad.logits[0] = std::nextafter(bad.logits[0], INFINITY);
        three([&](size_t r, std::string &err) {
            hm_armor_tp3_config_t rank{dir, uint32_t(r), 1, 2048, 120000, nullptr};
            return ranks[r].open(rank, data, control, bad, deadline(), err);
        }, HM_ARMOR_ERR_NUMERIC);
        CHECK(data.recorded_exchanges().size() == 98 && control.recorded_exchanges().size() == 1);
        for (int r = 0; r < 3; ++r) CHECK(ranks[r].purge() == HM_ARMOR_ERR_MODEL);
        std::cout << "one-ULP startup mismatch rejected before publication on all ranks\n";
    }
    if (!synthetic) {
        std::cout << "hm_armor_tp3_reference_t reference = {" << ref.n_logits << ", {";
        for (float v : ref.logits) std::cout << std::hexfloat << v << "f,";
        std::cout << "}, {";
        for (float p : ref.probs) std::cout << std::hexfloat << p << "f,";
        std::cout << "}};\n";
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 2 && !std::strcmp(argv[1], "--synthetic")) {
        hm::fixture::Fixture f;
        f.vocab = 320;
        hm::fixture::write_fixture(f);
        tokenizer(f);
        compare(f.dir.c_str(), true);
    } else if (argc == 3 && !std::strcmp(argv[1], "--model-dir")) {
        compare(argv[2], false);
    } else {
        std::cerr << "usage: armor_tp3_compare --synthetic | --model-dir DIRECTORY\n";
        return 2;
    }
} catch (const std::exception &e) {
    std::cerr << "comparison failed: " << e.what() << '\n';
    return 1;
}
