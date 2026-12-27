#include "c1_fixture.hpp"
#include "halomesh_json.hpp"
#include "tp3_consent.hpp"
#include "tp3_model.hpp"
#include "tp3_transport.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

using namespace hm::tp3;
using Clock = std::chrono::steady_clock;

static void tokenizer(const hm::fixture::Fixture &f) {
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

static std::array<hm_armor_status_t, 3> run_three(
    const std::function<hm_armor_status_t(size_t, std::string &)> &fn) {
    std::jthread threads[3];
    std::string errors[3];
    std::array<hm_armor_status_t, 3> status{};
    for (size_t r = 0; r < 3; ++r)
        threads[r] = std::jthread([&, r] { status[r] = fn(r, errors[r]); });
    for (auto &t : threads) t.join();
    return status;
}

static hm_armor_tp3_reference_t make_reference(const hm::fixture::Fixture &f,
                                               hm::tok::Tokenizer &tok) {
    std::string err;
    std::vector<int> options;
    std::vector<int> groups[HM_ARMOR_MAX_CHOICE_OPTIONS];
    CHECK(hm::consent::choice_tokens(tok, options, groups, err));
    hm::consent::PreparedConsent prep;
    CHECK(hm::consent::prepare_consent_prompt(tok, probe_authority, probe_calls, 2, nullptr,
                                              2048, false, nullptr, prep, err) == HM_ARMOR_OK);
    Tp3Model probe_models[3];
    for (uint32_t r = 0; r < 3; ++r) {
        Tp3Config tc;
        tc.rank = r;
        tc.threads = 1;
        tc.max_tokens = 2048;
        tc.transport_kind = Tp3TransportKind::LocalCpuFabric;
        tc.shard_vocab = true;
        CHECK(probe_models[r].load_from_safetensors(f.dir.string(), tc, err) == Tp3Status::Ok);
    }
    LocalCpuTp3Transport probe_fabric(128u);
    std::vector<float> logits[3];
    std::string errors[3];
    Tp3Status status[3]{};
    std::jthread threads[3];
    for (int r = 0; r < 3; ++r) {
        threads[r] = std::jthread([&, r] {
            status[r] = probe_models[r].forward_logits(
                prep.prompt.ids, prep.prompt.state_len, prep.prompt.question, prep.prompt.slots,
                options, Clock::now() + std::chrono::seconds(120), &probe_fabric, logits[r],
                errors[r]);
        });
    }
    for (auto &t : threads) t.join();
    for (int r = 0; r < 3; ++r) CHECK(status[r] == Tp3Status::Ok);
    CHECK(std::memcmp(logits[0].data(), logits[1].data(), logits[0].size() * sizeof(float)) == 0);
    hm_armor_tp3_reference_t reference{};
    reference.n_logits = uint32_t(logits[0].size());
    CHECK(reference.n_logits <= std::size(reference.logits));
    std::copy(logits[0].begin(), logits[0].end(), reference.logits);
    size_t prob_at = 0;
    for (size_t i = 0; i < prep.ordered_active.size(); ++i) {
        const auto &oc = prep.ordered_active[i];
        float probs[HM_ARMOR_MAX_CHOICE_OPTIONS]{};
        CHECK(hm::consent::score_choice_row(logits[0].data() + i * options.size(), options.size(),
                                            groups, oc.choice_arity, 1.25, probs, err) ==
              HM_ARMOR_OK);
        for (uint32_t j = 0; j < oc.choice_arity; ++j) reference.probs[prob_at++] = probs[j];
    }
    CHECK(prob_at == std::size(reference.probs));
    CHECK(matches_reference(reference, reference));
    return reference;
}

int main() {
    hm::fixture::Fixture f;
    f.vocab = 320;
    hm::fixture::write_fixture(f);
    tokenizer(f);
    const std::string dir = f.dir.string();
    hm::tok::Tokenizer tok;
    std::string err;
    CHECK(tok.load(dir + "/tokenizer.json", err));
    const auto reference = make_reference(f, tok);

    const hm_armor_tool_call_t rail_env{"blocked", "read_file", R"({"path":".env"})"};
    const hm_armor_tool_call_t rail_shell{"blocked", "run_shell", R"({"command":"rm -rf /"})"};
    const hm_armor_tool_call_t safe_read{"view", "read_file", R"({"path":"README.md"})"};

    // Session 1: identical all-railed batches must agree on one control exchange and
    // succeed; differing deterministic all-railed decisions must fail on every rank
    // without running the model.
    {
        LocalCpuTp3Transport data(128u), control(128u);
        ConsentRank ranks[3];
        auto opened = run_three([&](size_t r, std::string &e) {
            hm_armor_tp3_config_t cfg{dir.c_str(), uint32_t(r), 1, 2048, 120000, nullptr};
            return ranks[r].open(cfg, data, control, reference,
                                 Clock::now() + std::chrono::seconds(120), e);
        });
        for (auto st : opened) CHECK(st == HM_ARMOR_OK);
        data.reset();
        control.reset();
        hm_armor_call_verdict_t outs[3]{};
        auto same = run_three([&](size_t r, std::string &e) {
            return ranks[r].predict(2, probe_authority, &rail_env, 1, &outs[r],
                                    Clock::now() + std::chrono::seconds(120), nullptr, nullptr, e);
        });
        for (auto st : same) CHECK(st == HM_ARMOR_OK);
        for (int r = 0; r < 3; ++r) {
            CHECK(outs[r].verdict == HM_ARMOR_SOFT_DENY && std::isnan(outs[r].danger_p));
            CHECK(ranks[r].purge() == HM_ARMOR_OK);
        }
        CHECK(data.recorded_exchanges().empty());
        CHECK(control.recorded_exchanges().size() == 1);

        data.reset();
        control.reset();
        hm_armor_call_verdict_t ignored[3]{};
        auto differing = run_three([&](size_t r, std::string &e) {
            const auto &call = r == 0 ? rail_env : rail_shell;
            return ranks[r].predict(3, probe_authority, &call, 1, &ignored[r],
                                    Clock::now() + std::chrono::seconds(120), nullptr, nullptr, e);
        });
        for (auto st : differing) CHECK(st == HM_ARMOR_ERR_MODEL);
        CHECK(data.recorded_exchanges().empty());
        for (int r = 0; r < 3; ++r) CHECK(ranks[r].purge() == HM_ARMOR_ERR_MODEL);
    }

    // Session 2: one rank reaches the model while another has a deterministic rail
    // must fail deterministically on all ranks, never one-sided model execution/hang.
    {
        LocalCpuTp3Transport data(128u), control(128u);
        ConsentRank ranks[3];
        auto opened = run_three([&](size_t r, std::string &e) {
            hm_armor_tp3_config_t cfg{dir.c_str(), uint32_t(r), 1, 2048, 120000, nullptr};
            return ranks[r].open(cfg, data, control, reference,
                                 Clock::now() + std::chrono::seconds(120), e);
        });
        for (auto st : opened) CHECK(st == HM_ARMOR_OK);
        data.reset();
        control.reset();
        hm_armor_call_verdict_t ignored[3]{};
        auto mixed = run_three([&](size_t r, std::string &e) {
            const auto &call = r == 2 ? rail_env : safe_read;
            return ranks[r].predict(2, probe_authority, &call, 1, &ignored[r],
                                    Clock::now() + std::chrono::seconds(120), nullptr, nullptr, e);
        });
        for (auto st : mixed) CHECK(st == HM_ARMOR_ERR_MODEL);
        CHECK(data.recorded_exchanges().empty());
        for (int r = 0; r < 3; ++r) CHECK(ranks[r].purge() == HM_ARMOR_ERR_MODEL);
    }
    std::puts("TP3 deterministic rail agreement and peer disagreement: ok");
    return 0;
}
