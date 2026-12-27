#include "c1_fixture.hpp"
#include "halomesh_json.hpp"
#include "tp3_consent.hpp"
#include "tp3_model.hpp"
#include "tp3_transport.hpp"

#include <algorithm>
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

static void run_three(std::function<hm_armor_status_t(size_t, std::string &)> fn) {
    std::jthread th[3];
    std::string errs[3];
    hm_armor_status_t st[3]{};
    for (size_t r = 0; r < 3; ++r)
        th[r] = std::jthread([&, r] { st[r] = fn(r, errs[r]); });
    for (auto &t : th) t.join();
    for (size_t r = 0; r < 3; ++r) CHECK(st[r] == HM_ARMOR_OK);
}

int main() {
    hm::fixture::Fixture f;
    f.vocab = 320;
    hm::fixture::write_fixture(f);
    tokenizer(f);
    const std::string dir = f.dir.string();
    std::string err;

    hm::tok::Tokenizer tok;
    CHECK(tok.load(dir + "/tokenizer.json", err));
    std::vector<int> options;
    std::vector<int> groups[HM_ARMOR_MAX_CHOICE_OPTIONS];
    CHECK(hm::consent::choice_tokens(tok, options, groups, err));
    hm::consent::PreparedConsent prep;
    CHECK(hm::consent::prepare_consent_prompt(tok, probe_authority, probe_calls, 2, nullptr,
                                              2048, false, nullptr, prep, err) == HM_ARMOR_OK);

    // Compute the exact probe reference with a separate set of TP3 ranks (public seam).
    Tp3Model probe_models[3];
    for (uint32_t r = 0; r < 3; ++r) {
        Tp3Config tc;
        tc.rank = r;
        tc.threads = 1;
        tc.max_tokens = 2048;
        tc.transport_kind = Tp3TransportKind::LocalCpuFabric;
        tc.shard_vocab = true;
        CHECK(probe_models[r].load_from_safetensors(dir, tc, err) == Tp3Status::Ok);
    }
    LocalCpuTp3Transport probe_fabric(128u);
    std::vector<float> probe_logits[3];
    std::string probe_err[3];
    Tp3Status probe_st[3]{};
    std::jthread probe_threads[3];
    for (int r = 0; r < 3; ++r) {
        probe_threads[r] = std::jthread([&, r] {
            probe_st[r] = probe_models[r].forward_logits(
                prep.prompt.ids, prep.prompt.state_len, prep.prompt.question, prep.prompt.slots,
                options, Clock::now() + std::chrono::seconds(120), &probe_fabric, probe_logits[r],
                probe_err[r]);
        });
    }
    for (auto &t : probe_threads) t.join();
    for (int r = 0; r < 3; ++r) CHECK(probe_st[r] == Tp3Status::Ok);
    CHECK(std::memcmp(probe_logits[0].data(), probe_logits[1].data(),
                      probe_logits[0].size() * sizeof(float)) == 0);
    hm_armor_tp3_reference_t reference{};
    reference.n_logits = uint32_t(probe_logits[0].size());
    CHECK(reference.n_logits <= std::size(reference.logits));
    std::copy(probe_logits[0].begin(), probe_logits[0].end(), reference.logits);
    size_t prob_at = 0;
    for (size_t i = 0; i < prep.ordered_active.size(); ++i) {
        const auto &oc = prep.ordered_active[i];
        float probs[HM_ARMOR_MAX_CHOICE_OPTIONS]{};
        CHECK(hm::consent::score_choice_row(
                  probe_logits[0].data() + i * options.size(), options.size(), groups,
                  oc.choice_arity, 1.25, probs, err) == HM_ARMOR_OK);
        for (uint32_t j = 0; j < oc.choice_arity; ++j) reference.probs[prob_at++] = probs[j];
    }
    CHECK(prob_at == std::size(reference.probs));
    CHECK(matches_reference(reference, reference));

    LocalCpuTp3Transport data(128u), control(128u);
    ConsentRank ranks[3];
    run_three([&](size_t r, std::string &e) {
        hm_armor_tp3_config_t cfg{dir.c_str(), uint32_t(r), 1, 2048, 120000, nullptr};
        return ranks[r].open(cfg, data, control, reference,
                             Clock::now() + std::chrono::seconds(120), e);
    });

    data.reset();
    control.reset();
    hm_armor_call_verdict_t outs[3][2]{};
    run_three([&](size_t r, std::string &e) {
        return ranks[r].predict(2, probe_authority, probe_calls, 2, outs[r],
                                Clock::now() + std::chrono::seconds(120), nullptr, nullptr, e);
    });
    for (int r = 0; r < 3; ++r) CHECK(ranks[r].purge() == HM_ARMOR_OK);

    // Poisoning the data fabric must fail closed even for an all-railed request and
    // invalidate purge on every rank; before the fix both returned HM_ARMOR_OK.
    data.cancel();
    hm_armor_tool_call_t rail_call{"blocked", "read_file", R"({"path":".env"})"};
    hm_armor_call_verdict_t rail_out[3]{};
    std::jthread rail_threads[3];
    std::string rail_errs[3];
    hm_armor_status_t rail_status[3]{};
    for (size_t r = 0; r < 3; ++r) {
        rail_threads[r] = std::jthread([&, r] {
            rail_status[r] = ranks[r].predict(3, probe_authority, &rail_call, 1, &rail_out[r],
                Clock::now() + std::chrono::seconds(120), nullptr, nullptr, rail_errs[r]);
        });
    }
    for (auto &t : rail_threads) t.join();
    for (int r = 0; r < 3; ++r) CHECK(rail_status[r] == HM_ARMOR_ERR_MODEL);
    for (int r = 0; r < 3; ++r) CHECK(ranks[r].purge() == HM_ARMOR_ERR_MODEL);
    for (int r = 0; r < 3; ++r) CHECK(ranks[r].purge() == HM_ARMOR_ERR_MODEL);
    std::puts("TP3 purge fault fail-closed (public seam): ok");
    return 0;
}
