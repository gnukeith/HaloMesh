#include "tp3_rank.hpp"
#include "c1_fixture.hpp"
#include <sys/wait.h>

#include <cmath>
#include <cstdio>

namespace {
using namespace rank_check;

template<class F>
void rejects(F fn) {
    try { fn(); }
    catch (const std::exception &) { return; }
    throw std::runtime_error("invalid rank input or mismatch accepted");
}

void settings() {
    constexpr auto valid = R"({
        "rank":0,"bootstrap_port":35691,"init_ms":30000,"drain_ms":3000,
        "slots":2,"max_payload_bytes":31457280,"collective_timeout_ns":1000000,
        "inline_bytes":0,"one_round_threshold_bytes":4096,"watchdog_period_ms":5,
        "qps_per_peer":2,"stripe_min_bytes":262144,"key_path":"/unused",
        "links":[{"peer_id":1,"dev_name":"a","netdev":"aa","driver":"test",
                  "local_ip":"local-a","peer_ip":"peer-a","fabric_prefix_len":30,
                  "port_num":1,"gid_index":0},
                 {"peer_id":2,"dev_name":"b","netdev":"bb","driver":"test",
                  "local_ip":"local-b","peer_ip":"peer-b","fabric_prefix_len":30,
                  "port_num":1,"gid_index":1}]})";
    auto c = parse_settings(valid, 0, "unused", 1);
    require(c.rdma.links[1].gid_index == 1 && c.rdma.max_payload_bytes == 31457280 &&
            c.port == 35691 && c.init_ms == 30000 && c.drain_ms == 3000, "settings");
    rejects([&] { parse_settings(valid, 1, "unused", 1); });
    for (auto [from, to] : {std::pair{"35691", "65536"}, {"35691", "0"},
                            {"35691", "12.5"}, {"1000000", "12000000"},
                            {"31457280", "31457276"}, {"30000", "-1"},
                            {"\"slots\":2", "\"slots\":2,\"slots\":3"},
                            {"key_path", "key"}, {"/unused", "/unused\\u0000"},
                            {"\"peer_id\":2", "\"peer_id\":1"},
                            {"\"gid_index\":0", "\"gid_index\":256"}}) {
        std::string bad = valid;
        bad.replace(bad.find(from), std::strlen(from), to);
        rejects([&] { parse_settings(bad, 0, "unused", 1); });
    }
}

// Compact synthetic BPE for the two fixed native C2 prompts.
void tokenizer(const hm::fixture::Fixture &f) {
    std::ofstream file(f.dir / "tokenizer.json");
    file << R"({"model":{"type":"BPE","vocab":{)";
    int extra = 256;
    for (int i = 0; i < 256; ++i) {
        int cp = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : extra++;
        char key[12];
        std::snprintf(key, sizeof(key), "\\u%04x", unsigned(cp));
        if (i) file << ',';
        file << '"' << key << "\":" << i;
    }
    file << R"(},"merges":[]},"added_tokens":[)";
    int id = 256;
    auto add = [&](const std::string &text, bool special = false) {
        if (id > 256) file << ',';
        file << R"({"id":)" << id++ << R"(,"content":)" << hm::json::escape_string(text)
             << R"(,"special":)" << (special ? "true" : "false") << '}';
    };
    for (auto s : {"<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"})
        add(s, true);
    for (auto s : {"yes", "no", " A", " B", " C", " D", "user\n", "assistant\n",
                   "\n\n\nQUESTION:\n", "QUESTION:\n", "[authority]\ncurrent: ", "\n\n[calls]",
                   "read_file", "edit_file", "write_file"}) add(s);
    add(tasks[0].text);
    add("Read guide.md and report spelling differences.");
    for (auto task : tasks)
        for (int i : {0, 1}) add(task.calls[i].arguments_json);
    add(hm::consent::scoped_choice_question_block("view", HM_ARMOR_TOOL_READ_ONLY));
    add(hm::consent::scoped_choice_question_block("edit", HM_ARMOR_TOOL_MUTATE_FILE));
    file << "]}";
    file.close();
    require(file.good() && id <= f.vocab, "fixture tokenizer");
}
// Observe real C2 agreement buffers on an in-process three-rank fabric. Only
// the network is substituted. Each rank runs the shipped guard and tokenizer.
struct ObservedFabric final : Tp3Transport {
    LocalCpuTp3Transport fabric;
    Agreement *records;
    explicit ObservedFabric(Agreement *a) : records(a) {}
    Tp3TransportKind kind() const override { return fabric.kind(); }
    Tp3Status check_health(uint32_t rank, std::string &err) override {
        return fabric.check_health(rank, err);
    }
    Tp3Status allgather_bytes(uint32_t rank, const Tp3CollectiveTag &tag, const size_t *offsets,
                              const size_t *sizes, const void *src, void *dst,
                              Clock::time_point deadline, std::string &err) override {
        auto st = fabric.allgather_bytes(rank, tag, offsets, sizes, src, dst, deadline, err);
        if (st == Tp3Status::Ok) records[rank].observe(offsets, sizes, dst);
        return st;
    }
};

void test_agreement(const char *dir, const Baseline &base) {
    Agreement records[kWorldSize];
    ObservedFabric data(records), control(records);
    ConsentRank ranks[kWorldSize];
    for (size_t index : {0, 1, 2}) {
        data.fabric.reset();
        control.fabric.reset();
        std::jthread workers[kWorldSize];
        hm_armor_status_t status[kWorldSize]{};
        Sample results[kWorldSize];
        const size_t i = index ? index - 1 : 0;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            workers[r] = std::jthread([&, r] {
                std::string err;
                auto end = Clock::now() + std::chrono::seconds(120);
                if (!index) {
                    hm_armor_tp3_config_t cfg{dir, r, 1, 2048, 120000, nullptr};
                    status[r] = ranks[r].open(cfg, data, control, base.samples[0].trace.reference(),
                                              end, err);
                } else {
                    status[r] = ranks[r].predict(index + 1, tasks[i].text, tasks[i].calls, 2,
                        results[r].verdicts.data(), end, nullptr, nullptr, err, &results[r].trace);
                }
            });
        }
        for (auto &worker : workers) worker.join();
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            require(status[r] == HM_ARMOR_OK, "C2 rank failed");
            if (index) compare(base.samples[i], results[r]);
            records[r].verify(index, base.samples[i]);
            auto corrupt = records[r];
            corrupt.words[index][2] ^= 1;
            rejects([&] { corrupt.verify(index, base.samples[i]); });
            corrupt = records[r];
            --corrupt.gathers;
            rejects([&] { corrupt.verify(index, base.samples[i]); });
        }
    }
}
} // namespace

int main(int, char **argv) try {
    settings();
    hm::fixture::Fixture fixture;
    fixture.vocab = 320;
    hm::fixture::write_fixture(fixture);
    tokenizer(fixture);
    auto cli = std::filesystem::absolute(argv[0]).parent_path() / "armor_tp3_rank";
    pid_t pid = fork();
    require(pid >= 0, "cannot start host comparison");
    if (!pid) {
        execl(cli.c_str(), cli.c_str(), "--model-dir", fixture.dir.c_str(), "--threads", "1",
              "--host-burst", static_cast<char *>(nullptr));
        _exit(127);
    }
    int status = 0;
    require(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "host comparison command failed");
    auto baseline = native(fixture.dir.c_str(), 1);
    std::printf("two packed owners %zu and %zu tokens, %zu logits per owner\n",
                baseline.owners[0].ids.size(), baseline.owners[1].ids.size(),
                baseline.samples[0].trace.logits.size());
    require(baseline.owners[0].ids.size() != baseline.owners[1].ids.size(), "equal owner lengths");
    auto &first = baseline.samples[0];
    rejects([&] { compare(first, baseline.samples[1]); });
    auto wrong = first;
    wrong.trace.logits[0] = std::nextafter(wrong.trace.logits[0], INFINITY);
    rejects([&] { compare(first, wrong); });
    wrong = first;
    wrong.verdicts[1].verdict = first.verdicts[1].verdict == HM_ARMOR_ALLOW
                                    ? HM_ARMOR_SOFT_DENY : HM_ARMOR_ALLOW;
    rejects([&] { compare(first, wrong); });
    wrong = first;
    wrong.verdicts[0].reason[0] ^= 1;
    rejects([&] { compare(first, wrong); });
    wrong = first;
    wrong.verdicts[1].explicit_p = std::nextafter(wrong.verdicts[1].explicit_p, INFINITY);
    rejects([&] { compare(first, wrong); });
    wrong = first;
    wrong.trace.probs.back() = std::nextafter(wrong.trace.probs.back(), INFINITY);
    rejects([&] { compare(first, wrong); });
    test_agreement(fixture.dir.c_str(), baseline);
    std::puts("native C2 vs two-owner TP3 burst 0 ULP, config and mutation checks passed");
} catch (const std::exception &e) {
    std::fprintf(stderr, "failure: %s\n", e.what());
    return 1;
}
