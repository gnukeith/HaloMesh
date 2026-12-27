#include "../src/runtime_internal.hpp"

// tokenizer.cpp is linkable without the accelerator runtime. These two stubs
// satisfy unused Engine teardown references when this test is built standalone.
namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() {}
void EngramPrefetch::stop() {}
} // namespace hmrt

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

static int g_checks = 0;

static void check(bool ok, const char *expr, int line) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "test_tokenizer.cpp:%d: CHECK failed: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

static constexpr uint32_t kPadId = 2;
static constexpr uint32_t kSentinel = 0xaabbccdd;

static std::array<std::string, 256> byte_symbols() {
    std::array<std::string, 256> out;
    auto put = [](std::string &s, uint32_t cp) {
        if (cp < 0x80) {
            s.push_back(char(cp));
        } else if (cp < 0x800) {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 63)));
        } else if (cp < 0x10000) {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 63)));
            s.push_back(char(0x80 | (cp & 63)));
        } else {
            s.push_back(char(0xF0 | (cp >> 18)));
            s.push_back(char(0x80 | ((cp >> 12) & 63)));
            s.push_back(char(0x80 | ((cp >> 6) & 63)));
            s.push_back(char(0x80 | (cp & 63)));
        }
    };
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = direct ? uint32_t(b) : next++;
        put(out[size_t(b)], cp);
    }
    return out;
}

static std::string json_escape(const std::string &s) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(char(c));
        } else if (c < 0x20) {
            out += "\\u00";
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        } else {
            out.push_back(char(c));
        }
    }
    return out;
}

struct Spec {
    struct Added {
        uint32_t id;
        std::string content;
        bool special;
    };
    std::map<std::string, uint32_t> vocab;
    std::vector<std::pair<std::string, std::string>> merges;
    std::vector<Added> added;
};

static std::string spec_json(const Spec &spec) {
    std::string out = "{\"model\":{\"type\":\"BPE\",\"vocab\":{";
    bool first = true;
    for (const auto &kv : spec.vocab) {
        if (!first) out.push_back(',');
        first = false;
        out.push_back('"');
        out += json_escape(kv.first);
        out += "\":";
        out += std::to_string(kv.second);
    }
    out += "},\"merges\":[";
    for (size_t i = 0; i < spec.merges.size(); ++i) {
        if (i) out.push_back(',');
        out.push_back('"');
        out += json_escape(spec.merges[i].first + " " + spec.merges[i].second);
        out.push_back('"');
    }
    out += "]},\"added_tokens\":[";
    for (size_t i = 0; i < spec.added.size(); ++i) {
        if (i) out.push_back(',');
        const Spec::Added &a = spec.added[i];
        out += "{\"id\":";
        out += std::to_string(a.id);
        out += ",\"content\":\"";
        out += json_escape(a.content);
        out += "\",\"special\":";
        out += a.special ? "true" : "false";
        out.push_back('}');
    }
    out += "]}";
    return out;
}

class TempDir {
    std::filesystem::path path_;

public:
    TempDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "hm_tok_test_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char *made = mkdtemp(buf.data());
        if (!made) throw std::runtime_error("mkdtemp failed");
        path_ = made;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    std::string write(const std::string &name, const std::string &data) const {
        auto path = path_ / name;
        std::ofstream out(path, std::ios::binary);
        out.write(data.data(), std::streamsize(data.size()));
        if (!out) throw std::runtime_error("temp write failed");
        return path.string();
    }
};

static std::string write_spec(const TempDir &dir, const Spec &spec, const std::string &name) {
    return dir.write(name, spec_json(spec));
}

static std::vector<uint32_t> encode_ids(hmrt::Engine &engine, const std::string &text) {
    uint32_t cap = uint32_t(text.size() + 8);
    std::vector<uint32_t> buf(size_t(cap) + 2, kSentinel);
    hm_tokenize_req_t req{reinterpret_cast<const uint8_t *>(text.data()), uint32_t(text.size()), 0,
                          buf.data() + 1, cap};
    hm_tokenize_out_t out{kSentinel, kSentinel};
    CHECK(hmrt::tokenizer_encode(engine, req, &out) == HM_ENGINE_OK);
    CHECK(out.truncated == 0 && out.out_len <= cap);
    CHECK(buf.front() == kSentinel && buf.back() == kSentinel);
    std::vector<uint32_t> ids(buf.begin() + 1, buf.begin() + 1 + out.out_len);
    for (size_t i = size_t(out.out_len) + 1; i <= size_t(cap); ++i) CHECK(buf[i] == kSentinel);
    return ids;
}

static void expect_ids(const Spec &spec, const TempDir &dir, const std::string &name,
                       const std::string &text, const std::vector<uint32_t> &expected) {
    std::string path = write_spec(dir, spec, name + ".json");
    hmrt::Engine engine;
    CHECK(hmrt::tokenizer_load(engine, path.c_str()) == HM_ENGINE_OK);
    auto got = encode_ids(engine, text);
    CHECK(got == expected);
    hmrt::tokenizer_free(engine);
}

static std::vector<uint32_t> naive_reference(const Spec &spec,
                                             const std::array<std::string, 256> &byte_syms,
                                             const std::string &text) {
    std::map<std::string, uint32_t> ranks;
    for (size_t i = 0; i < spec.merges.size(); ++i) {
        std::string key = spec.merges[i].first;
        key.push_back('\0');
        key += spec.merges[i].second;
        ranks.emplace(key, uint32_t(i));
    }
    std::vector<std::string> syms;
    syms.reserve(text.size());
    for (unsigned char c : text) syms.push_back(byte_syms[c]);
    while (syms.size() > 1) {
        uint32_t best = UINT32_MAX;
        size_t pos = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string key = syms[i];
            key.push_back('\0');
            key += syms[i + 1];
            auto it = ranks.find(key);
            if (it != ranks.end() && it->second < best) {
                best = it->second;
                pos = i;
            }
        }
        if (best == UINT32_MAX) break;
        std::string left = syms[pos];
        std::string right = syms[pos + 1];
        std::string merged = left + right;
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] == left && syms[i + 1] == right) {
                next.push_back(merged);
                i += 2;
            } else {
                next.push_back(syms[i]);
                ++i;
            }
        }
        syms.swap(next);
    }
    std::vector<uint32_t> ids;
    ids.reserve(syms.size());
    for (const auto &sym : syms) {
        auto it = spec.vocab.find(sym);
        ids.push_back(it == spec.vocab.end() ? kPadId : it->second);
    }
    return ids;
}

static void test_full_round_before_new_pairs() {
    TempDir dir;
    Spec spec;
    spec.vocab = {{"a", 10}, {"aa", 11}, {"aaa", 12}, {"aaaa", 13}};
    spec.merges = {{"aa", "a"}, {"a", "a"}};
    expect_ids(spec, dir, "round", "aaa", {12});
    expect_ids(spec, dir, "round", "aaaa", {11, 11});
    expect_ids(spec, dir, "round", "aaaaa", {11, 12});
    // Ranking: a a has rank 1, so a a must finish the round before newly
    // formed aa a (rank 0) is considered. Otherwise aaaa becomes aaa + a.
}

static void test_overlap_leftmost() {
    TempDir dir;
    Spec spec;
    spec.vocab = {{"a", 20}, {"aa", 21}};
    spec.merges = {{"a", "a"}};
    expect_ids(spec, dir, "overlap", "aaa", {21, 20});
    expect_ids(spec, dir, "overlap", "aaaa", {21, 21});
    expect_ids(spec, dir, "overlap", "aaaaa", {21, 21, 20});
    expect_ids(spec, dir, "overlap", "a", {20});
}

static void test_unrecognized_intermediates_and_pad() {
    TempDir dir;
    Spec spec;
    spec.vocab = {{"a", 30}, {"b", 31}, {"c", 32}, {"bca", 33}};
    spec.merges = {{"b", "c"}, {"bc", "a"}};
    expect_ids(spec, dir, "intermediate", "bca", {33});
    Spec pad;
    pad.vocab = {{"b", 40}, {"c", 41}};
    pad.merges = {{"b", "c"}};
    expect_ids(pad, dir, "missing-final", "bc", {kPadId});
    expect_ids(pad, dir, "missing-final", "bb", {40, 40});
}

static void test_duplicate_merge_key_keeps_first_rank() {
    TempDir dir;
    Spec spec;
    spec.vocab = {{"a", 50}, {"b", 51}, {"c", 52}, {"ab", 53}, {"bc", 54}, {"abc", 55}};
    spec.merges = {{"a", "b"}, {"b", "c"}, {"a", "b"}, {"ab", "c"}};
    expect_ids(spec, dir, "duplicate", "abc", {55});
    expect_ids(spec, dir, "duplicate", "abcabc", {55, 55});
}

static void test_added_literals() {
    TempDir dir;
    Spec spec;
    spec.vocab = {{"a", 60}, {"b", 61}};
    spec.added = {{100, "<tag>", false}, {101, "<tag>long", false}, {102, "<tc>", false},
                  {103, "<t>", false}, {104, "x", false}, {0, "<s>", true}};
    expect_ids(spec, dir, "added", "<tag>long<tag>", {101, 100});
    expect_ids(spec, dir, "added", "a<tag>b<s>", {60, 100, 61, 0});
    expect_ids(spec, dir, "added", "<tag>long<tag>long", {101, 101});
    expect_ids(spec, dir, "added", "<tc><t><tag>long<tag>x", {102, 103, 101, 100, 104});
    Spec multi;
    auto syms = byte_symbols();
    multi.vocab = {{"a", 110}, {"b", 111}, {"c", 112}, {"d", 113}, {syms[32], 114},
                   {"ab", 115}, {"cd", 116}};
    multi.merges = {{"a", "b"}, {"c", "d"}};
    expect_ids(multi, dir, "multi-piece", "ab cd", {115, 114, 116});
}

static void test_raw_bytes_and_missing_byte() {
    TempDir dir;
    auto syms = byte_symbols();
    Spec spec;
    for (int b = 0; b < 256; ++b)
        if (b != 126) spec.vocab[syms[size_t(b)]] = uint32_t(1000 + b);
    std::string text("a\0\x80\xf0\x9f~", 6);
    std::vector<uint32_t> expected = {1097, 1000, 1128, 1240, 1159, kPadId};
    expect_ids(spec, dir, "bytes", text, expected);
}

static void test_capacity_and_status() {
    TempDir dir;
    Spec spec;
    spec.vocab = {{"a", 70}, {"b", 71}};
    std::string path = write_spec(dir, spec, "capacity.json");
    hmrt::Engine engine;
    CHECK(hmrt::tokenizer_load(engine, path.c_str()) == HM_ENGINE_OK);

    hm_tokenize_out_t out{kSentinel, kSentinel};
    hm_tokenize_req_t empty{};
    CHECK(hmrt::tokenizer_encode(engine, empty, nullptr) == HM_ENGINE_E_INVALID);
    CHECK(out.out_len == kSentinel && out.truncated == kSentinel);
    CHECK(hmrt::tokenizer_encode(engine, empty, &out) == HM_ENGINE_OK);
    CHECK(out.out_len == 0 && out.truncated == 0);
    empty.text_len = 1;
    out = {kSentinel, kSentinel};
    CHECK(hmrt::tokenizer_encode(engine, empty, &out) == HM_ENGINE_E_INVALID);
    CHECK(out.out_len == kSentinel && out.truncated == kSentinel);

    hmrt::Engine absent;
    absent.tok = nullptr;
    const char text[] = "ab";
    hm_tokenize_req_t req{reinterpret_cast<const uint8_t *>(text), 2, 0, nullptr, 0};
    out = {kSentinel, kSentinel};
    CHECK(hmrt::tokenizer_encode(absent, req, &out) == HM_ENGINE_E_TOKENIZER);
    CHECK(out.out_len == 0 && out.truncated == 0);

    for (uint32_t flags : {0u, 1u, UINT32_MAX}) {
        req.flags = flags;
        req.out_ids = nullptr;
        req.out_cap = 0;
        CHECK(hmrt::tokenizer_encode(engine, req, &out) == HM_ENGINE_E_CAPACITY);
        CHECK(out.out_len == 2 && out.truncated == 1);
        uint32_t buf[4] = {kSentinel, kSentinel, kSentinel, kSentinel};
        req.out_ids = buf + 1;
        req.out_cap = 1;
        CHECK(hmrt::tokenizer_encode(engine, req, &out) == HM_ENGINE_E_CAPACITY);
        CHECK(out.out_len == 2 && out.truncated == 1 && buf[0] == kSentinel);
        CHECK(buf[1] == 70 && buf[2] == kSentinel && buf[3] == kSentinel);
        req.out_cap = 2;
        req.out_ids = nullptr;
        CHECK(hmrt::tokenizer_encode(engine, req, &out) == HM_ENGINE_E_INVALID);
        CHECK(out.out_len == 2 && out.truncated == 0);
        req.out_ids = buf + 1;
        CHECK(hmrt::tokenizer_encode(engine, req, &out) == HM_ENGINE_OK);
        CHECK(out.out_len == 2 && out.truncated == 0);
        CHECK(buf[0] == kSentinel && buf[1] == 70 && buf[2] == 71 && buf[3] == kSentinel);
    }
    hmrt::tokenizer_free(engine);

    hmrt::Engine invalid;
    CHECK(hmrt::tokenizer_load(invalid, dir.write("bad.json", "{").c_str()) ==
          HM_ENGINE_E_TOKENIZER);
    CHECK(hmrt::tokenizer_load(invalid, dir.write("bad-merge.json",
          "{\"model\":{\"vocab\":{},\"merges\":[\"bad\"]}}").c_str()) ==
          HM_ENGINE_E_TOKENIZER);
    CHECK(hmrt::tokenizer_load(invalid, dir.write("bad-id.json",
          "{\"model\":{\"vocab\":{\"a\":129280},\"merges\":[]}}").c_str()) ==
          HM_ENGINE_E_TOKENIZER);
    CHECK(hmrt::tokenizer_load(invalid, (dir.write("ok.json", spec_json(spec)) + ".missing").c_str()) ==
          HM_ENGINE_E_TOKENIZER);
}

static Spec random_spec(std::mt19937 &rng) {
    Spec spec;
    const char alphabet[] = {'a', 'b', 'c'};
    std::vector<std::string> tokens;
    for (char c : alphabet) {
        std::string s(1, c);
        spec.vocab[s] = uint32_t(10 + tokens.size());
        tokens.push_back(s);
    }
    uint32_t next_id = 20;
    std::vector<std::pair<std::string, std::string>> candidates;
    for (int k = 0; k < 9; ++k) {
        std::string left = tokens[size_t(rng() % tokens.size())];
        std::string right = tokens[size_t(rng() % tokens.size())];
        candidates.emplace_back(left, right);
        std::string merged = left + right;
        if (merged.size() <= 4 && tokens.size() < 14) tokens.push_back(merged);
        if ((rng() % 3) != 0 && next_id < 110) spec.vocab[merged] = next_id++;
    }
    std::shuffle(candidates.begin(), candidates.end(), rng);
    if (!candidates.empty() && (rng() % 2)) candidates.push_back(candidates.front());
    spec.merges = candidates;
    return spec;
}

static void test_random_parity() {
    TempDir dir;
    auto byte_syms = byte_symbols();
    std::mt19937 rng(0xC0FFEEu);
    for (int spec_index = 0; spec_index < 12; ++spec_index) {
        Spec spec = random_spec(rng);
        std::string path = write_spec(dir, spec, "random-" + std::to_string(spec_index) + ".json");
        hmrt::Engine engine;
        CHECK(hmrt::tokenizer_load(engine, path.c_str()) == HM_ENGINE_OK);
        for (int case_index = 0; case_index < 10; ++case_index) {
            size_t len = size_t(rng() % 32);
            std::string text;
            for (size_t i = 0; i < len; ++i) text.push_back("abc"[rng() % 3]);
            auto got = encode_ids(engine, text);
            auto expected = naive_reference(spec, byte_syms, text);
            CHECK(got == expected);
        }
        hmrt::tokenizer_free(engine);
    }
    // Repeated equal symbols exercise both ordered overlap paths.
    Spec repeat;
    repeat.vocab = {{"a", 80}};
    repeat.merges = {{"a", "a"}, {"aa", "aa"}, {"aa", "a"}, {"aaa", "aaa"}};
    std::string rep_path = write_spec(dir, repeat, "repeat.json");
    hmrt::Engine engine;
    CHECK(hmrt::tokenizer_load(engine, rep_path.c_str()) == HM_ENGINE_OK);
    for (size_t n : {size_t(2), size_t(3), size_t(5), size_t(17), size_t(63), size_t(64),
                     size_t(65), size_t(66), size_t(257)}) {
        std::string text(n, 'a');
        auto got = encode_ids(engine, text);
        CHECK(got == naive_reference(repeat, byte_syms, text));
    }
    hmrt::tokenizer_free(engine);

    Spec sparse;
    sparse.vocab = {{"a", 81}, {"b", 82}, {"aa", 83}};
    sparse.merges = {{"a", "a"}};
    std::string sparse_path = write_spec(dir, sparse, "sparse.json");
    CHECK(hmrt::tokenizer_load(engine, sparse_path.c_str()) == HM_ENGINE_OK);
    std::string spaced = "aabbbbbbbbbbbbbaa";
    CHECK(encode_ids(engine, spaced) == naive_reference(sparse, byte_syms, spaced));
    hmrt::tokenizer_free(engine);
}

static void test_deep_chain() {
    TempDir dir;
    auto syms = byte_symbols();
    Spec spec;
    spec.vocab = {{syms['a'], 400}, {syms['b'], 401}};
    std::string current = syms['a'];
    for (size_t n = 2; n <= 300; ++n) {
        std::string next = current + syms['b'];
        spec.merges.push_back({current, syms['b']});
        current = std::move(next);
        spec.vocab[current] = uint32_t(1000 + n);
    }
    std::string path = write_spec(dir, spec, "deep-chain.json");
    hmrt::Engine engine;
    CHECK(hmrt::tokenizer_load(engine, path.c_str()) == HM_ENGINE_OK);
    for (size_t n : {size_t(64), size_t(65), size_t(128), size_t(300)}) {
        std::string text(n, 'a');
        for (size_t i = 1; i < n; ++i) text[i] = 'b';
        auto got = encode_ids(engine, text);
        CHECK(got == std::vector<uint32_t>{uint32_t(1000 + n)});
    }
    hmrt::tokenizer_free(engine);
}

static void test_width_bounds() {
    // Exact arithmetic at the uint32_t ABI input boundary (4,294,967,295 bytes).
    static_assert(std::is_same_v<decltype(hm_tokenize_req_t::text_len), uint32_t>);
    constexpr uint64_t kMaxText = std::numeric_limits<uint32_t>::max();
    constexpr uint64_t kMaxEncoded = kMaxText * 2;
    constexpr uint64_t kMaxMergedSymbols = kMaxText - 1;
    constexpr uint64_t kMaxSymbolId = 256 + kMaxMergedSymbols - 1;
    constexpr uint64_t kMaxPieces = kMaxText / 2;
    static_assert(kMaxText == 4294967295ull);
    static_assert(kMaxEncoded == 8589934590ull);
    static_assert(kMaxEncoded > uint64_t(UINT32_MAX));
    static_assert(kMaxSymbolId == 4294967549ull);
    static_assert(kMaxSymbolId > uint64_t(UINT32_MAX));
    static_assert(kMaxPieces == 2147483647ull);
    static_assert(kMaxPieces < uint64_t(UINT32_MAX));
    static_assert(kMaxText <= std::numeric_limits<uint32_t>::max());
    CHECK(kMaxText - 1 < uint64_t(UINT32_MAX));          // node index fits below sentinel
    CHECK(kMaxText - 1 + 1 == uint64_t(UINT32_MAX));     // last node index + 1
    CHECK(uint64_t(uint32_t(uint64_t(1) << 31)) == 2147483648ull);
    CHECK(uint64_t(uint32_t(uint64_t(1) << 32)) == 0ull); // old uint32 offset wrap boundary
    CHECK(kMaxEncoded == (uint64_t(UINT32_MAX) << 1));
    CHECK(kMaxText - 2 + 2 == uint64_t(UINT32_MAX));      // generation bound fits uint32
    CHECK(kMaxPieces < uint64_t(UINT32_MAX));            // epoch stays below sentinel
}

int main() {
    test_full_round_before_new_pairs();
    test_overlap_leftmost();
    test_unrecognized_intermediates_and_pad();
    test_duplicate_merge_key_keeps_first_rank();
    test_added_literals();
    test_raw_bytes_and_missing_byte();
    test_capacity_and_status();
    test_random_parity();
    test_deep_chain();
    test_width_bounds();
    std::puts("test_tokenizer: all checks passed");
    return 0;
}
