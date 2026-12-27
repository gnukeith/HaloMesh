#include "halomesh_json.hpp"
#include "../src/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);      \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (false)

namespace {

// Use the byte itself as the ID, with deliberately sparse IDs for merged tokens.
std::string tokenizer_json(std::string_view merges) {
    std::string json = R"({"model":{"type":"BPE","vocab":{)";
    int next = 256;
    for (int byte = 0; byte < 256; ++byte) {
        const int cp = byte < 33 || (byte > 126 && byte < 161) || byte == 173 ? next++ : byte;
        std::string symbol;
        if (cp < 128) {
            symbol += char(cp);
        } else {
            symbol += char(0xc0 | (cp >> 6));
            symbol += char(0x80 | (cp & 63));
        }
        json += hm::json::escape_string(symbol) + ":" + std::to_string(byte) + ",";
    }
    json += R"("ab":300,"bc":70000,"aa":301,"aaaa":302,"abab":303,"a1":304,"ĠA":305},"merges":)";
    json += merges;
    json += R"(},"added_tokens":[{"id":401,"content":"<a>"},{"id":402,"content":"<a>b"}]})";
    return json;
}

} // namespace

int main() {
    hm::tok::Tokenizer tok;
    std::string err;
    const auto ranked = R"(["b c","a b","a a","aa aa","ab ab","a 1","Ġ A","b c"])";
    CHECK(tok.load_json(tokenizer_json(ranked), err));
    CHECK(tok.encode("abc") == std::vector<int>({'a', 70000}));
    CHECK(tok.encode("aaaaa") == std::vector<int>({302, 'a'}));
    CHECK(tok.encode("abab") == std::vector<int>({303}));
    CHECK(tok.encode("zabxababq") == std::vector<int>({'z', 300, 'x', 303, 'q'}));
    CHECK(tok.encode("a1") == std::vector<int>({'a', '1'}));
    CHECK(tok.encode_single(" A") == 305);
    std::vector<int> ids{'a'};
    tok.encode_append("b<a>b<a>ab", ids);
    CHECK(ids == std::vector<int>({'a', 'b', 402, 401, 300}));

    CHECK(tok.load_json(tokenizer_json(R"([["a","b"],["b","c"]])"), err));
    CHECK(tok.encode("abc") == std::vector<int>({300, 'c'}));
    CHECK(tok.load_json(tokenizer_json("[]"), err));
    CHECK(tok.encode("abc") == std::vector<int>({'a', 'b', 'c'}));
    std::puts("tokenizer_merges: ok");
}
