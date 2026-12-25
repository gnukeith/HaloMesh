#pragma once
#include "tp3_model.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace hm::fixture {
using hm::tp3::make_d1_2b_config;

#define C1_CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

struct Fixture {
    std::filesystem::path dir;
    int vocab = 16;

    Fixture() {
        auto path = (std::filesystem::temp_directory_path() / "c1-loader-XXXXXX").string();
        C1_CHECK(mkdtemp(path.data()));
        dir = path;
    }
    ~Fixture() { std::filesystem::remove_all(dir); }

    std::string config() const {
        std::string types;
        for (auto type : make_d1_2b_config().layer_types) {
            if (!types.empty()) types += ',';
            types += type == hm::d1::LayerType::Conv ? "\"conv\"" :
                     type == hm::d1::LayerType::Full ? "\"full_attention\"" : "\"sliding_attention\"";
        }
        return R"({"d1_attention":"set","d1_set_size":16,"text_config":{
            "hidden_size":2048,"intermediate_size":7680,"vocab_size":)" + std::to_string(vocab) + R"(,
            "num_hidden_layers":24,"num_attention_heads":16,"num_key_value_heads":4,
            "head_dim":128,"sliding_window":256,"conv_L_cache":7,"norm_eps":0.00001,
            "use_sandwich_norm":true,"tie_word_embeddings":true,
            "rope_parameters":{"full_attention":{"rope_type":"default","rope_theta":1000000,
            "partial_rotary_factor":0.5},"sliding_attention":{"rope_type":"default","rope_theta":10000}},
            "layer_types":[)" + types + "]}}";
    }

    void write_config(const std::string &data) const {
        std::ofstream file(dir / "config.json");
        C1_CHECK(file << data);
    }
};

// A sparse synthetic file exercises all production tensor names and shapes. Each
// projection has nonzero BF16 rows on every shard, including both sides of the tail.
inline void write_fixture(const Fixture &f) {
    f.write_config(f.config());
    C1_CHECK(std::ofstream(f.dir / "calibration.json") << R"({"default":1.25})");
    std::string header = "{";
    size_t bytes = 0;
    struct Row { size_t offset, count; uint16_t value; };
    std::vector<Row> rows;
    auto tensor = [&](const std::string &name, std::initializer_list<int> shape) {
        const size_t begin = bytes;
        std::string dims;
        size_t count = 1;
        for (int d : shape) {
            if (!dims.empty()) dims += ',';
            dims += std::to_string(d);
            count *= d;
        }
        bytes += count * 2;
        if (begin) header += ',';
        header += "\"model.language_model." + name + ".weight\":{\"dtype\":\"BF16\",\"shape\":[" +
                  dims + "],\"data_offsets\":[" + std::to_string(begin) + "," +
                  std::to_string(bytes) + "]}";
        if (name == "embed_tokens") {
            for (size_t i = 0; i < size_t(f.vocab); ++i)
                rows.push_back({begin + i * 4096, 2048, uint16_t(0x3e80 + 8 * (i % 31))});
        } else if (shape.size() != 2) {
            rows.push_back({begin, count, 0x3f80});
        } else {
            const size_t n = size_t(*shape.begin()), k = count / n;
            for (size_t r = 0; r < n; r += std::max<size_t>(1, n / 12))
                rows.push_back({begin + 2 * r * k, k, uint16_t(0x3980 + r % 127)});
        }
    };
    tensor("embed_tokens", {f.vocab, 2048});
    tensor("embedding_norm", {2048});
    auto cfg = make_d1_2b_config();
    for (int i = 0; i < 24; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        for (auto name : {"operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"})
            tensor(p + name, {2048});
        tensor(p + "feed_forward.w1", {7680, 2048});
        tensor(p + "feed_forward.w2", {2048, 7680});
        tensor(p + "feed_forward.w3", {7680, 2048});
        if (cfg.layer_types[i] == hm::d1::LayerType::Conv) {
            tensor(p + "conv.in_proj", {6144, 2048});
            tensor(p + "conv.out_proj", {2048, 2048});
            tensor(p + "conv.conv", {2048, 1, 7});
        } else {
            for (auto name : {"self_attn.q_proj", "self_attn.o_proj"}) tensor(p + name, {2048, 2048});
            for (auto name : {"self_attn.k_proj", "self_attn.v_proj"}) tensor(p + name, {512, 2048});
            tensor(p + "self_attn.gate_proj", {16, 2048});
            tensor(p + "self_attn.q_norm", {128});
            tensor(p + "self_attn.k_norm", {128});
        }
    }
    header += '}';
    while (header.size() % 8) header += ' ';
    const uint64_t len = header.size();
    std::ofstream out(f.dir / "model.safetensors", std::ios::binary);
    out.write(reinterpret_cast<const char *>(&len), sizeof(len));
    out << header;
    out.seekp(8 + len + bytes - 1);
    out.put(0);
    for (const Row &row : rows) {
        std::vector<uint16_t> data(row.count, row.value);
        out.seekp(8 + len + row.offset);
        out.write(reinterpret_cast<const char *>(data.data()), 2 * row.count);
    }
    out.close();
    C1_CHECK(out);
}

#undef C1_CHECK
} // namespace hm::fixture
