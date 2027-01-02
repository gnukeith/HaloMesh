#include "df.hpp"
#include "runtime_internal.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace df::detail;
// Simulate the two top-k passes with the runtime's actual 16-bit column keys.
// Deliberately reverse local output order to model unordered device writes.
static bool check_candidates() {
    std::vector<float> logits(Vocab);
    std::vector<unsigned> ref(Vocab), local(Width), ids(Shards * Top), best(ids.size());
    for (unsigned fixture = 0; fixture < 4; ++fixture) {
        for (unsigned id = 0; id < Vocab; ++id) {
            if (fixture == 0) logits[id] = (id % 2 ? -0.f : +0.f);
            if (fixture == 1) logits[id] = float(id);
            if (fixture == 2) logits[id] = float(int(id * 71 % 137) - 41);
            if (fixture == 3) logits[id] = id % Width == Width - 1 ? 1.f : -1.f;
        }
        std::iota(ref.begin(), ref.end(), 0u);
        std::partial_sort(ref.begin(), ref.begin() + Top, ref.end(), [&](auto a, auto b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        for (unsigned g = 0; g < Shards; ++g) {
            std::iota(local.begin(), local.end(), 0u);
            std::partial_sort(local.begin(), local.begin() + Top, local.end(), [&](auto a, auto b) {
                return hmrt::shortlist_key(logits[g * Width + a], a) >
                       hmrt::shortlist_key(logits[g * Width + b], b);
            });
            std::reverse(local.begin(), local.begin() + Top);
            for (unsigned j = 0; j < Top; ++j)
                ids[g * Top + rank_id(local.data(), local[j])] = g * Width + local[j];
        }
        std::iota(best.begin(), best.end(), 0u);
        std::partial_sort(best.begin(), best.begin() + Top, best.end(), [&](auto a, auto b) {
            return hmrt::shortlist_key(logits[ids[a]], a) > hmrt::shortlist_key(logits[ids[b]], b);
        });
        for (unsigned j = 0; j < Top; ++j)
            if (ids[best[j]] != ref[j]) return false;
    }
    return true;
}

// Exact small integer fixtures. Row zero is poisoned to catch an anchor shift.
static bool check_selector() {
    uint16_t prev[(Top + 1) * Rank], next[Top * Rank];
    float gate[Block * Rank];
    for (unsigned i = 0; i < (Top + 1) * Rank; ++i) prev[i] = hm::bf16(float(int(i % 17) - 7));
    for (unsigned i = 0; i < Top * Rank; ++i) next[i] = hm::bf16(float(int(i % 31) - 16));
    for (unsigned i = 0; i < Block * Rank; ++i) gate[i] = i < Rank ? NAN : float(int(i % 37) - 13);
    unsigned predecessor = Top;
    for (unsigned row = 0; row < Block - 1; ++row) {
        float peak = -INFINITY;
        unsigned winner = 0;
        for (unsigned j = 0; j < Top; ++j) {
            float ref = 0, sum = 0;
            for (unsigned d = 0; d < Rank; ++d)
                ref += hm::expand(prev[predecessor * Rank + d]) * hm::expand(next[j * Rank + d]) *
                       gate[(row + 1) * Rank + d];
            for (unsigned lane = 0; lane < 32; ++lane)
                sum += transition(prev, next, gate, predecessor, j, row, lane);
            if (sum != ref) return false;
            if (sum > peak) {
                peak = sum;
                winner = j;
            }
        }
        predecessor = winner;
    }
    gate[Rank] = INFINITY;
    return !std::isfinite(transition(prev, next, gate, Top, 0, 0, 0));
}

static bool check_math() {
    uint32_t ids[] = {17, 27, 39, 49}, changed[] = {17, 3, 39, 49};
    if (reusable(ids, 3, ids, 2) || reusable(ids, 3, changed, 3) || reusable(ids, 3, ids, 4) != 3 ||
        reusable(ids, 3, ids, 3) != 3)
        return false;
    std::vector<float> x(Block * D), coeff(Block * Dyn);
    std::vector<uint16_t> y(Block * D), base(4 * D);
    for (unsigned i = 0; i < x.size(); i++) {
        x[i] = float(int(i % 43) - 17);
        y[i] = hm::bf16(x[i]);
    }
    for (unsigned i = 0; i < base.size(); i++) base[i] = hm::bf16(float(int(i % 37) - 11));
    for (unsigned i = 0; i < coeff.size(); i++) coeff[i] = float(int(i % 31) - 23);
    for (unsigned row = 0; row < Block; ++row)
        for (unsigned side = 0; side < 2; ++side)
            for (unsigned ch = 0; ch < D; ++ch) {
                float ref = 0;
                for (unsigned tap = 0; tap <= 1 && tap <= row; ++tap) {
                    float weight = hm::expand(base[(side * 2 + tap) * D + ch]) +
                                   coeff[((row * 2 + side) * 2 + tap) * (D / 16) + ch / 16];
                    ref += weight * x[(row - tap) * D + ch];
                }
                unsigned i = row * D + ch;
                float got = side ? convolution(x.data(), base.data(), coeff.data(), i, 1)
                                 : convolution(y.data(), base.data(), coeff.data(), i, 0);
                if (ref != got) return false;
            }
    return true;
}
int main(int argc, char **argv) {
    if (!check_math()) return 8;
    if (!check_candidates()) return 9;
    if (!check_selector()) return 10;
    for (unsigned i = 0; i < H / 2; ++i)
        if (frequency[i] != float(std::pow(10000.0, -double(i) / 64))) return 7;
    if (argc != 2) return 2;
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    if (file.tellg() != sizeof(Model)) return 3;
    file.seekg(0);
    uint64_t len{};
    file.read(reinterpret_cast<char *>(&len), 8);
    if (len != sizeof(Model::header) - 8) return 4;
    std::string header(len, ' ');
    if (!file.read(header.data(), len)) return 5;
    unsigned checked = 0;
    auto check = [&](std::string key, const char *dims, size_t offset, size_t bytes) {
        offset -= sizeof(Model::header);
        auto field = "\"" + key + "\":{\"dtype\":\"BF16\",\"shape\":[" + dims +
                     "],\"data_offsets\":[" + std::to_string(offset) + "," +
                     std::to_string(offset + bytes) + "]}";
        if (header.find(field) == std::string::npos)
            std::fprintf(stderr, "mismatch %s\n", key.c_str());
        else
            ++checked;
    };
#define MODEL(field, name, dims) check(name, dims, offsetof(Model, field), sizeof(Model::field))
    MODEL(selector, "candidate_selector.hidden_projection.weight", "256,3072");
    MODEL(prev, "candidate_selector.predecessor_codebook", "262144,256");
    MODEL(next, "candidate_selector.successor_codebook", "262144,256");
    MODEL(fc, "fc.weight", "3072,15360");
    MODEL(hidden_norm, "hidden_norm.weight", "3072");
    MODEL(norm, "norm.weight", "3072");
    for (unsigned i = 0; i < 5; ++i) {
        std::string prefix = "layers." + std::to_string(i) + ".";
        size_t base = offsetof(Model, layers) + i * sizeof(Layer);
#define LAYER(field, name, dims)                                                                   \
    check(prefix + name, dims, base + offsetof(Layer, field), sizeof(Layer::field))
        LAYER(attn_base, "attention_conv.base_kernel", "2,2,3072");
        LAYER(attn_proj, "attention_conv.kernel_projection.weight", "768,3072");
        LAYER(input_norm, "input_layernorm.weight", "3072");
        LAYER(down, "mlp.down_proj.weight", "3072,6144");
        LAYER(gate, "mlp.gate_proj.weight", "6144,3072");
        LAYER(up, "mlp.up_proj.weight", "6144,3072");
        LAYER(ffn_base, "mlp_conv.base_kernel", "2,2,3072");
        LAYER(ffn_proj, "mlp_conv.kernel_projection.weight", "768,3072");
        LAYER(ffn_norm, "post_attention_layernorm.weight", "3072");
        LAYER(kn, "self_attn.k_norm.weight", "128");
        LAYER(k, "self_attn.k_proj.weight", "256,3072");
        LAYER(o, "self_attn.o_proj.weight", "3072,2048");
        LAYER(qn, "self_attn.q_norm.weight", "128");
        LAYER(q, "self_attn.q_proj.weight", "2048,3072");
        LAYER(v, "self_attn.v_proj.weight", "256,3072");
    }
    if (checked != 81) return 6;
    std::printf("Checked %u BF16 tensors, cache, RoPE, convolutions, top-32 and selector\n",
                checked);
}
