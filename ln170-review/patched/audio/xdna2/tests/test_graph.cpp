#include "graph.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace hm::audio::xdna2;
using rowops::Op;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

namespace {
struct Trace final : RowTransport {
    XrtAotExecutor &exec;
    explicit Trace(XrtAotExecutor &e) : exec(e) {}
    std::map<Op, unsigned> counts;
    std::vector<unsigned> causal;
    unsigned head = 0, ctc_layer = 0;
    bool reject = false;
    void report(const char *phase) const {
        constexpr size_t bytes = sizeof(rowops::Input) + sizeof(rowops::Aux) + sizeof(rowops::Output);
        for (auto [op, n] : counts)
            std::printf("%s opcode=%u calls=%u data_bytes=%zu\n", phase, unsigned(op), n, n * bytes);
    }
    uint64_t last_offset = 0;
    size_t calls = 0;
    size_t fail_at = 0;
    hm_audio_status_t read(uint64_t handle, uint64_t off, std::span<uint16_t> dst,
                           std::string &err) override {
        uint64_t bytes;
        CHECK(exec.find_bo_size(handle, bytes) && validate_bo_range(bytes, off, dst.size_bytes(), err));
        last_offset = off;
        std::fill(dst.begin(), dst.end(), 0x3f80);
        return HM_AUDIO_OK;
    }
    hm_audio_status_t submit(const rowops::Input &in, const rowops::Aux &aux,
                             rowops::Output &out, std::string &) override {
        auto c = in.command;
        CHECK(rowops::valid_command(c));
        ++counts[c.op];
        if (++calls == fail_at) return HM_AUDIO_ERR_BACKEND;
        if (c.op == Op::Scale96 || c.op == Op::Scale128) head = c.op == Op::Scale96 ? 96 : 128;
        if (c.op == Op::Softmax) {
            CHECK(head && c.valid == c.width);
            if (head == 128) causal.push_back(c.width);
            head = 0;
        }
        if (c.op == Op::LinearBias) {
            CHECK(in.x[c.width] == 0x3f80 && aux.y[c.width * c.valid - 1] == 0x3f80);
            if (c.width == 9 && counts[Op::LinearBias] == 1)
                CHECK(!in.x[0] && in.x[4] == 0x3f81 && !in.x[7]);
        }
        if (c.op == Op::Embedding) {
            const auto &word = exec.weight_plan().decoder_lm_head.front();
            CHECK(last_offset == word.bo_offset + 16384ull * (c.token / 8));
            CHECK(aux.y[8191] == 0x3f80 && c.token < 16384);
            if (reject) return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (c.op == Op::Argmax && c.width == 14965) ctc_layer = counts[Op::HalfResidual] / 2;
        out.reply = {rowops::Status::Ok, c.op, rowops::output_count(c),
                     c.op == Op::Argmax ? (c.width == 14965 ? 22u : 42u) : 0u, {}};
        std::fill_n(out.data, out.reply.count, 0x3f80);
        return HM_AUDIO_OK;
    }
};
} // namespace

void test_graph(XrtAotExecutor &exec, GemmBank &bank, const ResidentBos &bos, GraphTables tables) {
    Trace trace(exec);
    std::unique_ptr<void, decltype(&std::free)> mem(
        std::aligned_alloc(64, kActivationKvRingBytes), std::free);
    CHECK(mem);
    GraphRing ring({static_cast<uint16_t *>(mem.get()), kActivationKvRingBytes / 2});
    std::vector<uint16_t> enc(438 * 192), dec(4096 * 256), lut(4096), sigmoid(8192);
    if (tables.rope96.empty()) tables = {enc, dec, lut, sigmoid};
    std::string err;
    auto make = [&] { return make_graph_chunk(exec, bank, bos, ring, trace, tables, err); };
    CHECK(!make_graph_chunk(exec, bank, bos, ring, trace, {}, err));
    auto invalid = bos;
    invalid[1] = invalid[0];
    CHECK(!make_graph_chunk(exec, bank, invalid, ring, trace, tables, err));
    auto chunk = make();
    CHECK(chunk && !make());
    BucketSelection sel{};
    CHECK(select_bucket(2, 1, 512, sel, err));
    std::vector<uint16_t> mel(sel.bucket.mel_frames_cap * 128);
    mel[0] = 0x3f81;
    uint32_t ctc = kInvalidTokenId;
    std::array<uint32_t, 8> tokens{1, 2, 3, 4, 5, 6, 7, 16383}, ids{};
    auto decode = [&](unsigned pos, unsigned n) {
        return chunk->decode(pos, std::span(tokens).first(n), std::span(ids).first(n), err);
    };
    CHECK(decode(0, 1) == HM_AUDIO_ERR_INVALID);
    CHECK(chunk->encode(sel, mel, {}, err) == HM_AUDIO_ERR_INVALID);
    if (chunk->encode(sel, mel, {&ctc, 1}, err) != HM_AUDIO_OK) {
        std::fprintf(stderr, "encode: %s\n", err.c_str());
        std::abort();
    }
    std::printf("host graph, one valid frame: %zu row commands before decoder\n", trace.calls);
    CHECK(ctc == 22 && trace.ctc_layer == 9 && trace.counts[Op::HalfResidual] == 48);
    CHECK(trace.counts[Op::Rope] == 24 * 16 && trace.counts[Op::BatchNorm] == 24);
    CHECK(trace.counts[Op::Glu] == 24 && trace.counts[Op::SwiGlu] == 48);
    CHECK(chunk->encode(sel, mel, {&ctc, 1}, err) == HM_AUDIO_ERR_INVALID);
    trace.report("encoder");
    CHECK(decode(1, 1) == HM_AUDIO_ERR_INVALID);
    CHECK(decode(0, 6) == HM_AUDIO_OK && ids[5] == 42);
    CHECK(trace.counts[Op::Rope] == 24 * 16 + 4 * 6 * (8 + 4));
    trace.counts.clear();
    CHECK(decode(6, 8) == HM_AUDIO_OK && ids[7] == 42);
    trace.report("verify8");
    trace.causal.clear();
    CHECK(decode(8, 2) == HM_AUDIO_OK);
    CHECK(std::count(trace.causal.begin(), trace.causal.end(), 9u) == 32);
    CHECK(std::count(trace.causal.begin(), trace.causal.end(), 10u) == 32);
    CHECK(std::count(trace.causal.begin(), trace.causal.end(), 1u) == 64);
    CHECK(decode(11, 1) == HM_AUDIO_ERR_INVALID && decode(UINT32_MAX, 1) == HM_AUDIO_ERR_INVALID);
    trace.reject = true;
    ids[0] = 123;
    CHECK(decode(10, 1) == HM_AUDIO_ERR_NPU_UNAVAILABLE && ids[0] == 123);
    CHECK(decode(10, 1) != HM_AUDIO_OK);
    chunk.reset();
    trace.reject = false;
    trace.fail_at = trace.calls + 1;
    chunk = make();
    CHECK(chunk && chunk->encode(sel, mel, {&ctc, 1}, err) == HM_AUDIO_ERR_BACKEND);
    CHECK(ctc == 22 && decode(0, 1) == HM_AUDIO_ERR_INVALID);
    chunk.reset();
    auto lease = ring.acquire();
    CHECK(lease && !lease->self(0, false, 14).back() && !lease->cross(0, true, 1).front());
}
