#include "graph_internal.hpp"
#include <cstring>

namespace hm::audio::xdna2::graph {

Chunk::Chunk(const CohereWeightPlan &plan, const GemmBank &g, ResidentBos b,
             std::unique_ptr<GraphRing::Lease> l, RowTransport &ops, GraphTables t, Project fn)
    : project(std::move(fn)), bank(g), bos(b), lease(std::move(l)), row(ops), tables(t) {
    require(lease && project, "graph requires an exclusive ring and matrix transport");
    require(t.rope96.size() == 438 * 192 && t.rope128.size() == 4096 * 256 &&
            t.silu.size() == 4096 && t.sigmoid.size() == 8192, "incomplete graph tables");
    require(plan.includes_ctc_head && validate_cohere_weight_plan(plan, detail), "invalid graph plan");
    for (auto p : resident_tensors(plan)) {
        require(tensors.emplace(p->name, p).second, "duplicate graph tensor");
    }
}

void Chunk::check(hm_audio_status_t st) {
    if (st != HM_AUDIO_OK) throw Failure{st, detail.empty() ? "native graph dispatch failed" : detail};
}

Out Chunk::lane(unsigned index, size_t words) {
    // 2 MiB lanes for up to 438 x 2304 BF16 activations. Large subsampler
    // intermediates and vocabulary heads use whole banks at separate times.
    constexpr size_t capacity = 1024 * 1024;
    require(index < 32 && words && words <= capacity, "graph activation exceeds lane");
    auto s = lease->activation(0, index * capacity, words);
    require(!s.empty(), "activation region unavailable");
    return s;
}

const PlannedTensor &Chunk::tensor(std::string_view name) {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw Failure{HM_AUDIO_ERR_WEIGHTS, "missing tensor " + std::string(name)};
    return *it->second;
}

void Chunk::read(const PlannedTensor &t, size_t start, Out dst) {
    require(!dst.empty() && start <= t.bytes / 2 && dst.size() <= t.bytes / 2 - start,
            "canonical read exceeds tensor");
    check(row.transport.read(bos[size_t(t.bo)], t.bo_offset + 2 * start, dst, detail));
}

void Chunk::run(Op op, unsigned width, Out dst, unsigned valid, unsigned token, uint32_t *argmax) {
    rowops::Command c{rowops::kVersion, op, width, valid ? valid : width, token, {}};
    check(row.run(c, dst, argmax, detail));
}

void Chunk::rows(Op op, In src, Out dst, unsigned width, In rhs, std::string_view gamma) {
    const unsigned stride = op == Op::Glu ? 2 * width : width;
    require(width && width <= 4096 && dst.size() % width == 0 &&
            src.size() == dst.size() / width * stride && (rhs.empty() || rhs.size() == dst.size()),
            "row shape mismatch");
    const auto *weight = gamma.empty() ? nullptr : &tensor(gamma);
    for (size_t i = 0; i < dst.size(); i += width) {
        row.clear();
        std::copy_n(src.data() + i / width * stride, stride, row.input.x);
        if (!rhs.empty()) std::copy_n(rhs.data() + i, width, row.aux.y);
        if (weight) read(*weight, 0, {row.aux.y, width});
        if (op == Op::SwiGlu || op == Op::Silu)
            std::copy(tables.silu.begin(), tables.silu.end(), row.aux.y + 4096);
        if (op == Op::Glu) std::copy(tables.sigmoid.begin(), tables.sigmoid.end(), row.aux.y);
        run(op, width, dst.subspan(i, width));
    }
}

// The BF16 GEMM output cannot be biased without an extra rounding. LinearBias
// consumes the entire K dimension for every output tile and rounds once.
void Chunk::biased(const PlannedTensor &w, const PlannedTensor &b, In x, Out y) {
    const unsigned k = x.size(), n = y.size();
    require(k && k <= 4096 && n && w.bytes == 2ull * k * n && b.bytes == 2ull * n,
            "invalid biased projection");
    const auto tile = std::min(4096u, 8192u / k);
    for (unsigned j = 0; j < n; j += tile) {
        unsigned count = std::min(tile, n - j);
        row.clear();
        std::copy(x.begin(), x.end(), row.input.x);
        read(b, j, {row.input.x + k, count});
        read(w, size_t(j) * k, {row.aux.y, size_t(count) * k});
        run(Op::LinearBias, k, y.subspan(j, count), count);
    }
}

void Chunk::linear(std::string_view name, In x, Out y, bool bias) {
    const auto &w = tensor(std::string(name) + ".weight");
    const auto n = w.shape[0];
    require(n != 0, "empty projection");
    const auto k = uint32_t(w.bytes / (2ull * n));
    require(k && x.size() % k == 0 && x.size() / k * n == y.size() &&
            w.bytes == 2ull * n * k, "projection dimensions disagree");
    const unsigned m = x.size() / k;
    if (bias) {
        if (!bank.fused.empty()) {
            require(bank.fused.contains(w.name), "missing fused projection");
            check(row.transport.project_bias(w.name, x, y, detail));
            if (std::any_of(y.begin(), y.end(),
                            [](uint16_t bits) { return (bits & 0x7f80u) == 0x7f80u; }))
                throw Failure{HM_AUDIO_ERR_BACKEND, "non-finite fused projection output"};
            return;
        }
        const auto &b = tensor(std::string(name) + ".bias");
        for (unsigned i = 0; i < m; ++i)
            biased(w, b, x.subspan(i * k, k), y.subspan(i * n, n));
        return;
    }
    struct PackedResult {
        std::vector<uint16_t> bits;
        ~PackedResult() { if (!bits.empty()) ::explicit_bzero(bits.data(), bits.size() * 2); }
    } out;
    check(project(w.name, budget, m, x, out.bits, detail));
    require(out.bits.size() == y.size(), "short projection readback");
    if (std::any_of(out.bits.begin(), out.bits.end(),
                    [](uint16_t bits) { return (bits & 0x7f80u) == 0x7f80u; }))
        throw Failure{HM_AUDIO_ERR_BACKEND, "non-finite projection output"};
    std::copy(out.bits.begin(), out.bits.end(), y.begin());
}

void Chunk::argmax(In logits, std::span<uint32_t> ids, unsigned vocab) {
    require(logits.size() == ids.size() * vocab && vocab <= 16384, "invalid logit dimensions");
    for (size_t i = 0; i < ids.size(); ++i) {
        row.clear();
        std::copy_n(logits.data() + i * vocab, vocab, row.input.x);
        run(Op::Argmax, vocab, {}, vocab, 0, &ids[i]);
    }
}

void Chunk::ffn(Out x, const std::string &norm, const std::string &name, bool encoder) {
    const unsigned width = encoder ? 768 : 1024, inner = width * 3;
    auto a = lane(1, x.size()), gate = lane(2, 3 * x.size()), up = lane(3, gate.size());
    rows(Op::RmsNorm, x, a, width, {}, norm + ".weight");
    linear(name + ".gate_proj", a, gate, encoder);
    linear(name + ".up_proj", a, up, encoder);
    rows(Op::SwiGlu, gate, gate, inner, up);
    linear(name + ".down_proj", gate, a, encoder);
    rows(encoder ? Op::HalfResidual : Op::Residual, x, x, width, a);
}

} // namespace hm::audio::xdna2::graph

namespace hm::audio::xdna2 {
std::unique_ptr<NpuChunk> make_graph_chunk(XrtAotExecutor &exec, const GemmBank &bank, ResidentBos bos,
                                           GraphRing &ring, RowTransport &rows, GraphTables tables,
                                           std::string &err) {
    try {
        graph::require(exec.is_ready() && exec.weights_resident() && !exec.faulted(),
                       "graph requires a healthy resident executor");
        const auto &plan = exec.weight_plan();
        for (const auto &bo : plan.bos) {
            if (!bo.used_bytes) continue;
            uint64_t bytes = 0;
            auto handle = bos[size_t(bo.id)];
            graph::require(exec.find_bo_size(handle, bytes) && bytes == bo.bo_bytes &&
                    std::count(bos.begin(), bos.end(), handle) == 1, "invalid canonical weight BO");
        }
        auto project = [&exec, &bank](std::string_view name, const OperationBudgetRequest &budget,
                                      uint32_t m, graph::In x, std::vector<uint16_t> &out, std::string &why) {
            return bank.project(exec, name, budget, m, x, out, why);
        };
        return std::make_unique<graph::Chunk>(plan, bank, bos, ring.acquire(), rows, tables, project);
    } catch (const graph::Failure &f) {
        err = f.reason;
    } catch (const std::exception &e) {
        err = e.what();
    }
    return {};
}
} // namespace hm::audio::xdna2
