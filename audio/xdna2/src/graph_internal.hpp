#pragma once
#include "graph.hpp"
#include <algorithm>
#include <functional>

namespace hm::audio::xdna2::graph {

using rowops::Op;
using In = std::span<const uint16_t>;
using Out = std::span<uint16_t>;

struct Failure {
    hm_audio_status_t code;
    std::string reason;
};

inline void require(bool ok, const char *msg) {
    if (!ok) throw Failure{HM_AUDIO_ERR_INVALID, msg};
}

class Chunk final : public NpuChunk {
public:
    using Project = std::function<hm_audio_status_t(std::string_view, const OperationBudgetRequest &,
                                                   uint32_t, In, std::vector<uint16_t> &, std::string &)>;
    Chunk(const CohereWeightPlan &, const GemmBank &, ResidentBos, std::unique_ptr<GraphRing::Lease>,
          RowTransport &, GraphTables, Project);
    hm_audio_status_t encode(const BucketSelection &, In, std::span<uint32_t>, std::string &) override;
    hm_audio_status_t decode(uint32_t, std::span<const uint32_t>, std::span<uint32_t>,
                             std::string &) override;
private:
    Project project;
    const GemmBank &bank;
    const ResidentBos bos;
    std::unique_ptr<GraphRing::Lease> lease;
    RowMachine row;
    GraphTables tables;
    std::map<std::string_view, const PlannedTensor *, std::less<>> tensors;
    OperationBudgetRequest budget{};
    uint32_t frames = 0, prefix = 0;
    bool failed = false;
    std::string detail;

    void check(hm_audio_status_t);
    Out lane(unsigned index, size_t words);
    const PlannedTensor &tensor(std::string_view name);
    void read(const PlannedTensor &, size_t start, Out);
    void run(Op, unsigned width, Out, unsigned valid = 0, unsigned token = 0,
             uint32_t *argmax = nullptr);
    void rows(Op, In, Out, unsigned width, In rhs = {}, std::string_view gamma = {});
    void linear(std::string_view, In, Out, bool bias = false);
    void biased(const PlannedTensor &, const PlannedTensor &, In, Out);
    void rotate(Out, unsigned head_dim, unsigned heads, unsigned start);
    void attend(In q, In k, In v, Out out, unsigned d, unsigned kv_heads, bool causal);
    void ffn(Out, const std::string &norm, const std::string &name, bool encoder);
    void argmax(In, std::span<uint32_t>, unsigned vocab);
    void subsample(In, Out);
    void convolution(Out, const std::string &);
    void encode_block(Out, const std::string &);
    void cross_kv(In);
    void decode_block(Out, unsigned layer, unsigned start);
};

} // namespace hm::audio::xdna2::graph
