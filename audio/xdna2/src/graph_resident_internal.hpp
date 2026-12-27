#pragma once
#include "graph_resident.hpp"
#include "graph_internal.hpp"
#include <cstdlib>
#include <set>

namespace hm::audio::xdna2::graph {

class ResidentGraph final : public NpuGraph, private RowTransport {
public:
    explicit ResidentGraph(PluginContext &ctx) : ctx(ctx) {}
    ~ResidentGraph() override;
    void initialize(XrtHostApi &, const std::string &model_dir, const std::string &package_dir);
    std::unique_ptr<NpuChunk> open(std::string &err) override;
    bool is_ready() const override;
    uint32_t active_cols() const override;

private:
    struct Panel {
        uint64_t handle;
        resident::Family family;
        uint32_t k, n, padded;
    };
    PluginContext &ctx;
    CombinedAudioBinder binder;
    ResidentPrograms programs;
    CohereWeightPlan plan;
    ResidentBos bos{};
    GemmBank bank;
    std::map<std::string_view, Panel> panels;
    // One serialized queue. Equal-sized operands with the same bank and
    // direction can reuse storage even across logical program aliases.
    std::map<std::pair<unsigned, uint64_t>, uint64_t> scratch;
    std::set<uint64_t> handles;
    uint64_t packet_a = 0, packet_aux = 0, packet_c = 0;
    std::unique_ptr<void, decltype(&std::free)> memory{nullptr, std::free};
    std::unique_ptr<GraphRing> ring;
    std::string why;
    uint64_t reserved = 0;
    bool failed = false;
#ifdef HALOMESH_AUDIO_ALLOW_HOST_ROWOPS
    bool host_rowops = false;
#endif

    void check(hm_audio_status_t st);
    void charge(uint64_t bytes);
    void pace(uint64_t bytes);
    uint64_t allocate(unsigned arg, uint64_t bytes);
    uint64_t operand(unsigned arg, uint64_t bytes);
    void upload(const std::string &model_dir);
    void bind_panels();
    void invalid_reply() override { failed = true; }
    hm_audio_status_t read(uint64_t, uint64_t, Out, std::string &) override;
    hm_audio_status_t submit(const rowops::Input &, const rowops::Aux &,
                             rowops::Output &, std::string &) override;
    hm_audio_status_t project_bias(std::string_view, In, Out, std::string &) override;
    hm_audio_status_t project(std::string_view, const OperationBudgetRequest &,
                              uint32_t, In, std::vector<uint16_t> &, std::string &);
    void dispatch(const Panel &, uint32_t slot, uint32_t padded, In, Out);
};

} // namespace hm::audio::xdna2::graph
