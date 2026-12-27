#include "../src/graph_resident.hpp"
#include "../kernels/rowops/rowops.cc"
#include "sha256.hpp"
#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE) && defined(HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK)
#include "halomesh_audio_xdna2_abi.h"
#include "halomesh_audio_shared_context_abi.h"
#include <atomic>
#include <array>
#include <limits>
#include <thread>
#include <vector>
extern "C" const hm_audio_npu_vtable_v2_t hm_audio_xdna2_backend_v2;
namespace hm::audio::xdna2::resident_dev_test {
using HostFactory = std::unique_ptr<XrtHostApi> (*)();
void set_host_factory(HostFactory);
}
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <unistd.h>
#include <unordered_map>

using namespace hm::audio::xdna2;
using namespace hm::audio::xdna2::graph;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

namespace {
int g_resident_host_alive = 0;
struct Buffer {
    unsigned arg;
    uint64_t size;
    bool synced = false;
    int canonical = -1;
    ShapeKey shape{};
    bool packet = false;
};

// No arithmetic oracle. Simulate sparse canonical pages, check the real
// switch/BO protocol and script outputs at the host API boundary only.
struct ResidentHost final : XrtHostApi {
    CohereWeightPlan plan;
    std::map<uint64_t, Buffer> buffers;
    std::map<std::pair<unsigned,uint64_t>, uint32_t> tags;
    std::map<uint16_t, std::pair<resident::Matrix, uint16_t>> matrices;
    std::map<std::string, ShapeKey> switches;
    std::set<rowops::Op> seen;
    std::set<uint32_t> enc_m;
    uint64_t next = 0, pages = 0, loaded = 0, run_bytes = 0, staged = 0, now = 1;
    unsigned loads = 0, unloads = 0, instructions = 0, canonical = 0, synced = 0;
    unsigned projections = 0, biased = 0, packets = 0, bias_calls = 0, gemms = 0;
    unsigned cols = 2;
    bool probe = false, busy = false, complete = false, corrupt_reply = false, fail_upload = false;
    rowops::Command command{};
    uint64_t output = 0;
    int next_token = 3;
    uint32_t decoder_argmax_calls = 0;
    uint32_t non_eos_decoder_argmax_count = 0;

    explicit ResidentHost(const std::string &dir) {
        ++g_resident_host_alive;
        std::string err;
        CHECK(build_cohere_weight_plan(true, plan, err));
        auto tensors = resident_tensors(plan);
        std::reverse(tensors.begin(), tensors.end());
        for (uint32_t i = 0; i < tensors.size(); ++i)
            tags[{unsigned(tensors[i]->bo), tensors[i]->bo_offset}] = 0x7fc00000u + i;
        auto tag = [&](const PlannedTensor &t) { return uint16_t(tags.at({unsigned(t.bo), t.bo_offset})); };
        std::map<std::string, BiasPair, std::less<>> pairs;
        CHECK(plan_bias_pairs(plan, pairs, err));
        for (auto t : tensors) {
            const auto it = pairs.find(t->name);
            const bool bias = it != pairs.end();
            if (!bias && t->rank != 2 && !(t->rank == 3 && t->shape[2] == 1)) continue;
            using enum resident::Family;
            resident::Matrix m{bias ? Bias : t->bo == WeightBoId::DecStep ? Decoder : Encoder,
                               16, bias ? it->second.k : t->shape[1],
                               t->shape[0] == 14965 ? 15104u : t->shape[0]};
            CHECK(m.valid() && matrices.emplace(tag(*t), std::pair{m, bias ? tag(*it->second.bias) : 0}).second);
        }
        for (const auto &key : resident_shapes()) {
            std::string digest;
            CHECK(sha256_file_hex(dir + "/resident/" + program_name(key) + ".switches", digest, err));
            // Encoder and decoder M16/K1024/N1024 have identical transactions.
            if (switches.contains(digest))
                CHECK(key[1] == 16 && key[2] == 1024 && key[3] == 1024);
            switches[digest] = key;
        }
        std::string digest;
        CHECK(sha256_file_hex(dir + "/resident/rowops.switches", digest, err));
        switches[digest] = {7,0,0,0};
    }
    ~ResidentHost() override { --g_resident_host_alive; }
    hm_audio_status_t initialize_device(uint32_t i, std::string &) override {
        CHECK(!i && !loads);
        return HM_AUDIO_OK;
    }
    void shutdown_device() override { CHECK(buffers.empty() && unloads == loads); }
    hm_audio_status_t load_unit(const std::string &, const std::string &seed, const std::string &name,
                                uint64_t &unit, HostUnitInfo &info, std::string &) override {
        CHECK(!loads && name == "HM_AUDIO" && seed.ends_with("resident/rowops.switches"));
        unit = 77;
        ++loads;
        info.kernel_name = name;
        info.arg_count = 6;
        info.arg_metadata_known = true;
        info.arg_is_buffer = {false,true,false,true,true,true};
        info.arg_group_ids = {-1,1,-1,3,4,5};
        info.partition_cols = cols;
        return HM_AUDIO_OK;
    }
    void unload_unit(uint64_t unit) override {
        CHECK(unit == 77 && !busy && buffers.empty());
        ++unloads;
    }
    hm_audio_status_t create_bo(uint64_t, uint32_t, uint64_t, bool, uint64_t &, std::string &) override {
        std::abort();
    }
    hm_audio_status_t create_bo_ex(uint64_t unit, uint32_t arg, uint64_t bytes, KernelBoFlag flag,
                                   uint64_t &id, std::string &) override {
        CHECK(unit == 77 && flag == (arg == 1 ? KernelBoFlag::Cacheable : KernelBoFlag::HostOnly));
        id = ++next;
        auto &b = buffers.emplace(id, Buffer{arg,bytes}).first->second;
        if (!probe && arg == 4 && canonical < 4) {
            CHECK(bytes == plan.bos[canonical].bo_bytes);
            b.canonical = canonical++;
        }
        pages += pinned_size(bytes);
        return HM_AUDIO_OK;
    }
    void destroy_bo(uint64_t id) override { CHECK(!busy && buffers.erase(id) == 1); }
    hm_audio_status_t write_bo(uint64_t id, uint64_t off, const void *data, size_t n,
                               std::string &) override {
        auto &b = buffers.at(id);
        CHECK(!busy && !b.synced && n && off <= b.size && n <= b.size-off);
        if (b.canonical >= 0) {
            auto it = tags.find({b.canonical, off});
            if (it != tags.end()) CHECK(n >= 4 && !std::memcmp(data, &it->second, 4));
            staged += n;
        } else if (b.arg == 1) {
            CHECK(!off && n == b.size);
            b.shape = switches.at(sha256_hex(static_cast<const uint8_t *>(data), n));
            ++instructions;
        } else if (!probe && b.arg == 4 && n != sizeof(rowops::Aux)) {
            CHECK(synced == 4 && !off && n == b.size);
            const auto *bits = static_cast<const uint16_t *>(data);
            const auto &[m, tag] = matrices.at(bits[0]);
            CHECK(m.b_bytes() == n && bits[m.b(1, 0)] == 0x7fc0 && bits[m.bias(0)] == tag);
            CHECK(bits[m.bias(1)] == (m.family == resident::Family::Bias ? 0x7fc0 : 0));
            if (m.k > 64) CHECK(!bits[4096]);
            b.shape = {m.family == resident::Family::Bias ? 8u : m.family == resident::Family::Decoder ? 6u : 0u,
                       16, uint32_t(m.k), uint32_t(m.n)};
            biased += b.shape[0] == 8;
            matrices.erase(bits[0]);
            ++projections;
        } else if (b.arg == 3 && n == sizeof(rowops::Input)) {
            std::memcpy(&command, data, sizeof(command));
            CHECK(rowops::valid_command(command));
            seen.insert(command.op);
        } else if (b.arg == 4 && n == sizeof(rowops::Aux)) {
            auto bytes = static_cast<const uint8_t *>(data);
            if (command.op == rowops::Op::Silu || command.op == rowops::Op::SwiGlu)
                CHECK(sha256_hex(bytes + 8192, 8192) ==
                      "018bf7215ca6a58b4280280e511ef2ee373c465405be2433232899099fbdc904");
            if (command.op == rowops::Op::Glu)
                CHECK(sha256_hex(bytes, 16384) ==
                      "c3846d9cd3eb0ad3a7fae76ac25caad7e74d4ecbea29898acafc655ca8881d4e");
        }
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t id, DmaDirection dir, uint64_t off, uint64_t n,
                              std::string &) override {
        auto &b = buffers.at(id);
        CHECK(!b.synced && !off && n && n <= b.size);
        CHECK(dir == (b.arg == 5 ? DmaDirection::FromDevice : DmaDirection::ToDevice));
        if (b.canonical >= 0) {
            CHECK(n == plan.bos[b.canonical].used_bytes && staged == plan.resident_weight_bytes);
            if (fail_upload) return HM_AUDIO_ERR_BACKEND;
            ++synced;
        } else CHECK(n == b.size);
        if (b.arg == 5) CHECK(complete && output == id);
        if (b.arg == 1 || (b.arg == 4 && b.size != sizeof(rowops::Aux))) loaded += n;
        else run_bytes += n;
        b.synced = true;
        return HM_AUDIO_OK;
    }
    hm_audio_status_t launch(uint64_t unit, const KernelAbi &abi, const KernelInvocation &call,
                             uint64_t &run, std::string &) override {
        CHECK(!busy && unit == 77 && abi.kernel_name == "HM_AUDIO" && call.scalars[0].value == 3);
        auto &instr = buffers.at(call.buffers[0].bo_handle);
        auto &a = buffers.at(call.buffers[1].bo_handle);
        auto &b = buffers.at(call.buffers[2].bo_handle);
        output = call.buffers[3].bo_handle;
        auto &c = buffers.at(output);
        CHECK(instr.synced && instr.size == call.scalars[1].value * 4 && a.synced && b.synced && !c.synced);
        c.packet = instr.shape[0] == 7;
        if (c.packet) {
            CHECK(a.size == sizeof(rowops::Input) && b.size == sizeof(rowops::Aux) &&
                  c.size == sizeof(rowops::Output));
            b.synced = false;
            ++packets;
        } else {
            auto m = matrix_spec(instr.shape);
            CHECK(a.size == m.a_bytes() && b.size == m.b_bytes() && c.size == m.c_bytes());
            CHECK(b.shape[2] == m.k && b.shape[3] == m.n);
            CHECK((b.shape[0] == 8) == (instr.shape[0] == 8));
            if (b.shape[0] == 0) enc_m.insert(m.m);
            if (b.shape[0] == 6) CHECK(m.m == 16);
            bias_calls += b.shape[0] == 8;
            c.shape = instr.shape;
            ++gemms;
        }
        a.synced = complete = false;
        busy = true;
        run = 1;
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t, uint32_t, std::string &) override {
        CHECK(busy && !complete);
        complete = true;
        return HostWaitResult::Completed;
    }
    hm_audio_status_t abort_run(uint64_t, std::string &) override { std::abort(); }
    HostWaitResult drain_run(uint64_t, uint32_t, std::string &) override { std::abort(); }
    void release_run(uint64_t) override { CHECK(busy && complete); busy = false; }
    hm_audio_status_t read_bo(uint64_t id, uint64_t off, void *dst, size_t n, std::string &) override {
        auto &b = buffers.at(id);
        CHECK(b.synced && off <= b.size && n <= b.size - off);
        if (b.canonical >= 0) {
            std::memset(dst, 0, n);
            auto it = tags.find({b.canonical, off});
            if (it != tags.end()) std::memcpy(dst, &it->second, std::min<size_t>(4,n));
            return HM_AUDIO_OK;
        }
        CHECK(!busy && complete && !off && output == id && n == b.size);
        if (b.packet) {
            rowops::Output r{};
            r.reply = {rowops::Status::Ok, command.op, rowops::output_count(command), 0, {}};
            if (command.op == rowops::Op::Argmax) {
                if (command.width == 14965) {
                    r.reply.argmax_id = kDefaultCtcBlankId;
                } else {
                    const uint32_t call_idx = decoder_argmax_calls++;
                    r.reply.argmax_id =
                        call_idx < non_eos_decoder_argmax_count ? 10 : next_token;
                }
            }
            if (corrupt_reply) ++r.reply.count;
            std::fill_n(r.data, rowops::output_count(command), 0x3f80);
            std::memcpy(dst, &r, n);
        } else {
            auto bits = static_cast<uint16_t *>(dst);
            std::fill_n(bits, n / 2, 0x3f80);
            auto m = matrix_spec(b.shape);
            // Padded CTC channels must never reach argmax or finite checks.
            if (m.n == 15104) bits[m.c(0,14965)] = 0x7fc0;
        }
        b.synced = false;
        return HM_AUDIO_OK;
    }
};

// Protocol coverage for aliases the model itself never selects. Use a
// separate, short-lived binder and zero BF16 operands, never two live units.
void exercise_programs(const std::string &dir) {
    ResidentHost host(dir);
    host.probe = true;
    CombinedAudioBinder binder;
    binder.set_host_api(&host);
    std::string err;
    CHECK(binder.open_resident_package(dir, err) == HM_AUDIO_OK);
    ResidentPrograms p;
    CHECK(p.resolve(binder, err));
    CHECK(p.instruction_bytes == host.loaded && p.instruction_pages == host.pages);
    auto alloc = [&](unsigned arg, size_t bytes) {
        uint64_t id;
        CHECK(binder.allocate_bo(arg, bytes, KernelBoFlag::HostOnly, id, err) == HM_AUDIO_OK);
        return id;
    };
    std::vector<uint16_t> data;
    auto zero = [&](uint64_t id, size_t bytes) {
        data.assign(bytes / 2, 0);
        CHECK(binder.write_bo(id, 0, data.data(), bytes, err) == HM_AUDIO_OK);
    };
    uint64_t tiles = 0;
    std::map<ShapeKey, uint64_t> panels;
    for (const auto &[key, id] : p.ids) {
        auto m = matrix_spec(key);
        auto a = alloc(3, m.a_bytes()), c = alloc(5, m.c_bytes());
        ShapeKey signature{key[0] < 6 ? 0u : key[0], 16, key[2], key[3]};
        auto &b = panels[signature];
        if (!b) {
            b = alloc(4, m.b_bytes());
            host.buffers.at(b).shape = signature;
            zero(b, m.b_bytes());
        }
        CHECK(binder.bind_gemm_weights(id, b, err) == HM_AUDIO_OK);
        zero(a, m.a_bytes());
        CHECK(binder.dispatch(id, a, b, c, err) == HM_AUDIO_OK);
        data.resize(m.c_bytes()/2);
        CHECK(binder.read_bo(c, 0, data.data(), m.c_bytes(), err) == HM_AUDIO_OK);
        CHECK(binder.release_bo(a, err) == HM_AUDIO_OK && binder.release_bo(c, err) == HM_AUDIO_OK);
        tiles += (m.m / 16) * (m.n / 64);
    }
    CHECK(host.gemms == 101 && host.bias_calls == 48 && binder.matrix_tiles_consumed() == tiles);
    rowops::Input in{};
    rowops::Aux aux{};
    rowops::Output out{};
    const auto a = alloc(3, sizeof(in)), b = alloc(4, sizeof(aux)), c = alloc(5, sizeof(out));
    using enum rowops::Op;
    for (auto op : {Bias, ZeroPad, LinearBias}) {
        in.command = {rowops::kVersion, op, 4, op == Bias ? 4u : 2u, 0, {}};
        CHECK(binder.write_bo(a, 0, &in, sizeof(in), err) == HM_AUDIO_OK);
        CHECK(binder.write_bo(b, 0, &aux, sizeof(aux), err) == HM_AUDIO_OK);
        CHECK(binder.dispatch(p.packet, a, b, c, err) == HM_AUDIO_OK);
        CHECK(binder.read_bo(c, 0, &out, sizeof(out), err) == HM_AUDIO_OK);
        CHECK(out.reply.op == op && out.reply.count == rowops::output_count(in.command));
    }
    CHECK(host.seen.size() == 3 && binder.rowops_packets_consumed() == 3);
    binder.close();
    CHECK(host.loads == 1 && host.unloads == 1 && host.buffers.empty());
    std::printf("Separate protocol test dispatched 101 matrix programs (%llu tiles/worker) and 3 unused packet ops\n",
                (unsigned long long)tiles);
}

// Compact real-arithmetic ResidentGraph parity (zero scripted outputs):
// exercises upload -> bind_panels -> hm_audio_acc packed tile GEMM -> slot-7 hm_rowops
// -> start_chunk -> decode_step (K=1 AR vs K=8 CTC vs forced rejection + NaN fail-closed).
void test_resident_graph_arithmetic_parity(const std::string &dir) {
    auto bf = [](float v) -> uint16_t {
        const uint32_t u = std::bit_cast<uint32_t>(v);
        return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    };
    auto h32 = [](uint32_t a, uint32_t b, uint32_t c) -> uint32_t {
        uint32_t x = a * 0x9e3779b1u ^ b * 0x85ebca77u ^ c * 0xc2b2ae3du;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
        return x ^ (x >> 16);
    };

    char tmpl[] = "/tmp/hm_resident_math_XXXXXX";
    char *mk = ::mkdtemp(tmpl);
    CHECK(mk != nullptr);
    const std::string mdir(mk);
    struct Rm { std::string p; ~Rm() { std::error_code ec; std::filesystem::remove_all(p, ec); } } rm{mdir};

    std::ofstream(mdir + "/config.json") <<
        R"({"model_type":"cohere_asr_v2","dtype":"bfloat16","tie_word_embeddings":true,)"
        R"("encoder_config":{"hidden_size":768,"num_hidden_layers":24,"num_attention_heads":8,)"
        R"("hidden_act":"silu","attention_bias":false,"mlp_bias":true,"qk_norm":true,)"
        R"("rms_norm_eps":2.44140625e-10,"rope_parameters":{"rope_type":"default","rope_theta":10000},)"
        R"("attention_output_bias":true,"convolution_bias":true,"subsampling_conv_kernel_size":3,)"
        R"("subsampling_conv_stride":2,"feed_forward_residual_scale":0.5,"intermediate_size":2304,)"
        R"("conv_kernel_size":9,"subsampling_factor":8,"num_mel_bins":128},)"
        R"("decoder_config":{"vocab_size":16384,"hidden_size":1024,"num_hidden_layers":4,)"
        R"("hidden_act":"silu","attention_bias":false,"mlp_bias":false,"rms_norm_eps":2.44140625e-10,)"
        R"("rope_parameters":{"rope_type":"default","rope_theta":10000},"encoder_hidden_size":768,)"
        R"("max_position_embeddings":4096,"num_attention_heads":8,"num_key_value_heads":4,)"
        R"("head_dim":128,"intermediate_size":3072,"eos_token_id":3},)"
        R"("alignment_head_config":{"word_timestamp_layer":8,"vocab_size":14965,)"
        R"("word_boundary_layer":18,"hidden_size":256,"kernel_size":5}})";
    std::ofstream(mdir + "/processor_config.json")
        << R"({"prompt_slots":{"language":{"values":["en"],"auto":"en"}}})";
    std::filesystem::create_directory(mdir + "/alignment_tokenizer");
    {
        std::ofstream a(mdir + "/alignment_tokenizer/tokenizer.json");
        a << R"({"model":{"vocab":{)";
        for (unsigned i = 1; i < 32; ++i) a << (i > 1 ? "," : "") << "\"▁w" << i << "\":" << i;
        for (unsigned i = 14956; i < 14964; ++i) a << ",\"▁w" << i << "\":" << i;
        a << "}}}";
    }
    {
        std::ofstream v(mdir + "/tokenizer.json");
        v << R"({"model":{"vocab":{"▁":0,"<|startofcontext|>":1,"<|startoftranscript|>":2,)"
          << R"("<|endoftext|>":3,"<|pnc|>":4,"<|verbatim|>":5,"<|clean|>":6,"<|en|>":7)";
        for (unsigned i = 8; i < kDecoderVocabSize; ++i) {
            if ((i >= 10 && i < 41) || (i >= 14956 && i < 14964))
                v << ",\"▁w" << (i < 41 ? i - 9 : i) << "\":" << i;
            else
                v << ",\"v" << i << "\":" << i;
        }
        v << R"(}},"added_tokens":[{"id":1,"special":true},{"id":2,"special":true},)"
          << R"({"id":3,"special":true},{"id":4,"special":true},{"id":5,"special":true},)"
          << R"({"id":6,"special":true},{"id":7,"special":true}]})";
    }

    std::string err;
    CohereWeightPlan mplan;
    CHECK(build_cohere_weight_plan(true, mplan, err));
    {
        std::ostringstream hdr;
        uint64_t pos = 0;
        bool first = true;
        auto add = [&](const std::string &nm, std::span<const uint32_t> dims) {
            hdr << (first ? "{" : ",") << '"' << nm << R"(":{"dtype":")"
                << (dims.empty() ? "I64" : "BF16") << R"(","shape":[)";
            first = false;
            uint64_t bytes = dims.empty() ? 8 : 2;
            for (size_t i = 0; i < dims.size(); ++i) {
                hdr << (i ? "," : "") << dims[i];
                bytes *= dims[i];
            }
            hdr << R"(],"data_offsets":[)" << pos << ',' << pos + bytes << "]}";
            pos += bytes;
        };
        for (int i = 0; i < 24; ++i)
            add("encoder.layers." + std::to_string(i) + ".conv.batch_norm.num_batches_tracked", {});
        add("preprocessor.featurizer.fb", std::array{1u, 128u, 257u});
        add("preprocessor.featurizer.window", std::array{400u});
        const std::string aux = "aux_ctc.boundary_head.";
        add(aux + "enc_proj.weight", std::array{256u, 768u});
        add(aux + "enc_proj.bias", std::array{256u});
        add(aux + "mel_proj.weight", std::array{256u, 128u, 5u});
        add(aux + "mel_proj.bias", std::array{256u});
        add(aux + "out.weight", std::array{2u, 256u, 1u});
        add(aux + "out.bias", std::array{2u});
        add(aux + "sub", std::array{8u, 256u});
        for (int i = 0; i < 4; ++i) {
            const auto p = aux + "blocks." + std::to_string(i) + ".";
            add(p + "conv.weight", std::array{256u, 256u, 5u});
            add(p + "pw.weight", std::array{256u, 256u, 1u});
            for (auto nm : {"conv.bias", "norm.weight", "norm.bias", "pw.bias"})
                add(p + nm, std::array{256u});
        }
        std::vector<std::pair<uint64_t, std::vector<uint16_t>>> writes;
        uint32_t tid = 1;
        for (const auto *t : resident_tensors(mplan)) {
            const uint64_t tpos = pos;
            add(t->name, std::span(t->shape).first(t->rank));
            const std::string_view nm = t->name;
            const uint32_t n = t->shape[0], k = uint32_t(t->bytes / (2ull * n));
            if (nm.ends_with(".running_var")) {
                std::vector<uint16_t> v(n);
                for (uint32_t i = 0; i < n; ++i) v[i] = bf(0.75f + float(h32(tid, i, 1) & 15u) / 32.0f);
                writes.emplace_back(tpos, std::move(v));
            } else if (nm.ends_with(".running_mean") || nm.ends_with(".bias")) {
                std::vector<uint16_t> v(n);
                for (uint32_t i = 0; i < n; ++i) v[i] = bf((int(h32(tid, i, 2) & 31u) - 16) / 128.0f);
                writes.emplace_back(tpos, std::move(v));
            } else if (nm.ends_with("norm.weight") || nm.ends_with("norm_conv.weight") ||
                       nm.ends_with("norm_self_att.weight") || nm.ends_with("norm_feed_forward1.weight") ||
                       nm.ends_with("norm_feed_forward2.weight") || nm.ends_with("batch_norm.weight")) {
                std::vector<uint16_t> v(n);
                for (uint32_t i = 0; i < n; ++i) v[i] = bf(0.875f + float(h32(tid, i, 3) & 15u) / 64.0f);
                writes.emplace_back(tpos, std::move(v));
            } else if (nm.ends_with(".depthwise_conv.weight") ||
                       nm == "encoder.pre_encode.conv.0.weight" ||
                       nm == "encoder.pre_encode.conv.2.weight" ||
                       nm == "encoder.pre_encode.conv.5.weight") {
                std::vector<uint16_t> v(t->bytes / 2);
                for (size_t i = 0; i < v.size(); ++i)
                    v[i] = bf((int(h32(tid, uint32_t(i), 4) & 31u) - 16) / 64.0f);
                writes.emplace_back(tpos, std::move(v));
            } else {
                std::set<uint32_t> rows;
                for (uint32_t r = 0; r < std::min(8u, n); ++r) rows.insert(r);
                for (uint32_t r = (n > 8 ? n - 8 : 0); r < n; ++r) rows.insert(r);
                if (nm == "aux_ctc.heads.8.net.1.weight") rows.insert({20u, 21u, 14964u});
                if (nm == "transf_decoder._decoder.embedding.token_embedding.weight")
                    rows.insert({0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 16383u});
                for (uint32_t r : rows) {
                    std::vector<uint16_t> fc(std::min(8u, k));
                    for (uint32_t c = 0; c < fc.size(); ++c) {
                        float val = (int(h32(tid, r, c) & 31u) - 16) / 64.0f;
                        if (nm == "transf_decoder._decoder.embedding.token_embedding.weight" &&
                            (r == 10 || r == 11 || r == 12) && c == (r % 3)) val = 1.5f;
                        fc[c] = bf(val);
                    }
                    writes.emplace_back(tpos + 2ull * (size_t(r) * k), std::move(fc));
                    if (k > 8) {
                        std::vector<uint16_t> lc(8);
                        for (uint32_t c = 0; c < 8; ++c)
                            lc[c] = bf((int(h32(tid, r, k - 8 + c) & 31u) - 16) / 64.0f);
                        writes.emplace_back(tpos + 2ull * (size_t(r) * k + k - 8), std::move(lc));
                    }
                }
            }
            ++tid;
        }
        hdr << '}';
        const auto raw = hdr.str();
        const uint64_t hlen = raw.size();
        std::ofstream f(mdir + "/model.safetensors", std::ios::binary);
        f.write(reinterpret_cast<const char *>(&hlen), 8);
        f << raw;
        f.seekp(std::streamoff(8 + hlen + pos - 1));
        f.put(0);
        for (const auto &[off, vals] : writes) {
            f.seekp(std::streamoff(8 + hlen + off));
            f.write(reinterpret_cast<const char *>(vals.data()), std::streamsize(vals.size() * 2));
        }
        CHECK(f.good());
    }

    struct ArithmeticResidentHost final : XrtHostApi {
        struct BoMem {
            unsigned arg = 0;
            uint64_t size = 0;
            ShapeKey shape{};
            std::vector<uint8_t> dense;
            std::unordered_map<uint64_t, std::array<uint8_t, 4096>> pages;
            std::vector<uint32_t> nz_tiles;
            uint16_t get_u16(size_t idx) const {
                const uint64_t off = uint64_t(idx) * 2;
                uint16_t v = 0;
                if (!dense.empty()) { std::memcpy(&v, dense.data() + off, 2); return v; }
                const auto it = pages.find(off >> 12);
                if (it != pages.end()) std::memcpy(&v, it->second.data() + (off & 4095u), 2);
                return v;
            }
        };
        std::map<uint64_t, BoMem> bos;
        std::map<std::string, ShapeKey> switches;
        uint64_t next = 0, now = 1;
        uint32_t gemm_runs = 0, rowops_runs = 0;

        explicit ArithmeticResidentHost(const std::string &pkg) {
            std::string e, d;
            for (const auto &k : resident_shapes()) {
                CHECK(sha256_file_hex(pkg + "/resident/" + program_name(k) + ".switches", d, e));
                switches[d] = k;
            }
            CHECK(sha256_file_hex(pkg + "/resident/rowops.switches", d, e));
            switches[d] = {7, 0, 0, 0};
        }
        hm_audio_status_t initialize_device(uint32_t, std::string &) override { return HM_AUDIO_OK; }
        void shutdown_device() override { CHECK(bos.empty()); }
        hm_audio_status_t load_unit(const std::string &, const std::string &, const std::string &nm,
                                    uint64_t &unit, HostUnitInfo &info, std::string &) override {
            unit = 88; info.kernel_name = nm; info.arg_count = 6; info.arg_metadata_known = true;
            info.arg_is_buffer = {false, true, false, true, true, true};
            info.arg_group_ids = {-1, 1, -1, 3, 4, 5}; info.partition_cols = 2;
            return HM_AUDIO_OK;
        }
        void unload_unit(uint64_t) override { CHECK(bos.empty()); }
        hm_audio_status_t create_bo(uint64_t, uint32_t, uint64_t, bool, uint64_t &, std::string &) override {
            std::abort();
        }
        hm_audio_status_t create_bo_ex(uint64_t, uint32_t arg, uint64_t bytes, KernelBoFlag,
                                       uint64_t &id, std::string &) override {
            id = ++next;
            BoMem b{arg, bytes, {}, {}, {}, {}};
            if (arg != 4 || bytes <= sizeof(rowops::Aux)) b.dense.assign(size_t(bytes), 0);
            bos.emplace(id, std::move(b));
            return HM_AUDIO_OK;
        }
        void destroy_bo(uint64_t id) override { CHECK(bos.erase(id) == 1); }
        hm_audio_status_t write_bo(uint64_t id, uint64_t off, const void *data, size_t n,
                                   std::string &) override {
            auto &b = bos.at(id);
            CHECK(off <= b.size && n <= b.size - off);
            if (b.arg == 1) b.shape = switches.at(sha256_hex(static_cast<const uint8_t *>(data), n));
            if (!b.dense.empty()) { std::memcpy(b.dense.data() + off, data, n); return HM_AUDIO_OK; }
            const auto *src = static_cast<const uint8_t *>(data);
            for (size_t done = 0; done < n;) {
                const uint64_t cur = off + done, pg = cur >> 12;
                const size_t po = size_t(cur & 4095u), chunk = std::min<size_t>(n - done, 4096u - po);
                bool nz = false;
                for (size_t i = 0; i < chunk && !nz; ++i) nz = src[done + i] != 0;
                if (nz || b.pages.contains(pg)) std::memcpy(b.pages[pg].data() + po, src + done, chunk);
                done += chunk;
            }
            if (off == 0 && n == b.size && (n % (4160u * 2u) == 0)) {
                b.nz_tiles.clear();
                const auto *w = static_cast<const uint16_t *>(data);
                for (size_t t = 0; t < n / (4160u * 2u); ++t)
                    for (size_t i = 0; i < 4160u; ++i)
                        if (w[t * 4160u + i]) { b.nz_tiles.push_back(uint32_t(t)); break; }
            }
            return HM_AUDIO_OK;
        }
        hm_audio_status_t sync_bo(uint64_t, DmaDirection, uint64_t, uint64_t, std::string &) override {
            return HM_AUDIO_OK;
        }
        hm_audio_status_t read_bo(uint64_t id, uint64_t off, void *dst, size_t n,
                                  std::string &) override {
            const auto &b = bos.at(id);
            CHECK(off <= b.size && n <= b.size - off);
            if (!b.dense.empty()) { std::memcpy(dst, b.dense.data() + off, n); return HM_AUDIO_OK; }
            auto *out = static_cast<uint8_t *>(dst);
            for (size_t done = 0; done < n;) {
                const uint64_t cur = off + done, pg = cur >> 12;
                const size_t po = size_t(cur & 4095u), chunk = std::min<size_t>(n - done, 4096u - po);
                const auto it = b.pages.find(pg);
                if (it == b.pages.end()) std::memset(out + done, 0, chunk);
                else std::memcpy(out + done, it->second.data() + po, chunk);
                done += chunk;
            }
            return HM_AUDIO_OK;
        }
        hm_audio_status_t launch(uint64_t, const KernelAbi &, const KernelInvocation &call,
                                 uint64_t &run, std::string &) override {
            const auto &instr = bos.at(call.buffers[0].bo_handle);
            const auto &bo_a = bos.at(call.buffers[1].bo_handle);
            const auto &bo_b = bos.at(call.buffers[2].bo_handle);
            auto &bo_c = bos.at(call.buffers[3].bo_handle);
            if (instr.shape[0] == 7) {
                rowops::Input in{}; rowops::Aux aux{}; rowops::Output out{};
                std::memcpy(&in, bo_a.dense.data(), sizeof(in));
                std::memcpy(&aux, bo_b.dense.data(), sizeof(aux));
                hm_rowops(&in, &aux, &out);
                std::memcpy(bo_c.dense.data(), &out, sizeof(out));
                ++rowops_runs;
            } else {
                const auto m = matrix_spec(instr.shape);
                const bool with_bias = (instr.shape[0] == 8);
                const auto *a16 = reinterpret_cast<const uint16_t *>(bo_a.dense.data());
                auto *c16 = reinterpret_cast<uint16_t *>(bo_c.dense.data());
                std::fill_n(c16, m.c_bytes() / 2, uint16_t(0));
                for (size_t r = 0; r < m.m; ++r)
                    for (size_t k = 0; k < m.k; ++k) CHECK((a16[m.a(r, k)] & 0x7f80u) != 0x7f80u);
                const size_t kt_total = (m.k + 63) / 64;
                std::map<size_t, std::vector<size_t>> nt_kts;
                for (uint32_t ft : bo_b.nz_tiles) nt_kts[ft / kt_total].push_back(ft % kt_total);
                for (const auto &[nt, kts] : nt_kts) {
                    for (size_t ci = 0; ci < 64; ++ci) {
                        const size_t col = nt * 64 + ci;
                        const float bval = with_bias
                            ? std::bit_cast<float>(uint32_t(bo_b.get_u16(m.bias(col))) << 16) : 0.0f;
                        for (size_t r = 0; r < m.m; ++r) {
                            float acc = 0.0f;
                            for (size_t kt : kts) {
                                const size_t kend = std::min(m.k, (kt + 1) * 64);
                                for (size_t k = kt * 64; k < kend; ++k)
                                    acc += std::bit_cast<float>(uint32_t(a16[m.a(r, k)]) << 16) *
                                           std::bit_cast<float>(uint32_t(bo_b.get_u16(m.b(k, col))) << 16);
                            }
                            if (with_bias) acc += bval;
                            const uint32_t u = std::bit_cast<uint32_t>(acc);
                            c16[m.c(r, col)] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                        }
                    }
                }
                if (m.n == 15104)
                    for (size_t r = 0; r < m.m; ++r)
                        for (size_t col = 14965; col < 15104; ++col) c16[m.c(r, col)] = 0x7fc0;
                ++gemm_runs;
            }
            run = 1;
            return HM_AUDIO_OK;
        }
        HostWaitResult wait_run(uint64_t, uint32_t, std::string &) override { return HostWaitResult::Completed; }
        hm_audio_status_t abort_run(uint64_t, std::string &) override { std::abort(); }
        HostWaitResult drain_run(uint64_t, uint32_t, std::string &) override { std::abort(); }
        void release_run(uint64_t) override {}
    };

    ArithmeticResidentHost math_host(dir);
    PluginContext rctx;
    CHECK(rctx.tokenizer.load(mdir, err));
    CHECK(rctx.executor.set_clock({[](void *p) { return static_cast<ArithmeticResidentHost *>(p)->now; },
                                   [](uint64_t ns, void *p) {
                                       static_cast<ArithmeticResidentHost *>(p)->now += ns; return true;
                                   }, &math_host}, err) == HM_AUDIO_OK);
    CHECK(prepare_resident_host_graph(rctx, math_host, mdir, dir, err) == HM_AUDIO_OK);

    BucketSelection rsel{};
    CHECK(select_bucket(10, 9, 16, rsel, err));
    std::vector<uint16_t> rmel(10 * 128, 0x7fc0);
    for (size_t i = 0; i < 9 * 128; ++i) rmel[i] = bf((int(h32(42, uint32_t(i), 7) & 63u) - 32) / 16.0f);

    auto run_mode = [&](int mode) -> std::vector<uint32_t> {
        SessionState s;
        std::array<uint32_t, 6> prompt{};
        CHECK(rctx.tokenizer.build_prompt_ids("en", HM_AUDIO_VERBATIM, prompt, err));
        s.prompt_ids.assign(prompt.begin(), prompt.end());
        s.max_decoder_tokens = 5;
        CHECK(start_chunk(rctx, s, rsel, rmel.data(), HM_AUDIO_BO_KIND_MEL_BF16, err) == HM_AUDIO_OK);
        CHECK(!s.draft.dec_ids.empty());
        std::vector<uint32_t> emitted;
        for (int step = 0; step < 5 && s.chunk; ++step) {
            std::vector<uint32_t> draft;
            if (mode == 1) s.ctc_spec.propose_draft(s.draft, rctx.tokenizer, draft);
            else if (mode == 2 && step < 2) draft = {999u, 998u, 997u};
            const size_t rem = s.max_decoder_tokens - emitted.size();
            if (draft.size() >= rem) draft.resize(rem - 1);
            CtcVerifyResult vr;
            CHECK(decode_step(rctx, s, draft, vr, err) == HM_AUDIO_OK);
            emitted.insert(emitted.end(), vr.emitted_tokens.begin(), vr.emitted_tokens.end());
        }
        return emitted;
    };

    const auto ar = run_mode(0), ctc = run_mode(1), rej = run_mode(2);
    CHECK(ar.size() >= 4 && ctc == ar && rej == ar);

    const uint32_t g0 = math_host.gemm_runs, r0 = math_host.rowops_runs;
    auto bad_chunk = rctx.graph->open(err);
    CHECK(bad_chunk != nullptr);
    std::vector<uint16_t> bad_mel(rsel.bucket.mel_frames_cap * 128, 0);
    bad_mel[3 * 128 + 5] = 0x7fc0;
    std::vector<uint32_t> ctc_out(rsel.valid_enc_frames);
    CHECK(bad_chunk->encode(rsel, bad_mel, ctc_out, err) == HM_AUDIO_ERR_INVALID);
    CHECK(math_host.gemm_runs == g0 && math_host.rowops_runs == r0);
    bad_chunk.reset();
    rctx.graph.reset();
    CHECK(!rctx.gemm.pinned_bytes && math_host.bos.empty());
    std::printf("ResidentGraph real-arithmetic parity: %zu tokens exact across AR/CTC/forced-rejection "
                "(%u GEMMs, %u rowops)\n", ar.size(), math_host.gemm_runs, math_host.rowops_runs);
}
} // namespace

#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE) && defined(HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK)
std::string g_plugin_package;
unsigned g_plugin_factory_cols = 2;
bool g_plugin_factory_fail_upload = false;
std::atomic<int> g_plugin_factory_calls{0};
ResidentHost *g_plugin_host = nullptr;

std::unique_ptr<XrtHostApi> plugin_host_factory() {
    ++g_plugin_factory_calls;
    auto host = std::make_unique<ResidentHost>(g_plugin_package);
    host->cols = g_plugin_factory_cols;
    host->fail_upload = g_plugin_factory_fail_upload;
    g_plugin_host = host.get();
    return host;
}

std::unique_ptr<XrtHostApi> plugin_null_host_factory() {
    ++g_plugin_factory_calls;
    g_plugin_host = nullptr;
    return {};
}

void test_shared_context_abi(const std::string &model, const std::string &dir) {
    namespace rdt = hm::audio::xdna2::resident_dev_test;
    char err[512]{};
    unsetenv("HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE");
    unsetenv("HALOMESH_AUDIO_PRECISION");
    unsetenv("HALOMESH_AUDIO_COLUMNS");
    unsetenv("HALOMESH_AUDIO_DPM");
    unsetenv("HALOMESH_AUDIO_DRAM_CAP_GBS");
    unsetenv("HALOMESH_AUDIO_NODE_ID");
    g_plugin_package = dir;
    g_plugin_factory_cols = 2;
    g_plugin_factory_fail_upload = false;
    g_plugin_factory_calls = 0;
    g_plugin_host = nullptr;

    auto base_cfg = [&] {
        hm_audio_shared_context_config_t cfg{};
        cfg.struct_size = sizeof(cfg);
        cfg.abi_version = HM_AUDIO_SHARED_CONTEXT_ABI_VERSION;
        cfg.flags = 0;
        cfg.node_id = 0;
        cfg.max_callers = 2;
        cfg.max_queue_depth = 4;
        cfg.active_cols = 2;
        cfg.aggregate_bandwidth_gbs = 2.436;
        cfg.model_dir = model.c_str();
        cfg.resident_package_dir = dir.c_str();
        return cfg;
    };
    auto invalid_cfg = [&](auto mutate) {
        auto cfg = base_cfg();
        mutate(cfg);
        hm_audio_shared_context_t *c = reinterpret_cast<hm_audio_shared_context_t *>(0x1);
        CHECK(hm_audio_shared_context_open(&cfg, &c, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
        CHECK(c == nullptr);
    };
    rdt::set_host_factory(plugin_host_factory);
    {
        hm_audio_shared_context_t *c = reinterpret_cast<hm_audio_shared_context_t *>(0x1);
        auto cfg = base_cfg();
        CHECK(hm_audio_shared_context_open(nullptr, &c, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
        CHECK(c == nullptr);
        CHECK(hm_audio_shared_context_open(&cfg, nullptr, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    }
    invalid_cfg([](auto &c) { c.struct_size--; });
    invalid_cfg([](auto &c) { c.abi_version = 2; });
    invalid_cfg([](auto &c) { c.flags = 1; });
    invalid_cfg([](auto &c) { c.reserved[2] = 1; });
    invalid_cfg([](auto &c) { c.node_id = 1; });
    invalid_cfg([](auto &c) { c.max_callers = 0; });
    invalid_cfg([](auto &c) { c.max_callers = 17; });
    invalid_cfg([](auto &c) { c.max_queue_depth = 0; });
    invalid_cfg([](auto &c) { c.active_cols = 1; });
    invalid_cfg([](auto &c) { c.aggregate_bandwidth_gbs = 0.0; });
    invalid_cfg([](auto &c) { c.aggregate_bandwidth_gbs = 2.437; });
    invalid_cfg([](auto &c) { c.aggregate_bandwidth_gbs = std::numeric_limits<double>::quiet_NaN(); });
    invalid_cfg([](auto &c) { c.model_dir = nullptr; });
    invalid_cfg([](auto &c) { c.resident_package_dir = nullptr; });

    const int baseline_alive = g_resident_host_alive;
    rdt::set_host_factory(plugin_null_host_factory);
    g_plugin_factory_calls = 0;
    {
        auto cfg = base_cfg();
        hm_audio_shared_context_t *c = nullptr;
        CHECK(hm_audio_shared_context_open(&cfg, &c, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(c == nullptr && g_plugin_factory_calls.load() == 1);
        CHECK(g_resident_host_alive == baseline_alive);
    }

    rdt::set_host_factory(plugin_host_factory);
    g_plugin_factory_calls = 0;
    hm_audio_shared_context_t *sc = nullptr;
    auto cfg = base_cfg();
    auto st = hm_audio_shared_context_open(&cfg, &sc, err, sizeof(err));
    if (st != HM_AUDIO_OK) std::fprintf(stderr, "shared open: %s\n", err);
    CHECK(st == HM_AUDIO_OK && sc && g_plugin_factory_calls.load() == 1);
    CHECK(g_resident_host_alive == baseline_alive + 1);

    // No competing shared or plugin context while the exclusive context is live.
    {
        hm_audio_shared_context_t *c2 = nullptr;
        g_plugin_factory_calls = 0;
        CHECK(hm_audio_shared_context_open(&cfg, &c2, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(c2 == nullptr && g_plugin_factory_calls.load() == 0);
        CHECK(!setenv("HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE", dir.c_str(), 1));
        void *pc = nullptr;
        const auto &api = hm_audio_xdna2_backend_v2;
        CHECK(api.load(model.c_str(), &pc, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(pc == nullptr && g_plugin_factory_calls.load() == 0);
        unsetenv("HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE");
    }

    hm_audio_shared_caller_t c1{}, c2{}, c3{};
    CHECK(hm_audio_shared_context_attach(sc, &c1, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(c1.caller_slot == 1 && c1.caller_token != 0);
    CHECK(hm_audio_shared_context_attach(sc, &c2, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(c2.caller_slot == 2 && c2.caller_token != 0 && c2.caller_token != c1.caller_token);
    CHECK(hm_audio_shared_context_attach(sc, &c3, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    hm_audio_shared_context_status_t status{};
    CHECK(hm_audio_shared_context_status(sc, &status, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(status.struct_size == sizeof(status) && status.node_id == 0 &&
          status.caller_count == 2 && status.max_callers == 2 && status.queue_depth == 0 &&
          status.max_queue_depth == 4 && status.active_cols == 2 &&
          status.competing_contexts == 0 && status.faulted == 0 &&
          status.jobs_completed == 0 && status.jobs_failed == 0 &&
          status.bytes_accounted == 0 && status.aggregate_bandwidth_gbs == 2.436);

    std::array<float, 2 * 128> mel{};
    for (auto &v : mel) v = -0.5f;
    const uint8_t mask[2] = {1, 0};
    char text1[64]{}, text2[64]{};
    char err1[512]{}, err2[512]{};
    hm_audio_status_t sts[2] = {HM_AUDIO_ERR_BACKEND, HM_AUDIO_ERR_BACKEND};
    std::thread t1([&] {
        sts[0] = hm_audio_shared_context_transcribe(sc, &c1, mel.data(), 2, mask, 128, "en",
                                                    HM_AUDIO_VERBATIM, text1, sizeof(text1),
                                                    err1, sizeof(err1));
    });
    std::thread t2([&] {
        sts[1] = hm_audio_shared_context_transcribe(sc, &c2, mel.data(), 2, mask, 128, "en",
                                                    HM_AUDIO_VERBATIM, text2, sizeof(text2),
                                                    err2, sizeof(err2));
    });
    t1.join();
    t2.join();
    CHECK(sts[0] == HM_AUDIO_OK && sts[1] == HM_AUDIO_OK);
    CHECK(hm_audio_shared_context_status(sc, &status, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(status.jobs_completed == 2 && status.jobs_failed == 0 && status.queue_depth == 0);
    BucketSelection sel{};
    std::string sel_err;
    CHECK(select_bucket(2, 1, 512, sel, sel_err));
    const uint64_t job_bytes_1 = estimate_chunk_bf16_bytes(sel, 1u, true, 1);
    CHECK(status.bytes_accounted == 2ULL * job_bytes_1);
    // Multi-pass utterance reconciles actual verify passes instead of charging kMaxVerifyK=8.
    // Prompt prefill performs 6 decoder argmax calls (1 per prompt token); keeping calls 0..5
    // non-EOS makes decode_step pass 1 emit token 10 and pass 2 run call 6 returning EOS (3).
    g_plugin_host->decoder_argmax_calls = 0;
    g_plugin_host->non_eos_decoder_argmax_count = 6;
    CHECK(hm_audio_shared_context_transcribe(sc, &c1, mel.data(), 2, mask, 128, "en",
                                             HM_AUDIO_VERBATIM, text1, sizeof(text1),
                                             err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(g_plugin_host->decoder_argmax_calls == 7u);
    CHECK(hm_audio_shared_context_status(sc, &status, err, sizeof(err)) == HM_AUDIO_OK);
    const uint64_t job_bytes_2 = estimate_chunk_bf16_bytes(sel, 2u, true, 1);
    CHECK(status.bytes_accounted == 2ULL * job_bytes_1 + job_bytes_2);
    // Invalid shape fails before entering the queue or charging aggregate bandwidth.
    CHECK(hm_audio_shared_context_transcribe(sc, &c1, mel.data(), 1, mask, 128, "en",
                                              HM_AUDIO_VERBATIM, text1, sizeof(text1),
                                              err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(hm_audio_shared_context_status(sc, &status, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(status.bytes_accounted == 2ULL * job_bytes_1 + job_bytes_2);
    // Caller must drain before detach/close; wrong caller token is refused.
    hm_audio_shared_caller_t bad = c1;
    bad.caller_token++;
    CHECK(hm_audio_shared_context_detach(sc, &bad, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(hm_audio_shared_context_close(sc, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(hm_audio_shared_context_detach(sc, &c1, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(hm_audio_shared_context_detach(sc, &c2, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(hm_audio_shared_context_attach(sc, &c3, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(hm_audio_shared_context_detach(sc, &c3, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(hm_audio_shared_context_close(sc, err, sizeof(err)) == HM_AUDIO_OK);
    sc = nullptr;
    g_plugin_host = nullptr;
    CHECK(g_resident_host_alive == baseline_alive);

    // Fault path: backend failure latches the shared context and rejects reuse.
    g_plugin_factory_calls = 0;
    CHECK(hm_audio_shared_context_open(&cfg, &sc, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(hm_audio_shared_context_attach(sc, &c1, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(g_plugin_host != nullptr);
    g_plugin_host->corrupt_reply = true;
    CHECK(hm_audio_shared_context_transcribe(sc, &c1, mel.data(), 2, mask, 128, "en",
                                              HM_AUDIO_VERBATIM, text1, sizeof(text1),
                                              err, sizeof(err)) == HM_AUDIO_ERR_BACKEND);
    CHECK(hm_audio_shared_context_status(sc, &status, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(status.faulted == 1 && status.jobs_failed == 1);
    CHECK(hm_audio_shared_context_transcribe(sc, &c1, mel.data(), 2, mask, 128, "en",
                                              HM_AUDIO_VERBATIM, text1, sizeof(text1),
                                              err, sizeof(err)) == HM_AUDIO_ERR_BACKEND);
    CHECK(hm_audio_shared_context_detach(sc, &c1, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(hm_audio_shared_context_close(sc, err, sizeof(err)) == HM_AUDIO_OK);
    sc = nullptr;
    g_plugin_host = nullptr;
    CHECK(g_resident_host_alive == baseline_alive);
    rdt::set_host_factory(nullptr);
}

void test_resident_plugin_lifecycle(const std::string &model, const std::string &dir) {
    namespace rdt = hm::audio::xdna2::resident_dev_test;
    const auto &api = hm_audio_xdna2_backend_v2;
    CHECK(api.load && api.unload && api.transcribe_features && api.query_caps &&
          api.probe_health && api.set_power_mode && api.bo_create);
    char err[512]{};
    void *ctx = reinterpret_cast<void *>(0x1);
    unsetenv("HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE");
    unsetenv("HALOMESH_AUDIO_PRECISION");
    unsetenv("HALOMESH_AUDIO_COLUMNS");
    unsetenv("HALOMESH_AUDIO_DPM");
    unsetenv("HALOMESH_AUDIO_DRAM_CAP_GBS");
    g_plugin_package = dir;
    g_plugin_factory_cols = 2;
    g_plugin_factory_fail_upload = false;
    g_plugin_factory_calls = 0;
    rdt::set_host_factory(plugin_host_factory);

    // Missing authenticated package path fails before host adapter creation.
    CHECK(api.load(model.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(ctx == nullptr && g_plugin_factory_calls.load() == 0);

    CHECK(!setenv("HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE", dir.c_str(), 1));
    const int baseline_alive = g_resident_host_alive;
    g_plugin_factory_calls = 0;
    ctx = reinterpret_cast<void *>(0x1);
    auto st = api.load(model.c_str(), &ctx, err, sizeof(err));
    if (st != HM_AUDIO_OK) std::fprintf(stderr, "resident dev plugin load: %s\n", err);
    CHECK(st == HM_AUDIO_OK && ctx != nullptr);
    CHECK(g_resident_host_alive == baseline_alive + 1 && g_plugin_factory_calls.load() == 1);
    // Simulated readiness/health is never reported as real health.
    uint64_t caps = 0, sram = 0;
    uint32_t max_batch = 99, max_verify = 99;
    CHECK(api.query_caps(ctx, &caps, &max_batch, &max_verify, &sram, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(caps == HM_AUDIO_CAP_V2 && max_batch == 0 && max_verify == 0 && sram == 0);
    uint32_t fw_major = 0, fw_minor = 0, fatal = 0;
    CHECK(api.probe_health(ctx, &fw_major, &fw_minor, &fatal, err, sizeof(err)) ==
          HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(api.set_power_mode(ctx, kDpm0PowerMode, 2, err, sizeof(err)) ==
          HM_AUDIO_ERR_NPU_UNAVAILABLE);
    uint64_t bo = 0;
    void *mapped = nullptr;
    CHECK(api.bo_create(ctx, 4096, HM_AUDIO_BO_KIND_BYTES, 0, &bo, &mapped, err, sizeof(err)) !=
          HM_AUDIO_OK);
    // Process exclusivity: a second live resident context is refused before factory.
    g_plugin_factory_calls = 0;
    void *ctx2 = reinterpret_cast<void *>(0x1);
    CHECK(api.load(model.c_str(), &ctx2, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(ctx2 == nullptr && g_plugin_factory_calls.load() == 0);
    CHECK(g_resident_host_alive == baseline_alive + 1);
    api.unload(ctx);
    ctx = nullptr;
    CHECK(g_resident_host_alive == baseline_alive);
    // Reload after explicit unload succeeds.
    CHECK(api.load(model.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_OK && ctx);
    CHECK(g_resident_host_alive == baseline_alive + 1);
    api.unload(ctx);
    CHECK(g_resident_host_alive == baseline_alive);

    // Null native adapter fails closed before graph work.
    rdt::set_host_factory(plugin_null_host_factory);
    g_plugin_factory_calls = 0;
    ctx = reinterpret_cast<void *>(0x1);
    CHECK(api.load(model.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(ctx == nullptr && g_plugin_factory_calls.load() == 1);
    CHECK(g_resident_host_alive == baseline_alive);

    // One-column XRT proof is refused by the resident graph two-column gate.
    rdt::set_host_factory(plugin_host_factory);
    g_plugin_factory_cols = 1;
    g_plugin_factory_calls = 0;
    ctx = reinterpret_cast<void *>(0x1);
    CHECK(api.load(model.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(ctx == nullptr && g_plugin_factory_calls.load() == 1);
    CHECK(g_resident_host_alive == baseline_alive);

    // Upload failure unwinds unit/device and releases process guard and host.
    g_plugin_factory_cols = 2;
    g_plugin_factory_fail_upload = true;
    g_plugin_factory_calls = 0;
    ctx = reinterpret_cast<void *>(0x1);
    CHECK(api.load(model.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_ERR_BACKEND);
    CHECK(ctx == nullptr && g_plugin_factory_calls.load() == 1);
    CHECK(g_resident_host_alive == baseline_alive);
    g_plugin_factory_fail_upload = false;

    // Invalid model and environment gates fail closed and clean host.
    ctx = reinterpret_cast<void *>(0x1);
    CHECK(api.load("/nonexistent/model", &ctx, err, sizeof(err)) != HM_AUDIO_OK);
    CHECK(ctx == nullptr && g_resident_host_alive == baseline_alive);
    CHECK(!setenv("HALOMESH_AUDIO_PRECISION", "bfp16", 1));
    ctx = reinterpret_cast<void *>(0x1);
    CHECK(api.load(model.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(ctx == nullptr);
    CHECK(!unsetenv("HALOMESH_AUDIO_PRECISION"));
    CHECK(!setenv("HALOMESH_AUDIO_COLUMNS", "1", 1));
    ctx = reinterpret_cast<void *>(0x1);
    CHECK(api.load(model.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(ctx == nullptr);
    CHECK(!unsetenv("HALOMESH_AUDIO_COLUMNS"));
    CHECK(g_resident_host_alive == baseline_alive);

    // Non-owned writes to bound/invalid arguments fail closed at public entrypoint.
    CHECK(api.session_push_chunk(nullptr, 0, 0, 0, 0, 0, 0, 0, nullptr, err, sizeof(err)) ==
          HM_AUDIO_ERR_INVALID);
    rdt::set_host_factory(nullptr);
    CHECK(!unsetenv("HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE"));
}
#endif

void test_resident_graph(const std::string &model, const std::string &dir) {
    std::string err;
    exercise_programs(dir);
    CHECK(g_resident_host_alive == 0);
    auto setup = [&](ResidentHost &host, PluginContext &ctx) {
        CHECK(ctx.executor.set_clock({[](void *p) { return static_cast<ResidentHost *>(p)->now; },
                                     [](uint64_t ns, void *p) {
                                         static_cast<ResidentHost *>(p)->now += ns;
                                         return true;
                                     }, &host}, err) == HM_AUDIO_OK);
        return prepare_resident_host_graph(ctx, host, model, dir, err);
    };
    {
        ResidentHost host(dir);
        PluginContext ctx;
        auto config = ctx.executor.config();
        config.limits.active_cols = 1;
        CHECK(ctx.executor.configure(config, err) == HM_AUDIO_OK);
        CHECK(setup(host, ctx) == HM_AUDIO_ERR_INVALID && !host.loads && !ctx.graph);
    }
    {
        ResidentHost host(dir);
        PluginContext ctx;
        auto config = ctx.executor.config();
        config.max_total_bo_bytes = config.max_single_bo_bytes;
        CHECK(ctx.executor.configure(config, err) == HM_AUDIO_OK);
        CHECK(setup(host, ctx) == HM_AUDIO_ERR_INVALID && !host.loads && !ctx.graph);
    }
    for (unsigned cols : {0, 1, 2}) {
        ResidentHost host(dir);
        host.cols = cols;
        host.fail_upload = true;
        PluginContext ctx;
        auto st = setup(host, ctx);
        CHECK(st == (cols == 2 ? HM_AUDIO_ERR_BACKEND : HM_AUDIO_ERR_NPU_UNAVAILABLE));
        CHECK(!ctx.graph && !ctx.gemm.pinned_bytes && host.loads == 1 && host.unloads == 1);
        CHECK(!host.projections && !host.packets && host.buffers.empty());
        if (cols != 2) CHECK(!host.canonical);
    }
    {
        ResidentHost host(dir);
        PluginContext ctx;
        auto status = setup(host, ctx);
        if (status != HM_AUDIO_OK) std::fprintf(stderr, "resident setup: %s\n", err.c_str());
        CHECK(status == HM_AUDIO_OK && ctx.graph && !ctx.executor.is_ready());
        CHECK(host.loads == 1 && host.instructions == 102 && host.canonical == 4 && host.synced == 4);
        CHECK(host.matrices.empty() && host.projections == 339 && host.biased == 221);
        CHECK(host.pages + kActivationKvRingBytes == ctx.gemm.pinned_bytes);
        CHECK(ctx.gemm.pinned_bytes <= kDefaultPinnedRamBudgetBytes && host.now > 1);
        CHECK(prepare_resident_host_graph(ctx, host, model, dir, err) == HM_AUDIO_ERR_INVALID);
        CHECK(ctx.graph && host.loads == 1 && host.pages + kActivationKvRingBytes == ctx.gemm.pinned_bytes);
        BucketSelection sel;
        std::vector<uint16_t> mel(16 * 128, 0x3f80);
        for (auto bucket : bucket_table()) {
            // Intentionally short valid prefixes in all six padded input buckets.
            const unsigned valid = bucket.index == 0 ? 15 : 8;
            CHECK(select_bucket(bucket.mel_frames_cap, valid, 512, sel, err));
            SessionState state;
            state.prompt_ids = {1, 2, 3, 4, 5, 6};
            host.next_token = 10;
            status = start_chunk(ctx, state, sel, mel.data(), HM_AUDIO_BO_KIND_MEL_BF16, err);
            if (status != HM_AUDIO_OK) std::fprintf(stderr, "resident encode: %s\n", err.c_str());
            CHECK(status == HM_AUDIO_OK && state.chunk && !ctx.graph->open(err));
            host.next_token = 11;
            CtcVerifyResult result;
            CHECK(decode_step(ctx, state, {10, 55}, result, err) == HM_AUDIO_OK);
            CHECK(!result.hit_eos && result.accepted_draft_count == 1 && state.kv_len == 7);
            host.next_token = 3;
            CHECK(decode_step(ctx, state, {22, 23, 24, 25, 26, 27, 28}, result, err) == HM_AUDIO_OK);
            CHECK(result.hit_eos && !state.chunk);
            std::printf("bucket %u valid mel %u, cumulative GEMMs %u bias %u packets %u\n",
                        bucket.index, valid, host.gemms, host.bias_calls, host.packets);
        }
        CHECK(host.bias_calls == 6 * 221 + 1 && host.enc_m.size() == 6);
        CHECK(host.gemms == 2479 && host.packets == 53889);
        CHECK(host.loaded == 1829704250 && host.run_bytes == 3504136320ull);
        for (auto m : resident_m) CHECK(host.enc_m.contains(m));
        for (unsigned code = 256; code <= 273; ++code) {
            const auto op = rowops::Op(code);
            const bool unused = op == rowops::Op::LinearBias || op == rowops::Op::Bias || op == rowops::Op::ZeroPad;
            CHECK(host.seen.contains(op) != unused);
        }
        std::printf("Mock HM_AUDIO: %u load, %u instructions, %u panels, %zu packet opcodes, "
                    "%llu reserved bytes, %llu load DMA, %llu run DMA\n",
                    host.loads, host.instructions, host.projections, host.seen.size(),
                    (unsigned long long)ctx.gemm.pinned_bytes, (unsigned long long)host.loaded,
                    (unsigned long long)host.run_bytes);

        host.corrupt_reply = true;
        SessionState bad;
        bad.prompt_ids = {1};
        CHECK(start_chunk(ctx, bad, sel, mel.data(), HM_AUDIO_BO_KIND_MEL_BF16, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(!bad.chunk && !ctx.graph->open(err));
        ctx.graph.reset();
        CHECK(!ctx.gemm.pinned_bytes && !host.busy && host.buffers.empty() && host.unloads == 1);
    }
    CHECK(g_resident_host_alive == 0);
    test_resident_graph_arithmetic_parity(dir);
#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE) && defined(HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK)
    test_shared_context_abi(model, dir);
    test_resident_plugin_lifecycle(model, dir);
#endif
}
