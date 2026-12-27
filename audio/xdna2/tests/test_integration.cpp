#include "session.hpp"
#include "../src/graph_resident.hpp"
#include "graph_runtime.hpp"
#include "../src/graph_bias_runtime.hpp"
#include "rowops_runtime.hpp"
#include "dpm.hpp"
#include "sha256.hpp"
#include <bit>
#include <drm/amdxdna_accel.h>
#include <drm/drm.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>

using namespace hm::audio::xdna2;

extern "C" const hm_audio_npu_vtable_v2_t hm_audio_xdna2_backend_v2;
namespace hm::audio::xdna2 {
uint64_t shared_context_extra_bytes(const BucketSelection &sel, uint32_t verify_passes,
                                    uint64_t precharged_bytes);
hm_audio_status_t transcribe_features_impl(void *raw_ctx, const float *log_mel, int frames,
                                           const uint8_t *frame_mask, int num_mels,
                                           const char *language, int transcript_mode,
                                           char *out_text, size_t out_text_cap,
                                           uint32_t *out_verify_passes, char *err,
                                           size_t err_len);
}
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); \
    std::exit(1); } } while (false)

struct Fixture {
    std::string dir;
    CohereWeightPlan plan;
    std::map<std::pair<unsigned, uint64_t>, uint32_t> tags;

    Fixture() {
        char path[] = "synthetic-XXXXXX";
        CHECK(mkdtemp(path));
        dir = path;
        std::string err;
        CHECK(build_cohere_weight_plan(true, plan, err));
        std::ofstream(dir + "/config.json") <<
            R"({"model_type":"cohere_asr_v2","dtype":"bfloat16","tie_word_embeddings":true,
            "encoder_config":{"hidden_size":768,"num_hidden_layers":24,"num_attention_heads":8,
            "hidden_act":"silu","attention_bias":false,"mlp_bias":true,"qk_norm":true,
            "rms_norm_eps":2.44140625e-10,"rope_parameters":{"rope_type":"default","rope_theta":10000},
            "attention_output_bias":true,"convolution_bias":true,"subsampling_conv_kernel_size":3,
            "subsampling_conv_stride":2,"feed_forward_residual_scale":0.5,
            "intermediate_size":2304,"conv_kernel_size":9,"subsampling_factor":8,"num_mel_bins":128},
            "decoder_config":{"vocab_size":16384,"hidden_size":1024,"num_hidden_layers":4,
            "hidden_act":"silu","attention_bias":false,"mlp_bias":false,
            "rms_norm_eps":2.44140625e-10,"rope_parameters":{"rope_type":"default","rope_theta":10000},
            "encoder_hidden_size":768,"max_position_embeddings":4096,
            "num_attention_heads":8,"num_key_value_heads":4,"head_dim":128,"intermediate_size":3072,"eos_token_id":3},
            "alignment_head_config":{"word_timestamp_layer":8,"vocab_size":14965,
            "word_boundary_layer":18,"hidden_size":256,"kernel_size":5}})";
    }
    ~Fixture() { std::filesystem::remove_all(dir); }

    void checkpoint(bool gap = false) {
        std::ostringstream h;
        uint64_t pos = gap ? 8 : 0;
        bool first = true;
        auto add = [&](std::string name, std::span<const uint32_t> dims) {
            h << (first ? "{" : ",") << '"' << name << R"(":{"dtype":")"
              << (dims.empty() ? "I64" : "BF16") << R"(","shape":[)";
            first = false;
            uint64_t bytes = dims.empty() ? 8 : 2;
            for (size_t i = 0; i < dims.size(); ++i) {
                h << (i ? "," : "") << dims[i];
                bytes *= dims[i];
            }
            h << R"(],"data_offsets":[)" << pos << ',' << pos + bytes << "]}";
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
            for (auto n : {"conv.bias", "norm.weight", "norm.bias", "pw.bias"})
                add(p + n, std::array{256u});
        }

        auto tensors = resident_tensors(plan);
        CHECK(tensors.size() == 882);
        std::reverse(tensors.begin(), tensors.end());
        std::vector<std::pair<uint64_t, uint32_t>> markers;
        for (const auto *t : tensors) {
            uint32_t tag = 0x7fc00000u + uint32_t(markers.size());
            markers.emplace_back(pos, tag);
            tags[{unsigned(t->bo), t->bo_offset}] = tag;
            add(t->name, std::span(t->shape).first(t->rank));
        }
        h << '}';
        std::ofstream f(dir + "/model.safetensors", std::ios::binary);
        const auto raw = h.str();
        uint64_t len = raw.size();
        f.write(reinterpret_cast<const char *>(&len), 8);
        f << raw;
        f.seekp(8 + len + pos - 1);
        f.put(0);
        for (auto [offset, tag] : markers) {
            f.seekp(8 + len + offset);
            f.write(reinterpret_cast<const char *>(&tag), sizeof(tag));
        }
        CHECK(f.good());
    }
};

struct Host : XrtHostApi {
    Fixture &fixture;
    explicit Host(Fixture &fixture) : fixture(fixture) {}
    uint64_t unit = 0, next = 0, alive = 0, written = 0, flushed = 0;
    unsigned tags = 0;
    bool fail_write = false, fail_sync = false, fail_wait = false;
    uint64_t now = 0;
    uint32_t columns = 2;

    hm_audio_status_t initialize_device(uint32_t, std::string &) override { return HM_AUDIO_OK; }
    void shutdown_device() override { CHECK(!alive); }
    hm_audio_status_t load_unit(const std::string &, const std::string &, const std::string &name,
                               uint64_t &id, HostUnitInfo &info, std::string &) override {
        id = ++unit;
        info.kernel_name = name;
        info.arg_count = 6;
        info.arg_group_ids = {-1,1,-1,3,4,5};
        info.arg_metadata_known = true;
        info.arg_is_buffer = {false, true, false, true, true, true};
        info.partition_cols = name == "HM_ROWOPS" ? 1 : columns;
        return HM_AUDIO_OK;
    }
    void unload_unit(uint64_t) override {}
    hm_audio_status_t create_bo(uint64_t slot, uint32_t arg, uint64_t size, bool cacheable,
                               uint64_t &id, std::string &) override {
        CHECK(next < 4 && size == fixture.plan.bos[next].bo_bytes);
        CHECK(slot == (next == 2 ? unit : 1u) && arg == 4 && !cacheable);
        id = ++next;
        ++alive;
        return HM_AUDIO_OK;
    }
    hm_audio_status_t write_bo(uint64_t id, uint64_t off, const void *data, size_t n,
                               std::string &) override {
        if (fail_write) return HM_AUDIO_ERR_BACKEND;
        CHECK(!flushed && id && id <= 4);
        auto it = fixture.tags.find({unsigned(id - 1), off});
        if (it != fixture.tags.end()) {
            CHECK(n >= 4 && !std::memcmp(data, &it->second, 4));
            ++tags;
        }
        written += n;
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t id, DmaDirection dir, uint64_t off, uint64_t n,
                              std::string &) override {
        CHECK(written == 908090090 && tags == 882);
        CHECK(dir == DmaDirection::ToDevice && !off && id && id <= 4);
        CHECK(n == fixture.plan.bos[id - 1].used_bytes);
        if (fail_sync && id == 3) return HM_AUDIO_ERR_BACKEND;
        flushed += n;
        return HM_AUDIO_OK;
    }
    void destroy_bo(uint64_t) override { CHECK(alive); --alive; }
    hm_audio_status_t launch(uint64_t, const KernelAbi &, const KernelInvocation &, uint64_t &,
                             std::string &) override { std::abort(); }
    HostWaitResult wait_run(uint64_t, uint32_t, std::string &) override { std::abort(); }
    hm_audio_status_t abort_run(uint64_t, std::string &) override { std::abort(); }
    HostWaitResult drain_run(uint64_t, uint32_t, std::string &) override { std::abort(); }
    void release_run(uint64_t) override { std::abort(); }
};

void test_upload(Fixture &f) {
    AotManifest m;
    m.precision = kPureBf16PrecisionId;
    m.fastflowlm_version = kPinnedFlmVersion;
    m.fastflowlm_commit = kPinnedFlmCommit;
    m.fastflowlm_license = kPinnedFlmLicense;
    m.aie_build_image = kPinnedAieBuildImage;
    m.xrt_version = kPinnedXrtVersion;
    m.mlir_aie_commit = kPinnedMlirAieCommit;
    m.peano_version = kPinnedPeanoVersion;
    for (const auto &spec : bucket_table())
        m.buckets[spec.index] = {spec.duration_s, {"a", ""}, {"b", ""}};
    m.dec_one_xclbin.rel_path = "c";
    m.dec_one_switches.rel_path = "d";
    for (int fault = 0; fault < 4; ++fault) {
        Host host(f);
        host.fail_write = fault == 1;
        host.fail_sync = fault == 2;
        host.fail_wait = fault == 3;
        XrtAotExecutor exec;
        exec.set_host_api(&host);
        std::string err;
        CHECK(exec.set_clock({[](void *p) { return static_cast<Host *>(p)->now; },
                              [](uint64_t ns, void *p) {
                                  if (static_cast<Host *>(p)->fail_wait) return false;
                                  static_cast<Host *>(p)->now += ns;
                                  return true;
                              }, &host}, err) == HM_AUDIO_OK);
        CHECK(exec.initialize(f.dir, m, err) == HM_AUDIO_OK);
        ResidentBos ids{};
        const auto st = load_resident_weights(f.dir, exec, ids, err);
        if (fault) {
            CHECK(st == HM_AUDIO_ERR_BACKEND && !exec.weights_resident() && !host.alive);
            CHECK(ids == ResidentBos{});
        } else {
            CHECK(st == HM_AUDIO_OK && exec.weights_resident() && host.alive == 4);
            CHECK(host.flushed == 908090090 && host.now > 0);
            CHECK(exec.pacing_bytes_accounted() == 908090090);
            CHECK(ids == (ResidentBos{1, 2, 3, 4, 0}));
        }
        exec.shutdown();
        CHECK(!host.alive && !exec.weights_resident());
    }
}

struct Chunk final : NpuChunk {
    std::vector<uint32_t> prefix;
    bool invalid = false;
    hm_audio_status_t encode(const BucketSelection &sel, std::span<const uint16_t> mel,
                             std::span<uint32_t> ctc, std::string &) override {
        CHECK(sel.input_frames == 101 && sel.valid_frames == 100);
        CHECK(mel.size() == 101 * 128 && ctc.size() == 13);
        CHECK(mel[0] == 0x3f80 && mel[1] == 0x3f82 && mel[2] == 0x8000);
        CHECK(std::all_of(mel.begin() + 100 * 128, mel.end(), [](auto x) { return !x; }));
        std::fill(ctc.begin(), ctc.end(), kDefaultCtcBlankId);
        ctc[0] = 21; ctc[1] = 21; ctc[2] = 22; ctc[3] = 23;
        return HM_AUDIO_OK;
    }

    hm_audio_status_t decode(uint32_t pos, std::span<const uint32_t> in,
                             std::span<uint32_t> out, std::string &) override {
        CHECK(pos <= prefix.size() && in.size() == out.size() && in.size() <= 8);
        prefix.resize(pos);
        constexpr uint32_t target[] = {10, 11, 12, 3};
        for (size_t j = 0; j < in.size(); ++j) {
            prefix.push_back(in[j]);
            const auto len = prefix.size();
            bool match = len >= 6 && len < 10 &&
                         std::equal(prefix.begin() + 6, prefix.end(), target);
            out[j] = invalid ? kDecoderVocabSize : (match ? target[len - 6] : 99);
        }
        return HM_AUDIO_OK;
    }
};

KernelSyscallOps mock_device() {
    KernelSyscallOps ops;
    ops.open_fn = [](const char *, int, void *) { return 5; };
    ops.close_fn = [](int, void *) { return 0; };
    ops.fstat_fn = [](int, struct stat *st, void *) { st->st_mode = S_IFCHR; return 0; };
    ops.ioctl_fn = [](int, unsigned long req, void *arg, void *) {
        if (req == DRM_IOCTL_AMDXDNA_GET_INFO) {
            const auto info = static_cast<amdxdna_drm_get_info *>(arg);
            if (info->param == DRM_AMDXDNA_QUERY_FIRMWARE_VERSION) {
                auto fw = reinterpret_cast<amdxdna_drm_query_firmware_version *>(info->buffer);
                fw->major = fw->minor = 1;
            } else {
                auto meta = reinterpret_cast<amdxdna_drm_query_aie_metadata *>(info->buffer);
                meta->cols = 8;
                meta->rows = 4;
            }
        } else if (req == DRM_IOCTL_AMDXDNA_CREATE_BO) {
            static_cast<amdxdna_drm_create_bo *>(arg)->handle = 9;
        } else if (req == DRM_IOCTL_AMDXDNA_SET_STATE) {
            auto state = static_cast<amdxdna_drm_set_state *>(arg);
            CHECK(reinterpret_cast<amdxdna_drm_set_power_mode *>(state->buffer)->power_mode == 1);
        } else CHECK(req == DRM_IOCTL_AMDXDNA_GET_BO_INFO || req == DRM_IOCTL_GEM_CLOSE);
        return 0;
    };
    ops.mmap_fn = [](void *, size_t n, int, int, int, off_t, void *) { return std::calloc(n, 1); };
    ops.munmap_fn = [](void *ptr, size_t n, void *) {
        auto bytes = static_cast<uint8_t *>(ptr);
        CHECK(std::all_of(bytes, bytes + n, [](auto x) { return !x; }));
        std::free(ptr);
        return 0;
    };
    return ops;
}

void test_session(Fixture &f) {
    std::ofstream(f.dir + "/processor_config.json") <<
        R"({"prompt_slots":{"language":{"values":["en"],"auto":"en"}}})";
    std::filesystem::create_directory(f.dir + "/alignment_tokenizer");
    std::ofstream(f.dir + "/alignment_tokenizer/tokenizer.json") <<
        R"({"model":{"vocab":{"▁cat":21,"▁dog":22,"▁fish":23}}})";
    {
        std::ofstream vocab(f.dir + "/tokenizer.json");
        vocab << R"({"model":{"vocab":{"▁":0,"<|startofcontext|>":1,"<|startoftranscript|>":2,
                  "<|endoftext|>":3,"<|pnc|>":4,"<|verbatim|>":5,"<|clean|>":6,
                  "<|en|>":7,"▁cat":10,"▁dog":11,"▁fish":12)";
        for (unsigned i = 0; i < kDecoderVocabSize; ++i)
            if (i == 8 || i == 9 || i > 12) vocab << ",\"v" << i << "\":" << i;
        vocab << "}}}";
    }

    PluginContext ctx;
    std::string detail;
    CHECK(ctx.tokenizer.load(f.dir, detail));
    ctx.open_chunk = [](PluginContext &) -> std::unique_ptr<NpuChunk> {
        return std::make_unique<Chunk>();
    };
    std::vector<float> mel(101 * 128);
    mel[0] = std::bit_cast<float>(0x3f808000u);
    mel[1] = std::bit_cast<float>(0x3f818000u);
    mel[2] = -0.0f;
    mel.back() = 8;
    std::vector<uint8_t> mask(101, 1);
    mask.back() = 0;
    char err[256]{};
    const auto &api = hm_audio_xdna2_backend_v2;
    for (int mode : {HM_AUDIO_VERBATIM, HM_AUDIO_CLEAN}) {
        char text[13]{};
        auto transcribe = [&](size_t cap) {
            return api.transcribe_features(&ctx, mel.data(), 101, mask.data(), 128,
                                           "en", mode, text, cap, err, sizeof(err));
        };
        CHECK(transcribe(sizeof(text)) == HM_AUDIO_OK);
        CHECK(!std::strcmp(text, "cat dog fish"));
        CHECK(transcribe(sizeof(text) - 1) == HM_AUDIO_ERR_INVALID && !text[0]);
        const auto first = mel[0];
        for (uint32_t bits : {0x7fc00001u, 0x7f7fffffu, 0xff800000u}) {
            mel[0] = std::bit_cast<float>(bits);
            CHECK(transcribe(sizeof(text)) == HM_AUDIO_ERR_INVALID);
        }
        mel[0] = first;
        auto valid = ctx.open_chunk;
        ctx.open_chunk = [](PluginContext &) -> std::unique_ptr<NpuChunk> {
            auto chunk = std::make_unique<Chunk>();
            chunk->invalid = true;
            return chunk;
        };
        CHECK(transcribe(sizeof(text)) == HM_AUDIO_ERR_BACKEND && !text[0]);
        ctx.open_chunk = valid;
    }
    auto ops = mock_device();
    CHECK(ctx.device.open("fake", ops, detail) == HM_AUDIO_OK);
    CHECK(api.set_power_mode(&ctx, 1, 2, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(api.set_power_mode(&ctx, 0, 2, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(api.set_power_mode(&ctx, 1, 4, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    uint64_t caps, sram;
    uint32_t max_batch, max_k;
    CHECK(api.query_caps(&ctx, &caps, &max_batch, &max_k, &sram, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(!(caps & (HM_AUDIO_CAP_ZERO_COPY_BO | HM_AUDIO_CAP_BATCH_DECODE)));
    CHECK(max_batch == 0 && max_k == 0);
    hm_audio_session_cfg_t cfg{};
    cfg.struct_size = sizeof(cfg);
    uint64_t sid, bo;
    CHECK(api.session_open(&ctx, &cfg, &sid, err, sizeof(err)) == HM_AUDIO_OK);
    void *map = nullptr;
    const auto bytes = 2 * mel.size();
    ctx.gemm.pinned_bytes = kDefaultPinnedRamBudgetBytes - pinned_size(bytes + 2);
    CHECK(api.bo_create(&ctx, pinned_size(bytes + 2) + 1, HM_AUDIO_BO_KIND_BYTES, 0,
                        &bo, &map, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(!bo && !map && !ctx.external_bytes);
    CHECK(api.bo_create(&ctx, bytes + 2, HM_AUDIO_BO_KIND_MEL_BF16, HM_AUDIO_BO_HOST_MAP,
                        &bo, &map, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(ctx.external_bytes == pinned_size(bytes + 2));
    uint64_t extra;
    CHECK(api.bo_create(&ctx, 1, HM_AUDIO_BO_KIND_BYTES, 0, &extra, nullptr, err,
                        sizeof(err)) == HM_AUDIO_ERR_INVALID);
    const uint16_t rounded[] = {0x3f80, 0x3f82, 0x8000};
    std::memcpy(static_cast<uint8_t *>(map) + 2, rounded, sizeof(rounded));
    auto push = [&](unsigned seq, uint64_t off) {
        return api.session_push_chunk(&ctx, sid, bo, off, 101, 100, seq, 0, nullptr, err, sizeof(err));
    };
    CHECK(push(1, 2) == HM_AUDIO_ERR_INVALID);
    CHECK(push(0, UINT64_MAX - 1) == HM_AUDIO_ERR_INVALID);
    CHECK(push(0, 2) == HM_AUDIO_OK);
    CHECK(push(0, 2) == HM_AUDIO_ERR_INVALID);
    hm_audio_decode_item_t item{};
    item.session = sid;
    auto step = [&] { return api.session_decode_batch(&ctx, &item, 1, 0, nullptr, err, sizeof(err)); };
    uint32_t drafts[] = {10, 81, 12, 9, 9, 9, 9};
    item.mode = HM_AUDIO_DECODE_VERIFY;
    item.input_tokens = drafts;
    item.n_input = 7;
    CHECK(step() == HM_AUDIO_OK && item.out_accepted == 1 && item.out_next_token == 11);
    item.mode = HM_AUDIO_DECODE_GREEDY;
    item.n_input = 0;
    item.input_tokens = nullptr;
    CHECK(step() == HM_AUDIO_OK && item.out_next_token == 12 && !item.out_eos);
    CHECK(step() == HM_AUDIO_OK && item.out_next_token == 3 && item.out_eos);
    CHECK(step() == HM_AUDIO_ERR_INVALID);
    CHECK(push(1, 2) == HM_AUDIO_OK);
    CHECK(api.bo_destroy(&ctx, bo, err, sizeof(err)) == HM_AUDIO_OK && !ctx.external_bytes);
    for (auto expected : {10u, 11u, 12u, 3u}) CHECK(step() == HM_AUDIO_OK && item.out_next_token == expected);
    CHECK(api.session_cancel(&ctx, sid, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(step() == HM_AUDIO_ERR_INVALID);
    CHECK(api.session_close(&ctx, sid, err, sizeof(err)) == HM_AUDIO_OK);
}

DpmPrograms test_dpm(const std::string &dir) {
    std::ostringstream json;
    auto artifact = [&](const std::string &path) {
        const auto bytes = path + std::string(4 - path.size() % 4, '!');
        std::ofstream(dir + "/" + path) << bytes;
        auto sha = sha256_hex(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
        return "{\"path\":\"" + path + "\",\"sha256\":\"" + sha + "\"}";
    };
    auto shape_map = [&](int m, const std::string &a) {
        json << ",\"shapes\":{";
        bool first = true;
        auto shape = [&](int rows, int k, int n) {
            json << (first ? "\"" : ",\"");
            first = false;
            if (!m) json << "m" << rows << "_";
            json << "k" << k << "_n" << n << "\":" << a.substr(0, a.size() - 1)
                 << ",\"m_padded\":" << rows << ",\"k\":" << k << ",\"n\":" << n << '}';
        };
        if (m) {
            for (int n : {768, 1536, 2304, 1024, 15104}) shape(m, 768, n);
            shape(m, 4096, 768);
            shape(m, 2304, 768);
            shape(m, 1024, 1024);
        } else {
            for (int rows : {8, 16}) {
                for (int n : {512, 1024, 3072, 16384}) shape(rows, 1024, n);
                shape(rows, 3072, 1024);
            }
        }
        json << '}';
    };
    json << R"({"binding_abi":{"kernel_name":"MLIR_AIE","instance":"MLIRAIE","dpu_kernel_id":2305,
             "opcode":3,"arg_indices":{"opcode":0,"instr":1,"ninstr":2,"a":3,"b":4,"c":5},
             "tile_m":4,"tile_n":64,"k_chunk":64,"rounding":"rnd_conv_even","layout_version":1},)"
         << "\"fastflowlm_version\":\"" << kPinnedFlmVersion
         << "\",\"fastflowlm_commit\":\"" << kPinnedFlmCommit
         << "\",\"fastflowlm_license\":\"" << kPinnedFlmLicense
         << "\",\"aie_build_image\":\"" << kPinnedAieBuildImage
         << "\",\"xrt_version\":\"" << kPinnedXrtVersion
         << "\",\"mlir_aie_commit\":\"" << kPinnedMlirAieCommit
         << "\",\"peano_version\":\"" << kPinnedPeanoVersion
         << "\",\"precision\":\"" << kPureBf16PrecisionId << "\",";
    for (int cols : {8, 1, 2}) {
        const auto suffix = std::to_string(cols);
        const auto xcl = artifact("enc" + suffix);
        const auto sw = artifact("sw" + suffix);
        if (cols < 8)
            json << "\"enc_" << cols << "col\":{\"cols\":" << cols << ",\"xclbin\":" << xcl << ',';
        json << "\"buckets\":[";
        constexpr unsigned ms[] = {16, 32, 64, 112, 208, 448};
        for (const auto &b : bucket_table()) {
            if (b.index) json << ',';
            json << "{\"duration_s\":" << b.duration_s << ",\"switches\":" << sw;
            if (cols == 8) json << ",\"xclbin\":" << xcl;
            else {
                json << ",\"m_padded\":" << ms[b.index];
                shape_map(ms[b.index], sw);
            }
            json << '}';
        }
        json << (cols == 8 ? "]," : "]},") << "\"dec_one";
        if (cols < 8) json << '_' << cols << "col";
        json << "\":{\"xclbin\":" << artifact("dec" + suffix) << ",\"switches\":" << sw;
        if (cols < 8) {
            json << ",\"cols\":" << cols;
            shape_map(0, sw);
        }
        json << '}';
        if (cols == 8) json << ",\"dpm0\":{";
        else if (cols == 1) json << ',';
    }
    json << "}}";
    const auto path = dir + "/manifest.json";
    std::ofstream(path) << json.str();
    DpmPrograms result;
    std::string err;
    for (unsigned cols : {1, 2}) {
        CHECK(load_dpm_programs(dir, cols, result, err));
        CHECK(result.manifest.dec_one_xclbin.rel_path == "dec" + std::to_string(cols));
        CHECK(result.decoder.size() == 10);
        for (unsigned i = 0; i < 6; ++i) {
            CHECK(result.manifest.buckets[i].xclbin.rel_path == "enc" + std::to_string(cols));
            CHECK(result.encoder[i].size() == 8);
        }
    }
    DpmPrograms invalid;
    CHECK(!load_dpm_programs(dir, 8, invalid, err));
    for (auto [from, to] : {std::pair{"\"a\":3", "\"a\":4"}, {"\"cols\":2", "\"cols\":8"},
                            {"\"m_padded\":16", "\"m_padded\":32"}, {"k768_n15104", "k768_n14965"},
                            {"\"enc1\"", "\"../enc1\""}, {"\"enc_2col\"", "\"enc_1col\""}}) {
        auto bad = json.str();
        bad.replace(bad.find(from), std::strlen(from), to);
        std::ofstream(path) << bad;
        CHECK(!load_dpm_programs(dir, 2, invalid, err));
    }
    auto alias = json.str();
    auto two = artifact("enc2");
    alias.replace(alias.find(two), two.size(), artifact("enc8"));
    std::ofstream(path) << alias;
    CHECK(!load_dpm_programs(dir, 2, invalid, err));
    std::ofstream(path) << json.str();
    std::ofstream(dir + "/sw2") << "xxxx";
    CHECK(!load_dpm_programs(dir, 2, invalid, err));
    artifact("sw2");
    return result;
}

struct PanelHost final : Host {
    using Host::Host;
    struct Buffer {
        unsigned arg;
        size_t bytes;
        bool synced;
        bool row, bias;
    };
    std::map<uint64_t, Buffer> buffers;
    uint64_t panels = 0, switches = 0, last_panel = 0, synced_input = 0, synced_output = 0;
    bool completed = false;
    bool graph = false;
    rowops::Command cmd{};
    unsigned row_calls = 0;
    uint64_t row_dma = 0;
    uint64_t bias_dma = 0, bias_load = 0, bias_bos = 0;
    unsigned bias_calls = 0, bias_panels = 0, bias_switches = 0, row_linear = 0;
    const RowPackage *package = nullptr;
    std::map<uint16_t, std::pair<bias::Layout, uint16_t>> expected_panels;
    hm_audio_status_t create_bo_ex(uint64_t slot, uint32_t arg, uint64_t bytes, KernelBoFlag flag,
                                  uint64_t &id, std::string &) override {
        CHECK(flag == (arg == 1 ? KernelBoFlag::Cacheable : KernelBoFlag::HostOnly));
        id = buffers.size() + 100;
        if (package && slot == 4) bias_bos += bytes;
        buffers.emplace(id, Buffer{arg, bytes, false, package && slot == 3, package && slot == 4});
        ++alive;
        return HM_AUDIO_OK;
    }
    hm_audio_status_t write_bo(uint64_t id, uint64_t off, const void *data, size_t n,
                              std::string &err) override {
        if (id <= 4) return Host::write_bo(id, off, data, n, err);
        auto &b = buffers.at(id);
        CHECK(!off && n == b.bytes && !b.synced);
        if (b.bias) {
            if (b.arg == 4) {
                const auto *bits = static_cast<const uint16_t *>(data);
                const auto &[layout, tag] = expected_panels.at(bits[0]);
                CHECK(layout.b_bytes() == n && bits[layout.b(1, 0)] == 0x7fc0);
                CHECK(bits[layout.bias(0)] == tag && bits[layout.bias(1)] == 0x7fc0);
                CHECK(bits[4096] == (layout.k == 9 ? tag : 0));
                expected_panels.erase(bits[0]);
            } else CHECK(b.arg == 1 || b.arg == 3);
            return HM_AUDIO_OK;
        }
        if (b.row) {
            if (b.arg == 1) {
                CHECK(package->switches.size() == n && !std::memcmp(data, package->switches.data(), n));
            } else if (b.arg == 3) {
                CHECK(n == sizeof(rowops::Input));
                std::memcpy(&cmd, data, sizeof(cmd));
                CHECK(rowops::valid_command(cmd));
                if (cmd.op == rowops::Op::LinearBias) ++row_linear;
            } else {
                CHECK(b.arg == 4 && n == sizeof(rowops::Aux));
                if (cmd.op == rowops::Op::Glu) CHECK(!std::memcmp(data, package->sigmoid.data(), n));
                if (cmd.op == rowops::Op::SwiGlu || cmd.op == rowops::Op::Silu)
                    CHECK(!std::memcmp(static_cast<const char *>(data) + 8192, package->silu.data(), 8192));
            }
            return HM_AUDIO_OK;
        }
        if (b.arg == 4) {
            const auto *bits = static_cast<const uint16_t *>(data);
            // The first two file words belong to W[0,0] and W[0,1].
            CHECK(bits[64] == 0x7fc0 && bits[1] == 0);
            if (n == 15104u * 768u * 2u) CHECK(bits[n / 2 - 1] == 0);
        } else if (b.arg == 3) {
            CHECK(*static_cast<const uint16_t *>(data) == 0x3f80 ||
                  (graph && *static_cast<const uint16_t *>(data) == 0x4040));
        } else CHECK(b.arg == 1 && n && n % 4 == 0);
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t id, DmaDirection dir, uint64_t off, uint64_t n,
                             std::string &err) override {
        if (id <= 4) return Host::sync_bo(id, dir, off, n, err);
        auto &b = buffers.at(id);
        CHECK(!off && n == b.bytes);
        CHECK(dir == (b.arg == 5 ? DmaDirection::FromDevice : DmaDirection::ToDevice));
        if (b.bias) {
            CHECK(!b.synced);
            b.synced = true;
            if (b.arg == 1 || b.arg == 4) {
                if (b.arg == 1) ++bias_switches;
                else ++bias_panels;
                bias_load += n;
            } else bias_dma += n;
            if (b.arg == 5) CHECK(completed);
            return HM_AUDIO_OK;
        }
        if (b.row) {
            CHECK(!b.synced);
            b.synced = true;
            if (b.arg != 1) row_dma += n;
            if (b.arg == 5) CHECK(completed);
            return HM_AUDIO_OK;
        }
        if (b.arg == 5) {
            CHECK(completed);
            synced_output = id;
        } else if (b.arg == 3) synced_input = id;
        else {
            CHECK(!b.synced);
            b.synced = true;
            if (b.arg == 1) ++switches;
            else ++panels;
        }
        return HM_AUDIO_OK;
    }
    hm_audio_status_t launch(uint64_t slot, const KernelAbi &abi, const KernelInvocation &call,
                             uint64_t &run, std::string &) override {
        if (abi.kernel_name == "HM_BIAS") {
            CHECK(slot == 4 && call.scalars[0].value == 3 &&
                  call.scalars[1].value * 4 == buffers.at(call.buffers[0].bo_handle).bytes);
            for (auto &binding : call.buffers) {
                auto &b = buffers.at(binding.bo_handle);
                CHECK(b.bias && b.synced == (b.arg != 5));
                if (b.arg == 3) b.synced = false;
            }
            ++bias_calls;
            completed = false;
            run = 3;
            return HM_AUDIO_OK;
        }
        if (abi.kernel_name == "HM_ROWOPS") {
            CHECK(slot == 3 && call.scalars[0].value == 3 &&
                  call.scalars[1].value == package->switches.size()/4);
            for (auto &binding : call.buffers) {
                auto &b = buffers.at(binding.bo_handle);
                CHECK(b.row && b.synced == (b.arg != 5));
                if (b.arg != 1) b.synced = false;
            }
            ++row_calls;
            completed = false;
            run = 2;
            return HM_AUDIO_OK;
        }
        CHECK(abi.kernel_name == "MLIR_AIE" && call.scalars[0].value == 3);
        CHECK(call.buffers[1].bo_handle == synced_input);
        last_panel = call.buffers[2].bo_handle;
        CHECK(buffers.at(last_panel).synced);
        completed = false;
        run = 1;
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t, uint32_t, std::string &) override {
        completed = true;
        return HostWaitResult::Completed;
    }
    void release_run(uint64_t) override { CHECK(completed); }
    hm_audio_status_t read_bo(uint64_t id, uint64_t off, void *data, size_t n,
                             std::string &) override {
        if (id <= 4) {
            CHECK(off + n <= fixture.plan.bos[id - 1].used_bytes);
            if (!expected_panels.empty()) {
                // Recreate the sparse fixture bytes at canonical BO offsets.
                CHECK(n >= 4);
                const auto tag = fixture.tags.at({unsigned(id-1), off});
                std::memset(data, 0, n);
                std::memcpy(data, &tag, 4);
            } else {
                std::fill_n(static_cast<uint16_t *>(data), n / 2, 0x3f80);
            }
            return HM_AUDIO_OK;
        }
        auto &buf = buffers.at(id);
        if (buf.bias) {
            CHECK(completed && buf.synced && buf.arg == 5 && !off && n == buf.bytes);
            std::fill_n(static_cast<uint16_t *>(data), n/2, 0x3f80);
            buf.synced = false;
            return HM_AUDIO_OK;
        }
        if (buf.row) {
            CHECK(completed && buf.synced && buf.arg == 5 && !off && n == sizeof(rowops::Output));
            rowops::Output out{};
            out.reply = {rowops::Status::Ok, cmd.op, rowops::output_count(cmd), 0, {}};
            if (cmd.op == rowops::Op::Argmax)
                out.reply.argmax_id = cmd.width == 14965 ? kDefaultCtcBlankId : 3;
            std::fill_n(out.data, out.reply.count, 0x3f80);
            std::memcpy(data, &out, n);
            buf.synced = false;
            return HM_AUDIO_OK;
        }
        CHECK(completed && synced_output == id && !off && n == buffers.at(id).bytes);
        auto *bits = static_cast<uint16_t *>(data);
        std::fill_n(bits, n / 2, 0u);
        bits[0] = 0x4040;
        bits[1] = 0x3f81;
        synced_output = 0;
        return HM_AUDIO_OK;
    }
};

// Exercise real row/bias bindings against PanelHost only. The native graph
// refuses this collection of independent contexts. There is no device here.
struct HostGraph final : NpuGraph, RowTransport {
    PluginContext &ctx;
    const RowPackage &pkg;
    RowOpsRuntime rows;
    FusedProjections bias;
    std::unique_ptr<void, decltype(&std::free)> memory{
        std::aligned_alloc(64, kActivationKvRingBytes), std::free};
    GraphRing ring{{static_cast<uint16_t *>(memory.get()), kActivationKvRingBytes / 2}};
    uint64_t charge;

    HostGraph(PluginContext &ctx, PanelHost &host, const char *dir, std::string &err)
        : ctx(ctx), pkg(*host.package), rows(ctx.executor), bias(ctx) {
        CHECK(memory && host.unit == 2);
        auto &exec = ctx.executor;
        CHECK(exec.load_rowops_unit(pkg.binary_path, pkg.binary.sha256,
                                    pkg.switches_path, err) == HM_AUDIO_OK);
        RowOpsInit init{pkg.switches, pkg.silu, {}};
        init.sigmoid_f32.resize(pkg.sigmoid.size() * 2);
        std::memcpy(init.sigmoid_f32.data(), pkg.sigmoid.data(), init.sigmoid_f32.size());
        CHECK(rows.initialize(init, err) == HM_AUDIO_OK);
        charge = pinned_size(pkg.switches.size()) + pinned_size(sizeof(rowops::Input)) +
                 pinned_size(sizeof(rowops::Aux)) + pinned_size(sizeof(rowops::Output));
        ctx.gemm.pinned_bytes += charge;
        if (!ctx.gemm.fused.empty()) {
            BiasPackage programs;
            CHECK(load_bias_package(dir, host.columns, programs, err));
            auto saved = ctx.gemm.pinned_bytes;
            ctx.gemm.pinned_bytes = exec.config().max_total_bo_bytes;
            CHECK(bias.initialize(programs, err) == HM_AUDIO_ERR_INVALID && host.unit == 3);
            ctx.gemm.pinned_bytes = saved;
            for (const auto &[name, p] : ctx.gemm.fused) {
                auto marker = [&](const PlannedTensor &t) {
                    return uint16_t(host.fixture.tags.at({unsigned(t.bo), t.bo_offset}));
                };
                const hm::audio::xdna2::bias::Layout layout{host.columns, 16, p.k,
                                                             p.n == 14965 ? 15104u : p.n};
                CHECK(host.expected_panels.emplace(marker(*p.matrix),
                                                   std::pair{layout, marker(*p.bias)}).second);
            }
            auto status = bias.initialize(programs, err);
            CHECK(host.expected_panels.empty());
            if (status != HM_AUDIO_OK) std::fprintf(stderr, "bias setup: %s\n", err.c_str());
            CHECK(status == HM_AUDIO_OK && host.unit == 4);
            CHECK(bias.report().host_bo_bytes == host.bias_bos);
            CHECK(bias.report().load_dma_bytes_total == host.bias_load);
        }
    }
    ~HostGraph() override { ctx.gemm.pinned_bytes -= charge; }
    std::unique_ptr<NpuChunk> open(std::string &err) override {
        return make_graph_chunk(ctx.executor, ctx.gemm, ctx.weights, ring, *this, pkg.tables(), err);
    }
    hm_audio_status_t read(uint64_t id, uint64_t offset, std::span<uint16_t> dst,
                           std::string &err) override {
        return rows.read(id, offset, dst, err);
    }
    hm_audio_status_t submit(const rowops::Input &a, const rowops::Aux &b,
                             rowops::Output &out, std::string &err) override {
        return rows.submit(a, b, out, err);
    }
    hm_audio_status_t project_bias(std::string_view name, std::span<const uint16_t> src,
                                   std::span<uint16_t> dst, std::string &err) override {
        return bias.project(name, src, dst, err);
    }
};

void test_graph(XrtAotExecutor &, GemmBank &, const ResidentBos &, GraphTables);

void test_panels(Fixture &f, DpmPrograms programs, unsigned cols, const RowPackage *pkg = nullptr,
                 const char *dir = nullptr, RowManifest mode = RowManifest::Fragment,
                 bool fused = false) {
    for (bool shared : {true, false}) {
        PanelHost host(f);
        host.columns = cols;
        PluginContext ctx;
        auto &exec = ctx.executor;
        exec.set_host_api(&host);
        std::string err;
        CHECK(exec.set_clock({[](void *p) { return static_cast<Host *>(p)->now; },
                              [](uint64_t ns, void *p) {
                                  static_cast<Host *>(p)->now += ns;
                                  return true;
                              }, &host}, err) == HM_AUDIO_OK);
        auto config = exec.config();
        config.limits.active_cols = cols;
        CHECK(exec.configure(config, err) == HM_AUDIO_OK);
        if (!shared) programs.manifest.buckets[1].xclbin.rel_path = "other";
        CHECK(exec.initialize(f.dir, programs.manifest, err) == HM_AUDIO_OK);
        auto &bank = ctx.gemm;
        programs.cols = 3 - cols;
        CHECK(bank.prepare(exec, programs, err) == HM_AUDIO_ERR_INVALID && !host.alive);
        programs.cols = cols;
        const auto bias = fused ? EncoderBias::Fused : EncoderBias::RowOps;
        CHECK(bank.prepare(exec, programs, err, bias) == HM_AUDIO_OK);
        CHECK(host.switches == (fused ? 28 : 58));
        auto &ids = ctx.weights;
        const auto st = load_resident_weights(f.dir, exec, ids, err, &bank);
        if (!shared) {
            CHECK(st == HM_AUDIO_ERR_INVALID && !host.alive && bank.weights.empty());
            CHECK(!exec.weights_resident());
            continue;
        }
        CHECK(st == HM_AUDIO_OK && host.panels == (fused ? 118 : 336));
        CHECK(bank.weights.size() == host.panels && bank.fused.size() == (fused ? 221 : 0));
        CHECK(host.written == 908090090 && host.flushed == host.written);
        auto total = f.plan.total_pinned_bytes;
        for (const auto &entry : host.buffers)
            total += (entry.second.bytes + 4095ull) / 4096 * 4096;
        CHECK(bank.pinned_bytes == total && total <= kDefaultPinnedRamBudgetBytes);
        std::printf("%u-col planned BO bytes including reserved KV ring: %llu\n",
                    cols, static_cast<unsigned long long>(total));
        OperationBudgetRequest req;
        std::vector<uint16_t> output;
        auto project = [&](const std::string &name, unsigned k, unsigned n) {
            std::vector<uint16_t> input(k, 0x3f80);
            CHECK(bank.project(exec, name, req, 1, input, output, err) == HM_AUDIO_OK);
            CHECK(output.size() == n && output[0] == 0x4040 && output[1] == 0x3f81);
            CHECK(host.last_panel == bank.weights.at(name).handle);
        };
        for (const auto &b : bucket_table()) {
            CHECK(select_bucket(b.mel_frames_cap, b.mel_frames_cap - 1, 512, req.bucket, err));
            project("encoder.layers.0.self_attn.linear_q.weight", 768, 768);
        }
        if (!fused) project("aux_ctc.heads.8.net.1.weight", 768, 14965);
        req.kind = OperationKind::DecoderVerify;
        req.batch_size = req.verify_k = 1;
        req.cross_kv_bytes = kMaxCrossKvBytes;
        project("transf_decoder._decoder.embedding.token_embedding.weight", 1024, 16384);
        CHECK(host.panels == (fused ? 118 : 336) && host.switches == (fused ? 28 : 58));
        host.graph = true;
        if (!pkg) test_graph(exec, bank, ids, {});
        else {
            host.package = pkg;
            CHECK(prepare_native_graph(ctx, f.dir, dir, mode, err) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
            CHECK(!ctx.graph && host.unit == 2);
            CHECK(ctx.device.open("fake", mock_device(), err) == HM_AUDIO_OK);
            auto status = prepare_native_graph(ctx, f.dir, dir, mode, err);
            CHECK(status == HM_AUDIO_ERR_INVALID && !ctx.graph && !ctx.open_chunk);
            CHECK(err.find("exceed physical cap") != std::string::npos && host.unit == 2);
            CHECK(bank.pinned_bytes == total);
            std::printf("Native activation refused before new contexts: %s\n", err.c_str());
            auto mock = std::make_unique<HostGraph>(ctx, host, dir, err);
            auto &adapter = mock->bias;
            ctx.graph = std::move(mock);
            uint64_t slots = 0;
            for (const auto &[id, bo] : host.buffers)
                if (bo.row || bo.bias) slots += (bo.bytes + 4095) / 4096 * 4096;
            CHECK(bank.pinned_bytes == total + slots && bank.pinned_bytes <= kDefaultPinnedRamBudgetBytes);
            SessionState state;
            state.prompt_ids = {1, 2, 3, 4, 5, 6};
            BucketSelection sel;
            CHECK(select_bucket(9, 8, 512, sel, err));
            std::vector<uint16_t> mel(9 * 128, 0x3f80);
            status = start_chunk(ctx, state, sel, mel.data(), HM_AUDIO_BO_KIND_MEL_BF16, err);
            if (status != HM_AUDIO_OK) std::fprintf(stderr, "slot 7 encoder: %s\n", err.c_str());
            CHECK(status == HM_AUDIO_OK && state.chunk && !ctx.graph->open(err));
            CtcVerifyResult result;
            CHECK(decode_step(ctx, state, {10, 11}, result, err) == HM_AUDIO_OK && result.hit_eos);
            CHECK(!state.chunk && host.row_calls && host.row_dma == host.row_calls * 57472ull);
            std::printf("slot 7 end-to-end mock: %u row calls, %llu data bytes, %llu planned bytes\n",
                        host.row_calls, (unsigned long long)host.row_dma, (unsigned long long)bank.pinned_bytes);
            if (fused) {
                CHECK(host.bias_panels == 221 && host.bias_switches == 48 && host.bias_calls == 221);
                CHECK(!host.row_linear && host.bias_dma == 19316736);
                CHECK(adapter.report().dma_bytes_total == host.bias_dma);
                std::printf("slot 8 mock: %u calls, %llu logical BO bytes, %llu load DMA, %llu run DMA\n",
                            host.bias_calls, (unsigned long long)host.bias_bos,
                            (unsigned long long)host.bias_load, (unsigned long long)host.bias_dma);
                // 449 valid patches cross a 448-row boundary. The second
                // call must use M=16, reuse B and discard the 15 biased tails.
                std::vector<uint16_t> x(449 * 9, 0x3f80), y(449 * 256 + 1, 0x7fff);
                const auto first = "encoder.pre_encode.conv.0.weight";
                CHECK(adapter.project(first, x, y, err) == HM_AUDIO_ERR_INVALID);
                CHECK(adapter.project(first, x, std::span(y).first(y.size()-1), err) == HM_AUDIO_OK);
                CHECK(y.back() == 0x7fff && y[y.size()-2] == 0x3f80);
                CHECK(host.bias_calls == 223 && host.bias_panels == 221 && host.bias_switches == 48);
                CHECK(host.bias_dma == 19316736 + (448+16) * (64+256) * 2);
            }
            ctx.graph.reset();
            CHECK(bank.pinned_bytes == total);
        }
        exec.shutdown();
        CHECK(!host.alive);
    }
}

void test_resident_caps_and_host_rowops_guard(Fixture &f) {
    struct FakeResidentGraph final : NpuGraph {
        bool ready = false;
        uint32_t cols = 0;
        std::unique_ptr<NpuChunk> open(std::string &) override { return {}; }
        bool is_ready() const override { return ready; }
        uint32_t active_cols() const override { return cols; }
    };
    const auto &api = hm_audio_xdna2_backend_v2;
    char err[256]{};
    uint64_t caps = 0, sram = 0;
    uint32_t max_batch = 99, max_verify = 99;
    const uint64_t expected_ready_caps =
        HM_AUDIO_CAP_V2 | HM_AUDIO_CAP_NATIVE_BF16 | HM_AUDIO_CAP_POWER_PACING |
        HM_AUDIO_CAP_CTC_SPEC_K8 | HM_AUDIO_CAP_SESSIONS;

    // Ready resident graph without open /dev/accel/accel0 stays fail-closed.
    {
        PluginContext ctx;
        auto g = std::make_unique<FakeResidentGraph>();
        g->ready = true;
        g->cols = 2;
        ctx.graph = std::move(g);
        CHECK(api.query_caps(&ctx, &caps, &max_batch, &max_verify, &sram, err, sizeof(err)) ==
              HM_AUDIO_OK);
        CHECK(caps == HM_AUDIO_CAP_V2 && max_batch == 0 && max_verify == 0 && sram == 0);
    }

    // Firmware < 1.1.0.0 fails closed at device open and keeps query_caps unready.
    {
        PluginContext ctx;
        auto g = std::make_unique<FakeResidentGraph>();
        g->ready = true;
        g->cols = 2;
        ctx.graph = std::move(g);
        auto old_fw = mock_device();
        old_fw.ioctl_fn = [](int, unsigned long req, void *arg, void *) {
            if (req == DRM_IOCTL_AMDXDNA_GET_INFO) {
                const auto info = static_cast<amdxdna_drm_get_info *>(arg);
                if (info->param == DRM_AMDXDNA_QUERY_FIRMWARE_VERSION) {
                    auto fw = reinterpret_cast<amdxdna_drm_query_firmware_version *>(info->buffer);
                    fw->major = 1;
                    fw->minor = 0;
                }
            }
            return 0;
        };
        std::string detail;
        CHECK(ctx.device.open("fake", old_fw, detail) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(api.query_caps(&ctx, &caps, &max_batch, &max_verify, &sram, err, sizeof(err)) ==
              HM_AUDIO_OK);
        CHECK(caps == HM_AUDIO_CAP_V2 && max_batch == 0 && max_verify == 0 && sram == 0);
    }

    // 2-column resident graph on a 1-column device must stay fail-closed.
    {
        PluginContext ctx;
        auto g = std::make_unique<FakeResidentGraph>();
        g->ready = true;
        g->cols = 2;
        ctx.graph = std::move(g);
        auto one_col = mock_device();
        one_col.ioctl_fn = [](int, unsigned long req, void *arg, void *) {
            if (req == DRM_IOCTL_AMDXDNA_GET_INFO) {
                const auto info = static_cast<amdxdna_drm_get_info *>(arg);
                if (info->param == DRM_AMDXDNA_QUERY_FIRMWARE_VERSION) {
                    auto fw = reinterpret_cast<amdxdna_drm_query_firmware_version *>(info->buffer);
                    fw->major = 1;
                    fw->minor = 1;
                } else {
                    auto meta = reinterpret_cast<amdxdna_drm_query_aie_metadata *>(info->buffer);
                    meta->cols = 1;
                    meta->rows = 4;
                }
            }
            return 0;
        };
        std::string detail;
        CHECK(ctx.device.open("fake", one_col, detail) == HM_AUDIO_OK);
        CHECK(ctx.device.info().aie_cols == 1u);
        CHECK(api.query_caps(&ctx, &caps, &max_batch, &max_verify, &sram, err, sizeof(err)) ==
              HM_AUDIO_OK);
        CHECK(caps == HM_AUDIO_CAP_V2 && max_batch == 0 && max_verify == 0 && sram == 0);
    }

    // Verified resident graph + open device (fw >= 1.1) reports live resident capabilities.
    {
        PluginContext ctx;
        auto g = std::make_unique<FakeResidentGraph>();
        auto *raw_g = g.get();
        ctx.graph = std::move(g);
        std::string detail;
        CHECK(ctx.device.open("fake", mock_device(), detail) == HM_AUDIO_OK);
        raw_g->ready = false;
        raw_g->cols = 2;
        CHECK(api.query_caps(&ctx, &caps, &max_batch, &max_verify, &sram, err, sizeof(err)) ==
              HM_AUDIO_OK);
        CHECK(caps == HM_AUDIO_CAP_V2 && max_batch == 0 && max_verify == 0 && sram == 0);
        raw_g->ready = true;
        raw_g->cols = 0;
        CHECK(api.query_caps(&ctx, &caps, &max_batch, &max_verify, &sram, err, sizeof(err)) ==
              HM_AUDIO_OK);
        CHECK(caps == HM_AUDIO_CAP_V2 && max_batch == 0 && max_verify == 0 && sram == 0);
        raw_g->cols = 2;
        CHECK(api.query_caps(&ctx, &caps, &max_batch, &max_verify, &sram, err, sizeof(err)) ==
              HM_AUDIO_OK);
        CHECK(caps == expected_ready_caps && max_batch == 1u && max_verify == 8u &&
              sram == 2ull * (kMemTileTotalBytes / 8u));
        CHECK((caps & (HM_AUDIO_CAP_ZERO_COPY_BO | HM_AUDIO_CAP_BATCH_DECODE |
                       HM_AUDIO_CAP_OPTIN_BFP16)) == 0);
    }

    // Host rowops guard matches the compiled-in state of halomesh_audio_xdna2_core.
    {
        struct NoInitHost final : XrtHostApi {
            int init_calls = 0;
            hm_audio_status_t initialize_device(uint32_t, std::string &) override {
                ++init_calls;
                return HM_AUDIO_ERR_BACKEND;
            }
            void shutdown_device() override {}
            hm_audio_status_t load_unit(const std::string &, const std::string &,
                                        const std::string &, uint64_t &, HostUnitInfo &,
                                        std::string &) override {
                return HM_AUDIO_ERR_BACKEND;
            }
            void unload_unit(uint64_t) override {}
            hm_audio_status_t create_bo(uint64_t, uint32_t, uint64_t, bool, uint64_t &,
                                        std::string &) override {
                return HM_AUDIO_ERR_BACKEND;
            }
            hm_audio_status_t write_bo(uint64_t, uint64_t, const void *, size_t,
                                       std::string &) override {
                return HM_AUDIO_ERR_BACKEND;
            }
            hm_audio_status_t sync_bo(uint64_t, DmaDirection, uint64_t, uint64_t,
                                      std::string &) override {
                return HM_AUDIO_ERR_BACKEND;
            }
            hm_audio_status_t read_bo(uint64_t, uint64_t, void *, size_t,
                                      std::string &) override {
                return HM_AUDIO_ERR_BACKEND;
            }
            void destroy_bo(uint64_t) override {}
            hm_audio_status_t launch(uint64_t, const KernelAbi &, const KernelInvocation &,
                                     uint64_t &, std::string &) override {
                return HM_AUDIO_ERR_BACKEND;
            }
            HostWaitResult wait_run(uint64_t, uint32_t, std::string &) override {
                return HostWaitResult::Error;
            }
            hm_audio_status_t abort_run(uint64_t, std::string &) override {
                return HM_AUDIO_ERR_BACKEND;
            }
            HostWaitResult drain_run(uint64_t, uint32_t, std::string &) override {
                return HostWaitResult::Error;
            }
            void release_run(uint64_t) override {}
        } host;
        PluginContext ctx;
        std::string detail;
        CHECK(!setenv("HALOMESH_AUDIO_HOST_ROWOPS", "1", 1));
        const hm_audio_status_t st_one =
            graph::prepare_resident_host_graph(ctx, host, f.dir, "/nonexistent", detail);
        if (graph::host_rowops_compiled_in()) {
            CHECK(st_one == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        } else {
            CHECK(st_one == HM_AUDIO_ERR_UNSUPPORTED);
        }
        CHECK(host.init_calls == 0 && !ctx.graph);
        CHECK(!setenv("HALOMESH_AUDIO_HOST_ROWOPS", "yes", 1));
        CHECK(graph::prepare_resident_host_graph(ctx, host, f.dir, "/nonexistent", detail) ==
              HM_AUDIO_ERR_INVALID);
        CHECK(host.init_calls == 0 && !ctx.graph);
        CHECK(!unsetenv("HALOMESH_AUDIO_HOST_ROWOPS"));
    }

    // Unconditional non-package check of multi-pass verify reconciliation (1-pass vs 4-pass).
    {
        struct BlankCtcChunk final : NpuChunk {
            std::vector<uint32_t> prefix;
            hm_audio_status_t encode(const BucketSelection &, std::span<const uint16_t>,
                                     std::span<uint32_t> ctc, std::string &) override {
                std::fill(ctc.begin(), ctc.end(), kDefaultCtcBlankId);
                return HM_AUDIO_OK;
            }
            hm_audio_status_t decode(uint32_t pos, std::span<const uint32_t> in,
                                     std::span<uint32_t> out, std::string &) override {
                prefix.resize(pos);
                constexpr uint32_t target[] = {10, 11, 12, 3};
                for (size_t j = 0; j < in.size(); ++j) {
                    prefix.push_back(in[j]);
                    const auto len = prefix.size();
                    out[j] = (len >= 6 && len < 10) ? target[len - 6] : 99;
                }
                return HM_AUDIO_OK;
            }
        };
        PluginContext ctx;
        std::string detail;
        CHECK(ctx.tokenizer.load(f.dir, detail));
        std::vector<float> mel(101 * 128, 0.0f);
        mel[0] = std::bit_cast<float>(0x3f808000u);
        mel[1] = std::bit_cast<float>(0x3f818000u);
        mel[2] = -0.0f;
        std::vector<uint8_t> mask(101, 1);
        mask.back() = 0;
        BucketSelection sel{};
        CHECK(select_bucket(101, 100, 512, sel, detail));
        const uint64_t min_bytes = estimate_chunk_bf16_bytes(sel, 1u, true, 1u);
        const uint64_t max_bytes = estimate_chunk_bf16_bytes(sel, 8u, true, 1u);
        char text[32]{};
        uint32_t passes = 0;

        // CTC spec accepts all 3 draft tokens in 1 pass.
        ctx.open_chunk = [](PluginContext &) -> std::unique_ptr<NpuChunk> {
            return std::make_unique<Chunk>();
        };
        CHECK(transcribe_features_impl(&ctx, mel.data(), 101, mask.data(), 128, "en",
                                       HM_AUDIO_VERBATIM, text, sizeof(text), &passes, err,
                                       sizeof(err)) == HM_AUDIO_OK);
        CHECK(passes == 1u && !std::strcmp(text, "cat dog fish"));
        const uint64_t extra_1 = shared_context_extra_bytes(sel, passes, min_bytes);
        CHECK(extra_1 == 0u && min_bytes + extra_1 < max_bytes);

        // Blank CTC draft falls back to 4 sequential AR verify passes.
        ctx.open_chunk = [](PluginContext &) -> std::unique_ptr<NpuChunk> {
            return std::make_unique<BlankCtcChunk>();
        };
        CHECK(transcribe_features_impl(&ctx, mel.data(), 101, mask.data(), 128, "en",
                                       HM_AUDIO_VERBATIM, text, sizeof(text), &passes, err,
                                       sizeof(err)) == HM_AUDIO_OK);
        CHECK(passes == 4u && !std::strcmp(text, "cat dog fish"));
        const uint64_t extra_4 = shared_context_extra_bytes(sel, passes, min_bytes);
        const uint64_t want_4 = estimate_chunk_bf16_bytes(sel, 4u, true, 1u);
        CHECK(min_bytes + extra_4 == want_4 && extra_4 > 0u && want_4 < max_bytes);
    }
}

void test_resident_graph(const std::string &model, const std::string &dir);

int main(int argc, char **argv) {
    Fixture f;
    f.checkpoint(true);
    WeightAuditSummary audit;
    std::string detail;
    CHECK(!validate_full_checkpoint(f.dir, audit, nullptr, detail));
    f.checkpoint();
    CHECK(validate_full_checkpoint(f.dir, audit, nullptr, detail));
    CHECK(audit.payload_bytes == 912037838);
    CHECK(argc >= 1 && argc <= 4);
    CHECK(argc != 4 || std::string_view(argv[3]) == "bias");
    test_panels(f, test_dpm(f.dir), 2);
    if (argc >= 2) {
        RowPackage rows;
        auto mode = RowManifest::Fragment;
        if (argc >= 3) {
            mode = std::string_view(argv[1]) == argv[2] ? RowManifest::Combined : RowManifest::Fragment;
            if (!load_row_package(argv[2], mode, rows, detail)) {
                std::fprintf(stderr, "%s\n", detail.c_str());
                return 1;
            }
            std::printf("Loaded slot 7 switches %zu bytes (%zu words) and four row tables\n",
                        rows.switches.size(), rows.switches.size() / 4);
        }
        for (auto cols : {1u, 2u}) {
            DpmPrograms programs;
            if (!load_dpm_programs(argv[1], cols, programs, detail)) {
                std::fprintf(stderr, "%s\n", detail.c_str());
                return 1;
            }
            test_panels(f, std::move(programs), cols, argc >= 3 ? &rows : nullptr, argv[2], mode, argc == 4);
            std::printf("DPM0 %u-col package passed host binding with synthetic BF16 weights and mock XRT\n", cols);
        }
    }
    test_upload(f);
    test_session(f);
    test_resident_caps_and_host_rowops_guard(f);
    if (const char *pkg = std::getenv("HALOMESH_RESIDENT_FINAL_DIR"); pkg && *pkg)
        test_resident_graph(f.dir, pkg);

#ifndef HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE
    char err[256]{};
    void *ctx = nullptr;
    const auto &api = hm_audio_xdna2_backend_v2;
    for (auto [name, value] : {std::pair{"HALOMESH_AUDIO_DRAM_CAP_GBS", "2.437"},
                              {"HALOMESH_AUDIO_COLUMNS", "4"}, {"HALOMESH_AUDIO_COLUMNS", "0"},
                              {"HALOMESH_AUDIO_DPM", "high"}}) {
        CHECK(!setenv(name, value, 1));
        CHECK(api.load("/nonexistent", &ctx, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
        CHECK(!ctx);
        CHECK(!unsetenv(name));
    }
    // A valid but split package cannot acquire independent contexts inside
    // the DPM0 limit. Detect this before opening even a missing device path.
    CHECK(!setenv("HALOMESH_AUDIO_DEVICE", (f.dir + "/missing-device").c_str(), 1));
    CHECK(!setenv("HALOMESH_AUDIO_XDNA2_AOT_DIR", f.dir.c_str(), 1));
    for (const char *cols : {"1", "2"}) {
        CHECK(!setenv("HALOMESH_AUDIO_COLUMNS", cols, 1));
        CHECK(api.load(f.dir.c_str(), &ctx, err, sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(!ctx && std::strstr(err, "independent encoder and decoder"));
    }
    CHECK(!unsetenv("HALOMESH_AUDIO_COLUMNS"));
    CHECK(!unsetenv("HALOMESH_AUDIO_XDNA2_AOT_DIR"));
    CHECK(!unsetenv("HALOMESH_AUDIO_DEVICE"));
#endif
}
