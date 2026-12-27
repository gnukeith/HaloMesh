#include "halomesh_ocr.h"
#include "halomesh_ocr_distributed.h"
#include "crop_distributor.hpp"
#include "kernels.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace hm::ocr::distributed;

constexpr uint64_t kMiB = 1024ull * 1024ull;

struct SynthDir {
    fs::path path;
    ~SynthDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_file(const fs::path &p, const std::string &s) {
    std::ofstream out(p, std::ios::binary);
    HM_CHECK(out.good());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

SynthDir build_synth_model() {
    const fs::path dir = fs::temp_directory_path() / "hm_ocr_test_crop_distributed";
    fs::remove_all(dir);
    fs::create_directories(dir);
    write_file(dir / "config.json", R"({
        "model_type": "paddleocr_vl",
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": false,
        "use_bias": false,
        "use_cache": false,
        "hidden_act": "silu",
        "use_3d_rope": true,
        "rope_is_neox_style": true,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 32,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-05,
        "rope_theta": 500000,
        "rope_scaling": { "mrope_section": [1, 1, 2], "type": "default" },
        "pad_token_id": 0,
        "image_token_id": 10,
        "vision_start_token_id": 11,
        "vision_end_token_id": 12,
        "video_token_id": 13,
        "vision_config": {
            "torch_dtype": "bfloat16",
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": 4,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "layer_norm_eps": 1e-06
        }
    })");
    write_file(dir / "preprocessor_config.json", R"({
        "min_pixels": 16,
        "max_pixels": 256,
        "patch_size": 2,
        "merge_size": 2,
        "temporal_patch_size": 1,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    })");
    write_file(dir / "tokenizer.json", R"({
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 2, "content": "</s>", "special": true},
            {"id": 9, "content": "<|begin_of_sentence|>", "special": true},
            {"id": 10, "content": "<|IMAGE_PLACEHOLDER|>", "special": true},
            {"id": 11, "content": "<|IMAGE_START|>", "special": true},
            {"id": 12, "content": "<|IMAGE_END|>", "special": true},
            {"id": 14, "content": "<|end_of_sentence|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0, "</s>": 2, "U": 3, "s": 4, "e": 5, "r": 6, ":": 7,
                "\u2581": 8, "O": 15, "C": 16, "R": 17, "\n": 18, "A": 19, "i": 20,
                "t": 21, "a": 22, "n": 23
            },
            "merges": []
        }
    })");

    struct Tensor {
        std::string name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> vals;
    };
    std::vector<Tensor> ts;
    auto add = [&](const std::string &name, std::vector<uint64_t> shape, float v) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        const uint16_t b = hm::ocr::kernels::f32_to_bf16(v);
        ts.push_back({name, std::move(shape), std::vector<uint16_t>(static_cast<size_t>(n), b)});
    };
    auto add_zeros = [&](const std::string &name, std::vector<uint64_t> shape) {
        add(name, std::move(shape), 0.0f);
    };
    add_zeros("visual.vision_model.embeddings.patch_embedding.weight", {8, 3, 2, 2});
    add("visual.vision_model.embeddings.patch_embedding.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.embeddings.position_embedding.weight", {4, 8});
    add("visual.vision_model.embeddings.packing_position_embedding.weight", {16, 8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm1.weight", {8}, 1.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm1.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm2.weight", {8}, 1.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm2.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.encoder.layers.0.self_attn.q_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.q_proj.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.encoder.layers.0.self_attn.k_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.k_proj.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.encoder.layers.0.self_attn.v_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.v_proj.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.encoder.layers.0.self_attn.out_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.out_proj.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.encoder.layers.0.mlp.fc1.weight", {16, 8});
    add("visual.vision_model.encoder.layers.0.mlp.fc1.bias", {16}, 0.0f);
    add_zeros("visual.vision_model.encoder.layers.0.mlp.fc2.weight", {8, 16});
    add("visual.vision_model.encoder.layers.0.mlp.fc2.bias", {8}, 0.0f);
    add("visual.vision_model.post_layernorm.weight", {8}, 1.0f);
    add("visual.vision_model.post_layernorm.bias", {8}, 0.0f);
    add("visual.vision_model.head.probe", {1, 1, 8}, 0.0f);
    add("visual.vision_model.head.layernorm.weight", {8}, 1.0f);
    add("visual.vision_model.head.layernorm.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.head.attention.in_proj_weight", {24, 8});
    add("visual.vision_model.head.attention.in_proj_bias", {24}, 0.0f);
    add_zeros("visual.vision_model.head.attention.out_proj.weight", {8, 8});
    add("visual.vision_model.head.attention.out_proj.bias", {8}, 0.0f);
    add_zeros("visual.vision_model.head.mlp.fc1.weight", {16, 8});
    add("visual.vision_model.head.mlp.fc1.bias", {16}, 0.0f);
    add_zeros("visual.vision_model.head.mlp.fc2.weight", {8, 16});
    add("visual.vision_model.head.mlp.fc2.bias", {8}, 0.0f);
    add("mlp_AR.pre_norm.weight", {8}, 1.0f);
    add("mlp_AR.pre_norm.bias", {8}, 0.0f);
    add_zeros("mlp_AR.linear_1.weight", {32, 32});
    add("mlp_AR.linear_1.bias", {32}, 0.0f);
    add_zeros("mlp_AR.linear_2.weight", {8, 32});
    add("mlp_AR.linear_2.bias", {8}, 0.0f);
    {
        const size_t idx = ts.size();
        add_zeros("model.embed_tokens.weight", {32, 8});
        auto &embed = ts[idx].vals;
        for (size_t t = 0; t < 32; ++t) embed[t * 8 + 5] = hm::ocr::kernels::f32_to_bf16(1.0f);
        const std::pair<uint32_t, uint32_t> overrides[] = {
            {15, 0}, {16, 1}, {17, 2}, {19, 3}, {20, 4}, {22, 6}, {23, 7}};
        for (const auto &ov : overrides) {
            for (int d = 0; d < 8; ++d) embed[ov.first * 8 + static_cast<size_t>(d)] = 0u;
            embed[ov.first * 8 + ov.second] = hm::ocr::kernels::f32_to_bf16(1.0f);
        }
    }
    {
        const size_t idx = ts.size();
        add_zeros("lm_head.weight", {32, 8});
        auto &lm = ts[idx].vals;
        auto set_lm = [&](uint32_t tok, uint32_t dim) {
            lm[tok * 8 + dim] = hm::ocr::kernels::f32_to_bf16(1.0f);
        };
        set_lm(16u, 0u);
        set_lm(17u, 1u);
        set_lm(2u, 2u);
        set_lm(20u, 3u);
        set_lm(14u, 4u);
        set_lm(21u, 5u);
        set_lm(23u, 6u);
        set_lm(14u, 7u);
    }
    add("model.norm.weight", {8}, 1.0f);
    add("model.layers.0.input_layernorm.weight", {8}, 1.0f);
    add("model.layers.0.post_attention_layernorm.weight", {8}, 1.0f);
    add_zeros("model.layers.0.self_attn.q_proj.weight", {16, 8});
    add_zeros("model.layers.0.self_attn.k_proj.weight", {8, 8});
    add_zeros("model.layers.0.self_attn.v_proj.weight", {8, 8});
    add_zeros("model.layers.0.self_attn.o_proj.weight", {8, 16});
    add_zeros("model.layers.0.mlp.gate_proj.weight", {16, 8});
    add_zeros("model.layers.0.mlp.up_proj.weight", {16, 8});
    add_zeros("model.layers.0.mlp.down_proj.weight", {8, 16});

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t off = 0;
    for (const auto &t : ts) {
        const uint64_t nb = static_cast<uint64_t>(t.vals.size()) * 2u;
        hdr << ",\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nb) << "]}";
        off += nb;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8) != 0) hstr.push_back(' ');
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    HM_CHECK(out.good());
    const uint64_t hlen = hstr.size();
    for (int i = 0; i < 8; ++i) {
        const uint8_t b = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffu);
        out.write(reinterpret_cast<const char *>(&b), 1);
    }
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto &t : ts) {
        out.write(reinterpret_cast<const char *>(t.vals.data()),
                  static_cast<std::streamsize>(t.vals.size() * 2u));
    }
    HM_CHECK(out.good());
    return SynthDir{dir};
}

hm_ocr_engine_t *open_engine(const fs::path &dir) {
    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = dir.c_str();
    cfg.dp_workers = 1u;
    cfg.threads_per_worker = 1u;
    cfg.max_new_tokens = 6u;
    cfg.flags = HM_OCR_FLAG_PACK_N32;
    char err[256]{};
    hm_ocr_engine_t *eng = nullptr;
    const hm_ocr_status_t st = hm_ocr_open(&cfg, &eng, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "open failed: %s\n", err);
    HM_CHECK(st == HM_OCR_OK && eng);
    return eng;
}

struct InProcFabric {
    enum class Fault {
        None,
        FlipHeaderMagic,
        HeaderStatus,
        HeaderOwner,
        HeaderSenderRank,
        HeaderIdentity,
        HeaderItemCountMinus1,
        FlipPayloadByte,
        ReturnStatus
    };
    struct Rule {
        int exchange = -1;
        Fault kind = Fault::None;
        uint32_t rank = 0u;
        int32_t status = HM_OCR_OK;
        uint64_t value = 0u;
    };
    struct Ctx {
        InProcFabric *fabric = nullptr;
        uint32_t rank = 0u;
    };

    Ctx ctx[3];
    hm_ocr_crop_transport_vtable_t vt[3]{};
    std::mutex mu;
    std::condition_variable cv;
    std::array<bool, 3> ready{};
    std::array<uint64_t, 3> offsets{};
    std::array<uint64_t, 3> bytes{};
    std::array<std::vector<uint8_t>, 3> slices;
    uint32_t slot = 0u;
    bool layout_set = false;
    bool layout_bad = false;
    int ready_count = 0;
    int done_count = 0;
    uint64_t current_seq = 0u;
    std::array<uint64_t, 3> rank_calls{0u, 0u, 0u};
    std::array<int32_t, 3> health_status{HM_OCR_OK, HM_OCR_OK, HM_OCR_OK};
    Rule rule{};
    hm_ocr_status_t exchange_status = HM_OCR_OK;
    std::string exchange_err;
    std::vector<std::array<uint16_t, 3>> kinds;

    InProcFabric() {
        for (uint32_t r = 0; r < 3; ++r) {
            ctx[r] = {this, r};
            hm_ocr_crop_transport_vtable_t v{};
            v.abi_version = HM_OCR_DISTRIBUTED_ABI_VERSION;
            v.struct_size = sizeof(v);
            v.kind = HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2;
            v.world_size = HM_OCR_DISTRIBUTED_WORLD_SIZE;
            v.slots = 8u;
            v.ctx = &ctx[r];
            v.health = &InProcFabric::health_cb;
            v.allgather = &InProcFabric::allgather_cb;
            vt[r] = v;
        }
    }

    static hm_ocr_status_t health_cb(void *raw, uint32_t timeout_ms, char *err, size_t err_len) {
        (void)timeout_ms;
        auto *c = static_cast<Ctx *>(raw);
        if (c->fabric->health_status[c->rank] != HM_OCR_OK) {
            if (err && err_len) std::snprintf(err, err_len, "synthetic rank unhealthy");
            return static_cast<hm_ocr_status_t>(c->fabric->health_status[c->rank]);
        }
        return HM_OCR_OK;
    }

    static hm_ocr_status_t allgather_cb(void *raw, uint32_t slot, const uint64_t off[3],
                                        const uint64_t len[3], const void *local_src,
                                        void *full_dst, uint32_t timeout_ms, char *err,
                                        size_t err_len) {
        (void)timeout_ms;
        auto *c = static_cast<Ctx *>(raw);
        return c->fabric->allgather(c->rank, slot, off, len, local_src, full_dst, err, err_len);
    }

    void set_fault(const Rule &r) {
        std::lock_guard<std::mutex> lk(mu);
        rule = r;
    }

    uint64_t exchange_count() {
        std::lock_guard<std::mutex> lk(mu);
        return current_seq;
    }

    size_t count_kind(uint16_t kind) {
        std::lock_guard<std::mutex> lk(mu);
        size_t n = 0;
        for (const auto &k : kinds) {
            if (k[0] == kind) ++n;
        }
        return n;
    }

    hm_ocr_status_t allgather(uint32_t rank, uint32_t caller_slot, const uint64_t *off,
                              const uint64_t *len, const void *local_src, void *full_dst,
                              char *err, size_t err_len) {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t call_idx = rank_calls[rank]++;
        if (call_idx != current_seq) {
            if (err && err_len) std::snprintf(err, err_len, "exchange sequence mismatch");
            return HM_OCR_ERR_INVALID;
        }
        if (!layout_set) {
            layout_set = true;
            slot = caller_slot;
            for (uint32_t r = 0; r < 3; ++r) {
                offsets[r] = off[r];
                bytes[r] = len[r];
            }
        } else {
            if (slot != caller_slot) layout_bad = true;
            for (uint32_t r = 0; r < 3; ++r) {
                if (offsets[r] != off[r] || bytes[r] != len[r]) layout_bad = true;
            }
        }
        if (len[rank] > 0u) {
            if (!local_src) {
                layout_bad = true;
                slices[rank].clear();
            } else {
                const auto *p = static_cast<const uint8_t *>(local_src);
                slices[rank].assign(p, p + len[rank]);
            }
        } else {
            slices[rank].clear();
        }
        ready[rank] = true;
        ++ready_count;
        if (ready_count == 3) {
            record_kinds_locked();
            apply_fault_locked();
            cv.notify_all();
        }
        cv.wait(lk, [&] { return ready_count == 3; });
        const hm_ocr_status_t local_status = exchange_status;
        std::string local_err = exchange_err;
        if (local_status == HM_OCR_OK && full_dst) {
            auto *dst = static_cast<uint8_t *>(full_dst);
            for (uint32_t r = 0; r < 3; ++r) {
                if (bytes[r] == 0u) continue;
                if (slices[r].size() != bytes[r]) {
                    if (err && err_len) std::snprintf(err, err_len, "slice size mismatch");
                } else {
                    std::memcpy(dst + offsets[r], slices[r].data(), static_cast<size_t>(bytes[r]));
                }
            }
        }
        ++done_count;
        if (done_count == 3) {
            ready_count = 0;
            done_count = 0;
            layout_set = false;
            layout_bad = false;
            ready = {false, false, false};
            for (auto &s : slices) s.clear();
            exchange_status = HM_OCR_OK;
            exchange_err.clear();
            ++current_seq;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return current_seq != call_idx; });
        }
        if (local_status != HM_OCR_OK && err && err_len) {
            std::snprintf(err, err_len, "%s", local_err.empty() ? "transport error" : local_err.c_str());
        }
        return local_status;
    }

    void record_kinds_locked() {
        std::array<uint16_t, 3> k{0xFFFFu, 0xFFFFu, 0xFFFFu};
        bool header = true;
        for (uint32_t r = 0; r < 3; ++r) {
            if (slices[r].size() != kHeaderBytes) {
                header = false;
                break;
            }
            FrameHeader h{};
            std::string derr;
            if (!decode_header(slices[r].data(), h, derr)) {
                header = false;
                break;
            }
            k[r] = h.kind;
        }
        if (!header) k = {0xFFFFu, 0xFFFFu, 0xFFFFu};
        kinds.push_back(k);
    }

    void apply_fault_locked() {
        if (layout_bad) {
            exchange_status = HM_OCR_ERR_INVALID;
            exchange_err = "transport layout mismatch";
            return;
        }
        if (rule.exchange != static_cast<int>(current_seq) || rule.kind == Fault::None) return;
        if (rule.kind == Fault::ReturnStatus) {
            exchange_status = static_cast<hm_ocr_status_t>(rule.status);
            exchange_err = "synthetic transport status";
            return;
        }
        if (rule.rank >= 3u) return;
        auto &slice = slices[rule.rank];
        if (rule.kind == Fault::FlipPayloadByte) {
            if (!slice.empty()) slice.back() ^= 0x01u;
            return;
        }
        if (slice.size() != kHeaderBytes) return;
        FrameHeader h{};
        std::string derr;
        if (!decode_header(slice.data(), h, derr)) return;
        switch (rule.kind) {
            case Fault::FlipHeaderMagic: slice[0] ^= 0xffu; return;
            case Fault::HeaderStatus:
                h.status = rule.status;
                if (h.kind == static_cast<uint16_t>(MsgKind::Result) &&
                    rule.status != HM_OCR_OK) {
                    h.item_count = 0u;
                    h.payload_bytes = 0u;
                    h.payload_digest = 0u;
                }
                break;
            case Fault::HeaderOwner: h.owner_id = rule.value; break;
            case Fault::HeaderSenderRank:
                h.sender_rank = (h.sender_rank + 1u) % kWorldSize;
                break;
            case Fault::HeaderIdentity: h.sender_identity ^= 1u; break;
            case Fault::HeaderItemCountMinus1:
                if (h.item_count > 0u) --h.item_count;
                break;
            default: return;
        }
        encode_header(h, slice.data());
    }
};

struct GateHandler {
    hm_ocr_engine_t *engine = nullptr;
    std::mutex mu;
    std::condition_variable cv;
    bool block_first = false;
    bool started = false;
    bool release = false;
    std::atomic<int> recognize_calls{0};
    std::atomic<int> purge_calls{0};
    hm_ocr_rank_handler_vtable_t vt{};

    explicit GateHandler(hm_ocr_engine_t *eng, bool block)
        : engine(eng), block_first(block) {
        vt.abi_version = HM_OCR_DISTRIBUTED_ABI_VERSION;
        vt.struct_size = sizeof(vt);
        vt.ctx = this;
        vt.recognize = &GateHandler::recognize_cb;
        vt.purge_owner = &GateHandler::purge_cb;
    }

    void wait_started() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return started; });
    }
    void release_gate() {
        std::lock_guard<std::mutex> lk(mu);
        release = true;
        cv.notify_all();
    }
    void signal_started() {
        std::lock_guard<std::mutex> lk(mu);
        started = true;
        cv.notify_all();
    }

    static hm_ocr_status_t recognize_cb(void *raw, uint64_t owner_id,
                                        const hm_ocr_crop_input_t *crops, size_t n_crops,
                                        uint32_t timeout_ms, hm_ocr_result_t **out_result,
                                        char *err, size_t err_len) {
        auto *g = static_cast<GateHandler *>(raw);
        const int call = g->recognize_calls.fetch_add(1);
        if (call == 0 && g->block_first) {
            g->signal_started();
            std::unique_lock<std::mutex> lk(g->mu);
            g->cv.wait(lk, [&] { return g->release; });
        }
        return hm_ocr_recognize_crops(g->engine, owner_id, crops, n_crops, timeout_ms,
                                      out_result, err, err_len);
    }
    static hm_ocr_status_t purge_cb(void *raw, uint64_t owner_id, char *err, size_t err_len) {
        auto *g = static_cast<GateHandler *>(raw);
        g->purge_calls.fetch_add(1);
        return hm_ocr_purge_owner(g->engine, owner_id, err, err_len);
    }
};

struct CropSet {
    std::vector<std::vector<uint8_t>> pixels;
    std::vector<hm_ocr_crop_input_t> crops;
};

CropSet make_crops(const std::vector<std::pair<uint32_t, uint32_t>> &dims,
                   const std::vector<uint32_t> &max_new) {
    CropSet cs;
    cs.pixels.resize(dims.size());
    cs.crops.resize(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        const uint32_t w = dims[i].first;
        const uint32_t h = dims[i].second;
        cs.pixels[i].assign(static_cast<size_t>(w) * h * 3u,
                            static_cast<uint8_t>(32u + (i * 17u) % 200u));
        auto &c = cs.crops[i];
        c.struct_size = sizeof(hm_ocr_crop_input_t);
        c.task = HM_OCR_TASK_OCR;
        c.format = HM_OCR_PIXFMT_RGB8;
        c.data = cs.pixels[i].data();
        c.data_len = cs.pixels[i].size();
        c.width = w;
        c.height = h;
        c.max_new_tokens = max_new[i];
    }
    return cs;
}

hm_ocr_distributed_config_t make_cfg(uint32_t rank, InProcFabric &fb, hm_ocr_engine_t *engine,
                                     const hm_ocr_rank_handler_vtable_t *handler,
                                     uint32_t max_batch = 8u, uint32_t max_in_flight = 8u,
                                     uint32_t max_message = 65536u) {
    hm_ocr_distributed_config_t cfg{};
    cfg.abi_version = HM_OCR_DISTRIBUTED_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.local_rank = rank;
    cfg.coordinator_rank = 0u;
    cfg.transport_kind = HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2;
    cfg.max_in_flight_crops = max_in_flight;
    cfg.max_message_bytes = max_message;
    cfg.expected_identity[0] = 10124ull;
    cfg.expected_identity[1] = 20234ull;
    cfg.expected_identity[2] = 30356ull;
    cfg.transport = &fb.vt[rank];
    cfg.handler = handler;
    cfg.local_engine = handler ? nullptr : engine;
    cfg.shape.patch_size = 2u;
    cfg.shape.spatial_merge_size = 2u;
    cfg.shape.vis_layers = 1u;
    cfg.shape.vis_hidden = 8u;
    cfg.shape.vis_intermediate = 16u;
    cfg.shape.llm_layers = 1u;
    cfg.shape.llm_hidden = 8u;
    cfg.shape.llm_intermediate = 16u;
    cfg.shape.llm_heads = 2u;
    cfg.shape.llm_kv_heads = 1u;
    cfg.shape.llm_head_dim = 8u;
    cfg.shape.vocab_size = 32u;
    cfg.shape.max_context_tokens = 1024u;
    cfg.shape.min_pixels = 16u;
    cfg.shape.max_pixels = 256u;
    cfg.shape.default_max_new_tokens = 6u;
    for (uint32_t r = 0; r < 3; ++r) {
        auto &d = cfg.ranks[r];
        d.rank_id = r;
        d.max_concurrent_crops = 4u;
        d.reserved_static_bytes = 1ull * kMiB;
        d.max_kv_and_scratch_bytes = 64ull * kMiB;
        d.available_mem_bytes =
            d.reserved_static_bytes + hm::ocr::kCropPlanMinHeadroomBytes +
            d.max_kv_and_scratch_bytes + 1ull;
    }
    cfg.policy.coordinator_rank = 0u;
    cfg.policy.allow_remote_ranks = 1u;
    cfg.policy.fail_on_unavailable_rank = 1u;
    cfg.policy.max_batch_crops = max_batch;
    cfg.policy.min_headroom_bytes = hm::ocr::kCropPlanMinHeadroomBytes;
    return cfg;
}

hm_ocr_distributed_t *open_rank(const hm_ocr_distributed_config_t &cfg) {
    char err[256]{};
    hm_ocr_distributed_t *out = nullptr;
    const hm_ocr_status_t st = hm_ocr_distributed_open(&cfg, &out, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "distributed open failed: %s\n", err);
    HM_CHECK(st == HM_OCR_OK && out);
    return out;
}

struct ServeResult {
    hm_ocr_status_t status = HM_OCR_OK;
    std::string err;
};

void serve_rank(hm_ocr_distributed_t *dist, uint32_t timeout_ms, ServeResult &out) {
    char err[256]{};
    out.status = hm_ocr_distributed_serve(dist, timeout_ms, err, sizeof(err));
    out.err = err;
}

struct DistFixture {
    InProcFabric fabric;
    hm_ocr_distributed_t *dist[3]{nullptr, nullptr, nullptr};

    ~DistFixture() {
        for (auto &d : dist) hm_ocr_distributed_close(d);
    }
    void open(hm_ocr_engine_t *engines[3], uint32_t max_batch = 8u,
              uint32_t max_in_flight = 8u, uint32_t max_message = 65536u,
              const hm_ocr_rank_handler_vtable_t *handlers[3] = nullptr) {
        for (uint32_t r = 0; r < 3; ++r) {
            const auto cfg = make_cfg(r, fabric, engines ? engines[r] : nullptr,
                                      handlers ? handlers[r] : nullptr, max_batch,
                                      max_in_flight, max_message);
            dist[r] = open_rank(cfg);
        }
    }
    void open_custom(const hm_ocr_distributed_config_t cfgs[3]) {
        for (uint32_t r = 0; r < 3; ++r) dist[r] = open_rank(cfgs[r]);
    }
};

struct RunOutcome {
    hm_ocr_status_t coord_status = HM_OCR_OK;
    std::string coord_err;
    ServeResult serve[2];
    hm_ocr_result_t *result = nullptr;
};

RunOutcome run_request(DistFixture &fx, uint64_t owner, const hm_ocr_crop_input_t *crops, size_t n,
                       const hm_ocr_layout_region_t *regions = nullptr, uint32_t timeout_ms = 5000u) {
    RunOutcome out;
    std::thread t1([&] { serve_rank(fx.dist[1], timeout_ms, out.serve[0]); });
    std::thread t2([&] { serve_rank(fx.dist[2], timeout_ms, out.serve[1]); });
    char err[256]{};
    out.coord_status = hm_ocr_distributed_recognize(fx.dist[0], owner, crops, regions, n,
                                                    timeout_ms, &out.result, err, sizeof(err));
    out.coord_err = err;
    t1.join();
    t2.join();
    return out;
}

struct Snap {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
    bool has_region = false;
    hm_ocr_layout_region_t region{};
};

Snap snap(hm_ocr_result_t *res, size_t i) {
    Snap s;
    const char *txt = nullptr;
    size_t len = 0;
    HM_CHECK(hm_ocr_result_text(res, i, &txt, &len) == HM_OCR_OK);
    s.text.assign(txt, len);
    const int32_t *toks = nullptr;
    size_t nt = 0;
    HM_CHECK(hm_ocr_result_tokens(res, i, &toks, &nt) == HM_OCR_OK);
    if (nt) s.tokens.assign(toks, toks + nt);
    HM_CHECK(hm_ocr_result_stats(res, i, &s.stats) == HM_OCR_OK);
    s.stats.vision_ms = 0.0;
    s.stats.prefill_ms = 0.0;
    s.stats.decode_ms = 0.0;
    s.has_region = hm_ocr_result_region(res, i, &s.region) == HM_OCR_OK;
    s.region.rectified_rgb = nullptr;
    return s;
}

void check_snap_eq(const Snap &a, const Snap &b) {
    HM_CHECK(a.text == b.text);
    HM_CHECK(a.tokens == b.tokens);
    HM_CHECK(a.stats.status == b.stats.status);
    HM_CHECK(a.stats.resized_width == b.stats.resized_width);
    HM_CHECK(a.stats.resized_height == b.stats.resized_height);
    HM_CHECK(a.stats.grid_h == b.stats.grid_h);
    HM_CHECK(a.stats.grid_w == b.stats.grid_w);
    HM_CHECK(a.stats.visual_tokens == b.stats.visual_tokens);
    HM_CHECK(a.stats.prompt_tokens == b.stats.prompt_tokens);
    HM_CHECK(a.stats.generated_tokens == b.stats.generated_tokens);
    HM_CHECK(a.stats.spec_verify_steps == b.stats.spec_verify_steps);
    HM_CHECK(a.stats.hit_eos == b.stats.hit_eos);
    HM_CHECK(a.stats.hit_max_tokens == b.stats.hit_max_tokens);
    HM_CHECK(a.stats.hit_repetition_guard == b.stats.hit_repetition_guard);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
void test_inproc_three_ranks_parity_order_and_regions() {
    SynthDir dir = build_synth_model();
    hm_ocr_engine_t *engines[3] = {open_engine(dir.path), open_engine(dir.path),
                                   open_engine(dir.path)};
    hm_ocr_engine_t *baseline = open_engine(dir.path);
    DistFixture fx;
    fx.open(engines);
    const CropSet cs = make_crops({{8u, 8u}, {8u, 8u}, {12u, 12u}}, {2u, 3u, 4u});
    hm_ocr_result_t *base_res = nullptr;
    char err[256]{};
    HM_CHECK(hm_ocr_recognize_crops(baseline, 900u, cs.crops.data(), cs.crops.size(), 5000u,
                                    &base_res, err, sizeof(err)) == HM_OCR_OK);
    std::vector<Snap> base;
    for (size_t i = 0; i < cs.crops.size(); ++i) base.push_back(snap(base_res, i));
    hm_ocr_result_free(base_res);

    const RunOutcome plain = run_request(fx, 901u, cs.crops.data(), cs.crops.size());
    HM_CHECK(plain.coord_status == HM_OCR_OK && plain.result);
    HM_CHECK(hm_ocr_result_count(plain.result) == cs.crops.size());
    for (size_t i = 0; i < cs.crops.size(); ++i) {
        check_snap_eq(snap(plain.result, i), base[i]);
    }
    HM_CHECK(plain.serve[0].status == HM_OCR_OK && plain.serve[1].status == HM_OCR_OK);
    hm_ocr_result_free(plain.result);

    // Scrambled layout reading order must index distributed output by reading_order.
    std::vector<hm_ocr_layout_region_t> regions(cs.crops.size());
    const uint32_t order[3] = {2u, 0u, 1u};
    for (size_t i = 0; i < regions.size(); ++i) {
        regions[i].reading_order = order[i];
        regions[i].class_id = 22u;
        regions[i].suggested_task = HM_OCR_TASK_OCR;
        regions[i].score = 0.9f;
        regions[i].bbox_xyxy[0] = static_cast<float>(i);
        regions[i].bbox_xyxy[1] = 1.0f;
        regions[i].bbox_xyxy[2] = static_cast<float>(i) + 2.0f;
        regions[i].bbox_xyxy[3] = 3.0f;
    }
    const RunOutcome ro = run_request(fx, 902u, cs.crops.data(), cs.crops.size(), regions.data());
    HM_CHECK(ro.coord_status == HM_OCR_OK && ro.result);
    HM_CHECK(hm_ocr_result_count(ro.result) == cs.crops.size());
    for (size_t i = 0; i < cs.crops.size(); ++i) {
        const uint32_t reading = order[i];
        check_snap_eq(snap(ro.result, reading), base[i]);
        hm_ocr_layout_region_t reg{};
        HM_CHECK(hm_ocr_result_region(ro.result, reading, &reg) == HM_OCR_OK);
        HM_CHECK(reg.reading_order == reading && reg.class_id == 22u);
        HM_CHECK(reg.rectified_rgb == nullptr);
        HM_CHECK(reg.bbox_xyxy[0] == static_cast<float>(i));
    }
    hm_ocr_result_free(ro.result);

    // Single assigned crop still requires completion of all three participating ranks.
    const CropSet one = make_crops({{8u, 8u}}, {2u});
    hm_ocr_result_t *one_base = nullptr;
    HM_CHECK(hm_ocr_recognize_crops(baseline, 903u, one.crops.data(), 1u, 5000u, &one_base,
                                    err, sizeof(err)) == HM_OCR_OK);
    const Snap one_snap = snap(one_base, 0);
    hm_ocr_result_free(one_base);
    const RunOutcome one_out = run_request(fx, 903u, one.crops.data(), 1u);
    HM_CHECK(one_out.coord_status == HM_OCR_OK && one_out.result);
    check_snap_eq(snap(one_out.result, 0), one_snap);
    HM_CHECK(one_out.serve[0].status == HM_OCR_OK && one_out.serve[1].status == HM_OCR_OK);
    HM_CHECK(fx.fabric.count_kind(static_cast<uint16_t>(MsgKind::Done)) == 3u);
    hm_ocr_result_free(one_out.result);

    hm_ocr_close(baseline);
    for (auto *e : engines) hm_ocr_close(e);
    std::printf("[PASS] test_inproc_three_ranks_parity_order_and_regions\n");
}

void test_inproc_standalone_purge() {
    SynthDir dir = build_synth_model();
    hm_ocr_engine_t *engines[3] = {open_engine(dir.path), open_engine(dir.path),
                                   open_engine(dir.path)};
    DistFixture fx;
    fx.open(engines);
    ServeResult sr[2];
    std::thread t1([&] { serve_rank(fx.dist[1], 5000u, sr[0]); });
    std::thread t2([&] { serve_rank(fx.dist[2], 5000u, sr[1]); });
    char err[256]{};
    HM_CHECK(hm_ocr_distributed_purge_owner(fx.dist[0], 4444u, 5000u, err, sizeof(err)) ==
             HM_OCR_OK);
    t1.join();
    t2.join();
    HM_CHECK(sr[0].status == HM_OCR_OK && sr[1].status == HM_OCR_OK);
    HM_CHECK(fx.fabric.count_kind(static_cast<uint16_t>(MsgKind::Purge)) == 1u);
    for (auto *e : engines) hm_ocr_close(e);
    std::printf("[PASS] test_inproc_standalone_purge\n");
}

void test_inproc_short_circuit_purge_and_backpressure() {
    SynthDir dir = build_synth_model();
    hm_ocr_engine_t *engines[3] = {open_engine(dir.path), open_engine(dir.path),
                                   open_engine(dir.path)};
    GateHandler g0(engines[0], false), g1(engines[1], true), g2(engines[2], false);
    DistFixture fx;
    const hm_ocr_rank_handler_vtable_t *hs[3] = {&g0.vt, &g1.vt, &g2.vt};
    fx.open(nullptr, 1u, 8u, 65536u, hs);
    const CropSet cs = make_crops({{8u, 8u}, {8u, 8u}, {8u, 8u}, {8u, 8u}, {8u, 8u}, {8u, 8u}},
                                  {2u, 2u, 2u, 2u, 2u, 2u});
    RunOutcome out;
    std::thread coord([&] {
        char err[256]{};
        out.coord_status = hm_ocr_distributed_recognize(fx.dist[0], 6001u, cs.crops.data(),
                                                        nullptr, cs.crops.size(), 5000u,
                                                        &out.result, err, sizeof(err));
        out.coord_err = err;
    });
    std::thread t1([&] { serve_rank(fx.dist[1], 5000u, out.serve[0]); });
    std::thread t2([&] { serve_rank(fx.dist[2], 5000u, out.serve[1]); });
    g1.wait_started();
    // Concurrent second request is rejected by the bounded single-flight gate.
    hm_ocr_result_t *second = nullptr;
    char serr[256]{};
    HM_CHECK(hm_ocr_distributed_recognize(fx.dist[0], 6002u, cs.crops.data(), nullptr, 1u, 500u,
                                          &second, serr, sizeof(serr)) == HM_OCR_ERR_BUSY);
    HM_CHECK(second == nullptr);
    char perr[256]{};
    HM_CHECK(hm_ocr_distributed_purge_owner(fx.dist[0], 6999u, 1000u, perr, sizeof(perr)) ==
             HM_OCR_ERR_BUSY);
    HM_CHECK(hm_ocr_distributed_purge_owner(fx.dist[0], 6001u, 1000u, perr, sizeof(perr)) ==
             HM_OCR_OK);
    g1.release_gate();
    coord.join();
    t1.join();
    t2.join();
    HM_CHECK(out.result == nullptr);
    HM_CHECK(out.coord_status == HM_OCR_ERR_CANCELLED);
    HM_CHECK(g1.recognize_calls.load() == 1);
    HM_CHECK(g0.purge_calls.load() >= 1 && g1.purge_calls.load() >= 1 &&
             g2.purge_calls.load() >= 1);
    HM_CHECK(fx.fabric.count_kind(static_cast<uint16_t>(MsgKind::RequestWave)) == 1u);
    HM_CHECK(fx.fabric.count_kind(static_cast<uint16_t>(MsgKind::Purge)) == 1u);
    for (auto *e : engines) hm_ocr_close(e);
    std::printf("[PASS] test_inproc_short_circuit_purge_and_backpressure\n");
}

void test_protocol_argument_backpressure() {
    SynthDir dir = build_synth_model();
    hm_ocr_engine_t *eng = open_engine(dir.path);
    {
        InProcFabric fb;
        const auto cfg = make_cfg(0u, fb, eng, nullptr, 8u, 1u, 65536u);
        hm_ocr_distributed_t *d = open_rank(cfg);
        const CropSet cs = make_crops({{8u, 8u}, {8u, 8u}}, {2u, 2u});
        hm_ocr_result_t *res = nullptr;
        char err[256]{};
        HM_CHECK(hm_ocr_distributed_recognize(d, 1u, cs.crops.data(), nullptr, 2u, 1000u, &res,
                                              err, sizeof(err)) == HM_OCR_ERR_BUSY);
        HM_CHECK(res == nullptr && fb.exchange_count() == 0u);
        HM_CHECK(hm_ocr_distributed_recognize(d, 0u, cs.crops.data(), nullptr, 1u, 1000u, &res,
                                              err, sizeof(err)) == HM_OCR_ERR_INVALID);
        hm_ocr_distributed_close(d);
    }
    {
        InProcFabric fb;
        const auto cfg = make_cfg(0u, fb, eng, nullptr, 8u, 8u, 260u);
        hm_ocr_distributed_t *d = open_rank(cfg);
        const CropSet cs = make_crops({{8u, 8u}}, {2u});
        hm_ocr_result_t *res = nullptr;
        char err[256]{};
        HM_CHECK(hm_ocr_distributed_recognize(d, 1u, cs.crops.data(), nullptr, 1u, 1000u, &res,
                                              err, sizeof(err)) == HM_OCR_ERR_BUSY);
        HM_CHECK(res == nullptr && fb.exchange_count() == 0u);
        hm_ocr_distributed_close(d);
    }
    {
        InProcFabric fb;
        auto cfg = make_cfg(0u, fb, eng, nullptr);
        hm_ocr_crop_transport_vtable_t tcp = fb.vt[0];
        tcp.kind = 99u;
        fb.vt[0] = tcp;
        // Rebuild vtable after mutation: copy is captured by open.
        hm_ocr_distributed_t *d = nullptr;
        char err[256]{};
        HM_CHECK(hm_ocr_distributed_open(&cfg, &d, err, sizeof(err)) == HM_OCR_ERR_UNSUPPORTED);
        HM_CHECK(d == nullptr);
        cfg.transport_kind = 99u;
        HM_CHECK(hm_ocr_distributed_open(&cfg, &d, err, sizeof(err)) == HM_OCR_ERR_UNSUPPORTED);
        HM_CHECK(d == nullptr);
    }
    {
        InProcFabric fb;
        auto cfg = make_cfg(0u, fb, eng, nullptr);
        cfg.expected_identity[1] = cfg.expected_identity[0];
        hm_ocr_distributed_t *d = nullptr;
        char err[256]{};
        HM_CHECK(hm_ocr_distributed_open(&cfg, &d, err, sizeof(err)) == HM_OCR_ERR_INVALID);
        HM_CHECK(d == nullptr);
    }
    hm_ocr_close(eng);
    std::printf("[PASS] test_protocol_argument_backpressure\n");
}

void test_protocol_faults() {
    SynthDir dir = build_synth_model();
    hm_ocr_engine_t *engines[3] = {open_engine(dir.path), open_engine(dir.path),
                                   open_engine(dir.path)};
    const CropSet cs = make_crops({{8u, 8u}, {8u, 8u}, {8u, 8u}}, {2u, 2u, 2u});
    struct Scenario {
        const char *name;
        InProcFabric::Rule rule;
        int32_t health_rank = -1;
        hm_ocr_status_t health_status = HM_OCR_OK;
        hm_ocr_status_t expected;
        uint64_t exchanges;
    };
    std::vector<Scenario> scenarios = {
        {"malformed_request_header",
         {0, InProcFabric::Fault::FlipHeaderMagic, 1u, HM_OCR_OK, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 1u},
        {"identity_request_header",
         {0, InProcFabric::Fault::HeaderSenderRank, 1u, HM_OCR_OK, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 1u},
        {"unhealthy_rank", {}, 1, HM_OCR_ERR_BUSY, HM_OCR_ERR_INVALID, 1u},
        {"malformed_request_payload",
         {1, InProcFabric::Fault::FlipPayloadByte, 0u, HM_OCR_OK, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 5u},
        {"malformed_result_header",
         {2, InProcFabric::Fault::FlipHeaderMagic, 1u, HM_OCR_OK, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 3u},
        {"incomplete_result_header",
         {2, InProcFabric::Fault::HeaderItemCountMinus1, 1u, HM_OCR_OK, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 3u},
        {"mixed_owner_result",
         {2, InProcFabric::Fault::HeaderOwner, 1u, HM_OCR_OK, 777777u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 3u},
        {"identity_result_header",
         {2, InProcFabric::Fault::HeaderIdentity, 1u, HM_OCR_OK, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 3u},
        {"malformed_result_payload",
         {3, InProcFabric::Fault::FlipPayloadByte, 1u, HM_OCR_OK, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 6u},
        {"transport_timeout",
         {1, InProcFabric::Fault::ReturnStatus, 0u, HM_OCR_ERR_TIMEOUT, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_TIMEOUT, 2u},
        {"worker_result_cancel",
         {2, InProcFabric::Fault::HeaderStatus, 1u, HM_OCR_ERR_CANCELLED, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_CANCELLED, 5u},
        {"missing_done_ack",
         {4, InProcFabric::Fault::HeaderStatus, 2u, HM_OCR_ERR_CANCELLED, 0u}, -1, HM_OCR_OK,
         HM_OCR_ERR_INVALID, 5u},
    };
    for (const auto &sc : scenarios) {
        DistFixture fx;
        fx.open(engines);
        if (sc.health_rank >= 0) fx.fabric.health_status[1] = sc.health_status;
        if (sc.rule.kind != InProcFabric::Fault::None) fx.fabric.set_fault(sc.rule);
        const RunOutcome out = run_request(fx, 7000u, cs.crops.data(), cs.crops.size());
        HM_CHECK(out.result == nullptr);
        if (out.coord_status != sc.expected) {
            std::fprintf(stderr, "scenario %s: got %d err=%s\n", sc.name,
                         int(out.coord_status), out.coord_err.c_str());
        }
        HM_CHECK(out.coord_status == sc.expected);
        HM_CHECK(fx.fabric.exchange_count() == sc.exchanges);
        HM_CHECK(out.serve[0].status != HM_OCR_OK || out.serve[1].status != HM_OCR_OK ||
                 sc.name == std::string("unhealthy_rank"));
    }

    // After a collective transport timeout or structural header failure, the distributor
    // must latch broken=true and fail closed on subsequent recognize/serve/purge calls
    // without touching transport->allgather again.
    {
        DistFixture fx;
        fx.open(engines);
        fx.fabric.set_fault({1, InProcFabric::Fault::ReturnStatus, 0u, HM_OCR_ERR_TIMEOUT, 0u});
        const RunOutcome first = run_request(fx, 7100u, cs.crops.data(), cs.crops.size());
        HM_CHECK(first.coord_status == HM_OCR_ERR_TIMEOUT);
        const uint64_t after_fail = fx.fabric.exchange_count();

        hm_ocr_result_t *res = nullptr;
        char err[256]{};
        HM_CHECK(hm_ocr_distributed_recognize(fx.dist[0], 7101u, cs.crops.data(), nullptr,
                                              cs.crops.size(), 500u, &res, err, sizeof(err)) ==
                 HM_OCR_ERR_MODEL);
        HM_CHECK(res == nullptr);
        HM_CHECK(hm_ocr_distributed_purge_owner(fx.dist[0], 7101u, 500u, err, sizeof(err)) ==
                 HM_OCR_ERR_MODEL);
        HM_CHECK(hm_ocr_distributed_serve(fx.dist[1], 500u, err, sizeof(err)) == HM_OCR_ERR_MODEL);
        HM_CHECK(hm_ocr_distributed_serve(fx.dist[2], 500u, err, sizeof(err)) == HM_OCR_ERR_MODEL);
        HM_CHECK(fx.fabric.exchange_count() == after_fail);
        // Worker local purge remains allowed to drop local tenant RAM even when fabric is broken.
        HM_CHECK(hm_ocr_distributed_purge_owner(fx.dist[1], 7101u, 500u, err, sizeof(err)) ==
                 HM_OCR_OK);
    }

    // Structural header failure must also latch broken=true on follow-up calls.
    {
        DistFixture fx;
        fx.open(engines);
        fx.fabric.set_fault({0, InProcFabric::Fault::FlipHeaderMagic, 1u, HM_OCR_OK, 0u});
        const RunOutcome first = run_request(fx, 7200u, cs.crops.data(), cs.crops.size());
        HM_CHECK(first.coord_status == HM_OCR_ERR_INVALID);
        const uint64_t after_fail = fx.fabric.exchange_count();

        hm_ocr_result_t *res = nullptr;
        char err[256]{};
        HM_CHECK(hm_ocr_distributed_recognize(fx.dist[0], 7201u, cs.crops.data(), nullptr,
                                              cs.crops.size(), 500u, &res, err, sizeof(err)) ==
                 HM_OCR_ERR_MODEL);
        HM_CHECK(res == nullptr);
        HM_CHECK(hm_ocr_distributed_serve(fx.dist[1], 500u, err, sizeof(err)) == HM_OCR_ERR_MODEL);
        HM_CHECK(fx.fabric.exchange_count() == after_fail);
    }

    for (auto *e : engines) hm_ocr_close(e);
    std::printf("[PASS] test_protocol_faults\n");
}

} // namespace

int main() {
    test_inproc_three_ranks_parity_order_and_regions();
    test_inproc_standalone_purge();
    test_inproc_short_circuit_purge_and_backpressure();
    test_protocol_argument_backpressure();
    test_protocol_faults();
    std::printf("ALL crop_distributed tests passed.\n");
    return 0;
}
