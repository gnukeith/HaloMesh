// ML5 (Mistral 5 Flash) loader increment: published safetensors headers ->
// checked byte ranges -> rank-local native byte spans -> operation bindings.
//
// Scope: headers and byte ranges only.  No weight payload is invented, no
// tensor is repacked, re-encoded or re-quantised, no component is enabled.
// Host-only C++17; no GPU, no RDMA, no network, no external dependency.
//
// "Mistral only": the container is safetensors.  A GGUF magic is rejected
// outright; nothing here assumes GGUF tensor naming or quantisation.
#ifndef HM_ML5_LOADER_H
#define HM_ML5_LOADER_H

#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace hml5 {

enum Status : int {
    ST_OK = 0,
    ST_ERR_IO = 1,
    ST_ERR_SHORT_READ = 2,
    ST_ERR_NOT_SAFETENSORS = 3,
    ST_ERR_HEADER_LEN = 4,
    ST_ERR_JSON = 5,
    ST_ERR_DTYPE = 6,
    ST_ERR_SHAPE = 7,
    ST_ERR_RANGE = 8,
    ST_ERR_OVERLAP = 9,
    ST_ERR_ALIGN = 10,
    ST_ERR_DUP_NAME = 11,
    ST_ERR_UNSUPPORTED = 12,
    ST_ERR_MISSING = 13,
    ST_ERR_EXTRA = 14,
    ST_ERR_ALIAS = 15,
    ST_ERR_SPEC = 16,
    ST_ERR_SHARD_EMPTY = 17,
    ST_ERR_LIMIT = 18,
    ST_ERR_ARITH = 19,
    ST_ERR_VISION_UNSUPPORTED = 20,
    ST_ERR_COMPLETENESS = 21,
    ST_ERR_STATE = 22,
};
const char *status_name(Status s);

enum DType : uint8_t { DT_BF16 = 0, DT_F32 = 1, DT_U8 = 2, DT_UNSUPPORTED = 3 };
const char *dtype_name(DType d);
uint32_t dtype_itemsize(DType d); // 0 for DT_UNSUPPORTED

enum OpKind : uint8_t {
    OP_NONE = 0,
    OP_EMBED, OP_FINAL_NORM, OP_LM_HEAD, OP_RESID_READOUT,
    OP_ATTN_NORM, OP_FFN_NORM,
    OP_RESID_READ_LOGIT, OP_RESID_WRITE_LOGIT, OP_RESID_RETENTION_LOGIT,
    OP_MQA_WQ, OP_MQA_WK, OP_MQA_WV, OP_MQA_WO,
    OP_IDX_WQ_B, OP_IDX_WK, OP_IDX_WEIGHTS_PROJ,
    OP_IDX_KNORM_W, OP_IDX_KNORM_B, OP_IDX_QNORM_W, OP_IDX_QNORM_B,
    OP_GDP_WQ, OP_GDP_WK, OP_GDP_WV, OP_GDP_WO, OP_GDP_WO_GATE,
    OP_GDP_W_BETA, OP_GDP_W_DECAY,
    OP_GDP_Q_CONV, OP_GDP_K_CONV, OP_GDP_V_CONV,
    OP_GDP_O_NORM, OP_GDP_A_LOG, OP_GDP_DT_BIAS,
    OP_MOE_GATE, OP_MOE_ROUTER_BIAS,
    OP_MOE_LATENT_UP, OP_MOE_LATENT_DOWN, OP_MOE_LATENT_NORM,
    OP_MOE_SHORTCUT_PRE_NORM, OP_MOE_SHORTCUT_READ_LOGIT,
    OP_SHARED_W1, OP_SHARED_W2,
    OP_EXPERT_W1, OP_EXPERT_W1_SCALE, OP_EXPERT_W2, OP_EXPERT_W2_SCALE,
    OP_DENSE_W1, OP_DENSE_W2,
    OP_MTP_EH_PROJ, OP_MTP_NORM, OP_MTP_NORM_E, OP_MTP_NORM_H,
    OP_VISION_LN_PRE, OP_VISION_PATCH_CONV,
    OP_VISION_ATTN_WQ, OP_VISION_ATTN_WK, OP_VISION_ATTN_WV, OP_VISION_ATTN_WO,
    OP_VISION_ATTN_NORM, OP_VISION_FFN_W1, OP_VISION_FFN_W2, OP_VISION_FFN_W3,
    OP_VISION_FFN_NORM, OP_VISION_PATCH_MERGER, OP_VISION_PRE_NORM,
    OP_VISION_ADAPTER_IN, OP_VISION_ADAPTER_OUT,
    OP_COUNT
};
const char *op_name(OpKind k);

// Declared ownership of a published tensor.  This is a fixed, declared rule
// table, not a search: the loader never optimises placement.
enum Own : uint8_t {
    OWN_REPLICATE = 0,   // every rank reads the whole published range
    OWN_ROW_SPLIT = 1,   // split along dim 0
    OWN_COL_SPLIT = 2,   // split along dim 1 (strided runs)
    OWN_EXPERT_SPLIT = 3,// whole tensor, assigned by expert id
    OWN_UNUSED = 4,      // published but not consumed by this increment
};

enum BindState : uint8_t { BS_BOUND = 0, BS_UNUSED = 1, BS_UNSUPPORTED = 2 };

enum SpanFlags : uint16_t {
    SP_NONE = 0,
    SP_ALIAS = 1u << 0,
    SP_SCALE = 1u << 1,
    SP_STRIDED = 1u << 2,
    SP_REPLICATED = 1u << 3,
};

// Geometry and structural constants, all taken from params.json.
struct Spec {
    uint32_t dim = 0, vocab = 0, n_layers = 0;
    std::string pattern;
    std::string dsa_sharing;
    uint32_t n_heads = 0, head_dim = 0, n_kv_heads = 0;
    uint32_t dense_hidden = 0;
    uint32_t n_experts = 0, expert_hidden = 0, expert_latent = 0, n_shared_experts = 0;
    uint32_t dsa_heads = 0, dsa_head_dim = 0;
    uint32_t gdp_qk_heads = 0, gdp_v_heads = 0, gdp_qk_dim = 0, gdp_v_dim = 0;
    uint32_t gdp_householder = 0, gdp_conv_k = 0;
    uint32_t n_residuals = 0;
    uint32_t mtp_layers = 0;
    uint32_t vis_layers = 0, vis_hidden = 0, vis_inter = 0;
    uint32_t vis_channels = 0, vis_patch = 0, vis_merge = 0;
    bool tied_embeddings = false;
    bool want_vision = false;   // never auto-enabled; vision binding is unimplemented
};

struct Shard {
    std::string path;
    int fd = -1;
    uint64_t file_size = 0;     // 0 when unknown
    uint64_t header_len = 0;
    uint64_t data_base = 0;     // absolute offset of the data buffer
    uint64_t data_len = 0;      // declared data length (max end offset)
    bool header_only = true;    // true when the file carries no payload bytes
};

// One published tensor.  Indexed by the expected-table id.
struct PubTensor {
    uint32_t name_off = 0, name_len = 0;
    uint32_t shard = 0xFFFFFFFFu;
    DType dtype = DT_UNSUPPORTED;
    uint8_t rank = 0;
    uint32_t shape[4] = {0, 0, 0, 0};
    uint64_t off_lo = 0, off_hi = 0;   // relative to Shard::data_base
    uint64_t abs_lo = 0, abs_hi = 0;   // absolute file offsets
    uint32_t alias_of = 0xFFFFFFFFu;
    uint8_t seen = 0;
};

struct Binding {
    OpKind op = OP_NONE;
    Own own = OWN_UNUSED;
    BindState state = BS_UNSUPPORTED;
    uint8_t split_axis = 0;      // 0 none, 1 dim0, 2 dim1
    uint8_t unit_kind = 0;       // 0 none, 1 plain, 2 head, 3 expert
    uint32_t unit_count = 0;     // split units
    uint32_t unit_size = 0;      // elements per unit along the split axis
    uint32_t n_heads = 0;        // 0 when not head structured
    uint32_t head_dim = 0;
    uint32_t layer = 0xFFFFFFFFu;   // pattern position
    uint32_t group = 0xFFFFFFFFu;   // execution group
    uint32_t expert = 0xFFFFFFFFu;
    uint32_t pair = 0xFFFFFFFFu;    // weight <-> scale partner id
    uint8_t forbid_col_split = 0;   // scale blocks live on the last axis
};

// One rank-local native byte span.  A span is run_count contiguous runs of
// run_bytes bytes, run_stride apart, starting at file_off.
struct Span {
    uint32_t tensor = 0;
    uint32_t rank = 0;
    uint32_t shard = 0;
    uint64_t file_off = 0;
    uint64_t run_bytes = 0;
    uint32_t run_count = 0;
    uint64_t run_stride = 0;
    uint64_t total_bytes = 0;
    DType dtype = DT_UNSUPPORTED;
    uint8_t ndim = 0;
    uint32_t shape[4] = {0, 0, 0, 0};    // native published shape
    uint32_t lshape[4] = {0, 0, 0, 0};   // rank-local shape
    uint32_t start[4] = {0, 0, 0, 0};    // start index per dim
    uint64_t stride[4] = {0, 0, 0, 0};   // native element strides
    uint8_t split_axis = 0;
    uint32_t n_heads = 0, head_dim = 0, head_first = 0, head_count = 0;
    uint32_t expert = 0xFFFFFFFFu;
    uint32_t layer = 0xFFFFFFFFu;
    uint32_t group = 0xFFFFFFFFu;
    OpKind op = OP_NONE;
    uint16_t align = 1;
    uint16_t flags = SP_NONE;
};

struct Census {
    uint32_t ranks = 0;
    uint64_t expected_tensors = 0;
    uint64_t published_tensors = 0;
    uint64_t published_bytes = 0;
    uint64_t bound = 0, unused = 0, unsupported = 0, aliases = 0;
    uint64_t header_bytes_read = 0;
    uint64_t payload_bytes_present = 0;
    uint64_t descriptor_bytes = 0;
    uint64_t spans = 0;
    uint64_t rank_bytes[8] = {0};
    uint64_t rank_runs[8] = {0};
    uint64_t rank_spans[8] = {0};
    uint64_t split_bytes = 0;        // bytes covered exactly once across ranks
    uint64_t replicated_bytes = 0;  // published bytes that every rank also holds
};

class Loader {
public:
    Loader() = default;
    ~Loader();
    Loader(const Loader &) = delete;
    Loader &operator=(const Loader &) = delete;

    Spec spec;
    std::vector<Shard> shards;
    std::vector<PubTensor> tensors;   // indexed by expected id
    std::vector<Binding> bindings;
    std::vector<Span> spans;
    std::vector<uint32_t> groups;     // pattern group leaders, ascending
    Census census;
    Status st = ST_OK;
    std::string err;

    // --- stage 0: geometry -------------------------------------------------
    Status load_spec_file(const std::string &params_json_path);
    Status load_spec_json(const char *p, size_t n);
    // Builds the expected published-tensor table from the spec.
    Status build_expected();

    // --- stage 1: published headers ---------------------------------------
    // Accepts a real .safetensors shard (payload optional) or a header-only
    // capture.  Never reads or interprets payload bytes here.
    Status add_shard(const std::string &path);
    // Publishes nothing on failure: on any error the tensor table is cleared.
    Status parse_all();

    // --- stage 2: binding and completeness --------------------------------
    Status bind_all();
    Status verify_completeness();

    // --- stage 3: rank-local spans ----------------------------------------
    Status shard_ranks(uint32_t ranks);
    Status verify_spans();

    // Declared ownership override.  Validated, never silent: splitting a scale
    // tensor along its block axis is refused.
    Status override_own(uint32_t id, Own own, uint8_t axis);

    // --- stage 4: payload access ------------------------------------------
    // Reads exactly the span's runs into dst.  A short read is an error and
    // *got reports how many bytes actually landed; dst is not trustworthy
    // unless the call returns ST_OK.
    Status fetch(uint32_t span_index, uint8_t *dst, uint64_t cap, uint64_t *got) const;

    // Byte cost of one span as a list of [off,len) runs, for a caller that
    // prefers mmap + pointer arithmetic over pread.
    void span_runs(uint32_t span_index, std::vector<std::pair<uint64_t, uint64_t>> *out) const;

    std::string_view tensor_name(uint32_t id) const {
        return std::string_view(names_.data() + tensors[id].name_off, tensors[id].name_len);
    }
    int find_tensor(std::string_view name) const;

private:
    std::string names_;
    std::vector<uint32_t> name_index_;   // open-addressing table into tensors
    uint64_t published_bytes_ = 0;

    Status fail(Status s, const std::string &msg);
    Status parse_shard(uint32_t si);
    void unpublish();
    uint32_t expect(const std::string &name, OpKind op, DType dt, const uint32_t *shape,
                    uint32_t ndim, Own own, uint8_t axis, uint8_t unit_kind,
                    uint32_t units, uint32_t unit_size, uint32_t heads, uint32_t hdim,
                    uint32_t layer, uint32_t group, uint32_t expert, bool forbid_col);
    void reindex();
};

} // namespace hml5

#endif
