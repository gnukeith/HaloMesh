#ifndef HALOMESH_TRANSPORT_H
#define HALOMESH_TRANSPORT_H

/* Thin C ABI for HaloMesh RDMA fabric and Engram NVMe I/O.
 *
 * Rules:
 *   - No C++ exceptions cross this boundary; every function returns an explicit
 *     hm_transport_status_t (or a documented scalar).
 *   - No TCP fallback for tensor data. RDMA failures are fatal and surface as
 *     explicit error codes.
 *   - All RDMA memory regions are scratch-only and registered once at init.
 *   - Engine handle is single-threaded; caller serializes acquire/allreduce and
 *     consume collective->result before the next acquire.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum hm_transport_status {
    HM_TRANSPORT_OK = 0,
    HM_TRANSPORT_E_INVALID = 1,
    HM_TRANSPORT_E_RDMA_INIT = 10,
    HM_TRANSPORT_E_RDMA_PORT_DOWN = 11,
    HM_TRANSPORT_E_RDMA_QP = 12,
    HM_TRANSPORT_E_RDMA_TIMEOUT = 13,
    HM_TRANSPORT_E_RDMA_TAG_MISMATCH = 14,
    HM_TRANSPORT_E_RDMA_PROTOCOL = 15,
    HM_TRANSPORT_E_RDMA_MR = 16,
    HM_TRANSPORT_E_UNSUPPORTED_MTU = 17,
    HM_TRANSPORT_E_GID_MISMATCH = 18,
    HM_TRANSPORT_E_CREDIT_TIMEOUT = 19,
    HM_TRANSPORT_E_IO = 20,
    HM_TRANSPORT_E_SHORT_READ = 21,
    HM_TRANSPORT_E_BAD_LAYOUT = 22,
    HM_TRANSPORT_E_CAPACITY = 23,
    HM_TRANSPORT_E_HASH = 24,
    HM_TRANSPORT_E_UNSUPPORTED = 25,
    HM_TRANSPORT_E_FATAL = 26,
    HM_TRANSPORT_E_TIMEOUT = 27,
    HM_TRANSPORT_E_AUTH = 28,
    HM_TRANSPORT_E_HANDSHAKE = 29,
    HM_TRANSPORT_E_CONFINEMENT = 30,
    HM_TRANSPORT_E_CANCELLED = 31,
    HM_TRANSPORT_E_BUSY = 32
} hm_transport_status_t;

/* ========================================================================== */
/* RDMA 0-hop 3-node triangle fabric (RoCE v2)                                */
/* ========================================================================== */

#define HM_RDMA_WORLD_SIZE 3u
#define HM_RDMA_LINKS 2u
#define HM_RDMA_TOS 96u /* DSCP 24 << 2: full IPv4 ToS byte */
#define HM_RDMA_QP_TIMEOUT 13u /* 33.5 ms IB ACK timeout; tolerates rxe bursts while failing fast */
#define HM_RDMA_RETRY_CNT 7u
#define HM_RDMA_RNR_RETRY 7u
#define HM_RDMA_DEFAULT_THRESHOLD_BYTES 43008ULL
#define HM_RDMA_DEFAULT_TIMEOUT_NS 20000000ULL
#define HM_RDMA_DEFAULT_WATCHDOG_MS 5u
#define HM_RDMA_MAX_PAYLOAD_BYTES (80ULL * 1024ULL * 1024ULL) /* pp4096 fp32 */
#define HM_RDMA_MAX_SLOTS 64u
#define HM_RDMA_RING_DEPTH 8u /* implicit lockstep credits, R=8 */
#define HM_RDMA_TX_RING 64u
#define HM_RDMA_SIGNAL_STRIDE 32u
#define HM_RDMA_MAX_TILES 64u
#define HM_RDMA_MAX_LANES 4u
#define HM_RDMA_DEFAULT_QPS 4u
#define HM_RDMA_STRIPE_MIN_BYTES 262144ULL /* 256 KiB */
#define HM_RDMA_INLINE_MAX_BYTES 96u
#define HM_RDMA_CONTROL_STEPS 64u
#define HM_RDMA_CONTROL_BYTES 4096u
#define HM_RDMA_KEY_BYTES 32u
#define HM_RDMA_NONCE_BYTES 32u
#define HM_RDMA_MAC_BYTES 32u
#define HM_RDMA_BOOTSTRAP_PORT 29500u
#define HM_RDMA_IFNAME_MAX 16u
#define HM_RDMA_KEY_PATH_MAX 256u
#define HM_RDMA_DRIVER_MAX 32u
#define HM_RDMA_HELLO_MAGIC 0x484d5232u /* HMR2 */
#define HM_RDMA_HELLO_VERSION 0x00020001u /* V2.1: per-peer lane QP arrays */
#define HM_RDMA_HELLO_BYTES 656u

#define HM_RDMA_TAG_OP_DATA 0u
#define HM_RDMA_TAG_OP_CREDIT 1u
#define HM_RDMA_TAG_OP_PHASE2 2u
#define HM_RDMA_TAG_OP_INLINE 3u

typedef enum hm_rdma_mode {
    HM_RDMA_MODE_ONE_ROUND_FP32 = 0,
    HM_RDMA_MODE_TWO_ROUND_FP32 = 1,
    HM_RDMA_MODE_ONE_ROUND_BF16 = 2, /* BF16 wire partials, canonical FP32 sum */
    HM_RDMA_MODE_PREFILL_RS_BF16_AG = 3, /* FP32 RS then BF16 AG, bit-exact */
    HM_RDMA_MODE_ENGRAM_GATHER = 4,
    HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 = 5, /* BF16 partials, FP32 sum, BF16 RNE */
    HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16 = 6, /* FP32 partials, FP32 sum, BF16 RNE */
    HM_RDMA_MODE_PREFILL_BF16_RS_AG = 7 /* BF16 RS, FP32 sum, BF16 RNE AG */
} hm_rdma_mode_t;

typedef struct hm_rdma_link_config {
    char dev_name[64];
    uint8_t port_num;
    uint8_t gid_index;
    uint32_t peer_id;
    char local_ip[64];
    char peer_ip[64];
    char netdev[HM_RDMA_IFNAME_MAX];
    char driver[HM_RDMA_DRIVER_MAX];
    uint8_t fabric_prefix_len;
    uint8_t fabric_reserved[3];
} hm_rdma_link_config_t;

typedef struct hm_rdma_config {
    uint32_t node_id;
    uint32_t max_payload_bytes;
    uint32_t slots;
    uint32_t inline_bytes;
    uint64_t one_round_threshold_bytes;
    uint64_t collective_timeout_ns;
    uint32_t watchdog_period_ms;
    uint32_t link_count;
    uint32_t qps_per_peer; /* 1, 2, or 4 RC QPs per peer link (default 4) */
    uint32_t reserved0;
    uint64_t stripe_min_bytes; /* lane striping threshold; default 256 KiB */
    char key_path[HM_RDMA_KEY_PATH_MAX];
    hm_rdma_link_config_t links[HM_RDMA_LINKS];
} hm_rdma_config_t;

typedef struct hm_rdma_link_info {
    uint32_t peer_id;
    uint32_t qpn; /* lane 0 QPN */
    uint32_t psn; /* lane 0 PSN */
    uint32_t qps_per_peer;
    uint32_t lane_qpn[HM_RDMA_MAX_LANES];
    uint32_t lane_psn[HM_RDMA_MAX_LANES];
    uint32_t rkey_rx;
    uint32_t rkey_credit;
    uint64_t rx_base;
    uint64_t credit_base;
    uint64_t slot_stride;
    uint64_t credit_stride;
    uint8_t gid[16];
    uint32_t gid_index;
    uint32_t active_mtu;
    uint32_t max_inline_data;
    uint32_t slots;
    uint32_t max_payload_bytes;
    uint32_t rkey_inline;
    uint64_t inline_base;
    uint32_t rkey_rx_slot[HM_RDMA_MAX_SLOTS];
} hm_rdma_link_info_t;

typedef struct hm_rdma_local_info {
    uint32_t node_id;
    uint32_t reserved;
    hm_rdma_link_info_t links[HM_RDMA_LINKS];
} hm_rdma_local_info_t;

typedef enum hm_rdma_dtype {
    HM_RDMA_DTYPE_FP32 = 0,
    HM_RDMA_DTYPE_BF16 = 1
} hm_rdma_dtype_t;

typedef struct hm_rdma_collective {
    uint32_t slot;
    uint32_t payload_bytes; /* logical FP32 payload bytes */
    uint32_t protocol; /* 0 = one-round, 1 = two-round */
    uint32_t mode;     /* hm_rdma_mode_t */
    uint64_t seq;
    uint32_t tail_cols; /* configurable asymmetric final tile columns (0=off) */
    uint32_t rows;
    uint32_t cols;
    uint32_t input_dtype;  /* hm_rdma_dtype_t of tx */
    uint32_t output_dtype; /* hm_rdma_dtype_t of result */
    uint32_t reserved;
    uint64_t input_bytes;
    uint64_t output_bytes;
    void *tx;           /* input buffer: input_bytes */
    const void *result; /* output buffer: output_bytes, typed by output_dtype */
    /* Stable destination slot address, valid from acquire onward (before
     * allreduce completes) so an async consumer can queue work against it. */
    void *result_storage;
} hm_rdma_collective_t;

/* Typed output view: never reinterpret BF16 bytes through a float pointer. */
hm_transport_status_t hm_rdma_collective_result_view(
    const hm_rdma_collective_t *collective,
    uint32_t *dtype_out,
    const void **data_out,
    uint64_t *bytes_out);

typedef struct hm_rdma_tile_plan {
    uint32_t count;
    uint32_t tail_index;
    uint64_t offset[HM_RDMA_MAX_TILES];
    uint32_t length[HM_RDMA_MAX_TILES];
} hm_rdma_tile_plan_t;

/* Deterministic 64-byte-aligned stripe partition of a contiguous region.
 * With L bytes and k = ceil(L / 64), lane i (0..lanes-1) sends
 * [o_i, o_{i+1}) where o_i = min(L, 64 * floor(i * k / lanes)).
 * Empty ranges are skipped and reported in active_mask. */
typedef struct hm_rdma_stripe_plan {
    uint32_t lanes;
    uint32_t active_mask;
    uint64_t offset[HM_RDMA_MAX_LANES + 1];
} hm_rdma_stripe_plan_t;
hm_transport_status_t hm_rdma_stripe_plan(
    uint64_t length, uint32_t lanes, hm_rdma_stripe_plan_t *out_plan);
int hm_rdma_stripe_eligible(
    uint64_t length, uint32_t lanes, uint32_t rows, uint64_t min_bytes);

/* Per-SQ signal state. Every chain's final WR is always signaled, and the
 * number of consecutive unsignaled WRs is strictly bounded. */
typedef struct hm_rdma_sq_signal_state {
    uint32_t max_unsignaled;
    uint32_t unsignaled;
} hm_rdma_sq_signal_state_t;
void hm_rdma_signal_state_init(
    hm_rdma_sq_signal_state_t *state, uint32_t max_unsignaled);
int hm_rdma_signal_next(hm_rdma_sq_signal_state_t *state, int last_in_chain);

typedef struct hm_rdma_engine hm_rdma_engine_t;

/* Coherent output slot address for a collective. Equal to the result pointer
 * that allreduce will publish, and available immediately after acquire. */
const void *hm_rdma_collective_result_storage(
    const hm_rdma_engine_t *engine,
    const hm_rdma_collective_t *collective);

/* Ring slot index (next_seq % cfg.slots) that the next collective will acquire. */
uint32_t hm_rdma_engine_peek_slot(const hm_rdma_engine_t *engine);

/* Next sequence number to be acquired/executed. Read only while no collective
 * is in flight (for example at a pipeline session boundary). */
uint64_t hm_rdma_engine_next_seq(const hm_rdma_engine_t *engine);

/* Pure layout lookup for the collective at seq: returns the tx/result slot
 * addresses and wire/output byte sizes acquire_ex would publish, without
 * reserving the slot or mutating engine state. */
hm_transport_status_t hm_rdma_engine_slot_layout(
    const hm_rdma_engine_t *engine,
    uint64_t seq,
    uint32_t payload_bytes,
    uint32_t mode,
    void **tx,
    void **result_storage,
    uint32_t *input_bytes,
    uint32_t *output_bytes);

/* Pure protocol helpers (also covered by tests). */
uint32_t hm_rdma_tag_encode(uint8_t op, uint8_t slot, uint8_t chunk, uint16_t seq_low16);
void hm_rdma_tag_decode(uint32_t tag, uint8_t *op, uint8_t *slot, uint8_t *chunk, uint16_t *seq_low16);
int hm_rdma_select_protocol(uint64_t payload_bytes, uint64_t threshold_bytes);
hm_transport_status_t hm_rdma_shard_bounds(uint64_t payload_bytes, uint64_t bounds[4]);
int hm_rdma_credit_ok(uint64_t seq, int64_t peer_consumed_seq, uint32_t slots);
int hm_rdma_ring_slot_reusable(uint64_t seq, uint32_t slots, int64_t peer_last_rx_seq);
hm_transport_status_t hm_rdma_plan_tiles(
    uint64_t payload_bytes,
    uint64_t tail_bytes,
    uint32_t max_tiles,
    hm_rdma_tile_plan_t *out_plan);
uint32_t hm_rdma_signal_stride(uint32_t ring_depth, uint32_t wrs_per_collective);

/* Canonical rank-major reduction: ((p0 + p1) + p2), FP32, no reassociation. */
void hm_rdma_reduce3_fp32(
    const float *p0, const float *p1, const float *p2, float *out, size_t n_floats);
void hm_rdma_reduce3_bf16(
    const uint16_t *p0, const uint16_t *p1, const uint16_t *p2, float *out, size_t n_elems);
void hm_rdma_reduce3_to_bf16(
    const float *p0, const float *p1, const float *p2, uint16_t *out, size_t n_elems);
void hm_rdma_reduce3_bf16_to_bf16(
    const uint16_t *p0, const uint16_t *p1, const uint16_t *p2, uint16_t *out, size_t n_elems);
uint16_t hm_rdma_f32_to_bf16_rne(float value);
float hm_rdma_bf16_to_f32(uint16_t bits);

/* Deterministic receive state machine for tags, tiles, phases, lanes, wrap,
 * credits. Early next-sequence DATA is buffered and validated against the full
 * phase/owner/stripe layout once hm_rdma_rx_begin publishes the plan. */
typedef struct hm_rdma_rx_slot {
    uint64_t seq;
    uint64_t data_mask;
    uint64_t phase2_mask;
    uint32_t data_bytes;
    uint32_t phase2_bytes;
    uint8_t data_done;
    uint8_t phase2_done;
    uint8_t validated;
    uint8_t reserved;
} hm_rdma_rx_slot_t;

typedef struct hm_rdma_rx_state {
    uint32_t slots;
    int64_t last_tag_seq;
    int64_t last_credit_seq;
    int64_t last_rx_seq;
    uint64_t expected_seq;
    uint64_t wire_bytes;
    uint32_t tile_count;
    uint32_t mode;
    uint8_t in_flight;
    uint8_t reserved0;
    uint32_t local_rank;
    uint32_t peer_id;
    uint32_t qps;
    uint32_t data_lanes;
    uint32_t phase2_lanes;
    uint64_t data_expected_mask;
    uint64_t phase2_expected_mask;
    uint32_t data_expected_bytes;
    uint32_t phase2_expected_bytes;
    uint32_t data_chunk_len[HM_RDMA_MAX_TILES];
    uint32_t phase2_chunk_len[HM_RDMA_MAX_TILES];
    uint64_t early_seq;
    uint64_t early_mask;
    uint32_t early_bytes;
    uint32_t reserved1;
    uint32_t early_chunk_len[HM_RDMA_MAX_TILES];
    uint32_t early_chunk_lane[HM_RDMA_MAX_TILES];
    hm_rdma_rx_slot_t slot[HM_RDMA_MAX_SLOTS];
} hm_rdma_rx_state_t;

typedef struct hm_rdma_rx_begin_params {
    uint64_t seq;
    uint32_t mode;
    uint64_t wire_bytes;
    uint32_t tile_count;
    uint32_t local_rank;
    uint32_t peer_id;
    uint32_t qps; /* configured RC QPs per peer (1, 2, or 4) */
    uint32_t rows; /* 0 unknown, M <= 16 keeps lane 0 */
    uint64_t stripe_min_bytes;
    const hm_rdma_tile_plan_t *tile_plan; /* required for multi-tile one-round */
} hm_rdma_rx_begin_params_t;

/* Two sequence-indexed inline mailboxes (seq & 1) per peer so a fast peer can
 * never overwrite an unread message while advancing from n to n+1. */
typedef struct hm_rdma_inline_state {
    int64_t last_tag_seq;
    uint64_t mailbox_seq[2];
    uint32_t mailbox_len[2];
    uint8_t mailbox_ready[2];
    uint32_t max_bytes;
} hm_rdma_inline_state_t;

void hm_rdma_rx_init(hm_rdma_rx_state_t *rx, uint32_t slots);
hm_transport_status_t hm_rdma_rx_begin(
    hm_rdma_rx_state_t *rx, const hm_rdma_rx_begin_params_t *params);
hm_transport_status_t hm_rdma_rx_accept(
    hm_rdma_rx_state_t *rx,
    uint32_t lane,
    uint32_t tag,
    uint32_t byte_len,
    uint32_t local_rank,
    uint32_t peer_id);

void hm_rdma_inline_init(hm_rdma_inline_state_t *state, uint32_t max_bytes);
hm_transport_status_t hm_rdma_inline_accept(
    hm_rdma_inline_state_t *state, uint32_t tag, uint32_t byte_len);
int hm_rdma_inline_ready(
    const hm_rdma_inline_state_t *state, uint64_t seq, uint32_t byte_len);
hm_transport_status_t hm_rdma_inline_consume(
    hm_rdma_inline_state_t *state, uint64_t seq);

/* Fabric address confinement helper: private /30, usable host pair, distinct. */
hm_transport_status_t hm_rdma_validate_fabric_addrs(
    const char *local_ip, const char *peer_ip, uint8_t prefix_len);

/* Authenticated bootstrap. Key file must be a 0600 regular file of 32 bytes. */
typedef struct hm_rdma_hello {
    uint32_t magic;
    uint32_t version;
    uint32_t node_id;
    uint32_t peer_id;
    uint32_t link_index;
    uint32_t qpn;
    uint32_t psn;
    uint32_t gid_index;
    uint32_t gid_type;
    uint32_t active_mtu;
    uint32_t slots;
    uint32_t max_payload_bytes;
    uint32_t max_inline_data;
    uint32_t hello_reserved;
    uint32_t qps_per_peer;
    uint32_t lane_qpn[HM_RDMA_MAX_LANES];
    uint32_t lane_psn[HM_RDMA_MAX_LANES];
    uint64_t slot_stride;
    uint64_t credit_stride;
    uint64_t rx_base;
    uint64_t credit_base;
    uint32_t rkey_credit;
    uint32_t rkey_inline;
    uint64_t inline_base;
    uint32_t rkey_rx_slot[HM_RDMA_MAX_SLOTS];
    uint8_t gid[16];
    uint8_t nonce[HM_RDMA_NONCE_BYTES];
    char dev_name[64];
    char netdev[HM_RDMA_IFNAME_MAX];
    char local_ip[64];
    char peer_ip[64];
    uint32_t key_id;
} hm_rdma_hello_t;

hm_transport_status_t hm_rdma_key_load(const char *path, uint8_t key[HM_RDMA_KEY_BYTES]);
void hm_rdma_key_wipe(uint8_t key[HM_RDMA_KEY_BYTES]);
uint32_t hm_rdma_key_id(const uint8_t key[HM_RDMA_KEY_BYTES]);
hm_transport_status_t hm_rdma_hello_encode(
    const hm_rdma_hello_t *hello, uint8_t out[HM_RDMA_HELLO_BYTES]);
hm_transport_status_t hm_rdma_hello_decode(
    const uint8_t *bytes, uint32_t len, hm_rdma_hello_t *out_hello);
hm_transport_status_t hm_rdma_hello_auth(
    const uint8_t key[HM_RDMA_KEY_BYTES],
    const hm_rdma_hello_t *a,
    const hm_rdma_hello_t *b,
    uint8_t mac[HM_RDMA_MAC_BYTES]);
hm_transport_status_t hm_rdma_hello_auth_verify(
    const uint8_t key[HM_RDMA_KEY_BYTES],
    const hm_rdma_hello_t *a,
    const hm_rdma_hello_t *b,
    const uint8_t mac[HM_RDMA_MAC_BYTES]);

/* Sampling record packing (little-endian, architecture independent). */
#define HM_RDMA_SAMPLE12_BYTES 12u
#define HM_RDMA_SPEC_DRAFT_BYTES 16u
#define HM_RDMA_SPEC_VERIFY_BYTES 8u
#define HM_RDMA_SPEC_REJECT_BYTES 12u

void hm_rdma_pack_gumbel12(double score, uint32_t token, uint8_t out[HM_RDMA_SAMPLE12_BYTES]);
void hm_rdma_unpack_gumbel12(const uint8_t in[HM_RDMA_SAMPLE12_BYTES], double *score, uint32_t *token);
void hm_rdma_pack_spec_draft(
    double draft_score, uint32_t draft_token, float logz_q, uint8_t out[HM_RDMA_SPEC_DRAFT_BYTES]);
void hm_rdma_unpack_spec_draft(
    const uint8_t in[HM_RDMA_SPEC_DRAFT_BYTES], double *draft_score, uint32_t *draft_token, float *logz_q);
void hm_rdma_pack_spec_verify(float logz_p, float delta, uint8_t out[HM_RDMA_SPEC_VERIFY_BYTES]);
void hm_rdma_unpack_spec_verify(const uint8_t in[HM_RDMA_SPEC_VERIFY_BYTES], float *logz_p, float *delta);

/* Optional bit-exact BF16 Wave32/static-LUT exponent packer for wire compression. */
hm_transport_status_t hm_rdma_bf16_wave32_pack(
    const uint16_t *weights, uint32_t count, uint8_t *out, uint64_t capacity, uint64_t *out_bytes);
hm_transport_status_t hm_rdma_bf16_wave32_unpack(
    const uint8_t *packed, uint64_t packed_bytes, uint16_t *weights, uint32_t count);

/* Strict consecutive step_id control ring state (64 x 4 KiB in engine).
 * step_id starts at 1, matching kernels/include/halomesh_engine.h. */
typedef struct hm_rdma_control_state {
    uint64_t next_step;
    uint32_t steps;
} hm_rdma_control_state_t;

void hm_rdma_control_init(hm_rdma_control_state_t *state, uint32_t steps);
hm_transport_status_t hm_rdma_control_next(
    hm_rdma_control_state_t *state, uint64_t step_id, uint32_t *slot_out);

hm_transport_status_t hm_rdma_config_default(hm_rdma_config_t *cfg, uint32_t node_id);

/* Supply both callbacks or neither. Each allocation must be distinct, CPU
 * readable/writable, page (4096) aligned and suitable for MR registration.
 * Keep ctx alive through destroy. Callbacks must not throw. The engine clears
 * pools at startup and scrubs them after deregistration, including on failure. */
typedef void *(*hm_rdma_alloc_fn)(size_t bytes, void *ctx);
typedef void (*hm_rdma_free_fn)(void *ptr, size_t bytes, void *ctx);

hm_transport_status_t hm_rdma_engine_create_with_alloc(
    const hm_rdma_config_t *cfg, hm_rdma_alloc_fn alloc_fn, hm_rdma_free_fn free_fn,
    void *alloc_ctx, hm_rdma_engine_t **out_engine);
hm_transport_status_t hm_rdma_engine_create(const hm_rdma_config_t *cfg, hm_rdma_engine_t **out_engine);
hm_transport_status_t hm_rdma_engine_local_info(const hm_rdma_engine_t *engine, hm_rdma_local_info_t *out_info);
hm_transport_status_t hm_rdma_engine_bootstrap(
    const hm_rdma_config_t *cfg,
    const hm_rdma_local_info_t *local,
    hm_rdma_local_info_t peer_infos[HM_RDMA_WORLD_SIZE - 1],
    uint32_t timeout_ms);
hm_transport_status_t hm_rdma_engine_connect(
    hm_rdma_engine_t *engine,
    const hm_rdma_local_info_t *peer_infos,
    uint32_t peer_count);
hm_transport_status_t hm_rdma_engine_health(const hm_rdma_engine_t *engine);

/* Acquire a slot and a tx buffer. src holds payload_bytes of FP32 partials. */
hm_transport_status_t hm_rdma_engine_acquire(
    hm_rdma_engine_t *engine,
    uint32_t payload_bytes,
    hm_rdma_collective_t *out_collective);
hm_transport_status_t hm_rdma_engine_acquire_ex(
    hm_rdma_engine_t *engine,
    uint32_t payload_bytes,
    uint32_t mode,
    uint32_t rows,
    uint32_t cols,
    uint32_t tail_cols,
    hm_rdma_collective_t *out_collective);
/* Run the collective already posted/filled by the caller in out_collective->tx. */
hm_transport_status_t hm_rdma_engine_allreduce(
    hm_rdma_engine_t *engine,
    hm_rdma_collective_t *collective);
/* Error value published to the completion signal when the collective fails.
 * Consumers waiting with a GTE comparison are unblocked and must treat any
 * value other than their expected done_seq as failure. */
#define HM_RDMA_SIGNAL_ERROR UINT64_MAX
hm_transport_status_t hm_rdma_allreduce_signal(
    hm_rdma_engine_t *engine,
    hm_rdma_collective_t *collective,
    uint64_t *done_signal_ptr,
    uint64_t done_seq);
/* One-round raw-byte broadcast from root_rank to both peers. Uses the engine's
 * registered seq-indexed slot buffers, copies exactly nbytes bytes, and never
 * expands or parses payloads. slot must be below cfg.slots; the transfer slot
 * is always seq % cfg.slots so ring reuse matches the next collective. Root
 * waits for local writes to retire and both receivers to enter the round. */
hm_transport_status_t hm_rdma_broadcast_bytes(
    hm_rdma_engine_t *engine,
    uint32_t slot,
    uint32_t root_rank,
    void *buf,
    size_t nbytes);
/* One-round allgather of disjoint per-rank byte slices. All ranks pass the
 * same rank_offsets/rank_bytes tables; rank r owns rank_bytes[r] bytes at
 * full_dst + rank_offsets[r]. Each rank sends its exact slice to each peer,
 * or an 8-byte readiness notice via the credit buffer for an empty slice.
 * An entirely empty collective is a no-op. Spans must be disjoint, in bounds of
 * max_payload_bytes, and sum of nonzero spans <= max_payload_bytes. slot must
 * be below cfg.slots; the transfer slot is seq % cfg.slots. */
hm_transport_status_t hm_rdma_allgather_bytes(
    hm_rdma_engine_t *engine,
    uint32_t slot,
    const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
    const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
    const void *local_src,
    void *full_dst);
/* Pin the calling thread to one online CPU (strict validation). */
hm_transport_status_t hm_rdma_pin_current_thread(uint32_t cpu_id);
/* Validate and apply optional CPU affinity environment once at init:
 * HALOMESH_RDMA_CPU pins the calling thread; HALOMESH_REDUCE_CPUS configures
 * the AVX-512 reducer worker pool. Invalid syntax or offline CPUs fail with
 * HM_TRANSPORT_E_INVALID. */
hm_transport_status_t hm_rdma_set_cpu_affinity(void);
/* 24-36 byte inline control record exchanged with both peers (IBV_SEND_INLINE). */
typedef struct hm_rdma_inline_exchange {
    uint8_t local[HM_RDMA_INLINE_MAX_BYTES];
    uint8_t peer[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES];
    uint32_t length;
} hm_rdma_inline_exchange_t;
hm_transport_status_t hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine,
    hm_rdma_inline_exchange_t *exchange,
    uint64_t timeout_ns);
/* Strict consecutive step dispatch on the 64 x 4 KiB control ring. */
hm_transport_status_t hm_rdma_engine_control_step(
    hm_rdma_engine_t *engine,
    uint64_t step_id,
    uint32_t *slot_out);
/* Two-phase strict-revoke admin scrub. Call only after local compute/GPU
 * streams are fenced and all three ranks have entered the revoke barrier.
 *
 * begin(): requires a connected healthy engine, no collective in flight, no
 * early DATA, no unexpected unread inline mailbox, and all local send WQEs
 * retired within the engine's collective timeout (delayed healthy sends are
 * awaited; a stuck WR returns BUSY without latching fatal). Scrubs every dirty
 * payload extent, credit/dummy/control scratch, inline_tx, the previous inline
 * mailbox parity, and [ack_bytes,96) of the next parity. Only early peer ACK
 * prefix [0,ack_bytes) of next_inline_seq is preserved. Clears dirty/acquired
 * state; preserves MRs/QPs/seqs/mailbox/WR accounting. Returns E_BUSY or the
 * public health error with payload buffers untouched.
 *
 * scrub_exchange(): inline vote exchange for both rounds. Allows voting while
 * in_flight (a BUSY begin still reports failure) and retries a busy API guard
 * up to the bounded timeout; otherwise normal inline safety checks hold.
 *
 * finish(): requires phase 1, connected healthy engine and the consumed vote
 * sequence, polls CQ once and rechecks health. Scrubs only the consumed ACK
 * parity + inline_tx; an early peer round-2 marker on the other parity is
 * untouched. Arms the directed confirmation after the round-2 exchange. */
hm_transport_status_t hm_rdma_engine_scrub_begin(
    hm_rdma_engine_t *engine, uint32_t ack_bytes);
hm_transport_status_t hm_rdma_engine_scrub_exchange(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *exchange, uint64_t timeout_ns);
hm_transport_status_t hm_rdma_engine_scrub_finish(hm_rdma_engine_t *engine);
/* Final directed confirmation after the all-rank phase: workers post one
 * bounded status only to rank 0, then drain every posted send completion and
 * verify health before returning. The status references the next inline
 * sequence but uses a dedicated receive region and tag. A fast worker may post
 * its next idle command before the gateway has read either status. The next
 * command remains unread. Terminal delivery alone does not prove sender drain;
 * callers requiring sender completion must observe the worker's next
 * command-loop heartbeat. Require the original vote length and nonzero timeout. */
hm_transport_status_t hm_rdma_engine_terminal_status_send(
    hm_rdma_engine_t *engine, const uint8_t *status, uint32_t length, uint64_t timeout_ns);
hm_transport_status_t hm_rdma_engine_terminal_status_recv(
    hm_rdma_engine_t *engine,
    uint8_t peer[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES],
    uint32_t length,
    uint64_t timeout_ns);
void hm_rdma_engine_destroy(hm_rdma_engine_t *engine);

/* ========================================================================== */
/* Engram 4 KiB / 15-row NVMe io_uring reader                                 */
/* ========================================================================== */

#define HM_ENGRAM_BLOCK_BYTES 4096u
#define HM_ENGRAM_ROW_SLOT_BYTES 272u
#define HM_ENGRAM_ROWS_PER_BLOCK 15u
#define HM_ENGRAM_WEIGHT_BYTES 256u
#define HM_ENGRAM_SCALE_BYTES 8u
#define HM_ENGRAM_SLOT_PAD_BYTES 8u
#define HM_ENGRAM_TRAILING_PAD_BYTES 16u
#define HM_ENGRAM_MAX_NGRAM_SIZE 4u
#define HM_ENGRAM_N_HEADS 8u
#define HM_ENGRAM_COLS 24u
#define HM_ENGRAM_LAYERS 2u
#define HM_ENGRAM_COMPRESSED_VOCAB 99092u
#define HM_ENGRAM_RAW_VOCAB 129280u
#define HM_ENGRAM_DEAD (-1)
#define HM_ENGRAM_COLS_PER_RANK 8u

typedef struct hm_engram_reader hm_engram_reader_t;

typedef struct hm_engram_row {
    uint64_t local_row;
    uint8_t payload[HM_ENGRAM_ROW_SLOT_BYTES]; /* 256 weight + 8 scale + 8 zero pad */
} hm_engram_row_t;

hm_transport_status_t hm_engram_reader_open(
    const char *path,
    uint32_t staging_slots,
    hm_engram_reader_t **out_reader);
void hm_engram_reader_close(hm_engram_reader_t *reader);
/* Active io_uring setup flags for an open reader (e.g. IORING_SETUP_SQPOLL). */
hm_transport_status_t hm_engram_reader_ring_flags(
    const hm_engram_reader_t *reader,
    uint32_t *flags_out);
/* Batched, deduplicated fixed-block reads; timeout_ns == 0 selects 5 seconds. */
hm_transport_status_t hm_engram_reader_read_rows(
    hm_engram_reader_t *reader,
    const uint64_t *local_rows,
    uint32_t row_count,
    hm_engram_row_t *out_rows,
    uint64_t timeout_ns);

/* ========================================================================== */
/* Engram NgramHashState (99,092 compressed token map)                        */
/* ========================================================================== */

typedef struct hm_engram_hash_config {
    const uint32_t *token_map; /* 129,280 raw -> compressed ids */
    uint32_t token_map_len;
    uint32_t pad_token_id;
    uint32_t compressed_vocab_size;
} hm_engram_hash_config_t;

typedef struct hm_engram_hash_row {
    uint32_t row_id[HM_ENGRAM_LAYERS][HM_ENGRAM_COLS];
} hm_engram_hash_row_t;

typedef struct hm_engram_hash_state hm_engram_hash_state_t;

hm_transport_status_t hm_engram_hash_state_create(
    const hm_engram_hash_config_t *config,
    hm_engram_hash_state_t **out_state);
void hm_engram_hash_state_destroy(hm_engram_hash_state_t *state);
hm_transport_status_t hm_engram_hash_state_reset(hm_engram_hash_state_t *state);
/* token_valid == 0 maps the position to DEAD (image/dead span). */
hm_transport_status_t hm_engram_hash_state_push(
    hm_engram_hash_state_t *state,
    uint32_t raw_token_id,
    int token_valid,
    hm_engram_hash_row_t *out_row);

/* Canonical Engram column order is global col 0..23 (ngram_idx * 8 + head).
 * Rank-local shard order is the ascending global col subset owned by the rank,
 * matching ops/shard_model.py. hm_rdma_engine_engram_gather returns rows in
 * canonical global column order. */
uint32_t hm_engram_column_owner(uint32_t col);
uint32_t hm_engram_column_local_index(uint32_t col);
uint32_t hm_engram_global_column(uint32_t rank, uint32_t local_index);
uint32_t hm_engram_layer_id(uint32_t layer_idx);
uint64_t hm_engram_bucket_prime(uint32_t layer_idx, uint32_t col);
uint64_t hm_engram_bucket_offset(uint32_t layer_idx, uint32_t col);
uint64_t hm_engram_layer_row_count(uint32_t layer_idx);
uint64_t hm_engram_family_local_row_start(
    uint32_t layer_idx, uint32_t rank, uint32_t ngram_idx);
uint64_t hm_engram_family_local_row_count(
    uint32_t layer_idx, uint32_t rank, uint32_t ngram_idx);

/* ========================================================================== */
/* Engram S3-FIFO Tier-1 hot-row cache                                        */
/* ========================================================================== */

typedef struct hm_engram_cache_config {
    uint32_t capacity_rows; /* total cache slots (>= 2) */
    uint32_t small_rows;    /* 0 => max(1, capacity_rows / 10) */
    uint32_t ghost_rows;    /* 0 => max(1, capacity_rows / 4); bounded */
    uint32_t layer_id;
} hm_engram_cache_config_t;

typedef struct hm_engram_cache_stats {
    uint64_t hits;
    uint64_t misses;
    uint64_t inserts;
    uint64_t evictions;
    uint64_t promotions;
    uint64_t ghost_hits;
    uint32_t rows;
    uint32_t small_rows;
    uint32_t main_rows;
    uint32_t ghost_rows;
} hm_engram_cache_stats_t;

typedef struct hm_engram_cache hm_engram_cache_t;

hm_transport_status_t hm_engram_cache_create(
    const hm_engram_cache_config_t *config,
    hm_engram_cache_t **out_cache);
void hm_engram_cache_destroy(hm_engram_cache_t *cache);
hm_transport_status_t hm_engram_cache_lookup(
    hm_engram_cache_t *cache,
    uint64_t row_id,
    uint8_t *payload_out,
    int *hit_out);
hm_transport_status_t hm_engram_cache_put(
    hm_engram_cache_t *cache,
    uint64_t row_id,
    const uint8_t *payload);
hm_transport_status_t hm_engram_cache_stats(
    const hm_engram_cache_t *cache,
    hm_engram_cache_stats_t *out_stats);

/* ========================================================================== */
/* Engram Layer-1 4-gram Tier-0 direct-indexed RAM pin                         */
/* ========================================================================== */

typedef struct hm_engram_tier0_config {
    uint32_t layer_idx; /* 0 = Layer 1, 1 = Layer 14 */
    uint32_t rank;
    uint32_t ngram_idx; /* 2 = 4-gram family */
    uint64_t local_row_start; /* 0 => computed from rotated layout */
    uint64_t row_count;       /* 0 => computed from rotated layout */
} hm_engram_tier0_config_t;

typedef struct hm_engram_tier0 hm_engram_tier0_t;

hm_transport_status_t hm_engram_tier0_create(
    const hm_engram_tier0_config_t *config,
    hm_engram_tier0_t **out_tier0);
hm_transport_status_t hm_engram_tier0_load(
    hm_engram_tier0_t *tier0,
    const char *shard_path,
    uint64_t timeout_ns);
/* Zero-copy direct-index lookup; returns pointer inside pinned RAM or NULL.
 * Publication is atomic: both return NULL/miss until a full load succeeds and
 * after any failed/partial reload. */
const uint8_t *hm_engram_tier0_peek(
    const hm_engram_tier0_t *tier0,
    uint64_t local_row);
hm_transport_status_t hm_engram_tier0_lookup(
    const hm_engram_tier0_t *tier0,
    uint64_t local_row,
    uint8_t payload_out[HM_ENGRAM_ROW_SLOT_BYTES],
    int *hit_out);
void hm_engram_tier0_destroy(hm_engram_tier0_t *tier0);

/* 8-column local gather: Tier-0 direct hit, Tier-1 S3-FIFO, then async NVMe. */
hm_transport_status_t hm_engram_gather_8col(
    hm_engram_reader_t *reader,
    const hm_engram_tier0_t *tier0,
    hm_engram_cache_t *tier1,
    const uint64_t *local_rows,
    uint32_t token_count,
    hm_engram_row_t *out_rows,
    uint64_t timeout_ns);

/* Progressive 8-column gather. Identical byte output and NVMe read count to
 * hm_engram_gather_8col, but cold blocks are read in earliest-consumer-chunk
 * order and ready_rows is release-published after every chunk of chunk_rows
 * tokens completes. on_chunk (optional) and *cancel_flag (optional, atomic)
 * stop the gather with HM_TRANSPORT_E_CANCELLED. */
typedef int (*hm_engram_chunk_callback_t)(uint32_t ready_rows, void *ctx);
hm_transport_status_t hm_engram_gather_8col_progressive(
    hm_engram_reader_t *reader,
    const hm_engram_tier0_t *tier0,
    hm_engram_cache_t *tier1,
    const uint64_t *local_rows,
    uint32_t token_count,
    uint32_t chunk_rows,
    hm_engram_row_t *out_rows,
    uint64_t timeout_ns,
    uint32_t *ready_rows,
    hm_engram_chunk_callback_t on_chunk,
    void *cb_ctx,
    const uint32_t *cancel_flag);

/* Flat-payload progressive 8-column gather. Same chunked publication,
 * cancellation, dedup, Tier-0/Tier-1 and cache-insert semantics as the AoS
 * entry point, but writes rows directly into out_payloads as a contiguous
 * [token_count * 8 * HM_ENGRAM_ROW_SLOT_BYTES] stream (row index i, column c
 * at (i * 8 + c) * 272), with no intermediate 280-byte AoS copy. */
hm_transport_status_t hm_engram_gather_8col_progressive_flat(
    hm_engram_reader_t *reader,
    const hm_engram_tier0_t *tier0,
    hm_engram_cache_t *tier1,
    const uint64_t *local_rows,
    uint32_t token_count,
    uint32_t chunk_rows,
    uint8_t *out_payloads,
    uint64_t timeout_ns,
    uint32_t *ready_rows,
    hm_engram_chunk_callback_t on_chunk,
    void *cb_ctx,
    const uint32_t *cancel_flag);

/* 8-column remote gather: each rank contributes its 8 local columns in local
 * shard order; output is 24 columns in canonical global column order. */
hm_transport_status_t hm_rdma_engine_engram_gather(
    hm_rdma_engine_t *engine,
    uint32_t token_count,
    const hm_engram_row_t *local_rows_8,
    hm_engram_row_t *out_rows_24,
    uint64_t timeout_ns);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_TRANSPORT_H */
