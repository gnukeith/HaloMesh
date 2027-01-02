#ifndef HALOMESH_KERNELS_H
#define HALOMESH_KERNELS_H
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
#pragma GCC visibility push(default)
extern "C" {
#endif

typedef enum {
    HM_OK = 0,
    HM_INVALID_ARGUMENT = 1,
    HM_HIP_ERROR = 2,
    HM_NONFINITE = 3,
    HM_TIMEOUT = 4
} hm_status_t;

typedef uint16_t hm_bf16;
typedef enum { HM_BF16 = 0, HM_FP32 = 1 } hm_dtype_t;

// All calls enqueue work. Pointers refer to disjoint, contiguous device buffers
// owned by the caller until stream completion. Null stream means HIP default.
// Zero device_error once before a batch. HM_OK means queued. At completion,
// check HIP status and *device_error. Any nonzero error invalidates the batch.
typedef struct {
    void *stream;
    uint32_t *device_error;
} hm_context;

typedef struct {
    const uint8_t *data;
    const uint8_t *scales;
} hm_weights;

// x[M,K], weights[N,K], y[M,N], row major. K is a multiple of 32.
// x and weight data require 16-byte alignment. Activations undergo the native
// E4M3FN / UE8M0 round trip per 32 columns. MXFP4 is low nibble first with
// scales[N,K/32]. FP8 uses scales[ceil(N/32),K/32]. GEMV has M=1.
// If up is present (both pointers), round both projections to BF16 before
// SiLU(min(gate,10))*clamp(up,-10,10). Otherwise pass {NULL,NULL}.
hm_status_t hm_mxfp4_gemv_bf16(hm_context, const hm_bf16 *x, hm_weights gate, hm_weights up,
                               void *y, hm_dtype_t, uint32_t n, uint32_t k);
hm_status_t hm_fp8_ue8m0_gemv_bf16(hm_context, const hm_bf16 *x, hm_weights, void *y, hm_dtype_t,
                                   uint32_t n, uint32_t k);
// Independent contiguous groups: x[G,K], weights[G,N,K], scales[G,ceil(N/32),K/32], y[G,N].
hm_status_t hm_fp8_ue8m0_grouped_gemv_bf16(hm_context, const hm_bf16 *x, hm_weights, hm_bf16 *y,
                                           uint32_t groups, uint32_t n_per_group, uint32_t k_per_group);
// x[M,G,K], y[M,G,N], same weight layout as the grouped GEMV.
// M<=16 uses the grouped GEMV dot2 reduction. Larger batches use WMMA.
hm_status_t hm_fp8_ue8m0_grouped_gemm_bf16(hm_context, const hm_bf16 *x, hm_weights w, hm_bf16 *y,
                                           uint32_t m, uint32_t groups, uint32_t n_per_group,
                                           uint32_t k_per_group);
// Same projection from packed attention [M,G,K/512,528]. K must be a
// multiple of 512. The BF16 output must not overlap any packed input.
hm_status_t hm_fp8_ue8m0_grouped_gemm_bf16_from_packed(
    hm_context ctx, const uint8_t *attn_packed, hm_weights w, hm_bf16 *y, uint32_t m,
    uint32_t groups, uint32_t n_per_group, uint32_t k_per_group);
hm_status_t hm_mxfp4_gemm_wmma_bf16(hm_context, const hm_bf16 *x, hm_weights, void *y, hm_dtype_t,
                                    uint32_t m, uint32_t n, uint32_t k);
hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context, const hm_bf16 *x, hm_weights, void *y,
                                        hm_dtype_t, uint32_t m, uint32_t n, uint32_t k);

// Decode scratch is 16-byte aligned, HM_GROUP_BYTES per 32 activation values.
// Queue quantization once and reuse for all projections. M=1..6.
enum { HM_GROUP_BYTES = 68 };
hm_status_t hm_quantize_rows(hm_context, const hm_bf16 *x, void *groups, uint32_t m, uint32_t k);

// One directory entry per 1024 values points at 32 masks. Empty pages
// share a zero mask page. base is the exclusive prefix popcount for each
// 32 values. Exception values follow bit order and include a trailing sentinel.
typedef struct {
    uint32_t mask, base;
} hm_exceptions;
typedef struct {
    const uint32_t *codes; // 16 indices per word, low bits first
    uint32_t lut;          // four UE8M0 bytes
    const uint32_t *pages;
    const hm_exceptions *exceptions;
    const uint8_t *values;
} hm_scales2;
// Supply either raw w.scales or compressed scales (empty struct for raw).
hm_status_t hm_mxfp4_rows(hm_context, const void *groups, hm_weights w, hm_scales2 scales, float *y,
                          uint32_t m, uint32_t n, uint32_t k);

typedef struct {
    const uint8_t *sign_mantissa;
    const uint32_t *planes; // [N*K/32,3], little-endian exponent code, 7 escapes
    const uint32_t *prefix;
    const uint8_t *exponents; // including trailing sentinel
    uint8_t first;
} hm_zip3;
typedef struct {
    hm_weights base;    // E4M3 with 32x32 scales
    const float *a, *b; // [32,K], [N,32], FP32 FMA in rank order
    const uint32_t *pages;
    const hm_exceptions *exceptions;
    const hm_bf16 *values;
    uint32_t rank; // exactly 32
    float scale;   // exactly 1, no implicit rescaling of factors
    size_t page_count, exception_count, value_count; // elements, including sentinel
} hm_mode_a;
// All compressed representations must be checked against the published bits at load time.
hm_status_t hm_bf16_gemv(hm_context, const hm_bf16 *x, const hm_bf16 *w, float *y, uint32_t n,
                         uint32_t k);
hm_status_t hm_zip3_gemv(hm_context, const hm_bf16 *x, hm_zip3 w, float *y, uint32_t n, uint32_t k);
// HMZ3 uses complete 32-element blocks. GEMM requires 16-byte aligned x.
hm_status_t hm_zip3_gemv_bf16(hm_context, const hm_bf16 *x, hm_zip3 w, hm_bf16 *y, uint32_t n,
                              uint32_t k);
hm_status_t hm_zip3_gemm(hm_context, const hm_bf16 *x, hm_zip3 w, float *y, uint32_t m, uint32_t n,
                         uint32_t k);
hm_status_t hm_zip3_gemm_bf16(hm_context, const hm_bf16 *x, hm_zip3 w, hm_bf16 *y, uint32_t m,
                              uint32_t n, uint32_t k);
// row_ids[count] selects rows of [total_n,k] in output order, including repeats.
// An out-of-range device ID sets *device_error to HM_INVALID_ARGUMENT.
hm_status_t hm_bf16_gemv_indexed(hm_context, const hm_bf16 *x, const hm_bf16 *w,
                                 const uint32_t *row_ids, float *y, uint32_t count,
                                 uint32_t total_n, uint32_t k);
hm_status_t hm_zip3_gemv_indexed(hm_context, const hm_bf16 *x, hm_zip3 w, const uint32_t *row_ids,
                                 float *y, uint32_t count, uint32_t total_n, uint32_t k);
hm_status_t hm_mode_a_gemv(hm_context, const hm_bf16 *x, hm_mode_a w, float *y, uint32_t n,
                           uint32_t k);
hm_status_t hm_bf16_gemm(hm_context, const hm_bf16 *x, const hm_bf16 *w, float *y, uint32_t m,
                         uint32_t n, uint32_t k);
// Same FP32 accumulation, rounded once on store. GEMV requires K%32=0.
// GEMM requires K%16=0 and 16-byte aligned inputs.
hm_status_t hm_bf16_gemv_bf16(hm_context, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                              uint32_t n, uint32_t k);
hm_status_t hm_bf16_gemm_bf16(hm_context, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                              uint32_t m, uint32_t n, uint32_t k);

// Routed experts [experts] in ID order use MXFP4. Entry [experts] is shared FP8.
// Each w1,w3 is [hidden,K], w2 is [K,hidden]. IDs and route weights [M,6].
// Scratch holds M*(K+7*hidden)/32 groups then 7*M uint32_t completion counters.
// Strict only: cooperative_blocks must fit concurrently. poll_limit bounds per-expert waits.
typedef struct {
    hm_weights w1, w3, w2;
} hm_expert;
typedef struct {
    const hm_bf16 *x;
    const hm_expert *expert;
    const uint32_t *ids;
    const float *routes;
    void *groups;
    float *y;
    uint32_t m, k, hidden, experts, poll_limit;
} hm_moe;
hm_status_t hm_moe_persistent(hm_context, hm_moe, uint32_t cooperative_blocks);
// Fast uses stream-ordered launches. Block count and poll limit are validated for ABI parity.
// Reassociates FP32 projection sums. Keeps BF16 boundaries and ascending ID order, shared last.
hm_status_t hm_moe_persistent_fast(hm_context, hm_moe, uint32_t cooperative_blocks);

// Decode up to 64 rows with 1..8 distinct routes per row, topk..512 experts.
// k and hidden are multiples of 32 through 65536. Input, scratch and weight
// data require 16-byte alignment. Invalid device IDs set HM_INVALID_ARGUMENT.
// The shared expert is either expert[experts] (FP8) or all three BF16 matrices.
// BF16 shared uses native BF16 inputs and mid values without E4M3 conversion.
typedef struct {
    const hm_bf16 *x;
    const hm_expert *expert;
    const hm_bf16 *shared_w1_bf16, *shared_w3_bf16, *shared_w2_bf16;
    const uint32_t *ids;  // [m,topk]
    const float *routes;  // [m,topk]
    void *scratch;
    size_t scratch_bytes;
    float *y;             // [m,k], ascending expert ID, shared last
    uint32_t m, k, hidden, experts, topk;
} hm_moe_dedup;
size_t hm_moe_decode_dedup_scratch_bytes(uint32_t m, uint32_t k, uint32_t hidden, uint32_t experts,
                                         uint32_t topk);
hm_status_t hm_moe_decode_dedup(hm_context, hm_moe_dedup);

// Grouped prefill uses the CSR offsets and jobs from hm_moe_route_topk6_fp32.
// Each row has six distinct routed experts. Sum in ascending ID order, then
// add the shared FP8 expert. x, weight data and scratch are 16-byte aligned.
// m=1..65535, k and hidden are multiples of 32 up to 65536, experts=6..512.
// The size query returns zero for invalid dimensions.
typedef struct {
    const hm_bf16 *x;         // [m,k]
    const hm_expert *expert;  // [experts+1], shared last
    const uint32_t *offsets;  // [experts+1]
    const uint32_t *jobs;     // [m*6], permutation of flattened route slots
    const float *routes;      // [m*6], indexed by job
    void *scratch;
    size_t scratch_bytes;
    float *y;                 // [m,k]
    uint32_t m, k, hidden, experts;
} hm_moe_grouped;
size_t hm_moe_grouped_scratch_bytes(uint32_t m, uint32_t k, uint32_t hidden, uint32_t experts);
hm_status_t hm_moe_grouped_prefill(hm_context, hm_moe_grouped);

// HMU2 keeps the original MXFP4 bytes and losslessly packs their UE8M0
// scales. Each device matrix has one code per 32 weights. With no exceptions
// set pages, exceptions and values to NULL together. Otherwise supply all
// three as described for hm_scales2, including the empty page at offset 0.
typedef struct {
    const uint8_t *data;
    hm_scales2 scales;
} hm_weights_u2;
typedef struct {
    hm_weights_u2 w1, w3, w2;
} hm_expert_u2;

// routed[base.experts] is a device array in expert ID order. The routed
// entries of base.expert are ignored. Its last entry, base.expert[base.experts],
// remains raw FP8 unless dedup uses the three native BF16 shared matrices.
// Use the same scratch sizes and alignment as the corresponding raw calls.
typedef struct {
    hm_moe base;
    const hm_expert_u2 *routed;
} hm_moe_u2;
typedef struct {
    hm_moe_dedup base;
    const hm_expert_u2 *routed;
} hm_moe_dedup_u2;
typedef struct {
    hm_moe_grouped base;
    const hm_expert_u2 *routed;
} hm_moe_grouped_u2;
hm_status_t hm_moe_persistent_fast_u2(hm_context, hm_moe_u2, uint32_t cooperative_blocks);
hm_status_t hm_moe_decode_dedup_u2(hm_context, hm_moe_dedup_u2);
hm_status_t hm_moe_grouped_prefill_u2(hm_context, hm_moe_grouped_u2);

// x and y [rows,width], weight[width]. eps must be positive and finite.
hm_status_t hm_rmsnorm_bf16(hm_context, const hm_bf16 *x, const hm_bf16 *weight, hm_bf16 *y,
                            uint32_t rows, uint32_t width, float eps);
// mixes and output [rows,24] = pre[4], post[4], combination[4,4].
// scale[3], base[24], 20 normalizations with epsilon 1e-6.
hm_status_t hm_mhc_sinkhorn_fp32(hm_context, const float *mixes, const float *scale,
                                 const float *base, float *output, uint32_t rows);

// Source slots in each 128-token page. Only completed pairs have rows in 2/8/14.
// Tables [M,table_stride] are immutable for the duration of a batch. Entries
// are physical page numbers, UINT32_MAX for absent pages. Writes must be disjoint.
#define HM_KV_PAGE_BYTES 113920u
enum { HM_SOURCE_2, HM_SOURCE_8, HM_SOURCE_14, HM_SOURCE_20 };
enum { HM_CONTEXT_MAX = 1048576, HM_PAGE_TOKENS = 128, HM_PAGE_ROWS = 320,
       HM_LATENT_BYTES = 288, HM_KEY_BYTES = 68, HM_PAGE_KEY_OFFSET = 92160 };
typedef struct {
    uint8_t *data;
    const uint32_t *table;
    uint32_t table_stride, page_count, source;
} hm_kv_pages;
// positions[M] gives the absolute last token of each newly completed group.
hm_status_t hm_kv_pack_pages(hm_context, hm_kv_pages, const uint32_t *positions,
                             const hm_bf16 *latent, const hm_bf16 *index, uint32_t m);

// Flat record codec for import/export only. Use hm_kv_pack_pages for history.
// Per completed group, [512] latent and [128] index. Record bytes in order:
// 256 packed FP4, 32 E4M3 scales, 64 packed FP4, 4 UE8M0 scales.
// Three half-rate sources and one full-rate source average 890 bytes/token.
enum { HM_KV_BYTES = 356, HM_WINDOW_BYTES = 528 };
hm_status_t hm_kv_pack_fp4_e4m3(hm_context, const hm_bf16 *latent, const hm_bf16 *index,
                                uint8_t *packed, uint32_t groups);
hm_status_t hm_kv_unpack_fp4_e4m3(hm_context, const uint8_t *packed, hm_bf16 *latent,
                                  hm_bf16 *index, uint32_t groups);
// [rows,512] -> [rows,528] (512 E4M3 bytes then 16 UE8M0 scales).
hm_status_t hm_window_kv_quant_fp8(hm_context, const hm_bf16 *x, uint8_t *packed, uint32_t rows);
hm_status_t hm_window_kv_unpack_fp8(hm_context, const uint8_t *packed, hm_bf16 *x, uint32_t rows);

enum { HM_TOP_TOKENS = 512, HM_TOP_BLOCKS = 2048, HM_CANDIDATE_KEYS = 8 * HM_TOP_BLOCKS };
// FP4 index rows are 64 packed bytes + four UE8M0 scales. Q[M,32,68],
// keys[N,68], pre-scaled head weights[M,32], logits[M,N]. lengths[M] is
// the reachable prefix in completed source groups. Supply keys OR pages.
// Either candidates[M,ceil(N/8)] filters dense scores, or candidate_ids[M,2048]
// (ascending block IDs padded with UINT32_MAX) produces compact logits of width
// min(N,16384). Only use the latter for L24/28/32/36 with that query's L20 IDs.
typedef struct {
    const uint8_t *q, *keys;
    const float *weights;
    const uint32_t *lengths;
    const uint8_t *candidates;
    float *logits;
    uint32_t m, n;
    hm_kv_pages pages;
    const uint32_t *candidate_ids;
} hm_index;
hm_status_t hm_index_iu8(hm_context, hm_index);
// Token IDs [M,512] in ascending order, padded with -1. For dense scores
// optionally request a block mask [M,ceil(N/8)] and/or sorted block IDs
// [M,2048] padded with UINT32_MAX. The newest reachable block is pinned.
// Compact mode takes the same candidate_ids as scoring, returns absolute IDs
// and never produces a second block list. Scratch is caller-owned, aligned
// to 4 bytes. Use small query batches to bound the logits and workspace.
typedef struct {
    const float *logits;
    const uint32_t *lengths, *candidate_ids;
    int32_t *positions;
    uint8_t *blocks;
    uint32_t *block_ids;
    uint32_t m, n;
    uint32_t *scratch;
    size_t scratch_bytes;
} hm_selection;
size_t hm_select_scratch_bytes(uint32_t m, uint32_t n, int compact);
hm_status_t hm_select_tiled(hm_context, hm_selection);

// q[M,H,512] before rotation. kv[N,512] contains decoded, already rotated
// cache rows. indices[M,width] (-1 padding), positions[M], sink[H].
// Optional tree[M] bit j permits key tree_start+j (up to 16 draft rows).
// Output [M,H,528] is inverse-rotated and packed like window KV.
typedef struct {
    const hm_bf16 *q, *kv;
    const int32_t *indices;
    const uint32_t *positions;
    const float *sink;
    const uint16_t *tree;
    uint8_t *output;
    uint32_t m, heads, n, width, layer, tree_start;
    // For packed histories set kv=NULL and supply pages and caller-owned
    // gather[M,width,512] shared across heads (width <= 640). n and indices
    // count source groups. Only pass visible groups from the current history.
    hm_kv_pages pages;
    hm_bf16 *gather;
    size_t gather_bytes;
} hm_attention;
hm_status_t hm_sparse_mla(hm_context, hm_attention);
// Complete groups of one or two 512-wide projections. Ratio 1 takes BF16,
// ratio 2 takes FP32 values and FP32 gates. Pool, BF16 round and RMS-normalize.
hm_status_t hm_compress(hm_context, const void *kv, const float *gate, const hm_bf16 *norm,
                        hm_bf16 *latent, uint32_t groups, uint32_t ratio, float eps);

// Pass NULL for counts, offsets and jobs together for decode-only routing.
// logits[rows,experts], bias[experts], 6..512 experts. ids, weights and
// jobs each contain rows*6 entries. Ties prefer smaller IDs. offsets[e:e+2]
// delimit jobs for expert e. jobs contain flattened token*6+slot indices
// in unspecified order. offsets has experts+1 entries, counts has experts.
hm_status_t hm_moe_route_topk6_fp32(hm_context, const float *logits, const float *bias,
                                    uint32_t *ids, float *weights, uint32_t *counts,
                                    uint32_t *offsets, uint32_t *jobs, uint32_t rows,
                                    uint32_t experts);
hm_status_t hm_fp32_reduce3_bf16(hm_context, const float *r0, const float *r1, const float *r2,
                                 void *y, hm_dtype_t, uint32_t count);

// Two decode projections of x[M,K] in one launch. A[Na,K] and B[Nb,K]
// produce separate BF16 outputs [M,Na] and [M,Nb]. M=1..16, K%32=0.
// x and raw matrices are 16-byte aligned. HMZ3 uses the original views.
hm_status_t hm_bf16_gemm_pair_bf16(hm_context, const hm_bf16 *x, const hm_bf16 *a,
                                   const hm_bf16 *b, hm_bf16 *ya, hm_bf16 *yb,
                                   uint32_t m, uint32_t na, uint32_t nb, uint32_t k);
hm_status_t hm_zip3_gemm_pair_bf16(hm_context, const hm_bf16 *x, hm_zip3 a, hm_zip3 b,
                                   hm_bf16 *ya, hm_bf16 *yb, uint32_t m, uint32_t na,
                                   uint32_t nb, uint32_t k);

// Decode M=2..8, topk=6. Select routes and build the validated schedule
// in one block, then enqueue the same projections as hm_moe_decode_dedup.
// The writable outputs ids and routes replace p.ids and p.routes. With
// round_bf16=1 route weights are rounded to BF16 and expanded to FP32.
hm_status_t hm_topk6_dedup_schedule(hm_context, const float *logits, const float *bias,
                                   uint32_t *ids, float *routes, hm_moe_dedup p, int round_bf16);
hm_status_t hm_topk6_dedup_schedule_u2(hm_context, const float *logits, const float *bias,
                                      uint32_t *ids, float *routes, hm_moe_dedup_u2 p,
                                      int round_bf16);

// Dense scores only, from flat keys or any paged source. Each row has
// its own length and page table. Supply a separate, 4-byte aligned
// maxima[M,ceil(N/8)] buffer. Pass the unmodified output to the selector
// with the same logits and lengths. Scratch size is unchanged. Each call
// launches one grid for all rows. Long rows in small batches use a HIP
// cooperative grid sized for the configured workgroup processor count.
hm_status_t hm_index_iu8_with_maxima(hm_context, hm_index, uint32_t *maxima);
hm_status_t hm_select_tiled_with_maxima(hm_context, hm_selection, const uint32_t *maxima);

// x and normalized [rows,width], residual and next [rows,4,width],
// weight[width], mix[rows,24] from the preceding site's Sinkhorn.
// The BF16 buffers are 16-byte aligned. Width is a multiple of 8 up to
// 6144. Store all four BF16 streams before collapsing their rounded values.
hm_status_t hm_hc_post_collapse_rmsnorm_bf16(hm_context, const hm_bf16 *x,
                                            const hm_bf16 *residual, const float *mix,
                                            const hm_bf16 *weight, hm_bf16 *next,
                                            hm_bf16 *normalized, uint32_t rows, uint32_t width,
                                            float eps);

// Odd-128B row-stride helper and explicit strided entry points for callers
// requesting +128B channel-camping relief without altering default contiguous
// layouts or ABI structs. Strides are measured in elements along each row.
// hm_odd_stride_128b promotes even multiples of 128 bytes by +128 bytes and
// returns 0 on invalid inputs (cols==0 or elem_bytes not a power of 2 in 1..128).
uint32_t hm_odd_stride_128b(uint32_t cols, uint32_t elem_bytes);

// Dense BF16 strided GEMV/GEMM. x[M, x_stride], w[N, w_stride], y[M, y_stride].
// x and w must be 16-byte aligned; x_stride >= K, w_stride >= K, y_stride >= N;
// x_stride and w_stride must be multiples of 8 (16-byte aligned per row).
hm_status_t hm_bf16_gemv_strided(hm_context, const hm_bf16 *x, const hm_bf16 *w, float *y,
                                 uint32_t n, uint32_t k, uint32_t w_stride);
hm_status_t hm_bf16_gemv_bf16_strided(hm_context, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                      uint32_t n, uint32_t k, uint32_t w_stride);
hm_status_t hm_bf16_gemm_strided(hm_context, const hm_bf16 *x, const hm_bf16 *w, float *y,
                                 uint32_t m, uint32_t n, uint32_t k, uint32_t x_stride,
                                 uint32_t w_stride, uint32_t y_stride);
hm_status_t hm_bf16_gemm_bf16_strided(hm_context, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                      uint32_t m, uint32_t n, uint32_t k, uint32_t x_stride,
                                      uint32_t w_stride, uint32_t y_stride);

// FP8 UE8M0 strided GEMV/GEMM and grouped FP8 GEMV/GEMM.
// Weight rows are spaced by w_stride bytes (w_stride >= K, w_stride % 16 == 0);
// w.scales keeps its contiguous [ceil(N/32), K/32] (per group) layout.
// Ungrouped: x[M, x_stride], y[M, y_stride] (x_stride >= K, x_stride % 8 == 0, y_stride >= N).
// Grouped: x[M, groups, x_stride], w.data[groups, N, w_stride], y[M, groups, y_stride].
hm_status_t hm_fp8_ue8m0_gemv_bf16_strided(hm_context, const hm_bf16 *x, hm_weights w, void *y,
                                           hm_dtype_t, uint32_t n, uint32_t k, uint32_t w_stride);
hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16_strided(hm_context, const hm_bf16 *x, hm_weights w,
                                                void *y, hm_dtype_t, uint32_t m, uint32_t n,
                                                uint32_t k, uint32_t x_stride, uint32_t w_stride,
                                                uint32_t y_stride);
hm_status_t hm_fp8_ue8m0_grouped_gemv_bf16_strided(hm_context, const hm_bf16 *x, hm_weights w,
                                                   hm_bf16 *y, uint32_t groups, uint32_t n,
                                                   uint32_t k, uint32_t x_stride,
                                                   uint32_t w_stride, uint32_t y_stride);
hm_status_t hm_fp8_ue8m0_grouped_gemm_bf16_strided(hm_context, const hm_bf16 *x, hm_weights w,
                                                   hm_bf16 *y, uint32_t m, uint32_t groups,
                                                   uint32_t n, uint32_t k, uint32_t x_stride,
                                                   uint32_t w_stride, uint32_t y_stride);

// Strided RMSNorm for BF16 activations: x[rows, x_stride], w[width], y[rows, y_stride].
// x_stride >= width, y_stride >= width. In-place (x == y) requires x_stride == y_stride.
hm_status_t hm_rmsnorm_bf16_strided(hm_context, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                    uint32_t rows, uint32_t width, uint32_t x_stride,
                                    uint32_t y_stride, float eps);

#ifdef __cplusplus
}
#pragma GCC visibility pop
#endif
#endif
