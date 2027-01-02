#ifndef HM_RUNTIME_AQL_QUEUE_HPP
#define HM_RUNTIME_AQL_QUEUE_HPP

/* Direct HSA AQL native queue path on stock ROCm 7.2.
 *
 * Uses only public HSA 1.1 + AMD extension APIs verified against
 * /usr/include/hsa/hsa.h, /usr/include/hsa/hsa_ext_amd.h, and
 * /usr/include/hsa/hsa_ven_amd_loader.h:
 *   - hsa_queue_t (user-mode AQL ring)
 *   - hsa_kernel_dispatch_packet_t
 *   - hsa_amd_barrier_value_packet_t (HSA_AMD_PACKET_TYPE_BARRIER_VALUE)
 *   - hsa_barrier_and_packet_t
 *   - hsa_amd_signal_create / hsa_amd_signal_value_pointer
 *   - hsa_amd_queue_set_priority (static Q_main NORMAL + optional Q_side HIGH)
 *
 * Never uses hipStreamWaitValue32, hipStreamBatchMemOpParams,
 * hipGraphAddBatchMemOpNode, or raw PM4 IB injection.
 */

#include "halomesh_engine.h"
#include "halomesh_transport.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace hmrt {

static_assert(sizeof(hsa_kernel_dispatch_packet_t) == 64, "AQL dispatch packet size");
static_assert(sizeof(hsa_amd_barrier_value_packet_t) == 64, "AQL barrier value packet size");
static_assert(sizeof(hsa_barrier_and_packet_t) == 64, "AQL barrier-and packet size");
static_assert(offsetof(hsa_amd_barrier_value_packet_t, header) == 0, "vendor header offset");
static_assert(offsetof(hsa_amd_barrier_value_packet_t, signal) == 8, "barrier signal offset");
static_assert(offsetof(hsa_amd_barrier_value_packet_t, value) == 16, "barrier value offset");
static_assert(offsetof(hsa_amd_barrier_value_packet_t, mask) == 24, "barrier mask offset");
static_assert(offsetof(hsa_amd_barrier_value_packet_t, cond) == 32, "barrier cond offset");
static_assert(offsetof(hsa_amd_barrier_value_packet_t, completion_signal) == 56,
              "barrier completion signal offset");
static_assert(sizeof(hsa_signal_value_t) == 8, "64-bit HSA signal value required");

inline constexpr uint32_t kAqlDefaultQueueSize = 4096u;
inline constexpr uint32_t kAqlMinQueueSize = 512u;
inline constexpr size_t kAqlDefaultKernargBytes = 2u * 1024u * 1024u;
inline constexpr size_t kAqlKernargAlign = 64u;
inline constexpr uint32_t kAqlDefaultTimeoutMs = 30000u;
inline constexpr uint64_t kAqlPollSliceNs = 1000000ULL;

/* Masking bit 63 guarantees identical signed int64_t and unsigned uint64_t
 * comparison in hsa_amd_barrier_value_packet_t:
 *   - 0 & mask == 0 < ticket (blocks)
 *   - ticket & mask == ticket >= ticket for 1 <= ticket < INT64_MAX (releases)
 *   - HM_RDMA_SIGNAL_ERROR (UINT64_MAX, -1 signed) & mask == INT64_MAX >= ticket (releases)
 * The immediately following GPU kernel then checks exact equality against
 * expected ticket via valid_signal() and fails closed on HM_RDMA_SIGNAL_ERROR. */
inline constexpr hsa_signal_value_t kAqlBarrierErrorMask =
    std::numeric_limits<hsa_signal_value_t>::max();
inline constexpr hsa_signal_value_t kAqlSignalFault = -1;
static_assert(static_cast<uint64_t>(kAqlSignalFault) == HM_RDMA_SIGNAL_ERROR,
              "AQL fault signal must match HM_RDMA_SIGNAL_ERROR bit pattern");

struct CpBuffers;
struct DecodeState;

/* Explicit kernarg ABI structs matching extern "C" __global__ kernels in runtime_ops.hip. */
struct alignas(8) AqlCpTransferArgs {
    const CpBuffers *slot;
    const uint64_t *guard;
    const void *src;
    void *dst;
    uint32_t words;
    uint32_t pad0;
    uint32_t *err;
};
static_assert(sizeof(AqlCpTransferArgs) == 48, "AqlCpTransferArgs ABI size");
static_assert(offsetof(AqlCpTransferArgs, words) == 32, "AqlCpTransferArgs words offset");
static_assert(offsetof(AqlCpTransferArgs, err) == 40, "AqlCpTransferArgs err offset");

struct alignas(8) AqlDequantEngramArgs {
    const uint8_t *payload;
    uint16_t *out;
    const DecodeState *decode;
    uint32_t layer;
    uint32_t pad0;
    const uint64_t *guard;
    uint32_t *err;
};
static_assert(sizeof(AqlDequantEngramArgs) == 48, "AqlDequantEngramArgs ABI size");
static_assert(offsetof(AqlDequantEngramArgs, layer) == 24, "AqlDequantEngramArgs layer offset");
static_assert(offsetof(AqlDequantEngramArgs, guard) == 32, "AqlDequantEngramArgs guard offset");
static_assert(offsetof(AqlDequantEngramArgs, err) == 40, "AqlDequantEngramArgs err offset");

/* Code Object v5+ (amdhsa.version 1.2) 256-byte hidden kernarg trailer verified
 * against llvm-readelf -n output for hipcc --offload-arch=gfx1151. */
struct alignas(8) AqlHiddenKernargs {
    uint32_t block_count_x;     /* +0  */
    uint32_t block_count_y;     /* +4  */
    uint32_t block_count_z;     /* +8  */
    uint16_t group_size_x;      /* +12 */
    uint16_t group_size_y;      /* +14 */
    uint16_t group_size_z;      /* +16 */
    uint16_t remainder_x;       /* +18 */
    uint16_t remainder_y;       /* +20 */
    uint16_t remainder_z;       /* +22 */
    uint8_t reserved0[16];      /* +24..+39 */
    uint64_t global_offset_x;   /* +40 */
    uint64_t global_offset_y;   /* +48 */
    uint64_t global_offset_z;   /* +56 */
    uint16_t grid_dims;         /* +64 */
    uint8_t reserved1[54];      /* +66..+119 */
    uint32_t dynamic_lds_size;  /* +120, only with hidden_dynamic_lds_size */
    uint8_t reserved2[132];
};
static_assert(sizeof(AqlHiddenKernargs) == 256, "COv5 hidden kernarg block size");
static_assert(offsetof(AqlHiddenKernargs, group_size_x) == 12, "group_size_x offset");
static_assert(offsetof(AqlHiddenKernargs, remainder_x) == 18, "remainder_x offset");
static_assert(offsetof(AqlHiddenKernargs, global_offset_x) == 40, "global_offset_x offset");
static_assert(offsetof(AqlHiddenKernargs, dynamic_lds_size) == 120);
static_assert(offsetof(AqlHiddenKernargs, grid_dims) == 64, "grid_dims offset");

inline void fill_aql_hidden_kernargs(AqlHiddenKernargs &h, uint32_t blocks_x, uint32_t blocks_y,
                                     uint32_t blocks_z, uint16_t wg_x, uint16_t wg_y,
                                     uint16_t wg_z, uint16_t dims) {
    std::memset(&h, 0, sizeof(h));
    h.block_count_x = blocks_x;
    h.block_count_y = blocks_y;
    h.block_count_z = blocks_z;
    h.group_size_x = wg_x;
    h.group_size_y = wg_y;
    h.group_size_z = wg_z;
    h.grid_dims = dims;
}

inline constexpr uint16_t make_aql_header(hsa_packet_type_t type, bool barrier,
                                          hsa_fence_scope_t acq, hsa_fence_scope_t rel) {
    return static_cast<uint16_t>(
        (static_cast<uint16_t>(type) << HSA_PACKET_HEADER_TYPE) |
        (static_cast<uint16_t>(barrier ? 1u : 0u) << HSA_PACKET_HEADER_BARRIER) |
        (static_cast<uint16_t>(acq) << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
        (static_cast<uint16_t>(rel) << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
}

inline constexpr uint32_t make_aql_dispatch_header32(uint16_t header, uint16_t dims) {
    const uint16_t setup = static_cast<uint16_t>((dims & 0x3u)
                                                 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
    return static_cast<uint32_t>(header) | (static_cast<uint32_t>(setup) << 16);
}

inline constexpr uint32_t make_aql_vendor_header32(uint16_t header,
                                                   hsa_amd_packet_type_t amd_format) {
    return static_cast<uint32_t>(header) | (static_cast<uint32_t>(amd_format) << 16);
}

inline constexpr bool is_power_of_two_u32(uint32_t v) {
    return v != 0u && (v & (v - 1u)) == 0u;
}

/* Thin function table over stock ROCm 7.2 libhsa-runtime64 symbols so the
 * exact production queue/packet/signaling logic is testable on CPU without a GPU. */
struct HsaOps {
    hsa_status_t (*init)() = nullptr;
    hsa_status_t (*shut_down)() = nullptr;
    hsa_status_t (*iterate_agents)(hsa_status_t (*callback)(hsa_agent_t, void *),
                                   void *data) = nullptr;
    hsa_status_t (*agent_get_info)(hsa_agent_t agent, hsa_agent_info_t attribute,
                                   void *value) = nullptr;
    hsa_status_t (*queue_create)(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                                 void (*callback)(hsa_status_t, hsa_queue_t *, void *), void *data,
                                 uint32_t private_segment_size, uint32_t group_segment_size,
                                 hsa_queue_t **queue) = nullptr;
    hsa_status_t (*queue_destroy)(hsa_queue_t *queue) = nullptr;
    hsa_status_t (*queue_inactivate)(hsa_queue_t *queue) = nullptr;
    uint64_t (*queue_load_read_index_scacquire)(const hsa_queue_t *queue) = nullptr;
    uint64_t (*queue_load_write_index_relaxed)(const hsa_queue_t *queue) = nullptr;
    uint64_t (*queue_add_write_index_screlease)(const hsa_queue_t *queue, uint64_t value) = nullptr;
    hsa_status_t (*amd_queue_set_priority)(hsa_queue_t *queue,
                                           hsa_amd_queue_priority_t priority) = nullptr;
    hsa_status_t (*amd_signal_create)(hsa_signal_value_t initial_value, uint32_t num_consumers,
                                      const hsa_agent_t *consumers, uint64_t attributes,
                                      hsa_signal_t *signal) = nullptr;
    hsa_status_t (*signal_destroy)(hsa_signal_t signal) = nullptr;
    void (*signal_store_screlease)(hsa_signal_t signal, hsa_signal_value_t value) = nullptr;
    hsa_signal_value_t (*signal_load_scacquire)(hsa_signal_t signal) = nullptr;
    hsa_signal_value_t (*signal_wait_scacquire)(hsa_signal_t signal,
                                                hsa_signal_condition_t condition,
                                                hsa_signal_value_t compare_value,
                                                uint64_t timeout_hint,
                                                hsa_wait_state_t wait_state_hint) = nullptr;
    hsa_status_t (*amd_signal_value_pointer)(hsa_signal_t signal,
                                             volatile hsa_signal_value_t **value_ptr) = nullptr;
    hsa_status_t (*amd_agent_iterate_memory_pools)(
        hsa_agent_t agent, hsa_status_t (*callback)(hsa_amd_memory_pool_t, void *),
        void *data) = nullptr;
    hsa_status_t (*amd_memory_pool_get_info)(hsa_amd_memory_pool_t memory_pool,
                                             hsa_amd_memory_pool_info_t attribute,
                                             void *value) = nullptr;
    hsa_status_t (*amd_memory_pool_allocate)(hsa_amd_memory_pool_t memory_pool, size_t size,
                                             uint32_t flags, void **ptr) = nullptr;
    hsa_status_t (*amd_memory_pool_free)(void *ptr) = nullptr;
    hsa_status_t (*amd_agents_allow_access)(uint32_t num_agents, const hsa_agent_t *agents,
                                            const uint32_t *flags, const void *ptr) = nullptr;
    hsa_status_t (*system_get_major_extension_table)(uint16_t extension, uint16_t version_major,
                                                     size_t table_length, void *table) = nullptr;
    hsa_status_t (*executable_get_symbol_by_name)(hsa_executable_t executable,
                                                  const char *symbol_name,
                                                  const hsa_agent_t *agent,
                                                  hsa_executable_symbol_t *symbol) = nullptr;
    hsa_status_t (*executable_symbol_get_info)(hsa_executable_symbol_t executable_symbol,
                                               hsa_executable_symbol_info_t attribute,
                                               void *value) = nullptr;
};

inline const HsaOps &default_hsa_ops() {
    static const HsaOps kOps{
        hsa_init,
        hsa_shut_down,
        hsa_iterate_agents,
        hsa_agent_get_info,
        hsa_queue_create,
        hsa_queue_destroy,
        hsa_queue_inactivate,
        hsa_queue_load_read_index_scacquire,
        hsa_queue_load_write_index_relaxed,
        hsa_queue_add_write_index_screlease,
        hsa_amd_queue_set_priority,
        hsa_amd_signal_create,
        hsa_signal_destroy,
        hsa_signal_store_screlease,
        hsa_signal_load_scacquire,
        hsa_signal_wait_scacquire,
        hsa_amd_signal_value_pointer,
        hsa_amd_agent_iterate_memory_pools,
        hsa_amd_memory_pool_get_info,
        hsa_amd_memory_pool_allocate,
        hsa_amd_memory_pool_free,
        hsa_amd_agents_allow_access,
        hsa_system_get_major_extension_table,
        hsa_executable_get_symbol_by_name,
        hsa_executable_symbol_get_info,
    };
    return kOps;
}

struct AqlAgentSelector {
    uint32_t pci_domain = 0;
    uint32_t pci_bus = 0;
    uint32_t pci_device = 0;
    bool has_pci = false;
    bool has_uuid = false;
    char uuid[24]{};
};

struct AqlKernelInfo {
    uint64_t kernel_object = 0;
    uint32_t kernarg_size = 0;
    uint32_t kernarg_align = 0;
    uint32_t group_size = 0;
    uint32_t private_size = 0;
    bool hidden_dynamic_lds = false;
};

struct AqlSignal {
    hsa_signal_t handle{0};
    volatile hsa_signal_value_t *value_ptr = nullptr;
    bool valid() const { return handle.handle != 0; }
};

/* Pre-baked 64-byte AQL packet plus its atomic release header word. */
struct alignas(64) AqlPacketTemplate {
    union {
        hsa_kernel_dispatch_packet_t dispatch;
        hsa_amd_barrier_value_packet_t barrier_value;
        hsa_barrier_and_packet_t barrier_and;
        uint32_t words[16];
    };
    uint32_t publish_header32 = 0;

    AqlPacketTemplate() { std::memset(words, 0, sizeof(words)); }
};

struct AqlBatch {
    std::vector<AqlPacketTemplate> packets;
    size_t kernarg_offset = 0;
    size_t kernarg_used = 0;
    size_t kernarg_capacity = 0;
    uint8_t *kernarg_base = nullptr;
    bool finalized = false;
    bool in_flight = false;

    bool clear();
    bool ready() const { return finalized && !packets.empty(); }

    /* Reserve a 64-byte-aligned kernarg slot inside this batch's coherent slice. */
    void *alloc_kernarg(size_t bytes, size_t *out_offset = nullptr);
    bool patch_kernarg(size_t offset, const void *data, size_t bytes);

    bool add_kernel(const AqlKernelInfo &kernel, uint32_t blocks_x, uint32_t blocks_y,
                    uint32_t blocks_z, uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
                    uint32_t dynamic_lds, const void *explicit_args, size_t explicit_bytes,
                    bool barrier, hsa_fence_scope_t acq, hsa_fence_scope_t rel,
                    hsa_signal_t completion = {0}, size_t *out_kernarg_offset = nullptr);

    bool add_barrier_value(hsa_signal_t signal, hsa_signal_value_t value,
                           hsa_signal_condition_t cond, hsa_signal_value_t mask, bool barrier,
                           hsa_fence_scope_t acq, hsa_fence_scope_t rel,
                           hsa_signal_t completion = {0});

    bool add_barrier_and(bool barrier, hsa_fence_scope_t acq, hsa_fence_scope_t rel,
                         hsa_signal_t completion = {0});
};

struct AqlQueue {
    const HsaOps *ops = nullptr;
    hsa_queue_t *handle = nullptr;
    hsa_amd_queue_priority_t priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    std::atomic<uint32_t> fault_status{HSA_STATUS_SUCCESS};
    std::atomic<bool> inactivated{false};
    std::atomic<uint64_t> active_wake_signal{0};
    std::atomic<std::atomic<bool> *> abort_target{nullptr};

    bool valid() const { return handle != nullptr && !inactivated.load(std::memory_order_acquire); }
    bool has_fault() const {
        return fault_status.load(std::memory_order_acquire) != HSA_STATUS_SUCCESS;
    }

    hm_engine_status_t create(const HsaOps &ops_in, hsa_agent_t gpu_agent, uint32_t requested_size,
                              hsa_amd_queue_priority_t prio);
    void inactivate();
    void destroy();

    hm_engine_status_t submit_batch(std::span<const AqlPacketTemplate> packets, uint32_t timeout_ms,
                                    const std::atomic<bool> *abort);

    static void error_callback(hsa_status_t status, hsa_queue_t *source, void *data);
};

class AqlContext {
public:
    AqlContext() = default;
    ~AqlContext() { shutdown(); }
    AqlContext(const AqlContext &) = delete;
    AqlContext &operator=(const AqlContext &) = delete;

    hm_engine_status_t init(const AqlAgentSelector &selector, const HsaOps &ops = default_hsa_ops(),
                            uint32_t queue_size = kAqlDefaultQueueSize,
                            size_t kernarg_bytes = kAqlDefaultKernargBytes,
                            bool create_side_queue = true);
    void shutdown();
    /* Inactivate and destroy the persistent queues. Must run before releasing
     * signals, slots, or kernarg arenas that queued packets may still reference. */
    void destroy_queues();

    bool initialized() const { return initialized_; }
    const HsaOps &ops() const { return *ops_; }
    hsa_agent_t gpu_agent() const { return gpu_agent_; }
    hsa_agent_t cpu_agent() const { return cpu_agent_; }
    AqlQueue &main_queue() { return q_main_; }
    AqlQueue &side_queue() { return q_side_; }
    bool has_side_queue() const { return q_side_.handle != nullptr; }
    bool has_fault() const { return q_main_.has_fault() || q_side_.has_fault(); }

    hm_engine_status_t create_signal(hsa_signal_value_t initial, bool gpu_only,
                                     bool need_value_ptr, AqlSignal &out);
    void destroy_signal(AqlSignal &sig);
    void signal_store_release(const AqlSignal &sig, hsa_signal_value_t value) const;
    hsa_signal_value_t signal_load_acquire(const AqlSignal &sig) const;
    bool signal_wait_bounded(const AqlSignal &sig, hsa_signal_condition_t cond,
                             hsa_signal_value_t compare, uint32_t timeout_ms,
                             const std::atomic<bool> *abort,
                             hsa_signal_value_t *observed_out = nullptr) const;

    hm_engine_status_t alloc_coherent(size_t bytes, void **out_ptr);
    void free_coherent(void *ptr);

    /* Slice the persistent coherent kernarg arena into non-overlapping batches. */
    bool bind_batch_arena(AqlBatch &batch, size_t offset, size_t capacity) const;

    hm_engine_status_t resolve_kernel(const char *kd_symbol, AqlKernelInfo &out) const;

private:
    const HsaOps *ops_ = nullptr;
    bool hsa_started_ = false;
    bool initialized_ = false;
    hsa_agent_t gpu_agent_{0};
    hsa_agent_t cpu_agent_{0};
    hsa_amd_memory_pool_t kernarg_pool_{0};
    uint8_t *kernarg_arena_ = nullptr;
    size_t kernarg_arena_bytes_ = 0;
    AqlQueue q_main_;
    AqlQueue q_side_;
};

} // namespace hmrt

#endif // HM_RUNTIME_AQL_QUEUE_HPP
