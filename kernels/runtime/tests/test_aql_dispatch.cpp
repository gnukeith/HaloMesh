#include "runtime_internal.hpp"
#include "halomesh_kernels.h"
#include <hip/hip_runtime.h>
#include <string>
#include <cstdio>
#include <cstdlib>

using namespace hmrt;

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static void test_recording();
static void test_decode();
int main() {
    alignas(64) uint8_t arena[1024]{};
    AqlBatch b;
    b.kernarg_capacity = sizeof(arena);
    b.kernarg_base = arena;
    AqlKernelInfo info{77, 336, 16, 128, 0, true};
    uint8_t args[80]{};
    REQUIRE(b.add_kernel(info, 3, 6, 1, 1024, 1, 1, 4096, args, sizeof(args), true,
                         HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT));
    auto &p = b.packets.front().dispatch;
    REQUIRE(p.grid_size_x == 3072 && p.grid_size_y == 6 && p.group_segment_size == 4224);
    uint32_t lds;
    std::memcpy(&lds, arena + 80 + 120, sizeof(lds));
    REQUIRE(lds == 4096);
    REQUIRE(b.clear());
    REQUIRE(!b.alloc_kernarg(SIZE_MAX));
    REQUIRE(!b.alloc_kernarg(sizeof(arena) + 1));
    REQUIRE(!b.kernarg_used);
    auto invalid = [&](unsigned grid, unsigned lds) {
        return !b.add_kernel(info, grid, 1, 1, 1024, 1, 1, lds, args, sizeof(args), true,
                             HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT);
    };
    REQUIRE(invalid(UINT32_MAX, 0) && invalid(1, 65536));
    info.kernarg_align = 128;
    REQUIRE(invalid(1, 0));
    info.kernarg_align = 16;
    info.private_size = 1;
    REQUIRE(invalid(1, 0) && b.packets.empty() && !b.kernarg_used);
    test_recording();
    test_decode();
    std::puts("AQL packet checks passed");
}

// Only mock the public HIP/HSA boundary. No runtime initialization or device.
namespace {
constexpr char embed[] = "_ZN4hmrt3ops12_GLOBAL__N_17k_embedEPKt7hm_zip3jjPKjPtjjj";
constexpr char copy[] = "hm_aql_copy_words";
constexpr char moe[] = "_ZN12_GLOBAL__N_112moe_fast_w13ILb0ELb1E6hm_moeEEvT1_Pj";
unsigned eager, loads;
bool ambiguous, wrong_size;
hsa_queue_t queue{};
alignas(64) unsigned char ring[512 * 64];

HsaOps fake_ops() {
    HsaOps ops{};
    ops.init = ops.shut_down = [] { return HSA_STATUS_SUCCESS; };
    ops.iterate_agents = [](auto cb, void *p) { return cb(hsa_agent_t{1}, p); };
    ops.agent_get_info = [](hsa_agent_t, hsa_agent_info_t key, void *p) {
        switch (unsigned(key)) {
        case HSA_AGENT_INFO_DEVICE: *static_cast<hsa_device_type_t *>(p) = HSA_DEVICE_TYPE_GPU; break;
        case HSA_AGENT_INFO_FEATURE: *static_cast<unsigned *>(p) = HSA_AGENT_FEATURE_KERNEL_DISPATCH; break;
        case HSA_AMD_AGENT_INFO_DOMAIN:
        case HSA_AMD_AGENT_INFO_BDFID: *static_cast<unsigned *>(p) = 0; break;
        case HSA_AMD_AGENT_INFO_NEAREST_CPU: *static_cast<hsa_agent_t *>(p) = {2}; break;
        case HSA_AGENT_INFO_QUEUE_MIN_SIZE:
        case HSA_AGENT_INFO_QUEUE_MAX_SIZE: *static_cast<unsigned *>(p) = 512; break;
        case HSA_AGENT_INFO_QUEUE_TYPE: *static_cast<unsigned *>(p) = HSA_QUEUE_TYPE_SINGLE; break;
        default: return HSA_STATUS_ERROR;
        }
        return HSA_STATUS_SUCCESS;
    };
    ops.queue_create = [](hsa_agent_t, unsigned n, unsigned, auto, void *, unsigned, unsigned,
                          hsa_queue_t **out) {
        queue.size = n;
        queue.base_address = ring;
        queue.doorbell_signal = {1};
        *out = &queue;
        return HSA_STATUS_SUCCESS;
    };
    ops.queue_destroy = ops.queue_inactivate = [](hsa_queue_t *) { return HSA_STATUS_SUCCESS; };
    ops.amd_agent_iterate_memory_pools = [](hsa_agent_t, auto cb, void *p) {
        return cb(hsa_amd_memory_pool_t{1}, p);
    };
    ops.amd_memory_pool_get_info = [](auto, hsa_amd_memory_pool_info_t key, void *p) {
        if (key == HSA_AMD_MEMORY_POOL_INFO_SEGMENT)
            *static_cast<hsa_amd_segment_t *>(p) = HSA_AMD_SEGMENT_GLOBAL;
        else if (key == HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED)
            *static_cast<bool *>(p) = true;
        else *static_cast<unsigned *>(p) = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED |
                                           HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT;
        return HSA_STATUS_SUCCESS;
    };
    ops.amd_memory_pool_allocate = [](auto, size_t bytes, unsigned, void **out) {
        *out = std::aligned_alloc(64, bytes);
        return *out ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
    };
    ops.amd_memory_pool_free = [](void *p) { std::free(p); return HSA_STATUS_SUCCESS; };
    ops.amd_agents_allow_access = [](auto, auto, auto, auto) { return HSA_STATUS_SUCCESS; };
    ops.amd_signal_create = [](auto, auto, auto, auto, auto) { return HSA_STATUS_ERROR; };
    ops.signal_destroy = [](auto) { return HSA_STATUS_ERROR; };
    ops.signal_store_screlease = [](auto, auto) {};
    ops.signal_load_scacquire = [](auto) { return hsa_signal_value_t{-1}; };
    ops.signal_wait_scacquire = [](auto, auto, auto, auto, auto) { return hsa_signal_value_t{-1}; };
    ops.system_get_major_extension_table = [](auto ext, auto, size_t len, void *out) {
        REQUIRE(ext == HSA_EXTENSION_AMD_LOADER && len == sizeof(hsa_ven_amd_loader_1_03_pfn_t));
        auto *t = static_cast<hsa_ven_amd_loader_1_03_pfn_t *>(out);
        t->hsa_ven_amd_loader_iterate_executables = [](auto cb, void *p) {
            auto st = cb(hsa_executable_t{1}, p);
            return ambiguous && st == HSA_STATUS_SUCCESS ? cb(hsa_executable_t{2}, p) : st;
        };
        return HSA_STATUS_SUCCESS;
    };
    ops.executable_get_symbol_by_name = [](auto, const char *name, auto agent, auto sym) {
        REQUIRE(agent->handle == 1);
        if (name == std::string(embed) + ".kd") sym->handle = 1;
        else if (name == std::string(copy) + ".kd") sym->handle = 2;
        else if (name == std::string(moe) + ".kd") sym->handle = 3;
        else return HSA_STATUS_ERROR_INVALID_SYMBOL_NAME;
        return HSA_STATUS_SUCCESS;
    };
    ops.executable_symbol_get_info = [](hsa_executable_symbol_t sym, auto key, void *out) {
        auto *u = static_cast<uint32_t *>(out);
        switch (key) {
        case HSA_EXECUTABLE_SYMBOL_INFO_TYPE: *static_cast<hsa_symbol_kind_t *>(out) = HSA_SYMBOL_KIND_KERNEL; break;
        case HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT: *static_cast<uint64_t *>(out) = sym.handle; break;
        case HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_ALIGNMENT: *u = 16; break;
        case HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE:
            *u = wrong_size ? 8 : sym.handle == 1 ? 344 : sym.handle == 2 ? 288 : 336;
            break;
        case HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE: *u = sym.handle == 3 ? 128 : 0; break;
        case HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE: *u = 0; break;
        default: return HSA_STATUS_ERROR;
        }
        return HSA_STATUS_SUCCESS;
    };
    return ops;
}

template<class T>
T read_arg(const AqlPacketTemplate &p, size_t off) {
    T val;
    std::memcpy(&val, static_cast<const uint8_t *>(p.dispatch.kernarg_address) + off, sizeof(val));
    return val;
}
} // namespace

const void *hmrt::ops::aql_copy_stub() { return copy; }
extern "C" {
hipError_t hipFuncGetAttributes(hipFuncAttributes *, const void *) { ++loads; return hipSuccess; }
const char *hipKernelNameRefByPtr(const void *stub, hipStream_t) { return static_cast<const char *>(stub); }
hipError_t __real_hipLaunchKernel(const void *, dim3, dim3, void **, size_t, hipStream_t) {
    ++eager;
    return hipSuccess;
}
hipError_t __real_hipMemcpyAsync(void *, const void *, size_t, hipMemcpyKind, hipStream_t) {
    ++eager;
    return hipSuccess;
}
hipError_t __real_hipMemsetAsync(void *, int, size_t, hipStream_t) { ++eager; return hipSuccess; }
hipError_t __real_hipLaunchCooperativeKernel(const void *, dim3, dim3, void **, unsigned, hipStream_t) {
    ++eager;
    return hipSuccess;
}
decltype(__real_hipLaunchKernel) __wrap_hipLaunchKernel;
decltype(__real_hipMemcpyAsync) __wrap_hipMemcpyAsync;
decltype(__real_hipMemsetAsync) __wrap_hipMemsetAsync;
decltype(__real_hipLaunchCooperativeKernel) __wrap_hipLaunchCooperativeKernel;
}

static void test_recording() {
    auto api = fake_ops();
    AqlContext ctx;
    AqlAgentSelector sel;
    sel.has_pci = true;
    REQUIRE(ctx.init(sel, api, 512, 2048, false) == HM_ENGINE_OK);
    AqlBatch batch;
    REQUIRE(ctx.bind_batch_arena(batch, 0, 2048));
    AqlDispatch cache;
    cache.reserve();
    alignas(16) uint32_t data[16]{};
    auto stream = reinterpret_cast<hipStream_t>(data);
    const uint16_t *w = nullptr;
    hm_zip3 packed{};
    packed.first = 113;
    uint32_t cols = 5120, vocab = 11, offset = 3, stride = 5120, token = 9;
    auto *tokens = data;
    auto *out = data + 4;
    void *args[] = {&w, &packed, &cols, &vocab, &tokens, &out, &offset, &stride, &token};
    auto launch = [&] { return __wrap_hipLaunchKernel(embed, 7, 256, args, 0, stream); };
    REQUIRE(launch() == hipSuccess && eager == 1);
    for (int i : {0, 1}) {
        ambiguous = i == 0;
        wrong_size = i == 1;
        AqlRecording r(ctx, cache, batch, stream);
        REQUIRE(launch() != hipSuccess && r.status == HM_ENGINE_E_LOAD);
        REQUIRE(batch.packets.empty() && cache.entries.empty());
    }
    ambiguous = wrong_size = false;
    {
        AqlRecording r(ctx, cache, batch, stream);
        REQUIRE(__wrap_hipMemsetAsync(out, 0, 32, stream) == hipSuccess);
        REQUIRE(launch() == hipSuccess);
        token = 1;
        packed.first = 0;
        REQUIRE(launch() == hipSuccess);
        REQUIRE(__wrap_hipMemcpyAsync(out, tokens, 16, hipMemcpyDeviceToDevice, stream) == hipSuccess);
        hm_moe p{};
        p.k = 5120;
        void *fields[] = {&p, &tokens};
        REQUIRE(__wrap_hipLaunchKernel(moe, dim3(24,6), 1024, fields, 4096, stream) == hipSuccess);
        REQUIRE(r.status == HM_ENGINE_OK && batch.packets.size() == 5 && loads == 5);
        REQUIRE(__wrap_hipLaunchCooperativeKernel(moe, 1, 1, fields, 0, stream) != hipSuccess);
        REQUIRE(launch() != hipSuccess && r.status == HM_ENGINE_E_PROTOCOL && batch.packets.size() == 5);
    }
    const auto &pk = batch.packets;
    REQUIRE(read_arg<void *>(pk[0], 8) == nullptr && read_arg<unsigned>(pk[0], 16) == 8);
    REQUIRE(read_arg<void *>(pk[3], 8) == data && read_arg<unsigned>(pk[3], 16) == 4);
    REQUIRE(pk[1].dispatch.kernel_object == 1 && pk[1].dispatch.grid_size_x == 7*256);
    REQUIRE(read_arg<hm_zip3>(pk[1], 8).first == 113 && read_arg<unsigned>(pk[1], 48) == 5120);
    REQUIRE(read_arg<unsigned>(pk[1], 80) == 9 && read_arg<unsigned>(pk[2], 80) == 1);
    REQUIRE(read_arg<unsigned>(pk[1], 84) == 0 && read_arg<unsigned>(pk[1], 88) == 7);
    REQUIRE(read_arg<unsigned>(pk[4], 200) == 4096 && pk[4].dispatch.group_segment_size == 4224);
    REQUIRE(pk[4].dispatch.setup == 2 && pk[4].dispatch.grid_size_y == 6);
    REQUIRE(eager == 1 && launch() == hipSuccess && eager == 2);
    batch.in_flight = true;
    {
        AqlRecording r(ctx, cache, batch, stream);
        REQUIRE(launch() != hipSuccess && !batch.clear());
    }
    batch.in_flight = false;
    REQUIRE(batch.clear());
    {
        AqlRecording r(ctx, cache, batch, stream);
        REQUIRE(__wrap_hipLaunchKernel("unknown", 1, 1, args, 0, stream) != hipSuccess);
        REQUIRE(r.status == HM_ENGINE_E_LOAD && batch.packets.empty());
    }
    {
        AqlRecording r(ctx, cache, batch, stream);
        REQUIRE(__wrap_hipMemcpyAsync(out, tokens, 16, hipMemcpyHostToDevice, stream) != hipSuccess);
        REQUIRE(r.status == HM_ENGINE_E_PROTOCOL);
    }
    {
        AqlRecording r(ctx, cache, batch, stream);
        REQUIRE(__wrap_hipLaunchKernel(embed, 1, 256, args, 0, nullptr) != hipSuccess);
        REQUIRE(batch.packets.empty() && r.status == HM_ENGINE_E_PROTOCOL);
    }
    REQUIRE(eager == 2);
}

extern "C" hipError_t hipHostFree(void *) { std::abort(); }
void hmrt::report_cleanup(int) { std::abort(); }

static void test_decode() {
    auto api = fake_ops();
    auto engine = std::make_unique<Engine>();
    auto &e = *engine;
    e.cp = std::make_unique<CpProgram>();
    auto &cp = *e.cp;
    cp.aql = std::make_unique<AqlContext>();
    AqlAgentSelector sel;
    sel.has_pci = true;
    REQUIRE(cp.aql->init(sel, api, 512, kAqlDefaultKernargBytes, false) == HM_ENGINE_OK);
    auto &b = cp.dynamic_batch;
    REQUIRE(cp.aql->bind_batch_arena(b, 0, kAqlDefaultKernargBytes));
    cp.dispatch.reserve();
    cp.inputs_ready.handle = {91};
    cp.step_done_sig.handle = {92};
    cp.cp_transfer_kernel = {11, 304, 16, 0, 0};
    cp.dequant_engram_kernel = {12, 304, 16, 0, 0};
    CpBuffers slots[kCpOps]{};
    uint64_t signals[kCpOps]{};
    cp.slots = slots;
    for (unsigned i = 0; i < kCpOps; ++i) {
        cp.calls[i].done = signals + i;
        cp.acquired_sigs[i].handle = {100 + i};
        cp.ready_sigs[i].handle = {200 + i};
        cp.done_sigs[i].handle = {300 + i};
    }
    alignas(16) uint16_t data[16]{};
    auto stream = reinterpret_cast<hipStream_t>(data);
    for (unsigned n : {1u, 6u, 7u, 8u, 12u, 16u, 32u}) {
        REQUIRE(cp.record_decode(stream, n, [] { return HM_ENGINE_OK; }) == HM_ENGINE_E_PROTOCOL);
        REQUIRE(!b.ready() && !cp.capturing && b.packets.empty());
        REQUIRE(cp.record_decode(stream, n, [&] {
            (void)__wrap_hipMemsetAsync(data, 1, sizeof(data), stream);
            return HM_ENGINE_OK;
        }) == HM_ENGINE_E_PROTOCOL);
        REQUIRE(!b.ready() && !cp.capturing && b.packets.empty());
        REQUIRE(cp.record_decode(stream, n, [&] {
            REQUIRE(__wrap_hipMemsetAsync(data, 0, sizeof(data), stream) == hipSuccess);
            auto reduce = [&](unsigned width, bool fp32) {
                REQUIRE(cp.reduce(e, data, data, n * width, fp32) == HM_ENGINE_OK);
            };
            reduce(kHidden, false);
            for (int l = 0; l < 40; ++l) {
                if (l == 1 || l == 14) {
                    unsigned layer = l == 1 ? 0 : 1;
                    const uint64_t *guard = nullptr;
                    REQUIRE(cp.wait_engram(e, layer, &guard) == HM_ENGINE_OK && guard);
                    REQUIRE(cp.enqueue_dequant_engram(e, reinterpret_cast<uint8_t *>(data),
                            data, n, nullptr, layer, guard) == HM_ENGINE_OK);
                    reduce(25600, true);
                }
                reduce(kHidden, false);
                reduce(kHidden, true);
            }
            return HM_ENGINE_OK;
        }) == HM_ENGINE_OK);
        REQUIRE(!cp.capturing && b.ready() && b.packets.size() == 339);
        REQUIRE(b.packets[0].barrier_value.signal.handle == 91);
        REQUIRE(b.packets[1].dispatch.kernel_object == 2);
        REQUIRE(b.packets[2].barrier_value.signal.handle == 100);
        REQUIRE(b.packets[3].dispatch.completion_signal.handle == 200);
        REQUIRE(read_arg<uint32_t>(b.packets[3], 32) == n * 640);
        REQUIRE(b.packets[4].barrier_value.signal.handle == 300);
        REQUIRE(b.packets.back().barrier_and.completion_signal.handle == 92);
        REQUIRE(b.kernarg_used == 169 * 320);
    }
    std::puts("7 shapes, 85 CP operations each, 339 packets per synthetic schedule");
}
