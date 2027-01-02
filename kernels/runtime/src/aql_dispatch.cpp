#include "aql_dispatch.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <string_view>

namespace hmrt {
namespace {

struct Field {
    uint16_t offset, size;
};
struct Layout {
    std::string_view name;
    const char *symbol;
    uint32_t bytes, group, max_threads;
    bool dynamic_lds;
    size_t first, count;
};
#include "aql_layouts.inc"

thread_local AqlRecording *recording;

hipError_t fail(hm_engine_status_t status) {
    if (recording->status == HM_ENGINE_OK) recording->status = status;
    return hipErrorInvalidValue;
}

const AqlDispatch::Entry *resolve(AqlRecording &r, const void *stub, hipStream_t stream) {
    auto &cache = r.dispatch.entries;
    for (const auto &entry : cache)
        if (entry.stub == stub) return &entry;
    hipFuncAttributes attr{};
    // Materialize lazily loaded code objects before enumerating HSA executables.
    if (!stub || hipFuncGetAttributes(&attr, stub) != hipSuccess) return nullptr;
    const char *name = hipKernelNameRefByPtr(stub, stream);
    if (!name) return nullptr;
    auto *layout = std::lower_bound(std::begin(layouts), std::end(layouts), std::string_view(name),
        [](const Layout &l, std::string_view n) { return l.name < n; });
    if (layout == std::end(layouts) || layout->name != name || cache.size() == cache.capacity())
        return nullptr;
    AqlKernelInfo kernel{};
    if (r.context.resolve_kernel(layout->symbol, kernel) != HM_ENGINE_OK ||
        (kernel.kernarg_size != layout->bytes && kernel.kernarg_size != ((layout->bytes + 15u) & ~15u)) ||
        kernel.group_size != layout->group || kernel.private_size) return nullptr;
    // ROCr may round the allocation to 16 bytes. The note gives the ABI size,
    // and the arena always rounds the actual allocation up to 64 bytes.
    kernel.kernarg_size = layout->bytes;
    kernel.hidden_dynamic_lds = layout->dynamic_lds;
    cache.push_back({stub, size_t(layout - layouts), kernel});
    return &cache.back();
}

hipError_t record(const void *stub, dim3 grid, dim3 block, void **args, size_t lds, hipStream_t stream) {
    auto &r = *recording;
    if (r.status != HM_ENGINE_OK || r.stream != stream || !args || lds > 65536 ||
        block.x > 1024 || block.y > 1024 || block.z > 1024) return fail(HM_ENGINE_E_PROTOCOL);
    const auto *entry = resolve(r, stub, stream);
    if (!entry) return fail(HM_ENGINE_E_LOAD);
    const auto &l = layouts[entry->layout];
    if (block.x * block.y * block.z > l.max_threads) return fail(HM_ENGINE_E_INVALID);
    const auto &last = fields[l.first + l.count - 1];
    const size_t bytes = last.offset + last.size;
    // The compiler's argument pointer array and by-value temporaries expire
    // on return from hipLaunchKernel. Copy each field, never inter-field padding.
    constexpr auto max_bytes = [] {
        unsigned n = 0;
        for (auto f : fields) n = std::max(n, unsigned(f.offset + f.size));
        return n;
    }();
    std::array<uint8_t, max_bytes> packed;
    std::memset(packed.data(), 0, bytes);
    for (size_t i = 0; i < l.count; ++i) {
        if (!args[i]) return fail(HM_ENGINE_E_INVALID);
        auto f = fields[l.first + i];
        std::memcpy(packed.data() + f.offset, args[i], f.size);
    }
    if (!r.batch.add_kernel(entry->kernel, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                            lds, packed.data(), bytes, true, HSA_FENCE_SCOPE_AGENT,
                            HSA_FENCE_SCOPE_AGENT)) return fail(HM_ENGINE_E_HIP);
    return hipSuccess;
}

} // namespace

void AqlDispatch::reserve() { entries.reserve(std::size(layouts)); }

AqlRecording::AqlRecording(AqlContext &ctx, AqlDispatch &cache, AqlBatch &b, void *s)
    : context(ctx), dispatch(cache), batch(b), stream(s) {
    if (recording) {
        status = recording->status = HM_ENGINE_E_PROTOCOL;
        return;
    }
    recording = this;
}

AqlRecording::~AqlRecording() {
    if (recording == this) recording = nullptr;
}

// GNU ld --wrap applies to references from this runtime and its static
// kernel archive only. Outside a recording the HIP entry points are unchanged.
extern "C" {
decltype(hipLaunchKernel) __real_hipLaunchKernel;
hipError_t __wrap_hipLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                  size_t lds, hipStream_t stream) {
    if (!recording) return __real_hipLaunchKernel(fn, grid, block, args, lds, stream);
    try {
        return record(fn, grid, block, args, lds, stream);
    } catch (...) {
        return fail(HM_ENGINE_E_CAPACITY);
    }
}

static hipError_t copy_words(void *dst, const void *src, size_t bytes, hipStream_t stream) {
    if (!dst || !bytes || bytes > UINT32_MAX ||
        ((uintptr_t(dst) | uintptr_t(src) | bytes) & 3u)) return fail(HM_ENGINE_E_INVALID);
    uint32_t words = bytes / 4;
    void *args[] = {&dst, &src, &words};
    return __wrap_hipLaunchKernel(ops::aql_copy_stub(), (words + 255) / 256, 256, args, 0, stream);
}

hipError_t __real_hipMemsetAsync(void *, int, size_t, hipStream_t);
hipError_t __wrap_hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t stream) {
    if (!recording) return __real_hipMemsetAsync(dst, value, bytes, stream);
    if (value) return fail(HM_ENGINE_E_PROTOCOL);
    return copy_words(dst, nullptr, bytes, stream);
}

hipError_t __real_hipMemcpyAsync(void *, const void *, size_t, hipMemcpyKind, hipStream_t);
hipError_t __wrap_hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind kind,
                                 hipStream_t stream) {
    if (!recording) return __real_hipMemcpyAsync(dst, src, bytes, kind, stream);
    if (!src || kind != hipMemcpyDeviceToDevice) return fail(HM_ENGINE_E_PROTOCOL);
    return copy_words(dst, src, bytes, stream);
}

hipError_t __real_hipLaunchCooperativeKernel(const void *, dim3, dim3, void **, unsigned, hipStream_t);
hipError_t __wrap_hipLaunchCooperativeKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                             unsigned lds, hipStream_t stream) {
    if (recording) return fail(HM_ENGINE_E_PROTOCOL);
    return __real_hipLaunchCooperativeKernel(fn, grid, block, args, lds, stream);
}
}
} // namespace hmrt
