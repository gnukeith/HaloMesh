#include "runtime.hpp"

#include <cerrno>
#include <cstring>
#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#ifdef HALOMESH_XDNA2_HAS_XRT
#include <xrt/detail/version-slim.h>
#include <xrt/experimental/xrt_version.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
static_assert(XRT_VERSION_CODE == XRT_VERSION(2, 25),
              "HaloMesh XDNA2 requires pinned XRT 2.25.00 headers");
#endif

namespace hm::audio::xdna2 {

namespace {

constexpr const char *kDefaultDevicePath = "/dev/accel/accel0";
constexpr uint64_t kPageSize = 4096ull;

int sys_open(const char *path, int flags, void *) { return ::open(path, flags); }
int sys_close(int fd, void *) { return ::close(fd); }
int sys_fstat(int fd, struct stat *st, void *) { return ::fstat(fd, st); }
int sys_ioctl(int fd, unsigned long req, void *arg, void *) { return ::ioctl(fd, req, arg); }
void *sys_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off, void *) {
    return ::mmap(addr, len, prot, flags, fd, off);
}
int sys_munmap(void *addr, size_t len, void *) { return ::munmap(addr, len); }

uint64_t align_page(uint64_t n) {
    if (n > UINT64_MAX - (kPageSize - 1ull)) return 0;
    return (n + kPageSize - 1ull) & ~(kPageSize - 1ull);
}

void scrub_memory(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    ::explicit_bzero(ptr, len);
}

} // namespace

KernelSyscallOps default_linux_syscall_ops() {
    KernelSyscallOps ops;
    ops.open_fn = sys_open;
    ops.close_fn = sys_close;
    ops.fstat_fn = sys_fstat;
    ops.ioctl_fn = sys_ioctl;
    ops.mmap_fn = sys_mmap;
    ops.munmap_fn = sys_munmap;
    ops.user = nullptr;
    return ops;
}

bool validate_bo_sync_args(uint64_t bo_size, uint32_t sync_dir, uint64_t offset, uint64_t size,
                           std::string &err) {
    if (sync_dir != HM_AUDIO_BO_SYNC_TO_DEVICE && sync_dir != HM_AUDIO_BO_SYNC_FROM_DEVICE) {
        err = "invalid bo_sync direction (expected TO_DEVICE=0 or FROM_DEVICE=1)";
        return false;
    }
    if (bo_size == 0) {
        err = "cannot sync zero-sized BO";
        return false;
    }
    if (size == 0) {
        err = "bo_sync size must be > 0 (CVE-2026-89978 / CVE-2026-139671 guard)";
        return false;
    }
    if (offset > bo_size || size > bo_size - offset) {
        err = "bo_sync range [offset=" + std::to_string(offset) + ", size=" + std::to_string(size) +
              "] exceeds BO size " + std::to_string(bo_size) +
              " (CVE-2026-89978 / CVE-2026-139671 guard)";
        return false;
    }
    return true;
}

AmdxdnaDevice::~AmdxdnaDevice() { close(); }

hm_audio_status_t AmdxdnaDevice::open(const char *device_path, const KernelSyscallOps &ops,
                                      std::string &err) {
    close();
    ops_ = ops;
    if (!ops_.open_fn || !ops_.close_fn || !ops_.fstat_fn || !ops_.ioctl_fn || !ops_.mmap_fn ||
        !ops_.munmap_fn) {
        err = "incomplete kernel syscall dispatch table";
        return HM_AUDIO_ERR_INVALID;
    }

    const std::string dev = (device_path && *device_path) ? device_path : kDefaultDevicePath;
    const int fd = ops_.open_fn(dev.c_str(), O_RDWR | O_CLOEXEC, ops_.user);
    if (fd < 0) {
        err = "XDNA 2 NPU unavailable: cannot open " + dev + " (" + std::strerror(errno) +
              "); refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }

    struct stat st {};
    if (ops_.fstat_fn(fd, &st, ops_.user) != 0 || !S_ISCHR(st.st_mode)) {
        ops_.close_fn(fd, ops_.user);
        err = "XDNA 2 NPU device " + dev + " is not a character device; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }

    // Query firmware version via DRM_IOCTL_AMDXDNA_GET_INFO.
    amdxdna_drm_query_firmware_version fw{};
    amdxdna_drm_get_info fw_info{};
    fw_info.param = DRM_AMDXDNA_QUERY_FIRMWARE_VERSION;
    fw_info.buffer_size = sizeof(fw);
    fw_info.buffer = reinterpret_cast<uint64_t>(&fw);
    if (ops_.ioctl_fn(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &fw_info, ops_.user) != 0) {
        ops_.close_fn(fd, ops_.user);
        err = "XDNA 2 NPU firmware query failed on " + dev + "; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (fw.major < kMinFirmwareMajor ||
        (fw.major == kMinFirmwareMajor && fw.minor < kMinFirmwareMinor)) {
        ops_.close_fn(fd, ops_.user);
        err = "XDNA 2 NPU firmware " + std::to_string(fw.major) + "." + std::to_string(fw.minor) +
              "." + std::to_string(fw.patch) + "." + std::to_string(fw.build) +
              " is older than required minimum 1.1.0.0; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }

    // Query AIE array metadata to confirm XDNA 2 / AIE2p geometry.
    amdxdna_drm_query_aie_metadata meta{};
    amdxdna_drm_get_info meta_info{};
    meta_info.param = DRM_AMDXDNA_QUERY_AIE_METADATA;
    meta_info.buffer_size = sizeof(meta);
    meta_info.buffer = reinterpret_cast<uint64_t>(&meta);
    if (ops_.ioctl_fn(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &meta_info, ops_.user) != 0) {
        ops_.close_fn(fd, ops_.user);
        err = "XDNA 2 NPU AIE metadata query failed on " + dev + "; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (meta.cols == 0 || meta.cols > 8 || meta.rows < 4) {
        ops_.close_fn(fd, ops_.user);
        err = "unexpected AIE array geometry (cols=" + std::to_string(meta.cols) +
              ", rows=" + std::to_string(meta.rows) + "); expected XDNA 2 AIE2p";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }

    fd_ = fd;
    info_.fw_major = fw.major;
    info_.fw_minor = fw.minor;
    info_.fw_patch = fw.patch;
    info_.fw_build = fw.build;
    info_.aie_cols = meta.cols;
    info_.aie_rows = meta.rows;
    info_.aie_ver_major = meta.version.major;
    info_.aie_ver_minor = meta.version.minor;
    active_cols_ = (meta.cols >= 2) ? 2u : 1u;
    power_mode_ = POWER_MODE_LOW;
    return HM_AUDIO_OK;
}

void AmdxdnaDevice::close() {
    if (fd_ < 0) return;
    std::vector<uint64_t> handles;
    handles.reserve(bos_.size());
    for (const auto &[h, _] : bos_) handles.push_back(h);
    std::string ignored;
    for (uint64_t h : handles) (void)bo_destroy(h, ignored);
    bos_.clear();
    total_bo_bytes_ = 0;
    ops_.close_fn(fd_, ops_.user);
    fd_ = -1;
    info_ = DeviceInfo{};
}

hm_audio_status_t AmdxdnaDevice::probe_health(uint32_t &fw_major, uint32_t &fw_minor,
                                              uint32_t &fatal_error_type, std::string &err) const {
    fw_major = 0;
    fw_minor = 0;
    fatal_error_type = 0;
    if (fd_ < 0) {
        err = "XDNA 2 NPU device is not open";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }

    amdxdna_drm_query_firmware_version fw{};
    amdxdna_drm_get_info fw_info{};
    fw_info.param = DRM_AMDXDNA_QUERY_FIRMWARE_VERSION;
    fw_info.buffer_size = sizeof(fw);
    fw_info.buffer = reinterpret_cast<uint64_t>(&fw);
    if (ops_.ioctl_fn(fd_, DRM_IOCTL_AMDXDNA_GET_INFO, &fw_info, ops_.user) != 0) {
        err = "probe_health firmware query failed";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    fw_major = fw.major;
    fw_minor = fw.minor;

    std::vector<amdxdna_drm_hwctx_entry> entries(64);
    amdxdna_drm_get_array arr{};
    arr.param = DRM_AMDXDNA_HW_CONTEXT_ALL;
    arr.element_size = sizeof(amdxdna_drm_hwctx_entry);
    arr.num_element = uint32_t(entries.size());
    arr.buffer = reinterpret_cast<uint64_t>(entries.data());
    if (ops_.ioctl_fn(fd_, DRM_IOCTL_AMDXDNA_GET_ARRAY, &arr, ops_.user) != 0) {
        err = "probe_health HW_CONTEXT_ALL query failed";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const uint32_t count = (arr.num_element <= entries.size()) ? arr.num_element : uint32_t(entries.size());
    for (uint32_t i = 0; i < count; ++i) {
        if (entries[i].fatal_error_type != 0u) {
            fatal_error_type = entries[i].fatal_error_type;
            err = "XDNA 2 hardware context fatal error detected (type=" +
                  std::to_string(fatal_error_type) + ", ctx=" +
                  std::to_string(entries[i].context_id) + ")";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
    }
    return HM_AUDIO_OK;
}

hm_audio_status_t AmdxdnaDevice::set_power_mode(uint32_t power_mode, uint32_t active_cols,
                                                const DramPacer &pacer, std::string &err) {
    if (fd_ < 0) {
        err = "XDNA 2 NPU device is not open";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (!pacer.validate_power_request(power_mode, active_cols, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    if (active_cols > info_.aie_cols) {
        err = "requested active_cols=" + std::to_string(active_cols) +
              " exceeds device columns=" + std::to_string(info_.aie_cols);
        return HM_AUDIO_ERR_INVALID;
    }

    amdxdna_drm_set_power_mode pm{};
    pm.power_mode = uint8_t(power_mode);
    amdxdna_drm_set_state st{};
    st.param = DRM_AMDXDNA_SET_POWER_MODE;
    st.buffer_size = sizeof(pm);
    st.buffer = reinterpret_cast<uint64_t>(&pm);
    if (ops_.ioctl_fn(fd_, DRM_IOCTL_AMDXDNA_SET_STATE, &st, ops_.user) != 0) {
        err = "DRM_IOCTL_AMDXDNA_SET_STATE(POWER_MODE) failed";
        return HM_AUDIO_ERR_BACKEND;
    }
    power_mode_ = power_mode;
    active_cols_ = active_cols;
    return HM_AUDIO_OK;
}

hm_audio_status_t AmdxdnaDevice::bo_create(uint64_t size, uint32_t kind, uint32_t flags,
                                           uint64_t &out_handle, void **out_map_ptr,
                                           std::string &err) {
    out_handle = 0;
    if (out_map_ptr) *out_map_ptr = nullptr;
    if (fd_ < 0) {
        err = "XDNA 2 NPU device is not open";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (size == 0 || size > kMaxSingleBoBytes) {
        err = "BO size out of allowed range (1 B .. 1 GiB)";
        return HM_AUDIO_ERR_INVALID;
    }
    if (kind > HM_AUDIO_BO_KIND_BYTES) {
        err = "invalid BO kind";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t aligned = align_page(size);
    if (aligned == 0 || aligned > kMaxTotalExternalBoBytes ||
        total_bo_bytes_ > kMaxTotalExternalBoBytes - aligned) {
        err = "external BO allocation exceeds pinned 2.5 GiB memory cap";
        return HM_AUDIO_ERR_INVALID;
    }

    amdxdna_drm_create_bo cbo{};
    cbo.size = aligned;
    cbo.type = AMDXDNA_BO_SHMEM;
    if (ops_.ioctl_fn(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &cbo, ops_.user) != 0 ||
        cbo.handle == AMDXDNA_INVALID_BO_HANDLE) {
        err = "DRM_IOCTL_AMDXDNA_CREATE_BO(AMDXDNA_BO_SHMEM) failed";
        return HM_AUDIO_ERR_BACKEND;
    }

    amdxdna_drm_get_bo_info info{};
    info.handle = cbo.handle;
    if (ops_.ioctl_fn(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info, ops_.user) != 0) {
        drm_gem_close gc{};
        gc.handle = cbo.handle;
        (void)ops_.ioctl_fn(fd_, DRM_IOCTL_GEM_CLOSE, &gc, ops_.user);
        err = "DRM_IOCTL_AMDXDNA_GET_BO_INFO failed";
        return HM_AUDIO_ERR_BACKEND;
    }

    void *mapped = nullptr;
    const bool want_map = (out_map_ptr != nullptr) || ((flags & HM_AUDIO_BO_HOST_MAP) != 0);
    if (want_map) {
        mapped = ops_.mmap_fn(nullptr, size_t(aligned), PROT_READ | PROT_WRITE, MAP_SHARED, fd_,
                              off_t(info.map_offset), ops_.user);
        if (mapped == MAP_FAILED || mapped == nullptr) {
            drm_gem_close gc{};
            gc.handle = cbo.handle;
            (void)ops_.ioctl_fn(fd_, DRM_IOCTL_GEM_CLOSE, &gc, ops_.user);
            err = "mmap failed for AMDXDNA_BO_SHMEM";
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    BoRecord rec{};
    rec.handle = next_bo_handle_++;
    rec.drm_handle = cbo.handle;
    rec.kind = kind;
    rec.flags = flags;
    rec.requested_size = size;
    rec.mapped_size = aligned;
    rec.xdna_addr = info.xdna_addr;
    rec.map_ptr = mapped;
    bos_.emplace(rec.handle, rec);
    total_bo_bytes_ += aligned;

    out_handle = rec.handle;
    if (out_map_ptr) *out_map_ptr = mapped;
    return HM_AUDIO_OK;
}

hm_audio_status_t AmdxdnaDevice::bo_sync(uint64_t handle, uint32_t sync_dir, uint64_t offset,
                                         uint64_t size, std::string &err) {
    if (fd_ < 0) {
        err = "XDNA 2 NPU device is not open";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto it = bos_.find(handle);
    if (it == bos_.end()) {
        err = "unknown BO handle " + std::to_string(handle);
        return HM_AUDIO_ERR_INVALID;
    }
    // Mandatory CVE-2026-89978 / CVE-2026-139671 bounds validation BEFORE kernel ioctl.
    if (!validate_bo_sync_args(it->second.requested_size, sync_dir, offset, size, err)) {
        return HM_AUDIO_ERR_INVALID;
    }

    amdxdna_drm_sync_bo sbo{};
    sbo.handle = it->second.drm_handle;
    sbo.direction =
        (sync_dir == HM_AUDIO_BO_SYNC_TO_DEVICE) ? SYNC_DIRECT_TO_DEVICE : SYNC_DIRECT_FROM_DEVICE;
    sbo.offset = offset;
    sbo.size = size;
    if (ops_.ioctl_fn(fd_, DRM_IOCTL_AMDXDNA_SYNC_BO, &sbo, ops_.user) != 0) {
        err = "DRM_IOCTL_AMDXDNA_SYNC_BO failed";
        return HM_AUDIO_ERR_BACKEND;
    }
    return HM_AUDIO_OK;
}

hm_audio_status_t AmdxdnaDevice::bo_destroy(uint64_t handle, std::string &err) {
    if (fd_ < 0) {
        err = "XDNA 2 NPU device is not open";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto it = bos_.find(handle);
    if (it == bos_.end()) {
        err = "unknown BO handle " + std::to_string(handle);
        return HM_AUDIO_ERR_INVALID;
    }
    const BoRecord rec = it->second;
    bos_.erase(it);
    if (total_bo_bytes_ >= rec.mapped_size) total_bo_bytes_ -= rec.mapped_size;

    // Scrub voice PCM / mel / transcript buffer before unmapping (privacy invariant).
    if (rec.map_ptr) {
        scrub_memory(rec.map_ptr, size_t(rec.mapped_size));
        (void)ops_.munmap_fn(rec.map_ptr, size_t(rec.mapped_size), ops_.user);
    }
    drm_gem_close gc{};
    gc.handle = rec.drm_handle;
    if (ops_.ioctl_fn(fd_, DRM_IOCTL_GEM_CLOSE, &gc, ops_.user) != 0) {
        err = "DRM_IOCTL_GEM_CLOSE failed";
        return HM_AUDIO_ERR_BACKEND;
    }
    return HM_AUDIO_OK;
}

const BoRecord *AmdxdnaDevice::find_bo(uint64_t handle) const {
    const auto it = bos_.find(handle);
    return (it == bos_.end()) ? nullptr : &it->second;
}

// ---------------------------------------------------------------------------
// XRT 2.25.0 + AOT XCLBIN execution bridge (fail-closed when XRT is absent)
// ---------------------------------------------------------------------------

#ifdef HALOMESH_XDNA2_HAS_XRT
namespace {

bool read_switches_words(const std::string &path, std::vector<uint32_t> &out_words,
                         std::string &err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open AOT switches binary: " + path;
        return false;
    }
    std::vector<uint8_t> raw;
    uint8_t buf[65536];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r == 0) break;
        if (r < 0) {
            ::close(fd);
            err = "read failed for AOT switches binary: " + path;
            return false;
        }
        raw.insert(raw.end(), buf, buf + r);
        if (raw.size() > 64ull * 1024 * 1024) {
            ::close(fd);
            err = "AOT switches binary exceeds 64 MiB safety cap: " + path;
            return false;
        }
    }
    ::close(fd);
    if (raw.empty() || (raw.size() & 3u) != 0) {
        err = "AOT switches binary empty or not 4-byte aligned: " + path;
        return false;
    }
    out_words.resize(raw.size() / 4);
    std::memcpy(out_words.data(), raw.data(), raw.size());
    return true;
}

} // namespace
#endif

struct XrtAotExecutor::Impl {
#ifdef HALOMESH_XDNA2_HAS_XRT
    struct LoadedUnit {
        xrt::xclbin xclbin;
        xrt::hw_context hw_ctx;
        xrt::kernel kernel;
        xrt::bo instr_bo;
        uint32_t instr_words = 0;
        std::string kernel_name;
    };
    xrt::device device;
    std::array<LoadedUnit, kNumBuckets> enc_units;
    LoadedUnit dec_unit;

    static bool load_unit(xrt::device &dev, const std::string &xcl_path, const std::string &sw_path,
                          LoadedUnit &unit, std::string &err) {
        std::vector<uint32_t> words;
        if (!read_switches_words(sw_path, words, err)) return false;

        unit.xclbin = xrt::xclbin(xcl_path);
        const auto kernels = unit.xclbin.get_kernels();
        if (kernels.empty()) {
            err = "AOT xclbin contains zero DPU kernels: " + xcl_path;
            return false;
        }
        unit.kernel_name = kernels.front().get_name();
        for (const auto &k : kernels) {
            if (k.get_name() == "MLIR_AIE") {
                unit.kernel_name = k.get_name();
                break;
            }
        }
        const auto uuid = dev.register_xclbin(unit.xclbin);
        unit.hw_ctx = xrt::hw_context(dev, uuid, xrt::hw_context::access_mode::shared);
        unit.kernel = xrt::kernel(unit.hw_ctx, unit.kernel_name);

        const size_t instr_bytes = words.size() * sizeof(uint32_t);
        unit.instr_bo =
            xrt::bo(dev, instr_bytes, xrt::bo::flags::cacheable, unit.kernel.group_id(1));
        std::memcpy(unit.instr_bo.map<void *>(), words.data(), instr_bytes);
        unit.instr_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, instr_bytes, 0);
        unit.instr_words = uint32_t(words.size());
        return true;
    }
#endif
};

XrtAotExecutor::~XrtAotExecutor() { shutdown(); }

bool XrtAotExecutor::compiled_with_xrt() {
#ifdef HALOMESH_XDNA2_HAS_XRT
    return true;
#else
    return false;
#endif
}

std::string XrtAotExecutor::missing_toolchain_diagnostic() {
    return std::string("XRT 2.25.0 host dev headers/libs (libxrt-dev / libaiebu) and AOT "
                       "pure-BF16 mac_elem_64 xclbins built with FastFlowLM ") +
           kPinnedFlmVersion + " (" + kPinnedFlmCommit + ") / " + kPinnedAieBuildImage +
           " (mlir-aie@4143812c, Peano " + kPinnedPeanoVersion +
           ") are required for NPU execution; refusing CPU/GPU fallback";
}

hm_audio_status_t XrtAotExecutor::initialize(const std::string &aot_dir,
                                             const AotManifest &manifest, std::string &err) {
    shutdown();
#ifndef HALOMESH_XDNA2_HAS_XRT
    (void)aot_dir;
    (void)manifest;
    err = missing_toolchain_diagnostic();
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
#else
    try {
        if (xrt::version::major() != 2u || xrt::version::minor() != 25u) {
            err = "XRT runtime version mismatch: got " + std::to_string(xrt::version::major()) +
                  "." + std::to_string(xrt::version::minor()) + ", expected pinned 2.25";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        auto *p = new Impl();
        p->device = xrt::device(0);
        for (uint32_t i = 0; i < kNumBuckets; ++i) {
            const std::string xcl_path = aot_dir + "/" + manifest.buckets[i].xclbin.rel_path;
            const std::string sw_path = aot_dir + "/" + manifest.buckets[i].switches.rel_path;
            if (!Impl::load_unit(p->device, xcl_path, sw_path, p->enc_units[i], err)) {
                delete p;
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
        }
        const std::string dec_xcl = aot_dir + "/" + manifest.dec_one_xclbin.rel_path;
        const std::string dec_sw = aot_dir + "/" + manifest.dec_one_switches.rel_path;
        if (!Impl::load_unit(p->device, dec_xcl, dec_sw, p->dec_unit, err)) {
            delete p;
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        impl_ = p;
        ready_ = true;
        return HM_AUDIO_OK;
    } catch (const std::exception &e) {
        shutdown();
        err = std::string("XRT 2.25.0 AOT context init failed: ") + e.what() +
              "; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
#endif
}

void XrtAotExecutor::shutdown() {
    ready_ = false;
    delete impl_;
    impl_ = nullptr;
}

hm_audio_status_t XrtAotExecutor::run_encoder_bucket(const BucketSelection &bucket,
                                                     uint64_t mel_bo_xdna_addr,
                                                     uint64_t mel_offset, bool run_ctc_head,
                                                     std::string &err) {
    (void)mel_bo_xdna_addr;
    (void)mel_offset;
    (void)run_ctc_head;
    if (!ready_ || !impl_) {
        err = missing_toolchain_diagnostic();
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
#ifndef HALOMESH_XDNA2_HAS_XRT
    (void)bucket;
    err = missing_toolchain_diagnostic();
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
#else
    if (bucket.bucket.index >= kNumBuckets) {
        err = "encoder bucket index out of range";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &unit = impl_->enc_units[bucket.bucket.index];
    if (unit.instr_words == 0) {
        err = "encoder bucket instruction buffer not initialized";
        return HM_AUDIO_ERR_BACKEND;
    }
    // Live kernel argument binding requires the built AOT xclbin's exact weight/activation
    // BO slots from the container-compiled Cohere graph (not fabricated on dev host).
    err = "encoder AOT xclbin kernel '" + unit.kernel_name + "' (" +
          std::to_string(bucket.bucket.duration_s) +
          "s bucket) requires container-compiled AOT graph BO bindings; refusing CPU/GPU fallback";
    return HM_AUDIO_ERR_BACKEND;
#endif
}

hm_audio_status_t XrtAotExecutor::run_decoder_verify(uint32_t batch_size, uint32_t verify_k,
                                                     std::string &err) {
    (void)batch_size;
    (void)verify_k;
    if (!ready_ || !impl_) {
        err = missing_toolchain_diagnostic();
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
#ifndef HALOMESH_XDNA2_HAS_XRT
    err = missing_toolchain_diagnostic();
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
#else
    if (impl_->dec_unit.instr_words == 0) {
        err = "dec_one instruction buffer not initialized";
        return HM_AUDIO_ERR_BACKEND;
    }
    err = "decoder AOT xclbin kernel '" + impl_->dec_unit.kernel_name +
          "' requires container-compiled AOT graph BO bindings; refusing CPU/GPU fallback";
    return HM_AUDIO_ERR_BACKEND;
#endif
}

} // namespace hm::audio::xdna2
