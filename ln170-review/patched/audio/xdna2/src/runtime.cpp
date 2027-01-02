#include "runtime.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <string_view>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#ifdef HALOMESH_XDNA2_HAS_XRT
#include <xrt/detail/version-slim.h>
#include <xrt/detail/xclbin.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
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

bool is_hex64_or_empty(const std::string &s) {
    if (s.empty()) return true;
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                        (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    return true;
}

bool is_hex64(const std::string &s) { return s.size() == 64u && is_hex64_or_empty(s); }

uint32_t canonical_gemm_cols(XrtKernelSlot slot) {
    return xrt_slot_is_decoder(slot) ? 4u : 8u;
}

bool is_safe_relative_path(const std::string &rel) {
    if (rel.empty() || rel.front() == '/') return false;
    size_t pos = 0;
    while (pos <= rel.size()) {
        const size_t slash = rel.find('/', pos);
        const size_t end = (slash == std::string::npos) ? rel.size() : slash;
        const std::string_view part(rel.data() + pos, end - pos);
        if (part.empty() || part == "." || part == "..") return false;
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    for (char c : rel) {
        if (c == '\\' || c == '\0') return false;
    }
    return true;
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
    const uint32_t count =
        (arr.num_element <= entries.size()) ? arr.num_element : uint32_t(entries.size());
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
        if (info.map_offset > uint64_t(std::numeric_limits<off_t>::max())) {
            drm_gem_close gc{};
            gc.handle = cbo.handle;
            (void)ops_.ioctl_fn(fd_, DRM_IOCTL_GEM_CLOSE, &gc, ops_.user);
            err = "BO mmap offset overflows off_t";
            return HM_AUDIO_ERR_BACKEND;
        }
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
// XRT 2.25.0 + AOT XCLBIN host execution seam (fail-closed when XRT is absent)
// ---------------------------------------------------------------------------

#ifdef HALOMESH_XDNA2_HAS_XRT
namespace {

bool read_file_capped(const std::string &path, uint64_t cap_bytes, std::vector<uint8_t> &out,
                      std::string &err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open AOT artifact: " + path;
        return false;
    }
    out.clear();
    uint8_t buf[65536];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r == 0) break;
        if (r < 0) {
            ::close(fd);
            err = "read failed for AOT artifact: " + path;
            return false;
        }
        if (out.size() + size_t(r) > cap_bytes) {
            ::close(fd);
            err = "AOT artifact exceeds safety cap: " + path;
            return false;
        }
        out.insert(out.end(), buf, buf + r);
    }
    ::close(fd);
    return true;
}

bool is_elf_blob(const std::vector<uint8_t> &raw) {
    return raw.size() >= 4 && raw[0] == 0x7f && raw[1] == 'E' && raw[2] == 'L' && raw[3] == 'F';
}

bool is_terminal_cmd_state(ert_cmd_state state) {
    switch (state) {
    case ERT_CMD_STATE_COMPLETED:
    case ERT_CMD_STATE_ERROR:
    case ERT_CMD_STATE_ABORT:
    case ERT_CMD_STATE_TIMEOUT:
    case ERT_CMD_STATE_NORESPONSE:
    case ERT_CMD_STATE_SKERROR:
    case ERT_CMD_STATE_SKCRASHED:
        return true;
    case ERT_CMD_STATE_NEW:
    case ERT_CMD_STATE_QUEUED:
    case ERT_CMD_STATE_RUNNING:
    case ERT_CMD_STATE_SUBMITTED:
    case ERT_CMD_STATE_MAX:
        return false;
    }
    return false;
}

const char *cmd_state_name(ert_cmd_state state) {
    switch (state) {
    case ERT_CMD_STATE_NEW:
        return "NEW";
    case ERT_CMD_STATE_QUEUED:
        return "QUEUED";
    case ERT_CMD_STATE_RUNNING:
        return "RUNNING";
    case ERT_CMD_STATE_COMPLETED:
        return "COMPLETED";
    case ERT_CMD_STATE_ERROR:
        return "ERROR";
    case ERT_CMD_STATE_ABORT:
        return "ABORT";
    case ERT_CMD_STATE_SUBMITTED:
        return "SUBMITTED";
    case ERT_CMD_STATE_TIMEOUT:
        return "TIMEOUT";
    case ERT_CMD_STATE_NORESPONSE:
        return "NORESPONSE";
    case ERT_CMD_STATE_SKERROR:
        return "SKERROR";
    case ERT_CMD_STATE_SKCRASHED:
        return "SKCRASHED";
    case ERT_CMD_STATE_MAX:
        return "MAX";
    }
    return "UNKNOWN";
}

class Xrt25HostApi final : public XrtHostApi {
public:
    hm_audio_status_t initialize_device(uint32_t device_index, std::string &err) override {
        try {
            if (xrt::version::major() != 2u || xrt::version::minor() != 25u) {
                err = "XRT runtime version mismatch: got " +
                      std::to_string(xrt::version::major()) + "." +
                      std::to_string(xrt::version::minor()) + ", expected pinned 2.25";
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
            device_ = xrt::device(device_index);
            initialized_ = true;
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT 2.25.0 device init failed: ") + e.what() +
                  "; refusing CPU/GPU fallback";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
    }

    void shutdown_device() override {
        for (auto &[id, run] : runs_) {
            (void)id;
            try {
                const ert_cmd_state st = run->run.state();
                if (!is_terminal_cmd_state(st)) {
                    (void)run->run.abort();
                    (void)run->run.wait(1000u);
                }
            } catch (...) {
            }
        }
        runs_.clear();
        bos_.clear();
        units_.clear();
        total_bo_bytes_ = 0;
        device_ = xrt::device{};
        initialized_ = false;
    }

    hm_audio_status_t load_unit(const std::string &xclbin_path, const std::string &switches_path,
                                const std::string &kernel_name_hint, uint64_t &out_unit,
                                HostUnitInfo &out_info, std::string &err) override {
        out_unit = 0;
        out_info = HostUnitInfo{};
        if (!initialized_) {
            err = "XRT device is not initialized";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (xclbin_path.empty() || switches_path.empty()) {
            err = "AOT xclbin/switches paths must not be empty";
            return HM_AUDIO_ERR_INVALID;
        }
        try {
            std::vector<uint8_t> switch_bytes;
            if (!read_file_capped(switches_path, 64ull * 1024 * 1024, switch_bytes, err)) {
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
            if (switch_bytes.empty()) {
                err = "AOT switches artifact is empty: " + switches_path;
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
            const bool switches_are_elf = is_elf_blob(switch_bytes);
            if (!switches_are_elf && (switch_bytes.size() & 3u) != 0) {
                err = "AOT raw switches artifact is not 4-byte aligned: " + switches_path;
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }

            xrt::xclbin xclbin(xclbin_path);
            const auto xkernels = xclbin.get_kernels();
            if (xkernels.empty()) {
                err = "AOT xclbin contains zero kernels: " + xclbin_path;
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
            std::string chosen_kernel;
            const bool found_hint =
                !kernel_name_hint.empty() &&
                std::any_of(xkernels.begin(), xkernels.end(), [&](const auto &k) {
                    return k.get_name() == kernel_name_hint;
                });
            if (found_hint) {
                chosen_kernel = kernel_name_hint;
            } else if (xkernels.size() == 1) {
                chosen_kernel = xkernels.front().get_name();
            } else {
                std::string names;
                for (const auto &k : xkernels) {
                    if (!names.empty()) names += ",";
                    names += k.get_name();
                }
                err = "AOT xclbin has multiple kernels (" + names +
                      ") and none matches hint '" + kernel_name_hint + "'";
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }

            auto unit = std::make_unique<UnitRec>();
            unit->xclbin = xclbin;
            const xrt::uuid uuid = device_.register_xclbin(unit->xclbin);
            unit->hw_ctx = xrt::hw_context(device_, uuid, xrt::hw_context::access_mode::shared);

            HostUnitInfo info;
            info.kernel_name = chosen_kernel;

            if (switches_are_elf) {
                unit->elf = xrt::elf(switches_path);
                if (unit->elf.get_platform() != xrt::elf::platform::aie2p) {
                    err = "AOT switches ELF is not AIE2p platform: " + switches_path;
                    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
                }
                const uint32_t cols = unit->elf.get_partition_size();
                if (cols == 0 || cols > 8) {
                    err = "AOT switches ELF partition size out of range: " +
                          std::to_string(cols);
                    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
                }
                const auto ekernels = unit->elf.get_kernels();
                const auto it = std::find_if(ekernels.begin(), ekernels.end(),
                                             [&](const auto &k) {
                                                 return k.get_name() == chosen_kernel;
                                             });
                if (it == ekernels.end()) {
                    err = "AOT switches ELF has no kernel '" + chosen_kernel + "'";
                    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
                }
                const size_t nargs = it->get_num_args();
                if (nargs > kKernelAbiMaxArgs) {
                    err = "AOT switches ELF kernel argument count exceeds 64";
                    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
                }
                info.arg_count = uint32_t(nargs);
                info.arg_is_buffer.reserve(nargs);
                for (size_t i = 0; i < nargs; ++i) {
                    const auto dt = it->get_arg_data_type(i);
                    info.arg_is_buffer.push_back(dt == xrt::elf::kernel::data_type::global);
                }
                info.arg_metadata_known = true;
                info.from_elf_module = true;
                info.partition_cols = cols;
                unit->module = xrt::module(unit->elf);
                unit->kernel = xrt::ext::kernel(unit->hw_ctx, unit->module, chosen_kernel);
            } else {
                const auto xit = std::find_if(xkernels.begin(), xkernels.end(),
                                              [&](const auto &k) {
                                                  return k.get_name() == chosen_kernel;
                                              });
                if (xit == xkernels.end()) {
                    err = "AOT xclbin kernel disappeared";
                    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
                }
                const size_t nargs = xit->get_num_args();
                if (nargs <= kKernelAbiMaxArgs) {
                    info.arg_count = uint32_t(nargs);
                    info.arg_is_buffer.reserve(nargs);
                    bool known = true;
                    for (size_t i = 0; i < nargs; ++i) {
                        const auto arg = xit->get_arg(int32_t(i));
                        const std::string host_type = arg.get_host_type();
                        if (host_type.empty()) {
                            known = false;
                            break;
                        }
                        info.arg_is_buffer.push_back(host_type.find('*') != std::string::npos);
                    }
                    info.arg_metadata_known = known && info.arg_is_buffer.size() == nargs;
                    if (!info.arg_metadata_known) info.arg_is_buffer.clear();
                }
                info.from_elf_module = false;
                info.partition_cols = 0;
                {
                    std::vector<uint8_t> xb;
                    std::string xerr;
                    if (read_file_capped(xclbin_path, 64ull * 1024 * 1024, xb, xerr) &&
                        xb.size() >= sizeof(axlf)) {
                        const auto *top = reinterpret_cast<const axlf *>(xb.data());
                        const uint64_t nsec = top->m_header.m_numSections;
                        const uint64_t hdr_bytes =
                            offsetof(axlf, m_sections) + nsec * sizeof(axlf_section_header);
                        if (nsec > 0 && nsec <= 128 && hdr_bytes <= xb.size()) {
                            for (uint64_t si = 0; si < nsec; ++si) {
                                const auto &sec = top->m_sections[si];
                                if (sec.m_sectionKind == AIE_PARTITION &&
                                    sec.m_sectionSize >= sizeof(aie_partition) &&
                                    sec.m_sectionOffset <= xb.size() - sizeof(aie_partition)) {
                                    aie_partition part{};
                                    std::memcpy(&part, xb.data() + sec.m_sectionOffset,
                                                sizeof(part));
                                    if (part.info.column_width > 0 && part.info.column_width <= 8) {
                                        info.partition_cols = uint32_t(part.info.column_width);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                unit->kernel = xrt::kernel(unit->hw_ctx, chosen_kernel);
            }

            if (info.arg_count > 0 && info.arg_count <= kKernelAbiMaxArgs) {
                info.arg_group_ids.assign(info.arg_count, -1);
                for (uint32_t i = 0; i < info.arg_count; ++i) {
                    if (info.arg_metadata_known && !info.arg_is_buffer[i]) continue;
                    try {
                        info.arg_group_ids[i] = unit->kernel.group_id(int(i));
                    } catch (...) {
                        info.arg_group_ids[i] = -2;
                    }
                }
            }
            const uint64_t id = next_id_++;
            units_.emplace(id, std::move(unit));
            out_unit = id;
            out_info = std::move(info);
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT 2.25.0 AOT unit load failed for ") + xclbin_path + ": " +
                  e.what() + "; refusing CPU/GPU fallback";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
    }

    void unload_unit(uint64_t unit) override { units_.erase(unit); }

    hm_audio_status_t create_bo(uint64_t unit, uint32_t arg_index, uint64_t size, bool cacheable,
                                uint64_t &out_bo, std::string &err) override {
        return create_bo_ex(unit, arg_index, size,
                            cacheable ? KernelBoFlag::Cacheable : KernelBoFlag::Normal, out_bo,
                            err);
    }

    hm_audio_status_t create_bo_ex(uint64_t unit, uint32_t arg_index, uint64_t size,
                                   KernelBoFlag flag, uint64_t &out_bo, std::string &err) override {
        out_bo = 0;
        if (!initialized_) {
            err = "XRT device is not initialized";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        const auto it = units_.find(unit);
        if (it == units_.end()) {
            err = "unknown XRT unit handle " + std::to_string(unit);
            return HM_AUDIO_ERR_INVALID;
        }
        if (size == 0 || size > kMaxSingleBoBytes) {
            err = "XRT BO size out of allowed range (1 B .. 1 GiB)";
            return HM_AUDIO_ERR_INVALID;
        }
        if (total_bo_bytes_ > kMaxTotalExternalBoBytes - size) {
            err = "XRT BO allocation exceeds pinned 2.5 GiB memory cap";
            return HM_AUDIO_ERR_INVALID;
        }
        xrt::bo::flags xflags = xrt::bo::flags::normal;
        if (flag == KernelBoFlag::Cacheable) xflags = xrt::bo::flags::cacheable;
        else if (flag == KernelBoFlag::HostOnly) xflags = xrt::bo::flags::host_only;
        else if (flag != KernelBoFlag::Normal) {
            err = "invalid XRT BO flag";
            return HM_AUDIO_ERR_INVALID;
        }
        try {
            const int group = it->second->kernel.group_id(int(arg_index));
            if (group < 0) {
                err = "XRT kernel returned negative memory group for arg " +
                      std::to_string(arg_index);
                return HM_AUDIO_ERR_BACKEND;
            }
            auto rec = std::make_unique<BoRec>();
            rec->size = size;
            rec->bo = xrt::bo(it->second->hw_ctx, size_t(size), xflags,
                              xrt::memory_group(uint32_t(group)));
            const uint64_t id = next_id_++;
            bos_.emplace(id, std::move(rec));
            total_bo_bytes_ += size;
            out_bo = id;
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT BO creation failed: ") + e.what();
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    hm_audio_status_t write_bo(uint64_t bo, uint64_t offset, const void *data, size_t size,
                               std::string &err) override {
        const auto it = bos_.find(bo);
        if (it == bos_.end()) {
            err = "unknown XRT BO handle " + std::to_string(bo);
            return HM_AUDIO_ERR_INVALID;
        }
        if (!data || size == 0) {
            err = "XRT BO write requires non-null data and size > 0";
            return HM_AUDIO_ERR_INVALID;
        }
        if (!validate_bo_range(it->second->size, offset, size, err)) return HM_AUDIO_ERR_INVALID;
        try {
            it->second->bo.write(data, size, size_t(offset));
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT BO write failed: ") + e.what();
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    hm_audio_status_t read_bo(uint64_t bo, uint64_t offset, void *data, size_t size,
                              std::string &err) override {
        const auto it = bos_.find(bo);
        if (it == bos_.end()) {
            err = "unknown XRT BO handle " + std::to_string(bo);
            return HM_AUDIO_ERR_INVALID;
        }
        if (!data || size == 0) {
            err = "XRT BO read requires non-null data and size > 0";
            return HM_AUDIO_ERR_INVALID;
        }
        if (!validate_bo_range(it->second->size, offset, size, err)) return HM_AUDIO_ERR_INVALID;
        try {
            it->second->bo.read(data, size_t(size), size_t(offset));
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT BO read failed: ") + e.what();
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    hm_audio_status_t sync_bo(uint64_t bo, DmaDirection dir, uint64_t offset, uint64_t size,
                              std::string &err) override {
        const auto it = bos_.find(bo);
        if (it == bos_.end()) {
            err = "unknown XRT BO handle " + std::to_string(bo);
            return HM_AUDIO_ERR_INVALID;
        }
        if (dir != DmaDirection::ToDevice && dir != DmaDirection::FromDevice) {
            err = "invalid XRT BO sync direction";
            return HM_AUDIO_ERR_INVALID;
        }
        if (!validate_bo_range(it->second->size, offset, size, err)) return HM_AUDIO_ERR_INVALID;
        try {
            it->second->bo.sync(dir == DmaDirection::ToDevice ? XCL_BO_SYNC_BO_TO_DEVICE
                                                             : XCL_BO_SYNC_BO_FROM_DEVICE,
                                size_t(size), size_t(offset));
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT BO sync failed: ") + e.what();
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    void destroy_bo(uint64_t bo) override {
        const auto it = bos_.find(bo);
        if (it == bos_.end()) return;
        if (total_bo_bytes_ >= it->second->size) total_bo_bytes_ -= it->second->size;
        bos_.erase(it);
    }

    hm_audio_status_t launch(uint64_t unit, const KernelAbi &abi,
                             const KernelInvocation &invocation, uint64_t &out_run,
                             std::string &err) override {
        out_run = 0;
        const auto uit = units_.find(unit);
        if (uit == units_.end()) {
            err = "unknown XRT unit handle " + std::to_string(unit);
            return HM_AUDIO_ERR_INVALID;
        }
        std::vector<BoSize> sizes;
        sizes.reserve(bos_.size());
        for (const auto &[id, rec] : bos_) sizes.push_back(BoSize{id, rec->size});
        if (!validate_kernel_invocation(abi, invocation, sizes, err)) {
            return HM_AUDIO_ERR_INVALID;
        }
        try {
            auto rec = std::make_unique<RunRec>();
            rec->run = xrt::run(uit->second->kernel);
            for (size_t i = 0; i < abi.args.size(); ++i) {
                const KernelArgKind kind = abi.args[i].kind;
                if (kind == KernelArgKind::Buffer) {
                    const KernelBufferBinding *found = nullptr;
                    for (const auto &b : invocation.buffers) {
                        if (b.index == i) {
                            found = &b;
                            break;
                        }
                    }
                    if (!found) {
                        err = "internal ABI binding mismatch";
                        return HM_AUDIO_ERR_INVALID;
                    }
                    const auto bit = bos_.find(found->bo_handle);
                    if (bit == bos_.end()) {
                        err = "buffer binding references unknown XRT BO";
                        return HM_AUDIO_ERR_INVALID;
                    }
                    rec->run.set_arg(int(i), bit->second->bo);
                } else {
                    const KernelScalarBinding *found = nullptr;
                    for (const auto &s : invocation.scalars) {
                        if (s.index == i) {
                            found = &s;
                            break;
                        }
                    }
                    if (!found) {
                        err = "internal ABI binding mismatch";
                        return HM_AUDIO_ERR_INVALID;
                    }
                    switch (kind) {
                    case KernelArgKind::ScalarU8: {
                        const uint8_t v = uint8_t(found->value);
                        rec->run.set_arg(int(i), v);
                        break;
                    }
                    case KernelArgKind::ScalarU16: {
                        const uint16_t v = uint16_t(found->value);
                        rec->run.set_arg(int(i), v);
                        break;
                    }
                    case KernelArgKind::ScalarU32: {
                        const uint32_t v = uint32_t(found->value);
                        rec->run.set_arg(int(i), v);
                        break;
                    }
                    case KernelArgKind::ScalarU64: {
                        const uint64_t v = found->value;
                        rec->run.set_arg(int(i), v);
                        break;
                    }
                    case KernelArgKind::Buffer:
                        break;
                    }
                }
            }
            rec->run.start();
            const uint64_t id = next_id_++;
            runs_.emplace(id, std::move(rec));
            out_run = id;
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT kernel launch failed: ") + e.what();
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    HostWaitResult wait_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        const auto it = runs_.find(run);
        if (it == runs_.end()) {
            err = "unknown XRT run handle " + std::to_string(run);
            return HostWaitResult::Error;
        }
        try {
            const ert_cmd_state st = it->second->run.wait(timeout_ms);
            if (st == ERT_CMD_STATE_COMPLETED) return HostWaitResult::Completed;
            if (st == ERT_CMD_STATE_TIMEOUT) {
                err = "XRT run reached timeout state";
                return HostWaitResult::Timeout;
            }
            err = std::string("XRT run ended in state ") + cmd_state_name(st);
            return HostWaitResult::Error;
        } catch (const std::exception &e) {
            err = std::string("XRT run wait failed: ") + e.what();
            return HostWaitResult::Error;
        }
    }

    hm_audio_status_t abort_run(uint64_t run, std::string &err) override {
        const auto it = runs_.find(run);
        if (it == runs_.end()) {
            err = "unknown XRT run handle " + std::to_string(run);
            return HM_AUDIO_ERR_INVALID;
        }
        try {
            const ert_cmd_state st = it->second->run.abort();
            if (!is_terminal_cmd_state(st)) {
                err = std::string("XRT run abort ended in non-terminal state ") +
                      cmd_state_name(st);
                return HM_AUDIO_ERR_BACKEND;
            }
            return HM_AUDIO_OK;
        } catch (const std::exception &e) {
            err = std::string("XRT run abort failed: ") + e.what();
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    HostWaitResult drain_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        const auto it = runs_.find(run);
        if (it == runs_.end()) {
            err = "unknown XRT run handle " + std::to_string(run);
            return HostWaitResult::Error;
        }
        try {
            const ert_cmd_state st = it->second->run.wait(timeout_ms);
            if (is_terminal_cmd_state(st)) return HostWaitResult::Completed;
            if (st == ERT_CMD_STATE_TIMEOUT) return HostWaitResult::Timeout;
            err = std::string("XRT drain ended in non-terminal state ") + cmd_state_name(st);
            return HostWaitResult::Error;
        } catch (const std::exception &e) {
            err = std::string("XRT drain wait failed: ") + e.what();
            return HostWaitResult::Error;
        }
    }

    void release_run(uint64_t run) override { runs_.erase(run); }

private:
    struct UnitRec {
        xrt::xclbin xclbin;
        xrt::elf elf;
        xrt::module module;
        xrt::hw_context hw_ctx;
        xrt::kernel kernel;
    };
    struct BoRec {
        xrt::bo bo;
        uint64_t size = 0;
    };
    struct RunRec {
        xrt::run run;
    };

    xrt::device device_;
    std::unordered_map<uint64_t, std::unique_ptr<UnitRec>> units_;
    std::unordered_map<uint64_t, std::unique_ptr<BoRec>> bos_;
    std::unordered_map<uint64_t, std::unique_ptr<RunRec>> runs_;
    uint64_t next_id_ = 1;
    uint64_t total_bo_bytes_ = 0;
    bool initialized_ = false;
};

} // namespace
#endif

std::unique_ptr<XrtHostApi> make_default_host_api() {
#ifdef HALOMESH_XDNA2_HAS_XRT
    return std::make_unique<Xrt25HostApi>();
#else
    return nullptr;
#endif
}

// ---------------------------------------------------------------------------
// XrtAotExecutor implementation
// ---------------------------------------------------------------------------

struct XrtAotExecutor::Impl {
    std::unique_ptr<XrtHostApi> owned_api;
    XrtHostApi *injected_api = nullptr;
    XrtHostApi *api = nullptr;

    XrtExecutionConfig config{};
    PacingPolicy pacing_policy{};
    DramPacer pacer{pacing_policy};

    CohereWeightPlan weight_plan{};
    std::array<uint64_t, kXrtKernelSlotCount> units{};
    std::array<bool, kXrtKernelSlotCount> unit_loaded{};
    std::array<HostUnitInfo, kXrtKernelSlotCount> unit_info{};
    std::array<uint32_t, kXrtKernelSlotCount> unit_cols{};
    std::array<bool, kXrtKernelSlotCount> unit_cols_proven{};
    std::array<KernelAbi, kXrtKernelSlotCount> abis{};
    std::array<bool, kXrtKernelSlotCount> abi_installed{};

    struct BoEntry {
        uint64_t handle = 0;
        uint64_t size = 0;
        uint64_t unit = 0;
        uint32_t slot = 0;
        uint32_t arg_index = 0;
        bool cacheable = false;
        KernelBoFlag flag = KernelBoFlag::Normal;
    };
    std::unordered_map<uint64_t, BoEntry> bos;
    uint64_t total_bo_bytes = 0;

    struct GemmShapeRec {
        uint32_t id = 0;
        GemmBf16Layout layout{};
        XrtKernelSlot slot = XrtKernelSlot::Encoder1s;
        bool switches_ready = false;
        uint64_t instr_bo = 0;
        uint32_t instr_words = 0;
    };
    struct GemmWeightRec {
        uint64_t handle = 0;
        GemmBf16Layout layout{};
        uint64_t unit = 0;
    };
    std::unordered_map<uint32_t, GemmShapeRec> gemm_shapes;
    std::unordered_map<uint64_t, GemmWeightRec> gemm_weights;
    uint32_t next_gemm_shape_id = 1;

    bool device_initialized = false;
    bool weights_ready = false;
    bool faulted = false;
    uint32_t bias_gemm_cols = 0;
    std::string fault_reason;

    hm_audio_status_t sync_to_device_once(uint64_t handle, uint64_t bytes, const char *label,
                                          std::string &err) {
        if (!api) {
            err = "XRT host API is not initialized";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        OperationBudgetRequest req;
        req.kind = OperationKind::WeightLoad;
        req.explicit_bytes = bytes;
        OperationBudget budget;
        const uint64_t now = config.clock.now_ns(config.clock.user);
        if (!plan_operation_budget(req, config.limits, pacing_policy, pacer, now, budget, err)) {
            return HM_AUDIO_ERR_BACKEND;
        }
        if (budget.pacing_delay_ns > 0 &&
            !config.clock.sleep_ns(budget.pacing_delay_ns, config.clock.user)) {
            err = std::string("DPM0 pacing wait failed before ") + label;
            return HM_AUDIO_ERR_BACKEND;
        }
        const hm_audio_status_t st =
            api->sync_bo(handle, DmaDirection::ToDevice, 0, bytes, err);
        if (st != HM_AUDIO_OK && err.empty()) {
            err = std::string(label) + " TO_DEVICE sync failed";
        }
        return st;
    }

    bool same_gemm_b_signature(const GemmBf16Layout &a, const GemmBf16Layout &b) const {
        return a.kind == b.kind && a.cols == b.cols && a.k_padded == b.k_padded &&
               a.n_padded == b.n_padded && a.m_groups == b.m_groups &&
               a.n_groups == b.n_groups && a.m_step == b.m_step && a.n_step == b.n_step &&
               a.k_tiles == b.k_tiles && a.n_tiles_per_col == b.n_tiles_per_col &&
               a.b_elements == b.b_elements;
    }

    std::vector<BoSize> bo_sizes() const {
        std::vector<BoSize> sizes;
        sizes.reserve(bos.size());
        for (const auto &[handle, e] : bos) sizes.push_back(BoSize{handle, e.size});
        return sizes;
    }

    void reset_runtime_state() {
        if (api) {
            for (const auto &[handle, _] : bos) api->destroy_bo(handle);
            std::vector<uint64_t> unique_units;
            for (uint32_t i = 0; i < kXrtKernelSlotCount; ++i) {
                if (!unit_loaded[i] || units[i] == 0) continue;
                if (std::find(unique_units.begin(), unique_units.end(), units[i]) ==
                    unique_units.end()) {
                    unique_units.push_back(units[i]);
                }
            }
            for (uint64_t unit : unique_units) api->unload_unit(unit);
            if (device_initialized) api->shutdown_device();
        }
        device_initialized = false;
        bos.clear();
        total_bo_bytes = 0;
        units.fill(0);
        unit_loaded.fill(false);
        unit_info.fill(HostUnitInfo{});
        unit_cols.fill(0);
        unit_cols_proven.fill(false);
        bias_gemm_cols = 0;
        abis.fill(KernelAbi{});
        abi_installed.fill(false);
        weight_plan = CohereWeightPlan{};
        gemm_shapes.clear();
        gemm_weights.clear();
        next_gemm_shape_id = 1;
        weights_ready = false;
        faulted = false;
        fault_reason.clear();
        api = nullptr;
    }
};

XrtAotExecutor::XrtAotExecutor() : impl_(new Impl()) {}

XrtAotExecutor::~XrtAotExecutor() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

void XrtAotExecutor::set_host_api(XrtHostApi *api) {
    shutdown();
    if (!impl_) impl_ = new Impl();
    impl_->injected_api = api;
    impl_->owned_api.reset();
    impl_->api = api;
}

hm_audio_status_t XrtAotExecutor::configure(const XrtExecutionConfig &cfg, std::string &err) {
    if (!impl_) impl_ = new Impl();
    XrtExecutionConfig next = cfg;
    if (next.clock.now_ns == nullptr && next.clock.sleep_ns == nullptr) {
        next.clock = default_execution_clock();
    }
    if (!validate_execution_clock(next.clock, err)) return HM_AUDIO_ERR_INVALID;
    if (next.max_single_bo_bytes == 0 || next.max_single_bo_bytes > kMaxSingleBoBytes) {
        err = "max_single_bo_bytes out of allowed range";
        return HM_AUDIO_ERR_INVALID;
    }
    if (next.max_total_bo_bytes == 0 || next.max_total_bo_bytes > kMaxTotalExternalBoBytes ||
        next.max_total_bo_bytes < next.max_single_bo_bytes) {
        err = "max_total_bo_bytes out of allowed range";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!validate_operation_limits(next.limits, impl_->pacing_policy, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    impl_->config = next;
    return HM_AUDIO_OK;
}

const XrtExecutionConfig &XrtAotExecutor::config() const { return impl_->config; }

void XrtAotExecutor::set_pacing_policy(const PacingPolicy &policy) {
    if (!impl_) impl_ = new Impl();
    impl_->pacing_policy = policy;
    impl_->pacer.set_policy(policy);
}

const PacingPolicy &XrtAotExecutor::pacing_policy() const { return impl_->pacing_policy; }

hm_audio_status_t XrtAotExecutor::set_clock(const ExecutionClock &clock, std::string &err) {
    if (!impl_) impl_ = new Impl();
    ExecutionClock next = clock;
    if (next.now_ns == nullptr && next.sleep_ns == nullptr) next = default_execution_clock();
    if (!validate_execution_clock(next, err)) return HM_AUDIO_ERR_INVALID;
    impl_->config.clock = next;
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::initialize(const std::string &aot_dir,
                                             const AotManifest &manifest, std::string &err) {
    shutdown();
    if (!impl_) impl_ = new Impl();

    if (aot_dir.empty()) {
        err = "AOT artifact directory is empty; refusing CPU/GPU fallback";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const bool mlir_commit_ok =
        manifest.mlir_aie_commit == kPinnedMlirAieCommit ||
        manifest.mlir_aie_commit == std::string_view(kPinnedMlirAieCommit, 8);
    if (manifest.precision != kPureBf16PrecisionId ||
        manifest.xrt_version != kPinnedXrtVersion ||
        manifest.fastflowlm_version != kPinnedFlmVersion ||
        manifest.fastflowlm_commit != kPinnedFlmCommit ||
        manifest.fastflowlm_license != kPinnedFlmLicense ||
        manifest.aie_build_image != kPinnedAieBuildImage || !mlir_commit_ok ||
        manifest.peano_version != kPinnedPeanoVersion) {
        err = "AOT manifest violates pinned Pure BF16 toolchain contract";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    struct SlotArtifact {
        std::string rel_path;
        std::string sha;
        std::string sw_rel;
        std::string sw_sha;
        uint32_t cols = 0;
    };
    std::array<SlotArtifact, kCanonicalKernelSlotCount> artifacts{};
    const auto &tbl = bucket_table();
    for (uint32_t i = 0; i < kNumBuckets; ++i) {
        const auto &b = manifest.buckets[i];
        if (b.duration_s != tbl[i].duration_s ||
            !is_safe_relative_path(b.xclbin.rel_path) ||
            !is_safe_relative_path(b.switches.rel_path)) {
            err = "AOT manifest bucket " + std::to_string(i) +
                  " duration/path violates contract";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (!is_hex64_or_empty(b.xclbin.sha256) ||
            !is_hex64_or_empty(b.switches.sha256)) {
            err = "AOT manifest bucket " + std::to_string(i) +
                  " has invalid SHA-256 digest string";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        artifacts[i] = SlotArtifact{b.xclbin.rel_path, b.xclbin.sha256, b.switches.rel_path,
                                    b.switches.sha256, canonical_gemm_cols(XrtKernelSlot(i))};
    }
    if (!is_safe_relative_path(manifest.dec_one_xclbin.rel_path) ||
        !is_safe_relative_path(manifest.dec_one_switches.rel_path)) {
        err = "AOT manifest dec_one paths violate contract";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (!is_hex64_or_empty(manifest.dec_one_xclbin.sha256) ||
        !is_hex64_or_empty(manifest.dec_one_switches.sha256)) {
        err = "AOT manifest dec_one has invalid SHA-256 digest string";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    artifacts[kNumBuckets] = SlotArtifact{
        manifest.dec_one_xclbin.rel_path, manifest.dec_one_xclbin.sha256,
        manifest.dec_one_switches.rel_path, manifest.dec_one_switches.sha256,
        canonical_gemm_cols(XrtKernelSlot::DecoderVerify)};
    // Identity precheck before device/unit side effects: same artifact path must have one
    // digest and one canonical column configuration; conflicting manifests fail closed.
    std::unordered_map<std::string, std::pair<std::string, uint32_t>> path_identity;
    for (uint32_t i = 0; i < kCanonicalKernelSlotCount; ++i) {
        const auto it = path_identity.find(artifacts[i].rel_path);
        if (it == path_identity.end()) {
            path_identity.emplace(artifacts[i].rel_path,
                                  std::make_pair(artifacts[i].sha, artifacts[i].cols));
            continue;
        }
        if (it->second.first != artifacts[i].sha) {
            err = "AOT manifest conflicting SHA-256 for shared xclbin path " +
                  artifacts[i].rel_path;
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (it->second.second != artifacts[i].cols) {
            err = "AOT manifest reuses xclbin path across incompatible column configurations: " +
                  artifacts[i].rel_path;
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
    }

    CohereWeightPlan plan;
    if (!build_cohere_weight_plan(true, plan, err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    impl_->weight_plan = plan;

    if (!impl_->api) {
        if (impl_->injected_api) {
            impl_->api = impl_->injected_api;
        } else {
            impl_->owned_api = make_default_host_api();
            if (!impl_->owned_api) {
                impl_->weight_plan = CohereWeightPlan{};
                err = missing_toolchain_diagnostic();
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
            impl_->api = impl_->owned_api.get();
        }
    }

    hm_audio_status_t st = impl_->api->initialize_device(0, err);
    if (st != HM_AUDIO_OK) {
        impl_->api = nullptr;
        impl_->owned_api.reset();
        return st;
    }
    impl_->device_initialized = true;

    struct LoadedXclbin {
        std::string sha;
        uint32_t cols = 0;
        uint64_t unit = 0;
        HostUnitInfo info;
    };
    std::unordered_map<std::string, LoadedXclbin> loaded_xclbins;
    for (uint32_t i = 0; i < kCanonicalKernelSlotCount; ++i) {
        const std::string xcl_path = aot_dir + "/" + artifacts[i].rel_path;
        const std::string sw_path = aot_dir + "/" + artifacts[i].sw_rel;
        const auto reused = loaded_xclbins.find(xcl_path);
        if (reused != loaded_xclbins.end()) {
            if (reused->second.sha != artifacts[i].sha ||
                reused->second.cols != artifacts[i].cols) {
                err = "AOT manifest unit reuse identity mismatch for " + xcl_path;
                impl_->reset_runtime_state();
                impl_->owned_api.reset();
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
            impl_->units[i] = reused->second.unit;
            impl_->unit_loaded[i] = true;
            impl_->unit_info[i] = reused->second.info;
            impl_->unit_cols[i] = artifacts[i].cols;
            impl_->unit_cols_proven[i] =
                reused->second.info.partition_cols == artifacts[i].cols;
            continue;
        }
        uint64_t unit = 0;
        HostUnitInfo info;
        st = impl_->api->load_unit(xcl_path, sw_path, "MLIR_AIE", unit, info, err);
        if (st != HM_AUDIO_OK || unit == 0) {
            if (st == HM_AUDIO_OK) {
                err = "XRT host API returned zero unit handle";
                st = HM_AUDIO_ERR_BACKEND;
            }
            impl_->reset_runtime_state();
            impl_->owned_api.reset();
            return st;
        }
        if (info.arg_metadata_known &&
            (info.arg_is_buffer.size() != info.arg_count ||
             info.arg_count > kKernelAbiMaxArgs)) {
            err = "XRT unit metadata violates argument ABI bounds";
            impl_->reset_runtime_state();
            impl_->owned_api.reset();
            return HM_AUDIO_ERR_BACKEND;
        }
        impl_->units[i] = unit;
        impl_->unit_loaded[i] = true;
        impl_->unit_info[i] = info;
        impl_->unit_cols[i] = artifacts[i].cols;
        impl_->unit_cols_proven[i] = info.partition_cols == artifacts[i].cols;
        loaded_xclbins.emplace(xcl_path,
                               LoadedXclbin{artifacts[i].sha, artifacts[i].cols, unit,
                                            std::move(info)});
    }
    ready_ = true;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::load_bias_gemm_unit(uint32_t cols,
                                                      const std::string &xclbin_path,
                                                      const std::string &xclbin_sha256,
                                                      const std::string &switches_path,
                                                      std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (cols != 1u && cols != 2u) {
        err = "biased GEMM slot 8 supports one chosen column count of 1 or 2";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint32_t s = uint32_t(XrtKernelSlot::BiasGemm);
    if (impl_->unit_loaded[s]) {
        err = "biased GEMM slot 8 unit is already loaded for cols=" +
              std::to_string(impl_->bias_gemm_cols) + "; one chosen partition per context";
        return HM_AUDIO_ERR_INVALID;
    }
    if (xclbin_path.empty() || xclbin_path.find('\0') != std::string::npos ||
        switches_path.empty() || switches_path.find('\0') != std::string::npos) {
        err = "biased GEMM xclbin/switches paths must be non-empty without NUL";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!is_hex64(xclbin_sha256)) {
        err = "biased GEMM xclbin SHA-256 must be a 64-hex digest";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t unit = 0;
    HostUnitInfo info;
    const hm_audio_status_t st = impl_->api->load_unit(
        xclbin_path, switches_path, "HM_BIAS", unit, info, err);
    if (st != HM_AUDIO_OK || unit == 0) {
        if (st == HM_AUDIO_OK) {
            err = "XRT host API returned zero biased GEMM unit handle";
            return HM_AUDIO_ERR_BACKEND;
        }
        return st;
    }
    auto reject = [&](hm_audio_status_t status, const std::string &message) {
        err = message;
        impl_->api->unload_unit(unit);
        return status;
    };
    if (info.kernel_name != "HM_BIAS") {
        return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                      "biased GEMM slot 8 kernel name must be HM_BIAS");
    }
    if (info.partition_cols != 0 && info.partition_cols != cols) {
        return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                      "biased GEMM unit partition columns do not match chosen cols");
    }
    if (info.arg_metadata_known) {
        const std::vector<bool> expected = {false, true, false, true, true, true};
        if (info.arg_count != 6u || info.arg_is_buffer != expected) {
            return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                          "biased GEMM unit argument metadata violates HM_BIAS ABI");
        }
    }
    if (info.arg_count != 6u || info.arg_group_ids.size() != 6u) {
        return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                      "biased GEMM exact bank-group metadata for all 6 arguments is required");
    }
    const int32_t expected_groups[6] = {-1, 1, -1, 3, 4, 5};
    for (uint32_t i : {1u, 3u, 4u, 5u}) {
        if (info.arg_group_ids[i] != expected_groups[i]) {
            return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                          "biased GEMM kernel.group_id bank selection does not match ABI for arg " +
                              std::to_string(i));
        }
    }
    impl_->units[s] = unit;
    impl_->unit_loaded[s] = true;
    impl_->unit_info[s] = info;
    impl_->unit_cols[s] = cols;
    impl_->unit_cols_proven[s] = info.partition_cols == cols;
    impl_->bias_gemm_cols = cols;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::bias_gemm_unit_cols(uint32_t &out_cols,
                                                      std::string &err) const {
    out_cols = 0;
    if (!impl_) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const uint32_t s = uint32_t(XrtKernelSlot::BiasGemm);
    if (!impl_->unit_loaded[s]) {
        err = "biased GEMM slot 8 unit is not loaded";
        return HM_AUDIO_ERR_BACKEND;
    }
    out_cols = impl_->bias_gemm_cols;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::load_rowops_unit(const std::string &xclbin_path,
                                                   const std::string &xclbin_sha256,
                                                   const std::string &switches_path,
                                                   std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const uint32_t s = uint32_t(XrtKernelSlot::RowOps);
    if (impl_->unit_loaded[s]) {
        err = "row-ops slot 7 unit is already loaded; shutdown required before reload";
        return HM_AUDIO_ERR_INVALID;
    }
    if (xclbin_path.empty() || xclbin_path.find('\0') != std::string::npos ||
        switches_path.empty() || switches_path.find('\0') != std::string::npos) {
        err = "row-ops xclbin/switches paths must be non-empty without NUL";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!is_hex64(xclbin_sha256)) {
        err = "row-ops xclbin SHA-256 must be a 64-hex digest";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t unit = 0;
    HostUnitInfo info;
    const hm_audio_status_t st = impl_->api->load_unit(
        xclbin_path, switches_path, "HM_ROWOPS", unit, info, err);
    if (st != HM_AUDIO_OK || unit == 0) {
        if (st == HM_AUDIO_OK) {
            err = "XRT host API returned zero row-ops unit handle";
            return HM_AUDIO_ERR_BACKEND;
        }
        return st;
    }
    auto reject = [&](hm_audio_status_t status, const std::string &message) {
        err = message;
        impl_->api->unload_unit(unit);
        return status;
    };
    if (!info.kernel_name.empty() && info.kernel_name != "HM_ROWOPS") {
        return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE, "row-ops unit kernel name is not HM_ROWOPS");
    }
    if (info.partition_cols != 0 && info.partition_cols != 1u) {
        return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                      "row-ops unit must be an independent 1-column partition");
    }
    if (info.arg_metadata_known) {
        const std::vector<bool> expected = {false, true, false, true, true, true};
        if (info.arg_count != 6u || info.arg_is_buffer != expected) {
            return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                          "row-ops unit argument metadata violates HM_ROWOPS ABI");
        }
    } else if (info.arg_count > kKernelAbiMaxArgs) {
        return reject(HM_AUDIO_ERR_NPU_UNAVAILABLE, "row-ops unit metadata violates arg cap");
    }
    impl_->units[s] = unit;
    impl_->unit_loaded[s] = true;
    impl_->unit_info[s] = info;
    impl_->unit_cols[s] = 1u;
    impl_->unit_cols_proven[s] = info.partition_cols == 1u;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::validate_context_activation(
    const ContextActivationRequest &request, ContextActivationReport &out,
    std::string &err) const {
    out = ContextActivationReport{};
    if (!impl_ || !ready_) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (request.phase != ContextPhase::Encode && request.phase != ContextPhase::Decode) {
        err = "invalid context activation phase";
        return HM_AUDIO_ERR_INVALID;
    }
    if (request.physical_col_cap == 0 || request.physical_col_cap > 8u) {
        err = "physical column cap must be within 1..8 for XDNA 2 AIE2p";
        return HM_AUDIO_ERR_INVALID;
    }
    if (request.stock_dpm0_active) {
        if (request.phase != ContextPhase::Decode) {
            err = "stock DPM0 context activation is permitted only during decode";
            return HM_AUDIO_ERR_INVALID;
        }
        if (impl_->config.limits.power_mode != uint32_t(kDpm0PowerMode)) {
            err = "stock DPM0 activation requires configured DPM0 power mode";
            return HM_AUDIO_ERR_INVALID;
        }
        if (request.physical_col_cap > impl_->config.limits.active_cols) {
            err = "stock DPM0 physical column cap exceeds configured active_cols";
            return HM_AUDIO_ERR_INVALID;
        }
    }
    if (request.active_slots.empty()) {
        err = "context activation requires at least one active slot";
        return HM_AUDIO_ERR_INVALID;
    }
    std::array<bool, kXrtKernelSlotCount> seen{};
    uint64_t declared = 0;
    uint64_t proven = 0;
    std::string warning;
    for (XrtKernelSlot slot : request.active_slots) {
        const uint32_t s = uint32_t(slot);
        if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) {
            err = "context activation references an unloaded slot";
            return HM_AUDIO_ERR_INVALID;
        }
        if (seen[s]) {
            err = "context activation lists slot " + std::to_string(s) + " more than once";
            return HM_AUDIO_ERR_INVALID;
        }
        seen[s] = true;
        const uint32_t cols = impl_->unit_cols[s];
        if (cols == 0) {
            err = "declared column count unavailable for slot " + std::to_string(s);
            return HM_AUDIO_ERR_BACKEND;
        }
        declared += cols;
        if (impl_->unit_cols_proven[s]) {
            proven += cols;
        } else {
            if (!warning.empty()) warning += "; ";
            warning += "slot " + std::to_string(s) + " column count " + std::to_string(cols) +
                       " is declared by AOT ABI but not proven by xclbin partition metadata";
        }
    }
    if (declared > request.physical_col_cap) {
        err = "active context declared columns " + std::to_string(declared) +
              " exceed physical cap " + std::to_string(request.physical_col_cap) +
              " (slot 7 row-ops + slot 8 biased GEMM cannot coexist at this partition)";
        return HM_AUDIO_ERR_INVALID;
    }
    if ((request.require_proven || request.stock_dpm0_active) && !warning.empty()) {
        err = "production 1/2-column DPM0 context activation requires proven xclbin partition "
              "columns; " + warning;
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    out.declared_total_cols = uint32_t(declared);
    out.proven_total_cols = uint32_t(proven);
    out.all_proven = warning.empty();
    out.warning = warning;
    err.clear();
    return HM_AUDIO_OK;
}

void XrtAotExecutor::shutdown() {
    ready_ = false;
    if (!impl_) return;
    impl_->reset_runtime_state();
    impl_->owned_api.reset();
    impl_->api = impl_->injected_api;
}

hm_audio_status_t XrtAotExecutor::install_kernel_abi(XrtKernelSlot slot, const KernelAbi &abi,
                                                     std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) {
        err = "invalid XRT kernel slot";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!validate_kernel_abi(abi, err)) return HM_AUDIO_ERR_INVALID;
    const HostUnitInfo &info = impl_->unit_info[s];
    if (info.arg_metadata_known) {
        if (abi.args.size() != info.arg_count) {
            err = "kernel ABI arg count " + std::to_string(abi.args.size()) +
                  " does not match loaded unit metadata count " +
                  std::to_string(info.arg_count);
            return HM_AUDIO_ERR_INVALID;
        }
        for (size_t i = 0; i < abi.args.size(); ++i) {
            const bool want_buffer = info.arg_is_buffer[i];
            if ((abi.args[i].kind == KernelArgKind::Buffer) != want_buffer) {
                err = "kernel ABI arg " + std::to_string(i) + " buffer/scalar kind mismatch";
                return HM_AUDIO_ERR_INVALID;
            }
        }
    }
    impl_->abis[s] = abi;
    impl_->abi_installed[s] = true;
    err.clear();
    return HM_AUDIO_OK;
}

bool XrtAotExecutor::has_kernel_abi(XrtKernelSlot slot) const {
    if (!impl_) return false;
    const uint32_t s = uint32_t(slot);
    return s < kXrtKernelSlotCount && impl_->abi_installed[s];
}

bool XrtAotExecutor::kernel_abi(XrtKernelSlot slot, KernelAbi &out) const {
    out = KernelAbi{};
    if (!impl_) return false;
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->abi_installed[s]) return false;
    out = impl_->abis[s];
    return true;
}

bool XrtAotExecutor::slot_unit_info(XrtKernelSlot slot, HostUnitInfo &out) const {
    out = HostUnitInfo{};
    if (!impl_) return false;
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) return false;
    out = impl_->unit_info[s];
    return true;
}

hm_audio_status_t XrtAotExecutor::install_gemm_bf16_abi(XrtKernelSlot slot, std::string &err) {
    const KernelAbi abi = cohere_gemm_kernel_abi();
    if (!validate_cohere_gemm_kernel_abi(abi, err)) return HM_AUDIO_ERR_INVALID;
    return install_kernel_abi(slot, abi, err);
}

hm_audio_status_t XrtAotExecutor::allocate_bo(uint32_t unit_slot, uint32_t arg_index,
                                              uint64_t size, bool cacheable, uint64_t &out_handle,
                                              std::string &err) {
    out_handle = 0;
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (unit_slot >= kXrtKernelSlotCount || !impl_->unit_loaded[unit_slot]) {
        err = "invalid XRT unit slot for BO allocation";
        return HM_AUDIO_ERR_INVALID;
    }
    if (size == 0 || size > impl_->config.max_single_bo_bytes ||
        size > kMaxSingleBoBytes) {
        err = "XRT BO size out of configured range";
        return HM_AUDIO_ERR_INVALID;
    }
    if (impl_->total_bo_bytes > impl_->config.max_total_bo_bytes ||
        size > impl_->config.max_total_bo_bytes - impl_->total_bo_bytes) {
        err = "XRT BO allocation exceeds configured total BO cap";
        return HM_AUDIO_ERR_INVALID;
    }
    const HostUnitInfo &info = impl_->unit_info[unit_slot];
    if (info.arg_metadata_known) {
        if (arg_index >= info.arg_count) {
            err = "BO arg_index exceeds loaded unit argument count";
            return HM_AUDIO_ERR_INVALID;
        }
        if (!info.arg_is_buffer[arg_index]) {
            err = "BO arg_index targets a scalar kernel argument";
            return HM_AUDIO_ERR_INVALID;
        }
    } else if (arg_index >= kKernelAbiMaxArgs) {
        err = "BO arg_index exceeds 64-argument safety cap";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t api_bo = 0;
    const hm_audio_status_t st =
        impl_->api->create_bo(impl_->units[unit_slot], arg_index, size, cacheable, api_bo, err);
    if (st != HM_AUDIO_OK) return st;
    if (api_bo == 0) {
        err = "XRT host API returned zero BO handle";
        return HM_AUDIO_ERR_BACKEND;
    }
    Impl::BoEntry entry;
    entry.handle = api_bo;
    entry.size = size;
    entry.unit = impl_->units[unit_slot];
    entry.slot = unit_slot;
    entry.arg_index = arg_index;
    entry.cacheable = cacheable;
    entry.flag = cacheable ? KernelBoFlag::Cacheable : KernelBoFlag::Normal;
    impl_->bos.emplace(entry.handle, entry);
    impl_->total_bo_bytes += size;
    out_handle = entry.handle;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::allocate_gemm_bo(XrtKernelSlot slot, uint32_t arg_index,
                                                   uint64_t size, KernelBoFlag flag,
                                                   uint64_t &out_handle, std::string &err) {
    out_handle = 0;
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) {
        err = "invalid XRT unit slot for GEMM BO allocation";
        return HM_AUDIO_ERR_INVALID;
    }
    if (arg_index == kCohereGemmArgInstr) {
        if (flag != KernelBoFlag::Cacheable) {
            err = "GEMM arg1 instr_bo must be cacheable";
            return HM_AUDIO_ERR_INVALID;
        }
    } else if (arg_index == kCohereGemmArgA || arg_index == kCohereGemmArgB ||
               arg_index == kCohereGemmArgC) {
        if (flag != KernelBoFlag::HostOnly) {
            err = "GEMM arg3/4/5 BOs must be host_only";
            return HM_AUDIO_ERR_INVALID;
        }
    } else {
        err = "GEMM BO allocation allows only arg indices 1(cacheable), 3/4/5(host_only)";
        return HM_AUDIO_ERR_INVALID;
    }
    if (size == 0 || size > impl_->config.max_single_bo_bytes || size > kMaxSingleBoBytes) {
        err = "GEMM BO size out of configured range";
        return HM_AUDIO_ERR_INVALID;
    }
    if (impl_->total_bo_bytes > impl_->config.max_total_bo_bytes ||
        size > impl_->config.max_total_bo_bytes - impl_->total_bo_bytes) {
        err = "GEMM BO allocation exceeds configured total BO cap";
        return HM_AUDIO_ERR_INVALID;
    }
    const HostUnitInfo &info = impl_->unit_info[s];
    if (info.arg_metadata_known) {
        if (arg_index >= info.arg_count || !info.arg_is_buffer[arg_index]) {
            err = "GEMM BO arg_index violates loaded unit metadata";
            return HM_AUDIO_ERR_INVALID;
        }
    }
    uint64_t api_bo = 0;
    const hm_audio_status_t st = impl_->api->create_bo_ex(impl_->units[s], arg_index, size, flag,
                                                         api_bo, err);
    if (st != HM_AUDIO_OK) return st;
    if (api_bo == 0) {
        err = "XRT host API returned zero GEMM BO handle";
        return HM_AUDIO_ERR_BACKEND;
    }
    Impl::BoEntry entry;
    entry.handle = api_bo;
    entry.size = size;
    entry.unit = impl_->units[s];
    entry.slot = s;
    entry.arg_index = arg_index;
    entry.cacheable = flag == KernelBoFlag::Cacheable;
    entry.flag = flag;
    impl_->bos.emplace(entry.handle, entry);
    impl_->total_bo_bytes += size;
    out_handle = entry.handle;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::write_bo_range(uint64_t handle, uint64_t offset,
                                                 const void *data, size_t size, std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end()) {
        err = "unknown XRT BO handle " + std::to_string(handle);
        return HM_AUDIO_ERR_INVALID;
    }
    if (!data || size == 0) {
        err = "BO write requires non-null data and size > 0";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!validate_bo_range(it->second.size, offset, uint64_t(size), err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    return impl_->api->write_bo(handle, offset, data, size, err);
}

bool XrtAotExecutor::find_bo_size(uint64_t handle, uint64_t &out_size) const {
    out_size = 0;
    if (!impl_) return false;
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end()) return false;
    out_size = it->second.size;
    return true;
}

hm_audio_status_t XrtAotExecutor::read_bo_range(uint64_t handle, uint64_t offset, void *data,
                                                size_t size, std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end()) {
        err = "unknown XRT BO handle " + std::to_string(handle);
        return HM_AUDIO_ERR_INVALID;
    }
    if (!data || size == 0) {
        err = "BO read requires non-null data and size > 0";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!validate_bo_range(it->second.size, offset, uint64_t(size), err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    return impl_->api->read_bo(handle, offset, data, size, err);
}

bool XrtAotExecutor::query_bo_identity(uint64_t handle, BoIdentity &out) const {
    out = BoIdentity{};
    if (!impl_) return false;
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end()) return false;
    out.handle = it->second.handle;
    out.size = it->second.size;
    out.unit = it->second.unit;
    out.slot = it->second.slot;
    out.arg_index = it->second.arg_index;
    out.flag = it->second.flag;
    return true;
}

hm_audio_status_t XrtAotExecutor::slot_unit(XrtKernelSlot slot, uint64_t &out_unit,
                                            std::string &err) const {
    out_unit = 0;
    if (!ready_ || !impl_) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) {
        err = "invalid XRT kernel slot";
        return HM_AUDIO_ERR_INVALID;
    }
    out_unit = impl_->units[s];
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::sync_bo_range(uint64_t handle, DmaDirection dir, uint64_t offset,
                                                uint64_t size, std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end()) {
        err = "unknown XRT BO handle " + std::to_string(handle);
        return HM_AUDIO_ERR_INVALID;
    }
    if (!validate_bo_range(it->second.size, offset, size, err)) return HM_AUDIO_ERR_INVALID;
    return impl_->api->sync_bo(handle, dir, offset, size, err);
}

hm_audio_status_t XrtAotExecutor::release_bo(uint64_t handle, std::string &err) {
    if (!impl_) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end()) {
        err = "unknown XRT BO handle " + std::to_string(handle);
        return HM_AUDIO_ERR_INVALID;
    }
    impl_->gemm_weights.erase(handle);
    for (const auto &[id, shape] : impl_->gemm_shapes) {
        (void)id;
        if (shape.switches_ready && shape.instr_bo == handle) {
            err = "BO handle owns active GEMM switches; release its shape first";
            return HM_AUDIO_ERR_INVALID;
        }
    }
    if (impl_->api) impl_->api->destroy_bo(handle);
    if (impl_->total_bo_bytes >= it->second.size) impl_->total_bo_bytes -= it->second.size;
    impl_->bos.erase(it);
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::register_gemm_bf16_shape(const GemmBf16ShapeSpec &spec,
                                                           XrtKernelSlot slot,
                                                           uint32_t &out_shape_id,
                                                           std::string &err) {
    out_shape_id = 0;
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) {
        err = "invalid XRT kernel slot for GEMM shape";
        return HM_AUDIO_ERR_INVALID;
    }
    const bool decoder_slot = xrt_slot_is_decoder(slot);
    if ((spec.kind == GemmBf16LayoutKind::DecOne) != decoder_slot) {
        err = "GEMM shape kind does not match selected encoder/decoder slot";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->abi_installed[s]) {
        err = "GEMM kernel ABI is not installed for slot " + std::to_string(s);
        return HM_AUDIO_ERR_BACKEND;
    }
    if (!validate_cohere_gemm_kernel_abi(impl_->abis[s], err)) return HM_AUDIO_ERR_INVALID;
    GemmBf16Layout layout;
    if (!make_gemm_bf16_layout(spec, layout, err)) return HM_AUDIO_ERR_INVALID;
    if (spec.kind == GemmBf16LayoutKind::Encoder) {
        uint32_t want_m = 0;
        if (!encoder_bucket_m_padded(spec.cols, s, want_m, err)) return HM_AUDIO_ERR_INVALID;
        if (want_m != layout.m_padded) {
            err = "encoder GEMM M_pad does not match bucket table for slot " + std::to_string(s);
            return HM_AUDIO_ERR_INVALID;
        }
    }
    const HostUnitInfo &info = impl_->unit_info[s];
    if (info.partition_cols != 0 && info.partition_cols != spec.cols) {
        err = "GEMM cols mismatch loaded unit partition columns";
        return HM_AUDIO_ERR_INVALID;
    }
    Impl::GemmShapeRec rec;
    rec.id = impl_->next_gemm_shape_id++;
    rec.layout = layout;
    rec.slot = slot;
    out_shape_id = rec.id;
    impl_->gemm_shapes.emplace(rec.id, rec);
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::bind_gemm_bf16_weights(uint32_t shape_id, uint64_t bo_b_handle,
                                                         std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto sit = impl_->gemm_shapes.find(shape_id);
    if (sit == impl_->gemm_shapes.end()) {
        err = "unknown GEMM shape id " + std::to_string(shape_id);
        return HM_AUDIO_ERR_INVALID;
    }
    const GemmBf16Layout &layout = sit->second.layout;
    const auto bit = impl_->bos.find(bo_b_handle);
    if (bit == impl_->bos.end()) {
        err = "unknown GEMM weight BO handle " + std::to_string(bo_b_handle);
        return HM_AUDIO_ERR_INVALID;
    }
    if (bit->second.unit != impl_->units[uint32_t(sit->second.slot)] ||
        bit->second.arg_index != kCohereGemmArgB || bit->second.flag != KernelBoFlag::HostOnly) {
        err = "GEMM weight BO must be host_only arg4 allocated on the shape's unit";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t want_bytes = layout.b_elements * 2ull;
    if (bit->second.size != want_bytes) {
        err = "GEMM weight BO size " + std::to_string(bit->second.size) + " does not match K_pad*N_pad*2 (" +
              std::to_string(want_bytes) + ")";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto wit = impl_->gemm_weights.find(bo_b_handle);
    if (wit != impl_->gemm_weights.end()) {
        if (!impl_->same_gemm_b_signature(wit->second.layout, layout) ||
            wit->second.unit != impl_->units[uint32_t(sit->second.slot)]) {
            err = "GEMM weight BO is already bound to a different B layout or unit";
            return HM_AUDIO_ERR_INVALID;
        }
        err.clear();
        return HM_AUDIO_OK;
    }
    const hm_audio_status_t st =
        impl_->sync_to_device_once(bo_b_handle, want_bytes, "GEMM weights", err);
    if (st != HM_AUDIO_OK) return st;
    Impl::GemmWeightRec rec;
    rec.handle = bo_b_handle;
    rec.layout = layout;
    rec.unit = impl_->units[uint32_t(sit->second.slot)];
    impl_->gemm_weights.emplace(bo_b_handle, rec);
    err.clear();
    return HM_AUDIO_OK;
}

bool XrtAotExecutor::is_gemm_bf16_weight_bound(uint64_t bo_b_handle) const {
    return impl_ && impl_->gemm_weights.count(bo_b_handle) != 0;
}

hm_audio_status_t XrtAotExecutor::prepare_gemm_bf16_switches(uint32_t shape_id,
                                                             const uint8_t *bytes, size_t size,
                                                             std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto sit = impl_->gemm_shapes.find(shape_id);
    if (sit == impl_->gemm_shapes.end()) {
        err = "unknown GEMM shape id " + std::to_string(shape_id);
        return HM_AUDIO_ERR_INVALID;
    }
    GemmBf16Switches switches;
    if (!pack_gemm_bf16_switches(bytes, size, switches, err)) return HM_AUDIO_ERR_INVALID;
    std::vector<uint8_t> le_bytes;
    if (!gemm_bf16_switches_to_le_bytes(switches, le_bytes, err)) return HM_AUDIO_ERR_INVALID;

    const uint64_t old_bo = sit->second.instr_bo;
    if (old_bo != 0) {
        sit->second.switches_ready = false;
        sit->second.instr_bo = 0;
        sit->second.instr_words = 0;
        std::string release_err;
        if (release_bo(old_bo, release_err) != HM_AUDIO_OK) {
            err = "cannot replace GEMM switches BO: " + release_err;
            return HM_AUDIO_ERR_BACKEND;
        }
    } else {
        sit->second.switches_ready = false;
        sit->second.instr_words = 0;
    }

    uint64_t new_bo = 0;
    hm_audio_status_t st = allocate_gemm_bo(sit->second.slot, kCohereGemmArgInstr, le_bytes.size(),
                                            KernelBoFlag::Cacheable, new_bo, err);
    if (st != HM_AUDIO_OK) return st;
    st = write_bo_range(new_bo, 0, le_bytes.data(), le_bytes.size(), err);
    if (st != HM_AUDIO_OK) {
        std::string ignore;
        release_bo(new_bo, ignore);
        return st;
    }
    st = impl_->sync_to_device_once(new_bo, le_bytes.size(), "GEMM switches", err);
    if (st != HM_AUDIO_OK) {
        std::string ignore;
        release_bo(new_bo, ignore);
        return st;
    }
    sit->second.instr_bo = new_bo;
    sit->second.instr_words = uint32_t(switches.words.size());
    sit->second.switches_ready = true;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::prepare_gemm_bf16_switches_from_file(uint32_t shape_id,
                                                                       const std::string &path,
                                                                       std::string &err) {
    GemmBf16Switches switches;
    if (!read_gemm_bf16_switches(path, switches, err)) return HM_AUDIO_ERR_INVALID;
    std::vector<uint8_t> le_bytes;
    if (!gemm_bf16_switches_to_le_bytes(switches, le_bytes, err)) return HM_AUDIO_ERR_INVALID;
    return prepare_gemm_bf16_switches(shape_id, le_bytes.data(), le_bytes.size(), err);
}

hm_audio_status_t XrtAotExecutor::pack_gemm_bf16_activation_into_bo(
    uint32_t shape_id, uint64_t bo_a, const uint16_t *src_mk, uint32_t m_valid, uint32_t k_valid,
    std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto sit = impl_->gemm_shapes.find(shape_id);
    if (sit == impl_->gemm_shapes.end()) {
        err = "unknown GEMM shape id " + std::to_string(shape_id);
        return HM_AUDIO_ERR_INVALID;
    }
    const GemmBf16Layout &layout = sit->second.layout;
    const auto bit = impl_->bos.find(bo_a);
    if (bit == impl_->bos.end() ||
        bit->second.unit != impl_->units[uint32_t(sit->second.slot)] ||
        bit->second.arg_index != kCohereGemmArgA || bit->second.flag != KernelBoFlag::HostOnly) {
        err = "GEMM activation BO must be host_only arg3 allocated on the shape's unit";
        return HM_AUDIO_ERR_INVALID;
    }
    if (bit->second.size != layout.a_elements * 2ull) {
        err = "GEMM activation BO size does not match M_pad*K_pad*2";
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint16_t> packed;
    if (!pack_gemm_bf16_activation(layout, src_mk, m_valid, k_valid, packed, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint8_t> raw(packed.size() * 2u);
    for (size_t i = 0; i < packed.size(); ++i) {
        raw[i * 2u] = uint8_t(packed[i] & 0xffu);
        raw[i * 2u + 1u] = uint8_t((packed[i] >> 8u) & 0xffu);
    }
    return write_bo_range(bo_a, 0, raw.data(), raw.size(), err);
}

hm_audio_status_t XrtAotExecutor::execute_gemm_bf16(uint32_t shape_id, uint64_t bo_b_handle,
                                                    uint64_t bo_a, uint64_t bo_c,
                                                    const OperationBudgetRequest &request,
                                                    std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto sit = impl_->gemm_shapes.find(shape_id);
    if (sit == impl_->gemm_shapes.end()) {
        err = "unknown GEMM shape id " + std::to_string(shape_id);
        return HM_AUDIO_ERR_INVALID;
    }
    const Impl::GemmShapeRec &shape = sit->second;
    const uint32_t s = uint32_t(shape.slot);
    if (!impl_->abi_installed[s] || !validate_cohere_gemm_kernel_abi(impl_->abis[s], err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    if (!shape.switches_ready || shape.instr_bo == 0 || shape.instr_words == 0) {
        err = "GEMM switches for shape " + std::to_string(shape_id) + " are not prepared";
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto instr_it = impl_->bos.find(shape.instr_bo);
    if (instr_it == impl_->bos.end() || instr_it->second.arg_index != kCohereGemmArgInstr ||
        instr_it->second.unit != impl_->units[s] ||
        instr_it->second.flag != KernelBoFlag::Cacheable ||
        instr_it->second.size != uint64_t(shape.instr_words) * 4ull) {
        err = "GEMM switches BO is missing or violates cacheable arg1 contract";
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto wit = impl_->gemm_weights.find(bo_b_handle);
    if (wit == impl_->gemm_weights.end()) {
        err = "GEMM weight BO handle " + std::to_string(bo_b_handle) + " is not bound";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (wit->second.unit != impl_->units[s] ||
        !impl_->same_gemm_b_signature(wit->second.layout, shape.layout)) {
        err = "bound GEMM weight B layout/unit does not match selected shape";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto bit = impl_->bos.find(bo_b_handle);
    if (bit == impl_->bos.end() || bit->second.arg_index != kCohereGemmArgB ||
        bit->second.flag != KernelBoFlag::HostOnly ||
        bit->second.size != shape.layout.b_elements * 2ull) {
        err = "bound GEMM weight BO violates host_only arg4 size contract";
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto ait = impl_->bos.find(bo_a);
    if (ait == impl_->bos.end() || ait->second.unit != impl_->units[s] ||
        ait->second.arg_index != kCohereGemmArgA || ait->second.flag != KernelBoFlag::HostOnly ||
        ait->second.size != shape.layout.a_elements * 2ull) {
        err = "GEMM activation BO violates host_only arg3 size contract";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto cit = impl_->bos.find(bo_c);
    if (cit == impl_->bos.end() || cit->second.unit != impl_->units[s] ||
        cit->second.arg_index != kCohereGemmArgC || cit->second.flag != KernelBoFlag::HostOnly ||
        cit->second.size != shape.layout.c_elements * 2ull) {
        err = "GEMM output BO violates host_only arg5 size contract";
        return HM_AUDIO_ERR_INVALID;
    }
    const OperationKind want_kind = shape.layout.kind == GemmBf16LayoutKind::Encoder
                                        ? OperationKind::EncoderBucket
                                        : OperationKind::DecoderVerify;
    if (request.kind != want_kind) {
        err = "operation budget request kind does not match GEMM shape kind";
        return HM_AUDIO_ERR_INVALID;
    }
    if (shape.layout.kind == GemmBf16LayoutKind::Encoder) {
        const uint32_t bucket_idx = request.bucket.bucket.index;
        if (bucket_idx != s) {
            err = "encoder GEMM request bucket index does not match shape slot";
            return HM_AUDIO_ERR_INVALID;
        }
        uint32_t want_m = 0;
        if (!encoder_bucket_m_padded(shape.layout.cols, bucket_idx, want_m, err)) {
            return HM_AUDIO_ERR_INVALID;
        }
        if (want_m != shape.layout.m_padded) {
            err = "encoder GEMM shape M_pad does not match request bucket";
            return HM_AUDIO_ERR_INVALID;
        }
    } else {
        if (request.batch_size == 0 || request.batch_size > shape.layout.m_padded) {
            err = "decoder GEMM batch_size exceeds shape M_pad";
            return HM_AUDIO_ERR_INVALID;
        }
    }
    GemmBf16KernelArgs kargs;
    kargs.instr_bo = shape.instr_bo;
    kargs.bo_a = bo_a;
    kargs.bo_b = bo_b_handle;
    kargs.bo_c = bo_c;
    kargs.instr_words = shape.instr_words;
    KernelInvocation invocation;
    if (!build_gemm_bf16_invocation(impl_->abis[s], shape.layout, kargs, invocation, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    const std::vector<BoSize> sizes = impl_->bo_sizes();
    if (!validate_kernel_invocation(impl_->abis[s], invocation, sizes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    OperationBudget budget;
    const uint64_t now = impl_->config.clock.now_ns(impl_->config.clock.user);
    if (!plan_operation_budget(request, impl_->config.limits, impl_->pacing_policy, impl_->pacer,
                               now, budget, err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    const hm_audio_status_t st = execute_paced_kernel(
        *impl_->api, sizes, impl_->units[s], impl_->abis[s], invocation, budget,
        impl_->config.clock, impl_->faulted, err);
    if (st != HM_AUDIO_OK && impl_->faulted) {
        impl_->fault_reason = err;
    }
    return st;
}

hm_audio_status_t XrtAotExecutor::read_gemm_bf16_output_from_bo(uint32_t shape_id, uint64_t bo_c,
                                                                 uint32_t m_valid,
                                                                 uint32_t n_valid,
                                                                 std::vector<uint16_t> &out,
                                                                 std::string &err) {
    out.clear();
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto sit = impl_->gemm_shapes.find(shape_id);
    if (sit == impl_->gemm_shapes.end()) {
        err = "unknown GEMM shape id " + std::to_string(shape_id);
        return HM_AUDIO_ERR_INVALID;
    }
    const GemmBf16Layout &layout = sit->second.layout;
    const auto cit = impl_->bos.find(bo_c);
    if (cit == impl_->bos.end() ||
        cit->second.unit != impl_->units[uint32_t(sit->second.slot)] ||
        cit->second.arg_index != kCohereGemmArgC || cit->second.flag != KernelBoFlag::HostOnly ||
        cit->second.size != layout.c_elements * 2ull) {
        err = "GEMM output BO violates host_only arg5 size contract";
        return HM_AUDIO_ERR_INVALID;
    }
    if (m_valid == 0 || n_valid == 0 || m_valid > layout.m_padded ||
        n_valid > layout.n_padded) {
        err = "GEMM output valid bounds exceed padded shape";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t raw_bytes = layout.c_elements * 2ull;
    if (raw_bytes > std::numeric_limits<size_t>::max()) {
        err = "GEMM output BO too large for host readback";
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(raw_bytes));
    const hm_audio_status_t st =
        impl_->api->read_bo(bo_c, 0, raw.data(), raw.size(), err);
    if (st != HM_AUDIO_OK) return st;
    std::vector<uint16_t> packed(size_t(layout.c_elements));
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = uint16_t(raw[i * 2u]) | (uint16_t(raw[i * 2u + 1u]) << 8u);
    }
    if (!unpack_gemm_bf16_output(layout, packed.data(), m_valid, n_valid, out, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::release_gemm_bf16_shape(uint32_t shape_id, std::string &err) {
    if (!impl_) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto sit = impl_->gemm_shapes.find(shape_id);
    if (sit == impl_->gemm_shapes.end()) {
        err = "unknown GEMM shape id " + std::to_string(shape_id);
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t instr_bo = sit->second.instr_bo;
    impl_->gemm_shapes.erase(sit);
    if (instr_bo != 0) {
        std::string release_err;
        if (release_bo(instr_bo, release_err) != HM_AUDIO_OK) {
            err = "GEMM shape released but switches BO cleanup failed: " + release_err;
            return HM_AUDIO_ERR_BACKEND;
        }
    }
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t XrtAotExecutor::commit_resident_weights(
    const std::array<uint64_t, kWeightBoCount> &bo_handles, std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    ResidentWeightUploadPlan upload;
    if (!build_resident_weight_upload_plan(impl_->weight_plan, bo_handles, upload, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    for (size_t i = 0; i < kWeightBoCount; ++i) {
        const auto &bo = impl_->weight_plan.bos[i];
        if (bo.used_bytes == 0) continue;
        const auto it = impl_->bos.find(bo_handles[i]);
        if (it == impl_->bos.end()) {
            err = "resident weight BO handle " + std::to_string(bo_handles[i]) + " is unknown";
            return HM_AUDIO_ERR_INVALID;
        }
        if (it->second.size < bo.bo_bytes) {
            err = "resident weight BO " + std::to_string(i) + " too small: got " +
                  std::to_string(it->second.size) + " B, need " + std::to_string(bo.bo_bytes) +
                  " B";
            return HM_AUDIO_ERR_INVALID;
        }
    }
    const std::vector<BoSize> sizes = impl_->bo_sizes();
    if (!validate_dma_plan(upload.dma, sizes, err)) return HM_AUDIO_ERR_INVALID;

    OperationBudgetRequest req;
    req.kind = OperationKind::WeightLoad;
    req.explicit_bytes = upload.total_bytes;
    OperationBudget budget;
    const uint64_t now = impl_->config.clock.now_ns(impl_->config.clock.user);
    if (!plan_operation_budget(req, impl_->config.limits, impl_->pacing_policy, impl_->pacer, now,
                               budget, err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    if (budget.pacing_delay_ns > 0 &&
        !impl_->config.clock.sleep_ns(budget.pacing_delay_ns, impl_->config.clock.user)) {
        err = "DPM0 pacing wait failed before resident weight upload";
        return HM_AUDIO_ERR_BACKEND;
    }
    for (const auto &t : upload.dma.transfers) {
        const hm_audio_status_t st =
            impl_->api->sync_bo(t.bo_handle, t.direction, t.offset, t.size, err);
        if (st != HM_AUDIO_OK) {
            if (err.empty()) err = "resident weight BO sync failed";
            return st;
        }
    }
    impl_->weights_ready = true;
    err.clear();
    return HM_AUDIO_OK;
}

bool XrtAotExecutor::weights_resident() const { return impl_ && impl_->weights_ready; }

hm_audio_status_t XrtAotExecutor::execute_kernel(XrtKernelSlot slot,
                                                 const KernelInvocation &invocation,
                                                 const OperationBudgetRequest &request,
                                                 std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) {
        err = "invalid XRT kernel slot";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->abi_installed[s]) {
        err = "kernel argument ABI for slot " + std::to_string(s) +
              " has not been installed; refusing fabricated BO binding";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (!impl_->weights_ready) {
        err = "resident BF16 weights have not been committed; refusing kernel launch";
        return HM_AUDIO_ERR_BACKEND;
    }
    const OperationKind want_kind =
        xrt_slot_is_decoder(slot) ? OperationKind::DecoderVerify : OperationKind::EncoderBucket;
    if (request.kind != want_kind) {
        err = "operation budget request kind does not match selected kernel slot";
        return HM_AUDIO_ERR_INVALID;
    }
    const std::vector<BoSize> sizes = impl_->bo_sizes();
    if (!validate_kernel_invocation(impl_->abis[s], invocation, sizes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    OperationBudget budget;
    const uint64_t now = impl_->config.clock.now_ns(impl_->config.clock.user);
    if (!plan_operation_budget(request, impl_->config.limits, impl_->pacing_policy, impl_->pacer,
                               now, budget, err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    const hm_audio_status_t st =
        execute_paced_kernel(*impl_->api, sizes, impl_->units[s], impl_->abis[s], invocation,
                             budget, impl_->config.clock, impl_->faulted, err);
    if (st != HM_AUDIO_OK && impl_->faulted) {
        impl_->fault_reason = err;
    }
    return st;
}

hm_audio_status_t XrtAotExecutor::execute_rowops_kernel(XrtKernelSlot slot,
                                                        const KernelInvocation &invocation,
                                                        const OperationBudgetRequest &request,
                                                        std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const uint32_t s = uint32_t(slot);
    if (s >= kXrtKernelSlotCount || !impl_->unit_loaded[s]) {
        err = "invalid XRT kernel slot";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->abi_installed[s]) {
        err = "kernel argument ABI for slot " + std::to_string(s) +
              " has not been installed; refusing fabricated row-ops BO binding";
        return HM_AUDIO_ERR_BACKEND;
    }
    const OperationKind want_kind =
        xrt_slot_is_rowops(slot)
            ? OperationKind::RowOps
            : (xrt_slot_is_decoder(slot) ? OperationKind::DecoderVerify
                                         : OperationKind::EncoderBucket);
    if (request.kind != want_kind) {
        err = "row-ops operation budget request kind does not match selected kernel slot";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!xrt_slot_is_decoder(slot) && !xrt_slot_is_rowops(slot) &&
        request.bucket.bucket.index != s) {
        err = "row-ops encoder bucket index does not match kernel slot";
        return HM_AUDIO_ERR_INVALID;
    }
    const std::vector<BoSize> sizes = impl_->bo_sizes();
    if (!validate_kernel_invocation(impl_->abis[s], invocation, sizes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    OperationBudget budget;
    const uint64_t now = impl_->config.clock.now_ns(impl_->config.clock.user);
    if (!plan_operation_budget(request, impl_->config.limits, impl_->pacing_policy, impl_->pacer,
                               now, budget, err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    const hm_audio_status_t st = execute_paced_kernel(
        *impl_->api, sizes, impl_->units[s], impl_->abis[s], invocation, budget,
        impl_->config.clock, impl_->faulted, err);
    if (st != HM_AUDIO_OK && impl_->faulted) {
        impl_->fault_reason = err;
    }
    return st;
}

hm_audio_status_t XrtAotExecutor::execute_bias_gemm_kernel(
    const KernelInvocation &invocation, const OperationBudgetRequest &request,
    std::string &err) {
    if (!ready_ || !impl_ || !impl_->api) {
        err = "XrtAotExecutor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->faulted) {
        err = "XRT executor is faulted: " + impl_->fault_reason;
        return HM_AUDIO_ERR_BACKEND;
    }
    const uint32_t s = uint32_t(XrtKernelSlot::BiasGemm);
    if (!impl_->unit_loaded[s]) {
        err = "biased GEMM slot 8 unit is not loaded";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (!impl_->abi_installed[s]) {
        err = "biased GEMM slot 8 kernel ABI is not installed";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (request.kind != OperationKind::BiasGemm) {
        err = "biased GEMM operation budget must use OperationKind::BiasGemm";
        return HM_AUDIO_ERR_INVALID;
    }
    const std::vector<BoSize> sizes = impl_->bo_sizes();
    if (!validate_kernel_invocation(impl_->abis[s], invocation, sizes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    OperationBudget budget;
    const uint64_t now = impl_->config.clock.now_ns(impl_->config.clock.user);
    if (!plan_operation_budget(request, impl_->config.limits, impl_->pacing_policy, impl_->pacer,
                               now, budget, err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    const hm_audio_status_t st = execute_paced_kernel(
        *impl_->api, sizes, impl_->units[s], impl_->abis[s], invocation, budget,
        impl_->config.clock, impl_->faulted, err);
    if (st != HM_AUDIO_OK && impl_->faulted) {
        impl_->fault_reason = err;
    }
    return st;
}

const CohereWeightPlan &XrtAotExecutor::weight_plan() const { return impl_->weight_plan; }

bool XrtAotExecutor::faulted() const { return impl_ && impl_->faulted; }

std::string XrtAotExecutor::fault_reason() const { return impl_ ? impl_->fault_reason : ""; }

uint64_t XrtAotExecutor::pacing_bytes_accounted() const {
    return impl_ ? impl_->pacer.total_bytes_accounted() : 0;
}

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
    const uint32_t idx = bucket.bucket.index;
    if (idx >= kNumBuckets) {
        err = "encoder bucket index out of range";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &spec = bucket_table()[idx];
    if (bucket.bucket.duration_s != spec.duration_s ||
        bucket.bucket.mel_frames_cap != spec.mel_frames_cap ||
        bucket.bucket.enc_frames != spec.enc_frames ||
        bucket.bucket.mel_bf16_bytes != spec.mel_bf16_bytes ||
        bucket.bucket.cross_kv_bytes != spec.cross_kv_bytes ||
        bucket.input_frames < kMinMelFrames || bucket.input_frames > spec.mel_frames_cap ||
        bucket.valid_frames == 0 || bucket.valid_frames >= bucket.input_frames ||
        bucket.valid_enc_frames != subsample_enc_frames(bucket.valid_frames)) {
        err = "encoder bucket selection violates bucket_table/frame contract";
        return HM_AUDIO_ERR_INVALID;
    }
    XrtKernelSlot slot = XrtKernelSlot::Encoder1s;
    if (!xrt_slot_for_bucket(idx, slot) || !impl_->abi_installed[uint32_t(slot)]) {
        err = "encoder AOT kernel bucket " + std::to_string(idx) +
              " argument ABI has not been forwarded yet; refusing fabricated BO binding";
        return HM_AUDIO_ERR_BACKEND;
    }
    err = "legacy mel_bo_xdna_addr cannot be bound as an xrt::bo; use execute_kernel with a "
          "v2-imported XRT BO handle";
    return HM_AUDIO_ERR_UNSUPPORTED;
}

hm_audio_status_t XrtAotExecutor::run_decoder_verify(uint32_t batch_size, uint32_t verify_k,
                                                     std::string &err) {
    if (!ready_ || !impl_) {
        err = missing_toolchain_diagnostic();
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (batch_size == 0 || batch_size > 16u) {
        err = "decoder batch_size must be within 1..16";
        return HM_AUDIO_ERR_INVALID;
    }
    if (verify_k == 0 || verify_k > 8u) {
        err = "decoder verify_k must be within 1..8";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->abi_installed[uint32_t(XrtKernelSlot::DecoderVerify)]) {
        err = "decoder AOT kernel argument ABI has not been forwarded yet; refusing fabricated "
              "BO binding";
        return HM_AUDIO_ERR_BACKEND;
    }
    err = "legacy run_decoder_verify lacks XRT BO handles for token inputs/outputs; use "
          "execute_kernel with v2 session BO handles";
    return HM_AUDIO_ERR_UNSUPPORTED;
}

} // namespace hm::audio::xdna2
