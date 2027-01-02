#pragma once

#include "bucket_plan.hpp"
#include "halomesh_audio_xdna2_abi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <sys/stat.h>
#include <unordered_map>

namespace hm::audio::xdna2 {

inline constexpr uint32_t kMinFirmwareMajor = 1u;
inline constexpr uint32_t kMinFirmwareMinor = 1u;
inline constexpr uint64_t kMaxSingleBoBytes = 1024ull * 1024ull * 1024ull;      // 1 GiB
inline constexpr uint64_t kMaxTotalExternalBoBytes = 2684354560ull;             // 2.5 GiB

// Syscall seam for /dev/accel/accel0 kernel interactions (real Linux syscalls by default;
// injectable in unit tests so CVE bounds checks, firmware gates, and DPM policy run offline).
struct KernelSyscallOps {
    int (*open_fn)(const char *path, int flags, void *user) = nullptr;
    int (*close_fn)(int fd, void *user) = nullptr;
    int (*fstat_fn)(int fd, struct stat *st, void *user) = nullptr;
    int (*ioctl_fn)(int fd, unsigned long req, void *arg, void *user) = nullptr;
    void *(*mmap_fn)(void *addr, size_t len, int prot, int flags, int fd, off_t off,
                     void *user) = nullptr;
    int (*munmap_fn)(void *addr, size_t len, void *user) = nullptr;
    void *user = nullptr;
};

KernelSyscallOps default_linux_syscall_ops();

struct DeviceInfo {
    uint32_t fw_major = 0;
    uint32_t fw_minor = 0;
    uint32_t fw_patch = 0;
    uint32_t fw_build = 0;
    uint16_t aie_cols = 0;
    uint16_t aie_rows = 0;
    uint32_t aie_ver_major = 0;
    uint32_t aie_ver_minor = 0;
};

struct BoRecord {
    uint64_t handle = 0;      // plugin handle returned to host (non-zero)
    uint32_t drm_handle = 0;  // kernel GEM/AMDXDNA BO handle
    uint32_t kind = 0;
    uint32_t flags = 0;
    uint64_t requested_size = 0;
    uint64_t mapped_size = 0;
    uint64_t xdna_addr = 0;
    void *map_ptr = nullptr;
};

// Strict overflow-safe CVE-2026-89978 / CVE-2026-139671 range check executed BEFORE any
// DRM_IOCTL_AMDXDNA_SYNC_BO syscall.
bool validate_bo_sync_args(uint64_t bo_size, uint32_t sync_dir, uint64_t offset, uint64_t size,
                           std::string &err);

// Linux amdxdna kernel UAPI runtime managing device health, power mode, SHMEM BOs, and SYNC_BO.
class AmdxdnaDevice {
public:
    AmdxdnaDevice() = default;
    ~AmdxdnaDevice();

    AmdxdnaDevice(const AmdxdnaDevice &) = delete;
    AmdxdnaDevice &operator=(const AmdxdnaDevice &) = delete;

    // Opens /dev/accel/accel0, verifies S_ISCHR, queries firmware >= 1.1.0.0 and AIE2p metadata.
    // Fails closed on any missing device, old firmware, or metadata error (zero CPU/GPU fallback).
    hm_audio_status_t open(const char *device_path, const KernelSyscallOps &ops, std::string &err);
    void close();

    bool is_open() const { return fd_ >= 0; }
    const DeviceInfo &info() const { return info_; }

    hm_audio_status_t probe_health(uint32_t &fw_major, uint32_t &fw_minor,
                                   uint32_t &fatal_error_type, std::string &err) const;

    hm_audio_status_t set_power_mode(uint32_t power_mode, uint32_t active_cols,
                                     const DramPacer &pacer, std::string &err);

    hm_audio_status_t bo_create(uint64_t size, uint32_t kind, uint32_t flags,
                                uint64_t &out_handle, void **out_map_ptr, std::string &err);
    hm_audio_status_t bo_sync(uint64_t handle, uint32_t sync_dir, uint64_t offset, uint64_t size,
                              std::string &err);
    hm_audio_status_t bo_destroy(uint64_t handle, std::string &err);

    const BoRecord *find_bo(uint64_t handle) const;
    uint32_t active_cols() const { return active_cols_; }
    uint32_t power_mode() const { return power_mode_; }

private:
    KernelSyscallOps ops_{};
    int fd_ = -1;
    DeviceInfo info_{};
    uint32_t active_cols_ = 2;
    uint32_t power_mode_ = 1; // POWER_MODE_LOW default until host sets otherwise
    uint64_t next_bo_handle_ = 1;
    uint64_t total_bo_bytes_ = 0;
    std::unordered_map<uint64_t, BoRecord> bos_;
};

// Host XRT 2.25.0 + AOT XCLBIN execution bridge.
// Compiles real xrt::device / xrt::hw_context / xrt::kernel bindings when built with
// -DHALOMESH_XDNA2_HAS_XRT=1 (XRT 2.25.0 libxrt-dev). Otherwise strictly fails closed
// with an explicit missing-toolchain diagnostic (zero CPU/GPU fallback).
class XrtAotExecutor {
public:
    XrtAotExecutor() = default;
    ~XrtAotExecutor();

    XrtAotExecutor(const XrtAotExecutor &) = delete;
    XrtAotExecutor &operator=(const XrtAotExecutor &) = delete;

    static bool compiled_with_xrt();
    static std::string missing_toolchain_diagnostic();

    hm_audio_status_t initialize(const std::string &aot_dir, const AotManifest &manifest,
                                 std::string &err);
    void shutdown();
    bool is_ready() const { return ready_; }

    hm_audio_status_t run_encoder_bucket(const BucketSelection &bucket, uint64_t mel_bo_xdna_addr,
                                         uint64_t mel_offset, bool run_ctc_head, std::string &err);

    hm_audio_status_t run_decoder_verify(uint32_t batch_size, uint32_t verify_k, std::string &err);

private:
    struct Impl;
    Impl *impl_ = nullptr;
    bool ready_ = false;
};

} // namespace hm::audio::xdna2
