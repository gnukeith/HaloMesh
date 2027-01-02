#pragma once

#include "crop_plan.hpp"
#include "distributed_result.hpp"
#include "halomesh_ocr.h"
#include "halomesh_ocr_distributed.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace hm::ocr::distributed {

inline constexpr uint32_t kWorldSize = HM_OCR_DISTRIBUTED_WORLD_SIZE;
inline constexpr uint32_t kHeaderBytes = HM_OCR_DISTRIBUTED_HEADER_BYTES;
inline constexpr uint32_t kMagic = 0x484D4F43u; // "HMOC"
inline constexpr uint16_t kProtocolVersion = 1u;
inline constexpr uint64_t kHeaderDigestOffset = 240u;
inline constexpr uint32_t kMaxResultTextBytes = 16u * 1024u * 1024u;

enum class MsgKind : uint16_t {
    RequestWave = 1u,
    Done = 2u,
    Purge = 3u,
    RankAck = 4u,
    Result = 5u,
    RankPurgeAck = 6u
};

constexpr bool valid_msg_kind(uint16_t kind) {
    return kind >= static_cast<uint16_t>(MsgKind::RequestWave) &&
           kind <= static_cast<uint16_t>(MsgKind::RankPurgeAck);
}

struct FrameHeader {
    uint32_t magic = kMagic;
    uint32_t header_bytes = kHeaderBytes;
    uint16_t version = kProtocolVersion;
    uint16_t kind = 0u;
    uint32_t sender_rank = 0u;
    uint32_t reserved = 0u;
    uint64_t sender_identity = 0u;
    uint64_t owner_id = 0u;
    uint64_t request_id = 0u;
    uint32_t wave_id = 0u;
    uint32_t total_waves = 0u;
    int32_t status = HM_OCR_OK;
    uint32_t item_count = 0u;
    uint64_t payload_bytes = 0u;
    uint64_t payload_digest = 0u;
    uint32_t flags = 0u;
    uint32_t after_flags = 0u;
    uint64_t header_digest = 0u;
};

uint64_t fnv1a64(const void *data, size_t len);
void encode_header(const FrameHeader &hdr, uint8_t out[kHeaderBytes]);
bool decode_header(const uint8_t in[kHeaderBytes], FrameHeader &out, std::string &err);

// Generic CPU transport interface. `allgather` has the exact project CPU RoCE
// hm_rdma_allgather_bytes semantics: rank r owns rank_bytes[r] bytes at
// full_dst + rank_offsets[r], all ranks pass the same layout and slot.
class CropTransport {
public:
    virtual ~CropTransport() = default;
    virtual uint32_t world_size() const = 0;
    virtual uint32_t kind() const = 0;
    virtual uint32_t slots() const = 0;
    virtual hm_ocr_status_t health(uint32_t timeout_ms, std::string &err) = 0;
    virtual hm_ocr_status_t allgather(uint32_t slot,
                                      const uint64_t rank_offsets[kWorldSize],
                                      const uint64_t rank_bytes[kWorldSize],
                                      const void *local_src, void *full_dst,
                                      uint32_t timeout_ms, std::string &err) = 0;
};

class CropRankHandler {
public:
    virtual ~CropRankHandler() = default;
    virtual hm_ocr_status_t recognize(uint64_t owner_id,
                                      const hm_ocr_crop_input_t *crops, size_t n_crops,
                                      uint32_t timeout_ms, std::vector<DistributedResultItem> &out,
                                      std::string &err) = 0;
    virtual hm_ocr_status_t purge_owner(uint64_t owner_id, std::string &err) = 0;
};

struct DistributorConfig {
    uint32_t local_rank = 0u;
    uint32_t coordinator_rank = 0u;
    uint32_t transport_kind = HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2;
    uint32_t max_in_flight_crops = 1u;
    uint32_t max_message_bytes = 0u;
    std::array<uint64_t, kWorldSize> expected_identity{};
    std::shared_ptr<CropTransport> transport;
    std::shared_ptr<CropRankHandler> handler;
    CropModelShape shape{};
    std::vector<CpuRankDescriptor> ranks;
    CropPlanPolicy policy{};
};

class CropDistributor {
public:
    static hm_ocr_status_t create(DistributorConfig config,
                                  std::unique_ptr<CropDistributor> &out,
                                  std::string &err);
    ~CropDistributor();
    CropDistributor(const CropDistributor &) = delete;
    CropDistributor &operator=(const CropDistributor &) = delete;

    hm_ocr_status_t recognize(uint64_t owner_id, const hm_ocr_crop_input_t *crops,
                              const hm_ocr_layout_region_t *regions_opt, size_t n_crops,
                              uint32_t timeout_ms, hm_ocr_result_t **out_result,
                              std::string &err);
    hm_ocr_status_t serve(uint32_t timeout_ms, std::string &err);
    hm_ocr_status_t purge_owner(uint64_t owner_id, uint32_t timeout_ms, std::string &err);

    struct Impl;

private:
    explicit CropDistributor(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::ocr::distributed
