#pragma once
#include "runtime_internal.hpp"

#include <functional>
#include <sys/types.h>

namespace hmrt {

// All integers are little endian. The first 4 KiB also holds the compressed
// Engram history and a bitmap of pages with exact DFly side-cache rows.
struct SnapshotHeader {
    char magic[4] = {'H','M','P','S'};
    uint32_t version = 1, header_bytes = 512, rank = 0, world_size = HM_ENGINE_WORLD_SIZE;
    uint32_t flags = 0, token_count = 0, pages_count = 0, prefix_state_bytes = 0, page_bytes = HM_KV_PAGE_BYTES;
    uint64_t scope_hash = 0;
    PrefixDigest model_manifest_sha256{}, index_config_sha256{}, chain_digest{}, payload_sha256{}, key{};
    uint64_t state_offset = 4096, pages_offset = 0, file_bytes = 0;
    uint8_t reserved[280]{};
};
static_assert(sizeof(SnapshotHeader) == 512 && offsetof(SnapshotHeader,state_offset) == 208);
struct SnapshotMeta {
    int64_t history[3]{};
    uint8_t side[kPageTableStride/8]{};
    uint8_t padding[3560-kPageTableStride/8]{};
    bool exact(unsigned i) const { return side[i/8] & (1u<<(i%8)); }
};
static_assert(sizeof(SnapshotMeta) == 3584);

bool snapshot_pages(std::span<const unsigned> free, unsigned cap, unsigned count,
                    const SnapshotMeta &meta, std::vector<unsigned> &pages);

struct SnapshotFiles {
    explicit SnapshotFiles(const char *path, const Engine &e, dev_t device = 0);
    ~SnapshotFiles();
    SnapshotFiles(const SnapshotFiles &) = delete;
    SnapshotFiles &operator=(const SnapshotFiles &) = delete;
    int root = -1;
    SnapshotHeader base;
    // Each rank has one writer. Only its current scope needs a generation.
    std::mutex publication;
    uint64_t writing_scope = 0, generation = 0;
    bool closed = false;
    void close_publication();
    bool purge(uint64_t scope);
    SnapshotHeader header(PrefixKey key, unsigned tokens, const SnapshotMeta &meta) const;
    using Transfer = std::function<bool(void *,size_t)>;
    bool save(SnapshotHeader h, SnapshotMeta meta, std::span<uint8_t> stage, const Transfer &pull);
    bool load(PrefixKey key, unsigned tokens, uint64_t budget, SnapshotMeta &meta,
              std::span<uint8_t> stage, const Transfer &push, uint64_t &bytes) const;
    std::vector<SnapshotHeader> scan(unsigned limit) const;
};

} // namespace hmrt
