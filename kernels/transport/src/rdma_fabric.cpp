#include "halomesh_transport.h"
#ifdef HALOMESH_ARMOR_DEDICATED_ROCE
#include "halomesh_armor_rdma.h"
#endif
#include "reduce3.hpp"
#include "rdma_runtime.hpp"
#include "worker_command.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <infiniband/verbs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <openssl/crypto.h>
#include <openssl/hmac.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using namespace hm_transport;

constexpr uint32_t kSlotFieldMask = 0xffu;
constexpr uint32_t kChunkFieldMask = 0x3fu;
constexpr uint32_t kOpFieldMask = 0x3u;
constexpr uint32_t kCqDepth = 4096;
constexpr uint32_t kMaxSendWr = 512;
constexpr uint32_t kMaxUnsignaledWr = HM_RDMA_SIGNAL_STRIDE;
constexpr uint64_t kDeadlineCheckMask = 1023u;
constexpr uint32_t kMinPortHealthIntervalMs = 100u;

bool is_one_round(uint32_t mode) {
    return mode == HM_RDMA_MODE_ONE_ROUND_FP32 || mode == HM_RDMA_MODE_ONE_ROUND_BF16 ||
           mode == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 ||
           mode == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
}

bool is_two_round(uint32_t mode) {
    return mode == HM_RDMA_MODE_TWO_ROUND_FP32 || mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ||
           mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG;
}

bool bf16_input(uint32_t mode) {
    return mode == HM_RDMA_MODE_ONE_ROUND_BF16 || mode == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 ||
           mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG;
}

bool bf16_output(uint32_t mode) {
    return mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG || mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG ||
           mode == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 ||
           mode == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
}

uint64_t now_ns() {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return UINT64_MAX;
    }
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

uint64_t sat_add(uint64_t a, uint64_t b) {
    if (a == UINT64_MAX || b > UINT64_MAX - a) {
        return UINT64_MAX;
    }
    return a + b;
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
    uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) {
        return true;
    }
    *out = a * b;
    return false;
}

void *alloc_aligned(size_t bytes) {
    void *ptr = nullptr;
    size_t rounded = bytes == 0 ? 4096 : (bytes + 4095) / 4096 * 4096;
    if (posix_memalign(&ptr, 4096, rounded) != 0) {
        return nullptr;
    }
    std::memset(ptr, 0, rounded);
    return ptr;
}

void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    asm volatile("" ::: "memory");
#endif
}

bool has_nul(const char *s, size_t n) {
    return std::memchr(s, '\0', n) != nullptr;
}

bool parse_ipv4_host(const char *text, uint32_t *out_host) {
    if (text == nullptr || !has_nul(text, 64)) {
        return false;
    }
    struct in_addr addr;
    if (inet_pton(AF_INET, text, &addr) != 1) {
        return false;
    }
    uint32_t v = ntohl(addr.s_addr);
    if (out_host) {
        *out_host = v;
    }
    return true;
}

bool ipv4_from_gid(const uint8_t gid[16], uint8_t out[4]) {
    for (int i = 0; i < 10; ++i) {
        if (gid[i] != 0) {
            return false;
        }
    }
    if (gid[10] != 0xff || gid[11] != 0xff) {
        return false;
    }
    std::memcpy(out, gid + 12, 4);
    return true;
}

bool getrandom_bytes(void *buf, size_t len) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = getrandom(p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

void write_u32_le(uint8_t *out, uint32_t v) {
    out[0] = static_cast<uint8_t>(v);
    out[1] = static_cast<uint8_t>(v >> 8);
    out[2] = static_cast<uint8_t>(v >> 16);
    out[3] = static_cast<uint8_t>(v >> 24);
}

void write_u64_le(uint8_t *out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out[i] = static_cast<uint8_t>(v >> (8 * i));
    }
}

uint32_t read_u32_le(const uint8_t *in) {
    return static_cast<uint32_t>(in[0]) | (static_cast<uint32_t>(in[1]) << 8) |
           (static_cast<uint32_t>(in[2]) << 16) | (static_cast<uint32_t>(in[3]) << 24);
}

uint64_t read_u64_le(const uint8_t *in) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(in[i]) << (8 * i);
    }
    return v;
}

bool parse_proc_route_iface(uint32_t peer_host, const char *netdev, bool require) {
    FILE *f = std::fopen("/proc/net/route", "r");
    if (!f) {
        return !require;
    }
    char line[512];
    if (!std::fgets(line, sizeof(line), f)) {
        std::fclose(f);
        return !require;
    }
    uint32_t best_mask = 0;
    bool found = false;
    bool best_is_netdev = false;
    bool default_is_netdev = false;
    while (std::fgets(line, sizeof(line), f)) {
        char iface[64];
        unsigned dest = 0;
        unsigned mask = 0;
        unsigned flags = 0;
        if (std::sscanf(line, "%63s %x %*x %x %*u %*u %*u %x", iface, &dest, &flags, &mask) != 4) {
            continue;
        }
        if ((flags & 0x1u) == 0) {
            continue;
        }
        uint32_t d = ntohl(dest);
        uint32_t m = ntohl(mask);
        bool same_dev = std::strcmp(iface, netdev) == 0;
        if (d == 0 && m == 0 && same_dev) {
            default_is_netdev = true;
        }
        if ((peer_host & m) == (d & m) && m >= best_mask) {
            if (m > best_mask || !found) {
                best_mask = m;
                best_is_netdev = same_dev;
                found = true;
            }
        }
    }
    std::fclose(f);
    if (default_is_netdev) {
        return false;
    }
    if (!found) {
        return !require;
    }
    return best_is_netdev;
}

bool netdev_local_ip_matches(const char *netdev, uint32_t local_host) {
    struct ifaddrs *list = nullptr;
    if (getifaddrs(&list) != 0) {
        return false;
    }
    bool ok = false;
    for (struct ifaddrs *it = list; it != nullptr; it = it->ifa_next) {
        if (!it->ifa_addr || it->ifa_addr->sa_family != AF_INET) {
            continue;
        }
        if (std::strcmp(it->ifa_name, netdev) != 0) {
            continue;
        }
        const struct sockaddr_in *sin = reinterpret_cast<const struct sockaddr_in *>(it->ifa_addr);
        if (ntohl(sin->sin_addr.s_addr) == local_host) {
            ok = true;
            break;
        }
    }
    freeifaddrs(list);
    return ok;
}

bool netdev_driver_matches(const char *netdev, const char *driver) {
    char path[256];
    std::snprintf(path, sizeof(path), "/sys/class/net/%s/device/driver", netdev);
    char target[512];
    ssize_t n = readlink(path, target, sizeof(target) - 1);
    if (n <= 0) {
        return false;
    }
    target[n] = '\0';
    const char *base = std::strrchr(target, '/');
    base = base ? base + 1 : target;
    return std::strcmp(base, driver) == 0;
}

// Bootstrap takes a fixed-size local_info, with no engine argument. Keep the
// additional keys bound to the live RX pool, never to a caller-owned pointer.
// Only setup and teardown touch this table. No lock spans network I/O.
static_assert(std::has_unique_object_representations_v<hm_rdma_local_info_t>);
struct BootstrapBinding {
    hm_rdma_local_info_t local{};
    hm_rdma_link_info_t peer[HM_RDMA_LINKS]{};
    OutputSlots local_output[HM_RDMA_LINKS]{}, peer_output[HM_RDMA_LINKS]{};
};
std::mutex bootstrap_mutex;
std::map<uint64_t, BootstrapBinding> bootstrap_links;

hm_transport_status_t set_fatal(hm_rdma_engine_t *engine, hm_transport_status_t status) {
    int expected = 0;
    engine->fatal_status.compare_exchange_strong(expected, static_cast<int>(status));
    return status;
}

hm_transport_status_t engine_health(const hm_rdma_engine_t *engine) {
    int value = engine->fatal_status.load(std::memory_order_acquire);
    if (value != 0) {
        return static_cast<hm_transport_status_t>(value);
    }
    return HM_TRANSPORT_OK;
}

struct ApiBusyGuard {
    hm_rdma_engine_t *engine = nullptr;
    bool locked = false;
    explicit ApiBusyGuard(hm_rdma_engine_t *e) : engine(e) {
        locked = !engine->api_busy.exchange(true, std::memory_order_acquire);
    }
    ~ApiBusyGuard() {
        if (locked) {
            engine->api_busy.store(false, std::memory_order_release);
        }
    }
};

void destroy_resources(hm_rdma_engine_t *engine) {
    if (engine == nullptr) {
        return;
    }
    if (engine->monitor_thread.joinable()) {
        engine->monitor_stop.store(true, std::memory_order_release);
        engine->monitor_thread.join();
    }
    {
        std::lock_guard<std::mutex> lock(bootstrap_mutex);
        bootstrap_links.erase(reinterpret_cast<uint64_t>(engine->links[0].rx_pool));
    }
    auto release = [engine](void *&pool) {
        if (!pool) return;
        OPENSSL_cleanse(pool, engine->pool_bytes);
        if (engine->free_pool) {
            engine->free_pool(pool, engine->pool_bytes, engine->alloc_ctx);
        } else {
            std::free(pool);
        }
        pool = nullptr;
    };
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        LinkRuntime &link = engine->links[i];
        for (uint32_t l = 0; l < HM_RDMA_MAX_LANES; ++l) {
            if (link.lanes[l].qp) {
                ibv_destroy_qp(link.lanes[l].qp);
                link.lanes[l].qp = nullptr;
            }
        }
        if (link.cq) {
            ibv_destroy_cq(link.cq);
            link.cq = nullptr;
        }
        auto deregister = [](ibv_mr *&mr) {
            if (mr && ibv_dereg_mr(mr) != 0)
                std::fprintf(stderr, "halomesh: ibv_dereg_mr failed during teardown\n");
            mr = nullptr;
        };
        for (auto &mr : link.mr_rx_slot) deregister(mr);
        for (auto &mr : link.mr_out_slot) deregister(mr);
        deregister(link.mr_tx);
        deregister(link.mr_credit_target);
        deregister(link.mr_credit_src);
        deregister(link.mr_dummy);
        deregister(link.mr_inline_rx);
        deregister(link.mr_inline_tx);
        if (link.pd) {
            ibv_dealloc_pd(link.pd);
            link.pd = nullptr;
        }
        if (link.ctx) {
            ibv_close_device(link.ctx);
            link.ctx = nullptr;
        }
        release(link.rx_pool);
        std::free(link.credit_target);
        std::free(link.credit_src);
        std::free(link.dummy);
        std::free(link.inline_rx);
        std::free(link.inline_rx_tx);
        link.credit_target = nullptr;
        link.credit_src = nullptr;
        link.dummy = nullptr;
        link.inline_rx = nullptr;
        link.inline_rx_tx = nullptr;
    }
    release(engine->tx_pool);
    release(engine->out_pool);
    if (engine->control_ring) {
        std::free(engine->control_ring);
        engine->control_ring = nullptr;
    }
}

hm_transport_status_t validate_link_cfg(const hm_rdma_link_config_t &cfg) {
    if (!has_nul(cfg.dev_name, sizeof(cfg.dev_name)) ||
        !has_nul(cfg.netdev, sizeof(cfg.netdev)) ||
        !has_nul(cfg.local_ip, sizeof(cfg.local_ip)) ||
        !has_nul(cfg.peer_ip, sizeof(cfg.peer_ip)) ||
        !has_nul(cfg.driver, sizeof(cfg.driver))) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (cfg.dev_name[0] == '\0' || cfg.netdev[0] == '\0' ||
        cfg.driver[0] == '\0' || cfg.port_num == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (std::strcmp(cfg.driver, "ice") != 0) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    if (std::strcmp(cfg.netdev, "lo") == 0) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    uint32_t local_host = 0;
    uint32_t peer_host = 0;
    if (!parse_ipv4_host(cfg.local_ip, &local_host) ||
        !parse_ipv4_host(cfg.peer_ip, &peer_host)) {
        return HM_TRANSPORT_E_INVALID;
    }
    hm_transport_status_t addr_st =
        hm_rdma_validate_fabric_addrs(cfg.local_ip, cfg.peer_ip, cfg.fabric_prefix_len);
    if (addr_st != HM_TRANSPORT_OK) {
        return addr_st;
    }
    if (!netdev_driver_matches(cfg.netdev, cfg.driver)) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    if (!parse_proc_route_iface(peer_host, cfg.netdev, true)) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    if (!netdev_local_ip_matches(cfg.netdev, local_host)) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    return HM_TRANSPORT_OK;
}

struct ibv_context *open_device_by_name(const char *name) {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
    int count = 0;
    struct ibv_device **list = ibv_get_device_list(&count);
    if (!list) {
        return nullptr;
    }
    struct ibv_context *ctx = nullptr;
    for (int i = 0; i < count; ++i) {
        const char *candidate = ibv_get_device_name(list[i]);
        if (candidate && std::strcmp(candidate, name) == 0) {
            ctx = ibv_open_device(list[i]);
            break;
        }
    }
    ibv_free_device_list(list);
    return ctx;
}

hm_transport_status_t query_and_validate_port(LinkRuntime &link) {
    struct ibv_port_attr attr;
    std::memset(&attr, 0, sizeof(attr));
    if (ibv_query_port(link.ctx, link.cfg.port_num, &attr) != 0) {
        return HM_TRANSPORT_E_RDMA_INIT;
    }
    if (attr.state != IBV_PORT_ACTIVE) {
        return HM_TRANSPORT_E_RDMA_PORT_DOWN;
    }
    if (attr.link_layer != IBV_LINK_LAYER_ETHERNET) {
        return HM_TRANSPORT_E_RDMA_INIT;
    }
    if (attr.max_mtu < IBV_MTU_4096 || attr.active_mtu != IBV_MTU_4096) {
        return HM_TRANSPORT_E_UNSUPPORTED_MTU;
    }
    if (static_cast<int>(link.cfg.gid_index) >= attr.gid_tbl_len) {
        return HM_TRANSPORT_E_GID_MISMATCH;
    }
    struct ibv_gid_entry entry;
    std::memset(&entry, 0, sizeof(entry));
    if (ibv_query_gid_ex(
            link.ctx, link.cfg.port_num, link.cfg.gid_index, &entry, 0) != 0) {
        return HM_TRANSPORT_E_GID_MISMATCH;
    }
    if (entry.gid_type != IBV_GID_TYPE_ROCE_V2) {
        return HM_TRANSPORT_E_GID_MISMATCH;
    }
    unsigned ndev = if_nametoindex(link.cfg.netdev);
    if (ndev == 0 || entry.ndev_ifindex != ndev) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    std::memcpy(link.gid, entry.gid.raw, 16);
    uint8_t gid_ipv4[4];
    if (!ipv4_from_gid(link.gid, gid_ipv4)) {
        return HM_TRANSPORT_E_GID_MISMATCH;
    }
    if (std::memcmp(gid_ipv4, link.local_ip, 4) != 0) {
        return HM_TRANSPORT_E_GID_MISMATCH;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t refill_rq(
    hm_rdma_engine_t *engine, LinkRuntime &link, uint32_t lane_index) {
    LaneRuntime &lane = link.lanes[lane_index];
    uint32_t missing = lane.rq_depth - lane.rq_outstanding;
    if (missing == 0) {
        return HM_TRANSPORT_OK;
    }
    uint32_t n = 0;
    for (uint32_t i = 0; i < missing && n < kMaxRecvDepth; ++i) {
        struct ibv_recv_wr &wr = lane.recv_wr[n];
        struct ibv_sge &sge = lane.recv_sge[n];
        std::memset(&wr, 0, sizeof(wr));
        std::memset(&sge, 0, sizeof(sge));
        sge.addr = reinterpret_cast<uint64_t>(link.dummy);
        sge.length = 16;
        sge.lkey = link.mr_dummy->lkey;
        wr.wr_id = n;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.next = (n + 1 < missing) ? &lane.recv_wr[n + 1] : nullptr;
        ++n;
    }
    struct ibv_recv_wr *bad = nullptr;
    if (ibv_post_recv(lane.qp, &lane.recv_wr[0], &bad) != 0) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
    }
    lane.rq_outstanding += n;
    return HM_TRANSPORT_OK;
}

uint32_t link_inline_limit(const hm_rdma_engine_t *engine, const LinkRuntime &link) {
    return std::min<uint32_t>(
        std::min(link.actual_inline, HM_RDMA_INLINE_MAX_BYTES),
        engine->cfg.inline_bytes);
}

bool lane_has_sq_headroom(const LaneRuntime &lane, uint32_t needed) {
    return lane.posted_wr_total - lane.completed_wr_total + needed <= kMaxSendWr;
}

hm_transport_status_t post_write_plan_to_lane(
    hm_rdma_engine_t *engine,
    LinkRuntime &link,
    uint32_t lane_index,
    const uint8_t *local_base,
    uint32_t lkey,
    uint64_t remote_base,
    uint32_t rkey,
    const hm_rdma_tile_plan_t &plan,
    uint8_t op,
    uint8_t slot,
    uint64_t seq,
    bool allow_inline) {
    if (lane_index >= link.qps || plan.count == 0 || plan.count > HM_RDMA_MAX_TILES) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
    }
    LaneRuntime &lane = link.lanes[lane_index];
    if (lane.qp == nullptr) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
    }
    if (lane.posted_wr_total - lane.completed_wr_total + plan.count > kMaxSendWr) {
        return set_fatal(engine, HM_TRANSPORT_E_CAPACITY);
    }
    for (uint32_t i = 0; i < plan.count; ++i) {
        uint32_t len = plan.length[i];
        uint64_t off = plan.offset[i];
        bool use_inline = allow_inline && len > 0 &&
                          len <= link_inline_limit(engine, link);
        uint32_t tag = hm_rdma_tag_encode(
            op, slot, static_cast<uint8_t>(i), static_cast<uint16_t>(seq & 0xffffu));
        struct ibv_send_wr &wr = lane.send_wr[i];
        struct ibv_sge &sge = lane.send_sge[i];
        std::memset(&wr, 0, sizeof(wr));
        std::memset(&sge, 0, sizeof(sge));
        sge.addr = reinterpret_cast<uint64_t>(local_base + off);
        sge.length = len;
        sge.lkey = lkey;
        wr.wr_id = ++lane.posted_wr_total;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        bool final_wr = (i + 1 == plan.count);
        bool signal = hm_rdma_signal_next(&lane.signal, final_wr ? 1 : 0) != 0;
        wr.send_flags = (use_inline ? IBV_SEND_INLINE : 0) |
                        (signal ? IBV_SEND_SIGNALED : 0);
        wr.imm_data = htonl(tag);
        wr.wr.rdma.remote_addr = remote_base + off;
        wr.wr.rdma.rkey = rkey;
        wr.next = (i + 1 < plan.count) ? &lane.send_wr[i + 1] : nullptr;
    }
    struct ibv_send_wr *bad = nullptr;
    if (ibv_post_send(lane.qp, &lane.send_wr[0], &bad) != 0) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t post_single_wr_to_lane(
    hm_rdma_engine_t *engine,
    LinkRuntime &link,
    uint32_t lane_index,
    const void *local_addr,
    uint32_t lkey,
    uint32_t length,
    uint64_t remote_addr,
    uint32_t rkey,
    uint8_t op,
    uint8_t slot,
    uint8_t chunk,
    uint64_t seq,
    bool allow_inline,
    bool signal = true) {
    if (lane_index >= link.qps || length == 0) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
    }
    LaneRuntime &lane = link.lanes[lane_index];
    if (lane.qp == nullptr) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
    }
    if (lane.posted_wr_total - lane.completed_wr_total + 1 > kMaxSendWr) {
        return set_fatal(engine, HM_TRANSPORT_E_CAPACITY);
    }
    bool use_inline = allow_inline && length <= link_inline_limit(engine, link);
    uint32_t tag = hm_rdma_tag_encode(op, slot, chunk, static_cast<uint16_t>(seq & 0xffffu));
    std::memset(&lane.send_wr[0], 0, sizeof(lane.send_wr[0]));
    std::memset(&lane.send_sge[0], 0, sizeof(lane.send_sge[0]));
    lane.send_sge[0].addr = reinterpret_cast<uint64_t>(local_addr);
    lane.send_sge[0].length = length;
    lane.send_sge[0].lkey = lkey;
    const bool do_signal =
        hm_rdma_signal_next(&lane.signal, signal ? 1 : 0) != 0;
    lane.send_wr[0].wr_id = ++lane.posted_wr_total;
    lane.send_wr[0].sg_list = &lane.send_sge[0];
    lane.send_wr[0].num_sge = 1;
    lane.send_wr[0].opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    lane.send_wr[0].send_flags = (use_inline ? IBV_SEND_INLINE : 0) |
                                 (do_signal ? IBV_SEND_SIGNALED : 0);
    lane.send_wr[0].imm_data = htonl(tag);
    lane.send_wr[0].wr.rdma.remote_addr = remote_addr;
    lane.send_wr[0].wr.rdma.rkey = rkey;
    lane.send_wr[0].next = nullptr;
    struct ibv_send_wr *bad = nullptr;
    if (ibv_post_send(lane.qp, &lane.send_wr[0], &bad) != 0) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t post_striped_region(
    hm_rdma_engine_t *engine,
    LinkRuntime &link,
    const uint8_t *local_base,
    uint32_t lkey,
    uint64_t remote_base,
    uint32_t rkey,
    const hm_rdma_stripe_plan_t &plan,
    uint8_t op,
    uint8_t slot,
    uint64_t seq,
    bool allow_inline) {
    for (uint32_t i = 0; i < plan.lanes; ++i) {
        if ((plan.active_mask & (1u << i)) == 0) {
            continue;
        }
        uint64_t off = plan.offset[i];
        uint64_t len64 = plan.offset[i + 1] - off;
        if (len64 == 0 || len64 > UINT32_MAX) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
        }
        hm_transport_status_t st = post_single_wr_to_lane(
            engine, link, i, local_base + off, lkey, static_cast<uint32_t>(len64),
            remote_base + off, rkey, op, slot, static_cast<uint8_t>(i), seq,
            allow_inline);
        if (st != HM_TRANSPORT_OK) {
            return st;
        }
    }
    return HM_TRANSPORT_OK;
}

template <int Batch = 32>
hm_transport_status_t process_link_completions(hm_rdma_engine_t *engine, uint32_t link_index) {
    LinkRuntime &link = engine->links[link_index];
    struct ibv_wc wc[Batch];
    int n = ibv_poll_cq(link.cq, Batch, wc);
    if (n < 0) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
    }
    uint32_t recv_consumed[HM_RDMA_MAX_LANES] = {0, 0, 0, 0};
    for (int i = 0; i < n; ++i) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            hm_transport_status_t code = HM_TRANSPORT_E_RDMA_QP;
            if (wc[i].status == IBV_WC_RETRY_EXC_ERR ||
                wc[i].status == IBV_WC_RNR_RETRY_EXC_ERR) {
                code = HM_TRANSPORT_E_RDMA_TIMEOUT;
            } else if (wc[i].status == IBV_WC_REM_ACCESS_ERR ||
                       wc[i].status == IBV_WC_LOC_PROT_ERR) {
                code = HM_TRANSPORT_E_RDMA_MR;
            }
            return set_fatal(engine, code);
        }
        uint32_t lane_index = UINT32_MAX;
        for (uint32_t l = 0; l < link.qps && l < HM_RDMA_MAX_LANES; ++l) {
            if (link.lanes[l].qp &&
                link.lanes[l].qp->qp_num == wc[i].qp_num) {
                lane_index = l;
                break;
            }
        }
        if (lane_index == UINT32_MAX) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
        }
        LaneRuntime &lane = link.lanes[lane_index];
        if (wc[i].opcode == IBV_WC_RDMA_WRITE) {
            lane.completed_wr_total = std::max(lane.completed_wr_total, wc[i].wr_id);
            continue;
        }
        if (wc[i].opcode != IBV_WC_RECV_RDMA_WITH_IMM) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
        }
        if (lane.rq_outstanding == 0) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
        }
        --lane.rq_outstanding;
        ++recv_consumed[lane_index];
        if ((wc[i].wc_flags & IBV_WC_WITH_IMM) == 0) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
        }
        uint32_t tag = ntohl(wc[i].imm_data);
        uint8_t op = 0, slot = 0, chunk = 0;
        uint16_t seq16 = 0;
        hm_rdma_tag_decode(tag, &op, &slot, &chunk, &seq16);
        if (op == HM_RDMA_TAG_OP_INLINE) {
            if (lane_index != 0 || slot != 0 || chunk != 0 ||
                wc[i].byte_len > HM_RDMA_INLINE_MAX_BYTES) {
                return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
            }
            hm_transport_status_t ist =
                hm_rdma_inline_accept(&link.inline_state, tag, wc[i].byte_len);
            if (ist != HM_TRANSPORT_OK) {
                return set_fatal(engine, ist);
            }
            continue;
        }
        hm_transport_status_t st = hm_rdma_rx_accept(
            &link.rx, lane_index, tag, wc[i].byte_len, engine->cfg.node_id,
            link.cfg.peer_id);
        if (st != HM_TRANSPORT_OK) {
            return set_fatal(engine, st);
        }
    }
    for (uint32_t l = 0; l < HM_RDMA_MAX_LANES; ++l) {
        if (recv_consumed[l] > 0) {
            hm_transport_status_t st = refill_rq(engine, link, l);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
        }
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t poll_all_links(hm_rdma_engine_t *engine) {
    hm_transport_status_t health = engine_health(engine);
    if (health != HM_TRANSPORT_OK) {
        return health;
    }
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        hm_transport_status_t st = process_link_completions(engine, i);
        if (st != HM_TRANSPORT_OK) {
            return st;
        }
    }
    return HM_TRANSPORT_OK;
}

template <typename Pred>
hm_transport_status_t wait_links(
    hm_rdma_engine_t *engine, uint64_t deadline, Pred pred) {
    uint64_t spins = 0;
    for (;;) {
        hm_transport_status_t st = poll_all_links(engine);
        if (st != HM_TRANSPORT_OK) {
            return st;
        }
        if (pred()) {
            return HM_TRANSPORT_OK;
        }
        if ((spins & kDeadlineCheckMask) == 0 && now_ns() >= deadline) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_TIMEOUT);
        }
        ++spins;
        cpu_relax();
    }
}

// Keep the eager sends and original poll loop until only rank zero is missing
// and both signaled writes have retired. Then a command may be followed by
// plan DATA on lane zero and early collective DATA on the other worker's CQ.
template <typename Pred>
hm_transport_status_t wait_worker_command(
    hm_rdma_engine_t *engine, uint64_t start, uint64_t deadline, uint32_t length,
    uint32_t step_command, Pred ready) {
    constexpr uint64_t spin_ns = 50000, sleep_ns = 100000;
    const uint32_t root = engine->peer_link[0];
    const uint64_t seq = engine->next_inline_seq;
    const auto &command = engine->links[root];
    const auto &peer = engine->links[1 - root];
    const uint64_t spin_end = sat_add(start, spin_ns);
    auto st = wait_links(engine, deadline, [&] {
        if (ready()) return true;
        if (command.inline_state.mailbox_ready[seq & 1] ||
            !hm_rdma_inline_ready(&peer.inline_state, seq, length)) return false;
        for (const auto &link : engine->links) {
            const auto &lane = link.lanes[0];
            if (lane.completed_wr_total != lane.posted_wr_total) return false;
        }
        return now_ns() >= spin_end;
    });
    if (st != HM_TRANSPORT_OK || ready()) return st;
    for (;;) {
        const uint64_t now = now_ns();
        if (now >= deadline) return set_fatal(engine, HM_TRANSPORT_E_RDMA_TIMEOUT);
        const uint64_t wake = std::min(deadline, sat_add(now, sleep_ns));
        const timespec ts{time_t(wake / 1000000000), long(wake % 1000000000)};
        int err = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);
        if (err && err != EINTR) return set_fatal(engine, HM_TRANSPORT_E_FATAL);
        st = engine_health(engine);
        if (st != HM_TRANSPORT_OK) return st;
        st = process_link_completions<1>(engine, root);
        if (st != HM_TRANSPORT_OK) return st;
        if (now_ns() >= deadline) return set_fatal(engine, HM_TRANSPORT_E_RDMA_TIMEOUT);
        if (command.inline_state.mailbox_ready[seq & 1]) {
            // Leave both queues at the step boundary until broadcast publishes
            // its receive plan. Other commands still drain both CQs for errors.
            auto *record = command.inline_rx + (seq & 1) * HM_RDMA_INLINE_MAX_BYTES;
            if (ready() && !std::memcmp(record, &step_command, sizeof(step_command)))
                return engine_health(engine);
            return wait_links(engine, deadline, ready);
        }
        st = process_link_completions(engine, 1 - root);
        if (st != HM_TRANSPORT_OK) return st;
    }
}

uint8_t *tx_slot_ptr(hm_rdma_engine_t *engine, uint64_t slot) {
    return static_cast<uint8_t *>(engine->tx_pool) +
           (slot % engine->cfg.slots) * engine->slot_stride;
}

uint8_t *out_slot_ptr(hm_rdma_engine_t *engine, uint32_t slot) {
    return static_cast<uint8_t *>(engine->out_pool) +
           static_cast<uint64_t>(slot) * engine->slot_stride;
}

uint8_t *rx_slot_ptr(hm_rdma_engine_t *engine, uint32_t link_index, uint32_t slot) {
    LinkRuntime &link = engine->links[link_index];
    return static_cast<uint8_t *>(link.rx_pool) +
           static_cast<uint64_t>(slot) * engine->slot_stride;
}

void monitor_main(hm_rdma_engine_t *engine) {
    const uint32_t period_ms =
        engine->cfg.watchdog_period_ms == 0 ? 5 : engine->cfg.watchdog_period_ms;
    const uint64_t health_interval_ns =
        static_cast<uint64_t>(std::max(period_ms, kMinPortHealthIntervalMs)) * 1000000ULL;
    uint64_t next_health_ns = sat_add(now_ns(), health_interval_ns);
    while (!engine->monitor_stop.load(std::memory_order_acquire)) {
        struct pollfd fds[HM_RDMA_LINKS];
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            fds[i].fd = engine->links[i].ctx ? engine->links[i].ctx->async_fd : -1;
            fds[i].events = POLLIN;
            fds[i].revents = 0;
        }
        int pr = poll(fds, HM_RDMA_LINKS, static_cast<int>(period_ms));
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            set_fatal(engine, HM_TRANSPORT_E_RDMA_INIT);
            break;
        }
        if (pr > 0) {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                if (fds[i].revents & POLLNVAL) {
                    set_fatal(engine, HM_TRANSPORT_E_RDMA_INIT);
                    break;
                }
                if ((fds[i].revents & (POLLIN | POLLERR | POLLHUP)) == 0) {
                    continue;
                }
                /*
                 * async_fd is O_NONBLOCK (set at create), so draining to EAGAIN
                 * cannot stall shutdown if a benign event is followed by idle.
                 */
                for (;;) {
                    struct ibv_async_event event;
                    std::memset(&event, 0, sizeof(event));
                    if (ibv_get_async_event(engine->links[i].ctx, &event) != 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        if (errno != EAGAIN && errno != EWOULDBLOCK) {
                            set_fatal(engine, HM_TRANSPORT_E_RDMA_INIT);
                        }
                        break;
                    }
                    bool fatal = false;
                    switch (event.event_type) {
                        case IBV_EVENT_PORT_ERR:
                            set_fatal(engine, HM_TRANSPORT_E_RDMA_PORT_DOWN);
                            fatal = true;
                            break;
                        case IBV_EVENT_DEVICE_FATAL:
                        case IBV_EVENT_QP_FATAL:
                        case IBV_EVENT_QP_REQ_ERR:
                        case IBV_EVENT_QP_ACCESS_ERR:
                        case IBV_EVENT_CQ_ERR:
                            set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
                            fatal = true;
                            break;
                        case IBV_EVENT_GID_CHANGE:
                            set_fatal(engine, HM_TRANSPORT_E_GID_MISMATCH);
                            fatal = true;
                            break;
                        default:
                            break;
                    }
                    ibv_ack_async_event(&event);
                    if (fatal) {
                        break;
                    }
                }
                if (engine_health(engine) != HM_TRANSPORT_OK) {
                    break;
                }
            }
        }
        if (engine_health(engine) != HM_TRANSPORT_OK) {
            break;
        }
        const uint64_t now = now_ns();
        if (now >= next_health_ns) {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                struct ibv_port_attr attr;
                std::memset(&attr, 0, sizeof(attr));
                if (ibv_query_port(engine->links[i].ctx,
                                   engine->links[i].cfg.port_num, &attr) != 0 ||
                    attr.state != IBV_PORT_ACTIVE) {
                    set_fatal(engine, HM_TRANSPORT_E_RDMA_PORT_DOWN);
                    break;
                }
            }
            next_health_ns = sat_add(now, health_interval_ns);
        }
    }
}

void fill_link_info_common(const LinkRuntime &link, uint64_t slot_stride, uint32_t slots,
                           uint32_t max_payload, hm_rdma_link_info_t &li) {
    li.peer_id = link.cfg.peer_id;
    li.qps_per_peer = link.qps;
    li.qpn = link.qps > 0 && link.lanes[0].qp ? link.lanes[0].qp->qp_num : 0;
    li.psn = link.qps > 0 ? link.lanes[0].psn : 0;
    for (uint32_t l = 0; l < HM_RDMA_MAX_LANES; ++l) {
        li.lane_qpn[l] = (l < link.qps && link.lanes[l].qp)
                             ? link.lanes[l].qp->qp_num
                             : 0;
        li.lane_psn[l] = l < link.qps ? link.lanes[l].psn : 0;
    }
    li.rkey_rx = link.mr_rx_slot[0] ? link.mr_rx_slot[0]->rkey : 0;
    li.rkey_credit = link.mr_credit_target ? link.mr_credit_target->rkey : 0;
    li.rkey_inline = link.mr_inline_rx ? link.mr_inline_rx->rkey : 0;
    li.rx_base = reinterpret_cast<uint64_t>(link.rx_pool);
    li.credit_base = reinterpret_cast<uint64_t>(link.credit_target);
    li.inline_base = reinterpret_cast<uint64_t>(link.inline_rx);
    li.slot_stride = slot_stride;
    li.credit_stride = kCreditStride;
    li.slots = slots;
    li.max_payload_bytes = max_payload;
    li.max_inline_data = link.actual_inline;
    std::memcpy(li.gid, link.gid, 16);
    li.gid_index = link.cfg.gid_index;
    for (uint32_t s = 0; s < slots && s < HM_RDMA_MAX_SLOTS; ++s) {
        li.rkey_rx_slot[s] = link.mr_rx_slot[s] ? link.mr_rx_slot[s]->rkey : 0;
    }
}

void fill_hello(const hm_rdma_config_t &cfg, uint32_t link_index,
                const hm_rdma_link_info_t &li, hm_rdma_hello_t *out) {
    std::memset(out, 0, sizeof(*out));
    out->magic = HM_RDMA_HELLO_MAGIC;
    out->version = kBootstrapVersion;
    out->node_id = cfg.node_id;
    out->peer_id = cfg.links[link_index].peer_id;
    out->link_index = link_index;
    out->qpn = li.qpn;
    out->psn = li.psn;
    out->gid_index = li.gid_index;
    out->gid_type = IBV_GID_TYPE_ROCE_V2;
    out->active_mtu = li.active_mtu;
    out->slots = li.slots;
    out->max_payload_bytes = li.max_payload_bytes;
    out->max_inline_data = li.max_inline_data;
    out->qps_per_peer = li.qps_per_peer;
    for (uint32_t l = 0; l < HM_RDMA_MAX_LANES; ++l) {
        out->lane_qpn[l] = li.lane_qpn[l];
        out->lane_psn[l] = li.lane_psn[l];
    }
    out->slot_stride = li.slot_stride;
    out->credit_stride = li.credit_stride;
    out->rx_base = li.rx_base;
    out->credit_base = li.credit_base;
    out->rkey_credit = li.rkey_credit;
    out->rkey_inline = li.rkey_inline;
    out->inline_base = li.inline_base;
    for (uint32_t s = 0; s < HM_RDMA_MAX_SLOTS; ++s) {
        out->rkey_rx_slot[s] = li.rkey_rx_slot[s];
    }
    std::memcpy(out->gid, li.gid, 16);
    std::snprintf(out->dev_name, sizeof(out->dev_name), "%s", cfg.links[link_index].dev_name);
    std::snprintf(out->netdev, sizeof(out->netdev), "%s", cfg.links[link_index].netdev);
    std::snprintf(out->local_ip, sizeof(out->local_ip), "%s", cfg.links[link_index].local_ip);
    std::snprintf(out->peer_ip, sizeof(out->peer_ip), "%s", cfg.links[link_index].peer_ip);
}

bool hello_to_link_info(const hm_rdma_hello_t &h, uint32_t local_node_id,
                        hm_rdma_link_info_t *li) {
    if (h.node_id >= HM_RDMA_WORLD_SIZE || h.peer_id != local_node_id ||
        h.link_index >= HM_RDMA_LINKS || h.qpn == 0 || h.qpn > 0xffffffu ||
        h.psn > 0xffffffu ||
        (h.qps_per_peer != 1u && h.qps_per_peer != 2u && h.qps_per_peer != 4u) ||
        h.slots == 0 || h.slots > HM_RDMA_MAX_SLOTS ||
        h.slot_stride == 0 || h.credit_stride < kCreditStride ||
        h.rkey_credit == 0 || h.rkey_inline == 0 || h.inline_base == 0 ||
        h.gid_type != IBV_GID_TYPE_ROCE_V2 || h.active_mtu != IBV_MTU_4096) {
        return false;
    }
    for (uint32_t l = 0; l < HM_RDMA_MAX_LANES; ++l) {
        if (l < h.qps_per_peer) {
            if (h.lane_qpn[l] == 0 || h.lane_qpn[l] > 0xffffffu ||
                h.lane_psn[l] > 0xffffffu) {
                return false;
            }
        } else if (h.lane_qpn[l] != 0 || h.lane_psn[l] != 0) {
            return false;
        }
    }
    if (h.lane_qpn[0] != h.qpn || h.lane_psn[0] != h.psn) {
        return false;
    }
    for (uint32_t s = 0; s < h.slots; ++s) {
        if (h.rkey_rx_slot[s] == 0) {
            return false;
        }
    }
    std::memset(li, 0, sizeof(*li));
    li->peer_id = local_node_id;
    li->qps_per_peer = h.qps_per_peer;
    li->qpn = h.qpn;
    li->psn = h.psn;
    for (uint32_t l = 0; l < HM_RDMA_MAX_LANES; ++l) {
        li->lane_qpn[l] = h.lane_qpn[l];
        li->lane_psn[l] = h.lane_psn[l];
    }
    li->rkey_rx = h.rkey_rx_slot[0];
    li->rkey_credit = h.rkey_credit;
    li->rkey_inline = h.rkey_inline;
    li->rx_base = h.rx_base;
    li->credit_base = h.credit_base;
    li->inline_base = h.inline_base;
    li->slot_stride = h.slot_stride;
    li->credit_stride = h.credit_stride;
    li->slots = h.slots;
    li->max_payload_bytes = h.max_payload_bytes;
    li->active_mtu = h.active_mtu;
    li->max_inline_data = h.max_inline_data;
    li->gid_index = h.gid_index;
    std::memcpy(li->gid, h.gid, 16);
    for (uint32_t s = 0; s < h.slots; ++s) {
        li->rkey_rx_slot[s] = h.rkey_rx_slot[s];
    }
    return true;
}

void hmac_sha256(const uint8_t key[HM_RDMA_KEY_BYTES], const uint8_t *msg, size_t len,
                 uint8_t out[HM_RDMA_MAC_BYTES]) {
    unsigned int out_len = 0;
    HMAC(EVP_sha256(), key, HM_RDMA_KEY_BYTES, msg, len, out, &out_len);
}

/* Socket handshake helpers with bounded deadlines and exact fabric binding. */
struct SocketDeadline {
    int fd = -1;
    uint64_t deadline = 0;
};

int wait_fd(int fd, short events, uint64_t deadline) {
    for (;;) {
        uint64_t now = now_ns();
        if (now >= deadline) {
            return -ETIMEDOUT;
        }
        uint64_t rem_ns = deadline - now;
        int timeout_ms = static_cast<int>((rem_ns + 999999ULL) / 1000000ULL);
        if (timeout_ms > 30000) {
            timeout_ms = 30000;
        }
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = events;
        pfd.revents = 0;
        int rc = poll(&pfd, 1, timeout_ms);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -errno;
        }
        if (rc == 0) {
            continue;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            return -EIO;
        }
        return 0;
    }
}

bool send_all_deadline(int fd, const void *buf, size_t len, uint64_t deadline) {
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
    while (sent < len) {
        int w = wait_fd(fd, POLLOUT, deadline);
        if (w != 0) {
            return false;
        }
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_exact_deadline(int fd, void *buf, size_t len, uint64_t deadline) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < len) {
        int w = wait_fd(fd, POLLIN, deadline);
        if (w != 0) {
            return false;
        }
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

bool bind_socket_fabric(int fd, const hm_rdma_link_config_t &cfg, uint32_t local_host,
                        uint16_t port, bool listen_mode) {
    if (setsockopt(fd, SOL_SOCKET, SO_BINDTODEVICE, cfg.netdev,
                   static_cast<socklen_t>(std::strlen(cfg.netdev) + 1)) != 0) {
        return false;
    }
    int one = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
        return false;
    }
    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(local_host);
    if (listen_mode) {
        if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0) {
            return false;
        }
        if (bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0 ||
            listen(fd, 1) != 0) {
            return false;
        }
        return true;
    }
    return bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0;
}

bool sockaddr_ipv4_matches(const struct sockaddr_in &a, uint32_t host_addr) {
    return a.sin_family == AF_INET && ntohl(a.sin_addr.s_addr) == host_addr;
}

hm_transport_status_t handshake_one_link(
    const hm_rdma_config_t &cfg,
    uint32_t link_index,
    const BootstrapHello &local_hello,
    const uint8_t key[HM_RDMA_KEY_BYTES],
    uint32_t timeout_ms, uint16_t port,
    BootstrapHello *peer_hello_out) {
    const hm_rdma_link_config_t &lc = cfg.links[link_index];
    uint32_t local_host = 0, peer_host = 0;
    if (!parse_ipv4_host(lc.local_ip, &local_host) ||
        !parse_ipv4_host(lc.peer_ip, &peer_host)) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t deadline = sat_add(now_ns(), static_cast<uint64_t>(timeout_ms) * 1000000ULL);
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return HM_TRANSPORT_E_HANDSHAKE;
    }
    bool listener = cfg.node_id < lc.peer_id;
    uint16_t bind_port = listener ? port : 0;
    if (!bind_socket_fabric(fd, lc, local_host, bind_port, listener)) {
        close(fd);
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    if (listener) {
        int w = wait_fd(fd, POLLIN, deadline);
        if (w != 0) {
            close(fd);
            return HM_TRANSPORT_E_HANDSHAKE;
        }
        struct sockaddr_in peer_addr;
        socklen_t peer_len = sizeof(peer_addr);
        int cfd = accept(fd, reinterpret_cast<struct sockaddr *>(&peer_addr), &peer_len);
        if (cfd >= 0) {
            int cfd_flags = fcntl(cfd, F_GETFD, 0);
            if (cfd_flags >= 0) {
                fcntl(cfd, F_SETFD, cfd_flags | FD_CLOEXEC);
            }
        }
        close(fd);
        if (cfd < 0) {
            return HM_TRANSPORT_E_HANDSHAKE;
        }
        if (!sockaddr_ipv4_matches(peer_addr, peer_host)) {
            close(cfd);
            return HM_TRANSPORT_E_CONFINEMENT;
        }
        fd = cfd;
    } else {
        struct sockaddr_in addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = htonl(peer_host);
        int flags = 0;
        for (;;) {
            flags = fcntl(fd, F_GETFL, 0);
            if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
                close(fd);
                return HM_TRANSPORT_E_HANDSHAKE;
            }
            int rc = connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr));
            int err = 0;
            if (rc == 0) {
                break;
            }
            if (errno == EINPROGRESS) {
                int w = wait_fd(fd, POLLOUT, deadline);
                if (w != 0 && w != -EIO) {
                    close(fd);
                    return HM_TRANSPORT_E_HANDSHAKE;
                }
                socklen_t sl = sizeof(err);
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &sl) != 0) {
                    close(fd);
                    return HM_TRANSPORT_E_HANDSHAKE;
                }
                if (w == 0 && err == 0) {
                    break;
                }
            } else {
                err = errno;
            }
            close(fd);
            bool retryable = (err == ECONNREFUSED || err == EAGAIN || err == ENETUNREACH ||
                              err == EHOSTUNREACH);
            if (!retryable || now_ns() >= deadline) {
                return HM_TRANSPORT_E_HANDSHAKE;
            }
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 10000000L; /* 10 ms bootstrap retry backoff (setup path only) */
            nanosleep(&ts, nullptr);
            if (now_ns() >= deadline) {
                return HM_TRANSPORT_E_HANDSHAKE;
            }
            fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if (fd < 0) {
                return HM_TRANSPORT_E_HANDSHAKE;
            }
            if (!bind_socket_fabric(fd, lc, local_host, 0, false)) {
                close(fd);
                return HM_TRANSPORT_E_CONFINEMENT;
            }
        }
        struct sockaddr_in local_addr;
        socklen_t ll = sizeof(local_addr);
        if (getsockname(fd, reinterpret_cast<struct sockaddr *>(&local_addr), &ll) != 0 ||
            !sockaddr_ipv4_matches(local_addr, local_host)) {
            close(fd);
            return HM_TRANSPORT_E_CONFINEMENT;
        }
        if (fcntl(fd, F_SETFL, flags) != 0) {
            close(fd);
            return HM_TRANSPORT_E_HANDSHAKE;
        }
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    BootstrapFrame local_bytes, peer_bytes;
    if (!local_hello.encode(local_bytes) ||
        !send_all_deadline(fd, local_bytes.data(), local_bytes.size(), deadline) ||
        !recv_exact_deadline(fd, peer_bytes.data(), peer_bytes.size(), deadline)) {
        close(fd);
        return HM_TRANSPORT_E_HANDSHAKE;
    }
    BootstrapHello peer;
    if (!peer.decode(peer_bytes) || peer.header.node_id != lc.peer_id ||
        peer.header.peer_id != cfg.node_id || peer.header.key_id != local_hello.header.key_id ||
        peer.header.slots != cfg.slots || peer.header.max_payload_bytes != cfg.max_payload_bytes ||
        peer.header.qps_per_peer != cfg.qps_per_peer) {
        close(fd);
        return HM_TRANSPORT_E_AUTH;
    }
    // Authenticate the exact bytes in sender-first order in each direction.
    uint8_t our_mac[HM_RDMA_MAC_BYTES], expected[HM_RDMA_MAC_BYTES], peer_mac[HM_RDMA_MAC_BYTES];
    if (!bootstrap_mac(key, local_bytes, peer_bytes, our_mac) ||
        !bootstrap_mac(key, peer_bytes, local_bytes, expected) ||
        !send_all_deadline(fd, our_mac, sizeof(our_mac), deadline) ||
        !recv_exact_deadline(fd, peer_mac, sizeof(peer_mac), deadline) ||
        CRYPTO_memcmp(expected, peer_mac, sizeof(peer_mac)) != 0) {
        close(fd);
        return HM_TRANSPORT_E_AUTH;
    }
    close(fd);
    *peer_hello_out = peer;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t decode_hello_header(const uint8_t *bytes, uint32_t version,
                                          hm_rdma_hello_t *out_hello) {
    hm_rdma_hello_t h;
    std::memset(&h, 0, sizeof(h));
    const uint8_t *p = bytes;
    auto get32 = [&]() -> uint32_t { uint32_t v = read_u32_le(p); p += 4; return v; };
    auto get64 = [&]() -> uint64_t { uint64_t v = read_u64_le(p); p += 8; return v; };
    h.magic = get32();
    h.version = get32();
    h.node_id = get32();
    h.peer_id = get32();
    h.link_index = get32();
    h.qpn = get32();
    h.psn = get32();
    h.gid_index = get32();
    h.gid_type = get32();
    h.active_mtu = get32();
    h.slots = get32();
    h.max_payload_bytes = get32();
    h.max_inline_data = get32();
    h.hello_reserved = get32();
    h.qps_per_peer = get32();
    for (uint32_t i = 0; i < HM_RDMA_MAX_LANES; ++i) {
        h.lane_qpn[i] = get32();
    }
    for (uint32_t i = 0; i < HM_RDMA_MAX_LANES; ++i) {
        h.lane_psn[i] = get32();
    }
    h.slot_stride = get64();
    h.credit_stride = get64();
    h.rx_base = get64();
    h.credit_base = get64();
    h.rkey_credit = get32();
    h.rkey_inline = get32();
    h.inline_base = get64();
    for (uint32_t i = 0; i < HM_RDMA_MAX_SLOTS; ++i) {
        h.rkey_rx_slot[i] = get32();
    }
    std::memcpy(h.gid, p, 16);
    p += 16;
    std::memcpy(h.nonce, p, HM_RDMA_NONCE_BYTES);
    p += HM_RDMA_NONCE_BYTES;
    auto get_str = [&](char *dst, size_t cap) -> bool {
        if (std::memchr(p, '\0', cap) == nullptr) {
            return false;
        }
        std::memcpy(dst, p, cap);
        p += cap;
        return true;
    };
    if (!get_str(h.dev_name, sizeof(h.dev_name)) ||
        !get_str(h.netdev, sizeof(h.netdev)) ||
        !get_str(h.local_ip, sizeof(h.local_ip)) ||
        !get_str(h.peer_ip, sizeof(h.peer_ip))) {
        return HM_TRANSPORT_E_INVALID;
    }
    h.key_id = get32();
    if (p != bytes + HM_RDMA_HELLO_BYTES || h.magic != HM_RDMA_HELLO_MAGIC ||
        h.version != version || h.node_id >= HM_RDMA_WORLD_SIZE ||
        h.peer_id >= HM_RDMA_WORLD_SIZE || h.node_id == h.peer_id ||
        h.link_index >= HM_RDMA_LINKS || h.slots == 0 || h.slots > HM_RDMA_MAX_SLOTS ||
        h.max_payload_bytes == 0 || h.max_payload_bytes > HM_RDMA_MAX_PAYLOAD_BYTES ||
        h.gid_type != IBV_GID_TYPE_ROCE_V2 || h.active_mtu != IBV_MTU_4096 ||
        (h.qps_per_peer != 1u && h.qps_per_peer != 2u && h.qps_per_peer != 4u) ||
        h.qpn == 0 || h.qpn > 0xffffffu || h.psn > 0xffffffu ||
        h.qpn != h.lane_qpn[0] || h.psn != h.lane_psn[0] ||
        h.hello_reserved != 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    for (uint32_t l = 0; l < HM_RDMA_MAX_LANES; ++l) {
        if (l < h.qps_per_peer) {
            if (h.lane_qpn[l] == 0 || h.lane_qpn[l] > 0xffffffu ||
                h.lane_psn[l] > 0xffffffu) {
                return HM_TRANSPORT_E_INVALID;
            }
        } else if (h.lane_qpn[l] != 0 || h.lane_psn[l] != 0) {
            return HM_TRANSPORT_E_INVALID;
        }
    }
    *out_hello = h;
    return HM_TRANSPORT_OK;
}

bool valid_regions(const BootstrapHello &hello) {
    const auto &h = hello.header;
    const auto &out = hello.output;
    if (h.slots < 2 || h.slots > HM_RDMA_MAX_SLOTS || !h.max_payload_bytes ||
        h.max_payload_bytes > HM_RDMA_MAX_PAYLOAD_BYTES || h.max_payload_bytes % 4 ||
        h.slot_stride != align_up(h.max_payload_bytes, 4096) || h.credit_stride != kCreditStride ||
        !h.rkey_credit || !h.rkey_inline || h.rkey_credit == h.rkey_inline) return false;
    // Both pools use the same page-aligned stride. No slot includes its padding.
    const uint64_t span = h.slots * h.slot_stride;
    const uint64_t bases[] = {h.rx_base, out.out_base, h.credit_base, h.inline_base};
    const uint64_t sizes[] = {span, span, kCreditStride, 2 * HM_RDMA_INLINE_MAX_BYTES};
    for (unsigned i = 0; i < 4; ++i) {
        if (!bases[i] || bases[i] % 4096 || bases[i] > (1ULL << 56) - sizes[i]) return false;
        for (unsigned j = 0; j < i; ++j)
            if (bases[i] < bases[j] + sizes[j] && bases[j] < bases[i] + sizes[i]) return false;
    }
    uint32_t keys[2 * HM_RDMA_MAX_SLOTS + 2] = {h.rkey_credit, h.rkey_inline};
    for (uint32_t s = 0; s < HM_RDMA_MAX_SLOTS; ++s) {
        if (s >= h.slots) {
            if (h.rkey_rx_slot[s] || out.rkey_out_slot[s]) return false;
            continue;
        }
        if (!h.rkey_rx_slot[s] || !out.rkey_out_slot[s]) return false;
        keys[2 + s * 2] = h.rkey_rx_slot[s];
        keys[3 + s * 2] = out.rkey_out_slot[s];
    }
    auto end = keys + 2 + h.slots * 2;
    std::sort(keys, end);
    return std::adjacent_find(keys, end) == end;
}

}  // namespace

namespace hm_transport {

bool BootstrapHello::encode(BootstrapFrame &frame) const {
    hm_rdma_hello_t checked;
    if (!valid_regions(*this) || hm_rdma_hello_encode(&header, frame.data()) != HM_TRANSPORT_OK ||
        decode_hello_header(frame.data(), kBootstrapVersion, &checked) != HM_TRANSPORT_OK)
        return false;
    uint8_t *p = frame.data() + HM_RDMA_HELLO_BYTES;
    write_u64_le(p, output.out_base);
    for (uint32_t s = 0; s < HM_RDMA_MAX_SLOTS; ++s)
        write_u32_le(p + 8 + 4 * s, output.rkey_out_slot[s]);
    return true;
}

bool BootstrapHello::decode(const BootstrapFrame &frame) {
    if (decode_hello_header(frame.data(), kBootstrapVersion, &header) != HM_TRANSPORT_OK)
        return false;
    const uint8_t *p = frame.data() + HM_RDMA_HELLO_BYTES;
    output.out_base = read_u64_le(p);
    for (uint32_t s = 0; s < HM_RDMA_MAX_SLOTS; ++s)
        output.rkey_out_slot[s] = read_u32_le(p + 8 + 4 * s);
    return valid_regions(*this);
}

bool bootstrap_mac(const uint8_t key[HM_RDMA_KEY_BYTES], const BootstrapFrame &sender,
                   const BootstrapFrame &receiver, uint8_t mac[HM_RDMA_MAC_BYTES]) {
    constexpr char prefix[] = "halomesh-rdma-v2.2-auth";
    constexpr size_t start = sizeof(prefix) - 1;
    uint8_t msg[start + 2 * std::tuple_size_v<BootstrapFrame>];
    std::memcpy(msg, prefix, start);
    std::memcpy(msg + start, sender.data(), sender.size());
    std::memcpy(msg + start + sender.size(), receiver.data(), receiver.size());
    unsigned int len = 0;
    return HMAC(EVP_sha256(), key, HM_RDMA_KEY_BYTES, msg, sizeof(msg), mac, &len) &&
           len == HM_RDMA_MAC_BYTES;
}

}  // namespace hm_transport

extern "C" {

uint32_t hm_rdma_tag_encode(uint8_t op, uint8_t slot, uint8_t chunk, uint16_t seq_low16) {
    return (static_cast<uint32_t>(op & kOpFieldMask) << 30) |
           (static_cast<uint32_t>(slot & kSlotFieldMask) << 22) |
           (static_cast<uint32_t>(chunk & kChunkFieldMask) << 16) |
           static_cast<uint32_t>(seq_low16);
}

void hm_rdma_tag_decode(uint32_t tag, uint8_t *op, uint8_t *slot, uint8_t *chunk,
                        uint16_t *seq_low16) {
    if (op) {
        *op = static_cast<uint8_t>((tag >> 30) & kOpFieldMask);
    }
    if (slot) {
        *slot = static_cast<uint8_t>((tag >> 22) & kSlotFieldMask);
    }
    if (chunk) {
        *chunk = static_cast<uint8_t>((tag >> 16) & kChunkFieldMask);
    }
    if (seq_low16) {
        *seq_low16 = static_cast<uint16_t>(tag & 0xffffu);
    }
}

int hm_rdma_select_protocol(uint64_t payload_bytes, uint64_t threshold_bytes) {
    if (payload_bytes == 0) {
        return -1;
    }
    if (payload_bytes <= threshold_bytes || payload_bytes < 192) {
        return 0;
    }
    return 1;
}

hm_transport_status_t hm_rdma_shard_bounds(uint64_t payload_bytes, uint64_t bounds[4]) {
    if (bounds == nullptr || payload_bytes == 0 || payload_bytes > UINT64_MAX - 63) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t blocks = (payload_bytes + 63) / 64;
    uint64_t base = blocks / 3;
    uint64_t rem = blocks % 3;
    uint64_t cursor_blocks = 0;
    bounds[0] = 0;
    for (uint32_t r = 0; r < 3; ++r) {
        cursor_blocks += base + (r < rem ? 1 : 0);
        uint64_t byte_bound = cursor_blocks * 64;
        if (byte_bound > payload_bytes) {
            byte_bound = payload_bytes;
        }
        bounds[r + 1] = byte_bound;
    }
    if (bounds[3] != payload_bytes || bounds[0] > bounds[1] ||
        bounds[1] > bounds[2] || bounds[2] > bounds[3]) {
        return HM_TRANSPORT_E_INVALID;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_mode_egress_bytes(
    uint64_t payload_bytes, uint32_t mode, uint32_t local_rank,
    uint64_t *egress_bytes_out) {
    if (egress_bytes_out == nullptr || payload_bytes == 0 ||
        (payload_bytes % 4) != 0 || local_rank >= HM_RDMA_WORLD_SIZE ||
        (!is_one_round(mode) && !is_two_round(mode))) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t wire_bytes = bf16_input(mode) ? payload_bytes / 2 : payload_bytes;
    if (wire_bytes == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (is_one_round(mode)) {
        if (wire_bytes > UINT64_MAX / 2) {
            return HM_TRANSPORT_E_INVALID;
        }
        *egress_bytes_out = 2 * wire_bytes;
        return HM_TRANSPORT_OK;
    }
    uint64_t bounds[4] = {0, 0, 0, 0};
    hm_transport_status_t st = hm_rdma_shard_bounds(wire_bytes, bounds);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (bounds[r + 1] - bounds[r] == 0) {
            return HM_TRANSPORT_E_INVALID;
        }
    }
    uint32_t divisor = mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2u : 1u;
    uint64_t own_start = bounds[local_rank];
    uint64_t own_len = bounds[local_rank + 1] - own_start;
    if (wire_bytes % divisor != 0 || own_start % divisor != 0 ||
        own_len % divisor != 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t peer_tx = wire_bytes - own_len;
    uint64_t own_out = own_len / divisor;
    if (own_out > UINT64_MAX / 2) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t phase2_tx = 2 * own_out;
    if (peer_tx > UINT64_MAX - phase2_tx) {
        return HM_TRANSPORT_E_INVALID;
    }
    *egress_bytes_out = peer_tx + phase2_tx;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_two_round_saving_bytes(
    uint64_t payload_bytes, uint32_t input_dtype, uint32_t output_dtype,
    uint64_t *saving_bytes_out) {
    if (saving_bytes_out == nullptr || payload_bytes == 0 ||
        (payload_bytes % 4) != 0 ||
        (input_dtype != HM_RDMA_DTYPE_FP32 && input_dtype != HM_RDMA_DTYPE_BF16) ||
        (output_dtype != HM_RDMA_DTYPE_FP32 && output_dtype != HM_RDMA_DTYPE_BF16)) {
        return HM_TRANSPORT_E_INVALID;
    }
    *saving_bytes_out = 0;
    uint32_t two_round = HM_RDMA_MODE_ONE_ROUND_FP32;
    if (input_dtype == HM_RDMA_DTYPE_FP32) {
        two_round = output_dtype == HM_RDMA_DTYPE_BF16
                        ? HM_RDMA_MODE_PREFILL_RS_BF16_AG
                        : HM_RDMA_MODE_TWO_ROUND_FP32;
    } else if (output_dtype == HM_RDMA_DTYPE_BF16) {
        two_round = HM_RDMA_MODE_PREFILL_BF16_RS_AG;
    } else {
        return HM_TRANSPORT_OK; /* BF16 -> FP32 has no two-round mode. */
    }
    uint64_t wire_bytes = bf16_input(two_round) ? payload_bytes / 2 : payload_bytes;
    if (wire_bytes == 0 || wire_bytes > UINT64_MAX / 4) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t bounds[4] = {0, 0, 0, 0};
    hm_transport_status_t st = hm_rdma_shard_bounds(wire_bytes, bounds);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (bounds[r + 1] - bounds[r] == 0) {
            return HM_TRANSPORT_OK; /* Too small for three nonempty shards. */
        }
    }
    uint32_t divisor = two_round == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2u : 1u;
    if (wire_bytes % divisor != 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t total_saving = 4 * wire_bytes - 2 * (wire_bytes / divisor);
    *saving_bytes_out = total_saving / HM_RDMA_WORLD_SIZE;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_select_mode_for_dtype(
    uint64_t payload_bytes, uint32_t input_dtype, uint32_t output_dtype,
    uint64_t cost_bytes, uint32_t *mode_out) {
    if (mode_out == nullptr || payload_bytes == 0 || (payload_bytes % 4) != 0 ||
        (input_dtype != HM_RDMA_DTYPE_FP32 && input_dtype != HM_RDMA_DTYPE_BF16) ||
        (output_dtype != HM_RDMA_DTYPE_FP32 && output_dtype != HM_RDMA_DTYPE_BF16)) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint32_t one_round = HM_RDMA_MODE_ONE_ROUND_FP32;
    uint32_t two_round = 0;
    if (input_dtype == HM_RDMA_DTYPE_FP32) {
        if (output_dtype == HM_RDMA_DTYPE_BF16) {
            one_round = HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
            two_round = HM_RDMA_MODE_PREFILL_RS_BF16_AG;
        } else {
            one_round = HM_RDMA_MODE_ONE_ROUND_FP32;
            two_round = HM_RDMA_MODE_TWO_ROUND_FP32;
        }
    } else if (output_dtype == HM_RDMA_DTYPE_BF16) {
        one_round = HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16;
        two_round = HM_RDMA_MODE_PREFILL_BF16_RS_AG;
    } else {
        one_round = HM_RDMA_MODE_ONE_ROUND_BF16;
    }
    uint64_t saving = 0;
    hm_transport_status_t st = hm_rdma_two_round_saving_bytes(
        payload_bytes, input_dtype, output_dtype, &saving);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    *mode_out = (two_round != 0 && saving > cost_bytes) ? two_round : one_round;
    return HM_TRANSPORT_OK;
}

int hm_rdma_credit_ok(uint64_t seq, int64_t peer_consumed_seq, uint32_t slots) {
    if (slots == 0) {
        return 0;
    }
    if (seq < static_cast<uint64_t>(slots)) {
        return 1;
    }
    if (peer_consumed_seq < 0) {
        return 0;
    }
    return static_cast<uint64_t>(peer_consumed_seq) >=
                   seq - static_cast<uint64_t>(slots)
               ? 1
               : 0;
}

int hm_rdma_ring_slot_reusable(uint64_t seq, uint32_t slots, int64_t peer_last_rx_seq) {
    if (slots < 2) {
        return 0;
    }
    if (seq < slots) {
        return 1;
    }
    if (peer_last_rx_seq < 0) {
        return 0;
    }
    uint64_t need = seq - slots + 1;
    return static_cast<uint64_t>(peer_last_rx_seq) >= need ? 1 : 0;
}

hm_transport_status_t hm_rdma_plan_tiles(
    uint64_t payload_bytes, uint64_t tail_bytes, uint32_t max_tiles,
    hm_rdma_tile_plan_t *out_plan) {
    if (out_plan == nullptr || payload_bytes == 0 || payload_bytes > UINT32_MAX ||
        max_tiles == 0 || max_tiles > HM_RDMA_MAX_TILES || tail_bytes > payload_bytes) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));
    if (tail_bytes == payload_bytes || max_tiles == 1 || tail_bytes == 0) {
        out_plan->count = 1;
        out_plan->tail_index = 0;
        out_plan->offset[0] = 0;
        out_plan->length[0] = static_cast<uint32_t>(payload_bytes);
        return HM_TRANSPORT_OK;
    }
    uint64_t leading = payload_bytes - tail_bytes;
    uint32_t n = max_tiles - 1;
    if (n > leading) {
        n = static_cast<uint32_t>(leading);
    }
    uint64_t base = leading / n;
    uint64_t rem = leading % n;
    uint64_t cursor = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t len = base + (i < rem ? 1 : 0);
        if (len == 0 || len > UINT32_MAX) {
            return HM_TRANSPORT_E_INVALID;
        }
        out_plan->offset[i] = cursor;
        out_plan->length[i] = static_cast<uint32_t>(len);
        cursor += len;
    }
    out_plan->offset[n] = cursor;
    out_plan->length[n] = static_cast<uint32_t>(tail_bytes);
    out_plan->count = n + 1;
    out_plan->tail_index = n;
    return HM_TRANSPORT_OK;
}

uint32_t hm_rdma_signal_stride(uint32_t ring_depth, uint32_t wrs_per_collective) {
    if (wrs_per_collective == 0) {
        return 1;
    }
    uint64_t slack = ring_depth > 2 ? static_cast<uint64_t>(ring_depth - 2) : 1;
    uint64_t safe = slack * static_cast<uint64_t>(wrs_per_collective);
    if (safe == 0) {
        safe = 1;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(HM_RDMA_SIGNAL_STRIDE, safe));
}

float hm_rdma_bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t hm_rdma_f32_to_bf16_rne(float value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void hm_rdma_reduce3_fp32(
    const float *p0, const float *p1, const float *p2, float *out, size_t n_floats) {
    reduce3(p0, p1, p2, out, n_floats);
}

void hm_rdma_reduce3_bf16(
    const uint16_t *p0, const uint16_t *p1, const uint16_t *p2, float *out, size_t n_elems) {
    reduce3(p0, p1, p2, out, n_elems);
}

void hm_rdma_reduce3_to_bf16(
    const float *p0, const float *p1, const float *p2, uint16_t *out, size_t n_elems) {
    reduce3(p0, p1, p2, out, n_elems);
}

void hm_rdma_reduce3_bf16_to_bf16(
    const uint16_t *p0, const uint16_t *p1, const uint16_t *p2, uint16_t *out, size_t n_elems) {
    reduce3(p0, p1, p2, out, n_elems);
}

const void *hm_rdma_collective_result_storage(
    const hm_rdma_engine_t *engine,
    const hm_rdma_collective_t *collective) {
    if (collective == nullptr) {
        return nullptr;
    }
    if (collective->result_storage != nullptr) {
        return collective->result_storage;
    }
    if (engine == nullptr || engine->out_pool == nullptr ||
        collective->slot >= engine->cfg.slots) {
        return nullptr;
    }
    return static_cast<const uint8_t *>(engine->out_pool) +
           static_cast<uint64_t>(collective->slot) * engine->slot_stride;
}

hm_transport_status_t hm_rdma_collective_result_view(
    const hm_rdma_collective_t *collective,
    uint32_t *dtype_out,
    const void **data_out,
    uint64_t *bytes_out) {
    if (collective == nullptr || data_out == nullptr ||
        (collective->output_dtype != HM_RDMA_DTYPE_FP32 &&
         collective->output_dtype != HM_RDMA_DTYPE_BF16) ||
        collective->output_bytes == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    *data_out = collective->result;
    if (dtype_out) {
        *dtype_out = collective->output_dtype;
    }
    if (bytes_out) {
        *bytes_out = collective->output_bytes;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_stripe_plan(
    uint64_t length, uint32_t lanes, hm_rdma_stripe_plan_t *out_plan) {
    if (out_plan == nullptr || length == 0 || length > UINT64_MAX - 63 ||
        (lanes != 1u && lanes != 2u && lanes != 4u)) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));
    out_plan->lanes = lanes;
    uint64_t k = (length + 63) / 64;
    for (uint32_t i = 0; i <= lanes; ++i) {
        uint64_t blocks = (static_cast<uint64_t>(i) * k) / lanes;
        uint64_t off = blocks > length / 64 ? length : blocks * 64;
        if (off > length) {
            off = length;
        }
        out_plan->offset[i] = off;
    }
    if (out_plan->offset[0] != 0 || out_plan->offset[lanes] != length) {
        return HM_TRANSPORT_E_INVALID;
    }
    for (uint32_t i = 0; i < lanes; ++i) {
        if (out_plan->offset[i] > out_plan->offset[i + 1]) {
            return HM_TRANSPORT_E_INVALID;
        }
        if (out_plan->offset[i] < out_plan->offset[i + 1]) {
            out_plan->active_mask |= (1u << i);
        }
    }
    return HM_TRANSPORT_OK;
}

int hm_rdma_stripe_eligible(
    uint64_t length, uint32_t lanes, uint32_t rows, uint64_t min_bytes) {
    if (lanes <= 1u || length == 0 || (rows > 0 && rows <= 16)) {
        return 0;
    }
    if (length < min_bytes) {
        return 0;
    }
    return 1;
}

hm_transport_status_t hm_rdma_plan_chunks(
    uint64_t length, uint32_t max_chunks, uint32_t lanes,
    hm_rdma_chunk_plan_t *out_plan) {
    if (out_plan == nullptr || length == 0 || length > UINT64_MAX - 63 ||
        max_chunks == 0 || max_chunks > HM_RDMA_MAX_TILES ||
        lanes == 0 || lanes > HM_RDMA_MAX_LANES) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));
    const uint64_t blocks = (length + 63) / 64;
    const uint32_t count =
        static_cast<uint32_t>(std::min<uint64_t>(max_chunks, blocks));
    if (count == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint64_t base = blocks / count;
    const uint64_t rem = blocks % count;
    out_plan->count = count;
    out_plan->offset[0] = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t blocks_i = base * i + (rem * i) / count;
        uint64_t offset = i == 0 ? 0 : blocks_i * 64;
        if (offset > length) {
            offset = length;
        }
        out_plan->offset[i] = offset;
        out_plan->lane[i] = i % lanes;
    }
    out_plan->offset[count] = length;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t len = out_plan->offset[i + 1] - out_plan->offset[i];
        if (len == 0 || len > UINT32_MAX) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        out_plan->length[i] = static_cast<uint32_t>(len);
    }
    return HM_TRANSPORT_OK;
}

void hm_rdma_signal_state_init(
    hm_rdma_sq_signal_state_t *state, uint32_t max_unsignaled) {
    if (state == nullptr) {
        return;
    }
    state->max_unsignaled = max_unsignaled == 0 ? 1u : max_unsignaled;
    state->unsignaled = 0;
}

int hm_rdma_signal_next(hm_rdma_sq_signal_state_t *state, int last_in_chain) {
    if (state == nullptr || last_in_chain) {
        if (state != nullptr) {
            state->unsignaled = 0;
        }
        return 1;
    }
    if (state->unsignaled >= state->max_unsignaled) {
        state->unsignaled = 0;
        return 1;
    }
    ++state->unsignaled;
    return 0;
}

void hm_rdma_inline_init(hm_rdma_inline_state_t *state, uint32_t max_bytes) {
    if (state == nullptr) {
        return;
    }
    std::memset(state, 0, sizeof(*state));
    state->last_tag_seq = -1;
    state->max_bytes = max_bytes;
    for (uint32_t i = 0; i < 2; ++i) {
        state->mailbox_seq[i] = UINT64_MAX;
    }
}

hm_transport_status_t hm_rdma_inline_accept(
    hm_rdma_inline_state_t *state, uint32_t tag, uint32_t byte_len) {
    if (state == nullptr || byte_len == 0 || byte_len > HM_RDMA_INLINE_MAX_BYTES ||
        byte_len > state->max_bytes) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    uint8_t op = 0, slot = 0, chunk = 0;
    uint16_t seq16 = 0;
    hm_rdma_tag_decode(tag, &op, &slot, &chunk, &seq16);
    if (op != HM_RDMA_TAG_OP_INLINE || slot != 0 || chunk != 0) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    uint64_t seq = 0;
    int64_t next_last = 0;
    if (state->last_tag_seq < 0) {
        if (seq16 != 0) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        seq = 0;
        next_last = 0;
    } else {
        int64_t last = state->last_tag_seq;
        int64_t cand = (last & ~static_cast<int64_t>(0xffff)) | seq16;
        if (cand < last) {
            cand += 0x10000;
        }
        if (cand != last + 1) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        seq = static_cast<uint64_t>(cand);
        next_last = cand;
    }
    uint32_t mailbox = static_cast<uint32_t>(seq & 1u);
    if (state->mailbox_ready[mailbox] != 0) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    state->last_tag_seq = next_last;
    state->mailbox_seq[mailbox] = seq;
    state->mailbox_len[mailbox] = byte_len;
    state->mailbox_ready[mailbox] = 1;
    return HM_TRANSPORT_OK;
}

int hm_rdma_inline_ready(
    const hm_rdma_inline_state_t *state, uint64_t seq, uint32_t byte_len) {
    if (state == nullptr || byte_len == 0 || byte_len > state->max_bytes) {
        return 0;
    }
    uint32_t mailbox = static_cast<uint32_t>(seq & 1u);
    return state->mailbox_ready[mailbox] != 0 &&
                   state->mailbox_seq[mailbox] == seq &&
                   state->mailbox_len[mailbox] == byte_len
               ? 1
               : 0;
}

hm_transport_status_t hm_rdma_inline_consume(
    hm_rdma_inline_state_t *state, uint64_t seq) {
    if (state == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint32_t mailbox = static_cast<uint32_t>(seq & 1u);
    if (state->mailbox_ready[mailbox] == 0 || state->mailbox_seq[mailbox] != seq) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    state->mailbox_ready[mailbox] = 0;
    state->mailbox_seq[mailbox] = UINT64_MAX;
    state->mailbox_len[mailbox] = 0;
    return HM_TRANSPORT_OK;
}

void hm_rdma_rx_init(hm_rdma_rx_state_t *rx, uint32_t slots) {
    if (rx == nullptr) {
        return;
    }
    std::memset(rx, 0, sizeof(*rx));
    rx->slots = slots;
    rx->last_tag_seq = -1;
    rx->last_credit_seq = -1;
    rx->last_rx_seq = -1;
    rx->early_seq = UINT64_MAX;
    for (uint32_t i = 0; i < HM_RDMA_MAX_SLOTS; ++i) {
        rx->slot[i].seq = UINT64_MAX;
    }
}

namespace {

hm_transport_status_t validate_chunk(
    uint64_t expected_mask,
    uint32_t expected_bytes,
    const uint32_t *chunk_len,
    uint32_t lanes,
    uint32_t lane,
    uint8_t chunk,
    uint32_t byte_len,
    uint64_t *mask,
    uint32_t *bytes,
    uint8_t *done) {
    if (chunk >= HM_RDMA_MAX_TILES) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    if (lanes <= 1u) {
        if (lane != 0) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
    } else {
        if (lane >= lanes) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        // Legacy stripe plans carry one chunk per lane (chunk == lane).
        // Chunk-ready plans may place multiple round-robin chunks on a lane.
        const uint32_t chunks =
            static_cast<uint32_t>(__builtin_popcountll(expected_mask));
        if (chunks <= lanes) {
            if (static_cast<uint32_t>(chunk) != lane) {
                return HM_TRANSPORT_E_RDMA_PROTOCOL;
            }
        } else if (static_cast<uint32_t>(chunk) % lanes != lane) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
    }
    uint64_t bit = 1ULL << chunk;
    if ((expected_mask & bit) == 0) {
        return HM_TRANSPORT_E_RDMA_TAG_MISMATCH;
    }
    if ((*mask & bit) != 0) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    if (byte_len == 0 || byte_len != chunk_len[chunk]) {
        return HM_TRANSPORT_E_RDMA_TAG_MISMATCH;
    }
    if (*bytes > UINT32_MAX - byte_len) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    *mask |= bit;
    *bytes += byte_len;
    if (*mask == expected_mask) {
        if (*bytes != expected_bytes) {
            return HM_TRANSPORT_E_RDMA_TAG_MISMATCH;
        }
        *done = 1;
    } else if (*bytes >= expected_bytes) {
        return HM_TRANSPORT_E_RDMA_TAG_MISMATCH;
    }
    return HM_TRANSPORT_OK;
}

void clear_early(hm_rdma_rx_state_t *rx) {
    rx->early_seq = UINT64_MAX;
    rx->early_mask = 0;
    rx->early_bytes = 0;
    for (uint32_t i = 0; i < HM_RDMA_MAX_TILES; ++i) {
        rx->early_chunk_len[i] = 0;
        rx->early_chunk_lane[i] = 0;
    }
}

}  // namespace

static hm_transport_status_t rx_begin_impl(
    hm_rdma_rx_state_t *rx, const hm_rdma_rx_begin_params_t *params,
    uint32_t max_chunks) {
    if (max_chunks > HM_RDMA_MAX_TILES) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (rx == nullptr || params == nullptr || rx->slots == 0 ||
        rx->slots > HM_RDMA_MAX_SLOTS ||
        (!is_one_round(params->mode) && !is_two_round(params->mode) &&
         params->mode != HM_RDMA_MODE_ENGRAM_GATHER) ||
        (params->wire_bytes == 0 &&
         params->mode != HM_RDMA_MODE_ENGRAM_GATHER) ||
        (params->mode >= HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 &&
         params->wire_bytes % (bf16_input(params->mode) ? 2 : 4) != 0) ||
        params->local_rank >= HM_RDMA_WORLD_SIZE ||
        params->peer_id >= HM_RDMA_WORLD_SIZE ||
        params->local_rank == params->peer_id ||
        (params->qps != 1u && params->qps != 2u && params->qps != 4u)) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (max_chunks != 0 && !is_two_round(params->mode)) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(rx->data_chunk_len, 0, sizeof(rx->data_chunk_len));
    std::memset(rx->phase2_chunk_len, 0, sizeof(rx->phase2_chunk_len));
    rx->data_expected_mask = 0;
    rx->phase2_expected_mask = 0;
    rx->data_expected_bytes = 0;
    rx->phase2_expected_bytes = 0;
    rx->data_lanes = 1;
    rx->phase2_lanes = 0;
    rx->local_rank = params->local_rank;
    rx->peer_id = params->peer_id;
    rx->qps = params->qps;
    rx->mode = params->mode;
    rx->wire_bytes = params->wire_bytes;

    auto build_striped = [&](uint64_t length, uint32_t lanes, uint64_t *mask,
                             uint32_t *total, uint32_t *lens) -> hm_transport_status_t {
        hm_rdma_stripe_plan_t sp;
        hm_transport_status_t st = hm_rdma_stripe_plan(length, lanes, &sp);
        if (st != HM_TRANSPORT_OK) {
            return st;
        }
        uint64_t sum = 0;
        for (uint32_t i = 0; i < lanes; ++i) {
            // Match post_striped_region when a small shard leaves idle QPs.
            if ((sp.active_mask & (1u << i)) == 0) {
                continue;
            }
            uint64_t len = sp.offset[i + 1] - sp.offset[i];
            if (len == 0 || len > UINT32_MAX) {
                return HM_TRANSPORT_E_INVALID;
            }
            lens[i] = static_cast<uint32_t>(len);
            sum += len;
        }
        if (sum != length || sum > UINT32_MAX) {
            return HM_TRANSPORT_E_INVALID;
        }
        *mask = sp.active_mask;
        *total = static_cast<uint32_t>(sum);
        return HM_TRANSPORT_OK;
    };

    if (is_one_round(params->mode)) {
        if (params->tile_count == 0 || params->tile_count > HM_RDMA_MAX_TILES) {
            return HM_TRANSPORT_E_INVALID;
        }
        if (hm_rdma_stripe_eligible(
                params->wire_bytes, params->qps, params->rows,
                params->stripe_min_bytes)) {
            rx->data_lanes = params->qps;
            hm_transport_status_t st = build_striped(
                params->wire_bytes, params->qps, &rx->data_expected_mask,
                &rx->data_expected_bytes, rx->data_chunk_len);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
        } else {
            rx->data_lanes = 1;
            uint64_t mask = params->tile_count == 64
                                ? ~0ULL
                                : ((1ULL << params->tile_count) - 1ULL);
            uint64_t sum = 0;
            for (uint32_t i = 0; i < params->tile_count; ++i) {
                uint64_t len = 0;
                if (params->tile_plan != nullptr) {
                    if (params->tile_plan->count != params->tile_count ||
                        params->tile_plan->length[i] == 0) {
                        return HM_TRANSPORT_E_INVALID;
                    }
                    len = params->tile_plan->length[i];
                } else if (params->tile_count == 1) {
                    len = params->wire_bytes;
                } else {
                    return HM_TRANSPORT_E_INVALID;
                }
                if (len == 0 || len > UINT32_MAX) {
                    return HM_TRANSPORT_E_INVALID;
                }
                rx->data_chunk_len[i] = static_cast<uint32_t>(len);
                sum += len;
            }
            if (sum != params->wire_bytes || sum > UINT32_MAX) {
                return HM_TRANSPORT_E_INVALID;
            }
            rx->data_expected_mask = mask;
            rx->data_expected_bytes = static_cast<uint32_t>(sum);
        }
        rx->tile_count = params->tile_count;
    } else if (is_two_round(params->mode)) {
        uint64_t bounds[4] = {0, 0, 0, 0};
        hm_transport_status_t bst =
            hm_rdma_shard_bounds(params->wire_bytes, bounds);
        if (bst != HM_TRANSPORT_OK) {
            return bst;
        }
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            if (bounds[r + 1] - bounds[r] == 0) {
                return HM_TRANSPORT_E_INVALID;
            }
        }
        /* Phase 1 DATA: region owned by this rank (local_rank). The striping
         * threshold uses the smallest participating peer transfer so all
         * lanes agree per phase. */
        uint64_t min_l1 = UINT64_MAX;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            min_l1 = std::min(min_l1, bounds[r + 1] - bounds[r]);
        }
        uint64_t l1 = bounds[params->local_rank + 1] - bounds[params->local_rank];
        // Only FP32 RS with BF16 AG changes element width between phases.
        uint32_t divisor = params->mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;
        if (params->wire_bytes % divisor != 0) return HM_TRANSPORT_E_INVALID;
        uint64_t min_l2 = min_l1 / divisor;
        uint64_t l2 = (bounds[params->peer_id + 1] - bounds[params->peer_id]) / divisor;
        if (max_chunks != 0) {
            uint32_t input_elem = bf16_input(params->mode) ? 2u : 4u;
            uint32_t output_elem = bf16_output(params->mode) ? 2u : 4u;
            if ((params->wire_bytes % input_elem) != 0 ||
                (l2 % output_elem) != 0) {
                return HM_TRANSPORT_E_INVALID;
            }
            hm_rdma_chunk_plan_t plan;
            hm_transport_status_t st =
                hm_rdma_plan_chunks(l1, max_chunks, params->qps, &plan);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
            uint64_t mask = 0;
            uint64_t sum = 0;
            for (uint32_t c = 0; c < plan.count; ++c) {
                if ((plan.length[c] % input_elem) != 0 ||
                    (divisor != 1 && (plan.length[c] % divisor) != 0)) {
                    return HM_TRANSPORT_E_INVALID;
                }
                mask |= 1ULL << c;
                sum += plan.length[c];
                rx->data_chunk_len[c] = plan.length[c];
            }
            if (sum != l1 || sum > UINT32_MAX) {
                return HM_TRANSPORT_E_INVALID;
            }
            rx->data_lanes = params->qps;
            rx->data_expected_mask = mask;
            rx->data_expected_bytes = static_cast<uint32_t>(sum);

            st = hm_rdma_plan_chunks(l2, max_chunks, params->qps, &plan);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
            mask = 0;
            sum = 0;
            for (uint32_t c = 0; c < plan.count; ++c) {
                mask |= 1ULL << c;
                sum += plan.length[c];
                rx->phase2_chunk_len[c] = plan.length[c];
            }
            if (sum != l2 || sum > UINT32_MAX) {
                return HM_TRANSPORT_E_INVALID;
            }
            rx->phase2_lanes = params->qps;
            rx->phase2_expected_mask = mask;
            rx->phase2_expected_bytes = static_cast<uint32_t>(sum);
        } else if (hm_rdma_stripe_eligible(
                       min_l1, params->qps, params->rows,
                       params->stripe_min_bytes)) {
            rx->data_lanes = params->qps;
            hm_transport_status_t st = build_striped(
                l1, params->qps, &rx->data_expected_mask,
                &rx->data_expected_bytes, rx->data_chunk_len);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
        } else {
            if (params->local_rank >= HM_RDMA_MAX_TILES || l1 > UINT32_MAX) {
                return HM_TRANSPORT_E_INVALID;
            }
            rx->data_lanes = 1;
            rx->data_expected_mask = 1ULL << params->local_rank;
            rx->data_chunk_len[params->local_rank] = static_cast<uint32_t>(l1);
            rx->data_expected_bytes = static_cast<uint32_t>(l1);
        }
        if (max_chunks == 0) {
            if (hm_rdma_stripe_eligible(
                    min_l2, params->qps, params->rows,
                    params->stripe_min_bytes)) {
                rx->phase2_lanes = params->qps;
                hm_transport_status_t st = build_striped(
                    l2, params->qps, &rx->phase2_expected_mask,
                    &rx->phase2_expected_bytes, rx->phase2_chunk_len);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
            } else {
                if (params->peer_id >= HM_RDMA_MAX_TILES || l2 > UINT32_MAX) {
                    return HM_TRANSPORT_E_INVALID;
                }
                rx->phase2_lanes = 1;
                rx->phase2_expected_mask = 1ULL << params->peer_id;
                rx->phase2_chunk_len[params->peer_id] = static_cast<uint32_t>(l2);
                rx->phase2_expected_bytes = static_cast<uint32_t>(l2);
            }
        }
        rx->tile_count = 1;
    } else if (params->mode == HM_RDMA_MODE_ENGRAM_GATHER) {
        if (params->wire_bytes == 0) {
            // A peer with no slice sends a readiness tag to the credit buffer.
            rx->data_expected_mask = 1ULL << kReadyChunk;
            rx->data_chunk_len[kReadyChunk] = kCreditStride;
            rx->data_expected_bytes = kCreditStride;
        } else if (hm_rdma_stripe_eligible(
                params->wire_bytes, params->qps, params->rows,
                params->stripe_min_bytes)) {
            rx->data_lanes = params->qps;
            hm_transport_status_t st = build_striped(
                params->wire_bytes, params->qps, &rx->data_expected_mask,
                &rx->data_expected_bytes, rx->data_chunk_len);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
        } else {
            rx->data_lanes = 1;
            rx->data_expected_mask = 1ULL << params->peer_id;
            rx->data_chunk_len[params->peer_id] =
                static_cast<uint32_t>(params->wire_bytes);
            rx->data_expected_bytes = static_cast<uint32_t>(params->wire_bytes);
        }
        rx->tile_count = 1;
    } else {
        return HM_TRANSPORT_E_INVALID;
    }

    hm_rdma_rx_slot_t &s = rx->slot[params->seq % rx->slots];
    if (s.seq == params->seq && s.validated) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    if (s.seq != params->seq) {
        if (s.seq != UINT64_MAX && params->seq < s.seq) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        std::memset(&s, 0, sizeof(s));
        s.seq = params->seq;
    }
    s.validated = 1;

    if (rx->early_seq != UINT64_MAX) {
        if (rx->early_seq != params->seq) {
            if (rx->early_seq < params->seq) {
                clear_early(rx);
                return HM_TRANSPORT_E_RDMA_PROTOCOL;
            }
        } else {
            for (uint32_t c = 0; c < HM_RDMA_MAX_TILES; ++c) {
                if ((rx->early_mask & (1ULL << c)) == 0) {
                    continue;
                }
                uint32_t lane = rx->early_chunk_lane[c];
                uint32_t len = rx->early_chunk_len[c];
                hm_transport_status_t vst = validate_chunk(
                    rx->data_expected_mask, rx->data_expected_bytes,
                    rx->data_chunk_len, rx->data_lanes, lane,
                    static_cast<uint8_t>(c), len, &s.data_mask, &s.data_bytes,
                    &s.data_done);
                if (vst != HM_TRANSPORT_OK) {
                    clear_early(rx);
                    std::memset(&s, 0, sizeof(s));
                    s.seq = UINT64_MAX;
                    return vst;
                }
            }
            clear_early(rx);
        }
    }

    rx->expected_seq = params->seq;
    rx->tile_count = params->tile_count;
    rx->in_flight = 1;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_rx_begin(
    hm_rdma_rx_state_t *rx, const hm_rdma_rx_begin_params_t *params) {
    return rx_begin_impl(rx, params, 0);
}

hm_transport_status_t hm_rdma_rx_begin_chunked(
    hm_rdma_rx_state_t *rx, const hm_rdma_rx_begin_params_t *params,
    uint32_t max_chunks) {
    return rx_begin_impl(rx, params, max_chunks);
}

hm_transport_status_t hm_rdma_rx_accept(
    hm_rdma_rx_state_t *rx, uint32_t lane, uint32_t tag, uint32_t byte_len,
    uint32_t local_rank, uint32_t peer_id) {
    if (rx == nullptr || rx->slots == 0 || rx->slots > HM_RDMA_MAX_SLOTS ||
        lane >= HM_RDMA_MAX_LANES || local_rank >= HM_RDMA_WORLD_SIZE ||
        peer_id >= HM_RDMA_WORLD_SIZE || local_rank == peer_id ||
        (rx->qps != 0 && lane >= rx->qps)) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint8_t op = 0, slot = 0, chunk = 0;
    uint16_t seq16 = 0;
    hm_rdma_tag_decode(tag, &op, &slot, &chunk, &seq16);
    // Unfold against the current plan, not the last completion. Independent
    // queues may deliver a stripe of N+1 before the last stripe of N.
    uint64_t seq = rx->expected_seq;
    if (rx->last_tag_seq < 0 && seq != 0) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    if (seq16 != static_cast<uint16_t>(seq)) {
        if (!rx->in_flight || seq16 != static_cast<uint16_t>(seq + 1)) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        // Before the first completion, only a queue unused by sequence 0
        // can deliver sequence 1. A single queue preserves send order.
        if (rx->last_tag_seq < 0) {
            const bool used = rx->data_lanes == 1 ? lane == 0
                                                  : (rx->data_expected_mask & (1ULL << lane)) != 0;
            if (used) return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        ++seq;
    }
    if (slot >= rx->slots || static_cast<uint64_t>(slot) != (seq % rx->slots)) {
        return HM_TRANSPORT_E_RDMA_TAG_MISMATCH;
    }
    if (op == HM_RDMA_TAG_OP_CREDIT) {
        if (lane != 0 || !rx->in_flight || chunk != 0 || byte_len != 8) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        if (seq > rx->expected_seq) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        if (rx->last_credit_seq >= 0 &&
            seq != static_cast<uint64_t>(rx->last_credit_seq + 1)) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        if (rx->last_credit_seq < 0 && seq != 0) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        rx->last_tag_seq = std::max<int64_t>(rx->last_tag_seq, static_cast<int64_t>(seq));
        rx->last_credit_seq = static_cast<int64_t>(seq);
        return HM_TRANSPORT_OK;
    }
    if (op != HM_RDMA_TAG_OP_DATA && op != HM_RDMA_TAG_OP_PHASE2) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    if (!rx->in_flight || seq > rx->expected_seq) {
        // A peer can start sequence 0 while we still drain inline commands.
        // Validate buffered DATA against the plan at rx_begin, before use.
        if (op != HM_RDMA_TAG_OP_DATA || chunk >= HM_RDMA_MAX_TILES) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        if (rx->early_seq != UINT64_MAX && rx->early_seq != seq) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        if (rx->early_seq == UINT64_MAX) {
            clear_early(rx);
            rx->early_seq = seq;
        }
        uint64_t bit = 1ULL << chunk;
        if ((rx->early_mask & bit) != 0) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        if (byte_len == 0 || rx->early_bytes > UINT32_MAX - byte_len) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        rx->early_mask |= bit;
        rx->early_bytes += byte_len;
        rx->early_chunk_len[chunk] = byte_len;
        rx->early_chunk_lane[chunk] = lane;
        rx->last_tag_seq = std::max<int64_t>(rx->last_tag_seq, static_cast<int64_t>(seq));
        rx->last_rx_seq = std::max<int64_t>(rx->last_rx_seq, static_cast<int64_t>(seq));
        return HM_TRANSPORT_OK;
    }
    hm_rdma_rx_slot_t &s = rx->slot[slot];
    if (s.seq != seq || !s.validated) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    hm_transport_status_t st = HM_TRANSPORT_OK;
    if (op == HM_RDMA_TAG_OP_PHASE2) {
        if (!is_two_round(rx->mode)) {
            return HM_TRANSPORT_E_RDMA_PROTOCOL;
        }
        st = validate_chunk(
            rx->phase2_expected_mask, rx->phase2_expected_bytes,
            rx->phase2_chunk_len, rx->phase2_lanes, lane, chunk, byte_len,
            &s.phase2_mask, &s.phase2_bytes, &s.phase2_done);
    } else {
        st = validate_chunk(
            rx->data_expected_mask, rx->data_expected_bytes,
            rx->data_chunk_len, rx->data_lanes, lane, chunk, byte_len,
            &s.data_mask, &s.data_bytes, &s.data_done);
    }
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    rx->last_tag_seq = std::max<int64_t>(rx->last_tag_seq, static_cast<int64_t>(seq));
    rx->last_rx_seq = std::max<int64_t>(rx->last_rx_seq, static_cast<int64_t>(seq));
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_validate_fabric_addrs(
    const char *local_ip, const char *peer_ip, uint8_t prefix_len) {
    if (prefix_len != 30) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    uint32_t local = 0, peer = 0;
    if (!parse_ipv4_host(local_ip, &local) || !parse_ipv4_host(peer_ip, &peer)) {
        return HM_TRANSPORT_E_INVALID;
    }
    auto is_private = [](uint32_t v) -> bool {
        uint32_t a = (v >> 24) & 0xffu;
        uint32_t b = (v >> 16) & 0xffu;
        return a == 10 || (a == 172 && b >= 16 && b <= 31) ||
               (a == 192 && b == 168);
    };
    auto is_bad = [](uint32_t v) -> bool {
        uint32_t a = (v >> 24) & 0xffu;
        uint32_t b = (v >> 16) & 0xffu;
        return v == 0 || a == 127 || (a == 169 && b == 254) || a >= 224 ||
               v == 0xffffffffu;
    };
    if (is_bad(local) || is_bad(peer) || local == peer) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    if (!is_private(local) || !is_private(peer)) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    uint32_t mask = 0xffffffffu << (32 - prefix_len);
    if ((local & mask) != (peer & mask)) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    uint32_t network = local & mask;
    uint32_t broadcast = network | (~mask);
    if (local == network || local == broadcast || peer == network || peer == broadcast) {
        return HM_TRANSPORT_E_CONFINEMENT;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_key_load(const char *path, uint8_t key[HM_RDMA_KEY_BYTES]) {
    if (path == nullptr || key == nullptr || !has_nul(path, HM_RDMA_KEY_PATH_MAX)) {
        return HM_TRANSPORT_E_INVALID;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        return HM_TRANSPORT_E_AUTH;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != HM_RDMA_KEY_BYTES ||
        (st.st_mode & 0777u) != 0600u ||
        (st.st_uid != geteuid() && st.st_uid != 0)) {
        close(fd);
        return HM_TRANSPORT_E_AUTH;
    }
    size_t got = 0;
    while (got < HM_RDMA_KEY_BYTES) {
        ssize_t n = read(fd, key + got, HM_RDMA_KEY_BYTES - got);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            OPENSSL_cleanse(key, HM_RDMA_KEY_BYTES);
            close(fd);
            return HM_TRANSPORT_E_AUTH;
        }
        if (n == 0) {
            OPENSSL_cleanse(key, HM_RDMA_KEY_BYTES);
            close(fd);
            return HM_TRANSPORT_E_AUTH;
        }
        got += static_cast<size_t>(n);
    }
    close(fd);
    return HM_TRANSPORT_OK;
}

void hm_rdma_key_wipe(uint8_t key[HM_RDMA_KEY_BYTES]) {
    if (key) {
        OPENSSL_cleanse(key, HM_RDMA_KEY_BYTES);
    }
}

uint32_t hm_rdma_key_id(const uint8_t key[HM_RDMA_KEY_BYTES]) {
    static const char kMsg[] = "halomesh-rdma-v2-key-id";
    uint8_t mac[HM_RDMA_MAC_BYTES];
    hmac_sha256(key, reinterpret_cast<const uint8_t *>(kMsg), sizeof(kMsg) - 1, mac);
    return read_u32_le(mac);
}

hm_transport_status_t hm_rdma_hello_encode(
    const hm_rdma_hello_t *hello, uint8_t out[HM_RDMA_HELLO_BYTES]) {
    if (hello == nullptr || out == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out, 0, HM_RDMA_HELLO_BYTES);
    uint8_t *p = out;
    auto put32 = [&](uint32_t v) { write_u32_le(p, v); p += 4; };
    auto put64 = [&](uint64_t v) { write_u64_le(p, v); p += 8; };
    put32(hello->magic);
    put32(hello->version);
    put32(hello->node_id);
    put32(hello->peer_id);
    put32(hello->link_index);
    put32(hello->qpn);
    put32(hello->psn);
    put32(hello->gid_index);
    put32(hello->gid_type);
    put32(hello->active_mtu);
    put32(hello->slots);
    put32(hello->max_payload_bytes);
    put32(hello->max_inline_data);
    put32(hello->hello_reserved);
    put32(hello->qps_per_peer);
    for (uint32_t i = 0; i < HM_RDMA_MAX_LANES; ++i) {
        put32(hello->lane_qpn[i]);
    }
    for (uint32_t i = 0; i < HM_RDMA_MAX_LANES; ++i) {
        put32(hello->lane_psn[i]);
    }
    put64(hello->slot_stride);
    put64(hello->credit_stride);
    put64(hello->rx_base);
    put64(hello->credit_base);
    put32(hello->rkey_credit);
    put32(hello->rkey_inline);
    put64(hello->inline_base);
    for (uint32_t i = 0; i < HM_RDMA_MAX_SLOTS; ++i) {
        put32(hello->rkey_rx_slot[i]);
    }
    std::memcpy(p, hello->gid, 16);
    p += 16;
    std::memcpy(p, hello->nonce, HM_RDMA_NONCE_BYTES);
    p += HM_RDMA_NONCE_BYTES;
    auto copy_str = [&](const char *src, size_t cap) {
        size_t n = strnlen(src, cap);
        if (n < cap) {
            std::memcpy(p, src, n);
        }
        p += cap;
    };
    copy_str(hello->dev_name, 64);
    copy_str(hello->netdev, HM_RDMA_IFNAME_MAX);
    copy_str(hello->local_ip, 64);
    copy_str(hello->peer_ip, 64);
    put32(hello->key_id);
    return (p == out + HM_RDMA_HELLO_BYTES) ? HM_TRANSPORT_OK : HM_TRANSPORT_E_INVALID;
}

hm_transport_status_t hm_rdma_hello_decode(
    const uint8_t *bytes, uint32_t len, hm_rdma_hello_t *out_hello) {
    if (bytes == nullptr || out_hello == nullptr || len != HM_RDMA_HELLO_BYTES) {
        return HM_TRANSPORT_E_INVALID;
    }
    return decode_hello_header(bytes, HM_RDMA_HELLO_VERSION, out_hello);
}

hm_transport_status_t hm_rdma_hello_auth(
    const uint8_t key[HM_RDMA_KEY_BYTES],
    const hm_rdma_hello_t *a,
    const hm_rdma_hello_t *b,
    uint8_t mac[HM_RDMA_MAC_BYTES]) {
    if (key == nullptr || a == nullptr || b == nullptr || mac == nullptr ||
        a->node_id == b->node_id || a->link_index >= HM_RDMA_LINKS ||
        b->link_index >= HM_RDMA_LINKS) {
        return HM_TRANSPORT_E_INVALID;
    }
    const hm_rdma_hello_t *lo = a->node_id < b->node_id ? a : b;
    const hm_rdma_hello_t *hi = a->node_id < b->node_id ? b : a;
    uint8_t lo_bytes[HM_RDMA_HELLO_BYTES];
    uint8_t hi_bytes[HM_RDMA_HELLO_BYTES];
    if (hm_rdma_hello_encode(lo, lo_bytes) != HM_TRANSPORT_OK ||
        hm_rdma_hello_encode(hi, hi_bytes) != HM_TRANSPORT_OK) {
        return HM_TRANSPORT_E_INVALID;
    }
    static const char kPrefix[] = "halomesh-rdma-v2-auth";
    uint8_t msg[sizeof(kPrefix) - 1 + HM_RDMA_HELLO_BYTES * 2];
    size_t off = 0;
    std::memcpy(msg + off, kPrefix, sizeof(kPrefix) - 1);
    off += sizeof(kPrefix) - 1;
    std::memcpy(msg + off, lo_bytes, HM_RDMA_HELLO_BYTES);
    off += HM_RDMA_HELLO_BYTES;
    std::memcpy(msg + off, hi_bytes, HM_RDMA_HELLO_BYTES);
    off += HM_RDMA_HELLO_BYTES;
    hmac_sha256(key, msg, off, mac);
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_hello_auth_verify(
    const uint8_t key[HM_RDMA_KEY_BYTES],
    const hm_rdma_hello_t *a,
    const hm_rdma_hello_t *b,
    const uint8_t mac[HM_RDMA_MAC_BYTES]) {
    uint8_t expected[HM_RDMA_MAC_BYTES];
    hm_transport_status_t st = hm_rdma_hello_auth(key, a, b, expected);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    return CRYPTO_memcmp(expected, mac, HM_RDMA_MAC_BYTES) == 0
               ? HM_TRANSPORT_OK
               : HM_TRANSPORT_E_AUTH;
}

void hm_rdma_pack_gumbel12(double score, uint32_t token, uint8_t out[HM_RDMA_SAMPLE12_BYTES]) {
    uint64_t bits = 0;
    std::memcpy(&bits, &score, sizeof(bits));
    write_u64_le(out, bits);
    write_u32_le(out + 8, token);
}

void hm_rdma_unpack_gumbel12(const uint8_t in[HM_RDMA_SAMPLE12_BYTES], double *score,
                             uint32_t *token) {
    uint64_t bits = read_u64_le(in);
    if (score) {
        std::memcpy(score, &bits, sizeof(bits));
    }
    if (token) {
        *token = read_u32_le(in + 8);
    }
}

void hm_rdma_pack_spec_draft(
    double draft_score, uint32_t draft_token, float logz_q,
    uint8_t out[HM_RDMA_SPEC_DRAFT_BYTES]) {
    hm_rdma_pack_gumbel12(draft_score, draft_token, out);
    uint32_t bits = 0;
    std::memcpy(&bits, &logz_q, sizeof(bits));
    write_u32_le(out + 12, bits);
}

void hm_rdma_unpack_spec_draft(const uint8_t in[HM_RDMA_SPEC_DRAFT_BYTES], double *draft_score,
                               uint32_t *draft_token, float *logz_q) {
    hm_rdma_unpack_gumbel12(in, draft_score, draft_token);
    if (logz_q) {
        uint32_t bits = read_u32_le(in + 12);
        std::memcpy(logz_q, &bits, sizeof(bits));
    }
}

void hm_rdma_pack_spec_verify(float logz_p, float delta, uint8_t out[HM_RDMA_SPEC_VERIFY_BYTES]) {
    uint32_t a = 0, b = 0;
    std::memcpy(&a, &logz_p, sizeof(a));
    std::memcpy(&b, &delta, sizeof(b));
    write_u32_le(out, a);
    write_u32_le(out + 4, b);
}

void hm_rdma_unpack_spec_verify(const uint8_t in[HM_RDMA_SPEC_VERIFY_BYTES], float *logz_p,
                                float *delta) {
    uint32_t a = read_u32_le(in);
    uint32_t b = read_u32_le(in + 4);
    if (logz_p) {
        std::memcpy(logz_p, &a, sizeof(a));
    }
    if (delta) {
        std::memcpy(delta, &b, sizeof(b));
    }
}

hm_transport_status_t hm_rdma_bf16_wave32_pack(
    const uint16_t *weights, uint32_t count, uint8_t *out, uint64_t capacity,
    uint64_t *out_bytes) {
    if (weights == nullptr || out == nullptr || out_bytes == nullptr || count == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint32_t hist[256] = {0};
    for (uint32_t i = 0; i < count; ++i) {
        ++hist[(weights[i] >> 7) & 0xffu];
    }
    uint32_t best_base = 0;
    uint32_t best_cov = 0;
    for (uint32_t base = 0; base <= 249; ++base) {
        uint32_t cov = 0;
        for (uint32_t e = 0; e < 7; ++e) {
            cov += hist[base + e];
        }
        if (cov > best_cov) {
            best_cov = cov;
            best_base = base;
        }
    }
    static const uint8_t kLut[7] = {0, 1, 2, 3, 4, 5, 6};
    uint64_t blocks = (static_cast<uint64_t>(count) + 31u) / 32u;
    uint64_t pos = 0;
    if (capacity < 13 || capacity - 13 < pos) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    std::memcpy(out + pos, "W32B", 4);
    pos += 4;
    write_u64_le(out + pos, count);
    pos += 8;
    out[pos++] = static_cast<uint8_t>(best_base);
    for (uint64_t b = 0; b < blocks; ++b) {
        uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(32, count - b * 32));
        uint8_t lows[32] = {0};
        uint8_t codes[12] = {0};
        uint16_t escapes[32];
        uint32_t esc_count = 0;
        for (uint32_t j = 0; j < n; ++j) {
            uint16_t u = weights[b * 32 + j];
            uint32_t exp = (u >> 7) & 0xffu;
            uint8_t low = static_cast<uint8_t>(((u >> 15) & 1u) << 7 | (u & 0x7fu));
            lows[j] = low;
            uint8_t code = 7;
            if (exp >= best_base && exp < best_base + 7) {
                code = kLut[exp - best_base];
            } else {
                escapes[esc_count++] = u;
            }
            uint32_t bit = j * 3u;
            for (uint32_t k = 0; k < 3; ++k) {
                if ((code >> k) & 1u) {
                    codes[(bit + k) / 8] |= static_cast<uint8_t>(1u << ((bit + k) % 8));
                }
            }
        }
        uint64_t need = 32 + 12 + 1 + static_cast<uint64_t>(esc_count) * 2;
        if (pos > capacity || need > capacity - pos) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        std::memcpy(out + pos, lows, 32);
        pos += 32;
        std::memcpy(out + pos, codes, 12);
        pos += 12;
        out[pos++] = static_cast<uint8_t>(esc_count);
        for (uint32_t e = 0; e < esc_count; ++e) {
            out[pos++] = static_cast<uint8_t>(escapes[e] & 0xffu);
            out[pos++] = static_cast<uint8_t>(escapes[e] >> 8);
        }
    }
    *out_bytes = pos;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_bf16_wave32_unpack(
    const uint8_t *packed, uint64_t packed_bytes, uint16_t *weights, uint32_t count) {
    if (packed == nullptr || weights == nullptr || count == 0 || packed_bytes < 13 ||
        std::memcmp(packed, "W32B", 4) != 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t got_count = read_u64_le(packed + 4);
    if (got_count != count || packed[12] > 249) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    uint32_t base = packed[12];
    uint64_t pos = 13;
    uint64_t blocks = (static_cast<uint64_t>(count) + 31u) / 32u;
    for (uint64_t b = 0; b < blocks; ++b) {
        if (pos > packed_bytes || packed_bytes - pos < 45) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        const uint8_t *lows = packed + pos;
        pos += 32;
        const uint8_t *codes = packed + pos;
        pos += 12;
        uint32_t esc_count = packed[pos++];
        if (esc_count > 32 || pos > packed_bytes ||
            packed_bytes - pos < static_cast<uint64_t>(esc_count) * 2) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(32, count - b * 32));
        uint32_t esc_cursor = 0;
        for (uint32_t j = 0; j < n; ++j) {
            uint32_t bit = j * 3u;
            uint8_t code = 0;
            for (uint32_t k = 0; k < 3; ++k) {
                if ((codes[(bit + k) / 8] >> ((bit + k) % 8)) & 1u) {
                    code |= static_cast<uint8_t>(1u << k);
                }
            }
            uint8_t low = lows[j];
            if (code == 7) {
                if (esc_cursor >= esc_count) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
                weights[b * 32 + j] = static_cast<uint16_t>(
                    packed[pos + esc_cursor * 2] |
                    (static_cast<uint16_t>(packed[pos + esc_cursor * 2 + 1]) << 8));
                ++esc_cursor;
            } else {
                uint16_t sign = static_cast<uint16_t>((low >> 7) & 1u) << 15;
                uint16_t mant = static_cast<uint16_t>(low & 0x7fu);
                uint16_t exp = static_cast<uint16_t>((base + code) << 7);
                weights[b * 32 + j] = static_cast<uint16_t>(sign | exp | mant);
            }
        }
        if (esc_cursor != esc_count) {
            return HM_TRANSPORT_E_BAD_LAYOUT;
        }
        pos += esc_count * 2;
    }
    return pos == packed_bytes ? HM_TRANSPORT_OK : HM_TRANSPORT_E_BAD_LAYOUT;
}

void hm_rdma_control_init(hm_rdma_control_state_t *state, uint32_t steps) {
    if (state) {
        /* step_id is 1-based to match hm_step_batch_t.step_id. */
        state->next_step = 1;
        state->steps = steps == 0 || steps > HM_RDMA_CONTROL_STEPS ? HM_RDMA_CONTROL_STEPS : steps;
    }
}

hm_transport_status_t hm_rdma_control_next(
    hm_rdma_control_state_t *state, uint64_t step_id, uint32_t *slot_out) {
    if (state == nullptr || state->steps == 0 || state->steps > HM_RDMA_CONTROL_STEPS ||
        step_id == 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (step_id != state->next_step) {
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    if (slot_out) {
        *slot_out = static_cast<uint32_t>((step_id - 1) % state->steps);
    }
    ++state->next_step;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_config_default(hm_rdma_config_t *cfg, uint32_t node_id) {
    if (cfg == nullptr || node_id >= HM_RDMA_WORLD_SIZE) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->node_id = node_id;
    cfg->max_payload_bytes = 4u * 1024u * 1024u;
    cfg->slots = HM_RDMA_RING_DEPTH;
    cfg->inline_bytes = 96;
    cfg->one_round_threshold_bytes = HM_RDMA_DEFAULT_THRESHOLD_BYTES;
    cfg->collective_timeout_ns = HM_RDMA_DEFAULT_TIMEOUT_NS;
    cfg->watchdog_period_ms = HM_RDMA_DEFAULT_WATCHDOG_MS;
    cfg->link_count = HM_RDMA_LINKS;
    cfg->qps_per_peer = HM_RDMA_DEFAULT_QPS;
    cfg->stripe_min_bytes = HM_RDMA_STRIPE_MIN_BYTES;
    std::snprintf(cfg->key_path, sizeof(cfg->key_path), "/etc/halomesh/fabric.key");
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        cfg->links[i].port_num = 1;
        cfg->links[i].fabric_prefix_len = 30;
        std::snprintf(cfg->links[i].driver, sizeof(cfg->links[i].driver), "ice");
    }
    const char *threshold_env = std::getenv("HM_RDMA_TWO_ROUND_THRESHOLD");
    // Optional byte threshold for hm_rdma_engine_acquire protocol selection.
    if (threshold_env != nullptr && threshold_env[0] != '\0') {
        uint64_t value = 0;
        for (const char *p = threshold_env; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9' ||
                value > (UINT64_MAX - static_cast<uint64_t>(*p - '0')) / 10) {
                return HM_TRANSPORT_E_INVALID;
            }
            value = value * 10 + static_cast<uint64_t>(*p - '0');
        }
        if (value == 0) {
            return HM_TRANSPORT_E_INVALID;
        }
        cfg->one_round_threshold_bytes = value;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_engine_create(
    const hm_rdma_config_t *cfg, hm_rdma_engine_t **out_engine) {
    return hm_rdma_engine_create_with_alloc(cfg, nullptr, nullptr, nullptr, out_engine);
}

static hm_transport_status_t create_engine(
    const hm_rdma_config_t *cfg, hm_rdma_alloc_fn alloc_fn, hm_rdma_free_fn free_fn,
    void *alloc_ctx, hm_rdma_engine_t **out_engine, bool apply_affinity) {
    if (cfg == nullptr || out_engine == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_engine = nullptr;
    if ((alloc_fn == nullptr) != (free_fn == nullptr)) {
        return HM_TRANSPORT_E_INVALID;
    }
    hm_rdma_engine_t *engine = nullptr;
    try {
        if (cfg->node_id >= HM_RDMA_WORLD_SIZE || cfg->link_count != HM_RDMA_LINKS ||
            cfg->slots < 2 || cfg->slots > HM_RDMA_MAX_SLOTS ||
            cfg->max_payload_bytes == 0 ||
            cfg->max_payload_bytes > HM_RDMA_MAX_PAYLOAD_BYTES ||
            (cfg->max_payload_bytes % 4) != 0 ||
            cfg->inline_bytes > HM_RDMA_INLINE_MAX_BYTES ||
            cfg->one_round_threshold_bytes == 0 ||
            cfg->collective_timeout_ns == 0 ||
            cfg->collective_timeout_ns > 1000000000ULL ||
            cfg->watchdog_period_ms == 0 || cfg->watchdog_period_ms > 1000 ||
            (cfg->qps_per_peer != 1u && cfg->qps_per_peer != 2u &&
             cfg->qps_per_peer != 4u) ||
            !has_nul(cfg->key_path, sizeof(cfg->key_path)) || cfg->key_path[0] == '\0') {
            return HM_TRANSPORT_E_INVALID;
        }
        if (cfg->links[0].peer_id == cfg->node_id ||
            cfg->links[1].peer_id == cfg->node_id ||
            cfg->links[0].peer_id == cfg->links[1].peer_id ||
            cfg->links[0].peer_id >= HM_RDMA_WORLD_SIZE ||
            cfg->links[1].peer_id >= HM_RDMA_WORLD_SIZE) {
            return HM_TRANSPORT_E_INVALID;
        }
        if (apply_affinity) {
            hm_transport_status_t affinity_st = hm_rdma_set_cpu_affinity();
            if (affinity_st != HM_TRANSPORT_OK) {
                return affinity_st;
            }
        }
        uint64_t stride = align_up(cfg->max_payload_bytes, 4096);
        uint64_t pool_bytes = 0;
        if (mul_overflow_u64(stride, cfg->slots, &pool_bytes) ||
            pool_bytes > SIZE_MAX || pool_bytes > (8ULL << 30)) {
            return HM_TRANSPORT_E_INVALID;
        }
        uint8_t key[HM_RDMA_KEY_BYTES];
        hm_transport_status_t key_st = hm_rdma_key_load(cfg->key_path, key);
        hm_rdma_key_wipe(key);
        if (key_st != HM_TRANSPORT_OK) {
            return key_st;
        }
        engine = new (std::nothrow) hm_rdma_engine();
        if (!engine) {
            return HM_TRANSPORT_E_RDMA_INIT;
        }
        engine->cfg = *cfg;
        engine->slot_stride = stride;
        engine->pool_bytes = pool_bytes;
        hm_rdma_control_init(&engine->control, HM_RDMA_CONTROL_STEPS);
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            engine->peer_link[cfg->links[i].peer_id] = i;
            engine->links[i].cfg = cfg->links[i];
            engine->links[i].credit_src = static_cast<uint64_t *>(alloc_aligned(4096));
            engine->links[i].dummy = static_cast<uint8_t *>(alloc_aligned(4096));
            engine->links[i].credit_target = static_cast<uint8_t *>(alloc_aligned(4096));
            engine->links[i].inline_rx = static_cast<uint8_t *>(alloc_aligned(4096));
            engine->links[i].inline_rx_tx = static_cast<uint8_t *>(alloc_aligned(4096));
            if (!engine->links[i].credit_src || !engine->links[i].dummy ||
                !engine->links[i].credit_target || !engine->links[i].inline_rx ||
                !engine->links[i].inline_rx_tx) {
                destroy_resources(engine);
                delete engine;
                return HM_TRANSPORT_E_RDMA_INIT;
            }
        }
        engine->free_pool = free_fn;
        engine->alloc_ctx = alloc_ctx;
        void **pools[] = {&engine->tx_pool, &engine->out_pool,
                          &engine->links[0].rx_pool, &engine->links[1].rx_pool};
        for (void **pool : pools) {
            *pool = alloc_fn ? alloc_fn(pool_bytes, alloc_ctx) : alloc_aligned(pool_bytes);
            if (!*pool || reinterpret_cast<uintptr_t>(*pool) % 4096 != 0) {
                hm_transport_status_t st = *pool ? HM_TRANSPORT_E_INVALID : HM_TRANSPORT_E_RDMA_INIT;
                destroy_resources(engine);
                delete engine;
                return st;
            }
            if (alloc_fn) std::memset(*pool, 0, pool_bytes);
        }
        engine->control_ring = alloc_aligned(
            static_cast<size_t>(HM_RDMA_CONTROL_STEPS) * HM_RDMA_CONTROL_BYTES);
        if (!engine->control_ring) {
            destroy_resources(engine);
            delete engine;
            return HM_TRANSPORT_E_RDMA_INIT;
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            hm_transport_status_t vst = validate_link_cfg(link.cfg);
            if (vst != HM_TRANSPORT_OK) {
                destroy_resources(engine);
                delete engine;
                return vst;
            }
            uint32_t local_host = 0, peer_host = 0;
            parse_ipv4_host(link.cfg.local_ip, &local_host);
            parse_ipv4_host(link.cfg.peer_ip, &peer_host);
            link.local_ip[0] = static_cast<uint8_t>(local_host >> 24);
            link.local_ip[1] = static_cast<uint8_t>(local_host >> 16);
            link.local_ip[2] = static_cast<uint8_t>(local_host >> 8);
            link.local_ip[3] = static_cast<uint8_t>(local_host);
            link.expected_peer_ip[0] = static_cast<uint8_t>(peer_host >> 24);
            link.expected_peer_ip[1] = static_cast<uint8_t>(peer_host >> 16);
            link.expected_peer_ip[2] = static_cast<uint8_t>(peer_host >> 8);
            link.expected_peer_ip[3] = static_cast<uint8_t>(peer_host);
            link.ctx = open_device_by_name(link.cfg.dev_name);
            if (!link.ctx) {
                destroy_resources(engine);
                delete engine;
                return HM_TRANSPORT_E_RDMA_INIT;
            }
            hm_transport_status_t pst = query_and_validate_port(link);
            if (pst != HM_TRANSPORT_OK) {
                destroy_resources(engine);
                delete engine;
                return pst;
            }
            int async_flags = fcntl(link.ctx->async_fd, F_GETFL, 0);
            if (async_flags < 0 ||
                fcntl(link.ctx->async_fd, F_SETFL, async_flags | O_NONBLOCK) != 0) {
                destroy_resources(engine);
                delete engine;
                return HM_TRANSPORT_E_RDMA_INIT;
            }
            link.pd = ibv_alloc_pd(link.ctx);
            if (!link.pd) {
                destroy_resources(engine);
                delete engine;
                return HM_TRANSPORT_E_RDMA_INIT;
            }
            link.cq = ibv_create_cq(link.ctx, kCqDepth, nullptr, nullptr, 0);
            if (!link.cq) {
                destroy_resources(engine);
                delete engine;
                return HM_TRANSPORT_E_RDMA_INIT;
            }
            link.mr_tx = ibv_reg_mr(link.pd, engine->tx_pool, pool_bytes, IBV_ACCESS_LOCAL_WRITE);
            for (uint32_t s = 0; s < cfg->slots; ++s) {
                const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
                link.mr_rx_slot[s] = ibv_reg_mr(
                    link.pd, rx_slot_ptr(engine, i, s), cfg->max_payload_bytes, access);
                link.mr_out_slot[s] = ibv_reg_mr(
                    link.pd, out_slot_ptr(engine, s), cfg->max_payload_bytes, access);
            }
            link.mr_credit_target = ibv_reg_mr(
                link.pd, link.credit_target, kCreditStride,
                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            link.mr_credit_src = ibv_reg_mr(
                link.pd, link.credit_src, kCreditStride, IBV_ACCESS_LOCAL_WRITE);
            link.mr_dummy = ibv_reg_mr(link.pd, link.dummy, 16, IBV_ACCESS_LOCAL_WRITE);
            link.mr_inline_rx = ibv_reg_mr(
                link.pd, link.inline_rx, 2u * HM_RDMA_INLINE_MAX_BYTES,
                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            link.mr_inline_tx = ibv_reg_mr(
                link.pd, link.inline_rx_tx, HM_RDMA_INLINE_MAX_BYTES,
                IBV_ACCESS_LOCAL_WRITE);
            bool mrs_ok = link.mr_tx && link.mr_credit_target &&
                          link.mr_credit_src && link.mr_dummy && link.mr_inline_rx &&
                          link.mr_inline_tx;
            for (uint32_t s = 0; s < cfg->slots && mrs_ok; ++s) {
                if (!link.mr_rx_slot[s] || !link.mr_out_slot[s]) {
                    mrs_ok = false;
                }
            }
            if (!mrs_ok) {
                destroy_resources(engine);
                delete engine;
                return HM_TRANSPORT_E_RDMA_MR;
            }
            link.qps = cfg->qps_per_peer;
            link.actual_inline = UINT32_MAX;
            for (uint32_t l = 0; l < link.qps; ++l) {
                LaneRuntime &lane = link.lanes[l];
                struct ibv_qp_init_attr qa;
                std::memset(&qa, 0, sizeof(qa));
                qa.qp_type = IBV_QPT_RC;
                qa.send_cq = link.cq;
                qa.recv_cq = link.cq;
                qa.sq_sig_all = 0;
                qa.cap.max_send_wr = kMaxSendWr;
                qa.cap.max_recv_wr = 512;
                qa.cap.max_send_sge = 1;
                qa.cap.max_recv_sge = 1;
                qa.cap.max_inline_data = cfg->inline_bytes;
                lane.qp = ibv_create_qp(link.pd, &qa);
                if (!lane.qp) {
                    destroy_resources(engine);
                    delete engine;
                    return HM_TRANSPORT_E_RDMA_QP;
                }
                struct ibv_qp_attr qattr;
                struct ibv_qp_init_attr qinit;
                std::memset(&qattr, 0, sizeof(qattr));
                std::memset(&qinit, 0, sizeof(qinit));
                if (ibv_query_qp(lane.qp, &qattr, IBV_QP_CAP, &qinit) != 0) {
                    destroy_resources(engine);
                    delete engine;
                    return HM_TRANSPORT_E_RDMA_QP;
                }
                link.actual_inline =
                    std::min<uint32_t>(link.actual_inline, qinit.cap.max_inline_data);
                lane.rq_depth = std::min<uint32_t>(kMaxRecvDepth, qinit.cap.max_recv_wr);
                if (lane.rq_depth < 8) {
                    destroy_resources(engine);
                    delete engine;
                    return HM_TRANSPORT_E_RDMA_QP;
                }
                uint32_t psn = 0;
                if (!getrandom_bytes(&psn, sizeof(psn))) {
                    destroy_resources(engine);
                    delete engine;
                    return HM_TRANSPORT_E_RDMA_INIT;
                }
                lane.psn = psn & 0xffffffu;
                hm_rdma_signal_state_init(&lane.signal, kMaxUnsignaledWr);
                struct ibv_qp_attr init;
                std::memset(&init, 0, sizeof(init));
                init.qp_state = IBV_QPS_INIT;
                init.pkey_index = 0;
                init.port_num = link.cfg.port_num;
                init.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
                if (ibv_modify_qp(
                        lane.qp, &init,
                        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                            IBV_QP_ACCESS_FLAGS) != 0) {
                    destroy_resources(engine);
                    delete engine;
                    return HM_TRANSPORT_E_RDMA_QP;
                }
            }
            if (link.actual_inline == UINT32_MAX) {
                link.actual_inline = 0;
            }
            if (cfg->inline_bytes > 0 && link.actual_inline < cfg->inline_bytes) {
                destroy_resources(engine);
                delete engine;
                return HM_TRANSPORT_E_RDMA_QP;
            }
            hm_rdma_rx_init(&link.rx, cfg->slots);
            hm_rdma_inline_init(&link.inline_state, HM_RDMA_INLINE_MAX_BYTES);
            for (uint32_t l = 0; l < link.qps; ++l) {
                hm_transport_status_t rqst = refill_rq(engine, link, l);
                if (rqst != HM_TRANSPORT_OK) {
                    destroy_resources(engine);
                    delete engine;
                    return rqst;
                }
            }
        }
        *out_engine = engine;
        return HM_TRANSPORT_OK;
    } catch (...) {
        destroy_resources(engine);
        delete engine;
        return HM_TRANSPORT_E_RDMA_INIT;
    }
}

hm_transport_status_t hm_rdma_engine_create_with_alloc(
    const hm_rdma_config_t *cfg, hm_rdma_alloc_fn alloc_fn, hm_rdma_free_fn free_fn,
    void *alloc_ctx, hm_rdma_engine_t **out_engine) {
    return create_engine(cfg, alloc_fn, free_fn, alloc_ctx, out_engine, true);
}

#ifdef HALOMESH_ARMOR_DEDICATED_ROCE
hm_transport_status_t hm_rdma_armor_create(
    const hm_rdma_config_t *cfg, hm_rdma_engine_t **out_engine) {
    return create_engine(cfg, nullptr, nullptr, nullptr, out_engine, false);
}
#endif

hm_transport_status_t hm_rdma_engine_local_info(
    const hm_rdma_engine_t *engine, hm_rdma_local_info_t *out_info) {
    if (engine == nullptr || out_info == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_info, 0, sizeof(*out_info));
    out_info->node_id = engine->cfg.node_id;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const LinkRuntime &link = engine->links[i];
        hm_rdma_link_info_t &li = out_info->links[i];
        fill_link_info_common(
            link, engine->slot_stride, engine->cfg.slots,
            engine->cfg.max_payload_bytes, li);
        struct ibv_port_attr attr;
        std::memset(&attr, 0, sizeof(attr));
        if (!link.ctx || ibv_query_port(link.ctx, link.cfg.port_num, &attr) != 0) {
            return HM_TRANSPORT_E_RDMA_INIT;
        }
        li.active_mtu = static_cast<uint32_t>(attr.active_mtu);
    }
    try {
        std::lock_guard<std::mutex> lock(bootstrap_mutex);
        auto &binding = bootstrap_links[out_info->links[0].rx_base];
        binding.local = *out_info;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            auto &output = binding.local_output[i];
            output.out_base = reinterpret_cast<uint64_t>(engine->out_pool);
            for (uint32_t s = 0; s < engine->cfg.slots; ++s)
                output.rkey_out_slot[s] = engine->links[i].mr_out_slot[s]->rkey;
        }
    } catch (...) {
        return HM_TRANSPORT_E_RDMA_INIT;
    }
    return HM_TRANSPORT_OK;
}

static hm_transport_status_t bootstrap_engine(
    const hm_rdma_config_t *cfg,
    const hm_rdma_local_info_t *local,
    hm_rdma_local_info_t peer_infos[HM_RDMA_WORLD_SIZE - 1],
    uint32_t timeout_ms, uint16_t port) {
    if (cfg == nullptr || local == nullptr || peer_infos == nullptr ||
        local->node_id != cfg->node_id || timeout_ms == 0 || timeout_ms > 60000) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint8_t key[HM_RDMA_KEY_BYTES];
    hm_transport_status_t st = hm_rdma_key_load(cfg->key_path, key);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    struct KeyGuard {
        uint8_t *key;
        ~KeyGuard() { hm_rdma_key_wipe(key); }
    } key_guard{key};
    struct ThreadJoiner {
        std::thread *workers;
        uint32_t count;
        ~ThreadJoiner() {
            for (uint32_t i = 0; i < count; ++i) {
                if (workers[i].joinable()) {
                    workers[i].join();
                }
            }
        }
    };
    try {
        uint32_t key_id = hm_rdma_key_id(key);
        BootstrapHello local_hellos[HM_RDMA_LINKS], peer_hellos[HM_RDMA_LINKS];
        const uint64_t pool = local->links[0].rx_base;
        {
            std::lock_guard<std::mutex> lock(bootstrap_mutex);
            auto it = bootstrap_links.find(pool);
            if (it == bootstrap_links.end() ||
                std::memcmp(&it->second.local, local, sizeof(*local)) != 0)
                return HM_TRANSPORT_E_HANDSHAKE;
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                local_hellos[i].output = it->second.local_output[i];
                it->second.peer_output[i] = {};
            }
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            const auto &li = local->links[i];
            if (li.peer_id != cfg->links[i].peer_id || li.slots != cfg->slots ||
                li.max_payload_bytes != cfg->max_payload_bytes || li.qps_per_peer != cfg->qps_per_peer)
                return HM_TRANSPORT_E_HANDSHAKE;
            auto &header = local_hellos[i].header;
            fill_hello(*cfg, i, li, &header);
            header.key_id = key_id;
            if (!getrandom_bytes(header.nonce, HM_RDMA_NONCE_BYTES)) return HM_TRANSPORT_E_AUTH;
        }
        hm_transport_status_t results[HM_RDMA_LINKS] = {
            HM_TRANSPORT_E_RDMA_INIT, HM_TRANSPORT_E_RDMA_INIT};
        std::thread workers[HM_RDMA_LINKS];
        ThreadJoiner joiner{workers, HM_RDMA_LINKS};
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            workers[i] = std::thread([&, i]() {
                try {
                    results[i] = handshake_one_link(
                        *cfg, i, local_hellos[i], key, timeout_ms, port, &peer_hellos[i]);
                } catch (...) {
                    results[i] = HM_TRANSPORT_E_RDMA_INIT;
                }
            });
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            if (workers[i].joinable()) {
                workers[i].join();
            }
        }
        hm_rdma_key_wipe(key);
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            if (results[i] != HM_TRANSPORT_OK) {
                return results[i];
            }
        }
        std::memset(peer_infos, 0, sizeof(hm_rdma_local_info_t) * (HM_RDMA_WORLD_SIZE - 1));
        // Each configured link represents one distinct peer. Commit both
        // authenticated output descriptors together, after the workers join.
        if (peer_hellos[0].header.node_id == peer_hellos[1].header.node_id)
            return HM_TRANSPORT_E_AUTH;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            const auto &ph = peer_hellos[i].header;
            if (ph.node_id != local->links[i].peer_id || ph.link_index >= HM_RDMA_LINKS ||
                !hello_to_link_info(ph, cfg->node_id, &peer_infos[i].links[ph.link_index]))
                return HM_TRANSPORT_E_AUTH;
            peer_infos[i].node_id = ph.node_id;
        }
        std::lock_guard<std::mutex> lock(bootstrap_mutex);
        auto it = bootstrap_links.find(pool);
        if (it == bootstrap_links.end() ||
            std::memcmp(&it->second.local, local, sizeof(*local)) != 0)
            return HM_TRANSPORT_E_AUTH;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            it->second.peer[i] = peer_infos[i].links[peer_hellos[i].header.link_index];
            it->second.peer_output[i] = peer_hellos[i].output;
        }
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_RDMA_INIT;
    }
}

hm_transport_status_t hm_rdma_engine_bootstrap(
    const hm_rdma_config_t *cfg,
    const hm_rdma_local_info_t *local,
    hm_rdma_local_info_t peer_infos[HM_RDMA_WORLD_SIZE - 1],
    uint32_t timeout_ms) {
    return bootstrap_engine(cfg, local, peer_infos, timeout_ms, HM_RDMA_BOOTSTRAP_PORT);
}

#ifdef HALOMESH_ARMOR_DEDICATED_ROCE
hm_transport_status_t hm_rdma_armor_bootstrap(
    const hm_rdma_config_t *cfg, const hm_rdma_local_info_t *local,
    hm_rdma_local_info_t peers[HM_RDMA_LINKS], uint16_t port, uint32_t timeout_ms) {
    if (!port || port == HM_RDMA_BOOTSTRAP_PORT) return HM_TRANSPORT_E_INVALID;
    return bootstrap_engine(cfg, local, peers, timeout_ms, port);
}
#endif

hm_transport_status_t hm_rdma_engine_connect(
    hm_rdma_engine_t *engine,
    const hm_rdma_local_info_t *peer_infos,
    uint32_t peer_count) {
    if (engine == nullptr || peer_infos == nullptr ||
        peer_count != HM_RDMA_WORLD_SIZE - 1) {
        return HM_TRANSPORT_E_INVALID;
    }
    ApiBusyGuard guard(engine);
    if (!guard.locked) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        if (engine->connected) {
            return HM_TRANSPORT_E_INVALID;
        }
        hm_transport_status_t health = engine_health(engine);
        if (health != HM_TRANSPORT_OK) {
            return health;
        }
        struct PeerPlan {
            const hm_rdma_link_info_t *remote;
            OutputSlots output;
        };
        PeerPlan plans[HM_RDMA_LINKS]{};
        bool peer_seen[HM_RDMA_WORLD_SIZE] = {false, false, false};
        for (uint32_t k = 0; k < peer_count; ++k) {
            uint32_t pid = peer_infos[k].node_id;
            if (pid >= HM_RDMA_WORLD_SIZE || pid == engine->cfg.node_id || peer_seen[pid]) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
            peer_seen[pid] = true;
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            hm_transport_status_t local_st = query_and_validate_port(link);
            if (local_st != HM_TRANSPORT_OK) {
                return set_fatal(engine, local_st);
            }
            const hm_rdma_local_info_t *peer_info = nullptr;
            for (uint32_t k = 0; k < peer_count; ++k) {
                if (peer_infos[k].node_id == link.cfg.peer_id) {
                    peer_info = &peer_infos[k];
                    break;
                }
            }
            if (!peer_info) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
            const hm_rdma_link_info_t *remote = nullptr;
            for (uint32_t j = 0; j < HM_RDMA_LINKS; ++j) {
                if (peer_info->links[j].peer_id == engine->cfg.node_id &&
                    peer_info->links[j].qpn != 0) {
                    if (remote) {
                        return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                    }
                    remote = &peer_info->links[j];
                }
            }
            if (!remote) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
            for (uint32_t prev = 0; prev < i; ++prev) {
                if (plans[prev].remote == remote) {
                    return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                }
            }
            uint8_t peer_gid_ipv4[4];
            if (!ipv4_from_gid(remote->gid, peer_gid_ipv4) ||
                std::memcmp(peer_gid_ipv4, link.expected_peer_ip, 4) != 0) {
                return set_fatal(engine, HM_TRANSPORT_E_GID_MISMATCH);
            }
            if (remote->active_mtu != static_cast<uint32_t>(IBV_MTU_4096)) {
                return set_fatal(engine, HM_TRANSPORT_E_UNSUPPORTED_MTU);
            }
            if (remote->qpn == 0 || remote->qpn > 0xffffffu ||
                remote->psn > 0xffffffu || remote->rkey_credit == 0 ||
                remote->rkey_inline == 0 || remote->inline_base == 0 ||
                remote->rx_base == 0 || remote->credit_base == 0 ||
                (remote->rx_base & 4095u) != 0 || (remote->credit_base & 4095u) != 0 ||
                (remote->inline_base & 4095u) != 0 ||
                remote->qps_per_peer != link.qps ||
                remote->slots != engine->cfg.slots ||
                remote->max_payload_bytes != engine->cfg.max_payload_bytes ||
                remote->slot_stride != engine->slot_stride ||
                remote->credit_stride != kCreditStride ||
                remote->rx_base > (1ULL << 56) || remote->credit_base > (1ULL << 56) ||
                remote->inline_base > (1ULL << 56)) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
            for (uint32_t l = 0; l < link.qps; ++l) {
                if (remote->lane_qpn[l] == 0 || remote->lane_qpn[l] > 0xffffffu ||
                    remote->lane_psn[l] > 0xffffffu) {
                    return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                }
            }
            if (remote->lane_qpn[0] != remote->qpn ||
                remote->lane_psn[0] != remote->psn) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
            for (uint32_t s = 0; s < engine->cfg.slots; ++s) {
                if (remote->rkey_rx_slot[s] == 0) {
                    return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                }
            }
            plans[i].remote = remote;
        }
        {
            std::lock_guard<std::mutex> lock(bootstrap_mutex);
            auto it = bootstrap_links.find(reinterpret_cast<uint64_t>(engine->links[0].rx_pool));
            if (it == bootstrap_links.end()) return set_fatal(engine, HM_TRANSPORT_E_AUTH);
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const auto &peer = it->second.peer[i];
                if (!it->second.peer_output[i].out_base ||
                    std::memcmp(&peer, plans[i].remote, sizeof(peer)) != 0)
                    return set_fatal(engine, HM_TRANSPORT_E_AUTH);
                plans[i].output = it->second.peer_output[i];
            }
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            const hm_rdma_link_info_t *remote = plans[i].remote;
            link.peer.peer_id = link.cfg.peer_id;
            link.peer.rkey_credit = remote->rkey_credit;
            link.peer.rkey_inline = remote->rkey_inline;
            link.peer.rx_base = remote->rx_base;
            link.peer.output = plans[i].output;
            link.peer.credit_base = remote->credit_base;
            link.peer.inline_base = remote->inline_base;
            link.peer.slot_stride = remote->slot_stride;
            link.peer.credit_stride = remote->credit_stride;
            for (uint32_t s = 0; s < engine->cfg.slots; ++s) {
                link.peer.rkey_rx_slot[s] = remote->rkey_rx_slot[s];
            }
            for (uint32_t l = 0; l < link.qps; ++l) {
                LaneRuntime &lane = link.lanes[l];
                struct ibv_qp_attr rtr;
                std::memset(&rtr, 0, sizeof(rtr));
                rtr.qp_state = IBV_QPS_RTR;
                rtr.path_mtu = IBV_MTU_4096;
                rtr.dest_qp_num = remote->lane_qpn[l];
                rtr.rq_psn = remote->lane_psn[l];
                rtr.max_dest_rd_atomic = 1;
                rtr.min_rnr_timer = 12;
                rtr.ah_attr.is_global = 1;
                rtr.ah_attr.port_num = link.cfg.port_num;
                rtr.ah_attr.sl = 0;
                std::memcpy(rtr.ah_attr.grh.dgid.raw, remote->gid, 16);
                rtr.ah_attr.grh.sgid_index = link.cfg.gid_index;
                rtr.ah_attr.grh.hop_limit = 1;
                rtr.ah_attr.grh.traffic_class = HM_RDMA_TOS;
                rtr.ah_attr.grh.flow_label = 0;
                if (ibv_modify_qp(
                        lane.qp, &rtr,
                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                            IBV_QP_MIN_RNR_TIMER) != 0) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
                }
                struct ibv_qp_attr rts;
                std::memset(&rts, 0, sizeof(rts));
                rts.qp_state = IBV_QPS_RTS;
                rts.sq_psn = lane.psn;
                rts.timeout = HM_RDMA_QP_TIMEOUT;
                rts.retry_cnt = HM_RDMA_RETRY_CNT;
                rts.rnr_retry = HM_RDMA_RNR_RETRY;
                rts.max_rd_atomic = 1;
                if (ibv_modify_qp(
                        lane.qp, &rts,
                        IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                            IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_QP);
                }
            }
        }
        engine->connected = true;
        engine->monitor_stop.store(false, std::memory_order_release);
        engine->monitor_thread = std::thread(monitor_main, engine);
        return HM_TRANSPORT_OK;
    } catch (...) {
        return set_fatal(engine, HM_TRANSPORT_E_RDMA_INIT);
    }
}

hm_transport_status_t hm_rdma_engine_health(const hm_rdma_engine_t *engine) {
    if (engine == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    int value = engine->fatal_status.load(std::memory_order_acquire);
    if (value != 0) {
        return static_cast<hm_transport_status_t>(value);
    }
    if (!engine->connected) {
        return HM_TRANSPORT_E_INVALID;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_engine_acquire(
    hm_rdma_engine_t *engine, uint32_t payload_bytes, hm_rdma_collective_t *out_collective) {
    if (engine == nullptr || out_collective == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    int protocol = hm_rdma_select_protocol(payload_bytes, engine->cfg.one_round_threshold_bytes);
    if (protocol < 0) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint32_t mode = protocol == 0 ? HM_RDMA_MODE_ONE_ROUND_FP32 : HM_RDMA_MODE_TWO_ROUND_FP32;
    return hm_rdma_engine_acquire_ex(engine, payload_bytes, mode, 0, 0, 0, out_collective);
}

static hm_transport_status_t acquire_impl(
    hm_rdma_engine_t *engine, uint32_t payload_bytes, uint32_t mode, uint32_t rows,
    uint32_t cols, uint32_t tail_cols, uint32_t max_chunks,
    hm_rdma_collective_t *out_collective) {
    if (engine == nullptr || out_collective == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    ApiBusyGuard guard(engine);
    if (!guard.locked) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        hm_transport_status_t health = hm_rdma_engine_health(engine);
        if (health != HM_TRANSPORT_OK) {
            return health;
        }
        if (engine->in_flight || payload_bytes == 0 ||
            payload_bytes > engine->cfg.max_payload_bytes || (payload_bytes % 4) != 0 ||
            (!is_one_round(mode) && !is_two_round(mode)) ||
            max_chunks > HM_RDMA_MAX_TILES ||
            (max_chunks != 0 && !is_two_round(mode))) {
            return HM_TRANSPORT_E_INVALID;
        }
        bool one_round = is_one_round(mode);
        uint64_t wire_bytes = bf16_input(mode) ? payload_bytes / 2 : payload_bytes;
        uint64_t out_bytes = bf16_output(mode) ? payload_bytes / 2 : payload_bytes;
        // Two-round sharding needs three nonempty 64-byte blocks.
        if (is_two_round(mode) && wire_bytes <= 128) {
            return HM_TRANSPORT_E_INVALID;
        }
        hm_rdma_tile_plan_t plan;
        std::memset(&plan, 0, sizeof(plan));
        plan.count = 1;
        plan.tail_index = 0;
        plan.offset[0] = 0;
        plan.length[0] = static_cast<uint32_t>(wire_bytes);
        uint32_t tile_count = 1;
        if (one_round) {
            if (rows != 0 || cols != 0 || tail_cols != 0) {
                if (rows == 0 || cols == 0 || tail_cols > cols) {
                    return HM_TRANSPORT_E_INVALID;
                }
                uint64_t elems = 0;
                if (mul_overflow_u64(rows, cols, &elems)) {
                    return HM_TRANSPORT_E_INVALID;
                }
                uint64_t logical = 0;
                if (mul_overflow_u64(elems, 4, &logical) ||
                    logical != payload_bytes) {
                    return HM_TRANSPORT_E_INVALID;
                }
                if (tail_cols > 0) {
                    uint64_t tail_elems = 0;
                    uint64_t tail_bytes = 0;
                    uint32_t elem = bf16_input(mode) ? 2u : 4u;
                    if (mul_overflow_u64(rows, tail_cols, &tail_elems) ||
                        mul_overflow_u64(tail_elems, elem, &tail_bytes) ||
                        tail_bytes == 0 || tail_bytes > wire_bytes) {
                        return HM_TRANSPORT_E_INVALID;
                    }
                    hm_transport_status_t pst =
                        hm_rdma_plan_tiles(wire_bytes, tail_bytes, 8, &plan);
                    if (pst != HM_TRANSPORT_OK) {
                        return pst;
                    }
                    tile_count = plan.count;
                }
            }
        } else if (rows != 0 || cols != 0 || tail_cols != 0) {
            return HM_TRANSPORT_E_INVALID;
        }
        const uint32_t qps = engine->cfg.qps_per_peer;
        if (qps == 0 || qps > HM_RDMA_MAX_LANES) {
            return HM_TRANSPORT_E_INVALID;
        }
        const uint32_t max_wrs_per_lane =
            max_chunks > 0
                ? 2u * ((max_chunks + qps - 1u) / qps)
                : (one_round ? tile_count : 2u);
        uint64_t seq = engine->next_seq;
        uint32_t slot = static_cast<uint32_t>(seq % engine->cfg.slots);
        uint64_t deadline = sat_add(now_ns(), engine->cfg.collective_timeout_ns);
        uint64_t spins = 0;
        for (;;) {
            bool ready = true;
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                if (!hm_rdma_ring_slot_reusable(
                        seq, engine->cfg.slots, engine->links[i].rx.last_rx_seq)) {
                    ready = false;
                }
                for (uint32_t l = 0; l < engine->links[i].qps; ++l) {
                    const LaneRuntime &lane = engine->links[i].lanes[l];
                    uint64_t prev_wr =
                        std::max(lane.tx_last_wr[slot], lane.out_last_wr[slot]);
                    if (prev_wr != 0 && lane.completed_wr_total < prev_wr) {
                        ready = false;
                    }
                    if (!lane_has_sq_headroom(lane, max_wrs_per_lane)) {
                        ready = false;
                    }
                }
            }
            if (ready) {
                break;
            }
            hm_transport_status_t pst = poll_all_links(engine);
            if (pst != HM_TRANSPORT_OK) {
                return pst;
            }
            if ((spins & kDeadlineCheckMask) == 0 && now_ns() >= deadline) {
                return set_fatal(engine, HM_TRANSPORT_E_CREDIT_TIMEOUT);
            }
            ++spins;
            cpu_relax();
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            hm_rdma_rx_begin_params_t rp{};
            rp.seq = seq;
            rp.mode = mode;
            rp.wire_bytes = wire_bytes;
            rp.tile_count = tile_count;
            rp.local_rank = engine->cfg.node_id;
            rp.peer_id = link.cfg.peer_id;
            rp.qps = engine->cfg.qps_per_peer;
            rp.rows = rows;
            rp.stripe_min_bytes = engine->cfg.stripe_min_bytes;
            rp.tile_plan = plan.count > 1 ? &plan : nullptr;
            hm_transport_status_t bst =
                max_chunks == 0
                    ? hm_rdma_rx_begin(&link.rx, &rp)
                    : hm_rdma_rx_begin_chunked(&link.rx, &rp, max_chunks);
            if (bst != HM_TRANSPORT_OK) {
                return set_fatal(engine, bst);
            }
        }
        uint64_t tx_slot = seq % engine->cfg.slots;
        uint8_t *tx = tx_slot_ptr(engine, tx_slot);
        uint8_t *out = out_slot_ptr(engine, slot);
        auto shrink_clear = [](uint8_t *base, uint64_t &dirty, uint64_t need) {
            if (need < dirty) {
                std::memset(base + need, 0, static_cast<size_t>(dirty - need));
            }
            dirty = need;
        };
        shrink_clear(tx, engine->tx_dirty[slot], wire_bytes);
        shrink_clear(out, engine->out_dirty[slot], out_bytes);
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            shrink_clear(rx_slot_ptr(engine, i, slot), link.rx_dirty[slot], wire_bytes);
        }
        engine->acquired_seq = seq;
        engine->acquired_payload = payload_bytes;
        engine->acquired_wire_bytes = wire_bytes;
        engine->acquired_slot = slot;
        engine->acquired_tx_slot = tx_slot;
        engine->acquired_mode = mode;
        engine->acquired_chunk_max = max_chunks;
        engine->acquired_tile_count = tile_count;
        engine->acquired_tail_cols = tail_cols;
        engine->acquired_rows = rows;
        engine->acquired_cols = cols;
        engine->acquired_tx = tx;
        engine->acquired_plan = plan;
        uint32_t in_dtype = bf16_input(mode) ? HM_RDMA_DTYPE_BF16 : HM_RDMA_DTYPE_FP32;
        uint32_t out_dtype = bf16_output(mode) ? HM_RDMA_DTYPE_BF16 : HM_RDMA_DTYPE_FP32;
        engine->acquired_input_dtype = in_dtype;
        engine->acquired_output_dtype = out_dtype;
        engine->acquired_input_bytes = wire_bytes;
        engine->acquired_output_bytes = out_bytes;
        std::memset(out_collective, 0, sizeof(*out_collective));
        out_collective->slot = slot;
        out_collective->payload_bytes = payload_bytes;
        out_collective->protocol = one_round ? 0u : 1u;
        out_collective->mode = mode;
        out_collective->tail_cols = tail_cols;
        out_collective->rows = rows;
        out_collective->cols = cols;
        out_collective->input_dtype = in_dtype;
        out_collective->output_dtype = out_dtype;
        out_collective->input_bytes = wire_bytes;
        out_collective->output_bytes = out_bytes;
        out_collective->seq = seq;
        out_collective->tx = tx;
        out_collective->result = nullptr;
        out_collective->result_storage = out;
        engine->in_flight = true;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_FATAL;
    }
}

hm_transport_status_t hm_rdma_engine_acquire_ex(
    hm_rdma_engine_t *engine, uint32_t payload_bytes, uint32_t mode, uint32_t rows,
    uint32_t cols, uint32_t tail_cols, hm_rdma_collective_t *out_collective) {
    return acquire_impl(engine, payload_bytes, mode, rows, cols, tail_cols, 0,
                        out_collective);
}

hm_transport_status_t hm_rdma_engine_acquire_chunked(
    hm_rdma_engine_t *engine, uint32_t payload_bytes, uint32_t mode,
    uint32_t max_chunks, hm_rdma_collective_t *out_collective) {
    if (engine == nullptr || out_collective == nullptr ||
        max_chunks > HM_RDMA_MAX_TILES || !is_two_round(mode)) {
        return HM_TRANSPORT_E_INVALID;
    }
    return acquire_impl(engine, payload_bytes, mode, 0, 0, 0, max_chunks,
                        out_collective);
}

hm_transport_status_t hm_rdma_engine_allreduce(
    hm_rdma_engine_t *engine, hm_rdma_collective_t *collective) {
    if (engine == nullptr || collective == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    ApiBusyGuard guard(engine);
    if (!guard.locked) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        hm_transport_status_t health = hm_rdma_engine_health(engine);
        if (health != HM_TRANSPORT_OK) {
            return health;
        }
        if (!engine->in_flight) {
            return HM_TRANSPORT_E_INVALID;
        }
        if (collective->seq != engine->acquired_seq ||
            collective->payload_bytes != engine->acquired_payload ||
            collective->mode != engine->acquired_mode ||
            collective->slot != engine->acquired_slot ||
            collective->tail_cols != engine->acquired_tail_cols ||
            collective->rows != engine->acquired_rows ||
            collective->cols != engine->acquired_cols ||
            collective->input_dtype != engine->acquired_input_dtype ||
            collective->output_dtype != engine->acquired_output_dtype ||
            collective->input_bytes != engine->acquired_input_bytes ||
            collective->output_bytes != engine->acquired_output_bytes ||
            reinterpret_cast<uint64_t>(collective->tx) !=
                reinterpret_cast<uint64_t>(engine->acquired_tx)) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
        }
        collective->result = nullptr;
        uint64_t deadline = sat_add(now_ns(), engine->cfg.collective_timeout_ns);
        uint64_t seq = engine->acquired_seq;
        uint32_t slot = engine->acquired_slot;
        uint64_t tx_slot = engine->acquired_tx_slot;
        uint32_t mode = engine->acquired_mode;
        uint8_t *tx_bytes = reinterpret_cast<uint8_t *>(engine->acquired_tx);
        uint8_t *out = out_slot_ptr(engine, slot);
        uint32_t local_rank = engine->cfg.node_id;

        uint64_t wire_bytes = engine->acquired_wire_bytes;
        auto reduce_span = [&](uint64_t offset, uint64_t bytes, uint8_t *dst) {
            const uint8_t *p[HM_RDMA_WORLD_SIZE]{};
            p[local_rank] = tx_bytes + offset;
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                p[engine->links[i].cfg.peer_id] = rx_slot_ptr(engine, i, slot) + offset;
            }
            reduce3_span(p[0], p[1], p[2], dst, static_cast<size_t>(bytes),
                         bf16_input(mode), bf16_output(mode));
        };

        if (is_one_round(mode)) {
            const hm_rdma_tile_plan_t &plan = engine->acquired_plan;
            bool striped = hm_rdma_stripe_eligible(
                wire_bytes, engine->cfg.qps_per_peer, engine->acquired_rows,
                engine->cfg.stripe_min_bytes);
            hm_rdma_stripe_plan_t stripe;
            std::memset(&stripe, 0, sizeof(stripe));
            if (striped) {
                hm_transport_status_t sst =
                    hm_rdma_stripe_plan(wire_bytes, engine->cfg.qps_per_peer, &stripe);
                if (sst != HM_TRANSPORT_OK) {
                    return set_fatal(engine, sst);
                }
            }
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                uint64_t remote =
                    link.peer.rx_base + static_cast<uint64_t>(slot) * link.peer.slot_stride;
                hm_transport_status_t st;
                if (striped) {
                    st = post_striped_region(
                        engine, link, tx_bytes, link.mr_tx->lkey, remote,
                        link.peer.rkey_rx_slot[slot], stripe, HM_RDMA_TAG_OP_DATA,
                        static_cast<uint8_t>(slot), seq, true);
                    if (st != HM_TRANSPORT_OK) {
                        return st;
                    }
                    for (uint32_t l = 0; l < stripe.lanes; ++l) {
                        if ((stripe.active_mask & (1u << l)) != 0) {
                            link.lanes[l].tx_last_wr[tx_slot] =
                                link.lanes[l].posted_wr_total;
                        }
                    }
                } else {
                    st = post_write_plan_to_lane(
                        engine, link, 0, tx_bytes, link.mr_tx->lkey, remote,
                        link.peer.rkey_rx_slot[slot], plan, HM_RDMA_TAG_OP_DATA,
                        static_cast<uint8_t>(slot), seq, true);
                    if (st != HM_TRANSPORT_OK) {
                        return st;
                    }
                    link.lanes[0].tx_last_wr[tx_slot] =
                        link.lanes[0].posted_wr_total;
                }
            }
            hm_transport_status_t wst = wait_links(engine, deadline, [&]() -> bool {
                for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                    const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                    if (rs.seq != seq || !rs.data_done) {
                        return false;
                    }
                }
                return true;
            });
            if (wst != HM_TRANSPORT_OK) {
                return wst;
            }
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                if (rs.seq != seq || !rs.data_done || rs.data_bytes != wire_bytes) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                }
            }
            reduce_span(0, wire_bytes, out);
            collective->result = out;
            engine->in_flight = false;
            engine->next_seq = seq + 1;
            return HM_TRANSPORT_OK;
        }

        if (!is_two_round(mode)) {
            return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
        }
        uint64_t bounds[4] = {0, 0, 0, 0};
        hm_transport_status_t bst = hm_rdma_shard_bounds(wire_bytes, bounds);
        if (bst != HM_TRANSPORT_OK) {
            return set_fatal(engine, bst);
        }
        for (uint32_t r = 0; r < 3; ++r) {
            if (bounds[r + 1] - bounds[r] == 0) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
        }
        uint64_t min_phase1 = UINT64_MAX;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            min_phase1 = std::min(min_phase1, bounds[r + 1] - bounds[r]);
        }
        bool phase1_striped = hm_rdma_stripe_eligible(
            min_phase1, engine->cfg.qps_per_peer, engine->acquired_rows,
            engine->cfg.stripe_min_bytes) != 0;
        uint32_t qps = engine->cfg.qps_per_peer;
        uint64_t own_start = bounds[local_rank];
        uint64_t own_len = bounds[local_rank + 1] - bounds[local_rank];
        // Both peers write their disjoint thirds of out. No rank can begin
        // this phase until our DATA send, after acquire retired the old slot.
        uint32_t divisor = mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;
        if ((own_start % divisor) != 0 || (own_len % divisor) != 0) {
            return set_fatal(engine, HM_TRANSPORT_E_INVALID);
        }
        uint64_t local_send_off = own_start / divisor;
        uint64_t send_len64 = own_len / divisor;
        if (send_len64 == 0 || send_len64 > UINT32_MAX) {
            return set_fatal(engine, HM_TRANSPORT_E_INVALID);
        }
        if (engine->acquired_chunk_max != 0) {
            uint32_t max_chunks = engine->acquired_chunk_max;
            uint32_t input_elem = bf16_input(mode) ? 2u : 4u;
            hm_rdma_chunk_plan_t own_p1;
            hm_rdma_chunk_plan_t own_p2;
            hm_transport_status_t cst =
                hm_rdma_plan_chunks(own_len, max_chunks, qps, &own_p1);
            if (cst != HM_TRANSPORT_OK) {
                return set_fatal(engine, cst);
            }
            cst = hm_rdma_plan_chunks(send_len64, max_chunks, qps, &own_p2);
            if (cst != HM_TRANSPORT_OK) {
                return set_fatal(engine, cst);
            }
            hm_rdma_chunk_plan_t peer_p1[HM_RDMA_LINKS];
            std::memset(peer_p1, 0, sizeof(peer_p1));
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                uint32_t owner = engine->links[i].cfg.peer_id;
                uint64_t send_len_peer = bounds[owner + 1] - bounds[owner];
                cst = hm_rdma_plan_chunks(send_len_peer, max_chunks, qps,
                                          &peer_p1[i]);
                if (cst != HM_TRANSPORT_OK) {
                    return set_fatal(engine, cst);
                }
                for (uint32_t c = 0; c < peer_p1[i].count; ++c) {
                    if ((peer_p1[i].offset[c] % input_elem) != 0 ||
                        (peer_p1[i].length[c] % input_elem) != 0 ||
                        (divisor != 1 && (peer_p1[i].length[c] % divisor) != 0)) {
                        return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                    }
                }
            }
            for (uint32_t c = 0; c < own_p1.count; ++c) {
                if ((own_p1.offset[c] % input_elem) != 0 ||
                    (own_p1.length[c] % input_elem) != 0 ||
                    (divisor != 1 && (own_p1.length[c] % divisor) != 0)) {
                    return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                }
            }
            bool p2_lane_active[HM_RDMA_MAX_LANES] = {false, false, false, false};
            uint32_t p2_lane_total[HM_RDMA_MAX_LANES] = {0, 0, 0, 0};
            for (uint32_t j = 0; j < own_p2.count; ++j) {
                const uint32_t lane = own_p2.lane[j];
                if (lane >= qps || lane >= HM_RDMA_MAX_LANES) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
                }
                p2_lane_active[lane] = true;
                ++p2_lane_total[lane];
            }
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                uint32_t owner = link.cfg.peer_id;
                uint64_t send_off = bounds[owner];
                const hm_rdma_chunk_plan_t &cp = peer_p1[i];
                for (uint32_t c = 0; c < cp.count; ++c) {
                    uint32_t lane = cp.lane[c];
                    bool last_on_lane = true;
                    for (uint32_t later = c + 1; later < cp.count; ++later) {
                        if (cp.lane[later] == lane) {
                            last_on_lane = false;
                            break;
                        }
                    }
                    bool signal = last_on_lane && !p2_lane_active[lane];
                    uint64_t off = send_off + cp.offset[c];
                    uint64_t remote =
                        link.peer.rx_base +
                        static_cast<uint64_t>(slot) * link.peer.slot_stride + off;
                    cst = post_single_wr_to_lane(
                        engine, link, lane, tx_bytes + off, link.mr_tx->lkey,
                        cp.length[c], remote, link.peer.rkey_rx_slot[slot],
                        HM_RDMA_TAG_OP_DATA, static_cast<uint8_t>(slot),
                        static_cast<uint8_t>(c), seq, true, signal);
                    if (cst != HM_TRANSPORT_OK) {
                        return cst;
                    }
                    link.lanes[lane].tx_last_wr[tx_slot] =
                        link.lanes[lane].posted_wr_total;
                }
            }
            uint64_t own_mask = own_p1.count == HM_RDMA_MAX_TILES
                                    ? ~0ULL
                                    : ((1ULL << own_p1.count) - 1ULL);
            auto own_ready_mask = [&]() -> uint64_t {
                uint64_t mask = own_mask;
                for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                    const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                    if (rs.seq != seq) {
                        return 0;
                    }
                    mask &= rs.data_mask;
                }
                return mask;
            };
            uint64_t p2_deps[HM_RDMA_MAX_TILES]{};
            for (uint32_t j = 0; j < own_p2.count; ++j) {
                uint64_t src_begin = own_p2.offset[j] * divisor;
                uint64_t src_end = own_p2.offset[j + 1] * divisor;
                uint64_t deps = 0;
                for (uint32_t c = 0; c < own_p1.count; ++c) {
                    if (own_p1.offset[c] < src_end &&
                        own_p1.offset[c + 1] > src_begin) {
                        deps |= 1ULL << c;
                    }
                }
                p2_deps[j] = deps;
            }
            uint64_t reduced = 0;
            uint64_t posted_p2 = 0;
            uint32_t p2_lane_posts[HM_RDMA_MAX_LANES] = {0, 0, 0, 0};
            auto post_ready_phase2 = [&]() -> hm_transport_status_t {
                for (uint32_t j = 0; j < own_p2.count; ++j) {
                    uint64_t bit = 1ULL << j;
                    if ((posted_p2 & bit) != 0) {
                        continue;
                    }
                    if ((reduced & p2_deps[j]) != p2_deps[j]) {
                        continue;
                    }
                    uint32_t lane = own_p2.lane[j];
                    uint64_t out_off = local_send_off + own_p2.offset[j];
                    ++p2_lane_posts[lane];
                    bool last_on_lane =
                        p2_lane_posts[lane] == p2_lane_total[lane];
                    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                        LinkRuntime &link = engine->links[i];
                        uint64_t remote =
                            link.peer.output.out_base +
                            static_cast<uint64_t>(slot) * link.peer.slot_stride +
                            out_off;
                        hm_transport_status_t st = post_single_wr_to_lane(
                            engine, link, lane, out + out_off,
                            link.mr_out_slot[slot]->lkey, own_p2.length[j],
                            remote, link.peer.output.rkey_out_slot[slot],
                            HM_RDMA_TAG_OP_PHASE2, static_cast<uint8_t>(slot),
                            static_cast<uint8_t>(j), seq, true, last_on_lane);
                        if (st != HM_TRANSPORT_OK) {
                            return st;
                        }
                        link.lanes[lane].out_last_wr[slot] =
                            link.lanes[lane].posted_wr_total;
                    }
                    posted_p2 |= bit;
                }
                return HM_TRANSPORT_OK;
            };
            while (reduced != own_mask) {
                uint64_t ready = own_ready_mask() & ~reduced;
                if (ready == 0) {
                    hm_transport_status_t wst = wait_links(
                        engine, deadline, [&]() -> bool {
                            return (own_ready_mask() & ~reduced) != 0;
                        });
                    if (wst != HM_TRANSPORT_OK) {
                        return wst;
                    }
                    continue;
                }
                uint32_t c = static_cast<uint32_t>(__builtin_ctzll(ready));
                uint64_t off = own_start + own_p1.offset[c];
                reduce_span(off, own_p1.length[c], out + off / divisor);
                reduced |= 1ULL << c;
                cst = post_ready_phase2();
                if (cst != HM_TRANSPORT_OK) {
                    return cst;
                }
            }
            cst = post_ready_phase2();
            if (cst != HM_TRANSPORT_OK) {
                return cst;
            }
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                if (rs.seq != seq || !rs.data_done || rs.data_bytes != own_len) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                }
            }
            hm_transport_status_t wst = wait_links(engine, deadline, [&]() -> bool {
                for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                    const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                    if (rs.seq != seq || !rs.phase2_done) {
                        return false;
                    }
                }
                return true;
            });
            if (wst != HM_TRANSPORT_OK) {
                return wst;
            }
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                uint32_t owner = link.cfg.peer_id;
                uint64_t recv_len = (bounds[owner + 1] - bounds[owner]) / divisor;
                const hm_rdma_rx_slot_t &rs = link.rx.slot[slot];
                if (rs.seq != seq || !rs.phase2_done ||
                    rs.phase2_bytes != recv_len) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                }
            }
            collective->result = out;
            engine->in_flight = false;
            engine->next_seq = seq + 1;
            return HM_TRANSPORT_OK;
        }
        bool p2_striped = hm_rdma_stripe_eligible(
            min_phase1 / divisor, qps, engine->acquired_rows,
            engine->cfg.stripe_min_bytes) != 0;
        hm_rdma_stripe_plan_t own_sp;
        std::memset(&own_sp, 0, sizeof(own_sp));
        if (phase1_striped) {
            hm_transport_status_t sst = hm_rdma_stripe_plan(own_len, qps, &own_sp);
            if (sst != HM_TRANSPORT_OK) {
                return set_fatal(engine, sst);
            }
        }
        hm_rdma_stripe_plan_t p2_sp;
        std::memset(&p2_sp, 0, sizeof(p2_sp));
        if (p2_striped) {
            hm_transport_status_t sst = hm_rdma_stripe_plan(send_len64, qps, &p2_sp);
            if (sst != HM_TRANSPORT_OK) {
                return set_fatal(engine, sst);
            }
        }
        hm_rdma_stripe_plan_t peer_sp[HM_RDMA_LINKS];
        std::memset(peer_sp, 0, sizeof(peer_sp));
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            uint32_t owner = link.cfg.peer_id;
            uint64_t send_off = bounds[owner];
            uint64_t send_len_peer = bounds[owner + 1] - bounds[owner];
            if (send_len_peer == 0 || send_len_peer > UINT32_MAX) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
            if (phase1_striped) {
                hm_transport_status_t sst =
                    hm_rdma_stripe_plan(send_len_peer, qps, &peer_sp[i]);
                if (sst != HM_TRANSPORT_OK) {
                    return set_fatal(engine, sst);
                }
            } else {
                uint64_t remote =
                    link.peer.rx_base +
                    static_cast<uint64_t>(slot) * link.peer.slot_stride + send_off;
                // Phase 2 always posts a signaled WR to this lane later. RC SQ
                // ordering makes that completion retire both buffers, saving
                // one CQ completion per link per small two-round collective.
                hm_transport_status_t st = post_single_wr_to_lane(
                    engine, link, 0, tx_bytes + send_off, link.mr_tx->lkey,
                    static_cast<uint32_t>(send_len_peer), remote,
                    link.peer.rkey_rx_slot[slot], HM_RDMA_TAG_OP_DATA,
                    static_cast<uint8_t>(slot), static_cast<uint8_t>(owner), seq,
                    true, false);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
                link.lanes[0].tx_last_wr[tx_slot] =
                    link.lanes[0].posted_wr_total;
            }
        }
        // Post all phase-1 stripe chunks in parallel across lanes so NIC TX/RX
        // stays saturated while chunk c reduces and launches phase-2 TX as soon
        // as both peers' chunk c arrives.
        auto post_phase1_chunk = [&](uint32_t chunk_id) -> hm_transport_status_t {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                const hm_rdma_stripe_plan_t &sp = peer_sp[i];
                if (chunk_id >= sp.lanes ||
                    (sp.active_mask & (1u << chunk_id)) == 0) {
                    continue;
                }
                uint32_t owner = link.cfg.peer_id;
                uint64_t off = bounds[owner] + sp.offset[chunk_id];
                uint64_t len = sp.offset[chunk_id + 1] - sp.offset[chunk_id];
                if (len == 0 || len > UINT32_MAX) {
                    return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                }
                uint64_t remote =
                    link.peer.rx_base +
                    static_cast<uint64_t>(slot) * link.peer.slot_stride + off;
                // A lane that also carries a striped phase-2 chunk will post a
                // later signaled WR on the same QP, so its phase-1 completion is
                // redundant. Lanes without phase-2 work remain signaled.
                const bool phase2_on_lane =
                    p2_striped && (p2_sp.active_mask & (1u << chunk_id)) != 0;
                hm_transport_status_t st = post_single_wr_to_lane(
                    engine, link, chunk_id, tx_bytes + off, link.mr_tx->lkey,
                    static_cast<uint32_t>(len), remote,
                    link.peer.rkey_rx_slot[slot], HM_RDMA_TAG_OP_DATA,
                    static_cast<uint8_t>(slot), static_cast<uint8_t>(chunk_id),
                    seq, true, !phase2_on_lane);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
                link.lanes[chunk_id].tx_last_wr[tx_slot] =
                    link.lanes[chunk_id].posted_wr_total;
            }
            return HM_TRANSPORT_OK;
        };
        auto post_phase2_chunk = [&](uint32_t chunk_id) -> hm_transport_status_t {
            if (chunk_id >= p2_sp.lanes ||
                (p2_sp.active_mask & (1u << chunk_id)) == 0) {
                return HM_TRANSPORT_OK;
            }
            uint64_t out_len = p2_sp.offset[chunk_id + 1] - p2_sp.offset[chunk_id];
            if (out_len == 0 || out_len > UINT32_MAX) {
                return set_fatal(engine, HM_TRANSPORT_E_INVALID);
            }
            uint64_t out_off = local_send_off + p2_sp.offset[chunk_id];
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                uint64_t remote =
                    link.peer.output.out_base +
                    static_cast<uint64_t>(slot) * link.peer.slot_stride + out_off;
                hm_transport_status_t st = post_single_wr_to_lane(
                    engine, link, chunk_id, out + out_off,
                    link.mr_out_slot[slot]->lkey, static_cast<uint32_t>(out_len),
                    remote, link.peer.output.rkey_out_slot[slot],
                    HM_RDMA_TAG_OP_PHASE2, static_cast<uint8_t>(slot),
                    static_cast<uint8_t>(chunk_id), seq, true);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
                link.lanes[chunk_id].out_last_wr[slot] =
                    link.lanes[chunk_id].posted_wr_total;
            }
            return HM_TRANSPORT_OK;
        };
        auto post_phase2_single = [&]() -> hm_transport_status_t {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                uint64_t remote =
                    link.peer.output.out_base +
                    static_cast<uint64_t>(slot) * link.peer.slot_stride +
                    local_send_off;
                hm_transport_status_t st = post_single_wr_to_lane(
                    engine, link, 0, out + local_send_off,
                    link.mr_out_slot[slot]->lkey,
                    static_cast<uint32_t>(send_len64), remote,
                    link.peer.output.rkey_out_slot[slot],
                    HM_RDMA_TAG_OP_PHASE2, static_cast<uint8_t>(slot),
                    static_cast<uint8_t>(local_rank), seq, true);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
                link.lanes[0].out_last_wr[slot] =
                    link.lanes[0].posted_wr_total;
            }
            return HM_TRANSPORT_OK;
        };
        if (phase1_striped) {
            hm_transport_status_t st = HM_TRANSPORT_OK;
            for (uint32_t c = 0; c < qps && st == HM_TRANSPORT_OK; ++c) {
                st = post_phase1_chunk(c);
            }
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
            auto ready_chunks = [&]() -> uint64_t {
                uint64_t common = own_sp.active_mask;
                for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                    const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                    if (rs.seq != seq) {
                        return 0;
                    }
                    common &= rs.data_mask;
                }
                return common;
            };
            uint64_t reduced_chunks = 0;
            uint64_t posted_p2 = 0;
            auto post_ready_phase2 = [&]() -> hm_transport_status_t {
                if (!p2_striped) {
                    return HM_TRANSPORT_OK;
                }
                for (uint32_t j = 0; j < qps; ++j) {
                    uint64_t pbit = 1ULL << j;
                    if ((p2_sp.active_mask & pbit) == 0 ||
                        (posted_p2 & pbit) != 0) {
                        continue;
                    }
                    uint64_t src_begin = p2_sp.offset[j] * divisor;
                    uint64_t src_end = p2_sp.offset[j + 1] * divisor;
                    bool ready = true;
                    for (uint32_t c = 0; c < qps; ++c) {
                        uint64_t cbit = 1ULL << c;
                        if ((own_sp.active_mask & cbit) == 0 ||
                            (reduced_chunks & cbit) != 0) {
                            continue;
                        }
                        if (own_sp.offset[c] < src_end &&
                            own_sp.offset[c + 1] > src_begin) {
                            ready = false;
                            break;
                        }
                    }
                    if (!ready) {
                        continue;
                    }
                    hm_transport_status_t pst = post_phase2_chunk(j);
                    if (pst != HM_TRANSPORT_OK) {
                        return pst;
                    }
                    posted_p2 |= pbit;
                }
                return HM_TRANSPORT_OK;
            };
            // Chunks may complete out of order across lanes. Reduce and post
            // phase 2 for whichever chunk is ready on both links first.
            while (reduced_chunks != own_sp.active_mask) {
                uint64_t ready = ready_chunks() & ~reduced_chunks;
                if (ready == 0) {
                    hm_transport_status_t wst = wait_links(
                        engine, deadline,
                        [&]() -> bool {
                            return (ready_chunks() & ~reduced_chunks) != 0;
                        });
                    if (wst != HM_TRANSPORT_OK) {
                        return wst;
                    }
                    continue;
                }
                uint32_t c = static_cast<uint32_t>(__builtin_ctzll(ready));
                uint64_t bit = 1ULL << c;
                uint64_t len = own_sp.offset[c + 1] - own_sp.offset[c];
                if (len == 0 || len % divisor != 0) {
                    return set_fatal(engine, HM_TRANSPORT_E_INVALID);
                }
                uint64_t off = own_start + own_sp.offset[c];
                reduce_span(off, len, out + off / divisor);
                reduced_chunks |= bit;
                st = post_ready_phase2();
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
            }
            if (p2_striped) {
                st = post_ready_phase2();
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
            }
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                if (rs.seq != seq || !rs.data_done || rs.data_bytes != own_len) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                }
            }
        } else {
            hm_transport_status_t wst = wait_links(engine, deadline, [&]() -> bool {
                for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                    const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                    if (rs.seq != seq || !rs.data_done) {
                        return false;
                    }
                }
                return true;
            });
            if (wst != HM_TRANSPORT_OK) {
                return wst;
            }
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                if (rs.seq != seq || !rs.data_done || rs.data_bytes != own_len) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                }
            }
            reduce_span(own_start, own_len, out + local_send_off);
        }
        if (!p2_striped) {
            hm_transport_status_t st = post_phase2_single();
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
        }
        hm_transport_status_t wst = wait_links(engine, deadline, [&]() -> bool {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                if (rs.seq != seq || !rs.phase2_done) {
                    return false;
                }
            }
            return true;
        });
        if (wst != HM_TRANSPORT_OK) {
            return wst;
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            uint32_t owner = link.cfg.peer_id;
            uint64_t len = bounds[owner + 1] - bounds[owner];
            const hm_rdma_rx_slot_t &rs = link.rx.slot[slot];
            uint64_t recv_len = len / divisor;
            if (rs.seq != seq || !rs.phase2_done || rs.phase2_bytes != recv_len) {
                return set_fatal(engine, HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
            }
        }
        collective->result = out;
        engine->in_flight = false;
        engine->next_seq = seq + 1;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return set_fatal(engine, HM_TRANSPORT_E_FATAL);
    }
}

}  // extern "C"

template <bool IdleWorker>
static hm_transport_status_t exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *exchange, uint64_t timeout_ns,
    uint32_t step_command = 0) {
    if (engine == nullptr || exchange == nullptr || exchange->length == 0 ||
        exchange->length > HM_RDMA_INLINE_MAX_BYTES) {
        return HM_TRANSPORT_E_INVALID;
    }
    ApiBusyGuard guard(engine);
    if (!guard.locked) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        hm_transport_status_t health = hm_rdma_engine_health(engine);
        if (health != HM_TRANSPORT_OK) {
            return health;
        }
        if (engine->in_flight) {
            return HM_TRANSPORT_E_INVALID;
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            if (link_inline_limit(engine, engine->links[i]) < exchange->length) {
                return HM_TRANSPORT_E_UNSUPPORTED;
            }
        }
        uint64_t seq = engine->next_inline_seq;
        const uint64_t start = now_ns();
        uint64_t deadline = sat_add(start, timeout_ns == 0 ? engine->cfg.collective_timeout_ns
                                                          : timeout_ns);
        if constexpr (IdleWorker) {
            if (engine->cfg.node_id == 0 || engine->peer_link[0] >= HM_RDMA_LINKS ||
                exchange->length < sizeof(step_command))
                return HM_TRANSPORT_E_INVALID;
            if (start == UINT64_MAX) return set_fatal(engine, HM_TRANSPORT_E_RDMA_TIMEOUT);
        }
        uint64_t spins = 0;
        for (;;) {
            bool ready = true;
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                if (!lane_has_sq_headroom(engine->links[i].lanes[0], 1)) {
                    ready = false;
                }
            }
            if (ready) {
                break;
            }
            hm_transport_status_t pst = poll_all_links(engine);
            if (pst != HM_TRANSPORT_OK) {
                return pst;
            }
            if ((spins & kDeadlineCheckMask) == 0 && now_ns() >= deadline) {
                return set_fatal(engine, HM_TRANSPORT_E_CREDIT_TIMEOUT);
            }
            ++spins;
            cpu_relax();
        }
        uint64_t mailbox_off = (seq & 1u) * HM_RDMA_INLINE_MAX_BYTES;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            std::memset(link.inline_rx_tx, 0, HM_RDMA_INLINE_MAX_BYTES);
            std::memcpy(link.inline_rx_tx, exchange->local, exchange->length);
            hm_transport_status_t st = post_single_wr_to_lane(
                engine, link, 0, link.inline_rx_tx, link.mr_inline_tx->lkey,
                exchange->length, link.peer.inline_base + mailbox_off,
                link.peer.rkey_inline, HM_RDMA_TAG_OP_INLINE, 0, 0, seq, true);
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
        }
        auto ready = [&]() -> bool {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                if (!hm_rdma_inline_ready(
                        &engine->links[i].inline_state, seq, exchange->length)) {
                    return false;
                }
            }
            return true;
        };
        auto wst = IdleWorker
            ? wait_worker_command(engine, start, deadline, exchange->length, step_command, ready)
            : wait_links(engine, deadline, ready);
        if (wst != HM_TRANSPORT_OK) {
            return wst;
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            std::memset(exchange->peer[i], 0, HM_RDMA_INLINE_MAX_BYTES);
            std::memcpy(
                exchange->peer[i], link.inline_rx + mailbox_off, exchange->length);
            hm_transport_status_t cst = hm_rdma_inline_consume(&link.inline_state, seq);
            if (cst != HM_TRANSPORT_OK) {
                return set_fatal(engine, cst);
            }
        }
        ++engine->next_inline_seq;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return set_fatal(engine, HM_TRANSPORT_E_FATAL);
    }
}

extern "C" {

hm_transport_status_t hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *exchange, uint64_t timeout_ns) {
    return exchange_inline<false>(engine, exchange, timeout_ns);
}

hm_transport_status_t hm_rdma_exchange_idle_worker(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *exchange, uint64_t timeout_ns,
    uint32_t step_command) {
    return exchange_inline<true>(engine, exchange, timeout_ns, step_command);
}

hm_transport_status_t hm_rdma_engine_control_step(
    hm_rdma_engine_t *engine, uint64_t step_id, uint32_t *slot_out) {
    if (engine == nullptr || slot_out == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    hm_transport_status_t health = hm_rdma_engine_health(engine);
    if (health != HM_TRANSPORT_OK) {
        return health;
    }
    hm_transport_status_t st = hm_rdma_control_next(&engine->control, step_id, slot_out);
    if (st != HM_TRANSPORT_OK) {
        return set_fatal(engine, hm_transport_status_t(HM_TRANSPORT_E_RDMA_PROTOCOL));
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_rdma_engine_engram_gather(
    hm_rdma_engine_t *engine, uint32_t token_count,
    const hm_engram_row_t *local_rows_8, hm_engram_row_t *out_rows_24,
    uint64_t timeout_ns) {
    if (engine == nullptr || token_count == 0 || local_rows_8 == nullptr ||
        out_rows_24 == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    ApiBusyGuard guard(engine);
    if (!guard.locked) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        hm_transport_status_t health = hm_rdma_engine_health(engine);
        if (health != HM_TRANSPORT_OK) {
            return health;
        }
        if (engine->in_flight) {
            return HM_TRANSPORT_E_INVALID;
        }
        const uint64_t row_bytes = HM_ENGRAM_ROW_SLOT_BYTES;
        uint64_t chunk = 0, total_out = 0;
        if (mul_overflow_u64(token_count, HM_ENGRAM_COLS_PER_RANK * row_bytes, &chunk) ||
            mul_overflow_u64(token_count, HM_ENGRAM_COLS * row_bytes, &total_out) ||
            chunk > UINT32_MAX || total_out > engine->slot_stride ||
            total_out > engine->cfg.max_payload_bytes) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        uint64_t seq = engine->next_seq;
        uint32_t slot = static_cast<uint32_t>(seq % engine->cfg.slots);
        uint64_t tx_slot = seq % engine->cfg.slots;
        uint64_t deadline = sat_add(
            now_ns(), timeout_ns == 0 ? engine->cfg.collective_timeout_ns : timeout_ns);
        uint64_t spins = 0;
        for (;;) {
            bool ready = true;
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                if (!hm_rdma_ring_slot_reusable(
                        seq, engine->cfg.slots, engine->links[i].rx.last_rx_seq)) {
                    ready = false;
                }
                for (uint32_t l = 0; l < engine->links[i].qps; ++l) {
                    const LaneRuntime &lane = engine->links[i].lanes[l];
                    if (lane.tx_last_wr[tx_slot] != 0 &&
                        lane.completed_wr_total < lane.tx_last_wr[tx_slot]) {
                        ready = false;
                    }
                    if (!lane_has_sq_headroom(lane, 1)) {
                        ready = false;
                    }
                }
            }
            if (ready) {
                break;
            }
            hm_transport_status_t pst = poll_all_links(engine);
            if (pst != HM_TRANSPORT_OK) {
                return pst;
            }
            if ((spins & kDeadlineCheckMask) == 0 && now_ns() >= deadline) {
                return set_fatal(engine, HM_TRANSPORT_E_CREDIT_TIMEOUT);
            }
            ++spins;
            cpu_relax();
        }
        uint32_t local_rank = engine->cfg.node_id;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            hm_rdma_rx_begin_params_t rp{};
            rp.seq = seq;
            rp.mode = HM_RDMA_MODE_ENGRAM_GATHER;
            rp.wire_bytes = chunk;
            rp.tile_count = 1;
            rp.local_rank = local_rank;
            rp.peer_id = link.cfg.peer_id;
            rp.qps = engine->cfg.qps_per_peer;
            rp.rows = token_count;
            rp.stripe_min_bytes = engine->cfg.stripe_min_bytes;
            rp.tile_plan = nullptr;
            hm_transport_status_t bst = hm_rdma_rx_begin(&link.rx, &rp);
            if (bst != HM_TRANSPORT_OK) {
                return set_fatal(engine, bst);
            }
            uint64_t &rx_dirty = link.rx_dirty[slot];
            if (total_out < rx_dirty) {
                std::memset(
                    rx_slot_ptr(engine, i, slot) + total_out, 0,
                    static_cast<size_t>(rx_dirty - total_out));
            }
            rx_dirty = total_out;
        }
        uint8_t *tx = tx_slot_ptr(engine, tx_slot);
        if (chunk < engine->tx_dirty[tx_slot]) {
            std::memset(
                tx + chunk, 0, static_cast<size_t>(engine->tx_dirty[tx_slot] - chunk));
        }
        engine->tx_dirty[tx_slot] = chunk;
        for (uint32_t t = 0; t < token_count; ++t) {
            for (uint32_t c = 0; c < HM_ENGRAM_COLS_PER_RANK; ++c) {
                std::memcpy(
                    tx + (static_cast<uint64_t>(t) * HM_ENGRAM_COLS_PER_RANK + c) * row_bytes,
                    local_rows_8[t * HM_ENGRAM_COLS_PER_RANK + c].payload, row_bytes);
            }
        }
        bool striped = hm_rdma_stripe_eligible(
            chunk, engine->cfg.qps_per_peer, token_count,
            engine->cfg.stripe_min_bytes);
        hm_rdma_stripe_plan_t sp;
        std::memset(&sp, 0, sizeof(sp));
        if (striped) {
            hm_transport_status_t sst = hm_rdma_stripe_plan(
                chunk, engine->cfg.qps_per_peer, &sp);
            if (sst != HM_TRANSPORT_OK) {
                return set_fatal(engine, sst);
            }
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            uint64_t remote =
                link.peer.rx_base + static_cast<uint64_t>(slot) * link.peer.slot_stride +
                static_cast<uint64_t>(local_rank) * chunk;
            if (striped) {
                hm_transport_status_t st = post_striped_region(
                    engine, link, tx, link.mr_tx->lkey, remote,
                    link.peer.rkey_rx_slot[slot], sp, HM_RDMA_TAG_OP_DATA,
                    static_cast<uint8_t>(slot), seq, true);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
                for (uint32_t l = 0; l < sp.lanes; ++l) {
                    if ((sp.active_mask & (1u << l)) != 0) {
                        link.lanes[l].tx_last_wr[tx_slot] =
                            link.lanes[l].posted_wr_total;
                    }
                }
            } else {
                hm_transport_status_t st = post_single_wr_to_lane(
                    engine, link, 0, tx, link.mr_tx->lkey,
                    static_cast<uint32_t>(chunk), remote,
                    link.peer.rkey_rx_slot[slot], HM_RDMA_TAG_OP_DATA,
                    static_cast<uint8_t>(slot), static_cast<uint8_t>(local_rank),
                    seq, true);
                if (st != HM_TRANSPORT_OK) {
                    return st;
                }
                link.lanes[0].tx_last_wr[tx_slot] =
                    link.lanes[0].posted_wr_total;
            }
        }
        hm_transport_status_t wst = wait_links(engine, deadline, [&]() -> bool {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const hm_rdma_rx_slot_t &rs = engine->links[i].rx.slot[slot];
                if (rs.seq != seq || !rs.data_done) {
                    return false;
                }
            }
            return true;
        });
        if (wst != HM_TRANSPORT_OK) {
            return wst;
        }
        for (uint32_t t = 0; t < token_count; ++t) {
            for (uint32_t gcol = 0; gcol < HM_ENGRAM_COLS; ++gcol) {
                uint32_t owner = hm_engram_column_owner(gcol);
                uint32_t local_idx = hm_engram_column_local_index(gcol);
                if (owner >= HM_RDMA_WORLD_SIZE || local_idx >= HM_ENGRAM_COLS_PER_RANK) {
                    return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
                }
                const uint8_t *src = nullptr;
                if (owner == local_rank) {
                    src = tx + static_cast<uint64_t>(t) * HM_ENGRAM_COLS_PER_RANK * row_bytes;
                } else {
                    uint32_t li = engine->peer_link[owner];
                    if (li >= HM_RDMA_LINKS) {
                        return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
                    }
                    src = rx_slot_ptr(engine, li, slot) +
                          static_cast<uint64_t>(owner) * chunk +
                          static_cast<uint64_t>(t) * HM_ENGRAM_COLS_PER_RANK * row_bytes;
                }
                hm_engram_row_t &dst = out_rows_24[t * HM_ENGRAM_COLS + gcol];
                dst.local_row = 0;
                std::memcpy(
                    dst.payload, src + static_cast<uint64_t>(local_idx) * row_bytes,
                    row_bytes);
            }
        }
        engine->next_seq = seq + 1;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return set_fatal(engine, HM_TRANSPORT_E_FATAL);
    }
}

hm_transport_status_t hm_rdma_pin_current_thread(uint32_t cpu_id) {
    try {
        return hm_affinity::pin_thread(cpu_id);
    } catch (...) {
        return HM_TRANSPORT_E_INVALID;
    }
}

hm_transport_status_t hm_rdma_set_cpu_affinity(void) {
    try {
        return hm_affinity::configure_from_env();
    } catch (...) {
        return HM_TRANSPORT_E_INVALID;
    }
}

hm_transport_status_t hm_rdma_allreduce_signal(
    hm_rdma_engine_t *engine,
    hm_rdma_collective_t *collective,
    uint64_t *done_signal_ptr,
    uint64_t done_seq) {
    if (done_signal_ptr == nullptr || engine == nullptr || collective == nullptr ||
        done_seq == HM_RDMA_SIGNAL_ERROR) {
        if (done_signal_ptr != nullptr) {
#if defined(__x86_64__) || defined(__i386__)
            _mm_sfence();
#else
            std::atomic_thread_fence(std::memory_order_release);
#endif
            __atomic_store_n(done_signal_ptr, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
        }
        return HM_TRANSPORT_E_INVALID;
    }
    hm_transport_status_t st = HM_TRANSPORT_E_FATAL;
    try {
        st = hm_rdma_engine_allreduce(engine, collective);
    } catch (...) {
        st = HM_TRANSPORT_E_FATAL;
    }
    const uint64_t published =
        (st == HM_TRANSPORT_OK && collective->result != nullptr) ? done_seq : HM_RDMA_SIGNAL_ERROR;
    if (st == HM_TRANSPORT_OK && collective->result == nullptr) {
        st = HM_TRANSPORT_E_FATAL;
    }
#if defined(__x86_64__) || defined(__i386__)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
    __atomic_store_n(done_signal_ptr, published, __ATOMIC_RELEASE);
    return st;
}

static hm_transport_status_t exchange_byte_slices(
    hm_rdma_engine_t *engine,
    const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
    const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
    const void *local_src, void *full_dst, uint64_t total_bytes, uint32_t root_rank);

hm_transport_status_t hm_rdma_broadcast_bytes(
    hm_rdma_engine_t *engine,
    uint32_t slot,
    uint32_t root_rank,
    void *buf,
    size_t nbytes) {
    if (engine == nullptr || root_rank >= HM_RDMA_WORLD_SIZE ||
        engine->cfg.node_id >= HM_RDMA_WORLD_SIZE ||
        slot >= engine->cfg.slots) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (nbytes > engine->cfg.max_payload_bytes || nbytes > engine->slot_stride ||
        nbytes > UINT32_MAX) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    if (nbytes > 0 && buf == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    size_t offsets[HM_RDMA_WORLD_SIZE]{};
    size_t lengths[HM_RDMA_WORLD_SIZE]{};
    lengths[root_rank] = nbytes;
    return exchange_byte_slices(engine, offsets, lengths, buf, buf, nbytes, root_rank);
}

hm_transport_status_t hm_rdma_allgather_bytes(
    hm_rdma_engine_t *engine,
    uint32_t slot,
    const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
    const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
    const void *local_src,
    void *full_dst) {
    if (engine == nullptr || rank_offsets == nullptr || rank_bytes == nullptr ||
        full_dst == nullptr || slot >= engine->cfg.slots) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint32_t local_rank = engine->cfg.node_id;
    if (local_rank >= HM_RDMA_WORLD_SIZE) {
        return HM_TRANSPORT_E_INVALID;
    }
    if (rank_bytes[local_rank] > 0 && local_src == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t max_payload = engine->cfg.max_payload_bytes;
    uint64_t ends[HM_RDMA_WORLD_SIZE]{};
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (rank_bytes[r] > UINT32_MAX || rank_bytes[r] > max_payload ||
            rank_bytes[r] > engine->slot_stride) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        if (rank_offsets[r] > max_payload) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        if (rank_offsets[r] > UINT64_MAX - rank_bytes[r]) {
            return HM_TRANSPORT_E_INVALID;
        }
        ends[r] = static_cast<uint64_t>(rank_offsets[r]) + rank_bytes[r];
        if (ends[r] > max_payload) {
            return HM_TRANSPORT_E_CAPACITY;
        }
    }
    for (uint32_t a = 0; a < HM_RDMA_WORLD_SIZE; ++a) {
        if (rank_bytes[a] == 0) {
            continue;
        }
        for (uint32_t b = a + 1; b < HM_RDMA_WORLD_SIZE; ++b) {
            if (rank_bytes[b] == 0) {
                continue;
            }
            if (rank_offsets[a] < ends[b] && rank_offsets[b] < ends[a]) {
                return HM_TRANSPORT_E_INVALID;
            }
        }
    }
    uint64_t total_bytes = 0;
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        total_bytes += rank_bytes[r];
    }
    if (total_bytes > max_payload) {
        return HM_TRANSPORT_E_CAPACITY;
    }
    return exchange_byte_slices(engine, rank_offsets, rank_bytes, local_src,
                                full_dst, total_bytes, HM_RDMA_WORLD_SIZE);
}

static hm_transport_status_t exchange_byte_slices(
    hm_rdma_engine_t *engine,
    const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
    const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
    const void *local_src, void *full_dst, uint64_t total_bytes, uint32_t root_rank) {
    ApiBusyGuard guard(engine);
    if (!guard.locked) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        hm_transport_status_t health = hm_rdma_engine_health(engine);
        if (health != HM_TRANSPORT_OK) {
            return health;
        }
        if (engine->in_flight) {
            return HM_TRANSPORT_E_INVALID;
        }
        if (total_bytes == 0) {
            return HM_TRANSPORT_OK;
        }
        const uint32_t local_rank = engine->cfg.node_id;
        if (root_rank < HM_RDMA_WORLD_SIZE && local_rank != root_rank) {
            const auto i = engine->peer_link[root_rank];
            if (i >= HM_RDMA_LINKS || engine->links[i].cfg.peer_id != root_rank) {
                return set_fatal(engine, HM_TRANSPORT_E_RDMA_PROTOCOL);
            }
        }
        const size_t own_len = rank_bytes[local_rank];
        const uint32_t slots = engine->cfg.slots;
        const uint32_t qps = engine->cfg.qps_per_peer;
        const uint64_t seq = engine->next_seq;
        const uint32_t wire_slot = static_cast<uint32_t>(seq % slots);
        const uint64_t deadline =
            sat_add(now_ns(), engine->cfg.collective_timeout_ns);
        uint64_t spins = 0;
        for (;;) {
            bool ready = true;
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                if (!hm_rdma_ring_slot_reusable(seq, slots, link.rx.last_rx_seq)) {
                    ready = false;
                }
                for (uint32_t l = 0; l < link.qps; ++l) {
                    const LaneRuntime &lane = link.lanes[l];
                    uint64_t prev_wr = std::max(
                        lane.tx_last_wr[wire_slot], lane.out_last_wr[wire_slot]);
                    if (prev_wr != 0 && lane.completed_wr_total < prev_wr) {
                        ready = false;
                    }
                    if (!lane_has_sq_headroom(lane, 1)) {
                        ready = false;
                    }
                }
            }
            if (ready) {
                break;
            }
            hm_transport_status_t pst = poll_all_links(engine);
            if (pst != HM_TRANSPORT_OK) {
                return pst;
            }
            if ((spins & kDeadlineCheckMask) == 0 && now_ns() >= deadline) {
                return set_fatal(engine, HM_TRANSPORT_E_CREDIT_TIMEOUT);
            }
            ++spins;
            cpu_relax();
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            const uint32_t peer = link.cfg.peer_id;
            hm_rdma_rx_begin_params_t rp{};
            rp.seq = seq;
            rp.mode = HM_RDMA_MODE_ENGRAM_GATHER;
            rp.wire_bytes = static_cast<uint64_t>(rank_bytes[peer]);
            rp.tile_count = 1;
            rp.local_rank = local_rank;
            rp.peer_id = peer;
            rp.qps = qps;
            rp.rows = 0;
            rp.stripe_min_bytes = engine->cfg.stripe_min_bytes;
            rp.tile_plan = nullptr;
            hm_transport_status_t bst = hm_rdma_rx_begin(&link.rx, &rp);
            if (bst != HM_TRANSPORT_OK) {
                return set_fatal(engine, bst);
            }
        }
        uint8_t *tx = tx_slot_ptr(engine, wire_slot);
        if (own_len > 0) {
            auto &dirty = engine->tx_dirty[wire_slot];
            if (own_len < dirty) {
                std::memset(tx + own_len, 0, static_cast<size_t>(dirty - own_len));
            }
            dirty = own_len;
            std::memcpy(tx, local_src, own_len);
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            const uint32_t peer = link.cfg.peer_id;
            if (rank_bytes[peer] == 0) continue;
            uint64_t &rx_dirty = link.rx_dirty[wire_slot];
            if (rank_bytes[peer] < rx_dirty) {
                std::memset(
                    rx_slot_ptr(engine, i, wire_slot) + rank_bytes[peer], 0,
                    static_cast<size_t>(rx_dirty - rank_bytes[peer]));
            }
            rx_dirty = rank_bytes[peer];
        }
        uint8_t *dst = static_cast<uint8_t *>(full_dst);
        if (own_len > 0 && local_src != dst + rank_offsets[local_rank]) {
            std::memmove(dst + rank_offsets[local_rank], local_src, own_len);
        }
        bool striped = own_len > 0 &&
            hm_rdma_stripe_eligible(
                static_cast<uint64_t>(own_len), qps, 0,
                engine->cfg.stripe_min_bytes) != 0;
        hm_rdma_stripe_plan_t stripe;
        std::memset(&stripe, 0, sizeof(stripe));
        if (striped) {
            hm_transport_status_t sst = hm_rdma_stripe_plan(
                static_cast<uint64_t>(own_len), qps, &stripe);
            if (sst != HM_TRANSPORT_OK) {
                return set_fatal(engine, sst);
            }
        }
        if (own_len > 0) {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                LinkRuntime &link = engine->links[i];
                uint64_t remote =
                    link.peer.rx_base +
                    static_cast<uint64_t>(wire_slot) * link.peer.slot_stride;
                hm_transport_status_t st;
                if (striped) {
                    st = post_striped_region(
                        engine, link, tx, link.mr_tx->lkey, remote,
                        link.peer.rkey_rx_slot[wire_slot], stripe,
                        HM_RDMA_TAG_OP_DATA, static_cast<uint8_t>(wire_slot),
                        seq, true);
                    if (st != HM_TRANSPORT_OK) {
                        return st;
                    }
                    for (uint32_t l = 0; l < stripe.lanes; ++l) {
                        if ((stripe.active_mask & (1u << l)) != 0) {
                            link.lanes[l].tx_last_wr[wire_slot] =
                                link.lanes[l].posted_wr_total;
                        }
                    }
                } else {
                    st = post_single_wr_to_lane(
                        engine, link, 0, tx, link.mr_tx->lkey,
                        static_cast<uint32_t>(own_len), remote,
                        link.peer.rkey_rx_slot[wire_slot],
                        HM_RDMA_TAG_OP_DATA, static_cast<uint8_t>(wire_slot),
                        static_cast<uint8_t>(local_rank), seq, true);
                    if (st != HM_TRANSPORT_OK) {
                        return st;
                    }
                    link.lanes[0].tx_last_wr[wire_slot] =
                        link.lanes[0].posted_wr_total;
                }
            }
        } else {
            // Entering sequence N proves this rank finished reading N-1. Without
            // this message a sender can wrap the ring over an unread slice.
            for (auto &link : engine->links) {
                auto st = post_single_wr_to_lane(
                    engine, link, 0, link.credit_src, link.mr_credit_src->lkey,
                    kCreditStride, link.peer.credit_base, link.peer.rkey_credit,
                    HM_RDMA_TAG_OP_DATA, static_cast<uint8_t>(wire_slot),
                    kReadyChunk, seq, true);
                if (st != HM_TRANSPORT_OK) return st;
                // Readiness sends consume SQ entries even with inline data.
                link.lanes[0].tx_last_wr[wire_slot] = link.lanes[0].posted_wr_total;
            }
        }
        hm_transport_status_t wst = wait_links(engine, deadline, [&]() -> bool {
            for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                const LinkRuntime &link = engine->links[i];
                if (local_rank == root_rank) {
                    for (uint32_t l = 0; l < link.qps; ++l) {
                        const LaneRuntime &lane = link.lanes[l];
                        if (lane.completed_wr_total < lane.tx_last_wr[wire_slot]) {
                            return false;
                        }
                    }
                }
                const hm_rdma_rx_slot_t &rs = link.rx.slot[wire_slot];
                if (rs.seq != seq || !rs.data_done) {
                    return false;
                }
            }
            return true;
        });
        if (wst != HM_TRANSPORT_OK) {
            return wst;
        }
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkRuntime &link = engine->links[i];
            const uint32_t peer = link.cfg.peer_id;
            if (rank_bytes[peer] == 0) {
                continue;
            }
            const hm_rdma_rx_slot_t &rs = link.rx.slot[wire_slot];
            if (rs.seq != seq || !rs.data_done ||
                rs.data_bytes != rank_bytes[peer]) {
                return set_fatal(engine, HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
            }
            std::memcpy(
                dst + rank_offsets[peer],
                rx_slot_ptr(engine, i, wire_slot), rank_bytes[peer]);
        }
        engine->next_seq = seq + 1;
        return HM_TRANSPORT_OK;
    } catch (...) {
        return set_fatal(engine, HM_TRANSPORT_E_FATAL);
    }
}

void hm_rdma_engine_destroy(hm_rdma_engine_t *engine) {
    if (engine == nullptr) {
        return;
    }
    try {
        destroy_resources(engine);
    } catch (...) {
    }
    delete engine;
}

}  // extern "C"
