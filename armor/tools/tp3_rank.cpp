#include "tp3_rank.hpp"
#include "halomesh_armor_roce.hpp"

#include <charconv>
#include <fstream>
#include <iostream>

namespace {
using namespace rank_check;
Agreement observation;

uint32_t integer(std::string_view text) {
    uint32_t value = 0;
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    require(result.ec == std::errc{} && result.ptr == end, "invalid numeric argument");
    return value;
}

void run_rank(const char *dir, uint32_t threads, uint32_t rank, const char *file) {
    std::ifstream input(file, std::ios::binary);
    std::array<char, 16385> buffer{};
    input.read(buffer.data(), buffer.size());
    require(input.eof() && !input.bad() && input.gcount() > 0, "missing or oversized rank settings");
    auto settings = parse_settings({buffer.data(), size_t(input.gcount())}, rank, dir, threads);
    auto base = native(dir, threads); // Releases the full local model before loading the shard.
    hm_armor_tp3_config_t cfg{dir, rank, threads, HM_ARMOR_DEFAULT_MAX_TOKENS,
                              settings.init_ms, &settings.rdma};
    DedicatedRoce owner;
    auto drain = [&] {
        if (owner.close_until(Clock::now() + std::chrono::milliseconds(settings.drain_ms))
                != HM_ARMOR_OK) {
            std::cerr << "drain expired, waiting for the isolated worker to finish\n";
            return false;
        }
        return true;
    };
    try {
        std::string error;
        auto st = owner.open(cfg, base.samples[0].trace.reference(), settings.port, error);
        if (st != HM_ARMOR_OK) throw std::runtime_error("open status " + std::to_string(st) + " " + error);
        observation.verify(0, base.samples[0]);
        for (size_t i : {0, 1}) {
            char msg[256]{};
            std::array<hm_armor_call_verdict_t, 2> out{};
            auto end = Clock::now() + std::chrono::milliseconds(12);
            st = owner.predict(2 + i, tasks[i].text, tasks[i].calls, 2, out.data(), 12,
                               nullptr, nullptr, msg, sizeof(msg));
            if (st != HM_ARMOR_OK) throw std::runtime_error(
                "owner " + std::to_string(i) + " predict status " + std::to_string(st) + " " + msg);
            require(Clock::now() < end, "late rank result");
            observation.verify(i + 1, base.samples[i]);
            compare_verdicts(base.samples[i].verdicts, out);
            require(owner.purge() == HM_ARMOR_OK, "rank purge failed");
        }
    } catch (...) {
        drain();
        throw;
    }
    require(drain(), "rank drain failed");
}
} // namespace

// Only this executable links with --wrap. Never alter routing, payloads or status.
extern "C" decltype(hm_rdma_allgather_bytes) __real_hm_rdma_allgather_bytes;
extern "C" hm_transport_status_t __wrap_hm_rdma_allgather_bytes(
    hm_rdma_engine_t *engine, uint32_t slot, const size_t *offsets, const size_t *sizes,
    const void *src, void *dst) {
    auto st = __real_hm_rdma_allgather_bytes(engine, slot, offsets, sizes, src, dst);
    if (st == HM_TRANSPORT_OK) observation.observe(offsets, sizes, dst);
    return st;
}

int main(int argc, char **argv) try {
    if ((argc != 6 && argc != 9) || std::strcmp(argv[1], "--model-dir") || !*argv[2] ||
        std::strcmp(argv[3], "--threads") ||
        (argc == 6 ? std::strcmp(argv[5], "--host-burst") :
                     std::strcmp(argv[5], "--roce-rank") || std::strcmp(argv[7], "--config"))) {
        std::cerr << "usage: armor_tp3_rank --model-dir DIR --threads N "
                     "(--host-burst | --roce-rank R --config FILE)\n";
        return 2;
    }
    uint32_t threads = integer(argv[4]);
    require(threads && threads <= hm::pool::BoundedSpinBarrier::kMaxParticipants, "invalid threads");
    if (argc == 6) {
        host_burst(argv[2], threads, native(argv[2], threads));
        std::cout << "host TP3 single two-owner burst";
    } else {
        auto rank = integer(argv[6]);
        require(rank < kWorldSize, "invalid rank");
        run_rank(argv[2], threads, rank, argv[8]);
        std::cout << "RoCE rank " << rank << " two serialized owners";
    }
    std::cout << " matched native C2 logits, probabilities and verdicts at 0 ULP\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "comparison failed: " << e.what() << '\n';
    return 1;
}
