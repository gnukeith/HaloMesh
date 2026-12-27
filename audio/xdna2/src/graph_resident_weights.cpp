#include "graph_resident_internal.hpp"
#include "graph_checkpoint.hpp"
#include "halomesh_safetensors.hpp"
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace hm::audio::xdna2::graph {

void ResidentGraph::charge(uint64_t bytes) {
    const auto page = pinned_size(bytes);
    const auto cap = std::min(kDefaultPinnedRamBudgetBytes, ctx.executor.config().max_total_bo_bytes);
    require(page && page <= cap && reserved <= cap - page, "resident graph exceeds pinned budget");
    reserved += page;
}

void ResidentGraph::pace(uint64_t bytes) {
    const auto &clock = ctx.executor.config().clock;
    const auto wait = ctx.pacer.consume_bytes(bytes, clock.now_ns(clock.user));
    if (wait && !clock.sleep_ns(wait, clock.user))
        throw Failure{HM_AUDIO_ERR_BACKEND, "resident staging wait failed"};
}

uint64_t ResidentGraph::allocate(unsigned arg, uint64_t bytes) {
    require(bytes <= ctx.executor.config().max_single_bo_bytes, "single resident BO limit exceeded");
    charge(bytes);
    uint64_t id;
    check(binder.allocate_bo(arg, bytes, KernelBoFlag::HostOnly, id, why));
    require(id && handles.insert(id).second, "invalid or reused resident buffer handle");
    return id;
}

uint64_t ResidentGraph::operand(unsigned arg, uint64_t bytes) {
    auto &id = scratch[{arg, bytes}];
    if (!id) id = allocate(arg, bytes);
    return id;
}

void ResidentGraph::upload(const std::string &dir) {
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    } file{::open((dir + "/model.safetensors").c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    struct stat before{}, after{};
    if (file.fd < 0 || ::fstat(file.fd, &before) || !S_ISREG(before.st_mode))
        throw Failure{HM_AUDIO_ERR_WEIGHTS, "cannot open regular resident checkpoint"};
    hm::st::Header header;
    WeightAuditSummary audit;
    WeightBoLayout layout;
    if (!validate_checkpoint_at(dir, "/proc/self/fd/" + std::to_string(file.fd), audit, &header, why) ||
        !plan_weight_bos(audit, true, kDefaultPinnedRamBudgetBytes, layout, why) ||
        layout.total_pinned_bytes != plan.total_pinned_bytes)
        throw Failure{HM_AUDIO_ERR_WEIGHTS, "resident checkpoint audit failed: " + why};

    for (const auto &bo : plan.bos)
        if (bo.used_bytes) bos[size_t(bo.id)] = allocate(4, bo.bo_bytes);

    uint64_t copied = 0;
    std::vector<uint8_t> buffer(1u << 20);
    for (const auto *t : resident_tensors(plan)) {
        const auto it = header.tensors.find(t->name);
        if (it == header.tensors.end() || it->second.dtype != "BF16" ||
            !std::equal(it->second.shape.begin(), it->second.shape.end(),
                        t->shape.begin(), t->shape.begin() + t->rank) ||
            it->second.end - it->second.begin != t->bytes ||
            !validate_bo_range(audit.payload_bytes, it->second.begin, t->bytes, why) ||
            !validate_bo_range(plan.bos[size_t(t->bo)].used_bytes, t->bo_offset, t->bytes, why))
            throw Failure{HM_AUDIO_ERR_WEIGHTS, "invalid canonical span " + t->name};
        const uint64_t offset = header.data_base + it->second.begin;
        for (uint64_t pos = 0; pos < t->bytes;) {
            const auto count = std::min<uint64_t>(buffer.size(), t->bytes - pos);
            pace(2 * count);
            const auto n = ::pread(file.fd, buffer.data(), count, off_t(offset + pos));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw Failure{HM_AUDIO_ERR_WEIGHTS, "short resident checkpoint read"};
            check(binder.write_bo(bos[size_t(t->bo)], t->bo_offset + pos, buffer.data(), n, why));
            pos += n;
            copied += n;
        }
    }
    if (copied != plan.resident_weight_bytes || ::fstat(file.fd, &after) ||
        after.st_size != before.st_size || after.st_ctim.tv_sec != before.st_ctim.tv_sec ||
        after.st_ctim.tv_nsec != before.st_ctim.tv_nsec)
        throw Failure{HM_AUDIO_ERR_WEIGHTS, "resident checkpoint changed or incomplete"};
    for (const auto &bo : plan.bos) {
        if (!bo.used_bytes) continue;
        pace(bo.used_bytes);
        check(binder.sync_bo(bos[size_t(bo.id)], DmaDirection::ToDevice, 0, bo.used_bytes, why));
    }
}

void ResidentGraph::bind_panels() {
    using enum resident::Family;
    std::vector<uint16_t> w, b, packed;
    auto copy = [&](const PlannedTensor &t, std::vector<uint16_t> &out) {
        out.resize(t.bytes / 2);
        pace(t.bytes);
        check(binder.read_bo(bos[size_t(t.bo)], t.bo_offset, out.data(), t.bytes, why));
    };
    for (const auto *t : resident_tensors(plan)) {
        const auto it = bank.fused.find(t->name);
        const bool biased = it != bank.fused.end();
        if (!biased && t->rank != 2 && !(t->rank == 3 && t->shape[2] == 1)) continue;
        const auto family = biased ? Bias : t->bo == WeightBoId::DecStep ? Decoder : Encoder;
        const auto k = biased ? it->second.k : t->shape[1], n = t->shape[0];
        const uint32_t padded = n == 14965 ? 15104 : n;
        const resident::Matrix spec{family, 16, k, padded};
        require(spec.valid() && n == spec.logical_n() && t->bytes == 2ull * n * k,
                "invalid resident projection shape");
        kernel::Layout layout{};
        require(combined_gemm_layout(16, k, padded, layout, why), "invalid resident weight layout");
        copy(*t, w);
        if (biased) {
            copy(*it->second.bias, b);
            require(b.size() == n, "resident bias length mismatch");
        }
        bool ok = biased ? combined_pack_weight_biased(layout, w.data(), b.data(), n, k, packed, why)
                         : combined_pack_weight_unbiased(layout, w.data(), n, k, packed, why);
        require(ok && packed.size() * 2 == spec.b_bytes(), "resident panel ABI mismatch");
        const auto id = allocate(4, spec.b_bytes());
        pace(2 * spec.b_bytes());
        check(binder.write_bo(id, 0, packed.data(), spec.b_bytes(), why));
        unsigned matches = 0;
        for (const auto &[key, program] : programs.ids) {
            const auto shape = matrix_spec(key);
            if (shape.family != family || shape.k != k || shape.n != padded) continue;
            check(binder.bind_gemm_weights(program, id, why));
            operand(3, shape.a_bytes());
            operand(5, shape.c_bytes());
            ++matches;
        }
        require(matches == (family == Decoder ? 1u : 6u) &&
                panels.emplace(t->name, Panel{id, family, k, n, padded}).second,
                "missing or duplicate resident projection");
    }
    require(panels.size() == 339 && bank.fused.size() == 221, "incomplete resident projection plan");
}

} // namespace hm::audio::xdna2::graph
