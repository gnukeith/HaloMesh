#include "../src/graph_resident.hpp"
#include "sha256.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>

using namespace hm::audio::xdna2;
using namespace hm::audio::xdna2::graph;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

namespace {
struct Buffer {
    unsigned arg;
    uint64_t size;
    bool synced = false;
    int canonical = -1;
    ShapeKey shape{};
    bool packet = false;
};

// No arithmetic oracle. Simulate sparse canonical pages, check the real
// switch/BO protocol and script outputs at the host API boundary only.
struct ResidentHost final : XrtHostApi {
    CohereWeightPlan plan;
    std::map<uint64_t, Buffer> buffers;
    std::map<std::pair<unsigned,uint64_t>, uint32_t> tags;
    std::map<uint16_t, std::pair<resident::Matrix, uint16_t>> matrices;
    std::map<std::string, ShapeKey> switches;
    std::set<rowops::Op> seen;
    std::set<uint32_t> enc_m;
    uint64_t next = 0, pages = 0, loaded = 0, run_bytes = 0, staged = 0, now = 1;
    unsigned loads = 0, unloads = 0, instructions = 0, canonical = 0, synced = 0;
    unsigned projections = 0, biased = 0, packets = 0, bias_calls = 0, gemms = 0;
    unsigned cols = 2;
    bool probe = false, busy = false, complete = false, corrupt_reply = false, fail_upload = false;
    rowops::Command command{};
    uint64_t output = 0;
    int next_token = 3;

    explicit ResidentHost(const std::string &dir) {
        std::string err;
        CHECK(build_cohere_weight_plan(true, plan, err));
        auto tensors = resident_tensors(plan);
        std::reverse(tensors.begin(), tensors.end());
        for (uint32_t i = 0; i < tensors.size(); ++i)
            tags[{unsigned(tensors[i]->bo), tensors[i]->bo_offset}] = 0x7fc00000u + i;
        auto tag = [&](const PlannedTensor &t) { return uint16_t(tags.at({unsigned(t.bo), t.bo_offset})); };
        std::map<std::string, BiasPair, std::less<>> pairs;
        CHECK(plan_bias_pairs(plan, pairs, err));
        for (auto t : tensors) {
            const auto it = pairs.find(t->name);
            const bool bias = it != pairs.end();
            if (!bias && t->rank != 2 && !(t->rank == 3 && t->shape[2] == 1)) continue;
            using enum resident::Family;
            resident::Matrix m{bias ? Bias : t->bo == WeightBoId::DecStep ? Decoder : Encoder,
                               16, bias ? it->second.k : t->shape[1],
                               t->shape[0] == 14965 ? 15104u : t->shape[0]};
            CHECK(m.valid() && matrices.emplace(tag(*t), std::pair{m, bias ? tag(*it->second.bias) : 0}).second);
        }
        for (const auto &key : resident_shapes()) {
            std::string digest;
            CHECK(sha256_file_hex(dir + "/resident/" + program_name(key) + ".switches", digest, err));
            // Encoder and decoder M16/K1024/N1024 have identical transactions.
            if (switches.contains(digest))
                CHECK(key[1] == 16 && key[2] == 1024 && key[3] == 1024);
            switches[digest] = key;
        }
        std::string digest;
        CHECK(sha256_file_hex(dir + "/resident/rowops.switches", digest, err));
        switches[digest] = {7,0,0,0};
    }
    hm_audio_status_t initialize_device(uint32_t i, std::string &) override {
        CHECK(!i && !loads);
        return HM_AUDIO_OK;
    }
    void shutdown_device() override { CHECK(buffers.empty() && unloads == loads); }
    hm_audio_status_t load_unit(const std::string &, const std::string &seed, const std::string &name,
                                uint64_t &unit, HostUnitInfo &info, std::string &) override {
        CHECK(!loads && name == "HM_AUDIO" && seed.ends_with("resident/rowops.switches"));
        unit = 77;
        ++loads;
        info.kernel_name = name;
        info.arg_count = 6;
        info.arg_metadata_known = true;
        info.arg_is_buffer = {false,true,false,true,true,true};
        info.arg_group_ids = {-1,1,-1,3,4,5};
        info.partition_cols = cols;
        return HM_AUDIO_OK;
    }
    void unload_unit(uint64_t unit) override {
        CHECK(unit == 77 && !busy && buffers.empty());
        ++unloads;
    }
    hm_audio_status_t create_bo(uint64_t, uint32_t, uint64_t, bool, uint64_t &, std::string &) override {
        std::abort();
    }
    hm_audio_status_t create_bo_ex(uint64_t unit, uint32_t arg, uint64_t bytes, KernelBoFlag flag,
                                   uint64_t &id, std::string &) override {
        CHECK(unit == 77 && flag == (arg == 1 ? KernelBoFlag::Cacheable : KernelBoFlag::HostOnly));
        id = ++next;
        auto &b = buffers.emplace(id, Buffer{arg,bytes}).first->second;
        if (!probe && arg == 4 && canonical < 4) {
            CHECK(bytes == plan.bos[canonical].bo_bytes);
            b.canonical = canonical++;
        }
        pages += pinned_size(bytes);
        return HM_AUDIO_OK;
    }
    void destroy_bo(uint64_t id) override { CHECK(!busy && buffers.erase(id) == 1); }
    hm_audio_status_t write_bo(uint64_t id, uint64_t off, const void *data, size_t n,
                               std::string &) override {
        auto &b = buffers.at(id);
        CHECK(!busy && !b.synced && n && off <= b.size && n <= b.size-off);
        if (b.canonical >= 0) {
            auto it = tags.find({b.canonical, off});
            if (it != tags.end()) CHECK(n >= 4 && !std::memcmp(data, &it->second, 4));
            staged += n;
        } else if (b.arg == 1) {
            CHECK(!off && n == b.size);
            b.shape = switches.at(sha256_hex(static_cast<const uint8_t *>(data), n));
            ++instructions;
        } else if (!probe && b.arg == 4 && n != sizeof(rowops::Aux)) {
            CHECK(synced == 4 && !off && n == b.size);
            const auto *bits = static_cast<const uint16_t *>(data);
            const auto &[m, tag] = matrices.at(bits[0]);
            CHECK(m.b_bytes() == n && bits[m.b(1, 0)] == 0x7fc0 && bits[m.bias(0)] == tag);
            CHECK(bits[m.bias(1)] == (m.family == resident::Family::Bias ? 0x7fc0 : 0));
            if (m.k > 64) CHECK(!bits[4096]);
            b.shape = {m.family == resident::Family::Bias ? 8u : m.family == resident::Family::Decoder ? 6u : 0u,
                       16, uint32_t(m.k), uint32_t(m.n)};
            biased += b.shape[0] == 8;
            matrices.erase(bits[0]);
            ++projections;
        } else if (b.arg == 3 && n == sizeof(rowops::Input)) {
            std::memcpy(&command, data, sizeof(command));
            CHECK(rowops::valid_command(command));
            seen.insert(command.op);
        } else if (b.arg == 4 && n == sizeof(rowops::Aux)) {
            auto bytes = static_cast<const uint8_t *>(data);
            if (command.op == rowops::Op::Silu || command.op == rowops::Op::SwiGlu)
                CHECK(sha256_hex(bytes + 8192, 8192) ==
                      "018bf7215ca6a58b4280280e511ef2ee373c465405be2433232899099fbdc904");
            if (command.op == rowops::Op::Glu)
                CHECK(sha256_hex(bytes, 16384) ==
                      "c3846d9cd3eb0ad3a7fae76ac25caad7e74d4ecbea29898acafc655ca8881d4e");
        }
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t id, DmaDirection dir, uint64_t off, uint64_t n,
                              std::string &) override {
        auto &b = buffers.at(id);
        CHECK(!b.synced && !off && n && n <= b.size);
        CHECK(dir == (b.arg == 5 ? DmaDirection::FromDevice : DmaDirection::ToDevice));
        if (b.canonical >= 0) {
            CHECK(n == plan.bos[b.canonical].used_bytes && staged == plan.resident_weight_bytes);
            if (fail_upload) return HM_AUDIO_ERR_BACKEND;
            ++synced;
        } else CHECK(n == b.size);
        if (b.arg == 5) CHECK(complete && output == id);
        if (b.arg == 1 || (b.arg == 4 && b.size != sizeof(rowops::Aux))) loaded += n;
        else run_bytes += n;
        b.synced = true;
        return HM_AUDIO_OK;
    }
    hm_audio_status_t launch(uint64_t unit, const KernelAbi &abi, const KernelInvocation &call,
                             uint64_t &run, std::string &) override {
        CHECK(!busy && unit == 77 && abi.kernel_name == "HM_AUDIO" && call.scalars[0].value == 3);
        auto &instr = buffers.at(call.buffers[0].bo_handle);
        auto &a = buffers.at(call.buffers[1].bo_handle);
        auto &b = buffers.at(call.buffers[2].bo_handle);
        output = call.buffers[3].bo_handle;
        auto &c = buffers.at(output);
        CHECK(instr.synced && instr.size == call.scalars[1].value * 4 && a.synced && b.synced && !c.synced);
        c.packet = instr.shape[0] == 7;
        if (c.packet) {
            CHECK(a.size == sizeof(rowops::Input) && b.size == sizeof(rowops::Aux) &&
                  c.size == sizeof(rowops::Output));
            b.synced = false;
            ++packets;
        } else {
            auto m = matrix_spec(instr.shape);
            CHECK(a.size == m.a_bytes() && b.size == m.b_bytes() && c.size == m.c_bytes());
            CHECK(b.shape[2] == m.k && b.shape[3] == m.n);
            CHECK((b.shape[0] == 8) == (instr.shape[0] == 8));
            if (b.shape[0] == 0) enc_m.insert(m.m);
            if (b.shape[0] == 6) CHECK(m.m == 16);
            bias_calls += b.shape[0] == 8;
            c.shape = instr.shape;
            ++gemms;
        }
        a.synced = complete = false;
        busy = true;
        run = 1;
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t, uint32_t, std::string &) override {
        CHECK(busy && !complete);
        complete = true;
        return HostWaitResult::Completed;
    }
    hm_audio_status_t abort_run(uint64_t, std::string &) override { std::abort(); }
    HostWaitResult drain_run(uint64_t, uint32_t, std::string &) override { std::abort(); }
    void release_run(uint64_t) override { CHECK(busy && complete); busy = false; }
    hm_audio_status_t read_bo(uint64_t id, uint64_t off, void *dst, size_t n, std::string &) override {
        auto &b = buffers.at(id);
        CHECK(b.synced && off <= b.size && n <= b.size - off);
        if (b.canonical >= 0) {
            std::memset(dst, 0, n);
            auto it = tags.find({b.canonical, off});
            if (it != tags.end()) std::memcpy(dst, &it->second, std::min<size_t>(4,n));
            return HM_AUDIO_OK;
        }
        CHECK(!busy && complete && !off && output == id && n == b.size);
        if (b.packet) {
            rowops::Output r{};
            r.reply = {rowops::Status::Ok, command.op, rowops::output_count(command), 0, {}};
            if (command.op == rowops::Op::Argmax)
                r.reply.argmax_id = command.width == 14965 ? kDefaultCtcBlankId : next_token;
            if (corrupt_reply) ++r.reply.count;
            std::fill_n(r.data, rowops::output_count(command), 0x3f80);
            std::memcpy(dst, &r, n);
        } else {
            auto bits = static_cast<uint16_t *>(dst);
            std::fill_n(bits, n / 2, 0x3f80);
            auto m = matrix_spec(b.shape);
            // Padded CTC channels must never reach argmax or finite checks.
            if (m.n == 15104) bits[m.c(0,14965)] = 0x7fc0;
        }
        b.synced = false;
        return HM_AUDIO_OK;
    }
};

// Protocol coverage for aliases the model itself never selects. Use a
// separate, short-lived binder and zero BF16 operands, never two live units.
void exercise_programs(const std::string &dir) {
    ResidentHost host(dir);
    host.probe = true;
    CombinedAudioBinder binder;
    binder.set_host_api(&host);
    std::string err;
    CHECK(binder.open_resident_package(dir, err) == HM_AUDIO_OK);
    ResidentPrograms p;
    CHECK(p.resolve(binder, err));
    CHECK(p.instruction_bytes == host.loaded && p.instruction_pages == host.pages);
    auto alloc = [&](unsigned arg, size_t bytes) {
        uint64_t id;
        CHECK(binder.allocate_bo(arg, bytes, KernelBoFlag::HostOnly, id, err) == HM_AUDIO_OK);
        return id;
    };
    std::vector<uint16_t> data;
    auto zero = [&](uint64_t id, size_t bytes) {
        data.assign(bytes / 2, 0);
        CHECK(binder.write_bo(id, 0, data.data(), bytes, err) == HM_AUDIO_OK);
    };
    uint64_t tiles = 0;
    std::map<ShapeKey, uint64_t> panels;
    for (const auto &[key, id] : p.ids) {
        auto m = matrix_spec(key);
        auto a = alloc(3, m.a_bytes()), c = alloc(5, m.c_bytes());
        ShapeKey signature{key[0] < 6 ? 0u : key[0], 16, key[2], key[3]};
        auto &b = panels[signature];
        if (!b) {
            b = alloc(4, m.b_bytes());
            host.buffers.at(b).shape = signature;
            zero(b, m.b_bytes());
        }
        CHECK(binder.bind_gemm_weights(id, b, err) == HM_AUDIO_OK);
        zero(a, m.a_bytes());
        CHECK(binder.dispatch(id, a, b, c, err) == HM_AUDIO_OK);
        data.resize(m.c_bytes()/2);
        CHECK(binder.read_bo(c, 0, data.data(), m.c_bytes(), err) == HM_AUDIO_OK);
        CHECK(binder.release_bo(a, err) == HM_AUDIO_OK && binder.release_bo(c, err) == HM_AUDIO_OK);
        tiles += (m.m / 16) * (m.n / 64);
    }
    CHECK(host.gemms == 101 && host.bias_calls == 48 && binder.matrix_tiles_consumed() == tiles);
    rowops::Input in{};
    rowops::Aux aux{};
    rowops::Output out{};
    const auto a = alloc(3, sizeof(in)), b = alloc(4, sizeof(aux)), c = alloc(5, sizeof(out));
    using enum rowops::Op;
    for (auto op : {Bias, ZeroPad, LinearBias}) {
        in.command = {rowops::kVersion, op, 4, op == Bias ? 4u : 2u, 0, {}};
        CHECK(binder.write_bo(a, 0, &in, sizeof(in), err) == HM_AUDIO_OK);
        CHECK(binder.write_bo(b, 0, &aux, sizeof(aux), err) == HM_AUDIO_OK);
        CHECK(binder.dispatch(p.packet, a, b, c, err) == HM_AUDIO_OK);
        CHECK(binder.read_bo(c, 0, &out, sizeof(out), err) == HM_AUDIO_OK);
        CHECK(out.reply.op == op && out.reply.count == rowops::output_count(in.command));
    }
    CHECK(host.seen.size() == 3 && binder.rowops_packets_consumed() == 3);
    binder.close();
    CHECK(host.loads == 1 && host.unloads == 1 && host.buffers.empty());
    std::printf("Separate protocol test dispatched 101 matrix programs (%llu tiles/worker) and 3 unused packet ops\n",
                (unsigned long long)tiles);
}
} // namespace

void test_resident_graph(const std::string &model, const std::string &dir) {
    std::string err;
    exercise_programs(dir);
    auto setup = [&](ResidentHost &host, PluginContext &ctx) {
        CHECK(ctx.executor.set_clock({[](void *p) { return static_cast<ResidentHost *>(p)->now; },
                                     [](uint64_t ns, void *p) {
                                         static_cast<ResidentHost *>(p)->now += ns;
                                         return true;
                                     }, &host}, err) == HM_AUDIO_OK);
        return prepare_resident_host_graph(ctx, host, model, dir, err);
    };
    {
        ResidentHost host(dir);
        PluginContext ctx;
        auto config = ctx.executor.config();
        config.limits.active_cols = 1;
        CHECK(ctx.executor.configure(config, err) == HM_AUDIO_OK);
        CHECK(setup(host, ctx) == HM_AUDIO_ERR_INVALID && !host.loads && !ctx.graph);
    }
    {
        ResidentHost host(dir);
        PluginContext ctx;
        auto config = ctx.executor.config();
        config.max_total_bo_bytes = config.max_single_bo_bytes;
        CHECK(ctx.executor.configure(config, err) == HM_AUDIO_OK);
        CHECK(setup(host, ctx) == HM_AUDIO_ERR_INVALID && !host.loads && !ctx.graph);
    }
    for (unsigned cols : {0, 1, 2}) {
        ResidentHost host(dir);
        host.cols = cols;
        host.fail_upload = true;
        PluginContext ctx;
        auto st = setup(host, ctx);
        CHECK(st == (cols == 2 ? HM_AUDIO_ERR_BACKEND : HM_AUDIO_ERR_NPU_UNAVAILABLE));
        CHECK(!ctx.graph && !ctx.gemm.pinned_bytes && host.loads == 1 && host.unloads == 1);
        CHECK(!host.projections && !host.packets && host.buffers.empty());
        if (cols != 2) CHECK(!host.canonical);
    }
    ResidentHost host(dir);
    PluginContext ctx;
    auto status = setup(host, ctx);
    if (status != HM_AUDIO_OK) std::fprintf(stderr, "resident setup: %s\n", err.c_str());
    CHECK(status == HM_AUDIO_OK && ctx.graph && !ctx.executor.is_ready());
    CHECK(host.loads == 1 && host.instructions == 102 && host.canonical == 4 && host.synced == 4);
    CHECK(host.matrices.empty() && host.projections == 339 && host.biased == 221);
    CHECK(host.pages + kActivationKvRingBytes == ctx.gemm.pinned_bytes);
    CHECK(ctx.gemm.pinned_bytes <= kDefaultPinnedRamBudgetBytes && host.now > 1);
    CHECK(prepare_resident_host_graph(ctx, host, model, dir, err) == HM_AUDIO_ERR_INVALID);
    CHECK(ctx.graph && host.loads == 1 && host.pages + kActivationKvRingBytes == ctx.gemm.pinned_bytes);
    BucketSelection sel;
    std::vector<uint16_t> mel(16 * 128, 0x3f80);
    for (auto bucket : bucket_table()) {
        // Intentionally short valid prefixes in all six padded input buckets.
        const unsigned valid = bucket.index == 0 ? 15 : 8;
        CHECK(select_bucket(bucket.mel_frames_cap, valid, 512, sel, err));
        SessionState state;
        state.prompt_ids = {1, 2, 3, 4, 5, 6};
        host.next_token = 10;
        status = start_chunk(ctx, state, sel, mel.data(), HM_AUDIO_BO_KIND_MEL_BF16, err);
        if (status != HM_AUDIO_OK) std::fprintf(stderr, "resident encode: %s\n", err.c_str());
        CHECK(status == HM_AUDIO_OK && state.chunk && !ctx.graph->open(err));
        host.next_token = 11;
        CtcVerifyResult result;
        CHECK(decode_step(ctx, state, {10, 55}, result, err) == HM_AUDIO_OK);
        CHECK(!result.hit_eos && result.accepted_draft_count == 1 && state.kv_len == 7);
        host.next_token = 3;
        CHECK(decode_step(ctx, state, {22, 23, 24, 25, 26, 27, 28}, result, err) == HM_AUDIO_OK);
        CHECK(result.hit_eos && !state.chunk);
        std::printf("bucket %u valid mel %u, cumulative GEMMs %u bias %u packets %u\n",
                    bucket.index, valid, host.gemms, host.bias_calls, host.packets);
    }
    CHECK(host.bias_calls == 6 * 221 + 1 && host.enc_m.size() == 6);
    CHECK(host.gemms == 2479 && host.packets == 53889);
    CHECK(host.loaded == 1829704250 && host.run_bytes == 3504136320ull);
    for (auto m : resident_m) CHECK(host.enc_m.contains(m));
    for (unsigned code = 256; code <= 273; ++code) {
        const auto op = rowops::Op(code);
        const bool unused = op == rowops::Op::LinearBias || op == rowops::Op::Bias || op == rowops::Op::ZeroPad;
        CHECK(host.seen.contains(op) != unused);
    }
    std::printf("Mock HM_AUDIO: %u load, %u instructions, %u panels, %zu packet opcodes, "
                "%llu reserved bytes, %llu load DMA, %llu run DMA\n",
                host.loads, host.instructions, host.projections, host.seen.size(),
                (unsigned long long)ctx.gemm.pinned_bytes, (unsigned long long)host.loaded,
                (unsigned long long)host.run_bytes);

    host.corrupt_reply = true;
    SessionState bad;
    bad.prompt_ids = {1};
    CHECK(start_chunk(ctx, bad, sel, mel.data(), HM_AUDIO_BO_KIND_MEL_BF16, err) == HM_AUDIO_ERR_BACKEND);
    CHECK(!bad.chunk && !ctx.graph->open(err));
    ctx.graph.reset();
    CHECK(!ctx.gemm.pinned_bytes && !host.busy && host.buffers.empty() && host.unloads == 1);
}
