#include "graph_rows.hpp"
#include "graph_package.hpp"
#include <cstdio>
#include <cstdlib>
using namespace hm::audio::xdna2;
using namespace hm::audio::xdna2::rowops;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); \
    std::abort(); } } while (false)

struct Fake final : RowTransport {
    int fault = 0;
    hm_audio_status_t read(uint64_t, uint64_t, std::span<uint16_t>, std::string &) override {
        std::abort();
    }
    hm_audio_status_t submit(const Input &a, const Aux &b, Output &c, std::string &) override {
        CHECK(valid_command(a.command) && !a.x[16383] && !b.y[8191]);
        c.reply = {Status::Ok, a.command.op, output_count(a.command), 0, {}};
        c.data[0] = 0x3f80;
        if (fault == 1) c.reply.op = Op::Bias;
        if (fault == 2) c.reply.count++;
        if (fault == 3) c.reply.status = Status::Domain;
        if (fault == 4) c.reply.reserved[11] = 1;
        if (fault == 5) c.data[0] = 0x7f80;
        if (fault == 6) c.reply.argmax_id = a.command.width;
        return fault == 7 ? HM_AUDIO_ERR_BACKEND : HM_AUDIO_OK;
    }
};

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 2);
    if (argc == 2) {
        RowPackage package;
        std::string reason;
        if (!load_row_package(argv[1], RowManifest::Fragment, package, reason)) {
            CHECK(package.switches.empty() && package.binary_path.empty());
            std::fprintf(stderr, "%s\n", reason.c_str());
            return 1;
        }
        CHECK(package.switches.size() && package.switches.size() % 4 == 0);
        CHECK(package.rope96.size() == 438 * 192 && package.rope128.size() == 4096 * 256);
    }
    Fake backend;
    RowMachine row(backend);
    std::string err;
    std::array<uint16_t, 96> out{};
    auto cmd = Command{kVersion, Op::RmsNorm, 96, 96, 0, {}};
    for (int fault : {0, 1, 2, 3, 4, 5, 7}) {
        backend.fault = fault;
        row.clear();
        out[0] = 0;
        CHECK((row.run(cmd, out, nullptr, err) == HM_AUDIO_OK) == (fault == 0));
        CHECK(out[0] == (fault ? 0 : 0x3f80));
        row.input.x[16383] = row.aux.y[8191] = 1;
    }
    row.clear();
    CHECK(row.run(cmd, {}, nullptr, err) == HM_AUDIO_ERR_INVALID);
    uint32_t token = 123;
    cmd = {kVersion, Op::Argmax, 14965, 14965, 0, {}};
    backend.fault = 6;
    CHECK(row.run(cmd, {}, &token, err) == HM_AUDIO_ERR_BACKEND && token == 123);
    backend.fault = 0;
    CHECK(row.run(cmd, {}, &token, err) == HM_AUDIO_OK && token == 0);
    CHECK(row.run(cmd, {}, nullptr, err) == HM_AUDIO_ERR_INVALID);
}
