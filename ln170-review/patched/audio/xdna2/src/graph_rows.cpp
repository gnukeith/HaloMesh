#include "graph_rows.hpp"
#include <algorithm>
#include <bit>
#include <cstring>

namespace hm::audio::xdna2 {
static_assert(std::endian::native == std::endian::little);

RowMachine::~RowMachine() {
    ::explicit_bzero(&input, sizeof(input));
    ::explicit_bzero(&aux, sizeof(aux));
    ::explicit_bzero(&output, sizeof(output));
}

void RowMachine::clear() {
    input = {};
    aux = {};
}

hm_audio_status_t RowMachine::run(rowops::Command cmd, std::span<uint16_t> dst, uint32_t *argmax,
                                 std::string &err) {
    if (!rowops::valid_command(cmd) || dst.size() != rowops::output_count(cmd) ||
        (cmd.op == rowops::Op::Argmax) != bool(argmax)) {
        err = "invalid graph row command or output span";
        return HM_AUDIO_ERR_INVALID;
    }
    input.command = cmd;
    output = {};
    output.reply.status = rowops::Status::Invalid;
    auto status = transport.submit(input, aux, output, err);
    if (status != HM_AUDIO_OK) return status;
    const auto &r = output.reply;
    if (r.status != rowops::Status::Ok || r.op != cmd.op || r.count != dst.size() ||
        (argmax && r.argmax_id >= cmd.width) ||
        std::any_of(std::begin(r.reserved), std::end(r.reserved), [](auto x) { return x != 0; }) ||
        std::any_of(output.data, output.data + r.count,
                    [](uint16_t bits) { return (bits & 0x7f80u) == 0x7f80u; })) {
        transport.invalid_reply();
        err = "invalid native row reply";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (argmax) *argmax = r.argmax_id;
    else std::copy_n(output.data, r.count, dst.data());
    return HM_AUDIO_OK;
}

} // namespace hm::audio::xdna2
