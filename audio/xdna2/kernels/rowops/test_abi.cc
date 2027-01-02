#include "rowops_abi.hpp"
#include <stdexcept>

using namespace hm::audio::xdna2::rowops;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("rowops ABI check failed");
}
int main() {
    check(valid_command({1, Op::RmsNorm, 96, 96, 0, {}}));
    check(!valid_command({1, Op::RmsNorm, 97, 97, 0, {}}));
    check(!valid_command({1, Op::Embedding, 1024, 1024, 16384, {}}));
    check(!valid_command({1, Op::LinearBias, 4096, 3, 0, {}}));
    check(!valid_command({1, Op::Argmax, 15104, 14965, 0, {}}));
    check(!valid_command({1, Op::Argmax, 14965, 14965, 0, {1}}));
    check(!valid_command({1, static_cast<Op>(3), 768, 768, 0, {}}));
    check(validate_rowops_abi(kAbi));
    auto wrong = kAbi;
    wrong.args[4].group = 3;
    check(!validate_rowops_abi(wrong));
    auto region = kv_region(false, 3, true);
    check(region.offset == 30 * MiB && region.bytes == 4 * MiB);
    check(!kv_region(false, 4, false).bytes);
    check(kv_region(true, 3, true).offset == 41 * MiB);
    check(activation_region(true).offset == 106 * MiB);
    check(mel_region(true).bytes == 896256);

    std::array<Slice, 4> buffers{{
        {1, 2, 420, 0, 420}, {2, 2, 32832, 0, 32832},
        {3, 2, 16384, 0, 16384}, {4, 2, 8256, 0, 8256}
    }};
    Command c{1, Op::Softmax, 4096, 31, 0, {}};
    check(valid_dispatch(c, 2, 105, buffers, kRingBytes));
    check(!valid_dispatch(c, 2, 104, buffers, 0));
    check(!valid_dispatch(c, 2, 105, buffers, 2684354560ull));
    for (size_t i = 0; i < buffers.size(); ++i) {
        auto bad = buffers;
        bad[i].unit++;
        check(!valid_dispatch(c, 2, 105, bad, 0));
        bad = buffers;
        bad[i].handle = buffers[(i + 1) % buffers.size()].handle;
        check(!valid_dispatch(c, 2, 105, bad, 0));
        bad = buffers;
        bad[i].offset = 1;
        bad[i].capacity++;
        check(!valid_dispatch(c, 2, 105, bad, 0));
        bad = buffers;
        bad[i].offset = UINT64_MAX - 63;
        check(!valid_dispatch(c, 2, 105, bad, 0));
    }
    Slice a{5, 2, kRingBytes, region.offset, 4096};
    check(valid_ring_view(a, 2, 5, region, 4, 512, 1024));
    check(!valid_ring_view(a, 2, 5, region, 4, 512, 1025));
    check(!valid_ring_view(a, 2, 6, region, 4, 512, 1024));
    Slice b = a;
    b.offset += 4096;
    check(disjoint(a, b));
    b.offset -= 64;
    check(!disjoint(a, b));
    b.offset = region.offset + region.bytes - 64;
    check(!valid_ring_view(b, 2, 5, region, 4, 512, 1024));
}
