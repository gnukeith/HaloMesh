// Dev only. Compile the actual worker for the build CPU and compare its wire
// results against independent math. No emulator, XRT device or inference path.
#include "rowops_abi.hpp"
#include "math.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

using namespace hm::audio::xdna2::rowops;
extern "C" void hm_rowops(const Input *, const Aux *, Output *);

static Input in;
static Aux aux;
static Output out;
static unsigned seen;

static void check(bool ok, int line = __builtin_LINE()) {
    if (!ok) {
        std::fprintf(stderr, "rowops failure at %d, op %u\n", line, unsigned(in.command.op));
        throw std::runtime_error("rowops oracle failed");
    }
}

static uint16_t bf(float x) {
    uint32_t raw = std::bit_cast<uint32_t>(x), low = raw & 65535;
    return (raw >> 16) + (low > 32768 || (low == 32768 && (raw >> 16 & 1)));
}
static float f(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

static void begin(Op op, unsigned width) {
    in = {};
    aux = {};
    in.command = {1, op, width, width, 0, {}};
}

static void run(Status expected = Status::Ok) {
    std::fill_n(out.data, 4096, 0xffff);
    hm_rowops(&in, &aux, &out);
    check(out.reply.status == expected && out.reply.op == in.command.op);
    if (expected == Status::Ok) seen |= 1u << (unsigned(in.command.op) - 256);
    else check(!out.reply.count && !out.reply.argmax_id);
    check(out.reply.count <= 4096);
    for (unsigned i = out.reply.count; i < 4096; ++i) check(out.data[i] == 0);
}

static void load(const char *path, uint16_t *dst, unsigned bytes) {
    std::ifstream stream(path, std::ios::binary);
    check(bool(stream.read(reinterpret_cast<char *>(dst), bytes)) && stream.peek() == EOF);
}

static void math_checks() {
    uint32_t state = 42;
    for (unsigned i = 0; i < 200000; ++i) {
        state = 1664525u * state + 1013904223u;
        float x = fp(0x00800000 + state % 0x7f000000);
        check(reciprocal_root(x) == float(1.0L / std::sqrt((long double)x)));
        float value = state * (105.0f / 4294967296.0f), actual;
        check(exp_negative(value, actual));
        check(actual == float(std::exp(-(long double)value)));
    }
    for (unsigned i = 0; i < 0x7f80; ++i) {
        float x = f(i), actual;
        check(exp_negative(x, actual));
        check(actual == float(std::exp(-(long double)x)));
    }
}

// Any max-logit difference is a sum or a nonnegative difference of two
// magnitudes. Smaller terms >25 exponents away cannot change an FP32 result.
// Outside this range the result rounds to one or zero, or the terms coincide.
static void difference_checks() {
    unsigned total = 0;
    for (unsigned a = (127 - 26) * 128; a < (127 + 15) * 128; ++a) {
        for (unsigned b = a - 25 * 128 - 127; b <= a; ++b) {
            for (float x : {f(a) - f(b), f(a) + f(b)}) {
                if (x <= 0x1p-25f || x >= 104) continue;
                float value;
                check(exp_negative(x, value));
                check(value == float(std::exp(-(long double)x)));
                ++total;
            }
        }
    }
    std::printf("%u in-range BF16 input pairs passed the FP32 exp oracle\n", total);
}

static void norm_masks() {
    for (unsigned w : {96, 128, 768, 1024}) {
        begin(Op::RmsNorm, w);
        float sum = 0;
        for (unsigned i = 0; i < w; ++i) {
            in.x[i] = bf((int(i % 31) - 15) / 8.f);
            aux.y[i] = bf(1.125f);
            sum += f(in.x[i]) * f(in.x[i]);
        }
        run();
        float scale = float(1.0 / std::sqrt(double(sum / w + 2.44140625e-10f)));
        for (unsigned i = 0; i < w; ++i)
            check(out.data[i] == bf(f(bf(f(in.x[i]) * scale)) * 1.125f));
    }
    begin(Op::BatchNorm, 768);
    in.x[0] = bf(5);
    aux.y[0] = bf(2);
    aux.y[768] = bf(-1);
    aux.y[1536] = bf(1);
    aux.y[2304] = bf(4);
    run();
    check(out.data[0] == bf(3));
    aux.y[2304] = bf(-1);
    run(Status::Domain);
    begin(Op::ZeroPad, 4096);
    in.command.valid = 2;
    in.x[1] = bf(-8);
    in.x[2] = 0x7fc0;
    run();
    check(out.data[1] == bf(-8) && out.data[2] == 0);
    begin(Op::Softmax, 4096);
    in.command.valid = 3;
    in.x[0] = bf(1);
    in.x[1] = bf(-2);
    in.x[3] = 0x7f80;
    run();
    double denom = std::exp(1.) + std::exp(-2.) + 1.;
    for (int i = 0; i < 3; ++i) check(out.data[i] == bf(std::exp(double(f(in.x[i]))) / denom));
    check(out.data[3] == 0);
    in.command.valid = 0;
    run(Status::Invalid);
    in.command.valid = 4096;
    std::fill_n(in.x, 4096, bf(1024));
    run();
    for (auto v : out.data) check(v == bf(1.f / 4096));
}

// Evaluate the real SiLU in extended precision, round to FP32, then BF16.
// Using exp(-abs(x)) avoids overflow even at the largest finite BF16 inputs.
static void all_finite_silu() {
    begin(Op::Silu, 4096);
    load("rowops/silu.bf16", aux.y + 4096, 8192);
    unsigned tested = 0;
    for (unsigned base = 0; base < 65536; base += 4096) {
        unsigned count = 0;
        for (unsigned i = base; i < base + 4096; ++i)
            if ((i & 0x7f80) != 0x7f80) in.x[count++] = i;
        in.command.width = in.command.valid = count;
        run();
        check(out.reply.count == count);
        for (unsigned i = 0; i < count; ++i) {
            long double x = f(in.x[i]);
            long double e = std::exp(-std::abs(x));
            uint16_t expected = bf(float(x * (x < 0 ? e : 1) / (1 + e)));
            if (out.data[i] != expected)
                std::fprintf(stderr, "SiLU input %04x expected %04x actual %04x\n",
                             unsigned(in.x[i]), unsigned(expected), unsigned(out.data[i]));
            check(out.data[i] == expected);
        }
        tested += count;
    }
    check(tested == 65280);
    std::puts("All 65280 finite BF16 SiLU inputs passed FP32 then BF16 rounding");
}

static void activations() {
    begin(Op::Silu, 4096);
    load("rowops/silu.bf16", aux.y + 4096, 8192);
    for (unsigned i = 0; i < 4096; ++i)
        in.x[i] = (i < 2048 ? 0 : 0x8000) | (0x3b00 + i % 2048);
    run();
    for (unsigned i = 0; i < 4096; ++i) {
        long double x = f(in.x[i]);
        check(out.data[i] == bf(float(x / (1 + std::exp(-x)))));
    }
    for (unsigned w : {2304, 3072}) {
        in.command = {1, Op::SwiGlu, w, w, 0, {}};
        std::fill_n(aux.y, w, bf(1.75f));
        run();
        for (unsigned i = 0; i < w; ++i) check(out.data[i] == bf(f(aux.y[4096 + i]) * 1.75f));
    }
    begin(Op::Glu, 768);
    load("rowops/sigmoid.f32", aux.y, 16384);
    for (unsigned i = 0; i < 768; ++i) {
        in.x[i] = bf(2);
        in.x[768 + i] = bf((int(i) - 384) / 2.f);
    }
    run();
    for (unsigned i = 0; i < 768; ++i)
        check(out.data[i] == bf(float(2 / (1 + std::exp(-(long double)f(in.x[768 + i]))))));
}

static void projections() {
    for (Op op : {Op::Bias, Op::HalfResidual, Op::Residual}) {
        begin(op, 768);
        in.x[0] = bf(2);
        aux.y[0] = bf(4);
        run();
        check(out.data[0] == bf(op == Op::HalfResidual ? 4 : 6));
    }
    begin(Op::LinearBias, 4096);
    in.command.valid = 2;
    in.x[0] = in.x[4095] = bf(1);
    aux.y[0] = bf(1);
    aux.y[4095] = bf(1.f / 256);
    in.x[4096] = bf(-1);
    aux.y[8191] = bf(5);
    run();
    check(out.reply.count == 2 && out.data[0] == bf(1.f / 256) && out.data[1] == bf(5));
    in.command.op = Op::Dot;
    run();
    check(out.data[0] == bf(1) && out.data[1] == bf(5));
    for (unsigned w : {256, 768}) {
        begin(Op::Depthwise9, w);
        for (unsigned k = 0; k < 9; ++k) {
            in.x[(k + 1) * w - 1] = bf(k);
            aux.y[(w - 1) * 9 + k] = bf(k + 1);
        }
        aux.y[10 * w - 1] = bf(-1);
        run();
        check(out.data[w - 1] == bf(239));
    }
    for (unsigned d : {96, 128}) {
        begin(Op::Rope, d);
        in.x[0] = bf(2);
        in.x[d / 2] = bf(3);
        aux.y[d] = aux.y[d + d / 2] = bf(1);
        run();
        check(out.data[0] == bf(-3) && out.data[d / 2] == bf(2));
        begin(d == 96 ? Op::Scale96 : Op::Scale128, 4096);
        for (unsigned i = 0; i < 4096; ++i) in.x[i] = bf(int(i) - 1000);
        run();
        for (unsigned i = 0; i < 4096; ++i)
            check(out.data[i] == bf(f(in.x[i]) * float(1. / std::sqrt(d))));
    }
}

int main() {
    all_finite_silu();
    math_checks();
    difference_checks();
    norm_masks();
    activations();
    projections();
    for (unsigned w : {14965, 16384}) {
        if (w == 0 || w > 16384) throw std::out_of_range("invalid vocabulary");
        begin(Op::Argmax, w);
        std::fill_n(in.x, w, bf(-2));
        in.x[1] = bf(-0.f);
        in.x[w - 1] = 0;
        if (w < 16384) in.x[w] = bf(100);
        run();
        check(!out.reply.count && out.reply.argmax_id == 1);
        in.x[w - 1] = bf(1);
        run();
        check(out.reply.argmax_id == w - 1);
        in.x[w - 1] = 0x7fc0;
        run(Status::NonFinite);
    }
    begin(Op::Embedding, 1024);
    in.command.token = 16383;
    aux.y[8191] = bf(9);
    run();
    check(out.data[1023] == bf(9));
    in.command.token++;
    run(Status::Invalid);
    check(seen == (1u << 18) - 1);
    std::puts("18 row operations, 200000 reciprocal-root and 232640 exponential cases passed");
}
