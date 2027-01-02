// The same source is compiled into the device ELF and a dev-only arithmetic test.
#include "rowops_abi.hpp"
#include "math.hpp"

namespace hm::audio::xdna2::rowops {
namespace {

// Two signs, 16 exponents and 128 mantissas, in increasing magnitude per sign.
unsigned index_of(uint16_t x) { return ((x >> 15) << 11) + (x & 0x7fff) - 0x3b00; }

uint16_t silu(uint16_t x, const uint16_t *table) {
    unsigned a = x & 0x7fff;
    if (a >= 0x4300) return x & 0x8000 ? 0x8000 : x;
    if (a >= 0x3b00) return table[index_of(x)];
    // Below 2^-9 the correction to x/2 is less than half a BF16 ulp.
    // For a < 256, |x| < 2^-125 and the correction is below half an
    // FP32 subnormal. FP32 SiLU is exactly x/2. Halve the BF16 magnitude
    // in units of 2^-133 and round odd numerators to the even neighbor.
    if (a < 256) return (x & 0x8000) | ((a + ((a >> 1) & 1)) >> 1);
    return x - 128;
}

float sigmoid(uint16_t x, const uint16_t *table) {
    unsigned a = x & 0x7fff;
    if (a >= 0x4300) return x >> 15 ? 0.0f : 1.0f;
    if (a >= 0x3b00) {
        unsigned i = 2 * index_of(x);
        return fp(table[i] | (uint32_t(table[i + 1]) << 16));
    }
    float e;
    if (!exp_negative(widen(a), e)) return fp(0x7fc00000);
    return (x >> 15 ? e : 1.0f) / (1.0f + e);
}

uint32_t order(uint16_t x) {
    if (!(x & 0x7fff)) return 0x8000;
    return x >> 15 ? 0xffffu - x : x + 0x8000u;
}

Status run(const Command &c, const uint16_t *x, const uint16_t *y, Output &o) {
    if (!valid_command(c)) return Status::Invalid;
    const unsigned w = c.width, count = output_count(c);
    unsigned nx = w, ny = 0;
    switch (c.op) {
    case Op::RmsNorm: case Op::Residual: case Op::HalfResidual: case Op::Bias:
    case Op::SwiGlu: ny = w; break;
    case Op::Glu: nx = 2 * w; break;
    case Op::Embedding: nx = 0; y += (c.token % 8) * w; ny = w; break;
    case Op::ZeroPad: case Op::Softmax: nx = c.valid; break;
    case Op::LinearBias: nx += count; ny = count * w; break;
    case Op::Dot: ny = count * w; break;
    case Op::Depthwise9: nx = 9 * w; ny = 10 * w; break;
    case Op::BatchNorm: ny = 4 * w; break;
    case Op::Rope: ny = 2 * w; break;
    case Op::Scale96: case Op::Scale128: case Op::Silu: case Op::Argmax: break;
    }
    for (unsigned i = 0; i < nx; ++i) if (!finite(x[i])) return Status::NonFinite;
    for (unsigned i = 0; i < ny; ++i) if (!finite(y[i])) return Status::NonFinite;

    if (c.op == Op::Argmax) {
        unsigned best = 0;
        for (unsigned i = 1; i < w; ++i)
            if (order(x[i]) > order(x[best])) best = i;
        o.reply.argmax_id = best;
        return Status::Ok;
    }
    float scale = 0, maximum = 0;
    if (c.op == Op::RmsNorm) {
        float sum = 0;
        for (unsigned i = 0; i < w; ++i) sum += widen(x[i]) * widen(x[i]);
        if (bits(sum) >= 0x7f800000u) return Status::NonFinite;
        scale = reciprocal_root(sum / float(w) + kRmsEpsilon);
    }
    if (c.op == Op::Softmax) {
        maximum = widen(x[0]);
        for (unsigned i = 1; i < nx; ++i) if (widen(x[i]) > maximum) maximum = widen(x[i]);
        float sum = 0;
        for (unsigned i = 0; i < nx; ++i) {
            float e;
            if (!exp_negative(maximum - widen(x[i]), e)) return Status::Domain;
            sum += e;
        }
        scale = 1.0f / sum;
    }

    for (unsigned i = 0; i < count; ++i) {
        float v = 0;
        switch (c.op) {
        case Op::RmsNorm: v = widen(narrow(widen(x[i]) * scale)) * widen(y[i]); break;
        case Op::Residual: case Op::Bias: v = widen(x[i]) + widen(y[i]); break;
        case Op::HalfResidual: v = widen(x[i]) + widen(narrow(0.5f * widen(y[i]))); break;
        case Op::Scale96: v = widen(x[i]) * 0x1.a20bd8p-4f; break;
        case Op::Scale128: v = widen(x[i]) * 0x1.6a09e6p-4f; break;
        case Op::Silu: v = widen(silu(x[i], y + 4096)); break;
        case Op::SwiGlu: v = widen(silu(x[i], y + 4096)) * widen(y[i]); break;
        case Op::Glu: v = widen(x[i]) * sigmoid(x[w + i], y); break;
        case Op::Embedding: v = widen(y[i]); break;
        case Op::ZeroPad: if (i < nx) v = widen(x[i]); break;
        case Op::LinearBias: case Op::Dot:
            for (unsigned k = 0; k < w; ++k) v += widen(x[k]) * widen(y[i * w + k]);
            if (c.op == Op::LinearBias) v += widen(x[w + i]);
            break;
        case Op::Depthwise9:
            for (unsigned k = 0; k < 9; ++k) v += widen(x[k * w + i]) * widen(y[i * 9 + k]);
            v += widen(y[9 * w + i]);
            break;
        case Op::BatchNorm: {
            float var = widen(y[3 * w + i]);
            if (var < 0) return Status::Domain;
            float z = (widen(x[i]) - widen(y[2 * w + i])) * reciprocal_root(var + kBatchEpsilon);
            v = z * widen(y[i]) + widen(y[w + i]);
            break;
        }
        case Op::Rope: {
            float rotated = i < w / 2 ? -widen(x[i + w / 2]) : widen(x[i - w / 2]);
            v = widen(narrow(widen(x[i]) * widen(y[i]))) + widen(narrow(rotated * widen(y[w + i])));
            break;
        }
        case Op::Softmax:
            if (i < nx) {
                float e;
                if (!exp_negative(maximum - widen(x[i]), e)) return Status::Domain;
                v = e * scale;
            }
            break;
        case Op::Argmax: return Status::Invalid;
        }
        if ((bits(v) & 0x7fffffffu) >= 0x7f800000u || !finite(narrow(v))) return Status::NonFinite;
        o.data[i] = narrow(v);
    }
    o.reply.count = count;
    return Status::Ok;
}
} // namespace

extern "C" void hm_rowops(const Input *__restrict in, const Aux *__restrict aux, Output *__restrict out) {
    out->reply = {Status::Invalid, in->command.op, 0, 0, {}};
    const auto status = run(in->command, in->x, aux->y, *out);
    for (unsigned i = out->reply.count; i < kMaxWidth; ++i) out->data[i] = 0;
    out->reply.status = status;
}
} // namespace hm::audio::xdna2::rowops
