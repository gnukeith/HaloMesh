// Host-target mechanism check for the Q03 delta.
//
// Mirrors the accumulator shape of grouped_tile: Acc result[Chain][2][2]
// with Chain = 2, written and read inside a K loop with a runtime trip count.
//   runtime_index - the q02 candidate, chain index from a runtime loop
//   static_index  - the q03 delta, chain index from a template parameter
// Compiled with clang -O2 -S -emit-llvm; sroa_probe.sh then counts the
// surviving alloca for the accumulator array and the variable-index GEPs.
//
// This is a host proxy for the promotion mechanism, not gfx1151 evidence.
#include <cstddef>

using Acc = float __attribute__((ext_vector_type(8)));

static inline void accumulate(Acc &total, const float *in, unsigned z) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) total[i] = total[i] * 1.5f + in[(z + i) & 15];
}

static inline void drain(const Acc &total, float *out, unsigned z) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) out[(z + i) & 15] += total[i];
}

// q02: runtime chain index.
void runtime_index(unsigned length, unsigned blocks, const float *in, float *out) {
    Acc result[2][2][2]{};
    for (unsigned z = 0; z < blocks; ++z)
        for (unsigned c = 0; c < length; ++c) {
#pragma unroll
            for (unsigned q = 0; q < 2; ++q)
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) accumulate(result[c][q][j], in, z);
        }
    for (unsigned c = 0; c < length; ++c)
#pragma unroll
        for (unsigned q = 0; q < 2; ++q)
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) drain(result[c][q][j], out, c);
}

template <unsigned At, unsigned Chain, class Body>
static inline void chain_visit(unsigned length, Body &body) {
    if constexpr (At < Chain) {
        if (At < length) body.template operator()<At>();
        chain_visit<At + 1, Chain, Body>(length, body);
    }
}

// q03: compile-time chain index.
void static_index(unsigned length, unsigned blocks, const float *in, float *out) {
    Acc result[2][2][2]{};
    unsigned z_now = 0;
    auto body = [&]<unsigned C>() {
#pragma unroll
        for (unsigned q = 0; q < 2; ++q)
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) accumulate(result[C][q][j], in, z_now);
    };
    for (z_now = 0; z_now < blocks; ++z_now) chain_visit<0, 2>(length, body);
    auto tail = [&]<unsigned C>() {
#pragma unroll
        for (unsigned q = 0; q < 2; ++q)
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) drain(result[C][q][j], out, C);
    };
    chain_visit<0, 2>(length, tail);
}
