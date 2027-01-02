#include <hip/hip_runtime.h>
#include "dsa_m4_splitk_gfx1151.hip"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

using namespace dsa;

namespace legacy {
using namespace dsa;

template<int T> inline constexpr int tile = T == M ? 8 : 16;
template<int T> inline constexpr int threads = T * H * tile<T>;

__device__ __forceinline__ void shape(int blocks, int lanes) {
    if (warpSize != 32 || gridDim.x != unsigned(blocks) || blockDim.x != unsigned(lanes) ||
        gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1)
        __builtin_trap();
}
__device__ __forceinline__ int tid() {
    int x;
    asm volatile("v_mov_b32 %0, %1" : "=v"(x) : "v"(int(threadIdx.x)));
    return x;
}
template<int T, class Row>
__device__ __forceinline__ void attention(const float* q, const Row* kv, int rows,
        const Entry* plan, int n, int p0, State* state, float* output, unsigned* error) {
    constexpr int B = tile<T>, NN = T * H, L = threads<T>;
    shape(1, L);
    const int id0 = threadIdx.x;
    __shared__ float key[D][B], value[B][D], score[B][NN];
    __shared__ unsigned mask[B];
    __shared__ float scales[B][Row::blocks ? Row::blocks : 1];
    __shared__ Factors factors[B][NN];
    __shared__ Stats stats[NN];
    __shared__ int counts[T];
    __shared__ unsigned failed;
    if (rows < T || p0 < 0 || p0 > rows - T || n < 0 || n > T * K) {
        if (!id0) atomicOr(error, invalid);
        return;
    }
    if (!id0) failed = ok;
    if (id0 < T) counts[id0] = 0;
    if (id0 < NN) stats[id0] = {neg_inf, 0};
    __syncthreads();
    float acc[D / B];
    #pragma unroll
    for (int d = 0; d < D / B; ++d) asm volatile("v_mov_b32 %0, 0" : "=v"(acc[d]));
    for (int base = 0; base < n; base += B) {
        int id = tid();
        if (id < B) {
            unsigned m = 0;
            int k = base + id;
            if (k < n) {
                Entry e = plan[k];
                m = e.mask;
                if (e.pos < 0 || e.pos >= rows || !m || m >= (1u << T) ||
                    (k && e.pos <= plan[k - 1].pos) || e.pos > p0 + (__ffs(m) - 1))
                    atomicOr(&failed, invalid);
                else if constexpr (Row::blocks > 0) {
                    for (int b = 0; b < Row::blocks; ++b) scales[id][b] = kv[e.pos].scale[b];
                }
            }
            mask[id] = m;
        }
        __syncthreads();
        if (failed) { if (!id0) atomicOr(error, failed); return; }
        if (id < T) {
            int c = counts[id];
            for (int r = 0; r < B; ++r) c += (mask[r] >> id) & 1;
            counts[id] = c;
        }
        for (int x = id; x < B * D; x += L) {
            int r = x / D, d = x % D;
            if (mask[r]) {
                const Row& row = kv[plan[base + r].pos];
                if constexpr (Row::blocks > 0) {
                    key[d][r] = row.get(d, scales[r]);
                    value[r][d] = row.get(D + d, scales[r]);
                } else {
                    key[d][r] = row.get(d);
                    value[r][d] = row.get(D + d);
                }
            }
        }
        __syncthreads();
        int i = tid() / B, j = tid() % B;
        if (mask[j] & (1u << (i / H))) {
            float dot = 0;
            #pragma unroll 8
            for (int d = 0; d < D; ++d) dot = mac(q[i * D + d], key[d][j], dot);
            score[j][i] = add(dot * 0x1p-4f, 0);
        }
        __syncthreads();
        id = tid();
        if (id < NN) {
            Stats s = stats[id];
            #pragma clang loop unroll(disable)
            for (int r = 0; r < B; ++r) {
                int head = tid();
                if (mask[r] & (1u << (head / H))) {
                    Factors f = step(s, score[r][head]);
                    factors[r][tid()] = f;
                }
            }
            stats[tid()] = s;
        }
        __syncthreads();
        i = tid() / B; j = tid() % B;
        #pragma clang loop unroll(disable)
        for (int r = 0; r < B; ++r) {
            if (!(mask[r] & (1u << (i / H)))) continue;
            Factors f = factors[r][i];
            #pragma unroll
            for (int d = 0; d < D / B; ++d) acc[d] = combine(acc[d], value[r][j + d * B], f);
        }
        __syncthreads();
    }
    int i = tid() / B, j = tid() % B;
    Stats s = stats[i];
    if (!j) {
        state[i].s = s;
        if (counts[i / H] > K) atomicOr(error, invalid);
        if (!s.sum && output) atomicOr(error, empty);
        if (s.sum && (!isfinite(s.max) || !isfinite(s.sum))) atomicOr(error, nonfinite);
    }
    float inv = s.sum ? 1.f / s.sum : 0;
    #pragma unroll
    for (int d = 0; d < D / B; ++d) {
        int col = j + d * B;
        state[i].out[col] = acc[d];
        if (output) output[i * D + col] = acc[d] * inv;
        if (!isfinite(acc[d])) atomicOr(error, nonfinite);
    }
}
template<class Row>
__global__ __launch_bounds__(threads<1>) void dsa_m1_kernel(const float* q, const Row* kv,
        int rows, const Entry* plan, int n, int query, State* state, float* out, unsigned* error) {
    attention<1>(q, kv, rows, plan, n, query, state, out, error);
}
template<class Row>
__global__ __launch_bounds__(threads<M>) void dsa_m4_fused_kernel(const float* q, const Row* kv,
        int rows, const Entry* plan, int n, int p0, State* state, float* out, unsigned* error) {
    attention<M>(q, kv, rows, plan, n, p0, state, out, error);
}
} // namespace legacy

namespace {
constexpr int kRows = M * K + M;
constexpr int kP0 = kRows - M;
constexpr int kS = 20;
constexpr int kFlushWords = (64 << 20) / sizeof(unsigned);
constexpr int kMergeCuts[4] = {0, 7, 14, kS};

__global__ void flush_cache(unsigned* data) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    data[i] = data[i] * 1664525u + unsigned(i) + 1013904223u;
}

void require(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(EXIT_FAILURE);
    }
}
void hip_check(hipError_t status, const char* call) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, hipGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#define HIP(call) hip_check((call), #call)

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t bytes = 0;
    explicit Buffer(size_t n) : bytes(n * sizeof(T)) {
        HIP(hipMalloc(&ptr, bytes));
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        if (bytes) HIP(hipMemcpy(ptr, v.data(), bytes, hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(ptr)); }
    std::vector<T> to_host() const {
        std::vector<T> v(bytes / sizeof(T));
        if (bytes) HIP(hipMemcpy(v.data(), ptr, bytes, hipMemcpyDeviceToHost));
        return v;
    }
    void poison(int byte) { if (bytes) HIP(hipMemset(ptr, byte, bytes)); }
};

template<class T>
uint64_t verify_exact(const Buffer<T>& buf, const std::vector<T>& ref, const char* label) {
    require(buf.bytes == ref.size() * sizeof(T), label);
    const auto got = buf.to_host();
    require(got.size() == ref.size() &&
            std::memcmp(got.data(), ref.data(), buf.bytes) == 0, label);
    return fnv64(ref.data(), ref.size() * sizeof(T));
}

struct Samples {
    std::vector<double> event, wall;
    static double median(std::vector<double> v) {
        require(v.size() == 12, "measurement count");
        std::sort(v.begin(), v.end());
        return (v[5] + v[6]) / 2;
    }
    double event_median() const { return median(event); }
    double wall_median() const { return median(wall); }
};

double max_abs_f32(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0;
    require(a.size() == b.size(), "f64 ref size");
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(double(a[i]) - b[i]));
    return m;
}
double max_abs_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    require(a.size() == b.size(), "f32 ref size");
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}

template<class Row>
void run_negative_controls(const char* format, const std::vector<Row>& kv,
                           const std::vector<float>& q, const Plan& plan,
                           const std::vector<int>& bounds,
                           const std::vector<State>& base_merged,
                           const std::vector<float>& base_out,
                           Buffer<Row>& kv_d, Buffer<float>& q_d,
                           Buffer<Entry>& plan_d, Buffer<int>& bounds_d,
                           Buffer<State>& split_d, Buffer<int>& counts_d,
                           Buffer<State>& merged_d, Buffer<float>& out_d,
                           Buffer<unsigned>& error_d) {
    const int u = int(plan.size());
    auto read_error = [&] {
        unsigned f = 0;
        HIP(hipMemcpy(&f, error_d.ptr, sizeof f, hipMemcpyDeviceToHost));
        return f;
    };
    auto clear_error = [&] { HIP(hipMemset(error_d.ptr, 0, sizeof(unsigned))); };
    auto launch_attn = [&](int nplan, int srun, const int* bptr, State* sp, int* cp) {
        dsa_m4_splitk_attn_kernel<Row><<<dim3(kHeadGroups, srun), kThreads>>>(
            q_d.ptr, kv_d.ptr, kRows, plan_d.ptr, nplan, kP0, bptr, srun,
            sp, cp, error_d.ptr);
        HIP(hipGetLastError());
        HIP(hipDeviceSynchronize());
    };
    auto launch_merge = [&](int srun, const State* sp, const int* cp,
                            State* mp, float* op) {
        dsa_m4_splitk_merge_kernel<<<N, kMergeThreads>>>(
            sp, srun, cp, mp, op, error_d.ptr);
        HIP(hipGetLastError());
        HIP(hipDeviceSynchronize());
    };

    // Invalid causal entry: last entry moved to p0+1 with mask 0b1111 (ctz 0).
    {
        Plan bad = plan;
        bad.back().pos = kP0 + 1;
        HIP(hipMemcpy(plan_d.ptr, bad.data(), bad.size() * sizeof(Entry), hipMemcpyHostToDevice));
        clear_error();
        launch_attn(u, kS, bounds_d.ptr, split_d.ptr, counts_d.ptr);
        require(read_error() == invalid, "GPU causal invalid");
        HIP(hipMemcpy(plan_d.ptr, plan.data(), plan.size() * sizeof(Entry), hipMemcpyHostToDevice));
        clear_error();
    }
    // Nonfinite K/V/scale/query validation: attention and merge error bits.
    {
        auto check_nonfinite = [&](const Row& modified, const std::vector<float>& qmod,
                                   unsigned expect_attn, unsigned expect_merge,
                                   const char* what) {
            const int pos = plan[0].pos;
            HIP(hipMemcpy(kv_d.ptr + pos, &modified, sizeof(Row), hipMemcpyHostToDevice));
            if (qmod.data() != q.data())
                HIP(hipMemcpy(q_d.ptr, qmod.data(), sizeof(float), hipMemcpyHostToDevice));
            clear_error();
            launch_attn(u, kS, bounds_d.ptr, split_d.ptr, counts_d.ptr);
            require(read_error() == expect_attn, what);
            clear_error();
            launch_merge(kS, split_d.ptr, counts_d.ptr, merged_d.ptr, out_d.ptr);
            require(read_error() == expect_merge, what);
            HIP(hipMemcpy(kv_d.ptr + pos, &kv[pos], sizeof(Row), hipMemcpyHostToDevice));
            HIP(hipMemcpy(q_d.ptr, q.data(), sizeof(float), hipMemcpyHostToDevice));
            clear_error();
        };
        const int pos = plan[0].pos;
        if constexpr (std::is_same_v<Row, F16>) {
            Row k_inf = kv[pos];
            k_inf.data[0] = 0x7c00u;
            check_nonfinite(k_inf, q, nonfinite, invalid, "GPU F16 K inf");
            Row v_inf = kv[pos];
            v_inf.data[D] = 0x7c00u;
            check_nonfinite(v_inf, q, nonfinite, nonfinite, "GPU F16 V inf");
            std::vector<float> qnan = q;
            qnan[0] = NAN;
            check_nonfinite(kv[pos], qnan, nonfinite, invalid, "GPU Q NaN");
        } else {
            Row k_zero = kv[pos];
            k_zero.scale[0] = 0.0f;
            check_nonfinite(k_zero, q, nonfinite, invalid, "GPU FP8 K scale 0");
            Row k_nan = kv[pos];
            k_nan.scale[0] = NAN;
            check_nonfinite(k_nan, q, nonfinite, invalid, "GPU FP8 K scale NaN");
            Row v_zero = kv[pos];
            v_zero.scale[Row::blocks / 2] = 0.0f;
            check_nonfinite(v_zero, q, nonfinite, nonfinite, "GPU FP8 V scale 0");
        }
    }
    // Empty plan: attention writes empty partition states, merge reports empty.
    {
        std::vector<int> zero_bounds(kS + 1, 0);
        Buffer<int> bz(zero_bounds);
        clear_error();
        launch_attn(0, kS, bz.ptr, split_d.ptr, counts_d.ptr);
        require(read_error() == ok, "GPU empty plan attention");
        clear_error();
        launch_merge(kS, split_d.ptr, counts_d.ptr, merged_d.ptr, out_d.ptr);
        require(read_error() == empty, "GPU empty plan merge empty");
        clear_error();
    }
    // Empty split insertion at split 10 must reproduce base merged/output bytes.
    {
        std::vector<int> b2;
        for (int s = 0; s <= kS; ++s) {
            b2.push_back(bounds[s]);
            if (s == 10) b2.push_back(bounds[s]);
        }
        const int s2 = kS + 1;
        Buffer<int> bounds2_d(b2);
        Buffer<State> split2_d(size_t(s2) * N);
        Buffer<int> counts2_d(s2 * M);
        clear_error();
        launch_attn(u, s2, bounds2_d.ptr, split2_d.ptr, counts2_d.ptr);
        require(read_error() == ok, "GPU empty split attention");
        clear_error();
        merged_d.poison(0x5a);
        out_d.poison(0x5a);
        launch_merge(s2, split2_d.ptr, counts2_d.ptr, merged_d.ptr, out_d.ptr);
        require(read_error() == ok, "GPU empty split merge");
        const auto gm = merged_d.to_host();
        const auto go = out_d.to_host();
        require(std::memcmp(gm.data(), base_merged.data(), gm.size() * sizeof(State)) == 0 &&
                std::memcmp(go.data(), base_out.data(), go.size() * sizeof(float)) == 0,
                "GPU empty split identity");
        clear_error();
    }
    std::printf("negative %s U=2048 causal=PASS nan_inf=PASS empty_plan=PASS empty_split=PASS\n",
                format);
}

template<class Row>
void benchmark(const char* format, int u, Buffer<unsigned>& flush) {
    const int rows = kRows, p0 = kP0;
    auto lists = overlap_lists(u);
    Plan plan;
    require(make_union(lists, p0, rows, plan) == ok && int(plan.size()) == u, "union layout");
    Plan singles;
    for (int t = 0; t < M; ++t) {
        auto& l = lists[t];
        std::sort(l.begin(), l.end());
        for (int p : l) singles.push_back({p, 1u});
    }
    require(singles.size() == size_t(M * K), "singles layout");
    std::vector<int> bounds;
    require(split_bounds(plan, kS, bounds), "split bounds");
    require(splitk_bounds_valid(bounds.data(), kS, u), "split bounds valid");

    std::vector<Row> kv(rows);
    std::vector<float> q(N * D);
    fixture(q, kv);

    // Host references.
    std::vector<State> h_split(size_t(kS) * N);
    std::vector<int> h_counts(kS * M);
    std::vector<State> h_merged(N), h_cp3_merged(N);
    std::vector<float> h_out(N * D), h_cp3_out(N * D), h_ref32(N * D);
    std::vector<double> h_ref64(size_t(N) * D);
    const unsigned herr = splitk_attn_emu<Row>(q.data(), kv, plan, p0, kS, bounds.data(),
                                               h_split.data(), h_counts.data());
    require(herr == ok, "host splitk attention");
    const unsigned hmerr = splitk_merge_emu(h_split.data(), kS, h_counts.data(),
                                            h_merged.data(), h_out.data());
    require(hmerr == ok, "host splitk merge");
    require(splitk_ref_fp32<Row>(q.data(), kv, plan, p0, h_ref32.data()) == ok, "host fp32 ref");
    require(splitk_ref_fp64<Row>(q.data(), kv, plan, p0, h_ref64.data()) == ok, "host fp64 ref");
    const uint64_t host_states = fnv64(h_split.data(), h_split.size() * sizeof(State));
    const uint64_t host_merged = fnv64(h_merged.data(), h_merged.size() * sizeof(State));
    const uint64_t host_out = fnv64(h_out.data(), h_out.size() * sizeof(float));
    const uint64_t host_counts = fnv64(h_counts.data(), h_counts.size() * sizeof(int));
    const SplitKPin* pin = splitk_pin(format, u);
    require(pin != nullptr && pin->states == host_states && pin->merged == host_merged &&
            pin->out == host_out && pin->counts == host_counts, "host Split-K FNV pins");
    const double host_max32 = max_abs_f32(h_out, h_ref32);
    const double host_max64 = max_abs_f32(h_out, h_ref64);
    require(host_max32 <= 2.0e-5 && host_max64 <= 2.0e-5, "host splitk tolerance");

    // Host CP3 regroup reference (7/7/6 splits -> 3 rank summaries).
    std::vector<State> h_ranks(size_t(3) * N);
    for (int r = 0; r < 3; ++r) {
        require(splitk_merge_emu(h_split.data() + size_t(kMergeCuts[r]) * N,
                                 kMergeCuts[r + 1] - kMergeCuts[r], nullptr,
                                 h_ranks.data() + r * N, nullptr) == ok, "host rank fold");
    }
    require(cp3_merge_emu(h_ranks.data(), h_cp3_merged.data(), h_cp3_out.data()) == ok,
            "host CP3 merge");

    // Legacy host reference (M4 and M1 outputs are byte-identical).
    std::vector<State> leg_states(N);
    std::vector<float> leg_out(N * D);
    require(dsa_m4_fused_emu<Row>(q.data(), kv, plan, p0, leg_states.data(), leg_out.data()) == ok,
            "host legacy M4");

    // Device buffers.
    Buffer<Row> kv_d(kv);
    Buffer<float> q_d(q);
    Buffer<Entry> plan_d(plan), singles_d(singles);
    Buffer<int> bounds_d(bounds);
    Buffer<State> split_d(size_t(kS) * N), merged_d(N);
    Buffer<int> counts_d(kS * M);
    Buffer<float> out_d(N * D);
    Buffer<State> ranks_d(h_ranks);
    Buffer<unsigned> error_d(1);
    error_d.poison(0);

    // Memory cap accounting: all device buffers above + live host vectors.
    const size_t dev_bytes = flush.bytes + kv_d.bytes + q_d.bytes + plan_d.bytes +
        singles_d.bytes + bounds_d.bytes + split_d.bytes + merged_d.bytes + counts_d.bytes +
        out_d.bytes + ranks_d.bytes + error_d.bytes;
    const size_t host_bytes = kv.size() * sizeof(Row) + q.size() * sizeof(float) +
        plan.size() * sizeof(Entry) + singles.size() * sizeof(Entry) +
        h_split.size() * sizeof(State) + h_counts.size() * sizeof(int) +
        h_merged.size() * sizeof(State) + h_cp3_merged.size() * sizeof(State) +
        h_out.size() * sizeof(float) + h_cp3_out.size() * sizeof(float) +
        h_ref32.size() * sizeof(float) + h_ref64.size() * sizeof(double) +
        h_ranks.size() * sizeof(State) + leg_states.size() * sizeof(State) +
        leg_out.size() * sizeof(float) + bounds.size() * sizeof(int) +
        size_t(kS + 1) * N * sizeof(State) + size_t(kS + 1) * M * sizeof(int) +
        size_t(kS + 2) * sizeof(int) +
        // negative-control scratch: bad Plan copy, qnan vector, two bounds vectors
        2 * plan.size() * sizeof(Entry) + q.size() * sizeof(float) +
        2 * size_t(kS + 2) * sizeof(int) + 1024;
    const double peak_mib = double(dev_bytes + host_bytes) / (1024.0 * 1024.0);
    require(peak_mib < 150.0, "peak host+GPU memory < 150 MiB");

    auto clear_error = [&] { error_d.poison(0); };
    auto read_error = [&] {
        unsigned f = 0;
        HIP(hipMemcpy(&f, error_d.ptr, sizeof f, hipMemcpyDeviceToHost));
        return f;
    };

    // Legacy GPU parity: M4 single CTA and M1x4 must match the legacy host ref bytes.
    {
        merged_d.poison(0x5a);
        out_d.poison(0x5a);
        clear_error();
        legacy::dsa_m4_fused_kernel<Row><<<1, legacy::threads<M> >>>(
            q_d.ptr, kv_d.ptr, rows, plan_d.ptr, u, p0,
            merged_d.ptr, out_d.ptr, error_d.ptr);
        HIP(hipGetLastError());
        require(read_error() == 0u, "legacy M4 error");
        const uint64_t s = verify_exact(merged_d, leg_states, "legacy M4 state");
        const uint64_t o = verify_exact(out_d, leg_out, "legacy M4 out");
        merged_d.poison(0x5a);
        out_d.poison(0x5a);
        clear_error();
        for (int t = 0; t < M; ++t) {
            legacy::dsa_m1_kernel<Row><<<1, legacy::threads<1> >>>(
                q_d.ptr + t * H * D, kv_d.ptr, rows, singles_d.ptr + t * K, K, p0 + t,
                merged_d.ptr + t * H, out_d.ptr + t * H * D, error_d.ptr);
            HIP(hipGetLastError());
        }
        require(read_error() == 0u, "legacy M1x4 error");
        require(verify_exact(merged_d, leg_states, "legacy M1 state") == s, "legacy state hash");
        require(verify_exact(out_d, leg_out, "legacy M1 out") == o, "legacy out hash");
        std::printf("%s U=%d legacy_state=%016llx legacy_out=%016llx\n",
                    format, u, (unsigned long long)s, (unsigned long long)o);
    }

    // New Split-K parity gate: poisoned buffers must match host bytes exactly.
    auto launch_attn = [&] {
        dsa_m4_splitk_attn_kernel<Row><<<dim3(kHeadGroups, kS), kThreads>>>(
            q_d.ptr, kv_d.ptr, rows, plan_d.ptr, u, p0, bounds_d.ptr, kS,
            split_d.ptr, counts_d.ptr, error_d.ptr);
        HIP(hipGetLastError());
    };
    auto launch_merge = [&] {
        dsa_m4_splitk_merge_kernel<<<N, kMergeThreads>>>(
            split_d.ptr, kS, counts_d.ptr, merged_d.ptr, out_d.ptr, error_d.ptr);
        HIP(hipGetLastError());
    };
    split_d.poison(0x5a);
    counts_d.poison(0x5a);
    merged_d.poison(0x5a);
    out_d.poison(0x5a);
    clear_error();
    launch_attn();
    HIP(hipDeviceSynchronize());
    require(read_error() == 0u, "GPU splitk attention error");
    const uint64_t gpu_states = verify_exact(split_d, h_split, "GPU split states");
    {
        const auto got_counts = counts_d.to_host();
        require(std::memcmp(got_counts.data(), h_counts.data(), h_counts.size() * sizeof(int)) == 0,
                "GPU split counts");
    }
    require(gpu_states == pin->states, "GPU split states pin");
    clear_error();
    launch_merge();
    HIP(hipDeviceSynchronize());
    require(read_error() == 0u, "GPU splitk merge error");
    const auto gpu_merge_host = merged_d.to_host();
    const auto gpu_out_host = out_d.to_host();
    require(std::memcmp(gpu_merge_host.data(), h_merged.data(), h_merged.size() * sizeof(State)) == 0,
            "GPU merged state parity");
    require(std::memcmp(gpu_out_host.data(), h_out.data(), h_out.size() * sizeof(float)) == 0,
            "GPU normalized output parity");
    const uint64_t gpu_merged = fnv64(gpu_merge_host.data(), gpu_merge_host.size() * sizeof(State));
    const uint64_t gpu_out = fnv64(gpu_out_host.data(), gpu_out_host.size() * sizeof(float));
    const double gpu_max32 = max_abs_f32(gpu_out_host, h_ref32);
    const double gpu_max64 = max_abs_f32(gpu_out_host, h_ref64);
    require(gpu_max32 <= 2.0e-5 && gpu_max64 <= 2.0e-5, "GPU splitk tolerance vs fp32/fp64");
    require(gpu_merged == pin->merged && gpu_out == pin->out, "GPU splitk pins");

    // Determinism across runs (zero atomics affect outputs).
    split_d.poison(0x5a);
    counts_d.poison(0x5a);
    clear_error();
    launch_attn();
    HIP(hipDeviceSynchronize());
    require(read_error() == 0u, "GPU splitk repeat attn");
    require(verify_exact(split_d, h_split, "GPU split repeat states") == gpu_states,
            "GPU split determinism states");
    merged_d.poison(0x5a);
    out_d.poison(0x5a);
    clear_error();
    launch_merge();
    HIP(hipDeviceSynchronize());
    require(read_error() == 0u, "GPU splitk repeat merge");
    require(verify_exact(merged_d, h_merged, "GPU merge repeat state") == gpu_merged &&
            verify_exact(out_d, h_out, "GPU out repeat") == gpu_out, "GPU merge determinism");

    // CP3 merge kernel parity and regrouping tolerance.
    clear_error();
    merged_d.poison(0x5a);
    out_d.poison(0x5a);
    dsa_cp3_merge_kernel<<<N, kMergeThreads>>>(
        ranks_d.ptr, merged_d.ptr, out_d.ptr, error_d.ptr);
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    require(read_error() == 0u, "GPU CP3 error");
    const uint64_t cp3_state = verify_exact(merged_d, h_cp3_merged, "GPU CP3 merged");
    const uint64_t cp3_out_hash = verify_exact(out_d, h_cp3_out, "GPU CP3 out");
    const double cp3_vs_full = max_abs_f32(h_cp3_out, h_out);
    require(cp3_vs_full <= 2.0e-5, "GPU CP3 regroup tolerance");

    std::printf("%s U=%d S=%d parity=PASS peak_mib=%.2f states=%016llx merged=%016llx "
                "out=%016llx counts=%016llx cp3_state=%016llx cp3_out=%016llx "
                "max32=%.3e max64=%.3e cp3_vs_full=%.3e deterministic=1\n",
                format, u, kS, peak_mib, (unsigned long long)gpu_states,
                (unsigned long long)gpu_merged, (unsigned long long)gpu_out,
                (unsigned long long)host_counts, (unsigned long long)cp3_state,
                (unsigned long long)cp3_out_hash, gpu_max32, gpu_max64, cp3_vs_full);

    // Timing: 4 warmup pairs + 12 measured pairs, forward/reverse AB/BA order,
    // 64 MiB flush + hipDeviceSynchronize before every launch.
    hipEvent_t start, stop;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    using Clock = std::chrono::steady_clock;
    auto timed = [&](auto&& launch, Samples& samples, bool record, const char* label) {
        flush_cache<<<kFlushWords / 256, 256>>>(flush.ptr);
        HIP(hipGetLastError());
        HIP(hipDeviceSynchronize());
        clear_error();
        const auto before = Clock::now();
        HIP(hipEventRecord(start));
        launch();
        HIP(hipGetLastError());
        HIP(hipEventRecord(stop));
        HIP(hipEventSynchronize(stop));
        const auto after = Clock::now();
        require(read_error() == 0u, label);
        if (record) {
            float ms = 0;
            HIP(hipEventElapsedTime(&ms, start, stop));
            samples.event.push_back(ms * 1000.0);
            samples.wall.push_back(std::chrono::duration<double, std::micro>(after - before).count());
        }
    };
    auto launch_m1 = [&] {
        for (int t = 0; t < M; ++t) {
            legacy::dsa_m1_kernel<Row><<<1, legacy::threads<1> >>>(
                q_d.ptr + t * H * D, kv_d.ptr, rows, singles_d.ptr + t * K, K, p0 + t,
                merged_d.ptr + t * H, out_d.ptr + t * H * D, error_d.ptr);
            HIP(hipGetLastError());
        }
    };
    auto launch_m4 = [&] {
        legacy::dsa_m4_fused_kernel<Row><<<1, legacy::threads<M> >>>(
            q_d.ptr, kv_d.ptr, rows, plan_d.ptr, u, p0,
            merged_d.ptr, out_d.ptr, error_d.ptr);
        HIP(hipGetLastError());
    };
    auto launch_cp3 = [&] {
        dsa_cp3_merge_kernel<<<N, kMergeThreads>>>(
            ranks_d.ptr, merged_d.ptr, out_d.ptr, error_d.ptr);
        HIP(hipGetLastError());
    };
    Samples s_m1, s_m4, s_attn, s_merge, s_cp3;
    for (int pair = -4; pair < 12; ++pair) {
        const bool rec = pair >= 0;
        if ((pair & 1) == 0) {
            timed(launch_m1, s_m1, rec, "M1x4");
            timed(launch_m4, s_m4, rec, "M4");
            timed(launch_attn, s_attn, rec, "splitk_attn");
            timed(launch_merge, s_merge, rec, "splitk_merge");
            timed(launch_cp3, s_cp3, rec, "CP3_merge");
        } else {
            timed(launch_cp3, s_cp3, rec, "CP3_merge");
            timed(launch_merge, s_merge, rec, "splitk_merge");
            timed(launch_attn, s_attn, rec, "splitk_attn");
            timed(launch_m4, s_m4, rec, "M4");
            timed(launch_m1, s_m1, rec, "M1x4");
        }
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    const double m1_e = s_m1.event_median(), m1_w = s_m1.wall_median();
    const double m4_e = s_m4.event_median(), m4_w = s_m4.wall_median();
    const double at_e = s_attn.event_median(), at_w = s_attn.wall_median();
    const double mg_e = s_merge.event_median(), mg_w = s_merge.wall_median();
    const double cp_e = s_cp3.event_median(), cp_w = s_cp3.wall_median();
    const double tot_e = at_e + mg_e, tot_w = at_w + mg_w;
    std::printf("%s U=%d S=%d M1x4_event_us=%.3f M1x4_wall_us=%.3f M4_event_us=%.3f "
                "M4_wall_us=%.3f splitk_attn_event_us=%.3f splitk_attn_wall_us=%.3f "
                "splitk_merge_event_us=%.3f splitk_merge_wall_us=%.3f "
                "splitk_total_event_us=%.3f splitk_total_wall_us=%.3f "
                "CP3_merge_event_us=%.3f CP3_merge_wall_us=%.3f "
                "speedup_vs_M4=%.2fx speedup_vs_M1=%.2fx\n",
                format, u, kS, m1_e, m1_w, m4_e, m4_w, at_e, at_w, mg_e, mg_w,
                tot_e, tot_w, cp_e, cp_w, m4_e / tot_e, m1_e / tot_e);

    if (u == 2048)
        run_negative_controls(format, kv, q, plan, bounds, h_merged, h_out,
                              kv_d, q_d, plan_d, bounds_d, split_d, counts_d,
                              merged_d, out_d, error_d);
}

} // namespace

int main() {
    int device = 0;
    hipDeviceProp_t props{};
    HIP(hipGetDevice(&device));
    HIP(hipGetDeviceProperties(&props, device));
    std::string_view arch(props.gcnArchName);
    require(arch.substr(0, arch.find(':')) == "gfx1151" && props.warpSize == 32 &&
            props.maxThreadsPerBlock >= kThreads, "requires gfx1151 wave32 with 1024 threads per CTA");
    Buffer<unsigned> flush(kFlushWords);
    flush.poison(0);
    benchmark<F16>("F16", 2048, flush);
    benchmark<FP8<D>>("FP8-row", 2048, flush);
    benchmark<F16>("F16", 2970, flush);
    benchmark<FP8<D>>("FP8-row", 2970, flush);
    benchmark<F16>("F16", 5120, flush);
    benchmark<FP8<D>>("FP8-row", 5120, flush);
    benchmark<F16>("F16", 8192, flush);
    benchmark<FP8<D>>("FP8-row", 8192, flush);
    return 0;
}
