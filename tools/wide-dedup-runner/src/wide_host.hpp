#pragma once

// HALO-46 host-side core for the standalone gfx1151 wide-dedup parity and
// benchmark runner. Pure standard C++20 (no HIP headers) so it compiles with
// g++ for host fixtures/tests and with hipcc for the device runner.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace halo46 {

constexpr const char* kSchema = "halo46-wide-dedup-parity-bench-v1";
constexpr const char* kCheckerVersion = "halo46-checker-1.0.0";
constexpr const char* kRunnerVersion = "1.0.0";

constexpr uint32_t kTopK = 6;
constexpr uint32_t kMaxWideRows = 576;
constexpr uint32_t kMaxWideExperts = 384;
constexpr uint32_t kSlabJobs = 64;
constexpr uint32_t kMaxWideSlabs = 438;
constexpr uint32_t kWideScheduleBytes = 21200;
constexpr uint32_t kGroupBytes = 68;
constexpr uint32_t kMaxDecodeDedupRows = 64;

struct Geometry {
    std::string name;
    uint32_t k = 0;
    uint32_t hidden = 0;
    uint32_t experts = 0;
    uint32_t topk = kTopK;
    uint32_t kblocks() const { return k / 32; }
    uint32_t hblocks() const { return hidden / 32; }
};
Geometry make_geometry(const std::string& name);
const std::vector<uint32_t>& required_m_values();
const std::vector<std::string>& routing_modes();
const std::vector<std::string>& format_names();

// ---- Pinned source identification (verbatim copies in pinned/) ----
struct PinnedSource {
    const char* rel_path;
    const char* sha256;
};
const std::vector<PinnedSource>& pinned_sources();
constexpr const char* kHalo28ReferenceSoSha256 =
    "14e67aa54d417c39b9ccc755bd3f3a4aae5d63c6232d6507029899cc753009e6";

// ---- SHA-256 ----
std::string sha256_hex(const uint8_t* data, size_t len);
std::string sha256_hex(const std::string& s);
bool sha256_file(const std::string& path, std::string& out_hex, std::string& err);

// ---- Deterministic PRNG / hash primitives (oracle-compatible) ----
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64();
    uint32_t next_u32();
};
uint32_t mix32(uint32_t x);
uint32_t hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d);
float unit(uint32_t h);

// ---- Formatting ----
std::string hex32(uint32_t v);
std::string hex16(uint16_t v);
std::string fmt_double(double v);

// ---- Strict JSON ----
struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    bool is_integer = false;
    uint64_t uint_val = 0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::string> obj_keys;
    std::vector<JsonValue> obj_values;

    size_t obj_size() const { return obj_keys.size(); }
    bool obj_empty() const { return obj_keys.empty(); }

    static JsonValue make_null();
    static JsonValue make_bool(bool v);
    static JsonValue make_number(double v);
    static JsonValue make_int(int64_t v);
    static JsonValue make_uint(uint64_t v);
    static JsonValue make_string(const std::string& s);
    static JsonValue make_array();
    static JsonValue make_object();

    JsonValue& set(const std::string& key, JsonValue value);
    JsonValue* find_mut(const std::string& key);
    const JsonValue* get(const std::string& key) const;
    JsonValue& push(JsonValue value);
};
JsonValue parse_json(const std::string& text, std::string& err);
std::string dump_json(const JsonValue& v, int indent = 2);
std::string json_escape(const std::string& s);

// ---- Router model (router.hpp route_row<false> + grouped.hpp route_weight) ----
struct RouteRow {
    bool ok = true;
    std::array<uint32_t, kTopK> ids{};
    std::array<float, kTopK> routes{};
    std::array<float, kTopK> raw{};
};
RouteRow route_row_model(const float* logits, const float* bias, uint32_t experts);
uint32_t expert_order_model(const uint32_t* ids, uint32_t experts, uint32_t topk = kTopK);

struct RouterFixture {
    bool ok = false;
    uint32_t m = 0;
    uint32_t experts = 0;
    std::vector<float> logits; // [m, experts]
    std::vector<float> bias;   // [experts]
    std::vector<uint32_t> ids; // [m, 6]
    std::vector<float> routes; // [m, 6]
    std::vector<float> raw;    // [m, 6]
    std::vector<uint32_t> order; // [m]
};
RouterFixture make_router_fixture(const Geometry& g, uint32_t m, const std::string& routing);
std::vector<uint16_t> make_input_rows(const Geometry& g, uint32_t m);

// ---- Deterministic weight fixtures (oracle RawWeights/U2Weights formulas) ----
struct U2Exception {
    uint32_t mask = 0;
    uint32_t base = 0;
};
struct HostWeights {
    Geometry g;
    bool with_u2 = false;
    // [mat][expert], expert == experts is the shared FP8 matrix.
    std::vector<std::vector<uint8_t>> data[3];
    std::vector<std::vector<uint8_t>> scales[3];
    // U2 routed scale structures [mat][expert < experts].
    std::vector<std::vector<uint32_t>> u2_codes[3];
    std::vector<std::vector<uint32_t>> u2_pages[3];
    std::vector<std::vector<U2Exception>> u2_exceptions[3];
    std::vector<std::vector<uint8_t>> u2_values[3];
    std::vector<uint32_t> u2_lut;
};
HostWeights make_host_weights(const Geometry& g, bool with_u2);
uint64_t weight_bytes_routed(const Geometry& g, uint32_t mat, bool u2);
uint64_t weight_bytes_shared(const Geometry& g, uint32_t mat);
uint64_t host_weights_total_bytes(const HostWeights& w);

// ---- Grouped CSR (host-built, deterministic ascending flat job index) ----
struct Csr {
    std::vector<uint32_t> counts;  // [experts]
    std::vector<uint32_t> offsets; // [experts + 1]
    std::vector<uint32_t> jobs;    // [m * 6]
};
Csr make_csr(const Geometry& g, uint32_t m, const std::vector<uint32_t>& ids);
bool check_csr(const Csr& c, const Geometry& g, uint32_t m, const std::vector<uint32_t>& ids);

// ---- Wide schedule parse + invariant validation ----
struct WideSlab {
    uint32_t id = 0;
    uint16_t begin = 0;
    uint16_t count = 0;
};
struct WideSchedule {
    uint32_t count = 0;
    uint32_t jobs_total = 0;
    uint32_t long_count = 0;
    uint32_t reserved = 0;
    std::vector<uint32_t> order;
    std::vector<uint32_t> counts;
    std::vector<uint32_t> jobs;
    std::vector<WideSlab> slabs;
};
WideSchedule parse_wide_schedule(const uint8_t* bytes, size_t len, const Geometry& g, uint32_t m);
struct ScheduleCheck {
    bool ok = false;
    std::string error;
    std::vector<uint32_t> expert_counts;
    uint32_t slab_count = 0;
    uint32_t expected_slab_count = 0;
    uint32_t max_slab_count = 0;
    uint32_t min_slab_count = 0;
    uint32_t max_expert_slabs = 0;
    bool jobs_total_ok = false;
    bool order_ok = false;
    bool counts_ok = false;
    bool jobs_cover_ok = false;
    bool jobs_ascending_ok = false;
    bool slabs_cover_ok = false;
    bool slabs_le_64_ok = false;
    bool slab_count_le_438_ok = false;
    bool no_dummy_rows_ok = false;
    bool live_rows_ok = false;
};
ScheduleCheck validate_wide_schedule(const WideSchedule& s, const Geometry& g, uint32_t m,
                                     const std::vector<uint32_t>& ids);

// ---- Bitwise comparison ----
struct BitCompare {
    uint64_t mismatch_total = 0;
    uint64_t elements = 0;
    int64_t first_index = -1;
    uint32_t first_xor = 0;
    int first_bit = -1;
    uint32_t first_row = UINT32_MAX;
    uint32_t first_col = UINT32_MAX;
    std::string first_detail;
};
int lowest_set_bit(uint32_t v);
BitCompare compare_f32_rows(const float* a, const float* b, uint32_t rows, uint32_t cols);
BitCompare compare_f32_vectors(const std::vector<float>& a, const std::vector<float>& b);
BitCompare compare_u16_vectors(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b);
BitCompare compare_bytes(const uint8_t* a, const uint8_t* b, size_t n);
// Wide/dedup partials share the canonical layout: rows 0..m-1 shared,
// rows m + flat (flat = row*6 + slot) routed. Compose them in ascending
// expert ID order (order[r] packed 3-bit slots) + shared last and compare
// against the m=1 reference FP32 output bits.
BitCompare compose_partials_check(const uint16_t* partial, const uint32_t* order,
                                  const float* y_ref, uint32_t m, uint32_t k);
// Reference m=1 mid/input groups live per row in persistent_fast groups:
// input at [0, kblocks), mid at [kblocks + slot*hblocks, ...), slot 0..5
// routed (slot index = ids[r*6+slot]) and slot 6 shared.
BitCompare compare_mid_vs_ref(const uint8_t* wide_mid, const std::vector<std::vector<uint8_t>>& ref_groups,
                              const Geometry& g, uint32_t m);
BitCompare compare_input_vs_ref(const uint8_t* wide_input,
                                const std::vector<std::vector<uint8_t>>& ref_groups, const Geometry& g,
                                uint32_t m);

// ---- Statistics ----
struct Stats {
    size_t n = 0;
    double median = 0.0;
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double stdev = 0.0;
    double mad = 0.0;
    double ci95_lo = 0.0;
    double ci95_hi = 0.0;
};
Stats compute_stats(const std::vector<double>& values,
                    uint64_t bootstrap_seed = 0x48414c4f32364253ull,
                    uint32_t bootstrap_resamples = 10000);
bool paired_ratios(const std::vector<double>& num, const std::vector<double>& den,
                   std::vector<double>& out);

// ---- Counterbalanced interleaved round schedule (N paths) ----
struct RoundPlan {
    uint32_t round = 0;
    std::vector<uint32_t> order;
};
std::vector<RoundPlan> make_round_schedule(uint32_t rounds, uint32_t path_count, std::string& err);
struct ScheduleBalance {
    uint32_t samples_per_path = 0;
    uint32_t path_count = 0;
    std::vector<std::vector<uint32_t>> position_counts;   // [path][position]
    std::vector<std::vector<uint32_t>> pair_order_counts; // [a][b] = rounds a before b
    uint32_t max_position_imbalance = 0;
    uint32_t max_pair_imbalance = 0;
};
ScheduleBalance balance_schedule(const std::vector<RoundPlan>& schedule, uint32_t path_count);

// ---- Bandwidth model ----
struct BandwidthModel {
    uint64_t weights_bytes = 0;
    uint64_t x_bytes = 0;
    uint64_t y_bytes = 0;
    uint64_t total_bytes = 0;
};
BandwidthModel bandwidth_model(const Geometry& g, uint32_t m, const std::string& path,
                               const std::vector<uint32_t>& expert_counts,
                               const std::vector<uint32_t>& ids, bool u2);
double gbps_from_bytes(uint64_t bytes, double ms);

// ---- Memory budget ----
struct MemoryBudget {
    uint64_t host_weights_bytes = 0;
    uint64_t device_weights_bytes = 0;
    uint64_t wide_scratch_bytes = 0;
    uint64_t dedup_scratch_bytes = 0;
    uint64_t m1_groups_bytes = 0;
    uint64_t grouped_scratch_bytes = 0;
    uint64_t outputs_bytes = 0;
    uint64_t misc_bytes = 0;
    uint64_t hip_overhead_bytes = 0;
    uint64_t total_peak_bytes = 0;
};
MemoryBudget compute_memory_budget(const Geometry& g, uint32_t max_m, bool with_u2);
uint64_t wide_scratch_formula(uint32_t m, uint32_t k, uint32_t hidden, uint32_t experts, uint32_t topk);
uint64_t grouped_scratch_formula(uint32_t m, uint32_t k, uint32_t hidden, uint32_t experts);
uint32_t expert_rows_for_grouped(uint32_t m, uint32_t experts);

// ---- Status / exit-code contract ----
enum class OverallStatus { MeasuredSuccess, NotRun, Incomplete, ParityFail, HipError };
struct StatusFlags {
    bool dry_run = false;
    bool wrong_arch_or_usage = false;
    bool hip_error = false;
    bool parity_fail = false;
    bool incomplete = false;
    bool verify_only = false;
    bool bench_expected = true;
    bool timings_ok = true;
};
OverallStatus decide_overall(const StatusFlags& f);
const char* status_name(OverallStatus s);
int exit_code_for(OverallStatus s);

} // namespace halo46
