// Offline lifecycle checks for per-sequence NemoChonk recurrent state.
// Interpose HIP storage with host allocations so wipe/fence/free ordering and
// failure handling can be checked without opening a device.
#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace hmrt;

namespace {

int g_fail = 0;

void check(bool ok, const char *name, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, name);
        ++g_fail;
    }
}
#define CHECK(x) check((x), #x, __LINE__)

constexpr size_t kConvBytes =
    size_t(nemo::kRecLayers) * 3 * size_t(nemo::kConvCh) * sizeof(float);
constexpr size_t kStateBytes =
    size_t(nemo::kRecLayers) * size_t(nemo::kGdpH) * size_t(nemo::kGdpD) *
    size_t(nemo::kGdpD) * sizeof(float);
constexpr uint64_t kTestMemoryBudget = uint64_t(1) << 50;

struct Allocation {
    std::vector<uint8_t> bytes;
    bool freed = false;
    bool pending = false;
    explicit Allocation(size_t n) : bytes(n, 0xa5) {}
};

std::vector<std::unique_ptr<Allocation>> allocations;
int mock_stream;
unsigned malloc_calls;
unsigned memset_calls;
unsigned fence_calls;
unsigned fence_failures;
unsigned free_calls;
unsigned stream_destroys;
int reject_malloc_call;
void *reject_memset_ptr;
size_t reject_memset_size;
unsigned reject_fence;
void *reject_free_ptr;
hipError_t query_result = hipSuccess;
unsigned double_frees;
unsigned pending_frees;
unsigned unwiped_frees;
unsigned bad_frees;

void clear_pending() {
    for (auto &a : allocations) a->pending = false;
}

bool has_pending() {
    return std::any_of(allocations.begin(), allocations.end(),
                       [](const auto &a) { return a->pending; });
}

void reset_mock() {
    allocations.clear();
    malloc_calls = memset_calls = fence_calls = free_calls = 0;
    fence_failures = 0;
    stream_destroys = 0;
    reject_malloc_call = 0;
    reject_memset_ptr = nullptr;
    reject_memset_size = 0;
    reject_fence = 0;
    reject_free_ptr = nullptr;
    query_result = hipSuccess;
    double_frees = pending_frees = unwiped_frees = bad_frees = 0;
}

Allocation *find_allocation(void *ptr) {
    for (auto &a : allocations)
        if (a->bytes.data() == ptr) return a.get();
    return nullptr;
}

} // namespace

extern "C" hipError_t hipMalloc(void **out, size_t bytes) {
    if (++malloc_calls == unsigned(reject_malloc_call)) return hipErrorOutOfMemory;
    if (!out || !bytes) return hipErrorInvalidValue;
    auto a = std::make_unique<Allocation>(bytes);
    *out = a->bytes.data();
    allocations.push_back(std::move(a));
    return hipSuccess;
}

extern "C" hipError_t hipHostMalloc(void **out, size_t n, unsigned flags) {
    if (n == sizeof(NemoHost)) CHECK(flags == hipHostMallocDefault);
#if HM_NEMO_NANO
    else CHECK(n == (4ull << 20) && flags == (hipHostMallocMapped | hipHostMallocCoherent));
#else
    else CHECK(n == (72ull << 20) && flags == (hipHostMallocMapped | hipHostMallocCoherent));
#endif
    return hipMalloc(out, n);
}

extern "C" hipError_t hipFree(void *ptr) {
    auto *a = find_allocation(ptr);
    if (!a) {
        ++bad_frees;
        return hipErrorInvalidValue;
    }
    if (a->freed) {
        ++double_frees;
        return hipErrorInvalidValue;
    }
    if (a->pending) {
        ++pending_frees;
        return hipErrorInvalidValue;
    }
    if (std::any_of(a->bytes.begin(), a->bytes.end(), [](uint8_t b) { return b != 0; }))
        ++unwiped_frees;
    if (ptr == reject_free_ptr) return hipErrorInvalidValue;
    a->freed = true;
    ++free_calls;
    return hipSuccess;
}

extern "C" hipError_t hipMemsetAsync(void *ptr, int value, size_t n, hipStream_t stream) {
    if (stream != reinterpret_cast<hipStream_t>(&mock_stream)) return hipErrorInvalidValue;
    ++memset_calls;
    if ((reject_memset_ptr && ptr == reject_memset_ptr) || (reject_memset_size && n == reject_memset_size))
        return hipErrorInvalidValue;
    if (ptr && n) std::memset(ptr, value, n);
    if (auto *a = find_allocation(ptr)) a->pending = true;
    return hipSuccess;
}

extern "C" hipError_t hipStreamSynchronize(hipStream_t stream) {
    if (stream != reinterpret_cast<hipStream_t>(&mock_stream)) return hipErrorInvalidValue;
    ++fence_calls;
    if (fence_calls == reject_fence) {
        ++fence_failures;
        return hipErrorInvalidValue;
    }
    clear_pending();
    return hipSuccess;
}

extern "C" hipError_t hipStreamQuery(hipStream_t stream) {
    if (stream != reinterpret_cast<hipStream_t>(&mock_stream)) return hipErrorInvalidValue;
    return query_result;
}

extern "C" hipError_t hipStreamDestroy(hipStream_t stream) {
    if (stream != reinterpret_cast<hipStream_t>(&mock_stream)) return hipErrorInvalidValue;
    ++stream_destroys;
    return hipSuccess;
}

extern "C" hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
extern "C" hipError_t hipGraphExecDestroy(hipGraphExec_t) { return hipSuccess; }
extern "C" hipError_t hipHostFree(void *p) { return hipFree(p); }
extern "C" hipError_t hipHostUnregister(void *) { return hipSuccess; }
extern "C" const char *hipGetErrorString(hipError_t) { return "mock HIP error"; }
extern "C" hipError_t hipMemcpyAsync(void *, const void *, size_t, hipMemcpyKind,
                                     hipStream_t) {
    return hipSuccess;
}
extern "C" hipError_t hipMemcpy2DAsync(void *, size_t, const void *, size_t, size_t, size_t,
                                       hipMemcpyKind, hipStream_t) {
    return hipSuccess;
}

namespace {

void setup_engine(Engine &e, bool nemo_model = true) {
    e.stream = &mock_stream;
    e.load_done = true;
    e.fabric_ready = true;
    e.memory_budget_bytes = kTestMemoryBudget;
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    if (nemo_model) e.w.nemo = std::make_unique<NemoModel>();
}

SeqState *add_sequence(Engine &e, uint32_t seq_id, int slot) {
    auto *s = new SeqState();
    s->seq_id = seq_id;
    s->slot = slot;
    s->pages.assign(kPageTableStride, UINT32_MAX);
    CHECK(nemo_seq_init(e, *s) == HM_ENGINE_OK);
    e.seqs.emplace(seq_id, s);
    if (e.slot_seq.size() <= size_t(slot)) e.slot_seq.resize(size_t(slot) + 1, nullptr);
    e.slot_seq[size_t(slot)] = s;
    return s;
}

void fill_recurrent_state(SeqState &s) {
    CHECK(s.nemo && s.nemo->conv && s.nemo->state);
    std::memset(s.nemo->conv, 0x5a, kConvBytes);
    std::memset(s.nemo->state, 0x5a, kStateBytes);
    clear_pending();
}

void mark_host_state(Engine &e, SeqState &s) {
    s.pages.assign(kPageTableStride, UINT32_MAX);
    s.pages[0] = 3;
    e.kv_page_refcount.assign(4, 0);
    e.kv_page_refcount[3] = 1;
    s.pending_utf8 = "host-secret-token";
    s.history.tokens.assign(4, 0x12345678u);
    s.history.end = 4;
    s.pending_q_probs.assign(3, 1.25);
    s.images.emplace_back();
    s.images.back().bytes = {9, 8, 7};
}

bool allocations_freed_and_zero() {
    return std::all_of(allocations.begin(), allocations.end(), [](const auto &a) {
        return a->freed &&
               std::all_of(a->bytes.begin(), a->bytes.end(), [](uint8_t b) { return b == 0; });
    });
}

// Successful sequence reset must wipe both recurrent state buffers on the
// engine stream, fence that stream, and only then free them; host sequence
// fields and KV page ownership are released in the same reset.
void test_reset_release_checked() {
    reset_mock();
    Engine e;
    setup_engine(e, false);
    SeqState *s = add_sequence(e, 11, 0);
    CHECK(allocations.size() == 2);
    CHECK(malloc_calls == 2);
    CHECK(allocations[0]->bytes.size() == kConvBytes);
    CHECK(allocations[1]->bytes.size() == kStateBytes);
    CHECK(fence_calls == 0);
    fill_recurrent_state(*s);
    mark_host_state(e, *s);
    seq_reset(e, *s);
    CHECK(fence_calls >= 1);
    CHECK(pending_frees == 0);
    CHECK(unwiped_frees == 0);
    CHECK(bad_frees == 0);
    CHECK(double_frees == 0);
    CHECK(free_calls == 2);
    CHECK(allocations_freed_and_zero());
    CHECK(e.seqs.empty());
    CHECK(e.slot_seq[0] == nullptr);
    CHECK(e.kv_free_pages.size() == 1 && e.kv_free_pages[0] == 3);
    allocations.clear();
}

// A failed wipe must fail closed: both wipes are attempted, the stream is
// fenced, neither buffer is freed, and the sequence stays owned until retry.
void test_reset_failure_retains() {
    reset_mock();
    Engine e;
    setup_engine(e, false);
    SeqState *s = add_sequence(e, 12, 0);
    fill_recurrent_state(*s);
    reject_memset_ptr = s->nemo->conv;
    memset_calls = fence_calls = 0;
    void *conv = s->nemo->conv;
    void *state = s->nemo->state;
    seq_reset(e, *s);
    CHECK(memset_calls >= 2);
    CHECK(fence_calls >= 1);
    CHECK(!has_pending());
    CHECK(pending_frees == 0);
    CHECK(unwiped_frees == 0);
    CHECK(bad_frees == 0);
    CHECK(double_frees == 0);
    CHECK(free_calls == 0);
    CHECK(allocations.size() == 2);
    CHECK(!allocations[0]->freed && !allocations[1]->freed);
    CHECK(e.seqs.contains(12) && e.seqs[12] == s);
    CHECK(e.slot_seq[0] == s);
    // Retry after clearing the injected failure must complete the release.
    reject_memset_ptr = nullptr;
    if (e.seqs.contains(12)) seq_reset(e, *s);
    CHECK(allocations_freed_and_zero());
    CHECK(e.seqs.empty());
    CHECK(e.slot_seq[0] == nullptr);
    (void)conv;
    (void)state;
    allocations.clear();
}

// Forward cancel (slot kind 3) must propagate a failed sequence reset and
// must not continue with or free the failed state.
void test_forward_cancel_failure() {
    reset_mock();
    Engine e;
    setup_engine(e, true);
    e.w.nemo->scratch_owner = std::make_unique<NemoScratch>();
    SeqState *s = add_sequence(e, 13, 0);
    fill_recurrent_state(*s);
    reject_memset_ptr = s->nemo->conv;
    StepPlan plan;
    SlotMeta sm{};
    sm.seq_id = 13;
    sm.kind = 3;
    plan.slots.push_back(sm);
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_HIP);
    CHECK(allocations.size() == 2);
    CHECK(!allocations[0]->freed && !allocations[1]->freed);
    CHECK(e.seqs.contains(13) && e.seqs[13] == s);
    // The failed owner must reject any later cancel without touching HIP.
    unsigned fences = fence_calls;
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_HIP);
    CHECK(fence_calls == fences);
    reject_memset_ptr = nullptr;
    if (e.seqs.contains(13)) seq_reset(e, *s);
    allocations.clear();
}

// A failed fence or free must also retain the un-freed buffers and keep the
// sequence owned until a retry can finish the checked release.
void test_reset_fence_and_free_failures() {
    reset_mock();
    Engine e;
    setup_engine(e, false);
    SeqState *s = add_sequence(e, 16, 0);
    fill_recurrent_state(*s);
    reject_fence = fence_calls + 1;
    seq_reset(e, *s);
    CHECK(fence_calls == 1);
    CHECK(has_pending());
    CHECK(fence_failures == 1);
    CHECK(free_calls == 0);
    CHECK(allocations.size() == 2);
    if (allocations.size() == 2)
        CHECK(!allocations[0]->freed && !allocations[1]->freed);
    CHECK(e.seqs.contains(16) && e.seqs[16] == s);
    reject_fence = 0;
    if (e.seqs.contains(16)) seq_reset(e, *s);
    CHECK(allocations_freed_and_zero());
    CHECK(e.seqs.empty());
    allocations.clear();

    reset_mock();
    Engine e2;
    setup_engine(e2, false);
    SeqState *s2 = add_sequence(e2, 17, 0);
    fill_recurrent_state(*s2);
    reject_free_ptr = s2->nemo->state;
    seq_reset(e2, *s2);
    CHECK(free_calls == 1);
    CHECK(allocations.size() == 2);
    if (allocations.size() == 2) {
        CHECK(allocations[0]->freed);
        CHECK(!allocations[1]->freed);
    }
    CHECK(unwiped_frees == 0);
    CHECK(pending_frees == 0);
    CHECK(e2.seqs.contains(17) && e2.seqs[17] == s2);
    reject_free_ptr = nullptr;
    if (e2.seqs.contains(17)) seq_reset(e2, *s2);
    CHECK(allocations_freed_and_zero());
    CHECK(e2.seqs.empty());
    allocations.clear();

    // Missing stream must fail closed without freeing or arming the buffers.
    reset_mock();
    Engine e3;
    setup_engine(e3, false);
    SeqState *s3 = add_sequence(e3, 19, 0);
    fill_recurrent_state(*s3);
    e3.stream = nullptr;
    seq_reset(e3, *s3);
    CHECK(free_calls == 0);
    CHECK(fence_calls == 0);
    CHECK(allocations.size() == 2);
    if (allocations.size() == 2)
        CHECK(!allocations[0]->freed && !allocations[1]->freed);
    CHECK(e3.seqs.contains(19) && e3.seqs[19] == s3);
    e3.stream = &mock_stream;
    if (e3.seqs.contains(19)) seq_reset(e3, *s3);
    CHECK(allocations_freed_and_zero());
    CHECK(e3.seqs.empty());
    allocations.clear();
}

// Sequence creation failure must propagate the actual HIP status and leave
// pending host inputs and slot ownership untouched.
void test_forward_init_failure() {
    reset_mock();
    Engine e;
    setup_engine(e, true);
    e.w.nemo->scratch_owner = std::make_unique<NemoScratch>();
    const uint32_t id = 14;
    e.pending_images[id].emplace_back().bytes = {1, 2, 3};
    e.pending_sp[id].seed = 0xabcdefull;
    reject_malloc_call = 1;
    StepPlan plan;
    SlotMeta sm{};
    sm.seq_id = id;
    sm.kind = 0;
    plan.slots.push_back(sm);
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_HIP);
    CHECK(e.seqs.empty());
    CHECK(allocations.empty());
    CHECK(e.pending_images.contains(id) && e.pending_images[id].size() == 1);
    if (e.pending_images.contains(id) && !e.pending_images[id].empty())
        CHECK(e.pending_images[id][0].bytes == std::vector<uint8_t>({1, 2, 3}));
    CHECK(e.pending_sp.contains(id) && e.pending_sp[id].seed == 0xabcdefull);

    // Second allocation failure: the first buffer was never touched by the
    // stream and is released synchronously.
    reset_mock();
    Engine e2;
    setup_engine(e2, true);
    e2.w.nemo->scratch_owner = std::make_unique<NemoScratch>();
    e2.pending_images[id].emplace_back().bytes = {4, 5};
    e2.pending_sp[id].seed = 0x1234ull;
    reject_malloc_call = 2;
    CHECK(nemo_forward_execute(e2, plan, nullptr, nullptr) == HM_ENGINE_E_HIP);
    CHECK(e2.seqs.empty());
    CHECK(allocations.size() == 1 && allocations[0]->freed);
    CHECK(e2.pending_images.contains(id) && e2.pending_sp.contains(id));

    // Zeroing failure: buffers are retained, fenced and poisoned; a repeated
    // forward must fail closed without allocating or reusing them.
    reset_mock();
    Engine e3;
    setup_engine(e3, true);
    e3.w.nemo->scratch_owner = std::make_unique<NemoScratch>();
    e3.pending_images[id].emplace_back().bytes = {6, 7};
    e3.pending_sp[id].seed = 0x5678ull;
    reject_memset_size = kStateBytes;
    CHECK(nemo_forward_execute(e3, plan, nullptr, nullptr) == HM_ENGINE_E_HIP);
    CHECK(fence_calls >= 1);
    CHECK(!has_pending());
    CHECK(allocations.size() == 2);
    if (allocations.size() == 2)
        CHECK(!allocations[0]->freed && !allocations[1]->freed);
    CHECK(malloc_calls == 2);
    CHECK(e3.pending_images.contains(id) && e3.pending_sp.contains(id));
    CHECK(e3.seqs.contains(id));
    unsigned fence_after = fence_calls;
    CHECK(nemo_forward_execute(e3, plan, nullptr, nullptr) == HM_ENGINE_E_HIP);
    CHECK(malloc_calls == 2);
    CHECK(fence_calls == fence_after);
    if (e3.seqs.contains(id)) {
        reject_memset_size = 0;
        seq_reset(e3, *e3.seqs[id]);
        CHECK(e3.seqs.empty());
    }
    allocations.clear();
}

// Teardown drop_sequences must release recurrent buffers through the checked
// wipe/fence/free path, erase host sequence state even when device cleanup
// fails, retain failed ownership, and succeed on retry.
void test_teardown_drop_sequences() {
    reset_mock();
    Engine e;
    e.stream = &mock_stream;
    e.memory_budget_bytes = kTestMemoryBudget;
    SeqState *s = add_sequence(e, 15, 0);
    fill_recurrent_state(*s);
    mark_host_state(e, *s);
    reject_memset_ptr = s->nemo->conv;
    CHECK(!workspace_free(e));
    CHECK(e.stream == &mock_stream);
    CHECK(stream_destroys == 0);
    CHECK(allocations.size() == 2);
    CHECK(!allocations[0]->freed && !allocations[1]->freed);
    CHECK(e.seqs.contains(15) && e.seqs[15] == s);
    CHECK(fence_calls >= 2);
    CHECK(!has_pending());
    CHECK(pending_frees == 0);
    CHECK(unwiped_frees == 0);
    CHECK(bad_frees == 0);
    if (e.seqs.contains(15)) {
        SeqState *r = e.seqs[15];
        CHECK(r->pending_utf8.empty());
        CHECK(r->history.tokens.empty());
        CHECK(r->images.empty());
        CHECK(r->pending_q_probs.empty());
        CHECK(r->pages.empty());
    }
    reject_memset_ptr = nullptr;
    CHECK(workspace_free(e));
    CHECK(allocations_freed_and_zero());
    CHECK(e.seqs.empty());
    CHECK(e.slot_seq[0] == nullptr);
    CHECK(stream_destroys == 1);
    allocations.clear();

    // Wedged stream: teardown must not block on a fence or free device state,
    // must erase host sequence fields, and must complete on a healthy retry.
    reset_mock();
    Engine e2;
    e2.stream = &mock_stream;
    e2.memory_budget_bytes = kTestMemoryBudget;
    SeqState *s2 = add_sequence(e2, 18, 0);
    fill_recurrent_state(*s2);
    mark_host_state(e2, *s2);
    e2.fabric_fatal.store(true);
    query_result = hipErrorInvalidValue;
    CHECK(!workspace_free(e2));
    CHECK(fence_calls == 0);
    CHECK(stream_destroys == 0);
    CHECK(allocations.size() == 2);
    if (allocations.size() == 2)
        CHECK(!allocations[0]->freed && !allocations[1]->freed);
    CHECK(e2.seqs.contains(18) && e2.seqs[18] == s2);
    if (e2.seqs.contains(18)) {
        SeqState *r = e2.seqs[18];
        CHECK(r->pending_utf8.empty());
        CHECK(r->history.tokens.empty());
        CHECK(r->images.empty());
        CHECK(r->pages.empty());
    }
    query_result = hipSuccess;
    CHECK(workspace_free(e2));
    CHECK(allocations_freed_and_zero());
    CHECK(e2.seqs.empty());
    CHECK(stream_destroys == 1);
    allocations.clear();
}

// Native Nemo treats token 129264 as ordinary BPE. Prefix attachment is not
// implemented for Nemo, so valid requests must return an explicit no-match
// without storing a pending request or hitting an existing checkpoint.
void test_nemo_attach_prefix_no_match_and_validation() {
    reset_mock();
    hm_engine e;
    e.cfg.rank = 0;
    e.fabric_ready = true;
    e.w.nemo = std::make_unique<NemoModel>();
    std::vector<uint32_t> tokens(385);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = uint32_t((i * 13) % nemo::kV);
    tokens[5] = kImageToken;
    uint32_t matched = 999, diff = 999, tools = 999;
    CHECK(hm_engine_attach_prefix_ex(&e, 7, 0x1234, tokens.data(), 129, nullptr, 0,
                                     &matched, &diff, &tools) == HM_ENGINE_OK);
    CHECK(matched == 0 && diff == UINT32_MAX && tools == 0);
    CHECK(e.pending_prefix.empty());
    uint32_t bounds[] = {128};
    matched = diff = tools = 999;
    CHECK(hm_engine_attach_prefix_ex(&e, 8, 0x1234, tokens.data(), 385, bounds, 1,
                                     &matched, &diff, &tools) == HM_ENGINE_OK);
    CHECK(matched == 0 && diff == UINT32_MAX && tools == 1);
    CHECK(e.pending_prefix.empty());
    // A stale checkpoint with the same scope must not become a bogus Nemo hit.
    e.prefixes[0].key.scope = 0x1234;
    e.prefixes[0].token_end = kWindow;
    e.prefixes[0].pages = {0};
    CHECK(chain_page(e.prefixes[0].key.digest, tokens.data()));
    matched = diff = tools = 999;
    CHECK(hm_engine_attach_prefix_ex(&e, 9, 0x1234, tokens.data(), 385, nullptr, 0,
                                     &matched, &diff, &tools) == HM_ENGINE_OK);
    CHECK(matched == 0 && e.pending_prefix.empty() && e.plan.prefix_pins == PrefixPins{});
    // Invalid tokens, boundaries, and duplicate sequence ownership still fail.
    std::vector<uint32_t> bad = tokens;
    bad[0] = nemo::kV;
    matched = 999;
    CHECK(hm_engine_attach_prefix(&e, 10, 0x1234, bad.data(), 129, &matched) ==
          HM_ENGINE_E_INVALID);
    CHECK(matched == 0);
    uint32_t zero_bound = 0, non_page = 129, past_end = 256, repeated[2] = {128, 128};
    CHECK(hm_engine_attach_prefix_ex(&e, 11, 0x1234, tokens.data(), 129, &zero_bound, 1,
                                     &matched, &diff, &tools) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix_ex(&e, 11, 0x1234, tokens.data(), 129, &non_page, 1,
                                     &matched, &diff, &tools) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix_ex(&e, 11, 0x1234, tokens.data(), 129, &past_end, 1,
                                     &matched, &diff, &tools) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix_ex(&e, 11, 0x1234, tokens.data(), 129, repeated, 2,
                                     &matched, &diff, &tools) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix_ex(&e, 11, 0x1234, tokens.data(), 129, nullptr, 1,
                                     &matched, &diff, &tools) == HM_ENGINE_E_INVALID);
    CHECK(hm_engine_attach_prefix(&e, 11, 0x1234, tokens.data(), 129, nullptr) ==
          HM_ENGINE_E_INVALID);
    e.pending_prefix.emplace(12, PrefixRequest{});
    CHECK(hm_engine_attach_prefix(&e, 12, 0x1234, tokens.data(), 129, &matched) ==
          HM_ENGINE_E_INVALID);
    e.pending_prefix.clear();
    // Legacy behavior stays intact: 129264 is still the image placeholder.
    hm_engine legacy;
    legacy.cfg.rank = 0;
    legacy.fabric_ready = true;
    std::vector<uint32_t> legacy_tokens(129, 42);
    legacy_tokens[7] = kImageToken;
    CHECK(hm_engine_attach_prefix(&legacy, 13, 0x1234, legacy_tokens.data(), 129, &matched) ==
          HM_ENGINE_E_INVALID);
    legacy_tokens[7] = 42;
    CHECK(hm_engine_attach_prefix(&legacy, 13, 0x1234, legacy_tokens.data(), 129, &matched) ==
          HM_ENGINE_OK);
    CHECK(legacy.pending_prefix.contains(13));
}

// Plan construction must emit token 129264 as a normal text row for Nemo,
// including >128-token prefills, while legacy image semantics are unchanged.
void test_nemo_plan_ordinary_image_token() {
    reset_mock();
    Engine e;
    e.fabric_ready = true;
    e.w.nemo = std::make_unique<NemoModel>();
    e.slot_seq.assign(kMaxSeqSlots, nullptr);
    auto *s = new SeqState();
    s->seq_id = 21;
    s->slot = 0;
    s->pages.assign(kPageTableStride, UINT32_MAX);
    e.seqs.emplace(21, s);
    e.slot_seq[0] = s;
    hm_step_batch_t b{};
    b.abi_version = HM_ENGINE_ABI_VERSION;
    b.world_size = HM_ENGINE_WORLD_SIZE;
    b.step_id = 1;
    b.n_slots = 1;
    b.n_inline_tokens = 2;
    b.inline_tokens[0] = kImageToken;
    b.inline_tokens[1] = 42;
    auto &slot = b.slots[0];
    slot.seq_id = 21;
    slot.kind = 1;
    slot.flags = 3;
    slot.token_count = 2;
    slot.total_prompt_tokens = 2;
    StepPlan plan;
    CHECK(step_plan_build(e, b, plan) == HM_ENGINE_OK);
    CHECK(plan.n_image_rows == 0 && plan.rows.size() == 2);
    if (plan.rows.size() == 2) {
        CHECK(plan.rows[0].token_id == kImageToken && plan.rows[0].kind == 0 &&
              plan.rows[0].flags == 1u);
        CHECK(plan.rows[1].token_id == 42 && plan.rows[1].kind == 0 && plan.rows[1].flags == 3u);
    }
    std::vector<uint32_t> ring(129, 7);
    ring[0] = kImageToken;
    ring[128] = 99;
    e.token_ring[0] = ring;
    b.flags = kPrefillRing;
    b.token_ring_slot = 0;
    b.token_ring_offset = 0;
    b.token_ring_count = 129;
    b.n_inline_tokens = 0;
    slot = {};
    slot.seq_id = 22;
    slot.kind = 1;
    slot.flags = 3;
    slot.token_count = 129;
    slot.total_prompt_tokens = 129;
    auto *s2 = new SeqState();
    s2->seq_id = 22;
    s2->slot = 1;
    s2->pages.assign(kPageTableStride, UINT32_MAX);
    e.seqs.emplace(22, s2);
    e.slot_seq[1] = s2;
    CHECK(step_plan_build(e, b, plan) == HM_ENGINE_OK);
    CHECK(plan.n_image_rows == 0 && plan.rows.size() == 129);
    if (plan.rows.size() == 129) {
        CHECK(plan.rows[0].token_id == kImageToken && plan.rows[128].token_id == 99);
        for (const auto &r : plan.rows) CHECK(r.kind == 0);
    }
    // Legacy token 129264 still expands as an image and fails without one.
    Engine legacy;
    legacy.slot_seq.assign(kMaxSeqSlots, nullptr);
    auto *ls = new SeqState();
    ls->seq_id = 23;
    ls->slot = 0;
    ls->pages.assign(kPageTableStride, UINT32_MAX);
    legacy.seqs.emplace(23, ls);
    legacy.slot_seq[0] = ls;
    hm_step_batch_t lb{};
    lb.abi_version = HM_ENGINE_ABI_VERSION;
    lb.world_size = HM_ENGINE_WORLD_SIZE;
    lb.step_id = 1;
    lb.n_slots = 1;
    lb.n_inline_tokens = 1;
    lb.inline_tokens[0] = kImageToken;
    lb.slots[0].seq_id = 23;
    lb.slots[0].kind = 1;
    lb.slots[0].flags = 3;
    lb.slots[0].token_count = 1;
    StepPlan lplan;
    CHECK(step_plan_build(legacy, lb, lplan) == HM_ENGINE_E_INVALID);
    // A leaked pending prefix must fail closed instead of pinning/publishing.
    e.pending_prefix.emplace(21, PrefixRequest{});
    b.flags = 0;
    b.token_ring_count = 0;
    b.n_inline_tokens = 1;
    b.inline_tokens[0] = kImageToken;
    slot = {};
    slot.seq_id = 21;
    slot.kind = 0;
    slot.flags = 1;
    slot.token_count = 1;
    CHECK(step_plan_build(e, b, plan) == HM_ENGINE_E_PROTOCOL);
    e.pending_prefix.clear();
    delete s2;
    delete s;
    delete ls;
    e.seqs.clear();
    legacy.seqs.clear();
}

// Nemo forward fails closed on unsupported prefix state and image requests.
void test_nemo_rejects_prefix_and_images() {
    reset_mock();
    Engine e;
    setup_engine(e, true);
    e.w.nemo->scratch_owner = std::make_unique<NemoScratch>();
    StepPlan plan;
    plan.rows.resize(1);
    e.cfg.world_size = 1;
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_PROTOCOL);
    e.cfg.world_size = HM_ENGINE_WORLD_SIZE;
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_RDMA);
    CHECK(e.seqs.empty() && allocations.empty());
    plan.rows.clear();
    plan.prefix_pins[0] = 1;
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_PROTOCOL);
    plan.prefix_pins = {};
    SlotMeta sm{};
    sm.seq_id = 30;
    sm.prefix.scope = 7;
    plan.slots.push_back(sm);
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_PROTOCOL);
    plan.slots.clear();
    e.pending_prefix.emplace(31, PrefixRequest{});
    CHECK(nemo_forward_execute(e, plan, nullptr, nullptr) == HM_ENGINE_E_PROTOCOL);
    e.pending_prefix.clear();
    hm_engine he;
    he.cfg.rank = 0;
    he.w.nemo = std::make_unique<NemoModel>();
    hm_runtime_image_t im{};
    uint8_t bytes[] = {1, 2, 3};
    im.bytes = bytes;
    im.byte_len = sizeof(bytes);
    im.media_type = "image/png";
    im.seq_id = 4;
    CHECK(hm_engine_set_seq_images(&he, 4, &im, 1) == HM_ENGINE_E_INVALID);
    CHECK(he.pending_images.empty());
    CHECK(hm_engine_set_seq_images(&he, 4, nullptr, 0) == HM_ENGINE_OK);
    CHECK(he.pending_images.empty());
}

// Initialization ownership: a live sequence cannot be overwritten, and an
// empty sequence frees without touching HIP.
void test_init_ownership() {
    reset_mock();
    Engine e;
    setup_engine(e, false);
    SeqState empty;
    nemo_seq_free(e, empty);
    CHECK(allocations.empty());
    CHECK(malloc_calls == 0);
    SeqState s;
    CHECK(nemo_seq_init(e, s) == HM_ENGINE_OK);
    CHECK(malloc_calls == 2);
    NemoSeq *saved = s.nemo;
    CHECK(saved && saved->conv && saved->state);
    CHECK(nemo_seq_init(e, s) == HM_ENGINE_E_PROTOCOL);
    CHECK(s.nemo == saved);
    CHECK(malloc_calls == 2);
    nemo_seq_free(e, s);
    CHECK(s.nemo == nullptr);
    CHECK(allocations_freed_and_zero());
    allocations.clear();
}

// Use a page layout oracle independent of scrub_page_tail. The first page
// belongs to no sequence. Only the first 17 rows of each plane in page 1 are live.
constexpr size_t kTableBytes = size_t(kMaxSeqSlots) * kPageTableStride * sizeof(uint32_t);
void setup_native(Engine &e) {
    setup_engine(e);
    e.hip_graphs = false;
    e.kv_page_slot_count = 2;
    init_pages(e);
    e.ws_bytes = 1024;
    auto alloc = [](size_t n) {
        void *p = nullptr;
        CHECK(hipMalloc(&p, n) == hipSuccess);
        return static_cast<uint8_t *>(p);
    };
    e.ws = alloc(e.ws_bytes);
    e.kv_pages = alloc(2 * nemo::kPageBytes);
    e.page_table_dev = reinterpret_cast<uint32_t *>(alloc(kTableBytes));
    e.w.nemo->scratch_owner = std::make_unique<NemoScratch>();
    auto &ws = *e.w.nemo->scratch_owner;
    ws.ag_bytes = 8192;
    ws.ag_host = alloc(ws.ag_bytes);
    ws.host = ::new (alloc(sizeof(NemoHost))) NemoHost;
    std::memset(static_cast<void *>(ws.host), 0xa5, sizeof(NemoHost));
}

bool filled(const void *p, size_t n, uint8_t b) {
    auto start = static_cast<const uint8_t *>(p);
    return std::all_of(start, start + n, [b](uint8_t x) { return x == b; });
}

#if HM_NEMO_NANO
void test_nano_placement() {
    constexpr auto bytes = NanoPlacement::hidden_bytes;
    for (unsigned r = 0; r < HM_ENGINE_WORLD_SIZE; ++r) {
        reset_mock();
        Engine e;
        setup_engine(e);
        e.cfg.rank = r;
        auto *a = add_sequence(e, 13, 0);
        auto *b = add_sequence(e, 16, 1);
        auto *c = add_sequence(e, 19, 2);
        StepPlan p;
        auto append = [&](uint32_t id, uint32_t count, bool emit) {
            SlotMeta sm{};
            sm.seq_id = id;
            sm.pos = e.seqs.at(id)->processed;
            sm.token_count = count;
            sm.kind = count > 1;
            sm.flags = emit;
            p.slots.push_back(sm);
            for (unsigned i = 0; i < count; ++i) {
                RowPlan row{};
                row.seq_id = id;
                row.slot_index = uint32_t(p.slots.size() - 1);
                row.abs_pos = sm.pos + i;
                row.flags = emit && i + 1 == count ? 3 : 1;
                p.rows.push_back(row);
            }
        };
        append(13, 7, true);
        append(16, 1, true);
        append(19, 5, false);
        NanoPlacement first;
        CHECK(first.prepare(e, p) == HM_ENGINE_OK);
        CHECK(first.local_run == r && first.prefill);
        CHECK(first.bytes[0] == bytes && first.bytes[1] == bytes && first.bytes[2] == 0);
        CHECK(first.offsets[0] == 0 && first.offsets[1] == bytes);
        a->processed = 7;
        c->processed = 5;
        CHECK(seq_reset(e, *b) == HM_ENGINE_OK);
        // The gateway may allocate a replacement before freeing the cancelled slot.
        auto *d = add_sequence(e, 22, r ? 1 : 3);
        p.clear();
        append(19, 1, true);
        auto &cancel = p.slots.emplace_back();
        cancel.seq_id = 16;
        cancel.kind = 3;
        append(22, 1, true);
        append(13, 1, true);
        NanoPlacement next;
        CHECK(next.prepare(e, p) == HM_ENGINE_OK);
        CHECK(next.local_run == 2 - r && !next.prefill);
        CHECK(next.offsets[2] == 0 && next.offsets[1] == bytes && next.offsets[0] == 2 * bytes);
        CHECK(a->nemo->owner == 0 && c->nemo->owner == 2 && d->nemo->owner == 1);

        p.clear();
        append(19, kMaxRows, false);
        NanoPlacement chunk;
        CHECK(chunk.prepare(e, p) == HM_ENGINE_OK);
        CHECK(chunk.local_run == (r == 2 ? 0u : UINT32_MAX) && chunk.prefill);
        CHECK(!chunk.bytes[0] && !chunk.bytes[1] && !chunk.bytes[2]);
        p.rows[0].flags |= 2;
        CHECK(NanoPlacement{}.prepare(e, p) == HM_ENGINE_E_PROTOCOL);
        p.rows[0].flags = 1;
        p.rows[1].seq_id = 22;
        CHECK(NanoPlacement{}.prepare(e, p) == HM_ENGINE_E_PROTOCOL);
        p.clear();
        append(13, 1, true);
        append(13, 1, true);
        CHECK(NanoPlacement{}.prepare(e, p) == HM_ENGINE_E_PROTOCOL);
        auto *extra = add_sequence(e, 25, 4);
        CHECK(NanoPlacement{}.prepare(e, p) == HM_ENGINE_E_CAPACITY);
        CHECK(seq_reset(e, *extra) == HM_ENGINE_OK);
        CHECK(seq_reset(e, *a) == HM_ENGINE_OK);
        CHECK(seq_reset(e, *c) == HM_ENGINE_OK);
        CHECK(seq_reset(e, *d) == HM_ENGINE_OK);
    }
}
#endif

void test_nemo_cancel_before_revoke() {
    for (unsigned rank = 0; rank < HM_ENGINE_WORLD_SIZE; ++rank) {
        reset_mock();
        hm_engine e;
        setup_native(e);
        e.cfg.rank = rank;
        if (!rank) {
            uint32_t tokens[129]{}, matched = 1;
            CHECK(hm_engine_attach_prefix(&e, 88, 700, tokens, 129, &matched) == HM_ENGINE_OK);
            CHECK(!matched && e.pending_prefix.empty());
        }
        auto *s = seq_lookup(e, 88, true);
        CHECK(s && s->nemo);
        if (!s || !s->nemo) return;
        fill_recurrent_state(*s);
        s->pages[0] = acquire_page(e);
        s->processed = kWindow;
        CHECK(s->pages[0] == 0);
        CHECK(purge_prefixes(e, 700, ScopeOp::Purge) == HM_ENGINE_OK);
        CHECK(purge_prefixes(e, 700, ScopeOp::Revoke) == HM_ENGINE_E_PROTOCOL);
        CHECK(e.seqs.contains(88) && !free_calls && !has_pending());
        CHECK(filled(s->nemo->state, kStateBytes, 0x5a));
        CHECK(filled(e.kv_pages, nemo::kPageBytes, 0xa5));

        StepPlan cancel;
        auto &slot = cancel.slots.emplace_back();
        slot.seq_id = 88;
        slot.kind = 3;
        CHECK(nemo_forward_execute(e, cancel, nullptr, nullptr) == HM_ENGINE_OK);
        CHECK(e.seqs.empty() && !e.slot_seq[0] && free_calls == 2);
        CHECK(!e.kv_page_refcount[0] && !has_pending());
        CHECK(filled(e.kv_pages, nemo::kPageBytes, 0));
        CHECK(purge_prefixes(e, 700, ScopeOp::Revoke) == HM_ENGINE_OK);
        CHECK(workspace_free(e));
        CHECK(allocations_freed_and_zero() && !pending_frees && !unwiped_frees);
    }
}

void test_nemo_revoke_after_peer_drains() {
    for (unsigned rank = 0; rank < HM_ENGINE_WORLD_SIZE; ++rank) {
        reset_mock();
        hm_engine e;
        setup_native(e);
        e.cfg.rank = rank;
        for (uint32_t id : {88u, 89u}) {
            auto *s = seq_lookup(e, id, true);
            CHECK(s && s->nemo);
            if (!s || !s->nemo) return;
            fill_recurrent_state(*s);
            s->pages[0] = acquire_page(e);
            CHECK(s->pages[0] == id - 88);
            s->processed = kWindow;
        }
        StepPlan cancel;
        auto &slot = cancel.slots.emplace_back();
        slot.kind = 3;
        slot.seq_id = 88;
        CHECK(nemo_forward_execute(e, cancel, nullptr, nullptr) == HM_ENGINE_OK);
        CHECK(!e.seqs.contains(88) && e.seqs.contains(89));
        CHECK(!e.kv_page_refcount[0] && e.kv_page_refcount[1] == 1);
        CHECK(filled(e.kv_pages, nemo::kPageBytes, 0));
        CHECK(purge_prefixes(e, 700, ScopeOp::Revoke) == HM_ENGINE_E_PROTOCOL);
        CHECK(filled(e.seqs.at(89)->nemo->state, kStateBytes, 0x5a));
        CHECK(filled(e.kv_pages + nemo::kPageBytes, nemo::kPageBytes, 0xa5));
        slot.seq_id = 89;
        CHECK(nemo_forward_execute(e, cancel, nullptr, nullptr) == HM_ENGINE_OK);
        CHECK(e.seqs.empty() && !e.kv_page_refcount[1]);
        CHECK(filled(e.kv_pages, 2 * nemo::kPageBytes, 0));
        CHECK(purge_prefixes(e, 700, ScopeOp::Revoke) == HM_ENGINE_OK);
        CHECK(workspace_free(e));
        CHECK(allocations_freed_and_zero() && !pending_frees && !unwiped_frees);
    }
}

void test_nemo_kv_wipe_failure() {
    reset_mock();
    Engine e;
    setup_native(e);
    auto *s = add_sequence(e, 89, 0);
    fill_recurrent_state(*s);
    s->pages[0] = acquire_page(e);
    s->processed = kWindow;
    reject_memset_ptr = e.kv_pages;
    CHECK(seq_reset(e, *s) == HM_ENGINE_E_HIP);
    CHECK(e.seqs.contains(89) && e.slot_seq[0] == s && !free_calls);
    CHECK(e.kv_page_refcount[0] == 1 && !has_pending());
    reject_memset_ptr = nullptr;
    CHECK(purge_prefixes(e, 700, ScopeOp::Revoke) == HM_ENGINE_E_PROTOCOL);
    CHECK(workspace_free(e));
    CHECK(allocations_freed_and_zero() && !pending_frees && !unwiped_frees);
}

void test_native_revoke() {
    reset_mock();
    Engine e;
    setup_native(e);
    auto *s = new SeqState();
    s->seq_id = 88;
    s->slot = 1;
    s->processed = 17;
    s->pages.assign(kPageTableStride, UINT32_MAX);
    s->pages[0] = 1;
    e.seqs.emplace(s->seq_id, s);
    e.slot_seq[1] = s;
    e.kv_page_refcount[1] = 1;
    e.kv_free_pages = {0};
    const auto &ws = *e.w.nemo->scratch_owner;
    CHECK(purge_prefixes(e, 700, ScopeOp::Revoke) == HM_ENGINE_OK);
    CHECK(filled(e.ws, e.ws_bytes, 0));
    CHECK(filled(ws.ag_host, ws.ag_bytes, 0));
    CHECK(filled(ws.host, sizeof(NemoHost), 0));
    CHECK(filled(e.kv_pages, nemo::kPageBytes, 0));
    const uint8_t *p = e.kv_pages + nemo::kPageBytes;
    bool live = true, erased = true;
    for (int plane = 0; plane < 3 * nemo::kAttnLayers; ++plane) {
        const size_t width = (plane < 2 * nemo::kAttnLayers ? nemo::kHeadDim : nemo::kIdxDim) * 2;
        live &= filled(p, 17 * width, 0xa5);
        erased &= filled(p + 17 * width, (nemo::kPageTokens - 17) * width, 0);
        p += width * nemo::kPageTokens;
    }
    CHECK(live && erased);
    CHECK(p == e.kv_pages + 2 * nemo::kPageBytes);
    CHECK(filled(e.page_table_dev, kPageTableStride * 4, 0));
    CHECK(filled(e.page_table_dev + kPageTableStride, kPageTableStride * 4, 0xa5));
    CHECK(filled(e.page_table_dev + 2 * kPageTableStride, kTableBytes - 2 * kPageTableStride * 4, 0));
    CHECK(free_calls == 0 && !has_pending());
    std::memset(ws.ag_host, 0xb6, ws.ag_bytes);
    std::memset(static_cast<void *>(ws.host), 0xb6, sizeof(NemoHost));
    reject_fence = fence_calls + 1;
    CHECK(purge_prefixes(e, 701, ScopeOp::Revoke) == HM_ENGINE_E_HIP);
    CHECK(filled(ws.ag_host, ws.ag_bytes, 0xb6));
    CHECK(filled(ws.host, sizeof(NemoHost), 0xb6));
    reject_fence = 0;
    CHECK(workspace_free(e));
    CHECK(allocations_freed_and_zero() && !pending_frees && !unwiped_frees && !double_frees);
}

void test_host_lifetime() {
    for (int fail : {1, 2, 0}) {
        reset_mock();
        Engine e;
        setup_engine(e);
        auto &owner = e.w.nemo->scratch_owner;
        owner = std::make_unique<NemoScratch>();
        reject_malloc_call = fail;
        CHECK(owner->allocate_host() == (fail ? HM_ENGINE_E_HIP : HM_ENGINE_OK));
        CHECK(bool(owner->host) == (fail != 1));
        CHECK(bool(owner->ag_host) == !fail);
        if (owner->ag_host) {
            const size_t allocated = find_allocation(owner->ag_host)->bytes.size();
            CHECK(allocated == owner->ag_bytes);
            CHECK(allocated >= size_t(NemoHost::kHeadChunk) * nemo::kV * sizeof(float));
            owner->ag_host[allocated - 1] = 0xa5;
        }
        if (owner->host) {
            CHECK(owner->allocate_host() == HM_ENGINE_E_PROTOCOL);
            auto *staging = owner->host;
            CHECK(find_allocation(staging)->bytes.size() == sizeof(NemoHost));
            staging->row_tok[kMaxRows - 1] = 123;
            staging->head[NemoHost::kHeadChunk * nemo::kV - 1] = 2.5f;
            find_allocation(staging)->pending = true;
            reject_fence = 1;
            CHECK(!workspace_free(e));
            CHECK(!free_calls && owner && owner->host == staging);
            CHECK(staging->row_tok[kMaxRows - 1] == 123);
            CHECK(staging->head[NemoHost::kHeadChunk * nemo::kV - 1] == 2.5f);
            reject_fence = 0;
        }
        CHECK(workspace_free(e));
        CHECK(allocations_freed_and_zero() && !pending_frees && !unwiped_frees && !bad_frees);
    }
}

void test_workspace_bounds() {
    reset_mock();
#if HM_NEMO_NANO
    CHECK(nemo_workspace_bytes() == 2064646144ull);
    CHECK(nemo::kPageBytes == 1310720u);
    CHECK(nemo::kNemoConvBytes + nemo::kNemoStateBytes == 56819712ull);
#else
    CHECK(nemo_workspace_bytes() == 3688890368ull);
#endif
    Engine e;
    e.w.nemo = std::make_unique<NemoModel>();
    e.hip_graphs = false;
    e.cfg.kv_pool_bytes = nemo::kPageBytes - 1;
    CHECK(nemo_workspace_init(e) == HM_ENGINE_E_CAPACITY);
    e.cfg.kv_pool_bytes = uint64_t(HM_KV_PAGE_SLOTS + 1) * nemo::kPageBytes;
    CHECK(nemo_workspace_init(e) == HM_ENGINE_E_CAPACITY);
    e.cfg.kv_pool_bytes = nemo::kPageBytes;
    e.memory_budget_bytes = 1;
    CHECK(nemo_workspace_init(e) == HM_ENGINE_E_BUDGET);
    CHECK(!e.stream && !malloc_calls && !e.w.nemo->scratch_owner);
    e.memory_budget_bytes = 0;
    CHECK(nemo_workspace_init(e) == HM_ENGINE_E_BUDGET);
    CHECK(!e.stream && !malloc_calls && !e.w.nemo->scratch_owner);
    e.hip_graphs = true;
    CHECK(nemo_workspace_init(e) == HM_ENGINE_E_PROTOCOL);
    CHECK(!e.stream && !malloc_calls && !e.w.nemo->scratch_owner);
}

void test_nemo_budget_sequence() {
    reset_mock();
    hm_rdma_config_t rc{};
    rc.slots = 4;
    rc.max_payload_bytes = uint32_t(kRdmaMaxPayload);
    CHECK(rdma_host_allocation_bytes(rc) == 1342480384ull);
    Engine e;
    e.stream = &mock_stream;
    e.w.nemo = std::make_unique<NemoModel>();
    e.w.nemo->arena_bytes = 1000;
    e.w.nemo->host_meta_bytes = 200;
    e.rdma_host_bytes = 300;
    e.ws_bytes = 400;
    e.kv_page_slot_count = 1;
    const uint64_t base = 1000 + 200 + 300 + 400 + uint64_t(nemo::kPageBytes) +
        uint64_t(kMaxSeqSlots) * kPageTableStride * sizeof(uint32_t) + 4;
    const uint64_t per_seq = nemo::kNemoConvBytes + nemo::kNemoStateBytes +
        uint64_t(kPageTableStride) * sizeof(uint32_t);
    SeqState seq1;
    e.memory_budget_bytes = base + per_seq - 1;
    CHECK(nemo_seq_init(e, seq1) == HM_ENGINE_E_BUDGET);
    CHECK(seq1.nemo == nullptr && malloc_calls == 0 && allocations.empty());
    e.memory_budget_bytes = 0;
    CHECK(nemo_seq_init(e, seq1) == HM_ENGINE_E_BUDGET);
    CHECK(seq1.nemo == nullptr && malloc_calls == 0 && allocations.empty());
    e.memory_budget_bytes = base + per_seq;
    CHECK(nemo_seq_init(e, seq1) == HM_ENGINE_OK);
    CHECK(seq1.nemo && malloc_calls == 2 && allocations.size() == 2);
    e.seqs.emplace(101, &seq1);
    SeqState seq2;
    CHECK(nemo_seq_init(e, seq2) == HM_ENGINE_E_BUDGET);
    CHECK(seq2.nemo == nullptr && malloc_calls == 2);
    CHECK(nemo_seq_free(e, seq1) == HM_ENGINE_OK);
    CHECK(seq1.nemo == nullptr);
    CHECK(nemo_seq_init(e, seq2) == HM_ENGINE_OK);
    CHECK(seq2.nemo && malloc_calls == 4);
    CHECK(nemo_seq_free(e, seq2) == HM_ENGINE_OK);
    CHECK(seq2.nemo == nullptr);
    e.seqs.clear();
    allocations.clear();
}

void test_route_order() {
    auto h = std::make_unique<NemoHost>();
    for (uint32_t n : {1u, 8u, 72u, 502u, 819u, 820u, uint32_t(kMaxRows)}) {
        for (uint32_t i = 0; i < n * nemo::kTopK; ++i) {
            // Visit all three owners, including both split boundaries.
            h->ids[i] = (i * 171u + 170u) % nemo::kExperts;
            h->weights[i] = float(i) * -0.25f;
        }
        for (int rank = 0; rank < 3; ++rank) {
            const auto first = nemo::kExpertBegin[rank], last = nemo::kExpertEnd[rank];
            CHECK(h->group_routes(n, first, last));
            CHECK(h->offset[0] == 0);
            uint32_t next[nemo::kExperts]{};
            uint32_t local = 0;
            for (uint32_t i = 0; i < n * nemo::kTopK; ++i) {
                const auto id = h->ids[i];
                if (id < first || id >= last) continue;
                const uint32_t j = h->offset[id - first] + next[id]++;
                CHECK(j < h->offset[id - first + 1]);
                CHECK(h->expert_rows[j] == i / nemo::kTopK);
                CHECK(h->expert_dest[j] == local++);
                CHECK(std::memcmp(&h->expert_weights[j], &h->weights[i], sizeof(float)) == 0);
            }
            CHECK(h->offset[last - first] == local);
            for (uint32_t start = 0; start < last - first;) {
                const auto end = h->expert_batch_end(start, last - first);
                CHECK(start < end && end <= last - first);
                CHECK(h->offset[end] - h->offset[start] <= kMaxRows);
                CHECK(end == last - first || h->offset[end + 1] - h->offset[start] > kMaxRows);
                start = end;
            }
        }
    }
    CHECK(!h->group_routes(kMaxRows + 1, 0, 171));
    CHECK(!h->group_routes(1, 0, nemo::kExperts + 1));
    CHECK(!h->group_routes(1, 171, 171));
    h->ids[0] = nemo::kExperts;
    CHECK(!h->group_routes(1, 0, 171));
    std::fill_n(h->ids, nemo::kTopK, 0u);
    CHECK(!h->group_routes(1, 0, 171));
}

void test_native_cleanup_retry() {
    for (unsigned fault = 0; fault < 9; ++fault) {
        reset_mock();
        Engine e;
        setup_native(e);
        auto *host = e.w.nemo->scratch_owner->ag_host;
        if (fault == 0) reject_memset_ptr = e.page_table_dev;
        if (fault == 1) reject_memset_ptr = e.kv_pages;
        if (fault == 2) reject_fence = 1;
        if (fault == 3) reject_fence = 2;
        if (fault >= 4) reject_free_ptr = allocations[fault - 4]->bytes.data();
        CHECK(!workspace_free(e));
        CHECK(e.stream == &mock_stream && !stream_destroys);
        if (fault < 4) CHECK(!free_calls);
        if (fault == 2) CHECK(filled(host, 8192, 0xa5));
        if (reject_free_ptr) CHECK(!find_allocation(reject_free_ptr)->freed);
        reject_memset_ptr = reject_free_ptr = nullptr;
        reject_fence = 0;
        CHECK(workspace_free(e));
        CHECK(allocations_freed_and_zero() && !e.page_table_dev && !e.ws && !e.kv_pages);
        CHECK(!e.w.nemo || !e.w.nemo->scratch_owner);
        CHECK(!pending_frees && !unwiped_frees && !double_frees && !bad_frees);
        CHECK(stream_destroys == 1);
    }
}

void test_readiness_column_masks() {
    Engine e;
    e.w.nemo = std::make_unique<NemoModel>();
    CHECK(e.w.engram_column_mask(0) == 0 && e.w.engram_column_mask(1) == 0);
    // Even partially populated metadata must not publish an unloaded table.
    e.w.engram_cols[1][0] = 9;
    CHECK(e.w.engram_column_mask(1) == 0);
    e.w.nemo.reset();
    uint32_t all = 0;
    for (unsigned rank = 0; rank < 3; ++rank) {
        e.w.engram_cols_loaded[0] = true;
        for (unsigned i = 0; i < 8; ++i) e.w.engram_cols[0][i] = rank * 8 + i;
        const uint32_t mask = e.w.engram_column_mask(0);
        CHECK(mask == (0xffu << (rank * 8)));
        CHECK((all & mask) == 0);
        all |= mask;
    }
    CHECK(all == (1u << HM_ENGRAM_COLS) - 1);
    CHECK(e.w.engram_column_mask(1) == 0);
}

} // namespace

int main() {
    test_readiness_column_masks();
    test_workspace_bounds();
    test_nemo_budget_sequence();
    test_route_order();
    test_host_lifetime();
    test_native_revoke();
#if HM_NEMO_NANO
    test_nano_placement();
#endif
    test_nemo_cancel_before_revoke();
    test_nemo_revoke_after_peer_drains();
    test_nemo_kv_wipe_failure();
    test_native_cleanup_retry();
    test_reset_release_checked();
    test_reset_failure_retains();
    test_reset_fence_and_free_failures();
    test_forward_cancel_failure();
    test_forward_init_failure();
    test_teardown_drop_sequences();
    test_init_ownership();
    test_nemo_attach_prefix_no_match_and_validation();
    test_nemo_plan_ordinary_image_token();
    test_nemo_rejects_prefix_and_images();
    if (g_fail) {
        std::fprintf(stderr, "test_nemo_seq_lifecycle: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("test_nemo_seq_lifecycle passed");
    return 0;
}
