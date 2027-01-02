// Link with --wrap=hm_rdma_engine_exchange_inline, --wrap=hm_rdma_exchange_idle_worker,
// and --wrap=hm_rdma_broadcast_bytes.
#include "vision_host.hpp"

using namespace hmrt;
namespace {
constexpr uint32_t cancel = 0x484d5643u;
constexpr uint32_t slice = 0x484d5653u, purge = 0x484d5055u, stop = 0x484d5344u;
constexpr uint32_t step = 0x484d5354u, heartbeat = 0x484d4842u;
using Words = std::array<uint32_t,3>;
struct Wire {
    std::vector<Words> commands;
    std::vector<uint32_t> plan;
    unsigned pos = 0;
    bool worker = false;
    bool ack = false, corrupt = false;
    void bind(hm_engine &e, unsigned rank) {
        worker = rank != 0;
        e.cfg.rank = rank;
        e.load_done = e.fabric.connected = e.fabric_ready = true;
        e.fabric.peer_link[0] = 1;
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(this);
    }
};
}

extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t timeout);

extern "C" hm_transport_status_t __wrap_hm_rdma_exchange_idle_worker(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t timeout,
    uint32_t step_cmd) {
    CHECK(step_cmd == step);
    return __wrap_hm_rdma_engine_exchange_inline(engine, ex, timeout);
}

extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *ex, uint64_t timeout) {
    auto &wire = *reinterpret_cast<Wire *>(engine);
    CHECK(timeout && ex->length == 12);
    Words words;
    std::memcpy(words.data(), ex->local, 12);
    if (wire.ack) {
        for (auto &peer : ex->peer) std::memcpy(peer, ex->local, 12);
        if (wire.corrupt) ex->peer[1][0] ^= 1;
        wire.ack = false;
    } else {
        if (wire.worker) {
            CHECK(words[0] == heartbeat && wire.pos < wire.commands.size());
            words = wire.commands[wire.pos++];
            std::memcpy(ex->peer[1], words.data(), 12);
        } else {
            wire.commands.push_back(words);
        }
        wire.ack = words[0] == purge || words[0] == slice || words[0] == cancel;
    }
    return HM_TRANSPORT_OK;
}

extern "C" hm_transport_status_t __wrap_hm_rdma_broadcast_bytes(
    hm_rdma_engine_t *engine, uint32_t, uint32_t, void *buf, size_t bytes) {
    auto &wire = *reinterpret_cast<Wire *>(engine);
    if (!wire.worker) {
        wire.plan.resize(bytes/4);
        std::memcpy(wire.plan.data(), buf, bytes);
    } else {
        CHECK(bytes == 4*wire.plan.size());
        std::memcpy(buf, wire.plan.data(), bytes);
    }
    return HM_TRANSPORT_OK;
}

static void worker_dispatch() {
    for (unsigned rank : {1u, 2u}) {
        hm_engine e;
        Wire wire;
        wire.bind(e, rank);
        std::vector<uint16_t> cache(kVisionSlotBytes,0x1234);
        e.vision_cache.capacity = 2;
        e.vision_cache.data = cache.data();
        e.vision_cache.entries[0] = {{},1,1,1,12};
        e.vision_cache.entries[1] = {{},2,1,1,13};
        StepPlan plan;
        plan.step_id = 1;
        CHECK(plan_build_words(plan, wire.plan) == HM_ENGINE_OK);
        wire.commands = {{slice,0,1}, {heartbeat,0,0}, {step,uint32_t(wire.plan.size()),1},
                         {slice,1,1}, {purge,12,0}, {slice,0,1}, {cancel,1,0}, {stop,0,0}};
        CHECK(hm_engine_run_worker_loop(&e) == HM_ENGINE_OK);
        CHECK(wire.pos == wire.commands.size() && e.last_step_id == 1);
        CHECK(!pending && cache.front() == 0 && cache[kVisionSlotBytes/2-1] == 0);
        CHECK(cache.back() == 0x1234 && e.vision_cache.entries[1].used == 2);
        for (Words bad : {Words{slice,0,1}, Words{slice,2,1}, Words{slice,1,2}}) {
            wire.pos = 0;
            wire.ack = false;
            wire.commands = {{slice,0,1}, bad, {stop,0,0}};
            CHECK(hm_engine_run_worker_loop(&e) == HM_ENGINE_E_PROTOCOL);
        }
    }
}

// Both staging and cancellation must use only preallocated device storage.
extern "C" hipError_t hipMalloc(void **, size_t) { std::abort(); }
extern "C" hipError_t hipFree(void *) { std::abort(); }
extern "C" hipError_t hipHostMalloc(void **, size_t, unsigned) { std::abort(); }
extern "C" hipError_t hipHostFree(void *) { std::abort(); }

static hm_step_batch_t batch(unsigned seq_id, unsigned kind, unsigned token) {
    hm_step_batch_t b{};
    b.abi_version = HM_ENGINE_ABI_VERSION;
    b.world_size = HM_ENGINE_WORLD_SIZE;
    b.step_id = 1;
    b.n_slots = b.n_inline_tokens = 1;
    b.inline_tokens[0] = token;
    b.slots[0].seq_id = seq_id;
    b.slots[0].kind = kind;
    b.slots[0].token_count = 1;
    return b;
}

static void interleave() {
    Fixture f;
    auto &e = f.e;
    Wire wire;
    wire.bind(e,0);
    auto &img = e.pending_images.at(7).front();
    uint64_t invalid = 0;
    uint32_t unused = 0;
    e.vision_wmma = 1;
    CHECK(hm_engine_vision_slice(&e,7,&invalid,&unused) == HM_ENGINE_E_INVALID);
    CHECK(wire.commands.empty());
    e.vision_wmma = 0;
    int h, w;
    e.vision_cache.capacity = 0;
    kernels.clear();
    CHECK(vision_embed(e,img,0,1024,h,w) == HM_ENGINE_OK);
    auto full = kernels;
    kernels.clear();
    e.vision_cache.capacity = 1;
    SeqState peer;
    peer.seq_id = 9;
    e.seqs.emplace(9,&peer);
    uint64_t cursor = 0;
    uint32_t ready = 0;
    const auto before = uploads;
    for (unsigned i = 0; i < 32; ++i) {
        auto stale = cursor;
        CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_OK);
        CHECK(!pending && cursor != stale && ready == unsigned(i == 31));
        CHECK((wire.commands.back() == Words{slice,i,1}));
        CHECK(uploads == before+1 && !wire.ack);
        CHECK(e.vision_cache.entries[0].used == ready);
        CHECK(hm_engine_vision_slice(&e,7,&stale,&ready) == HM_ENGINE_E_PROTOCOL);
        if (i == 31) break;
        CHECK(vision_embed(e,img,0,1024,h,w) == HM_ENGINE_E_PROTOCOL);
        std::scoped_lock lock(e.step_mu,e.fabric_mu);
        auto decode = batch(9,0,23);
        CHECK(step_plan_build(e,decode,e.plan) == HM_ENGINE_OK);
        CHECK(e.plan.rows.size() == 1 && e.plan.rows[0].seq_id == 9);
        CHECK(step_plan_broadcast(e,e.plan,true) == HM_ENGINE_OK);
        CHECK(wire.commands.back()[0] == step);
    }
    CHECK(kernels == full && !full.empty());
    unsigned policy = (std::getenv("HALOMESH_VISION_DPP_V2") &&
                       !std::strcmp(std::getenv("HALOMESH_VISION_DPP_V2"),"1") ? 2u : 0u) |
                      (std::getenv("HALOMESH_VISION_V1B_FUSED") &&
                       !std::strcmp(std::getenv("HALOMESH_VISION_V1B_FUSED"),"1") ? 4u : 0u);
    PrefixDigest expected;
    CHECK(vision_key(img,e.manifest,policy,expected));
    CHECK(e.vision_cache.entries[0].digest == expected);
    SeqState owner;
    owner.seq_id = 7;
    owner.images = std::move(e.pending_images.at(7));
    e.pending_images.erase(7);
    e.seqs.emplace(7,&owner);
    auto prefill = batch(7,1,kImageToken);
    CHECK(step_plan_build(e,prefill,e.plan) == HM_ENGINE_OK);
    CHECK(e.plan.n_image_rows == 169 && owner.next_image == 1 && kernels == full);
    owner.next_image = 0;
    cursor = 0;
    CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_OK && ready);
    CHECK(kernels == full && uploads == before+1 && !pending);
    CHECK(hm_engine_purge_scope(&e,12) == HM_ENGINE_OK);
    CHECK(owner.images.empty() && !e.vision_cache.entries[0].used);
    CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_E_PROTOCOL);
    CHECK(std::all_of(f.cache.begin(), f.cache.end(), [](auto x) { return !x; }));
}

static void revoke() {
    Fixture f;
    auto &e = f.e;
    Wire wire;
    wire.bind(e,0);
    uint64_t cursor = 0;
    uint32_t ready;
    CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_OK && !ready);
    CHECK(hm_engine_purge_scope(&e,12) == HM_ENGINE_OK && !pending);
    auto count = launches;
    CHECK(!e.pending_images.contains(7));
    CHECK(std::all_of(f.scratch.begin(),f.scratch.end(),[](auto x) { return !x; }));
    CHECK(std::all_of(f.rows.begin(),f.rows.end(),[](auto x) { return !x; }));
    hm_runtime_image_t im{png,sizeof(png),"image/png",7,0};
    CHECK(hm_engine_set_seq_images_scoped(&e,7,12,&im,1) == HM_ENGINE_OK);
    CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_E_PROTOCOL);
    CHECK(launches == count && !e.vision_cache.entries[0].used);
    cursor = 0;
    CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_OK && !ready);
    auto cancel_batch = batch(7,3,0);
    CHECK(hm_engine_step_batch(&e,&cancel_batch,nullptr,nullptr) == HM_ENGINE_OK);
    CHECK(!pending && !e.pending_images.contains(7));
    CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_E_PROTOCOL);
    CHECK(hm_engine_set_seq_images_scoped(&e,7,12,&im,1) == HM_ENGINE_OK);
    wire.corrupt = true;
    cursor = 0;
    count = launches;
    CHECK(hm_engine_vision_slice(&e,7,&cursor,&ready) == HM_ENGINE_E_PROTOCOL);
    CHECK(e.fabric_fatal && launches == count && !cursor);
}

int main() {
    worker_dispatch();
    interleave();
    revoke();
    std::puts("vision dispatch, interleaving, attachment and revocation passed");
}
