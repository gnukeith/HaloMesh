#include "vision_host.hpp"

static void failed_wipe() {
    Fixture f;
    auto &e = f.e;
    e.vision_cache.entries[0] = {{},1,32,32,10};
    fail_wipe = f.cache.data();
    int h, w;
    CHECK(hmrt::vision_embed(e,e.pending_images.at(7).front(),0,1024,h,w) == HM_ENGINE_E_HIP);
    CHECK(!e.vision_cache.entries[0].used && e.fabric_fatal && !pending && !copies);
    fail_wipe = nullptr;
}

int main() {
    failed_wipe();
    uploads = 0;
    Fixture f;
    auto &e = f.e;
    auto &cache = e.vision_cache;
    auto &img = e.pending_images.at(7).front();
    int h = 0, w = 0;
    cache.entries[0] = {{}, 1, 32, 32, 10};
    CHECK(hmrt::vision_embed(e, img, 0, 1024, h, w) == HM_ENGINE_OK);
    CHECK(cache.entries[0].scope_hash == 12 && uploads == 1 && copies == 1 && !pending);
    CHECK(h == 13 && w == 13 && launches > 32);
    CHECK(f.cache[0] == 7 && f.cache.back() == 0);
    CHECK(std::all_of(f.scratch.begin(), f.scratch.end(), [](auto x) { return !x; }));
    CHECK(std::all_of(f.upload.begin(), f.upload.end(), [](auto x) { return !x; }));
    img.scope_hash = 13;
    fail_copy = true;
    CHECK(hmrt::vision_embed(e, img, 0, 1024, h, w) == HM_ENGINE_E_HIP);
    CHECK(!cache.entries[0].used && !cache.entries[0].scope_hash && !pending);
    CHECK(std::all_of(f.cache.begin(), f.cache.end(), [](auto x) { return !x; }));
    fail_copy = false;
    fail_sync = true;
    CHECK(hmrt::vision_embed(e, img, 0, 1024, h, w) == HM_ENGINE_E_HIP);
    CHECK(!cache.entries[0].used && pending);
    // The failed fence leaves a possible DMA reader of the pinned source.
    CHECK(std::any_of(f.upload.begin(), f.upload.end(), [](auto x) { return x != 0; }));
    CHECK(e.fabric_fatal);
    CHECK(hm_engine_purge_scope(&e,13) != HM_ENGINE_OK);
    CHECK(std::any_of(f.upload.begin(), f.upload.end(), [](auto x) { return x != 0; }));
    fail_sync = false;
    CHECK(hm_engine_purge_scope(&e,13) != HM_ENGINE_OK);
    CHECK(std::all_of(f.upload.begin(), f.upload.end(), [](auto x) { return !x; }));
    std::puts("vision eviction, partial copy and failed fence passed");
}
