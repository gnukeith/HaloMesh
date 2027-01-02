#include "snapshot.hpp"

#include <bit>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <dirent.h>
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <stdexcept>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hmrt {
namespace {
static_assert(std::endian::native == std::endian::little);
constexpr size_t side_bytes = kWindow*kKVDim*2;
constexpr int common = O_NOFOLLOW|O_CLOEXEC;
struct Fd {
    int fd;
    explicit Fd(int f) : fd(f) {}
    ~Fd() { if (fd >= 0) close(fd); }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
};

bool secure(int fd, mode_t mode, struct stat &st) {
    return fd >= 0 && !fstat(fd,&st) && st.st_uid == geteuid() &&
        (st.st_mode & (S_IFMT|07777)) == mode && (S_ISDIR(mode) || st.st_nlink == 1);
}

int directory(int parent, const char *name, bool create, dev_t device = 0) {
    struct stat parent_stat{};
    if (fstat(parent,&parent_stat)) return -1;
    if (!device) device = parent_stat.st_dev;
    if (device != parent_stat.st_dev) create = false;
    if (create && mkdirat(parent,name,0700) && errno != EEXIST) return -1;
    int fd = openat(parent,name,common|O_RDONLY|O_DIRECTORY);
    struct stat st{};
    if (secure(fd,S_IFDIR|0700,st) && st.st_dev == device) return fd;
    if (fd >= 0) close(fd);
    return -1;
}

int open_root(std::string_view path, dev_t device) {
    if (path.empty() || path.front() != '/') return -1;
    Fd parent(open("/",common|O_RDONLY|O_DIRECTORY));
    while (parent.fd >= 0) {
        path.remove_prefix(1);
        auto slash = path.find('/');
        std::string name(path.substr(0,slash));
        if (name.empty() || name == "." || name == "..") break;
        if (slash == path.npos || slash+1 == path.size()) return directory(parent.fd,name.c_str(),true,device);
        int next = openat(parent.fd,name.c_str(),common|O_RDONLY|O_DIRECTORY);
        close(parent.fd);
        parent.fd = next;
        path.remove_prefix(slash);
    }
    return -1;
}

std::string scope_name(uint64_t scope) {
    char name[23];
    std::snprintf(name,sizeof(name),"scope_%016llx",static_cast<unsigned long long>(scope));
    return name;
}
std::string file_name(const PrefixDigest &key) {
    constexpr char hex[] = "0123456789abcdef";
    std::string name;
    name.reserve(69);
    for (auto b : key) {
        name += hex[b>>4];
        name += hex[b&15];
    }
    return name+".hmps";
}

PrefixDigest digest(const void *data, size_t bytes) {
    PrefixDigest out;
    if (!SHA256(static_cast<const uint8_t *>(data),bytes,out.data()))
        throw std::runtime_error("snapshot digest failed");
    return out;
}

bool transfer(int fd, bool write, void *p, size_t bytes, uint64_t offset) {
    while (bytes) {
        auto n = write ? pwrite(fd,p,bytes,offset) : pread(fd,p,bytes,offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        bytes -= n;
        offset += n;
        p = static_cast<uint8_t *>(p)+n;
    }
    return true;
}

bool body(int fd, bool writing, SnapshotHeader &h, SnapshotMeta &meta, std::span<uint8_t> stage,
          const SnapshotFiles::Transfer &io) {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if (stage.empty() || !ctx || !EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr) ||
        !EVP_DigestUpdate(ctx.get(),&meta,sizeof(meta))) return false;
    for (uint64_t off = h.state_offset; off < h.file_bytes;) {
        size_t n = std::min<uint64_t>(stage.size(),h.file_bytes-off);
        if (writing && !io(stage.data(),n)) return false;
        if (!transfer(fd,writing,stage.data(),n,off) || !EVP_DigestUpdate(ctx.get(),stage.data(),n))
            return false;
        if (!writing && !io(stage.data(),n)) return false;
        off += n;
    }
    PrefixDigest hash;
    if (!EVP_DigestFinal_ex(ctx.get(),hash.data(),nullptr)) return false;
    if (writing) h.payload_sha256 = hash;
    return hash == h.payload_sha256;
}

template<class F> void visit(int fd, F fn) {
    Fd copy(openat(fd,".",common|O_RDONLY|O_DIRECTORY));
    DIR *dir = fdopendir(copy.fd);
    if (!dir) throw std::runtime_error("snapshot directory unavailable");
    copy.fd = -1;
    struct Close { void operator()(DIR *d) const { closedir(d); } };
    std::unique_ptr<DIR,Close> owned(dir);
    for (;;) {
        errno = 0;
        auto *item = readdir(dir);
        if (!item) {
            if (errno) throw std::runtime_error("snapshot directory read failed");
            return;
        }
        fn(std::string_view(item->d_name));
    }
}
} // namespace

SnapshotFiles::SnapshotFiles(const char *path, const Engine &e, dev_t device) {
    base.rank = e.cfg.rank;
    base.flags = (e.w.dfly ? 1u : e.w.dspine2 ? 8u : 4u) | (e.yoco_skip ? 2u : 0u);
    base.model_manifest_sha256 = e.manifest;
    struct Layout {
        PrefixDigest index, draft, token_map;
        uint32_t abi, window, layers, kv_dim, flags, cap, shortlist, paired, revision;
    } layout{e.index_digest,e.draft_digest,{},HM_ENGINE_ABI_VERSION,kWindow,kLayers,kKVDim,
             base.flags,e.dfly_kv_page_cap,e.shortlist,unsigned(e.pair_qkv),1};
    if (e.engram_token_map) layout.token_map = digest(e.engram_token_map,kVocab*sizeof(uint32_t));
    base.index_config_sha256 = digest(&layout,sizeof(layout));
    base.prefix_state_bytes = prefix_bytes(e.w.has_ext_draft());
    base.pages_offset = base.state_offset+base.prefix_state_bytes;
    root = open_root(path,device);
}
SnapshotFiles::~SnapshotFiles() { if (root >= 0) close(root); }

SnapshotHeader SnapshotFiles::header(PrefixKey key, unsigned tokens, const SnapshotMeta &meta) const {
    auto h = base;
    h.token_count = tokens;
    h.pages_count = tokens/kWindow;
    h.scope_hash = key.scope;
    h.chain_digest = key.digest;
    h.file_bytes = h.pages_offset+size_t(h.pages_count)*HM_KV_PAGE_BYTES;
    for (auto b : meta.side) h.file_bytes += std::popcount(b)*side_bytes;
    h.key = digest(&h,offsetof(SnapshotHeader,payload_sha256));
    return h;
}

bool SnapshotFiles::purge(uint64_t scope) {
    if (!scope || root < 0) return false;
    std::lock_guard lock(publication);
    if (scope == writing_scope) ++generation;
    auto name = scope_name(scope);
    struct stat st{};
    if (fstatat(root,name.c_str(),&st,AT_SYMLINK_NOFOLLOW)) return errno == ENOENT;
    Fd dir(directory(root,name.c_str(),false));
    if (dir.fd < 0) return false;
    bool ok = true;
    visit(dir.fd,[&](std::string_view file) {
        const bool match = file.ends_with(".hmps") ||
                           file.find(".hmps.tmp.") != std::string_view::npos;
        if (match && unlinkat(dir.fd,file.data(),0) && errno != ENOENT) ok = false;
    });
    return !fsync(dir.fd) && ok;
}

void SnapshotFiles::close_publication() {
    std::lock_guard lock(publication);
    closed = true;
    ++generation;
}

bool SnapshotFiles::save(SnapshotHeader h, SnapshotMeta meta, std::span<uint8_t> stage,
                         const Transfer &pull) {
    uint64_t ticket;
    {
        std::lock_guard lock(publication);
        if (closed) return false;
        writing_scope = h.scope_hash;
        ticket = generation;
    }
    bool pull_failed = false;
    Transfer guarded_pull = [&](void *p, size_t n) {
        if (!pull || !pull(p, n)) {
            pull_failed = true;
            return false;
        }
        return true;
    };
    struct SaveGuard {
        SnapshotFiles &self;
        std::span<uint8_t> stage;
        const bool *pull_failed;
        ~SaveGuard() {
            // Failed DMA may still own stage bytes; Core cleanup retries later.
            if (!*pull_failed && !stage.empty()) explicit_bzero(stage.data(), stage.size());
            std::lock_guard lock(self.publication);
            self.writing_scope = 0;
        }
    } guard{*this, stage, &pull_failed};
    Fd dir(directory(root,scope_name(h.scope_hash).c_str(),true));
    if (dir.fd < 0) return false;
    auto name = file_name(h.key);
    auto temp = name+".tmp."+std::to_string(getpid());
    Fd file(openat(dir.fd,temp.c_str(),common|O_CREAT|O_EXCL|O_WRONLY,0600));
    if (file.fd < 0) return false;
    struct stat st{};
    bool done = secure(file.fd,S_IFREG|0600,st) && transfer(file.fd,true,&meta,sizeof(meta),sizeof(h)) &&
        body(file.fd,true,h,meta,stage,guarded_pull) && transfer(file.fd,true,&h,sizeof(h),0) &&
        !fsync(file.fd);
    if (done) {
        std::lock_guard lock(publication);
        done = !closed && ticket == generation && !renameat(dir.fd,temp.c_str(),dir.fd,name.c_str());
    }
    if (!done) {
        if (unlinkat(dir.fd,temp.c_str(),0) && errno != ENOENT) return false;
    }
    return done && !fsync(dir.fd);
}

bool SnapshotFiles::load(PrefixKey key, unsigned tokens, uint64_t budget, SnapshotMeta &meta,
                         std::span<uint8_t> stage, const Transfer &push, uint64_t &bytes) const {
    if (!tokens || tokens > HM_CONTEXT_MAX || tokens%kWindow) return false;
    Fd dir(directory(root,scope_name(key.scope).c_str(),false));
    auto name = file_name(header(key,tokens,{}).key);
    Fd file(openat(dir.fd,name.c_str(),common|O_RDONLY|O_NONBLOCK));
    SnapshotHeader h;
    struct stat st{};
    if (!secure(file.fd,S_IFREG|0600,st) || !transfer(file.fd,false,&h,sizeof(h),0) ||
        !transfer(file.fd,false,&meta,sizeof(meta),sizeof(h))) return false;
    auto expected = header(key,tokens,meta);
    expected.payload_sha256 = h.payload_sha256;
    if (std::memcmp(&h,&expected,sizeof(h)) || h.file_bytes > budget ||
        uint64_t(st.st_size) != h.file_bytes) return false;
    for (unsigned i = (base.flags & (1u | 8u)) ? h.pages_count : 0; i < kPageTableStride; ++i)
        if (meta.exact(i)) return false;
    bytes = h.file_bytes;
    return body(file.fd,false,h,meta,stage,push);
}

std::vector<SnapshotHeader> SnapshotFiles::scan(unsigned limit) const {
    std::vector<std::pair<int64_t,SnapshotHeader>> hot;
    visit(root,[&](std::string_view scope) {
        if (scope.size() != 22 || !scope.starts_with("scope_")) return;
        uint64_t id;
        auto end = scope.data()+scope.size();
        auto n = std::from_chars(scope.data()+6,end,id,16);
        if (n.ec != std::errc{} || n.ptr != end || scope != scope_name(id)) return;
        Fd dir(directory(root,scope.data(),false));
        if (dir.fd < 0) return;
        visit(dir.fd,[&](std::string_view name) {
            if (name.size() != 69 || !name.ends_with(".hmps")) return;
            Fd file(openat(dir.fd,name.data(),common|O_RDONLY|O_NONBLOCK));
            struct stat st{};
            SnapshotHeader h;
            if (!secure(file.fd,S_IFREG|0600,st) || !transfer(file.fd,false,&h,sizeof(h),0) ||
                std::memcmp(h.magic,"HMPS",4) || h.version != 1 || h.rank != base.rank ||
                h.scope_hash != id || name != file_name(h.key) || !h.token_count ||
                h.token_count%kWindow || h.token_count > HM_CONTEXT_MAX) return;
            if (h.model_manifest_sha256 != base.model_manifest_sha256 ||
                h.index_config_sha256 != base.index_config_sha256) {
                if (unlinkat(dir.fd,name.data(),0)) throw std::runtime_error("stale snapshot removal failed");
                return;
            }
            SnapshotMeta meta;
            if (!limit || !transfer(file.fd,false,&meta,sizeof(meta),sizeof(h))) return;
            auto expected = header({id,h.chain_digest},h.token_count,meta);
            expected.payload_sha256 = h.payload_sha256;
            if (std::memcmp(&h,&expected,sizeof(h)) || uint64_t(st.st_size) != h.file_bytes) return;
            hot.emplace_back(st.st_mtime,h);
            std::sort(hot.begin(),hot.end(),[](const auto &a, const auto &b) {
                return a.first != b.first ? a.first > b.first : a.second.key < b.second.key;
            });
            if (hot.size() > limit) hot.pop_back();
        });
    });
    std::vector<SnapshotHeader> out;
    for (auto &item : hot) out.push_back(item.second);
    return out;
}

// A restored row must retain its original precision. Reserve from each
// page class independently without changing ownership before the vote.
bool snapshot_pages(std::span<const unsigned> free, unsigned cap, unsigned count,
                    const SnapshotMeta &meta, std::vector<unsigned> &pages) {
    if (!count || count >= free.size() || count > kPageTableStride) return false;
    size_t next[] = {free.size(),free.size()};
    pages.clear();
    for (unsigned i = 0; i < count; ++i) {
        bool exact = meta.exact(i);
        auto &j = next[exact];
        while (j && (free[j-1] < cap) != exact) --j;
        if (!j) return false;
        pages.push_back(free[--j]);
    }
    return true;
}

static bool wait_snapshot_stream(hipStream_t stream,
                                 std::chrono::steady_clock::time_point deadline) {
    if (!stream) return true;
    for (;;) {
        const hipError_t st = hipStreamQuery(stream);
        if (st == hipSuccess) return true;
        if (st != hipErrorNotReady) return false;
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

struct SnapshotStore {
    struct Job {
        PrefixKey key;
        unsigned id = 0;
        std::vector<uint32_t> pages;
        SnapshotMeta meta{};
        uint64_t generation = 0;
    };
    static void scrub_job(Job &job) {
        scrub_host_vec(job.pages, false);
        explicit_bzero(&job.key, sizeof(job.key));
        explicit_bzero(&job.meta, sizeof(job.meta));
        job = {};
    }
    struct Core {
        std::shared_ptr<SnapshotFiles> files;
        uint8_t *prefix_storage = nullptr;
        size_t prefix_stride = 0;
        uint8_t *kv_pages = nullptr;
        uint16_t *dfly_global_kv = nullptr;
        hipStream_t stream = nullptr;
        hipEvent_t copied = nullptr;
        // Retire records copied lazily; writer consumes it before the next job.
        bool active_needs_record = false;
        bool retire_recorded = false;
        uint8_t *buffer = nullptr;
        static constexpr size_t capacity = 32u<<20;
        std::timed_mutex mutex;
        std::condition_variable_any ready, idle, stopped;
        std::array<uint64_t,kPrefixSlots> generation{};
        std::array<Job,kPrefixSlots> queue;
        unsigned active = kNoPrefix;
        unsigned active_id = kNoPrefix;
        uint64_t active_scope = 0;
        bool busy = false;
        bool draining = false;
        bool stop = false;
        bool writer_started = false;
        bool writer_done = false;
        // A successful later query must never resurrect an unrecorded transfer.
        std::atomic<bool> dma_failed{false};
        std::atomic<bool> stop_flag{false};
        enum CleanupState : uint8_t { kMainOwns = 0, kWriterExited = 1, kWriterOwns = 2 };
        std::atomic<bool> cleaned_up{false};
        std::atomic<uint8_t> cleanup_state{kMainOwns};
        std::atomic<bool> shutdown_started{false};
        int device = 0;

        explicit Core(Engine &engine)
            : files(engine.snapshot_files),
              prefix_storage(engine.prefix_storage),
              prefix_stride(prefix_bytes(engine.weights().has_ext_draft())),
              kv_pages(engine.kv_pages),
              dfly_global_kv(engine.dfly_global_kv) {}

        bool cleanup_after_writer() {
            if (cleaned_up.load(std::memory_order_acquire)) return true;
            for (auto &job : queue) scrub_job(job);
            if (stream && hipStreamQuery(stream) != hipSuccess) return false;
            if (buffer) {
                explicit_bzero(buffer, capacity);
                report_cleanup(hipHostFree(buffer));
                buffer = nullptr;
            }
            if (stream) { report_cleanup(hipStreamDestroy(stream)); stream = nullptr; }
            if (copied) { report_cleanup(hipEventDestroy(copied)); copied = nullptr; }
            cleaned_up.store(true, std::memory_order_release);
            return true;
        }

        ~Core() {
            if (!cleaned_up.load(std::memory_order_acquire))
                (void)cleanup_after_writer();
        }

        // Only state and logical pages are transferred. DFly caches unrounded
        // latents for low physical pages, which cannot be recovered from FP8.
        auto transfer(Job &job, bool load) {
            return [this,&job,load,part=0u,offset=size_t(0)](void *host, size_t n) mutable {
                while (n) {
                    uint8_t *dev;
                    size_t size;
                    if (!part) {
                        dev = prefix_storage + size_t(job.id) * prefix_stride;
                        size = files->base.prefix_state_bytes;
                    } else {
                        size_t i = part-1;
                        if (i < job.pages.size()) {
                            size = HM_KV_PAGE_BYTES;
                            dev = kv_pages+job.pages[i]*size;
                        } else {
                            i -= job.pages.size();
                            if (i >= job.pages.size()) return false;
                            if (!job.meta.exact(i)) { ++part; continue; }
                            size = side_bytes;
                            dev = reinterpret_cast<uint8_t *>(dfly_global_kv)+job.pages[i]*size;
                        }
                    }
                    auto bytes = std::min(n,size-offset);
                    if (load) {
                        if (hipMemcpyAsync(dev+offset,host,bytes,hipMemcpyHostToDevice,stream) != hipSuccess)
                            return false;
                    } else {
                        // Eviction or shutdown can cancel between copies. Only command
                        // submission shares this lock, never disk I/O, hashing or a GPU wait.
                        std::lock_guard lock(mutex);
<<<<<<< ln171_snapshot.cpp
                        if (stop || stop_flag.load(std::memory_order_acquire) ||
                            generation[job.id] != job.generation) return false;
                        if (hipMemcpyAsync(host,dev+offset,bytes,hipMemcpyDeviceToHost,stream) != hipSuccess ||
                            hipEventRecord(copied,stream) != hipSuccess) {
=======
                        if (generation[job.id] != job.generation) return false;
                        if (hipMemcpyAsync(host,dev+offset,bytes,hipMemcpyDeviceToHost,stream) != hipSuccess) {
>>>>>>> ld317_snapshot.cpp
                            // Latch under the submission lock, then drain outside it in run().
                            dma_failed = true;
                            return false;
                        }
                        if (active != job.id) {
                            active = job.id;
                            active_needs_record = true;
                        }
                    }
                    offset += bytes;
                    if (offset == size) { ++part; offset = 0; }
                    host = static_cast<uint8_t *>(host)+bytes;
                    n -= bytes;
                }
                if (hipStreamSynchronize(stream) == hipSuccess) return true;
                dma_failed = true;
                return false;
            };
        }

        void run() {
            struct DoneGuard {
                Core &c;
                ~DoneGuard() {
                    std::lock_guard lock(c.mutex);
                    c.active = kNoPrefix;
                    c.active_needs_record = false;
                    c.active_id = kNoPrefix;
                    c.active_scope = 0;
                    c.busy = false;
                    c.writer_done = true;
                    c.idle.notify_all();
                    c.stopped.notify_all();
                }
            } done{*this};
            if (hipSetDevice(device) != hipSuccess) {
                dma_failed = true;
                std::fprintf(stderr,"halomesh_runtime: snapshot writer device unavailable\n");
                return;
            }
            for (;;) {
                Job job;
                {
                    std::unique_lock lock(mutex);
                    auto next = [&] {
                        return std::find_if(queue.begin(),queue.end(),[](const Job &j) { return !j.pages.empty(); });
                    };
                    ready.wait(lock,[&] { return stop || stop_flag.load(std::memory_order_acquire) || (!draining && next() != queue.end()); });
                    if (stop || stop_flag.load(std::memory_order_acquire)) return;
                    auto it = next();
                    if (it == queue.end()) return;
                    job = std::move(*it);
                    *it = {};
                    busy = true;
                    active_id = job.id;
                    active_scope = job.key.scope;
                }
                bool saved = false;
                try {
                    auto h = files->header(job.key,job.pages.size()*kWindow,job.meta);
                    saved = files->save(h,job.meta,{buffer,capacity},transfer(job,false));
                } catch (const std::exception &) {
                    saved = false;
                }
                auto rc = hipStreamSynchronize(stream);
                if (rc != hipSuccess) dma_failed = true;
<<<<<<< ln171_snapshot.cpp
                const unsigned done_id = job.id;
                const uint64_t done_gen = job.generation;
                scrub_job(job);
=======
                bool consume_event;
>>>>>>> ld317_snapshot.cpp
                bool cancelled;
                {
                    std::lock_guard lock(mutex);
                    active = kNoPrefix;
                    active_needs_record = false;
                    active_id = kNoPrefix;
                    active_scope = 0;
<<<<<<< ln171_snapshot.cpp
                    busy = false;
                    cancelled = stop || stop_flag.load(std::memory_order_acquire) ||
                                generation[done_id] != done_gen;
=======
                    cancelled = generation[job.id] != job.generation;
                    consume_event = retire_recorded;
                    retire_recorded = false;
                }
                if (consume_event && (!copied || hipEventSynchronize(copied) != hipSuccess))
                    dma_failed = true;
                scrub_host_vec(job.pages, false);
                {
                    std::lock_guard lock(mutex);
                    busy = false;
>>>>>>> ld317_snapshot.cpp
                }
                idle.notify_all();
                if ((!saved && !cancelled) || rc != hipSuccess)
                    std::fprintf(stderr,"halomesh_runtime: prefix snapshot write failed\n");
                if (dma_failed) return;
            }
        }

        hm_engine_status_t preload(Engine &e) {
            auto hot = files->scan(e.preload_files);
            uint64_t left = e.preload_bytes;
            unsigned slot = 0;
            for (unsigned i = 0; i < e.preload_files; ++i) {
                // Rank zero chooses ordering. All ranks write only into unowned
                // slots and commit references after a unanimous checksum vote.
                uint32_t words[11]{};
                if (!e.cfg.rank && i < hot.size()) {
                    words[0] = hot[i].token_count;
                    std::memcpy(words+1,&hot[i].scope_hash,8);
                    std::memcpy(words+3,hot[i].chain_digest.data(),32);
                }
                auto st = broadcast_words(e,words,std::size(words),!e.cfg.rank);
                if (st != HM_ENGINE_OK) return st;
                if (!words[0]) break;
                if (words[0] > HM_CONTEXT_MAX || words[0]%kWindow) return HM_ENGINE_E_PROTOCOL;
                Job job;
                job.id = slot;
                std::memcpy(&job.key.scope,words+1,8);
                std::memcpy(job.key.digest.data(),words+3,32);
                auto &free = e.kv_free_pages;
                size_t count = words[0]/kWindow;
                uint64_t bytes = 0;
                auto copy = transfer(job,true);
                bool ok = count < free.size() && files->load(job.key,words[0],left,job.meta,{buffer,capacity},
                    [&](void *data, size_t n) {
                        if (job.pages.empty() && !snapshot_pages(free,e.dfly_global_kv ? e.dfly_kv_page_cap : 0,
                                                                count,job.meta,job.pages)) return false;
                        return copy(data,n);
                    },bytes);
                if (hipStreamSynchronize(stream) != hipSuccess || dma_failed) return HM_ENGINE_E_HIP;
                hm_rdma_inline_exchange_t ex{};
                ex.length = 36;
                if (ok) {
                    ex.local[0] = 1;
                    auto hash = digest(&job.meta,sizeof(job.meta));
                    std::memcpy(ex.local+4,hash.data(),hash.size());
                }
                st = exchange_inline(e,ex,30000000000ULL);
                if (st != HM_ENGINE_OK) return st;
                if (!ok || std::memcmp(ex.local,ex.peer[0],ex.length) ||
                    std::memcmp(ex.local,ex.peer[1],ex.length)) continue;
                auto &cp = e.prefixes[slot++];
                cp.key = job.key;
                cp.token_end = words[0];
                cp.used = e.preload_files-i;
                std::copy_n(job.meta.history,3,cp.eng_hist);
                cp.pages = std::move(job.pages);
                for (auto page : cp.pages) e.kv_page_refcount[page] = 1;
                std::erase_if(free,[&](unsigned page) { return e.kv_page_refcount[page] != 0; });
                left -= bytes;
            }
            e.prefix_clock = e.preload_files;
            return HM_ENGINE_OK;
        }
    };

    std::shared_ptr<Core> core;
    std::thread writer;

    struct Orphans {
        std::mutex mu;
        std::vector<std::shared_ptr<Core>> cores;
    };
    static Orphans &orphans() {
        static auto *held = new Orphans();
        return *held;
    }
    static void retain_orphan(const std::shared_ptr<Core> &core) {
        auto &o = orphans();
        std::lock_guard lock(o.mu);
        o.cores.push_back(core);
    }
    static void reap_orphans() {
        auto &o = orphans();
        std::lock_guard lock(o.mu);
        std::erase_if(o.cores, [](const std::shared_ptr<Core> &c) {
            return c->cleanup_after_writer();
        });
    }

    explicit SnapshotStore(Engine &engine) : core(std::make_shared<Core>(engine)) {}

    bool shutdown(bool skip_wait) {
        if (!core) return true;
        auto &c = *core;
        if (c.shutdown_started.exchange(true, std::memory_order_acq_rel))
            return c.cleaned_up.load(std::memory_order_acquire);
        if (c.files) c.files->close_publication();
        c.stop_flag.store(true, std::memory_order_release);
        if (c.cleaned_up.load(std::memory_order_acquire)) {
            if (writer.joinable()) writer.join();
            return true;
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              (skip_wait ? std::chrono::seconds(0) : std::chrono::seconds(2));
        auto hand_off_to_writer = [&]() -> bool {
            if (!writer.joinable()) return true;
            const uint8_t prev =
                c.cleanup_state.exchange(Core::kWriterOwns, std::memory_order_acq_rel);
            if (prev == Core::kWriterExited) {
                writer.join();
                return true;
            }
            // Writer holds shared_ptr<Core> and is guaranteed to observe kWriterOwns.
            writer.detach();
            return false;
        };
        {
            std::unique_lock<std::timed_mutex> lock(c.mutex, std::defer_lock);
            if (!lock.try_lock_until(deadline)) {
                if (!hand_off_to_writer()) return false;
            } else {
                if (c.cleaned_up.load(std::memory_order_acquire)) {
                    lock.unlock();
                    if (writer.joinable()) writer.join();
                    return true;
                }
                c.stop = true;
                for (auto &g : c.generation) ++g;
                for (auto &job : c.queue) scrub_job(job);
                const bool need_wait_writer = c.writer_started && !c.writer_done;
                c.ready.notify_one();
                bool joined = true;
                if (writer.joinable() && need_wait_writer)
                    joined = c.stopped.wait_until(lock, deadline, [&] { return c.writer_done; });
                lock.unlock();
                if (writer.joinable()) {
                    if (joined) {
                        writer.join();
                    } else if (!hand_off_to_writer()) {
                        return false;
                    }
                }
            }
        }
        if (!skip_wait && !wait_snapshot_stream(c.stream, deadline)) {
            if (!c.cleanup_after_writer()) {
                retain_orphan(core);
                return false;
            }
            return true;
        }
        if (!c.cleanup_after_writer()) {
            retain_orphan(core);
            return false;
        }
        return true;
    }

    ~SnapshotStore() { (void)shutdown(false); }
};

hm_engine_status_t snapshot_start(Engine &e, const hm_runtime_fabric_config_t &cfg) {
    auto *path = std::getenv("HALOMESH_PREFIX_SNAPSHOT_DIR");
    if (!path) return HM_ENGINE_OK;
    struct stat index{}, drive{}, layer{};
    if (stat(e.cfg.index_path,&index)) return HM_ENGINE_E_LOAD;
    for (auto *engram : {cfg.engram_layer1_path,cfg.engram_layer14_path})
        if (stat(engram,&layer) || layer.st_dev == index.st_dev) return HM_ENGINE_E_INVALID;
    e.snapshot_files = std::make_shared<SnapshotFiles>(path,e,index.st_dev);
    auto store = std::make_shared<SnapshotStore>(e);
    auto &c = *store->core;
    if (fstat(c.files->root,&drive) || drive.st_dev != index.st_dev) return HM_ENGINE_E_INVALID;
    if (hipGetDevice(&c.device) != hipSuccess ||
        hipStreamCreateWithFlags(&c.stream,hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&c.copied,hipEventDisableTiming) != hipSuccess ||
        hipHostMalloc(&c.buffer,c.capacity) != hipSuccess) return HM_ENGINE_E_HIP;
    auto st = c.preload(e);
    if (st != HM_ENGINE_OK) return st;
    c.writer_started = true;
    store->writer = std::thread([core=store->core] {
        struct CleanupHandoff {
            const std::shared_ptr<SnapshotStore::Core> &core;
            ~CleanupHandoff() {
                uint8_t expected = SnapshotStore::Core::kMainOwns;
                if (!core->cleanup_state.compare_exchange_strong(
                        expected, SnapshotStore::Core::kWriterExited,
                        std::memory_order_acq_rel)) {
                    if (!core->cleanup_after_writer())
                        SnapshotStore::retain_orphan(core);
                }
            }
        } handoff{core};
        core->run();
    });
    e.snapshots = std::move(store);
    return HM_ENGINE_OK;
}

hm_engine_status_t snapshot_publish(Engine &e) {
    if (!e.snapshots || e.captured == PrefixPins{}) return HM_ENGINE_OK;
    auto &c = *e.snapshots->core;
    for (unsigned id = 0; id < kPrefixSlots; ++id) {
        if (!(e.captured[id/64] & (uint64_t(1)<<(id%64)))) continue;
        auto &cp = e.prefixes[id];
        SnapshotStore::Job job{cp.key,id,cp.pages};
        std::copy_n(cp.eng_hist,3,job.meta.history);
        for (unsigned j = 0; j < job.pages.size(); ++j)
            if (e.dfly_global_kv && job.pages[j] < e.dfly_kv_page_cap) job.meta.side[j/8] |= 1u<<(j%8);
        std::unique_lock lock(c.mutex, std::defer_lock);
        if (!lock.try_lock_for(std::chrono::milliseconds(100)) || c.dma_failed || c.writer_done)
            return HM_ENGINE_E_HIP;
        job.generation = c.generation[id];
        c.queue[id] = std::move(job);
    }
    e.captured = {};
    c.ready.notify_one();
    return HM_ENGINE_OK;
}

bool snapshot_retire(Engine &e, unsigned id) {
    if (!e.snapshots) return true;
    auto &c = *e.snapshots->core;
    std::unique_lock<std::timed_mutex> lock(c.mutex, std::defer_lock);
    if (!lock.try_lock_for(std::chrono::milliseconds(100)) || c.dma_failed) return false;
    ++c.generation[id];
    SnapshotStore::scrub_job(c.queue[id]);
    // A rank's disk speed must never influence distributed LRU choices.
    // Fence only outstanding DMA before reusing the physical addresses.
    if (c.active == id) {
        const auto status = hipStreamQuery(c.stream);
        if (status != hipSuccess && status != hipErrorNotReady) return false;
        if (c.active_needs_record) {
            if (!c.stream || hipEventRecord(c.copied,c.stream) != hipSuccess) return false;
            c.active_needs_record = false;
            c.retire_recorded = true;
        }
        for (auto *lane : {&e,e.lane_b.get()})
            if (lane && hipStreamWaitEvent(static_cast<hipStream_t>(lane->stream),c.copied,0) != hipSuccess)
                return false;
        c.active = kNoPrefix;
        c.active_needs_record = false;
    }
    return true;
}

bool snapshot_shutdown(Engine &e, bool skip_wait) {
    SnapshotStore::reap_orphans();
    if (!e.snapshots) return true;
    return e.snapshots->shutdown(skip_wait);
}

hm_engine_status_t snapshot_purge_drain(Engine &e, uint64_t scope) {
    if (!scope) return HM_ENGINE_E_INVALID;
    if (!e.snapshots) return HM_ENGINE_OK;
    auto &s = *e.snapshots;
    auto &c = *s.core;
    if (s.writer.joinable() && std::this_thread::get_id() == s.writer.get_id())
        return HM_ENGINE_E_PROTOCOL;
    {
        std::lock_guard pub(c.files->publication);
        if (c.files->writing_scope == scope) ++c.files->generation;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    std::unique_lock<std::timed_mutex> lock(c.mutex, std::defer_lock);
    if (!lock.try_lock_until(deadline)) return HM_ENGINE_E_HIP;
    c.draining = true;
    struct DrainGuard {
        SnapshotStore::Core &core;
        ~DrainGuard() {
            core.draining = false;
            core.ready.notify_one();
        }
    } guard{c};
    for (unsigned id = 0; id < kPrefixSlots; ++id) {
        if (!c.queue[id].pages.empty() && c.queue[id].key.scope == scope) {
            ++c.generation[id];
            SnapshotStore::scrub_job(c.queue[id]);
        }
    }
    if (c.busy && c.active_scope == scope && c.active_id < kPrefixSlots)
        ++c.generation[c.active_id];
    if (!c.idle.wait_until(lock, deadline, [&] { return !c.busy; }) || c.dma_failed)
        return HM_ENGINE_E_HIP;
    if (c.stream &&
        (!wait_snapshot_stream(c.stream, deadline) || hipStreamSynchronize(c.stream) != hipSuccess))
        return HM_ENGINE_E_HIP;
    if (c.buffer) explicit_bzero(c.buffer, c.capacity);
    return HM_ENGINE_OK;
}
} // namespace hmrt
