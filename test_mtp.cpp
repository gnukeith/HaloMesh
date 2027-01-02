// Host-only tests of the same pinned loader and history policy used by the GPU driver.
#include "mtp.cpp"
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>

static void require(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "failed: %s\n", what);
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    using namespace mtp;
    require(argc == 2, "pinned MTP sidecar required");
    int fd = open(argv[1], O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    require(fd >= 0, "open sidecar");
    struct stat st{};
    require(valid_file(fd, st), "pinned GGUF layout");
    const int tmp = memfd_create("directory", MFD_CLOEXEC);
    unsigned char buf[2364];
    require(tmp >= 0 && ftruncate(tmp, FileBytes) == 0, "sparse test file");
    for (size_t offset : {size_t(0), size_t(19182500)}) {
        require(read_at(fd, offset, buf, sizeof buf) && pwrite(tmp, buf, sizeof buf, offset) == sizeof buf,
                "copy header and directory");
    }
    require(valid_file(tmp, st), "intact directory");
    buf[2358] ^= 1;
    require(pwrite(tmp, buf, sizeof buf, 19182500) == sizeof buf && !valid_file(tmp, st),
            "wrong final tensor offset");
    buf[2358] ^= 1;
    require(pwrite(tmp, buf, sizeof buf, 19182500) == sizeof buf && ftruncate(tmp, FileBytes - 1) == 0 &&
                !valid_file(tmp, st),
            "wrong sidecar length");
    require(::close(tmp) == 0, "close sparse copy");

    auto w = std::make_unique_for_overwrite<Weights>();
    auto raw = std::make_unique_for_overwrite<uint8_t[]>(sizeof(Expert));
    require(read_at(fd, First, w.get(), sizeof(Weights)), "read real MTP weights");
    unpack(*w, raw.get());
    auto check = [&](const Expert &e, size_t offset) {
        require(read_at(fd, offset, raw.get(), sizeof e), "read packed expert");
        for (size_t b = 0; b < sizeof e.scales; ++b) {
            const auto *src = raw.get() + b * 17;
            require(src[0] == e.scales[b], "MX scale");
            for (int j = 0; j < 16; ++j) {
                const auto *dst = e.data + b * 16;
                int shift = (j % 2) * 4;
                require((src[j + 1] & 15) == ((dst[j / 2] >> shift) & 15) &&
                            (src[j + 1] >> 4) == ((dst[8 + j / 2] >> shift) & 15),
                        "MX code");
            }
        }
    };
    for (unsigned i : {0u, 511u}) {
        check(w->up[i], 2639225056ull + i * sizeof(Expert));
        check(w->down[i], 1758885088ull + i * sizeof(Expert));
    }
    require(::close(fd) == 0, "close sidecar");
    History h{{1, 2, 3, 8, 9, 10}, 3};
    uint32_t next[]{1, 2, 3, 8, 9, 10, 11};
    require(h.start(next, 7) == 3, "accepted draft tail gets fresh target features");
    require(h.start(next, 4) == 3, "one-token advance");
    require(h.start(next, 3) == 2, "repeat recomputes anchor");
    require(h.start(next, 2) == 0, "shrink resets");
    next[1] = 7;
    require(h.start(next, 5) == 0, "divergent prefix resets");
    History cap{};
    cap.committed = MaxHistory;
    require(cap.start(cap.tokens, MaxHistory) == 699, "maximum anchor");
    std::printf("MTP layout, MXFP4, cache tests passed, arena=%zu bytes\n", sizeof(Arena));
    return 0;
}
