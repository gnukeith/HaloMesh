// Focused CPU fixture for the external split-identity manifest gate.
#include "nemo_gguf.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const std::string &name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name.c_str());
        ++g_fail;
    } else {
        std::printf("ok: %s\n", name.c_str());
    }
}

constexpr std::array<uint64_t, 6> kSizes = {1, 55, 56, 63, 64, 100003};
constexpr std::array<const char *, 6> kSha = {
    "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d",
    "29b5685b8453dec953d24972389af47ce23b158378e98513223e522492f50c06",
    "0d452f69a7d62ede513c1da5ce3a5ddbc95e35ab3877eee89f2deae9d2f3cbb0",
    "dff12b78ab929767d023d0c4171d29c896e625cb0ba81658a2543a8ebb2ecac0",
    "b6d26fc4ffc3d7d635a2c2e3b477d5640b0ed871ab63b717cab8b5a85f86c692",
    "2b1330dab28a0d4e400bba35069cee3fc606505f17e8bdab9017258573570706"};
constexpr const char *kManifestSha =
    "3dc4b3bcdabcb4c2dbeb6990b0931c04635ea64553fdb52c8b3de536cb552787";

std::string good_manifest() {
    std::string m;
    for (size_t i = 0; i < 6; ++i)
        m += std::string(kSha[i]) + " " + std::to_string(kSizes[i]) + "\n";
    return m;
}

std::vector<uint8_t> shard_bytes(size_t i, uint64_t n) {
    std::vector<uint8_t> b(static_cast<size_t>(n));
    for (size_t j = 0; j < b.size(); ++j)
        b[j] = uint8_t((i * 37 + j * 13 + (j >> 8) * 7) & 0xff);
    return b;
}

bool write_file(const std::string &path, const void *data, size_t n) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    const auto *p = static_cast<const uint8_t *>(data);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::write(fd, p + off, n - off);
        if (w <= 0) { ::close(fd); return false; }
        off += size_t(w);
    }
    return ::close(fd) == 0;
}

int fd_count() {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (dirent *e = readdir(d))
        if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) ++n;
    closedir(d);
    return n; // includes this dir fd while counting; stable across calls
}

struct Fixture {
    std::string dir;
    std::array<std::string, 6> shard{};
    std::string manifest;

    Fixture() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "gguf-XXXXXX").string();
        char *p = mkdtemp(tmpl.data());
        if (!p) { std::perror("mkdtemp"); std::exit(2); }
        dir = p;
        for (size_t i = 0; i < 6; ++i) {
            shard[i] = dir + "/s" + std::to_string(i) + ".gguf";
            auto b = shard_bytes(i, kSizes[i]);
            if (!write_file(shard[i], b.data(), b.size())) std::exit(2);
        }
        manifest = dir + "/splits.manifest";
        const std::string m = good_manifest();
        if (!write_file(manifest, m.data(), m.size())) std::exit(2);
    }
    ~Fixture() { std::error_code ec; std::filesystem::remove_all(dir, ec); }

    void reset_manifest() {
        const std::string m = good_manifest();
        write_file(manifest, m.data(), m.size());
    }
    void reset_shard(size_t i) {
        auto b = shard_bytes(i, kSizes[i]);
        write_file(shard[i], b.data(), b.size());
    }
    bool ok(const std::array<std::string, 6> &p, const std::string &mp,
            nemo::SplitIdentities *ids = nullptr) {
        nemo::SplitIdentities got;
        std::array<int, 6> fds{};
        std::array<nemo::SplitFileStamp, 6> st{};
        std::string err;
        const bool r = nemo::verify_split_files(p, mp, got, fds, st, err);
        if (r) {
            for (int &fd : fds)
                if (fd >= 0) { ::close(fd); fd = -1; }
            if (ids) *ids = got;
        } else {
            bool all_closed = true;
            for (int fd : fds) all_closed = all_closed && fd == -1;
            check(all_closed, "failure closes every opened shard fd");
        }
        return r;
    }
    std::string bad_manifest(const std::string &text, const std::string &label) {
        write_file(manifest, text.data(), text.size());
        const bool r = ok(shard, manifest);
        reset_manifest();
        check(!r, "reject " + label);
        return label;
    }
};

} // namespace

int main() {
    Fixture f;

    // Known-answer vectors through the public manifest/file hashing path.
    nemo::SplitIdentities ids;
    {
        std::string err;
        check(nemo::parse_split_manifest(good_manifest(), ids, err), "parse canonical");
        check(nemo::parse_split_manifest("abc", ids, err) == false,
              "malformed 'abc' rejected");
        check(nemo::parse_split_manifest(good_manifest(), ids, err), "reparse canonical");
        std::string got_hex;
        for (uint8_t c : ids.manifest_sha256) {
            char h[3];
            std::snprintf(h, sizeof(h), "%02x", unsigned(c));
            got_hex += h;
        }
        check(got_hex == kManifestSha, "manifest SHA-256 cross-checks Python (known answer)");
    }

    // Positive path + same-fd ownership/digest.
    {
        nemo::SplitIdentities v;
        std::array<int, 6> fds{};
        std::array<nemo::SplitFileStamp, 6> st{};
        std::string err;
        check(nemo::verify_split_files(f.shard, f.manifest, v, fds, st, err),
              "positive six-shard verify");
        check(v.manifest_sha256 == ids.manifest_sha256, "manifest digest stable");
        bool same = true;
        for (size_t i = 0; i < 6; ++i) {
            struct stat ps{}, fs{};
            same = same && fds[i] >= 0 && stat(f.shard[i].c_str(), &ps) == 0 &&
                   fstat(fds[i], &fs) == 0 && ps.st_dev == fs.st_dev && ps.st_ino == fs.st_ino &&
                   uint64_t(fs.st_size) == kSizes[i];
            auto b = shard_bytes(i, kSizes[i]);
            uint8_t probe = 0;
            same = same && pread(fds[i], &probe, 1, 0) == 1 && probe == b[0];
        }
        check(same, "verified fds are the exact shard inodes with expected bytes");
        check(nemo::split_fds_unchanged(fds, st), "unchanged check passes immediately");

        // Same-size in-place rewrite after verification must fail the re-stat gate.
        const int w = ::open(f.shard[3].c_str(), O_WRONLY | O_CLOEXEC);
        uint8_t flip = 0x5a;
        check(w >= 0 && pwrite(w, &flip, 1, 0) == 1, "mutate shard3 in place");
        if (w >= 0) ::close(w);
        struct timespec times[2] = {{12345, 0}, {12346, 0}};
        utimensat(AT_FDCWD, f.shard[3].c_str(), times, 0);
        check(!nemo::split_fds_unchanged(fds, st), "change after verify rejected");
        for (int &fd : fds)
            if (fd >= 0) { ::close(fd); fd = -1; }
        f.reset_shard(3);
    }

    // Missing / malformed / changed / mismatch / alias.
    check(!f.ok(f.shard, f.dir + "/does-not-exist"), "missing manifest fail");
    {
        auto p = f.shard;
        check(!f.ok(p, ""), "empty manifest path fail");
    }
    {
        std::string m = good_manifest();
        m[0] = 'A';
        f.bad_manifest(m, "uppercase hex");
        m = good_manifest();
        m.pop_back();
        f.bad_manifest(m, "missing final newline");
        m = good_manifest() + "extra\n";
        f.bad_manifest(m, "extra line");
        m = good_manifest();
        std::string crlf;
        for (char c : m) { if (c == '\n') crlf += '\r'; crlf += c; }
        f.bad_manifest(crlf, "CRLF line endings");
        m = good_manifest();
        m.replace(m.find(" 55"), 3, " 055");
        f.bad_manifest(m, "leading zero size");
        m = good_manifest();
        const size_t nl = m.find('\n');
        const std::string l0 = m.substr(0, nl + 1);
        m.insert(nl + 1, l0);
        f.bad_manifest(m, "duplicate identity (alias) line");
        m = good_manifest();
        const size_t sp = m.find(' ');
        m[sp] = '\t';
        f.bad_manifest(m, "non-canonical separator");
        m = good_manifest();
        const size_t l1 = m.find('\n') + 1;
        const size_t l2 = m.find('\n', l1) + 1;
        const std::string swapped = m.substr(l1, l2 - l1) + m.substr(0, l1) + m.substr(l2);
        write_file(f.manifest, swapped.data(), swapped.size());
        check(!f.ok(f.shard, f.manifest), "swapped manifest order rejected");
        f.reset_manifest();
    }
    {
        // Wrong size in manifest (line 2) and wrong digest (line 4).
        std::string m = good_manifest();
        size_t ls = 0;
        for (int i = 0; i < 2; ++i) ls = m.find('\n', ls) + 1;
        size_t p = ls + 65;
        m.replace(p, std::to_string(kSizes[2]).size(), std::to_string(kSizes[2] + 1));
        write_file(f.manifest, m.data(), m.size());
        check(!f.ok(f.shard, f.manifest), "manifest size mismatch rejected");
        f.reset_manifest();
        m = good_manifest();
        p = m.find(kSha[4]);
        m[p + 63] = (m[p + 63] == '0') ? '1' : '0';
        write_file(f.manifest, m.data(), m.size());
        check(!f.ok(f.shard, f.manifest), "manifest sha mismatch rejected");
        f.reset_manifest();
    }
    {
        // Actual file changed (same size byte flip, and truncate).
        auto b = shard_bytes(1, kSizes[1]);
        b[20] ^= 0x01;
        write_file(f.shard[1], b.data(), b.size());
        check(!f.ok(f.shard, f.manifest), "shard bit-flip rejected");
        f.reset_shard(1);
        write_file(f.shard[2], b.data(), 10);
        check(!f.ok(f.shard, f.manifest), "truncated/size-changed shard rejected");
        f.reset_shard(2);
    }
    {
        // Path alias, symlink alias, hardlink alias, manifest/shard alias.
        auto p = f.shard;
        p[5] = p[4];
        check(!f.ok(p, f.manifest), "duplicate path alias rejected");
        const std::string sl = f.dir + "/alias5.gguf";
        symlink(f.shard[4].c_str(), sl.c_str());
        p = f.shard;
        p[5] = sl;
        check(!f.ok(p, f.manifest), "symlink inode alias rejected");
        unlink(sl.c_str());
        const std::string hl = f.dir + "/hard5.gguf";
        link(f.shard[4].c_str(), hl.c_str());
        p = f.shard;
        p[5] = hl;
        check(!f.ok(p, f.manifest), "hardlink inode alias rejected");
        unlink(hl.c_str());
        check(!f.ok(f.shard, f.shard[0]), "manifest aliasing shard rejected");
    }
    {
        // A path alias can validate the same bytes without repeating a part.
        auto p = f.shard;
        const auto link = f.dir + "/alias";
        check(symlink(p[5].c_str(), link.c_str()) == 0, "create shard symlink");
        p[5] = link;
        check(!f.ok(p, f.manifest), "symlink to correct shard rejected");
        check(unlink(link.c_str()) == 0, "remove shard symlink");
        check(symlink(f.manifest.c_str(), link.c_str()) == 0, "create manifest symlink");
        check(!f.ok(f.shard, link), "symlink to correct manifest rejected");
        check(unlink(link.c_str()) == 0, "remove manifest symlink");
        p = f.shard;
        p[3] += std::string("\0suffix", 7);
        check(!f.ok(p, f.manifest), "embedded NUL in shard rejected");
        check(!f.ok(f.shard, f.manifest + std::string("\0suffix", 7)),
              "embedded NUL in manifest rejected");
        const auto pipe = f.dir + "/fifo";
        check(mkfifo(pipe.c_str(), 0600) == 0, "create named pipe");
        p = f.shard;
        p[2] = pipe;
        check(!f.ok(p, f.manifest), "shard FIFO rejected without a writer");
        check(!f.ok(f.shard, pipe), "manifest FIFO rejected without a writer");
    }
    {
        // Missing shard file.
        auto p = f.shard;
        p[5] = f.dir + "/missing.gguf";
        check(!f.ok(p, f.manifest), "missing shard rejected");
    }
    {
        // parse_gguf ordering: manifest gate runs before GGUF parse, closes fds.
        std::array<int, 6> keep{};
        keep.fill(123);
        nemo::ModelMeta meta;
        const int before = fd_count();
        check(!nemo::parse_gguf(f.shard, f.dir + "/no-manifest", meta, true, true, &keep),
              "parse_gguf missing manifest fails closed");
        bool cleared = true;
        for (int fd : keep) cleared = cleared && fd == -1;
        check(cleared, "parse_gguf failure leaves keep_fds all -1");
        check(fd_count() == before, "parse_gguf failure leaks no fds");
        nemo::ModelMeta meta2;
        check(!nemo::parse_gguf(f.shard, f.manifest, meta2, true, true, &keep),
              "parse_gguf verifies identities before GGUF header");
        check(meta2.error.find("GGUF magic") != std::string::npos,
              "valid manifest reaches GGUF parse (synthetic bytes stop there)");
        check(fd_count() == before, "parse_gguf post-verify failure leaks no fds");
    }

    if (g_fail) {
        std::fprintf(stderr, "FAILED: %d\n", g_fail);
        return 1;
    }
    std::printf("ALL PASS\n");
    return 0;
}
