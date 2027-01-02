// f02_sink.cpp -- blind test of the d62 output contract: fd validation, atomic
// seqpacket records, backpressure, dead peer, oversize, terminal health and the
// final-snapshot claim. Anonymous socketpair only; no listener, no network, no path
// except one deliberately path-bound socket used to prove it is rejected.
#include "f02_common.hpp"

#include <csignal>
#include <dirent.h>
#include <sys/stat.h>

static volatile sig_atomic_t g_sigpipe = 0;
static void on_sigpipe(int) { g_sigpipe = 1; }

static int open_fd_count() {
    DIR *d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (struct dirent *e = ::readdir(d)) if (e->d_name[0] >= '0' && e->d_name[0] <= '9') ++n;
    ::closedir(d);
    return n;
}

static bool cloexec(int fd) {
    const int f = ::fcntl(fd, F_GETFD);
    return f >= 0 && (f & FD_CLOEXEC);
}

static void expect_reject(const char *label, int fd) {
    int err = 0;
    bool excl = true;
    const bool ok = validate_output_fd(fd, err, excl);
    CHECK(!ok, "%s must be rejected", label);
    CHECK(!excl, "%s must not claim exclusive ownership", label);
    CHECK(err != 0, "%s must report an errno", label);
    CHECK(!cloexec(fd), "%s rejection must leave caller flags untouched", label);
    std::printf("  reject %-28s errno=%d\n", label, err);
}

int main() {
    alarm(120);
    std::signal(SIGPIPE, on_sigpipe);

    // ---- A. parse_output_config -------------------------------------------
    {
        bool en = true; int fd = 0;
        CHECK(parse_output_config(nullptr, nullptr, true, en, fd) && !en && fd == -1, "A null/null");
        CHECK(!parse_output_config("1", nullptr, true, en, fd), "A rank0 enabled without fd must fail");
        CHECK(parse_output_config("1", nullptr, false, en, fd) && en, "A non-rank0 may omit fd");
        CHECK(parse_output_config("1", "5", true, en, fd) && en && fd == 5, "A enabled+fd");
        CHECK(!parse_output_config("0", "5", true, en, fd), "A stray fd with telemetry off must fail");
        CHECK(!parse_output_config(nullptr, "5", true, en, fd), "A stray fd with no flag must fail");
        CHECK(!parse_output_config("true", "5", true, en, fd), "A non 0/1 flag must fail");
        CHECK(!parse_output_config("2", "5", true, en, fd), "A flag 2 must fail");
        CHECK(!parse_output_config("1", "0", true, en, fd), "A fd 0 must fail");
        CHECK(!parse_output_config("1", "2", true, en, fd), "A fd 2 must fail");
        CHECK(!parse_output_config("1", "3", true, en, fd) == false, "A fd 3 must pass");
        CHECK(!parse_output_config("1", "abc", true, en, fd), "A non numeric fd must fail");
        CHECK(!parse_output_config("1", "9999999", true, en, fd), "A huge fd must fail");
        CHECK(!parse_output_config("1", "-1", true, en, fd), "A negative fd must fail");
        CHECK(!parse_output_config("1", "3x", true, en, fd), "A trailing junk fd must fail");
    }

    // ---- B. fd validation matrix ------------------------------------------
    {
        Pair good;
        CHECK(good.open_pair(), "B good pair");
        int err = 0; bool excl = false;
        CHECK(validate_output_fd(good.w, err, excl) && excl, "B unnamed seqpacket pair must pass");
        CHECK(cloexec(good.w), "B accepted fd must get FD_CLOEXEC");

        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) == 0, "B blocking pair");
        expect_reject("blocking seqpacket", sv[0]);
        ::close(sv[0]); ::close(sv[1]);

        int pfd[2];
        CHECK(::pipe(pfd) == 0, "B pipe");
        expect_reject("pipe", pfd[1]);
        ::close(pfd[0]); ::close(pfd[1]);

        const int ffd = ::open("out/f02_probe.bin", O_RDWR | O_CREAT | O_TRUNC, 0600);
        CHECK(ffd >= 3, "B regular file");
        expect_reject("regular file", ffd);
        ::close(ffd);
        ::unlink("out/f02_probe.bin");

        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "B stream pair");
        CHECK(::fcntl(sv[0], F_SETFL, ::fcntl(sv[0], F_GETFL, 0) | O_NONBLOCK) == 0, "B stream nonblock");
        expect_reject("SOCK_STREAM", sv[0]);
        ::close(sv[0]); ::close(sv[1]);

        CHECK(::socketpair(AF_UNIX, SOCK_DGRAM, 0, sv) == 0, "B dgram pair");
        CHECK(::fcntl(sv[0], F_SETFL, ::fcntl(sv[0], F_GETFL, 0) | O_NONBLOCK) == 0, "B dgram nonblock");
        expect_reject("SOCK_DGRAM", sv[0]);
        ::close(sv[0]); ::close(sv[1]);

        // a path-bound (named) endpoint must be rejected even when connected:
        // no filesystem or abstract address is allowed.
        const int nfd = ::socket(AF_UNIX, SOCK_SEQPACKET, 0);
        CHECK(nfd >= 3, "B named listener");
        struct sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::snprintf(addr.sun_path, sizeof addr.sun_path, "out/f02_named.sock");
        ::unlink(addr.sun_path);
        CHECK(::bind(nfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof addr) == 0, "B bind listener");
        CHECK(::listen(nfd, 1) == 0, "B listen");
        const int cfd = ::socket(AF_UNIX, SOCK_SEQPACKET, 0);
        struct sockaddr_un addr2 {};
        addr2.sun_family = AF_UNIX;
        std::snprintf(addr2.sun_path, sizeof addr2.sun_path, "out/f02_named2.sock");
        ::unlink(addr2.sun_path);
        CHECK(::bind(cfd, reinterpret_cast<struct sockaddr *>(&addr2), sizeof addr2) == 0, "B bind client");
        CHECK(::connect(cfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof addr) == 0, "B connect");
        const int afd = ::accept(nfd, nullptr, nullptr);
        CHECK(afd >= 3, "B accept");
        CHECK(::fcntl(cfd, F_SETFL, ::fcntl(cfd, F_GETFL, 0) | O_NONBLOCK) == 0, "B nonblock client");
        CHECK(::fcntl(afd, F_SETFL, ::fcntl(afd, F_GETFL, 0) | O_NONBLOCK) == 0, "B nonblock accepted");
        expect_reject("path-bound connected seqpacket", cfd);
        int e3 = 0; bool x3 = false;
        CHECK(!validate_output_fd(afd, e3, x3),
              "B accepted endpoint with a named peer must be rejected (errno %d)", e3);
        ::close(nfd); ::close(cfd); ::close(afd);
        ::unlink(addr.sun_path); ::unlink(addr2.sun_path);

        // an alias of the same endpoint must be rejected
        int a[2];
        CHECK(::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, a) == 0, "B alias pair");
        CHECK(::fcntl(a[0], F_SETFL, ::fcntl(a[0], F_GETFL, 0) | O_NONBLOCK) == 0, "B nonblock");
        const int dup_fd = ::dup(a[0]);
        CHECK(dup_fd >= 3, "B dup");
        expect_reject("aliased endpoint", a[0]);
        ::close(dup_fd); ::close(a[0]); ::close(a[1]);

        // low descriptors are refused without touching them
        int e2 = 0; bool x2 = true;
        CHECK(!validate_output_fd(2, e2, x2) && e2 == EINVAL, "B fd 2 refused");
        CHECK(!validate_output_fd(-1, e2, x2) && e2 == EINVAL, "B fd -1 refused");
    }

    // ---- C. atomic round trip, no path writer, one message per record ------
    {
        Pair p;
        CHECK(p.open_pair(), "C pair");
        const int before = open_fd_count();
        SpecTelemetry t;
        CHECK(t.configure(true, 0x1234), "C configure");
        const int fd = p.hand_over();
        CHECK(t.start_output_fd(fd), "C start_output_fd");
        CHECK(open_fd_count() == before, "C telemetry must not open any descriptor");
        CHECK(cloexec(fd), "C CLOEXEC set on the owned fd");
        std::vector<Stream> v;
        Stream s; s.slot = 1; s.gen = 1; s.K = 3; s.verify_rows = 4; s.accept = 3;
        s.emitted = 4; s.committed = 4;
        v.push_back(s);
        run_step(t, 1, 0, v);
        const size_t n = p.drain();
        CHECK(n == 1, "C one step produced %zu messages", n);
        CHECK(p.got.size() == 1 && p.got[0].find("\"event\":\"step\"") != std::string::npos, "C step record");
        const OutputHealth h = t.output_health();
        CHECK(h.records_attempted == 1 && h.records_written == 1 && h.frames_dropped == 0 &&
              h.write_failures == 0, "C ledger after one record");
        CHECK(h.loss_consistent(), "C ledger consistent");
        CHECK(h.bytes_written == p.got[0].size(), "C bytes_written %llu vs record %zu",
              (unsigned long long)h.bytes_written, p.got[0].size());
        t.stop_output();
        CHECK(::fcntl(fd, F_GETFD) < 0 && errno == EBADF, "C stop_output must close the owned fd");
    }

    // ---- D. backpressure: whole-record drops, ledger stays exact ----------
    {
        Pair p;
        CHECK(p.open_pair(), "D pair");
        SpecTelemetry t;
        CHECK(t.configure(true, 0x2222), "D configure");
        CHECK(t.start_output_fd(p.hand_over()), "D start");
        std::vector<Stream> v;
        Stream s; s.slot = 2; s.gen = 1; s.K = 4; s.verify_rows = 5; s.accept = 4;
        s.emitted = 5; s.committed = 5;
        v.push_back(s);
        uint64_t steps = 0;
        for (uint32_t i = 1; i <= 4000 && t.output_health().frames_dropped == 0; ++i) {
            run_step(t, i, 0, v);
            ++steps;
        }
        const OutputHealth h = t.output_health();
        CHECK(h.frames_dropped > 0, "D backpressure must eventually drop whole records");
        CHECK(h.records_written + h.frames_dropped + h.write_failures == h.records_attempted,
              "D attempted == written + dropped + failed");
        CHECK(h.loss_consistent(), "D loss ledger consistent under backpressure");
        CHECK(h.partial_messages == 0, "D seqpacket must never produce a partial message");
        std::printf("D backpressure: %llu steps, written=%llu dropped=%llu bytes=%llu/%llu\n",
                    (unsigned long long)steps, (unsigned long long)h.records_written,
                    (unsigned long long)h.frames_dropped, (unsigned long long)h.bytes_written,
                    (unsigned long long)h.bytes_dropped);
        // after draining, the next record must carry the loss ledger
        p.drain();
        run_step(t, steps + 1, 0, v);
        p.drain();
        CHECK(!p.got.empty(), "D record after drain");
        if (!p.got.empty()) {
            double v1 = -1, v2 = -1;
            CHECK(json_num(p.got.back(), "frames_dropped", v1) && v1 > 0,
                  "D a later record must carry frames_dropped (%g)", v1);
            CHECK(json_num(p.got.back(), "dropped_records", v2) && v2 > 0,
                  "D a later record must carry dropped_records (%g)", v2);
        }
        t.stop_output();
    }

    // ---- E. dead peer: EPIPE, no SIGPIPE, failures counted ----------------
    {
        Pair p;
        CHECK(p.open_pair(), "E pair");
        SpecTelemetry t;
        CHECK(t.configure(true, 0x3333), "E configure");
        CHECK(t.start_output_fd(p.hand_over()), "E start");
        p.close_reader();
        std::vector<Stream> v;
        Stream s; s.slot = 3; s.gen = 1; s.K = 1; s.verify_rows = 2; s.accept = 1;
        s.emitted = 2; s.committed = 2;
        v.push_back(s);
        run_step(t, 1, 0, v);
        const OutputHealth h1 = t.output_health();
        CHECK(h1.write_failures == 1, "E first send must be a write failure (%llu)",
              (unsigned long long)h1.write_failures);
        CHECK(h1.failed && h1.error_errno == EPIPE, "E failed/errno %d", h1.error_errno);
        CHECK(g_sigpipe == 0, "E MSG_NOSIGNAL must not raise SIGPIPE");
        run_step(t, 2, 0, v);
        const OutputHealth h2 = t.output_health();
        CHECK(h2.write_failures == 2 && h2.frames_dropped == 0,
              "E later records keep counting failures (f=%llu d=%llu)",
              (unsigned long long)h2.write_failures, (unsigned long long)h2.frames_dropped);
        CHECK(h2.loss_consistent(), "E ledger consistent with a dead peer");
        // drain is attempted and fails; the in-process snapshot is the only witness
        CHECK(!t.emit_drain_queued(t.total_stats().steps, true), "E drain must fail on a dead peer");
        DiagnosticSnapshot d{};
        CHECK(t.diagnostics(d) && d.final == false, "E diag before stop");
        t.stop_output();
        DiagnosticSnapshot f{};
        CHECK(t.final_diagnostics(f), "E final snapshot readable");
        CHECK(f.final && f.write_failures == 3, "E final snapshot write_failures %llu",
              (unsigned long long)f.write_failures);
        CHECK(f.loss_consistent(), "E final ledger consistent");
        std::printf("E dead peer: attempted=%llu written=%llu failures=%llu errno=%d drain_ok=%d\n",
                    (unsigned long long)f.records_attempted, (unsigned long long)f.records_written,
                    (unsigned long long)f.write_failures, f.error_errno, int(f.drain_ok));
    }

    // ---- F/G. oversize and empty frames -----------------------------------
    {
        Pair p;
        CHECK(p.open_pair(), "F pair");
        SpecTelemetry t;
        CHECK(t.configure(true, 0x4444), "F configure");
        CHECK(t.start_output_fd(p.hand_over()), "F start");
        std::vector<char> big(kMaxRecordBytes + 1, 'x');
        CHECK(!t.emit_raw_frame(big.data(), big.size()), "F oversize frame must be dropped");
        CHECK(!t.emit_raw_frame(nullptr, 0), "F empty frame must be dropped");
        const OutputHealth h = t.output_health();
        CHECK(h.records_attempted == 2 && h.frames_dropped == 2 && h.records_written == 0,
              "F ledger after two bad frames");
        CHECK(h.loss_consistent(), "F ledger consistent after bad frames");
        CHECK(h.bytes_attempted == uint64_t(kMaxRecordBytes + 1) && h.bytes_dropped == h.bytes_attempted,
              "F byte ledger %llu/%llu", (unsigned long long)h.bytes_attempted,
              (unsigned long long)h.bytes_dropped);
        t.stop_output();
    }

    // ---- H. the final snapshot is not final -------------------------------
    {
        Pair p;
        CHECK(p.open_pair(), "H pair");
        SpecTelemetry t;
        CHECK(t.configure(true, 0x5555), "H configure");
        CHECK(t.start_output_fd(p.hand_over()), "H start");
        std::vector<Stream> v;
        Stream s; s.slot = 4; s.gen = 1; s.K = 1; s.verify_rows = 2; s.accept = 1;
        s.emitted = 2; s.committed = 2;
        v.push_back(s);
        run_step(t, 1, 0, v);
        CHECK(t.emit_drain_queued(1, true), "H drain");
        t.stop_output();
        DiagnosticSnapshot a{};
        CHECK(t.final_diagnostics(a), "H final snapshot after stop");
        const uint64_t committed_at_stop = a.committed;
        const uint64_t attempted_at_stop = a.records_attempted;
        // a live worker keeps stepping after the drain/stop pair
        run_step(t, 2, 0, v);
        DiagnosticSnapshot b{};
        CHECK(t.final_diagnostics(b), "H final snapshot after a later step");
        CHECK(b.final, "H final flag stays set");
        CHECK(b.committed > committed_at_stop,
              "H final snapshot mutated: committed %llu -> %llu",
              (unsigned long long)committed_at_stop, (unsigned long long)b.committed);
        CHECK(b.records_attempted > attempted_at_stop, "H final ledger advanced after stop");
        CHECK(!t.emit_drain_queued(2, true), "H a second drain is refused");
        std::printf("H final snapshot mutated after stop: committed %llu -> %llu, attempted %llu -> %llu\n",
                    (unsigned long long)committed_at_stop, (unsigned long long)b.committed,
                    (unsigned long long)attempted_at_stop, (unsigned long long)b.records_attempted);
        t.stop_output();
    }

    // ---- I. diagnostics survive configure(false) --------------------------
    {
        Pair p;
        CHECK(p.open_pair(), "I pair");
        SpecTelemetry t;
        CHECK(t.configure(true, 0x6666), "I configure");
        CHECK(t.start_output_fd(p.hand_over()), "I start");
        std::vector<Stream> v;
        Stream s; s.slot = 5; s.gen = 1; s.K = 1; s.verify_rows = 2; s.accept = 1;
        s.emitted = 2; s.committed = 2;
        v.push_back(s);
        run_step(t, 1, 0, v);
        t.stop_output();
        DiagnosticSnapshot before{};
        CHECK(t.final_diagnostics(before), "I final before disable");
        CHECK(t.configure(false, 0), "I disable");
        CHECK(!t.enabled(), "I disabled");
        DiagnosticSnapshot after{};
        CHECK(t.diagnostics(after), "I snapshot still readable after disable");
        CHECK(after.final && after.committed == before.committed,
              "I snapshot must survive configure(false)");
        CHECK(!t.diagnostics(after) == false, "I diagnostics still succeeds");
    }

    return finish("f02_sink");
}
