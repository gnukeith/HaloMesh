// Deterministic, CPU-only probe of the actual unmodified spec_telemetry.hpp.
//
// Control: finalize_step_sink completes before stop_output (serialized use).
// Non-admissible overlap: stop_output runs while finalize_step_sink is inside
// OutputSink::submit, blocked at the send() boundary. This is the exact ordering
// only an unsupported concurrent engine_release_fabric/run_step pair could create.
// The probe shows (1) stop_output publishes a final snapshot while a frame is in
// flight, (2) the in-flight send is redirected to a reused descriptor, and
// (3) finalize_step_sink rewrites the terminal snapshot after stop_output returned.
#include "spec_telemetry.hpp"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

using namespace hmrt::spec_telem;

namespace {

int g_failures = 0;
void require(bool cond, const char* what) {
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

bool make_seqpacket(int fds[2]) {
    return ::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) == 0;
}

std::string drain_now(int fd) {
    std::string out;
    for (;;) {
        char buf[70000];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            out.append(buf, size_t(n));
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    return out;
}

void prepare_step(SpecTelemetry& t) {
    t.begin_step_at(1'000'000u);
    t.begin_plan(1u);
    require(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u), "add_stream");
    require(t.complete_plain(0u, 1u, false, 1u), "complete_plain");
}

std::mutex g_gate_mu;
std::condition_variable g_gate_cv;
bool g_block_send = false;
bool g_entered_send = false;
bool g_release_send = false;
ssize_t g_send_rc = -999;
int g_send_errno = 0;

extern "C" ssize_t __real_send(int fd, const void* buf, size_t len, int flags);

extern "C" ssize_t __wrap_send(int fd, const void* buf, size_t len, int flags) {
    {
        std::unique_lock<std::mutex> lk(g_gate_mu);
        if (g_block_send) {
            g_entered_send = true;
            g_gate_cv.notify_all();
            g_gate_cv.wait(lk, [] { return g_release_send; });
        }
    }
    errno = 0;
    const ssize_t rc = __real_send(fd, buf, len, flags);
    const int err = errno;
    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        g_send_rc = rc;
        g_send_errno = err;
    }
    return rc;
}

void serialized_control() {
    int p[2];
    require(make_seqpacket(p), "control socketpair");
    SpecTelemetry t;
    require(t.configure(true, 0x64646464ULL), "control configure");
    require(t.start_output_fd(p[1]), "control start_output_fd");
    prepare_step(t);
    require(t.finalize_step_sink(1u, 0, 2'000'000u), "control finalize_step_sink");
    const std::string frame = drain_now(p[0]);
    require(frame.find("\"schema\":\"halomesh.spec_telemetry.v1\"") != std::string::npos,
            "control frame delivered");
    require(frame.find("\"event\":\"step\"") != std::string::npos, "control step event");
    t.stop_output();
    DiagnosticSnapshot fin;
    require(t.final_diagnostics(fin), "control final diagnostics");
    require(fin.final && !fin.active, "control final snapshot");
    require(fin.records_attempted == 1u && fin.records_written == 1u,
            "control delivery ledger");
    require(fin.loss_consistent(), "control loss consistency");
    require(fin.post_final_publishes == 0u, "control no post-final publish");
    ::close(p[0]);
    std::printf("overlap_probe serialized_control: delivered=1 final_consistent=1\n");
}

void non_admissible_overlap() {
    int p[2];
    require(make_seqpacket(p), "overlap socketpair");
    const int cached_fd = p[1];
    SpecTelemetry t;
    require(t.configure(true, 0x64646465ULL), "overlap configure");
    require(t.start_output_fd(p[1]), "overlap start_output_fd");
    prepare_step(t);

    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        g_block_send = true;
        g_entered_send = false;
        g_release_send = false;
        g_send_rc = -999;
        g_send_errno = 0;
    }
    bool finalize_ok = false;
    std::thread writer([&] {
        finalize_ok = t.finalize_step_sink(1u, 0, 2'000'000u);
    });
    {
        std::unique_lock<std::mutex> lk(g_gate_mu);
        require(g_gate_cv.wait_for(lk, std::chrono::seconds(5),
                                   [] { return g_entered_send; }),
                "writer reached send boundary");
    }

    // This is engine_release_fabric's stop_output while run_step's sink submit is
    // still in flight (only reachable in the unadmitted concurrent ordering).
    t.stop_output();
    {
        DiagnosticSnapshot at_stop;
        require(t.final_diagnostics(at_stop), "stop-time final diagnostics");
        require(at_stop.final && !at_stop.active, "stop-time final snapshot");
        require(at_stop.records_attempted == 1u && at_stop.records_written == 0u,
                "stop-time in-flight ledger");
        require(!at_stop.loss_consistent(),
                "stop-time snapshot is not loss-consistent while send is in flight");
        require(at_stop.post_final_publishes == 0u, "stop-time post-final count");
    }

    // Reuse the closed descriptor number for an unrelated endpoint.
    int q[2];
    require(make_seqpacket(q), "unrelated socketpair");
    if (q[0] != cached_fd) {
        require(::dup2(q[0], cached_fd) == cached_fd, "dup2 onto cached fd");
    }
    const bool alias_exact = (q[0] == cached_fd);
    require(alias_exact || ::fcntl(cached_fd, F_GETFD) >= 0, "cached fd reused");

    {
        std::lock_guard<std::mutex> lk(g_gate_mu);
        g_release_send = true;
    }
    g_gate_cv.notify_all();
    writer.join();
    require(finalize_ok, "overlapped finalize completed after stop_output");
    require(g_send_rc > 0, "overlapped send reached reused fd");
    const std::string stolen = drain_now(q[1]);
    require(stolen.find("\"event\":\"step\"") != std::string::npos,
            "telemetry frame delivered to unrelated reused descriptor");
    const std::string original = drain_now(p[0]);
    require(original.empty(), "original telemetry reader received nothing");

    DiagnosticSnapshot after;
    require(t.final_diagnostics(after), "post-join final diagnostics");
    require(after.final && !after.active, "post-join final snapshot flag");
    require(after.records_attempted == 1u && after.records_written == 1u,
            "post-join final ledger rewritten after stop_output");
    require(after.post_final_publishes == 1u, "post-final publish counted");
    require(after.loss_consistent(),
            "post-join terminal snapshot overwritten to a consistent view");

    ::close(p[0]);
    if (q[0] != cached_fd) ::close(cached_fd);
    ::close(q[0]);
    ::close(q[1]);
    std::printf("overlap_probe non_admissible_overlap: "
                "stop_time_loss_inconsistent=1 reused_fd=1 stolen_frame=1 "
                "post_final_publishes=%llu\n",
                static_cast<unsigned long long>(after.post_final_publishes));
}

} // namespace

int main() {
    serialized_control();
    non_admissible_overlap();
    if (g_failures) {
        std::fprintf(stderr, "%d overlap_probe check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all telemetry_overlap_probe checks passed\n");
    return 0;
}
