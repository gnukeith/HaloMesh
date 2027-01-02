#ifndef HM_SPEC_TELEMETRY_HPP
#define HM_SPEC_TELEMETRY_HPP

// Opt-in rank-0 speculative decode telemetry (HALOMESH_SPEC_TELEMETRY=1).
//
// Output contract: telemetry takes exclusive ownership of an inherited,
// already nonblocking descriptor passed in HALOMESH_SPEC_TELEMETRY_FD. It never
// opens a path, never touches stderr flags or stdio locks, and never spawns a
// writer thread. Every record is one compact JSONL frame. Backpressure drops
// whole frames (or the unread suffix of a partial large frame), never blocks
// the inference path, and is reported both in JSON and via output_health().
//
// Disabled telemetry is a pointer check: no clock, no heap allocation, no
// verifier bookkeeping and no output formatting.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace hmrt::spec_telem {

inline constexpr uint32_t kMaxK = 16u;
inline constexpr uint32_t kMaxSlots = 256u;
inline constexpr uint32_t kMaxSlotGens = 256u;
inline constexpr uint32_t kBucketCount = 5u;
inline constexpr uint64_t kEmitEverySteps = 128u;
inline constexpr size_t kMaxRecordBytes = 262144u;
inline constexpr size_t kInlineAggregateBytes = 12288u;
inline constexpr uint32_t kShutdownFlushMs = 25u;
inline constexpr uint32_t kMaxDrainWrites = 8u;

enum class Phase : uint8_t { None = 0, Draft = 1, Verify = 2, Rollback = 3, Proposal = 4 };

enum class StreamOutcome : uint8_t {
    Plain = 0,
    AllAccepted = 1,
    Rejected = 2,
    Truncated = 3,
    Cancelled = 4,
    Failed = 5,
};

enum class StopReason : uint8_t { None = 0, Eos = 1, Remaining = 2, Other = 3 };

enum class DraftSource : uint8_t {
    None = 0,
    Suffix = 1,
    External = 2,
    DSpark = 3,
    DFly = 4,
    DSpine2 = 5,
};

enum class EmitReason : uint8_t { Periodic = 0, Drain = 1, Teardown = Drain };

struct Counts {
    uint64_t steps = 0;
    uint64_t decode_steps = 0;
    uint64_t decode_streams = 0;
    uint64_t spec_streams = 0;
    uint64_t plain_streams = 0;
    uint64_t proposed = 0;
    uint64_t reached = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t verify_rows = 0;
    uint64_t wasted_verify_rows = 0;
    uint64_t all_accepted = 0;
    uint64_t rejected = 0;
    uint64_t truncated = 0;
    uint64_t plain = 0;
    uint64_t cancelled = 0;
    uint64_t failed_streams = 0;
    uint64_t failed_steps = 0;
    uint64_t draft_ns = 0;
    uint64_t proposal_ns = 0;
    uint64_t verify_ns = 0;
    uint64_t rollback_ns = 0;
    uint64_t wall_ns = 0;
};

inline double safe_div(double a, double b);

struct TotalStats : Counts {
    uint64_t proposed_by_pos[kMaxK]{};
    uint64_t reached_by_pos[kMaxK]{};
    uint64_t accepted_by_pos[kMaxK]{};
    uint64_t rejection_depth_hist[kMaxK]{};
    uint64_t pos_overflow_proposed = 0;
    uint64_t pos_overflow_reached = 0;
    uint64_t pos_overflow_accepted = 0;
    uint64_t rejection_depth_overflow = 0;
};

struct SlotStats {
    uint64_t steps = 0;
    uint64_t spec_streams = 0;
    uint64_t plain_streams = 0;
    uint64_t proposed = 0;
    uint64_t reached = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t verify_rows = 0;
    uint64_t wasted_verify_rows = 0;
    uint64_t all_accepted = 0;
    uint64_t rejected = 0;
    uint64_t truncated = 0;
    uint64_t plain = 0;
    uint64_t cancelled = 0;
    uint64_t failed_streams = 0;
};

struct SlotGenStats : SlotStats {
    uint32_t slot = 0;
    uint64_t alloc_gen = 0;
};

struct VerifyObservation {
    uint32_t reached = 0;
    uint32_t accepted = 0;
    uint32_t committed = 0;
    uint32_t verify_rows = 0;
    uint32_t reject_depth = 0;
    StreamOutcome outcome = StreamOutcome::Plain;
    StopReason stop = StopReason::None;
};

// Host-side verifier verdict, including sampled rejections whose residual
// correction token happens to equal the rejected draft.
struct VerifierDecision {
    bool valid = false;
    bool rejected = false;
    uint32_t accepted = 0;
};

struct OutputHealth {
    bool configured = false;
    bool active = false;
    bool failed = false;
    int error_errno = 0;
    uint64_t records_written = 0;
    uint64_t frames_dropped = 0;
    uint64_t write_failures = 0;
    uint64_t truncated_frames = 0;
    uint64_t bytes_written = 0;
    uint64_t pending_bytes = 0;
    uint64_t pending_discarded_bytes = 0;

    uint64_t dropped_records() const { return frames_dropped + write_failures; }
};

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b
               ? std::numeric_limits<uint64_t>::max()
               : a + b;
}

inline uint64_t delta_ns(uint64_t start, uint64_t end) {
    return end > start ? end - start : 0u;
}

inline uint64_t steady_now_ns(void *) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return ns > 0 ? static_cast<uint64_t>(ns) : 0u;
}

inline uint64_t now_ns() { return steady_now_ns(nullptr); }

inline double safe_div(double a, double b) {
    if (!(b > 0.0) || !std::isfinite(a) || !std::isfinite(b)) return 0.0;
    const double v = a / b;
    return std::isfinite(v) ? v : 0.0;
}

inline double ns_to_ms(uint64_t ns) { return static_cast<double>(ns) / 1'000'000.0; }

inline double rate_per_ms(uint64_t count, uint64_t ns) {
    if (!ns) return 0.0;
    return safe_div(static_cast<double>(count) / (static_cast<double>(ns) / 1'000'000.0), 1.0);
}

inline bool parse_flag(const char *value, bool &out) {
    if (!value) {
        out = false;
        return true;
    }
    if (value[0] == '0' && value[1] == '\0') {
        out = false;
        return true;
    }
    if (value[0] == '1' && value[1] == '\0') {
        out = true;
        return true;
    }
    return false;
}

// Strict decimal fd parser. Telemetry only accepts an inherited dedicated
// descriptor (fd >= 3) that is already O_NONBLOCK; no path is ever opened.
inline bool parse_fd_value(const char *value, int &fd, bool &present) {
    if (!value) {
        present = false;
        return true;
    }
    present = true;
    if (!value[0] || value[0] == '0') return false;
    int64_t v = 0;
    for (const char *p = value; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + (*p - '0');
        if (v > 1'000'000) return false;
    }
    if (v < 3 || v > std::numeric_limits<int>::max()) return false;
    fd = static_cast<int>(v);
    return true;
}

// Complete startup validation: enabled rank 0 requires an explicit fd, while a
// stray fd with telemetry off is rejected instead of silently ignored.
inline bool parse_output_config(const char *flag_value, const char *fd_value, bool rank0,
                                bool &enabled, int &fd) {
    bool present = false;
    enabled = false;
    fd = -1;
    if (!parse_flag(flag_value, enabled)) return false;
    if (!parse_fd_value(fd_value, fd, present)) return false;
    if (present && !enabled) return false;
    if (enabled && rank0 && !present) return false;
    return true;
}

inline uint64_t splitmix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t anonymous_run_id(uint64_t entropy) { return splitmix64(entropy); }

inline bool row_emitting(uint32_t row_flags) { return (row_flags & 2u) != 0u; }

inline bool should_emit_periodic(uint64_t engine_steps) {
    return engine_steps != 0u && (engine_steps % kEmitEverySteps) == 0u;
}

inline uint32_t concurrency_bucket(uint32_t s) {
    if (s <= 1u) return 0u;
    if (s == 2u) return 1u;
    if (s <= 4u) return 2u;
    if (s <= 8u) return 3u;
    return 4u;
}

inline const char *outcome_name(StreamOutcome o) {
    switch (o) {
    case StreamOutcome::Plain: return "plain";
    case StreamOutcome::AllAccepted: return "all_accepted";
    case StreamOutcome::Rejected: return "rejected";
    case StreamOutcome::Truncated: return "truncated";
    case StreamOutcome::Cancelled: return "cancelled";
    case StreamOutcome::Failed: return "failed";
    }
    return "failed";
}

inline const char *stop_name(StopReason s) {
    switch (s) {
    case StopReason::None: return "none";
    case StopReason::Eos: return "eos";
    case StopReason::Remaining: return "remaining";
    case StopReason::Other: return "other";
    }
    return "other";
}

inline const char *source_name(DraftSource s) {
    switch (s) {
    case DraftSource::None: return "none";
    case DraftSource::Suffix: return "suffix";
    case DraftSource::External: return "external";
    case DraftSource::DSpark: return "dspark";
    case DraftSource::DFly: return "dfly";
    case DraftSource::DSpine2: return "dspine2";
    }
    return "none";
}

// Compare the actual committed decode tokens against the actual proposed draft tokens.
// Token values never leave this function; only counts and an outcome classification do.
inline VerifyObservation observe_verify_decision(const uint32_t *drafts, uint32_t draft_count,
                                                 const uint32_t *emitted, uint32_t committed_count,
                                                 uint32_t verify_rows, uint32_t remaining,
                                                 uint32_t eos_token_id,
                                                 const VerifierDecision *decision = nullptr) {
    VerifyObservation out;
    out.verify_rows = verify_rows;
    const uint32_t k = std::min(draft_count, verify_rows > 0u ? verify_rows - 1u : 0u);
    const uint32_t committed = std::min(committed_count, verify_rows);
    out.committed = committed;
    if (!k) {
        out.outcome = StreamOutcome::Plain;
        out.stop = StopReason::None;
        return out;
    }
    if (decision && decision->valid) {
        const uint32_t accepted = std::min(decision->accepted, k);
        if (decision->rejected && accepted < k) {
            out.accepted = accepted;
            out.reached = accepted + 1u;
            out.reject_depth = accepted;
            out.outcome = StreamOutcome::Rejected;
            out.stop = (eos_token_id && committed > accepted && emitted &&
                        emitted[accepted] == eos_token_id)
                           ? StopReason::Eos
                           : StopReason::None;
            return out;
        }
        out.accepted = accepted;
        out.reached = accepted;
        if (accepted == k && committed == k + 1u) {
            out.outcome = StreamOutcome::AllAccepted;
            out.stop = StopReason::None;
            return out;
        }
        out.outcome = StreamOutcome::Truncated;
        if (eos_token_id && committed > 0u && emitted &&
            emitted[committed - 1u] == eos_token_id) {
            out.stop = StopReason::Eos;
        } else if (remaining != std::numeric_limits<uint32_t>::max() && committed >= remaining) {
            out.stop = StopReason::Remaining;
        } else {
            out.stop = StopReason::Other;
        }
        return out;
    }
    uint32_t matched = 0;
    bool rejected = false;
    while (matched < std::min(k, committed)) {
        if (!drafts || !emitted || emitted[matched] != drafts[matched]) {
            rejected = true;
            break;
        }
        ++matched;
    }
    if (rejected) {
        out.accepted = matched;
        out.reached = matched + 1u;
        out.reject_depth = matched;
        out.outcome = StreamOutcome::Rejected;
        out.stop = (eos_token_id && committed > 0u && emitted &&
                    emitted[matched] == eos_token_id)
                       ? StopReason::Eos
                       : StopReason::None;
        return out;
    }
    out.accepted = matched;
    out.reached = matched;
    if (committed == k + 1u) {
        out.outcome = StreamOutcome::AllAccepted;
        out.stop = StopReason::None;
        return out;
    }
    out.outcome = StreamOutcome::Truncated;
    if (eos_token_id && committed > 0u && emitted && emitted[committed - 1u] == eos_token_id) {
        out.stop = StopReason::Eos;
    } else if (remaining != std::numeric_limits<uint32_t>::max() && committed >= remaining) {
        out.stop = StopReason::Remaining;
    } else {
        out.stop = StopReason::Other;
    }
    return out;
}

inline VerifierDecision decision_from_tokens(const uint32_t *drafts, uint32_t draft_count,
                                             const uint32_t *emitted, uint32_t committed) {
    VerifierDecision d;
    d.valid = true;
    const uint32_t limit = std::min(draft_count, committed);
    for (uint32_t r = 0; r < limit; ++r) {
        if (!drafts || !emitted || emitted[r] != drafts[r]) {
            d.rejected = true;
            return d;
        }
        ++d.accepted;
    }
    return d;
}

struct PendingStream {
    uint32_t slot = 0;
    uint32_t proposed = 0;
    uint32_t verify_rows = 0;
    uint32_t reached = 0;
    uint32_t accepted = 0;
    uint32_t committed = 0;
    uint32_t reject_depth = 0;
    uint64_t alloc_gen = 0;
    uint8_t outcome = 0;
    uint8_t stop = 0;
    uint8_t source = 0;
    bool greedy = false;
    bool rollback = false;
    bool pending = false;
    bool cancel_record = false;
};

struct StepScratch {
    uint64_t start_ns = 0;
    uint64_t step_seq = 0;
    uint64_t draft_ns = 0;
    uint64_t proposal_ns = 0;
    uint64_t verify_ns = 0;
    uint64_t rollback_ns = 0;
    uint64_t wall_ns = 0;
    uint32_t plan_rows = 0;
    uint32_t decode_count = 0;
    uint32_t cancel_count = 0;
    uint32_t record_count = 0;
    uint32_t max_pos = 0;
    bool active = false;
    bool draft_work = false;
    PendingStream rec[kMaxSlots]{};
    uint64_t proposed_by_pos[kMaxK]{};
    uint64_t reached_by_pos[kMaxK]{};
    uint64_t accepted_by_pos[kMaxK]{};
    uint64_t rejection_depth_hist[kMaxK]{};
    uint64_t overflow_proposed = 0;
    uint64_t overflow_reached = 0;
    uint64_t overflow_accepted = 0;
    uint64_t rejection_depth_overflow = 0;
};

struct LineBuffer {
    std::unique_ptr<char[]> storage;
    char *data = nullptr;
    size_t size = 0;
    bool overflow = false;

    LineBuffer() = default;
    LineBuffer(const LineBuffer &) = delete;
    LineBuffer &operator=(const LineBuffer &) = delete;

    void ensure() {
        if (!storage) storage.reset(new (std::nothrow) char[kMaxRecordBytes]);
        data = storage.get();
        if (!data) overflow = true;
    }
    void clear() {
        ensure();
        size = 0;
        overflow = data == nullptr;
    }
    void append(const char *s, size_t n) {
        if (overflow) return;
        if (n > kMaxRecordBytes - size) {
            overflow = true;
            return;
        }
        std::memcpy(data + size, s, n);
        size += n;
    }
    void put(char c) {
        if (overflow) return;
        if (size >= kMaxRecordBytes) {
            overflow = true;
            return;
        }
        data[size++] = c;
    }
    void puts(const char *s) { append(s, std::strlen(s)); }
    __attribute__((format(printf, 2, 3))) void printf(const char *fmt, ...) {
        if (overflow) return;
        const size_t rem = kMaxRecordBytes - size;
        va_list ap;
        va_start(ap, fmt);
        const int need = std::vsnprintf(data + size, rem, fmt, ap);
        va_end(ap);
        if (need < 0 || size_t(need) >= rem) {
            overflow = true;
            return;
        }
        size += size_t(need);
    }
};

inline bool validate_output_fd(int fd, int &err, bool &is_socket) {
    err = 0;
    is_socket = false;
    if (fd < 3) {
        err = EINVAL;
        return false;
    }
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl < 0) {
        err = errno;
        return false;
    }
    if (!(fl & O_NONBLOCK)) {
        err = EINVAL;
        return false;
    }
    if ((fl & O_ACCMODE) == O_RDONLY) {
        err = EBADF;
        return false;
    }
    if (::fcntl(fd, F_GETFD) < 0) {
        err = errno;
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = errno;
        return false;
    }
    if (S_ISDIR(st.st_mode)) {
        err = EISDIR;
        return false;
    }
    is_socket = S_ISSOCK(st.st_mode);
    return true;
}

// Block SIGPIPE around a pipe/FIFO write and consume the synthetic signal on
// EPIPE. The writer thread's mask is restored before returning, and no process
// wide signal disposition is changed (no forced exit on a vanished reader).
inline ssize_t safe_fd_write(int fd, bool is_socket, const char *p, size_t n) {
    if (is_socket) return ::send(fd, p, n, MSG_NOSIGNAL);
    sigset_t block, old;
    sigemptyset(&block);
    sigaddset(&block, SIGPIPE);
    const bool masked = ::pthread_sigmask(SIG_BLOCK, &block, &old) == 0;
    const ssize_t w = ::write(fd, p, n);
    const int saved = errno;
    if (w < 0 && saved == EPIPE && masked) {
        struct timespec ts { 0, 0 };
        while (::sigtimedwait(&block, nullptr, &ts) < 0 && errno == EINTR) {}
    }
    if (masked) (void)::pthread_sigmask(SIG_SETMASK, &old, nullptr);
    errno = saved;
    return w;
}

// No background thread: direct nonblocking frames. A partial large frame keeps
// only its unread suffix until the next event (or bounded stop drain); until it
// finishes, new records are dropped whole and counted. Small frames fit in
// PIPE_BUF and are atomically accepted or EAGAIN-dropped.
struct OutputSink {
    int fd = -1;
    bool active = false;
    bool owns_fd = false;
    bool failed = false;
    bool ever_configured = false;
    bool is_socket = false;
    int error_errno = 0;
    uint64_t records_written = 0;
    uint64_t frames_dropped = 0;
    uint64_t write_failures = 0;
    uint64_t truncated_frames = 0;
    uint64_t bytes_written = 0;
    uint64_t pending_discarded = 0;
    std::unique_ptr<char[]> pending;
    size_t pending_off = 0;
    size_t pending_len = 0;

    ~OutputSink() { shutdown(0, false); }

    OutputSink() = default;
    OutputSink(const OutputSink &) = delete;
    OutputSink &operator=(const OutputSink &) = delete;

    void reset() {
        shutdown(0, true);
        fd = -1;
        active = false;
        owns_fd = false;
        failed = false;
        ever_configured = false;
        is_socket = false;
        error_errno = 0;
        records_written = 0;
        frames_dropped = 0;
        write_failures = 0;
        truncated_frames = 0;
        bytes_written = 0;
        pending_discarded = 0;
        pending.reset();
        pending_off = 0;
        pending_len = 0;
    }

    void ensure_pending() {
        if (!pending) pending.reset(new (std::nothrow) char[kMaxRecordBytes]);
    }

    void note_failure(int err) {
        if (!failed) {
            failed = true;
            error_errno = err ? err : EIO;
        } else if (!error_errno) {
            error_errno = err ? err : EIO;
        }
        ++write_failures;
    }

    void note_drop() { ++frames_dropped; }

    bool start(int new_fd) {
        int err = 0;
        bool sock = false;
        if (active) shutdown(0, true);
        if (!validate_output_fd(new_fd, err, sock)) {
            failed = false;
            error_errno = err;
            ever_configured = false;
            return false;
        }
        fd = new_fd;
        active = true;
        owns_fd = true;
        failed = false;
        error_errno = 0;
        ever_configured = true;
        is_socket = sock;
        records_written = 0;
        frames_dropped = 0;
        write_failures = 0;
        truncated_frames = 0;
        bytes_written = 0;
        pending_discarded = 0;
        pending_off = 0;
        pending_len = 0;
        return true;
    }

    bool drain_pending() {
        unsigned writes = 0;
        while (pending_len > 0 && writes < kMaxDrainWrites) {
            const ssize_t w = safe_fd_write(fd, is_socket, pending.get() + pending_off,
                                            pending_len);
            if (w > 0) {
                bytes_written += uint64_t(w);
                pending_off += size_t(w);
                pending_len -= size_t(w);
                ++writes;
                if (pending_len == 0) {
                    pending_off = 0;
                    ++records_written;
                }
                continue;
            }
            const int e = w == 0 ? EIO : errno;
            if (w < 0 && e == EINTR) continue;
            if (w < 0 && (e == EAGAIN || e == EWOULDBLOCK)) break;
            ++truncated_frames;
            note_failure(e);
            pending_len = 0;
            pending_off = 0;
            return false;
        }
        return !failed;
    }

    bool write_new(const char *data, size_t n) {
        size_t sent = 0;
        unsigned retries = 0;
        while (sent < n) {
            const ssize_t w = safe_fd_write(fd, is_socket, data + sent, n - sent);
            if (w > 0) {
                bytes_written += uint64_t(w);
                sent += size_t(w);
                if (sent == n) {
                    ++records_written;
                    return true;
                }
                continue;
            }
            int e = w == 0 ? EIO : errno;
            if (w < 0 && e == EINTR && ++retries < 4) continue;
            if (w < 0 && (e == EAGAIN || e == EWOULDBLOCK)) {
                if (sent == 0) {
                    ++frames_dropped;
                    return false;
                }
                const size_t rem = n - sent;
                ensure_pending();
                if (!pending || rem > kMaxRecordBytes) {
                    ++truncated_frames;
                    note_failure(ENOMEM);
                    return false;
                }
                std::memcpy(pending.get(), data + sent, rem);
                pending_off = 0;
                pending_len = rem;
                return false;
            }
            if (sent > 0) ++truncated_frames;
            note_failure(e);
            return false;
        }
        return true;
    }

    bool submit(const char *data, size_t n) {
        if (!data || n == 0 || n > kMaxRecordBytes) {
            ++frames_dropped;
            return false;
        }
        if (!active) {
            ++frames_dropped;
            return false;
        }
        if (failed) {
            note_failure(error_errno);
            return false;
        }
        if (pending_len > 0) {
            if (!drain_pending()) return false;
            if (pending_len > 0) {
                ++frames_dropped;
                return false;
            }
        }
        return write_new(data, n);
    }

    // Bounded shutdown: try to finish the unread suffix, poll at most
    // deadline_ms, then discard only that suffix and report it.
    void shutdown(uint32_t deadline_ms, bool close_fd) {
        if (active && pending_len > 0 && !failed) {
            (void)drain_pending();
            if (pending_len > 0 && !failed && deadline_ms > 0) {
                using namespace std::chrono;
                const auto deadline =
                    steady_clock::now() + milliseconds(deadline_ms);
                for (;;) {
                    const auto left = duration_cast<milliseconds>(deadline - steady_clock::now());
                    if (left.count() <= 0) break;
                    struct pollfd pfd { fd, POLLOUT, 0 };
                    const int pr = ::poll(&pfd, 1, int(left.count()));
                    if (pr < 0 && errno == EINTR) continue;
                    if (pr < 0) break;
                    (void)drain_pending();
                    if (pending_len == 0 || failed) break;
                    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) break;
                }
            }
            if (pending_len > 0) {
                ++frames_dropped;
                ++truncated_frames;
                pending_discarded += uint64_t(pending_len);
                pending_len = 0;
                pending_off = 0;
            }
        }
        if (close_fd && owns_fd && fd >= 0) {
            (void)::close(fd);
            owns_fd = false;
        }
        active = false;
        fd = -1;
        owns_fd = false;
    }

    OutputHealth health() const {
        OutputHealth h;
        h.configured = ever_configured;
        h.active = active;
        h.failed = failed;
        h.error_errno = error_errno;
        h.records_written = records_written;
        h.frames_dropped = frames_dropped;
        h.write_failures = write_failures;
        h.truncated_frames = truncated_frames;
        h.bytes_written = bytes_written;
        h.pending_bytes = uint64_t(pending_len);
        h.pending_discarded_bytes = pending_discarded;
        return h;
    }
};

struct SpecState {
    using ClockFn = uint64_t (*)(void *);
    ClockFn clock = &steady_now_ns;
    void *clock_ctx = nullptr;

    TotalStats total{};
    SlotStats slots[kMaxSlots]{};
    SlotGenStats slot_gens[kMaxSlotGens]{};
    uint32_t slot_gen_count = 0;
    uint64_t slot_gen_overflow = 0;
    Counts by_s[kMaxSlots + 1]{};
    Counts buckets[kBucketCount]{};
    StepScratch scratch{};
    uint32_t max_proposed_seen = 0;
    uint64_t step_seq = 0;
    uint64_t run_id = 0;
    uint64_t invalid_streams = 0;
    uint64_t invariant_clamps = 0;
    bool drain_emitted = false;
    LineBuffer work_buf{};
    OutputSink sink{};

    ~SpecState() { sink.shutdown(0, true); }

    uint64_t now() const { return clock ? clock(clock_ctx) : 0u; }

    bool write_file_line(FILE *out, const char *data, size_t size) {
        if (!out || !data || !size) return false;
        errno = 0;
        const size_t wrote = std::fwrite(data, 1, size, out);
        const int flush_rc = std::fflush(out);
        const bool ok = wrote == size && flush_rc == 0 && std::ferror(out) == 0;
        if (!ok) {
            const int e = errno;
            sink.note_failure(e ? e : EIO);
        } else {
            ++sink.records_written;
        }
        return ok;
    }

    void reset_stats() {
        total = TotalStats{};
        std::fill_n(slots, kMaxSlots, SlotStats{});
        std::fill_n(slot_gens, kMaxSlotGens, SlotGenStats{});
        slot_gen_count = 0;
        slot_gen_overflow = 0;
        std::fill_n(by_s, kMaxSlots + 1u, Counts{});
        std::fill_n(buckets, kBucketCount, Counts{});
        scratch = StepScratch{};
        max_proposed_seen = 0;
        step_seq = 0;
        run_id = 0;
        invalid_streams = 0;
        invariant_clamps = 0;
        drain_emitted = false;
    }

    uint64_t phase_ns(Phase phase) const {
        switch (phase) {
        case Phase::Draft: return scratch.draft_ns - std::min(scratch.draft_ns, scratch.proposal_ns);
        case Phase::Proposal: return scratch.proposal_ns;
        case Phase::Verify: return scratch.verify_ns;
        case Phase::Rollback: return scratch.rollback_ns;
        case Phase::None: break;
        }
        return 0;
    }

    void begin_step_at(uint64_t start_ns) {
        scratch = StepScratch{};
        scratch.active = true;
        scratch.start_ns = start_ns;
        scratch.step_seq = ++step_seq;
    }

    void begin_step() { begin_step_at(now()); }

    void begin_plan(uint32_t rows) {
        if (!scratch.active) return;
        scratch.plan_rows = rows;
    }

    bool add_stream(uint32_t slot, uint32_t proposed, uint32_t verify_rows, bool greedy,
                    DraftSource source, uint64_t alloc_gen = 0) {
        if (!scratch.active) return false;
        if (slot >= kMaxSlots || scratch.record_count >= kMaxSlots) {
            ++invalid_streams;
            return false;
        }
        PendingStream &r = scratch.rec[scratch.record_count++];
        r = PendingStream{};
        r.slot = slot;
        r.alloc_gen = alloc_gen;
        r.proposed = proposed;
        r.verify_rows = verify_rows;
        r.greedy = greedy;
        r.source = static_cast<uint8_t>(source);
        r.pending = true;
        ++scratch.decode_count;
        return true;
    }

    void note_cancel(int slot, uint64_t alloc_gen = 0) {
        if (!scratch.active) return;
        if (scratch.record_count >= kMaxSlots) {
            ++invalid_streams;
            return;
        }
        PendingStream &r = scratch.rec[scratch.record_count++];
        r = PendingStream{};
        r.slot = (slot >= 0 && uint32_t(slot) < kMaxSlots) ? uint32_t(slot)
                                                           : std::numeric_limits<uint32_t>::max();
        r.alloc_gen = alloc_gen;
        r.outcome = static_cast<uint8_t>(StreamOutcome::Cancelled);
        r.cancel_record = true;
        ++scratch.cancel_count;
    }

    bool complete_stream(uint32_t slot, const VerifyObservation &obs, bool rollback,
                         uint64_t alloc_gen = 0) {
        if (!scratch.active) return false;
        PendingStream *found = nullptr;
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            auto &r = scratch.rec[i];
            if (r.pending && !r.cancel_record && r.slot == slot &&
                r.alloc_gen == alloc_gen) {
                found = &r;
                break;
            }
        }
        if (!found) return false;
        auto &r = *found;
        const uint32_t proposed = r.proposed;
        const uint32_t verify_rows = r.verify_rows;
        uint32_t reached = std::min(obs.reached, proposed);
        if (reached != obs.reached) ++invariant_clamps;
        uint32_t accepted = std::min(obs.accepted, reached);
        if (accepted != obs.accepted) ++invariant_clamps;
        uint32_t committed = std::min(obs.committed, verify_rows);
        if (committed != obs.committed) ++invariant_clamps;
        if (accepted > committed) {
            accepted = committed;
            ++invariant_clamps;
        }
        StreamOutcome outcome = obs.outcome;
        StopReason stop = obs.stop;
        uint32_t depth = obs.reject_depth;
        if (proposed == 0u) {
            if (outcome != StreamOutcome::Plain || reached != 0u || accepted != 0u) {
                outcome = StreamOutcome::Plain;
                reached = 0u;
                accepted = 0u;
                ++invariant_clamps;
            }
            depth = 0u;
            stop = StopReason::None;
        } else {
            const bool all_ok = accepted == proposed && reached == proposed &&
                                committed == proposed + 1u && committed <= verify_rows;
            const bool reject_ok = accepted < proposed && reached == accepted + 1u &&
                                   committed == accepted + 1u;
            const bool trunc_ok = accepted == reached && committed == accepted &&
                                  committed <= proposed;
            if (all_ok) {
                if (outcome != StreamOutcome::AllAccepted) ++invariant_clamps;
                outcome = StreamOutcome::AllAccepted;
                depth = 0u;
                stop = StopReason::None;
            } else if (outcome == StreamOutcome::Rejected && reject_ok) {
                depth = accepted;
            } else if (trunc_ok) {
                if (outcome != StreamOutcome::Truncated) ++invariant_clamps;
                outcome = StreamOutcome::Truncated;
                depth = 0u;
            } else if (reject_ok) {
                outcome = StreamOutcome::Rejected;
                depth = accepted;
                stop = obs.stop;
                ++invariant_clamps;
            } else {
                outcome = StreamOutcome::Truncated;
                reached = accepted;
                committed = accepted;
                depth = 0u;
                ++invariant_clamps;
            }
        }
        r.reached = reached;
        r.accepted = accepted;
        r.committed = committed;
        r.reject_depth = depth;
        r.outcome = static_cast<uint8_t>(outcome);
        r.stop = static_cast<uint8_t>(stop);
        r.rollback = rollback;
        r.pending = false;
        return true;
    }

    bool complete_plain(uint32_t slot, uint32_t committed, bool rollback = false,
                        uint64_t alloc_gen = 0) {
        VerifyObservation obs;
        obs.committed = committed;
        obs.outcome = StreamOutcome::Plain;
        obs.stop = StopReason::None;
        return complete_stream(slot, obs, rollback, alloc_gen);
    }

    void add_phase_ns(Phase phase, uint64_t ns) {
        if (!scratch.active) return;
        switch (phase) {
        case Phase::Draft:
            scratch.draft_ns = sat_add(scratch.draft_ns, ns);
            scratch.draft_work = true;
            break;
        case Phase::Proposal:
            scratch.draft_ns = sat_add(scratch.draft_ns, ns);
            scratch.proposal_ns = sat_add(scratch.proposal_ns, ns);
            scratch.draft_work = true;
            break;
        case Phase::Verify: scratch.verify_ns = sat_add(scratch.verify_ns, ns); break;
        case Phase::Rollback: scratch.rollback_ns = sat_add(scratch.rollback_ns, ns); break;
        case Phase::None: break;
        }
    }

    static void add_counts(Counts &d, const Counts &s) {
        d.steps = sat_add(d.steps, s.steps);
        d.decode_steps = sat_add(d.decode_steps, s.decode_steps);
        d.decode_streams = sat_add(d.decode_streams, s.decode_streams);
        d.spec_streams = sat_add(d.spec_streams, s.spec_streams);
        d.plain_streams = sat_add(d.plain_streams, s.plain_streams);
        d.proposed = sat_add(d.proposed, s.proposed);
        d.reached = sat_add(d.reached, s.reached);
        d.accepted = sat_add(d.accepted, s.accepted);
        d.committed = sat_add(d.committed, s.committed);
        d.verify_rows = sat_add(d.verify_rows, s.verify_rows);
        d.wasted_verify_rows = sat_add(d.wasted_verify_rows, s.wasted_verify_rows);
        d.all_accepted = sat_add(d.all_accepted, s.all_accepted);
        d.rejected = sat_add(d.rejected, s.rejected);
        d.truncated = sat_add(d.truncated, s.truncated);
        d.plain = sat_add(d.plain, s.plain);
        d.cancelled = sat_add(d.cancelled, s.cancelled);
        d.failed_streams = sat_add(d.failed_streams, s.failed_streams);
        d.failed_steps = sat_add(d.failed_steps, s.failed_steps);
        d.draft_ns = sat_add(d.draft_ns, s.draft_ns);
        d.proposal_ns = sat_add(d.proposal_ns, s.proposal_ns);
        d.verify_ns = sat_add(d.verify_ns, s.verify_ns);
        d.rollback_ns = sat_add(d.rollback_ns, s.rollback_ns);
        d.wall_ns = sat_add(d.wall_ns, s.wall_ns);
    }

    static void write_group(LineBuffer &out, const Counts &c) {
        out.printf(
            "{\"steps\":%llu,\"decode_streams\":%llu,\"spec_streams\":%llu,"
            "\"plain_streams\":%llu,\"failed_streams\":%llu,\"failed_steps\":%llu,"
            "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,\"committed\":%llu,"
            "\"verify_rows\":%llu,\"wasted\":%llu,\"all_accepted\":%llu,"
            "\"rejected\":%llu,\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,"
            "\"draft_ms\":%.6f,\"draft_gen_ms\":%.6f,\"verify_ms\":%.6f,"
            "\"rollback_ms\":%.6f,\"wall_ms\":%.6f,\"committed_per_ms\":%.6f}",
            (unsigned long long)c.steps, (unsigned long long)c.decode_streams,
            (unsigned long long)c.spec_streams, (unsigned long long)c.plain_streams,
            (unsigned long long)c.failed_streams, (unsigned long long)c.failed_steps,
            (unsigned long long)c.proposed, (unsigned long long)c.reached,
            (unsigned long long)c.accepted, (unsigned long long)c.committed,
            (unsigned long long)c.verify_rows, (unsigned long long)c.wasted_verify_rows,
            (unsigned long long)c.all_accepted, (unsigned long long)c.rejected,
            (unsigned long long)c.truncated, (unsigned long long)c.plain,
            (unsigned long long)c.cancelled, ns_to_ms(c.draft_ns), ns_to_ms(c.proposal_ns),
            ns_to_ms(c.verify_ns), ns_to_ms(c.rollback_ns), ns_to_ms(c.wall_ns),
            rate_per_ms(c.committed, c.wall_ns));
    }

    static void write_slot_fields(LineBuffer &out, const SlotStats &x) {
        out.printf(
            "\"steps\":%llu,\"spec_streams\":%llu,\"plain_streams\":%llu,"
            "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,\"committed\":%llu,"
            "\"verify_rows\":%llu,\"wasted\":%llu,\"all_accepted\":%llu,"
            "\"rejected\":%llu,\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,"
            "\"failed_streams\":%llu",
            (unsigned long long)x.steps, (unsigned long long)x.spec_streams,
            (unsigned long long)x.plain_streams, (unsigned long long)x.proposed,
            (unsigned long long)x.reached, (unsigned long long)x.accepted,
            (unsigned long long)x.committed, (unsigned long long)x.verify_rows,
            (unsigned long long)x.wasted_verify_rows,
            (unsigned long long)x.all_accepted, (unsigned long long)x.rejected,
            (unsigned long long)x.truncated, (unsigned long long)x.plain,
            (unsigned long long)x.cancelled, (unsigned long long)x.failed_streams);
    }

    void write_positions(LineBuffer &out, const uint64_t *prop, const uint64_t *reached,
                         const uint64_t *accepted, uint32_t len) const {
        const char *names[4] = {"proposed_by_pos", "reached_by_pos", "accepted_by_pos",
                                "cond_survival_by_pos"};
        const uint64_t *arrays[3] = {prop, reached, accepted};
        for (unsigned j = 0; j < 4u; ++j) {
            out.printf(",\"%s\":[", names[j]);
            for (uint32_t i = 0; i < len; ++i) {
                if (i) out.put(',');
                if (j < 3u) {
                    out.printf("%llu", (unsigned long long)arrays[j][i]);
                } else {
                    const double v = safe_div(static_cast<double>(accepted[i]),
                                              static_cast<double>(reached[i]));
                    out.printf("%.6f", v);
                }
            }
            out.put(']');
        }
    }

    void write_slot(LineBuffer &out, const PendingStream &r) const {
        out.put('{');
        if (r.slot == std::numeric_limits<uint32_t>::max()) {
            out.puts("\"slot\":null,\"alloc_gen\":null");
        } else {
            out.printf("\"slot\":%u,\"alloc_gen\":%llu", r.slot,
                       (unsigned long long)r.alloc_gen);
        }
        const auto outcome = static_cast<StreamOutcome>(r.outcome);
        if (outcome == StreamOutcome::Cancelled) {
            out.puts(",\"outcome\":\"cancelled\"}");
            return;
        }
        out.printf(",\"K\":%u,\"M\":%u,\"outcome\":\"%s\"", r.proposed, r.verify_rows,
                   outcome_name(outcome));
        if (outcome == StreamOutcome::Failed) {
            out.put('}');
            return;
        }
        const uint32_t wasted = r.verify_rows >= r.committed ? r.verify_rows - r.committed : 0u;
        out.printf(",\"reached\":%u,\"accepted\":%u,\"committed\":%u,\"wasted\":%u,"
                   "\"stop\":\"%s\"",
                   r.reached, r.accepted, r.committed, wasted,
                   stop_name(static_cast<StopReason>(r.stop)));
        if (outcome == StreamOutcome::Rejected) {
            out.printf(",\"reject_depth\":%u", r.reject_depth);
        }
        out.printf(",\"rollback\":%s,\"greedy\":%s,\"source\":\"%s\",\"pos\":[",
                   r.rollback ? "true" : "false", r.greedy ? "true" : "false",
                   source_name(static_cast<DraftSource>(r.source)));
        const uint32_t plen = std::min(r.proposed, kMaxK);
        for (uint32_t p = 0; p < plen; ++p) {
            if (p) out.put(',');
            const unsigned got_reached = p < r.reached ? 1u : 0u;
            const unsigned got_accepted = p < r.accepted ? 1u : 0u;
            const double cond = got_reached ? (got_accepted ? 1.0 : 0.0) : 0.0;
            out.printf("[1,%u,%u,%.6f]", got_reached, got_accepted, cond);
        }
        out.puts("]}");
    }

    void write_step_line(LineBuffer &out, uint64_t engine_steps, int status,
                         const Counts &step_counts, uint64_t dropped) const {
        const OutputHealth h = sink.health();
        out.printf(
            "{\"schema\":\"halomesh.spec_telemetry.v1\",\"event\":\"step\","
            "\"run\":\"%016llx\",\"rank\":0,\"engine_steps\":%llu,\"step\":%llu,"
            "\"S\":%u,\"cancels\":%u,\"plan_rows\":%u,\"verify_rows\":%llu,"
            "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,"
            "\"committed\":%llu,\"wasted\":%llu,\"draft_ms\":%.6f,"
            "\"draft_gen_ms\":%.6f,\"verify_ms\":%.6f,\"rollback_ms\":%.6f,"
            "\"wall_ms\":%.6f,\"committed_per_ms\":%.6f,\"device_elapsed_ms\":null,"
            "\"timing_scope\":\"host_wall_no_added_sync\","
            "\"expert_traffic\":\"unavailable\","
            "\"row_proxy\":\"verify_rows_per_committed_tok\","
            "\"row_proxy_value\":%.6f,\"dropped_records\":%llu,"
            "\"output_failed\":%s,\"output_errno\":%d,\"write_failures\":%llu",
            (unsigned long long)run_id, (unsigned long long)engine_steps,
            (unsigned long long)scratch.step_seq, scratch.decode_count,
            scratch.cancel_count, scratch.plan_rows,
            (unsigned long long)step_counts.verify_rows,
            (unsigned long long)step_counts.proposed,
            (unsigned long long)step_counts.reached,
            (unsigned long long)step_counts.accepted,
            (unsigned long long)step_counts.committed,
            (unsigned long long)step_counts.wasted_verify_rows,
            ns_to_ms(scratch.draft_ns), ns_to_ms(scratch.proposal_ns),
            ns_to_ms(scratch.verify_ns), ns_to_ms(scratch.rollback_ns),
            ns_to_ms(scratch.wall_ns),
            rate_per_ms(step_counts.committed, scratch.wall_ns),
            safe_div(static_cast<double>(step_counts.verify_rows),
                     static_cast<double>(step_counts.committed)),
            (unsigned long long)dropped, h.failed ? "true" : "false", h.error_errno,
            (unsigned long long)h.write_failures);
        const uint32_t plen = std::min(scratch.max_pos, kMaxK);
        write_positions(out, scratch.proposed_by_pos, scratch.reached_by_pos,
                        scratch.accepted_by_pos, plen);
        out.puts(",\"rejection_depth_hist\":[");
        for (uint32_t i = 0; i < kMaxK; ++i) {
            if (i) out.put(',');
            out.printf("%llu", (unsigned long long)scratch.rejection_depth_hist[i]);
        }
        out.printf(
            "],\"rejection_depth_overflow\":%llu,"
            "\"pos_overflow\":{\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu},"
            "\"outcomes\":{\"all_accepted\":%llu,\"rejected\":%llu,"
            "\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,\"failed\":%llu},"
            "\"slots\":[",
            (unsigned long long)scratch.rejection_depth_overflow,
            (unsigned long long)scratch.overflow_proposed,
            (unsigned long long)scratch.overflow_reached,
            (unsigned long long)scratch.overflow_accepted,
            (unsigned long long)step_counts.all_accepted,
            (unsigned long long)step_counts.rejected,
            (unsigned long long)step_counts.truncated,
            (unsigned long long)step_counts.plain,
            (unsigned long long)step_counts.cancelled,
            (unsigned long long)step_counts.failed_streams);
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            if (i) out.put(',');
            write_slot(out, scratch.rec[i]);
        }
        out.printf("],\"ok\":%s,\"status\":%d}\n", status == 0 ? "true" : "false", status);
    }

    void write_aggregate_base(LineBuffer &out, uint64_t engine_steps, const char *event,
                              bool complete, bool include_complete, uint64_t dropped,
                              uint64_t write_failures, bool output_failed, int output_errno,
                              uint32_t detail_chunks, uint32_t detail_dropped,
                              bool aggregate_overflow) const {
        out.printf("{\"schema\":\"halomesh.spec_telemetry.v1\",\"event\":\"%s\",", event);
        if (include_complete) out.printf("\"complete\":%s,", complete ? "true" : "false");
        out.printf(
            "\"run\":\"%016llx\",\"rank\":0,\"engine_steps\":%llu,\"steps\":%llu,"
            "\"decode_steps\":%llu,\"decode_streams\":%llu,\"spec_streams\":%llu,"
            "\"plain_streams\":%llu,\"failed_streams\":%llu,\"cancelled\":%llu,"
            "\"failed_steps\":%llu,\"proposed\":%llu,\"reached\":%llu,"
            "\"accepted\":%llu,\"committed\":%llu,\"verify_rows\":%llu,"
            "\"wasted\":%llu,\"all_accepted\":%llu,\"rejected\":%llu,"
            "\"truncated\":%llu,\"plain\":%llu,\"draft_ms\":%.6f,"
            "\"draft_gen_ms\":%.6f,\"verify_ms\":%.6f,\"rollback_ms\":%.6f,"
            "\"wall_ms\":%.6f,\"committed_per_ms\":%.6f,\"device_elapsed_ms\":null,"
            "\"timing_scope\":\"host_wall_no_added_sync\","
            "\"expert_traffic\":\"unavailable\","
            "\"row_proxy\":\"verify_rows_per_committed_tok\","
            "\"row_proxy_value\":%.6f,\"dropped_records\":%llu,"
            "\"output_failed\":%s,\"output_errno\":%d,\"write_failures\":%llu,"
            "\"generation_overflow\":%llu,\"aggregate_overflow\":%u,"
            "\"detail_chunks\":%u,\"detail_dropped\":%u",
            (unsigned long long)run_id, (unsigned long long)engine_steps,
            (unsigned long long)total.steps, (unsigned long long)total.decode_steps,
            (unsigned long long)total.decode_streams,
            (unsigned long long)total.spec_streams,
            (unsigned long long)total.plain_streams,
            (unsigned long long)total.failed_streams,
            (unsigned long long)total.cancelled,
            (unsigned long long)total.failed_steps,
            (unsigned long long)total.proposed, (unsigned long long)total.reached,
            (unsigned long long)total.accepted, (unsigned long long)total.committed,
            (unsigned long long)total.verify_rows,
            (unsigned long long)total.wasted_verify_rows,
            (unsigned long long)total.all_accepted, (unsigned long long)total.rejected,
            (unsigned long long)total.truncated, (unsigned long long)total.plain,
            ns_to_ms(total.draft_ns), ns_to_ms(total.proposal_ns),
            ns_to_ms(total.verify_ns), ns_to_ms(total.rollback_ns),
            ns_to_ms(total.wall_ns), rate_per_ms(total.committed, total.wall_ns),
            safe_div(static_cast<double>(total.verify_rows),
                     static_cast<double>(total.committed)),
            (unsigned long long)dropped, output_failed ? "true" : "false", output_errno,
            (unsigned long long)write_failures,
            (unsigned long long)slot_gen_overflow, aggregate_overflow ? 1u : 0u,
            detail_chunks, detail_dropped);
        const uint32_t plen = std::min(max_proposed_seen, kMaxK);
        write_positions(out, total.proposed_by_pos, total.reached_by_pos,
                        total.accepted_by_pos, plen);
        out.puts(",\"rejection_depth_hist\":[");
        for (uint32_t i = 0; i < kMaxK; ++i) {
            if (i) out.put(',');
            out.printf("%llu", (unsigned long long)total.rejection_depth_hist[i]);
        }
        out.printf("],\"rejection_depth_overflow\":%llu,"
                   "\"pos_overflow\":{\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu}",
                   (unsigned long long)total.rejection_depth_overflow,
                   (unsigned long long)total.pos_overflow_proposed,
                   (unsigned long long)total.pos_overflow_reached,
                   (unsigned long long)total.pos_overflow_accepted);
    }

    void write_buckets(LineBuffer &out) const {
        out.puts(",\"buckets\":{");
        static const char *const names[kBucketCount] = {"1", "2", "3-4", "5-8", "9+"};
        for (uint32_t b = 0; b < kBucketCount; ++b) {
            if (b) out.put(',');
            out.printf("\"%s\":", names[b]);
            write_group(out, buckets[b]);
        }
        out.put('}');
    }

    void write_by_s_list(LineBuffer &out) const {
        out.puts("\"by_S\":{");
        bool first = true;
        for (uint32_t s = 1u; s <= kMaxSlots; ++s) {
            if (!by_s[s].steps && !by_s[s].decode_streams) continue;
            if (!first) out.put(',');
            first = false;
            out.printf("\"%u\":", s);
            write_group(out, by_s[s]);
        }
        out.put('}');
    }

    void write_slots_list(LineBuffer &out) const {
        out.puts("\"slots\":[");
        bool first = true;
        for (uint32_t s = 0; s < kMaxSlots; ++s) {
            const auto &x = slots[s];
            if (!x.steps && !x.cancelled && !x.failed_streams) continue;
            if (!first) out.put(',');
            first = false;
            out.printf("{\"slot\":%u,", s);
            write_slot_fields(out, x);
            out.put('}');
        }
        out.put(']');
    }

    void write_gens_list(LineBuffer &out) const {
        out.puts("\"generations\":[");
        for (uint32_t i = 0; i < slot_gen_count; ++i) {
            const auto &x = slot_gens[i];
            if (i) out.put(',');
            out.printf("{\"slot\":%u,\"alloc_gen\":%llu,", x.slot,
                       (unsigned long long)x.alloc_gen);
            write_slot_fields(out, x);
            out.put('}');
        }
        out.put(']');
    }

    void write_aggregate_full(LineBuffer &out, uint64_t engine_steps, const char *event,
                              bool complete, bool include_complete) const {
        const OutputHealth h = sink.health();
        write_aggregate_base(out, engine_steps, event, complete, include_complete,
                             h.dropped_records(), h.write_failures, h.failed, h.error_errno,
                             0u, 0u, false);
        out.put(',');
        write_by_s_list(out);
        write_buckets(out);
        out.put(',');
        write_slots_list(out);
        out.put(',');
        write_gens_list(out);
        out.puts("}\n");
    }

    void write_aggregate_summary(LineBuffer &out, uint64_t engine_steps, const char *event,
                                 bool complete, bool include_complete, uint32_t detail_chunks,
                                 uint32_t detail_dropped) const {
        const OutputHealth h = sink.health();
        write_aggregate_base(out, engine_steps, event, complete, include_complete,
                             h.dropped_records(), h.write_failures, h.failed, h.error_errno,
                             detail_chunks, detail_dropped, true);
        out.puts(",\"by_S\":{}");
        write_buckets(out);
        out.puts(",\"slots\":[],\"generations\":[]}\n");
    }

    void write_by_s_detail(LineBuffer &out, uint32_t s) const {
        out.printf(
            "{\"schema\":\"halomesh.spec_telemetry.v1\",\"event\":\"aggregate_detail\","
            "\"run\":\"%016llx\",\"rank\":0,\"kind\":\"by_S\",\"key\":\"%u\",\"value\":",
            (unsigned long long)run_id, s);
        write_group(out, by_s[s]);
        out.puts("}\n");
    }

    void write_slot_detail(LineBuffer &out, uint32_t s) const {
        out.printf(
            "{\"schema\":\"halomesh.spec_telemetry.v1\",\"event\":\"aggregate_detail\","
            "\"run\":\"%016llx\",\"rank\":0,\"kind\":\"slot\",\"key\":\"%u\",\"value\":",
            (unsigned long long)run_id, s);
        out.put('{');
        out.printf("\"slot\":%u,", s);
        write_slot_fields(out, slots[s]);
        out.puts("}}\n");
    }

    void write_gen_detail(LineBuffer &out, uint32_t i) const {
        const auto &x = slot_gens[i];
        out.printf(
            "{\"schema\":\"halomesh.spec_telemetry.v1\",\"event\":\"aggregate_detail\","
            "\"run\":\"%016llx\",\"rank\":0,\"kind\":\"generation\",\"key\":\"%u:%llu\","
            "\"value\":",
            (unsigned long long)run_id, x.slot, (unsigned long long)x.alloc_gen);
        out.put('{');
        out.printf("\"slot\":%u,\"alloc_gen\":%llu,", x.slot, (unsigned long long)x.alloc_gen);
        write_slot_fields(out, x);
        out.puts("}}\n");
    }

    uint32_t count_by_s() const {
        uint32_t n = 0;
        for (uint32_t s = 1u; s <= kMaxSlots; ++s)
            if (by_s[s].steps || by_s[s].decode_streams) ++n;
        return n;
    }
    uint32_t count_slots() const {
        uint32_t n = 0;
        for (uint32_t s = 0; s < kMaxSlots; ++s)
            if (slots[s].steps || slots[s].cancelled || slots[s].failed_streams) ++n;
        return n;
    }
    uint32_t count_details() const { return count_by_s() + count_slots() + slot_gen_count; }

    template <class EmitDetail, class EmitSummary>
    bool emit_aggregate_chunked(uint32_t &detail_dropped, EmitDetail emit_detail,
                                EmitSummary emit_summary) {
        const uint32_t planned = count_details();
        detail_dropped = 0;
        for (uint32_t s = 1u; s <= kMaxSlots; ++s) {
            if (!by_s[s].steps && !by_s[s].decode_streams) continue;
            work_buf.clear();
            write_by_s_detail(work_buf, s);
            if (work_buf.overflow || !emit_detail(work_buf.data, work_buf.size))
                ++detail_dropped;
        }
        for (uint32_t s = 0; s < kMaxSlots; ++s) {
            if (!slots[s].steps && !slots[s].cancelled && !slots[s].failed_streams) continue;
            work_buf.clear();
            write_slot_detail(work_buf, s);
            if (work_buf.overflow || !emit_detail(work_buf.data, work_buf.size))
                ++detail_dropped;
        }
        for (uint32_t i = 0; i < slot_gen_count; ++i) {
            work_buf.clear();
            write_gen_detail(work_buf, i);
            if (work_buf.overflow || !emit_detail(work_buf.data, work_buf.size))
                ++detail_dropped;
        }
        return planned != 0u && emit_summary(planned, detail_dropped);
    }

    template <class EmitDetail, class EmitSummary>
    bool emit_aggregate_common(uint64_t engine_steps, const char *event, bool complete,
                               bool include_complete, EmitDetail emit_detail,
                               EmitSummary emit_summary) {
        work_buf.clear();
        write_aggregate_full(work_buf, engine_steps, event, complete, include_complete);
        if (!work_buf.overflow && work_buf.size <= kInlineAggregateBytes)
            return emit_summary(0u, 0u);
        uint32_t detail_dropped = 0;
        return emit_aggregate_chunked(
            detail_dropped, emit_detail,
            [&](uint32_t planned, uint32_t dropped) {
                work_buf.clear();
                write_aggregate_summary(work_buf, engine_steps, event, complete,
                                        include_complete, planned, dropped);
                if (work_buf.overflow) {
                    sink.note_drop();
                    return false;
                }
                return emit_summary(planned, dropped);
            });
    }

    void build_step(uint64_t engine_steps, int status, uint64_t end_ns_override, bool &emitted) {
        emitted = false;
        if (!scratch.active) return;
        if (scratch.record_count == 0u && status == 0 && !scratch.draft_work) {
            scratch = StepScratch{};
            return;
        }
        const uint64_t end_ns = end_ns_override ? end_ns_override : now();
        scratch.wall_ns = delta_ns(scratch.start_ns, end_ns);
        Counts step_counts{};
        step_counts.steps = 1;
        step_counts.decode_steps = scratch.decode_count > 0u ? 1u : 0u;
        step_counts.failed_steps = status == 0 ? 0u : 1u;
        step_counts.draft_ns = scratch.draft_ns;
        step_counts.proposal_ns = scratch.proposal_ns;
        step_counts.verify_ns = scratch.verify_ns;
        step_counts.rollback_ns = scratch.rollback_ns;
        step_counts.wall_ns = scratch.wall_ns;
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            auto &r = scratch.rec[i];
            if (r.pending) {
                r.pending = false;
                r.outcome = static_cast<uint8_t>(StreamOutcome::Failed);
                r.stop = static_cast<uint8_t>(StopReason::None);
                r.reached = 0;
                r.accepted = 0;
                r.committed = 0;
                r.reject_depth = 0;
            }
            auto outcome = static_cast<StreamOutcome>(r.outcome);
            const bool valid_slot = r.slot < kMaxSlots;
            auto *gen_stats = valid_slot ? slot_gen_for(r.slot, r.alloc_gen) : nullptr;
            if (outcome == StreamOutcome::Cancelled) {
                ++step_counts.cancelled;
                if (valid_slot) ++slots[r.slot].cancelled;
                if (gen_stats) ++gen_stats->cancelled;
                continue;
            }
            if (outcome == StreamOutcome::Failed) {
                ++step_counts.decode_streams;
                ++step_counts.failed_streams;
                if (valid_slot) {
                    ++slots[r.slot].steps;
                    ++slots[r.slot].failed_streams;
                }
                if (gen_stats) {
                    ++gen_stats->steps;
                    ++gen_stats->failed_streams;
                }
                continue;
            }
            ++step_counts.decode_streams;
            step_counts.proposed = sat_add(step_counts.proposed, r.proposed);
            step_counts.reached = sat_add(step_counts.reached, r.reached);
            step_counts.accepted = sat_add(step_counts.accepted, r.accepted);
            step_counts.committed = sat_add(step_counts.committed, r.committed);
            step_counts.verify_rows = sat_add(step_counts.verify_rows, r.verify_rows);
            const uint64_t waste = r.verify_rows >= r.committed ? r.verify_rows - r.committed : 0u;
            step_counts.wasted_verify_rows =
                sat_add(step_counts.wasted_verify_rows, waste);
            if (r.proposed > 0u) ++step_counts.spec_streams;
            else if (outcome == StreamOutcome::Plain) ++step_counts.plain_streams;
            switch (outcome) {
            case StreamOutcome::AllAccepted: ++step_counts.all_accepted; break;
            case StreamOutcome::Rejected: ++step_counts.rejected; break;
            case StreamOutcome::Truncated: ++step_counts.truncated; break;
            case StreamOutcome::Plain: ++step_counts.plain; break;
            default: break;
            }
            const uint32_t plen = std::min(r.proposed, kMaxK);
            for (uint32_t p = 0; p < plen; ++p) {
                ++scratch.proposed_by_pos[p];
                if (p < r.reached) ++scratch.reached_by_pos[p];
                if (p < r.accepted) ++scratch.accepted_by_pos[p];
            }
            if (r.proposed > kMaxK) {
                scratch.overflow_proposed =
                    sat_add(scratch.overflow_proposed, r.proposed - kMaxK);
            }
            if (r.reached > kMaxK) {
                scratch.overflow_reached =
                    sat_add(scratch.overflow_reached, r.reached - kMaxK);
            }
            if (r.accepted > kMaxK) {
                scratch.overflow_accepted =
                    sat_add(scratch.overflow_accepted, r.accepted - kMaxK);
            }
            if (r.proposed > scratch.max_pos) scratch.max_pos = r.proposed;
            if (outcome == StreamOutcome::Rejected) {
                if (r.reject_depth < kMaxK) ++scratch.rejection_depth_hist[r.reject_depth];
                else ++scratch.rejection_depth_overflow;
            }
            if (valid_slot) apply_stream_stats(slots[r.slot], r, outcome, waste);
            if (gen_stats) apply_stream_stats(*gen_stats, r, outcome, waste);
        }
        if (scratch.max_pos > max_proposed_seen) max_proposed_seen = scratch.max_pos;
        add_counts(total, step_counts);
        for (uint32_t p = 0; p < kMaxK; ++p) {
            total.proposed_by_pos[p] =
                sat_add(total.proposed_by_pos[p], scratch.proposed_by_pos[p]);
            total.reached_by_pos[p] =
                sat_add(total.reached_by_pos[p], scratch.reached_by_pos[p]);
            total.accepted_by_pos[p] =
                sat_add(total.accepted_by_pos[p], scratch.accepted_by_pos[p]);
            total.rejection_depth_hist[p] =
                sat_add(total.rejection_depth_hist[p], scratch.rejection_depth_hist[p]);
        }
        total.pos_overflow_proposed =
            sat_add(total.pos_overflow_proposed, scratch.overflow_proposed);
        total.pos_overflow_reached =
            sat_add(total.pos_overflow_reached, scratch.overflow_reached);
        total.pos_overflow_accepted =
            sat_add(total.pos_overflow_accepted, scratch.overflow_accepted);
        total.rejection_depth_overflow =
            sat_add(total.rejection_depth_overflow, scratch.rejection_depth_overflow);
        const uint32_t s_count = std::min(scratch.decode_count, kMaxSlots);
        if (s_count > 0u) {
            add_counts(by_s[s_count], step_counts);
            add_counts(buckets[concurrency_bucket(s_count)], step_counts);
        }
        work_buf.clear();
        write_step_line(work_buf, engine_steps, status, step_counts, sink.health().dropped_records());
        scratch = StepScratch{};
        emitted = true;
    }

    bool finalize_step(FILE *out, uint64_t engine_steps, int status,
                       uint64_t end_ns_override = 0) {
        bool built = false;
        build_step(engine_steps, status, end_ns_override, built);
        if (!built) return false;
        if (!out) return true;
        if (work_buf.overflow) {
            sink.note_drop();
            return false;
        }
        return write_file_line(out, work_buf.data, work_buf.size);
    }

    bool finalize_step_sink(uint64_t engine_steps, int status,
                            uint64_t end_ns_override = 0) {
        bool built = false;
        build_step(engine_steps, status, end_ns_override, built);
        if (!built) return false;
        if (work_buf.overflow) {
            sink.note_drop();
            return false;
        }
        return sink.submit(work_buf.data, work_buf.size);
    }

    bool emit_aggregate_file(FILE *out, uint64_t engine_steps, const char *event,
                             bool complete, bool include_complete) {
        if (!out) return false;
        auto detail = [&](const char *data, size_t n) {
            return write_file_line(out, data, n);
        };
        auto body = [&](uint32_t, uint32_t) {
            if (work_buf.overflow) {
                sink.note_drop();
                return false;
            }
            return write_file_line(out, work_buf.data, work_buf.size);
        };
        // emit_aggregate_common builds the full line in work_buf and, when it
        // fits, calls emit_summary(0,0) to write that exact line.
        return emit_aggregate_common(engine_steps, event, complete, include_complete,
                                     detail, body);
    }

    bool emit_aggregate_sink(uint64_t engine_steps, const char *event, bool complete,
                             bool include_complete) {
        auto detail = [&](const char *data, size_t n) { return sink.submit(data, n); };
        auto body = [&](uint32_t, uint32_t) {
            if (work_buf.overflow) {
                sink.note_drop();
                return false;
            }
            return sink.submit(work_buf.data, work_buf.size);
        };
        return emit_aggregate_common(engine_steps, event, complete, include_complete,
                                     detail, body);
    }

    bool maybe_emit_periodic(FILE *out, uint64_t engine_steps) {
        if (!out || !should_emit_periodic(engine_steps)) return false;
        return emit_aggregate_file(out, engine_steps, "periodic", true, false);
    }

    bool maybe_emit_periodic_sink(uint64_t engine_steps) {
        if (!should_emit_periodic(engine_steps)) return false;
        return emit_aggregate_sink(engine_steps, "periodic", true, false);
    }

    bool emit_json(FILE *out, uint64_t engine_steps, EmitReason reason) {
        if (!out) return false;
        const char *event = reason == EmitReason::Periodic ? "periodic" : "drain";
        const bool drain = reason != EmitReason::Periodic;
        return emit_aggregate_file(out, engine_steps, event, true, drain);
    }

    bool emit_drain(FILE *out, uint64_t engine_steps, bool complete) {
        if (!out || drain_emitted) return false;
        drain_emitted = true;
        return emit_aggregate_file(out, engine_steps, "drain", complete, true);
    }

    bool emit_drain_sink(uint64_t engine_steps, bool complete) {
        if (drain_emitted) return false;
        drain_emitted = true;
        return emit_aggregate_sink(engine_steps, "drain", complete, true);
    }

    bool emit_raw_frame_sink(const char *data, size_t n) { return sink.submit(data, n); }

    SlotGenStats *slot_gen_for(uint32_t slot, uint64_t alloc_gen) {
        if (slot >= kMaxSlots) return nullptr;
        for (uint32_t i = 0; i < slot_gen_count; ++i) {
            if (slot_gens[i].slot == slot && slot_gens[i].alloc_gen == alloc_gen)
                return &slot_gens[i];
        }
        if (slot_gen_count >= kMaxSlotGens) {
            ++slot_gen_overflow;
            return nullptr;
        }
        auto &g = slot_gens[slot_gen_count++];
        g = SlotGenStats{};
        g.slot = slot;
        g.alloc_gen = alloc_gen;
        return &g;
    }

    static void apply_stream_stats(SlotStats &sl, const PendingStream &r,
                                   StreamOutcome outcome, uint64_t waste) {
        ++sl.steps;
        if (r.proposed > 0u) ++sl.spec_streams;
        else if (outcome == StreamOutcome::Plain) ++sl.plain_streams;
        sl.proposed = sat_add(sl.proposed, r.proposed);
        sl.reached = sat_add(sl.reached, r.reached);
        sl.accepted = sat_add(sl.accepted, r.accepted);
        sl.committed = sat_add(sl.committed, r.committed);
        sl.verify_rows = sat_add(sl.verify_rows, r.verify_rows);
        sl.wasted_verify_rows = sat_add(sl.wasted_verify_rows, waste);
        switch (outcome) {
        case StreamOutcome::AllAccepted: ++sl.all_accepted; break;
        case StreamOutcome::Rejected: ++sl.rejected; break;
        case StreamOutcome::Truncated: ++sl.truncated; break;
        case StreamOutcome::Plain: ++sl.plain; break;
        default: break;
        }
    }
};

// Small, disabled-cheap facade: all heavy tables/buffers live in SpecState,
// allocated only by configure(true, ...). Disabled calls are one pointer test.
class SpecTelemetry {
public:
    using ClockFn = uint64_t (*)(void *);

    SpecTelemetry() = default;
    ~SpecTelemetry() = default;
    SpecTelemetry(const SpecTelemetry &) = delete;
    SpecTelemetry &operator=(const SpecTelemetry &) = delete;

    void set_clock(ClockFn fn, void *ctx = nullptr) {
        clock_ = fn ? fn : &steady_now_ns;
        clock_ctx_ = ctx;
        if (state_) {
            state_->clock = clock_;
            state_->clock_ctx = clock_ctx_;
        }
    }

    bool configure(bool enabled, uint64_t id) {
        stop_output(0u);
        state_.reset();
        if (!enabled) return true;
        SpecState *raw = new (std::nothrow) SpecState();
        if (!raw) return false;
        state_.reset(raw);
        state_->clock = clock_;
        state_->clock_ctx = clock_ctx_;
        state_->reset_stats();
        state_->run_id = id;
        return true;
    }

    bool enabled() const { return state_ != nullptr; }

    bool start_output_fd(int fd) {
        if (!state_) return false;
        return state_->sink.start(fd);
    }

    // Explicit stop: bounded poll then discard/report; closes the owned fd.
    void stop_output(uint32_t deadline_ms = kShutdownFlushMs) {
        if (state_) state_->sink.shutdown(deadline_ms, true);
    }

    OutputHealth output_health() const {
        if (!state_) return OutputHealth{};
        return state_->sink.health();
    }

    uint64_t dropped_records() const {
        return state_ ? state_->sink.health().dropped_records() : 0u;
    }

    uint64_t now_ns() const { return state_ ? state_->now() : 0u; }

    bool should_emit_periodic(uint64_t engine_steps) const {
        return spec_telem::should_emit_periodic(engine_steps);
    }

    uint64_t phase_ns(Phase phase) const { return state_ ? state_->phase_ns(phase) : 0u; }

    void begin_step() {
        if (state_) state_->begin_step();
    }
    void begin_step_at(uint64_t start_ns) {
        if (state_) state_->begin_step_at(start_ns);
    }
    void begin_plan(uint32_t rows) {
        if (state_) state_->begin_plan(rows);
    }
    bool add_stream(uint32_t slot, uint32_t proposed, uint32_t verify_rows, bool greedy,
                    DraftSource source, uint64_t alloc_gen = 0) {
        return state_ && state_->add_stream(slot, proposed, verify_rows, greedy, source,
                                            alloc_gen);
    }
    void note_cancel(int slot, uint64_t alloc_gen = 0) {
        if (state_) state_->note_cancel(slot, alloc_gen);
    }
    bool complete_stream(uint32_t slot, const VerifyObservation &obs, bool rollback,
                         uint64_t alloc_gen = 0) {
        return state_ && state_->complete_stream(slot, obs, rollback, alloc_gen);
    }
    bool complete_plain(uint32_t slot, uint32_t committed, bool rollback = false,
                        uint64_t alloc_gen = 0) {
        return state_ && state_->complete_plain(slot, committed, rollback, alloc_gen);
    }
    void add_phase_ns(Phase phase, uint64_t ns) {
        if (state_) state_->add_phase_ns(phase, ns);
    }

    bool finalize_step(FILE *out, uint64_t engine_steps, int status,
                       uint64_t end_ns_override = 0) {
        return state_ && state_->finalize_step(out, engine_steps, status, end_ns_override);
    }
    bool finalize_step_sink(uint64_t engine_steps, int status,
                            uint64_t end_ns_override = 0) {
        return state_ && state_->finalize_step_sink(engine_steps, status, end_ns_override);
    }
    // Compatibility name used by engine: sink output, clock only when enabled.
    bool finalize_step_queued(uint64_t engine_steps, int status,
                              uint64_t end_ns_override = 0) {
        return finalize_step_sink(engine_steps, status, end_ns_override);
    }
    bool maybe_emit_periodic(FILE *out, uint64_t engine_steps) {
        return state_ && state_->maybe_emit_periodic(out, engine_steps);
    }
    bool maybe_emit_periodic_sink(uint64_t engine_steps) {
        return state_ && state_->maybe_emit_periodic_sink(engine_steps);
    }
    bool maybe_emit_periodic_queued(uint64_t engine_steps) {
        return maybe_emit_periodic_sink(engine_steps);
    }
    bool emit_json(FILE *out, uint64_t engine_steps, EmitReason reason) {
        return state_ && state_->emit_json(out, engine_steps, reason);
    }
    bool emit_drain(FILE *out, uint64_t engine_steps, bool complete) {
        return state_ && state_->emit_drain(out, engine_steps, complete);
    }
    bool emit_drain_sink(uint64_t engine_steps, bool complete) {
        return state_ && state_->emit_drain_sink(engine_steps, complete);
    }
    bool emit_drain_queued(uint64_t engine_steps, bool complete) {
        return emit_drain_sink(engine_steps, complete);
    }
    bool emit_raw_frame(const char *data, size_t n) {
        return state_ && state_->emit_raw_frame_sink(data, n);
    }

    // Public counters for tests/diagnostics.
    const TotalStats &total_stats() const { return total_ref(); }
    const SlotStats &slot_stats(uint32_t s) const { return state_ ? state_->slots[s] : empty_slot(); }
    uint32_t slot_gen_count() const { return state_ ? state_->slot_gen_count : 0u; }
    uint64_t slot_gen_overflow() const { return state_ ? state_->slot_gen_overflow : 0u; }
    const SlotGenStats &slot_gen(uint32_t i) const { return state_->slot_gens[i]; }
    const Counts &by_s(uint32_t s) const { return state_ ? state_->by_s[s] : empty_counts(); }
    const Counts &bucket(uint32_t b) const { return state_ ? state_->buckets[b] : empty_counts(); }
    uint64_t invalid_streams() const { return state_ ? state_->invalid_streams : 0u; }
    uint64_t invariant_clamps() const { return state_ ? state_->invariant_clamps : 0u; }

private:
    static const TotalStats &total_ref_empty() {
        static const TotalStats e{};
        return e;
    }
    const TotalStats &total_ref() const { return state_ ? state_->total : total_ref_empty(); }
    static const SlotStats &empty_slot() {
        static const SlotStats e{};
        return e;
    }
    static const Counts &empty_counts() {
        static const Counts e{};
        return e;
    }

    std::unique_ptr<SpecState> state_{};
    ClockFn clock_ = &steady_now_ns;
    void *clock_ctx_ = nullptr;
};

class HostPhase {
public:
    HostPhase(SpecTelemetry &telemetry, Phase phase)
        : telemetry_(phase != Phase::None && telemetry.enabled() ? &telemetry : nullptr),
          phase_(phase) {
        if (telemetry_) start_ns_ = telemetry_->now_ns();
    }
    ~HostPhase() { stop(); }
    HostPhase(const HostPhase &) = delete;
    HostPhase &operator=(const HostPhase &) = delete;

    void stop() {
        if (!telemetry_) return;
        telemetry_->add_phase_ns(phase_, delta_ns(start_ns_, telemetry_->now_ns()));
        telemetry_ = nullptr;
    }

private:
    SpecTelemetry *telemetry_ = nullptr;
    Phase phase_ = Phase::None;
    uint64_t start_ns_ = 0;
};

} // namespace hmrt::spec_telem

#endif
