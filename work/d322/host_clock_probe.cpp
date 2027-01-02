// D322 independent host clock / condvar timeout probe (C++/pthread).
// Mirrors EngineWorker idle wait: deadline = steady_clock::now() + timeout,
// wait_until(deadline), return on notify or timeout, retry on spurious wake.
// This is an OS-primitive measurement, not Rust execution.
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <thread>

using Clock = std::chrono::steady_clock;

struct Queue {
    std::mutex mu;
    std::condition_variable cv;
    bool pending = false;
    bool closed = false;
};

static bool wait_until_work_or_closed(Queue& q, bool has_timeout, Clock::duration timeout) {
    std::unique_lock<std::mutex> lock(q.mu);
    bool has_deadline = has_timeout;
    Clock::time_point deadline = has_deadline ? Clock::now() + timeout : Clock::time_point{};
    for (;;) {
        if (q.closed) return true;
        if (q.pending) return false;
        if (has_deadline) {
            auto now = Clock::now();
            if (now >= deadline) return q.closed;
            auto status = q.cv.wait_until(lock, deadline);
            if (status == std::cv_status::timeout) return q.closed;
        } else {
            q.cv.wait(lock);
        }
    }
}

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main() {
    // 1. Due timeout < 1s: TTL 120 ms wakes at >= 120 ms, not early.
    {
        Queue q;
        auto t0 = Clock::now();
        bool closed = wait_until_work_or_closed(q, true, std::chrono::milliseconds(120));
        double ms = ms_since(t0);
        std::printf("due_120ms elapsed_ms=%.3f closed=%d\n", ms, closed ? 1 : 0);
        if (closed || ms < 120.0) return 1;
    }
    // 2. TTL 1200 ms: idle timeout caps at 1 s. First poll at ~1 s is not due;
    //    second poll at ~2 s expires overdue by ~800 ms.
    {
        Queue q;
        auto t0 = Clock::now();
        bool closed1 = wait_until_work_or_closed(q, true, std::chrono::milliseconds(1000));
        double first = ms_since(t0);
        bool closed2 = wait_until_work_or_closed(q, true, std::chrono::milliseconds(1000));
        double second = ms_since(t0);
        std::printf("poll_ttl_1200ms first_poll_ms=%.3f second_poll_ms=%.3f "
                    "overdue_ms=%.3f closed=%d%d\n",
                    first, second, second - 1200.0, closed1 ? 1 : 0, closed2 ? 1 : 0);
        if (closed1 || closed2 || first < 1000.0 || first >= 1200.0 || second < 1900.0) {
            return 2;
        }
    }
    // 3. Notify before deadline wakes immediately with pending work.
    {
        Queue q;
        auto t0 = Clock::now();
        std::thread waiter([&] {
            bool closed = wait_until_work_or_closed(q, true, std::chrono::milliseconds(500));
            if (closed) std::abort();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        {
            std::lock_guard<std::mutex> lock(q.mu);
            q.pending = true;
        }
        q.cv.notify_one();
        waiter.join();
        double ms = ms_since(t0);
        std::printf("notify_before_deadline elapsed_ms=%.3f\n", ms);
        if (ms < 30.0 || ms > 400.0) return 3;
    }
    // 4. Same-tick notify just before deadline returns pending, not timeout.
    {
        Queue q;
        auto t0 = Clock::now();
        std::thread waiter([&] {
            bool closed = wait_until_work_or_closed(q, true, std::chrono::milliseconds(100));
            if (closed) std::abort();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(95));
        {
            std::lock_guard<std::mutex> lock(q.mu);
            q.pending = true;
        }
        q.cv.notify_one();
        waiter.join();
        double ms = ms_since(t0);
        std::printf("same_tick_notify elapsed_ms=%.3f\n", ms);
        if (ms < 85.0 || ms > 400.0) return 4;
    }
    // 5. Already-elapsed deadline returns immediately.
    {
        Queue q;
        auto t0 = Clock::now();
        bool closed = wait_until_work_or_closed(q, true, std::chrono::milliseconds(0));
        double ms = ms_since(t0);
        std::printf("overdue_zero_timeout elapsed_ms=%.3f closed=%d\n", ms, closed ? 1 : 0);
        if (closed || ms > 50.0) return 5;
    }
    std::printf("D322 HOST CLOCK PROBE OK\n");
    return 0;
}
