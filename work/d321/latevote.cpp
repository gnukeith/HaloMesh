// L2 protocol model (no wire, deterministic 3-rank lockstep state machine).
// Baseline D269 = pre-admit allgather + terminal close allgather.
// B = lockstep fail-closed late vote only (no pre-admit).
// C = pre-admit (with total-group/end bit) + per-group late inline vote replacing
//     the terminal close. All decisions compare exact records; no hash.
#include <algorithm>
#include <array>
#include <cstdio>
using Arr3 = std::array<unsigned, 3>;

static int g_checks = 0, g_fails = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fails; std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

struct Desc {
    unsigned status = 0, ordinal = 0, step = 1, phase = 0, kind = 1, bs = 8,
             anchor_xor = 0, last = 1;
    bool operator==(const Desc &o) const {
        return status == o.status && ordinal == o.ordinal && step == o.step &&
               phase == o.phase && kind == o.kind && bs == o.bs &&
               anchor_xor == o.anchor_xor && last == o.last;
    }
};
struct Outcome {
    unsigned rounds = 0, bytes = 0;
    Arr3 status{}, work{}, commits{};
    bool timeout = false, clean_reject = false;
};

static unsigned verdict(const std::array<Desc, 3> &d) {
    Arr3 c{d[0].status, d[1].status, d[2].status};
    std::sort(c.begin(), c.end());
    for (unsigned x : c) if (x) return x;
    bool same = d[1] == d[0] && d[2] == d[0];
    return same ? 0u : 9u;
}

// Fault modes: 0 matched; 1 descriptor mismatch same shape; 2 descriptor mismatch
// different group shape; 3 late local error on rank2 after group work; 4 rank2 absent.
static Outcome run_protocol(char proto, int fault, unsigned record_bytes) {
    Outcome o;
    std::array<Desc, 3> d{};
    for (int r = 0; r < 3; ++r) d[r].anchor_xor = 0;
    if (fault == 1) d[2].anchor_xor = 1;
    if (fault == 2) { d[2].bs = 7; d[2].anchor_xor = 1; }
    if (fault == 4) { /* rank2 never publishes */ }
    auto work = [&](int r) {
        if (fault == 4 && r == 2) return;
        if (fault == 3 && r == 2) { ++o.work[r]; return; }
        ++o.work[r];
    };
    if (proto == 'A') {
        // pre-admit allgather
        o.rounds += 1; o.bytes += record_bytes;
        if (fault == 4) { o.timeout = true; o.status = {4, 4, 99}; return o; }
        unsigned v = verdict(d);
        if (v) { o.status = {v, v, v}; o.clean_reject = true; o.commits = {0, 0, 0}; return o; }
        // group work lockstep, then terminal close allgather
        bool local_err[3] = {false, false, fault == 3};
        for (int r = 0; r < 3; ++r) work(r);
        std::array<Desc, 3> close = d;
        for (int r = 0; r < 3; ++r) { close[r].kind = 2; close[r].status = local_err[r] ? 9u : 0u; }
        o.rounds += 1; o.bytes += record_bytes;
        unsigned cv = verdict(close);
        if (cv) { o.status = {cv, cv, cv}; o.clean_reject = true; o.commits = {0, 0, 0}; return o; }
        o.status = {0, 0, 0}; o.commits = {1, 1, 1}; return o;
    }
    if (proto == 'B') {
        // No pre-admit: all ranks enter group work in lockstep; vote after work before commit.
        if (fault == 4) { o.timeout = true; o.status = {4, 4, 99}; return o; }
        if (fault == 2) {
            // Group work's first shape-dependent collective detects length mismatch.
            for (int r = 0; r < 3; ++r) if (r != 2) work(r);
            o.timeout = true; o.status = {4, 4, 4}; o.commits = {0, 0, 0}; return o;
        }
        for (int r = 0; r < 3; ++r) work(r);
        std::array<Desc, 3> vote = d;
        for (int r = 0; r < 3; ++r) vote[r].status = (fault == 3 && r == 2) ? 9u : 0u;
        o.rounds += 1; o.bytes += record_bytes;
        unsigned v = verdict(vote);
        if (v) { o.status = {v, v, v}; o.clean_reject = true; o.commits = {0, 0, 0}; return o; }
        o.status = {0, 0, 0}; o.commits = {1, 1, 1}; return o;
    }
    // C: pre-admit allgather (carries last/total) + late inline vote (32 B) before commit.
    o.rounds += 1; o.bytes += record_bytes;
    if (fault == 4) { o.timeout = true; o.status = {4, 4, 99}; return o; }
    unsigned v = verdict(d);
    if (v) { o.status = {v, v, v}; o.clean_reject = true; o.commits = {0, 0, 0}; return o; }
    for (int r = 0; r < 3; ++r) work(r);
    std::array<Desc, 3> vt = d;
    for (int r = 0; r < 3; ++r) vt[r].status = (fault == 3 && r == 2) ? 9u : 0u;
    vt[0].kind = vt[1].kind = vt[2].kind = 3; /* late-vote record */
    o.rounds += 1; o.bytes += 32;
    unsigned vv = verdict(vt);
    if (vv) { o.status = {vv, vv, vv}; o.clean_reject = true; o.commits = {0, 0, 0}; return o; }
    o.status = {0, 0, 0}; o.commits = {1, 1, 1}; return o;
}

int main() {
    std::printf("latevote L2 model: compact record=876 B, baseline record=1184 B\n");
    const char *fault_name[] = {"matched", "desc_same_shape", "desc_shape_diff", "late_local_err", "absent_rank2"};
    for (int fault = 0; fault < 5; ++fault) {
        for (char p : {'A', 'B', 'C'}) {
            Outcome o = run_protocol(p, fault, 876);
            std::printf("proto=%c fault=%-15s rounds=%u bytes_r=%u status=%u/%u/%u "
                        "work=%u/%u/%u commits=%u/%u/%u timeout=%d clean=%d\n",
                        p, fault_name[fault], o.rounds, o.bytes, o.status[0], o.status[1],
                        o.status[2], o.work[0], o.work[1], o.work[2], o.commits[0],
                        o.commits[1], o.commits[2], int(o.timeout), int(o.clean_reject));
            if (fault == 0) {
                CHECK(o.commits == (Arr3{1, 1, 1}), "matched commit proto %c", p);
                if (p == 'A') CHECK(o.rounds == 2 && o.bytes == 2 * 876, "A matched cost");
                if (p == 'B') CHECK(o.rounds == 1 && o.bytes == 876, "B matched cost");
                if (p == 'C') CHECK(o.rounds == 2 && o.bytes == 876 + 32, "C matched cost");
            } else {
                CHECK(o.commits == (Arr3{0, 0, 0}), "fault %d proto %c commit", fault, p);
            }
            if (fault == 1) {
                if (p == 'A' || p == 'C') CHECK(o.clean_reject && o.work == (Arr3{0, 0, 0}), "pre-admit no-work proto %c", p);
                if (p == 'B') CHECK(o.work == (Arr3{1, 1, 1}), "late vote ran work");
            }
            if (fault == 2) {
                if (p == 'A' || p == 'C') CHECK(o.clean_reject && o.status == (Arr3{9, 9, 9}), "shape clean reject proto %c", p);
                if (p == 'B') CHECK(o.timeout && o.status == (Arr3{4, 4, 4}), "late vote shape fatal");
            }
            if (fault == 3) CHECK(o.clean_reject && o.status == (Arr3{9, 9, 9}), "late err proto %c", p);
        }
    }
    std::printf("latevote summary: checks=%d failures=%d\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
