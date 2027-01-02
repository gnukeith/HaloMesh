// v02 dense reference, cyclic commit, driver and test suite.
#pragma once

struct Sparse { unsigned count, ids[1]; double probs[1]; };
struct Seq {
    unsigned seq_id = 1, emitted = 1;
    vector<double> pending_q_probs;
    vector<Sparse> pending_q_sparse;
};
namespace draft {
unsigned ref(const Params &dp, const Seq &seq, unsigned depth, const vector<double> &prob) {
    U step_id = 1;
    unsigned picks[1], i = 0;
    #include "draft.inc"
    return picks[0];
}
}  // namespace draft

template <int kVocab>
Decision refrow(const vector<float> &batch, Seq *s, Params sp, const vector<unsigned> &drafts,
                unsigned count, unsigned j) {
    const unsigned r0 = 0;
    struct { U step_id = 2; } plan;
    vector<double> p_probs, residual(static_cast<size_t>(kVocab));
    #include "verify.inc"
    unsigned t = 0;
    bool a = false;
    auto st = verify_one_row(j, t, a);
    Decision out;
    out.error = st != HM_ENGINE_OK;
    out.token = out.error ? -1 : int(t);
    out.accepted = a;
    return out;
}

// Mirrors cyclic_verify_exchange (runtime_internal.hpp:2585-2650): rows are
// visited in order, an error row returns HM_ENGINE_E_PROTOCOL, and the walk stops
// at the first rejection, an accepted EOS, or the bonus row. Rows after the stop
// are never read, which is what lets this route skip them.
hm_engine_status_t commit(const vector<Decision> &rows, Params sp, unsigned count,
                          vector<unsigned> &emitted, bool &stop) {
    const unsigned r0 = 0, remaining = count;
    for (uint32_t j = 0; j < uint32_t(rows.size()); ++j) {
        const uint32_t r = r0 + j;
        if (emitted.size() >= remaining) { stop = true; break; }
        const Decision &dec = rows[j];
        if (dec.error || dec.token < 0 || dec.token >= int(V)) return HM_ENGINE_E_PROTOCOL;
        emitted.push_back(unsigned(dec.token));
        if (r + 1 < count) {
            if (dec.accepted) {
                if (sp.eos_token_id != 0 && unsigned(dec.token) == sp.eos_token_id) { stop = true; break; }
                continue;
            }
            stop = true;
            break;
        }
    }
    return HM_ENGINE_OK;
}

vector<float> concat(const Row &row) {
    vector<float> full;
    full.reserve(size_t(row.size()));
    for (int r = 0; r < RANKS; ++r)
        full.insert(full.end(), row.sh[size_t(r)].lg.begin(), row.sh[size_t(r)].lg.end());
    return full;
}
Row make_row(const vector<float> &full, float temp) {
    Row row;
    int n = int(full.size());
    for (int r = 0; r < RANKS; ++r) {
        int a = edge(n, r), b = edge(n, r + 1);
        row.sh[size_t(r)].lg.assign(full.begin() + a, full.begin() + b);
        row.sh[size_t(r)].lo = a;
        row.sh[size_t(r)].n = b - a;
    }
    row.inv = 1.0 / double(max(temp, 1e-5f));
    return row;
}

struct RefResult {
    vector<unsigned> drafts;
    vector<vector<U>> dtr;
    vector<Decision> rows;
    vector<vector<U>> rtr;
    int status = 0;
    vector<unsigned> emitted;
};
RefResult reference(const Stream &s) {
    RefResult out;
    Seq seq;
    int K = int(s.q.size());
    for (int depth = 0; depth < K; ++depth) {
        vector<float> full = concat(s.q[size_t(depth)]);
        vector<double> prob;
        build_distribution(full.data(), V, s.dp.temperature, 0, 1, prob);
        seq.pending_q_probs.insert(seq.pending_q_probs.end(), prob.begin(), prob.end());
        trace.clear();
        unsigned d = draft::ref(s.dp, seq, unsigned(depth), prob);
        out.dtr.push_back(trace);
        out.drafts.push_back(d);
    }
    unsigned count = unsigned(K + 1);
    vector<float> batch;
    for (unsigned j = 0; j < count; ++j) {
        vector<float> full = concat(s.p[j]);
        batch.insert(batch.end(), full.begin(), full.end());
    }
    for (unsigned j = 0; j < count; ++j) {
        trace.clear();
        out.rows.push_back(refrow<V>(batch, &seq, s.sp, out.drafts, count, j));
        out.rtr.push_back(trace);
    }
    bool stop = false;
    out.status = int(commit(out.rows, s.sp, count, out.emitted, stop));
    return out;
}

// One speculative step for a batch of streams.
void run_batch(Sim &S, vector<Stream> &st) {
    int K = int(st[0].q.size());
    for (int depth = 0; depth < K; ++depth) {
        vector<Row *> rows;
        vector<Rng> rngs;
        vector<int> none;
        for (auto &s : st) {
            rows.push_back(&s.q[size_t(depth)]);
            rngs.push_back(draft_rng(s.dp, 1, s.seq_id, s.emitted0, unsigned(depth)));
        }
        phase_max(S, rows);
        phase_sums(S, rows, none, nullptr);
        vector<int> tokens(rows.size());
        vector<double> wqd(rows.size());
        vector<vector<U>> tr(rows.size());
        phase_draft_token(S, rows, rngs, tokens, wqd, tr);
        for (size_t i = 0; i < st.size(); ++i) {
            st[i].drafts.push_back(tokens[i]);
            st[i].wqd.push_back(wqd[i]);
            st[i].dtr.push_back(tr[i]);
        }
        S.a.syncs += int(st.size());
        S.a.draws += int(st.size());
        S.a.copies += int(st.size()) * V * 4;   // device-to-host staging of one row per stream
    }
    verify_stage(S, st);
    S.a.syncs += int(st.size());
    S.a.copies += int(st.size()) * (K + 1) * V * 4;
}

// Full differential check for one batch.
long g_cycles = 0, g_accept = 0, g_reject = 0, g_error = 0, g_bonus = 0;
void check_batch(Sim &S, vector<Stream> &st, const char *label) {
    run_batch(S, st);
    for (size_t i = 0; i < st.size(); ++i) {
        Stream &s = st[i];
        RefResult ref = reference(s);
        assert(s.drafts.size() == ref.drafts.size());
        for (size_t j = 0; j < ref.drafts.size(); ++j) {
            if (s.drafts[j] != int(ref.drafts[j]) || s.dtr[j] != ref.dtr[j]) {
                cout << "DRAFT MISMATCH " << label << " stream=" << i << " depth=" << j
                     << " got=" << s.drafts[j] << " want=" << ref.drafts[j] << "\n";
                cout << flush; abort();
            }
        }
        assert(s.rows.size() <= ref.rows.size());
        for (size_t j = 0; j < s.rows.size(); ++j) {
            if (!(s.rows[j] == ref.rows[j]) || s.tr[j] != ref.rtr[j]) {
                cout << "ROW MISMATCH " << label << " stream=" << i << " row=" << j
                     << " got=" << s.rows[j].token << "/" << s.rows[j].accepted << "/" << s.rows[j].error
                     << " want=" << ref.rows[j].token << "/" << ref.rows[j].accepted << "/"
                     << ref.rows[j].error << " trace=" << s.tr[j].size() << "/" << ref.rtr[j].size()
                     << "\n";
                cout << flush; abort();
            }
        }
        bool stop = false;
        vector<unsigned> emitted;
        int status = int(commit(s.rows, s.sp, unsigned(s.q.size() + 1), emitted, stop));
        if (status != ref.status || emitted != ref.emitted) {
            cout << "COMMIT MISMATCH " << label << " stream=" << i << " status=" << status << "/"
                 << ref.status << " emitted=" << emitted.size() << "/" << ref.emitted.size() << "\n";
            cout << flush; abort();
        }
        for (size_t j = 0; j < s.rows.size(); ++j) {
            if (s.rows[j].error) ++g_error;
            else if (s.rows[j].accepted) ++g_accept;
            else if (j + 1 == s.rows.size() && s.rows.size() == s.q.size() + 1) ++g_bonus;
            else ++g_reject;
        }
        ++g_cycles;
    }
}

// ------------------------------------------------------------------- fixtures
Stream make_stream(const vector<vector<float>> &qrows, const vector<vector<float>> &prows,
                   Params dp, Params sp) {
    Stream s;
    s.dp = dp;
    s.sp = sp;
    for (auto &r : qrows) s.q.push_back(make_row(r, dp.temperature));
    for (auto &r : prows) s.p.push_back(make_row(r, sp.temperature));
    return s;
}
