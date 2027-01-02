// y08_main.cpp - differential + counters for the DSpine2 greedy-default decision certificate.
// Baseline side is the VERBATIM reference-v8 source (gen/v8_extracted.manifest);
// certificate side is src/y08_cert.hpp.
#include "y08_shim.hpp"
#include "y08_cert.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "y08_block.inc"
#include "y08_ce.inc"

int main(int argc, char **argv) {
    const std::string out_path = argc > 1 ? argv[1] : "RESULTS.txt";
    const bool debug_unsound = (argc > 2 && std::string(argv[2]) == "debug");
    Log lg;

    lg.note("y08 DSpine2 greedy-default decision certificate - CPU differential");
    lg.note("baseline = verbatim reference-v8 host functions (gen/v8_extracted.manifest)");
    {
        std::ifstream mf("gen/v8_extracted.manifest");
        std::string line;
        while (std::getline(mf, line)) lg.note("  src: " + line);
    }

    // ---- preconditions -------------------------------------------------------------
    lg.check(y08::exp_zero_is_one(), "std::exp(0.0) == 1.0 (guard-certification precondition)");
    {
        std::ostringstream o;
        o << "exp parity digest = 0x" << std::hex << y08::exp_parity_digest()
          << "  (all three ranks must report the same value; see REPORT.md)";
        lg.note(o.str());
    }

    // ---- geometry ------------------------------------------------------------------
    {
        int ext[3];
        split32_extents(kVocab, ext);
        lg.check(ext[0] == 43104 && ext[1] == 43104 && ext[2] == 43072, "vocab split32 extents");
        lg.check(y08::kP1Bytes == 92u && 4u + y08::kP1Bytes <= 96u, "phase-1 payload fits inline");
        lg.check(4u + y08::kP2Bytes <= 96u, "phase-2 payload fits inline");
        lg.check(4u + y08::kT2Bytes <= 96u, "tier-2 payload fits inline");
        lg.check(kDspine2Pass1TopK == y08::kMaxCand && kDspine2Slots == y08::kMaxSlots,
                 "certificate constants match the v8 geometry");
    }

    // ---- theta table (verbatim dspine2_stream_min_cum_prob) ------------------------
    lg.note("");
    lg.note("stream-scaled min_cum_prob (base double(0.30f) as in dspine2.cpp:1803, "
            "verbatim dspine2_stream_min_cum_prob):");
    for (uint32_t s : {1u, 2u, 4u, 8u, 12u, 16u}) {
        std::ostringstream o;
        o << "  S=" << std::setw(2) << s << " theta=" << std::setprecision(17) << theta_for(s);
        lg.note(o.str());
    }

    // ---- exposure of the score allreduce in the per-depth critical path -----------
    lg.note("");
    lg.note("per-depth RDMA FP32 input payload (from the v8 constants, kHidden = 5120):");
    for (uint32_t bs : {1u, 8u, 16u}) {
        const uint64_t score = uint64_t(bs) * kDspine2Pass1TopK * 4u;
        const uint64_t hidden = uint64_t(bs) * 5120u * 4u;
        std::ostringstream o;
        o << "  S=" << std::setw(2) << bs << " score_allreduce_B=" << score
          << " tail_down_proj_B=" << hidden << " score/tail_down="
          << std::fixed << std::setprecision(4) << double(score) / double(hidden)
          << " score/(score+tail)=" << double(score) / double(score + hidden)
          << " score_rounds=" << ((score >= kPrefillModeBytes) ? 2 : 1);
        lg.note(o.str());
    }

    // ---- case matrix ---------------------------------------------------------------
    const uint32_t Ss[3] = {1u, 8u, 16u};
    const uint32_t Ks[2] = {3u, 8u};
    const Pat pats[8] = {Pat::Peaked, Pat::Peaked, Pat::Peaked, Pat::Flat,
                         Pat::Ties,   Pat::Extremes, Pat::Wide, Pat::TwoRankGap};
    const double alphas[8] = {0.45, 0.9, 1.6, 0.02, 0.02, 0.02, 0.30, 0.50};
    const char *pnames[8] = {"peaked.45", "peaked.9", "peaked1.6", "flat",
                             "ties", "extremes", "wide.3", "gap.5"};
    static std::vector<Case> cases[3][2];
    for (int si = 0; si < 3; ++si)
        for (int ki = 0; ki < 2; ++ki)
            for (int pi = 0; pi < 8; ++pi)
                cases[si][ki].push_back(make_case(Ss[si], Ks[ki],
                                                  0xC0DE0000ULL + si * 31 + ki * 7 + pi,
                                                  pats[pi], alphas[pi]));

    // ---- main differential --------------------------------------------------------
    lg.note("");
    lg.note("== Differential: verbatim baseline vs certificate ==");
    lg.note("shape  theta      pat         depths  match  sound  agree  tier0/tier1/tier2/tier3"
            "  amb_groups  repair_B");
    Counters tot{};
    uint64_t blocks = 0, mism = 0, unsound = 0, disag = 0;
    for (int si = 0; si < 3; ++si)
        for (int ki = 0; ki < 2; ++ki)
            for (int pi = 0; pi < 8; ++pi) {
                const uint32_t bs = Ss[si], K = Ks[ki];
                const Case &c = cases[si][ki][size_t(pi)];
                const double theta = theta_for(bs);
                Counters cb{}, cc{};
                bool ra_b = true;
                BlockResult rb = run_baseline(c, theta, 4242, cb, ra_b);
                CertResult rc = run_cert(c, theta, 4242, cc, /*journal=*/true,
                                         /*compact_d2h=*/false);
                bool match = (rb.st == rc.st) && (rb.depths_run == rc.depths_run);
                bool sound = true;
                if (match)
                    for (uint32_t d = 0; d < rb.depths_run; ++d) {
                        if (rb.masks[d] != rc.masks[d]) match = false;
                        for (uint32_t b = 0; b < bs; ++b) {
                            if (rb.tokens[d][b] != rc.tokens[d][b]) match = false;
                            if (rb.cum[d][b] < rc.cum_lo[d][b] ||
                                rb.cum[d][b] > rc.cum_hi[d][b]) {
                                if (rc.cum_lo[d][b] > 0.0 || rc.cum_hi[d][b] > 0.0) {
                                    sound = false;
                                    if (debug_unsound) {
                                        std::ostringstream dbg;
                                        dbg << "  UNSOUND S=" << bs << " K=" << K << " pat="
                                            << pnames[pi] << " depth=" << d << " b=" << b
                                            << " base_cum=" << std::setprecision(17)
                                            << rb.cum[d][b] << " box=[" << rc.cum_lo[d][b]
                                            << "," << rc.cum_hi[d][b] << "]";
                                        lg.note(dbg.str());
                                    }
                                }
                            }
                        }
                    }
                ++blocks;
                if (!match) ++mism;
                if (!sound) ++unsound;
                if (!rc.ranks_agree || !ra_b) ++disag;
                std::ostringstream o;
                o << "S=" << std::setw(2) << bs << " K=" << K << " th=" << std::setprecision(6)
                  << std::fixed << theta << " " << std::setw(10) << pnames[pi] << "  "
                  << std::setw(3) << rb.depths_run << "  " << (match ? "ok " : "BAD") << "  "
                  << (sound ? "ok " : "BAD") << "  " << (rc.ranks_agree ? "ok " : "BAD")
                  << "  " << cc.c_tier0 << "/" << cc.c_tier1 << "/" << cc.c_tier2 << "/"
                  << cc.c_tier3 << "  " << cc.c_amb_groups << "  " << cc.c_repair_bytes;
                lg.note(o.str());
                lg.check(match, "decision parity");
                lg.check(sound, "cum box contains the baseline cum");
                lg.check(rc.ranks_agree, "all three ranks reach the same decision");
                tot.b_score_payload += cb.b_score_payload;
                tot.b_score_rounds += cb.b_score_rounds;
                tot.b_agree_bytes += cb.b_agree_bytes;
                tot.b_agree_rounds += cb.b_agree_rounds;
                tot.b_host_copy += cb.b_host_copy;
                tot.b_producer_syncs += cb.b_producer_syncs;
                tot.b_inline_waits += cb.b_inline_waits;
                tot.b_exp += cb.b_exp;
                tot.b_depths += cb.b_depths;
                tot.c_wire_bytes += cc.c_wire_bytes;
                tot.c_rounds += cc.c_rounds;
                tot.c_d2h_bests += cc.c_d2h_bests;
                tot.c_d2h_scores += cc.c_d2h_scores;
                tot.c_producer_syncs += cc.c_producer_syncs;
                tot.c_inline_waits += cc.c_inline_waits;
                tot.c_exp_depth0 += cc.c_exp_depth0;
                tot.c_exp_local += cc.c_exp_local;
                tot.c_exp_combine += cc.c_exp_combine;
                tot.c_depths += cc.c_depths;
                tot.c_tier0 += cc.c_tier0;
                tot.c_tier1 += cc.c_tier1;
                tot.c_tier2 += cc.c_tier2;
                tot.c_tier3 += cc.c_tier3;
                tot.c_amb_groups += cc.c_amb_groups;
                tot.c_repair_bytes += cc.c_repair_bytes;
                tot.c_repair_rounds += cc.c_repair_rounds;
                tot.c_journal_bytes += cc.c_journal_bytes;
            }
    lg.note("");
    lg.note("blocks=" + std::to_string(blocks) + " decision_mismatches=" + std::to_string(mism) +
            " unsound_boxes=" + std::to_string(unsound) + " rank_disagreements=" +
            std::to_string(disag));

    // ---- counter table ------------------------------------------------------------
    lg.note("");
    lg.note("== Counters over the differential (per rank, summed over blocks) ==");
    lg.note("baseline: score_allreduce_B=" + std::to_string(tot.b_score_payload) +
            " score_rounds=" + std::to_string(tot.b_score_rounds) + " agree_B=" +
            std::to_string(tot.b_agree_bytes) + " agree_rounds=" +
            std::to_string(tot.b_agree_rounds) + " host_copy_B=" + std::to_string(tot.b_host_copy) +
            " producer_syncs=" + std::to_string(tot.b_producer_syncs) + " inline_waits=" +
            std::to_string(tot.b_inline_waits) + " host_exp_per_rank=" +
            std::to_string(tot.b_exp) + " tail_depths=" + std::to_string(tot.b_depths));
    {
        const uint64_t per_rank = tot.c_exp_depth0 + tot.c_exp_local / 3u + tot.c_exp_combine;
        std::ostringstream o;
        o << "cert    : wire_B=" << tot.c_wire_bytes << " rounds=" << tot.c_rounds
          << " d2h_bests_B=" << tot.c_d2h_bests << " d2h_scores_B=" << tot.c_d2h_scores
          << " producer_syncs=" << tot.c_producer_syncs << " inline_waits="
          << tot.c_inline_waits << " host_exp_per_rank=" << per_rank << " (depth0="
          << tot.c_exp_depth0 << " + tail_local/3=" << tot.c_exp_local / 3u << " + combine="
          << tot.c_exp_combine << ") tail_depths=" << tot.c_depths;
        lg.note(o.str());
        std::ostringstream p;
        p << "ratio   : wire=" << std::fixed << std::setprecision(1)
          << double(tot.b_score_payload + tot.b_agree_bytes) / double(tot.c_wire_bytes)
          << "x  host_exp=" << std::setprecision(2) << double(tot.b_exp) / double(per_rank)
          << "x  rounds=" << double(tot.b_score_rounds + tot.b_agree_rounds) /
                               double(tot.c_rounds)
          << "x  producer_syncs=" << double(tot.b_producer_syncs) / double(tot.c_producer_syncs)
          << "x  inline_waits=" << double(tot.b_inline_waits) / double(tot.c_inline_waits)
          << "x  d2h_scores=" << double(tot.b_host_copy) / double(tot.c_d2h_scores) << "x";
        lg.note(p.str());
        std::ostringstream q;
        q << "tiers   : tier0=" << tot.c_tier0 << " tier1=" << tot.c_tier1 << " tier2="
          << tot.c_tier2 << " tier3=" << tot.c_tier3 << " ambiguous_groups=" << tot.c_amb_groups
          << " repair_B=" << tot.c_repair_bytes << " repair_rounds=" << tot.c_repair_rounds
          << " journal_B=" << tot.c_journal_bytes << "  (tier0 share of all decisions = "
          << std::fixed << std::setprecision(1)
          << 100.0 * double(tot.c_tier0) /
                 double(tot.c_tier0 + tot.c_tier1 + tot.c_tier2 + tot.c_tier3)
          << "%)";
        lg.note(q.str());
    }

    // ---- readback variants --------------------------------------------------------
    // collectives.cpp:504-533: the baseline always pays bs*k_cand*4 B per depth to get the
    // reduced row onto the host (a host memcpy out of slot.result on the zero-copy path, a
    // hipMemcpy D2H on the fallback path).  The certificate needs only this rank's own
    // slice, which on the zero-copy path is already host-visible in slot.tx.
    {
        uint64_t dense = 0, compact = 0;
        for (int si = 0; si < 3; ++si)
            for (int ki = 0; ki < 2; ++ki)
                for (size_t pi = 0; pi < cases[si][ki].size(); ++pi) {
                    Counters cc{};
                    run_cert(cases[si][ki][pi], theta_for(Ss[si]), 4242, cc, true, false);
                    dense += cc.c_d2h_scores;
                    Counters cc2{};
                    run_cert(cases[si][ki][pi], theta_for(Ss[si]), 4242, cc2, true, true);
                    compact += cc2.c_d2h_scores;
                }
        std::ostringstream o;
        o << "readback: baseline_B=" << tot.b_host_copy << "  cert_dense_B=" << dense
          << "  cert_compacted_B=" << compact
          << "  cert_zero_copy_B=0 (slot.tx is host-visible after sync_producer)";
        lg.note(o.str());
    }

    // ---- forced ambiguity / repair exercise ---------------------------------------
    // The random case matrix never lands on the threshold, so the ambiguous and repair
    // paths are exercised with a vernier row (see y08_block.inc): the depth-1 row of a
    // 1-stream block is tuned until the baseline cum after depth 1 sits where we want it.
    lg.note("");
    lg.note("== Forced ambiguity: vernier row tuned onto the threshold ==");
    {
        const double theta = theta_for(1u);
        Case c0 = make_case(1, 3, 0xB00BULL, Pat::Tuned, 0.4, 5.0);
        Counters cb0{};
        bool ra0 = true;
        const BlockResult rb0 = run_baseline(c0, theta, 7, cb0, ra0);
        lg.check(rb0.depths_run >= 2 && rb0.cum[0][0] >= theta,
                 "depth 0 survives, so depth 1 carries the decision");
        const double cum0 = rb0.cum[0][0];

        KnifeRow r;
        r.k = c0.k_cand;
        r.ids.assign(c0.row_ids(0, 1), c0.row_ids(0, 1) + c0.k_cand);
        r.dots.assign(c0.k_cand, 0.0f);
        const double target = theta / cum0 * (1.0 + 1e-10);
        shape_alpha(r, target, false);
        double rel = 0.0;
        const double p_tuned = tune_row(r, target, rel);
        const size_t row_off = (size_t(0) * c0.K + 1) * c0.k_cand;
        std::memcpy(c0.dots.data() + row_off, r.dots.data(), size_t(c0.k_cand) * sizeof(float));
        lg.check(std::fabs(p_tuned - target) / target < 1e-12,
                 "vernier cascade places the depth-1 row on the target prob");
        {
            std::ostringstream o;
            o << "tuned depth-1 row: cum0=" << std::setprecision(17) << cum0
              << " target_prob=" << target << " achieved=" << p_tuned << " rel=" << rel;
            lg.note(o.str());
        }

        auto set = [&](double x) { c0.dots[row_off + r.search] = float(-x); };
        auto cum1 = [&]() {
            Counters cb{};
            bool ra = true;
            const BlockResult rb = run_baseline(c0, theta, 7, cb, ra);
            return (rb.depths_run >= 2) ? rb.cum[1][0] : 0.0;
        };
        // Two landings: 1e-11 relative (inside the tier-1 float32 box, outside the tier-2
        // double box) and as close to theta as the float32 grid allows (inside tier 2).
        for (int mode = 0; mode < 2; ++mode) {
            const double want = (mode == 0) ? theta * (1.0 + 1e-11) : theta;
            double got = 0.0;
            bisect_value(1e-4, 40.0, set, cum1, want, got);
            Counters cb{}, cc{};
            bool ra = true;
            const BlockResult rb = run_baseline(c0, theta, 7, cb, ra);
            CertResult rc = run_cert(c0, theta, 7, cc, true, false);
            bool match = (rb.st == rc.st) && (rb.depths_run == rc.depths_run);
            if (match)
                for (uint32_t d = 0; d < rb.depths_run; ++d)
                    if (rb.masks[d] != rc.masks[d]) match = false;
            std::ostringstream o;
            o << (mode == 0 ? "tier-2 landing" : "tier-3 landing") << ": cum1="
              << std::setprecision(17) << got << " rel_to_theta=" << (got - theta) / theta
              << " tiers=" << cc.c_tier0 << "/" << cc.c_tier1 << "/" << cc.c_tier2 << "/"
              << cc.c_tier3 << " amb_groups=" << cc.c_amb_groups << " repair_B="
              << cc.c_repair_bytes << " repair_rounds=" << cc.c_repair_rounds << " journal_B="
              << cc.c_journal_bytes << " match=" << (match ? "ok" : "BAD") << " needed_repair="
              << (rc.needed_repair ? "yes" : "no");
            lg.note(o.str());
            lg.check(match, "forced-ambiguity repair reproduces the baseline decision");
            if (mode == 0) {
                lg.check(cc.c_tier2 >= 1 && cc.c_tier3 == 0,
                         "tier 2 resolves a 1e-11 knife edge without a repair");
            } else {
                lg.check(rc.needed_repair && cc.c_tier3 >= 1, "tier 3 was actually reached");
                CertResult rc2 = run_cert(c0, theta, 7, cc, /*journal=*/false, false);
                lg.check(rc2.needed_repair && rc2.failed_closed,
                         "no journal => explicit failure, not a guess");
                lg.note("  journal removed: failed_closed=" +
                        std::string(rc2.failed_closed ? "yes" : "no") + " st=" +
                        std::to_string(rc2.st));
            }
        }
    }

    // ---- theta == 0 (the existing compact path) -----------------------------------
    lg.note("");
    lg.note("== theta = 0 (existing compact winner path, no threshold) ==");
    for (int si = 0; si < 3; ++si)
        for (int ki = 0; ki < 2; ++ki) {
            const uint32_t bs = Ss[si], K = Ks[ki];
            const Case &c = cases[si][ki][1];
            Counters cb{}, cc{};
            bool ra = true;
            BlockResult rb = run_baseline(c, 0.0, 99, cb, ra);
            CertResult rc = run_cert(c, 0.0, 99, cc, true, false);
            bool match = (rb.st == rc.st) && (rb.depths_run == rc.depths_run);
            if (match)
                for (uint32_t d = 0; d < rb.depths_run; ++d) {
                    if (rb.masks[d] != rc.masks[d]) match = false;
                    for (uint32_t b = 0; b < bs; ++b)
                        if (rb.tokens[d][b] != rc.tokens[d][b]) match = false;
                }
            std::ostringstream o;
            o << "S=" << std::setw(2) << bs << " K=" << K << " match=" << (match ? "ok" : "BAD")
              << " wire_B=" << cc.c_wire_bytes << " rounds=" << cc.c_rounds
              << " baseline_rounds=" << (cb.b_score_rounds + cb.b_agree_rounds)
              << " tier0=" << cc.c_tier0 << " tier1=" << cc.c_tier1;
            lg.note(o.str());
            lg.check(match, "theta=0 parity");
        }

    // ---- counterexamples ----------------------------------------------------------
    counterexamples(lg, cases, Ss, Ks);

    // ---- negative controls --------------------------------------------------------
    lg.note("");
    lg.note("== Negative controls ==");
    {
        y08::StepInputs in{};
        std::vector<uint32_t> ids = {10u, 50000u};
        std::vector<float> dots = {1.0f, 1.0f};
        uint32_t counts[1] = {2u}, tk[1] = {2u};
        in.bs = 1;
        in.k_cand = 2;
        in.depth = 1;
        in.ran_mask = 1u;
        in.ids = ids.data();
        in.dots = dots.data();
        in.counts = counts;
        in.target_k = tk;
        std::array<y08::CandPayload, 3> by{};
        by[0].rec[0].valid = true;
        by[0].rec[0].slot = 7;  // out of range for k_cand = 2
        by[0].rec[0].score = 1.0f;
        by[0].rec[0].active = false;
        lg.check(y08::combine_p1(in, g_vocab, by).status == 9u,
                 "malformed slot rejected with E_PROTOCOL");
        by = {};
        by[0].rec[0].valid = true;
        by[0].rec[0].slot = 1;  // id 50000 belongs to rank 1, not the sender
        by[0].rec[0].score = 1.0f;
        lg.check(y08::combine_p1(in, g_vocab, by).status == 9u,
                 "wrong-owner record rejected with E_PROTOCOL");
        std::array<y08::CandPayload, 3> by3{};
        by3[0].rec[0].active = true;
        by3[1].rec[0].active = false;
        lg.check(y08::combine_p1(in, g_vocab, by3).status == 9u,
                 "rank disagreement on the active flag rejected");
        std::array<y08::CandPayload, 3> byst{};
        byst[0].status = 2u;  // E_HIP on one rank only
        lg.check(y08::combine_p1(in, g_vocab, byst).status == 2u,
                 "status consensus takes the smallest non-zero code");
        // A NaN score must not be selected as the winner.
        std::vector<uint32_t> ids3 = {10u, 50000u};
        std::vector<float> dots3 = {NAN, 1.0f};
        Engine e;
        SeqState s;
        uint32_t tok = 0;
        dspine2_select_token(e, s, ids3.data(), dots3.data(), 2, true, 1, 1, nullptr, &tok, nullptr);
        lg.check(tok == 50000u, "baseline skips a non-finite score (tie/filter control)");
        // Ties: equal scores must resolve to the smaller id, as in the baseline.
        std::vector<uint32_t> ids4 = {900u, 100u, 500u};
        std::vector<float> dots4 = {2.f, 2.f, 2.f};
        dspine2_select_token(e, s, ids4.data(), dots4.data(), 3, true, 1, 1, nullptr, &tok, nullptr);
        lg.check(tok == 100u, "baseline tie rule picks the smaller id");
        const y08::F32Box bx = y08::f32_box(1.0 / 3.0);
        lg.check(bx.ok && bx.lo <= 1.0 / 3.0 && bx.hi >= 1.0 / 3.0, "f32 box encloses the value");
        lg.check(y08::f32_box(0.0).lo == 0.0, "f32 box clamps the lower edge at zero");
        lg.check(!y08::f32_box(std::numeric_limits<double>::infinity()).ok,
                 "f32 box rejects a non-finite partial sum");
        lg.check(y08::fp_lo_factor(1023) < 1.0 && y08::fp_hi_factor(1023) > 1.0,
                 "summation factors bracket 1");
        const float m = y08::merged_score(0, -0.0f);
        lg.check(m == 0.0f && !std::signbit(m), "merged -0.0f normalises to +0.0f");
        const double e1 = std::exp(double(-0.0f) - 1.0), e2 = std::exp(double(m) - 1.0);
        lg.check(std::memcmp(&e1, &e2, sizeof(double)) == 0,
                 "-0.0f vs +0.0f merged score gives the same exp term");
        // The certificate's transport glue: an allgather over the existing inline exchange.
        Engine ge[3];
        set_engines(ge);
        const uint32_t bytes = uint32_t(y08::kP1Bytes);
        std::vector<uint8_t> pay[3], got[3];
        for (int r = 0; r < 3; ++r) {
            pay[r].assign(bytes, uint8_t(0xA0 + r));
            got[r].assign(size_t(3) * bytes, 0);
        }
        const void *pp[3] = {pay[0].data(), pay[1].data(), pay[2].data()};
        void *oo[3] = {got[0].data(), got[1].data(), got[2].data()};
        const hm_engine_status_t ok3[3] = {HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        lg.check(allgather_all(ge, ok3, pp, bytes, oo) == HM_ENGINE_OK,
                 "inline allgather of the 92 B phase-1 payload succeeds");
        bool same = true;
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s)
                if (std::memcmp(got[r].data() + size_t(s) * bytes, pay[s].data(), bytes) != 0)
                    same = false;
        lg.check(same, "every rank receives all three 92 B payloads byte for byte");
        std::vector<uint8_t> big(96, 0);
        const void *bp[3] = {big.data(), big.data(), big.data()};
        lg.check(allgather_all(ge, ok3, bp, 96, oo) == HM_ENGINE_E_INVALID,
                 "a 96 B payload does not fit the inline cap and is rejected");
        const hm_engine_status_t bad3[3] = {HM_ENGINE_OK, HM_ENGINE_E_HIP, HM_ENGINE_OK};
        lg.check(allgather_all(ge, bad3, pp, bytes, oo) == HM_ENGINE_E_HIP,
                 "one rank's error status propagates to all three");
        Engine down[3];
        set_engines(down);
        for (int r = 0; r < 3; ++r) down[r].fabric.connected = false;
        lg.check(inline_allgather(down[0], HM_ENGINE_OK, pay[0].data(), bytes, got[0].data()) ==
                     HM_ENGINE_E_RDMA,
                 "a disconnected fabric fails fast instead of skipping the exchange");
        // Sampled mode and the drafting draws are out of scope and must stay untouched: the
        // certificate is guarded on (greedy && min_cum_prob > 0.0), which is exactly the
        // condition under which the baseline asks dspine2_select_token for out_prob.  This
        // check only proves the verbatim sampled path still compiles and runs.
        {
            SeqState s2;
            s2.sp.temperature = 0.8f;
            s2.sp.top_p = 0.95f;
            s2.sp.top_k = 64u;
            s2.sp.seed = 0x1234ULL;
            s2.seq_id = 7u;
            Engine se;
            uint32_t stok = UINT32_MAX;
            double sprob = -1.0;
            const hm_engine_status_t sst =
                dspine2_select_token(se, s2, ids4.data(), dots4.data(), 3, false, 1, 1, nullptr,
                                     &stok, &sprob);
            lg.check(sst == HM_ENGINE_OK && stok < 129280u && sprob >= 0.0 && sprob <= 1.0,
                     "the verbatim sampled path still runs and returns a valid draw");
        }
    }

    lg.note("");
    lg.note("Checks: " + std::to_string(lg.checks) + " passed=" +
            std::to_string(lg.checks - lg.fails) + " failed=" + std::to_string(lg.fails));
    std::ofstream f(out_path);
    f << lg.o.str();
    std::printf("y08 checks=%llu failures=%llu results=%s\n",
                (unsigned long long)lg.checks, (unsigned long long)lg.fails, out_path.c_str());
    return lg.fails ? 1 : 0;
}
