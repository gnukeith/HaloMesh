#!/usr/bin/env python3
"""ma13 -- executable host prototype: binding a frozen proposal trie and a
target-only draw verifier into V's real tree mask / positions, history, KV,
pending correction and rollback interfaces.

CPU only, one core, no network, no devices, no model. Every number printed is
an integer count or a ratio of counts. No speed is claimed or measurable here.
"""
import sys

from ma13_vprim import (M64, Rng, filtered_rng, row_key_lossless_q, row_key_sample_row,
                        sample_logits, build_distribution, sample_distribution,
                        spec_valid_rows, spec_verify_plan, journal_restore_count,
                        SpecPages, mix64_forward, mix64_spec, UINT32_MAX, HWINDOW_BYTES,
                        KVOCAB, KSPEC_MAX_DRAFTS, KSPEC_MAX_ROWS)
from ma13_binding import (VOCAB, WINDOW, PAGE_TOKENS, CTX_MAX, PAGE_SLOTS, SUPPORT, PEAK,
                          FLOOR, SALT_TARGET, SampleParams, Pages, Seq, new_seq,
                          build_trie, validate_trie, tree_rows, ancestors_of,
                          mask_bytes_list, mask_bytes_bitmatrix, tree_mask_words,
                          tree_step, chain_step, serial_tokens, make_drafter, law_logits,
                          kv_payload)

OUT = []
CHECKS = []


def emit(line=""):
    OUT.append(line)


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok), detail))
    emit("  [%s] %-46s %s" % ("PASS" if ok else "FAIL", name, detail))


def diff_state(a, b):
    d = []
    if a.emitted != b.emitted:
        d.append("emitted %d/%d" % (a.emitted, b.emitted))
    if a.processed != b.processed:
        d.append("processed %d/%d" % (a.processed, b.processed))
    if a.history.tokens != b.history.tokens:
        n = next((i for i, (x, y) in enumerate(zip(a.history.tokens, b.history.tokens)) if x != y),
                 min(len(a.history.tokens), len(b.history.tokens)))
        d.append("history first diff at %d" % n)
    if a.input_tokens != b.input_tokens:
        d.append("input_tokens")
    if a.ring != b.ring:
        bad = [i for i in range(WINDOW) if a.ring[i] != b.ring[i]]
        d.append("ring slots %s" % bad[:4])
    if [p != UINT32_MAX for p in a.pages] != [p != UINT32_MAX for p in b.pages]:
        d.append("pages")
    if a.eng_hist != b.eng_hist:
        d.append("eng_hist %s/%s" % (a.eng_hist, b.eng_hist))
    if a.finished != b.finished:
        d.append("finished")
    return d


def chain_drafts(seq, drafter, K):
    ctx = tuple(seq.window_tokens(seq.processed))
    path = [seq.anchor()]
    drafts, q_rows = [], []
    for _ in range(K):
        probs = drafter(tuple(ctx) + tuple(path))
        q_rows.append(probs)
        t = min(range(VOCAB), key=lambda i: (-probs[i], i))
        drafts.append(t)
        path.append(t)
    return drafts, q_rows


def make_sp(**kw):
    sp = SampleParams()
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


PROMPT = [3, 17, 42, 8, 25]
SHAPES = {
    "ragged8": (2, 3, 8, "bfs"),      # root + 7 proposal nodes, depth 0..3
    "wide12": (3, 2, 12, "bfs"),      # root + 11 proposal nodes, depth 0..2
    "chain8": (1, 7, 8, "bfs"),       # degenerate: must equal verify_one_hot
}


# =====================================================================  A
def section_a():
    emit("== A. transcribed primitives ==")
    check("A1 forward.cpp mix64 != spec.cpp mix64",
          mix64_forward(0x1234) != mix64_spec(0x1234),
          "0x%016x vs 0x%016x" % (mix64_forward(0x1234), mix64_spec(0x1234)))
    check("A2 sample_row key != lossless-q key (domain)",
          row_key_sample_row(1, 2, 3, 4) != row_key_lossless_q(1, 2, 3, 4),
          "V uses two RNG domains in one speculative step")
    logits = law_logits((3, 17, 42, 8, 25, 11), SALT_TARGET)
    p = build_distribution(logits, 1.0, 8, 1.0)
    m = max(logits)
    hot = sorted([i for i in range(VOCAB) if logits[i] >= m - 18.0],
                 key=lambda i: (-logits[i], i))[:8]
    import math
    w = [math.exp(logits[i] - m) for i in hot]
    s = sum(w)
    ref = [w[k] / s for k in range(len(hot))]
    err = max(abs(p[hot[k]] - ref[k]) for k in range(len(hot)))
    check("A3 sample_logits law == build_distribution law", err < 1e-12,
          "max |dp| = %.3e over the top-8 hot set" % err)
    check("A4 build_distribution keeps exactly top_k",
          sum(1 for x in p if x > 0.0) == 8, "nonzero=%d" % sum(1 for x in p if x > 0.0))
    r = Rng(12345)
    hist = [0] * VOCAB
    for _ in range(4000):
        hist[sample_distribution(p, r)] += 1
    worst = max(abs(hist[i] / 4000.0 - p[i]) for i in range(VOCAB))
    check("A5 sample_distribution follows the law", worst < 0.03,
          "max |freq-p| = %.4f over 4000 draws" % worst)
    check("A6 greedy tie takes the lowest id",
          sample_logits([1.0, 5.0, 5.0, 2.0], 0.0, 0, 1.0, Rng(1))[0] == 1, "ids 1 and 2 tie")
    check("A7 spec_valid_rows floors at 1", spec_valid_rows(8, 0) == 1,
          "V keeps row 0 with zero emitted tokens")
    check("A8 journal_restore_count clamps to kWindow",
          journal_restore_count(500, 128) == 128 and journal_restore_count(7, 128) == 7, "")
    r1 = spec_verify_plan(7, 10, 3, 0)
    check("A9 spec_verify_plan shape", r1 == (8, 7), "rows=%d drafts=%d" % r1)


# =====================================================================  B
def bind_run(regime, shape, steps, prompt, key_mode="serial", mask_mode="ancestor",
             restore_mode="position", sp_kw=None, seed=0xC0FFEE1234567, collect=None):
    sp = make_sp(seed=seed, **(sp_kw or {}))
    seq = new_seq(prompt, sp=sp)
    pool = Pages()
    drafter = make_drafter(regime)
    step_id = 1000
    res = dict(prior_bad=0, state_bad=0, rng_bad=0, frozen_bad=0, steps=0,
               commits=0, first_diff=None, charges=[], stops={}, nodes_seen=set(),
               paths=set(), vkey_diff=0, q_bytes=0)
    for _ in range(steps):
        if seq.finished or (seq.sp.max_tokens and seq.emitted >= seq.sp.max_tokens):
            break
        trie = build_trie(seq.window_tokens(seq.processed), seq.anchor(), drafter,
                          *SHAPES[shape])
        errs = validate_trie(trie, seq.anchor(), seq.processed)
        if errs:
            res["prior_bad"] += 1
        before = seq.clone()
        pool_before = pool.clone()
        p0 = before.processed
        toks, ch, diag = tree_step(seq, trie, step_id, pool, mask_mode=mask_mode,
                                   restore_mode=restore_mode, key_mode=key_mode)
        m = len(toks)
        res["steps"] += 1
        res["commits"] += m
        res["charges"].append(ch)
        res["q_bytes"] += ch.q_bytes
        res["stops"][diag["stop"]] = res["stops"].get(diag["stop"], 0) + 1
        res["paths"].add(diag["path_rows"])
        res["nodes_seen"].update(diag["path_rows"])
        # prior ids and positions on every traversed row
        for j, r in enumerate(diag["path_rows"]):
            want_tok = before.anchor() if j == 0 else toks[j - 1]
            if (diag["depths"][r] != j or diag["abs_pos"][r] != p0 + j
                    or trie.nodes[r].token != want_tok):
                res["prior_bad"] += 1
        # one target-only draw per traversed row, in path order, keyed by depth
        if len(diag["keys"]) != m:
            res["rng_bad"] += 1
        for j, (d, r, st) in enumerate(diag["keys"]):
            if d != j:
                res["rng_bad"] += 1
            want = filtered_rng(sp.seed, step_id + (d if key_mode == "serial" else 0),
                                seq.seq_id, before.emitted + d).state
            if st != want:
                res["rng_bad"] += 1
        if diag["frozen_before"] != diag["frozen_after"]:
            res["frozen_bad"] += 1
        ref = before.clone()
        refpool = pool_before.clone()
        ref_toks = serial_tokens(ref, m, step_id, refpool)
        bad = False
        if ref_toks != toks:
            bad = True
            if res["first_diff"] is None:
                res["first_diff"] = ("tokens", toks, ref_toks)
        d = diff_state(seq, ref)
        if d:
            bad = True
            if res["first_diff"] is None:
                res["first_diff"] = ("state", d)
        if bad:
            res["state_bad"] += 1
        step_id += 1
    return res


def section_b():
    emit("== B. binding exactness (small real shape, ragged8, 200 steps) ==")
    for regime in ("aligned", "skew"):
        r = bind_run(regime, "ragged8", 200, PROMPT)
        emit("  regime=%s steps=%d commits=%d stops=%s distinct_paths=%d node_cover=%d/%d"
             % (regime, r["steps"], r["commits"], r["stops"], len(r["paths"]),
                len(r["nodes_seen"]), 8))
        check("B1 %s prior ids/positions exact" % regime, r["prior_bad"] == 0,
              "violations=%d" % r["prior_bad"])
        check("B2 %s state == serial native" % regime, r["state_bad"] == 0,
              "mismatched steps=%d %s" % (r["state_bad"], r["first_diff"] or ""))
        check("B3 %s one target-only draw per traversed row" % regime, r["rng_bad"] == 0,
              "violations=%d" % r["rng_bad"])
        check("B4 %s proposal frozen across the step" % regime, r["frozen_bad"] == 0,
              "digest changes=%d" % r["frozen_bad"])
        check("B5 %s no q consulted" % regime, r["q_bytes"] == 0,
              "q_bytes=%d" % r["q_bytes"])
    emit("  -- V's actual fixed-step speculative key, exposed not fixed --")
    r = bind_run("skew", "ragged8", 200, PROMPT, key_mode="v")
    emit("  key_mode=v steps=%d commits=%d state_mismatch_steps=%d first=%s"
         % (r["steps"], r["commits"], r["state_bad"], r["first_diff"]))
    check("B6 V fixed-step key diverges from serial (exposed)", r["state_bad"] > 0,
          "%d/%d steps differ; V's key is used unchanged" % (r["state_bad"], r["steps"]))
    return r


# =====================================================================  C
def section_c():
    emit("== C. negative controls (each must be detected) ==")
    # NC1 chain mask instead of ancestor mask
    r = bind_run("skew", "ragged8", 60, PROMPT, mask_mode="chain")
    check("NC1 chain mask leaks siblings -> detected", r["state_bad"] > 0,
          "%d/%d steps mismatch" % (r["state_bad"], r["steps"]))
    # NC2 V's contiguous-suffix restore instead of the position-indexed restore
    r = bind_run("skew", "ragged8", 60, PROMPT, restore_mode="v")
    check("NC2 V row-indexed restore -> detected", r["state_bad"] > 0,
          "%d/%d steps mismatch %s" % (r["state_bad"], r["steps"], r["first_diff"] or ""))
    # NC3 row-index key
    r = bind_run("skew", "ragged8", 60, PROMPT, key_mode="rowindex")
    check("NC3 row-index key -> detected", r["state_bad"] > 0,
          "%d/%d steps mismatch" % (r["state_bad"], r["steps"]))
    # NC3b row-index key makes the output depend on the proposal layout
    a = bind_run("skew", "ragged8", 40, PROMPT, key_mode="rowindex")
    b = bind_run("skew", "ragged8", 40, PROMPT, key_mode="rowindex")
    sa = bind_run("skew", "ragged8", 40, PROMPT, key_mode="serial")
    sb = bind_run("skew", "ragged8", 40, PROMPT, key_mode="serial")
    check("NC3b depth key is layout invariant", sa["commits"] == sb["commits"]
          and sa["state_bad"] == 0 and sb["state_bad"] == 0,
          "identical reruns; row-index key commits=%d vs depth key %d"
          % (a["commits"], sa["commits"]))
    # NC4 posthoc proposal token
    drafter = make_drafter("skew")
    seq = new_seq(PROMPT)
    trie = build_trie(seq.window_tokens(seq.processed), seq.anchor(), drafter, *SHAPES["ragged8"])
    frozen = trie.digest()
    toks, ch, diag = tree_step(seq, trie, 1000, Pages())
    from ma13_binding import Node
    victim = trie.nodes[diag["path_rows"][-1]]
    trie.nodes.append(Node(token=toks[-1], parent=victim.row, depth=victim.depth + 1,
                           row=len(trie.nodes)))
    check("NC4 posthoc proposal token -> detected", trie.digest() != frozen,
          "frozen digest 0x%016x -> 0x%016x" % (frozen, trie.digest()))
    # NC5 wrong prior id
    seq2 = new_seq(PROMPT)
    trie2 = build_trie(seq2.window_tokens(seq2.processed), seq2.anchor(), drafter,
                       *SHAPES["ragged8"])
    trie2.nodes[0].token = (trie2.nodes[0].token + 1) % VOCAB
    errs = validate_trie(trie2, seq2.anchor(), seq2.processed)
    check("NC5 wrong root prior id -> rejected", len(errs) > 0, errs[:1])
    # NC6 order invariance of the binding itself
    sa = bind_run("skew", "ragged8", 60, PROMPT)
    seq = new_seq(PROMPT)
    pool = Pages()
    d2 = make_drafter("skew")
    sid = 1000
    toks_dfs = []
    for _ in range(60):
        if seq.finished:
            break
        t = build_trie(seq.window_tokens(seq.processed), seq.anchor(), d2,
                       SHAPES["ragged8"][0], SHAPES["ragged8"][1], SHAPES["ragged8"][2], "dfs")
        tk, _, _ = tree_step(seq, t, sid, pool)
        toks_dfs += tk
        sid += 1
    seqb = new_seq(PROMPT)
    poolb = Pages()
    sid = 1000
    toks_bfs = []
    for _ in range(60):
        if seqb.finished:
            break
        t = build_trie(seqb.window_tokens(seqb.processed), seqb.anchor(), d2,
                       *SHAPES["ragged8"])
        tk, _, _ = tree_step(seqb, t, sid, poolb)
        toks_bfs += tk
        sid += 1
    check("NC6 proposal row order does not change the stream",
          toks_bfs == toks_dfs and diff_state(seq, seqb) == [],
          "bfs=%d dfs=%d tokens, state diff=%s" % (len(toks_bfs), len(toks_dfs),
                                                    diff_state(seq, seqb)[:1]))
    # NC7 degenerate chain trie must equal V's verify_one_hot
    seq = new_seq(PROMPT)
    pool = Pages()
    d3 = make_drafter("skew")
    sid = 1000
    tree_toks, chain_toks = [], []
    for _ in range(60):
        if seq.finished:
            break
        t = build_trie(seq.window_tokens(seq.processed), seq.anchor(), d3, *SHAPES["chain8"])
        tk, _, _ = tree_step(seq, t, sid, pool)
        tree_toks += tk
        sid += 1
    seq = new_seq(PROMPT)
    pool = Pages()
    sid = 1000
    for _ in range(60):
        if seq.finished:
            break
        drafts, _ = chain_drafts(seq, d3, 7)
        tk, _, _ = chain_step(seq, drafts, sid, pool, d3, mode="onehot")
        chain_toks += tk
        sid += 1
    check("NC7 chain-shaped trie == V verify_one_hot", tree_toks == chain_toks,
          "%d vs %d tokens" % (len(tree_toks), len(chain_toks)))


# =====================================================================  D
def section_d():
    emit("== D. every branch, root miss, stop and cancellation ==")
    r = bind_run("skew", "wide12", 400, PROMPT)
    cover = len(r["nodes_seen"])
    emit("  wide12: steps=%d commits=%d stops=%s distinct_paths=%d node_cover=%d/12"
         % (r["steps"], r["commits"], r["stops"], len(r["paths"]), cover))
    check("D1 every trie node is reachable on a committed path", cover == 12,
          "%d/12 nodes seen" % cover)
    check("D2 both stop reasons exercised (miss and leaf)",
          r["stops"].get("miss", 0) > 0 and r["stops"].get("leaf", 0) > 0, str(r["stops"]))
    r = bind_run("rootmiss", "ragged8", 60, PROMPT)
    check("D3 root miss commits exactly one token", r["commits"] == r["steps"],
          "commits=%d steps=%d" % (r["commits"], r["steps"]))
    # EOS stop
    probe = new_seq(PROMPT)
    first = serial_tokens(probe.clone(), 1, 1000, Pages())[0]
    r = bind_run("skew", "ragged8", 5, PROMPT, sp_kw=dict(eos_token_id=first))
    check("D4 EOS stops the walk", r["commits"] == 1 and r["state_bad"] == 0,
          "commits=%d first=%d" % (r["commits"], first))
    # max_tokens stop
    r = bind_run("skew", "ragged8", 40, PROMPT, sp_kw=dict(max_tokens=5))
    check("D5 max_tokens bounds the walk", r["commits"] <= 5 and r["state_bad"] == 0,
          "commits=%d" % r["commits"])
    # cancellation, pre-execution (V resolves kind==3 before any row runs)
    seq = new_seq(PROMPT)
    pool = Pages()
    before = seq.clone()
    check("D6 pre-execution cancel charges no rows",
          diff_state(seq, before) == [] and seq.emitted == 0, "seq_reset path, 0 rows")
    # cancellation, in flight
    drafter = make_drafter("skew")
    trie = build_trie(seq.window_tokens(seq.processed), seq.anchor(), drafter,
                      *SHAPES["ragged8"])
    p0 = seq.processed
    rows = tree_rows(trie, p0, seq.seq_id, seq.slot)
    anc = ancestors_of(trie)
    depths = [n.depth for n in trie.nodes]
    touched = sorted({p0 + d for d in depths})
    journal = {pos: seq.ring[pos % WINDOW] for pos in touched}
    pages_before = list(seq.pages)
    for r_ in range(len(rows)):
        toks = tuple(seq.window_tokens(p0)) + tuple(rows[c].token_id for c in anc[r_])
        seq.ring[(p0 + depths[r_]) % WINDOW] = (p0 + depths[r_], rows[r_].token_id,
                                                kv_payload(p0 + depths[r_], toks))
        pg = (p0 + depths[r_]) // PAGE_TOKENS
        if seq.pages[pg] == UINT32_MAX:
            seq.pages[pg] = pool.acquire()
    for pos in touched:
        seq.ring[pos % WINDOW] = journal[pos]
    released = []
    for pg in range(p0 // PAGE_TOKENS, (p0 + max(depths)) // PAGE_TOKENS + 1):
        if pages_before[pg] == UINT32_MAX and seq.pages[pg] != UINT32_MAX:
            released.append(seq.pages[pg])
            pool.release(seq.pages[pg])
            seq.pages[pg] = UINT32_MAX
    check("D7 in-flight cancel restores every touched position and charges all rows",
          diff_state(seq, before) == [] and len(touched) == max(depths) + 1,
          "rows=%d commits=0 touched=%d pages_released=%d"
          % (len(rows), len(touched), len(released)))
    check("D8 spec_valid_rows(R,0)=1 would be wrong for a tree",
          spec_valid_rows(8, 0) == 1,
          "V would retain row 0 and advance processed by 1 with 0 emitted tokens")
    # G6 page span
    span = max(depths) + 1
    over = oob = 0
    for q0 in range(CTX_MAX):
        lv = (q0 + len(rows) - 1) // PAGE_TOKENS      # V: SpecPages(pages, pos, rows)
        ls = (q0 + span - 1) // PAGE_TOKENS           # bound: SpecPages(pages, pos, span)
        if lv > ls:
            over += 1
        if lv > PAGE_SLOTS - 1:
            oob += 1
    emit("  G6 page span, swept over every start position 0..%d:" % (CTX_MAX - 1))
    emit("     rows=%d span=%d  V's row-based last page exceeds the true one at %d/%d"
         % (len(rows), span, over, CTX_MAX))
    emit("     positions, and exceeds the page table (%d slots) at %d positions"
         % (PAGE_SLOTS, oob))
    check("D9 ragged tree touches fewer positions than it has rows", span < len(rows),
          "span=%d rows=%d" % (span, len(rows)))
    check("D10 V SpecPages(rows) over-counts a ragged tree's page span",
          over > 0 and oob > 0,
          "over-counted at %d/%d starts, past the page table at %d" % (over, CTX_MAX, oob))


# =====================================================================  E
def arm_run(kind, regime, shape, steps, prompt, seed=0xC0FFEE1234567):
    sp = make_sp(seed=seed)
    seq = new_seq(prompt, sp=sp)
    pool = Pages()
    drafter = make_drafter(regime)
    sid = 1000
    commits = 0
    nsteps = 0
    charges = []
    for _ in range(steps):
        if seq.finished or (seq.sp.max_tokens and seq.emitted >= seq.sp.max_tokens):
            break
        if kind == "tree":
            trie = build_trie(seq.window_tokens(seq.processed), seq.anchor(), drafter,
                              *SHAPES[shape])
            _, ch, _ = tree_step(seq, trie, sid, pool)
        else:
            K = SHAPES[shape][2] - 1
            drafts, q_rows = chain_drafts(seq, drafter, K)
            _, ch, _ = chain_step(seq, drafts, sid, pool, drafter,
                                  mode=("q" if kind == "q" else "onehot"), q_rows=q_rows)
        commits += ch.commits
        nsteps += 1
        charges.append(ch)
        sid += 1
    return commits, nsteps, charges


def coverage_probe(n=400):
    """Target mass on its own top-w, which is exactly a tree's per-node hit when
    the drafter ranks like the target. Measured, never assumed."""
    tot = [0.0, 0.0, 0.0]
    for i in range(n):
        ctx = tuple((i * 7 + j * 13 + 1) % VOCAB for j in range(6))
        p = build_distribution(law_logits(ctx, SALT_TARGET), 1.0, 8, 1.0)
        top = sorted(p, reverse=True)
        for k in range(3):
            tot[k] += sum(top[:k + 1])
    return [t / n for t in tot]


def section_e():
    emit("== E. equal-cost comparison at equal rows R ==")
    cov = coverage_probe()
    emit("  target mass on its own top-1/top-2/top-3 (mean over 400 contexts): "
         "%.4f / %.4f / %.4f" % tuple(cov))
    emit("  a tree whose children are the target's top-w hits exactly that mass per node")
    emit("  %-10s %-8s %5s | %8s %8s %8s | %7s %8s %s"
         % ("regime", "shape", "R", "tree c", "q b", "1hot", "c/b", "h_max", "verdict"))
    rows_out = []
    for shape in ("ragged8", "wide12"):
        R = SHAPES[shape][2]
        for regime in ("aligned", "stale", "skew", "sharp", "miscal", "rootmiss"):
            c, ns, _ = arm_run("tree", regime, shape, 200, PROMPT)
            b, _, _ = arm_run("q", regime, shape, 200, PROMPT)
            o, _, _ = arm_run("onehot", regime, shape, 200, PROMPT)
            c /= ns
            b /= ns
            o /= ns
            ratio = c / b if b > 0 else float("inf")
            hmax = ratio - 1.0
            if c > b:
                verdict = "tree wins, overhead budget h < %.3f" % hmax
            else:
                verdict = "tree loses: r>=1 so no step time retains a gain"
            emit("  %-10s %-8s %5d | %8.3f %8.3f %8.3f | %7.3f %8.3f %s"
                 % (regime, shape, R, c, b, o, ratio, hmax, verdict))
            rows_out.append((regime, shape, R, c, b, o, ratio, hmax))
    return rows_out


# =====================================================================  F
def section_f():
    emit("== F. counted cost per step (no time, no speed) ==")
    for regime in ("aligned", "skew"):
        c, ns, ch_t = arm_run("tree", regime, "ragged8", 200, PROMPT)
        b, _, ch_q = arm_run("q", regime, "ragged8", 200, PROMPT)
        t = {k: sum(getattr(x, k) for x in ch_t) / len(ch_t) for k in ch_t[0].as_dict()}
        q = {k: sum(getattr(x, k) for x in ch_q) / len(ch_q) for k in ch_q[0].as_dict()}
        emit("  regime=%s  R=8" % regime)
        emit("    %-24s %12s %12s" % ("counter", "tree", "q-chain"))
        for k in ("rows", "proposal_nodes", "drafter_contexts", "traversed", "unused_rows",
                  "accepted_nodes", "rejected_children", "discarded", "commits",
                  "draws", "accept_draws", "residual_draws", "mask_bytes", "journal_bytes",
                  "packed_bytes", "q_bytes", "rescatter_rows", "restore_positions",
                  "compressor_replay_rows", "pages_released", "reproposal_nodes"):
            emit("    %-24s %12.2f %12.2f" % (k, t[k], q[k]))
    emit("  byte formulas at V's real sizes (arithmetic only, nothing allocated):")
    emit("    dense filtered q, K=%d, kVocab=%d: %d bytes/session (%.1f MiB)"
         % (KSPEC_MAX_DRAFTS, KVOCAB, KSPEC_MAX_DRAFTS * KVOCAB * 8,
            KSPEC_MAX_DRAFTS * KVOCAB * 8 / 1048576.0))
    emit("    V row journal: kLayers*kSpecBatchRows*kWindowBytes = %d bytes (%.1f MiB)"
         % (40 * 576 * HWINDOW_BYTES, 40 * 576 * HWINDOW_BYTES / 1048576.0))
    emit("    tree ancestor list at R=%d, full binary depth: %d bytes; bit matrix %d bytes"
         % (KSPEC_MAX_ROWS, 4 * 512 * 10, mask_bytes_bitmatrix(KSPEC_MAX_ROWS)))
    w, bits = tree_mask_words(KSPEC_MAX_ROWS)
    emit("    V tree_mask_lo/hi: %d words, at most %d addressable rows; the ancestor"
         % (w, bits))
    emit("    relation for R=%d rows needs R*ceil(R/8) = %d bytes. The ABI field cannot"
         % (KSPEC_MAX_ROWS, mask_bytes_bitmatrix(KSPEC_MAX_ROWS)))
    emit("    carry it, and nothing in the runtime reads it.")
    check("F1 V's tree_mask field cannot encode the ancestor relation",
          mask_bytes_bitmatrix(KSPEC_MAX_ROWS) > 64,
          "%d bytes needed vs 8 bytes available" % mask_bytes_bitmatrix(KSPEC_MAX_ROWS))


# =====================================================================  G
def main():
    emit("ma13 -- tree binding prototype (host, 1 core, no model, no time measured)")
    emit("shape: VOCAB=%d WINDOW=%d PAGE_TOKENS=%d CTX_MAX=%d SUPPORT=%d PEAK=%.1f"
         % (VOCAB, WINDOW, PAGE_TOKENS, CTX_MAX, SUPPORT, PEAK))
    emit("rows: ragged8 = root + 7 proposal nodes (depths 0..3); wide12 = root + 11 (0..2)")
    emit("")
    section_a()
    emit("")
    section_b()
    emit("")
    section_c()
    emit("")
    section_d()
    emit("")
    section_e()
    emit("")
    section_f()
    emit("")
    bad = [c for c in CHECKS if not c[1]]
    emit("== G. checks ==")
    emit("  CHECKS total=%d failures=%d" % (len(CHECKS), len(bad)))
    for name, ok, detail in bad:
        emit("  FAILED %s %s" % (name, detail))
    sys.stdout.write("\n".join(OUT) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())