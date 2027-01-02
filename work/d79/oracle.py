#!/usr/bin/env python3
"""D79 bounded interleaving oracle for d01 drop_consumer_fence.

Model: host thread (single), GPU stream A, GPU stream B, prefill worker thread.
All buffer cells are small ints: label(gen,i)=gen*16+i+1, zero=0.
Host acquire(slot) mimics hm_rdma_engine_acquire_ex shrink_clear (out/tx tails).
Producer fence:
  eager direct: enqueue sig kernel then host spins until flag==seq (block_var)
  posted: event record on stream, worker waits event, later drain blocks job
  pipe: per-lane produced/done/consumed signals, host waits old consumed before acq
Ref mode models slot_consumed event record + retired gen + peek-slot retire.
Patch mode: record/retire are no-ops; new fence_stream/drain actions explicit.
"""
import sys, itertools

N = 8  # cells per slot buffer (payload <=8 cells); shrink tail visible

def val(gen, i): return gen * 16 + i + 1

class Builder:
    def __init__(self, S=8, mode="patch"):
        self.S = S; self.mode = mode
        self.stA = []; self.stB = []; self.worker = []; self.host = []
        self.jobs = []; self.seq = 0
        self.epoch = 0; self.slot_epoch = {}; self.retired = 0
        self.expect = {}
        self.trace_notes = []
    def A(self, *ops): self.stA.extend(ops)
    def B(self, *ops): self.stB.extend(ops)
    def enqA(self, ops):
        self.stA.extend(ops); self.host.append(("enq", "A", len(ops)))
    def enqB(self, ops):
        self.stB.extend(ops); self.host.append(("enq", "B", len(ops)))
    def enqA_repeat(self, ops): self.enqA(ops)
    def rec(self, slot, lane):
        # reference record_consumed: event op on lane stream after consumer, host records epoch
        self.epoch += 1
        ev = ("ev", slot, self.epoch)
        if lane == "A": self.enqA([ev])
        else: self.enqB([ev])
        self.host.append(("ref_record", slot, self.epoch))
    def sync_producer(self, lane, var="flag"):
        # fast path: enqueue signal kernel, spin host until flag==seq
        self.seq += 1
        seq = self.seq
        if lane == "A": self.enqA([("sig", var, seq)])
        else: self.enqB([("sig", var, seq)])
        self.host.append(("block_var", var, seq))
        if self.mode == "ref":
            # mark_retired_through(gen_before=events recorded so far)
            self.host.append(("ref_mark", self.epoch))
    def acquire(self, slot, tx_n, out_n):
        if self.mode == "ref":
            self.host.append(("ref_retire", slot))
        self.host.append(("acq", slot, tx_n, out_n))
    def fence_stream(self, lane):
        self.host.append(("block_sync", lane))
    def add_job(self, ticket, var_produced, slot, gen, in_n, out_n, fail=False, raw=None):
        j = len(self.jobs)
        self.jobs.append((var_produced, ticket, slot, gen, in_n, out_n, fail, raw))
        return j

# ---------------- scenario builders ----------------

def build_eager(S=8, mode="patch", stages=18, sizes=None):
    b = Builder(S, mode)
    seq = 0; prev_slot = None
    for k in range(stages):
        gen = k + 1
        slot = seq % S; seq += 1
        if sizes: tx_n, out_n = sizes[k % len(sizes)]
        else: tx_n, out_n = (8, 8) if k % 2 == 0 else (5, 5)
        b.acquire(slot, tx_n, out_n)
        b.enqA([("wr", "tx", slot, gen, tx_n), ("sig", "flag", seq)])
        b.host.append(("block_var", "flag", seq))
        if mode == "ref": b.host.append(("ref_mark", b.epoch))
        b.host.append(("run", slot, gen, tx_n, out_n))
        # consumer reads result on stream after finish
        b.expect[f"c{gen}"] = (gen, out_n)
        b.enqA([("rd_out", slot, out_n, f"c{gen}")])
        if mode == "ref": b.rec(slot, "A")
        b.host.append(("verify", f"c{gen}", gen, out_n))
    return b

def build_spec_hold(S=8, mode="patch", stages=10):
    """dspine2_draft_batch: entry#0 finish sync; silu reads out0;
    ctx#1 finish sync; entry_finish reads out0+out1 (enqueued after ctx fence);
    record_consumed(entry_slot) AFTER entry_finish; then stage reductions."""
    b = Builder(S, mode)
    seq = 0
    # entry #0 big out 8
    slot0 = seq % S; seq += 1
    b.acquire(slot0, 8, 8)
    b.enqA([("wr", "tx", slot0, 1, 8), ("sig", "flag", seq)])
    b.host.append(("block_var", "flag", seq))
    if mode == "ref": b.host.append(("ref_mark", b.epoch))
    b.host.append(("run", slot0, 1, 8, 8))
    # silu consumes entry_proj on GPU (before ctx begin)
    b.expect["silu"] = (1, 8); b.expect["entry_finish0"] = (1, 8); b.expect["entry_finish1"] = (2, 8)
    b.enqA([("rd_out", slot0, 8, "silu")])
    # ctx #1
    slot1 = seq % S; seq += 1
    b.acquire(slot1, 8, 8)
    b.enqA([("wr", "tx", slot1, 2, 8), ("sig", "flag", seq)])
    b.host.append(("block_var", "flag", seq))
    if mode == "ref": b.host.append(("ref_mark", b.epoch))
    b.host.append(("run", slot1, 2, 8, 8))
    # entry_finish reads both mapped results (enqueued AFTER ctx fence)
    b.enqA([("rd_out", slot0, 8, "entry_finish0"), ("rd_out", slot1, 8, "entry_finish1")])
    if mode == "ref":
        # record_consumed(e, entry_slot); ctx slot
        b.rec(slot0, "A"); b.rec(slot1, "A")
    # next stage reduction #2: small out 4 -> shrink tail 4 of slot0 if reused
    for k in range(3, 3 + stages):
        gen = k
        slot = seq % S; seq += 1
        tx_n, out_n = 8, 4
        b.acquire(slot, tx_n, out_n)
        b.enqA([("wr", "tx", slot, gen, tx_n), ("sig", "flag", seq)])
        b.host.append(("block_var", "flag", seq))
        if mode == "ref": b.host.append(("ref_mark", b.epoch))
        b.host.append(("run", slot, gen, tx_n, out_n))
        b.expect[f"c{gen}"] = (gen, out_n)
        b.expect[f"c{gen}"] = (gen, out_n)
        b.enqA([("rd_out", slot, out_n, f"c{gen}")])
        if mode == "ref": b.rec(slot, "A")
        b.host.append(("verify", f"c{gen}", gen, out_n))
    b.host.append(("verify", "entry_finish0", 1, 8))
    b.host.append(("verify", "entry_finish1", 2, 8))
    b.host.append(("verify", "silu", 1, 8))
    return b

def build_dual_exit(S=8, mode="patch", posts=12, next_single_small=True, dual_entry_sync=True):
    """Two lanes pipe posts sharing ring, split_done ordering, then single-lane post.
    Dual post sizes: out_n=8, tx_n=8; next single tx/out=4 -> shrink tail."""
    b = Builder(S, mode)
    Npost = posts
    # schedule of lanes alternate A,B starting A (like turns)
    lanes = ["A" if i % 2 == 0 else "B" for i in range(Npost)]
    next_var = {"A": 0, "B": 0}  # current produced/done/consumed ticket per lane
    job_of_ticket = {}
    host_slot_post = {}
    prod_vals = {"A": 0, "B": 0}
    ticket_seq = {"A": 0, "B": 0}
    # Optional dual entry: start on A, wait on B, host sync both
    b.enqA([("sig", "split_start", 1)])
    b.enqB([("wait_var", "split_start", 1)])
    if dual_entry_sync:
        b.fence_stream("A"); b.fence_stream("B")
    # pipe reads wait old consumed before take_slot
    reads = {}  # slot -> (lane, ticket)
    for i in range(Npost):
        lane = lanes[i]
        slot = b.seq % S  # post consumes seq
        gen = 10 + b.seq
        b.seq += 1
        ticket_seq[lane] += 1; ticket = ticket_seq[lane]
        if mode == "ref": pass
        # drain previous worker job before post
        if i > 0:
            b.host.append(("block_job", i - 1))
        # wait old consumed if previous use had result (all posts here have result)
        if slot in reads:
            old_lane, old_ticket = reads[slot]
            b.host.append(("block_var", "cons_" + old_lane, old_ticket))
        # take_slot shrink (host!) and enq stream ops on lane
        b.host.append(("acq", slot, 8, 8))
        b.host.append(("enq", lane, 5))
        if lane == "A":
            b.stA.extend([("wr", "tx", slot, gen, 8), ("sig", "prod_A", ticket),
                          ("wait_var", "done_A", ticket),
                          ("rd_out", slot, 8, f"dual_{gen}") if False else ("rd_out", slot, 8, f"dual_{gen}"),
                          ("sig", "cons_A", ticket)])
        else:
            b.stB.extend([("wr", "tx", slot, gen, 8), ("sig", "prod_B", ticket),
                          ("wait_var", "done_B", ticket),
                          ("rd_out", slot, 8, f"dual_{gen}"),
                          ("sig", "cons_B", ticket)])
        # worker job waits prod_lane >= ticket
        b.expect[f"dual_{gen}"] = (gen, 8)
        b.add_job(ticket, "prod_" + lane, slot, gen, 8, 8)
        b.host.append(("submit", i))
        reads[slot] = (lane, ticket)
        b.host.append(("verify", f"dual_{gen}", gen, 8))
    # dual end: drain_pipe waits last job; B signals split_done, A waits it
    b.host.append(("block_job", Npost - 1))
    b.enqB([("sig", "split_done", 1)])
    b.enqA([("wait_var", "split_done", 1)])
    if mode == "ref":
        # record_consumed(e) default slot = last acquired slot, event on A stream
        last_slot = (b.seq - 1) % S
        b.rec(last_slot, "A")
    # next single-lane post size 8->4 shrink
    slot = b.seq % S; gen = 10 + b.seq; b.seq += 1
    tx_n, out_n = (4, 4) if next_single_small else (8, 8)
    b.acquire(slot, tx_n, out_n)
    b.enqA([("wr", "tx", slot, gen, tx_n), ("sig", "flag", b.seq)])
    b.host.append(("block_var", "flag", b.seq))
    if mode == "ref": b.host.append(("ref_mark", b.epoch))
    b.host.append(("run", slot, gen, tx_n, out_n))
    b.expect[f"single_{gen}"] = (gen, out_n)
    b.enqA([("rd_out", slot, out_n, f"single_{gen}")])
    if mode == "ref": b.rec(slot, "A")
    b.host.append(("verify", f"single_{gen}", gen, out_n))
    return b

def build_graph(S=8, mode="patch", stages=20):
    """e.graphs/e.mr_ffn: replay per slot writes tx, fence, run, hc_post consumer."""
    b = Builder(S, mode)
    seq = 0
    for k in range(stages):
        gen = k + 1; slot = seq % S; seq += 1
        tx_n, out_n = (8, 8 if k % 3 else 5)
        b.acquire(slot, tx_n, out_n)
        # graph replay ops: writes tx then sig flag
        b.enqA([("wr", "tx", slot, gen, tx_n), ("sig", "flag", seq)])
        b.host.append(("block_var", "flag", seq))
        if mode == "ref": b.host.append(("ref_mark", b.epoch))
        b.host.append(("run", slot, gen, tx_n, out_n))
        b.expect[f"g{gen}"] = (gen, out_n)
        b.enqA([("rd_out", slot, out_n, f"g{gen}")])
        if mode == "ref": b.rec(slot, "A")
        b.host.append(("verify", f"g{gen}", gen, out_n))
    return b

def build_overlap_posted(S=8, mode="patch", chunks=8):
    """apply_engram overlap: GEMM tmp, deferred reserve acquire(overlap),
    copy tx, ev, worker Posted; next chunk GEMM enqueued before drain copy_result."""
    b = Builder(S, mode)
    seq = 0; prev_job = None; prev_out_n = None; prev_gen = None; prev_slot = None
    for k in range(chunks):
        gen = k + 1
        slot = seq % S; seq += 1
        tx_n, out_n = 8, (8 if k % 2 == 0 else 5)
        # next chunk GEMM enqueued on stream before finish drains prior posted
        b.enqA([("wr", "tmp", 0, gen, 8)])
        if k > 0:
            b.host.append(("block_job", prev_job))
            b.expect[f"dst{prev_gen}"] = (prev_gen, prev_out_n)
            b.enqA([("rd_out", prev_slot, prev_out_n, f"dst{prev_gen}", f"dstbuf{prev_gen}"),
                    ("rd_dst", f"dstbuf{prev_gen}", f"gate{prev_gen}")])
        b.acquire(slot, tx_n, out_n)
        j = len(b.jobs)
        evname = f"ev{j}"
        b.enqA([("copy_tmp", slot, gen, tx_n), ("sig", evname, 1)])
        b.add_job(1, evname, slot, gen, tx_n, out_n)
        b.host.append(("submit", j))
        prev_job = j; prev_slot = slot; prev_out_n = out_n; prev_gen = gen
    b.host.append(("block_job", prev_job))
    b.expect[f"dst{prev_gen}"] = (prev_gen, prev_out_n)
    b.enqA([("rd_out", prev_slot, prev_out_n, f"dst{prev_gen}", f"dstbuf{prev_gen}"),
            ("rd_dst", f"dstbuf{prev_gen}", f"gate{prev_gen}")])
    return b

def build_raw_gather(S=8, mode="patch", stages=10):
    """gather_columns: GPU copy local slice -> gbuf on stream, sync_producer, host exchange
    writes peers into gbuf, GPU copy_cols reads gbuf on stream; next local copy ordered."""
    b = Builder(S, mode)
    seq = 0
    for k in range(stages):
        gen = k + 1; slot = seq % S; seq += 1
        b.enqA([("wr_g", 0, gen, 4), ("sig", "flag", seq)])
        b.host.append(("block_var", "flag", seq))
        if mode == "ref": b.host.append(("ref_mark", b.epoch))
        b.host.append(("raw_exchange", slot, gen, 4, 4))
        b.expect[f"gc{gen}"] = (gen, 8)
        b.enqA([("rd_g", 0, 8, f"gc{gen}")])
        if mode == "ref":
            b.epoch += 1
            b.enqA([("ev", slot, b.epoch)])
            b.host.append(("ref_record", slot, b.epoch))
    return b

def build_index_chunks(S=8, mode="patch", chunks=6):
    """dist_index: host validates chunk -> writes host scratch; GPU H2D copies scratch->dev
    (rd_scratch); next chunk host overwrites scratch. Patch fence_stream before exchange
    drains H2D; old retire only waits a slot consumer event."""
    b = Builder(S, mode)
    seq = 0
    for k in range(chunks):
        slot = seq % S; seq += 1
        gen = k + 1
        b.host.append(("pack_g", 0, gen, 4))
        if mode == "patch":
            b.host.append(("block_sync", "A"))
        else:
            b.host.append(("ref_retire", slot))
        b.host.append(("raw_exchange", slot, gen, 4, 4))
        b.host.append(("pack_scratch", gen))
        b.expect[f"h2d{k}"] = (gen, 4)
        b.enqA([("rd_host", gen, 4, f"h2d{k}")])
    return b

def build_error_dual(S=8, mode="patch", posts=8, fail_job=3):
    b = Builder(S, mode, )
    lanes = ["A" if i % 2 == 0 else "B" for i in range(posts)]
    b.fence_stream("A"); b.fence_stream("B") if False else None
    reads = {}; ticket_seq = {"A": 0, "B": 0}
    for i in range(posts):
        lane = lanes[i]; slot = b.seq % S; gen = 20 + b.seq; b.seq += 1
        ticket_seq[lane] += 1; ticket = ticket_seq[lane]
        if i > 0: b.host.append(("block_job", i - 1))
        if slot in reads:
            ol, ot = reads[slot]; b.host.append(("block_var", "cons_" + ol, ot))
        b.host.append(("acq", slot, 8, 8))
        b.host.append(("enq", lane, 5))
        if lane == "A":
            b.stA.extend([("wr", "tx", slot, gen, 8), ("sig", "prod_A", ticket),
                          ("wait_var", "done_A", ticket), ("rd_out", slot, 8, f"e_{gen}"),
                          ("sig", "cons_A", ticket)])
        else:
            b.stB.extend([("wr", "tx", slot, gen, 8), ("sig", "prod_B", ticket),
                          ("wait_var", "done_B", ticket), ("rd_out", slot, 8, f"e_{gen}"),
                          ("sig", "cons_B", ticket)])
        b.add_job(ticket, "prod_" + lane, slot, gen, 8, 8, fail=(i == fail_job))
        b.host.append(("submit", i))
        reads[slot] = (lane, ticket)
    b.host.append(("block_job", posts - 1))
    b.enqB([("sig", "split_done", 1)]); b.enqA([("wait_var", "split_done", 1)])
    b.fence_stream("A"); b.fence_stream("B")
    b.host.append(("assert_err",))
    return b

def build_dual_unequal(S=8, mode="patch"):
    """Dual where lane B stops posting early (unequal turns phases/lists), A continues.
    Next single reuses slot of B's last post; B copy can still be pending."""
    b = Builder(S, mode)
    posts = [("A", 0), ("B", 1), ("A", 2), ("B", 3), ("A", 4), ("B", 5),
             ("A", 6), ("A", 7), ("A", 8), ("A", 9), ("A", 10), ("A", 11), ("A", 12)]
    reads = {}; tseq = {"A": 0, "B": 0}
    for i, (lane, _v) in enumerate(posts):
        slot = b.seq % S; gen = 30 + b.seq; b.seq += 1
        tseq[lane] += 1; ticket = tseq[lane]
        if i > 0: b.host.append(("block_job", i - 1))
        if slot in reads:
            ol, ot = reads[slot]; b.host.append(("block_var", "cons_" + ol, ot))
        b.host.append(("acq", slot, 8, 8)); b.host.append(("enq", lane, 5))
        ops = [("wr", "tx", slot, gen, 8), ("sig", "prod_" + lane, ticket),
               ("wait_var", "done_" + lane, ticket), ("rd_out", slot, 8, f"u_{gen}"),
               ("sig", "cons_" + lane, ticket)]
        if lane == "A": b.stA.extend(ops)
        else: b.stB.extend(ops)
        b.expect[f"u_{gen}"] = (gen, 8)
        b.add_job(ticket, "prod_" + lane, slot, gen, 8, 8)
        b.host.append(("submit", i))
        reads[slot] = (lane, ticket)
    b.host.append(("block_job", len(posts) - 1))
    b.enqB([("sig", "split_done", 1)]); b.enqA([("wait_var", "split_done", 1)])
    if mode == "ref":
        last_slot = (b.seq - 1) % S; b.rec(last_slot, "A")
    slot = b.seq % S; gen = 30 + b.seq; b.seq += 1
    b.acquire(slot, 4, 4)
    b.enqA([("wr", "tx", slot, gen, 4), ("sig", "flag", b.seq)])
    b.host.append(("block_var", "flag", b.seq))
    if mode == "ref": b.host.append(("ref_mark", b.epoch))
    b.host.append(("run", slot, gen, 4, 4))
    b.expect[f"us_{gen}"] = (gen, 4)
    b.enqA([("rd_out", slot, 4, f"us_{gen}")])
    if mode == "ref": b.rec(slot, "A")
    return b

def build_cp_graph(S=8, mode="patch", ops=16, fail_at=None):
    """CpProgram graph: stream does wait acquired -> copy tx -> ready -> wait done -> copy out.
    Worker sequentially acquire(slot shrink), wait ready, transport(done), next."""
    b = Builder(S, mode)
    reads = {}
    for i in range(ops):
        gen = 50 + i; slot = b.seq % S; b.seq += 1
        acq = f"acq{i}"; rdy = f"rdy{i}"; done = f"done{i}"
        # graph stream ops (enqueued progressively? cp program fixed at capture; all enqueued before replay)
        b.enqA([("wait_var", acq, 1), ("wr", "tx", slot, gen, 8), ("sig", rdy, 1),
                ("wait_var", done, 1), ("rd_out", slot, 8, f"cp{gen}")])
        b.expect[f"cp{gen}"] = (gen, 8)
        # worker: acquire sets acq=1 (after shrink), wait ready then transport, post sets done
        b.acquire(slot, 8, 8)
        b.host.append(("set_var", acq, 1))
        j = len(b.jobs)
        b.add_job(1, rdy, slot, gen, 8, 8, fail=(fail_at == i))
        b.host.append(("submit", j))
        # worker sets done after run; model extra worker op via job_done hook? exec_worker sets done var for job name.
        b.host.append(("block_job", j))  # progress loop waits allreduce_signal (done) before next acquire
    return b

# ---------------- simulator ----------------

def run_oracle(script, max_nodes=300000, prefer_lag="B"):
    S = script.S; stA, stB, worker, host = script.stA, script.stB, script.worker, script.host
    jobs = script.jobs
    init = {
        "h": 0, "pcA": 0, "pcB": 0, "wpc": 0, "enqA": 0, "enqB": 0, "sub": 0,
        "tx": tuple(tuple([0]*N) for _ in range(S)),
        "out": tuple(tuple([0]*N) for _ in range(S)),
        "dtx": tuple([0]*S), "dout": tuple([0]*S),
        "tmp": (0,)*N, "gbuf": (0,)*(2*N),
        "dst": {}, "obs": {}, "vars": {}, "job_done": (False,)*len(jobs),
        "evcnt": (0,)*S, "poisonA": False, "poisonB": False,
        "dev_err": False, "fatal": False,
        "pending": {}, "retired": 0,
    }

    def key(s):
        return (s["h"], s["pcA"], s["pcB"], s["wpc"], s["enqA"], s["enqB"], s["sub"],
                s["tx"], s["out"], s["dtx"], s["dout"], s["tmp"], s["gbuf"],
                tuple(sorted(s["dst"].items())), tuple(sorted(s["obs"].items())),
                tuple(sorted((k, v) for k, v in s["vars"].items() if not k.startswith("ev"))),
                tuple(sorted((k, v) for k, v in s["vars"].items() if k.startswith("ev"))),
                s["job_done"], s["evcnt"], s["poisonA"], s["poisonB"], s["dev_err"], s["fatal"],
                tuple(sorted(s["pending"].items())), s["retired"])

    def cp(s):
        ns = dict(s)
        for k in ("dst", "obs", "vars", "pending"):
            ns[k] = dict(s[k])
        return ns

    def exec_stream(s, lane):
        ops = stA if lane == "A" else stB
        pc = s["pcA"] if lane == "A" else s["pcB"]
        enq = s["enqA"] if lane == "A" else s["enqB"]
        if pc >= enq or pc >= len(ops): return None
        op = ops[pc]
        ns = cp(s)
        kind = op[0]
        if kind == "wait_var":
            v = ns["vars"].get(op[1], 0)
            if v == -1:
                ns["poison" + lane] = True; ns["dev_err"] = True
            elif v < op[2]:
                return None
        elif kind == "wr":
            pool, slot, gen, n = op[1], op[2], op[3], op[4]
            if pool == "tmp":
                arr = list(ns["tmp"])
                for i in range(n): arr[i] = val(gen, i)
                ns["tmp"] = tuple(arr)
            else:
                rows = list(ns[pool]); row = list(rows[slot])
                for i in range(n): row[i] = val(gen, i)
                rows[slot] = tuple(row); ns[pool] = tuple(rows)
        elif kind == "copy_tmp":
            slot, gen, n = op[1], op[2], op[3]
            rows = list(ns["tx"]); row = list(rows[slot])
            tmp = ns["tmp"]
            for i in range(n): row[i] = tmp[i]
            rows[slot] = tuple(row); ns["tx"] = tuple(rows)
        elif kind == "wr_g":
            off, gen, n = op[1], op[2], op[3]
            g = list(ns["gbuf"])
            for i in range(n): g[off+i] = val(gen, i)
            ns["gbuf"] = tuple(g)
        elif kind == "rd_out":
            slot, n, cid = op[1], op[2], op[3]
            if ns["poison" + lane]:
                obs = tuple([0]*n)
            else:
                obs = tuple(ns["out"][slot][:n])
            ns["obs"][cid] = obs
            if len(op) > 4:
                d = list(ns["dst"].get(op[4], tuple([0]*N)))
                for i in range(N): d[i] = obs[i] if i < n else 0
                ns["dst"][op[4]] = tuple(d)
            exp = script.expect.get(cid)
            if exp and obs != tuple(val(exp[0], i) for i in range(exp[1])):
                return ("VIOLATION", f"consumer {cid} read slot{slot} got={obs} expect=gen{exp[0]} n{exp[1]}")
        elif kind == "rd_g":
            off, n, cid = op[1], op[2], op[3]
            obs = tuple(ns["gbuf"][off:off+n]); ns["obs"][cid] = obs
            exp = script.expect.get(cid)
            if exp and obs != tuple(val(exp[0], i) for i in range(exp[1])):
                return ("VIOLATION", f"consumer {cid} read gbuf got={obs} expect=gen{exp[0]}")
        elif kind == "rd_dst":
            cid, out = op[1], op[2]
            obs = ns["dst"].get(cid, tuple([0]*n if False else [0]*N))
            ns["obs"][out] = obs
            exp = script.expect.get(cid)
            if exp:
                # dst stores full copied result; compare first exp n
                got = tuple(obs[:exp[1]])
                if got != tuple(val(exp[0], i) for i in range(exp[1])):
                    return ("VIOLATION", f"dst {cid} got={got} expect=gen{exp[0]} n{exp[1]}")
        elif kind == "rd_host":
            gen, n, cid = op[1], op[2], op[3]
            obs = tuple(ns["gbuf"][N + i] for i in range(n))
            ns["obs"][cid] = obs
            exp = script.expect.get(cid)
            if exp and obs != tuple(val(exp[0], i) for i in range(exp[1])):
                return ("VIOLATION", f"h2d {cid} got={obs} expect=gen{exp[0]}")
        elif kind == "sig":
            ns["vars"][op[1]] = max(ns["vars"].get(op[1], 0), op[2])
        elif kind == "ev":
            slot, epoch = op[1], op[2]
            ec = list(ns["evcnt"]); ec[slot] = max(ec[slot], epoch); ns["evcnt"] = tuple(ec)
            ns["vars"]["ev_%d" % slot] = max(ns["vars"].get("ev_%d" % slot, 0), epoch)
        else:
            raise RuntimeError("bad stream op " + str(op))
        if lane == "A": ns["pcA"] = pc + 1
        else: ns["pcB"] = pc + 1
        return ns

    def exec_worker(s):
        j = s["wpc"]
        if j >= len(jobs) or s["sub"] <= j: return None
        varp, ticket, slot, gen, in_n, out_n, fail, raw = jobs[j]
        if s["vars"].get(varp, 0) < ticket: return None
        ns = cp(s)
        # transport reads tx slice produced by GPU/submit
        if not fail:
            got = ns["tx"][slot][:in_n]
            if got != tuple(val(gen, i) for i in range(in_n)):
                return ("VIOLATION", "tx_mismatch job%d slot%d got=%s expect_gen=%d" % (j, slot, got, gen))
            rows = list(ns["out"]); row = list(rows[slot])
            for i in range(out_n): row[i] = val(gen, i)
            rows[slot] = tuple(row); ns["out"] = tuple(rows)
            lane = "A" if varp == "prod_A" else ("B" if varp == "prod_B" else None)
            # set done var matching ticket
            if j + 1 < len(jobs):
                pass
            done_name = "done_" + (varp.split("_")[-1]) if varp.startswith("prod_") else "job_done_%d" % j
            ns["vars"][done_name] = max(ns["vars"].get(done_name, 0), ticket)
            ns["vars"]["jdone_%d" % j] = ticket
            if varp.startswith("rdy"):
                dv = "done" + varp[3:]
                ns["vars"][dv] = 1 if not fail else -1
        else:
            ns["fatal"] = True
            done_name = "done_" + (varp.split("_")[-1]) if varp.startswith("prod_") else "job_done_%d" % j
            ns["vars"][done_name] = -1
        jd = list(ns["job_done"]); jd[j] = True; ns["job_done"] = tuple(jd)
        ns["wpc"] = j + 1
        return ns

    def exec_host(s):
        i = s["h"]
        if i >= len(host): return None
        a = host[i]; ns = cp(s); kind = a[0]
        if kind == "enq":
            lane, n = a[1], a[2]
            if lane == "A":
                if ns["enqA"] + n > len(stA): return None
                ns["enqA"] += n
            else:
                ns["enqB"] += n
        elif kind == "block_var":
            v = ns["vars"].get(a[1], 0)
            if v == -1: pass
            elif v < a[2]: return None
        elif kind == "block_sync":
            lane = a[1]
            if lane == "A":
                if ns["pcA"] < ns["enqA"]: return None
            else:
                if ns["pcB"] < ns["enqB"]: return None
        elif kind == "block_job":
            if not ns["job_done"][a[1]]: return None
        elif kind == "acq":
            slot, tx_n, out_n = a[1], a[2], a[3]
            rows = list(ns["tx"]); row = list(rows[slot]); d = ns["dtx"][slot]
            if tx_n < d:
                for z in range(tx_n, d): row[z] = 0
            rows[slot] = tuple(row); ns["tx"] = tuple(rows)
            dt = list(ns["dtx"]); dt[slot] = tx_n; ns["dtx"] = tuple(dt)
            rows = list(ns["out"]); row = list(rows[slot]); d = ns["dout"][slot]
            if out_n < d:
                for z in range(out_n, d): row[z] = 0
            rows[slot] = tuple(row); ns["out"] = tuple(rows)
            do = list(ns["dout"]); do[slot] = out_n; ns["dout"] = tuple(do)
        elif kind == "run":
            slot, gen, in_n, out_n = a[1], a[2], a[3], a[4]
            got = ns["tx"][slot][:in_n]
            if got != tuple(val(gen, i) for i in range(in_n)):
                return ("VIOLATION", "host run tx_mismatch slot%d got=%s expect_gen=%d" % (slot, got, gen))
            rows = list(ns["out"]); row = list(rows[slot])
            for k in range(out_n): row[k] = val(gen, k)
            rows[slot] = tuple(row); ns["out"] = tuple(rows)
        elif kind == "pack_scratch":
            gen = a[1]; g = list(ns["gbuf"])
            for k in range(4): g[N + k] = val(gen, k)
            ns["gbuf"] = tuple(g)
        elif kind == "ev_op":
            slot, epoch = a[1], a[2]
            # event op appended directly to stream tail (already "enqueued" by action)
            if slot < S:
                pass
            ns["vars"]["ev_%d" % slot] = max(ns["vars"].get("ev_%d" % slot, 0), epoch)
        elif kind == "raw_exchange":
            slot, gen, local_n, peer_n = a[1], a[2], a[3], a[4]
            # host reads local slice written by GPU (tx-like gbuf cell) and writes peers
            g = list(ns["gbuf"])
            loc = g[:local_n]
            if loc != [val(gen, i) for i in range(local_n)]:
                return ("VIOLATION", "raw local mismatch gen%d got=%s" % (gen, loc))
            for k in range(peer_n): g[local_n+k] = val(gen, local_n+k)
            ns["gbuf"] = tuple(g)
        elif kind == "pack_g":
            off, gen, n = a[1], a[2], a[3]
            g = list(ns["gbuf"])
            for k in range(n): g[off+k] = val(gen, k)
            ns["gbuf"] = tuple(g)
        elif kind == "submit":
            ns["sub"] = max(ns["sub"], a[1] + 1)
        elif kind == "assert_err":
            if not (ns["fatal"] and ns["dev_err"]):
                return ("VIOLATION", f"error drain missing fatal={ns['fatal']} dev_err={ns['dev_err']}")
        elif kind == "set_var":
            ns["vars"][a[1]] = max(ns["vars"].get(a[1], 0), a[2])
        elif kind == "verify":
            cid, gen, n = a[1], a[2], a[3]
            got = ns["obs"].get(cid)
            exp = tuple(val(gen, i) for i in range(n))
            if got is not None and got != exp:
                return ("VIOLATION", "consumer %s got=%s expect=%s (gen %d)" % (cid, got, exp, gen))
        elif kind == "ref_record":
            slot, epoch = a[1], a[2]
            ns["pending"][slot] = max(ns["pending"].get(slot, 0), epoch)
        elif kind == "ref_mark":
            ns["retired"] = max(ns["retired"], a[1])
        elif kind == "ref_retire":
            slot = a[1]
            ep = ns["pending"].get(slot, 0)
            if ep > ns["retired"]:
                if ns["vars"].get("ev_%d" % slot, 0) < ep:
                    return None
        else:
            raise RuntimeError("bad host " + str(a))
        ns["h"] = i + 1
        return ns

    # Priority: host first (moves acquire ahead), then lagging stream, then other, then worker
    # but worker must run to release waits. DFS with visited.
    sys.setrecursionlimit(10000)
    visited = set()
    nodes = [0]
    lag_order = ("B", "A") if prefer_lag == "B" else ("A", "B")
    trace = []

    def dfs(s, path):
        k = key(s)
        if k in visited: return None
        visited.add(k)
        nodes[0] += 1
        if nodes[0] > max_nodes: return None
        # try host
        ns = exec_host(s)
        if isinstance(ns, tuple): return (ns, path + ["H-" + str(host[s["h"]][0])])
        if ns is not None:
            r = dfs(ns, path + ["H:" + str(host[s["h"]])])
            if r: return r
        # streams (lag first)
        for lane in lag_order:
            ns = exec_stream(s, lane)
            if isinstance(ns, tuple): return (ns, path + ["S" + lane])
            if ns is not None:
                r = dfs(ns, path + ["S" + lane])
                if r: return r
        ns = exec_worker(s)
        if isinstance(ns, tuple): return (ns, path + ["W"])
        if ns is not None:
            r = dfs(ns, path + ["W"])
            if r: return r
        return None

    res = dfs(init, [])
    return res, nodes[0], len(visited)

def summarize(name, script, max_nodes=300000):
    res, nodes, vis = run_oracle(script, max_nodes=max_nodes)
    if res is None:
        print(f"{name}: PASS (bounded {nodes} nodes / {vis} states)")
        return True
    (kind, msg), trace = res
    print(f"{name}: FAIL {msg} (nodes={nodes}, trace_len={len(trace)})")
    print("  trace:", " ".join(str(x) for x in trace[:80]))
    return False

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 250000
    cases = []
    if which in ("all", "eager"):
        cases += [("eager S8 patch", build_eager(8, "patch")),
                  ("eager S2 patch", build_eager(2, "patch")),
                  ("eager S8 ref", build_eager(8, "ref"))]
    if which in ("all", "spec"):
        cases += [("spec-hold S8 patch", build_spec_hold(8, "patch")),
                  ("spec-hold S8 ref", build_spec_hold(8, "ref")),
                  ("spec-hold S2 patch", build_spec_hold(2, "patch")),
                  ("spec-hold S2 ref", build_spec_hold(2, "ref"))]
    if which in ("all", "dual"):
        cases += [("dual-exit S8 patch", build_dual_exit(8, "patch")),
                  ("dual-exit S8 ref", build_dual_exit(8, "ref")),
                  ("dual-exit S2 patch", build_dual_exit(2, "patch")),
                  ("dual-unequal S8 patch", build_dual_unequal(8, "patch")),
                  ("dual-unequal S8 ref", build_dual_unequal(8, "ref"))]
    if which in ("all", "graph"):
        cases += [("graph S8 patch", build_graph(8, "patch")),
                  ("graph S2 patch", build_graph(2, "patch")),
                  ("cp-graph S8 patch", build_cp_graph(8, "patch")),
                  ("cp-graph S2 patch", build_cp_graph(2, "patch"))]
    if which in ("all", "overlap"):
        try:
            cases += [("posted-overlap S8 patch", build_overlap_posted(8, "patch")),
                      ("posted-overlap S2 patch", build_overlap_posted(2, "patch"))]
        except Exception as e:
            print("build overlap err", e)
    if which in ("all", "raw"):
        cases += [("raw-gather S8 patch", build_raw_gather(8, "patch")),
                  ("raw-gather S8 ref", build_raw_gather(8, "ref")),
                  ("raw-gather S2 patch", build_raw_gather(2, "patch")),
                  ("index-chunks S8 patch", build_index_chunks(8, "patch")),
                  ("index-chunks S8 ref", build_index_chunks(8, "ref"))]
    if which in ("all", "error"):
        cases += [("error-dual S8 patch", build_error_dual(8, "patch"))]
    for n, sc in cases:
        summarize(n, sc, budget)
