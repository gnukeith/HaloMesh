#!/usr/bin/env python3
"""Bind D222 facts to exact source lines and emit the surface field matrix."""
import hashlib, json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CYC = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
V = CYC.parent / "reference-v8" / "kernels"
W = CYC.parent / "reference-wave8" / "kernels"
H = CYC.parent / "reference-v8" / "control-plane"
G = CYC.parent / "reference-wave8" / "control-plane"
F15 = CYC / "pinned" / "f15" / "candidate"
V1 = CYC / "compare-v1"

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def find(path, needle, label):
    p = pathlib.Path(path)
    lines = p.read_text(errors="replace").splitlines()
    for i, l in enumerate(lines, 1):
        if needle in l:
            return {"label": label, "file": str(p), "line": i, "snippet": l.strip()[:180],
                    "sha256": sha(p)}
    raise SystemExit(f"MISSING ANCHOR {label}: {needle!r} in {p}")

src = {
    "V": V / "runtime" / "src", "W": W / "runtime" / "src",
    "H": H / "src", "G": G / "src", "F": F15 / "runtime" / "src",
    "prod": ROOT / "build" / "prod" / "runtime" / "src",
}
anchors = [
    find(src["V"] / "forward.cpp", "void TokenSink::emit(", "V.cb.emit"),
    find(src["V"] / "forward.cpp", "event.flags = (s.emitted ? 0u : 1u)", "V.cb.event_flags"),
    find(src["V"] / "forward.cpp", "event.index = s.emitted;", "V.cb.event_index"),
    find(src["V"] / "runtime_internal.hpp", "struct hm_token_event_t", "V.cb.event_struct")
        if (src["V"] / "runtime_internal.hpp").read_text().find("struct hm_token_event_t") >= 0
        else find(F15 / "include" / "halomesh_engine.h", "} hm_token_event_t;", "F.cb.event_struct"),
    find(src["H"] / "ffi.rs", "let Some(relative_index) = u64::from(event.index).checked_sub(track.emitted_base)", "H.cb.relative_index"),
    find(src["H"] / "ffi.rs", "if event.flags & !0x0f != 0 {", "H.cb.flags_mask"),
    find(src["H"] / "ffi.rs", "track.last_token_id = event.token_id;", "H.cb.last_token"),
    find(src["H"] / "ffi.rs", "let pos = u64::from(seq.gen_start) + last_index;", "H.cb.last_pos"),
    find(src["H"] / "ffi.rs", "fn emit(&self, token_id: u32, text: &str, index: u32, flags: u32) -> bool {", "H.ring.emit"),
    find(src["H"] / "ffi.rs", "pub struct TokenSlot {", "H.ring.slot"),
    find(src["H"] / "ffi.rs", "fn run_decode_batch(", "caller.decode"),
    find(src["H"] / "ffi.rs", "slot.pos = seq.last_pos;", "caller.decode.pos"),
    find(src["H"] / "ffi.rs", "fn run_mixed_batch(", "caller.mixed"),
    find(src["H"] / "ffi.rs", "decode_slot.token_offset = (chunk + slot_index) as u16;", "caller.mixed.decode_offset"),
    find(src["H"] / "ffi.rs", "self.mixed_tokens.push(seq.last_token_id);", "caller.mixed.ring_token"),
    find(src["H"] / "ffi.rs", "fn run_prefill_batch(", "caller.prefill"),
    find(src["H"] / "ffi.rs", "if let Some(attach_ex) = self.attach_prefix_ex {", "H.prefix.attach_ex"),
    find(src["H"] / "ffi.rs", "let mut first_diff_page = 0u32;", "H.prefix.first_diff_page"),
    find(src["H"] / "ffi.rs", "struct ParkedSeq {", "H.parked"),
    find(src["H"] / "ffi.rs", "fn parked_matches(", "H.parked.matches"),
    find(src["H"] / "ffi.rs", "hasher.hash() != parked.state_hash", "H.parked.session_hash"),
    find(src["H"] / "http.rs", "self.completion_token_ids.push(slot.token_id);", "H.trace.completion_ids"),
    find(src["H"] / "trace_sink.rs", "pub struct TracePayload {", "H.trace.payload"),
    find(src["H"] / "session.rs", "pub fn session_state_hash", "H.session.hash"),
    find(src["V"] / "collectives.cpp", "hm_engine_status_t inline_pick_batch(", "V.pick.exchange"),
    find(src["V"] / "collectives.cpp", "if (score > best || (score == best && token < winner))", "V.pick.merge"),
    find(src["V"] / "runtime_internal.hpp", "constexpr uint32_t kPickBytes = sizeof(float)+sizeof(uint16_t);", "V.pick.bytes"),
    find(src["V"] / "forward.cpp", "hm_engine_status_t HeadProjection::prepare", "V.head.prepare")
        if False else find(src["V"] / "forward.cpp", "hm_engine_status_t prepare(unsigned *picks, bool exchange)", "V.head.prepare"),
    find(src["V"] / "forward.cpp", "void logits_local_argmax(", "V.head.argmax")
        if False else find(src["V"] / "forward.cpp", "ops::logits_local_argmax(logits,current.count", "V.head.argmax_call"),
    find(src["V"] / "forward.cpp", "valid[r] = plan.rows[r].kind == 0 ? 1 : 0;", "V.mask.valid"),
    find(src["V"] / "forward.cpp", "for (uint32_t tok_id : emitted_tokens) {", "V.emit.spec_loop"),
    find(src["V"] / "forward.cpp", "sink.emit(*s,plan.rows[r].slot_index,token);", "V.emit.plain_loop"),
    find(src["V"] / "engine.cpp", "hm_engine_status_t run_step(", "V.rank0.run_step"),
    find(src["V"] / "engine.cpp", "hm_engine_status_t run_worker(", "V.worker.rank12"),
    find(src["V"] / "engine.cpp", "st = execute_and_clear_images(e, plan, nullptr, nullptr);", "V.worker.no_cb"),
    find(src["V"] / "engine.cpp", "hm_engine_status_t step_plan_build(", "V.plan.build"),
    find(src["V"] / "engine.cpp", "plan.rows.back().flags |= 2u;", "V.plan.emit_row"),
    find(src["V"] / "runtime_internal.hpp", "static constexpr uint32_t capacity = 65536;", "V.history.ring"),
    find(src["V"] / "spec.cpp", "SpecVerifyMode spec_verify_mode(", "V.spec.mode"),
    find(src["V"] / "runtime_internal.hpp", "inline uint32_t greedy_commit_count(", "V.spec.commit_count"),
    find(src["V"] / "prefix.cpp", "uint32_t find_prefix(", "V.prefix.find"),
    find(src["V"] / "prefix.cpp", "bool chain_page(PrefixDigest &digest", "V.prefix.chain"),
    find(src["V"] / "forward.cpp", "uint32_t phys = acquire_page(e);", "V.cache.acquire_page"),
    find(src["V"] / "engine.cpp", "struct HmStepBatch" if False else "hm_engine_step_batch(", "V.abi.step_batch"),
    find(src["prod"] / "spec_telemetry.hpp", "schema_id(step_v2())", "tel.step_schema"),
    find(src["prod"] / "spec_telemetry.hpp", "void write_slot(LineBuffer &out, const PendingStream &r) const", "tel.slot"),
    find(src["prod"] / "spec_telemetry.hpp", "bool run_v2() const", "tel.v2"),
    find(src["prod"] / "decision_capture.hpp", "struct DecisionRecord {", "delta.record"),
    find(src["prod"] / "forward.cpp", "static dec_cap::DecisionRecord build_decision(", "delta.build"),
    find(src["prod"] / "spec_telemetry.hpp", "void note_decision(const dec_cap::DecisionRecord &r)", "delta.note"),
    find(src["prod"] / "collectives.cpp", "dec_cap::PickTrace *tr = trace ? &trace[off + i] : nullptr;", "delta.pick"),
]

# verify key formulas textually
txt = (src["H"] / "ffi.rs").read_text()
assert txt.count("first_diff_page") == 3, "first_diff_page no longer transient"
assert "event.flags & !0x0f" in txt
assert "event.index).checked_sub(track.emitted_base)" in txt
hdr = (F15 / "include" / "halomesh_engine.h").read_text()
assert "uint32_t slot_index; /* 0..255 slot index in step batch, or UINT32_MAX" in hdr
assert "uint32_t n_inline_tokens; /* <= 256, used for decode/verify */" in hdr
assert "uint32_t token_ring_count; /* <= 8192 */" in hdr

fields = [
    "ordinal/index", "seq/slot/step", "token_id", "flags/EOS", "text",
    "prior history/chain", "input token", "abs_pos", "kind/mask", "row layout",
    "K/M/outcome/stop", "draft source", "cache pages", "cache pos/page",
    "prefix attach tuple", "sampler temp/topk/topp", "seed", "rank identity",
    "per-rank pick (token,score)", "logit vector/chk", "delivery counts/timing",
]
surfaces = {
    "kernel_cb_HmTokenEvent": dict(zip(fields, [
        "yes(index cumulative)", "yes", "yes", "yes(bit0 first/bit1 eos/bit3 prefill)", "optional",
        "no", "no", "no", "no", "no", "no", "no", "no", "no", "no", "no", "no",
        "rank0 only (workers cb=NULL)", "no", "no", "no"])),
    "H_batch_token_callback_TokenSlot_Trace": dict(zip(fields, [
        "yes(relative = index-base)", "yes", "yes", "yes(0x0f)", "yes",
        "derived(prefix+tokens; session hash only parked)", "no", "derived(gen_start+idx-1)", "no", "no",
        "callback count only", "no", "no", "derived(last_pos)", "matched_tokens only(cached_tokens)",
        "request", "request", "no", "no", "no", "yes(ttft/tok_s/completion_ids)"])),
    "H_parked_state": dict(zip(fields, [
        "no(cumulative emitted)", "yes", "last_token only", "flags parked", "no",
        "prompt BLAKE3 state_hash", "no", "no", "no", "no", "no", "no",
        "no", "processed/history_end/prefix flags", "scope_hash/prefix_end flag",
        "no", "no", "no", "no", "no", "no"])),
    "spec_telemetry_v1_step": dict(zip(fields, [
        "implicit per-step only", "slot/alloc_gen", "no", "no", "no",
        "no", "no", "no", "no", "plan_rows only", "yes(K/M/reached/accepted/committed/stop/reject_depth)",
        "yes", "no", "no", "no", "greedy bool only", "no", "rank0", "no", "no",
        "wall/draft/verify/rollback/callback/delivery"])),
    "spec_telemetry_v2_mf6": dict(zip(fields, [
        "implicit per-step only", "slot/alloc_gen", "no", "no", "no",
        "no", "no", "no", "no", "plan_rows only", "yes + interrupted/prefill/observed",
        "yes", "no", "no", "no", "greedy bool only", "no", "rank0", "no", "no",
        "yes + observed census"])),
    "delta_v2_decisions": dict(zip(fields, [
        "yes emitted/relative", "yes plan+KV slot step_id", "yes out_token", "yes event_flags/eos_hit",
        "no(no raw text)", "yes 128b prior chain+len", "yes in_token", "yes abs_pos", "yes kind+mask+emit",
        "yes row/rows/offset/count/nslots", "yes plan_flags+cell+draft_source", "yes",
        "yes pages hash+used+last", "yes pages_digest/used", "yes scope/target/id/start/end/cuts/digest",
        "yes temp/top_p/top_k bits", "yes seed+eos+flags", "yes rank+all3 present",
        "yes per rank tok+score_bits, winner/rank", "TierB: shard_chk/rank(+4B); TierA top1", "delivery stays in step"])),
    "caller_run_decode_batch": {
        "plan": "1 slot decode: pos=last_pos, token_count=1, inline=last_token_id, token_offset=slot",
        "mask": "row flags 1|2, kind 0", "cache": "seq.pages from processed; last_pos=gen_start+idx-1",
        "prefix": "prefix_tokens after attach_prefix_ex", "sampler": "hm_engine_set_seq_sampling(seq_id, full)",
        "rank": "all ranks same batch; cb rank0 only"},
    "caller_run_mixed_batch": {
        "plan": "slot0 prefill chunk 0..chunk, slots1.. decode: pos=last_pos, token_offset=chunk+slot, inline=0 ring",
        "mask": "prefill rows emit only last if flags&EMIT; decode rows emit",
        "cache": "same seq.pages; prefill slot pos=prefix+extra+offset",
        "prefix": "same prefix_tokens/expanded_extra", "sampler": "same", "rank": "same"},
}
out = {
    "anchors": anchors,
    "sizes": {
        "hm_token_event_c": 40, "hm_step_slot_c": 48, "hm_step_batch_c": 13560,
        "token_slot": 16, "token_ring": "16 KiB (1024x16B)",
        "decision_record_pod": 336, "decision_json": 571,
        "stock_step_frame_avg": round(sum(len(x) for x in (ROOT/"out"/"frames_cold_stock.jsonl").read_text().splitlines())/180, 1),
        "delta_step_frame_avg": round(sum(len(x) for x in (ROOT/"out"/"frames_cold_delta.jsonl").read_text().splitlines())/180, 1),
        "wire_pick_bytes": 6, "inline_max_bytes": 96, "inline_picks": 16,
        "tierA_extra_wire": 0, "tierB_extra_wire_per_rank_row": 4,
    },
    "callers": ["H ffi.rs run_decode_batch (decode)", "H ffi.rs run_mixed_batch (prefill+decode)",
                "H ffi.rs run_prefill_batch", "V engine.cpp run_step rank0(cb) vs run_worker rank1/2(cb=NULL)"],
    "fields": fields,
    "surfaces": surfaces,
    "earliest": {
        "existing_trace": "HmTokenEvent/TokenSlot token_id at relative ordinal; step frame only narrows to step/slot",
        "delta_tierA": "per-rank (token,score_bits) + row/prefix/cache/sampler binding",
        "delta_tierB": "+ per-rank shard checksum for non-top logit drift",
    },
}
(ROOT / "out" / "binding.json").write_text(json.dumps(out, indent=1) + "\n")

# markdown matrix
lines = ["| field | " + " | ".join(surfaces) + " |", "|---|" + "---|" * len(surfaces)]
for f in fields:
    lines.append("| " + f + " | " + " | ".join(
        (str(surfaces[s][f]) if isinstance(surfaces[s], dict) and f in surfaces[s] else "-")
        for s in surfaces) + " |")
(ROOT / "out" / "binding.md").write_text("\n".join(lines) + "\n")

# inputs manifest
ins = [V1 / "events.md", V1 / "wave-c.md", V1 / "brief.md",
       V1 / "mf1" / "REPORT.md", V1 / "mf1" / "INTERFACE.md", V1 / "mf1" / "tap_plan.json",
       V1 / "mf2" / "patch" / "mf2_producer_accounting.patch", V1 / "mf2" / "REPORT.md",
       V1 / "mf6c" / "patch" / "mf6_producer_observation.patch", V1 / "mf6c" / "interface" / "INTERFACE_F.md",
       F15.parent / "manifest.sha256",
       V / "runtime" / "src" / "forward.cpp", V / "runtime" / "src" / "collectives.cpp",
       V / "runtime" / "src" / "runtime_internal.hpp", V / "runtime" / "src" / "engine.cpp",
       V / "runtime" / "src" / "spec.cpp", V / "runtime" / "src" / "prefix.cpp",
       W / "runtime" / "src" / "forward.cpp",
       H / "src" / "ffi.rs", H / "src" / "http.rs", H / "src" / "trace_sink.rs", H / "src" / "session.rs",
       G / "src" / "ffi.rs",
       F15 / "runtime" / "src" / "spec_telemetry.hpp",
       F15 / "include" / "halomesh_engine.h",
       ROOT / "capture_delta.patch", ROOT / "src" / "decision_capture.hpp",
       ROOT / "src" / "d222_fixture.cpp"]
lines = []
for p in ins:
    lines.append(f"{sha(p)}  {p}")
(ROOT / "out" / "inputs.sha256").write_text("\n".join(lines) + "\n")
print(f"binding: {len(anchors)} anchors, {len(fields)} fields x {len(surfaces)} surfaces, "
      f"{len(ins)} inputs hashed")
