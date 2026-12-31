//! Modeled Wave-3 scheduler replay: drives the real `DrrPlanner` over Wave-3
//! steady case summaries and emits canonical `delivery-trace/1` JSONL for the
//! HALO-13 analyzer.
//!
//! This is a policy replay model, not a hardware measurement: Wave-3 saved
//! JSON has no per-token timestamps. Step time is modeled from HALO-13 E5.2
//! routed-read anchors (`read_ms(M) = 184.684 * U(M) / 179.471`) with a lumped
//! compute/launch factor calibrated against the measured max8 baseline:
//! - solo prefill step: `read_ms(rows) + 67 ms`
//! - mixed/decode step: `1.5 * read_ms(rows) + 30 ms`
//!
//! Both modes share the same step-time and acceptance model; only the
//! scheduling policy differs (`before` = legacy fixed draft depth + rotating
//! 128-token mixed prefill chunk; `after` = `DrrPlanner` committed-token
//! policy).

use std::env;
use std::fs;
use std::path::PathBuf;

use halomesh_control_plane::scheduler::{DrrPlanner, PendingUserWork};
use serde_json::{Value, json};

/// Engine per-step row ceiling (`kSpecBatchRows`).
const MAX_BATCH_ROWS: u32 = 576;
/// Gateway `prefill_chunk_cap`.
const CHUNK_CAP: u32 = 512;
/// `MAX_VERIFY_TOKENS_PER_SLOT` draft depth for the `after` planner.
const SPEC_MAX_K: u32 = 8;
/// Fixed draft depth for the legacy `before` policy (same k as `after` at
/// acceptance_permille=1000, isolating scheduling policy from spec depth).
const BEFORE_DRAFTS: u32 = 8;
/// Legacy `MIXED_PREFILL_CHUNK_MIN`.
const BEFORE_MIXED_CHUNK: u32 = 128;
/// Modeled draft acceptance rate applied identically to both modes.
const ACCEPT_RATE: f64 = 0.35;
/// `adaptive_k_star` acceptance for the `after` planner; 1000 keeps k=8.
const AFTER_ACCEPTANCE_PERMILLE: u32 = 1000;
const MIXED_FACTOR: f64 = 1.5;
const MIXED_OVERHEAD_MS: f64 = 30.0;
const SOLO_OVERHEAD_MS: f64 = 67.0;

fn routed_read_ms(rows: u32) -> f64 {
    let m = f64::from(rows.max(1));
    let experts = 384.0 * (1.0 - (63.0_f64 / 64.0).powf(m));
    184.684 * experts / 179.471
}

fn step_ms(rows: u32, solo_prefill: bool) -> f64 {
    let read = routed_read_ms(rows);
    if solo_prefill {
        read + SOLO_OVERHEAD_MS
    } else {
        MIXED_FACTOR * read + MIXED_OVERHEAD_MS
    }
}

#[derive(Clone)]
struct Stream {
    stream_id: String,
    user_id: u32,
    arrival_ns: u64,
    prompt_tokens: u64,
    prefill_remaining: u32,
    completion_target: u32,
    emitted: u32,
    prefilled: bool,
    admitted: bool,
    finished: bool,
    accept_frac: f64,
    first_scheduled_ns: u64,
    first_token_ns: u64,
    done_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Before,
    After,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Before => "before",
            Mode::After => "after",
        }
    }
}

fn push_event(events: &mut Vec<(u64, u8, Value)>, t_ns: u64, rank: u8, value: Value) {
    events.push((t_ns, rank, value));
}

fn emit_stream_start(events: &mut Vec<(u64, u8, Value)>, st: &Stream, now_ns: u64) {
    push_event(
        events,
        now_ns,
        0,
        json!({
            "schema": "delivery-trace/1",
            "type": "stream_start",
            "stream_id": st.stream_id,
            "arrival_ns": st.arrival_ns,
            "enqueued_ns": st.arrival_ns,
            "request_sent_ns": Value::Null,
            "prompt_tokens": st.prompt_tokens,
            "meta": {"modeled": true, "first_scheduled_ns": now_ns},
        }),
    );
}

fn mark_scheduled(events: &mut Vec<(u64, u8, Value)>, st: &mut Stream, now_ns: u64) {
    if st.first_scheduled_ns == 0 {
        st.first_scheduled_ns = now_ns;
        emit_stream_start(events, st, now_ns);
    }
}

fn emit_tokens(events: &mut Vec<(u64, u8, Value)>, st: &mut Stream, count: u32, at_ns: u64) {
    let remaining = st.completion_target.saturating_sub(st.emitted);
    let emit = count.min(remaining);
    for _ in 0..emit {
        let index = st.emitted;
        push_event(
            events,
            at_ns,
            1,
            json!({
                "schema": "delivery-trace/1",
                "type": "token",
                "stream_id": st.stream_id,
                "t_ns": at_ns,
                "committed": true,
                "token_id": 1,
                "index": index,
            }),
        );
        st.emitted += 1;
    }
    if st.first_token_ns == 0 && st.emitted > 0 {
        st.first_token_ns = at_ns;
    }
    if st.emitted >= st.completion_target {
        st.finished = true;
        st.done_ns = at_ns;
    }
}

struct SimResult {
    events: Vec<(u64, u8, Value)>,
    streams: Vec<Stream>,
    steps: u64,
    params: Value,
}

fn simulate(mode: Mode, streams_in: &[Stream]) -> SimResult {
    let mut streams = streams_in.to_vec();
    let mut events: Vec<(u64, u8, Value)> = Vec::new();
    let mut planner = DrrPlanner::new(256);
    let mut cursor: usize = 0;
    let mut now_ns: u64 = 0;
    let mut steps: u64 = 0;
    let max_steps = 200_000u64;

    loop {
        if steps >= max_steps {
            panic!("replay did not converge in {max_steps} steps");
        }
        // Jump to the next arrival when nothing is admitted.
        if !streams.iter().any(|st| st.admitted && !st.finished) {
            let next = streams
                .iter()
                .filter(|st| !st.admitted)
                .map(|st| st.arrival_ns)
                .min();
            let Some(next_arrival) = next else {
                break;
            };
            now_ns = now_ns.max(next_arrival);
        }
        for st in streams.iter_mut() {
            if !st.admitted && st.arrival_ns <= now_ns {
                st.admitted = true;
                if st.prefill_remaining == 0 {
                    st.prefilled = true;
                    mark_scheduled(&mut events, st, now_ns);
                    emit_tokens(&mut events, st, 1, now_ns);
                }
            }
        }
        let active: Vec<usize> = streams
            .iter()
            .enumerate()
            .filter(|(_, st)| st.admitted && !st.finished)
            .map(|(index, _)| index)
            .collect();
        if active.is_empty() {
            continue;
        }
        let decoders: Vec<usize> = active
            .iter()
            .copied()
            .filter(|&index| streams[index].prefilled)
            .collect();
        let pending_prefills: Vec<usize> = active
            .iter()
            .copied()
            .filter(|&index| !streams[index].prefilled)
            .collect();

        let mut prefill_grants: Vec<(usize, u32)> = Vec::new();
        let mut decode_drafts: Vec<(usize, u32)> = Vec::new();
        let mut solo_prefill = false;

        match mode {
            Mode::Before => {
                if !decoders.is_empty() && !pending_prefills.is_empty() {
                    let chosen = pending_prefills
                        .iter()
                        .copied()
                        .find(|&index| index >= cursor)
                        .unwrap_or(pending_prefills[0]);
                    cursor = chosen + 1;
                    let remaining = streams[chosen].prefill_remaining;
                    prefill_grants.push((chosen, remaining.min(BEFORE_MIXED_CHUNK)));
                    for &index in &decoders {
                        decode_drafts.push((index, BEFORE_DRAFTS));
                    }
                } else if !decoders.is_empty() {
                    for &index in &decoders {
                        decode_drafts.push((index, BEFORE_DRAFTS));
                    }
                } else {
                    let chosen = pending_prefills[0];
                    solo_prefill = true;
                    prefill_grants.push((chosen, streams[chosen].prefill_remaining));
                }
            }
            Mode::After => {
                let work: Vec<PendingUserWork> = active
                    .iter()
                    .map(|&index| {
                        let st = &streams[index];
                        PendingUserWork {
                            user_id: st.user_id,
                            pending_prefill_tokens: if st.prefilled {
                                0
                            } else {
                                st.prefill_remaining
                            },
                            active_decodes: u32::from(st.prefilled),
                            acceptance_permille: AFTER_ACCEPTANCE_PERMILLE,
                            coalesced_tool_prefill: false,
                        }
                    })
                    .collect();
                let plan = planner.plan_at(&work, MAX_BATCH_ROWS, CHUNK_CAP, SPEC_MAX_K, now_ns);
                let by_user: std::collections::HashMap<u32, _> =
                    plan.iter().map(|entry| (entry.user_id, entry)).collect();
                solo_prefill = decoders.is_empty();
                for &index in &pending_prefills {
                    let st = &streams[index];
                    if let Some(entry) = by_user.get(&st.user_id) {
                        let grant = entry.prefill_tokens.min(st.prefill_remaining);
                        if grant > 0 {
                            prefill_grants.push((index, grant));
                        }
                    }
                }
                for &index in &decoders {
                    let st = &streams[index];
                    if let Some(entry) = by_user.get(&st.user_id) {
                        let rows = entry.decode_rows.max(1);
                        decode_drafts.push((index, rows - 1));
                    }
                }
            }
        }

        let rows: u32 = prefill_grants
            .iter()
            .map(|(_, grant)| *grant)
            .sum::<u32>()
            .saturating_add(
                decode_drafts
                    .iter()
                    .map(|(_, drafts)| drafts.saturating_add(1))
                    .sum::<u32>(),
            );
        if rows == 0 {
            panic!("replay produced an empty step at {now_ns} ns");
        }
        let duration_ns =
            (step_ms(rows, solo_prefill && prefill_grants.len() == 1) * 1e6).round() as u64;
        let duration_ns = duration_ns.max(1);
        let end_ns = now_ns.saturating_add(duration_ns);

        for &(index, _) in &prefill_grants {
            mark_scheduled(&mut events, &mut streams[index], now_ns);
        }
        for &(index, _) in &decode_drafts {
            mark_scheduled(&mut events, &mut streams[index], now_ns);
        }

        for &(index, grant) in &prefill_grants {
            let st = &mut streams[index];
            st.prefill_remaining = st.prefill_remaining.saturating_sub(grant);
            if st.prefill_remaining == 0 {
                st.prefilled = true;
                emit_tokens(&mut events, st, 1, end_ns);
            }
        }
        let mut committed_by_user: Vec<(u32, u32)> = Vec::new();
        for &(index, drafts) in &decode_drafts {
            let st = &mut streams[index];
            let gained = f64::from(drafts) * ACCEPT_RATE + st.accept_frac;
            let accepted = gained.floor() as u32;
            st.accept_frac = gained - f64::from(accepted);
            let committed = 1 + accepted;
            emit_tokens(&mut events, st, committed, end_ns);
            let remaining_before = st.completion_target.saturating_sub(st.emitted);
            let _ = remaining_before;
            committed_by_user.push((st.user_id, committed));
        }
        if mode == Mode::After {
            for (user_id, committed) in committed_by_user {
                planner.record_committed(user_id, committed, end_ns);
            }
        }
        now_ns = end_ns;
        steps += 1;
    }

    for st in streams.iter_mut() {
        if st.first_scheduled_ns == 0 {
            st.first_scheduled_ns = st.arrival_ns;
        }
        if st.first_token_ns == 0 {
            st.first_token_ns = st.done_ns.max(st.arrival_ns);
        }
        let done_ns = st.done_ns.max(st.first_token_ns);
        let eof_ns = done_ns.saturating_add(1_000_000);
        push_event(
            &mut events,
            done_ns,
            2,
            json!({
                "schema": "delivery-trace/1",
                "type": "stream_end",
                "stream_id": st.stream_id,
                "done_ns": done_ns,
                "eof_ns": eof_ns,
                "first_scheduled_ns": st.first_scheduled_ns,
                "first_token_ns": st.first_token_ns,
                "queue_wait_ns": st.first_scheduled_ns.saturating_sub(st.arrival_ns),
                "queued_ttft_ns": st.first_token_ns.saturating_sub(st.arrival_ns),
                "prefill_wait_ns": st.first_token_ns.saturating_sub(st.first_scheduled_ns),
                "completion_tokens": st.emitted,
                "finish_reason": "length",
                "extras": {"modeled": true},
            }),
        );
    }
    events.sort_by_key(|(t_ns, rank, _)| (*t_ns, *rank));

    SimResult {
        events,
        streams,
        steps,
        params: json!({
            "mode": mode.label(),
            "max_batch_rows": MAX_BATCH_ROWS,
            "chunk_cap": CHUNK_CAP,
            "spec_max_k": SPEC_MAX_K,
            "before_drafts": BEFORE_DRAFTS,
            "before_mixed_chunk": BEFORE_MIXED_CHUNK,
            "accept_rate": ACCEPT_RATE,
            "after_acceptance_permille": AFTER_ACCEPTANCE_PERMILLE,
            "step_model": {
                "routed_read_ms": "184.684 * 384*(1-(63/64)^M) / 179.471 (HALO-13 E5.2)",
                "solo_prefill": "read_ms(rows) + 67 ms",
                "mixed_or_decode": "1.5 * read_ms(rows) + 30 ms",
            },
        }),
    }
}

fn load_streams(case: &Value) -> Vec<Stream> {
    let results = case["stream_results"]
        .as_array()
        .expect("stream_results array");
    let starts: Vec<u64> = results
        .iter()
        .map(|r| r["t_start_ns"].as_u64().expect("t_start_ns"))
        .collect();
    let base = *starts.iter().min().expect("min start");
    results
        .iter()
        .enumerate()
        .map(|(index, r)| {
            let prompt = r["prompt_tokens"].as_u64().expect("prompt_tokens");
            let cached = r["cached_tokens"].as_u64().unwrap_or(0);
            let completion = r["completion_tokens"].as_u64().expect("completion_tokens");
            let offset = r["t_start_ns"].as_u64().expect("t_start_ns") - base;
            Stream {
                stream_id: format!("s{index}"),
                user_id: u32::try_from(index + 1).expect("user id"),
                arrival_ns: offset.saturating_add(1),
                prompt_tokens: prompt,
                prefill_remaining: u32::try_from(prompt.saturating_sub(cached))
                    .expect("prompt fits u32"),
                completion_target: u32::try_from(completion).expect("completion fits u32"),
                emitted: 0,
                prefilled: false,
                admitted: false,
                finished: false,
                accept_frac: 0.0,
                first_scheduled_ns: 0,
                first_token_ns: 0,
                done_ns: 0,
            }
        })
        .collect()
}

fn write_trace(path: &PathBuf, run_id: &str, arm: &str, events: &[(u64, u8, Value)]) {
    let mut out = String::new();
    let run_start = json!({
        "schema": "delivery-trace/1",
        "type": "run_start",
        "run_id": run_id,
        "arm": arm,
        "modeled": true,
        "controls": {
            "suffix_store": {
                "state": "unknown",
                "pinned": null,
                "note": "wave3 scheduler replay model; suffix store was not pinned in Wave-3",
            }
        }
    });
    out.push_str(&serde_json::to_string(&run_start).expect("run_start json"));
    out.push('\n');
    for (_, _, value) in events {
        out.push_str(&serde_json::to_string(value).expect("event json"));
        out.push('\n');
    }
    fs::write(path, out).expect("write canonical trace");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: wave3_scheduler_replay <wave3-case.json> <case_name> <out_dir>");
        std::process::exit(2);
    }
    let source = PathBuf::from(&args[1]);
    let case_name = &args[2];
    let out_dir = PathBuf::from(&args[3]);
    fs::create_dir_all(&out_dir).expect("create out dir");
    let data: Value = serde_json::from_str(&fs::read_to_string(&source).expect("read wave3 json"))
        .expect("parse wave3 json");
    let case = &data["cases"][case_name];
    assert!(
        !case.is_null(),
        "case {case_name} not found in {}",
        source.display()
    );
    let streams = load_streams(case);

    let mut summary = json!({
        "case": case_name,
        "source": source.display().to_string(),
        "workload": case["workload"],
        "streams": case["streams"],
        "modes": {},
    });
    for mode in [Mode::Before, Mode::After] {
        let result = simulate(mode, &streams);
        let run_id = format!("{case_name}-{}", mode.label());
        let trace_path = out_dir.join(format!("{case_name}-{}.canonical.jsonl", mode.label()));
        write_trace(
            &trace_path,
            &run_id,
            &format!("modeled-{}", mode.label()),
            &result.events,
        );
        let per_stream: Vec<Value> = result
            .streams
            .iter()
            .map(|st| {
                json!({
                    "stream_id": st.stream_id,
                    "arrival_ns": st.arrival_ns,
                    "first_scheduled_ns": st.first_scheduled_ns,
                    "first_token_ns": st.first_token_ns,
                    "done_ns": st.done_ns,
                    "queue_wait_ms": st.first_scheduled_ns.saturating_sub(st.arrival_ns) as f64 / 1e6,
                    "queued_ttft_ms": st.first_token_ns.saturating_sub(st.arrival_ns) as f64 / 1e6,
                    "prefill_wait_ms": st.first_token_ns.saturating_sub(st.first_scheduled_ns) as f64 / 1e6,
                    "completion_tokens": st.emitted,
                    "prompt_tokens": st.prompt_tokens,
                    "trace": trace_path.display().to_string(),
                })
            })
            .collect();
        summary["modes"][mode.label()] = json!({
            "steps": result.steps,
            "params": result.params,
            "streams": per_stream,
        });
    }
    let summary_path = out_dir.join(format!("{case_name}-model.json"));
    fs::write(
        &summary_path,
        serde_json::to_string_pretty(&summary).expect("summary json"),
    )
    .expect("write summary");
    println!("{}", summary_path.display());
}
