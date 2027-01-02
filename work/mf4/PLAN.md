# mf4 PLAN — one offline Rust contract test for a tool turn and its resumed turn

Scope: F4 correctness lane. Inputs H (reference-v8/control-plane), G
(reference-wave8/control-plane), V (reference-v8/kernels) and compare-v1/mc1.
The deliverable is a patch the coordinator applies and runs; I do not run Cargo.

## 1. Current full path (read from source)
1. `http.rs:1038` serde ChatRequest -> `http.rs:1059` build_prompt
   (`wire.rs:1076`): role validation, tool_call_id requirement
   (`wire.rs:1092`), tool merge plus id-ordered reorder
   (`wire.rs:1142-1339`), DSML render, tokenization.
2. `wire.rs:1047` build_armor_authority -> `wire.rs:947`
   classify_user_message (fail-closed user turns).
3. `http.rs:508` acquire_hit -> `prefix.rs:873` acquire_for_key
   (page-aligned reuse, `prefix.rs:835` token_len = full_blocks * PAGE_TOKENS).
4. `http.rs:554` publish_checkpoint -> `prefix.rs:708`
   insert_checkpoint_with_images.
5. `scheduler.rs:1228` submit_async_with_prefix_hints (queue, chunk, lease)
   -> Backend::submit_async.
6. `http.rs:758` armor_gate -> `http.rs:640` run_armor ->
   halomesh_core::armor_final_decision (`tenancy.rs:120`).

## 2. What the test must separate
- transcript readiness (parsed call, complete transcript) versus real
  execution (a client-supplied tool result) versus denial (guard verdict);
- queue (whole prompt handed to admission) versus replay (page-aligned prefix
  attach) versus reprocessed tokens (queued minus replayed).

## 3. Assumptions
- thinking = false so the assistant transition is deterministic.
- Synthetic WordLevel tokenizer written into TMPDIR (the crate's own pattern).
- MockBackend stands in for the engine; no FFI, no device, no listener.

## 4. Minimal disproof
Any of: reordered tool results not matching call order; a dangling tool_use_id
being rejected; a denial producing an allow; a stale or cross-tenant prefix
being reused; replayed tokens not page aligned.

## 5. Exactness
No weights, no kernels, no numerics. The guard is never disabled and never
approves: the enforced path asserts decision == 2 and expects a denial.

## 6. Independent validation
Malformed relation (missing id, dangling id, empty tool_use_id) and stale
prefix (tokenizer drift, other tenant, revoked key, edited earlier turn).

## 7. Retention
If a phase fails, the patch is kept and the failure is reported; no assertion
is weakened to make it pass.

## 8. Deliverables
f4_transcript_resume.patch, verify_source_binding.sh, REQUIREMENTS.md,
REPORT.md, manifest.sha256.
