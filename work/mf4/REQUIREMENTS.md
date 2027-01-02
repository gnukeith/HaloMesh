# mf4 REQUIREMENTS — what the coordinator must do to run the patch

## What this is
One isolated Rust unit test, appended as a new cfg(test) module to
src/http.rs of reference-v8/control-plane (input H). It drives the supported
control-plane paths only: serde ChatRequest parsing, build_prompt (message
validation, tool history reconstruction, id-ordered tool_result reorder),
build_armor_authority, OutputParser, validate_parsed_calls, armor_gate,
PrefixCache publish/acquire, parse_session_request, and
Scheduler::submit_async_with_prefix_hints against crate::ffi::MockBackend.

## Not verified by me
I did not compile or run it: this lane has no Cargo. The patch is unverified by
a compiler. work/mf4/verify_source_binding.sh proves only that the patch
applies cleanly to the pinned source and that every source anchor it depends on
still exists at the pinned line. Treat the first cargo run as the real check and
report the failing phase verbatim.

## Steps
1. Copy the crate to a scratch tree. Do not patch the input and do not patch
   the worktree source.
2. Apply: patch -p1 < work/mf4/f4_transcript_resume.patch (from the crate root).
3. Run offline, one job, one core, under the exclusive lock:

   ulimit -c 0
   ulimit -f 16384
   export TMPDIR=<scratch>
   export CARGO_TARGET_DIR=<scratch>/target
   export CARGO_NET_OFFLINE=true
   flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/<N>      taskset -c <N> cargo test --offline --locked -j 1 --lib      f4_transcript_resume_contract -- --exact --nocapture --test-threads=1

4. Report: exit status, the test result line, and the first failing assertion
   message if it fails.

## Constraints the run must respect
- No new dependency and no dev-dependency. The test uses only items already
  inside the crate plus halomesh_core, which is already a path dependency.
- No engine, no device, no network, no listener, no model file, no published
  tokenizer file. The test writes a synthetic WordLevel tokenizer.json, keys.db
  and pepper.bin into TMPDIR and removes the directory at the end (about 1 MiB).
- One test, one thread, no parallelism.

## Hard rules for interpreting a failure
- Do not make it pass by changing the guard stub to allow, by passing an armor
  decision of 1, by adding an opt-out header, or by weakening an assertion.
  The enforced path must keep halomesh_core::armor_decision == 2 and must keep
  expecting a denial.
- Do not delete the permissive stub or its assertion: it proves a malformed
  authority fails closed before any worker is consulted.
- If an assertion is wrong about the real source, report which phase and what
  the source actually does. Do not edit the input.

## Expected result
One passing test. The thirteen phases are ordered; a failure message names the
phase and the property that broke.
