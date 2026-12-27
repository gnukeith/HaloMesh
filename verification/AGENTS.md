# Formal Verification (Lean 4 & Anneal)

## Scope
Owns all Lean 4 specifications and Anneal verification proofs for the Rust Control Plane. Do not modify C++/GPU kernels from here.

## Always / Never Rules
- **Respect Anneal's Alpha Limits:** Keep specifications in out-of-line Lean 4 modules. Write proven control logic in pointer-free scalar Rust (Profile v1) wherever possible.
- **Axiomatize FFI Explicitly:** Anneal cannot verify C++, GPU kernels, `libibverbs`, or `io_uring` calls. Explicitly mark only the thin FFI boundary as trusted axioms and keep that boundary minimal.
- **Core Invariants to Prove:**
  1. Strict user isolation (User A's prompts, Prefix/KV-cache pages, vision caches, or Armor toggle/opt-out setting can never leak to User B).
  2. Revoked API keys can never enter the scheduler, and cross-rank tenant-revocation purge failures fail closed (never returning HTTP `200 OK`).
  3. FFI fatal status-code checks match exact C header signedness and enum definitions without swallowing fatal errors.
  4. Rust memory and batching bookkeeping (model weights + Prefix/KV cache + Engram hot-row cache) never exceeds the configured per-node model RAM budget.
- **Never Fake Proofs:** Never use `sorry`, `native_decide`, unapproved custom `axiom`s, invented Lean 4 tactics, or hallucinated Anneal attributes.
- **Always Inspect the Receipt:** A passing exit code is not enough; check Anneal's verification receipt to confirm every core invariant is **proven** and zero unexpected items are silently **assumed**.
- **Keep Specs in Sync:** Whenever verified Rust code in `control-plane/` changes, update its Lean spec and re-verify in the same change.

## Exact Commands (Run on Dev/Build Machine Only, from Repo Root)
- Full verification & receipt generation: `cargo anneal verify --manifest-path control-plane/core/Cargo.toml --proof-dir verification --receipt-out verification/receipts/core-v3.json`
- Fast Lean elaboration check (dev iteration only, does not replace full verify): `cargo anneal verify --fast-check --manifest-path control-plane/core/Cargo.toml --proof-dir verification`

## When Stuck
If a Lean 4 proof fails or hits an unsupported Rust feature in Anneal, stop, explain the blocker in plain English, and suggest how to simplify the Rust code to make it verifiable.
