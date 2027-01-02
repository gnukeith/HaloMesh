# Control Plane (Rust API Gateway & Metrics)

## Scope
Owns the single public-facing Rust Control Plane service, API key management, continuous batching (including parallel multi-user, multi-sub-agent, and parallel tool-call workloads), Prefix/KV caching, memory budget tracking (including the in-RAM Engram hot-row cache), audio request routing to the `audio/` worker, and live metrics. Do not put GPU math or C++/kernel code here.

## Always / Never Rules
- **Single Front Door:** Only this Rust Control Plane binary talks to the outside world. No secondary web servers or sidecar APIs.
- **API Keys & Secret Safety:** Support instant add, delete, and revoke. Store only hashed API keys (never plaintext), protect the key store (`keys.db`) and logs with strict file permissions, and never print raw keys or `Authorization` headers in logs or metrics. Revoked keys must be rejected before touching any model hardware.
- **Per-User Armor Opt-Out:** Track each user by API key. Every API key stores the user's default (`armor_enabled: true`), and the user's harness can opt out per request via a header/flag without affecting any other user.
- **Prefix / KV Caching & Memory Bounds:** Support Prefix/KV caching for fast TTFT across parallel users, sub-agents, and tool-call bursts, while strictly isolating private user prefixes so User A can never see User B's cached data. Budget KV/Prefix cache + Engram hot-row cache within the configured per-node model RAM limit.
- **Required Metrics:** Track TTFT (Time to First Token), tok/s (min, avg, max), total input/output tokens per user, and per-model usage breakdown.
- **Anneal-Friendly Core Logic:** Keep security- and memory-critical logic (user isolation, key checks, memory/batching bounds) in pointer-free scalar Rust (Profile v1) so `verification/` can formally prove it.
- **Thin FFI Boundary:** Keep all `unsafe` calls into `kernels/` as tiny, boring `extern "C"` wrappers. Rust owns all memory lifetimes, scheduling, and user isolation.
- **Low LOC & No Dead Paths:** Prefer standard library or minimal crates over heavy enterprise web frameworks, and delete superseded scheduling flags or dead code in the same change.

## TTFT, Speculation & Scheduling Integrity
- **Non-Blocking Token-0 Delivery:** Emit and flush Token 0 to streaming clients immediately upon target sampling; never block first-token visibility behind post-prefill drafting, snapshot writes, or background housekeeping.
- **Arrival-Aware TTFT Protection:** Coalesce concurrent same-scope cold prefills, keep pure prefills at full chunk / YOCO mode when no decodes are active, and throttle arriving decode draft depth briefly so fresh prefills never starve behind deep speculative batches.
- **Adaptive Per-Sequence Speculation + Fairness Floor:** Allocate per-sequence draft budgets using live acceptance and suffix signals while enforcing a slowest-stream fairness floor so high-acceptance coding streams cannot starve chat streams.
- **Fail-Closed FFI & Purge Verification:** Match every C ABI error code's exact signedness and enum value against the C header; unit-test every fatal error and cross-rank tenant-revocation purge failure so failures never return HTTP `200 OK`.
- **Phase-Level Telemetry:** Track per-phase latency (queue wait, prefix restore, prefill compute, Token-0 emit, draft pass, verify pass, Armor wait) so TTFT and throughput research stays measurement-driven.

## Exact Commands (Run on Dev/Build Machine Only, from Repo Root)
- Build: `cargo build --release --manifest-path control-plane/Cargo.toml`
- Run unit tests: `cargo test --manifest-path control-plane/Cargo.toml && cargo test --manifest-path control-plane/core/Cargo.toml`
- Format & lint: `cargo fmt --manifest-path control-plane/Cargo.toml --check && cargo clippy --manifest-path control-plane/Cargo.toml --all-targets -- -D warnings`
- Re-verify after editing proven logic: `cargo anneal verify --manifest-path control-plane/core/Cargo.toml --proof-dir verification --receipt-out verification/receipts/core-v3.json`

## When Stuck
If a new API or scheduling feature risks increasing TTFT, breaking per-user isolation, or breaking Anneal verification, stop and propose the simplest lossless option in plain English first.
