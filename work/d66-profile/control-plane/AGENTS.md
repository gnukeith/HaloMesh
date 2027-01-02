# Control Plane (Rust API Gateway & Metrics)

## Scope
[Local workflow details omitted.]

## Always / Never Rules
- **Single Front Door:** Only this Rust Control Plane binary talks to the outside world. No secondary web servers or sidecar APIs.
- **API Keys & Secret Safety:** Support instant add, delete, and revoke. Store only hashed API keys (never plaintext), protect the key store (`keys.db`) and logs with strict file permissions, and never print raw keys or `Authorization` headers in logs or metrics. Revoked keys must be rejected before touching any model hardware.
- **Per-User Armor Opt-Out:** Track each user by API key. Every API key stores the user's default (`armor_enabled: true`), and the user's harness can opt out per request via a header/flag without affecting any other user.
[Local workflow details omitted.]
- **Required Metrics:** Track TTFT (Time to First Token), tok/s (min, avg, max), total input/output tokens per user, and per-model usage breakdown.
- **Anneal-Friendly Core Logic:** Keep security- and memory-critical logic (user isolation, key checks, memory/batching bounds) in pointer-free scalar Rust (Profile v1) so `verification/` can formally prove it.
- **Thin FFI Boundary:** Keep all `unsafe` calls into `kernels/` as tiny, boring `extern "C"` wrappers. Rust owns all memory lifetimes, scheduling, and user isolation.
- **Low LOC:** Prefer standard library or minimal crates over heavy enterprise web frameworks.

## Exact Commands (Run on Dev/Build Machine Only)
- Build: `cargo build --release`
- Run unit tests: `cargo test`
- Format & lint: `cargo fmt --check && cargo clippy --all-targets -- -D warnings`
- Re-verify after editing proven logic: `cargo anneal verify`

## When Stuck
If a new API feature risks increasing latency, breaking per-user isolation, or breaking Anneal verification, stop and propose the simplest option in plain English first.
