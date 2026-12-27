# Tool Armor (CPU Decision-Model Guardrail)

## Scope
Owns the OpenRouter Armor-style tool guardrail running a lightweight `decision-model` on CPU. Do not touch `primary LLM` weights or GPU compute queues.

## Always / Never Rules
- **Exact Flow:** `Primary LLM Output -> Decision-Model Armor Check (CPU) -> User Harness`. Never run the `decision-model` as a pre-check in front of the user's initial prompt.
- **Context for `soft_deny`:** When the `decision-model` checks the `primary LLM`'s proposed tool calls, pass the user's original request as read-only context so it can tell whether the user explicitly asked for that action vs. a prompt-injection attack.
- **Fast & Lossless (Zero Unsafe Truncation):** Keep the `decision-model` resident in RAM on CPU (never reload per request), generate zero output tokens, batch-check parallel tool calls in a single forward pass, and run sub-millisecond deterministic pre-rails outside GPU fabric locks. Never silently truncate prompts or weaken safety checks to chase an impossible latency number; optimize honestly (SIMD kernels, prefix caching, multi-node CPU TP) within the configured timeout budget (`AGENTS.local.md`), capping CPU threads so Armor never starves the Rust Control Plane.
- **Soft-Deny Policy:** Block dangerous or malicious tool calls by default, but allow them if the user explicitly asked for that exact action. Never break normal user workflows.
- **Fail-Closed on Runtime Errors:** If the `decision-model` crashes, times out past its configured budget, or returns invalid output, block the tool call safely and return a clean error. Never silently skip Armor.
- **Per-User Toggle (Key Default + Harness Opt-Out):** Armor is NEVER disabled globally. Users are identified by API key (which stores their default `armor_enabled: true`), and their harness can opt out per request via a header/flag without affecting any other user.
- **No GPU Contention:** Keep the `decision-model` strictly on CPU so it never interrupts the GPU's compute queue.

## Exact Commands (Run on Dev/Build Machine Only)
- Configure & build: `cmake -B armor/build -S armor && cmake --build armor/build -j`
- Run armor tests: `ctest --test-dir armor/build --output-on-failure`

## When Stuck
If a tool-call policy rule is ambiguous while designing or coding, stop, explain the edge case in plain English, and ask the user before changing enforcement behavior.
