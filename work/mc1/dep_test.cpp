// mc1 — executable dependency test for the cold request path.
//
// Counts work on the path from request arrival to the first visible output,
// and to the first visible tool call, at N = 409,600 input tokens.
// Work is counted in units read out of the pinned sources. No time, no speed.
//
// Sources (read-only):
//   H = reference-v8/control-plane      G = reference-wave8/control-plane
//   V = reference-v8/kernels            W = reference-wave8/kernels
// Citations below are H unless marked otherwise.
//
// Build: g++ -O2 -std=c++17 -o dep_test dep_test.cpp
// Run:   ./dep_test            (prints tables; exit 0 only if every expected
//                               outcome holds, i.e. the negative controls fire)

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------- constants
// prefix.rs:32,33,43
static const uint64_t PAGE_TOKENS = 128;
static const uint64_t PAGE_PAYLOAD_BYTES = 113920;
static const uint64_t CHECKPOINT_BYTES = 2729902; // 528*40*128 + 1966 + 24576
// prefix.rs:51
static const uint64_t DIVERGENCE_PAGE_CAP = 256;
// ffi.rs:93,94
static const uint64_t SOLO_CHUNK = 4096;
static const uint64_t MIXED_CHUNK = 256;
// ffi.rs:98,99
static const uint64_t GRANULARITY = 128;
static const uint64_t LIVE_MIN_TOKENS = 129;
// ffi.rs:3717 tail window
static const uint64_t TAIL_TOKENS = 64;
// ffi.rs:1031 cohort_key
static const uint64_t COHORT_TOKENS = 128;
// speculation.rs:13
static const uint64_t SPEC_CAPACITY_TOKENS = 65536;
// template.rs:13,14 + build(): at most 8 short tokenizations, independent of N
static const uint64_t TEMPLATE_PLAN_TOKENS = 256;
// session.rs:88 SessionHasher::extend chunk size
static const uint64_t HASHER_CHUNK = 1024;
// prefix.rs:1752 prefix_digest chunk size
static const uint64_t DIGEST_CHUNK = 1024;

// ----------------------------------------------------------------- counters
enum {
  TOK_TOKENIZED,
  TOK_HASHED,
  TOK_COMPARED,
  TOK_COPIED,
  PAGE_ALLOCS,
  HASH_CALLS,
  PREFILL_TOK,
  PREFILL_STEPS,
  ENGINE_STEPS,
  MUTEX_HOLDS,
  IDLE_WAITS,
  NCOUNTER
};
static const char *CNAME[NCOUNTER] = {
    "tok_tokenized", "tok_hashed",   "tok_compared", "tok_copied",
    "page_allocs",   "hash_calls",   "prefill_tok",  "prefill_steps",
    "engine_steps",  "mutex_holds",  "idle_waits"};

struct Work {
  std::array<uint64_t, NCOUNTER> c{};
  uint64_t kv_bytes = 0; // control-plane KV budget reserved (not a work unit)
  Work &operator+=(const Work &o) {
    for (int i = 0; i < NCOUNTER; ++i) c[i] += o.c[i];
    kv_bytes += o.kv_bytes;
    return *this;
  }
};

// -------------------------------------------------------------------- nodes
enum {
  N_AUTH, N_BODY, N_TOKENIZE, N_TRACE_CLONE, N_DIVERGENCE, N_SESSION_PARSE,
  N_TEMPLATE_PLAN, N_ACQUIRE_HIT, N_PREFIX_DIGEST, N_SUBMIT, N_QUEUE_WAIT,
  N_DEFER_SCAN, N_PARKED_MATCH, N_ATTACH_PREFIX, N_SPEC_COMMIT, N_SESSION_HASH,
  N_COHORT, N_TAIL_COPY, N_PREFILL, N_FIRST_STEP, N_RING_PUSH,
  N_SSE_FIRST_VISIBLE, N_PARK_SEQ, N_PUBLISH, N_RING_FINISH, N_SSE_FINALIZE,
  N_ARMOR_GATE, N_EMIT_TOOL, N_NEXT_TURN_ACQUIRE, NNODE
};
static const char *NNAME[NNODE] = {
    "authenticate",      "read_body+json",   "build_prompt",
    "trace_clone",       "observe_divergence", "parse_session",
    "template_plan",     "acquire_hit",      "prefix_digest",
    "submit",            "queue_wait",       "defer_scan",
    "parked_matches",    "attach_prefix_ex", "spec_commit",
    "session_hash",      "cohort_key",       "tail_copy",
    "prefill",           "first_step",       "ring_push",
    "sse_first_visible", "park_seq",         "publish_checkpoint",
    "ring_finish",       "sse_finalize",     "armor_gate",
    "emit_tool_event",   "next_turn_acquire"};

// --------------------------------------------------------------------- arms
struct Arm {
  const char *name;
  uint64_t N;              // input tokens on this turn
  bool live_prefix;        // backend_uses_live_prefix_cache()  ffi.rs:4816
  bool spec_enabled;       // HALOMESH_SPEC_ENABLED             main.rs:292
  bool session;            // x-halomesh-session-id present
  bool resumed;            // a parked session matched
  uint64_t parked_prefix;  // parked.total_len                  ffi.rs:3058
  uint64_t cached_matched; // software checkpoint match         prefix.rs:873
  uint64_t engine_matched; // engine live prefix match          ffi.rs:3626
  uint64_t engine_scan;    // tokens the engine attach inspects
  bool queued;             // arrives behind an active prefill
  uint64_t shared_prefix;  // shared_aligned_prefix_tokens      ffi.rs:2511
  uint64_t chunk;          // prefill chunk actually used
  bool tool_call;          // model emits a tool call this turn
  bool trace_sink;         // HALOMESH trace sink configured
};

static std::vector<Arm> make_arms() {
  const uint64_t N = 409600;
  std::vector<Arm> a;
  a.push_back({"cold", N, true, false, false, false, 0, 0, 0, 0, false, 0,
               SOLO_CHUNK, false, false});
  a.push_back({"cold_tool", N, true, false, false, false, 0, 0, 0, 0, false, 0,
               SOLO_CHUNK, true, false});
  a.push_back({"cold_session", N, true, false, true, false, 0, 0, 0, 0, false,
               0, SOLO_CHUNK, false, false});
  a.push_back({"cold_spec_on", N, true, true, false, false, 0, 0, 0, 0, false,
               0, SOLO_CHUNK, false, false});
  a.push_back({"warm_cache", N + 64, true, false, false, false, 0, N, N, N,
               false, 0, SOLO_CHUNK, false, false});
  a.push_back({"queued_cold", N, true, false, false, false, 0, 0, 0, 0, true,
               GRANULARITY, MIXED_CHUNK, false, false});
  a.push_back({"tool_result", N + 64, true, false, true, true, N, N, 0, 0,
               false, 0, SOLO_CHUNK, true, false});
  // Non-live arms: the engine owns no KV pages, so the software checkpoint is
  // the only next-turn reuse mechanism and the coalesce digest is on the path.
  a.push_back({"cold_nonlive", N, false, false, false, false, 0, 0, 0, 0, false,
               0, SOLO_CHUNK, false, false});
  a.push_back({"warm_nonlive", N + 64, false, false, false, false, 0, N, 0, 0,
               false, 0, SOLO_CHUNK, false, false});
  return a;
}

// ----------------------------------------------------------------- variants
enum Variant {
  V_BASELINE,
  V_DRAFTER_OFF_PATH,
  V_OMIT_NEXT_TURN,
  V_EARLY_VISIBILITY,
  V_REMOVE_SW_CACHE,
  NVARIANT
};
static const char *VNAME[NVARIANT] = {
    "baseline", "drafter_off_path", "omit_next_turn_state",
    "early_visibility_before_armor", "remove_sw_prefix_cache"};

// -------------------------------------------------------------------- graph
struct Graph {
  uint32_t active = 0;                 // bitmask of nodes that exist
  uint32_t parents[NNODE] = {};        // parents[i] = bitmask of dependencies
  void edge(int p, int c) { parents[c] |= (1u << p); }
  bool is_active(int n) const { return (active >> n) & 1u; }
  uint32_t ancestors(int sink) const {
    uint32_t seen = 1u << sink, frontier = seen;
    while (frontier) {
      uint32_t next = 0;
      for (int n = 0; n < NNODE; ++n) {
        if (!((frontier >> n) & 1u)) continue;
        next |= parents[n];
      }
      next &= ~seen;
      seen |= next;
      frontier = next;
    }
    return seen;
  }
};

static Graph build_graph(const Arm &arm, Variant v) {
  Graph g;
  // Node existence follows the source conditions.
  g.active = (1u << N_AUTH) | (1u << N_BODY) | (1u << N_TOKENIZE) |
             (1u << N_DIVERGENCE) | (1u << N_SESSION_PARSE) | (1u << N_SUBMIT) |
             (1u << N_QUEUE_WAIT) | (1u << N_DEFER_SCAN) |
             (1u << N_COHORT) | (1u << N_PREFILL) | (1u << N_FIRST_STEP) |
             (1u << N_RING_PUSH) | (1u << N_SSE_FIRST_VISIBLE) |
             (1u << N_PARK_SEQ) | (1u << N_RING_FINISH) | (1u << N_SSE_FINALIZE) |
             (1u << N_ARMOR_GATE) | (1u << N_EMIT_TOOL) |
             (1u << N_NEXT_TURN_ACQUIRE);
  if (arm.trace_sink) g.active |= (1u << N_TRACE_CLONE);
  if (arm.spec_enabled) g.active |= (1u << N_TEMPLATE_PLAN) |
                                   (1u << N_SPEC_COMMIT) | (1u << N_TAIL_COPY);
  if (arm.session) g.active |= (1u << N_SESSION_HASH);
  if (arm.resumed) g.active |= (1u << N_PARKED_MATCH);
  // prefix.rs / http.rs:1146 — software acquire runs whenever use_prefix_cache.
  const bool sw_cache = (v != V_REMOVE_SW_CACHE);
  if (sw_cache) g.active |= (1u << N_ACQUIRE_HIT);
  // http.rs:1141 — coalesce key digest only on the non-live path.
  if (!arm.live_prefix && sw_cache) g.active |= (1u << N_PREFIX_DIGEST);
  if (v != V_OMIT_NEXT_TURN && v != V_REMOVE_SW_CACHE)
    g.active |= (1u << N_PUBLISH);

  g.edge(N_AUTH, N_BODY);
  g.edge(N_BODY, N_TOKENIZE);
  g.edge(N_TOKENIZE, N_TRACE_CLONE);
  g.edge(N_TOKENIZE, N_DIVERGENCE);
  g.edge(N_TOKENIZE, N_SESSION_PARSE);
  g.edge(N_TOKENIZE, N_TEMPLATE_PLAN);
  g.edge(N_TOKENIZE, N_ACQUIRE_HIT);
  // http.rs:1057-1131 — these run inside chat_completions before submit, so
  // they are sequential predecessors of submit, not side branches.
  g.edge(N_DIVERGENCE, N_SUBMIT);
  g.edge(N_TRACE_CLONE, N_SUBMIT);
  g.edge(N_TOKENIZE, N_PREFIX_DIGEST);
  g.edge(N_SESSION_PARSE, N_SUBMIT);
  g.edge(N_ACQUIRE_HIT, N_SUBMIT);
  g.edge(N_PREFIX_DIGEST, N_SUBMIT);
  // http.rs:1130 builds the template plan before submit; the mutation moves
  // it behind the first emitted token instead.
  if (v == V_DRAFTER_OFF_PATH) g.edge(N_FIRST_STEP, N_TEMPLATE_PLAN);
  else g.edge(N_TEMPLATE_PLAN, N_SUBMIT);

  g.edge(N_SUBMIT, N_QUEUE_WAIT);
  g.edge(N_QUEUE_WAIT, N_DEFER_SCAN);
  g.edge(N_DEFER_SCAN, N_PARKED_MATCH);
  // ffi.rs:3616 — the engine attach only runs when the runtime exports
  // hm_engine_attach_prefix(_ex) and the sequence did not resume a parked
  // session. Otherwise the software PrefixAttach is what admission uses.
  if (arm.live_prefix && !arm.resumed) {
    g.active |= (1u << N_ATTACH_PREFIX);
    g.edge(N_DEFER_SCAN, N_ATTACH_PREFIX);
    g.edge(N_ATTACH_PREFIX, N_SPEC_COMMIT);
    g.edge(N_ATTACH_PREFIX, N_SESSION_HASH);
    g.edge(N_ATTACH_PREFIX, N_COHORT);
    g.edge(N_ATTACH_PREFIX, N_TAIL_COPY);
  } else {
    g.edge(N_DEFER_SCAN, N_SPEC_COMMIT);
    g.edge(N_DEFER_SCAN, N_SESSION_HASH);
    g.edge(N_DEFER_SCAN, N_COHORT);
    g.edge(N_DEFER_SCAN, N_TAIL_COPY);
    // ffi.rs:3497 — a resumed parked session is verified before admission
    // proceeds, so parked_matches gates the tail prefill.
    if (arm.resumed) {
      g.edge(N_PARKED_MATCH, N_SPEC_COMMIT);
      g.edge(N_PARKED_MATCH, N_SESSION_HASH);
      g.edge(N_PARKED_MATCH, N_COHORT);
      g.edge(N_PARKED_MATCH, N_TAIL_COPY);
    }
  }
  g.edge(N_SPEC_COMMIT, N_PREFILL);
  g.edge(N_SESSION_HASH, N_PREFILL);
  g.edge(N_COHORT, N_PREFILL);
  g.edge(N_TAIL_COPY, N_PREFILL);
  g.edge(N_PREFILL, N_FIRST_STEP);
  g.edge(N_FIRST_STEP, N_RING_PUSH);
  g.edge(N_RING_PUSH, N_SSE_FIRST_VISIBLE);

  // Completion order, http.rs:1244 on_complete -> ffi.rs:900 ring.finish.
  g.edge(N_FIRST_STEP, N_PARK_SEQ);
  g.edge(N_PARK_SEQ, N_PUBLISH);
  g.edge(N_PUBLISH, N_RING_FINISH);
  g.edge(N_RING_FINISH, N_SSE_FINALIZE);
  g.edge(N_SSE_FINALIZE, N_ARMOR_GATE);
  if (v == V_EARLY_VISIBILITY) g.edge(N_SSE_FINALIZE, N_EMIT_TOOL);
  else g.edge(N_ARMOR_GATE, N_EMIT_TOOL);
  g.edge(N_PUBLISH, N_NEXT_TURN_ACQUIRE);
  return g;
}

// --------------------------------------------------------------------- work
static uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

static Work node_work(int n, const Arm &arm, Variant v) {
  Work w;
  const uint64_t N = arm.N;
  switch (n) {
  case N_TOKENIZE: // http.rs:1056 build_prompt
    w.c[TOK_TOKENIZED] += N;
    break;
  case N_TRACE_CLONE: // http.rs:1064 prompt_token_ids: plan.tokens.clone()
    w.c[TOK_COPIED] += N;
    break;
  case N_DIVERGENCE: { // prefix.rs:301 divergence_page_digests, capped
    uint64_t pages = (N / PAGE_TOKENS);
    if (pages > DIVERGENCE_PAGE_CAP) pages = DIVERGENCE_PAGE_CAP;
    w.c[HASH_CALLS] += pages;
    w.c[TOK_HASHED] += pages * PAGE_TOKENS;
    break;
  }
  case N_TEMPLATE_PLAN: // template.rs:36 DsmlTemplatePlan::build, O(1) in N
    w.c[TOK_TOKENIZED] += TEMPLATE_PLAN_TOKENS;
    break;
  case N_ACQUIRE_HIT: { // prefix.rs:873 acquire_for_key, under the cache lock
    uint64_t m = arm.cached_matched;
    uint64_t pages = m / PAGE_TOKENS;
    w.c[MUTEX_HOLDS] += 1;
    w.c[TOK_COMPARED] += m;             // find_longest_checkpoint
    w.c[TOK_COMPARED] += m;             // tokens[..matched] == cp.tokens
    w.c[TOK_COMPARED] += pages * PAGE_TOKENS; // per-page hash_match
    w.c[TOK_COPIED] += pages;            // cp.pages.clone()
    break;
  }
  case N_PREFIX_DIGEST: // prefix.rs:1752
    w.c[TOK_HASHED] += N;
    w.c[HASH_CALLS] += ceil_div(N, DIGEST_CHUNK);
    break;
  case N_QUEUE_WAIT:
    if (arm.queued) w.c[IDLE_WAITS] += 1;
    break;
  case N_DEFER_SCAN: // ffi.rs:3434 should_defer_for_live_prefix, early exit
    if (arm.queued) w.c[TOK_COMPARED] += arm.shared_prefix;
    break;
  case N_PARKED_MATCH: { // ffi.rs:3056 parked_matches
    w.c[TOK_HASHED] += arm.parked_prefix;
    w.c[HASH_CALLS] += ceil_div(arm.parked_prefix, HASHER_CHUNK);
    w.c[TOK_COMPARED] += N; // request.input_tokens.contains(&IMAGE_TOKEN_ID)
    break;
  }
  case N_ATTACH_PREFIX: // ffi.rs:3626 hm_engine_attach_prefix_ex
    w.c[TOK_COMPARED] += arm.engine_scan;
    break;
  case N_SPEC_COMMIT: // ffi.rs:3697 speculator.commit_tokens, bounded tail
    w.c[TOK_COPIED] += (N < SPEC_CAPACITY_TOKENS) ? N : SPEC_CAPACITY_TOKENS;
    break;
  case N_SESSION_HASH: // ffi.rs:3709 SessionHasher over the unverified tail
    w.c[TOK_HASHED] += arm.resumed ? (N - arm.parked_prefix) : N;
    w.c[HASH_CALLS] +=
        ceil_div(arm.resumed ? (N - arm.parked_prefix) : N, HASHER_CHUNK);
    break;
  case N_COHORT: // ffi.rs:1031 cohort_key, first 128 tokens only
    w.c[TOK_HASHED] += COHORT_TOKENS;
    w.c[HASH_CALLS] += 1;
    break;
  case N_TAIL_COPY: // ffi.rs:3717
    w.c[TOK_COPIED] += TAIL_TOKENS;
    break;
  case N_PREFILL: { // ffi.rs:4277 run_prefill_batch
    // ffi.rs:3609 — resumed parked prefix, else the engine match in live
    // mode, else the software PrefixAttach in non-live mode.
    uint64_t prefix = arm.resumed ? arm.parked_prefix
                                  : (arm.live_prefix ? arm.engine_matched
                                                     : arm.cached_matched);
    uint64_t total = N - prefix;
    w.c[PREFILL_TOK] += total;
    w.c[PREFILL_STEPS] += ceil_div(total, arm.chunk);
    break;
  }
  case N_FIRST_STEP:
    w.c[ENGINE_STEPS] += 1;
    break;
  case N_PUBLISH: { // http.rs:554 publish_checkpoint -> prefix.rs:708
    uint64_t pages = N / PAGE_TOKENS;
    w.c[MUTEX_HOLDS] += 1;
    w.c[TOK_COPIED] += N;              // tokens.to_vec()
    w.c[TOK_COPIED] += N;              // Checkpoint { tokens: tokens.clone() }
    w.c[TOK_COPIED] += pages * 3 * PAGE_TOKENS; // block, page.tokens, page.key
    w.c[PAGE_ALLOCS] += pages;
    w.c[HASH_CALLS] += pages * 2;      // page_index.get + page_index.insert
    w.c[TOK_HASHED] += pages * 2 * PAGE_TOKENS;
    w.c[TOK_COMPARED] += N;            // insert_path radix walk
    w.kv_bytes += CHECKPOINT_BYTES + pages * PAGE_PAYLOAD_BYTES;
    break;
  }
  case N_ARMOR_GATE: // http.rs:758 — external CPU decision model + burst wait
    w.c[IDLE_WAITS] += 1;
    break;
  case N_NEXT_TURN_ACQUIRE: { // next turn's prefix.rs:873
    uint64_t m = (v == V_OMIT_NEXT_TURN) ? 0 : arm.cached_matched;
    w.c[TOK_COMPARED] += m * 2 + (m / PAGE_TOKENS) * PAGE_TOKENS;
    break;
  }
  default:
    break;
  }
  return w;
}

static Work sum_over(const Graph &g, uint32_t mask, const Arm &arm, Variant v) {
  Work total;
  for (int n = 0; n < NNODE; ++n) {
    if (!((mask >> n) & 1u)) continue;
    if (!g.is_active(n)) continue;
    total += node_work(n, arm, v);
  }
  return total;
}

// -------------------------------------------------------------- invariants
struct Report {
  bool guard_ok = true;      // armor_gate is an ancestor of emit_tool_event
  bool next_turn_ok = true;  // a checkpoint exists for the next turn
  bool parity_ok = true;     // prefill work unchanged vs baseline
  uint32_t first_visible_path = 0;
  uint32_t tool_visible_path = 0;
  Work first_visible;
  Work tool_visible;
  Work whole_turn;
  uint64_t next_turn_prefill = 0;
};

static Report evaluate(const Arm &arm, Variant v, const Report *base) {
  Graph g = build_graph(arm, v);
  Report r;
  r.first_visible_path = g.ancestors(N_SSE_FIRST_VISIBLE);
  r.tool_visible_path = g.ancestors(N_EMIT_TOOL);
  r.first_visible = sum_over(g, r.first_visible_path, arm, v);
  r.tool_visible = sum_over(g, r.tool_visible_path, arm, v);
  r.whole_turn = sum_over(g, g.active, arm, v);

  // INV_GUARD: no tool call may become visible without a completed Armor gate.
  if (arm.tool_call) {
    bool guarded = (r.tool_visible_path >> N_ARMOR_GATE) & 1u;
    r.guard_ok = guarded;
  }
  // INV_NEXT_TURN: the software cache is only load-bearing when the engine
  // does not own the KV pages (non-live mode).
  if (!arm.live_prefix) {
    r.next_turn_ok = g.is_active(N_PUBLISH);
  }
  // Next-turn reuse comes from whichever mechanism actually holds the
  // state: the engine live prefix cache, or the software checkpoint this
  // turn publishes. Engine-side retention created by this turn is not
  // modelled, so for live cold arms the number is an upper bound.
  uint64_t reuse_engine =
      arm.live_prefix ? (arm.resumed ? arm.parked_prefix : arm.engine_matched) : 0;
  uint64_t reuse_sw = g.is_active(N_PUBLISH) ? arm.cached_matched : 0;
  uint64_t reuse = reuse_engine > reuse_sw ? reuse_engine : reuse_sw;
  r.next_turn_prefill = arm.N - reuse;
  if (base) {
    r.parity_ok = (r.first_visible.c[PREFILL_TOK] ==
                   base->first_visible.c[PREFILL_TOK]) &&
                  (r.first_visible.c[PREFILL_STEPS] ==
                   base->first_visible.c[PREFILL_STEPS]) &&
                  (r.first_visible.c[ENGINE_STEPS] ==
                   base->first_visible.c[ENGINE_STEPS]);
  }
  return r;
}

// ------------------------------------------------------------------ output


int main() {
  std::vector<Arm> arms = make_arms();
  bool all_expected = true;

  std::printf("mc1 dependency test — first visible output and first visible "
              "tool call\n");
  std::printf("N = 409600 primary; counters are units read from source, not "
              "time\n\n");
  std::printf("%-14s %-32s %-16s", "arm", "variant", "path");
  for (int i = 0; i < NCOUNTER; ++i) std::printf(" %12s", CNAME[i]);
  std::printf("\n");

  for (const Arm &arm : arms) {
    Report base = evaluate(arm, V_BASELINE, nullptr);
    for (int v = 0; v < NVARIANT; ++v) {
      Report r = (v == V_BASELINE) ? base : evaluate(arm, (Variant)v, &base);
      std::printf("%-14s %-32s %-16s", arm.name, VNAME[v], "first_visible");
      for (int i = 0; i < NCOUNTER; ++i)
        std::printf(" %12llu", (unsigned long long)r.first_visible.c[i]);
      std::printf("\n");
      if (arm.tool_call) {
        std::printf("%-14s %-32s %-16s", "", "", "first_tool_visible");
        for (int i = 0; i < NCOUNTER; ++i)
          std::printf(" %12llu", (unsigned long long)r.tool_visible.c[i]);
        std::printf("\n");
      }
      std::printf("%-14s %-32s guard=%s next_turn=%s parity=%s "
                  "next_turn_prefill=%llu\n",
                  "", "", r.guard_ok ? "ok" : "VIOLATED",
                  r.next_turn_ok ? "ok" : "VIOLATED",
                  r.parity_ok ? "ok" : "VIOLATED",
                  (unsigned long long)r.next_turn_prefill);
    }
    std::printf("\n");
  }

  // ------------------------------------------------- baseline dependency chains
  std::printf("=== baseline dependency chains (ancestors of each sink) ===\n");
  for (const Arm &arm : arms) {
    Graph g = build_graph(arm, V_BASELINE);
    uint32_t fv = g.ancestors(N_SSE_FIRST_VISIBLE);
    uint32_t tv = g.ancestors(N_EMIT_TOOL);
    std::printf("%-14s first_visible:", arm.name);
    for (int n = 0; n < NNODE; ++n)
      if (((fv >> n) & 1u) && g.is_active(n)) std::printf(" %s", NNAME[n]);
    std::printf("\n");
    if (arm.tool_call) {
      std::printf("%-14s extra to first_tool_visible:", "");
      for (int n = 0; n < NNODE; ++n)
        if (((tv >> n) & 1u) && g.is_active(n) && !((fv >> n) & 1u))
          std::printf(" %s", NNAME[n]);
      std::printf("\n");
    }
  }
  std::printf("\n");

  // ------------------------------------------------------- expected outcomes
  std::printf("=== expected outcomes (self-check) ===\n");

  // E1: every baseline arm must be clean.
  for (const Arm &arm : arms) {
    Report r = evaluate(arm, V_BASELINE, nullptr);
    if (!r.guard_ok || !r.next_turn_ok || !r.parity_ok) {
      std::printf("E1 FAIL baseline %s\n", arm.name);
      all_expected = false;
    }
  }
  std::printf("E1 baseline arms clean: %s\n", all_expected ? "ok" : "FAIL");

  // E2: early visibility before Tool Armor must trip the guard invariant.
  bool e2 = true;
  for (const Arm &arm : arms) {
    if (!arm.tool_call) continue;
    Report r = evaluate(arm, V_EARLY_VISIBILITY, nullptr);
    if (r.guard_ok) e2 = false;
  }
  std::printf("E2 early visibility trips guard invariant: %s\n",
              e2 ? "ok" : "FAIL");
  if (!e2) all_expected = false;

  // E3: omitting next-turn state must cost a full re-prefill next turn only
  // where the software checkpoint is the reuse mechanism (non-live), and must
  // cost nothing at all in live mode. This is the discriminating control.
  bool e3 = true;
  for (const Arm &arm : arms) {
    Report base = evaluate(arm, V_BASELINE, nullptr);
    Report r = evaluate(arm, V_OMIT_NEXT_TURN, &base);
    if (arm.live_prefix) {
      if (r.next_turn_prefill != base.next_turn_prefill) e3 = false;
      if (!r.next_turn_ok) e3 = false;
    } else {
      if (r.next_turn_prefill != arm.N) e3 = false;
      if (r.next_turn_ok) e3 = false;
    }
  }
  std::printf("E3 omit-next-turn costs re-prefill only when non-live: %s\n",
              e3 ? "ok" : "FAIL");
  if (!e3) all_expected = false;

  // E4: removing the software prefix cache in live mode must change no
  // prefill work, no next-turn reuse, and must leave every invariant intact.
  bool e4 = true;
  for (const Arm &arm : arms) {
    if (!arm.live_prefix) continue;
    Report base = evaluate(arm, V_BASELINE, nullptr);
    Report r = evaluate(arm, V_REMOVE_SW_CACHE, &base);
    if (!r.guard_ok || !r.next_turn_ok || !r.parity_ok) e4 = false;
    if (r.first_visible.c[PREFILL_TOK] != base.first_visible.c[PREFILL_TOK])
      e4 = false;
    if (r.next_turn_prefill != base.next_turn_prefill) e4 = false;
  }
  std::printf("E4 live-mode software cache removal is contract-preserving: %s\n",
              e4 ? "ok" : "FAIL");
  if (!e4) all_expected = false;

  // E6: the same removal in non-live mode must destroy next-turn reuse, which
  // is exactly why the removal has to be conditioned on live mode.
  bool e6 = true;
  int e6_checked = 0;
  for (const Arm &arm : arms) {
    if (arm.live_prefix || arm.cached_matched == 0) continue;
    Report base = evaluate(arm, V_BASELINE, nullptr);
    Report r = evaluate(arm, V_REMOVE_SW_CACHE, &base);
    if (r.next_turn_prefill <= base.next_turn_prefill) e6 = false;
    if (r.next_turn_ok) e6 = false;
    ++e6_checked;
  }
  if (e6_checked == 0) e6 = false; // never pass vacuously
  std::printf("E6 non-live removal destroys next-turn reuse (%d arms): %s\n",
              e6_checked, e6 ? "ok" : "FAIL");
  if (!e6) all_expected = false;

  // E5: moving the drafter setup off the first-token path must not change any
  // prefill work, and must only remove O(1) work from the path.
  bool e5 = true;
  for (const Arm &arm : arms) {
    Report base = evaluate(arm, V_BASELINE, nullptr);
    Report r = evaluate(arm, V_DRAFTER_OFF_PATH, &base);
    if (!r.parity_ok) e5 = false;
    uint64_t delta = base.first_visible.c[TOK_TOKENIZED] -
                     r.first_visible.c[TOK_TOKENIZED];
    if (delta > TEMPLATE_PLAN_TOKENS) e5 = false;
  }
  std::printf("E5 drafter-off-path removes at most %llu tokenized tokens: %s\n",
              (unsigned long long)TEMPLATE_PLAN_TOKENS, e5 ? "ok" : "FAIL");
  if (!e5) all_expected = false;

  std::printf("\nRESULT: %s\n", all_expected ? "PASS" : "FAIL");
  return all_expected ? 0 : 1;
}