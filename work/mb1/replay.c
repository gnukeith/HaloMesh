/* mb1 replay - CPU reconstruction of the HaloMesh cold-cohort admission path.
 * Transcribed from source, integer-only, single core, no threads, stdout only.
 *   H = reference-v8/control-plane  (src/scheduler.rs, src/ffi.rs)
 *   G = reference-wave8/control-plane (same files, adaptive tokens-per-step)
 * No throughput is assumed: D (decode step) and R (prefill per token) are INPUTS.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

typedef int64_t i64; typedef uint64_t u64; typedef uint32_t u32;

#define FLOOR          400
#define WINDOW_NS      10000000000LL
#define MIXED_GAP_NS   250000000LL
#define MIXED_FIXED_NS 2000000LL
#define CHUNK_MIN      16
#define CHUNK_MAX      512
#define RING_TOKENS    8192
#define COLD_PREFILL   409600
#define SHORT_PREFILL  1024
#define MAX_SLOTS      256
#define MAXJ           40
#define CT_CAP         200000
#define MAX_SUFFIX_K   512

static int g_mut_no_floor = 0;   /* mutation A: drop the FLOOR*WINDOW gate */
static int g_mut_no_slack = 0;   /* mutation B: ignore age limit and decode-window slack */

static i64 sat_sub(i64 a, i64 b){ return a > b ? a - b : 0; }
static i64 sat_add(i64 a, i64 b){
  if (a <= 0) return b;
  if (b <= 0) return a;
  if (a > INT64_MAX - b) return INT64_MAX;
  return a + b;
}
static i64 dur_mul(i64 d, u64 k){
  if (k == 0 || d <= 0) return 0;
  if ((u64)d > (u64)INT64_MAX / k) return INT64_MAX;
  return d * (i64)k;
}
static u64 ema_update(u64 prev, u64 sample){
  unsigned __int128 v = ((unsigned __int128)prev * 9 + sample) / 10;
  return v > (unsigned __int128)UINT64_MAX ? UINT64_MAX : (u64)v;
}

/* ================= DecodeWindow (H scheduler.rs:657-728) ================= */
typedef struct { u64 step; i64 t[FLOOR]; int len; } DW;

static void dw_begin_step(DW *w, u64 step){
  if (w->step == UINT64_MAX || w->step + 1 != step) w->len = 0;
  w->step = step;
}
static int dw_record(DW *w, i64 at, u64 count){
  int on_time = (w->len < FLOOR || sat_sub(at, w->t[0]) <= WINDOW_NS)
             && (w->len == 0 || sat_sub(at, w->t[w->len - 1]) <= MIXED_GAP_NS);
  if (count > FLOOR) count = FLOOR;
  int expired = w->len + (int)count - FLOOR; if (expired < 0) expired = 0;
  if (expired > 0){
    memmove(w->t, w->t + expired, (size_t)(w->len - expired) * sizeof(i64));
    w->len -= expired;
  }
  for (u64 i = 0; i < count; i++) w->t[w->len++] = at;
  return on_time;
}
static i64 dw_deadline(i64 elapsed, u64 j, i64 minimum, i64 reserve){
  i64 left = sat_sub(WINDOW_NS, elapsed);
  left = sat_sub(left, dur_mul(minimum, j));
  return sat_sub(left, dur_mul(reserve, j < 2 ? j : 2));
}
static i64 dw_slack(const DW *w, i64 now, i64 minimum, i64 reserve, int interrupt){
  int missing = FLOOR - w->len;
  i64 limit = (missing == 0 || (interrupt && w->len > 0)) ? MIXED_GAP_NS : WINDOW_NS / FLOOR;
  if (w->len > 0) limit = sat_sub(limit, sat_sub(now, w->t[w->len - 1]));
  if (missing > 0 && w->len > 0){
    i64 el = sat_add(sat_sub(now, w->t[0]), WINDOW_NS / FLOOR);
    i64 d = dw_deadline(el, (u64)(missing - 1), minimum, reserve);
    if (d < limit) limit = d;
  }
  for (int i = 0; i < w->len; i++){
    i64 d = dw_deadline(sat_sub(now, w->t[i]), (u64)(missing + i), minimum, reserve);
    if (d < limit) limit = d;
  }
  return limit;
}
static u64 steps_for(u64 tokens, u64 tok_x100){
  u64 v = (tokens * 100 + tok_x100 - 1) / tok_x100;
  return v > 0xFFFFFFFFull ? 0xFFFFFFFFull : v;
}
static i64 dw_slack_g(const DW *w, i64 now, i64 minimum, i64 reserve, int interrupt, u64 tok_x100){
  int missing = FLOOR - w->len;
  i64 pace = (i64)((u64)WINDOW_NS * tok_x100 / ((u64)FLOOR * 100));
  if (pace > MIXED_GAP_NS) pace = MIXED_GAP_NS;
  i64 limit = (missing == 0 || (interrupt && w->len > 0)) ? MIXED_GAP_NS : pace;
  if (w->len > 0) limit = sat_sub(limit, sat_sub(now, w->t[w->len - 1]));
  if (missing > 0 && w->len > 0){
    i64 el = sat_add(sat_sub(now, w->t[0]), pace);
    i64 d = dw_deadline(el, steps_for((u64)(missing - 1), tok_x100), minimum, reserve);
    if (d < limit) limit = d;
  }
  for (int i = 0; i < w->len; i++){
    i64 d = dw_deadline(sat_sub(now, w->t[i]), steps_for((u64)(missing + i), tok_x100), minimum, reserve);
    if (d < limit) limit = d;
  }
  return limit;
}

/* ================= MixedBudget (H scheduler.rs:730-792) ================= */
typedef struct { i64 decode, row, step; u64 cap; u64 tok_x100; int use_g; } MB;

static u64 mb_cap_of(const MB *b, int n){
  u64 cap = b->cap; if (cap > CHUNK_MAX) cap = CHUNK_MAX;
  u64 ring = (u64)RING_TOKENS - (u64)n; if (cap > ring) cap = ring;
  return cap;
}
/* 1 + *out_rows on grant, 0 on refusal. why: 1=floor*window 2=gap 3=cap/rows */
static int mb_grant(const MB *b, DW **hist, int n, i64 now, i64 age,
                    int reserve, int other, u64 *out_rows, int *why){
  if (why) *why = 0;
  if (n == 0) { if (why) *why = 3; return 0; }
  u64 cap = mb_cap_of(b, n);
  if (cap == 0 || b->row == 0) { if (why) *why = 3; return 0; }
  i64 fixed = sat_add(sat_add(b->decode, MIXED_FIXED_NS), dur_mul(b->row, (u64)n));
  i64 minimum = sat_add(fixed, dur_mul(b->row, CHUNK_MIN));
  i64 tool, extra;
  u64 min_steps = FLOOR;
  if (b->use_g){
    u64 tx = b->tok_x100; if (tx < 100) tx = 100; if (tx > (u64)FLOOR * 100) tx = (u64)FLOOR * 100;
    min_steps = ((u64)FLOOR * 100 + tx - 1) / tx;
    if (reserve){
      i64 wcap = sat_add(minimum, sat_sub(WINDOW_NS, dur_mul(minimum, min_steps)) / 2);
      tool = sat_add(fixed, dur_mul(b->row, CHUNK_MAX));
      if (tool > b->step) tool = b->step;
      i64 g = sat_sub(MIXED_GAP_NS, minimum); if (tool > g) tool = g;
      if (tool > wcap) tool = wcap;
      if (tool < minimum) tool = minimum;
    } else tool = minimum;
  } else {
    if (reserve){
      tool = sat_add(fixed, dur_mul(b->row, CHUNK_MAX));
      if (tool > b->step) tool = b->step;
    } else tool = minimum;
  }
  extra = sat_sub(tool, minimum);
  if (!g_mut_no_floor &&
      sat_add(dur_mul(minimum, min_steps), dur_mul(extra, 2)) > WINDOW_NS){
    if (why) *why = 1;
    return 0;
  }
  if (sat_add(minimum, tool) > MIXED_GAP_NS){ if (why) *why = 2; return 0; }
  i64 limit;
  if (g_mut_no_slack){
    limit = b->step;
  } else {
    limit = b->step < sat_sub(MIXED_GAP_NS, age) ? b->step : sat_sub(MIXED_GAP_NS, age);
    if (other) limit = sat_sub(limit, minimum);
    else if (reserve) { i64 g = sat_sub(MIXED_GAP_NS, tool); if (g < limit) limit = g; }
    for (int i = 0; i < n; i++){
      i64 s = b->use_g ? dw_slack_g(hist[i], now, minimum, extra, other, b->tok_x100)
                       : dw_slack  (hist[i], now, minimum, extra, other);
      if (s < limit) limit = s;
    }
  }
  i64 avail = sat_sub(limit, fixed);
  u64 rows = (u64)(avail / b->row);
  if (rows > cap) rows = cap;
  u64 need = cap < CHUNK_MIN ? cap : CHUNK_MIN;
  if (rows < need) { if (why) *why = 3; return 0; }
  *out_rows = rows;
  return 1;
}

/* ================= core budget helpers (core/src/budget.rs) ================= */
static u64 core_prefill_chunk_budget(u64 headroom_us, u64 prefill_us_per_tok,
                                     u64 min_chunk, u64 max_chunk, u64 remaining){
  u64 cost = prefill_us_per_tok < 10 ? 10 : prefill_us_per_tok;
  u64 raw = headroom_us / cost;
  u64 cap = remaining < max_chunk ? remaining : max_chunk;
  if (raw >= cap) return cap;
  u64 fl = min_chunk == 0 ? 1 : min_chunk;
  if (raw >= fl) return raw;
  return fl < cap ? fl : cap;
}

/* ================= simulation ================= */
enum { T_NONE = 0, T_OK = 1, T_GATE = 2, T_DEADLINE = 3, T_CANCEL = 4 };

typedef struct {
  int  job, logical;
  u32  seq_id;
  i64  arrival_ns; int popped, admitted; i64 admitted_ns;
  u64  input_len, prefix_tokens, total;
  u64  prefill_offset;
  int  prefill_done, prefill_mixed, prefill_yoco, resumed, tool_reserved;
  i64  progress_at;
  u64  emitted, max_tokens;
  u32  prefill_chunk;
  int  terminal; i64 terminal_ns;
  int  got_grant; u64 first_grant_step; i64 first_grant_ns; u64 grants, granted_tokens;
  DW   window;
  u64  cohort;
  int  decode_started; i64 decode_start_ns;
  i64 *ct; size_t nct, capct; int ct_censored;
  int  cancel_set; i64 cancel_at_ns;
} Seq;

typedef struct {
  Seq s[MAXJ]; int njobs;
  int active[MAXJ]; int nactive;
  int order[MAXJ]; int qhead;
  u32 next_seq_id; u64 next_step_id; u32 cursor; int prefer_prefill;
  i64 now;
  i64 D_ns, R_ns, P0_ns;
  u64 k_tokens;
  u64 ema_decode_us, ema_prefill_us, ema_tok_x100;
  u64 prior_decode_us, prior_prefill_us, prior_tok_x100;
  int use_g;
  u64 step_us, min_chunk, max_chunk, solo_chunk;
  int mixed_enabled;
  u64 max_batch_seqs;
  u64 steps_decode, steps_prefill, steps_mixed, steps_cancel;
  u64 refusals_gate, refusals_deadline;
  int npending_cancels;
  u64 step_cap; int hit_cap;
  int first_mixed_seen; u64 fm_step; i64 fm_now, fm_minimum, fm_tool;
  u64 fm_ndecode, fm_ema_decode_us, fm_ema_prefill_us; int fm_refused, fm_why;
  int gate_refusal_logged; int gr_why; u64 gr_ndecode; i64 gr_minimum, gr_tool;
  u64 gr_ema_decode_us, gr_ema_prefill_us;
  int lr_why; u64 lr_step, lr_ndecode; i64 lr_minimum, lr_tool, lr_age;
} Sim;

static void ct_push(Seq *q, i64 at){
  if (q->nct == q->capct){
    if (q->capct >= CT_CAP){ q->ct_censored = 1; return; }
    size_t nc = q->capct ? q->capct * 2 : 1024;
    if (nc > CT_CAP) nc = CT_CAP;
    q->ct = realloc(q->ct, nc * sizeof(i64));
    q->capct = nc;
  }
  q->ct[q->nct++] = at;
}

static int find_active(Sim *S, int job){
  for (int i = 0; i < S->nactive; i++) if (S->active[i] == job) return i;
  return -1;
}

static u64 mixed_chunk_for_budget(Sim *S, u64 remaining){
  u64 headroom = S->step_us > S->ema_decode_us ? S->step_us - S->ema_decode_us : 0;
  u64 budgeted = core_prefill_chunk_budget(headroom, S->ema_prefill_us,
                                           S->min_chunk, S->max_chunk, remaining);
  u64 fl = remaining < S->min_chunk ? remaining : S->min_chunk;
  u64 chunk = budgeted > fl ? budgeted : fl;
  if (chunk > S->max_chunk) chunk = S->max_chunk;
  if (chunk < remaining && remaining <= S->max_chunk && remaining - chunk < S->min_chunk)
    chunk = remaining;
  return chunk;
}

/* choose_prefill: H ffi.rs:3955-3982 (min_by_key, first minimum wins) */
static int choose_prefill(Sim *S, int has_decode, int cold){
  int prioritize_short = (cold >= 0 && S->s[cold].prefill_offset > 0);
  int best = -1, best_pos = -1;
  for (int pos = 0; pos < S->nactive; pos++){
    int j = S->active[pos]; Seq *q = &S->s[j];
    if (q->prefill_done || q->terminal) continue;
    int ka = q->prefill_yoco ? 0 : 1;
    int kb; u64 kd;
    if (has_decode){ kb = (prioritize_short && q->total > SHORT_PREFILL) ? 1 : 0; kd = 0; }
    else { kb = (q->prefill_offset == 0) ? 1 : 0; kd = q->total - q->prefill_offset; }
    int ke = (q->seq_id < S->cursor) ? 1 : 0;
    if (best < 0){ best = j; best_pos = pos; continue; }
    Seq *b = &S->s[best];
    int ba = b->prefill_yoco ? 0 : 1;
    int bb; u64 bd;
    if (has_decode){ bb = (prioritize_short && b->total > SHORT_PREFILL) ? 1 : 0; bd = 0; }
    else { bb = (b->prefill_offset == 0) ? 1 : 0; bd = b->total - b->prefill_offset; }
    int be = (b->seq_id < S->cursor) ? 1 : 0;
    int better;
    if (ka != ba) better = ka < ba;
    else if (kb != bb) better = kb < bb;
    else if (!has_decode && kd != bd) better = kd < bd;
    else if (ke != be) better = ke < be;
    else if (q->seq_id != b->seq_id) better = q->seq_id < b->seq_id;
    else better = pos < best_pos;
    if (better){ best = j; best_pos = pos; }
  }
  return best;
}

/* oldest_cold: H ffi.rs:3984-3993 */
static int oldest_cold(Sim *S){
  int best = -1;
  for (int pos = 0; pos < S->nactive; pos++){
    int j = S->active[pos]; Seq *q = &S->s[j];
    if (q->total < COLD_PREFILL || q->prefill_done || q->terminal) continue;
    if (best < 0 || q->progress_at < S->s[best].progress_at) best = j;
  }
  return best;
}

static void note_grant(Sim *S, int idx, u64 chunk){
  Seq *q = &S->s[idx];
  if (!q->got_grant){ q->got_grant = 1; q->first_grant_step = S->next_step_id; q->first_grant_ns = S->now; }
  q->grants++; q->granted_tokens += chunk;
}

static void drain_terminals(Sim *S){
  int i = 0;
  while (i < S->nactive){
    Seq *q = &S->s[S->active[i]];
    if (!q->terminal){ i++; continue; }
    if (q->terminal_ns == 0) q->terminal_ns = S->now;
    S->active[i] = S->active[S->nactive - 1];
    S->nactive--;
    S->npending_cancels++;
  }
}

static void commit_decode(Sim *S, int j){
  Seq *q = &S->s[j];
  u64 k = S->k_tokens;
  if (q->emitted + k > q->max_tokens) k = q->max_tokens - q->emitted;
  if (k == 0){ q->terminal = T_OK; return; }
  if (!q->decode_started){ q->decode_started = 1; q->decode_start_ns = S->now; }
  q->emitted += k;
  for (u64 i = 0; i < k; i++) ct_push(q, S->now);
  if (q->emitted >= q->max_tokens) q->terminal = T_OK;
}

static void run_decode(Sim *S){
  int dec[MAX_SLOTS]; int n = 0;
  for (int pos = 0; pos < S->nactive; pos++){
    int j = S->active[pos]; Seq *q = &S->s[j];
    if (q->prefill_done && !q->terminal){ dec[n++] = j; if (n == MAX_SLOTS) break; }
  }
  if (n == 0) return;
  for (int a = 1; a < n; a++){
    int v = dec[a], b = a - 1;
    while (b >= 0 && (S->s[dec[b]].cohort > S->s[v].cohort ||
           (S->s[dec[b]].cohort == S->s[v].cohort &&
            find_active(S, dec[b]) > find_active(S, v)))){
      dec[b + 1] = dec[b]; b--;
    }
    dec[b + 1] = v;
  }
  i64 elapsed = S->D_ns;
  S->now += elapsed;
  S->next_step_id++;
  S->steps_decode++;
  S->ema_decode_us = ema_update(S->ema_decode_us, (u64)(elapsed / 1000));
  if (S->use_g){
    u64 t = S->k_tokens; if (t < 1) t = 1; if (t > MAX_SUFFIX_K + 1) t = MAX_SUFFIX_K + 1;
    S->ema_tok_x100 = ema_update(S->ema_tok_x100, t * 100);
  }
  if (S->npending_cancels > 0) S->npending_cancels = 0;
  for (int i = 0; i < n; i++) if (!S->s[dec[i]].terminal) commit_decode(S, dec[i]);
}

static void run_prefill(Sim *S){
  int has_decode = 0;
  for (int pos = 0; pos < S->nactive; pos++){
    Seq *q = &S->s[S->active[pos]];
    if (q->prefill_done && !q->terminal) has_decode = 1;
  }
  int chosen = choose_prefill(S, has_decode, -1);
  if (chosen < 0) return;
  Seq *q = &S->s[chosen];
  S->cursor = q->seq_id + 1; if (S->cursor == 0) S->cursor = 1;
  int full_chunk = (!has_decode && !q->prefill_mixed);
  if (has_decode) q->prefill_mixed = 1;
  int has_other_ready = (S->qhead < S->njobs && S->s[S->order[S->qhead]].arrival_ns <= S->now);
  u64 remaining = q->total - q->prefill_offset;
  int can_yoco = q->prefill_yoco ||
    (full_chunk && S->npending_cancels == 0 && !q->terminal &&
     (!q->resumed || remaining > 128) &&
     ((S->nactive == 1 && !has_other_ready) || remaining <= S->solo_chunk));
  u64 chunk_cap;
  if (full_chunk || q->prefill_yoco){
    if (S->solo_chunk > 4096 && remaining > 4096 && remaining < 4096 + 2048) chunk_cap = 4096;
    else chunk_cap = S->solo_chunk;
  } else {
    u64 bc = mixed_chunk_for_budget(S, remaining);
    u64 rc = q->prefill_chunk > 0 ? q->prefill_chunk : 1;
    chunk_cap = bc < rc ? bc : rc;
  }
  u64 chunk = remaining < chunk_cap ? remaining : chunk_cap;
  if (chunk == 0) chunk = 1;
  i64 elapsed = sat_add(S->P0_ns, dur_mul(S->R_ns, chunk));
  S->now += elapsed;
  S->next_step_id++;
  S->steps_prefill++;
  u64 us = (u64)(elapsed / 1000);
  if (chunk >= 16 && us > 0){
    u64 sample = us / chunk;
    if (sample < 10) sample = 10;
    if (sample > 20000) sample = 20000;
    S->ema_prefill_us = ema_update(S->ema_prefill_us, sample);
  }
  if (S->npending_cancels > 0 && !can_yoco) S->npending_cancels = 0;
  note_grant(S, chosen, chunk);
  q->prefill_offset += chunk;
  if (q->prefill_offset >= q->total){ q->prefill_done = 1; q->prefill_yoco = 0; }
  else if (can_yoco) q->prefill_yoco = 1;
}

static void run_mixed(Sim *S){
  int cold = oldest_cold(S);
  int chosen = choose_prefill(S, 1, cold);
  if (chosen < 0) return;
  int dec[MAX_SLOTS]; int n = 0;
  for (int pos = 0; pos < S->nactive; pos++){
    int j = S->active[pos]; Seq *q = &S->s[j];
    if (j != chosen && q->prefill_done && !q->terminal){
      dec[n++] = j; if (n + 1 == MAX_SLOTS) break;
    }
  }
  if (n == 0) return;
  for (int a = 1; a < n; a++){
    int v = dec[a], b = a - 1;
    while (b >= 0 && (S->s[dec[b]].cohort > S->s[v].cohort ||
           (S->s[dec[b]].cohort == S->s[v].cohort &&
            find_active(S, dec[b]) > find_active(S, v)))){
      dec[b + 1] = dec[b]; b--;
    }
    dec[b + 1] = v;
  }
  if (cold >= 0 && S->s[chosen].prefill_yoco) cold = -1;
  u64 chunk = 0;
  if (cold >= 0){
    for (int i = 0; i < n; i++) dw_begin_step(&S->s[dec[i]].window, S->next_step_id);
    MB b; b.decode = (i64)S->ema_decode_us * 1000; b.row = (i64)S->ema_prefill_us * 1000;
    b.step = (i64)S->step_us * 1000; b.cap = S->max_chunk;
    b.tok_x100 = S->ema_tok_x100; b.use_g = S->use_g;
    i64 fixed = sat_add(sat_add(b.decode, MIXED_FIXED_NS), dur_mul(b.row, (u64)n));
    i64 minimum = sat_add(fixed, dur_mul(b.row, CHUNK_MIN));
    i64 tool = sat_add(fixed, dur_mul(b.row, CHUNK_MAX));
    if (tool > b.step) tool = b.step;
    int first_here = 0;
    if (!S->first_mixed_seen){
      S->first_mixed_seen = 1; first_here = 1; S->fm_step = S->next_step_id; S->fm_now = S->now;
      S->fm_minimum = minimum; S->fm_tool = tool; S->fm_ndecode = (u64)n;
      S->fm_ema_decode_us = S->ema_decode_us; S->fm_ema_prefill_us = S->ema_prefill_us;
    }
    DW *hist[MAX_SLOTS];
    for (int i = 0; i < n; i++) hist[i] = &S->s[dec[i]].window;
    i64 age = sat_sub(S->now, S->s[cold].progress_at);
    int idx = -1, got = 0, why = 0; u64 rows = 0;
    for (int pass = 0; pass < 2 && !got; pass++){
      int index = (pass == 0) ? chosen : cold;
      if (pass == 0 && !(chosen != cold && S->s[cold].prefill_offset > 0)) continue;
      Seq *q = &S->s[index];
      u64 remaining = q->total - q->prefill_offset;
      u64 cap = b.cap; if (cap > q->prefill_chunk) cap = q->prefill_chunk;
      if (cap > remaining) cap = remaining;
      u64 need = remaining < CHUNK_MIN ? remaining : CHUNK_MIN;
      if (cap < need) continue;
      MB b2 = b; b2.cap = cap;
      if (mb_grant(&b2, hist, n, S->now, age,
                   (index == cold && S->s[cold].tool_reserved), (index != cold), &rows, &why)){
        idx = index; got = 1;
      }
    }
    if (!got){
      S->refusals_gate++;
      if (!S->gate_refusal_logged){
        S->gate_refusal_logged = 1; S->gr_why = why; S->gr_ndecode = (u64)n;
        S->gr_minimum = minimum; S->gr_tool = tool;
        S->gr_ema_decode_us = S->ema_decode_us; S->gr_ema_prefill_us = S->ema_prefill_us;
      }
      S->lr_why = why; S->lr_step = S->next_step_id; S->lr_ndecode = (u64)n;
      S->lr_minimum = minimum; S->lr_tool = tool; S->lr_age = age;
      if (first_here){ S->fm_refused = 1; S->fm_why = why; }
      S->s[cold].terminal = T_GATE;
      return;                     /* no engine step is taken on a refusal */
    }
    chosen = idx; chunk = rows;
  } else {
    Seq *q = &S->s[chosen];
    u64 remaining = q->total - q->prefill_offset;
    u64 ring_cap = (u64)RING_TOKENS - (u64)n; if (ring_cap == 0) ring_cap = 1;
    u64 lim = remaining < ring_cap ? remaining : ring_cap;
    u64 bc = mixed_chunk_for_budget(S, lim);
    u64 rc = q->prefill_chunk > 0 ? q->prefill_chunk : 1;
    u64 cap = bc < rc ? bc : rc;
    chunk = remaining < cap ? remaining : cap;
    if (chunk == 0) chunk = 1;
  }
  Seq *q = &S->s[chosen];
  S->cursor = q->seq_id + 1; if (S->cursor == 0) S->cursor = 1;
  q->prefill_mixed = 1;
  i64 elapsed = sat_add(sat_add(S->D_ns, MIXED_FIXED_NS), dur_mul(S->R_ns, (u64)n + chunk));
  S->now += elapsed;
  S->next_step_id++;
  S->steps_mixed++;
  u64 us = (u64)(elapsed / 1000);
  if (chunk >= 16){
    u64 adj = (cold >= 0) ? (us > 2000 ? us - 2000 : 0) : us;
    u64 marginal = adj > S->ema_decode_us ? adj - S->ema_decode_us : 0;
    if (marginal > 0){
      u64 sample = marginal / chunk;
      if (sample < 10) sample = 10;
      if (sample > 20000) sample = 20000;
      S->ema_prefill_us = ema_update(S->ema_prefill_us, sample);
    }
  }
  if (S->npending_cancels > 0) S->npending_cancels = 0;
  note_grant(S, chosen, chunk);
  int on_time = 1;
  if (cold >= 0){
    on_time = (sat_sub(S->now, S->s[cold].progress_at) <= MIXED_GAP_NS);
    q->progress_at = S->now;
    if (chosen != cold) S->s[cold].tool_reserved = 0;
  }
  q->prefill_offset += chunk;
  if (q->prefill_offset >= q->total){ q->prefill_done = 1; q->prefill_yoco = 0; }
  for (int i = 0; i < n; i++){
    Seq *d = &S->s[dec[i]];
    if (d->terminal) continue;
    commit_decode(S, dec[i]);
    if (cold >= 0 && !d->terminal) on_time &= dw_record(&d->window, S->now, S->k_tokens);
  }
  if (cold >= 0 && !on_time && S->s[cold].terminal != T_GATE && S->s[cold].terminal != T_DEADLINE){
    S->s[cold].terminal = T_DEADLINE; S->refusals_deadline++;
  }
}

static void admit(Sim *S){
  while ((u64)S->nactive < S->max_batch_seqs && S->npending_cancels == 0){
    if (S->qhead >= S->njobs) break;
    int j = S->order[S->qhead];
    Seq *q = &S->s[j];
    if (q->arrival_ns > S->now) break;        /* FIFO: an unarrived head blocks */
    int yoco_busy = 0;
    for (int pos = 0; pos < S->nactive; pos++){
      Seq *a = &S->s[S->active[pos]];
      if (a->prefill_yoco && !a->prefill_done && !a->terminal) yoco_busy = 1;
    }
    if (yoco_busy) break;
    S->qhead++; q->popped = 1;
    if (q->cancel_set && q->cancel_at_ns <= S->now){ q->terminal = T_CANCEL; continue; }
    q->admitted = 1; q->admitted_ns = S->now;
    q->seq_id = S->next_seq_id;
    S->next_seq_id = S->next_seq_id + 1; if (S->next_seq_id == 0) S->next_seq_id = 1;
    q->total = q->input_len - q->prefix_tokens;
    q->resumed = (q->prefix_tokens > 0);
    q->progress_at = S->now;
    q->tool_reserved = 1;
    S->active[S->nactive++] = j;
  }
}

static void sim_run(Sim *S){
  u64 guard = 0;
  for (;;){
    if (guard++ > S->step_cap){ S->hit_cap = 1; break; }
    for (int pos = 0; pos < S->nactive; pos++){
      Seq *q = &S->s[S->active[pos]];
      if (!q->terminal && q->cancel_set && q->cancel_at_ns <= S->now) q->terminal = T_CANCEL;
    }
    drain_terminals(S);
    if ((u64)S->nactive < S->max_batch_seqs && S->npending_cancels == 0) admit(S);
    if (S->nactive == 0){
      if (S->npending_cancels > 0){ S->npending_cancels = 0; S->steps_cancel++; S->next_step_id++; continue; }
      if (S->qhead >= S->njobs) break;
      i64 next = S->s[S->order[S->qhead]].arrival_ns;
      if (next > S->now) S->now = next;
      continue;
    }
    int has_decode = 0, has_prefill = 0;
    for (int pos = 0; pos < S->nactive; pos++){
      Seq *q = &S->s[S->active[pos]];
      if (q->terminal) continue;
      if (q->prefill_done) has_decode = 1; else has_prefill = 1;
    }
    if (has_decode && has_prefill){
      if (S->mixed_enabled) run_mixed(S);
      else if (S->prefer_prefill){ run_prefill(S); S->prefer_prefill = 0; }
      else { run_decode(S); S->prefer_prefill = 1; }
    } else if (has_decode) run_decode(S);
    else run_prefill(S);
  }
}

/* ================= reporting ================= */
static const char *tname(int t){
  switch(t){ case T_OK: return "completed"; case T_GATE: return "REFUSED(mixed-gate)";
    case T_DEADLINE: return "REFUSED(deadline)"; case T_CANCEL: return "cancelled";
    default: return "open"; }
}

static void rolling(Seq *q, i64 end, u64 *min_win, int *have_win, i64 *max_gap, i64 *p99){
  *min_win = 0; *have_win = 0; *max_gap = 0; *p99 = 0;
  if (q->nct == 0) return;
  i64 start = q->decode_start_ns;
  size_t j = 0; u64 best = UINT64_MAX;
  for (size_t i = 0; i < q->nct; i++){
    i64 s = (i == 0) ? start : q->ct[i];
    if (s + WINDOW_NS > end) break;
    if (j < i) j = i;
    while (j < q->nct && q->ct[j] < s + WINDOW_NS) j++;
    u64 c = (u64)(j - i);
    if (c < best) best = c;
  }
  if (best != UINT64_MAX){ *min_win = best; *have_win = 1; }
  i64 prev = start;
  for (size_t i = 0; i < q->nct; i++){
    i64 g = q->ct[i] - prev; if (g > *max_gap) *max_gap = g;
    prev = q->ct[i];
  }
  if (end > prev){ i64 g = end - prev; if (g > *max_gap) *max_gap = g; }
  size_t n = q->nct > 1 ? q->nct - 1 : 0;
  if (n > 0){
    i64 *g = malloc(n * sizeof(i64));
    for (size_t i = 1; i < q->nct; i++) g[i-1] = q->ct[i] - q->ct[i-1];
    for (size_t a = 1; a < n; a++){
      i64 v = g[a]; size_t b = a;
      while (b > 0 && g[b-1] > v){ g[b] = g[b-1]; b--; }
      g[b] = v;
    }
    *p99 = g[(n - 1) * 99 / 100];
    free(g);
  }
}

static void report(Sim *S, const char *name){
  printf("\n=== scenario %s ===\n", name);
  printf("model: D=%" PRId64 "us R=%" PRId64 "us P0=%" PRId64 "us k=%" PRIu64
         " | PRIOR ema decode=%" PRIu64 "us prefill=%" PRIu64 "us tokx100=%" PRIu64 "\n",
         S->D_ns/1000, S->R_ns/1000, S->P0_ns/1000, S->k_tokens,
         S->prior_decode_us, S->prior_prefill_us, S->prior_tok_x100);
  printf("budget: step=%" PRIu64 "us min_chunk=%" PRIu64 " max_chunk=%" PRIu64
         " solo=%" PRIu64 " mixed=%d gate=%s\n",
         S->step_us, S->min_chunk, S->max_chunk, S->solo_chunk, S->mixed_enabled,
         S->use_g ? "G(adaptive tokens/step)" : "H(fixed 1 token/step)");
  printf("engine steps: prefill=%" PRIu64 " mixed=%" PRIu64 " decode=%" PRIu64
         " cancel=%" PRIu64 " | refusals gate=%" PRIu64 " deadline=%" PRIu64
         " | step_cap_hit=%d | final t=%.1fs\n",
         S->steps_prefill, S->steps_mixed, S->steps_decode, S->steps_cancel,
         S->refusals_gate, S->refusals_deadline, S->hit_cap, (double)S->now/1e9);
  if (S->first_mixed_seen)
    printf("first mixed attempt: step=%" PRIu64 " t=%.3fs n_decode=%" PRIu64
           " ema_decode=%" PRIu64 "us ema_prefill=%" PRIu64 "us minimum=%.3fms tool=%.3fms -> %s\n",
           S->fm_step, (double)S->fm_now/1e9, S->fm_ndecode, S->fm_ema_decode_us,
           S->fm_ema_prefill_us, (double)S->fm_minimum/1e6, (double)S->fm_tool/1e6,
           S->fm_refused ? "REFUSED" : "granted");
  if (S->gate_refusal_logged)
    printf("first gate refusal: why=%d (1=floor*window 2=gap 3=cap/rows) n_decode=%" PRIu64
           " minimum=%.3fms tool=%.3fms ema_decode=%" PRIu64 "us ema_prefill=%" PRIu64 "us\n",
           S->gr_why, S->gr_ndecode, (double)S->gr_minimum/1e6, (double)S->gr_tool/1e6,
           S->gr_ema_decode_us, S->gr_ema_prefill_us);

  if (S->refusals_gate > 0)
    printf("last gate refusal: step=%" PRIu64 " why=%d n_decode=%" PRIu64
           " minimum=%.3fms tool=%.3fms cold_age=%.3fs\n",
           S->lr_step, S->lr_why, S->lr_ndecode, (double)S->lr_minimum/1e6,
           (double)S->lr_tool/1e6, (double)S->lr_age/1e9);

  int n_refused = 0, n_queued = 0, n_no_grant = 0, n_starved = 0, n_completed = 0, n_cancel = 0;
  printf("%-4s %-5s %-8s %-14s %-8s %-9s %-9s %-7s %-7s %-9s %s\n",
         "job", "seq", "total", "first_grant", "grants", "granted", "emitted",
         "min10s", "tok/s", "maxgap_s", "outcome");
  for (int j = 0; j < S->njobs; j++){
    Seq *q = &S->s[j];
    u64 minwin = 0; int have = 0; i64 mg = 0, p99 = 0;
    i64 end = q->terminal ? (q->terminal_ns ? q->terminal_ns : S->now) : S->now;
    if (q->decode_started) rolling(q, end, &minwin, &have, &mg, &p99);
    double tps = 0.0;
    if (q->decode_started && end > q->decode_start_ns)
      tps = (double)q->emitted / ((double)(end - q->decode_start_ns) / 1e9);
    char fg[40];
    if (q->got_grant) snprintf(fg, sizeof fg, "s%" PRIu64 "@%.2fs", q->first_grant_step,
                               (double)q->first_grant_ns/1e9);
    else snprintf(fg, sizeof fg, "NONE");
    char mw[32];
    if (have) snprintf(mw, sizeof mw, "%" PRIu64, minwin); else snprintf(mw, sizeof mw, "-");
    printf("%-4d %-5u %-8" PRIu64 " %-14s %-8" PRIu64 " %-9" PRIu64 " %-9" PRIu64
           " %-7s %-7.2f %-9.3f %s%s%s\n",
           j, q->seq_id, q->total, fg, q->grants, q->granted_tokens, q->emitted, mw, tps,
           (double)mg/1e9, q->popped ? "" : "[never admitted] ",
           q->admitted ? "" : "[not admitted] ", tname(q->terminal));
    if (q->terminal == T_GATE || q->terminal == T_DEADLINE) n_refused++;
    if (!q->popped) n_queued++;
    if (q->admitted && !q->got_grant) n_no_grant++;
    if (q->terminal == T_OK) n_completed++;
    if (q->terminal == T_CANCEL) n_cancel++;
    if (have && minwin == 0) n_starved++;
  }
  printf("tally: refused=%d queued_never_admitted=%d admitted_no_grant=%d "
         "starved(0 tokens in a complete rolling 10s of active decode)=%d completed=%d cancelled=%d\n",
         n_refused, n_queued, n_no_grant, n_starved, n_completed, n_cancel);
  printf("JSON {\"scenario\":\"%s\",\"steps_prefill\":%" PRIu64 ",\"steps_mixed\":%" PRIu64
         ",\"steps_decode\":%" PRIu64 ",\"refusals_gate\":%" PRIu64 ",\"refusals_deadline\":%" PRIu64
         ",\"refused\":%d,\"queued\":%d,\"no_grant\":%d,\"starved\":%d,\"completed\":%d,"
         "\"cancelled\":%d,\"first_mixed_refused\":%d,\"fm_why\":%d,\"fm_minimum_ns\":%" PRId64
         ",\"fm_ema_decode_us\":%" PRIu64 ",\"fm_ema_prefill_us\":%" PRIu64 ",\"hit_cap\":%d}\n",
         name, S->steps_prefill, S->steps_mixed, S->steps_decode, S->refusals_gate,
         S->refusals_deadline, n_refused, n_queued, n_no_grant, n_starved, n_completed,
         n_cancel, S->fm_refused, S->fm_why, S->fm_minimum, S->fm_ema_decode_us,
         S->fm_ema_prefill_us, S->hit_cap);
}

/* ================= scenario construction ================= */
typedef struct {
  const char *name;
  int n; u64 input_len; u64 gen; u32 prefill_chunk;
  i64 D_ns, R_ns, P0_ns;
  u64 prior_decode_us, prior_prefill_us, prior_tok_x100;
  u64 k_tokens; int use_g;
  u64 step_us, max_chunk, solo_chunk;
  int mixed_enabled; u64 max_batch_seqs;
  int late_last; i64 late_ns;
  int cancel_idx; i64 cancel_ns;
  int reentry; i64 reentry_ns; u64 reentry_prefix;
  u64 step_cap;
} Scen;

static void build(Sim *S, const Scen *c){
  memset(S, 0, sizeof *S);
  S->njobs = c->n + (c->reentry ? 1 : 0);
  for (int j = 0; j < c->n; j++){
    Seq *q = &S->s[j];
    q->job = j; q->logical = j; q->seq_id = 0;
    q->arrival_ns = (c->late_last && j == c->n - 1) ? c->late_ns : 0;
    q->input_len = c->input_len; q->prefix_tokens = 0;
    q->max_tokens = c->gen; q->prefill_chunk = c->prefill_chunk;
    q->cohort = (u64)j;
    q->cancel_set = (c->cancel_idx == j); q->cancel_at_ns = c->cancel_ns;
    S->order[j] = j;
  }
  if (c->reentry){
    int j = c->n; Seq *q = &S->s[j];
    q->job = j; q->logical = c->cancel_idx; q->arrival_ns = c->reentry_ns;
    q->input_len = c->input_len; q->prefix_tokens = c->reentry_prefix;
    q->max_tokens = c->gen; q->prefill_chunk = c->prefill_chunk;
    q->cohort = (u64)c->cancel_idx;
    S->order[j] = j;
  }
  S->qhead = 0; S->next_seq_id = 1; S->next_step_id = 1; S->cursor = 1; S->now = 0;
  S->D_ns = c->D_ns; S->R_ns = c->R_ns; S->P0_ns = c->P0_ns; S->k_tokens = c->k_tokens;
  S->ema_decode_us = c->prior_decode_us; S->ema_prefill_us = c->prior_prefill_us;
  S->ema_tok_x100 = c->prior_tok_x100; S->use_g = c->use_g;
  S->prior_decode_us = c->prior_decode_us; S->prior_prefill_us = c->prior_prefill_us;
  S->prior_tok_x100 = c->prior_tok_x100;
  S->step_us = c->step_us; S->min_chunk = CHUNK_MIN; S->max_chunk = c->max_chunk;
  S->solo_chunk = c->solo_chunk; S->mixed_enabled = c->mixed_enabled;
  S->max_batch_seqs = c->max_batch_seqs; S->step_cap = c->step_cap;
}

/* ================= self test: anchors transcribed from H src/scheduler.rs ================= */
static int fails = 0;
static void chk(int ok, const char *what){
  printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
  if (!ok) fails++;
}
static i64 ms(int v){ return (i64)v * 1000000LL; }
static i64 us(int v){ return (i64)v * 1000LL; }

static void selftest(void){
  printf("self test: anchors transcribed from H src/scheduler.rs tests\n");
  {
    DW w; memset(&w, 0, sizeof w);
    i64 start = 1000000000LL;
    dw_record(&w, start, 2);
    dw_record(&w, start + ms(9900), 398);
    i64 now = start + ms(9940);
    chk(dw_slack(&w, now, ms(16), ms(24), 0) == ms(20), "slack(now,16ms,24ms,false)==20ms");
    chk(dw_slack(&w, now + 1, ms(16), ms(24), 0) == ms(20) - 1, "slack(now+1ns)==20ms-1ns");
    dw_record(&w, now, 1);
    chk(dw_slack(&w, now, ms(16), ms(24), 0) == ms(60), "after record(now,1) slack==60ms");
    dw_record(&w, now, UINT64_MAX);
    chk(dw_slack(&w, now, ms(16), ms(24), 0) == ms(250), "after record(now,MAX) slack==250ms");
    chk(dw_slack(&w, now + ms(251), ms(16), ms(24), 0) == 0, "slack(now+251ms)==0");
  }
  {
    i64 start = 0, now = ms(9975);
    DW slow, fast; memset(&slow, 0, sizeof slow); memset(&fast, 0, sizeof fast);
    dw_record(&slow, start, 1); dw_record(&slow, now, 399);
    dw_record(&fast, now, 400);
    MB b; b.decode = ms(10); b.row = us(250); b.step = ms(250); b.cap = 512;
    b.tok_x100 = 100; b.use_g = 0;
    DW *h2[2] = { &fast, &slow }; u64 rows = 0;
    chk(mb_grant(&b, h2, 2, now, ms(0),   0, 0, &rows, NULL) && rows == 50, "grant([fast,slow],age=0)==50");
    chk(mb_grant(&b, h2, 2, now, ms(225), 0, 0, &rows, NULL) && rows == 50, "grant(age=225ms)==50");
    chk(!mb_grant(&b, h2, 2, now, ms(236), 0, 0, &rows, NULL), "grant(age=236ms)==None");
    chk(!mb_grant(&b, h2, 2, now, ms(225), 0, 1, &rows, NULL), "grant(age=225ms,other=true)==None");
    DW *h8[8]; for (int i = 0; i < 8; i++) h8[i] = &fast;
    chk(mb_grant(&b, h8, 8, now, ms(0), 1, 0, &rows, NULL) && rows == 376, "grant([fast;8],reserve=true)==376");
    DW *hf[2] = { &fast, &fast };
    chk(mb_grant(&b, hf, 2, now, ms(0), 0, 0, &rows, NULL) && rows == 512, "grant([fast;2])==512");
    chk(!mb_grant(&b, h2, 0, now, ms(0), 0, 0, &rows, NULL), "grant([])==None");
  }
  {
    DW h; memset(&h, 0, sizeof h);
    i64 now = 5000000000LL;
    dw_begin_step(&h, 1); dw_record(&h, now, 400);
    dw_begin_step(&h, 2);
    chk(dw_slack(&h, now, ms(16), 0, 0) == ms(250), "begin_step(2) slack==250ms");
    dw_begin_step(&h, 4);
    chk(dw_slack(&h, now, ms(16), 0, 0) == ms(25), "begin_step(4) clears -> slack==25ms");
    MB b; b.decode = ms(10); b.row = us(250); b.step = ms(250); b.cap = UINT64_MAX;
    b.tok_x100 = 100; b.use_g = 0;
    DW *hh[2] = { &h, &h }; u64 rows = 0;
    MB z = b; z.row = 0;            chk(!mb_grant(&z, hh, 2, now, 0, 1, 0, &rows, NULL), "row=0 -> None");
    MB m = b; m.row = INT64_MAX;    chk(!mb_grant(&m, hh, 2, now, 0, 1, 0, &rows, NULL), "row=MAX -> None");
    MB d = b; d.decode = ms(44);    chk(!mb_grant(&d, hh, 2, now, 0, 1, 0, &rows, NULL), "decode=44ms -> None");
    MB dm = b; dm.decode = INT64_MAX; chk(!mb_grant(&dm, hh, 2, now, 0, 1, 0, &rows, NULL), "decode=MAX -> None");
    MB c0 = b; c0.cap = 0;          chk(!mb_grant(&c0, hh, 2, now, 0, 1, 0, &rows, NULL), "cap=0 -> None");
    chk(mb_grant(&b, hh, 2, now, 0, 1, 0, &rows, NULL) && rows == 50, "default budget -> 50");
  }
  {
    DW h; memset(&h, 0, sizeof h);
    MB b; b.decode = ms(70); b.row = us(1390); b.step = ms(120); b.cap = 512;
    b.tok_x100 = 100; b.use_g = 0;
    DW *hh[1] = { &h }; u64 rows = 0; int why = 0;
    int base = mb_grant(&b, hh, 1, 0, 0, 0, 0, &rows, &why);
    int base_why = why;
    chk(!base && base_why == 1, "shipped priors: gate refuses, why=floor*window");
    g_mut_no_floor = 1;
    int mutA = mb_grant(&b, hh, 1, 0, 0, 0, 0, &rows, &why);
    int mutA_why = why;
    g_mut_no_floor = 0;
    chk(!mutA && mutA_why == 3, "mutation A (no floor gate): still refuses, reason moves 1->3");
    g_mut_no_floor = 1; g_mut_no_slack = 1;
    int mutB = mb_grant(&b, hh, 1, 0, 0, 0, 0, &rows, &why);
    u64 mutB_rows = rows;
    g_mut_no_floor = 0; g_mut_no_slack = 0;
    chk(mutB == 1 && mutB_rows > 0, "mutation B (no floor gate, no slack/age limit): grants -> harness discriminates");
  }
  { /* G vs H: the only difference is the measured tokens-per-step term */
    DW w; memset(&w, 0, sizeof w);
    i64 now = 0;
    dw_record(&w, now, 400);            /* full, recent ring */
    MB h; h.decode = ms(70); h.row = us(1390); h.step = ms(250); h.cap = 512;
    h.tok_x100 = 100; h.use_g = 0;
    MB g = h; g.tok_x100 = 400; g.use_g = 1;   /* 4 committed tokens per decode step */
    DW *hh[1] = { &w }; u64 rh = 0, rg = 0; int wh = 0, wg = 0;
    int okh = mb_grant(&h, hh, 1, now, 0, 0, 0, &rh, &wh);
    int okg = mb_grant(&g, hh, 1, now, 0, 0, 0, &rg, &wg);
    chk(!okh && wh == 1, "H gate at 1 token/step refuses (floor*window)");
    chk(okg && rg > 0, "G gate at 4 tokens/step grants the same budget");
    printf("    H rows=%" PRIu64 " (refused, why=%d) | G rows=%" PRIu64 " (granted)\n", rh, wh, rg);
  }
  printf("self test: %d failure(s)\n", fails);
}

/* ================= scenarios ================= */
static const Scen SC[] = {
  { "S1-fresh-8x409600", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 70400, 1390, 100, 1, 0, 120000, 512, 4096, 1, 64,
    0, 0, -1, 0, 0, 0, 0, 2000000 },
  { "S2-warm-8x409600", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 100, 1, 0, 120000, 512, 4096, 1, 64,
    0, 0, -1, 0, 0, 0, 0, 2000000 },
  { "S3-slowjoin-during-mixed", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 100, 1, 0, 120000, 512, 4096, 1, 64,
    1, 200000000000LL, -1, 0, 0, 0, 0, 2000000 },
  { "S4-slowjoin-during-pure-decode", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 100, 1, 0, 120000, 512, 4096, 1, 64,
    1, 300000000000LL, -1, 0, 0, 0, 0, 2000000 },
  { "S5-cancel-midprefill-reentry-cold", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 100, 1, 0, 120000, 512, 4096, 1, 64,
    1, 200000000000LL, 7, 201000000000LL, 1, 210000000000LL, 0, 2000000 },
  { "S6-cancel-midprefill-reentry-parked", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 100, 1, 0, 120000, 512, 4096, 1, 64,
    1, 200000000000LL, 7, 201000000000LL, 1, 210000000000LL, 409472, 2000000 },
  { "S7-impossible-reserve", 2, 409600, 100000, 512,
    5000000LL, 700000LL, 0, 5000, 700, 100, 1, 0, 250000, 512, 4096, 1, 64,
    1, 300000000000LL, -1, 0, 0, 0, 0, 2000000 },
  { "S8-reserve-feasible-control", 2, 409600, 100000, 512,
    5000000LL, 700000LL, 0, 5000, 700, 100, 1, 0, 120000, 512, 4096, 1, 64,
    1, 300000000000LL, -1, 0, 0, 0, 0, 2000000 },
  { "S9-G-adaptive-k4", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 400, 4, 1, 120000, 512, 4096, 1, 64,
    0, 0, -1, 0, 0, 0, 0, 2000000 },
  { "S10-H-fixed-k4", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 400, 4, 0, 120000, 512, 4096, 1, 64,
    0, 0, -1, 0, 0, 0, 0, 2000000 },
  { "S11-mutation-A-no-floor-gate", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 70400, 1390, 100, 1, 0, 120000, 512, 4096, 1, 64,
    0, 0, -1, 0, 0, 0, 0, 2000000 },
  { "S12-mutation-B-no-floor-no-slack", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 70400, 1390, 100, 1, 0, 120000, 512, 4096, 1, 64,
    0, 0, -1, 0, 0, 0, 0, 2000000 },
  { "S13-capacity-queue", 8, 409600, 100000, 512,
    10000000LL, 250000LL, 0, 10000, 250, 100, 1, 0, 120000, 512, 4096, 1, 1,
    0, 0, -1, 0, 0, 0, 0, 150 },
};

int main(int argc, char **argv){
  const char *only = NULL;
  for (int i = 1; i < argc; i++){
    if (!strcmp(argv[i], "--selftest")) { selftest(); return fails ? 1 : 0; }
    if (!strcmp(argv[i], "--scenario") && i + 1 < argc) only = argv[++i];
  }
  int n = (int)(sizeof SC / sizeof SC[0]);
  for (int i = 0; i < n; i++){
    if (only && strcmp(only, SC[i].name)) continue;
    g_mut_no_floor = (strcmp(SC[i].name, "S11-mutation-A-no-floor-gate") == 0);
    g_mut_no_slack = (strcmp(SC[i].name, "S12-mutation-B-no-floor-no-slack") == 0);
    if (g_mut_no_slack) g_mut_no_floor = 1;
    Sim *S = calloc(1, sizeof *S);
    build(S, &SC[i]);
    sim_run(S);
    report(S, SC[i].name);
    g_mut_no_floor = 0; g_mut_no_slack = 0;
    for (int j = 0; j < S->njobs; j++) free(S->s[j].ct);
    free(S);
  }
  return 0;
}
