"""ma13_vprim -- V primitives transcribed from source, host only.

Every function here is a line-for-line transcription of reference-v8/kernels
(read-only). Nothing from V is executed. Line citations are to
  V = review/reference-v8/kernels
C++ `double` is Python float; `uint64_t` is masked to 64 bits. Summation order
is preserved exactly, because the sampled tape depends on it.
"""
import math

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1

# ---------------------------------------------------------------- constants
# Real V values, kept for the byte/count formulas that must not be scaled.
KVOCAB = 129280            # runtime_internal.hpp:37
KWINDOW = 128              # runtime_internal.hpp:56
KSPEC_BATCH_ROWS = 576     # runtime_internal.hpp:110
KSPEC_MAX_DRAFTS = 512     # runtime_internal.hpp:123
KSPEC_MAX_ROWS = 513       # runtime_internal.hpp:124
KMAX_DRAFT_BLOCK = 8       # runtime_internal.hpp:102
KSPEC_SLOTS = 256          # runtime_internal.hpp:190 (HM_STEP_MAX_SLOTS)
KHEAD_CHUNK_ROWS = 256     # runtime_internal.hpp:269
HWINDOW_BYTES = 528        # runtime_ops.hip:1223 packed row stride (512 + 16 scale bytes)


def mix64_forward(x):
    """forward.cpp:496-502. Note the pre-add: this is NOT spec.cpp's mix64."""
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def mix64_spec(x):
    """spec.cpp:12-19. No pre-add. A different function with the same name."""
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & M64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & M64
    x ^= x >> 31
    return x


class Rng:
    """math.cpp:191-199, ctor runtime_internal.hpp:375-381 (seed==0 fallback)."""

    def __init__(self, seed):
        self.state = seed & M64
        if self.state == 0:
            self.state = 0x9E3779B97F4A7C15

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & M64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def uniform01(self):
        return float(self.next() >> 11) * 2.0 ** -53


# ------------------------------------------------------------------- keys
def filtered_rng(seed, step, sequence, position):
    """forward.cpp:503-506. Used by sample_row's filtered branch."""
    return Rng(mix64_forward(mix64_forward(seed ^ step) ^ ((sequence << 32) & M64) ^ position))


def row_key_sample_row(seed, step_id, seq_id, emit_index):
    """forward.cpp:554-555. The one-hot / plain-decode / prefill domain."""
    return mix64_forward(seed ^ ((step_id * 0x9E3779B97F4A7C15) & M64)
                       ^ ((seq_id << 32) & M64) ^ emit_index)


def row_key_lossless_q(seed, step_id, seq_id, emit_plus_r):
    """forward.cpp:3139-3141 (dense) and forward.cpp:2493 (sharded). The q domain.
    It carries the extra 0xD1B54A32D192ED03 separator that sample_row does not."""
    return mix64_forward(seed ^ ((step_id * 0x9E3779B97F4A7C15) & M64)
                        ^ ((seq_id << 32) & M64) ^ (emit_plus_r & M64)
                        ^ 0xD1B54A32D192ED03)


# --------------------------------------------------------------- samplers
def _cmp_key(c):
    return (-c[0], c[2])


def sample_logits(logits, temperature, top_k, top_p, rng):
    """math.cpp:205-333. Returns (token, tie_token)."""
    n = len(logits)
    if n <= 0:
        return 0, 0
    if not (temperature > 0.0):
        best, bv = 0, logits[0]
        for i in range(1, n):
            if logits[i] > bv:
                bv, best = logits[i], i
        return best, best
    inv_t = 1.0 / max(temperature, 1e-5)
    maxv = logits[0] * inv_t
    for i in range(1, n):
        v = logits[i] * inv_t
        if v > maxv:
            maxv = v
    keep = n
    if top_k > 0 and top_k < keep:
        keep = top_k
    if keep < 1:
        keep = 1
    use_top_p = (top_p > 0.0 and top_p < 1.0)
    hot = []
    sum_all = 0.0
    hot_cut = maxv - 18.0
    for i in range(n):
        kv = logits[i] * inv_t
        w = math.exp(kv - maxv)
        sum_all += w
        if kv >= hot_cut:
            hot.append((kv, w, i))
    exact_hot = False
    if len(hot) >= keep and not use_top_p:
        hot.sort(key=_cmp_key)
        hot = hot[:keep]
        exact_hot = True
    elif use_top_p and hot and (keep == n or len(hot) >= keep):
        hot.sort(key=_cmp_key)
        lim = min(len(hot), keep)
        total_for_p = sum_all
        if keep < n:
            total_for_p = 0.0
            for i in range(lim):
                total_for_p += hot[i][1]
        cum, need, kp = 0.0, top_p * total_for_p, -1
        for i in range(lim):
            cum += hot[i][1]
            if cum >= need:
                kp = i + 1
                break
        if kp >= 1:
            hot = hot[:kp]
            exact_hot = True
    if exact_hot:
        s = 0.0
        for c in hot:
            s += c[1]
        if not (s > 0.0):
            return hot[0][2], hot[0][2]
        u = rng.uniform01() * s
        acc = 0.0
        for c in hot:
            acc += c[1]
            if u < acc:
                return c[2], c[2]
        return hot[-1][2], hot[-1][2]
    order = list(range(n))
    order.sort(key=lambda i: (-(logits[i] * inv_t), i))
    if use_top_p:
        e = [math.exp(logits[order[i]] * inv_t - maxv) for i in range(keep)]
        s = 0.0
        for x in e:
            s += x
        cum, need, kp = 0.0, top_p * s, keep
        for i in range(keep):
            cum += e[i]
            if cum >= need:
                kp = i + 1
                break
        if kp < 1:
            kp = 1
        keep = kp
    probs = [math.exp(logits[order[i]] * inv_t - maxv) for i in range(keep)]
    s = 0.0
    for x in probs:
        s += x
    u = rng.uniform01() * s
    acc = 0.0
    for i in range(keep):
        acc += probs[i]
        if u < acc:
            return order[i], order[i]
    return order[keep - 1], order[keep - 1]


def build_distribution(logits, temperature, top_k, top_p):
    """math.cpp:428-670, restricted to the branches this prototype exercises:
    greedy, and filtered with top_k and top_p == 1.0 (keep < n, no top_p)."""
    n = len(logits)
    probs = [0.0] * max(n, 0)
    if n <= 0:
        return probs
    if not (temperature > 0.0):
        best, bv = 0, logits[0]
        for i in range(1, n):
            if logits[i] > bv:
                bv, best = logits[i], i
        probs[best] = 1.0
        return probs
    inv_t = 1.0 / max(temperature, 1e-5)
    maxv = logits[0] * inv_t
    for i in range(1, n):
        v = logits[i] * inv_t
        if v > maxv:
            maxv = v
    keep = n
    if top_k > 0 and top_k < keep:
        keep = top_k
    if keep < 1:
        keep = 1
    use_top_p = (top_p > 0.0 and top_p < 1.0)
    if use_top_p:
        raise NotImplementedError("top_p branch not exercised by this prototype")
    if keep == n:
        for i in range(n):
            probs[i] = math.exp(logits[i] * inv_t - maxv)
        s = 0.0
        for i in range(n):
            s += probs[i]
        if not (s > 0.0):
            best = 0
            for i in range(1, n):
                if logits[i] * inv_t > logits[best] * inv_t:
                    best = i
            return [1.0 if i == best else 0.0 for i in range(n)]
        inv = 1.0 / s
        for i in range(n):
            probs[i] *= inv
        return probs
    hot_cut = maxv - 18.0
    hot = []
    for i in range(n):
        kv = logits[i] * inv_t
        if kv >= hot_cut:
            hot.append((kv, 0.0, i))
    if len(hot) >= keep:
        hot.sort(key=_cmp_key)
        hot = [(k, math.exp(k - maxv), i) for (k, _, i) in hot[:keep]]
        s = 0.0
        for c in hot:
            s += c[1]
        if not (s > 0.0):
            return [1.0 if i == hot[0][2] else 0.0 for i in range(n)]
        inv = 1.0 / s
        for c in hot:
            probs[c[2]] = c[1] * inv
        return probs
    order = list(range(n))
    order.sort(key=lambda i: (-(logits[i] * inv_t), i))
    w = [math.exp(logits[order[i]] * inv_t - maxv) for i in range(keep)]
    s = 0.0
    for x in w:
        s += x
    if not (s > 0.0):
        return [1.0 if i == order[0] else 0.0 for i in range(n)]
    inv = 1.0 / s
    for i in range(keep):
        probs[order[i]] = w[i] * inv
    return probs


def sample_distribution(probs, rng):
    """math.cpp:674-687."""
    total = 0.0
    for p in probs:
        total += p
    if not (total > 0.0):
        return 0
    u = rng.uniform01() * total
    acc, last = 0.0, 0
    for i, p in enumerate(probs):
        if p > 0.0:
            last = i
        acc += p
        if u < acc:
            return i
    return last


# ------------------------------------------------------------ plan helpers
def spec_verify_plan(pending_draft_count, start_pos, emitted, max_tokens,
                     spec_max_drafts=KSPEC_MAX_DRAFTS, spec_max_rows=KSPEC_MAX_ROWS,
                     context_max=1 << 20):
    """spec.cpp:200-217. Returns (rows, drafts)."""
    K = min(pending_draft_count, spec_max_drafts)
    out_rem = spec_max_rows if max_tokens == 0 else (max_tokens - emitted if emitted < max_tokens else 0)
    ctx_rem = context_max - start_pos if start_pos < context_max else 0
    V = min(K + 1, spec_max_rows, ctx_rem, out_rem)
    return V, (V - 1 if V > 0 else 0)


def spec_valid_rows(rows, emitted):
    """runtime_internal.hpp:1671-1676. Note the floor of 1."""
    v = emitted
    if v == 0:
        v = 1
    if v > rows:
        v = rows
    return v


def greedy_commit_count(target, drafts, rows, remaining, eos):
    """runtime_internal.hpp:1664-1670."""
    limit = min(rows, remaining)
    for r in range(limit):
        if (eos and target[r] == eos) or (r + 1 < rows and target[r] != drafts[r]):
            return r + 1
    return limit


def verify_one_hot(drafts, remaining, eos, sample):
    """runtime_internal.hpp:1636-1649. sample(i) -> token."""
    out = []
    for i in range(0, min(len(drafts) + 1, remaining)):
        token = sample(i)
        out.append(token)
        if i == len(drafts) or token != drafts[i] or (eos and token == eos):
            break
    return out


def journal_restore_count(rejected, window=KWINDOW):
    """runtime_internal.hpp:1697-1700."""
    return rejected if rejected < window else window


class SpecPages:
    """runtime_internal.hpp:1712-1727. `span` is V's `rows` argument."""

    def __init__(self, pages, pos, span, page_tokens=KWINDOW):
        self.start = pos
        self.last = (pos + span - 1) // page_tokens
        self.page_tokens = page_tokens
        self.original = [pages[p] for p in range(pos // page_tokens, self.last + 1)]
        self._first = pos // page_tokens

    def rollback(self, pages, keep, release):
        """release(page) frees a physical page. Returns True if anything changed."""
        changed = False
        first_free = (self.start + keep - 1) // self.page_tokens + 1
        for p in range(first_free, self.last + 1):
            orig = self.original[p - self._first]
            if orig != UINT32_MAX or pages[p] == UINT32_MAX:
                continue
            release(pages[p])
            pages[p] = UINT32_MAX
            changed = True
        return changed


UINT32_MAX = (1 << 32) - 1


def eng_hist_step(hist, comp):
    """math.cpp:693-697."""
    hist[2] = hist[1]
    hist[1] = hist[0]
    hist[0] = comp


def eng_hist_rollback(hist, snap, tokens, valid, token_map):
    """math.cpp:699-707."""
    for i in range(3):
        hist[i] = snap[i]
    for r in range(len(tokens)):
        eng_hist_step(hist, token_map[tokens[r]] if valid[r] else -1)