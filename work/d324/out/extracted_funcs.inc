static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }

bool PrefixRequest::valid() const {
    if (id > kNoPrefix || target > HM_CONTEXT_MAX || target%kWindow) return false;
    unsigned prev = 0;
    for (auto cut : cuts) {
        if (!cut) { prev = target; continue; }
        if (cut%kWindow || cut <= prev || cut >= target) return false;
        prev = cut;
    }
    return true;
}

bool chain_page(PrefixDigest &digest, const uint32_t *tokens) {
    std::array<uint8_t, SHA256_DIGEST_LENGTH + kWindow*sizeof(uint32_t)> block;
    std::memcpy(block.data(), digest.data(), digest.size());
    std::memcpy(block.data()+digest.size(), tokens, kWindow*sizeof(uint32_t));
    return SHA256(block.data(), block.size(), digest.data()) != nullptr;
}

uint32_t reserve_prefix(Engine &e, const SeqState &s) {
    for (auto &cp : e.prefixes) {
        if (!cp.pages.empty() && cp.key == s.prefix && cp.token_end == s.history.end) {
            cp.used = ++e.prefix_clock;
            return kNoPrefix;
        }
    }
    auto id = reclaim(e, true);
    if (id < kNoPrefix) {
        const uint32_t token_end = s.history.end;
        uint32_t first = std::max(s.history.begin, token_end - std::min(32768u, token_end));
        std::vector<uint32_t> tail;
        tail.reserve(token_end - first);
        for (; first < token_end; ++first) tail.push_back(s.history.at(first));
        auto &cp = e.prefixes[id];
        scrub_host_vec(cp.tail, false);
        cp.tail = std::move(tail);
        cp.key = s.prefix;
        cp.key.scope.open = nullptr;
        cp.token_end = token_end;
        cp.hist_lo = cp.hist_hi = cp.hist_owner = 0;
        cp.hist_end = 0;
        cp.hist_valid = 0;
        if (e.spec_telemetry.synthetic_decisions_enabled() &&
            s.history.chain_state == 1 && s.history.end == token_end &&
            s.history.chain_owner == s.prefix.scope.persistent()) {
            cp.hist_lo = s.history.chain_lo;
            cp.hist_hi = s.history.chain_hi;
            cp.hist_owner = s.history.chain_owner;
            cp.hist_end = token_end;
            cp.hist_valid = 1;
        }
        std::copy_n(s.eng_hist, 3, cp.eng_hist);
        e.plan.pin(id);
    }
    return id;
}

void pin_prefix(Engine &e, const SeqState &s, uint32_t id) {
    auto &cp = e.prefixes[id];
    cp.pages.assign(s.pages.begin(), s.pages.begin()+cp.token_end/kWindow);
    for (auto page : cp.pages) ++e.kv_page_refcount.at(page);
    cp.used = ++e.prefix_clock;
}

void TokenHistory::grow(uint32_t slot, bool index) {
    // Reserve once and double the initialized pages when full. The hash
    // table needs all buckets immediately. Prefix pages stay contiguous.
    static_assert(std::has_single_bit(capacity) && capacity % kWindow == 0);
    if (tokens.empty()) {
        tokens.reserve(capacity);
        if (index) {
            previous.reserve(capacity);
            latest.resize(capacity);
        }
    }
    const auto size = std::bit_ceil(std::max<unsigned>(kWindow, slot + 1));
    tokens.resize(size);
    if (!latest.empty()) previous.resize(size);
}

void TokenHistory::append(uint32_t token, bool index, bool capture_chain) {
    const uint32_t pos = end, slot = pos % capacity;
    if (slot >= tokens.size()) grow(slot, index);
    tokens[slot] = token;
    if (capture_chain) {
        if (chain_state == 1) {
            dec_cap::chain_step(chain_lo, chain_hi, token, pos);
        } else if (chain_state == 0 && pos == 0 && begin == 0) {
            chain_lo = chain_hi = 0;
            dec_cap::chain_step(chain_lo, chain_hi, token, pos);
            chain_state = 1;
        } else {
            // Never hash only the visible tail as if it were the whole history.
            chain_lo = chain_hi = 0;
            chain_state = 2;
        }
    }
    ++end;
    if (view_owner && view_owner->prefix_view_active &&
        end > view_owner->prefix_view_until)
        view_owner->consume_prefix_view();
    if (previous.empty()) return;
    // Roll the four-token polynomial modulo 2^64, dropping the oldest term.
    constexpr uint64_t p = 131071;
    key = key * p + token;
    if (pos - begin >= 4) key -= at(pos - 4) * (p * p * p * p);
    if (pos - begin < 3) return;
    uint32_t &head = latest[mix64(key) % capacity];
    previous[slot] = head;
    head = end;
}

void split32_extents(int dim, int out[3]) {
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}

hm_engine_status_t inline_pick_batch(Engine &e, const float *scores, const uint32_t *tokens,
                                     uint32_t count, uint32_t *chosen,
                                     dec_cap::PickTrace *trace) {
    if (!count) return HM_ENGINE_OK;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    const unsigned me = e.cfg.rank;
    if (me >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    int sizes[3];
    split32_extents(kVocab,sizes);
    const unsigned offsets[] = {0u,unsigned(sizes[0]),unsigned(sizes[0]+sizes[1])};
    const auto *links = e.fabric.peer_link;
    int a = links[(me+1)%3], b = links[(me+2)%3];
    if (a == b || unsigned(a) >= HM_RDMA_LINKS || unsigned(b) >= HM_RDMA_LINKS)
        return HM_ENGINE_E_PROTOCOL;
    hm_rdma_inline_exchange_t ex{};
    for (uint32_t off = 0; off < count;) {
        const uint32_t n = std::min(kInlinePicks, count - off);
        ex.length = n*kPickBytes;
        for (unsigned i = 0; i < n; ++i) {
            unsigned local = tokens[off+i]-offsets[me];
            if (local >= unsigned(sizes[me]) || !std::isfinite(scores[off+i]))
                return HM_ENGINE_E_PROTOCOL;
            auto *dst = ex.local+i*kPickBytes;
            std::memcpy(dst,scores+off+i,sizeof(float));
            dst[4] = local;
            dst[5] = local>>8;
        }
        auto st = exchange_inline(e, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t i = 0; i < n; ++i) {
            float best = scores[off + i];
            uint32_t winner = tokens[off + i];
            unsigned best_rank = me;
            dec_cap::PickTrace *tr = trace ? &trace[off + i] : nullptr;
            if (tr) {
                *tr = dec_cap::PickTrace{};
                for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) tr->tok[r] = UINT32_MAX;
                tr->tok[me] = winner;
                std::memcpy(&tr->score_bits[me], &best, sizeof(float));
                tr->ranks_present = uint8_t(1u << me);
            }
            for (unsigned rank = 0; rank < HM_RDMA_WORLD_SIZE; ++rank) {
                if (rank == me) continue;
                auto *src = ex.peer[links[rank]]+i*kPickBytes;
                float score;
                std::memcpy(&score,src,sizeof(float));
                unsigned local = src[4] | unsigned(src[5])<<8;
                if (local >= unsigned(sizes[rank]) || !std::isfinite(score))
                    return HM_ENGINE_E_PROTOCOL;
                unsigned token = offsets[rank]+local;
                if (tr) {
                    tr->tok[rank] = token;
                    std::memcpy(&tr->score_bits[rank], &score, sizeof(float));
                    tr->ranks_present |= uint8_t(1u << rank);
                }
                if (score > best || (score == best && token < winner)) {
                    best = score;
                    winner = token;
                    best_rank = rank;
                }
            }
            if (tr) {
                tr->winner = winner;
                tr->winner_rank = uint8_t(best_rank);
            }
            chosen[off + i] = winner;
        }
        off += n;
    }
    return HM_ENGINE_OK;
}

void TokenSink::emit(SeqState &s, unsigned slot, uint32_t token) {
    const bool eos = s.sp.eos_token_id && token == s.sp.eos_token_id;
    const bool rank0 = !engine.cfg.rank;
    // One pointer test decides whether any census work happens at all. The
    // refusal latch below is engine state and always runs.
    const bool timed = engine.spec_telemetry.enabled();
    if (rank0 && callback) {
        if (status == HM_ENGINE_OK) {
            const auto &plan = engine.plan;
            const bool known = slot < plan.slots.size() && plan.slots[slot].seq_id == s.seq_id;
            const bool prefill = known && plan.slots[slot].kind == 1;
            std::string text;
            if (!eos && !engine.omit_text) tokenizer_text(engine,s,token,&text);
            hm_token_event_t event{};
            event.seq_id = s.seq_id;
            event.slot_index = known ? slot : UINT32_MAX;
            event.token_id = token;
            event.index = s.emitted;
            event.flags = (s.emitted ? 0u : 1u) | (eos ? 2u : 0u) | (prefill ? 8u : 0u);
            event.step_id = plan.step_id;
            event.text = text.empty() ? nullptr : reinterpret_cast<const uint8_t *>(text.data());
            event.text_len = uint32_t(text.size());
            // Only the client callback call is timed, and only while telemetry is
            // enabled: a disabled engine pays one pointer test, not two clocks.
            const uint64_t t0 = timed ? engine.spec_telemetry.now_ns() : 0u;
            bool refused = false;
            try {
                refused = callback(context,&event) != 0;
            } catch (...) {
                // The callback ran and did not return. Its wall time up to the
                // throw is known; what it did with the token is not knowable, so
                // it is counted as unknown and never as a delivery outcome.
                if (timed) {
                    callback_ns += spec_telem::delta_ns(t0, engine.spec_telemetry.now_ns());
                    if (stream) ++stream->unknown;
                }
                throw;
            }
            if (timed)
                callback_ns += spec_telem::delta_ns(t0, engine.spec_telemetry.now_ns());
            // The refusal latch is engine state and always runs. The census is
            // telemetry: a disabled engine pays one pointer test, not four
            // counter updates per committed token.
            if (refused) {
                status = HM_ENGINE_E_PROTOCOL;
                if (timed) {
                    ++delivered_refused;
                    if (stream) ++stream->refused;
                }
            } else {
                if (timed) {
                    ++delivered_accepted;
                    if (stream) ++stream->accepted;
                }
            }
        } else {
            // A latched refusal suppresses this callback. The token is still
            // committed by the model and the engine status is unchanged.
            if (timed) {
                ++delivered_suppressed;
                if (stream) ++stream->suppressed;
            }
        }
    } else {
        if (timed) {
            ++delivered_unattempted;
            if (stream) ++stream->unattempted;
        }
    }
    ++s.emitted;
    s.history.append(token, engine.suffix_limit != 0,
                     engine.spec_telemetry.synthetic_decisions_enabled());
    // Counted after the append: a token whose callback threw never got here.
    if (timed && stream) ++stream->committed;
    if (eos) s.finished = true;
}

static dec_cap::DecisionRecord build_decision(Engine &e, SeqState &s, const StepPlan &plan,
                                              const SlotMeta &sm, unsigned plan_slot, uint32_t row,
                                              uint32_t token, uint8_t in_run,
                                              const dec_cap::SampleTrace *smp = nullptr) {
    dec_cap::DecisionRecord d{};
    const RowPlan &rp = plan.rows[row];
    const uint32_t prefill = sm.kind == 1 ? 1u : 0u;
    d.run = e.spec_telemetry.run_id_public();
    d.step_id = plan.step_id;
    d.step_seq = e.spec_telemetry.step_seq_public();
    d.rank = e.cfg.rank;
    d.seq_id = s.seq_id;
    d.slot = plan_slot;
    d.engine_slot = s.slot >= 0 ? uint32_t(s.slot) : UINT32_MAX;
    d.alloc_gen = s.alloc_gen;
    d.emitted = s.emitted;
    d.emitted_in_run = in_run;
    d.prior_len = s.history.end;
    d.prior_lo = s.history.chain_lo;
    d.prior_hi = s.history.chain_hi;
    d.abs_pos = rp.abs_pos;
    d.in_token = rp.token_id;
    d.kind = rp.kind;
    d.row_flags = rp.flags;
    d.mask = rp.kind == 0 ? 1u : 0u;
    d.row_index = row;
    d.rows = uint32_t(plan.rows.size());
    d.slot_index = rp.slot_index;
    d.nslots = uint32_t(plan.slots.size());
    d.token_offset = sm.pos; // slot start pos (informational)
    d.token_count = sm.token_count;
    d.plan_flags = (plan.spec_verify ? 1u : 0u) | (plan.spec_replay ? 2u : 0u) |
                   (spec_greedy(s.sp) ? 4u : 0u) | (plan.slots.size() > 1 ? 8u : 0u);
    d.spec_cell = prefill | (sm.draft_source ? 16u : 0u);
    const uint32_t page_last = rp.abs_pos / uint32_t(kWindow);
    const uint32_t pages_used = std::min<uint32_t>(page_last + 1u, uint32_t(s.pages.size()));
    d.pages_used = pages_used;
    d.page_last = page_last;
    dec_cap::fold_pages(d.pages_lo, d.pages_hi, s.pages.data(), pages_used);
    d.prefix_scope = s.prefix.scope;
    d.prefix_target = sm.prefix.target;
    d.prefix_id = sm.prefix.id;
    d.prefix_start = s.prefix_start;
    d.prefix_end = s.prefix_end;
    std::copy_n(s.cuts.begin(), dec_cap::kCuts, d.prefix_cuts);
    std::memcpy(&d.prefix_digest_lo, s.prefix.digest.data(), 8);
    std::memcpy(&d.prefix_digest_hi, s.prefix.digest.data() + 8, 8);
    d.temp_bits = dec_cap::fbits(s.sp.temperature);
    d.top_p_bits = dec_cap::fbits(s.sp.top_p);
    d.top_k = s.sp.top_k;
    d.max_tokens = s.sp.max_tokens;
    d.eos_id = s.sp.eos_token_id;
    d.sp_flags = s.sp.flags;
    d.seed = s.sp.seed;
    d.draft_source = sm.draft_source;
    d.external_source = s.external_source;
    if (row < e.dec_picks.size()) d.pick = e.dec_picks[row];
    else {
        // Missing pick is explicit absence, not invented rank-0 evidence.
        for (auto &t : d.pick.tok) t = UINT32_MAX;
        d.pick.winner = UINT32_MAX;
    }
    d.out_token = token;
    d.event_flags = (s.emitted ? 0u : 1u) | ((s.sp.eos_token_id && token == s.sp.eos_token_id) ? 2u : 0u) |
                    (prefill ? 8u : 0u);
    d.eos_hit = (s.sp.eos_token_id && token == s.sp.eos_token_id) ? 1u : 0u;
    d.tier = 1u;
    if (smp) d.smp = *smp;
    d.smp.chosen_row = row;
    d.smp.sampled = token;
    d.smp.relation = dec_cap::pick_relation(d.pick, token);
    return d;
}

hm_engine_status_t greedy_verify_picks(Engine &e, const StepPlan &plan, uint32_t remaining,
                                       uint32_t eos) {
    const uint32_t rows = uint32_t(plan.rows.size());
    const uint32_t limit = std::min(rows, remaining);
    auto &out = e.emitted_buf;
    out.resize(limit);
    for (uint32_t off = 0; off < limit; off += kInlinePicks) {
        const uint32_t n = std::min(kInlinePicks, limit - off);
        float scores[kInlinePicks];
        std::memcpy(scores, e.arg_host_buf + rows + off, n * sizeof(float));
        dec_cap::PickTrace *tr = e.spec_telemetry.synthetic_decisions_enabled() &&
                                         off + n <= e.dec_picks.size()
                                     ? e.dec_picks.data() + off : nullptr;
        auto st = inline_pick_batch(e, scores, e.arg_host_buf + off, n, out.data() + off, tr);
        if (st != HM_ENGINE_OK) return st;
        // A mismatch emits the target token. Never exchange the next batch after rejection.
        for (uint32_t r = off; r < off + n; ++r) {
            if ((r + 1 < rows && out[r] != plan.spec_drafts[r]) || (eos && out[r] == eos)) {
                out.resize(r + 1);
                return HM_ENGINE_OK;
            }
        }
    }
    return HM_ENGINE_OK;
}

SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                size_t q_probs_size, uint32_t rows, uint32_t q_sharded_count,
                                uint32_t q_sparse_count) {
    if (spec_greedy(sp)) return SpecVerifyMode::Greedy;
    /* The last row (V - 1) samples a pure target bonus token; only the V - 1
     * draft rows consume proposal distributions. */
    if (rows <= 1) return SpecVerifyMode::Lossless;
    if (pending_deterministic) return SpecVerifyMode::OneHot;
    if (q_sharded_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_sparse_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_probs_size < size_t(rows - 1) * kVocab) return SpecVerifyMode::Missing;
    return SpecVerifyMode::Lossless;
}

template<class Sample>
hm_engine_status_t verify_one_hot(std::span<const uint32_t> drafts, unsigned remaining,
                                  unsigned eos, std::vector<uint32_t> &out, Sample sample) {
    out.clear();
    for (unsigned i = 0; i <= drafts.size() && i < remaining; ++i) {
        uint32_t token;
        auto status = sample(i,&token);
        if (status != HM_ENGINE_OK) return status;
        out.push_back(token);
        if (i == drafts.size() || token != drafts[i] || (eos && token == eos)) break;
    }
    return HM_ENGINE_OK;
}

uint64_t Rng::next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double Rng::uniform01() {
    return double(next() >> 11) * 0x1.0p-53;
}

uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng) {
    double total = 0.0;
    for (double p : probs) total += p;
    if (!(total > 0.0)) return 0;
    double u = rng.uniform01() * total;
    double acc = 0.0;
    uint32_t last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) last = uint32_t(i);
        acc += probs[i];
        if (u < acc) return uint32_t(i);
    }
    return last;
}

void share_prefix(Engine &e, SeqState &s, uint32_t id) {
    auto &cp = e.prefixes[id];
    s.history.reset_ring();
    s.history.begin = s.history.end = cp.token_end-uint32_t(cp.tail.size());
    for (auto token : cp.tail) s.history.append(token, e.suffix_limit != 0, false);
    if (e.spec_telemetry.synthetic_decisions_enabled()) {
        s.history.chain_lo = cp.hist_lo;
        s.history.chain_hi = cp.hist_hi;
        s.history.chain_owner = cp.hist_owner;
        s.history.chain_state = cp.hist_valid ? 1 : 2;
    }
    s.processed = cp.token_end;
    s.prefix = cp.key;
    s.prefix.scope.close();
    std::copy_n(cp.eng_hist, 3, s.eng_hist);
    std::copy(cp.pages.begin(), cp.pages.end(), s.pages.begin());
    for (auto page : cp.pages) ++e.kv_page_refcount.at(page);
    cp.used = ++e.prefix_clock;
}

hm_engine_status_t restore_prefix(Engine &e, SeqState &s, const SlotMeta &slot) {
    const auto &request = slot.prefix;
    const bool synthetic = e.spec_telemetry.synthetic_decisions_enabled();
    s.consume_prefix_view();
    s.prefix.scope.bind(request.scope);
    s.prefix.digest.fill(0);
    s.cuts = request.cuts;
    s.prefix_end = request.target > slot.pos ? request.target : 0;
    const auto id = request.id;
    s.prefix_start = id != kNoPrefix ? slot.pos : 0;
    if (id == kNoPrefix) {
        if (slot.pos != 0) return HM_ENGINE_E_PROTOCOL;
        if (synthetic) {
            s.history.chain_lo = s.history.chain_hi = 0;
            s.history.chain_owner = request.scope;
            s.history.chain_state = (s.history.end || s.history.begin) ? 2u : 0u;
        }
        s.open_prefix_view(slot.pos, slot.token_count, request.target);
        return HM_ENGINE_OK;
    }
    if (id >= kPrefixSlots || !(e.plan.pinned(id)) || s.processed ||
        !slot.pos || slot.pos > request.target) return HM_ENGINE_E_PROTOCOL;
    if (synthetic && (s.history.end || s.history.begin)) return HM_ENGINE_E_PROTOCOL;
    const auto &cp = e.prefixes[id];
    if (cp.key.scope.persistent() != request.scope || cp.pages.size()*kWindow != slot.pos ||
        cp.token_end != slot.pos) return HM_ENGINE_E_PROTOCOL;
    if (synthetic &&
        (!cp.hist_valid || cp.hist_owner != request.scope || cp.hist_end != cp.token_end))
        return HM_ENGINE_E_PROTOCOL;
    share_prefix(e, s, id);
    s.open_prefix_view(slot.pos, slot.token_count, request.target);
    const auto *src = e.prefix_data(id);
    auto stream = static_cast<hipStream_t>(e.stream);
    auto copy = [&](void *dst, size_t offset, size_t bytes) {
        return hipMemcpyAsync(dst, src+offset, bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess;
    };
    if (hipMemcpyAsync(e.page_table_dev + size_t(s.slot)*kPageTableStride, s.pages.data(),
                       cp.pages.size()*4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        !copy(e.window_ring + size_t(s.slot)*kSpecSnapWinBytes, 0, kSpecSnapWinBytes) ||
        !copy(e.comp_state + size_t(s.slot)*3*4*kKVDim, kSpecSnapWinBytes, kSpecSnapCompBytes))
        return HM_ENGINE_E_HIP;
    if (e.w.has_ext_draft()) {
        if (!copy(s.dfly_prev_x_norm, kPrefixDraftOffset, kHidden*2) ||
            !copy(s.dfly_prev_topk, kPrefixDraftOffset+kHidden*2, 3*kIndexTopK*4) ||
            !copy(e.dfly_window + size_t(s.slot)*3*kWindow*kKVDim, kPrefixDflyWindow, kDflyWindowBytes))
            return HM_ENGINE_E_HIP;
        s.dfly_prev_pos = s.processed-1;
        s.dfly_prev_valid = true;
    } else if (!copy(e.mtp_ring + size_t(s.slot)*kPrefixMtpBytes, kPrefixDraftOffset, kPrefixMtpBytes)) {
        return HM_ENGINE_E_HIP;
    }
    return HM_ENGINE_OK;
}
static uint64_t fwd_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
Rng filtered_rng(uint64_t seed, uint64_t step, uint32_t sequence, uint32_t position) {
    // Keep step bits out of the position counter (e.g. step 2/position 0 vs 3/2).
    return Rng(fwd_mix64(fwd_mix64(seed ^ step) ^ (uint64_t(sequence) << 32) ^ position));
}