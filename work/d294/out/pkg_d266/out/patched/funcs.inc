static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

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
