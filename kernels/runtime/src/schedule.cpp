#include "runtime_internal.hpp"

namespace hmrt {

// Sorted endpoints have monotone left edges. Charge only the part of each
// cone beyond the previous endpoint, including the original prompt tail.
PrefixCuts select_cuts(uint32_t count, uint32_t matched, std::span<const uint32_t> boundaries,
                       double budget) {
    PrefixCuts cuts{};
    auto work = [&] {
        uint32_t rows = kCandidateLayer * count;
        for (unsigned layer = kCandidateLayer; layer < kLayers; ++layer) {
            unsigned prev = 0;
            for (auto cut : cuts) {
                if (!cut) break;
                rows += cut-std::max(prev,YocoPlan::begin(layer,cut));
                prev = cut;
            }
            rows += count-std::max(prev,YocoPlan::begin(layer,count));
        }
        return rows;
    };
    const unsigned baseline = work();
    unsigned n = 0;
    for (auto end : boundaries) {
        if (end <= matched || end >= count/kWindow*kWindow) continue;
        cuts[n] = end;
        if (work()-baseline > budget*baseline) cuts[n] = 0;
        else if (++n == cuts.size()) break;
    }
    return cuts;
}

YocoPlan::YocoPlan(const StepPlan &plan, unsigned start, unsigned prefix, bool enabled, const PrefixCuts &cuts) : p0(start) {
    if (!enabled || plan.slots.size() != 1 || plan.spec_verify || plan.n_image_rows) return;
    const auto &s = plan.slots.front();
    if (s.kind != 1 || !s.total_prompt_tokens || !(s.late_flags & HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS))
        return;
    endpoints[size++] = s.total_prompt_tokens;
    for (auto end : cuts) if (end > start) endpoints[size++] = end;
    if (prefix > start) endpoints[size++] = prefix;
    // A solo text prefill has at most one emitting row.
    for (auto &r : plan.rows) {
        if (r.kind) { size = 0; return; }
        if (r.flags & 2u) {
            if (size == std::size(endpoints)) { size = 0; return; }
            endpoints[size++] = r.abs_pos+1;
        }
    }
    for (unsigned i = 1; i < size; ++i)
        for (unsigned j = i; j && endpoints[j] < endpoints[j-1]; --j)
            std::swap(endpoints[j],endpoints[j-1]);
}

void YocoPlan::Spans::add(unsigned first, unsigned stop, SpanKind kind) {
    if (stop <= first) return;
    if (used) {
        auto &last = parts[used-1];
        if (last.first+last.count >= first && last.kind == kind) {
            last.count = std::max(last.count,stop-last.first);
            return;
        }
    }
    parts[used++] = {first,stop-first,kind};
}

YocoPlan::Spans YocoPlan::spans(unsigned layer, unsigned base, unsigned count) const {
    Spans out;
    if (!active() || layer < kCandidateLayer) {
        out.add(base,base+count,SpanKind::Full);
        return out;
    }
    const bool is_l20 = (layer == kCandidateLayer);
    unsigned cursor = p0+base, last = cursor+count;
    for (unsigned i = 0; i < size && cursor < last; ++i) {
        const unsigned end = std::min(last,endpoints[i]);
        if (end <= cursor) continue;
        const unsigned full = begin(layer,endpoints[i]);
        const unsigned window = full > kWindow - 1u ? full - (kWindow - 1u) : 0u;
        // At layer 20, every prefix row still populates YOCO global KV + index pages (CompOnly).
        if (is_l20 && cursor < window)
            out.add(cursor - p0, std::min(window, end) - p0, SpanKind::CompOnly);
        // Earlier full rows take precedence over overlapping KV-only work.
        if (cursor < full)
            out.add(std::max(cursor,window)-p0,std::min(full,end)-p0,SpanKind::KvOnly);
        out.add(std::max(cursor,full)-p0,end-p0,SpanKind::Full);
        cursor = end;
    }
    if (is_l20 && cursor < last)
        out.add(cursor - p0, last - p0, SpanKind::CompOnly);
    return out;
}

YocoPlan::Spans YocoPlan::seeds(unsigned rows) const {
    constexpr unsigned block = 64;
    Spans out;
    if (!active()) out.add(0,rows,SpanKind::Full);
    for (unsigned i = 0; i < size; ++i) {
        unsigned end = endpoints[i];
        if (end <= p0 || end >= p0+rows+kWindow) continue;
        unsigned first = end > p0+kWindow ? end-p0-kWindow : 0;
        out.add(first/block*block,std::min(rows,(end-p0+block-1)/block*block),SpanKind::Full);
    }
    return out;
}

YocoPlan::Spans YocoPlan::seed_padding(Span block) const {
    Spans gaps;
    unsigned cursor = block.first;
    // Under the tighter cone, layer 39's 128-row window is KvOnly[end-128..end-1) + Full[end-1..end).
    // Both carry live layer 37-39 hc_mean taps, so only CompOnly or uncovered rows are dead padding.
    for (auto live : spans(kLayers-1,block.first,block.count)) {
        if (live.comp_only()) continue;
        gaps.add(cursor,live.first,SpanKind::Full);
        cursor = live.first+live.count;
    }
    gaps.add(cursor,block.first+block.count,SpanKind::Full);
    return gaps;
}

} // namespace hmrt
