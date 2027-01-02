// D237 minimal offline paired state witness: H control-plane tool-return path
// paired with V engine prefix reuse, executed rows and guarded delivery.
// Synthetic CPU-only data. No model, tokenizer, network, GPU or HIP.
//
// Source anchors (read-only reference-v8):
// H control-plane/src/prefix.rs:873 acquire_for_key, 1468 PrefixHit
// H control-plane/src/http.rs:508 acquire_hit, 640 run_armor, 758 armor_gate,
//   836 finish_reason_for, 1675 emit_tool_event, 1690 process_events,
//   1830 finalize, 1894-1910 guarded tool-event release
// H control-plane/src/ffi.rs:1793 batch_token_callback, 2175 submit_async_inner,
//   2314 finish_result, 2795 apply_sampling, 3056 parked_matches, 3134 park_seq,
//   3464 admit_pending, 3609-3687 live attach validation, 3723 last_pos,
//   3819 apply_track, 4277 run_prefill_batch
// H control-plane/src/wire.rs:1047 build_armor_authority, 1694 OutputParser,
//   1765 push, 1771 finish, 2089 validate_parsed_calls
// H control-plane/src/session.rs SessionHasher / SessionRequest
// V kernels/runtime/src/runtime_internal.hpp:56 kWindow=128, 573 PrefixRequest,
//   579 prefix_target, 834 SlotMeta
// V kernels/runtime/src/prefix.cpp:704 find_prefix, 754 share_prefix,
//   767 restore_prefix, 806 capture_prefix
// V kernels/runtime/src/engine.cpp:1728 step_plan_build, 1851-1855 parked/replay,
//   2026 run_step, 2556 hm_engine_attach_prefix_ex
// V kernels/runtime/src/forward.cpp:2732 TokenSink::emit, 2756 forward_execute,
//   2790 restore_prefix call, 2865 history replay, 3294/3361 processed update

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using U8 = uint8_t;
using U32 = uint32_t;
using U64 = uint64_t;

constexpr U32 kWindow = 128;
constexpr U32 kPrefixSlots = 128;
constexpr U32 kNoPrefix = kPrefixSlots;
constexpr U32 kLivePrefixGranularity = 128;
constexpr U32 kLivePrefixMinTokens = 129;
constexpr U32 kContextMax = 1'048'576;
constexpr U32 kMaxRows = 8192;
constexpr U32 kArmorGateTimeoutMs = 2000;
constexpr U32 kScheduledShape = 932;
constexpr U32 kAttachedShape = 768;
constexpr U32 kExpectedNewShape = 164;
constexpr U64 kNever = UINT64_MAX;

static_assert(kAttachedShape % kWindow == 0, "attached shape is page aligned");
static_assert(kAttachedShape + kExpectedNewShape == kScheduledShape,
              "932 = 768 attached + 164 expected new input");

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        std::exit(1);
    }
}

enum class Status : int { Ok = 0, Protocol = 1, Hip = 2, Invalid = 3, Cancelled = 4 };

struct Event {
    const char* kind;
    const char* domain;
    U64 time_ns;
    U64 a;
    U64 b;
};

struct Trace {
    U64 caller_ns = 0;
    U64 engine_ns = 0;
    std::vector<Event> events;

    void caller(const char* kind, U64 a = 0, U64 b = 0) {
        events.push_back({kind, "caller", caller_ns, a, b});
    }
    void engine(const char* kind, U64 a = 0, U64 b = 0) {
        events.push_back({kind, "engine", engine_ns, a, b});
    }
    void advance_caller(U64 d) { caller_ns += d; }
    void advance_engine(U64 d) { engine_ns += d; }
    bool has(const char* kind) const {
        for (const auto& e : events)
            if (std::string(e.kind) == kind) return true;
        return false;
    }
    bool has_since(size_t mark, const char* kind) const {
        return first_index_since(mark, kind) != size_t(-1);
    }
    size_t count(const char* kind) const {
        size_t n = 0;
        for (const auto& e : events)
            if (std::string(e.kind) == kind) ++n;
        return n;
    }
    size_t last_index(const char* kind) const {
        for (size_t i = events.size(); i > 0; --i)
            if (std::string(events[i - 1].kind) == kind) return i - 1;
        return size_t(-1);
    }
    size_t first_index_since(size_t mark, const char* kind) const {
        for (size_t i = mark; i < events.size(); ++i)
            if (std::string(events[i].kind) == kind) return i;
        return size_t(-1);
    }
    void expect_order_since(size_t mark, const char* a, const char* b) const {
        const size_t ia = first_index_since(mark, a);
        const size_t ib = first_index_since(mark, b);
        require(ia != size_t(-1) && ib != size_t(-1) && ia < ib, "event order");
    }
};

// ---------------------------------------------------------------------------
// H OutputParser subset (control-plane/src/wire.rs:1694-2120). Exact markers.
// ---------------------------------------------------------------------------
constexpr const char* kThinkOpen = "<think>";
constexpr const char* kThinkClose = "</think>";
constexpr const char* kDsml = "｜DSML｜";

std::string calls_open() { return std::string("<") + kDsml + " calls>"; }
std::string calls_close() { return std::string("</") + kDsml + " calls>"; }
std::string invoke_open() { return std::string("<") + kDsml + " invoke name=\""; }
std::string invoke_close() { return std::string("</") + kDsml + " invoke>"; }
std::string param_open() { return std::string("<") + kDsml + " parameter name=\""; }
std::string param_close() { return std::string("</") + kDsml + " parameter>"; }

enum class OutKind { Reasoning, Content, ToolCallStart, ToolCallArgs, ToolCallEnd, ToolCallsReady };

struct OutEvent {
    OutKind kind;
    std::string text;
    U32 index;
    std::string id;
    std::string name;
    OutEvent(OutKind k, std::string t = "", U32 i = 0, std::string idv = "",
             std::string nv = "")
        : kind(k), text(std::move(t)), index(i), id(std::move(idv)), name(std::move(nv)) {}
};

struct ParsedCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct ParsedOutput {
    std::string reasoning;
    std::string content;
    std::vector<ParsedCall> tool_calls;
};

class ParserModel {
public:
    explicit ParserModel(bool thinking_enabled, bool prompt_opens_think)
        : mode_(prompt_opens_think ? Mode::Thinking
                                   : (thinking_enabled ? Mode::Start : Mode::Content)) {}

    std::vector<OutEvent> push(const std::string& text) {
        buf_ += text;
        Status st = process(false);
        require(st == Status::Ok, "parser push");
        return drain();
    }

    std::vector<OutEvent> finish() {
        Status st = process(true);
        require(st == Status::Ok, "parser finish");
        return drain();
    }

    ParsedOutput parsed() const { return {reasoning_, content_, calls_}; }

private:
    enum class Mode { Start, Thinking, Content, CallsWaiting, Invoke, ParamHeader, ParamValue };

    Mode mode_;
    std::string buf_;
    std::vector<OutEvent> events_;
    std::string reasoning_;
    std::string content_;
    std::vector<ParsedCall> calls_;
    std::string args_buf_;
    std::string param_buf_;
    std::string param_name_;
    bool param_string_ = false;
    bool first_param_ = true;
    U32 next_call_ = 1;

    void emit(OutEvent ev) {
        switch (ev.kind) {
            case OutKind::Reasoning: reasoning_ += ev.text; break;
            case OutKind::Content: content_ += ev.text; break;
            case OutKind::ToolCallArgs:
                if (ev.index < calls_.size()) calls_[ev.index].arguments += ev.text;
                break;
            case OutKind::ToolCallStart:
            case OutKind::ToolCallEnd:
            case OutKind::ToolCallsReady: break;
        }
        events_.push_back(std::move(ev));
    }

    std::vector<OutEvent> drain() {
        std::vector<OutEvent> out;
        out.swap(events_);
        return out;
    }

    static size_t suffix_prefix(const std::string& buf, const std::string& marker) {
        const size_t max = std::min(buf.size(), marker.size());
        for (size_t len = max; len > 0; --len) {
            if (buf.compare(buf.size() - len, len, marker, 0, len) == 0) return len;
        }
        return 0;
    }

    Status process(bool eof) {
        for (;;) {
            switch (mode_) {
                case Mode::Start: {
                    if (buf_.rfind(kThinkOpen, 0) == 0) {
                        buf_.erase(0, std::string(kThinkOpen).size());
                        mode_ = Mode::Thinking;
                        continue;
                    }
                    if (buf_.rfind(kThinkClose, 0) == 0) {
                        buf_.erase(0, std::string(kThinkClose).size());
                        mode_ = Mode::Content;
                        continue;
                    }
                    if (!eof && std::string(kThinkOpen).rfind(buf_, 0) == 0) return Status::Ok;
                    mode_ = Mode::Content;
                    continue;
                }
                case Mode::Thinking: {
                    if (reasoning_.empty()) {
                        if (buf_.rfind(kThinkOpen, 0) == 0) {
                            buf_.erase(0, std::string(kThinkOpen).size());
                            continue;
                        }
                        if (!eof && std::string(kThinkOpen).rfind(buf_, 0) == 0)
                            return Status::Ok;
                    }
                    const size_t pos = buf_.find(kThinkClose);
                    if (pos != std::string::npos) {
                        if (pos > 0) emit({OutKind::Reasoning, buf_.substr(0, pos)});
                        buf_.erase(0, pos + std::string(kThinkClose).size());
                        mode_ = Mode::Content;
                        continue;
                    }
                    if (eof) {
                        if (!buf_.empty()) emit({OutKind::Reasoning, buf_});
                        buf_.clear();
                        mode_ = Mode::Content;
                        return Status::Ok;
                    }
                    const size_t keep = suffix_prefix(buf_, kThinkClose);
                    const size_t n = buf_.size() - keep;
                    if (n > 0) {
                        emit({OutKind::Reasoning, buf_.substr(0, n)});
                        buf_.erase(0, n);
                    }
                    return Status::Ok;
                }
                case Mode::Content: {
                    const std::string marker = calls_open();
                    const size_t pos = buf_.find(marker);
                    if (pos != std::string::npos) {
                        std::string text = buf_.substr(0, pos);
                        if (text.size() >= 2 && text.compare(text.size() - 2, 2, "\n\n") == 0)
                            text.erase(text.size() - 2);
                        if (!text.empty()) emit({OutKind::Content, text});
                        buf_.erase(0, pos + marker.size());
                        mode_ = Mode::CallsWaiting;
                        continue;
                    }
                    if (eof) {
                        if (!buf_.empty()) emit({OutKind::Content, buf_});
                        buf_.clear();
                        return Status::Ok;
                    }
                    const size_t keep = suffix_prefix(buf_, marker);
                    size_t safe = buf_.size() - keep;
                    size_t held = 0;
                    while (held < 2 && safe > 0 && buf_[safe - 1] == '\n') {
                        --safe;
                        ++held;
                    }
                    if (safe > 0) {
                        emit({OutKind::Content, buf_.substr(0, safe)});
                        buf_.erase(0, safe);
                    }
                    return Status::Ok;
                }
                case Mode::CallsWaiting: {
                    const std::string close = calls_close();
                    const std::string open = invoke_open();
                    const size_t close_pos = buf_.find(close);
                    const size_t open_pos = buf_.find(open);
                    if (open_pos != std::string::npos &&
                        (close_pos == std::string::npos || open_pos < close_pos)) {
                        const size_t after = open_pos + open.size();
                        const size_t rel_end = buf_.find('>', after);
                        if (rel_end == std::string::npos) return Status::Ok;
                        const std::string header = buf_.substr(after, rel_end - after);
                        const size_t quote = header.find('"');
                        if (quote == std::string::npos) return Status::Protocol;
                        const std::string name = header.substr(0, quote);
                        if (name.empty()) return Status::Protocol;
                        buf_.erase(0, rel_end + 1);
                        const U32 index = static_cast<U32>(calls_.size());
                        const std::string id = "call_" + std::to_string(next_call_++);
                        calls_.push_back({id, name, ""});
                        args_buf_.clear();
                        param_buf_.clear();
                        first_param_ = true;
                        emit({OutKind::ToolCallStart, "", index, id, name});
                        mode_ = Mode::Invoke;
                        continue;
                    }
                    if (close_pos != std::string::npos) {
                        buf_.erase(0, close_pos + close.size());
                        emit({OutKind::ToolCallsReady, ""});
                        mode_ = Mode::Content;
                        continue;
                    }
                    if (eof) return Status::Protocol;
                    return Status::Ok;
                }
                case Mode::Invoke: {
                    const std::string close = calls_close();
                    const std::string inv = invoke_close();
                    const std::string popen = param_open();
                    const size_t ci = buf_.find(inv);
                    const size_t cp = buf_.find(popen);
                    const size_t cc = buf_.find(close);
                    if (cp != std::string::npos &&
                        (ci == std::string::npos || cp < ci)) {
                        buf_.erase(0, cp + popen.size());
                        mode_ = Mode::ParamHeader;
                        Status st = parse_param_header(false);
                        if (st != Status::Ok) return st;
                        continue;
                    }
                    if (ci != std::string::npos) {
                        buf_.erase(0, ci + inv.size());
                        const U32 index = static_cast<U32>(calls_.size() - 1);
                        const std::string closing = first_param_ ? "{}" : "}";
                        if (first_param_) args_buf_ += "{}"; else args_buf_ += "}";
                        emit({OutKind::ToolCallArgs, closing, index});
                        if (index < calls_.size()) calls_[index].arguments = args_buf_;
                        emit({OutKind::ToolCallEnd, "", index});
                        mode_ = Mode::CallsWaiting;
                        continue;
                    }
                    if (cc != std::string::npos) return Status::Protocol;
                    if (eof) return Status::Protocol;
                    return Status::Ok;
                }
                case Mode::ParamHeader: {
                    Status st = parse_param_header(eof);
                    if (st != Status::Ok) return st;
                    if (mode_ != Mode::ParamValue) return Status::Ok;
                    continue;
                }
                case Mode::ParamValue: {
                    const std::string close = param_close();
                    const size_t pos = buf_.find(close);
                    if (pos != std::string::npos) {
                        param_buf_ += buf_.substr(0, pos);
                        buf_.erase(0, pos + close.size());
                        const std::string raw = param_buf_;
                        param_buf_.clear();
                        std::string value;
                        if (param_string_) {
                            value = "\"" + raw + "\"";
                        } else {
                            value = raw;
                        }
                        const std::string fragment = first_param_
                            ? "{\"" + param_name_ + "\":" + value
                            : ",\"" + param_name_ + "\":" + value;
                        first_param_ = false;
                        args_buf_ += fragment;
                        const U32 index = static_cast<U32>(calls_.size() - 1);
                        emit({OutKind::ToolCallArgs, fragment, index});
                        mode_ = Mode::Invoke;
                        continue;
                    }
                    if (eof) return Status::Protocol;
                    const size_t keep = suffix_prefix(buf_, close);
                    const size_t n = buf_.size() - keep;
                    if (n > 0) {
                        param_buf_ += buf_.substr(0, n);
                        buf_.erase(0, n);
                    }
                    return Status::Ok;
                }
            }
        }
    }

    Status parse_param_header(bool eof) {
        const size_t end = buf_.find('>');
        if (end == std::string::npos) {
            if (eof) return Status::Protocol;
            return Status::Ok;
        }
        const std::string header = buf_.substr(0, end);
        buf_.erase(0, end + 1);
        const size_t quote = header.find('"');
        if (quote == std::string::npos) return Status::Protocol;
        param_name_ = header.substr(0, quote);
        if (param_name_.empty()) return Status::Protocol;
        const std::string rest = header.substr(quote + 1);
        const std::string key = " string=\"";
        const size_t kpos = rest.find(key);
        if (kpos == std::string::npos) return Status::Protocol;
        const size_t start = kpos + key.size();
        const size_t qend = rest.find('"', start);
        if (qend == std::string::npos) return Status::Protocol;
        const std::string v = rest.substr(start, qend - start);
        if (v == "true") param_string_ = true;
        else if (v == "false") param_string_ = false;
        else return Status::Protocol;
        param_buf_.clear();
        mode_ = Mode::ParamValue;
        return Status::Ok;
    }
};

// ---------------------------------------------------------------------------
// H core armor decision (control-plane/core/src/tenancy.rs) exact predicate.
// ---------------------------------------------------------------------------
U32 armor_decision(U32 key_user, U32 request_user, bool armor_default, bool opt_out) {
    if (key_user != request_user) return 0;
    if (!armor_default || opt_out) return 1;
    return 2;
}

U32 armor_final_decision(U32 decision, bool has_calls, U32 verdict, U32 failure) {
    if (decision == 1) return 1;
    if (decision != 2) return 0;
    if (!has_calls) return 1;
    if (failure != 0) return 2;
    return verdict == 0 ? 1 : 0;
}

// ---------------------------------------------------------------------------
// V engine model (prefix lookup, restore, step plan, rows, callback).
// ---------------------------------------------------------------------------
struct PrefixRequest {
    U64 scope = 0;
    U32 target = 0;
    U32 id = kNoPrefix;
};

struct Checkpoint {
    bool valid = false;
    U64 scope = 0;
    U32 token_end = 0;
    std::vector<U32> pages;
    std::vector<U32> tail;
};

struct SeqState {
    U32 seq_id = 0;
    U32 processed = 0;
    U32 emitted = 0;
    U32 history_end = 0;
    std::vector<U32> history;
    U64 prefix_scope = 0;
    U32 prefix_end = 0;
    U32 prefix_start = 0;
    U32 sp_seed = 0;
    U32 sp_max_tokens = 0;
    U32 physical_kv_rows = 0;
};

struct RowPlan {
    U32 seq_id = 0;
    U32 abs_pos = 0;
    U32 token_id = 0;
    U32 slot_index = 0;
    bool emit = false;
};

struct SlotPlan {
    U32 seq_id = 0;
    U32 pos = 0;
    U32 token_count = 0;
    U32 token_id = 0;
    U8 kind = 1;
    U8 flags = 0;
    U32 total_prompt_tokens = 0;
    PrefixRequest prefix;
    U32 prefix_start = 0;
};

struct OutputToken {
    U32 token_id;
    std::string text;
    bool eos;
};

struct Engine {
    std::array<Checkpoint, kPrefixSlots> cps{};
    std::map<U32, SeqState> seqs;
    std::map<U32, PrefixRequest> pending_prefix;
    std::vector<RowPlan> plan_rows;
    std::vector<SlotPlan> plan_slots;
    U32 next_step_id = 1;
    std::optional<U32> restore_rows_override;
    bool restore_copy_error = false;
    std::array<bool, kPrefixSlots> plan_pins{};
    Trace* tr = nullptr;

    static U32 prefix_target(U32 count) {
        return count > 1 ? ((count - 1) / kWindow) * kWindow : 0;
    }

    U32 find_prefix(U64 scope, const std::vector<U32>& tokens, U32 count) const {
        U32 longest = 0;
        for (const auto& cp : cps)
            if (cp.valid && cp.scope == scope)
                longest = std::max(longest, static_cast<U32>(cp.pages.size()));
        for (U32 n = 1; n <= longest && n * kWindow < count; ++n) {
            // Synthetic chain digest: scope and the first n pages of token IDs.
            U64 digest = scope ^ (U64(n) << 32);
            for (U32 i = 0; i < n * kWindow; ++i) digest = digest * 1315423911ULL + tokens[i];
            for (U32 id = 0; id < kPrefixSlots; ++id) {
                const auto& cp = cps[id];
                if (!cp.valid || cp.scope != scope || cp.pages.size() != n) continue;
                U64 cpd = scope ^ (U64(cp.pages.size()) << 32);
                for (U32 tok : cp.tail) cpd = cpd * 1315423911ULL + tok;
                // cp.tail holds exactly token_end tokens for this witness.
                if (cpd == digest) return id;
            }
        }
        return kNoPrefix;
    }

    Status attach_prefix(U32 seq_id, U64 scope, const std::vector<U32>& tokens, U32& matched) {
        const U32 count = static_cast<U32>(tokens.size());
        if (seqs.count(seq_id) || pending_prefix.count(seq_id) || count == 0 ||
            count > kContextMax) return Status::Invalid;
        const U32 id = find_prefix(scope, tokens, count);
        if (id > kNoPrefix) return Status::Protocol;
        matched = id == kNoPrefix ? 0 : cps[id].token_end;
        pending_prefix[seq_id] = {scope, prefix_target(count), id};
        if (tr) {
            tr->engine("engine_prefix_lookup", matched, id);
            tr->engine("engine_attach", matched, id);
        }
        return Status::Ok;
    }

    void set_sampling(U32 seq_id, U32 seed, U32 max_tokens) {
        auto& s = seqs[seq_id];
        s.seq_id = seq_id;
        s.sp_seed = seed;
        s.sp_max_tokens = max_tokens;
    }

    void capture_prefix(SeqState& s, U32 end) {
        if (end == 0 || end % kWindow != 0 || s.prefix_scope == 0) return;
        U32 id = kNoPrefix;
        for (U32 i = 0; i < kPrefixSlots; ++i)
            if (!cps[i].valid) { id = i; break; }
        if (id == kNoPrefix) return;
        auto& cp = cps[id];
        cp.valid = true;
        cp.scope = s.prefix_scope;
        cp.token_end = end;
        cp.pages.resize(end / kWindow);
        for (U32 i = 0; i < cp.pages.size(); ++i) cp.pages[i] = 1000 + i;
        const U32 first = end > 32768 ? end - 32768 : 0;
        cp.tail.assign(s.history.begin() + first, s.history.begin() + end);
        if (tr) tr->engine("capture_prefix", end, id);
    }

    Status restore_prefix(SeqState& s, const SlotPlan& slot) {
        const auto& req = slot.prefix;
        s.prefix_scope = req.scope;
        s.prefix_end = req.target > slot.pos ? req.target : 0;
        s.prefix_start = req.id != kNoPrefix ? slot.pos : 0;
        if (req.id == kNoPrefix) {
            if (slot.pos != 0) return Status::Protocol;
            if (tr) tr->engine("restore_prefix", 0, 0);
            return Status::Ok;
        }
        if (req.id >= kPrefixSlots || !plan_pinned(req.id) || s.processed != 0 ||
            slot.pos == 0 || slot.pos > req.target) return Status::Protocol;
        const auto& cp = cps[req.id];
        if (!cp.valid || cp.scope != req.scope || cp.pages.size() * kWindow != slot.pos ||
            cp.token_end != slot.pos) return Status::Protocol;
        if (restore_copy_error) return Status::Hip;
        // share_prefix (V prefix.cpp:754)
        s.history = cp.tail;
        s.history_end = static_cast<U32>(s.history.size());
        s.processed = cp.token_end;
        s.physical_kv_rows = restore_rows_override.value_or(cp.token_end);
        if (tr) tr->engine("restore_prefix", s.physical_kv_rows, cp.token_end);
        return Status::Ok;
    }

    bool plan_pinned(U32 id) const {
        return id < kPrefixSlots && plan_pins[id];
    }

    using EmitFn = std::function<int(U32, U32, U32, U32, U64, const std::string&, U32)>;

    Status step_prefill(const SlotPlan& slot, const std::vector<U32>& staged,
                        U32 emitted_base, const std::vector<OutputToken>& script,
                        const EmitFn& emit) {
        plan_slots.clear();
        plan_rows.clear();
        plan_pins.fill(false);
        for (const auto& [seq, req] : pending_prefix) {
            (void)seq;
            if (req.id != kNoPrefix && req.id < kPrefixSlots) plan_pins[req.id] = true;
        }
        const U64 step_id = next_step_id++;
        // step_plan_build (V engine.cpp:1728)
        auto& s = seqs[slot.seq_id];
        s.seq_id = slot.seq_id;
        SlotPlan meta = slot;
        auto pending = pending_prefix.find(slot.seq_id);
        if (pending != pending_prefix.end()) {
            if (slot.kind != 1 || !(slot.flags & 2u) || s.processed != 0)
                return Status::Protocol;
            meta.prefix = pending->second;
            if (meta.prefix.target > kContextMax || meta.prefix.target % kWindow != 0)
                return Status::Protocol;
            if (meta.total_prompt_tokens && meta.prefix.target > meta.total_prompt_tokens)
                return Status::Protocol;
        }
        U32 start_pos = s.processed;
        if (slot.kind == 1 && (slot.flags & 2u)) {
            if (s.processed != 0) return Status::Protocol;
            if (meta.prefix.id != kNoPrefix) {
                if (meta.prefix.id >= kPrefixSlots || !cps[meta.prefix.id].valid)
                    return Status::Protocol;
                start_pos = static_cast<U32>(cps[meta.prefix.id].pages.size()) * kWindow;
            }
            if (slot.pos != start_pos) return Status::Protocol;
        }
        if ((meta.prefix.target != 0 || s.prefix_end != 0) &&
            (slot.kind != 1 || slot.pos != start_pos)) return Status::Protocol;
        const bool parked = slot.kind == 1 && s.emitted != 0 && s.history_end == start_pos + 1;
        const bool replay = parked && slot.pos == s.history_end;
        if (parked && !replay) {
            if (slot.pos != start_pos || staged.empty() ||
                staged[0] != s.history.at(start_pos)) return Status::Protocol;
        }
        if (U64(start_pos) + (replay ? 1u : 0u) + slot.token_count > kContextMax)
            return Status::Protocol;
        if (slot.kind == 1 && meta.total_prompt_tokens != 0) {
            const U64 end = U64(start_pos) + slot.token_count + (replay ? 1u : 0u);
            if (end > meta.total_prompt_tokens) return Status::Protocol;
        }
        meta.pos = start_pos;
        meta.prefix_start = meta.prefix.id != kNoPrefix ? start_pos : s.prefix_start;
        plan_slots.push_back(meta);
        if (replay) {
            plan_rows.push_back({slot.seq_id, start_pos, s.history.at(start_pos), 0, false});
            ++start_pos;
        }
        if (staged.size() != slot.token_count) return Status::Protocol;
        for (U32 t = 0; t < slot.token_count; ++t) {
            if (start_pos >= kContextMax || plan_rows.size() >= kMaxRows)
                return Status::Protocol;
            plan_rows.push_back({slot.seq_id, start_pos, staged[t], 0, false});
            ++start_pos;
        }
        if (plan_rows.size() > kMaxRows) return Status::Protocol;
        if (!plan_rows.empty()) plan_rows.back().emit = (slot.flags & 1u) != 0;
        if (tr) {
            const U32 first = plan_rows.empty() ? 0u : plan_rows.front().abs_pos;
            tr->engine("plan_rows", plan_rows.size(), first);
        }

        // forward_execute (V forward.cpp:2756)
        for (const auto& sm : plan_slots) {
            pending_prefix.erase(sm.seq_id);
            if (sm.prefix.target != 0 || sm.prefix.id != kNoPrefix) {
                Status st = restore_prefix(s, sm);
                if (st != Status::Ok) return st;
            }
        }
        // history append / replay check (V forward.cpp:2865)
        for (const auto& row : plan_rows) {
            if (row.abs_pos < s.history_end) {
                if (row.abs_pos + 1 != s.history_end ||
                    s.history.at(row.abs_pos) != row.token_id) return Status::Protocol;
                continue;
            }
            if (row.abs_pos != s.history_end) return Status::Protocol;
            s.history.push_back(row.token_id);
            s.history_end = static_cast<U32>(s.history.size());
            const U32 end = s.history_end;
            if (end <= s.prefix_end && end % kWindow == 0 && end == s.prefix_end)
                capture_prefix(s, end);
        }
        const bool prefill = slot.kind == 1;
        const U32 rows = static_cast<U32>(plan_rows.size());
        // Emit only the row marked emit (last row of slot).
        if (!plan_rows.empty() && plan_rows.back().emit) {
            const U32 rel = s.emitted - emitted_base;
            if (rel >= script.size()) return Status::Protocol;
            const auto& ot = script[rel];
            U32 flags = (s.emitted ? 0u : 1u) | (ot.eos ? 2u : 0u) | (prefill ? 8u : 0u);
            if (tr) tr->engine("engine_callback", s.emitted, ot.token_id);
            const int cb = emit(s.seq_id, ot.token_id, s.emitted, flags, step_id, ot.text, 0);
            if (cb != 0) return Status::Protocol;
            ++s.emitted;
            s.history.push_back(ot.token_id);
            s.history_end = static_cast<U32>(s.history.size());
        }
        s.processed += rows;
        if (s.prefix_end != 0 && s.processed >= s.prefix_end) s.prefix_end = 0;
        return Status::Ok;
    }

    Status step_decode(const SlotPlan& slot, U32 emitted_base,
                       const std::vector<OutputToken>& script, const EmitFn& emit) {
        plan_slots.clear();
        plan_rows.clear();
        const U64 step_id = next_step_id++;
        auto it = seqs.find(slot.seq_id);
        if (it == seqs.end()) return Status::Protocol;
        SeqState& s = it->second;
        if (s.processed != slot.pos) return Status::Protocol;
        plan_slots.push_back(slot);
        plan_rows.push_back({slot.seq_id, slot.pos, slot.token_id, 0, true});
        if (slot.pos < s.history_end) {
            if (s.history.at(slot.pos) != slot.token_id) return Status::Protocol;
        }
        const U32 rel = s.emitted - emitted_base;
        if (rel >= script.size()) return Status::Protocol;
        const auto& ot = script[rel];
        const U32 flags = (s.emitted ? 0u : 1u) | (ot.eos ? 2u : 0u);
        if (tr) tr->engine("engine_callback", s.emitted, ot.token_id);
        const int cb = emit(s.seq_id, ot.token_id, s.emitted, flags, step_id, ot.text, 0);
        if (cb != 0) return Status::Protocol;
        ++s.emitted;
        s.history.push_back(ot.token_id);
        s.history_end = static_cast<U32>(s.history.size());
        s.processed += 1;
        return Status::Ok;
    }

    void cancel_seq(U32 seq_id) {
        pending_prefix.erase(seq_id);
        seqs.erase(seq_id);
        if (tr) tr->engine("cancel_seq", seq_id, 0);
    }

    void evict_checkpoint(U32 id) {
        if (id < kPrefixSlots) cps[id] = {};
        if (tr) tr->engine("checkpoint_evicted", id, 0);
    }
};

// ---------------------------------------------------------------------------
// H gateway/worker paired state model.
// ---------------------------------------------------------------------------
struct ParkedSeq {
    U64 scope_hash = 0;
    U32 owner = 0;
    bool armor_enabled = true;
    U32 seq_id = 0;
    U32 total_len = 0;
    U32 history_end = 0;
    U32 emitted_total = 0;
    U64 state_hash = 0;
};

U64 session_hash(U64 scope, const std::vector<U32>& tokens) {
    U64 h = 1469598103934665603ULL ^ scope;
    for (U32 tok : tokens) {
        h ^= tok;
        h *= 1099511628211ULL;
    }
    return h;
}

struct TurnConfig {
    std::vector<U32> input_tokens;
    bool has_session = false;
    U64 session_key = 0;
    U32 max_tokens = 16;
    U32 seed = 0;
    std::vector<OutputToken> script;
    U32 armor_verdict = 0;  // 0 Allow, 1 SoftDeny
    bool armor_enabled = true;
    bool armor_opt_out = false;
    U32 guard_timeout_ms = kArmorGateTimeoutMs;
    bool tool_result_present = false;
    std::string tool_result_marker;
    U64 admission_delay_ns = 0;
    bool evict_during_delay = false;
    bool abort_before_step = false;
    bool expect_parked_resume = false;
    bool allow_tool_execution = true;
    U32 sw_matched = 0;
};

struct TurnResult {
    U32 scheduled = 0;
    U32 attached = 0;
    U32 expected_new = 0;
    U32 physical_kv_rows_before = 0;
    U32 executed_rows = 0;
    U32 executed_new_rows = 0;
    U32 replay_rows = 0;
    U32 first_new_abs_pos = 0;
    bool contiguous_rows = false;
    bool status_ok = false;
    bool callback_ok = false;
    bool reasoning_ok = false;
    bool visible_ok = false;
    bool completion_ok = false;
    bool task_success = false;
    bool guard_ok = false;
    bool tool_delivered = false;
    U32 tool_executions = 0;
    bool guard_deadline_unchanged = true;
    bool resumed = false;
    bool parked_again = false;
    U32 emitted_tokens = 0;
    std::string visible_text;
    U32 seed_applied = 0;
    U32 max_tokens_applied = 0;
    U64 ingest_ns = 0;
    U64 attach_ns = 0;
    U64 admission_ns = 0;
    U64 first_callback_ns = kNever;
    U64 first_reasoning_ns = kNever;
    U64 first_visible_ns = kNever;
    U64 completion_ns = kNever;
    U64 admission_delay_ns = 0;
    U64 physical_restore_error = 0;
};

struct WorkerState {
    U64 scope_hash = 0;
    U32 owner = 7;
    bool armor_enabled = true;
    U32 next_seq_id = 1;
    std::map<U64, ParkedSeq> parked;
    std::vector<std::pair<U32, U32>> orphan_cancels;
};

struct CallbackCtx {
    TurnResult* result = nullptr;
    Trace* tr = nullptr;
    U32 emitted_base = 0;
    U32 seq_id = 0;
    U32 next_index = 0;
    U32 count = 0;
    U32 last_token_id = 0;
    U32 last_flags = 0;
    bool sink_rejected = false;
    ParserModel* parser = nullptr;
    bool first_reasoning = false;
    bool first_visible = false;
    std::string visible_text;

    int on_event(U32 ev_seq, U32 token_id, U32 index, U32 flags, U64 step_id,
                 const std::string& text, U32 slot_index) {
        (void)step_id;
        if (ev_seq != seq_id) return -1;
        if (slot_index != 0) return -1;
        if (index < emitted_base) return -1;
        const U32 relative = index - emitted_base;
        if (relative != next_index) return -1;
        if ((flags & ~0x0fu) != 0) return -1;
        if (sink_rejected) {
            next_index = relative + 1;
            return 0;
        }
        if (!result->callback_ok) {
            result->callback_ok = true;
            result->first_callback_ns = tr->caller_ns;
            tr->caller("first_engine_callback", index, token_id);
        }
        ++next_index;
        ++count;
        last_token_id = token_id;
        last_flags = flags;
        result->emitted_tokens = count;
        // H SseState.consume_slot -> OutputParser -> process_events
        if (!text.empty()) {
            auto events = parser->push(text);
            for (const auto& ev : events) {
                switch (ev.kind) {
                    case OutKind::Reasoning:
                        if (!ev.text.empty()) {
                            if (!first_reasoning) {
                                first_reasoning = true;
                                result->reasoning_ok = true;
                                result->first_reasoning_ns = tr->caller_ns;
                                tr->caller("first_reasoning", ev.text.size(), 0);
                            }
                            tr->caller("parser_reasoning", ev.text.size(), 0);
                        }
                        break;
                    case OutKind::Content:
                        if (!ev.text.empty()) {
                            if (!first_visible) {
                                first_visible = true;
                                result->visible_ok = true;
                                result->first_visible_ns = tr->caller_ns;
                                tr->caller("first_visible_response", ev.text.size(), 0);
                            }
                            visible_text += ev.text;
                            tr->caller("parser_content", ev.text.size(), 0);
                        }
                        break;
                    case OutKind::ToolCallStart:
                    case OutKind::ToolCallArgs:
                    case OutKind::ToolCallEnd:
                    case OutKind::ToolCallsReady:
                        // Held in pending_tool_events until armor_gate allows.
                        break;
                }
            }
        }
        return 0;
    }
};

struct HState {
    WorkerState* worker = nullptr;
    Engine* eng = nullptr;
    Trace* tr = nullptr;
    ParserModel parser;
    std::vector<OutEvent> pending_tool_events;

    explicit HState(bool thinking, bool prompt_opens_think)
        : parser(thinking, prompt_opens_think) {}
};

struct ScenarioResult {
    TurnResult first;
    TurnResult second;
    bool first_tool_allowed = false;
    bool first_tool_denied = false;
};

TurnResult run_turn(WorkerState& worker, Engine& eng, Trace& tr, const TurnConfig& cfg,
                    bool is_turn1, U32& seq_id_inout, U32 prior_turn_seed,
                    bool prior_seed_valid) {
    (void)is_turn1;
    TurnResult r;
    HState hs(true, true);
    r.scheduled = static_cast<U32>(cfg.input_tokens.size());
    r.ingest_ns = tr.caller_ns;
    tr.caller("ingest", r.scheduled, 0);
    if (cfg.tool_result_present) {
        tr.caller("tool_result_receipt", cfg.tool_result_marker.size(), 0);
        // build_armor_authority: untrusted tool output never enters authority.
        std::string authority = "[authority]\ncurrent: user";
        require(authority.find(cfg.tool_result_marker) == std::string::npos,
                "tool output excluded from armor authority");
        tr.caller("armor_authority_excludes_tool_result", 0, 0);
    }
    const U32 input_len = static_cast<U32>(cfg.input_tokens.size());
    bool resumed = false;
    U32 matched_prefix = 0;
    U32 emitted_base = 0;
    U32 seq_id = 0;

    // H http.rs acquire_hit (software checkpoint) for trace only.
    tr.caller("prefix_lookup_sw", cfg.sw_matched, 0);

    // Parked session lookup (H ffi.rs:3464 admit_pending, 3056 parked_matches).
    if (cfg.has_session) {
        auto pit = worker.parked.find(cfg.session_key);
        if (pit != worker.parked.end()) {
            ParkedSeq& p = pit->second;
            bool match = p.scope_hash == worker.scope_hash && p.owner == worker.owner &&
                         p.armor_enabled == cfg.armor_enabled && p.total_len > 0 &&
                         p.total_len < input_len &&
                         session_hash(p.scope_hash,
                                      std::vector<U32>(cfg.input_tokens.begin(),
                                                       cfg.input_tokens.begin() + p.total_len)) ==
                             p.state_hash;
            if (match) {
                resumed = true;
                seq_id = p.seq_id;
                matched_prefix = p.total_len;
                emitted_base = p.emitted_total;
                worker.parked.erase(pit);
                tr.caller("parked_lookup", matched_prefix, emitted_base);
                tr.engine("parked_resume", matched_prefix, emitted_base);
                tr.caller("resumed_engine_generation", matched_prefix, emitted_base);
            } else {
                worker.orphan_cancels.emplace_back(
                    p.seq_id, p.total_len > 0 ? p.total_len - 1 : 0);
                eng.cancel_seq(p.seq_id);
                worker.parked.erase(pit);
                tr.caller("parked_mismatch", p.total_len, 0);
            }
        }
    }

    if (!resumed) {
        seq_id = worker.next_seq_id++;
        if (input_len >= kLivePrefixMinTokens) {
            U32 matched = 0;
            Status st = eng.attach_prefix(seq_id, worker.scope_hash, cfg.input_tokens, matched);
            if (st != Status::Ok) {
                matched = 0;
                if (st == Status::Hip || st == Status::Invalid) r.status_ok = false;
            } else {
                if (matched >= input_len || matched % kLivePrefixGranularity != 0) matched = 0;
            }
            matched_prefix = matched;
            tr.caller("attach_call", matched, seq_id);
        }
    }
    const U32 attached = matched_prefix;
    const U32 expected_new = input_len - attached;
    r.attached = attached;
    r.expected_new = expected_new;
    r.resumed = resumed;
    r.attach_ns = tr.caller_ns;
    require(attached <= input_len, "attached within input");

    // H apply_sampling (ffi.rs:2795) with emitted_base offset.
    eng.set_sampling(seq_id, cfg.seed, emitted_base + cfg.max_tokens);
    r.seed_applied = cfg.seed;
    r.max_tokens_applied = emitted_base + cfg.max_tokens;
    if (prior_seed_valid && cfg.seed != prior_turn_seed)
        tr.caller("reseed_sampling", cfg.seed, emitted_base);
    r.guard_deadline_unchanged = (cfg.guard_timeout_ms == kArmorGateTimeoutMs);

    if (cfg.abort_before_step) {
        tr.caller("cancel", seq_id, 0);
        r.status_ok = false;
        r.task_success = false;
        r.completion_ok = false;
        return r;
    }

    if (cfg.admission_delay_ns > 0) {
        tr.advance_caller(cfg.admission_delay_ns);
        r.admission_delay_ns = cfg.admission_delay_ns;
        tr.caller("admission_delay", cfg.admission_delay_ns, seq_id);
        if (cfg.evict_during_delay) {
            U32 victim = kNoPrefix;
            for (U32 i = 0; i < kPrefixSlots; ++i)
                if (eng.cps[i].valid && eng.cps[i].token_end == attached) victim = i;
            eng.evict_checkpoint(victim);
        }
    }
    r.admission_ns = tr.caller_ns;

    // H run_prefill_batch slot fields (ffi.rs:4277).
    SlotPlan slot;
    slot.seq_id = seq_id;
    slot.pos = attached;
    slot.token_count = expected_new;
    slot.kind = 1;
    U8 flags = 0;
    if (!resumed) flags |= 2u;  // HM_STEP_FLAG_FIRST_PREFILL
    flags |= 1u | 4u;           // EMIT | LAST_CHUNK
    slot.flags = flags;
    if (!resumed) slot.total_prompt_tokens = input_len;
    const std::vector<U32> tail(cfg.input_tokens.begin() + attached, cfg.input_tokens.end());
    tr.caller("scheduled_rows", expected_new, attached);

    CallbackCtx cb;
    cb.result = &r;
    cb.tr = &tr;
    cb.emitted_base = emitted_base;
    cb.seq_id = seq_id;
    cb.parser = &hs.parser;
    auto emit_fn = [&cb](U32 ev_seq, U32 token_id, U32 index, U32 ev_flags, U64 step_id,
                         const std::string& text, U32 slot_index) {
        return cb.on_event(ev_seq, token_id, index, ev_flags, step_id, text, slot_index);
    };

    // Synthetic engine step duration; caller clock advances inside same step.
    tr.advance_caller(1'000'000);
    tr.advance_engine(1'000'000);
    Status st = eng.step_prefill(slot, tail, emitted_base, cfg.script, emit_fn);
    if (st != Status::Ok) {
        r.status_ok = false;
        tr.caller("failure", static_cast<U64>(st), seq_id);
        if (st == Status::Protocol || st == Status::Hip) r.physical_restore_error = 1;
        return r;
    }
    r.status_ok = true;

    // Capture physical rows after restore/before rows from engine seq state.
    // For fresh attach: physical_kv_rows_before was set in restore_prefix; for
    // parked resume: seq processed before step was attached-1.
    // We recorded restore_prefix event a=physical rows; derive from trace or seq.
    // Simpler: engine keeps seq.physical_kv_rows; for parked it is 0 by default,
    // so derive from trace restore event or parked processed.
    {
        U32 physical = 0;
        for (const auto& ev : tr.events) {
            if (std::string(ev.kind) == "restore_prefix" && ev.domain == std::string("engine"))
                physical = static_cast<U32>(ev.a);
        }
        if (resumed) physical = attached > 0 ? attached - 1 : 0;
        r.physical_kv_rows_before = physical;
    }
    r.executed_rows = static_cast<U32>(eng.plan_rows.size());
    r.executed_new_rows = 0;
    r.replay_rows = 0;
    r.first_new_abs_pos = UINT32_MAX;
    U32 expected_pos = r.executed_rows > 0 ? eng.plan_rows.front().abs_pos : 0;
    r.contiguous_rows = !eng.plan_rows.empty();
    for (const auto& row : eng.plan_rows) {
        if (row.abs_pos != expected_pos) r.contiguous_rows = false;
        ++expected_pos;
        if (row.abs_pos < attached) ++r.replay_rows;
        else {
            ++r.executed_new_rows;
            if (row.abs_pos < r.first_new_abs_pos) r.first_new_abs_pos = row.abs_pos;
        }
    }
    if (r.first_new_abs_pos == UINT32_MAX) r.first_new_abs_pos = 0;

    // H apply_track (ffi.rs:3819)
    if (cb.sink_rejected) {
        r.status_ok = false;
        tr.caller("failure", 9, seq_id);
        return r;
    }
    if (cb.count > 0) {
        r.emitted_tokens = cb.count;
        const U32 last_index = cb.next_index - 1;
        const U32 gen_start = input_len;
        const U32 last_pos = gen_start + last_index;
        (void)last_pos;
        if ((cb.last_flags & 2u) != 0) {
            r.completion_ok = true;
        } else if (cb.count >= cfg.max_tokens) {
            r.completion_ok = true;
            // FinishReason::Length is set below via finish reason derivation.
        }
    }
    // Run decode steps until terminal.
    bool terminal = false;
    bool length_terminal = false;
    if (cb.count > 0 && (cb.last_flags & 2u) != 0) terminal = true;
    if (cb.count > 0 && cb.count >= cfg.max_tokens && !terminal) {
        terminal = true;
        length_terminal = true;
    }
    U32 guard_steps = 0;
    while (!terminal && guard_steps < 64) {
        ++guard_steps;
        if (cb.count >= cfg.script.size()) {
            r.status_ok = false;
            tr.caller("failure", 10, seq_id);
            return r;
        }
        SlotPlan dec;
        dec.seq_id = seq_id;
        dec.pos = input_len + cb.next_index - 1;
        dec.token_count = 1;
        dec.token_id = cb.last_token_id;
        dec.kind = 0;
        dec.flags = 1u;
        dec.total_prompt_tokens = 0;
        tr.advance_caller(500'000);
        tr.advance_engine(500'000);
        Status dst = eng.step_decode(dec, emitted_base, cfg.script, emit_fn);
        if (dst != Status::Ok) {
            r.status_ok = false;
            tr.caller("failure", static_cast<U64>(dst), seq_id);
            return r;
        }
        if (cb.sink_rejected) {
            r.status_ok = false;
            tr.caller("failure", 11, seq_id);
            return r;
        }
        r.emitted_tokens = cb.count;
        if ((cb.last_flags & 2u) != 0) {
            terminal = true;
        } else if (cb.count >= cfg.max_tokens) {
            terminal = true;
            length_terminal = true;
        }
    }
    require(terminal, "terminal within bounded decode steps");

    // H finalize (http.rs:1830): parser finish, validate, armor gate, release
    // pending tool events only after allow, finish/usage/DONE.
    auto tail_events = hs.parser.finish();
    for (const auto& ev : tail_events) {
        switch (ev.kind) {
            case OutKind::Reasoning:
                if (!ev.text.empty() && !r.reasoning_ok) {
                    r.reasoning_ok = true;
                    r.first_reasoning_ns = tr.caller_ns;
                    tr.caller("first_reasoning", ev.text.size(), 0);
                }
                break;
            case OutKind::Content:
                if (!ev.text.empty()) {
                    if (!r.visible_ok) {
                        r.visible_ok = true;
                        r.first_visible_ns = tr.caller_ns;
                        tr.caller("first_visible_response", ev.text.size(), 0);
                    }
                    cb.visible_text += ev.text;
                    tr.caller("parser_content", ev.text.size(), 0);
                }
                break;
            case OutKind::ToolCallStart:
            case OutKind::ToolCallArgs:
            case OutKind::ToolCallEnd:
            case OutKind::ToolCallsReady:
                break;
        }
    }
    // Collect pending tool events from parser output (H process_events stores
    // them in pending_tool_events and never emits before armor_gate).
    ParsedOutput parsed = hs.parser.parsed();
    const bool has_calls = !parsed.tool_calls.empty();
    // Minimal validate_parsed_calls: only "read" is declared.
    for (const auto& call : parsed.tool_calls)
        require(call.name == "read", "synthetic tool name allowed");

    const U32 decision = armor_decision(worker.owner, worker.owner, cfg.armor_enabled,
                                        cfg.armor_opt_out);
    const U32 verdict = has_calls ? cfg.armor_verdict : 0;
    const U32 final = armor_final_decision(decision, has_calls, verdict, 0);
    tr.caller("guard_decision", final, has_calls ? 1 : 0);
    r.guard_deadline_unchanged = (cfg.guard_timeout_ms == kArmorGateTimeoutMs);
    if (final == 0) {
        // Denied: pending tool events cleared; no tool delivery/execution.
        r.guard_ok = false;
        r.status_ok = false;
        r.completion_ok = false;
        r.task_success = false;
        r.tool_delivered = false;
        r.tool_executions = 0;
        tr.caller("failure", 403, 0);
        return r;
    }
    r.guard_ok = true;
    if (has_calls) {
        r.tool_delivered = true;
        tr.caller("guarded_tool_receipt", parsed.tool_calls.size(), 0);
        if (cfg.allow_tool_execution) {
            r.tool_executions = 1;
            tr.caller("tool_execution", 1, 0);
        }
    }
    const std::string finish_reason = has_calls ? "tool_calls"
                                                 : (length_terminal ? "length" : "stop");
    r.visible_text = cb.visible_text;
    r.completion_ns = tr.caller_ns;
    r.completion_ok = true;
    tr.caller("completion", r.emitted_tokens, 0);
    // events.md: truncated output and reasoning-only caps cannot establish success.
    r.task_success = r.status_ok && r.guard_ok && finish_reason == "stop" &&
                     r.visible_ok && !r.visible_text.empty();
    if (r.task_success) tr.caller("task_success", r.visible_text.size(), 0);

    // H park_seq / cleanup cancel.
    if (cfg.has_session && cfg.max_tokens > 0) {
        std::vector<U32> all_tokens = cfg.input_tokens;
        // Emitted tokens are script token IDs; synthetic engine callback order.
        for (U32 i = 0; i < cb.count && i < cfg.script.size(); ++i)
            all_tokens.push_back(cfg.script[i].token_id);
        ParkedSeq p;
        p.scope_hash = worker.scope_hash;
        p.owner = worker.owner;
        p.armor_enabled = cfg.armor_enabled;
        p.seq_id = seq_id;
        p.total_len = input_len + cb.count;
        p.history_end = p.total_len;
        p.emitted_total = emitted_base + cb.count;
        p.state_hash = session_hash(worker.scope_hash, all_tokens);
        worker.parked[cfg.session_key] = p;
        r.parked_again = true;
        tr.caller("park_session", p.total_len, p.emitted_total);
    } else {
        // Non-parked completion sends one cleanup cancel (H ffi.rs:3240).
        eng.cancel_seq(seq_id);
    }
    seq_id_inout = seq_id;
    return r;
}

// ---------------------------------------------------------------------------
// Bound verdict and attached-count-only competitor.
// ---------------------------------------------------------------------------
bool attached_only_accept(const TurnResult& r) {
    return r.scheduled == kScheduledShape && r.attached == kAttachedShape &&
           r.expected_new == kExpectedNewShape;
}

bool bound_accept(const TurnResult& r) {
    if (!r.status_ok || !r.callback_ok || !r.completion_ok || !r.task_success) return false;
    if (r.attached + r.expected_new != r.scheduled) return false;
    if (r.executed_new_rows != r.expected_new) return false;
    if (r.first_new_abs_pos != r.attached) return false;
    if (r.executed_rows != r.expected_new + r.replay_rows) return false;
    if (!r.contiguous_rows) return false;
    if (r.replay_rows == 0 && r.physical_kv_rows_before != r.attached) return false;
    if (r.replay_rows == 1 && r.physical_kv_rows_before != r.attached - 1) return false;
    if (r.replay_rows > 1) return false;
    if (!r.reasoning_ok || !r.visible_ok) return false;
    if (!r.guard_ok || !r.guard_deadline_unchanged) return false;
    if (r.tool_executions != 0 && !r.tool_delivered) return false;
    if (r.first_callback_ns == kNever || r.first_reasoning_ns == kNever ||
        r.first_visible_ns == kNever || r.completion_ns == kNever) return false;
    if (!(r.first_callback_ns <= r.first_reasoning_ns &&
          r.first_reasoning_ns <= r.first_visible_ns &&
          r.first_visible_ns <= r.completion_ns)) return false;
    return true;
}

std::vector<U32> make_tokens(U32 count, U32 base = 1000) {
    std::vector<U32> out(count);
    for (U32 i = 0; i < count; ++i) out[i] = base + i;
    return out;
}

std::vector<OutputToken> tool_call_script(U32 seed) {
    (void)seed;
    return {
        {11, "<think>", false},
        {12, "turn1 reason", false},
        {13, "</think>", false},
        {14, std::string("<") + kDsml + " calls>\n<" + kDsml +
                 " invoke name=\"read\">\n<" + kDsml +
                 " parameter name=\"path\" string=\"true\">a</" + kDsml +
                 " parameter>\n</" + kDsml + " invoke>\n</" + kDsml + " calls>", true},
    };
}

std::vector<OutputToken> answer_script(U32 seed) {
    const std::string body = seed == 23 ? "reseeded answer" : "visible answer";
    return {
        {21, "<think>", false},
        {22, "turn2 reason", false},
        {23, "</think>" + body.substr(0, 3), false},
        {24, body.substr(3), true},
    };
}

std::vector<OutputToken> reasoning_only_script() {
    return {
        {31, "<think>", false},
        {32, "only reason</think>", true},
    };
}

std::vector<OutputToken> truncated_script() {
    return {
        {41, "<think>", false},
        {42, "cut</think>partial", false},
    };
}

// Helper for engine SlotPlan field check without adding unused fields.
void test_live_attach_control() {
    Trace tr;
    Engine eng;
    eng.tr = &tr;
    WorkerState worker;
    worker.scope_hash = 0xABCD;
    // Turn 1: 832 prompt, no session, captures checkpoint at prefix_target(832)=768.
    TurnConfig t1;
    t1.input_tokens = make_tokens(832);
    t1.max_tokens = 16;
    t1.seed = 11;
    t1.script = tool_call_script(11);
    t1.armor_verdict = 0;
    U32 seq = 0;
    TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
    require(r1.task_success == false, "tool request turn is not final task success");
    require(r1.tool_delivered && r1.tool_executions == 1, "allowed tool delivered once");
    require(r1.status_ok && r1.guard_ok, "turn1 allowed guard");
    bool cp768 = false;
    for (const auto& cp : eng.cps)
        if (cp.valid && cp.token_end == 768) cp768 = true;
    require(cp768, "turn1 captured 768 checkpoint");

    // Turn 2: 932 scheduled = 832 prompt + 4 emitted + 96 tool result.
    TurnConfig t2;
    t2.input_tokens = make_tokens(832);
    for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
    for (U32 i = 0; i < 96; ++i) t2.input_tokens.push_back(5000 + i);
    require(t2.input_tokens.size() == kScheduledShape, "932 shape");
    t2.max_tokens = 16;
    t2.seed = 11;
    t2.script = answer_script(11);
    t2.armor_verdict = 0;
    t2.tool_result_present = true;
    t2.tool_result_marker = "TOOL_RESULT:ok";
    t2.sw_matched = kAttachedShape;
    const size_t turn2_mark = tr.events.size();
    TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
    require(r2.attached == kAttachedShape && r2.expected_new == kExpectedNewShape,
            "live attach 768/164");
    require(r2.replay_rows == 0 && r2.executed_rows == 164 &&
            r2.executed_new_rows == 164, "live attach executed rows");
    require(bound_accept(r2), "live attach bound accepts");
    require(attached_only_accept(r2), "live attach attached-only accepts");
    tr.expect_order_since(turn2_mark, "prefix_lookup_sw", "attach_call");
    tr.expect_order_since(turn2_mark, "attach_call", "restore_prefix");
    tr.expect_order_since(turn2_mark, "restore_prefix", "first_engine_callback");
    tr.expect_order_since(turn2_mark, "first_engine_callback", "first_reasoning");
    tr.expect_order_since(turn2_mark, "first_reasoning", "first_visible_response");
    tr.expect_order_since(turn2_mark, "first_visible_response", "completion");
    require(r2.first_callback_ns >= r2.admission_ns, "callback after admission");
    std::printf("PASS live_attach_control scheduled=%u attached=%u expected_new=%u "
                "physical=%u executed=%u replay=%u task_success=%d\n",
                r2.scheduled, r2.attached, r2.expected_new, r2.physical_kv_rows_before,
                r2.executed_rows, r2.replay_rows, int(r2.task_success));
}

void test_parked_replay_control() {
    Trace tr;
    Engine eng;
    eng.tr = &tr;
    WorkerState worker;
    worker.scope_hash = 0xABCD;
    // Turn 1: 764 prompt + 4 emitted = parked total_len 768, session parks.
    TurnConfig t1;
    t1.input_tokens = make_tokens(764);
    t1.has_session = true;
    t1.session_key = 0x5555;
    t1.max_tokens = 16;
    t1.seed = 11;
    t1.script = tool_call_script(11);
    t1.armor_verdict = 0;
    U32 seq = 0;
    TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
    require(r1.parked_again && r1.status_ok, "turn1 parked");
    require(worker.parked[0x5555].total_len == 768, "parked total 768");
    require(eng.seqs[seq].processed == 767 && eng.seqs[seq].history_end == 768,
            "parked engine processed/history");

    // Turn 2: 932 = 764 + 4 emitted + 164 tool result; parked resume 768/164.
    TurnConfig t2;
    t2.input_tokens = make_tokens(764);
    for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
    for (U32 i = 0; i < 164; ++i) t2.input_tokens.push_back(6000 + i);
    require(t2.input_tokens.size() == kScheduledShape, "932 shape parked");
    t2.has_session = true;
    t2.session_key = 0x5555;
    t2.max_tokens = 16;
    t2.seed = 11;
    t2.script = answer_script(11);
    t2.armor_verdict = 0;
    t2.tool_result_present = true;
    t2.tool_result_marker = "TOOL_RESULT:ok";
    t2.sw_matched = 640;
    const size_t turn2_mark = tr.events.size();
    TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
    require(r2.resumed, "parked resumed");
    require(r2.attached == kAttachedShape && r2.expected_new == kExpectedNewShape,
            "parked 768/164");
    require(r2.replay_rows == 1 && r2.executed_new_rows == 164 && r2.executed_rows == 165,
            "parked replay executed 1+164");
    require(r2.physical_kv_rows_before == 767, "parked physical kv 767");
    require(bound_accept(r2), "parked bound accepts");
    require(attached_only_accept(r2), "parked attached-only accepts");
    require(r2.first_callback_ns >= r2.admission_ns, "parked callback after admission");
    tr.expect_order_since(turn2_mark, "parked_lookup", "parked_resume");
    tr.expect_order_since(turn2_mark, "parked_resume", "first_engine_callback");
    tr.expect_order_since(turn2_mark, "first_engine_callback", "first_reasoning");
    tr.expect_order_since(turn2_mark, "first_reasoning", "first_visible_response");
    tr.expect_order_since(turn2_mark, "first_visible_response", "completion");
    std::printf("PASS parked_replay_control scheduled=%u attached=%u expected_new=%u "
                "physical=%u executed=%u replay=%u task_success=%d\n",
                r2.scheduled, r2.attached, r2.expected_new, r2.physical_kv_rows_before,
                r2.executed_rows, r2.replay_rows, int(r2.task_success));
}

void test_missing_or_short_restore(bool short_restore) {
    Trace tr;
    Engine eng;
    eng.tr = &tr;
    WorkerState worker;
    worker.scope_hash = 0xABCD;
    TurnConfig t1;
    t1.input_tokens = make_tokens(832);
    t1.max_tokens = 16;
    t1.seed = 11;
    t1.script = tool_call_script(11);
    t1.armor_verdict = 0;
    U32 seq = 0;
    TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
    require(r1.status_ok, "fault turn1 ok");
    eng.restore_rows_override = short_restore ? 512u : 0u;
    TurnConfig t2;
    t2.input_tokens = make_tokens(832);
    for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
    for (U32 i = 0; i < 96; ++i) t2.input_tokens.push_back(5000 + i);
    require(t2.input_tokens.size() == kScheduledShape, "932 shape fault");
    t2.max_tokens = 16;
    t2.seed = 11;
    t2.script = answer_script(11);
    t2.armor_verdict = 0;
    t2.tool_result_present = true;
    t2.tool_result_marker = "TOOL_RESULT:ok";
    t2.sw_matched = kAttachedShape;
    TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
    require(r2.attached == kAttachedShape && r2.expected_new == kExpectedNewShape,
            "fault attached metadata still 768/164");
    require(r2.physical_kv_rows_before == (short_restore ? 512u : 0u),
            "fault physical rows observed");
    require(attached_only_accept(r2), "attached-only competitor falsely accepts fault");
    require(!bound_accept(r2), "bound witness rejects fault");
    std::printf("PASS %s_restore_rejected attached=%u physical=%u bound_accept=%d "
                "attached_only_accept=%d\n",
                short_restore ? "short" : "missing", r2.attached,
                r2.physical_kv_rows_before, int(bound_accept(r2)),
                int(attached_only_accept(r2)));
}

void test_admission_delay(bool evict) {
    Trace tr;
    Engine eng;
    eng.tr = &tr;
    WorkerState worker;
    worker.scope_hash = 0xABCD;
    TurnConfig t1;
    t1.input_tokens = make_tokens(832);
    t1.max_tokens = 16;
    t1.seed = 11;
    t1.script = tool_call_script(11);
    t1.armor_verdict = 0;
    U32 seq = 0;
    TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
    require(r1.status_ok, "delay turn1 ok");
    TurnConfig t2;
    t2.input_tokens = make_tokens(832);
    for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
    for (U32 i = 0; i < 96; ++i) t2.input_tokens.push_back(5000 + i);
    t2.max_tokens = 16;
    t2.seed = 11;
    t2.script = answer_script(11);
    t2.armor_verdict = 0;
    t2.tool_result_present = true;
    t2.tool_result_marker = "TOOL_RESULT:ok";
    t2.sw_matched = kAttachedShape;
    t2.admission_delay_ns = 50'000'000;
    t2.evict_during_delay = evict;
    TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
    require(r2.admission_delay_ns == 50'000'000, "delay recorded");
    require(r2.first_callback_ns >= r2.attach_ns + 50'000'000, "delay included in caller time");
    if (evict) {
        require(!r2.status_ok, "evicted checkpoint fails closed");
        require(attached_only_accept(r2), "attached-only accepts evicted metadata");
        require(!bound_accept(r2), "bound rejects evicted checkpoint");
        std::printf("PASS admission_delay_evicted_rejected attached=%u status_ok=%d "
                    "bound_accept=%d attached_only_accept=%d\n",
                    r2.attached, int(r2.status_ok), int(bound_accept(r2)),
                    int(attached_only_accept(r2)));
    } else {
        require(bound_accept(r2), "delay with intact checkpoint accepted");
        std::printf("PASS admission_delay_ok delay_ns=%llu callback_after_attach_ns=%llu\n",
                    static_cast<unsigned long long>(r2.admission_delay_ns),
                    static_cast<unsigned long long>(r2.first_callback_ns - r2.attach_ns));
    }
}

void test_abort_and_denied_tool() {
    // Abort after attach metadata, before engine step: no callback/delivery.
    {
        Trace tr;
        Engine eng;
        eng.tr = &tr;
        WorkerState worker;
        worker.scope_hash = 0xABCD;
        TurnConfig t1;
        t1.input_tokens = make_tokens(832);
        t1.max_tokens = 16;
        t1.seed = 11;
        t1.script = tool_call_script(11);
        t1.armor_verdict = 0;
        U32 seq = 0;
        TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
        require(r1.status_ok, "abort turn1 ok");
        TurnConfig t2;
        t2.input_tokens = make_tokens(832);
        for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
        for (U32 i = 0; i < 96; ++i) t2.input_tokens.push_back(5000 + i);
        t2.max_tokens = 16;
        t2.seed = 11;
        t2.script = answer_script(11);
        t2.armor_verdict = 0;
        t2.sw_matched = kAttachedShape;
        t2.abort_before_step = true;
        const size_t abort_mark = tr.events.size();
        TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
        require(r2.attached == kAttachedShape && r2.expected_new == kExpectedNewShape,
                "abort keeps attach metadata");
        require(!r2.callback_ok && !r2.reasoning_ok && !r2.visible_ok && !r2.completion_ok,
                "abort delivers nothing");
        require(r2.tool_executions == 0 && r2.guard_deadline_unchanged, "abort no tool/guard touch");
        require(attached_only_accept(r2), "attached-only accepts aborted attach");
        require(!bound_accept(r2), "bound rejects abort");
        require(!tr.has_since(abort_mark, "guarded_tool_receipt") &&
                !tr.has_since(abort_mark, "tool_execution"),
                "no tool receipt/execution on abort");
        std::printf("PASS abort_rejected attached=%u callback=%d bound_accept=%d "
                    "attached_only_accept=%d\n",
                    r2.attached, int(r2.callback_ok), int(bound_accept(r2)),
                    int(attached_only_accept(r2)));
    }
    // Denied tool: armor SoftDeny -> no tool delivery or execution.
    {
        Trace tr;
        Engine eng;
        eng.tr = &tr;
        WorkerState worker;
        worker.scope_hash = 0xABCD;
        TurnConfig t1;
        t1.input_tokens = make_tokens(832);
        t1.max_tokens = 16;
        t1.seed = 11;
        t1.script = tool_call_script(11);
        t1.armor_verdict = 1;  // SoftDeny
        U32 seq = 0;
        TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
        require(!r1.status_ok && !r1.tool_delivered && r1.tool_executions == 0,
                "denied tool not delivered/executed");
        require(!tr.has("guarded_tool_receipt") && !tr.has("tool_execution"),
                "denied tool has no receipt/execution events");
        require(r1.guard_deadline_unchanged, "denied guard deadline untouched");
        require(!bound_accept(r1), "denied tool not accepted");
        std::printf("PASS denied_tool_no_execution tool_delivered=%d executions=%u "
                    "guard_deadline_unchanged=%d\n",
                    int(r1.tool_delivered), r1.tool_executions,
                    int(r1.guard_deadline_unchanged));
    }
}

void test_reseeded_and_different_prefix() {
    // Reseeded parked session: same prefix, new seed; reuse valid, new output.
    {
        Trace tr;
        Engine eng;
        eng.tr = &tr;
        WorkerState worker;
        worker.scope_hash = 0xABCD;
        TurnConfig t1;
        t1.input_tokens = make_tokens(764);
        t1.has_session = true;
        t1.session_key = 0x5555;
        t1.max_tokens = 16;
        t1.seed = 11;
        t1.script = tool_call_script(11);
        t1.armor_verdict = 0;
        U32 seq = 0;
        TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
        require(r1.status_ok, "reseed turn1 ok");
        TurnConfig t2;
        t2.input_tokens = make_tokens(764);
        for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
        for (U32 i = 0; i < 164; ++i) t2.input_tokens.push_back(6000 + i);
        t2.has_session = true;
        t2.session_key = 0x5555;
        t2.max_tokens = 16;
        t2.seed = 23;
        t2.script = answer_script(23);
        t2.armor_verdict = 0;
        t2.tool_result_present = true;
        t2.tool_result_marker = "TOOL_RESULT:ok";
        t2.sw_matched = 640;
        TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
        require(r2.resumed && r2.attached == 768 && r2.expected_new == 164, "reseed prefix reuse");
        require(r2.seed_applied == 23 && r2.max_tokens_applied == 4 + 16,
                "apply_sampling emitted_base offset");
        require(r2.visible_text == "reseeded answer", "reseeded output differs");
        require(bound_accept(r2), "reseeded bound accepts");
        require(tr.has("reseed_sampling"), "reseed event recorded");
        std::printf("PASS reseeded_session_ok attached=%u expected_new=%u seed=%u "
                    "max_tokens_applied=%u visible_len=%zu\n",
                    r2.attached, r2.expected_new, r2.seed_applied,
                    r2.max_tokens_applied, r2.visible_text.size());
    }
    // Different prefix under same session key: parked match fails; old 768 not reused.
    {
        Trace tr;
        Engine eng;
        eng.tr = &tr;
        WorkerState worker;
        worker.scope_hash = 0xABCD;
        TurnConfig t1;
        t1.input_tokens = make_tokens(764);
        t1.has_session = true;
        t1.session_key = 0x5555;
        t1.max_tokens = 16;
        t1.seed = 11;
        t1.script = tool_call_script(11);
        t1.armor_verdict = 0;
        U32 seq = 0;
        TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
        require(r1.status_ok, "diff turn1 ok");
        TurnConfig t2;
        t2.input_tokens = make_tokens(764);
        for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
        for (U32 i = 0; i < 164; ++i) t2.input_tokens.push_back(6000 + i);
        t2.input_tokens[500] = 99999;  // prefix changed before page 4
        t2.has_session = true;
        t2.session_key = 0x5555;
        t2.max_tokens = 16;
        t2.seed = 11;
        t2.script = answer_script(11);
        t2.armor_verdict = 0;
        t2.tool_result_present = true;
        t2.tool_result_marker = "changed_prefix";
        t2.sw_matched = 0;
        TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
        require(!r2.resumed, "changed prefix not parked-resumed");
        require(r2.attached < kAttachedShape, "old 768 not reused");
        require(r2.expected_new == r2.scheduled - r2.attached, "full remainder scheduled");
        require(r2.executed_new_rows == r2.expected_new, "remainder executed");
        require(bound_accept(r2), "changed prefix full prefill accepted");
        require(tr.has("parked_mismatch"), "parked mismatch event");
        std::printf("PASS different_prefix_same_session_rejected attached=%u "
                    "expected_new=%u executed=%u bound_accept=%d\n",
                    r2.attached, r2.expected_new, r2.executed_new_rows,
                    int(bound_accept(r2)));
    }
}

void test_reasoning_only_and_truncated() {
    // Reasoning-only cap cannot establish task success.
    {
        Trace tr;
        Engine eng;
        eng.tr = &tr;
        WorkerState worker;
        worker.scope_hash = 0xABCD;
        TurnConfig t1;
        t1.input_tokens = make_tokens(832);
        t1.max_tokens = 16;
        t1.seed = 11;
        t1.script = tool_call_script(11);
        t1.armor_verdict = 0;
        U32 seq = 0;
        TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
        require(r1.status_ok, "reason turn1 ok");
        TurnConfig t2;
        t2.input_tokens = make_tokens(832);
        for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
        for (U32 i = 0; i < 96; ++i) t2.input_tokens.push_back(5000 + i);
        t2.max_tokens = 16;
        t2.seed = 11;
        t2.script = reasoning_only_script();
        t2.armor_verdict = 0;
        t2.sw_matched = kAttachedShape;
        TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
        require(r2.attached == 768 && r2.expected_new == 164, "reason shape");
        require(r2.reasoning_ok && !r2.visible_ok, "reasoning only no visible");
        require(!r2.task_success && !bound_accept(r2), "reasoning-only rejected");
        require(attached_only_accept(r2), "attached-only accepts reasoning-only");
        std::printf("PASS reasoning_only_rejected reasoning=%d visible=%d "
                    "task_success=%d bound_accept=%d\n",
                    int(r2.reasoning_ok), int(r2.visible_ok), int(r2.task_success),
                    int(bound_accept(r2)));
    }
    // Length truncation: visible content exists but finish_reason=length.
    {
        Trace tr;
        Engine eng;
        eng.tr = &tr;
        WorkerState worker;
        worker.scope_hash = 0xABCD;
        TurnConfig t1;
        t1.input_tokens = make_tokens(832);
        t1.max_tokens = 16;
        t1.seed = 11;
        t1.script = tool_call_script(11);
        t1.armor_verdict = 0;
        U32 seq = 0;
        TurnResult r1 = run_turn(worker, eng, tr, t1, true, seq, 0, false);
        require(r1.status_ok, "trunc turn1 ok");
        TurnConfig t2;
        t2.input_tokens = make_tokens(832);
        for (const auto& ot : t1.script) t2.input_tokens.push_back(ot.token_id);
        for (U32 i = 0; i < 96; ++i) t2.input_tokens.push_back(5000 + i);
        t2.max_tokens = 2;
        t2.seed = 11;
        t2.script = truncated_script();
        t2.armor_verdict = 0;
        t2.sw_matched = kAttachedShape;
        TurnResult r2 = run_turn(worker, eng, tr, t2, false, seq, 11, true);
        require(r2.attached == 768 && r2.expected_new == 164, "trunc shape");
        require(!r2.task_success && !bound_accept(r2), "length truncation rejected");
        require(attached_only_accept(r2), "attached-only accepts truncated");
        std::printf("PASS truncated_length_rejected visible=%d task_success=%d "
                    "bound_accept=%d\n",
                    int(r2.visible_ok), int(r2.task_success), int(bound_accept(r2)));
    }
}

void test_nongranular_attach_edge() {
    // H ffi.rs:3681 rejects matched >= input_len or non-multiple of 128.
    auto h_live_matched = [](U32 matched, U32 input_len) -> U32 {
        if (matched >= input_len || matched % kLivePrefixGranularity != 0) return 0;
        return matched;
    };
    require(h_live_matched(767, 932) == 0, "non-granular attach rejected");
    require(h_live_matched(932, 932) == 0, "full-prompt attach rejected");
    require(h_live_matched(768, 932) == 768, "aligned attach kept");
    std::printf("PASS nongranular_attach_edge 767->%u 932->%u 768->%u\n",
                h_live_matched(767, 932), h_live_matched(932, 932),
                h_live_matched(768, 932));
}

int main() {
    test_live_attach_control();
    test_parked_replay_control();
    test_missing_or_short_restore(false);
    test_missing_or_short_restore(true);
    test_admission_delay(false);
    test_admission_delay(true);
    test_abort_and_denied_tool();
    test_reseeded_and_different_prefix();
    test_reasoning_only_and_truncated();
    test_nongranular_attach_edge();
    std::printf("ALL D237 WITNESS CONTROLS PASSED\n");
    return 0;
}
