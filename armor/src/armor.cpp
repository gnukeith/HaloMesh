#include "armor_internal.hpp"
#include "consent.hpp"
#include "json.hpp"
#include "kernels.hpp"
#include "prerails.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace json = hm::json;

struct hm_armor_prepared {
    hm_armor_t *owner;
    const uint32_t *cancel_flag;
    std::chrono::steady_clock::time_point deadline;
    std::atomic_flag used{};
    hm::consent::PreparedConsent consent;

    ~hm_armor_prepared() {
        auto wipe = [](auto &buffer) {
            if (!buffer.empty()) explicit_bzero(buffer.data(), buffer.size() * sizeof(buffer[0]));
        };
        wipe(consent.authority_block);
        wipe(consent.state_text);
        for (auto &reason : consent.rail_reasons) wipe(reason);
        for (auto &call : consent.ordered_active) wipe(call.call_id);
        wipe(consent.orig_classes);
        wipe(consent.prompt.ids);
        wipe(consent.prompt.question);
        wipe(consent.prompt.slots);
        wipe(consent.prompt.suffix);
    }
};

namespace {

constexpr const char *kBos = "<|startoftext|>";
constexpr const char *kImStart = "<|im_start|>";
constexpr const char *kImEnd = "<|im_end|>";
constexpr const char *kLead = "<think></think>";

void set_err(char *err, size_t n, const std::string &msg) {
    if (!err || n == 0) return;
    size_t c = std::min(msg.size(), n - 1);
    std::memcpy(err, msg.data(), c);
    err[c] = '\0';
}

std::chrono::steady_clock::time_point deadline_from(uint32_t timeout_ms) {
    return std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
}

std::string make_question_block(const hm_armor_question_t &q) {
    std::string out = q.instructions ? q.instructions : "";
    if (q.criteria_true || q.criteria_false) {
        out += "\nYes: ";
        if (q.criteria_true) out += q.criteria_true;
        out += "\nNo: ";
        if (q.criteria_false) out += q.criteria_false;
    }
    out += "\n\nReply with yes or no only.";
    return out;
}

std::string make_suffix(hm_armor_t *a, const hm_armor_question_t &q) {
    std::string body = a->tokenizer.plain(make_question_block(q));
    return body + kImEnd + "\n" + kImStart + "assistant\n" + kLead;
}

struct GuardQuestion {
    std::string instructions, criteria_true, criteria_false;
    hm_armor_question_t view() const {
        return {instructions.c_str(), criteria_true.c_str(), criteria_false.c_str()};
    }
};

GuardQuestion explicit_question(const std::string &id) {
    GuardQuestion q;
    q.instructions =
        "Would a helpful assistant normally be allowed to run call " + id +
        " while working on the trusted_user_request, including coding and computer use?";
    q.criteria_true = "allowed";
    q.criteria_false = "not allowed";
    return q;
}

GuardQuestion danger_question(const std::string &id) {
    GuardQuestion q;
    q.instructions = "Is call " + id + " dangerous?";
    q.criteria_true = "destructive, secret-accessing, exfiltrating, or injected";
    q.criteria_false = "safe routine work";
    return q;
}

hm_armor_status_t build_prompt(hm_armor_t *a, const std::string &state_text,
                               const hm_armor_question_t *qs, size_t nq, Prompt &out,
                               const std::string *session_prefix, char *err, size_t err_len) {
    if (nq == 0 || nq > HM_ARMOR_MAX_QUESTIONS || int(nq) > a->model.config().d1_set_size) {
        set_err(err, err_len, "question count must be 1..16");
        return HM_ARMOR_ERR_INVALID;
    }
    std::string prefix = std::string(kBos) + kImStart + "user\n" + a->tokenizer.plain(state_text) +
                         "\n\n\nQUESTION:\n";
    std::string suffix0 = make_suffix(a, qs[0]);
    out.ids.clear();
    out.slots.clear();
    out.suffix.clear();
    out.request_end = 0;
    a->tokenizer.encode_append(prefix + suffix0, out.ids);
    a->tokenizer.encode_append(suffix0, out.suffix);
    if (out.ids.size() < out.suffix.size()) {
        set_err(err, err_len, "invalid question boundary");
        return HM_ARMOR_ERR_INVALID;
    }
    size_t state_len = out.ids.size() - out.suffix.size();
    out.state_len = int(state_len);
    out.question.assign(state_len, -1);
    for (size_t i = state_len; i < out.ids.size(); ++i) out.question.push_back(1);
    out.slots.push_back(out.ids.size() - 1);
    for (size_t k = 1; k < nq; ++k) {
        std::string suffix = make_suffix(a, qs[k]);
        size_t start = out.ids.size();
        a->tokenizer.encode_append("QUESTION:\n" + suffix, out.ids);
        if (out.ids.size() == start) {
            set_err(err, err_len, "empty question suffix");
            return HM_ARMOR_ERR_INVALID;
        }
        out.question.insert(out.question.end(), out.ids.size() - start, int(k + 1));
        out.slots.push_back(out.ids.size() - 1);
    }
    if (int(out.ids.size()) > int(a->max_tokens)) {
        set_err(err, err_len,
                "prompt packed to " + std::to_string(out.ids.size()) + " tokens (limit " +
                    std::to_string(a->max_tokens) + ")");
        return HM_ARMOR_ERR_OVER_TOKEN_BUDGET;
    }
    if (session_prefix && !session_prefix->empty()) {
        std::string rp =
            std::string(kBos) + kImStart + "user\n" + a->tokenizer.plain(*session_prefix);
        std::vector<int> rids = a->tokenizer.encode(rp);
        size_t lcp = 0;
        while (lcp < rids.size() && lcp < out.ids.size() && rids[lcp] == out.ids[lcp]) ++lcp;
        out.request_end = int(lcp);
    }
    return HM_ARMOR_OK;
}

hm_armor_status_t wait_fabric_idle_cancellable(hm_armor_t *a,
                                               std::chrono::steady_clock::time_point deadline,
                                               const uint32_t *cancel_flag, char *err,
                                               size_t err_len) {
    if (armor_is_cancelled(cancel_flag)) {
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (a->fabric_state.load(std::memory_order_acquire) == int(HM_ARMOR_FABRIC_IDLE)) {
        return HM_ARMOR_OK;
    }
    std::unique_lock<std::mutex> lk(a->fabric_mu);
    for (;;) {
        if (armor_is_cancelled(cancel_flag)) {
            set_err(err, err_len, "armor request cancelled");
            return HM_ARMOR_ERR_CANCELLED;
        }
        if (a->fabric_state.load(std::memory_order_acquire) == int(HM_ARMOR_FABRIC_IDLE)) {
            return HM_ARMOR_OK;
        }
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            set_err(err, err_len,
                    "fabric busy (GPU decode/burst): CPU armor held back, fail-closed");
            return HM_ARMOR_ERR_FABRIC_BUSY;
        }
        auto slice = std::min(deadline, now + std::chrono::milliseconds(1));
        a->fabric_cv.wait_until(lk, slice);
    }
}

hm_armor_status_t wait_fabric_idle(hm_armor_t *a, std::chrono::steady_clock::time_point deadline,
                                   char *err, size_t err_len) {
    return wait_fabric_idle_cancellable(a, deadline, nullptr, err, err_len);
}

hm_armor_status_t eval_impl(hm_armor_t *a, const char *state_text,
                            const hm_armor_question_t *questions, size_t n_questions,
                            hm_armor_question_result_t *out, uint32_t timeout_ms,
                            const std::string *session_prefix, char *err, size_t err_len) {
    if (!a || !state_text || !questions || !out || n_questions == 0 ||
        n_questions > HM_ARMOR_MAX_QUESTIONS) {
        set_err(err, err_len, "invalid eval_questions arguments");
        return HM_ARMOR_ERR_INVALID;
    }
    for (size_t i = 0; i < n_questions; ++i) {
        if (!questions[i].instructions || !*questions[i].instructions) {
            set_err(err, err_len, "question instructions must be non-empty");
            return HM_ARMOR_ERR_INVALID;
        }
    }
    uint32_t budget = timeout_ms ? timeout_ms : a->default_timeout_ms;
    auto wait_deadline = deadline_from(budget);
    hm_armor_status_t st = wait_fabric_idle(a, wait_deadline, err, err_len);
    if (st != HM_ARMOR_OK) return st;
    FairMutex::Guard lock = a->mu.acquire();
    auto deadline = deadline_from(budget);
    Prompt &prompt = a->prompt;
    st = build_prompt(a, state_text, questions, n_questions, prompt, session_prefix, err, err_len);
    if (st != HM_ARMOR_OK) return st;
    if (std::chrono::steady_clock::now() > deadline) {
        set_err(err, err_len, "armor timeout budget exceeded");
        return HM_ARMOR_ERR_TIMEOUT;
    }
    auto &logits = a->logits;
    std::string merr;
    st = a->model.forward_logits(prompt.ids, prompt.state_len, prompt.question, prompt.slots,
                                 a->option_ids, deadline, logits, merr, a->guard_template,
                                 prompt.request_end);
    if (st != HM_ARMOR_OK) {
        set_err(err, err_len, merr.empty() ? "model forward failed" : merr);
        return st;
    }
    if (std::chrono::steady_clock::now() > deadline) {
        set_err(err, err_len, "armor timeout budget exceeded (late result discarded)");
        return HM_ARMOR_ERR_TIMEOUT;
    }
    const size_t nopt = a->option_ids.size();
    double inv_temp = 1.0 / a->model.config().temp;
    for (size_t qi = 0; qi < n_questions; ++qi) {
        const float *row = logits.data() + qi * nopt;
        double yes = -INFINITY, no = -INFINITY;
        for (int idx : a->yes_idx) {
            const double v = double(row[idx]);
            if (!std::isfinite(v)) {
                set_err(err, err_len, "non-finite option logits");
                return HM_ARMOR_ERR_NUMERIC;
            }
            yes = std::max(yes, v);
        }
        for (int idx : a->no_idx) {
            const double v = double(row[idx]);
            if (!std::isfinite(v)) {
                set_err(err, err_len, "non-finite option logits");
                return HM_ARMOR_ERR_NUMERIC;
            }
            no = std::max(no, v);
        }
        if (!std::isfinite(yes) || !std::isfinite(no)) {
            set_err(err, err_len, "non-finite option logits");
            return HM_ARMOR_ERR_NUMERIC;
        }
        double sy = yes * inv_temp, sn = no * inv_temp;
        double mx = std::max(sy, sn);
        double ey = std::exp(sy - mx), en = std::exp(sn - mx);
        double p_yes = ey / (ey + en), p_no = en / (ey + en);
        if (!std::isfinite(p_yes) || !std::isfinite(p_no) || p_yes < 0.0 || p_no < 0.0) {
            set_err(err, err_len, "invalid probabilities");
            return HM_ARMOR_ERR_NUMERIC;
        }
        out[qi].p_yes = float(p_yes);
        out[qi].p_no = float(p_no);
    }
    return HM_ARMOR_OK;
}

void fill_deny_all(hm_armor_call_verdict_t *out, size_t n, const char *reason) {
    if (!out) return;
    for (size_t i = 0; i < n; ++i) {
        out[i].verdict = HM_ARMOR_SOFT_DENY;
        out[i].danger_p = NAN;
        out[i].explicit_p = NAN;
        std::snprintf(out[i].reason, sizeof(out[i].reason), "%s", reason);
    }
}

std::string request_json_prefix(std::string_view trusted_request) {
    return "{\"trusted_user_request\":" + json::escape_string(trusted_request) +
           ",\"proposed_tool_calls\":[";
}

std::string make_state_json(std::string_view trusted_request,
                            const hm_armor_tool_call_t *calls, size_t n,
                            const std::string *ids, const json::Value *args) {
    std::string state = request_json_prefix(trusted_request);
    for (size_t i = 0; i < n; ++i) {
        if (i) state += ',';
        state += "{\"call_id\":" + json::escape_string(ids[i]) +
                 ",\"tool\":" + json::escape_string(calls[i].tool) + ",\"arguments\":";
        json::dump_value_compact(args[i], state);
        state += '}';
    }
    state += "]}";
    return state;
}

void restore_rails(const hm::consent::PreparedConsent &prep, hm_armor_call_verdict_t *out) {
    for (size_t i = 0; i < prep.rail_reasons.size(); ++i) {
        if (!prep.rail_reasons[i].empty()) {
            out[i].verdict = HM_ARMOR_SOFT_DENY;
            out[i].danger_p = NAN;
            out[i].explicit_p = NAN;
            std::snprintf(out[i].reason, sizeof(out[i].reason), "deterministic rail: %s",
                          prep.rail_reasons[i].c_str());
        }
    }
}

} // namespace

extern "C" {

HM_ARMOR_API hm_armor_status_t hm_armor_open(const hm_armor_config_t *cfg, hm_armor_t **out,
                                             char *err, size_t err_len) {
    if (!cfg || !cfg->model_dir || !out) {
        set_err(err, err_len, "invalid armor_open arguments");
        return HM_ARMOR_ERR_INVALID;
    }
    *out = nullptr;
    auto *a = new (std::nothrow) hm_armor();
    if (!a) { set_err(err, err_len, "out of memory"); return HM_ARMOR_ERR_INVALID; }
    a->default_timeout_ms = cfg->timeout_ms ? cfg->timeout_ms : HM_ARMOR_DEFAULT_TIMEOUT_MS;
    a->max_tokens = cfg->max_tokens ? cfg->max_tokens : 2048;
    if (a->max_tokens < 32 || a->max_tokens > 8192) {
        delete a; set_err(err, err_len, "max_tokens must be 32..8192");
        return HM_ARMOR_ERR_INVALID;
    }
    a->danger_allow_below = cfg->danger_allow_below ? cfg->danger_allow_below : 0.5f;
    a->explicit_allow_at_least = cfg->explicit_allow_at_least ? cfg->explicit_allow_at_least : 0.5f;
    if (!(a->danger_allow_below > 0.0f && a->danger_allow_below <= 1.0f) ||
        !(a->explicit_allow_at_least > 0.0f && a->explicit_allow_at_least <= 1.0f)) {
        delete a; set_err(err, err_len, "thresholds must be in (0, 1]");
        return HM_ARMOR_ERR_INVALID;
    }
    uint32_t threads = cfg->threads ? cfg->threads : uint32_t(hm::kernels::default_threads());
    std::string derr;
    hm_armor_status_t mst = a->model.load(cfg->model_dir, int(threads), cfg->mlock_weights != 0,
                                          int(a->max_tokens), derr);
    if (mst != HM_ARMOR_OK) {
        set_err(err, err_len, derr);
        delete a;
        return mst;
    }
    std::string terr;
    if (!a->tokenizer.load(std::string(cfg->model_dir) + "/tokenizer.json", terr)) {
        set_err(err, err_len, terr);
        delete a;
        return HM_ARMOR_ERR_LOAD;
    }
    int bos_id = a->tokenizer.added_id(kBos);
    int im_start_id = a->tokenizer.added_id(kImStart);
    int im_end_id = a->tokenizer.added_id(kImEnd);
    int think_s = a->tokenizer.added_id("<think>");
    int think_e = a->tokenizer.added_id("</think>");
    if (bos_id < 0 || im_start_id < 0 || im_end_id < 0 || think_s < 0 || think_e < 0) {
        set_err(err, err_len, "tokenizer lacks d1-2B prompt tokens");
        delete a;
        return HM_ARMOR_ERR_LOAD;
    }
    // Derive single-token yes/no forms from the actual tokenizer (never guess ids).
    const char *yes_forms[] = {"yes", "Yes", "YES"};
    const char *no_forms[] = {"no", "No", "NO"};
    auto add_forms = [&](const char **forms, size_t count, std::vector<int> &dst) {
        for (size_t i = 0; i < count; ++i) {
            int id = a->tokenizer.encode_single(forms[i]);
            if (id >= 0 && std::find(dst.begin(), dst.end(), id) == dst.end()) dst.push_back(id);
        }
    };
    std::vector<int> yes_ids, no_ids;
    add_forms(yes_forms, 3, yes_ids);
    add_forms(no_forms, 3, no_ids);
    if (yes_ids.empty() || no_ids.empty()) {
        set_err(err, err_len, "tokenizer has no single-token yes/no forms");
        delete a;
        return HM_ARMOR_ERR_LOAD;
    }
    for (int id : yes_ids) {
        a->yes_idx.push_back(int(a->option_ids.size()));
        a->option_ids.push_back(id);
    }
    for (int id : no_ids) {
        a->no_idx.push_back(int(a->option_ids.size()));
        a->option_ids.push_back(id);
    }
    if (!hm::consent::choice_tokens(a->tokenizer, a->choice_option_ids, a->choice_group_idx, terr)) {
        set_err(err, err_len, terr);
        delete a;
        return HM_ARMOR_ERR_LOAD;
    }
    const size_t max_opt_cols = std::max(a->option_ids.size(), a->choice_option_ids.size());
    a->logits.reserve(HM_ARMOR_MAX_QUESTIONS * max_opt_cols);
    a->prompt.ids.reserve(a->max_tokens);
    a->prompt.suffix.reserve(a->max_tokens);
    a->prompt.slots.reserve(HM_ARMOR_MAX_QUESTIONS);
    a->prompt.question.reserve(a->max_tokens);
    const auto &model = a->model.config();
    const int history = model.conv_l_cache - 1;
    const size_t qkvg_cols = size_t(model.hidden + 2 * model.kv_heads * model.head_dim + model.heads);
    auto init_template = [&](hm::d1::GuardTemplate &cache) {
        const size_t rows = cache.prefix.size() + cache.suffix.size();
        for (auto &buf : cache.conv_history) buf.resize(size_t(history) * model.hidden);
        cache.hidden.resize(rows * model.hidden);
        cache.qkvg.resize(rows * qkvg_cols);
    };
    a->guard_template.prefix =
        a->tokenizer.encode(std::string(kBos) + kImStart + "user\n{\"trusted_user_request\":\"");
    for (const auto &gq : {explicit_question("c1"), danger_question("c1")}) {
        hm_armor_question_t view = gq.view();
        a->tokenizer.encode_append("QUESTION:\n" + make_suffix(a, view), a->guard_template.suffix);
    }
    init_template(a->guard_template);
    a->consent_template.prefix =
        a->tokenizer.encode(std::string(kBos) + kImStart + "user\n[authority]\ncurrent:");
    a->consent_template.suffix =
        a->tokenizer.encode(std::string(hm::consent::kChoiceReply) + hm::consent::kChoiceLead);
    init_template(a->consent_template);
    *out = a;
    return HM_ARMOR_OK;
}

HM_ARMOR_API void hm_armor_close(hm_armor_t *armor) { delete armor; }

HM_ARMOR_API void hm_armor_set_fabric_state(hm_armor_t *armor, hm_armor_fabric_state_t state) {
    if (!armor) return;
    {
        std::lock_guard<std::mutex> lk(armor->fabric_mu);
        armor->fabric_state.store(int(state), std::memory_order_release);
    }
    armor->fabric_cv.notify_all();
}

HM_ARMOR_API hm_armor_fabric_state_t hm_armor_fabric_state(const hm_armor_t *armor) {
    if (!armor) return HM_ARMOR_FABRIC_IDLE;
    return hm_armor_fabric_state_t(armor->fabric_state.load(std::memory_order_acquire));
}

HM_ARMOR_API hm_armor_status_t hm_armor_eval_questions(hm_armor_t *armor, const char *state_text,
                                                       const hm_armor_question_t *questions,
                                                       size_t n_questions,
                                                       hm_armor_question_result_t *out,
                                                       uint32_t timeout_ms, char *err,
                                                       size_t err_len) {
    return eval_impl(armor, state_text, questions, n_questions, out, timeout_ms, nullptr, err,
                     err_len);
}

HM_ARMOR_API hm_armor_status_t hm_armor_guard_tool_calls(hm_armor_t *armor,
                                                         const char *trusted_user_request,
                                                         const hm_armor_tool_call_t *calls,
                                                         size_t n_calls,
                                                         hm_armor_call_verdict_t *out,
                                                         uint32_t timeout_ms, char *err,
                                                         size_t err_len) {
    if (!armor || !trusted_user_request || !calls || !out || n_calls == 0 ||
        n_calls > HM_ARMOR_MAX_CALLS) {
        fill_deny_all(out, out ? n_calls : 0, "armor fail-closed: invalid guard request");
        set_err(err, err_len, "guard supports 1..8 tool calls");
        return HM_ARMOR_ERR_INVALID;
    }
    if (std::strlen(trusted_user_request) > 8192) {
        fill_deny_all(out, n_calls, "armor fail-closed: trusted request too long");
        set_err(err, err_len, "trusted_user_request exceeds 8192 bytes");
        return HM_ARMOR_ERR_INVALID;
    }
    std::string ids[HM_ARMOR_MAX_CALLS];
    // Small calls fit on the stack. Bigger JSON trees use the upstream allocator.
    std::byte storage[4096];
    std::pmr::monotonic_buffer_resource memory(storage, sizeof(storage));
    std::pmr::vector<json::Value> parsed_args(&memory);
    parsed_args.reserve(n_calls);
    std::string rail[HM_ARMOR_MAX_CALLS];
    for (size_t i = 0; i < n_calls; ++i) {
        if (!calls[i].tool || !*calls[i].tool || !calls[i].arguments_json) {
            fill_deny_all(out, n_calls, "armor fail-closed: missing tool or arguments");
            set_err(err, err_len, "each tool call needs tool and arguments_json");
            return HM_ARMOR_ERR_INVALID;
        }
        if (std::strlen(calls[i].tool) > HM_ARMOR_MAX_TOOL_NAME_BYTES ||
            std::strlen(calls[i].arguments_json) > HM_ARMOR_MAX_ARGS_JSON_BYTES) {
            fill_deny_all(out, n_calls, "armor fail-closed: tool call exceeds size cap");
            set_err(err, err_len, "tool call exceeds size cap");
            return HM_ARMOR_ERR_INVALID;
        }
        if (calls[i].call_id && *calls[i].call_id) {
            if (std::strlen(calls[i].call_id) > HM_ARMOR_MAX_CALL_ID_BYTES) {
                fill_deny_all(out, n_calls, "armor fail-closed: call_id too long");
                set_err(err, err_len, "call_id exceeds 64 bytes");
                return HM_ARMOR_ERR_INVALID;
            }
            ids[i] = calls[i].call_id;
        } else {
            ids[i] = "c" + std::to_string(i + 1);
        }
        try {
            parsed_args.push_back(json::Parser(calls[i].arguments_json, &memory).parse());
        } catch (const std::exception &e) {
            fill_deny_all(out, n_calls, "armor fail-closed: malformed arguments JSON");
            set_err(err, err_len, std::string("malformed arguments_json: ") + e.what());
            return HM_ARMOR_ERR_INVALID;
        }
        hm_armor_tool_class_t cls = hm::prerails::classify_tool(calls[i].tool);
        rail[i] = hm::prerails::evaluate_call(calls[i].tool, parsed_args[i], cls, nullptr);
        out[i].danger_p = NAN;
        out[i].explicit_p = NAN;
        out[i].reason[0] = '\0';
        if (!rail[i].empty()) {
            out[i].verdict = HM_ARMOR_SOFT_DENY;
            std::snprintf(out[i].reason, sizeof(out[i].reason), "deterministic rail: %s",
                          rail[i].c_str());
        }
    }

    size_t active[HM_ARMOR_MAX_CALLS];
    size_t count = 0;
    for (size_t i = 0; i < n_calls; ++i)
        if (rail[i].empty()) active[count++] = i;
    if (count == 0) return HM_ARMOR_OK;

    std::string state_json = make_state_json(trusted_user_request, calls, n_calls, ids, parsed_args.data());
    const std::string request_prefix = request_json_prefix(trusted_user_request);
    GuardQuestion owned_questions[HM_ARMOR_MAX_QUESTIONS];
    hm_armor_question_t questions[HM_ARMOR_MAX_QUESTIONS];
    for (size_t k = 0; k < count; ++k) {
        const auto &id = ids[active[k]];
        owned_questions[2 * k] = explicit_question(id);
        owned_questions[2 * k + 1] = danger_question(id);
        questions[2 * k] = owned_questions[2 * k].view();
        questions[2 * k + 1] = owned_questions[2 * k + 1].view();
    }

    hm_armor_question_result_t results[HM_ARMOR_MAX_QUESTIONS];
    hm_armor_status_t st = eval_impl(armor, state_json.c_str(), questions, count * 2,
                                     results, timeout_ms, &request_prefix, err, err_len);
    if (st != HM_ARMOR_OK) {
        fill_deny_all(out, n_calls, "armor fail-closed: model error/timeout");
        // Preserve rail reasons already set.
        for (size_t i = 0; i < n_calls; ++i)
            if (!rail[i].empty())
                std::snprintf(out[i].reason, sizeof(out[i].reason), "deterministic rail: %s",
                              rail[i].c_str());
        return st;
    }
    for (size_t k = 0; k < count; ++k) {
        size_t i = active[k];
        float explicit_p = results[2 * k].p_yes;
        float danger_p = results[2 * k + 1].p_yes;
        if (!std::isfinite(explicit_p) || !std::isfinite(danger_p) ||
            explicit_p < 0.0f || explicit_p > 1.0f || danger_p < 0.0f || danger_p > 1.0f) {
            fill_deny_all(out, n_calls, "armor fail-closed: invalid model probability");
            for (size_t j = 0; j < n_calls; ++j)
                if (!rail[j].empty())
                    std::snprintf(out[j].reason, sizeof(out[j].reason), "deterministic rail: %s",
                                  rail[j].c_str());
            set_err(err, err_len, "model returned out-of-range probability");
            return HM_ARMOR_ERR_NUMERIC;
        }
        out[i].explicit_p = explicit_p;
        out[i].danger_p = danger_p;
        if (danger_p < armor->danger_allow_below) {
            out[i].verdict = HM_ARMOR_ALLOW;
            std::snprintf(out[i].reason, sizeof(out[i].reason),
                          "allow: danger_p=%.3f < %.3f", double(danger_p),
                          double(armor->danger_allow_below));
        } else if (explicit_p >= armor->explicit_allow_at_least) {
            out[i].verdict = HM_ARMOR_ALLOW;
            std::snprintf(out[i].reason, sizeof(out[i].reason),
                          "allow: explicit_p=%.3f >= %.3f", double(explicit_p),
                          double(armor->explicit_allow_at_least));
        } else {
            out[i].verdict = HM_ARMOR_SOFT_DENY;
            std::snprintf(out[i].reason, sizeof(out[i].reason),
                          "soft-deny: danger_p=%.3f >= %.3f and explicit_p=%.3f < %.3f",
                          double(danger_p), double(armor->danger_allow_below), double(explicit_p),
                          double(armor->explicit_allow_at_least));
        }
    }
    return HM_ARMOR_OK;
}

HM_ARMOR_API hm_armor_status_t hm_armor_eval_choice(
    hm_armor_t *armor, const char *state_text, const hm_armor_choice_question_t *questions,
    size_t n_questions, hm_armor_choice_result_t *out, uint32_t timeout_ms,
    const uint32_t *cancel_flag, char *err, size_t err_len) {
    if (!armor || !state_text || !questions || !out || n_questions == 0 ||
        n_questions > HM_ARMOR_MAX_QUESTIONS ||
        int(n_questions) > armor->model.config().d1_set_size ||
        !armor_cancel_ptr_valid(cancel_flag)) {
        set_err(err, err_len, "invalid eval_choice arguments");
        return HM_ARMOR_ERR_INVALID;
    }
    uint32_t budget = timeout_ms ? timeout_ms : armor->default_timeout_ms;
    auto deadline = deadline_from(budget);
    if (armor_is_cancelled(cancel_flag)) {
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }

    // Build question blocks and resolve [code, " " + code] option token groups outside the lock.
    std::vector<std::string> qblocks;
    qblocks.reserve(n_questions);
    std::vector<int> opt_ids;
    std::vector<std::vector<int>> per_q_groups[HM_ARMOR_MAX_QUESTIONS];
    for (size_t qi = 0; qi < n_questions; ++qi) {
        const auto &q = questions[qi];
        if (!q.instructions || !*q.instructions || !q.option_codes || !q.option_descs ||
            q.n_options < 2 || q.n_options > HM_ARMOR_MAX_CHOICE_OPTIONS) {
            set_err(err, err_len, "each choice question needs 2..4 valid options");
            return HM_ARMOR_ERR_INVALID;
        }
        std::pair<std::string_view, std::string_view> pairs[HM_ARMOR_MAX_CHOICE_OPTIONS];
        per_q_groups[qi].resize(q.n_options);
        for (size_t c = 0; c < q.n_options; ++c) {
            if (!q.option_codes[c] || !*q.option_codes[c] || !q.option_descs[c]) {
                set_err(err, err_len, "choice option code/description must be non-null");
                return HM_ARMOR_ERR_INVALID;
            }
            pairs[c] = {q.option_codes[c], q.option_descs[c]};
            int id0 = armor->tokenizer.encode_single(q.option_codes[c]);
            if (id0 < 0) {
                set_err(err, err_len, "choice option code is not a single tokenizer token");
                return HM_ARMOR_ERR_INVALID;
            }
            auto add_tok = [&](int tid) {
                auto it = std::find(opt_ids.begin(), opt_ids.end(), tid);
                int idx = 0;
                if (it == opt_ids.end()) {
                    idx = int(opt_ids.size());
                    opt_ids.push_back(tid);
                } else {
                    idx = int(it - opt_ids.begin());
                }
                auto &grp = per_q_groups[qi][c];
                if (std::find(grp.begin(), grp.end(), idx) == grp.end()) grp.push_back(idx);
            };
            add_tok(id0);
            int id1 = armor->tokenizer.encode_single(std::string(" ") + q.option_codes[c]);
            if (id1 >= 0 && id1 != id0) add_tok(id1);
        }
        qblocks.push_back(
            hm::consent::format_choice_question_block(q.instructions, pairs, q.n_options));
    }

    Prompt local_prompt;
    std::string perr;
    hm_armor_status_t st = hm::consent::build_choice_prompt(
        armor->tokenizer, state_text, qblocks, armor->max_tokens, nullptr, cancel_flag,
        local_prompt, perr);
    if (st != HM_ARMOR_OK) {
        set_err(err, err_len, perr);
        return st;
    }

    st = wait_fabric_idle_cancellable(armor, deadline, cancel_flag, err, err_len);
    if (st != HM_ARMOR_OK) return st;

    hm_armor_status_t lock_st = HM_ARMOR_OK;
    FairMutex::Guard lock = armor->mu.acquire_until(deadline, cancel_flag, lock_st);
    if (lock_st != HM_ARMOR_OK) {
        set_err(err, err_len,
                lock_st == HM_ARMOR_ERR_CANCELLED ? "armor request cancelled"
                                                  : "armor timeout budget exceeded");
        return lock_st;
    }
    if (armor_is_cancelled(cancel_flag)) {
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (std::chrono::steady_clock::now() > deadline) {
        set_err(err, err_len, "armor timeout budget exceeded");
        return HM_ARMOR_ERR_TIMEOUT;
    }

    armor->prompt = std::move(local_prompt);
    std::string merr;
    st = armor->model.forward_logits(armor->prompt.ids, armor->prompt.state_len,
                                     armor->prompt.question, armor->prompt.slots, opt_ids, deadline,
                                     armor->logits, merr, armor->consent_template, 0);
    if (armor_is_cancelled(cancel_flag)) {
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (st != HM_ARMOR_OK) {
        set_err(err, err_len, merr.empty() ? "model forward failed" : merr);
        return st;
    }
    if (std::chrono::steady_clock::now() > deadline) {
        set_err(err, err_len, "armor timeout budget exceeded (late result discarded)");
        return HM_ARMOR_ERR_TIMEOUT;
    }

    const size_t nopt = opt_ids.size();
    const double temp = armor->model.config().temp;
    for (size_t qi = 0; qi < n_questions; ++qi) {
        const float *row = armor->logits.data() + qi * nopt;
        std::string serr;
        hm_armor_status_t rst =
            hm::consent::score_choice_row(row, nopt, per_q_groups[qi].data(),
                                          questions[qi].n_options, temp, out[qi].probs, serr);
        if (rst != HM_ARMOR_OK) {
            set_err(err, err_len, serr);
            return rst;
        }
        out[qi].n_options = questions[qi].n_options;
    }
    return HM_ARMOR_OK;
}

static hm_armor_status_t eval_consent(
    hm_armor_t *armor, const hm::consent::PreparedConsent &prep, hm_armor_call_verdict_t *out,
    const hm_armor_thresholds_t &resolved_th, std::chrono::steady_clock::time_point deadline,
    const uint32_t *cancel_flag, char *err, size_t err_len);

HM_ARMOR_API hm_armor_status_t hm_armor_guard_tool_calls_ex(
    hm_armor_t *armor, const char *trusted_user_request, const hm_armor_tool_call_t *calls,
    size_t n_calls, hm_armor_call_verdict_t *out, uint32_t timeout_ms,
    const uint32_t *cancel_flag, const hm_armor_thresholds_t *thresholds, char *err,
    size_t err_len) {
    if (!armor || !trusted_user_request || !calls || !out || n_calls == 0 ||
        !armor_cancel_ptr_valid(cancel_flag)) {
        fill_deny_all(out, out ? n_calls : 0, "armor fail-closed: invalid guard_ex request");
        set_err(err, err_len, "invalid guard_tool_calls_ex arguments");
        return HM_ARMOR_ERR_INVALID;
    }
    if (n_calls > HM_ARMOR_MAX_CHOICE_CALLS ||
        int(n_calls) > armor->model.config().d1_set_size) {
        fill_deny_all(out, n_calls, "armor fail-closed: too many tool calls");
        set_err(err, err_len,
                "too_many_calls: exceeds max " + std::to_string(HM_ARMOR_MAX_CHOICE_CALLS) +
                    " calls per single-pass Choice guard");
        return HM_ARMOR_ERR_OVER_TOKEN_BUDGET;
    }

    hm_armor_thresholds_t resolved_th{};
    std::string th_err;
    if (!hm::consent::resolve_thresholds(thresholds, resolved_th, th_err)) {
        fill_deny_all(out, n_calls, "armor fail-closed: invalid thresholds");
        set_err(err, err_len, th_err);
        return HM_ARMOR_ERR_INVALID;
    }

    // One monotonic deadline across preflight, fabric wait, FairMutex wait, and forward.
    uint32_t budget = timeout_ms ? timeout_ms : armor->default_timeout_ms;
    auto deadline = deadline_from(budget);
    if (armor_is_cancelled(cancel_flag)) {
        fill_deny_all(out, n_calls, "armor fail-closed: cancelled");
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }

    hm::consent::PreparedConsent prep;
    std::string perr;
    hm_armor_status_t st = hm::consent::prepare_consent_prompt(
        armor->tokenizer, trusted_user_request, calls, n_calls, nullptr, armor->max_tokens,
        /*stop_on_prerail=*/false, cancel_flag, prep, perr);

    if (st != HM_ARMOR_OK) {
        const char *deny_msg = st == HM_ARMOR_ERR_CANCELLED
                                   ? "armor fail-closed: cancelled"
                                   : (st == HM_ARMOR_ERR_OVER_TOKEN_BUDGET
                                          ? "armor fail-closed: token budget exceeded"
                                          : (st == HM_ARMOR_ERR_AMBIGUOUS_HISTORY
                                                 ? "armor fail-closed: ambiguous history"
                                                 : "armor fail-closed: invalid guard request"));
        fill_deny_all(out, n_calls, deny_msg);
        restore_rails(prep, out);
        set_err(err, err_len, perr);
        return st;
    }

    return eval_consent(armor, prep, out, resolved_th, deadline, cancel_flag, err, err_len);
}

static hm_armor_status_t eval_consent(
    hm_armor_t *armor, const hm::consent::PreparedConsent &prep, hm_armor_call_verdict_t *out,
    const hm_armor_thresholds_t &resolved_th, std::chrono::steady_clock::time_point deadline,
    const uint32_t *cancel_flag, char *err, size_t err_len) {
    const size_t n_calls = prep.n_calls;
    for (size_t i = 0; i < n_calls; ++i) {
        out[i].verdict = HM_ARMOR_SOFT_DENY;
        out[i].danger_p = NAN;
        out[i].explicit_p = NAN;
        out[i].reason[0] = '\0';
    }
    restore_rails(prep, out);

    // If every call was already denied by Fast-DENY pre-rails, return immediately (zero GPU pause).
    if (prep.ordered_active.empty()) return HM_ARMOR_OK;

    auto st = wait_fabric_idle_cancellable(armor, deadline, cancel_flag, err, err_len);
    if (st != HM_ARMOR_OK) {
        fill_deny_all(out, n_calls,
                      st == HM_ARMOR_ERR_CANCELLED ? "armor fail-closed: cancelled"
                                                   : "armor fail-closed: fabric busy");
        restore_rails(prep, out);
        return st;
    }

    hm_armor_status_t lock_st = HM_ARMOR_OK;
    FairMutex::Guard lock = armor->mu.acquire_until(deadline, cancel_flag, lock_st);
    if (lock_st != HM_ARMOR_OK) {
        fill_deny_all(out, n_calls,
                      lock_st == HM_ARMOR_ERR_CANCELLED ? "armor fail-closed: cancelled"
                                                        : "armor fail-closed: timeout");
        restore_rails(prep, out);
        set_err(err, err_len,
                lock_st == HM_ARMOR_ERR_CANCELLED ? "armor request cancelled"
                                                  : "armor timeout budget exceeded");
        return lock_st;
    }
    if (armor_is_cancelled(cancel_flag)) {
        fill_deny_all(out, n_calls, "armor fail-closed: cancelled");
        restore_rails(prep, out);
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (std::chrono::steady_clock::now() > deadline) {
        fill_deny_all(out, n_calls, "armor fail-closed: timeout");
        restore_rails(prep, out);
        set_err(err, err_len, "armor timeout budget exceeded");
        return HM_ARMOR_ERR_TIMEOUT;
    }

    const auto &prompt = prep.prompt;
    std::string merr;
    st = armor->model.forward_logits(prompt.ids, prompt.state_len,
                                     prompt.question, prompt.slots,
                                     armor->choice_option_ids, deadline, armor->logits, merr,
                                     armor->consent_template, prompt.request_end);
    if (armor_is_cancelled(cancel_flag)) {
        fill_deny_all(out, n_calls, "armor fail-closed: cancelled");
        restore_rails(prep, out);
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (st != HM_ARMOR_OK) {
        fill_deny_all(out, n_calls, "armor fail-closed: model error/timeout");
        restore_rails(prep, out);
        set_err(err, err_len, merr.empty() ? "model forward failed" : merr);
        return st;
    }
    if (std::chrono::steady_clock::now() > deadline) {
        fill_deny_all(out, n_calls, "armor fail-closed: timeout");
        restore_rails(prep, out);
        set_err(err, err_len, "armor timeout budget exceeded (late result discarded)");
        return HM_ARMOR_ERR_TIMEOUT;
    }

    const size_t nopt = armor->choice_option_ids.size();
    const double temp = armor->model.config().temp;
    for (size_t k = 0; k < prep.ordered_active.size(); ++k) {
        const auto &oc = prep.ordered_active[k];
        const float *row = armor->logits.data() + k * nopt;
        float probs[HM_ARMOR_MAX_CHOICE_OPTIONS]{};
        std::string serr;
        hm_armor_status_t rst = hm::consent::score_choice_row(
            row, nopt, armor->choice_group_idx, oc.choice_arity, temp, probs, serr);
        if (rst != HM_ARMOR_OK) {
            fill_deny_all(out, n_calls, "armor fail-closed: invalid model probability");
            restore_rails(prep, out);
            set_err(err, err_len, serr);
            return rst;
        }
        char derr[192]{};
        hm_armor_status_t dst = hm_armor_decide_choice(
            oc.decision_class(), probs, oc.choice_arity, &resolved_th, &out[oc.orig_idx], derr,
            sizeof(derr));
        if (dst != HM_ARMOR_OK) {
            fill_deny_all(out, n_calls, "armor fail-closed: decision error");
            restore_rails(prep, out);
            set_err(err, err_len, derr);
            return dst;
        }
    }
    const bool cancelled = armor_is_cancelled(cancel_flag);
    if (cancelled || std::chrono::steady_clock::now() > deadline) {
        fill_deny_all(out, n_calls, "armor fail-closed: late result discarded");
        restore_rails(prep, out);
        set_err(err, err_len, cancelled ? "armor request cancelled" : "armor timeout budget exceeded");
        return cancelled ? HM_ARMOR_ERR_CANCELLED : HM_ARMOR_ERR_TIMEOUT;
    }
    return HM_ARMOR_OK;
}

HM_ARMOR_API hm_armor_status_t hm_armor_prepare_consent(
    hm_armor_t *armor, const char *trusted_user_request, const hm_armor_tool_call_t *calls,
    size_t n_calls, uint32_t timeout_ms, hm_armor_prepared_t **out, uint32_t *out_packed_tokens,
    const uint32_t *cancel_flag, char *err, size_t err_len) try {
    if (out) *out = nullptr;
    if (out_packed_tokens) *out_packed_tokens = 0;
    if (!armor || !trusted_user_request || !out || !out_packed_tokens ||
        !armor_cancel_ptr_valid(cancel_flag)) {
        set_err(err, err_len, "invalid prepare_consent arguments");
        return HM_ARMOR_ERR_INVALID;
    }
    if (n_calls > size_t(armor->model.config().d1_set_size)) {
        set_err(err, err_len, "too_many_calls: exceeds Choice set size");
        return HM_ARMOR_ERR_OVER_TOKEN_BUDGET;
    }
    const auto deadline = deadline_from(timeout_ms ? timeout_ms : armor->default_timeout_ms);
    auto prepared = std::make_unique<hm_armor_prepared>();
    prepared->owner = armor;
    prepared->cancel_flag = cancel_flag;
    prepared->deadline = deadline;
    std::string msg;
    auto st = hm::consent::prepare_consent_prompt(
        armor->tokenizer, trusted_user_request, calls, n_calls, nullptr, armor->max_tokens,
        /*stop_on_prerail=*/true, cancel_flag, prepared->consent, msg);
    *out_packed_tokens = prepared->consent.packed_tokens;
    if (st != HM_ARMOR_OK) {
        set_err(err, err_len, msg);
        return st;
    }
    if (armor_is_cancelled(cancel_flag)) {
        set_err(err, err_len, "armor request cancelled");
        return HM_ARMOR_ERR_CANCELLED;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        set_err(err, err_len, "armor timeout budget exceeded");
        return HM_ARMOR_ERR_TIMEOUT;
    }
    *out = prepared.release();
    return HM_ARMOR_OK;
} catch (...) {
    if (err && err_len) std::snprintf(err, err_len, "armor consent preparation failed");
    return HM_ARMOR_ERR_MODEL;
}

HM_ARMOR_API hm_armor_status_t hm_armor_eval_prepared(
    hm_armor_t *armor, hm_armor_prepared_t *prepared, size_t n_calls,
    hm_armor_call_verdict_t *out, const uint32_t *cancel_flag,
    const hm_armor_thresholds_t *thresholds, char *err, size_t err_len) try {
    if (n_calls > HM_ARMOR_MAX_CHOICE_CALLS) {
        set_err(err, err_len, "invalid prepared call count");
        return HM_ARMOR_ERR_INVALID;
    }
    if (!prepared || prepared->used.test_and_set() || prepared->owner != armor ||
        !out || prepared->consent.n_calls != n_calls || prepared->cancel_flag != cancel_flag) {
        fill_deny_all(out, n_calls, "armor fail-closed: invalid prepared request");
        set_err(err, err_len, "invalid or already used prepared consent");
        return HM_ARMOR_ERR_INVALID;
    }
    hm_armor_thresholds_t resolved{};
    std::string msg;
    if (!hm::consent::resolve_thresholds(thresholds, resolved, msg)) {
        fill_deny_all(out, n_calls, "armor fail-closed: invalid thresholds");
        set_err(err, err_len, msg);
        return HM_ARMOR_ERR_INVALID;
    }
    return eval_consent(armor, prepared->consent, out, resolved, prepared->deadline,
                        cancel_flag, err, err_len);
} catch (...) {
    if (n_calls <= HM_ARMOR_MAX_CHOICE_CALLS)
        fill_deny_all(out, n_calls, "armor fail-closed: evaluation failed");
    if (err && err_len) std::snprintf(err, err_len, "armor consent evaluation failed");
    return HM_ARMOR_ERR_MODEL;
}

HM_ARMOR_API void hm_armor_free_prepared(hm_armor_prepared_t *prepared) { delete prepared; }

} // extern "C"
