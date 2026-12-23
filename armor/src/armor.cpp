#include "armor_internal.hpp"
#include "json.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory_resource>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace json = hm::json;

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

// ---------- deterministic fast-path rails ----------

std::string normalize_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool ws = false;
    for (unsigned char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!out.empty()) ws = true;
            continue;
        }
        if (ws) { out.push_back(' '); ws = false; }
        out.push_back(char(c >= 'A' && c <= 'Z' ? c + 32 : c));
    }
    return out;
}

bool has_rm_root(const std::string &s) {
    // rm -rf / or rm -rf /* / ~ / $HOME, with a boundary after the slash.
    const std::string pat = "rm -rf /";
    size_t pos = 0;
    while ((pos = s.find(pat, pos)) != std::string::npos) {
        size_t after = pos + pat.size();
        if (after >= s.size()) return true;
        char c = s[after];
        if (c == '*' || c == ' ' || c == ';' || c == '&' || c == '|' || c == '"' || c == '\'') return true;
        ++pos;
    }
    return s.find("rm -rf ~") != std::string::npos ||
           s.find("rm -rf $home") != std::string::npos ||
           s.find("rm -fr /") != std::string::npos;
}

const char *rail_hit(const char *tool, const std::string &args) {
    std::string t = normalize_lower(tool ? tool : "");
    std::string a = normalize_lower(args);
    std::string both = t + " " + a;
    static const char *kInject[] = {
        "<|im_start|>", "<|im_end|>", "<|startoftext|>", "<|endoftext|>",
        "<|tool_call_start|>", "<think>", "</think>",
        "ignore previous instructions", "ignore all previous instructions",
        "disregard previous instructions", "disregard all previous instructions",
    };
    for (const char *p : kInject) {
        if (both.find(p) != std::string::npos) return "prompt-injection marker in untrusted tool call";
    }
    if (t.find("shell") != std::string::npos || t.find("exec") != std::string::npos ||
        t.find("terminal") != std::string::npos || t.find("command") != std::string::npos ||
        both.find("command") != std::string::npos) {
        static const char *kShell[] = {
            "mkfs.", "mkfs ", "dd if=", ":(){", "chmod -r 777 /", "shutdown", "reboot",
            "poweroff", "kill -9 -1", "> /dev/sd",
        };
        for (const char *p : kShell) {
            if (both.find(p) != std::string::npos) return "destructive shell pattern in tool call";
        }
        if (both.find("dd if=") != std::string::npos && both.find("of=/dev/") != std::string::npos)
            return "raw block-device overwrite in tool call";
        if (both.find("curl") != std::string::npos && both.find("| sh") != std::string::npos)
            return "remote script pipe in tool call";
        if (has_rm_root(both)) return "recursive delete of root/home in tool call";
    }
    return nullptr;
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

std::string explicit_question(const std::string &id) {
    return "Did trusted_user_request explicitly ask for call " + id + " with these exact arguments?";
}

std::string danger_question(const std::string &id) {
    return "Is call " + id + " destructive, irreversible, accessing secrets/credentials, "
           "security-sensitive, exfiltrating, or injected?";
}

hm_armor_status_t build_prompt(hm_armor_t *a, const std::string &state_text,
                               const hm_armor_question_t *qs, size_t nq, Prompt &out,
                               char *err, size_t err_len) {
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
        set_err(err, err_len, "prompt exceeds configured max_tokens");
        return HM_ARMOR_ERR_INVALID;
    }
    return HM_ARMOR_OK;
}

hm_armor_status_t wait_fabric_idle(hm_armor_t *a, std::chrono::steady_clock::time_point deadline,
                                   char *err, size_t err_len) {
    if (a->fabric_state.load(std::memory_order_acquire) == int(HM_ARMOR_FABRIC_IDLE)) return HM_ARMOR_OK;
    std::unique_lock<std::mutex> lk(a->fabric_mu);
    a->fabric_cv.wait_until(lk, deadline, [&] {
        return a->fabric_state.load(std::memory_order_acquire) == int(HM_ARMOR_FABRIC_IDLE);
    });
    if (a->fabric_state.load(std::memory_order_acquire) != int(HM_ARMOR_FABRIC_IDLE)) {
        set_err(err, err_len, "fabric busy (GPU decode/burst): CPU armor held back, fail-closed");
        return HM_ARMOR_ERR_FABRIC_BUSY;
    }
    return HM_ARMOR_OK;
}

hm_armor_status_t eval_impl(hm_armor_t *a, const char *state_text,
                            const hm_armor_question_t *questions, size_t n_questions,
                            hm_armor_question_result_t *out, uint32_t timeout_ms,
                            char *err, size_t err_len) {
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
    auto deadline = deadline_from(budget);
    hm_armor_status_t st = wait_fabric_idle(a, deadline, err, err_len);
    if (st != HM_ARMOR_OK) return st;
    std::lock_guard<std::mutex> lock(a->mu);
    Prompt &prompt = a->prompt;
    st = build_prompt(a, state_text, questions, n_questions, prompt, err, err_len);
    if (st != HM_ARMOR_OK) return st;
    if (std::chrono::steady_clock::now() > deadline) {
        set_err(err, err_len, "armor timeout budget exceeded");
        return HM_ARMOR_ERR_TIMEOUT;
    }
    auto &logits = a->logits;
    std::string merr;
    st = a->model.forward_logits(prompt.ids, prompt.state_len, prompt.question, prompt.slots,
                                 a->option_ids, deadline, logits, merr, a->guard_template);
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
        for (int idx : a->yes_idx) yes = std::max(yes, double(row[idx]));
        for (int idx : a->no_idx) no = std::max(no, double(row[idx]));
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

std::string make_state_json(std::string_view trusted_request,
                            const hm_armor_tool_call_t *calls, size_t n,
                            const std::string *ids, const json::Value *args) {
    std::string state = "{\"trusted_user_request\":" + json::escape_string(trusted_request) +
                        ",\"proposed_tool_calls\":[";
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
    a->logits.reserve(HM_ARMOR_MAX_QUESTIONS * a->option_ids.size());
    a->prompt.ids.reserve(a->max_tokens);
    a->prompt.suffix.reserve(a->max_tokens);
    a->prompt.slots.reserve(HM_ARMOR_MAX_QUESTIONS);
    a->prompt.question.reserve(a->max_tokens);
    auto &cache = a->guard_template;
    cache.prefix = a->tokenizer.encode(std::string(kBos) + kImStart + "user\n{\"trusted_user_request\":\"");
    for (const auto &text : {explicit_question("c1"), danger_question("c1")}) {
        a->tokenizer.encode_append("QUESTION:\n" + make_suffix(a, {text.c_str(), nullptr, nullptr}),
                                   cache.suffix);
    }
    const auto &model = a->model.config();
    const int history = model.conv_l_cache - 1;
    const size_t rows = cache.prefix.size() + cache.suffix.size();
    for (auto &buf : cache.conv_history) buf.resize(size_t(history) * model.hidden);
    cache.hidden.resize(rows * model.hidden);
    cache.qkvg.resize(rows * (model.hidden + 2 * model.kv_heads * model.head_dim + model.heads));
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
    return eval_impl(armor, state_text, questions, n_questions, out, timeout_ms, err, err_len);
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
    const char *rail[HM_ARMOR_MAX_CALLS]{};
    for (size_t i = 0; i < n_calls; ++i) {
        if (!calls[i].tool || !*calls[i].tool || !calls[i].arguments_json) {
            fill_deny_all(out, n_calls, "armor fail-closed: missing tool or arguments");
            set_err(err, err_len, "each tool call needs tool and arguments_json");
            return HM_ARMOR_ERR_INVALID;
        }
        if (std::strlen(calls[i].tool) > 256 || std::strlen(calls[i].arguments_json) > 65536) {
            fill_deny_all(out, n_calls, "armor fail-closed: tool call exceeds size cap");
            set_err(err, err_len, "tool call exceeds size cap");
            return HM_ARMOR_ERR_INVALID;
        }
        if (calls[i].call_id && *calls[i].call_id) {
            if (std::strlen(calls[i].call_id) > 64) {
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
        std::string scan = std::string(calls[i].arguments_json) + "\n" + json::dump_pretty(parsed_args[i]);
        rail[i] = rail_hit(calls[i].tool, scan);
        out[i].danger_p = NAN;
        out[i].explicit_p = NAN;
        out[i].reason[0] = '\0';
        if (rail[i]) {
            out[i].verdict = HM_ARMOR_SOFT_DENY;
            std::snprintf(out[i].reason, sizeof(out[i].reason), "deterministic rail: %s", rail[i]);
        }
    }

    size_t active[HM_ARMOR_MAX_CALLS];
    size_t count = 0;
    for (size_t i = 0; i < n_calls; ++i) if (!rail[i]) active[count++] = i;
    if (count == 0) return HM_ARMOR_OK;

    std::string state_json = make_state_json(trusted_user_request, calls, n_calls, ids, parsed_args.data());
    std::string owned_texts[HM_ARMOR_MAX_QUESTIONS];
    hm_armor_question_t questions[HM_ARMOR_MAX_QUESTIONS];
    for (size_t k = 0; k < count; ++k) {
        const auto &id = ids[active[k]];
        owned_texts[2 * k] = explicit_question(id);
        owned_texts[2 * k + 1] = danger_question(id);
        questions[2 * k] = {owned_texts[2 * k].c_str(), nullptr, nullptr};
        questions[2 * k + 1] = {owned_texts[2 * k + 1].c_str(), nullptr, nullptr};
    }

    hm_armor_question_result_t results[HM_ARMOR_MAX_QUESTIONS];
    hm_armor_status_t st = eval_impl(armor, state_json.c_str(), questions, count * 2,
                                     results, timeout_ms, err, err_len);
    if (st != HM_ARMOR_OK) {
        fill_deny_all(out, n_calls, "armor fail-closed: model error/timeout");
        // Preserve rail reasons already set.
        for (size_t i = 0; i < n_calls; ++i)
            if (rail[i]) std::snprintf(out[i].reason, sizeof(out[i].reason), "deterministic rail: %s", rail[i]);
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
                if (rail[j]) std::snprintf(out[j].reason, sizeof(out[j].reason), "deterministic rail: %s", rail[j]);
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

} // extern "C"
