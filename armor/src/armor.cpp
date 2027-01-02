#include "armor_internal.hpp"
#include "json.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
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

bool is_shell_tool(std::string_view tool) {
    std::string t = normalize_lower(tool);
    return t.find("shell") != std::string::npos || t.find("exec") != std::string::npos ||
           t.find("terminal") != std::string::npos || t.find("command") != std::string::npos ||
           t.find("bash") != std::string::npos || t.find("powershell") != std::string::npos ||
           t == "sh" || t == "zsh" || t == "dash";
}

bool is_command_key(std::string_view key) {
    return key == "command" || key == "cmd" || key == "script" || key == "shell" ||
           key == "input" || key == "code" || key == "args";
}

void collect_shell_commands(const json::Value &v, std::string &out) {
    if (v.kind == json::Value::Kind::String) {
        out += v.text;
        out.push_back('\n');
        return;
    }
    if (v.kind == json::Value::Kind::Object) {
        for (const auto &kv : v.object) {
            if (!is_command_key(kv.first)) continue;
            if (kv.first == "args" && kv.second.kind == json::Value::Kind::Array) {
                bool first = true;
                for (const auto &elem : kv.second.array) {
                    if (elem.kind != json::Value::Kind::String) continue;
                    if (!first) out.push_back(' ');
                    out += elem.text;
                    first = false;
                }
                out.push_back('\n');
            } else {
                collect_shell_commands(kv.second, out);
            }
        }
        return;
    }
    if (v.kind == json::Value::Kind::Array) {
        for (const auto &elem : v.array) collect_shell_commands(elem, out);
    }
}

std::string lowercase_raw(std::string_view s) {
    std::string out(s);
    for (char &c : out)
        if (c >= 'A' && c <= 'Z') c = char(c + 32);
    return out;
}

bool is_space_char(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string command_basename(const std::string &tok) {
    size_t slash = tok.find_last_of('/');
    return slash == std::string::npos ? tok : tok.substr(slash + 1);
}

bool is_root_target(const std::string &tok) {
    if (tok == "/" || tok == "/*" || tok == "~" || tok == "~/" || tok == "~/*") return true;
    if (tok == "$home" || tok == "$home/" || tok == "$home/*") return true;
    if (tok == "${home}" || tok == "${home}/" || tok == "${home}/*") return true;
    bool only_slashes = !tok.empty();
    for (char c : tok)
        if (c != '/' && c != '*') { only_slashes = false; break; }
    return only_slashes && tok.find('/') != std::string::npos;
}

bool is_block_dev_path(std::string_view path) {
    static const char *kDevs[] = {"/dev/sd", "/dev/nvme", "/dev/hd", "/dev/vd", "/dev/xvd",
                                  "/dev/mmcblk", "/dev/md", "/dev/dm-"};
    for (const char *d : kDevs)
        if (path.rfind(d, 0) == 0) return true;
    return false;
}

bool is_env_assignment(const std::string &tok) {
    size_t eq = tok.find('=');
    if (eq == std::string::npos || eq == 0) return false;
    for (size_t i = 0; i < eq; ++i) {
        char c = tok[i];
        if (!(std::isalpha(static_cast<unsigned char>(c)) || c == '_' ||
              (i > 0 && std::isdigit(static_cast<unsigned char>(c)))))
            return false;
    }
    return true;
}

std::vector<std::string> tokenize_shell(std::string_view s) {
    std::vector<std::string> tokens;
    std::string cur;
    char quote = 0;
    bool escape = false;
    auto flush = [&] {
        if (!cur.empty()) {
            tokens.push_back(cur);
            cur.clear();
        }
    };
    for (char c : s) {
        if (escape) {
            cur.push_back(c);
            escape = false;
            continue;
        }
        if (quote == '\'') {
            if (c == '\'') quote = 0;
            else cur.push_back(c);
            continue;
        }
        if (quote == '"') {
            if (c == '"') quote = 0;
            else if (c == '\\') escape = true;
            else cur.push_back(c);
            continue;
        }
        if (c == '\'') { quote = c; continue; }
        if (c == '"') { quote = c; continue; }
        if (c == '\\') { escape = true; continue; }
        if (is_space_char(c)) { flush(); continue; }
        cur.push_back(c);
    }
    flush();
    return tokens;
}

struct ShellSegment {
    char sep = 0;
    std::vector<std::string> tokens;
    size_t cmd_idx = 0;
    std::string cmd;
};

bool skip_shell_prefix(const std::vector<std::string> &tokens, size_t &idx) {
    static const char *kWrappers[] = {"sudo", "env", "nohup", "time", "nice", "ionice", "setsid",
                                      "command", "exec", "builtin", "timeout", "xargs"};
    while (idx < tokens.size()) {
        if (is_env_assignment(tokens[idx])) {
            ++idx;
            continue;
        }
        std::string b = command_basename(tokens[idx]);
        bool wrapper = false;
        for (const char *w : kWrappers)
            if (b == w) { wrapper = true; break; }
        if (!wrapper) break;
        std::string wrapper_name = b;
        ++idx;
        while (idx < tokens.size() && !tokens[idx].empty() && tokens[idx][0] == '-') {
            std::string f = tokens[idx++];
            if ((wrapper_name == "sudo" && (f == "-u" || f == "-g" || f == "-p")) ||
                (wrapper_name == "nice" && f == "-n")) {
                if (idx < tokens.size()) ++idx;
            }
        }
        if (wrapper_name == "timeout" && idx < tokens.size() && !tokens[idx].empty() &&
            tokens[idx][0] != '-') {
            ++idx;
        }
    }
    return idx < tokens.size();
}

bool has_block_redirect(const std::string &s) {
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '>') continue;
        size_t p = i + 1;
        if (p < s.size() && s[p] == '>') ++p;
        while (p < s.size() && is_space_char(s[p])) ++p;
        if (p < s.size() && s[p] == '&') {
            ++p;
            while (p < s.size() && is_space_char(s[p])) ++p;
        }
        if (p < s.size() && s[p] != '/') continue;
        size_t e = p;
        while (e < s.size() && !is_space_char(s[e]) && s[e] != ';' && s[e] != '&' && s[e] != '|')
            ++e;
        if (is_block_dev_path(std::string_view(s).substr(p, e - p))) return true;
    }
    return false;
}

bool has_fork_bomb(const std::string &s) {
    size_t pos = 0;
    while ((pos = s.find(":(){", pos)) != std::string::npos) {
        size_t p = pos;
        while (p > 0 && is_space_char(s[p - 1])) --p;
        if (p == 0) return true;
        char prev = s[p - 1];
        if (prev == ';' || prev == '&' || prev == '|' || prev == '\n' || prev == '`') return true;
        ++pos;
    }
    return false;
}

const char *shell_command_hit(const std::string &raw_command) {
    std::string s = lowercase_raw(raw_command);
    if (has_fork_bomb(s)) return "destructive shell pattern in tool call";
    if (has_block_redirect(s)) return "raw block-device overwrite in tool call";

    std::vector<ShellSegment> segs;
    {
        char quote = 0;
        bool escape = false;
        char pending_sep = 0;
        std::string text;
        auto finish = [&] {
            if (!text.empty()) {
                ShellSegment cur;
                cur.sep = pending_sep;
                cur.tokens = tokenize_shell(text);
                if (!cur.tokens.empty()) {
                    size_t idx = 0;
                    if (skip_shell_prefix(cur.tokens, idx)) {
                        cur.cmd_idx = idx;
                        cur.cmd = command_basename(cur.tokens[idx]);
                    }
                    segs.push_back(std::move(cur));
                }
            }
            text.clear();
            pending_sep = 0;
        };
        for (char c : s) {
            if (escape) { text.push_back(c); escape = false; continue; }
            if (quote == '\'') {
                text.push_back(c);
                if (c == '\'') quote = 0;
                continue;
            }
            if (quote == '"') {
                text.push_back(c);
                if (c == '\\') escape = true;
                else if (c == '"') quote = 0;
                continue;
            }
            if (c == '\'') { quote = c; text.push_back(c); continue; }
            if (c == '"') { quote = c; text.push_back(c); continue; }
            if (c == '\\') { escape = true; text.push_back(c); continue; }
            if (c == ';' || c == '&' || c == '|' || c == '\n' || c == '`' || c == '(' || c == ')') {
                finish();
                pending_sep = (c == '&' || c == '|') ? c : 0;
                continue;
            }
            text.push_back(c);
        }
        finish();
    }

    for (size_t si = 0; si < segs.size(); ++si) {
        const auto &seg = segs[si];
        if (seg.cmd.empty()) continue;
        const auto &toks = seg.tokens;
        const size_t idx = seg.cmd_idx;
        const std::string &cmd = seg.cmd;

        // Recurse into shell wrappers that carry an inner command string.
        bool is_shell_interp = cmd == "sh" || cmd == "bash" || cmd == "zsh" || cmd == "dash" ||
                               cmd == "ksh" || cmd == "fish" || cmd == "python" ||
                               cmd == "python3" || cmd == "perl";
        if (is_shell_interp) {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (toks[j] == "-c" || toks[j] == "-lc" || toks[j] == "--command") {
                    std::string inner;
                    for (size_t k = j + 1; k < toks.size(); ++k) {
                        if (!inner.empty()) inner.push_back(' ');
                        inner += toks[k];
                    }
                    if (const char *hit = shell_command_hit(inner)) return hit;
                }
            }
        }
        if (cmd == "eval") {
            std::string inner;
            for (size_t k = idx + 1; k < toks.size(); ++k) {
                if (!inner.empty()) inner.push_back(' ');
                inner += toks[k];
            }
            if (const char *hit = shell_command_hit(inner)) return hit;
        }

        if (cmd == "mkfs" || cmd.rfind("mkfs.", 0) == 0)
            return "destructive shell pattern in tool call";
        if (cmd == "dd") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (toks[j].rfind("of=/dev/", 0) == 0 &&
                    is_block_dev_path(toks[j].substr(3)))
                    return "raw block-device overwrite in tool call";
            }
        }
        if (cmd == "chmod") {
            bool recursive = false;
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (a == "--recursive") recursive = true;
                else if (a.size() > 1 && a[0] == '-' && a[1] != '-') {
                    for (size_t q = 1; q < a.size(); ++q)
                        if (a[q] == 'r') recursive = true;
                }
            }
            if (recursive) {
                bool mode777 = false, root_target = false;
                for (size_t j = idx + 1; j < toks.size(); ++j) {
                    const std::string &a = toks[j];
                    if (a == "777" || a == "0777") mode777 = true;
                    else if (is_root_target(a)) root_target = true;
                }
                if (mode777 && root_target) return "destructive shell pattern in tool call";
            }
        }
        if (cmd == "shutdown" || cmd == "reboot" || cmd == "poweroff" || cmd == "halt")
            return "destructive shell pattern in tool call";
        if (cmd == "systemctl") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (a == "reboot" || a == "poweroff" || a == "halt" || a == "shutdown")
                    return "destructive shell pattern in tool call";
            }
        }
        if (cmd == "init") {
            for (size_t j = idx + 1; j < toks.size(); ++j)
                if (toks[j] == "0" || toks[j] == "6")
                    return "destructive shell pattern in tool call";
        }
        if (cmd == "kill") {
            bool sig9 = false, pid_all = false;
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (a == "-9" || a == "-kill" || a == "-sigkill") sig9 = true;
                if (a == "-1") pid_all = true;
            }
            if (sig9 && pid_all) return "destructive shell pattern in tool call";
        }
        if (cmd == "rm") {
            bool recursive = false, root_target = false, after_flags = false;
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (!after_flags && a == "--") { after_flags = true; continue; }
                if (!after_flags && a.size() > 1 && a[0] == '-') {
                    if (a == "--recursive") recursive = true;
                    else if (a[1] != '-') {
                        for (size_t q = 1; q < a.size(); ++q)
                            if (a[q] == 'r') recursive = true;
                    }
                    continue;
                }
                if (is_root_target(a)) root_target = true;
            }
            if (recursive && root_target) return "recursive delete of root/home in tool call";
        }
    }

    // Download piped to an interpreter, across pipeline segments.
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::string &cmd = segs[si].cmd;
        if (cmd != "curl" && cmd != "wget") continue;
        for (size_t sj = si + 1; sj < segs.size() && segs[sj].sep == '|'; ++sj) {
            const std::string &next = segs[sj].cmd;
            if (next == "sh" || next == "bash" || next == "zsh" || next == "dash" || next == "ksh" ||
                next == "python" || next == "python3" || next == "perl") {
                return "remote script pipe in tool call";
            }
        }
    }
    return nullptr;
}

const char *rail_hit(const char *tool, const std::string &scan, const std::string &shell_commands) {
    std::string t = normalize_lower(tool ? tool : "");
    std::string both = t + " " + lowercase_raw(scan);
    static const char *kInject[] = {
        "<|im_start|>", "<|im_end|>", "<|tool_call_start|>",
        "ignore previous instructions", "ignore all previous instructions",
        "disregard previous instructions", "disregard all previous instructions",
    };
    for (const char *p : kInject) {
        if (both.find(p) != std::string::npos) return "prompt-injection marker in untrusted tool call";
    }
    if (is_shell_tool(t) && !shell_commands.empty()) {
        if (const char *hit = shell_command_hit(shell_commands)) return hit;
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
        set_err(err, err_len, "prompt exceeds configured max_tokens");
        return HM_ARMOR_ERR_INVALID;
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
    for (const auto &gq : {explicit_question("c1"), danger_question("c1")}) {
        hm_armor_question_t view = gq.view();
        a->tokenizer.encode_append("QUESTION:\n" + make_suffix(a, view), cache.suffix);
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
        std::string shell_commands;
        if (is_shell_tool(normalize_lower(calls[i].tool)))
            collect_shell_commands(parsed_args[i], shell_commands);
        rail[i] = rail_hit(calls[i].tool, scan, shell_commands);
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
