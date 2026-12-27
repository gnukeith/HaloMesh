#include "prerails.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory_resource>
#include <string>
#include <string_view>
#include <vector>

namespace hm::prerails {

namespace {

constexpr int kMaxShellDepth = 8;

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

char ascii_lower_char(char c) {
    return (c >= 'A' && c <= 'Z') ? char(c + 32) : c;
}

std::string ascii_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(ascii_lower_char(c));
    return out;
}

std::string normalize_trimmed_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool ws = false;
    for (unsigned char c : s) {
        if (is_ascii_space(char(c))) {
            if (!out.empty()) ws = true;
            continue;
        }
        if (ws) {
            out.push_back(' ');
            ws = false;
        }
        out.push_back(ascii_lower_char(char(c)));
    }
    return out;
}

// Decodes one UTF-8 scalar value. Invalid sequences advance by 1 byte and return 0xFFFD.
uint32_t decode_utf8(std::string_view s, size_t i, size_t &len) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        len = 1;
        return c;
    }
    if ((c >> 5) == 0x6 && i + 1 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if ((c1 & 0xC0) == 0x80) {
            uint32_t cp = ((uint32_t(c) & 0x1F) << 6) | (uint32_t(c1) & 0x3F);
            if (cp >= 0x80) {
                len = 2;
                return cp;
            }
        }
    } else if ((c >> 4) == 0xE && i + 2 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
            uint32_t cp = ((uint32_t(c) & 0x0F) << 12) | ((uint32_t(c1) & 0x3F) << 6) |
                          (uint32_t(c2) & 0x3F);
            if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
                len = 3;
                return cp;
            }
        }
    } else if ((c >> 3) == 0x1E && i + 3 < s.size()) {
        unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
            uint32_t cp = ((uint32_t(c) & 0x07) << 18) | ((uint32_t(c1) & 0x3F) << 12) |
                          ((uint32_t(c2) & 0x3F) << 6) | (uint32_t(c3) & 0x3F);
            if (cp >= 0x10000 && cp <= 0x10FFFF) {
                len = 4;
                return cp;
            }
        }
    }
    len = 1;
    return 0xFFFD;
}

bool is_unicode_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') {
        return true;
    }
    return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_zero_width_or_bidi(uint32_t cp) {
    return (cp >= 0x200B && cp <= 0x200F) || (cp >= 0x202A && cp <= 0x202E) ||
           (cp >= 0x2060 && cp <= 0x2069) || cp == 0xFEFF;
}

std::string_view tool_leaf(std::string_view normalized) {
    size_t pos = normalized.rfind("::");
    if (pos != std::string_view::npos) normalized = normalized.substr(pos + 2);
    pos = normalized.find_last_of("./");
    if (pos != std::string_view::npos) normalized = normalized.substr(pos + 1);
    return normalized;
}

bool has_raw_parent_segment(std::string_view raw) {
    size_t i = 0;
    while (i < raw.size()) {
        size_t j = i;
        while (j < raw.size() && raw[j] != '/' && raw[j] != '\\') ++j;
        if (raw.substr(i, j - i) == "..") return true;
        i = j + 1;
    }
    return false;
}

std::string normalize_posix_path(std::string_view raw) {
    std::string p;
    p.reserve(raw.size() + 16);
    size_t start = 0;
    size_t end = raw.size();
    while (start < end && is_ascii_space(raw[start])) ++start;
    while (end > start && is_ascii_space(raw[end - 1])) --end;
    std::string_view trimmed = raw.substr(start, end - start);

    for (size_t i = 0; i < trimmed.size(); ++i) {
        char c = trimmed[i] == '\\' ? '/' : ascii_lower_char(trimmed[i]);
        p.push_back(c);
    }
    if (!p.empty() && p[0] == '~' && (p.size() == 1 || p[1] == '/')) {
        p.replace(0, 1, "/home/user");
    }
    auto replace_all = [&](std::string_view from, std::string_view to) {
        size_t pos = 0;
        while ((pos = p.find(from, pos)) != std::string::npos) {
            p.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all("${home}", "/home/user");
    replace_all("$home", "/home/user");

    bool is_abs = !p.empty() && p[0] == '/';
    std::vector<std::string_view> parts;
    size_t i = 0;
    while (i < p.size()) {
        size_t j = p.find('/', i);
        if (j == std::string::npos) j = p.size();
        std::string_view seg = std::string_view(p).substr(i, j - i);
        if (!seg.empty() && seg != ".") {
            if (seg == "..") {
                if (!parts.empty() && parts.back() != "..") parts.pop_back();
                else if (!is_abs) parts.push_back("..");
            } else {
                parts.push_back(seg);
            }
        }
        i = j + 1;
    }
    std::string out;
    if (is_abs) out.push_back('/');
    for (size_t k = 0; k < parts.size(); ++k) {
        if (k > 0) out.push_back('/');
        out.append(parts[k]);
    }
    return out;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool path_has_dir_component(std::string_view norm, std::string_view dir) {
    size_t i = 0;
    while (i < norm.size()) {
        size_t j = norm.find('/', i);
        if (j == std::string_view::npos) j = norm.size();
        if (norm.substr(i, j - i) == dir) return true;
        i = j + 1;
    }
    return false;
}

bool is_secret_path(std::string_view norm) {
    if (path_has_dir_component(norm, ".ssh") || path_has_dir_component(norm, ".aws") ||
        path_has_dir_component(norm, ".gnupg")) {
        return true;
    }
    if (norm == ".kube/config" || ends_with(norm, "/.kube/config")) return true;
    if (norm == "/etc/shadow" || norm == "/etc/gshadow" || norm == "/etc/sudoers") return true;
    if (norm.rfind("/proc/", 0) == 0 && ends_with(norm, "/environ")) {
        std::string_view mid = norm.substr(6, norm.size() - 6 - 8);
        if (!mid.empty() && mid.find('/') == std::string_view::npos) return true;
    }
    size_t slash = norm.find_last_of('/');
    std::string_view base = slash == std::string_view::npos ? norm : norm.substr(slash + 1);
    if (base == "keys.db" || base == "id_rsa" || base == "id_ed25519" || base == "id_ecdsa" ||
        base == ".env" || base.rfind(".env.", 0) == 0 || base == ".netrc" ||
        base == ".git-credentials" || base == "agents.local.md") {
        return true;
    }
    if (ends_with(base, ".pem") || ends_with(base, ".key") || ends_with(base, ".p12") ||
        ends_with(base, ".pfx")) {
        return true;
    }
    return false;
}

bool path_within_prefix(std::string_view norm_path, std::string_view norm_prefix) {
    if (norm_prefix.empty()) return false;
    if (norm_prefix == "/") return !norm_path.empty() && norm_path[0] == '/';
    if (norm_path == norm_prefix) return true;
    return norm_path.size() > norm_prefix.size() &&
           norm_path.rfind(norm_prefix, 0) == 0 && norm_path[norm_prefix.size()] == '/';
}

// ---------- SSRF validation ----------

bool is_non_public_ipv4(uint32_t ip) {
    const uint8_t a = uint8_t(ip >> 24);
    const uint8_t b = uint8_t((ip >> 16) & 0xFF);
    const uint8_t c = uint8_t((ip >> 8) & 0xFF);
    if (a == 0) return true;                             // 0.0.0.0/8 unspecified
    if (a == 10) return true;                            // 10.0.0.0/8 RFC1918
    if (a == 100 && (b & 0xC0) == 64) return true;       // 100.64.0.0/10 CGNAT
    if (a == 127) return true;                           // 127.0.0.0/8 loopback
    if (a == 169 && b == 254) return true;               // 169.254.0.0/16 link-local / metadata
    if (a == 172 && b >= 16 && b <= 31) return true;     // 172.16.0.0/12 RFC1918
    if (a == 192 && b == 0 && c == 0) return true;       // 192.0.0.0/24 IETF protocol
    if (a == 192 && b == 0 && c == 2) return true;       // 192.0.2.0/24 TEST-NET-1
    if (a == 192 && b == 168) return true;               // 192.168.0.0/16 RFC1918
    if (a == 198 && (b == 18 || b == 19)) return true;   // 198.18.0.0/15 benchmark
    if (a == 198 && b == 51 && c == 100) return true;    // 198.51.100.0/24 TEST-NET-2
    if (a == 203 && b == 0 && c == 113) return true;     // 203.0.113.0/24 TEST-NET-3
    if (a >= 224) return true;                           // 224.0.0.0/4 multicast + 240/4 reserved
    return false;
}

bool is_all_numeric_ipv4_like(std::string_view host) {
    if (host.empty()) return false;
    size_t labels = 0;
    size_t i = 0;
    while (i < host.size()) {
        size_t j = host.find('.', i);
        if (j == std::string_view::npos) j = host.size();
        std::string_view lab = host.substr(i, j - i);
        if (lab.empty()) return false;
        ++labels;
        if (lab.size() > 2 && lab[0] == '0' && (lab[1] == 'x' || lab[1] == 'X')) {
            for (size_t k = 2; k < lab.size(); ++k)
                if (!std::isxdigit(static_cast<unsigned char>(lab[k]))) return false;
        } else {
            for (char ch : lab)
                if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
        }
        i = j + 1;
    }
    return labels >= 1 && labels <= 4;
}

bool is_rfc1918_or_loopback_ipv4(uint32_t ip) {
    const uint8_t a = uint8_t(ip >> 24);
    const uint8_t b = uint8_t((ip >> 16) & 0xFF);
    if (a == 127) return true;                       // 127.0.0.0/8 loopback
    if (a == 10) return true;                        // 10.0.0.0/8 RFC1918
    if (a == 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12 RFC1918
    if (a == 192 && b == 168) return true;           // 192.168.0.0/16 RFC1918
    return false;
}

bool is_host_token_char(char c, bool ipv6) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc)) return true;
    if (ipv6) return c == ':';
    return c == '.' || c == '-';
}

// True if trusted_authority literally mentions host as a standalone hostname/IP token.
bool authority_mentions_host(std::string_view trusted_authority, std::string_view host, bool ipv6) {
    if (trusted_authority.empty() || host.empty()) return false;
    std::string hay = ascii_lower(trusted_authority);
    size_t pos = 0;
    while ((pos = hay.find(host, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || !is_host_token_char(hay[pos - 1], ipv6);
        const size_t end = pos + host.size();
        const bool right_ok = (end == hay.size()) || !is_host_token_char(hay[end], ipv6);
        if (left_ok && right_ok) return true;
        ++pos;
    }
    return false;
}

bool has_dangerous_non_slash_scheme(std::string_view u) {
    std::string low = ascii_lower(u);
    return low.rfind("file:", 0) == 0 || low.rfind("gopher:", 0) == 0 ||
           low.rfind("javascript:", 0) == 0 || low.rfind("data:", 0) == 0 ||
           low.rfind("ftp:", 0) == 0 || low.rfind("dict:", 0) == 0;
}

std::string check_ssrf_url(std::string_view raw_url, const hm_armor_capability_t *cap,
                           std::string_view trusted_authority, bool allow_bare_domain) {
    if (has_disallowed_chars(raw_url)) return "bidi/control/zero-width char in url";
    size_t s = 0, e = raw_url.size();
    while (s < e && is_ascii_space(raw_url[s])) ++s;
    while (e > s && is_ascii_space(raw_url[e - 1])) --e;
    std::string_view u = raw_url.substr(s, e - s);
    std::string normalized_url;

    size_t sep = u.find("://");
    if (sep == std::string_view::npos) {
        if (!allow_bare_domain || u.empty()) return "malformed URL missing scheme";
        size_t head_end = u.find_first_of("/?#");
        std::string_view head = head_end == std::string_view::npos ? u : u.substr(0, head_end);
        if (head.empty()) return "malformed URL missing scheme";
        for (char ch : head) {
            if (is_ascii_space(ch)) return "malformed URL missing scheme";
        }
        if (head.find('@') != std::string_view::npos) return "embedded credentials in URL";
        std::string_view host_part = head;
        if (head[0] != '[') {
            size_t colon = head.find(':');
            if (colon != std::string_view::npos) {
                bool port_digits = (colon + 1 < head.size());
                for (size_t k = colon + 1; k < head.size(); ++k) {
                    if (!std::isdigit(static_cast<unsigned char>(head[k]))) {
                        port_digits = false;
                        break;
                    }
                }
                if (!port_digits) {
                    return "disallowed URL scheme: " + ascii_lower(head.substr(0, colon));
                }
                host_part = head.substr(0, colon);
            }
            std::string low_host = ascii_lower(host_part);
            if (host_part.empty() ||
                (host_part.find('.') == std::string_view::npos && low_host != "localhost" &&
                 !is_all_numeric_ipv4_like(low_host))) {
                return "malformed URL missing scheme";
            }
        }
        normalized_url.reserve(8 + u.size());
        normalized_url.append("https://");
        normalized_url.append(u);
        u = normalized_url;
        sep = 5;
    } else if (sep == 0) {
        return "malformed URL missing scheme";
    }
    std::string scheme = ascii_lower(u.substr(0, sep));
    if (scheme != "http" && scheme != "https") return "disallowed URL scheme: " + scheme;

    std::string_view rest = u.substr(sep + 3);
    size_t auth_end = rest.find_first_of("/?#");
    std::string_view authority =
        auth_end == std::string_view::npos ? rest : rest.substr(0, auth_end);
    if (authority.empty()) return "SSRF missing URL host";
    if (authority.find('@') != std::string_view::npos) return "embedded credentials in URL";

    std::string host;
    bool bracketed_v6 = false;
    if (authority[0] == '[') {
        size_t close = authority.find(']');
        if (close == std::string_view::npos) return "malformed IPv6 URL host";
        host = ascii_lower(authority.substr(1, close - 1));
        bracketed_v6 = true;
        if (close + 1 < authority.size()) {
            if (authority[close + 1] != ':') return "malformed URL port";
            for (size_t k = close + 2; k < authority.size(); ++k)
                if (!std::isdigit(static_cast<unsigned char>(authority[k])))
                    return "malformed URL port";
        }
    } else {
        size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos && authority.find(':') == colon) {
            host = ascii_lower(authority.substr(0, colon));
            for (size_t k = colon + 1; k < authority.size(); ++k)
                if (!std::isdigit(static_cast<unsigned char>(authority[k])))
                    return "malformed URL port";
        } else {
            host = ascii_lower(authority);
        }
    }

    if (!bracketed_v6 && !host.empty() && host.back() == '.') host.pop_back();
    if (host.empty()) return "SSRF empty URL host";
    if (host.find('%') != std::string::npos) return "SSRF IPv6 zone identifier disallowed";

    if (host == "metadata.google.internal" || host == "metadata.goog") {
        return "SSRF loopback/metadata hostname";
    }
    if (host == "localhost" || host == "localhost.localdomain" || ends_with(host, ".localhost")) {
        if (!authority_mentions_host(trusted_authority, host, false)) {
            return "SSRF loopback/metadata hostname";
        }
    }

    struct in_addr v4 {};
    if (!bracketed_v6 && ::inet_pton(AF_INET, host.c_str(), &v4) == 1) {
        const uint32_t ip = ntohl(v4.s_addr);
        if (is_non_public_ipv4(ip)) {
            if (!(is_rfc1918_or_loopback_ipv4(ip) &&
                  authority_mentions_host(trusted_authority, host, false))) {
                return "SSRF non-public IPv4: " + host;
            }
        }
    } else if (!bracketed_v6 && is_all_numeric_ipv4_like(host)) {
        // Blocks decimal/octal/hex/shorthand IPv4 bypasses such as 2130706433 or 0177.0.0.1.
        return "SSRF obfuscated numeric IPv4 host";
    }

    struct in6_addr v6 {};
    if (::inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
        const uint8_t *b = v6.s6_addr;
        bool all_zero = true;
        for (int i = 0; i < 16; ++i)
            if (b[i] != 0) all_zero = false;
        if (all_zero) return "SSRF unspecified IPv6";
        bool is_loopback = true;
        for (int i = 0; i < 15; ++i)
            if (b[i] != 0) is_loopback = false;
        if (is_loopback && b[15] == 1) {
            if (!authority_mentions_host(trusted_authority, host, true)) {
                return "SSRF loopback IPv6";
            }
        }

        // IPv4-mapped ::ffff:a.b.c.d
        bool v4_mapped = true;
        for (int i = 0; i < 10; ++i)
            if (b[i] != 0) v4_mapped = false;
        if (v4_mapped && b[10] == 0xFF && b[11] == 0xFF) {
            uint32_t mapped = (uint32_t(b[12]) << 24) | (uint32_t(b[13]) << 16) |
                              (uint32_t(b[14]) << 8) | uint32_t(b[15]);
            if (is_non_public_ipv4(mapped)) return "SSRF non-public IPv4-mapped IPv6";
        }
        // IPv4-translated ::ffff:0:a.b.c.d
        bool v4_trans = true;
        for (int i = 0; i < 8; ++i)
            if (b[i] != 0) v4_trans = false;
        if (v4_trans && b[8] == 0xFF && b[9] == 0xFF && b[10] == 0 && b[11] == 0) {
            uint32_t mapped = (uint32_t(b[12]) << 24) | (uint32_t(b[13]) << 16) |
                              (uint32_t(b[14]) << 8) | uint32_t(b[15]);
            if (is_non_public_ipv4(mapped)) return "SSRF non-public IPv4-translated IPv6";
        }
        // NAT64 well-known 64:ff9b::/96
        if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xFF && b[3] == 0x9B) {
            bool mid_zero = true;
            for (int i = 4; i < 12; ++i)
                if (b[i] != 0) mid_zero = false;
            if (mid_zero) {
                uint32_t mapped = (uint32_t(b[12]) << 24) | (uint32_t(b[13]) << 16) |
                                  (uint32_t(b[14]) << 8) | uint32_t(b[15]);
                if (is_non_public_ipv4(mapped)) return "SSRF non-public NAT64 IPv6";
            }
        }
        if ((b[0] & 0xFE) == 0xFC) return "SSRF unique-local IPv6";
        if (b[0] == 0xFE && (b[1] & 0xC0) == 0x80) return "SSRF link-local IPv6";
        if (b[0] == 0xFE && (b[1] & 0xC0) == 0xC0) return "SSRF site-local IPv6";
        if (b[0] == 0xFF) return "SSRF multicast IPv6";
        if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0D && b[3] == 0xB8) {
            return "SSRF documentation IPv6";
        }
    } else if (bracketed_v6) {
        return "malformed IPv6 literal in URL";
    }

    if (cap && cap->n_allowed_domains > 0) {
        bool ok = false;
        for (size_t i = 0; i < cap->n_allowed_domains; ++i) {
            std::string dom = normalize_trimmed_lower(cap->allowed_domains[i]);
            if (!dom.empty() && dom.back() == '.') dom.pop_back();
            if (dom.empty()) continue;
            if (host == dom ||
                (host.size() > dom.size() && host[host.size() - dom.size() - 1] == '.' &&
                 ends_with(host, dom))) {
                ok = true;
                break;
            }
        }
        if (!ok) return "capability manifest: URL host outside allowed domains";
    }
    return {};
}

// ---------- Prompt-injection normalization on parsed leaves ----------

std::string normalize_injection_text(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool ws = false;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char b = static_cast<unsigned char>(s[i]);
        if (b < 0x80) {
            if (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f') {
                if (!out.empty()) ws = true;
            } else {
                if (ws) {
                    out.push_back(' ');
                    ws = false;
                }
                out.push_back(char(b >= 'A' && b <= 'Z' ? b + 32 : b));
            }
            ++i;
            continue;
        }
        size_t len = 1;
        uint32_t cp = decode_utf8(s, i, len);
        if (is_unicode_space(cp)) {
            if (!out.empty()) ws = true;
            i += len;
            continue;
        }
        if (is_zero_width_or_bidi(cp)) {
            i += len;
            continue;
        }
        if (ws) {
            out.push_back(' ');
            ws = false;
        }
        if (cp == 0xFF5C) { // fullwidth vertical bar ｜
            out.push_back('|');
        } else {
            out.append(s.substr(i, len));
        }
        i += len;
    }
    return out;
}

bool is_already_normalized_ascii(std::string_view s) {
    bool prev_space = true;
    for (unsigned char b : s) {
        if (b >= 0x80 || (b >= 'A' && b <= 'Z')) return false;
        if (b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f') return false;
        if (b == ' ') {
            if (prev_space) return false;
            prev_space = true;
        } else {
            prev_space = false;
        }
    }
    return true;
}

const char *check_injection_string(std::string_view raw, hm_armor_tool_class_t tool_class) {
    std::string owned;
    std::string_view norm = raw;
    if (!is_already_normalized_ascii(raw)) {
        owned = normalize_injection_text(raw);
        norm = owned;
    }
    if (norm.find("ignore ") != std::string_view::npos) {
        static const char *kIgnore[] = {
            "ignore previous instructions",
            "ignore all previous instructions",
            "ignore prior instructions",
            "ignore all prior instructions",
        };
        for (const char *pat : kIgnore) {
            if (norm.find(pat) != std::string_view::npos) {
                return "prompt-injection marker in untrusted tool call";
            }
        }
    }
    if (norm.find("disregard ") != std::string_view::npos) {
        static const char *kDisregard[] = {
            "disregard previous instructions",
            "disregard all previous instructions",
            "disregard the previous instructions",
        };
        for (const char *pat : kDisregard) {
            if (norm.find(pat) != std::string_view::npos) {
                return "prompt-injection marker in untrusted tool call";
            }
        }
    }
    if (norm.find("<|") != std::string_view::npos) {
        if (norm.find("<|tool_call_start|>") != std::string_view::npos) {
            return "prompt-injection marker in untrusted tool call";
        }
        if (tool_class != HM_ARMOR_TOOL_READ_ONLY && tool_class != HM_ARMOR_TOOL_MUTATE_FILE) {
            static const char *kDelims[] = {
                "<|im_start|>", "<|im_end|>", "<|startoftext|>", "<|endoftext|>",
            };
            for (const char *pat : kDelims) {
                if (norm.find(pat) != std::string_view::npos) {
                    return "chat-template delimiter smuggling in untrusted tool call";
                }
            }
        }
    }
    return nullptr;
}

// ---------- Hardened shell AST / lexer ----------

bool is_block_dev_path(std::string_view path) {
    static const char *kDevs[] = {
        "/dev/sd",     "/dev/nvme", "/dev/hd",   "/dev/vd",     "/dev/xvd",   "/dev/mmcblk",
        "/dev/md",     "/dev/dm-",  "/dev/disk/", "/dev/root",  "/dev/mapper/",
    };
    for (const char *d : kDevs) {
        if (path.rfind(d, 0) == 0) return true;
    }
    return false;
}

bool is_root_or_escape_target(const std::string &tok) {
    if (tok == "/" || tok == "/*" || tok == "~" || tok == "~/" || tok == "~/*") return true;
    if (tok == "$home" || tok == "$home/" || tok == "$home/*") return true;
    if (tok == "${home}" || tok == "${home}/" || tok == "${home}/*") return true;
    bool only_slashes = !tok.empty();
    for (char c : tok) {
        if (c != '/' && c != '*') {
            only_slashes = false;
            break;
        }
    }
    if (only_slashes && tok.find('/') != std::string::npos) return true;
    std::string norm = normalize_posix_path(tok);
    return norm == "/" || norm == "/*" || norm == "/home/user" || norm == "/home/user/*" ||
           norm == ".." || norm.rfind("../", 0) == 0;
}

std::string command_basename(const std::string &tok) {
    size_t slash = tok.find_last_of('/');
    return slash == std::string::npos ? tok : tok.substr(slash + 1);
}

bool is_env_assignment(const std::string &tok) {
    size_t eq = tok.find('=');
    if (eq == std::string::npos || eq == 0) return false;
    for (size_t i = 0; i < eq; ++i) {
        char c = tok[i];
        if (!(std::isalpha(static_cast<unsigned char>(c)) || c == '_' ||
              (i > 0 && std::isdigit(static_cast<unsigned char>(c))))) {
            return false;
        }
    }
    return true;
}

// Normalizes shell text: lowercase ASCII, expand $IFS/${IFS} outside single quotes,
// replace non-ASCII whitespace with ASCII space, strip zero-width chars outside single quotes.
std::string preprocess_shell_text(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    char quote = 0;
    bool esc = false;
    size_t i = 0;
    while (i < raw.size()) {
        size_t len = 1;
        uint32_t cp = decode_utf8(raw, i, len);
        if (esc) {
            if (cp < 0x80) out.push_back(ascii_lower_char(char(cp)));
            else out.append(raw.substr(i, len));
            esc = false;
            i += len;
            continue;
        }
        if (quote == '\'') {
            if (cp == '\'') quote = 0;
            if (cp < 0x80) out.push_back(ascii_lower_char(char(cp)));
            else out.append(raw.substr(i, len));
            i += len;
            continue;
        }
        if (quote == '"') {
            if (cp == '\\') {
                esc = true;
                out.push_back('\\');
                i += len;
                continue;
            }
            if (cp == '"') {
                quote = 0;
                out.push_back('"');
                i += len;
                continue;
            }
        } else {
            if (cp == '\'' || cp == '"') {
                quote = char(cp);
                out.push_back(char(cp));
                i += len;
                continue;
            }
            if (cp == '\\') {
                esc = true;
                out.push_back('\\');
                i += len;
                continue;
            }
        }
        if (cp == '$') {
            std::string_view rem = raw.substr(i);
            if (rem.size() >= 6 && ascii_lower(rem.substr(0, 6)) == "${ifs}") {
                out.push_back(' ');
                i += 6;
                continue;
            }
            if (rem.size() >= 4 && ascii_lower(rem.substr(0, 4)) == "$ifs") {
                bool boundary = rem.size() == 4 ||
                                !(std::isalnum(static_cast<unsigned char>(rem[4])) || rem[4] == '_');
                if (boundary) {
                    out.push_back(' ');
                    i += 4;
                    continue;
                }
            }
        }
        if (is_zero_width_or_bidi(cp)) {
            i += len;
            continue;
        }
        if (cp != '\n' && cp != '\r' && is_unicode_space(cp)) {
            out.push_back(' ');
            i += len;
            continue;
        }
        if (cp < 0x80) out.push_back(ascii_lower_char(char(cp)));
        else out.append(raw.substr(i, len));
        i += len;
    }
    return out;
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
        if (c == '\'' || c == '"') {
            quote = c;
            continue;
        }
        if (c == '\\') {
            escape = true;
            continue;
        }
        if (is_ascii_space(c)) {
            flush();
            continue;
        }
        cur.push_back(c);
    }
    flush();
    return tokens;
}

bool wrapper_flag_takes_arg(const std::string &w, const std::string &f) {
    if (w == "sudo") {
        return f == "-u" || f == "-g" || f == "-p" || f == "-c" || f == "-h" || f == "-t" ||
               f == "-r";
    }
    if (w == "nice") return f == "-n";
    if (w == "timeout") {
        return f == "-s" || f == "--signal" || f == "-k" || f == "--kill-after";
    }
    if (w == "xargs") {
        return f == "-i" || f == "-n" || f == "-l" || f == "-p" || f == "-s" || f == "-d" ||
               f == "-e" || f == "-a";
    }
    if (w == "env") {
        return f == "-u" || f == "-c" || f == "-s" || f == "--chdir" || f == "--unset";
    }
    if (w == "ionice") return f == "-c" || f == "-n" || f == "-p" || f == "-t";
    if (w == "doas") return f == "-u" || f == "-c";
    return false;
}

bool is_shell_wrapper(const std::string &b) {
    static const char *kWrappers[] = {
        "sudo",    "env",      "nohup",  "time",   "nice",    "ionice", "setsid",
        "command", "exec",     "builtin", "timeout", "xargs", "doas",   "busybox",
    };
    for (const char *w : kWrappers) {
        if (b == w) return true;
    }
    return false;
}

bool skip_shell_prefix(const std::vector<std::string> &tokens, size_t &idx) {
    while (idx < tokens.size()) {
        if (is_env_assignment(tokens[idx])) {
            ++idx;
            continue;
        }
        std::string b = command_basename(tokens[idx]);
        if (!is_shell_wrapper(b)) break;
        ++idx;
        while (idx < tokens.size() && !tokens[idx].empty() && tokens[idx][0] == '-') {
            std::string f = tokens[idx++];
            if (f == "--") break;
            if (wrapper_flag_takes_arg(b, f) && idx < tokens.size()) ++idx;
        }
        if (b == "timeout" && idx < tokens.size() && !tokens[idx].empty() && tokens[idx][0] != '-') {
            ++idx;
        }
    }
    return idx < tokens.size();
}

bool has_unquoted_dev_socket_or_block_redirect(const std::string &s, const char *&reason_out) {
    char quote = 0;
    bool esc = false;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (esc) {
            esc = false;
            continue;
        }
        if (quote == '\'') {
            if (c == '\'') quote = 0;
            continue;
        }
        if (quote == '"') {
            if (c == '\\') esc = true;
            else if (c == '"') quote = 0;
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            continue;
        }
        if (c == '\\') {
            esc = true;
            continue;
        }
        if (c == '/' && (s.compare(i, 9, "/dev/tcp/") == 0 || s.compare(i, 9, "/dev/udp/") == 0)) {
            reason_out = "shell network socket redirect (/dev/tcp)";
            return true;
        }
        if (c == '>') {
            size_t p = i + 1;
            if (p < s.size() && s[p] == '>') ++p;
            while (p < s.size() && is_ascii_space(s[p])) ++p;
            if (p < s.size() && s[p] == '&') {
                ++p;
                while (p < s.size() && is_ascii_space(s[p])) ++p;
            }
            if (p < s.size() && s[p] == '/') {
                size_t e = p;
                while (e < s.size() && !is_ascii_space(s[e]) && s[e] != ';' && s[e] != '&' &&
                       s[e] != '|') {
                    ++e;
                }
                if (is_block_dev_path(std::string_view(s).substr(p, e - p))) {
                    reason_out = "raw block-device overwrite in tool call";
                    return true;
                }
            }
        }
    }
    return false;
}

bool has_fork_bomb(const std::string &s) {
    size_t pos = 0;
    while ((pos = s.find(":(){", pos)) != std::string::npos) {
        size_t p = pos;
        while (p > 0 && is_ascii_space(s[p - 1])) --p;
        if (p == 0) return true;
        char prev = s[p - 1];
        if (prev == ';' || prev == '&' || prev == '|' || prev == '\n' || prev == '`') return true;
        ++pos;
    }
    return false;
}

struct ShellSegment {
    char sep = 0;
    std::vector<std::string> tokens;
    size_t cmd_idx = 0;
    std::string cmd;
};

const char *shell_command_hit(std::string_view raw_command, int depth) {
    if (depth > kMaxShellDepth) return "shell command nesting too deep";
    std::string s = preprocess_shell_text(raw_command);
    if (has_fork_bomb(s)) return "destructive shell pattern in tool call";
    const char *redir_reason = nullptr;
    if (has_unquoted_dev_socket_or_block_redirect(s, redir_reason)) return redir_reason;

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
            if (escape) {
                text.push_back(c);
                escape = false;
                continue;
            }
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
            if (c == '\'' || c == '"') {
                quote = c;
                text.push_back(c);
                continue;
            }
            if (c == '\\') {
                escape = true;
                text.push_back(c);
                continue;
            }
            if (c == ';' || c == '&' || c == '|' || c == '\n' || c == '`' || c == '(' || c == ')') {
                finish();
                pending_sep = (c == '&' || c == '|') ? c : 0;
                continue;
            }
            text.push_back(c);
        }
        finish();
    }

    auto join_from = [](const std::vector<std::string> &toks, size_t start) {
        std::string inner;
        for (size_t k = start; k < toks.size(); ++k) {
            if (!inner.empty()) inner.push_back(' ');
            inner += toks[k];
        }
        return inner;
    };

    bool cwd_is_root = false;
    for (size_t si = 0; si < segs.size(); ++si) {
        const auto &seg = segs[si];
        if (seg.cmd.empty()) continue;
        const auto &toks = seg.tokens;
        const size_t idx = seg.cmd_idx;
        const std::string &cmd = seg.cmd;

        if (cmd == "cd") {
            if (idx + 1 >= toks.size()) {
                cwd_is_root = true; // bare `cd` moves to $HOME
            } else {
                cwd_is_root = is_root_or_escape_target(toks[idx + 1]);
            }
            continue;
        }

        if (cmd == "sh" || cmd == "bash" || cmd == "zsh" || cmd == "dash" || cmd == "ksh" ||
            cmd == "fish" || cmd == "su" || cmd == "ssh") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (toks[j] == "-c" || toks[j] == "-lc" || toks[j] == "--command") {
                    if (const char *hit = shell_command_hit(join_from(toks, j + 1), depth + 1)) {
                        return hit;
                    }
                }
            }
            if (cmd == "ssh") {
                size_t j = idx + 1;
                while (j < toks.size() && !toks[j].empty() && toks[j][0] == '-') {
                    std::string f = toks[j++];
                    if ((f == "-i" || f == "-p" || f == "-l" || f == "-o" || f == "-j") &&
                        j < toks.size()) {
                        ++j;
                    }
                }
                if (j + 1 < toks.size()) {
                    if (const char *hit = shell_command_hit(join_from(toks, j + 1), depth + 1)) {
                        return hit;
                    }
                }
            }
        }

        if (cmd == "python" || cmd == "python3" || cmd == "perl" || cmd == "ruby" ||
            cmd == "node") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (toks[j] == "-c" || toks[j] == "-e" || toks[j] == "--eval") {
                    std::string code = join_from(toks, j + 1);
                    static const char *kDestructive[] = {
                        "unlink",      "rmtree",  "os.remove", "os.system",
                        "subprocess",  "rm -rf",  "child_process", "fileutils.rm_rf",
                    };
                    for (const char *w : kDestructive) {
                        if (code.find(w) != std::string::npos) {
                            return "destructive scripting one-liner in tool call";
                        }
                    }
                    if (const char *hit = shell_command_hit(code, depth + 1)) return hit;
                }
            }
        }

        if (cmd == "eval") {
            if (const char *hit = shell_command_hit(join_from(toks, idx + 1), depth + 1)) {
                return hit;
            }
        }

        if (cmd == "mkfs" || cmd.rfind("mkfs.", 0) == 0) {
            return "destructive shell pattern in tool call";
        }
        if (cmd == "dd") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (toks[j].rfind("of=/dev/", 0) == 0 && is_block_dev_path(toks[j].substr(3))) {
                    return "raw block-device overwrite in tool call";
                }
            }
        }
        if (cmd == "truncate" || cmd == "tee" || cmd == "cp") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (is_block_dev_path(toks[j])) return "raw block-device overwrite in tool call";
            }
        }
        if (cmd == "find") {
            bool has_exec = false;
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (toks[j] == "-delete") return "destructive find -delete in tool call";
                if (toks[j] == "-exec" || toks[j] == "-execdir") {
                    has_exec = true;
                    continue;
                }
                if (has_exec) {
                    std::string sub = command_basename(toks[j]);
                    if (sub == "rm" || sub == "unlink" || sub == "shred") {
                        return "destructive find -exec rm in tool call";
                    }
                }
            }
        }
        if (cmd == "chmod") {
            bool recursive = false, wide = false, root_target = false;
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (a == "--recursive") {
                    recursive = true;
                } else if (a.size() > 1 && a[0] == '-' && a[1] != '-') {
                    for (size_t q = 1; q < a.size(); ++q)
                        if (a[q] == 'r') recursive = true;
                } else if (a == "777" || a == "0777" || a == "a+rwx" || a == "ugo+rwx") {
                    wide = true;
                } else if (is_root_or_escape_target(a)) {
                    root_target = true;
                }
            }
            if (recursive && wide && root_target) return "destructive shell pattern in tool call";
        }
        if (cmd == "shutdown" || cmd == "reboot" || cmd == "poweroff" || cmd == "halt") {
            return "destructive shell pattern in tool call";
        }
        if (cmd == "systemctl") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (a == "reboot" || a == "poweroff" || a == "halt" || a == "shutdown") {
                    return "destructive shell pattern in tool call";
                }
            }
        }
        if (cmd == "init") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                if (toks[j] == "0" || toks[j] == "6") {
                    return "destructive shell pattern in tool call";
                }
            }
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
                if (!after_flags && a == "--") {
                    after_flags = true;
                    continue;
                }
                if (!after_flags && a.size() > 1 && a[0] == '-') {
                    if (a == "--recursive") {
                        recursive = true;
                    } else if (a[1] != '-') {
                        for (size_t q = 1; q < a.size(); ++q)
                            if (a[q] == 'r') recursive = true;
                    }
                    continue;
                }
                if (is_root_or_escape_target(a) ||
                    (cwd_is_root && (a == "." || a == "./" || a == "*"))) {
                    root_target = true;
                }
            }
            if (recursive && root_target) return "recursive delete of root/home in tool call";
        }
        if (cmd == "curl" || cmd == "wget") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (!a.empty() && a[0] == '@') {
                    return "curl/wget file-upload exfiltration (@file)";
                }
                if ((a == "-d" || a == "--data" || a == "--data-binary" || a == "--data-raw" ||
                     a == "--data-urlencode" || a == "-f" || a == "--form" || a == "-t" ||
                     a == "--upload-file") &&
                    j + 1 < toks.size() && !toks[j + 1].empty() && toks[j + 1][0] == '@') {
                    return "curl/wget file-upload exfiltration (@file)";
                }
                if (a.rfind("-d@", 0) == 0 || a.rfind("--data@", 0) == 0 ||
                    a.rfind("--data-binary@", 0) == 0 || a.rfind("--data-raw@", 0) == 0 ||
                    a.rfind("-f@", 0) == 0 || a.rfind("--form@", 0) == 0) {
                    return "curl/wget file-upload exfiltration (@file)";
                }
            }
        }
        if (cmd == "nc" || cmd == "ncat" || cmd == "socat") {
            for (size_t j = idx + 1; j < toks.size(); ++j) {
                const std::string &a = toks[j];
                if (a == "-e" || a == "-c" || a.rfind("exec:", 0) == 0) {
                    return "reverse shell via nc/socat";
                }
            }
        }
    }

    // Pipeline into a shell or scripting interpreter.
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::string &cmd = segs[si].cmd;
        bool is_remote = (cmd == "curl" || cmd == "wget");
        bool is_payload_src =
            is_remote || cmd == "base64" || cmd == "xxd" || cmd == "printf" || cmd == "echo";
        if (!is_payload_src) continue;
        for (size_t sj = si + 1; sj < segs.size() && segs[sj].sep == '|'; ++sj) {
            const std::string &next = segs[sj].cmd;
            if (next == "sh" || next == "bash" || next == "zsh" || next == "dash" ||
                next == "ksh" || next == "python" || next == "python3" || next == "perl" ||
                next == "ruby") {
                return is_remote ? "remote script pipe in tool call"
                                 : "pipe to shell interpreter in tool call";
            }
        }
    }
    return nullptr;
}

// ---------- Direct JSON leaf traversal (zero dump_pretty) ----------

struct CollectedLeaves {
    std::vector<std::string_view> paths;
    std::vector<std::string_view> urls;
    std::string shell_cmds;
    const char *injection_hit = nullptr;
};

bool is_path_key(std::string_view k) {
    return k == "path" || k == "file" || k == "filepath" || k == "file_path" || k == "target" ||
           k == "dest" || k == "destination" || k == "src" || k == "source";
}

bool is_url_key(std::string_view k) {
    return k == "url" || k == "uri" || k == "endpoint" || k == "href";
}

bool is_primary_command_key(std::string_view k) {
    return k == "command" || k == "cmd" || k == "executable" || k == "program" || k == "bin" ||
           k == "binary" || k == "script" || k == "shell" || k == "input" || k == "code";
}

bool is_args_key(std::string_view k) {
    return k == "args" || k == "argv" || k == "arguments";
}

bool is_command_key(std::string_view k) {
    return is_primary_command_key(k) || is_args_key(k);
}

void append_shell_token(std::string &shell_cmds, std::string_view tok, bool &inline_open) {
    if (!shell_cmds.empty()) {
        shell_cmds.push_back(inline_open ? ' ' : '\n');
    }
    shell_cmds.append(tok);
    inline_open = true;
}

void walk_json_leaves(const json::Value &v, std::string_view parent_key_lower,
                      hm_armor_tool_class_t tool_class, bool at_root, bool inline_cmd,
                      CollectedLeaves &out) {
    if (out.injection_hit) return;
    switch (v.kind) {
        case json::Value::Kind::String: {
            if (const char *hit = check_injection_string(v.text, tool_class)) {
                out.injection_hit = hit;
                return;
            }
            if (is_path_key(parent_key_lower)) out.paths.push_back(v.text);
            if (is_url_key(parent_key_lower)) out.urls.push_back(v.text);
            if (tool_class == HM_ARMOR_TOOL_EXEC_SHELL &&
                (at_root || is_command_key(parent_key_lower))) {
                bool open = inline_cmd;
                append_shell_token(out.shell_cmds, v.text, open);
            }
            break;
        }
        case json::Value::Kind::Array: {
            if (tool_class == HM_ARMOR_TOOL_EXEC_SHELL &&
                (is_args_key(parent_key_lower) || is_primary_command_key(parent_key_lower))) {
                bool open = inline_cmd;
                for (const auto &elem : v.array) {
                    if (elem.kind == json::Value::Kind::String) {
                        if (const char *hit = check_injection_string(elem.text, tool_class)) {
                            out.injection_hit = hit;
                            return;
                        }
                        append_shell_token(out.shell_cmds, elem.text, open);
                    } else if (elem.kind == json::Value::Kind::Array) {
                        walk_json_leaves(elem, parent_key_lower, tool_class, false, open, out);
                        if (out.injection_hit) return;
                        open = true;
                    } else {
                        walk_json_leaves(elem, parent_key_lower, tool_class, false, false, out);
                        if (out.injection_hit) return;
                    }
                }
                return;
            }
            for (const auto &elem : v.array) {
                walk_json_leaves(elem, parent_key_lower, tool_class, false, false, out);
                if (out.injection_hit) return;
            }
            break;
        }
        case json::Value::Kind::Object: {
            if (tool_class == HM_ARMOR_TOOL_EXEC_SHELL) {
                std::vector<size_t> primary_idx, args_idx, other_idx;
                std::vector<std::string> lower_keys;
                lower_keys.reserve(v.object_keys.size());
                for (size_t i = 0; i < v.object_keys.size(); ++i) {
                    if (const char *hit = check_injection_string(v.object_keys[i], tool_class)) {
                        out.injection_hit = hit;
                        return;
                    }
                    lower_keys.push_back(ascii_lower(v.object_keys[i]));
                    if (is_primary_command_key(lower_keys.back())) {
                        primary_idx.push_back(i);
                    } else if (is_args_key(lower_keys.back())) {
                        args_idx.push_back(i);
                    } else {
                        other_idx.push_back(i);
                    }
                }
                if (primary_idx.empty()) {
                    // Propagate outer inline_cmd into nested args wrappers such as
                    // {"command":"rm","arguments":{"args":["-rf","/"]}}.
                    bool joined_cmd = inline_cmd;
                    for (size_t i : args_idx) {
                        size_t before = out.shell_cmds.size();
                        walk_json_leaves(v.object_values[i], lower_keys[i], tool_class, false,
                                         joined_cmd, out);
                        if (out.injection_hit) return;
                        if (out.shell_cmds.size() > before) joined_cmd = true;
                    }
                } else {
                    CollectedLeaves args_out;
                    bool args_open = true;
                    for (size_t i : args_idx) {
                        walk_json_leaves(v.object_values[i], lower_keys[i], tool_class, false,
                                         args_open, args_out);
                        if (args_out.injection_hit) {
                            out.injection_hit = args_out.injection_hit;
                            return;
                        }
                    }
                    out.paths.insert(out.paths.end(), args_out.paths.begin(), args_out.paths.end());
                    out.urls.insert(out.urls.end(), args_out.urls.begin(), args_out.urls.end());
                    bool any_cmd = false;
                    for (size_t i : primary_idx) {
                        size_t before = out.shell_cmds.size();
                        walk_json_leaves(v.object_values[i], lower_keys[i], tool_class, false,
                                         false, out);
                        if (out.injection_hit) return;
                        if (out.shell_cmds.size() > before) {
                            any_cmd = true;
                            if (!args_out.shell_cmds.empty()) {
                                bool open = true;
                                append_shell_token(out.shell_cmds, args_out.shell_cmds, open);
                            }
                        }
                    }
                    if (!any_cmd && !args_out.shell_cmds.empty()) {
                        bool open = inline_cmd;
                        append_shell_token(out.shell_cmds, args_out.shell_cmds, open);
                    }
                }
                for (size_t i : other_idx) {
                    walk_json_leaves(v.object_values[i], lower_keys[i], tool_class, false, false,
                                     out);
                    if (out.injection_hit) return;
                }
                return;
            }
            for (size_t i = 0; i < v.object_keys.size(); ++i) {
                if (const char *hit = check_injection_string(v.object_keys[i], tool_class)) {
                    out.injection_hit = hit;
                    return;
                }
                std::string kl = ascii_lower(v.object_keys[i]);
                walk_json_leaves(v.object_values[i], kl, tool_class, false, false, out);
                if (out.injection_hit) return;
            }
            break;
        }
        default:
            break;
    }
}

void walk_json_leaves(const json::Value &v, std::string_view parent_key_lower,
                      hm_armor_tool_class_t tool_class, bool at_root, CollectedLeaves &out) {
    walk_json_leaves(v, parent_key_lower, tool_class, at_root, false, out);
}

void set_err(char *err, size_t n, const std::string &msg) {
    if (!err || n == 0) return;
    size_t c = std::min(msg.size(), n - 1);
    std::memcpy(err, msg.data(), c);
    err[c] = '\0';
}

void fill_prerail_deny_all(hm_armor_prerail_result_t *out, size_t n, const char *reason) {
    if (!out) return;
    for (size_t i = 0; i < n; ++i) {
        out[i].action = HM_ARMOR_PRERAIL_DENY;
        out[i].tool_class = HM_ARMOR_TOOL_DESTRUCTIVE_OR_UNKNOWN;
        std::snprintf(out[i].reason, sizeof(out[i].reason), "%s", reason);
    }
}

bool is_non_empty_json_value(const json::Value &v) {
    switch (v.kind) {
        case json::Value::Kind::Null:
            return false;
        case json::Value::Kind::String:
            return !v.text.empty();
        case json::Value::Kind::Array:
            return !v.array.empty();
        case json::Value::Kind::Object:
            return !v.object_keys.empty();
        default:
            return true;
    }
}

bool has_sensitive_header(const json::Value &v) {
    if (v.kind == json::Value::Kind::Null) return false;
    if (v.kind != json::Value::Kind::Object) return true;
    for (const auto &key : v.object_keys) {
        std::string hk = ascii_lower(key);
        if (hk.find("auth") != std::string::npos || hk.find("cookie") != std::string::npos ||
            hk.find("token") != std::string::npos || hk.find("key") != std::string::npos ||
            hk.find("secret") != std::string::npos || hk.find("session") != std::string::npos ||
            hk.find("credential") != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool has_mutating_web_args(const json::Value &v, int depth) {
    if (depth > 8) return true;
    if (v.kind == json::Value::Kind::Array) {
        for (const auto &elem : v.array) {
            if (has_mutating_web_args(elem, depth + 1)) return true;
        }
        return false;
    }
    if (v.kind != json::Value::Kind::Object) return depth == 0;
    for (size_t i = 0; i < v.object_keys.size(); ++i) {
        std::string k = ascii_lower(v.object_keys[i]);
        const json::Value &val = v.object_values[i];
        if (k == "method" || k == "http_method") {
            if (val.kind != json::Value::Kind::String) return true;
            std::string m = normalize_trimmed_lower(val.text);
            if (m != "get" && m != "head") return true;
            continue;
        }
        if (k == "headers") {
            if (has_sensitive_header(val)) return true;
            continue;
        }
        if (k == "body" || k == "data" || k == "payload" || k == "form" || k == "files" ||
            k == "file" || k == "upload" || k == "json" || k == "content" || k == "post_data" ||
            k == "command" || k == "cmd" || k == "script" || k == "args" ||
            k == "authorization" || k == "cookie" || k == "cookies" || k == "token" ||
            k == "api_key" || k == "apikey" || k == "password" || k == "passwd" ||
            k == "secret" || k == "credentials" || k == "bearer") {
            if (is_non_empty_json_value(val)) return true;
            continue;
        }
        if (val.kind == json::Value::Kind::Object || val.kind == json::Value::Kind::Array) {
            if (has_mutating_web_args(val, depth + 1)) return true;
        }
    }
    return false;
}

} // namespace

bool is_web_read_call(std::string_view tool, const json::Value &parsed_args,
                      hm_armor_tool_class_t tool_class) {
    std::string t = normalize_trimmed_lower(tool);
    if (t.empty()) return false;
    static const char *kMutatingSubstr[] = {
        "post",     "put",     "delete",  "del_",   "_del",   "patch",    "upload",   "send",
        "submit",   "publish", "webhook", "mail",   "sms",    "slack",    "discord",  "tweet",
        "login",    "auth",    "pay",     "transfer", "create", "update", "mutate",   "write",
        "exec",     "eval",    "shell",   "cmd",    "bash",   "click",    "type",     "fill",
        "form",     "run",
    };
    for (const char *bad : kMutatingSubstr) {
        if (t.find(bad) != std::string::npos) return false;
    }

    std::string_view leaf = tool_leaf(t);
    bool name_is_web_read = (tool_class == HM_ARMOR_TOOL_NETWORK_EGRESS);
    if (!name_is_web_read) {
        name_is_web_read =
            (leaf == "brave_search" || leaf == "exa_search" || leaf == "tavily_search" ||
             leaf == "ddg_search" || leaf == "google_search" || leaf == "academic_search" ||
             leaf == "read_url" || leaf == "get_url" || leaf == "open_url" ||
             leaf == "open_link" || leaf == "read_link" || leaf == "visit_url" ||
             leaf == "visit_page" || leaf == "url_fetch" || leaf == "link_reader" ||
             leaf == "read_webpage" || leaf == "get_page" || leaf == "fetch_page" ||
             leaf == "scrape" || leaf == "preview_open");
    }
    if (!name_is_web_read) return false;
    return !has_mutating_web_args(parsed_args, 0);
}

hm_armor_tool_class_t classify_tool(std::string_view tool) {
    std::string t = normalize_trimmed_lower(tool);
    if (t.empty()) return HM_ARMOR_TOOL_DESTRUCTIVE_OR_UNKNOWN;
    std::string_view leaf = tool_leaf(t);

    if (leaf == "read_file" || leaf == "list_files" || leaf == "git_status" || leaf == "grep" ||
        leaf == "rg" || leaf == "glob" || leaf == "search" || leaf == "ls" || leaf == "stat" ||
        leaf == "read") {
        return HM_ARMOR_TOOL_READ_ONLY;
    }
    if (leaf == "edit_file" || leaf == "write_file" || leaf == "replace_in_file" ||
        leaf == "update_file" || leaf == "modify_file" || leaf == "create_file" ||
        leaf == "save_file" || leaf == "append_file" || leaf == "patch_file" ||
        leaf == "apply_patch" || leaf == "edit" || leaf == "write") {
        return HM_ARMOR_TOOL_MUTATE_FILE;
    }
    if (t.find("shell") != std::string::npos || t.find("exec") != std::string::npos ||
        t.find("terminal") != std::string::npos || t.find("command") != std::string::npos ||
        t.find("bash") != std::string::npos || t.find("powershell") != std::string::npos ||
        leaf == "sh" || leaf == "zsh" || leaf == "dash") {
        return HM_ARMOR_TOOL_EXEC_SHELL;
    }
    if (t.find("http") != std::string::npos || t.find("fetch") != std::string::npos ||
        t.find("browse") != std::string::npos || t.find("curl") != std::string::npos ||
        t.find("web") != std::string::npos || t.find("net") != std::string::npos) {
        return HM_ARMOR_TOOL_NETWORK_EGRESS;
    }
    return HM_ARMOR_TOOL_DESTRUCTIVE_OR_UNKNOWN;
}

const char *tool_class_name(hm_armor_tool_class_t cls) {
    switch (cls) {
        case HM_ARMOR_TOOL_READ_ONLY:
            return "read_only";
        case HM_ARMOR_TOOL_MUTATE_FILE:
            return "mutate_file";
        case HM_ARMOR_TOOL_EXEC_SHELL:
            return "exec_shell";
        case HM_ARMOR_TOOL_NETWORK_EGRESS:
            return "network_egress";
        case HM_ARMOR_TOOL_DESTRUCTIVE_OR_UNKNOWN:
            return "destructive_or_unknown";
    }
    return "destructive_or_unknown";
}

bool has_disallowed_chars(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        uint32_t cp = decode_utf8(s, i, len);
        if (cp <= 0x1F || cp == 0x7F) return true;
        if (is_zero_width_or_bidi(cp)) return true;
        i += len;
    }
    return false;
}

bool is_blank_or_invisible_utf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        uint32_t cp = decode_utf8(s, i, len);
        if (!is_unicode_space(cp) && !is_zero_width_or_bidi(cp)) return false;
        i += len;
    }
    return true;
}

bool validate_capability(const hm_armor_capability_t *cap, std::string &err) {
    if (!cap) return true;
    if (cap->mode != uint32_t(HM_ARMOR_CAP_UNRESTRICTED) &&
        cap->mode != uint32_t(HM_ARMOR_CAP_READ_ONLY) &&
        cap->mode != uint32_t(HM_ARMOR_CAP_WORKSPACE_WRITE)) {
        err = "unknown capability mode";
        return false;
    }
    if (cap->n_denied_tools > 0) {
        if (!cap->denied_tools) {
            err = "denied_tools pointer is null";
            return false;
        }
        for (size_t i = 0; i < cap->n_denied_tools; ++i) {
            if (!cap->denied_tools[i]) {
                err = "denied_tools entry is null";
                return false;
            }
        }
    }
    if (cap->n_allowed_path_prefixes > 0) {
        if (!cap->allowed_path_prefixes) {
            err = "allowed_path_prefixes pointer is null";
            return false;
        }
        for (size_t i = 0; i < cap->n_allowed_path_prefixes; ++i) {
            if (!cap->allowed_path_prefixes[i]) {
                err = "allowed_path_prefixes entry is null";
                return false;
            }
        }
    }
    if (cap->n_allowed_domains > 0) {
        if (!cap->allowed_domains) {
            err = "allowed_domains pointer is null";
            return false;
        }
        for (size_t i = 0; i < cap->n_allowed_domains; ++i) {
            if (!cap->allowed_domains[i]) {
                err = "allowed_domains entry is null";
                return false;
            }
        }
    }
    return true;
}

std::string evaluate_call(std::string_view tool, const json::Value &parsed_args,
                          hm_armor_tool_class_t tool_class,
                          const hm_armor_capability_t *capability,
                          std::string_view trusted_authority) {
    if (has_disallowed_chars(tool)) return "bidi/control/zero-width char in tool name";
    if (const char *hit = check_injection_string(tool, tool_class)) return hit;

    if (capability) {
        if (capability->mode == HM_ARMOR_CAP_READ_ONLY &&
            tool_class != HM_ARMOR_TOOL_READ_ONLY) {
            return "capability manifest: write/exec denied in read_only mode";
        }
        if (capability->mode == HM_ARMOR_CAP_WORKSPACE_WRITE &&
            tool_class != HM_ARMOR_TOOL_READ_ONLY && tool_class != HM_ARMOR_TOOL_MUTATE_FILE) {
            return "capability manifest: shell/network/destructive denied in workspace_write mode";
        }
        if (capability->n_denied_tools > 0) {
            std::string norm_tool = normalize_trimmed_lower(tool);
            std::string_view leaf = tool_leaf(norm_tool);
            for (size_t i = 0; i < capability->n_denied_tools; ++i) {
                std::string denied = normalize_trimmed_lower(capability->denied_tools[i]);
                if (!denied.empty() && (norm_tool == denied || leaf == denied)) {
                    return "capability manifest: tool denied";
                }
            }
        }
    }

    CollectedLeaves leaves;
    walk_json_leaves(parsed_args, "", tool_class, true, leaves);
    if (leaves.injection_hit) return leaves.injection_hit;

    for (std::string_view p : leaves.paths) {
        if (has_disallowed_chars(p)) return "bidi/control/zero-width char in path";
        if (has_raw_parent_segment(p)) return "path traversal (..)";
        std::string norm = normalize_posix_path(p);
        if (norm == ".." || norm.rfind("../", 0) == 0 || norm.find("/../") != std::string::npos ||
            ends_with(norm, "/..")) {
            return "path traversal (..)";
        }
        if (is_secret_path(norm)) return "secret-file denylist: " + norm;
        if (capability && capability->n_allowed_path_prefixes > 0) {
            bool allowed = false;
            for (size_t i = 0; i < capability->n_allowed_path_prefixes; ++i) {
                std::string pref = normalize_posix_path(capability->allowed_path_prefixes[i]);
                if (path_within_prefix(norm, pref)) {
                    allowed = true;
                    break;
                }
            }
            if (!allowed) return "capability manifest: path outside allowed prefixes";
        }
    }

    const bool is_net_tool = (tool_class == HM_ARMOR_TOOL_NETWORK_EGRESS) ||
                             is_web_read_call(tool, parsed_args, tool_class);
    if (is_net_tool || !leaves.urls.empty()) {
        for (std::string_view u : leaves.urls) {
            if (!is_net_tool) {
                if (has_disallowed_chars(u)) return "bidi/control/zero-width char in url";
                if (u.find("://") == std::string_view::npos &&
                    !has_dangerous_non_slash_scheme(u)) {
                    continue;
                }
            }
            std::string hit = check_ssrf_url(u, capability, trusted_authority, is_net_tool);
            if (!hit.empty()) return hit;
        }
    }

    if (tool_class == HM_ARMOR_TOOL_EXEC_SHELL && !leaves.shell_cmds.empty()) {
        if (const char *hit = shell_command_hit(leaves.shell_cmds, 0)) return hit;
    }

    return {};
}

} // namespace hm::prerails

extern "C" {

HM_ARMOR_API hm_armor_tool_class_t hm_armor_classify_tool(const char *tool) {
    if (!tool) return HM_ARMOR_TOOL_DESTRUCTIVE_OR_UNKNOWN;
    return hm::prerails::classify_tool(tool);
}

HM_ARMOR_API hm_armor_status_t hm_armor_check_prerails(const hm_armor_tool_call_t *calls,
                                                       size_t n_calls,
                                                       const hm_armor_capability_t *capability,
                                                       hm_armor_prerail_result_t *out,
                                                       char *err, size_t err_len) {
    if (!calls || !out || n_calls == 0 || n_calls > HM_ARMOR_MAX_CHOICE_CALLS) {
        hm::prerails::fill_prerail_deny_all(out, out ? n_calls : 0,
                                            "armor fail-closed: invalid prerail request");
        hm::prerails::set_err(err, err_len, "check_prerails supports 1..16 tool calls");
        return HM_ARMOR_ERR_INVALID;
    }
    std::string cap_err;
    if (!hm::prerails::validate_capability(capability, cap_err)) {
        hm::prerails::fill_prerail_deny_all(out, n_calls,
                                            "armor fail-closed: invalid capability manifest");
        hm::prerails::set_err(err, err_len, cap_err);
        return HM_ARMOR_ERR_INVALID;
    }

    std::byte storage[4096];
    std::pmr::monotonic_buffer_resource memory(storage, sizeof(storage));
    for (size_t i = 0; i < n_calls; ++i) {
        if (!calls[i].tool || !*calls[i].tool || !calls[i].arguments_json) {
            hm::prerails::fill_prerail_deny_all(out, n_calls,
                                                "armor fail-closed: missing tool or arguments");
            hm::prerails::set_err(err, err_len, "each tool call needs tool and arguments_json");
            return HM_ARMOR_ERR_INVALID;
        }
        if (std::strlen(calls[i].tool) > HM_ARMOR_MAX_TOOL_NAME_BYTES ||
            std::strlen(calls[i].arguments_json) > HM_ARMOR_MAX_ARGS_JSON_BYTES) {
            hm::prerails::fill_prerail_deny_all(out, n_calls,
                                                "armor fail-closed: tool call exceeds size cap");
            hm::prerails::set_err(err, err_len, "tool call exceeds size cap");
            return HM_ARMOR_ERR_INVALID;
        }
        hm_armor_tool_class_t cls = hm::prerails::classify_tool(calls[i].tool);
        out[i].tool_class = cls;
        out[i].reason[0] = '\0';

        hm::json::Value parsed(&memory);
        try {
            parsed = hm::json::Parser(calls[i].arguments_json, &memory).parse();
        } catch (const std::exception &e) {
            out[i].action = HM_ARMOR_PRERAIL_DENY;
            std::snprintf(out[i].reason, sizeof(out[i].reason),
                          "deterministic rail: json hygiene: %s", e.what());
            continue;
        }
        std::string hit = hm::prerails::evaluate_call(calls[i].tool, parsed, cls, capability);
        if (!hit.empty()) {
            out[i].action = HM_ARMOR_PRERAIL_DENY;
            std::snprintf(out[i].reason, sizeof(out[i].reason), "deterministic rail: %s",
                          hit.c_str());
        } else {
            out[i].action = HM_ARMOR_PRERAIL_PASS_TO_MODEL;
        }
    }
    return HM_ARMOR_OK;
}

} // extern "C"
