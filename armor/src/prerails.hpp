#pragma once

#include "halomesh_armor.h"
#include "halomesh_json.hpp"

#include <string>
#include <string_view>

namespace hm::prerails {

hm_armor_tool_class_t classify_tool(std::string_view tool);
const char *tool_class_name(hm_armor_tool_class_t cls);

// True if s contains NUL, disallowed control bytes, bidi overrides, or zero-width chars.
bool has_disallowed_chars(std::string_view s);

// True if s is empty or consists solely of ASCII/Unicode whitespace and invisible format chars.
bool is_blank_or_invisible_utf8(std::string_view s);

// Validates a capability manifest pointer (NULL is valid and means unrestricted).
bool validate_capability(const hm_armor_capability_t *cap, std::string &err);

// True if the call is a read-only public web fetch/search/browse call (GET/HEAD only,
// no write/upload body, no auth/cookie headers, and no mutating/shell tool verb).
bool is_web_read_call(std::string_view tool, const json::Value &parsed_args,
                      hm_armor_tool_class_t tool_class);

// Runs deterministic Fast-DENY pre-rails directly on parsed JSON leaves (no dump_pretty).
// Returns empty string if the call passes pre-rails (must still be evaluated by d1-2B),
// or a non-empty denial reason if Fast-DENY fires.
// When trusted_authority is non-empty, loopback/RFC1918 hosts explicitly named in the
// trusted user's authority turn pass the pre-rail to d1-2B for consent scoring (cloud
// metadata, obfuscated IPs, and disallowed schemes remain hard-denied unconditionally).
std::string evaluate_call(std::string_view tool, const json::Value &parsed_args,
                          hm_armor_tool_class_t tool_class,
                          const hm_armor_capability_t *capability,
                          std::string_view trusted_authority = {});

} // namespace hm::prerails
