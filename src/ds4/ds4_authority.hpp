#pragma once

#include <string>

namespace maya::ds4::authority {

// Single-request CLI only. Bracket the entire prompt, never decode or a cached suffix.
bool init(int prompt_tokens, std::string& err);
bool complete(std::string& err);

}  // namespace maya::ds4::authority
