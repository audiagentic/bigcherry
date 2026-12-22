/* context_limit.h -- the served context length when a config states no max-model-len (RSC42).
 * Pure arithmetic: the engine supplies the trained length, its resolved rotary and what the KV pool holds. */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <string>

namespace bc::context {

struct Length {
    int64_t tokens = 0;     /* 0: the container states no trained length */
    const char* why = "model";   /* "model", "YaRN" or "cache" */
};

/* The model's own length: the trained one, or what a YaRN rotary (the container's, or --rope-scaling) reaches.
 * `factor` and `orig` are the engine's resolved rotary; orig 0 means the trained length. */
inline Length wanted(int64_t trained, bool yarn, double factor, double orig) {
    if (yarn && factor > 1.0) {
        const double base = orig > 0 ? orig : static_cast<double>(trained);
        const int64_t reach = std::llround(base * factor);
        if (reach > 0) return {reach, "YaRN"};
    }
    return {std::max<int64_t>(trained, 0), "model"};
}

/* The length a derived limit sizes the KV floor and ceiling by: never more than the trained length, so what YaRN adds
 * takes no VRAM from experts, and never more than a stated token amount. */
inline int64_t floor_tokens(int64_t length, int64_t trained, int64_t kv_cache_tokens) {
    if (trained > 0) length = std::min(length, trained);
    if (kv_cache_tokens > 0) length = std::min(length, kv_cache_tokens);
    return length;
}

/* The served limit: the wanted length, lowered to what one sequence finds in the KV pool. pool_tokens 0: nothing paged
 * bounds it. */
inline Length limit(Length want, int64_t pool_tokens, int64_t kv_cache_tokens) {
    if (kv_cache_tokens > 0 && kv_cache_tokens < want.tokens) want = {kv_cache_tokens, "cache"};
    if (pool_tokens > 0 && pool_tokens < want.tokens) want = {pool_tokens, "cache"};
    return want;
}

/* Why a stated kv-cache-tokens cannot be served; empty when it can. `stated_length` 0: none stated. */
inline std::string refuse_stated_length(int64_t stated_length, int64_t kv_cache_tokens) {
    if (kv_cache_tokens <= 0 || stated_length <= kv_cache_tokens) return "";
    return "kv-cache-tokens " + std::to_string(kv_cache_tokens) + " is smaller than max-model-len " +
           std::to_string(stated_length) + ": raise the first or lower the second";
}
inline std::string refuse_pool(int64_t pool_tokens, int64_t kv_cache_tokens) {
    if (kv_cache_tokens <= 0 || pool_tokens <= 0 || pool_tokens >= kv_cache_tokens) return "";
    return "kv-cache-tokens " + std::to_string(kv_cache_tokens) + " does not fit: the KV cache holds " +
           std::to_string(pool_tokens) + " tokens";
}

}  // namespace bc::context
