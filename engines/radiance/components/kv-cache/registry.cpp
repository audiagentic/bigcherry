#include "cache_method.h"

namespace bc::kv_cache {
namespace {
struct Entry {
    std::string_view name;
    std::unique_ptr<CacheMethod> (*make)();
};
/* The two owner variants are test-only (RSC30 qualification on cards); they go with whatever does not ship. */
std::unique_ptr<CacheMethod> make_owner(int reserve_k, bool stable) {
    BoundedWritebackOptions o;
    o.front_only = true;
    o.mechanism.fill = o.mechanism.exclusive = o.mechanism.step = o.mechanism.owner = true;
    o.mechanism.reserve_k = reserve_k;
    o.mechanism.freq = o.mechanism.stable = stable;
    return make_bounded_writeback(o);
}
constexpr Entry kMethods[] = {{"copy-all", make_copy_all},
                               {"bounded-writeback", [] { return make_bounded_writeback(); }},
                               {"bounded-writeback:owner-1xres", [] { return make_owner(1, false); }},
                               {"bounded-writeback:owner-stable", [] { return make_owner(0, true); }}};
}  // namespace

const std::vector<std::string_view>& cache_method_names() {
    static const std::vector<std::string_view> names = [] {
        std::vector<std::string_view> v;
        for (const Entry& e : kMethods) v.push_back(e.name);
        return v;
    }();
    return names;
}

bool is_cache_method(std::string_view name) {
    for (const Entry& e : kMethods)
        if (e.name == name) return true;
    return false;
}

std::unique_ptr<CacheMethod> make_cache_method(std::string_view name) {
    if (name.empty()) name = kDefaultCacheMethod;
    for (const Entry& e : kMethods)
        if (e.name == name) return e.make();
    return nullptr;
}

std::string cache_method_list() {
    std::string out;
    for (const Entry& e : kMethods) {
        if (!out.empty()) out += ", ";
        out += e.name;
    }
    return out;
}

}  // namespace bc::kv_cache
