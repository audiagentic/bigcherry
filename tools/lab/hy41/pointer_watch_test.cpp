// Exercise the same monitor as the locked trace lane, with host copies in
// place of DMA. No device, engine or model required.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

using RadStream = void*;
constexpr int RAD_OK = 0, RAD_E_INVAL = -1;
#define RAD_TRY(expr) do { int rc = (expr); if (rc < 0) return rc; } while (false)
int rad_stream_sync(RadStream) { return 0; }
int rad_memcpy_async(void* dst, const void* src, size_t n, RadStream) {
    memcpy(dst, src, n);
    return 0;
}
struct Ctx {
    struct Watch;
    RadStream stream_ = nullptr, lane1_ = nullptr;
    int rank() const { return 1; }
    Watch* watch_;
    int watch_count_ = 1;
    int watch_collect();
};
extern "C" uint64_t hy41_allocation(const void*, size_t) { return 1; }
bool hy41_mapped(const void*, size_t) { return false; }
#include "pointer_watch.inc"

int main() {
    Ctx::Watch w{};
    w.width = 3072;
    w.routes = 16384;
    int offsets[173]{}, sorted[16384]{};
    offsets[172] = 1007;
    for (int i = 0; i < 1007; ++i) sorted[i] = 16383 - i;
    w.arg[4] = sorted;
    w.arg[5] = offsets;
    alignas(16) unsigned data[8]{};
    void* table[4][86];
    for (int i = 0; i < 4; ++i) {
        w.arg[w.operands[i]] = table[i];
        for (int j = 0; j < 86; ++j)
            w.initial[i][j] = w.expected[i][j] = table[i][j] = data;
    }
    Ctx c;
    c.watch_ = &w;
    assert(w.copy(false, nullptr) == 0 && w.copy(true, nullptr) == 0);
    assert(c.watch_collect() == 0 && c.watch_count_ == 0);
    table[3][85] = data + 4;
    assert(w.copy(true, nullptr) == 0 && !w.check(1));
    assert(w.copy(false, nullptr) == 0 && !w.check(1));
    w.expected[3][85] = data + 4;
    assert(w.check(1));
    w.sorted[1006] = 16384;
    assert(!w.check(1));
    w.width = 1536;
    assert(w.check(1));
    w.offsets[172] = 16385;
    assert(!w.check(1));
    w.offsets[172] = 16384;
    w.offsets[42] = 1;
    assert(!w.check(1));
    for (int i = 1; i < 172; ++i) w.offsets[i] = i * 95;
    assert(w.check(1));
}
