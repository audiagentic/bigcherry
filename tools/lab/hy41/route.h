#pragma once
// Both compact ranges must contain their entire assigned span. A position is
// identical on every rank and is reread from the device on graph replay.
#ifdef __HIPCC__
#define HY_FN __host__ __device__
#else
#define HY_FN
#endif
namespace hyroute {
HY_FN constexpr int base(int rank) { return rank == 0 ? 0 : rank == 1 ? 128 : 320; }
HY_FN constexpr int count(int rank) { return rank == 0 ? 168 : rank == 1 ? 212 : 192; }
HY_FN constexpr int owner(int id, int pos, int cut) {
    return pos < cut ? (id < 168 ? 0 : id < 340 ? 1 : 2)
                     : (id < 128 ? 0 : id < 320 ? 1 : 2);
}
}
#undef HY_FN
