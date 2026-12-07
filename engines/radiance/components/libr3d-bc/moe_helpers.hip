// The run-map helpers libr4d's r4d_moe_iqr.hip links (libr4d defines them inside r4d_moe.hip, whose native rewrites stay in libr3 until the
// w4nl64a8h unit moves). Upstream libr3d carries the same helpers as r3dh_moe_blockmap_* (r3dh_moe_gemm_q.hip, written for r3dh_moe_gemm_iqr: the
// same band, the same map bound, the same kernel); that unit is included unchanged and these wrappers give libr4d's names to it.
#include "r3dh_moe_gemm_q.hip"
long long r3dh_moe_blockmap_cap(long long, long long, long long);
long long r3dh_moe_blockmap_bytes(long long);
int r3dh_moe_blockmap_emit(RadStream, const int32_t*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t*);
bool r3dh_moe_in_decode_band(long long, long long);
long long r4d_moe_blockmap_cap(long long T, long long n_expert, long long fm) { return r3dh_moe_blockmap_cap(T, n_expert, fm); }
long long r4d_moe_blockmap_bytes(long long cap) { return r3dh_moe_blockmap_bytes(cap); }
int r4d_moe_blockmap_emit(RadStream s, const int32_t* off, uint32_t n_expert, uint32_t T, uint32_t fm, uint32_t cap, uint32_t* map) {
    return r3dh_moe_blockmap_emit(s, off, n_expert, T, fm, cap, map);
}
bool r4d_moe_in_decode_band(long long T, long long n_expert) { return r3dh_moe_in_decode_band(T, n_expert); }
