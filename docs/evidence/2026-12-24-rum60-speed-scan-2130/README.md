# Speed-relevant lines, Radiance 2.12.1 to 2.13.0

RUM60 step 3, card-free. `python -m bigcherry.analysis.upstream_speed_scan <mirror> v2.12.1 v2.13.0` over 232 changed
files; tests and the generated dashboard page are left out. A finding is a place to measure, not a measured loss.

| Pattern that cost speed before | Found | What it means for our layouts |
|---|---|---|
| Forced waves-per-EU counts | none | - |
| Launch occupancy bounds | none | - |
| New load hints | 6 lines, `r3d_gemm_w4a8_skinny.hip` | RUM73 found no container of ours with that encoding |
| New unchained or chained launches | coded two-shot exchange in pieces | 4 and 8 ranks only (RUM73) |
| **A new second launch** | `gemm_inta8_reduce_kernel`, `r3d_gemm_inta8.hip` | **Measure.** Upstream splits the INT8 w4a8 product over K for some shapes and adds the parts in a second launch, which is one more barrier a call. `r3d_inta8_set_split(0)` forces the old single launch for an A B comparison |
| Other new kernels | 10 in all | Image sampler (`flow_sampler`), DeepSeek (`ds41_attn_sparse_sink`, `hc_project_mean`), the skinny row above, `logits_verify_kernel` (only a bf16 head on the XTX, RUM73), the coded exchange. None is a replacement of a row our graphs are known to select; the graph listing of the bump settles it |
| Routing numbers | `kDmaBehindMax` 512 to 2048 (expert mover); `kMTMax` 16 (the skinny row above); `maxit`, `kMaxCompileWork` (not launch code) | The mover limit matters only with live expert moves |

## Still needed on cards, before any tuning

1. Speed with 1 and 8 requests on the served layouts, and a per-launch profile (start, end, barrier bit), on the current
   release (step 1).
2. The same on the 2.13.0 build, compared launch by launch (step 5). For every layout whose graph selects a
   `r3d_gemm_nt_q_w4a8_m16` row, one start with the split forced off.

## All lines

### waves per EU: 0 lines in 0 files

### load hint: 6 lines in 1 files

`libr3d/r3d_gemm_w4a8_skinny.hip`

```
+{ typedef unsigned int v4u_ __attribute__((ext_vector_type(4))); const v4u_ t_ = __builtin_nontemporal_load((const v4u_*)(b + (long long)nrow[c] * b_rb + kk_ / 
+DSTRAW[0] = __builtin_nontemporal_load((const sk_v4u*)p_);                            \
+DSTRAW[1] = __builtin_nontemporal_load((const sk_v4u*)(p_ + 16));                     \
+DSTRAW[2] = __builtin_nontemporal_load((const sk_v4u*)(p_ + 32));                     \
+DSTRAW[3] = __builtin_nontemporal_load((const sk_v4u*)(p_ + 48));                     \
+DSTSC = __builtin_nontemporal_load((const uint16_t*)(sb + (long long)nrow * sb_rb   \
```

### launch occupancy: 0 lines in 0 files

### launch order: 2 lines in 1 files

`libr4d/r4d_ar_twoshot_Nrank_exact.hip`

```
+if (CHAIN) r4d_chain_wait();
+if (CHAIN) r4d_chain_done();
```

### Named numbers that changed: 4

| File | Name | Before | After |
|---|---|---|---|
| core/gen/gen.cpp | `maxit` | - | 500 |
| core/place/mover.cpp | `kDmaBehindMax` | 512 | 2048 |
| core/sample/gbnf_internal.h | `kMaxCompileWork` | 1ull << 31 | 1ull << 32 |
| libr3d/r3d_gemm_w4a8_skinny.hip | `kMTMax` | - | 16 |

### New kernels: 10

- `flow_sampler_kernel` (libgeneric/gen_image.hip)
- `ds41_attn_sparse_sink_kernel` (libr3d/r3d_ds41_sparse.hip)
- `gemm_inta8_reduce_kernel` (libr3d/r3d_gemm_inta8.hip)
- `w4a8_skinny_kernel` (libr3d/r3d_gemm_w4a8_skinny.hip)
- `w4a8_skinny_reduce` (libr3d/r3d_gemm_w4a8_skinny.hip)
- `w4a8_skinny_wmma_kernel` (libr3d/r3d_gemm_w4a8_skinny.hip)
- `logits_verify_kernel` (libr3d/r3d_logits_verify_bf16.hip)
- `r4d_ar_twoshot_coded_pieced_kernel` (libr4d/r4d_ar_twoshot_Nrank_exact.hip)
- `r4dchain_ar_twoshot_coded_pieced` (libr4d/r4d_ar_twoshot_Nrank_exact.hip)
- `hc_project_mean_kernel` (libr4d/r4d_hc_bf16.hip)

### Removed or renamed kernels: 0

