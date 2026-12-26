# Glimmer on gfx1100, GLM11

The production layout at c6abdb904 is `glimmer15-tp2-xtx-iq8r`, with BF16 keys and INT8 values. The INT8 attention names in `layouts/radiance/graphs.json` describe an older declaration. The RUM73 two-XTX start and the GLM11 inventory for 2130.1.0 identify the packed rows. This is a reachability inventory, not a count of launches.

| Production path | Generated units to retain in libr3d-bc |
| --- | --- |
| H128 GQA16 packed decode, prefill, sliding window and page-16 store | `attn_h128_gqa16`, `attn_window`, `model_bf16` |
| IQ8R narrow GEMM, gated and RMS quantisation | `i8a8` (including its keyed workspace dependency), `fused_quant` |
| BF16 m16, W2A8 and prefetch | `s09_gemm_m16`, its launcher dependency `s09_gemm_m64`, `s09_gemm_w2a8`, `s09_prefetch` |
| Two-rank exact host exchange and gather | `r4d_ar_entry`, `r4d_ar_oneshot_2rank_exact`, `r4d_ar_gather_2rank` and shared wire/normalisation dependencies |

Absence here is insufficient to remove a unit. Other layouts, helper workers, drafting, vision, scratch sizing and alternate dispatch paths can reach additional code. The exclusion test below covers all clients of this plugin, including those absent from the graph snapshot.

## How to check

Build the component with the production patches including uneven expert ownership. From its CMake directory inspect both directions of the link with `nm -Ag --defined-only` and `nm -Ag --undefined-only` on **all** objects below `CMakeFiles/libr3d-bc.dir`. Check the shared object's dynamic exports with `nm -D --defined-only`. None of the following is registered, exported or referenced outside the indicated set.

- `s09_vit_bf16` defines `r4d_rad_gemm_nt_bias`. No descriptor takes its address.
- `attn_qsa_pair_i8` defines `r4d_try_attn_qsa_pair_ghq_i8`. The apparent call in the GQA8 source requires block size 4. This compilation uses the default 16, so the compiler discards the call.
- `grouped_r4d_nemotron_bf16` defines `r4d_rad_embed_attn` and `r4d_nemotron_scratch`. It is the only caller of `r4d_embed_attn_h64_wmma_launch` in `grouped_r4d_attn_embed_h64_bf16`. Remove the pair together.

Keep the other 36 generated units. In particular, the scan unit defines `r4d_gdn_dims` for the recurrent path. The GQA geometry launchers also have dependencies beyond the registered descriptors. Removing just the four units leaves the linker check for undefined symbols enabled.
