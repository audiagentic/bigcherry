# rad0094_f1c_iq8r_host_test

**Status:** untested
**Plan item:** RUM19

## Summary

Adds the first F1 part C cell: a host-only native MoeQ quantised routed expert test for Qwen IQ8R's `moe_gemm_q i8a8h`. Experimental only, selected by `f1c-iq8r-host`; no production membership or arithmetic changes.

## Outcome

The CPU baseline issues seven real libavx ops through native MoeQ declare/step and Program/Ctx: scatter, Hadamard int8 quantisation, GU GEMM, SiLU, Hadamard int8 quantisation, down GEMM and gather. The absent fused `gated_had_quant_i8g` uses GateQuant's native split fallback. `gated_quant_fp8` is not this rotated-int8 chain's producer.

The independent scalar comparator reads immutable synthetic weight codes and BF16 scales and the actual quantised activations. It gates GU/down products and gather with an arithmetic-derived bound. It does not independently validate SiLU or Hadamard quantisation against the original BF16 input. No full-model, checkpoint loading, W4, mixed-class, helper-slot, transport, GPU or performance qualification is implied; F1C remains open pending those cells and independent review.

## Detail

The bounded fixture has four experts, top-2 routing, D=128, F=256 and 64-token native passes. Real native weight handles have known `i8*bf16[1x128]/fwht128` source encodings; codes and scales are bound in native parity tables. All intermediates are persistent so the comparator can inspect them after issue. `record_passes=false` preserves changed external routes.

The reference computes each signed integer group dot exactly (`128*127^2 < 2^24`, also below int32 overflow) and applies the stored scales in double. This is a mathematical reference, not a description of every native accumulation path. In libavx `avx_moe.cpp`, `moe_gemm_q` tries `gemm_q_bf16_jobs` then `gemm_tile_f32_jobs` (`avx_gemm_tile.cpp`). The grouped AVX512_BF16 path packs INT8 codes exactly as BF16, forms exact f32 integer group sums with `vdpbf16ps`, then accumulates `(sub*activation_scale)*weight_scale` in f32. The fallback `tf_core` instead widens the INT8 codes to f32 and multiplies each activation by its F32 scale and each weight by its BF16 scale **before** accumulation. Its `tf_kernel` uses f32 multiply/add or FMA across K; `td_kernel` uses lane accumulators and a final `vf_hsum` tree. There is no fp16 intermediate. Both drivers use `tile_store` to round once to the declared BF16 output. The previous grouped-only f32 derivation was invalid for this fallback and is superseded.

With reduction width `W=128` (GU) or `256` (down), let `L=sum_k abs(a_code[k]*a_scale[group]*w_code[k]*w_scale[group])`, `u=2^-24` and `gamma_n=n*u/(1-n*u)`. Two operand scale roundings, at most W product roundings and W addition roundings, plus at most four horizontal reduction levels are conservatively bounded by `float_error=gamma_(2*W+8)*L`. FMA reduces the number of roundings; this also dominates the grouped path's two scale multiplications and G group additions. Taking absolute **individual** products covers cancellation within a group. Final BF16 RNE adds `2^-8*(abs(reference)+float_error)`. Gather propagates the down bounds, adds `gamma_(2*top_k)` for products/additions, then its BF16 rounding. Checked scale ranges keep all nonzero operands, products and partial sums normal and finite. No measured tolerance is fitted.

Activation arithmetic is deliberately outside this comparison: the actual native `had_quant_act_i8g` in `avx_quant.cpp` widens BF16 input to f32, performs f32 FWHT and emits INT8 codes plus F32 per-group scales. GateQuant's split fallback materialises BF16 SiLU-times-up before that quantiser. Their rounding is represented by the actual inspected quantised buffers, not independently bounded against original BF16 input.

The dense fixture suffices for **uniform coefficient-scale** sensitivity. Across nonzero baseline cells, maximum L/abs(reference) is 1 for GU and 3.28384725342 for down. Maximum bound/abs(reference) is 0.392204734209% and 0.400843167430%, respectively. Correct and +1%-scaled result intervals have separation at least `0.01-2.01*bound/abs(reference)`: **0.211668484240% (GU)** and **0.194305233466% (down)** of reference. The test prints and asserts positive separation for each projection on every invocation. A uniform negative 1% error has a larger gap. The BF16-stored scale mutation is actually +1.0416667% (`97/96`), so its gap is larger still. This does not claim sensitivity to every isolated coefficient perturbation, or to uniform scaling of an exactly zero result. Intermediate projection checks matter; no such sensitivity claim is made using gather alone.

M=1,2,16,64,65, all-empty routes and route rotations run on one reused context. The final pass of M=65 is checked against the staged oracle; its first 64 output rows must equal the preceding M64 result. Repeated shrink/reexpand changes route inputs. The oracle reconstructs expert sorting from the original external route formula rather than trusting scatter's output. Mutation runs must exit nonzero: `F1_MUTATE=oracle`, `scale`, `plane` (wrong projection codes), `route`, `weight-1pct`. Baseline passes 1150 checks in two cases. The five mutations have distinct first named failures:

| Mutation | First assertion |
|---|---|
| oracle | oracle zero activation gives zero projection |
| scale | bound weight scale exponents match immutable plane |
| plane | down projection rounding envelope expert 2 |
| route | route expert offsets match external ids |
| weight-1pct | GU projection rounding envelope expert 2 |

The zero-vector control and exact BF16 scale-exponent comparison are unconditional semantic checks; per-expert numerical and gather checks continue to run after a failure. No first assertion is shared. The last mutation multiplies expert 2's weight scales by 1.01 then rounds to their declared BF16 storage, so the represented perturbation is quantised, not exactly 1% at every coefficient.

The test's admission guard validates selected native plane metadata, dtype, extents, source and pointers before Ctx reserve. Negative cases stale the scale's selected plane or extent and require a named `moe_gemm_q` refusal with zero Ctx initialisations/arena bytes. This is fixture admission, not evidence of an added production admission guard.

Build through native CMake with `RAD_WITH_HIP=OFF`, targeting `f1c_iq8r_test` and `libavx`, using whole-core linkage/exports. Run with `ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 RAD_TEST_STRICT=1 OMP_NUM_THREADS=2 RAD_TESTPLUGIN_HOME=<build>/radiance_home <build>/tests/f1c_iq8r_test`. Require baseline exit 0 and each mutation exit nonzero in a separate process. Do not skip missing rows: emit BLOCKED before reserve and fail. No promotion.
