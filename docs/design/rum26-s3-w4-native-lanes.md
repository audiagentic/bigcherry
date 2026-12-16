# RUM26 S3: W4NL64 helper lanes on the engine's expert block

Status: design, card-free (2026-12-16). Not implemented. Plan item: RUM26 (steps "W4, IQ8R and IQ2 use one native routed-expert block", "registry selection ... retire rad0012 and pins", "rad0102 exit"). Line numbers are `engines/radiance/components/moe-remote/moe_remote_gpu.h` unless named.

## What runs today

`native_format()` (l.322) is IQ2, IQ8R and IQR. Those lanes run the engine's `MoeQ` through `NativeHelperExecutor` (`prepare_native_lane` 1529, `enqueue_native` 1565); on small lanes the experimental native prequeue claims the executor's device weight tables once (`prepare_prequeue` 48-166, `Ctx::claim_device_weight_tables`, patch rad0102) and a small kernel rewrites the claimed pointer tables per layer.

W4NL64 takes the other branch of `enqueue_lane` (1001-1360). It runs: activation prepare / route count / prefix / scatter (`moe_lane_front.h`), `lane_select_tables` choosing the layer's rank-3 pointer tables from the device-side request (front.h:190), the GEMM as either the provider row `moe_` (many rows; `libr2d-bc/r2_w4_rows.hip`, and stock libr4d/libr3 rows on gfx1100/gfx1201) or the private GEMV (`moe_lane_gemm.h`: `lane_moe_gemv`, `lane_moe_gemv_w4h2`, chosen by `select_gemv`/`launch_gemv` 239-325 and `gemv_geometry.h`), the gated quant (`lane_gated_quant` or the plugin row), then `lane_route_inverse` and `lane_reduce_tokens(_v)` (`moe_lane_reduce.h`) and `lane_publish_done`.

## Target

W4NL64 is declared to the engine's `MoeQ` like the other formats (`stored_expert_form`, `set_expert_form`: the expert form flags are the existing `expert_nl`/`expert_g64` bits; no new flag): every lane size is one native program, small lanes use the claimed device tables, the format switch in `native_format()`, `int8_pair()`, `select_weight_format` (334) and the W4 branch of `enqueue_lane` disappear.

## What the native path needs for W4 (and does not have)

1. A W4 small-row form in the library rows. The native `moe_gemm_q` row for W4 serves many rows; the 1..8-row decode needs the GEMV forms that are private today (generic and packed-f16 `w4h2`, K-split, LDS geometry). They become rows of the library of the card that needs them (owner rule: the faster kernel is published as the row, never a slower generic one adopted): libr2d-bc for gfx1030, an owned row for gfx1100 (stock libr4d, D2-4) and gfx1201. The geometry choice (`gemv_geometry.h`: LDS bytes, occupancy, K) becomes row constraints and tunables the registry already evaluates (`tune_valid`), not a helper-side selector. RUM25's gate stands: not slower than the private control against the A/A floor; unit-harness hashes per row per arch; the 9-row GEMV measured 5% faster than the private rows, the 1024/256-row output difference of the many-row row is still unexplained and is a blocker for its own slice.
2. Device-selected weight tables for the small-row form: the row takes the rank-3 pointer tables as the `RAD_OPD_WTAB` operand, exactly as the IQ8R small rows do via the claim. Nothing new in the engine; the helper's `build_layer_table` (2265-2329) feeds the same claimed tables the IQ path already builds (the code/scale pointer layout of `LayerTables` is the same four tables per parity).
3. The activation and gated-quant steps use the engine's rows (`had_quant_act_fp8`, `gated_had_quant_fp8`, both already selected by `select_w4_rows` 1815). The lane-length-bounded private `lane_gated_quant` (default on, a recorded win) stays until the native gated quant takes the route count as an argument; that is S5 and needs a measured case.
4. Route handling and reduce (`moe_lane_front.h`, `moe_lane_reduce.h`): the native block has its own scatter/gather rows. Whether they reproduce the helper's summation order and the exact-once chunk publish is open; S4. S3 keeps these two kernels working beside the native GEMM only if the native program leaves the route/result buffers in the layout they read; otherwise S3 waits for S4.

## What each part deletes

| Piece | Lines | Deleted when |
| --- | --- | --- |
| `moe_lane_gemm.h`, `select_gemv`/`launch_gemv`, `gemv_geometry.h` (+test), R3_MOE_WORKER_GEMV_* settings and manifest fields | about 350 | W4 small rows are registry rows |
| W4 branch of `enqueue_lane`, W4 parts of `prepare_lanes`, `native_format()`/`int8_pair()` split | about 400 | all lanes native (needs S4/S5 for front, reduce, quant) |
| pins in `load_plugin` (1855, 1865) and patch rad0012 (76 lines; helper config ABI) | about 100 | row options declared and per-instance (below) |
| rad0102 (80 lines) | 80 | decision below |

## rad0012 pins

The 2026-12-13 audit stands: `native`, `fp16`, `ahalf` and `moe_probe` become declared options of the owned rows; the two launch pins (stock default 0, shipped down-tile 1) become per-instance row selection; only `r4d_trace_on` is read inside stock code libr3d-bc cannot override (a recorded exception, or the helper-specific refusal diagnostic is retired). Sequence: A declare options and make the owned rows instance-aware (no behaviour change, unit harness), B helper resolves the options and launches through retained instances (cutover, Flash-Next old/new alternating), C archive rad0012 unchanged and delete the private symbols and pins. A needs the owned gfx1030 and gfx1201 W4 rows first (D2-4).

## rad0102 exit: needs a lead decision

RUM47 promoted rad0102 into the managed source (three generic core files). RUM26's step says to replace it with "the native claim" and delete it. Radiance 2.8 has no public claim API, so deleting the patch requires an upstream-owned equivalent (a proposal to upstream, or a Radiance-side change), not helper work. Until that exists S3 keeps rad0102; it is the single remaining managed edit the helper needs. Recommend: state the exit as "upstream owns the claim" and leave the patch in place, rather than archive a feature the helper depends on.

## Slices and what each needs

- S3a: owned W4 small-row rows in libr2d-bc (gfx1030) with harness hashes vs the private GEMV; no helper change. Card-free proof for correctness (unit harness), timing needs the A/A floor window.
- S3b: same for gfx1100 and gfx1201 rows (owned libraries, D2-4), plus option declaration (rad0012 step A).
- S3c: helper declares W4 to `MoeQ`, small lanes native with the claimed tables; large lanes unchanged. One Flash-Next window: old/new alternating in one session, stored baseline, Gate E on the release.
- S3d: delete private GEMV, selector, settings, pins (rad0012 steps B/C).
Each slice: boxed GPT review, unit harness gate, no per-model branches, delete what it replaces in the same PR.

## Not exercised

Nothing here ran: no build, no card. Line numbers and the W4 form/flag claims are read from the tree; the `expert_nl`/`expert_g64` declaration for W4 and the equivalence of the native route/gather rows are unverified and are the first things S3c/S4 must prove.
