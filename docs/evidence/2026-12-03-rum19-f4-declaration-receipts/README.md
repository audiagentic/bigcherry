# RUM17 / RUM19 F4: declaration receipts, GPU-free (preserved from task scratch)

Recorded 2026-12-02/03. Source: the scratch receipt of the F4 declaration run, kept verbatim below apart from path placeholders (`<f4>` is its
scratch folder, `<dev-root>`, `<work-root>` the machine's roots) and the correction block. The raw outputs are stored here as gzip-compressed receipts with sha256 inventories (see the receipts section); the commands are in the text.

# RUM17 F4 declaration receipts (GPU-free, declaration only)

> **Correction (2026-12-03): the gfx11 provider is libr3, not libr3d.** The device-candidate section below read the row tables of
> upstream's separate native RDNA3 library `libr3d` and concluded NO CANDIDATE / MISSING for several gfx11 cells. The library BigCherry
> deploys for gfx1100 is **libr3**: it compiles libr4d's units for gfx1100 through a compatibility header (`r3_compat.h`, `rewrites.txt`,
> native `*.rw` files) and re-exports every libr4d row whose functions are not stubs. Those gfx11 conclusions therefore described the
> wrong library. For DeepSeek's `moe_gemm_ggml` and `router_scored_topk`, libr3 had no rows in the shipped build because its CMake
> read only the first of libr4d's two declaration blocks; the fix (PR #2084) adds 14 rows, and `ggml-row-check` found them correct on one gfx1100 card (see
> `../2026-12-03-rum22-s1-gfx11-ggml-rows/README.md`). In a build with that fix, `libr3.so` (828 rows) holds a row of each of these names (string check only; constraint text and numerics NOT evaluated for any of
> them except the ggml and router rows): `moe_gemm_i8a8`, `moe_gemm_iqr`, `moe_gemm_w4a8i8`, `moe_gemm_ggml_qk256_gemv`, `moe_gemm_ggml_qk256_tiled`,
> `router_scored_topk_f32`, `ds41_index_topk`, `router_gemm_topk_scatter_bf16`, `moe_scatter_i32`, `moe_gather_bf16`, `gated_quant_fp8`,
> `router_topk_bf16`. So the Qwen35 IQ8R, Flash-Next W4NL64 and DeepSeek gfx11 cells need re-reading against libr3's exported rows and constraints: UNVERIFIED. The world-1 declaration receipts
> (host providers, exit 0) and the TP2 BLOCKED cells below are unaffected: they involve no device library.
>
> **TP2 stays BLOCKED.** The TP2 declaration of Qwen35 IQ8R and Flash-Next W4NL64 fails in this host-only build because the all-reduce ops come from the collective/device plugin, which this build does not load (details below). Nothing in this page is device evidence.



Status: Qwen35 IQ8R, Flash-Next W4NL64 and DeepSeek IQ2 declared at world 1 (all exit 0). TP2 declaration of Qwen35 and Flash-Next is BLOCKED (see below). Nothing here is device evidence.

## What was run
- Source: copy of the composed production source (host-only build tree), own copy at `<f4>/src`; one added tool `f4-declare` (`tools/f4_declare.cpp`, scratch only, not for commit) that calls `rad_tools_load_plugins`, `rad_container_sources(f)` and `rad_tools_declare(plugins, meta, ctx, &prog, {}, nullptr, sources, instances=false)` and writes the Program's ops, bands (host and device resolution, miss reason), and each op's declared weights (encoding string, layout tag, stored dtype, planes). `dump_graph_json` output saved beside it (`*.graph.json`).
- Build: `cmake -S src -B build -G Ninja -DRAD_WITH_HIP=OFF -DBC_KV_CACHE_CMAKE=... -DBC_SERVING_V2_CMAKE=... -DCMAKE_BUILD_TYPE=Release`, `nice -n 15 ninja -j4`, env `ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 RAD_TEST_STRICT=1 OMP_NUM_THREADS=2`; targets rad-kbench, f4-declare, rad-info, libref, libavx, libquant and arch plugins deepseek41, qwen35moe_w8a8, qwen35moe_fp8, qwen35moe_exl3, qwen35_w8a8, qwen4exp_fp8 (exit 0: build.log, plugins.build.log). No GPU lease, no device init (host backend, 1 device [0:host] in every log).
- Declaration ctx: rank 0, world 1, max_tok 2048, max_spec 0, max_enc_patches 0 (mm_max_patches 0), max_seqs 1, max_ctx 2048, instances=false, no sampler. One fresh process per model and per rank (registry is process-global).
- Inputs: the three sparse skeletons (directory only, never served, no weight payload read). Plugin hierarchy loaded: libavx, libref, then the arch plugin(s), libquant.
- Commands (each `ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 RAD_TEST_STRICT=1 OMP_NUM_THREADS=2 nice -n 15 <f4>/build/bin/f4-declare <skeleton> <out-prefix> <f4>/build/radiance_home`) and exit codes:
```
q35 exit 0
fn exit 0
ds exit 0
q35 tp2 rank0 exit 1
q35 tp2 rank1 exit 1
fn tp2 rank0 exit 1
fn tp2 rank1 exit 1
```

## Reading the cells
- HOST ROW = what the registry resolved in the host domain for that op/geometry (selection by the row's constraints; `instances=false`, so no kernel init and no execution). It is a resolution receipt, NOT proof the row computes correctly on that encoding: F1 red/green tests and reference comparison do that.
- LAYOUT = the weight's layout tag after the layout pass, taken from the resolved row's layout hook: `as declared` identity, `rad.planes` (affine planes kept), `ggml_iq2_xxs`. With no device rows in this build the hook consulted is the host row's.
- DEVICE: this build has RAD_WITH_HIP=OFF, so no device rows exist and every band reports `no device kernel for op ... in any plugin`. That is NOT a device-miss result: device cells are NOT EVALUATED here. The "device candidates" below are source-level (row names in the device tables), shape/constraint match not evaluated; real resolution needs a HIP build with explicit GPU_TARGETS (compile-only) and, for placement, a card: not done.
- Weight tier/site shown by the program (`vram`/`device`) are planner defaults without a plan, not receipts.
- Activation dtype = the op geometry's `dtype=` (`i8a8h`: int8 activation with 128-Hadamard rotation, w4nl64a8i8h: int8 activation against W4NL64 weights, `bf16`: bf16 path, `act=` is the gate activation fused into the following op).


## Qwen3.5-35B-A3B IQ8R (arch plugin qwen35moe_w8a8; 256 experts, top-8, 1 shared)
Declared 1326 ops, world 1 rank 0, context 2048. Plugins loaded: libavx, libref, deepseek41, qwen35_w8a8, qwen35moe_exl3, qwen35moe_fp8, qwen35moe_w8a8, qwen4exp_fp8, libquant.

| op | geometry (incl. activation dtype) | count | host row (band) | weight source encoding -> layout, stored dtype, planes | status |
|---|---|---:|---|---|---|
| router_topk | n_expert=256 top_k=8 norm=1 dtype=bf16 | 40 | libavx/avx_router_topk (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| moe_scatter | n_expert=256 top_k=8 expert_base=0 | 40 | libavx/avx_moe_scatter (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| router_topk_scatter | n_expert=256 n_local=256 top_k=8 norm=1 dtype=bf16 expert_base=0 | 40 | libavx/avx_router_topk_scatter (M <= 128) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=1024 K=2048 n_expert=256 top_k=8 group=128 a_order=token dtype=i8a8h N_odd=1024 K_odd=2048 parts=2 a_group=128 | 40 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_gate_up_exps.#.weight`: i8*bf16[1x128]/fwht128 -> as declared, i8, planes `codes` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=2048 K=512 n_expert=256 top_k=8 group=128 a_order=sorted dtype=i8a8h N_odd=2048 K_odd=512 parts=1 a_group=128 | 40 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_down_exps.#.weight`: i8*bf16[1x128]/fwht128 -> as declared, i8, planes `codes` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gather | n=2048 top_k=8 dtype=bf16 act=sigmoid | 40 | libavx/avx_moe_gather (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| gated_quant_fp8 | n=512 group=128 dtype=bf16 act=silu | 40 | libavx/avx_gated_quant_fp8 (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| router_gemm_topk_scatter | K=2048 n_expert=256 n_local=256 top_k=8 norm=1 dtype=bf16 expert_base=0 | 40 | libavx/avx_router_gemm_topk_scatter (M <= 64) | `blk.#.ffn_gate_inp.weight`: bf16 -> as declared, bf16, planes ``<br>`blk.#.ffn_gate_shexp.weight`: bf16 -> as declared, bf16, planes `` | HOST-RESOLVED; device NOT EVALUATED |

DSpark/vision/MTP/encoder check: no weight or op in the declared Program matches vision|dspark|draft|mtp|encoder|audio (script over `q35.receipt.json`). Plugin notes: rank 0/1: 40 trunk layers, 10 full attention + 30 gated delta net, n_head=16 n_head_kv=2 head_dim=256 n_ff=512 vocab=[0,248320) / weights are block-scaled fp8: E4M3 [N,K] with a bf16 [N/128,K/128] scale plane, read by gemm_nt_q at fp8a8 as stored / activations are quantised to E4M3 every step (activation_scheme: dynamic), once per activation: the attention projections share one, as do the delta net's qkv and z / bf16 in the checkpoint: every norm, A_log, dt_bias, conv1d, the embedding, the lm_head (unless a recipe quantised it) and the delta net's in_proj_a / in_proj_b, whose 48 rows are not a whole 128-row scale block and run as a separate gemm_nt / gdn: 16 key heads x 128, 32 value heads x 128, conv width 4, chunk 64; conv row 8192 channels, a/b row 64


## Qwen3.8-Flash-Next W4NL64 (arch plugin qwen4exp_fp8; 512 experts, top-10, 1 shared)
Routing rows are split by geometry: 44 layers without a `protect=` list and four layers that carry one (protected experts), whose geometry string differs only by that list. `router_topk`, `moe_gather` and `gated_quant_fp8` have no protected variant (48 each).
Declared 1538 ops, world 1 rank 0, context 2048. Plugins loaded: libavx, libref, deepseek41, qwen35_w8a8, qwen35moe_exl3, qwen35moe_fp8, qwen35moe_w8a8, qwen4exp_fp8, libquant.

| op | geometry (incl. activation dtype) | count | host row (band) | weight source encoding -> layout, stored dtype, planes | status |
|---|---|---:|---|---|---|
| router_topk | n_expert=512 top_k=10 norm=1 dtype=bf16 | 48 | libavx/avx_router_topk (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| moe_scatter | n_expert=512 top_k=10 expert_base=0 | 44 | libavx/avx_moe_scatter (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| moe_scatter | n_expert=512 top_k=10 expert_base=0 + `protect=<list>` | 4 (one each: `protect=122,143,399,445`, `290,392`, `292,350`, `407,496`) | libavx/avx_moe_scatter (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| router_topk_scatter | n_expert=512 n_local=512 top_k=10 norm=1 dtype=bf16 expert_base=0 | 44 | libavx/avx_router_topk_scatter (M <= 102) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| router_topk_scatter | n_expert=512 n_local=512 top_k=10 norm=1 dtype=bf16 expert_base=0 + `protect=<list>` | 4 (one each: `protect=122,143,399,445`, `290,392`, `292,350`, `407,496`) | libavx/avx_router_topk_scatter (M <= 102) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=1280 K=2560 n_expert=512 top_k=10 group=128 a_order=token dtype=w4nl64a8i8h N_odd=1280 K_odd=2560 parts=2 a_group=128 | 44 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_gate_up_exps.#.weight`: affine:codes=u4[1x1],scale=fp8_e4m3[1x64],scale.1=f32[*x*],table=f32{1x16}/fwht128 -> rad.planes, u4, planes `codes,table` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=2560 K=640 n_expert=512 top_k=10 group=128 a_order=sorted dtype=w4nl64a8i8h N_odd=2560 K_odd=640 parts=1 a_group=128 | 44 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_down_exps.#.weight`: affine:codes=u4[1x1],scale=fp8_e4m3[1x64],scale.1=f32[*x*],table=f32{1x16}/fwht128 -> rad.planes, u4, planes `codes,table` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gather | n=2560 top_k=10 dtype=bf16 act=sigmoid | 48 | libavx/avx_moe_gather (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| gated_quant_fp8 | n=640 group=128 dtype=bf16 act=silu | 48 | libavx/avx_gated_quant_fp8 (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| router_gemm_topk_scatter | K=2560 n_expert=512 n_local=512 top_k=10 norm=1 dtype=bf16 expert_base=0 | 44 | libavx/avx_router_gemm_topk_scatter (M <= 64) | `blk.#.ffn_gate_inp.weight`: bf16 -> as declared, bf16, planes ``<br>`blk.#.ffn_gate_shexp.weight`: bf16 -> as declared, bf16, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| router_gemm_topk_scatter | K=2560 n_expert=512 n_local=512 top_k=10 norm=1 dtype=bf16 expert_base=0 + `protect=<list>` | 4 (one each: `protect=122,143,399,445`, `290,392`, `292,350`, `407,496`) | libavx/avx_router_gemm_topk_scatter (M <= 64) | `blk.#.ffn_gate_inp.weight`: bf16 -> as declared, bf16, planes ``<br>`blk.#.ffn_gate_shexp.weight`: bf16 -> as declared, bf16, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=1280 K=2560 n_expert=510 top_k=10 group=128 a_order=token dtype=w4nl64a8i8h N_odd=1280 K_odd=2560 parts=2 a_group=128 | 3 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_gate_up_exps.#.weight`: affine:codes=u4[1x1],scale=fp8_e4m3[1x64],scale.1=f32[*x*],table=f32{1x16}/fwht128 -> rad.planes, u4, planes `codes,table` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=2560 K=640 n_expert=510 top_k=10 group=128 a_order=sorted dtype=w4nl64a8i8h N_odd=2560 K_odd=640 parts=1 a_group=128 | 3 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_down_exps.#.weight`: affine:codes=u4[1x1],scale=fp8_e4m3[1x64],scale.1=f32[*x*],table=f32{1x16}/fwht128 -> rad.planes, u4, planes `codes,table` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm | N=1280 K=2560 n_expert=2 top_k=10 a_order=token dtype=bf16 | 3 | libavx/avx_moe_gemm (M <= 2048) | `blk.#.ffn_gate_up_exps.#.weight`: bf16 -> as declared, bf16, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm | N=2560 K=640 n_expert=2 top_k=10 a_order=sorted dtype=bf16 | 3 | libavx/avx_moe_gemm (M <= 2048) | `blk.#.ffn_down_exps.#.weight`: bf16 -> as declared, bf16, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=1280 K=2560 n_expert=508 top_k=10 group=128 a_order=token dtype=w4nl64a8i8h N_odd=1280 K_odd=2560 parts=2 a_group=128 | 1 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_gate_up_exps.#.weight`: affine:codes=u4[1x1],scale=fp8_e4m3[1x64],scale.1=f32[*x*],table=f32{1x16}/fwht128 -> rad.planes, u4, planes `codes,table` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_q | N=2560 K=640 n_expert=508 top_k=10 group=128 a_order=sorted dtype=w4nl64a8i8h N_odd=2560 K_odd=640 parts=1 a_group=128 | 1 | libavx/avx_moe_gemm_q (M <= 2048) | `blk.#.ffn_down_exps.#.weight`: affine:codes=u4[1x1],scale=fp8_e4m3[1x64],scale.1=f32[*x*],table=f32{1x16}/fwht128 -> rad.planes, u4, planes `codes,table` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm | N=1280 K=2560 n_expert=4 top_k=10 a_order=token dtype=bf16 | 1 | libavx/avx_moe_gemm (M <= 2048) | `blk.#.ffn_gate_up_exps.#.weight`: bf16 -> as declared, bf16, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm | N=2560 K=640 n_expert=4 top_k=10 a_order=sorted dtype=bf16 | 1 | libavx/avx_moe_gemm (M <= 2048) | `blk.#.ffn_down_exps.#.weight`: bf16 -> as declared, bf16, planes `` | HOST-RESOLVED; device NOT EVALUATED |

DSpark/vision/MTP/encoder check: no weight or op in the declared Program matches vision|dspark|draft|mtp|encoder|audio (script over `fn.receipt.json`). Plugin notes: QSA: dense attention is exact to 2051 tokens of context and --max-model-len is 2048, so the indexer selects every visible block / gated residual: 4 streams of 2560 (10240 wide), low-rank gate 320; 96 connections plus the mixer / the checkpoint's `mtp.` head is not loaded: this deployment does not speculate


## DeepSeek-V4.1-Flash IQ2_XXS (arch plugin deepseek41; 384 experts, top-6, 1 shared, Engram at 2 layers)
Declared 1725 ops, world 1 rank 0, context 2048. Plugins loaded: libavx, libref, deepseek41, qwen35_w8a8, qwen35moe_exl3, qwen35moe_fp8, qwen35moe_w8a8, qwen4exp_fp8, libquant.

| op | geometry (incl. activation dtype) | count | host row (band) | weight source encoding -> layout, stored dtype, planes | status |
|---|---|---:|---|---|---|
| router_scored_topk | n_expert=384 top_k=6 norm=1 route_scale=1.5 score=sqrtsoftplus dtype=f32 | 40 | libavx/avx_router_scored_topk (M <= 2048) | `blk.#.glm_router.correction`: f32 -> as declared, f32, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| moe_scatter | n_expert=384 top_k=6 expert_base=0 | 40 | libavx/avx_moe_scatter (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_ggml | N=4608 K=5120 n_expert=384 top_k=6 a_order=token type=iq2_xxs dtype=bf16 | 40 | libavx/avx_moe_gemm_ggml (M <= 2048) | `blk.#.ffn_gate_up_exps.#.weight`: affine:codes=u8[1x8],grid=u8{256x8},signs=u1[1x1],scale=u5[1x32],scale.1=f16[1x256],scale.2=f32[*x*] -> ggml_iq2_xxs, u8, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gemm_ggml | N=5120 K=2304 n_expert=384 top_k=6 a_order=sorted type=iq2_xxs dtype=bf16 | 40 | libavx/avx_moe_gemm_ggml (M <= 2048) | `blk.#.ffn_down_exps.#.weight`: affine:codes=u8[1x8],grid=u8{256x8},signs=u1[1x1],scale=u5[1x32],scale.1=f16[1x256],scale.2=f32[*x*] -> ggml_iq2_xxs, u8, planes `` | HOST-RESOLVED; device NOT EVALUATED |
| moe_gather | n=5120 top_k=6 dtype=bf16 act=none | 40 | libavx/avx_moe_gather (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| index_topk | width=1025 topk=512 ratio=2 | 3 | libavx/avx_index_topk (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| index_topk | width=2049 topk=512 ratio=1 | 1 | libavx/avx_index_topk (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |
| index_topk | width=2049 topk=512 ratio=1 block=8 | 4 | libavx/avx_index_topk (M <= 2048) | no weights | HOST-RESOLVED; device NOT EVALUATED |

DSpark/vision/MTP/encoder check: no weight or op in the declared Program matches vision|dspark|draft|mtp|encoder|audio (script over `ds.receipt.json`). Plugin notes: DeepSeek-V4.1: 40 layers, hc 4, window 128, 4 kv sources, 8 index sources, 384 experts top-6, Engram at 2 layers

## Whole-program host coverage (all ops, world 1)
- q35: host band resolutions by plugin {'libavx': 1326}; ops on the libref fallback (not libavx): {}
- fn: host band resolutions by plugin {'libavx': 1538}; ops on the libref fallback (not libavx): {}
- ds: host band resolutions by plugin {'libavx': 1725}; ops on the libref fallback (not libavx): {}

## DeepSeek IQ2 notes
- `moe_gemm_ggml` (type=iq2_xxs, bf16 activation) resolves to `libavx/avx_moe_gemm_ggml`; the weight source encoding is the container's IQ2_XXS planes (`codes=u8[1x8], grid, signs, scale...`) with layout tag `ggml_iq2_xxs`. This row exists only when libavx is compiled with AVX_HAVE_GGML (libref's own ggml rows need REF_HAVE_GGML); both defines were ON in this build (libquant sources beside them), so the cell is HOST-RESOLVED here. An out-of-tree libavx/libref build without those sources would make it MISSING: that condition must be re-checked in any other build, not assumed.
- Token embedding and lm_head are Q6_K ggml (`embed_lookup_ggml`, `logits_gemm_ggml`, host rows resolved); Engram: `ngram_ids` host row resolved (`blk.1`, `blk.14` `engram_mult`); `embed_lookup_planes` resolved for the u4-plane per-layer embedding. Disk placement of the Engram table is a planner/loader matter, not a declaration receipt (not evaluated).
- Attention/index ops (`index_topk`, hyper-connection, sparse attention) resolved on host rows too; they are outside the expert-projection scope of this table.

## Flash-Next notes
- Four of the layers (`protect=` variants) hold experts as dense bf16 `moe_gemm` for the protected expert subset (n_expert 2 or 4 per layer) next to a quantised `moe_gemm_q` for the rest (n_expert 508/510): both host rows resolved; weight encoding bf16/plain vs `affine:...u4...table...fwht128` (layout `rad.planes`).
- W4NL64: codes u4 + fp8_e4m3 scale per 64 + f32 second-level scale + 16-entry f32 table, Hadamard-128 rotated; activation i8 (`w4nl64a8i8h`). The reference/host row accepts the layout hook (`rad.planes`); numerical equality with the device row is NOT established by this receipt.

## Device candidates (SOURCE-LEVEL ONLY; not resolved, not compiled here)
SUPERSEDED reading (see the correction above): this section names upstream's separate native RDNA3 library libr3d as the gfx11 provider, which is not the library the project deploys for gfx1100. Row tables by name and constraint text: libr3d = gfx11xx, libr4d = gfx12xx (the R9700); libhalo is Strix Halo gfx1151, not part of this hardware set. Matching was read from the row constraints in source; no compiled resolution was run, so every line is a hint, not a result.
- Qwen35 IQ8R `moe_gemm_q` dtype i8a8h (N=1024/2048, K=2048/512, 256 experts, top-8, parts 2/1): gfx12 (libr4d): `moe_gemm_i8a8` (i8a8h text, N multiple of 64, K multiple of 128, group 128) and `moe_gemm_iqr`. gfx11 (libr3d): the only i8a8h rows are `model_moe_iqr_{768_512,512_768,1280_1280}_strict`, constrained to K=2560, n_expert=512, top_k=10 (a different model) -> NO CANDIDATE for this geometry by source. Other expert ops: libr4d has `router_topk_bf16`, `router_topk_scatter_bf16`, `router_gemm_topk_scatter_bf16`, `moe_scatter_i32`, `moe_gather_bf16`, `gated_quant_fp8`; libr3d has `moe_router_topk_bf16`, `moe_router_topk_scatter`, `moe_scatter_small`, `moe_gather`, `gated_quant_fp8_bf16`, and no `router_gemm_topk_scatter` row by that name (the host row `avx_router_gemm_topk_scatter` is resolved, so a gfx11 device cell for it is MISSING by source).
- Flash-Next `moe_gemm_q` dtype w4nl64a8i8h (512 experts, top-10, K=2560/640): gfx12: `moe_gemm_w4a8i8` (its text names w4nl64a8i8h) -> candidate. gfx11: rows `moe_gemm_w4a8`, `moe_gemm_w4a4`, `moe_gemm_mxfp4a8`, `moe_gemm_q_e4m3`; none names w4nl64a8i8h -> NO CANDIDATE by source (constraints not read in full). Protected-layer bf16 `moe_gemm`: rows in both.
- DeepSeek IQ2 `moe_gemm_ggml` iq2_xxs (384 experts, top-6, K=5120/2304, bf16): gfx12: `moe_gemm_ggml_qk256_gemv` (M 1..16) and `_tiled` (any M, K multiple of 256, up to 1024 experts; text lists iq2_xxs) -> candidate. gfx11: no `moe_gemm_ggml` row (libr3d has no ggml rows) -> MISSING by source. `router_scored_topk`: libr4d `router_scored_topk_f32` only -> gfx11 MISSING by source. `index_topk`: libr4d `ds41_index_topk` only.

## BLOCKED cells (explicit, nothing faked)
- BLOCKED: Qwen35 IQ8R TP2 declaration (rank 0 and rank 1, world 2): `rad_tools_declare` returns RAD_E_INVAL (-12) with `no loaded kernel plugin declares op 'ar_rmsnorm_quant_fp8'` (the all-reduce ops come from the collective/device plugin, absent in this host-only build). Exit 1 both ranks. Needs the device plugin set (compile-only declaration with the ar_* schemas) -> next step: build libhalo (or the collective plugin) with explicit GPU_TARGETS without a card and rerun the same two commands.
- BLOCKED: Flash-Next W4 TP2 (rank 0 and 1): RAD_E_NOSCHEMA (-8), `no loaded kernel plugin declares op 'ar_hc_write'` (repeated per layer). Exit 1 both ranks. Same remedy.
- NOT RUN (no model/skeleton for it): DeepSeek IQ2 TP2, Qwen35 IQ8R TP1 on the 27B dense, drafter/DSpark/vision declarations (deliberately off: max_spec 0, mm_max_patches 0; the program holds no such weights/ops).
- NOT EVALUATED: every device cell; planner placement/tier/site; Engram disk placement; numerical equality of any host row with its device counterpart.
- The sampler chain is not declared (tool passes no `also`); the earlier rad-kbench route declares it.

## Raw receipts (stored here, gzip, deterministic)

The raw declaration receipts and graph dumps are 0.5 to 1.8 MB each, so they are stored gzip-compressed. `gzip -dc receipts/NAME.json.gz | sha256sum` must give the raw hash. Totals in the tables above (1,326 / 1,538 / 1,725 ops) were counted from the `*.receipt.json` files.

| File | Raw bytes | sha256 of the raw JSON | sha256 of the .gz |
|---|---:|---|---|
| `receipts/ds-bytes.graph.json.gz` | 622,098 | `0654e3d483b3b7dc052fe706f594bbd8761649becebad300f3d837741f937c58` | `2a5be5bd4f4b8ec03d7f0e45d464bf06ccd81bc25ece3cc3d6b254a94bd21de2` |
| `receipts/ds-bytes.receipt.json.gz` | 1,777,722 | `b867d1243caec5e09a9d8c3d09303295d2b8a15ab4347f0b3a18e5593775499d` | `2f505f08d905d9772965c79a2ea21c518b4261754bf65407a9335b1570284087` |
| `receipts/ds.graph.json.gz` | 622,098 | `0654e3d483b3b7dc052fe706f594bbd8761649becebad300f3d837741f937c58` | `2a5be5bd4f4b8ec03d7f0e45d464bf06ccd81bc25ece3cc3d6b254a94bd21de2` |
| `receipts/ds.receipt.json.gz` | 1,770,622 | `e73310285e2a0ebe2a2612be9feea4ab8dd24e63c472083756f59fe8aa3eaf72` | `044a655eb1c88e1f303857526e4076ee3a24d55c69124134111591bb7f6dfcb1` |
| `receipts/fn.graph.json.gz` | 1,723,726 | `943a34670de89e3cd2195ba6b57667dd2be2b65d20c9e1a25288cce171e64bd9` | `5e0707a594b0750c5d2432c1f2535e4a4a0d87a1df76de6950aac288b20e3071` |
| `receipts/fn.receipt.json.gz` | 1,849,188 | `70618c695e64693e39f1573ba4ec87530c1bfe8a5923d5ecf6193e91824ede68` | `d1177073a457f4bc88bc7721458729d663af37dcd0576bb28fc34b7f2fd28675` |
| `receipts/q35.graph.json.gz` | 553,879 | `34bdb52e2e4d8874824de07583a624e7083ca6100130aac74f1e9f0a1dc99456` | `4afb9eec2eeaa1bcd478a345a02192fc6f9278ba3b4a904474db96f18921091c` |
| `receipts/q35.receipt.json.gz` | 1,427,128 | `d272887c51d25331a2024a97fdcc60f87f9a4715d917fc323ccbb9d5cb0fe497` | `66488c752e247861ff7891fd5e19eba55cf049a6f37db8b58a5b5528926685e9` |

Logs and exit codes (stored verbatim, the `.log` files under `.txt` names because logs are not tracked):

| File | sha256 |
|---|---|
| `receipts/ds-bytes.txt` | `9dd7bed4c97a6133d8699c72847df04bcf22195dd3c7da878c2581e91cea22ba` |
| `receipts/ds.txt` | `9dd7bed4c97a6133d8699c72847df04bcf22195dd3c7da878c2581e91cea22ba` |
| `receipts/fn-tp2r0.txt` | `eb3a5d215c021a67e001604fed3cfc70132b9fa70fa45be0818b31148b81c69e` |
| `receipts/fn-tp2r1.txt` | `eb3a5d215c021a67e001604fed3cfc70132b9fa70fa45be0818b31148b81c69e` |
| `receipts/fn.txt` | `468beea857ab34407ca588b640f9bf5d317ba86ccd1f9512d847f507ee345a2b` |
| `receipts/q35-tp2r0.txt` | `7a12cfb77496ac7edde8bf6109ae19a973313e13eca4bd40bfc1e37cd7c28da5` |
| `receipts/q35-tp2r1.txt` | `7a12cfb77496ac7edde8bf6109ae19a973313e13eca4bd40bfc1e37cd7c28da5` |
| `receipts/q35.txt` | `475ed5c32e3d99ec5a7735cce2a00b32183bbf24f9b5ac4c8a4226a0399da258` |
| `receipts/exitcodes.txt` | `ee9e9a3688a79d75645749813202a9eaa712eeb914e8110b5658c7e00dd0cb05` |
