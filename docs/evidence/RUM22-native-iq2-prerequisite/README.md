# RUM22 native IQ2 helper prerequisite audit

2026-12-05. **NOT READY**, stopped at the first failing layout/admission stage as the coordination brief directs. Product code +0/-0. No GPU lease, kernel build, model start or canary. Flash-Next W4 path unchanged.

The task worktree began clean on `f8c045959`. Required pass-30 branch `node/native-helper-formats` still points to `e2d1e4948`, its pre-task baseline; there is no implementation commit to merge. Its coordination report says admission/views and the native transport integration are still absent. The requested executor dependency is therefore unavailable in this pass. This is an integration prerequisite, not evidence that IQ2 kernels cannot run.

## First failing stage

A freshly compiled host probe includes this worktree's `experts.h`, compiles this worktree's `experts.cpp` and calls `Container::open`, `describe_expert` and `laid_out_bytes` on the actual DeepSeek RAD. Built using g++-14, C++20, the pinned source ABI headers and function-section garbage collection (unused ownership callbacks are excluded). Initial direct linking needed callback dependencies; the final narrow probe links successfully. Output, exit 1:

```text
layers=43 hidden=5120 intermediate=2304 experts=384 top_k=6 described=1 format=0 device_bytes=-1
```

43 is the helper container's directory layer count, including auxiliary entries, not a replacement for the text model's 40-layer metadata. Dimensions agree with S1: gate/up 4608 x 5120, down 5120 x 2304, 384 experts, top 6. No geometry was invented.

Masked installed 2041.19.4 `bc-serve explain deepseek-helpers --native-config experiments/radiance/RUM22-deepseek/tp2-helpers.yaml --model-root MODEL_ROOT --json` fails before deriving helper budgets:

```text
bc-serve: memory.helper_budgets_mib: an expert has no device layout size
```

This is a baseline reproduction, **not** the requested validation of a bundle containing IQ2 support. There is no such bundle in this pass and no new host-pool requirement to compare with 191 GB available. Prior measured host-pool receipts remain historical; helper fit remains unproved.

## Exact seams and smallest next change

- `serving/experts.cpp`: `describe_expert` leaves IQ2 as format 0; `laid_out_bytes` calls `moe_backend::expert_bytes`, whose matrix-size contract supports only W4NL64 and block FP8. Canonical plane bytes are not the device layout and must not be substituted.
- Native `libr4d/r4d_ds41_ggml_layout.cpp` already defines IQ2 packed layout through libquant's encoding/PlaneKind and native layout hook. Reuse that hook with the loaded-weight path of pass 30; do not copy block constants into serving or add a second loader/executor. Once pass 30 is committed, merge it and extend its one format dispatch, layout and binding consumer for IQ2 before enabling admission.
- gfx1201 already has native ggml rows in libr4d source; gfx1100 S1 proof stands. Source availability is not fresh hardware qualification.
- `components/libr2` neither opts into `R3_DECLARE_GGML` nor lists ggml units in `units.txt`. Port via this existing managed component and shared compatibility layer, then compile and qualify; this audit does not assert those units compile unchanged on gfx1030.
- `archs.yaml` gives gfx1030 `roles: ["helper"]`. TP4 asks it to be an engine and is correctly refused. `configs/flashnext-4gpu.yaml` already places it as a tail helper, with the R9700 as engine and the XTX pair as head helpers. IQ2 helper work needs no engine-role change.

Re-entry: merge the pass-30 implementation; derive IQ2 device bytes from its native layout binding, qualify rows 1/8/512 on each requested actual card with short per-card leases using the S1 oracle gate, build the bundle, rerun helper explain. Do not start the full model in this pass. No equal-bit, numerical, speed or fit claim is made here.

## Receipts

Ignored raw files: `artifacts/logs/manual/RUM22-native-iq2/` (probe source/binary, layout log and explain log). SHA-256:

- `layout.log`: `8829b425bd1e48b5fbff83294bfcc657d1da1216cb0bb1fc5f3c0dc6c6fd060e`
- `explain.log`: `2126a0d44ee2a5ab3db3d14d2bffce77c5dda521876258be14983add9787cc0b`

RUM22 and RUM19 notes updated through Planning MCP; both remain pending. Local commit only, no push as instructed.
