# Qwen4 native routed expert declaration probe

RUM19 / RSC35, host-only declaration evidence. Build and execute a real
native Builder and MoeQ against the existing matched F1C IQ8R host build.
This lab test is separate from the live F1C/F3 implementation and does not
add a production provider or alternate executor.

```sh
python tools/lab/radiance/qwen4-native-expert-contract/run.py \
  "$MATCHED_F1C_BUILD" "$NEW_SCRATCH_DIR"
```

Use a completed, immutable host build with compile_commands.json,
the native whole-core f1c_iq8r_test target, its generated native include
tree and libavx.so. Use an isolated scratch directory outside the build.
The runner reuses its compile and link settings for one small translation
unit and writes only new scratch outputs. The receipt hashes the probe
source, native archive, libavx plugin, executable and run log. This is a
diagnostic lab procedure, not an independent build pipeline or an installed
runtime. Do not run against an active build or mix SDK/source revisions.

2026-12-04: 6,224 checks passed using the existing RUM19 F1C host build
(Radiance 2.4.1, exact prior F1C source and archive). For layers 0 and 40,
the native probe identifies rotated INT8 group128, maps every expert
(256, top8), both GU [1024,2048] and down [2048,512], selects their
identity-layout codes and BF16 scale views and exact logical names.
Actual native Builder resolves libavx rows for scatter, input Hadamard
quantisation, GU moe_gemm_q, separate silu_mul and had_quant_act_i8g,
down moe_gemm_q and gather. GU uses token order and down uses sorted
order. Both group and a_group are 128. A group256 weight mutation is
rejected with RAD_E_DTYPE by native MoeQ::probe, before finish or reserve.

The initial test incorrectly required a fused gated_had_quant_i8g row
in the host graph; the actual native host path uses separate SiLU and
Hadamard quantisation. The test now allows either valid native chain
with expected operation counts and order, without requiring a specific
implementation. The test's MTP cell is the expert subgraph at layer 40
with a 4-token declaration band, not a full speculative run. Neither
cell allocates actual model planes, materialises a checkpoint, reserves
a Ctx arena, transfers to a helper, issues a kernel, or measures speed.
All weight metadata is synthetic; Qwen4 physical source inventory and
plan checks remain RSC35. No GPU qualification or production admission.
The next cell binds actual selected native GU/down planes through RUM14
and RUM19 F3, then runs leased native device issue and compares outputs
for the same shapes with helper off/on, including MTP and the 129 tail.
No legacy Runner changes.

## Follow-up: real synthetic RAD loading and native route sidecar cells

The probe now writes two small RADs (layers 0 and 40) containing experts
0, 127, 255, each with actual full-size INT8 GU/down codes and BF16 scale
planes. It invokes the production RUM14 materialize_selected_container
using the native Builder's weight handles (not manually constructed
descriptors); verifies directory bytes, every returned byte against the
immutable deterministic input and guard bytes; tests six transactional
refusals (destination capacity, overlap, staging cap, cancellation,
missing final entry, stale encoding), with all destination bytes and
Program pointers unchanged. 6676 checks passed, 12 planes per layer.
Synthetic RADs are named entries, not a complete model movement group or
quantizer-produced weights. The prior declaration-only evidence above is
historical; no actual model payload or device allocation/issue yet.

routes.cpp consumes the existing RUM19 F3 host sidecar, not a parallel
routing implementation. It needs the reviewed F3 commit
4ec2f62e597575f832a9505c38fba7cda06425af (or a subsequently matched F3
source), whose route_sidecar.h and moe_remote_shm.h must be available.
Build only this diagnostic TU with the component include directory:
```sh
g++ -std=c++20 -O0 -I "$MATCHED_F3_COMPONENT" \
  tools/lab/radiance/qwen4-native-expert-contract/routes.cpp -o "$SCRATCH/routes"
"$SCRATCH/routes"
```
20483 checks passed against an immutable export of that commit. 256 experts,
top8, layer 0/40, ranks 0/1, M=1/2/3/4/8/16/32/64/128/129, one
empty-helper variant and local/remote ownership. Oracle derives routes
independently from original dense router cells, including zero weights.
Missing/duplicate chunks, cross-rank/layer or stale-ticket records,
wrong weight/expert and failed claims refuse. A 128+1 parent pass cannot
deliver until the tail completes, and a stale tail fault latches.
These are native F3 host contract tests only, not actual MTP generation,
TP arithmetic, IPC, GPU event or serving-owner binding proof.
