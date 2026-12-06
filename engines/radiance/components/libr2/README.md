# libr2

## Summary

A subset of Radiance device kernels adapted for RDNA2, built against the
pinned engine sources. It currently supplies expert computation and
activation quantisation for the remote-MoE worker; it is not a complete
replacement for Radiance's upstream kernel library.

## Outcome

Limited to the rows listed in `units.txt`. Unsupported W4 integer-matrix and
attention units are omitted. Each added row requires a successful build and
comparison against the host reference.

## Detail

The `r3_mma16.h` compatibility tile uses shared-memory permutation and
FP32 operations where RDNA2 lacks WMMA. `r2_registry.cpp` registers only
built rows. `rewrites.txt` adapts the store-wait instruction. The block rule in
`native/r4d_moe.hip.rw` keeps signed INT8 entry points and omits W4 integer WMMA entry points from the shared MoE unit, preserving the
E4M3 activation forms used by the helper. The build
reuses the shared rewriter and compatibility headers from `../libr3`.

The [remote-MoE component](../moe-remote/README.md) is its main consumer.
See `docs/planning/active/patching-radiance-rdna3/RAD23.md` and RCS07
for design and qualification history; [component.toml](component.toml)
declares the build outputs.

## W4 many-row row

`r2_w4_rows.hip` declares `moe_gemm_w4a8_rows`, a `moe_gemm_q` row over libr4d's `moe_gemm_w4a8` (same schema, layout,
relayout and scratch, one priority higher) for w4nl64a8h: one block an (expert, column tile) walks all of the expert's
routed rows (OutputLane up to 309 gate/up and 922 down rows, quad-DPP above), then a zero-fill kernel writes the dropped
rows and a narrower class's trailing columns. Operand forms the kernels cannot take (stacked weight planes, a split, a
differently pitched scale) go to `moe_gemm_w4a8`. Measured on gfx1030 it takes a quarter to a third of the grouped row's
GEMM time from 64 rows up (docs/evidence/2026-12-06-rum26-w4-anchor).

## W4 host contract test

Configure against a matched Radiance SDK and source tree (the existing component
configuration requires HIP source metadata), then build only the host target:

```sh
ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 nice -n 15 cmake \
  -S engines/radiance/components/libr2 -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRADIANCE_SRC="$RADIANCE_SRC" \
  -DCMAKE_PREFIX_PATH="$RADIANCE_SDK;$ROCM_PATH" -DR2_TARGETS=gfx1030
ROCR_VISIBLE_DEVICES=99 nice -n 15 cmake --build "$BUILD_DIR" \
  --target r2_w4_rows_contract_test -j4
ROCR_VISIBLE_DEVICES=99 nice -n 15 ctest --test-dir "$BUILD_DIR" \
  -R '^r2_w4_rows_contract$' --output-on-failure
```

Set the variables to your matched SDK, source, ROCm installation and task build
directory. The component runner uses the alias target `r2_w4_rows_contract`,
which builds the same executable and matches the CTest registration.

This CPU-only test checks parameter presence/type/refusal boundaries, schema
positions, structural live tensor bounds and strides, checked arithmetic, GU/DN
part mapping and form crossovers. Named parameter cases isolate zero and
negative divisible dimensions from divisibility failures. It enqueues no device
work and does not establish numerical correctness or performance.

## Experimental native rotated INT8 (Qwen4 / RUM19)

R2_EXPERIMENTAL_I8 is ON by default. Disabling it fails configuration with
a declared-capability diagnostic. The normal gfx1030 build includes
moe_gemm_i8a8 and moe_gemm_i8a8_mod4 from the matched native libr4d source.
The shared launch, scratch, layout, route sorting, GU/down classes and
quantisation remain upstream's; the gfx1030-specific signed INT8 tile is
r2_i8_tile.h. It consumes the gfx12 byte fragments directly using wave32
lane exchange and four signed v_dot4_i32_i8 instructions per output per
16-K tile. No float round trip, unsigned or INT4 support, private helper
executor, alternate encoding, or legacy backend admission. The CMake
switch is isolated to this component and refuses other GPU targets.
The registry requires both rows exactly once with real launch functions;
`R2_DECLARED_I8_ROW_UNAVAILABLE` names a missing, duplicate or stubbed declaration;
missing, duplicate or stubbed declarations refuse native plugin open with
RAD_E_NOKERNEL and a row-specific reason. Plugin metadata declares
signed INT8 qualification as unqualified. Production qualification still requires
the device and model gates below. This is a correctness-first tile, not a measured speedup.

Build only in a scratch directory against the exact matched source and SDK:
```sh
cmake -S engines/radiance/components/libr2 -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRADIANCE_SRC="$RADIANCE_SRC" \
  -DCMAKE_PREFIX_PATH="$RADIANCE_SDK;$ROCM_PATH" \
  -DR2_TARGETS=gfx1030 -DR2_EXPERIMENTAL_I8=ON
cmake --build "$BUILD_DIR" --target libr2 r2_i8_tile_test -j2
```
Do not start a heavy build during another agent's measurement. Under the
lead-scheduled device lease, run r2_i8_tile_test on the 6900 XT (expect
1,024 exact signed i32 outputs including mixed signs, extrema, sparse
asymmetric inputs and nonzero accumulators over 128 K). Run the matched
r4d_selftest with the experimental libr2.so, separately selecting
moe_gemm_i8a8, moe_gemm_i8a8_mod4, had_quant_act_i8g and
gated_had_quant_i8g. Require actual non-skipped execution and reference
agreement. Repeat W4 and E4M3 activation regression cases on the default
build. Inspect actual native row/layout selection and test the Qwen4
full-width GU [1024,2048] and down [2048,512] group128 BF16-scale
fwht128 planes, 256 experts, top8, M=1/2/8/16/32/64/128/129, changed
routes, empty slots, and MTP expert layer. Stock tests alone do not
qualify those model-specific cells.

RDNA4 libr4d and RDNA3 libr3 already have the native moe_gemm_i8a8 row
and the group128 (a_group128/256) envelope. Do not implement a second
INT8 helper transport or edit legacy describe_expert, archs.yaml or Runner
to bypass the existing refusal. RUM19 F1C/F2/F3/F4/F5 and H4a own native
selected-plane materialisation, route-completeness/event retirement,
owner binding, local-versus-helper equivalence and measured throughput.
Add Qwen4 GU/down and MTP to those native acceptance cells. Prefer the
native row on the helper and engine; optimize RDNA2 separately only if
actual issue and performance evidence warrants it. Do not advertise
libr2 native INT8 admission until its device row, helper binding, full
model correctness and performance gates pass.

2026-12-04 card-free evidence (pinned BC-composed source 9920e798...):
rewrite succeeded; 12 host/device syntax passes (gfx1030 tile test,
moe enabled/disabled syntax controls, fused quant, quant_act_fp8; gfx1100 default moe).
The small tile test's device assembly was assembled into an actual
gfx1030 ELF and disassembled: 32 v_dot4_i32_i8 instructions in the
loop body, wavefront_size 32. No full plugin code generation/link,
GPU test or timing yet.

## INT8 tile A/B investigation

The baseline uses four B exchanges and 32 A exchanges per wave tile.
The optional R2_I8_TILE_REUSE_B=ON (requires R2_EXPERIMENTAL_I8=ON)
uses the lane's own B half and exchanges only the other half. The A
half selection follows it; the integer sum is unchanged algebraically.
The original experimental form remains the default. Compile the same
r2_i8_tile_test and libr2 in two separate directories. GCC/ROCm matched
build inputs and plugin order must otherwise be identical.
Card-free clang gfx1030 device assembly at -O2: baseline 32 signed dot4
and 36 ds_bpermute_b32 instructions; reuse-B 32 and 34 respectively.
These are static instruction counts, not measured latency or throughput.
Both variants must pass the exact device test before any full-row run.

For decode, the key question is whether few-row grouped GEMM spends
time on tile exchanges or weight loads. Measure M=1,2,4,8,16 and sparse
top8 routes, full-width GU and down, warm/cold expert sets, MTP verify
and draft. For prefill, use M=32,64,128,129,256 and realistic expert
histograms. The shared r4d_moe launcher already has a wider 256-column
sorted-down path for INT8 when every class is whole tiles; its dynamic
64-row crossover is presently W4/I8-specific, not INT8-weight evidence.
Do not transplant W4 crossover thresholds. Compare existing native
row bands first, then add a few-row/output-lane or larger-tile candidate
only if profiling shows benefit. Use native moe_gemm_q declaration,
layout and gather rather than another helper-specific kernel ABI.
Require numerical parity, issued row identity, helper transport and
full-serving metrics. No GPU measurement, full build, or promotion.
