# H13a one-cell legacy execution contract

Measurement-only extension of H06/H07, retired with the legacy executor at H5.
Only `lane_moe_gemv_w4h2<true>` executes: M1/E512/TK10, N0=N1=1280,
K0=K1=2560, gate/up halves 640 each. No worker, model or transport executor.
The opt-in CMake target remains EXCLUDE_FROM_ALL and has no installation rule.

## Host commands and dependency

`w4_decode_cell.py` is the real-geometry sibling of `w4-decode-check.cpp`.
It requires NumPy. H04's canonical `kbench_route_fixture.py` is supplied explicitly
from this checkout; its owner PR #2140 has merged. No private H04 API is used.

```sh
export ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99
export H04_ROUTE_TOOL=tools/lab/radiance/kbench_route_fixture.py
# OUT is fresh task scratch under the configured work root.
mkdir -p "$OUT"
python tools/lab/radiance/w4_decode_cell.py generate "$OUT/operands.bin" \
  --route-tool "$H04_ROUTE_TOOL" --seed 17 > "$OUT/generate.json"
H04_ROUTE_TOOL="$H04_ROUTE_TOOL" BC_WORK_ROOT="$OUT" OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s tools/tests/lab -p test_w4_decode_cell.py
python -m unittest discover -s tools/tests/lab -p test_legacy_lane_bench.py
bash tools/lab/radiance/w4-decode-check.sh "$OUT/toy-oracle" --selftest
```

The generator emits synthetic traffic and weights at the real model geometry.
It constructs an H04 v3 capture, calls its public decoder and semantic validator,
and freezes canonical BF16 plus logical W4 codes/scales. The H04 module SHA256
and operand SHA256 are printed. Seed17 is reproducible for the recorded NumPy
version; preserve the actual file, do not rely on a future RNG implementation.
The narrow format supports ten distinct routed runtime slots, one token, all
slots 0..9 present, no dropped routes. It is not a general capture exporter.
An actual capture needs its paired canonical BF16 and weight export; v3 alone
cannot reconstruct the absent BF16 plane. That integration remains UNVERIFIED.

## Operand wire format, version 1

All integers and floats are little-endian; no padding or paths. Exact size is
33,289,992 bytes. Both readers reject shorter/longer files before allocation.

| Section, in order | Bytes / shape |
| --- | --- |
| Header | seven u32: `0x41333148`, version1, N1280, K2560, E512, TK10, capture length4844 |
| H04 v3 capture | 36-byte header, 512 i32 runtime slots, 10 routes `<iiHH>`, 2560 E4M3 activation codes, 20 F32 scales; total4844 |
| Canonical BF16 | 2560 u16, pre-Hadamard source |
| Weights, repeated ten times in ascending routed **runtime slot** order | 1280x2560 u8 logical W4 codes (0..15), then 1280x40 u8 E4M3 weight scales |

The capture layer is allowed in 0..127. Each route has token0, model expert,
finite BF16 route weight and top-k slot. The capture runtime slot map translates
model expert to pointer-table slot. All entries must be -1 or 0..511; routed
entries must be present and distinct. Sort mapped slots; construct exclusive
`off[513]`, and `sorted[r]=token*10+slot`. Route weights are retained but do not
multiply gate/up outputs; reduction is outside this row-kernel boundary.

Weights are canonical **post weight-Hadamard/quantisation logical codes**, not
original dense BF16 model weights. Stored scales already include the production
rotation convention. The adapter packs each eight codes into four bytes:
`byte[b]=code[b] | code[b+4]<<4`. No native libhalo layout is exported here.
The host reference uses logical codes directly; it does not read the adapter's
packed representation. All canonical BF16, scales and codes are validated;
E4M3 0x7f/0xff are refused. The oracle independently derives the rotated E4M3
plane from canonical BF16 and requires exact q/scales agreement with the capture.
The C++ reader validates structural/finite rules; this BF16 derivation is the
host oracle's responsibility and must pass before accepting a device result.

Raw output is exactly 10x1280 little-endian BF16, sorted-runtime-slot row order,
gate then up; no header or guard bytes. Both reference kinds ingest this shape.
`--reference int8` describes an independent hypothetical INT8 result at the same
logical boundary; it must not be used to qualify E4M3 legacy output as INT8.

## Production rules and independent reference

Repository citations are to the unchanged production component. External paths
below are relative to the matched Radiance source root (`RADIANCE_SRC`), whose
source hashes must be retained with a run; they are not an installed ABI claim.

| Rule | Production source |
| --- | --- |
| Runtime expert mapping, flat token/top-k slot | `engines/radiance/components/moe-remote/moe_lane_front.h:155-172` |
| W4H2 production GU launch arguments, stride, N/K, part pitch | `engines/radiance/components/moe-remote/moe_remote_gpu.h:997-1005`; ceil grid `:914-915` |
| W4 table, scale /64 and 2^-13, rotated operands | `engines/radiance/components/moe-remote/moe_lane_gemm.h:13-18`, table `:33-34` |
| Expert parity and table index, sorted token addressing | same file `:386-407`, `:415-416` |
| E4M3 decode, including subnormal m*2^-9 | same file `:20-30`, half activation conversion `:408-412` |
| Byte/nibble order and half2 products | same file `:432-445` |
| Weight /64 and activation /128 scales, FP32 accumulation | same file `:447`, shuffle `:450` |
| BF16 nearest-even and gate/up column map | same file `:452-456` |
| BF16 load, unnormalised Hadamard before quantisation | `libhalo/halo_quant_act_fp8.hip:78-89`; `libhalo/halo_fwht.h:11-18,40-61` |
| Per128 absmax, scale max*(1/448 or 1/127), zero-group scale1, F32 inverse | `libhalo/halo_quant_act_fp8.hip:88-95` |
| INT8 clamp +-127 and nearest-even, E4M3 clamp +-448 | same file `:97-113` |
| E4M3 nearest-even normal/subnormal encode and finite saturation | `libhalo/halo_fp8_wmma.h:62-91` |
| INT8 MoE uses identical W4 scales with compensating staging factors | `libhalo/halo_moe_gemm_q.hip:135-141,867-870,1961-1971` |
| Weight rotation normalisation folded in stored scale | `libhalo/halo_quant_act_fp8.hip:46-49` |

The writer rotates by seven staged FP32 butterflies and packs E4M3 via scalar
IEEE bit rounding. The oracle recursively evaluates the Sylvester definition,
rounding at each FP32 level (an exact dense matrix dot would lose stage rounding).
The two implementations use separate code paths and are checked at mixed BF16
exponents as well as powers of two. INT8 uses independent nearest-even numeric
rounding. E4M3 selects the nearest enumerated finite value, choosing the even
encoding at exact ties; no production bit-packer is imported. Each reference
sums logical `level[code] * E4M3(weight_scale) * 2^-13 * activation * act_scale`
in FP64 and checks every BF16 output.

The error envelope is analytic, not fitted to output: with u=2^-24 and
j=2K+64, gamma=j*u/(1-j*u), allow
`gamma*sum(abs(products))*(1+2^-8) + abs(reference)*2^-8 + 2^-133`.
It conservatively includes FP32 accumulation/scaling and BF16 RNE. It is not a
bit-exact simulation of the wave32/wave64 reduction tree. Half operands are exact
for the finite codebook/E4M3 values admitted here. Nonfinite output always fails.
UNVERIFIED: compiler instruction/reduction behaviour and subnormal flush on each
ISA, hardware E4M3 conversion parity with the software reference, native physical
layout/launch, real model weight/capture provenance and serving quality. The
INT8 logical reference is not an executed native provider or a conversion timer.

## Device CLI and receipt (card window only)

Do not run this section with the offline mask as a substitute for a leased card.
Use a fresh output directory, an approved build/fixture and a lead-scheduled
one-card window. The card's lease sets device visibility; logical device0 is
selected by the adapter. No power, clock or other device setting is written.

```sh
# Inside the already approved lease; use an external wall-clock deadline.
timeout 60s "$BENCH" --execute "$OUT/operands.bin" "$OUT/device.bf16" \
  "$OUT/launch.json" 6 10
python tools/lab/radiance/w4_decode_cell.py receipt "$OUT/launch.json"
python tools/lab/radiance/w4_decode_cell.py check "$OUT/operands.bin" \
  "$OUT/device.bf16" --reference e4m3 --receipt "$OUT/launch.json" > "$OUT/oracle.json"
```

Existing output/receipt paths and aliased input/output paths are refused.
The oracle `--receipt` option validates launch success and binds both raw-byte
FNV identities before checking numbers.
Successful receipt admission also checks nonnegative observed resource sizes,
logical device0, PCI field ranges and wave32 on gfx1100 / wave64 on gfx1030.

The device planes each have 256-byte 0xa5 prefix/suffix guards, including pointer
tables, routes, codes, scales, activation and output. All input bytes must remain
unchanged. Unrouted pointer-table entries are null. Buffers are 256-byte aligned
inside HIP allocations. Timed output starts with BF16 NaN sentinels. After timing,
check all guards/immutable inputs; reset output payload to sentinels and perform
one separate checked launch, synchronize, recheck guards/inputs and copy output.
No unwritten BF16 sentinel can pass. The host oracle is a separate mandatory gate.

`--execute OPERANDS OUTPUT RECEIPT BATCHES REPS` permits 6..20 batches and
1..100 repetitions, two untimed warmups and one final checked launch, at most
2003 launches. Every event batch is a stream-ordered total divided by repeats,
in microseconds. This is bounded **row-only warm timing**, with no convergence
or speed verdict and no BF16 conversion-chain timing. No cold-cache policy is
implemented. An external timeout is required because HIP synchronization may
block; a killed process may leave no receipt, which must be treated as failure.

Receipt schema1 records case, measurement-only flag, status/error/stage, last HIP
status, input/output raw-byte FNV1a64, launch geometry/arguments, device ISA/BDF,
warp size/LDS limit, all ten hipFuncAttributes fields, observed active blocks/CU,
requested warmup/checked/batch/repetition counts, successful launch count and
individual batch times. Attributes/caps/guards have explicit observed flags;
zeroed attributes before query are not observations. `oracle_checked` is always
false: a successful launch receipt cannot assert host correctness. Exit0 means
launch/copy/guard completion only; the separate oracle JSON is also required.
Failures after the receipt file is opened write exit2 with the last stage;
invalid CLI or an unwritable receipt cannot produce one. Allocation/event
resources use RAII on failure; successful execution explicitly checks all
event/allocation cleanup return codes and sets `resource_cleanup_complete`.
FNV is an exact-byte identity aid, not a cryptographic digest. Preserve SHA256 of
binary, inputs, output, receipt, oracle and source/build provenance alongside it.
Never accept stale/missing output or a receipt from another input/binary/run.

## Offline merge and hardware qualification

The opt-in measurement-only lab slice is ready to merge as unqualified
preparation. Offline formats, oracle, receipt and mutation tests establish host
behaviour only. The known queue-3/40 baseline reference-arm failures do not block
this slice. Every card-window check below remains required before hardware
qualification; native integration and full-chain timing remain required before
H13 comparison acceptance.

offline lab merge ready: yes; hardware qualified: no

## Exact remaining card-window checks

1. Confirm lease device UUID/BDF/ISA and approved binary, ABI and production-source
   hashes. Run on gfx1100 first; gfx1030 needs its own independent window. Query
   observed attrs/occupancy and validate grid10x20, block256, dynamic LDS5200,
   static LDS and device budget; fail on any launch/status/async/timeout error.
2. Run the checked command with frozen seed17 input and nonidentity slot-map
   fixture, validate receipts, every input/guard and all 12,800 BF16 elements.
   Repeat three fresh processes for determinism. Do not interpret offline tests
   or compilation as having passed these checks.
3. On separately labelled negative runs, intentionally corrupt one output and
   one canary via a dedicated reviewed test build; prove the card path refuses.
   Verify HIP readback/error propagation and event ordering/durations; no guard
   failure or missing receipt may become a valid timing sample.
4. Independently execute the matching E4M3 and INT8 BF16 conversions, compare all
   codes/scales with the host references including zeros/ties/subnormals and
   Hadamard basis probes. Validate the native logical/physical bridge before
   using the INT8 reference to qualify native output.
5. Record actual footprint/cache/power/thermal policy and complete conversion-
   chain timing before H13 A/A or A/B. This adapter's bounded batches alone do
   not establish convergence, energy, throughput or replacement eligibility.
