# Radiance 2.12.0 preflight

At BigCherry `cc1f90bea`, the [coverage inventory](../../planning/completed/patching-radiance-upstream/RUM64-coverage.md)
matches all 73 live patch directories. No engine changes landed since
`f0107d3d5`. The declared compositions cover 55 packages with 791 edits
on 108 files. Retain the inventory's investigations for every package,
including experimental arms. The [patch audit](patch-audit.md) tracks the remaining checks. No retirement has been qualified.

## Source identity

Current-pin triage was clean. Codeberg tag object `f9fd1a6055f90c04cbc45a3f25fcf0190c6fa7c2`
peels to `45bdf760b6269c60f172a84ff5cad84107717569` (ABI 52).
A bounded 32-commit deepen restored all five ancestry checks. The 461
paths from Git match target triage exactly. It found 93 patch targets,
seven rewrite inputs and 30 manual anchors. No automatic repair was verified.

* Embed and vocabulary from `e96d7d3f` and the prefill header from
  `127f1647` have identical upstream blobs.
* In `r4d_gemm_i8a8.hip` since `127f1647`, six dispatch sites now use
  row eligibility without the occupancy budget. Keep the extracted narrow
  and split-K helpers unchanged. Check launch ordering separately with
  rad0113 and rad0114 before accepting the chaining change.
* In `r4d_gemm_iqr.hip` since `fb0b4a3c`, the new verify namespace and
  m64_part dispatch specialize six rows of trellis IQ6 with row-f32 scales.
  Compare aligned and fallback shapes, including the N=4096 wave change.
  Keep the owned dispatch pending overlay measurement. Neither origin
  record has advanced.

## Installed comparison arm

The bundled installer verified `bc-radiance-2110.11.0`. All 20 deployed
YAMLs match byte for byte. Gate E uses flashnext-4gpu, qwen27b-tp3-q8,
qwen4-tp2-xtx-iq8r and glimmer15-tp2-xtx-iq8r.

| Artifact | SHA-256 |
|---|---|
| Archive 79ce8c48 | b05c62011e62a52e2f39cd91e628eef2a2fc436a1301b88508827d294a1e15de |
| bc-release | a4d4df9dba92b9e2786b49625716c737fe732c87808f1ff8b11244b046ec19d8 |
| Engine | f76d326fb2f63436cd4c860ff72c79371a6dd21709c7f7926db60d7d91523756 |

Raw preflight reports use run `RUM64-cc1f90bea`. Runtime, quality and
paired performance remain unverified.

## Port checkpoint

The orchestrator declared the pin on this branch, then stopped at
`OWNED_ORIGIN_CHANGED`. Host C++20 layout probes returned
`6ad4a0331bd6b6bf` for upstream 2.11, `c2f0ea07fa17b3f1` for upstream
2.12 and `5ed9820a92d227a7` for the composed 2.12 source. An unchanged
ABI version cannot certify a plugin from the prior release.

| Historical package | Source comparison and remaining check |
|---|---|
| rad0113 | All eight I8A8 guards and eight of nine AQL guards match. The remaining comment names the two models in the hang example. Check ordered launches and soak. |
| rad0114 | Keep 2.12 peer barriers and row eligibility for both output heads during comparison. The earlier unshared-card and unconditional-chain variants remain in the archive. Measure both effects before deciding. |
| rad0117 | The upstream MTP group count matches the patch guard. All seven graph-test guards added by #3367 match at the expected counts. Compare draft acceptance by position. |
| rad0122 | All six parser guards match. The upstream parallel-call test differs. The local newline case is a separate test-only experiment, rad0129. Replay GLM02 before acceptance. |
| rad0123 | The host test compiles the upstream E8M0 expression and the three scale indices. Device projections and signed boundary rows still need comparison. |
| rad0124 | The host test exercises the scheduler cap and SDSA allocation including partial pages. Verify both group pitches during long-context resume. |

All five source selections passed individual rebase checks. The catalog
probe found 68 clean packages. Production rewrite checks passed with
compilation disabled. Focused tests for Glimmer, IQ8R, KV and Nano passed
13 tests and two subtests. These checks do not establish device parity.

## Control model hashes

| Container | SHA-256 |
|---|---|
| `Muse-Glimmer-1.5-30B-IQ8R.rad` | `1dcb04ba0680497be7d375e76ef7cd98fe1340496ced504318a0522866307c48` |
| `qwen4-35b-a3b-iq4r-v4-df2.rad` | `4c352ed3c09b60c9f5846059f29b21cf05da381ecc34822845ef3a1cf98924d1` |
| `qwen4-35b-a3b-iq8r-df2.rad` | `0d1e5635e201971665c6e304e85fe039d8a2bbbe8d857a19f70318e9b0428494` |
| `qwen3.8-27b-iq8r-dflash.rad` | `9388f4c0d1a050b1254f5a9c0e47b7fbf753248792a29b5072f9698957badfcc` |
| `qwen3.8-next-flash-fp8-iq4r-moe.rad` | `0af5e96244e80c21ac8edca1719dae49b8a201b94a2f3994c3e24026ceaa4d20` |
| `qwen3.8-next-flash-hcbf16.rad` | `2e84b0fc9af2567ce7319ccaafaaabcfee6e92b496c26d3893156c4f4e1345be` |

## Port checks at `1145ac906`

The full card-free suite ran with the pristine 2.12 source for upstream
checks and the serving composition with the Muse parser test for the
provider comparisons. It passed 5,136 tests and 923 subtests with 86
skips and eight warnings. The five individual source probes and the
68-package catalog also passed after the mid-step cache reset fix.

The gfx11 native GQA16 decode and window rows now advertise their chained
launches. Native GQA16 decode covers 16 positions. GQA8 keeps the local
split at eight positions so that the qrow path serves 9 through 16.
Both native prefill tables declare their dynamic scratch requirements.
The tables and registry passed host syntax checks with 201 generated
schema operations. Check the built plugin separately before qualification.

The installed control explained all 20 profiles offline. The four Gate E
plans below are identified by the first ten hex digits of the explain
hash. Card IDs are PCI bus numbers in rank order on this host.

| Profile | Control | Engine | Helpers |
|---|---|---|---|
| flashnext-4gpu | b948c0a935 | 09 | 03, 06, 17 |
| qwen27b-tp3-q8 | 0d925c7f0c | 03, 06, 09 | |
| qwen4-tp2-xtx-iq8r | d38490d790 | 03, 06 | |
| glimmer15-tp2-xtx-iq8r | 6f8bdb9ef4 | 03, 06 | |

The production syntax gate passed 381 compiler passes. Separate CMake
configurations of the local providers passed all 133 syntax invocations
from their generated compilation databases (87 gfx11, 19 gfx10, 27
dual-target overlay). These checks omit linking and device execution.

The first overlay attempt built the minimal base and selftest but stopped
at overlay configuration. The harness had left the base's reduced unit
list in place. Commit `1085536b9` restores the complete list before
overlay configuration so the MoE flags come from the pin. The harness
suite passed 28 tests and eight subtests.

## Main through `83e8a5570`

The GLM10 pipeline experiment landed on main as rad0128 during qualification.
Preserve that ID and use rad0129 for the parser test. GLM10 passed composition,
all five source selections passed again and the catalog passed 69 of 69.
The GLM12 efficient-power fault investigation is separate from stock-power
parity. Keep the GLM10 arm experimental.

The newer installed `bc-radiance-2110.12.0` reports archive SHA-256
`91a95cdc3ba95a62562e89867788b39843920318af1c0ba37f00f47db6e88549`.
Recursive content checks of bin, radiance_home and configs found no differences
from the frozen 2110.11.0 control. Their installer records agree on engine and
bc-serve hashes. Continue using the frozen control.

## R9700 overlay qualification

At `542376be0` on the gfx1201 card, compare each arm with the installed
2110.11.0 overlay (SHA-256
`a5fa5feefc5e125782238e33986b3b157d497c89e3ba864449b4bcfa145852cb`).
The harness stages the same minimal base with unsupported stubs for the
omitted IQR kernels. Successful launches must use the staged overlay.
The selftest SHA-256 is
`ad54c1f24731f549f422c66e6d32a5fd8e0a63e7a5640512eef09ae376d9632c`.

* Initial testing found a duplicate built-in shape at M16 N4096 K2560.
  After changing the boundary pair to K3072, both explicit rounds matched
  all 718 distinct hashes. The explicit rounds counted as partial.
* The default `iqr_gemm_m64` check passed all 718 cases. Both arms refused
  plain BF16 with code −2. At six rows the IQ6 row-f32 hashes at N3072
  and N4096 were `9d2cb2bf663b8fe5` and `1e74353e45d52b1c`.
* The default `iqr_gemm` check matched 656 hashes with no selftest failures,
  missing cases or device control changes. Timing failed. Of 120 points,
  24 did not converge. Ten exceeded 4% loss, including seven that converged.

| N | K | M | Bits | Cache | Reference µs | Candidate µs | Converged |
|---:|---:|---:|---:|---|---:|---:|---|
| 13312 | 5120 | 64 | 4 | warm | 101.0 | 105.7 | False |
| 6144 | 5120 | 16 | 4 | warm | 33.1 | 35.5 | False |
| 6144 | 5120 | 128 | 7 | warm | 111.4 | 119.9 | True |
| 6144 | 5120 | 256 | 4 | cold | 148.8 | 155.4 | True |
| 5120 | 2304 | 1 | 4 | cold | 20.2 | 31.9 | True |
| 5120 | 2304 | 16 | 4 | cold | 21.2 | 37.2 | True |
| 5120 | 2304 | 16 | 4 | warm | 17.5 | 20.1 | True |
| 5120 | 2304 | 64 | 4 | warm | 25.6 | 48.8 | True |
| 5120 | 2304 | 96 | 4 | warm | 50.6 | 64.0 | True |
| 5120 | 2304 | 512 | 4 | warm | 99.2 | 105.9 | False |

The harness disassembly comparison found matching instruction digests
for all 2,002 shared unchained IQR symbols and differences in 1,122
chained symbols. The upstream chain counter validation changed. One
other shared prefill symbol also differs. Keep the safety checks intact.
Recheck the complete matrix with 255 timed iterations instead of 15 and
up to 32 paired windows. Keep the 1.5% convergence requirement and
4% timing threshold. Model parity remains open.

### Origin decisions

The default m64 and gated proof above covers both reviewed changes.
Keep the existing owned six-row dispatch. Defer the upstream IQ6
specialization until its gain is demonstrated against that dispatch.
No part of the int8 chaining-policy diff belongs to the extracted narrow
or split-K helpers. Keep the upstream safety checks in the native unit.
Only these two review cursors advance. The three identical inputs retain
their previous cursors. The independent tiled timing failure remains open
for shipped-shape investigation and model qualification.

After integrating main through `b410af4b0`, the full card-free suite
passed 5,158 tests and 923 subtests with 86 skips and eight warnings.

### Shipped reach of the timing flags

The follow-up full matrix was cancelled before launch when the model
inventory resolved the reach question. The initial timing nonpass stands.
The 2.11 `rad-info -v` directory for each of the six hashed containers
above was checked against `iqr_perf` and `iqr_v4_planes` in
`libr4d/r4d_selftest.cpp`. Replay constructs a computed V4 trellis.
None of the ten flagged combinations of encoding, N and K occurs
in a deployed model.

* No Gate E container carries trellis weights. Flash-Next's four-bit
  routed experts use affine codes and a lookup table. Its dense tensors
  and the other Gate E models do not use the measured V4 forms.
* The two Qwen4 IQ4R presets use the only trellis container. Its four-bit
  expert shapes are 1024 × 2048 and 2048 × 512. Its five-bit dense
  shapes are 12288 × 2048 and 8192 × 2048. The flagged K widths are
  2304 and 5120, both beyond the unsharded K of these weights.

These findings scope the timing risk to other workloads. Gate E still
requires direct old and new measurements.

## Main through `44cb2153c`

Commit `fc64267e6` includes GLM10 in production. All five source selections,
the 69-package catalog and all 20 named experiments passed rebase checks.
The four decode experiments and mixed architecture used radiance-native.
The card-free suite reported 5,170 passed, 930 subtests passed, 87 skipped
and eight warnings. See `check5`, `experiments6/results` and `suite7.log`
in the preflight run.

Three Flash-Next profiles explicitly set the retired mixed-step target to
zero. Remove those settings and the obsolete inspector fields. The stored
manifest writer projects only TP, maximum batched tokens and checkpoint
interval into the scheduler section. The removed inspection fields appear
in runtime diagnostics. They require no stored scheduler schema conversion.
Verify named-plan reuse separately across the model identity change.

The original installer pruned the shared 2110.11.0 installation. The frozen
archive, receipt and checksum remain available with a verified private
installation. Use that installation for control measurements. Its configs
match all 17 non-Flash-Next profiles and differ in the three retired settings
above.

Use explicit `--native-config` with `bc-serve explain`. Without it, the
resolver displayed the same KV type for both Glimmer TP2 files. The native
inspector read i8 from 2110.11.0 and bf16_i8 from 2110.13.0. Stage configs
and heat as sibling directories to resolve the bundle-relative heat paths.
The candidate at `e492dbb8d` passed native inspection on 20 deployed profiles
and seven candidates. Against 2110.11.0, all 20 deployed value maps matched
after accounting for the runtime home, temporary histogram paths and the
location of nine byte-identical heat inputs. This checks the resolved values,
not the measured plans or live dispatch.

## Updated control

At main `77c6e2ac8`, release `bc-radiance-2110.13.0` has archive SHA-256
`4d4f44006dbc76a454f996e0f0fc9628dff0a3490bc7700c03c91747518b1a71`.
Its own installer verified a separate installation. Compared with the
original frozen release, only the two Glimmer configs differ. Use this
release for the Glimmer comparison after adopting the new configs.

The ISA check from `d2f9886ab` flagged a barrier at `0x7064e4` in the
128-row gfx1100 INT8 prefill kernel of this control. The installed
libr3d-bc SHA-256 was
`0be40107bbe04b00b38af9c46d882604af996db2c3c13baa837f546692d50204`.
For Qwen4 use the same frozen IQ8R full-vocabulary reference on both
versions. It covers 8,240 positions over four documents. The logp.f16
SHA-256 is `b07a55c3b4a6befd75920bdf89c53eb5d67b1182c6c45a6a03b2055fd1e7c30d`.

With the two Glimmer YAMLs staged from `77c6e2ac8`, the same inspector
accepted all 20 profiles and matched all nine heat inputs against
2110.13.0. Repeat after building the merged sources and corrected kernels.

Before the fix, the 2.12 gfx1100 i8a8 code object SHA-256 was
`c9e3bcc8f33bdb3132640f942fb60a77dfb9cb26376ed08a9207146a01bef6b1`.
Of 328 functions containing barriers, three had a path from an LDS store to
a barrier without the required wait. The m64, row and 128-row prefill
functions flagged at `0xd31dc`, `0xd7784` and `0x7063e4` respectively
(`lds6-original/audit.json`). The focused check independently flagged
`0x7063e4`.

The full library check on the same build found these three cases across
5,301 functions with barriers. The component test stopped at
`COMPONENT_TEST_FAILED`. All 31 names missing from the override list
are in the 2.12 upstream library and absent from the 2110.13.0 upstream
library. The built shadow check passed after registration in `3ad0c7ee7`.
These names remain unmeasured under KSR05. The registration does not
change dispatch.

## Production build checks at `cabc42611`

The build includes the INT8 wait from `992174c12` and the built-library
check from `5fb09cb2b`. The gfx1100 i8a8 object has SHA-256
`3451c3a7c48972aa149ecb4924b9555e2c66826aaec562ce40837f3fd11175f7`.
Both the focused check and a repeat of the 328-function scan passed
(`lds7-fixed/audit.json`). The candidate native inspector accepted
20 shipped profiles and seven candidates. All 20 resolved value maps and
nine heat inputs matched 2110.13.0 with bundle paths normalized.

### Fixed quality controls

The stock 2110.13.0 Qwen4 IQ8R pair with drafting off scored all 8,240
positions (`q4-kld-211013-a`). Every KL and negative log likelihood
was finite. Recomputing from the per-position file confirmed mean KL
0.01311225, median 0.00134481, p99 0.119519, top-1 agreement 95.2791%
and perplexity ratio 1.003070. Two positions exceeded KL 1. At 262,144
tokens per session, both ranks reported 1,025,176 KV tokens.

For 27B IQ8R, `quality27-211013-ref` recorded the full 248,320-token
vocabulary at 8,240 positions with TP3 on 2110.13.0. Its logp.f16
SHA-256 is `6ac97644b8190f62d49ea8a3e7feb6d5734476bad6f4576a474d07396b392dda`.
Use the same reference with TP2 exact wire, bf16_i8 KV and no drafts for
both native and compatibility attention.

On this reference, 2110.13.0 scored 8,240 finite positions in each arm.
Compatibility attention had mean KL 0.000977235 and 178 top-1 disagreements.
Native attention had mean KL 0.000959154 and 137 disagreements. These
are two controls for the separate 2.12 comparisons.

## Candidate at `f0e814935`

The 2.12 Radiance executable has SHA-256
`304c0ce44099784e6111e502e4db436801c696b5a5b8ce9c1602e909758331e2`.
This matches the preliminary build. The serving binary was rebuilt.
The focused gfx1100 scan found no missing waits in 328 functions in
the same INT8 code object as above. All 20 bundled configurations
and seven candidates passed native inspection. The 20 value maps and
nine heat inputs still match the 2110.13.0 bundle. On private copies
of the four measured Gate E plans, records-rekey reported all four
already current.

### Qwen4 repeatability

The full-vocabulary IQ8R reference was recorded by 2090.27.1 with exact
TP2 and i8 KV. All arms used identical native inputs with drafting
disabled. Run IDs below share the prefix `q4-kld-`. Every score was
finite. All 8,240 rows in the preliminary and rebuilt candidates
matched byte for byte, SHA-256
`43bf6a3879fa5612d5e3964b0061c9b7ca57ac6015fde8dc56012eb692b5a784`.

| Run | Mean KL | Top-1 errors | First document errors | First row over KL 0.00001 |
|---|---:|---:|---:|---:|
| 211013-a | 0.01311225 | 389 | 30 | 1096 |
| 212-a | 0.01587807 | 482 | 124 | 64 |
| 212-b | 0.01587807 | 482 | 124 | 64 |
| 211013-b | 0.01509347 | 465 | 108 | 200 |
| 211013-c | 0.01345587 | 426 | 53 | 460 |

The 2.12 top-1 error count exceeds the largest control count by 17.
The 2110.13.0 runs differ from one another on identical inputs.
Keep this comparison open. The earlier version's missing LDS wait
makes its numerical output unsuitable as a reference.

### Pin and native checks

The tagged pin-bump completed through reaudit at `f9806e60e`,
build plan `6ef7e1ab1a8890ac919c74d73b6bf3a9`. All three built plugin
tests, 59 helper tests, 50 serving tests and CPU smoke passed.
Both supplementary native tests passed. The own-row check matched
all 666 recorded cases, and the Hadamard FP8 numeric check passed.
The two diagnostic helper jobs are separate from these kernel checks.

### 27B on the fixed TP3 reference

With identical exact-wire TP2 settings, the native and compatibility
runs on 2.12 each reproduced every 2110.13.0 score in their respective
controls. All 8,240 positions were finite in each arm. The per-position
SHA-256 values in `quality27-212b-*` are
`bef6f4e70f2fbf907d4ea791aef7823dd78f78a80ff8f07878c9e05ed5fe884b`
for native and
`c4d915a8ca828c03679f607247174633d2bd5755b53c6f07f0ef418b42198fe8`
for compatibility.

### First paired Flash-Next timing

In `flash-{211013,212}-quiet1`, both four-card launches reused the
stored measurement. Owner maps, power plans, heat content, KV capacity
(1,429,204 tokens), host weights (12.92 GiB) and free engine memory
(364 MiB) matched. The previous zero mixed-step target and its variant
annotation are absent on 2.12. Both completed four repeats with no
failures and shut down cleanly. The compiler worker was paused during
the timed load on both arms.

| Metric | 2110.13.0 | 2.12 candidate |
|---|---:|---:|
| Easy / realistic ms per step | 20.06 / 19.74 | 19.93 / 19.34 |
| Easy / realistic tokens per step | 3.16 / 2.75 | 3.15 / 2.74 |
| Prefill tokens/s | 3909 | 3860 |
| Mixed pause seconds | 0.54 | 0.54 |
| Supplemental six-stream tokens/s | 217.73 | 217.84 |
| Supplemental eight-stream tokens/s | 244.50 | 253.82 |

### Open issues found by model tests

Glimmer's raw KL run needs draft verification and coupling disabled
alongside speculative tokens. With these disabled, the 146,329-position
run stopped in pipelined prefill with a zero operation handle at
28,672 rows. Upstream now declares fused QKV store and fused gate
multiplication independently. The pipeline still called each separate
operation unconditionally. Exercise both fusions and both fallbacks.

The Qwen4 stored plan expected 2,933,190,656 static bytes. Live usage
was 2,922,541,056. The 27B checkpoint slot grew from 181,960,704 to
182,290,944 bytes. Both copies safely remeasured. Reuse across these
changes is unresolved. Shared stores were untouched.

The corrected GLM10 pipeline passed the host architecture suite
(`glm-test9.log`, 91,737 checks in 38 cases), including independent
selection of each fusion on both pieces and checks of the second
piece's slot and position offsets. Device confirmation is pending.

The 27B slot increase is 330,240 bytes. It matches the extra INT8 scales
over 129 blocks, five layers, 16 tokens and four KV heads at four bytes
per head. In 2.12 the shared drafter helper converts FP8 trunk requests
to INT8. The packed Qwen35 branch had passed its independent E4M3 choice
through that same conversion. Pass the choice separately after the
H128/GQA4 check and keep the upstream rule for ordinary trunk requests.
The existing packed-cache fixture checks both the group and its readers
and writers. The patch replay tests passed at this correction.

### Qwen4 scheduling and numerical controls

Run identifiers below refer to the task evidence directory. All rows
use the same 8,240 target positions. These runs used the preliminary
build. A top-1 match here means the highest probability token was the
same on the recorded prefix. It does not measure answer accuracy.

The archived 2090.27.1 exact repeat against its own full-vocabulary
recording scored mean KL 1.40e-7 and 100% agreement. The reference used
a 35,222 MiB host pool over both ranks, with the prefill staging floor
at 1,024 tokens. The present quality plans held all experts in VRAM
and used a 64-token floor even though the YAML model settings matched.
The later 2090.30.12 scored 95.81% against that original recording.
A fourth 2110.13.0 run scored mean KL 0.01290739 with 376 errors.
A further candidate repeat scored 472 errors instead of 482. That run
was labelled q4-unchained-212 but the log still showed chains enabled.
Only q4-diag-chainoff-211013c and q4-diag-chainoff-212b confirmed
disabled chains. They scored 95.23% and 94.15% respectively.

The input traces in q4-trace-211013 and q4-trace-212 start at corpus
token offsets 0 and 6,296 respectively. The 2.12 scheduler changed the
default queue from arrival to throughput. This placed the shortest
document first. The two runs packed the four documents into five steps
with different boundaries. Their first 32 token IDs per step identify
the following starting offsets in tokens.i32.

| Build | Offsets | Tokens per step |
|---|---|---|
| 2110.13.0 | 0, 1792, 3359, 3999, 6211 | 2048, 2015, 2048, 2048, 85 |
| 2.12 | 6296, 64, 1408, 3551, 3999 | 2048, 2012, 2015, 1920, 249 |

The 64-token diagnostic failed to start at the deployed context limit
on each build. A 512-token probe also failed on the candidate. With
a 524,288-token limit the 64-token scores agreed byte for byte between
versions, but both matched the original recording only 93.45% of the
time. Do not use this configuration for qualification.

For a separate control, record the same corpus on 2090.30.12 with
one sequence of at most 1,048,576 tokens and drafting disabled.
The token file matched the original. The full logp.f16 SHA-256 was
`82d0a6bd1d8b6a774688e2c32d7c0b67046423379d0fc2dcd6bce63fcc1dda5c`.
Keep this reference separate from the frozen four-sequence one.

| Run | Mean KL | Top-1 errors | Agreement |
|---|---:|---:|---:|
| q4-serial-211013 | 0.00409548 | 206 | 97.500% |
| q4-serial-212 | 0.00035302 | 10 | 99.879% |

Both documents shorter than 2,048 tokens matched on every position in
the candidate. The first KL over 0.00001 in the longer two was at
zero-based rows 2,049 and 2,048. The four-sequence comparison remains
open.

### Separate the memory plan from the scheduler

In q4-pool-* the diagnostic headroom of 5,504 MiB forced the planner
to place experts on the host, activating the same 1,024-token staging
floor as the frozen 2090.27.1 reference. This did not change any shipped
profile. The 2090.30.12 build then matched the frozen reference on every
position. Simply raising context to 524,288 or reserving 2,048 MiB
headroom had left the 64-token floor and its original 345 errors.
2110.13.0 scored 94.029% and 2.12 scored 94.150% with the higher floor.

In q4-remaining-* the separate four-sequence recording used 2090.30.12
and `kind=arrival;order=remaining`. The recording, 2110.13.0 and 2.12
traces agreed on the first 32 input IDs and numbers of tokens, sequences
and logit rows in each step. These checks cannot establish identical
packing of every subsequent row. The recording build scored 100% on its
repeat. 2110.13.0 scored 95.40%, mean KL 0.011672. The candidate scored
95.25%, mean KL 0.011455. In the candidate the first KL above 0.00001
occurred at rows 64, 128, 64 and 1,792 in corpus order. Those four
prefixes together account for exactly the first 2,048 tokens.

### Corrected production build

The pin-bump completed at `a9ad87542`, build
`cbc7ee67692884a1ebad5cc2cb0f01fb` from `319c31c1c`. All three plugin
suites, 59 helper tests, 50 serving tests, CPU smoke and the two hardware
checks passed. The independent gfx1100 ISA check found no missing waits
in 328 i8a8 functions with a barrier. The production inspector matched
all 20 shipped profiles and nine heat files against 2110.13.0. Seven
candidates parsed separately. The general host suite passed 5,183 tests
and 930 subtests with 88 skips. The additional real inspector and IQR
checks passed 18 tests with one historical pre-fold overlay unavailable.

A single cold 33,704-token prompt reproduced the three-card Glimmer
disconnect on the previous build. The engine issued handle zero at
16,384 rows in the split path. Disabling pipelining served the same
prompt uncached in 19.16 seconds, answered the subsequent Paris prompt
and drained cleanly. The three-card operator reported successful 34K and
132K prompts with pipelining active on the corrected build.

### Comparing Qwen4 text likelihood

Mean negative log likelihood uses the actual next token from each
document. Lower is better. The pooled column weights by position over
the same 8,240 target tokens. Each group uses its own recording.

| Run | Doc 0 | Doc 1 | Doc 2 | Doc 3 | Pooled |
|---|---:|---:|---:|---:|---:|
| q4-kld-211013-a | 2.1048474 | 1.9838074 | 1.9888202 | 1.8805633 | 1.9893534 |
| q4-kld-211013-b | 2.1099256 | 1.9831581 | 1.9828363 | 1.8826242 | 1.9893196 |
| q4-kld-211013-c | 2.1052933 | 1.9822822 | 1.9946924 | 1.8732907 | 1.9888506 |
| q4-kld-211013-d | 2.1053054 | 1.9828974 | 1.9938774 | 1.8775897 | 1.9898235 |
| q4-kld-212-c | 2.1141916 | 1.9867626 | 1.9876384 | 1.8747988 | 1.9906898 |
| q4-serial-211013 | 2.1045213 | 1.9823137 | 1.9819427 | 1.8748228 | 1.9857395 |
| q4-serial-212 | 2.1048305 | 1.9798173 | 1.9834223 | 1.8749096 | 1.9855462 |
| q4-pair-211013 | 2.1132199 | 1.9841262 | 1.9865257 | 1.8744161 | 1.9893741 |
| q4-pair-212 | 2.1141916 | 1.9835739 | 1.9840271 | 1.8747988 | 1.9888998 |

With the default four-sequence schedule the corrected candidate
exceeded the worst control by 0.0008663. Documents 0 and 1 were outside
the control range. Single-sequence scoring reversed the pooled delta.
The pair used a shared 2110.13.0 recording with remaining-length order.
Mean KL fell from 0.008939 to 0.008632 and top-1 agreement rose from
96.214% to 96.311%. Repeating 2.12 against its own recording with that
order changed 95 winners (98.847% agreement, mean KL 0.001072).
The original four-sequence result remains 94.15% against 2090.27.1.
The serial and self-repeat numbers answer different questions.

### Fixed references and draft throughput

Against the fixed 27B TP3 reference the TP2 scores matched 2110.13.0 byte
for byte over 8,240 positions (mean KL 0.00095915, p99.9 0.02818,
98.337% top-1). Glimmer TP2 matched every top-1 agreement flag over
146,329 positions against the fixed BF16 KV recording. Both runs had
mean KL 0.00262891, p99.9 0.0880445 and 98.558% agreement.
Glimmer remeasured after static allocation fell from 15,761,096,704 to
15,649,476,608 bytes. Its token capacity rose from 1,551,424 to 1,573,232.

27B carried its stored plan after the E4M3 correction. All three runs
had 110,528 tokens per rank and passed the canary, four repeats and
shutdown. Eight-stream figures are aggregate tokens per second.

| 27B run | Easy 1 ms/step | Real 1 ms/step | Easy 8 | Real 8 | Prefill tok/s |
|---|---:|---:|---:|---:|---:|
| 27b-211013-quiet10 | 21.40 | 21.44 | 698.9 | 518.3 | 2407 |
| 27b-212-quiet10 | 21.79 | 21.64 | 557.1 | 452.7 | 2523 |
| 27b-hybrid-off | 21.32 | 21.28 | 695.8 | 532.1 | 2670 |

The default hybrid scheduler chose lookup 234 times and blocked
issuing ahead on 137 steps. Turning off hybrid lookup recovered most
of the easy throughput and exceeded the real-prompt control in one
diagnostic alongside a build. Confirm separately under quiet conditions.
The diagnostic had to remeasure because the new option was unclassified.
Only the scheduler consults it at runtime. Draft depth still determines
memory needs and remains in the key.

### Two-card drafting

In the same Gate E load, hybrid lookup blocked issuing ahead 206 times
on Qwen4 and 196 times on Glimmer. The two off runs used the corrected
build alongside CPU work. Both passed the canary, four repeats and
shutdown. Glimmer recovered its easy single-stream output per step and
both eight-stream rates. Qwen4 still needs a step-time comparison.

| Run | Easy tokens/step | Easy ms/step | Real tokens/step | Real ms/step | Easy 8 tok/s | Real 8 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| q4-211013-quiet1 | 3.42 | 11.15 | 2.61 | 11.12 | 765.0 | 539.1 |
| q4-212-quiet1 (preliminary) | 3.28 | 11.69 | 2.54 | 11.57 | 653.9 | 527.1 |
| q4-hybrid-off | 3.42 | 11.58 | 2.60 | 11.55 | 744.4 | 525.5 |
| 2110.13.0 Glimmer TP2 Gate E | 7.06 | 26.93 | 3.36 | 27.44 | 558.9 | 275.6 |
| glm-212-quiet10 | 6.13 | 27.14 | 3.36 | 26.97 | 532.9 | 265.7 |
| glm-hybrid-off | 7.06 | 26.45 | 3.36 | 26.91 | 561.6 | 276.5 |

### Long-context 27B

The recommended long Q8 preset reproduced the eight-stream slowdown.
The 2.12 run with hybrid off used the same stock workload. All three
passed four repeats and drained cleanly. CPU work overlapped the first
run. Repeat prefill and the supplemental eight-stream measurement in a
quiet window before drawing conclusions about the remaining differences.

| Run | Easy 8 tok/s | Real 8 tok/s | Prefill tok/s | Supplemental 8 tok/s |
|---|---:|---:|---:|---:|
| 27long-211013 | 701.4 | 516.5 | 2696 | 336.47 |
| 27long-212 | 530.0 | 434.8 | 2486 | 287.06 |
| 27long-off | 694.8 | 506.4 | 2442 | 318.80 |

Keep the previous head-only policy across the 27B family and on
three-card Glimmer. This extends the observed result to the 27B
capacity, BF16 and two-XTX variants and Glimmer TP3 by policy.
Those four profiles lack a matched hybrid comparison here.

### Quiet 27B confirmation

The 27b-off-quiet11 GPU request was cancelled before launch to release
the build slot. Its replacement 27b-off-quiet12 used the profile from
548fcad34 with the cbc7ee67 engine and the diagnostic's measured plan.
It carried the plan, answered the canary, repeated 4/4 and drained.
The newly built stored-plan and fleet tests had also passed.

| Run | Easy 1 ms/step | Real 1 ms/step | Easy 8 tok/s | Real 8 tok/s | Prefill tok/s | Supplemental 6 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 27b-211013-quiet10 | 21.40 | 21.44 | 698.9 | 518.3 | 2407 | 280.93 |
| 27b-off-quiet12 | 21.37 | 21.32 | 701.5 | 523.7 | 2434 | 313.70 |

### Replicated DFlash2 projection

The first two diagnostic compiles stopped on existing dry run directories.
The fresh df-pair11 build reproduced the two production architecture
plugins byte for byte before changing the INT8 projection from sharded
to replicated for two ranks. In q4-df11 and glm-df11 the measured
plans for sharded weights were correctly refused and measured again.
Both profiles answered the canary, repeated 4/4 and drained cleanly.
Both used hybrid off. The diagnostic changed no production binary.

| Layout | Projection | Draft pass -1 records | Static bytes | Capacity | Easy / real ms per step |
|---|---|---:|---:|---:|---|
| Qwen4 | Sharded | 14 | 2922541056 | 751316 | 11.58 / 11.55 |
| Qwen4 | Replicated | 13 | 2933190656 | 749508 | 11.57 / 11.54 |
| Glimmer | Sharded | 19 | 15649476608 | 1573232 | 26.45 / 26.91 |
| Glimmer | Replicated | 18 | 15761096704 | 1551424 | 26.55 / 26.99 |

Keep the 2.12 split. The diagnostic explains the memory change and
restores the old capacities but saves only 0.01 ms per step on Qwen4.
27B at TP3 cannot split a width of 5,120 evenly over three ranks.
Both versions recorded 29 operations in its draft pass -1.

### Restore the shared-card test in rad0114

The first diagnostic baseline stopped before card work because the
compiler embedded the absolute source path. Mapping it to the same
path as the production compiler cache reproduced the complete binary
SHA-256 `304c0ce44099784e6111e502e4db436801c696b5a5b8ce9c1602e909758331e2`.
The second link changed only the two peer barrier predicates
(`438a49c49fa8428bd9c21fc090a120e597e9f144bc16768a9fbb601c9d9b4537`).
No output head, kernel library or architecture plugin changed.

With hybrid drafting off and the production sharded projection,
q4-aql12 scored 11.16 / 11.14 ms per step versus 11.58 / 11.55
before the change and 11.15 / 11.12 on 2110.13.0. Prefill reached
5,928 tokens/s. Eight streams produced 760.9 / 520.3 tokens/s
versus 765.0 / 539.1 on the control. The supplemental eight-stream
test reached 486.79 versus 464.55. The canary, four repeats and drain
passed. Confirm the real-prompt rate and stability on a production
build. Keep the upstream barrier when engines share a card. The earlier
decision to archive the entire patch is superseded.

## Production qualification at e4513a491

The 2.12 stock build `fc0b1a041793b8842df5c9a0cbcb4909` used
source slice `aff7e18e933cc017d20d17a454017ceb` and revision
`68fd271de`. The binary SHA-256 matched the two-edit peer barrier
diagnostic. Rebase checks covered 70 packages, all five source selections
and all 20 named experiments. The first resume found an undeclared
serving flag. The next stopped for a missing second model in the
rad0114 evidence. After declaring the flag and running Glimmer and
27B on the same diagnostic, resume14 passed stock compilation, three
plugin suites, 59 helper tests, 50 serving tests, CPU smoke and the
own-rows and Hadamard hardware checks.

These are pre-release executions of the Gate E launch and load scripts
from the worktree with additional stream benchmarks. They compare
the 2110.13.0 release with the 2.12 production build. All runs below
served the Paris canary, matched 4/4 repeats, reported zero failed
requests and returned zero on stop and serve. Tagged archive verification
and installation remain separate steps.

| Run | Easy / real ms per step | Easy / real 8 tok/s | Prefill tok/s |
|---|---:|---:|---:|
| q4-211013-quiet1 | 11.15 / 11.12 | 765.0 / 539.1 | 5710 |
| q4-final14 | 11.17 / 11.14 | 756.8 / 543.2 | 5761 |
| 27b-211013-quiet10 | 21.40 / 21.44 | 698.9 / 518.3 | 2407 |
| 27b-final14 | 21.44 / 21.47 | 705.6 / 521.5 | 2460 |
| Glimmer TP2 2110.13.0 release Gate E | 26.93 / 27.44 | 558.9 / 275.6 | 2730 |
| glm-final14 | 26.48 / 26.92 | 556.4 / 265.4 | 2700 |
| glm14-211013-b | 26.88 / 27.37 | 558.2 / 264.8 | 2703 |
| glm14-212-b | 26.46 / 26.90 | 557.6 / 266.6 | 2691 |
| flash-211013-quiet1 | 20.06 / 19.74 | 347.4 / 251.7 | 3909 |
| flash14-new-plain | 19.71 / 19.44 | 350.1 / 244.3 | 3916 |
| flash14-old-cal | 39.81 / 38.56 | 306.4 / 227.1 | 2862 |
| flash-final14 (calibrated) | 38.86 / 37.74 | 304.2 / 237.2 | 2895 |

The matched Glimmer repeat placed the apparent 3.7% real-prompt drop
inside the old build's observed range. The 27B and Flash-Next profiles
carried their measured plans. Both XTX pairs correctly rejected the
previous static byte counts and measured again once. Glimmer's second
start reused the new measurement. The 20 deployed YAML files passed
the native inspector.

### Flash-Next calibration

The two uncalibrated runs enabled native prequeue. The two runs with
the same saved calibration disabled prequeue for the placement policy.
Each evaluated 20 times and committed no expert moves. Calibration
roughly doubled single-stream step time on both versions. Treat these
as separate operating conditions. The broad host test suite overlapped
part of the uncalibrated 2.12 startup and ended before its load finished.

| Setting | Six streams tok/s, old / new | Event gap p95 ms, old / new | Mixed pause s, old / new |
|---|---:|---:|---:|
| No calibration | 217.73 / 213.86 | 66.38 / 67.06 | 0.54 / 0.54 |
| Saved calibration | 183.22 / 179.07 | 75.20 / 112.43 | 0.72 / 1.11 |

Repeat the calibrated comparison to assess the tail. The two original
diagnostic helper jobs remain unqualified. The kernel checks are
independent of those jobs. The four-layout screen alone does not
establish full phase 4 coverage.

The longer 2110.13.0 control `parity14-a1` completed 27K and 44K
prefills, six-stream decode, eight sessions and the two 256K rounds.
Its run record is
`f5eedb766fe80d0727cc174f755a420c336992016e238e2a2fe84ce0857045cc`.
Six streams delivered 183.21 tokens/s with a 77.47 ms p95 event gap.
The placement policy evaluated 82 times and again committed no moves.
The candidate launch was withdrawn before starting to yield the cards
to RUM57. There is no paired long-context parity verdict.

### Host checks

The two stale native-arm tests passed after regenerating the three
27B YAMLs. The broad host run returned 5,165 passes, 87 skips and
11 failures. Nine fixture tests required the composed libr4d source,
the real inspector needed the model root, and the stream-isolation
stub missed its expected solo repeat. All eleven passed on rerun with
the composed source and explicit model root. The stub required no code
change. The remaining host tests returned 1,896 passes and three skips.
The LDS tool now requires an explicit LLVM directory or ROCm SDK.
The SDK and LDS unit tests passed, including the missing-SDK refusal.
