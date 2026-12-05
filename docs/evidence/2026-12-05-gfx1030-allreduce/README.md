# gfx1030 exact all-reduce audit — RUM22 / RUM24

READY (partial): source/compilation audit complete; product collective not implemented.
Product code +0/-0. No engine-role change, GPU execution or start/canary.

## Requested row and owner

The spine/35 supplementary `projection-tp.cpp` changes the successful helper
fixture's `Geom.world=1` to 2/4 (D2560, rows512). `MoeQ::declare` in upstream
`arch/common/rad_block_moe_q.h` then calls `decl_all_reduce` unless `no_reduce`.
`arch/common/rad_arch.h` declares an in-place sum, `dtype=bf16`,
`numel=D..rows*D`, `world_size=world`, `exact=wire_exact`. Its failure log says
`all_reduce M<=1310720: no loaded kernel plugin implements op 'all_reduce'`.
The graph refuses before issue; that fixture is not proof of actual TP slicing.
The log's M is the numel band, not the token count.

These rows belong to the kernel plugin, not core or the model architecture:
upstream `libr4d/r4d_rows.cpp` declares constraints, priorities and derived host
mailbox twins; `r4d_ar_entry.hip` owns lifecycle/launch wrappers; exact launchers
live in `r4d_ar_oneshot_2rank_exact.hip`, `r4d_ar_oneshot_Nrank_exact.hip`, and
`r4d_ar_twoshot_Nrank_exact.hip`. Core resolves the architecture's declarations.
The pinned source revision is in compile.json.

| Exact BF16 sum, host exchange (`p2p=off`) | Message band |
| --- | --- |
| TP2 `ar_oneshot_2rank_exact_host` | Entire valid message range |
| TP4 `ar_oneshot_4rank_exact_host` | Up through 524288 elements; also matches above |
| TP4 `ar_twoshot_4rank_exact_host` | Higher priority above 524288, divisible by64, at most268435456 elements |

Overlap1 additionally selects TP2 `ar_oneshot_2rank_exact_lane_host` and TP4
`ar_twoshot_4rank_exact_lane_host` in its large band. P2P equivalents omit
`_host`. Exact rows support BF16/FP16/FP32, FP32 rank-order accumulation then
output conversion. WHT6/TI8 lossy rows (`exact=0`) are not requested by the
checked `tp-wire: exact` configs. Init enforces the 16-byte message geometry.

`libr3` builds these units from libr4d with its managed gfx11 rewrites; gfx1201
uses upstream libr4d. Thus both have the source family and host twins. This
statement is a build/declaration inventory, not a new hardware qualification.
`libr2/units.txt` builds only moe/fused_quant/quant_act_fp8 and omits every AR
unit. `r2_registry.cpp` removes rows whose launch is a generated stub; this is
why the op schema can exist while no all_reduce row is available.

## Real model message sizes

Read with existing `rad-info` while device visibility was masked. Qwen4 candidate
RAD: architecture qwen4exp, n_embd2048, n_ff512, experts256/top8; original HF
config agrees. DeepSeek IQ2 RAD: architecture deepseek41, n_embd5120, n_ff2304,
experts384/top6. Configs are `experiments/radiance/RSC35-qwen4-qualification/2xtx.yaml`
and `experiments/radiance/RUM22-deepseek/`, exact wire, batch64.
The sum operates on full-width partial outputs, not D divided by TP.

| Model | BF16 elements at rows1/2/4/8/32/64 | BF16 bytes at64 | TP2/TP4 rank-local expert F |
| --- | --- | ---: | --- |
| Qwen4 | 2048/4096/8192/16384/65536/131072 | 262144 | 256/128 |
| DeepSeek | 5120/10240/20480/40960/163840/327680 | 655360 | 1152/576 |

Both batch64 cases select one-shot at TP4. Qualification of wider declarations
must also test the two-shot boundary: Qwen4 rows256/257 gives524288/526336
and DeepSeek rows102/103 gives522240/527360. The original Flash-Next fixture's
D2560 x512 gives1310720 and spans both TP4 bands. Expert GU rank output is2F,
down produces D; neither changes the width of the residual all-reduce.

## Why the bounded implementation is deferred

Applied current libr2 managed rewrites to a scratch build-tree copy, then
compiled entry and all three exact launcher units for gfx1030: four exit0.
No vendor/pinned source was modified. Compiler/object receipts and complete
remaining r4d symbol inventory are in compile.json. This is a narrower result
than plugin linking or numerical correctness.

Those four objects still reference33 r4d symbols (including host config symbols
normally supplied by declaration sources). Missing device dependencies include
`r4d_ar_max_blocks`/`r4d_ar_wht6_dims` from the WHT6 unit, gather, LN, MHC,
lossy and fused reduction entry points. Simply adding entry to units.txt would
make its fused launch wrappers non-stubs while their callees remain stubs;
registry filtering checks only the wrapper address. A bare unit-list edit would
therefore advertise unsupported rows. Completing all these families exceeds
the requested one-family slice. No stubs were hidden or unavailable kernels
silently disabled to obtain a pass.

Planning MCP item RUM24 records the smallest shared exact-family build and
validation: isolate exact entry/lifecycle dependencies through existing managed
component rewrites; preserve native registration, host/P2P and overlap twins;
prove no reachable stubs; queued gpu3 scalar-oracle units at the above sizes;
then separate cross-device host-mailbox proof. No lease was needed or acquired
for this source/compile-only branch. No scalar-oracle device result is claimed.

## Helper versus engine requirement

Flash-Next W4 helper projections do not need all_reduce, including helpers behind
a TP engine. Native standalone helper fixture uses world1; the existing mailbox
owns delivery to the consumer engine rank. `moe_remote_hook.h` documents that
helper rows are full width and added once by that consumer. DeepSeek IQ2 and
Qwen4 INT8 helper targets have the same full-width role and do not gain an
all_reduce requirement. Their format/layout/execution and shared-delivery gates
remain independent work under RUM22/RUM19/RSC35.

Only using gfx1030 as an actual TP>1 engine rank needs this family. Current
archs.yaml permits helper only, so TP4 explain refuses earlier. Qualifying this
family alone would not authorize engine role: attention/dense/model rows,
transport and actual declare/start/canary remain necessary. RUM24 stays pending;
RUM22 and RUM19 are not completed by this audit. Local commit only; no push.
