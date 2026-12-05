# W4NL64 native small-row migration: partial

The Runner and the native libr2/libr3 W4NL64 decode launch now use one packed-half
dot2 arithmetic implementation. The Runner's private arithmetic copy is removed;
its launch wrapper and request glue remain. Native dispatch covers up to 32 token
rows for both projections, two or four expert classes, one or two stacked parts,
pointer or stacked weight tables, activation/weight pitches, padding and dropped
routes. The common launcher carries the native chain wait/done protocol. No vendor
or pinned-source files were edited.

## Continuation: ownership correction and native build integration

The inherited ownership interpretation was wrong. The bootstrap timer counts one
`Relayout` scope per projection in `Runner::upload_weight`; allocation uploads
gate/up and down separately. Thus retained layer0 relayout counts428/460/136
mean214/230/68 experts on helper0/helper1/helper2. The logged byte totals
542,361,600 / 582,912,000 / 172,339,200 divided by2,534,400 bytes per expert
corroborate those counts. Earlier sweeps still describe the actual declared
fixture sizes, but they loaded twice the historical production ownership. Their
production-count qualification claim is withdrawn. The three corrected counts
sum512; zero local R9700 layer0 experts is an inference for that retained layout,
not a current runtime-map observation. Empty-route and current-map proof remain
required, and136 on gfx1201 remains a comparison fixture.

The continuation consolidates duplicate libr2/libr3 W4 rules into one shared block
file. The native graph hook now materializes that same block into a build-tree
copy of the gfx1201 MoE unit and replaces the existing target source. It does not
edit pinned sources, add a plugin, or substitute an object after linking. A native
graph configure and the gfx1201 object compile pass; the complete provider build
and hardware qualification are recorded separately in `continuation.json`.

Scratch request preparation partitions long native ranged copies into4KiB spans;
the API assigns one workgroup to each span. This replaces the single-workgroup
1.3MiB input copy at512. The candidate compiles, but no performance claim follows
without a leased repeat. The old q/s-only fault remains unproven; a separate
scratch diagnostic tests copied bytes, mapped IDs and acquire placement. No
production request adapter or Runner cutover is introduced.

## Final observed continuation batch (gfx1030 only)

All final providers rebuild, including the full gfx1201 native graph target.
Scoped worker host tests pass56/56. Final masked core/lab passes1220 tests,
19 skipped,436 subtests. Focused rewrite/configure/identity checks pass24 tests.
The initial inherited-SIGINT launcher failure and corrected reruns are retained.

The shared launcher now uses the existing native decode/prefill band to decide
whether to chain; larger per-expert runs retain the queue barrier. Earlier chain
row32 slow results remain evidence, including1.24–1.25x request ratios.

Final gfx1030 E68 request ratios (native/Runner,32 alternating AB/BA pairs):

| Rows | Dense | Chain2 | Partial dropped routes |
|---:|---:|---:|---:|
| 1 | 0.804 | 0.803 | 0.824 |
| 2 | 0.843 | 0.868 | 0.826 |
| 4 | 0.893 | 0.920 | 0.895 |
| 8 | 0.971 | 0.987 | 0.967 |
| 32 | 0.991 | 0.989 | 0.937 |
| 512 | 0.886 | 0.889 | 0.791 |

All outputs are bit-equal, including every timed native repetition. Direct native
empty rows produce zeros at all six sizes; Runner rejects empty requests, so no
empty request time comparison is claimed. The direct shared-launcher unit oracle
passes288 cases and68,689,920 output/guard cells, covering two/four unequal classes,
one/two parts, table/stacked weights, strides/padding, activation order and dropped
tails. This is kernel-body evidence, not native ABI/resolver unequal-class proof.

A later native ABI projection probe on gfx1030 passes144 cases and103,034,880
BF16 cells exactly. It declares and issues through Builder/MoeQ/Registry/Program/
Ctx with two/four unequal classes, chain0/2, both projections separately, all six
row counts, partial/all dropped tails and zero class padding. Source extents are
synthetic heterogeneous widths640/512/384/256 at D2560, E8/top-k4. This closes the
projection-level native ABI gap on gfx1030 only; actual TP slice loading,
whole-chain Runner parity for unequal classes, other cards and real ownership/
engine-start proof remain open. The initial fixture declaration refusal is kept.

A supplementary TP2/TP4 projection fixture is refused at declaration on gfx1030
because that provider has no native `all_reduce` row. No missing-row admission
check is relaxed, and no collective is disabled. Its refusal is retained.

Production continued on other cards, so even the final batch is diagnostic rather
than all-idle qualification. gpu0/gpu1/gpu2 were never acquired: the window marker
remained absent. The original q/s-only fault does not reproduce on gfx1030 rows1/2,
but its gfx1100 cause is unresolved. No Runner path is retired and the migration's
net-negative and real-start gates remain unmet. The raw candidate-v3 executable,
providers, source inputs and hashes are retained in task scratch. This pass adds
no lines in the three overlapping worker files named by the coordinator.

## Arithmetic and activation contract

Runner quantizes and rotates the activation into E4M3 codes with f32 scales per
128 K before the compared request. Native `hr_in` supplies those same bytes.
Neither path consumes an independently rounded FP16 activation tensor. Both stage
E4M3 values exactly into FP16 locally, expand the W4NL64 levels, accumulate packed
half dot2 partials, fold E4M3 weight scales per64 and activation scales per128, then
multiply by 2^-13 and narrow once to BF16. The native row reads the helper's
existing row-nibble code and per64 scale views, without relayout.

The first migrated sweep matched rows1/2/4/32/512 on gfx1030 and gfx1201, but row8
had206 unequal BF16 cells. Identical sorted indices localized the first difference
to gate/up (15 bytes). The worker build permits floating-point contraction; native
providers use `-ffp-contract=off`. Explicit FMA for the scale/accumulator update
fixes this difference. A narrow offline LLVM/ISA probe confirms `v_fmac` in the
legacy default build, separate multiply/add under the provider flags, and
`v_fmac` with explicit FMA under both. The preserved pre-FMA Runner binary against the corrected
native provider has zero differing bytes at every row8 intermediate on gfx1100.
The subsequent gfx1100 six-row sweep is entirely bit-equal. Final corrected sweeps
on gfx1030/gfx1201 are still required; cross-architecture equality is not inferred.

## Request timing and failed trials

All new request timings include native enqueue and completion, including staging
and output delivery. They are diagnostic rather than final qualification: early
runs overlapped our own host builds, and later other actors occupied other cards.
The raw receipts preserve each trial; none establishes the all-card no-slower gate.

The pinned-staging candidate uses the engine's existing ranged-copy API, followed
by its declared native operations and result copy. On gfx1100 with428 experts:

| Rows | Unequal BF16 words | Native request us | Runner request us |
|---:|---:|---:|---:|
| 1 | 0 | 199.822 | 205.186 |
| 2 | 0 | 249.781 | 240.465 |
| 4 | 0 | 325.725 | 332.207 |
| 8 | 0 | 428.264 | 415.297 |
| 32 | 0 | 1057.741 | 1087.414 |
| 512 | 0 | 3492.639 | 3299.495 |

A native RAW-operand trial also remained bit-equal, but repeated mapped activation
reads over PCIe made rows4–512 slower. A trial copying only q/s while retaining
mapped ids/weights failed equality and subsequently faulted in scatter. Its exact
cause is unresolved. Logs are retained; that trial is not product code. The latest
scratch candidate stages all four operands with the previously working ranged
copy, while directing the native gather to the mapped result. Once gpu0 became
available it ran bit-equal at all six rows. Its full native/Runner medians (us)
were175.654/205.940,221.222/246.561,291.539/336.206,413.634/417.380,
1045.453/1086.724,3097.067/2952.802. Decode passes this diagnostic;512 remains
about5% slower. A separate profiled512 run reports a warmed mapped gather near216us
and grouped projections near1640/892us; profiling adds synchronizations, so these
are attribution only. Initial warmup is excluded from these reconstructed means.

The gfx1201 disposable build materializes the same native rewrite into build-tree
inputs and replaces only that unit's object in the retained provider link. It is
a test candidate, not a completed gfx1201 component integration. Initial gfx1201
runs use136 loaded experts as an explicit comparison fixture; there is no claim
that136 is a production layer0 R9700 ownership count.

## Prior checkpoint validation and remaining gates

Both final native rewrite checks pass. Libr2/gfx1030 and libr3/gfx1100 provider
builds pass, including chained instantiations. A final conservative dispatch
bound now derives from the existing prefill tile footprint rather than a fixed
LDS byte constant. This does not change selection at the measured geometry. Final
host/device syntax checks pass for both providers; full binary rebuild of this
last bound-only follow-up remains outstanding. The disposable gfx1201 provider
build passes. The fresh worker/mailbox native graph and56 scoped host tests passed
before the explicit-FMA/common-launcher follow-ups. Masked core/lab passed1220,
skipped19, with436 subtests before those follow-ups. Final product worker rebuild
and hardware chain/padding/class tests remain required.

Other actors acquired gpu2/gpu3, then the XTX pair. Repeat lease refusals are
preserved. No other actor's lease or process was changed. Every command lease this
pass acquired released automatically.

No Runner enqueue was replaced, no dead request glue was removed, and no real
engine declare/start/canary ran. Net code reduction and the all-card numerical and
request-time gates remain unmet. RUM16/RUM19 remain pending. No push or PR.

Next three changes:

1. Fix and qualify native request ingress/egress using the existing operand/copy
   APIs; resolve the failed q/s-copy trial before using it, and remeasure complete
   requests and native device-event stages with no build interference.
2. Complete gfx1201 native component integration and repeat final rows1/2/4/8/32/512
   on all three architectures, including native chains, unequal class geometry,
   padding and dropped routes. Use an observed production R9700 ownership count
   when one is available; distinguish it from the136-expert comparison fixture.
3. After every equality/time gate passes, replace both service enqueue sites and
   harness compare with native execution, delete dead Runner glue/kernel copies,
   rebuild worker/mailbox and run masked/scoped tests. The lead then runs the real
   Flash-Next declare/start/canary. Require net code reduction before completion.

Raw scratch: `$BC_WORK_ROOT/work/w4-small-row-migration`. `receipt.json` records
observed numerical/timing cells and hashes the retained harnesses, providers and
logs. This is a resumable implementation checkpoint, not shipping acceptance.

## Open-window continuation

The all-card window ran on the retained checkpoint with short command leases.
`window.json` pins the input/output hashes, owner-map IDs, refusal traces and all
request medians. The retained Flash-Next four-card manifest partitions layer0
across helpers as214/230/68 experts, with no engine-local expert left. This is
manifest proof, not a current engine publication/start. Its native configuration
is TP1, and the helper declaration uses world1; missing `all_reduce` blocks the
supplementary TP>1 projection diagnostic, not this W4 helper projection path.

Shared-kernel oracles pass288 cases/68689920 cells on both XTXs and gfx1201;
native unequal-class ABI projections pass144 cases/103034880 cells on each.
The prepared q/s-only214/428 plain/acquire/readback trials at rows1/2 pass on
both XTXs. The historical scatter fault did not reproduce; no causal fix is
claimed. The original gfx1201 E512 request fixture was refused before issue:
compare requires an unowned expert. Its outer scratch driver hid the failure;
that status propagation was corrected, and E510 was tested as stress only.

Two scratch changes replace CPU payload staging and mapped gather: native
device gather plus native host-output copy, then direct mailbox q/s ingress
through chunked native ranged copies. A failed intermediate passed an already
translated HIP alias to native memcpy, which translates LOCKED host pointers;
it faulted on row2. Using the original host output pointer passes all four card
sweeps. The preserved fault and corrected candidate are separately hashed.

The final candidate is bit-exact at rows1/2/4/8/32/512 for dense, chain2 and
dropped-route requests on E214/E230/E510/E68; every timed native output is also
checked. Direct empty-route requests return zero at all six rows. Request
fixtures still use synthetic weights/contiguous expert IDs; actual checkpoint
loading, owner-ID remapping and empty engine-local declaration remain open.
Final gpu1/gpu2/gpu3 sweeps overlap on disjoint leased cards, so those timings
are diagnostic rather than all-idle qualification.

| Final native / Runner ratio at512 | dense | chain2 | dropped |
| --- | ---: | ---: | ---: |
| gfx1100 E214 |1.020|1.066|1.041|
| gfx1100 E230 |1.030|0.992|1.002|
| gfx1201 E510 stress |1.013|1.066|1.017|
| gfx1030 E68 |0.878|0.883|0.790|

Other slower cells remain in the receipt. No no-slower acceptance is claimed.
A separate profiled gfx1100 E214 row512 observation reduces gather from about
215us mapped to41us device-local; GU/down remain about1226/652us, scatter64us
and gated quant48us. Profiled request timings include altered synchronization
and are not compared as unprofiled performance gates.

No production executor/cutover or Runner deletion was committed. Source+0/-0
this pass; cumulative migration remains net+156. Fresh post-cutover masked,
scoped and worker checks, net-negative migration, actual model ownership/loading
and real engine declare/start/canary are still owed. No push. Raw candidates
and logs remain under `$BC_WORK_ROOT/work/w4-small-row-migration`, in
`window-original`, `window-device-alias-fault`, `window-host-result` and
`window-direct-qs`; the final profile is `window-direct-qs-profile512.log`.

## Direct result write (egress), 2026-12-05

The scratch executor's gather now writes the mailbox result plane directly, using the mapped device alias as the raw
kernel operand, and the separate result copy is gone. A host pointer there faults: raw operands need the device alias,
while the native copy API takes the host pointer. The change is in `egress-direct.patch.txt` (scratch harness, not
product source).

`egress-repeats.txt`: old (base) and egress binaries run alternately, 5 repeats per cell, on both gfx1100 cards (214 and
230 experts) and gfx1201 (510-expert stress fixture). Figures are median [min-max] native/Runner time; every repeat is
bit-exact. The no-slower gate still fails: gfx1100 is faster at rows 1-4 and 1.00-1.07 at 512; gfx1201 is 1.06-1.16 at
row 1 and about 1.02 at 512. Single cells vary by 10-40% between repeats. No cutover.

Binary sha256: base `70ad920ad384ae497fcfdcfea076c4c567edc8d33bdb64a0a85344217f27e761`, egress `b4ef2d363fc310166ff345abd2967ba8612a7b5fba83a2c3d9e335bdd4c539d1`.

## Provider rows on device-selected layer tables (RUM25 spike), gfx1030

A raw operand on the managed step path has rank 2 at most, and the provider's weight-table operand needs rank 3, so
`RAD_ISSUE` cannot carry a table a device kernel selected. The Runner already passes those tables to the provider row
directly (`launch_on(moe_gemm_w4a8, table_tensor(...))`). With its private GEMV path switched off, the same two-layer
request (scratch fixture, `device-tables-fixture.patch.txt`) is bit-exact against the default path on layers 0 and 1 at
rows 1, 2, 4, 8, 32 and 512, and the layers give different outputs. A kernel trace shows `bc_moe_w4nl_rows_kernel` at
row 1; at 512 rows both arms already run the provider's `moe_gemm_q_kernel`.

`device-tables-gfx1030.txt`: five repeats, A/A judged. Ratios are 0.99-1.006; two cells (dense row 4, dropped row 32)
exceed their own A/A spread by 0.1 and 0.3 points. gfx1100 and gfx1201 are not yet measured. No source change.

All cards, same fixture (`device-tables-all-cards.txt`, five repeats, A/A judged; every cell bit-exact): both gfx1100
cards pass every cell (0.990-1.006, with A/A floors up to 0.22 at rows 1-4). gfx1201 passes rows 8, 32 and 512 and
fails rows 1 and 2 (1.006-1.013 against floors of 0.004-0.007, about 1 us a request). gfx1030 is the earlier result.
Nothing is removed or rerouted until those cells pass.

Follow-up (`device-tables-all-cards-2.txt`; gfx1201 after the specialisation trial below, gfx1030 with ten repeats):

- gfx1201 kernel trace: gate/up time is equal; the whole gap is the down projection (23.14 against 22.52 us at row 1,
  40.44 against 39.38 at row 2) with the same grid, LDS and VGPR count, and equivalent inner loops in the disassembly.
  Fixing the identity row index at compile time in the provider kernel left it at 23.30 us; the trial was reverted.
- gfx1030, ten repeats: dense passes every row; dropped rows 4 and 32 stay over their floors (1.006 against 0.003,
  1.004 against 0.001).

The removal stays on hold.
