# W4NL64 native small-row migration: partial

The Runner and the native libr2/libr3 W4NL64 decode launch now use one packed-half
dot2 arithmetic implementation. The Runner's private arithmetic copy is removed;
its launch wrapper and request glue remain. Native dispatch covers up to 32 token
rows for both projections, two or four expert classes, one or two stacked parts,
pointer or stacked weight tables, activation/weight pitches, padding and dropped
routes. The common launcher carries the native chain wait/done protocol. No vendor
or pinned-source files were edited.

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

## Validation and remaining gates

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
