---
id: KSR13
order: 3
plan: tuning-kernel-specialisation
state: completed
created-at: '2026-12-27T02:33:24.691935+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: L
---

# Exchange library: one source for every multi-card kernel, one library per card, host and peer-to-peer rows side by side

## Description

Owner, 2026-12-27: complete the library reorganisation and settle its end state; the host may move to a PCIe 4.0 x16 switch with peer-to-peer access. The end state and the order of all library work are in KSR05; this item is its one new library.

Found on main a6980fad1, card-free:
- The ranks of one model must run the same exchange protocol, but their kernels come from different places: the RX 7900 XTX ranks take eleven host rows from libr3d-bc (collectives_rows.cpp), the R9700 takes the same rows from upstream's libr4d as five of our patches change it (rad0017, rad0021, rad0024, rad0032, rad0033). Names, bands and chain answers are kept equal by hand and a test.
- ar_twoshot_8rank_exact_host is registered on the XTX only so that both sides cut their bands alike; no layout has eight ranks.
- All our rows require device.p2p == 0. The engine measures peer access at start and sets the fact to 1 when every pair of cards has it. Our rows then no longer match and each rank falls to upstream's row for its own card. On XTX and R9700 together these are two implementations (libhalo's entry for libr3d, libr4d's own) that do not share a rendezvous. Read from the source, not run: such a start is expected to fail or wait. Every production layout with two or more cards already sets `p2p: off`, so nothing changes by itself when such a host arrives; a mixed-card layout keeps that setting until this item's step 4 is done.
- Upstream already keeps both transports in one body: a row is declared for peer access and its host twin is derived from it (other init, `_host` in the name, the fact turned round).

## Steps

### What is left, in the owner's order: place 3 of 6 (28 December)

Nothing. Both parts are in #3966: the libraries make their own exchange source, four patches are in the archive, and the
eight-rank row is gone.

### All steps

1. - [x] Confirm the three open points by reading and with the stored listings: (a) fusion and chaining work when the exchange row and the kernel before it are in different libraries (moe_gather folded into ar_gather_hc_write; chain answers of ar_hc_write, ar_gather_hc_write, ar_oneshot_3rank_exact); (b) the exact list of multi-rank rows each production and test layout declares on each card; (c) which lines of rad0017, rad0021, rad0024, rad0032, rad0033 belong to the engine and which to the kernels. Stop and report if (a) fails.
2. - [x] Pure move: components/kernel-shared/exchange holds the source; components/libexchange builds libexchange (gfx1201) and libexchange_gfx11 (gfx1100). Rows leave libr3d-bc. The serving component puts both libraries in front of the kernel list of a start with two or more ranks; no layout names them, because a host may read the layouts of main with an older release (corrected 27 December).
3. - [x] libr4d returns to upstream's exchange text: the kernel part of the five patches is archived, the engine part (shared slot) stays. Drop the eight-rank row. The rendezvous key carries the library's protocol version.
Not part of this item: peer-to-peer rows (a new item, when a host reports peer access; nothing unreachable ships). New exchange kernels are written here and nowhere else, under the item that asks for them.

### Detail of the open steps (28 December)

Step 2 is on main (#3922): `libexchange` (R9700) and `libexchange_gfx11` (XTX), eleven rows, put first in the kernel list by the serving component. Step 1 is answered by it. Step 3 is two pull requests and needs no new kernel.

#### What the five patches change today

| Patch | Belongs to the exchange library | Stays in the engine |
|---|---|---|
| rad0017 shared rendezvous | the hooks in rad_ar_entry.h, bc_ar_share.h, the switch in r4d_ar_entry.hip, the clean-up in r4d_ar_oneshot_2rank_exact.hip | bc_shared_slot.*, its retirement in engine.cpp, the queue priority in ctx.cpp, the log line in engine_bringup.cpp |
| rad0021 link weights at three ranks | all | nothing |
| rad0024 decode hand-over | all | nothing |
| rad0032 pieces and duplex | all | nothing |
| rad0033 write once, coded form | all, with coded3.h and coded3.inc | nothing |

In total about 460 changed lines in seven upstream files. 90 of them (r4d_rows.cpp) are tuning tables and readers that the
library already has as ar_tunables.h and config.cpp, so they simply go. libexchange builds from the patched libr4d tree
today; that is the only reason libr4d must be patched.

#### PR 1: the library makes its own exchange source (M)

`kernel-shared/exchange` holds block rules in the format of the other libraries, applied at configure time to upstream's
unpatched files:

```
rad_ar_entry.h.rw                   rad0017 hooks, rad0021, rad0024, rad0032, rad0033
r4d_ar_twoshot_Nrank_exact.hip.rw   rad0032, rad0033
r4d_ar_oneshot_2rank_exact.hip.rw   rad0017 clean-up
share.h, coded3.h, coded3.inc       moved
exchange.h                          the declarations that the patches added to r4d.h and r4d_args.h
```

- Rules, not a copy: a copy would be 4,500 lines of upstream text that no upstream fix reaches. A rule whose text is not
  found exactly as often as stated stops the build.
- The rules replace the `RAD_AR_BC_SHARED` switch: this source serves only our two libraries.
- The generated rad_ar_entry.h stands beside the generated units, so their include finds it before upstream's. The rewrite
  tool takes it through `# also-source:`, which also puts it under the check of every upstream upgrade.
- The four kernel patches are archived. rad0017 keeps its engine part. libr4d is upstream's text in every exchange file.
- The weighted wrapper without pieces (`r4d_ar_twoshot_3rank_exact_w`) had no caller left and is gone.

**Rendezvous key.** `libr4d.ar.rendezvous/v2/group=N` becomes `exchange/v3/group=N` in share.h and in the engine's log
line: one constant in bc_shared_slot.h (`BC_EXCHANGE_KEY`), used by both. A library from an older build then cannot meet a new one by accident.

**A list without the exchange library.** Under bc-serve this is refused before the engine starts: "kernel list lacks
topology plugin libexchange" (serving.cpp). Keep that rule in KSR05's step 2. The engine's own check
(bc_rank_collectives_agree) compares kernel names only and runs after the libraries have met, so it cannot see this case: the
names are equal. A hand-made stock start with an incomplete list therefore ends at the 60-second limit with an error. That
is enough. No new engine check; state it in the libexchange README.

**Who else reads the patched files:** libr3d-exp names bc_ar_share.h as patch-provided; correct or drop that line. The
shared build rules sort `r4d_ar_*` units; GLM11 A1 and A2 touch the same files, so this PR starts after both have merged.

**Proof, in this order**
1. Before any build: apply the rules to upstream's files and compare with the patched files of main, after removing the
   `RAD_AR_BC_SHARED` lines. Any other difference is an error in a rule.
2. All device functions of both exchange libraries identical by name (kernel_code_compare.py).
3. libr4d's device code: only the three-rank two-shot and coded functions differ from main's.
4. Rows, tuning tables, bands and chain answers unchanged (test_collective_rows_in_libexchange.py). Its tuning-table test
   compares with "upstream's table plus our axes" instead of the patched table.
5. The card-free rendezvous test with the two libraries. The two patch tests (vtp31, vtp36) read the generated files.
6. One start of qwen27b-tp3-long-q8: known answer, one prompt above 8,193 elements, and the log line naming both libraries
   under the new key. No timing: the device code is the same.

**Result, 28 December.** 1: equal, apart from the dropped wrapper. 2: 1,946 device symbols in each exchange library, none
changed, added or removed. 3: in libr4d only `r4d_ar_twoshot_wide_exact` and `r4d_ar_twoshot_coded_pieced` differ, with
their chain forms; 22,026 other symbols are the same. 4 and 5: pass, with all 54 component tests. 6: right answer at 15,329 prompt
tokens, 779 exchange bands on every rank as before, both libraries named in the shared rendezvous line, no faults.

**Also in the PR:** recipes, patch list and generated feature page, libexchange README. The patch figures stay with the
archived patches.

#### PR 2: the eight-rank row (S)

It exists only so that both cards cut message sizes at 8,192. The untouched libr4d and libr3d both have an eight-rank host
row of their own, so the cut may stay without ours. Remove it from both libraries at once and compare the declared graphs
of the multi-card production layouts and of the two-card test layouts:

- Same graphs: remove it, done, no card.
- Different: every rank must change alike. Then one start of one three-card layout. If the ranks differ, the row stays and
  its reason goes into the table's comment.

Then the `shadows.toml` lines: `libexchange` stays `kept-list-order`. The reason for `libexchange_gfx11` is now a fixed one,
not "unmeasured": libr3d's own rows use another protocol and cannot meet an R9700 rank.

**Result, 28 December.** The graphs differ only in the exchange's size bands, and on every rank alike: the bands up to 8,192
and from there to 524,288 elements become one. The engine cuts bands only at the limits of libraries that serve one, so
upstream's own eight-rank rows do not bring the cut back. The same kernel served both bands with the same settings. Device
code of both libraries is unchanged (1,946 symbols each). One start of qwen27b-tp3-long-q8: right answer at
15,329 prompt tokens, 520 exchange bands on every rank (779 before), no faults.

#### Closing

Acceptance is met after PR 2, and the item closes. Peer-to-peer rows are not in it: this host has none, and a new item is
written when a host reports it. New exchange kernels (the wide 16/8 form) belong to GLM16 and are written in this library.

## Detailed Solution & Technical Design

What belongs here: every row that needs two or more ranks, including the ones that do compute in the same kernel (ar_rmsnorm_had_quant_i8g, ar_hc_write, ar_gather_hc_write). The rule is mechanical, as upstream's own test is: a row with a world_size constraint states its transport. Nothing else is in the library, so putting it first in a list cannot displace another row.

```
kernel-shared/exchange/          source only
  rows.cpp          one table: op, bands, tunables, launch
  twoshot.hip       our three-rank form: weights, pieces, duplex, once, coded
  units             upstream's r4d_ar_* units for the other rows, included for the library's own card
  wait.h            the one place that differs by card: store wait, fences
libexchange.so        gfx1201
libexchange_gfx11.so  gfx1100
```

One table, two transports (step 4). Only the init and the placement of the mailbox differ:

```
for row in table:
    register(row, name + '_host', p2p == 0, host_init)
    if the build carries peer rows and row.peer_ok:
        register(row, name, p2p == 1, peer_init)
```

The two-shot form and rad_ar_entry.h are upstream's text with our block rules (see PR 1); the other units stay upstream's, included and not copied.

Meeting point: the engine's named slot (rad0017) already joins ranks of different libraries. The key becomes `exchange/<protocol version>/group=N`. A rank whose library is missing from the list would take libr4d's or libr3d's row and wait in another slot; the engine therefore refuses a start in which the ranks of one group resolve an exchange from different protocol keys, and names both libraries. No silent fallback.

Peer access, when the switch exists: first `p2p: off` and the normal start; then the measured rates each way for every pair and whether the first-slot effect (HL01) is gone; then step 4. For two equal cards upstream's peer rows can be measured at once with no code of ours. Shard weights stay settings derived from the measured links. Peer rows change where the bytes go, not the arithmetic, so output must be byte-identical to the host rows.

## Code Samples & Guidance



## Files

engines/radiance/components/kernel-shared/exchange/, engines/radiance/components/libexchange/, engines/radiance/components/libr3d-bc/{collectives_rows.cpp,ar_tunables.h,CMakeLists.txt}, patches rad0017, rad0021, rad0024, rad0032, rad0033, layouts/radiance, engine.toml, reference/shadows.toml, tools/tests/release/{test_collective_rows_in_libr3d_bc.py,test_kernel_library_boundaries.py}.

## Validation

Smallest disproving test, before step 2 is finished: build the two libraries with one row (ar_oneshot_3rank_exact_host) and list the declared graph of the three-card 27B with them first. Every row outside the exchange must be the same, and the exchange must keep its bands and chain flags.

Step 2: device code of every moved kernel identical (kernel_code_compare.py), or its resource record identical where only the unit's name changed; the declared graph of every layout identical apart from the library name; the CPU rendezvous test with two different libraries; one start each of the 27B on three cards, Glimmer on two and Flash-Next, known answers.
Step 3: the R9700's kernels equal to those it ran before; a list with one exchange library missing ends in the refusal, not a wait.
Step 4: byte-identical output against the host rows at every band; then served A B B A.
Stop rule: any change in choice or code that a step does not name stops it.

## Effort & Risk

L. The risk is a start that waits or an exchange that is a little slower because a fusion or chain no longer applies across libraries; step 1(a) and the first test look for exactly that. It collides with open exchange work (GLM16, RSC56 step 12): the owner put GLM15 6f and the coded exchange first (27 December), so the coded form is kept in a source file of its own and moves with step 2.

## Standards



## Acceptance Criteria

Every multi-rank row a layout uses comes from the exchange library of its card, built from one source. No patch of ours changes an exchange file under libr4d. libr3d-bc has no multi-rank row. Ranks that would use different protocols are refused at start with a clear message.

## Notes

## Change Log

- 2026-12-27T02:33:24.691935+00:00 (created-by): Created by bigcherry-3
- 2026-12-28T01:27:59.052139+00:00 (state-transition): State: pending → completed
