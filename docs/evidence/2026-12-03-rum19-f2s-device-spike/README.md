# RUM19 F2s: device spike of the routed expert block on gfx1100 - rows, native events and arena lifetime pass; the M=129 tail fails

> **Provider note (2026-12-03).** The run's log shows `F2S_PROVIDER=libr3d`: the rows came from upstream's separate native RDNA3 library `libr3d`, loaded from a development build, not from `libr3`, the library BigCherry deploys for gfx1100 (which compiles libr4d's units and re-exports them). The result therefore describes libr3d's rows and says nothing about production gfx1100 serving; whether libr3's `moe_scatter`, `moe_gemm` and `moe_gather` rows show the same M = 129 tail failure was not run: UNVERIFIED. Counts: 2,180 cells, 2,000 exact, 180 failures, all M = 129 and always output row 128; the verdict line ends `qualifies_nothing=1 done_sequence_UNTESTED=1`.


2026-12-03, one `gpu` lease on one 7900 XTX (gfx1100), production stopped for the window, about one minute of test time. The test is the private `f2s_device_routed_test` (a fixture around the real routed-expert block declaration, `block.step`, on the native AQL backend, HIP-on, gfx1100 only; compiled from a private tree and not committed). Its own verdict line says `qualifies_nothing=1`: it is a spike, not a qualification. Inputs: 4 experts, hidden 128, expert width 256 (gate/up 512x128, down 128x256), arena 228 KiB charged to the VRAM budget. The source diagnosis of the failure is `codex-f2s/f2s-tail-report.md` (private scratch); this page cites its conclusions and marks them as inference.

## What ran

20 create / run / destroy cycles. Each cycle builds a context, runs a matrix of heights M = 1, 2, 8, 16, 63, 64, 65, 66, 127, 128, 129 over nine route/weight/input variants (one device pass of at most 64 rows, so M = 65 is one full pass and a one-row tail, M = 129 two full passes and a one-row tail), then shrink/re-expand cells (`phase=reuse`), then destroys the context. 2,180 printed cells in total.

## What it showed

- Device rows resolved, from libr3d: `moe_scatter` M <= 64 `moe_scatter_small`, `moe_gemm` M <= 64 `moe_gemm_bf16` (gate/up and down), `silu_mul` M <= 128 `silu_mul_bf16`, `moe_gather` M <= 64 `moe_gather`.
- A device oracle ran every cell: for 2,000 of the 2,180 cells `rc=0` and `max_err=0` (bit-exact against the host oracle, the envelope column is the allowed error); the only failing cells are M = 129 (below).
- Native events: all 2,180 cells created and waited on a native-queue event (not a `hipStream_t`): `query_before=0 query_after=1 rc=0` every time. The `done_sequence` release/acquire path itself was not tested (`done_sequence_UNTESTED=1`).
- `y == x` (the identity test of the arena's output views) held in all 20 cycles; the arena's live bytes were 233,472 in every cycle.
- 20 clean create/destroy cycles: every destroy returned the arena's live bytes to the baseline of 0 for all four arena kinds (the allocation count printed beside it is cumulative and rises every cycle, 11 in cycle 0 and 220 in cycle 19, so only bytes were checked), and the event table returned to `live=0 baseline=0` in every cycle, so nothing leaked across cycles and failures in one cycle did not carry into the next.
- Heights 1, 2, 8, 16, 63, 64, 65, 66, 127 and 128 passed in every cycle and variant, including both phases (matrix and reuse): 1,940 failure-free cells for those heights, M = 65 (a one-row tail after one full pass), 66 (two-row tail), 127 (63-row tail after one full pass) and 128 (exactly two full passes) among them.
- M = 129 failed in 180 of its 240 cells (180 matrix + 60 reuse cells). Every failure has the same shape: exactly one output row wrong, the last one (`BAD_ROWS first=128 last=128 count=1`, zero-based; `bad=128` elements, one row of the 128-wide output), with `max_err` 0.068 to 3.6 against envelopes of 0.044 to 0.58. By variant: variants 0, 1, 2, 4, 7 and 8 fail in every M = 129 cell (40, 20, 20, 40, 40, 20); variants 3, 5 and 6 pass every M = 129 cell. Cycle 0 through cycle 19 behave alike (no cycle dependence).

## Reading, and the diagnosis (source analysis; the card has not confirmed it)

The failing cell is the one-row tail at pass offset 128, after two full 64-row passes; the one-row tails at offset 64 (M = 65, 66, 127) pass. The source diagnosis ranks as the leading candidate a band-height versus view-height mismatch in `moe_gather` (libr3d): the row reads its row count M from the resolved band parameters, launches M token blocks and writes every such row, and checks the sorted length against M x K but never bounds M by the actual rows of the sliced output view. The context freezes the resolved geometry and issue selects a band rather than rewriting M, so a partial pass under band 64 launches 64 blocks against a smaller view: at offset 128 with one row the nominal writes run through row 191, past the end of the enlarged (129-row) buffers, where the earlier tails' overruns (offset 64, up to row 127) stay inside the allocation. That is consistent with the observed pattern (only the last tail, only its single row) but it is inference: no run isolated the gather, and an arena-layout or queue-ordering dependency in the grouped GEMM or scatter (the report's lesser candidates) is not excluded. Scatter stale counts and fixture tail offsets are argued against by the source.

## What this does not show

- Any qualification of the native expert block: the test says `qualifies_nothing=1`.
- The `done_sequence` release/acquire completion path (`done_sequence_UNTESTED=1`), the real engine step, multi-request or multi-rank use, helper hand-off, or a large-model shape; the shapes are small (4 experts, hidden 128).
- That the gather overrun is the cause (a fix and a clean M = 129 rerun are needed), or that production paths using these rows with partial passes are affected (the production engine's pass structure was not run here).
- Anything about the other providers' rows (libr4d on gfx1201).

## Implication for F3 and the block

Result slots must be sized to the band height, not to the logical row count of the pass: a row that launches M band blocks must have M rows of output extent (or the launcher must bound M by the sliced operand's real rows). Until that holds, a partial pass at the end of a step can write past its view; here it corrupted the last row of the one-row tail at the highest offset. The fix belongs in the gather row's contract (use the actual output rows and check operand extents against the band) or in the allocation (pad to band height), and the M = 129 cell group (variants 0, 1, 2, 4, 7, 8) is the regression to run after it, with a rerun that keeps the 20-cycle structure so teardown and reuse stay covered.

## Open items

- Isolate and fix the gather band/view mismatch (or pad result slots to band height) and rerun the 20-cycle matrix; expect all 2,180 cells clean.
- Explain why variants 3, 5 and 6 pass at M = 129 (a variant-dependent write or read: e.g. dropped or absent experts); the variant definitions are in the private fixture.
- Test `done_sequence` and the native completion path on a card (untested here).
- Commit the fixture as a lab test once the contract is fixed, with its positions-printing comparator.
