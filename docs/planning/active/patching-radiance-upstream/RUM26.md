---
id: RUM26
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-05T00:08:05.714854+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Core target: remote helpers run on the engine's own blocks and kernel selector, then delete the private helper kernels

## Description

Owner direction 2026-12-05/06: helpers are driven by reusing the engine's blocks and kernel selector, so a model needs no helper work of its own, an improvement to either reaches the other, and redundant code is removed. Core target of the helper line of work (RUM16, RUM22, RUM25).

Today only part of that holds. IQ8R and IQ2 run the engine's MoE block, but the helper's declaration states operand types and builds its own wire buffers. W4NL64 helpers still run the private Runner kernels. The helper also keeps its own format lists, row-name lookup, weight-source discovery, loading, layout sizing, tuning switches and memory estimates. Hand-off operations are our own kernels with fixed assumptions.

## Steps

- [x] Fresh handcrafted baseline on 2.5.0 (bigcherry-2: anchor and per-capture replay hashes; anchor PR to land)
- [ ] Delete the block-FP8 expert-weight path, keeping E4M3 activations, scales and KV (with rad0046's block-FP8 rows)
- [ ] W4NL64 many-row kernels as a moe_gemm_q row in libr2 with full op semantics, chosen by ordinary selection; remove rows_kernel, the private launches and rad46_rows_policy.h
      (2026-12-06: the row is libr2 `moe_gemm_w4a8_rows` and the removals are done, `docs/evidence/2026-12-06-rum26-w4-row/`;
      the helper now resolves it, and the other three W4 rows, by registry selection, RUM33; open: engine start on a card)
- [ ] Measured tunable for the form choice; W4 small-row forms as rows; remove private row selection
- [ ] One routed-expert block declaration and execution for engine and helper: operand types, geometry, expert forms, layout and operations from the native graph
- [ ] Resolve every helper operation through the native registry; remove name lookup, format capability lists and kernel switches (and rad0012's helper configure)
- [ ] Shared selected-weight loading and residency (RUM14); the smallest generic binding for device-selected weight tables or externally owned weights
- [ ] Replace private quantise, scatter, gather and reduce with native operations or shared rows where semantics match
- [ ] DeepSeek hand-off types and layout from the graph
- [ ] Reduce the hand-off patch to transport, ownership, placement and lifecycle hooks; delete the private execution path

## Detailed Solution & Technical Design

1. Operand types, shared-gate form, top-k and expert layout come from what the engine graph declares and travel with the hand-off. No per-model or per-type branches.
2. A combination with no kernel is refused by name at load, by selector miss.
3. Accepted formats follow from what the selector resolves.
4. W4NL64 moves onto the same execution as IQ8R and IQ2. The small-row path needs device-selected layer weight tables, which the managed operand path does not take today (RUM25): add the smallest generic binding.
5. Fast private kernels become full-semantics rows in the library of the card that needs them, chosen by ordinary selection.
6. Loading, layout sizes and memory figures come from the native planner and the declared program, not helper arithmetic: weight-source discovery uses the declared weight information, and helper scratch and resident memory follow declared layouts and arenas.
7. Where a hand-off kernel repeats native arithmetic, use the native operation if it can consume helper rows; otherwise record why.
8. Delete what the above makes redundant. Transport, ownership, mailbox, worker process, lifecycle and physical resource accounting stay.

Library row contract (design review 2026-12-06): declare the exact shared moe_gemm_q schema with all ten operand slots; constrain to what the kernels do; give full op semantics including zero-fill; a precondition the constraints cannot express is refused before anything is queued.

## Code Samples & Guidance



## Files



## Validation

- Unit-harness output hashes per moved kernel per helper architecture; timing judged against an A/A floor.
- Temperature-0 canaries for the four goal models; Gate E on the release that carries a cutover.

## Effort & Risk



## Standards



## Acceptance Criteria

- W4NL64, IQ8R and IQ2 run through the same native expert block and kernel selection.
- An eligible improvement to a shared block, row, layout or loader is available to both roles without a helper change.
- Unsupported declarations are refused by native eligibility, not a helper format list.
- No private expert arithmetic dispatcher or duplicate loader remains; removed symbols are listed.
- The four target models serve; Flash-Next matches the handcrafted baseline, end to end and per step.
- Transport, exact-once ownership, numerics and lifecycle safety are unchanged.

## Notes

Owner agreed 2026-12-05: Flash-Next is the baseline and the acceptance test for this item. It compares engine-run helpers and the native extension points against the handcrafted helpers on the same model, cards and requests.

- Record a fresh Flash-Next baseline from the handcrafted W4 helpers before the cutover, while those kernels still exist, and keep it as a fixed anchor beside the previous-release comparison, so small losses cannot add up unnoticed.
- Every kernel or helper change: unit harness hashes and timing. Changes to the hand-off, helper execution or expert kernels: Flash-Next old against new, alternating in one session, before merge; a release carrying them also runs Gate E and the stored-baseline comparison.
- A regression is judged against the old-against-old spread of the same session, not a chosen tolerance. Changes that can alter numbers also run the output-quality comparison.
- Flash-Next does not exercise IQ8R or IQ2 helpers, 32-bit route weights, a clamped gate or experts split across ranks; the 27B IQ8R layout and DeepSeek need their own small baselines.

Owner 2026-12-05: Radiance extensions are the target, and the work is to be thorough. Performance rule: a kernel registered as a plugin row is the same device code, so a slower generic kernel is never adopted in place of a faster one; the faster one is published as a plugin row. This supersedes the option of accepting the measured W4 shared-kernel loss. Unverified: whether the W4 down projection's inputs (device-selected layer tables, dropped routes) fit a standard op or need a plugin-declared op.

Outside extension points today (starting list for the inventory, checked against Radiance 2.5.0): (1) the remote hand-off is a managed core patch plus our own operations; (2) W4 and FP8 helpers load the kernel library themselves, look rows up by name and launch private forms; (3) the gfx11 and gfx10.3 libraries are built by rewriting upstream kernel sources; (4) those libraries build upstream's shared kernel library under a renamed export because its build names no extra card types.

2026-12-06 reading of 2.5.0 docs/PLUGIN.md and rad0002, for the second-card hand-off (not tested). Plugin kinds are kernel, architecture and quantiser only. A kernel launch may not synchronise or use hipLaunchHostFunc, so a kernel row cannot run the host side of the hand-off. The graph-side edits (MoE block, HyperConn block) sit in headers that architecture plugins compile in: they could belong to an architecture plugin of our own, but the engine matches one plugin per (arch, quant) with no fallback, so that means owning each served architecture plugin. The engine-side edits (planner placement, bringup, step ticket and admission, fault interrupt, shutdown) have no extension point in any plugin kind. Likely shape, to be checked: keep a small core hook for the lifecycle, put the kernels and ops in a kernel plugin, and shrink the block edits to one adopted call each; a generic per-step host-participant hook would be an upstream request.

2026-12-06 design review verdict: proceed with a helper-isolated row; making it engine-visible needs full op semantics first. Host-side bring-up, admission, placement, per-step participation, fault interrupt and shutdown cannot be kernel rows.

2026-12-06 re-plan: RUM19's remaining execution work moves here. The FP8 migration step of the earlier slice order is replaced by deletion.

2026-12-06 owner: helpers are driven by reusing the engine so both align and benefit from enhancements to either. Judge every step by that. Also delete the abandoned route sidecar (route_sidecar.h and its two tests, 1214 lines): outside its own tests only the lab qwen4-native-expert-contract tool refers to it, and production wiring was removed in 58ac80a75.

2026-12-06: the route sidecar is not deleted: it is parked in tools/lab/radiance/route-completeness under RUM31 (owner). This supersedes the earlier note listing it for deletion.

2026-12-06 measured on gfx1030 (2.5.0, Flash-Next captures, A B A B): the private W4 many-row kernels run only on this card in production and are 3.3 to 5.2 times faster than libr2's moe_gemm_q row at 64 rows and above (A/A spread up to 2.4%); at 9 rows the GEMV is about 5% faster than the private rows. Outputs match at 2048, 1728, 393 and 64 rows and differ at 1024 and 256 (cause not yet known). Hence the step above: a libr2 row, no separate helper plugin. The XTX helpers already run the engine GEMM.

What the helper still implements itself, with file and line and the native replacement for each: docs/evidence/2026-12-06-radiance-extension-review, table B1; the engine-side seams that give the most shared benefit are in B2. Test of success: after the migration, an improvement to an eligible Radiance MoE kernel, activation operation, weight layout or loading path needs no separate helper change.

## Change Log

- 2026-12-05T00:08:05.714854+00:00 (created-by): Created by agent
- 2026-12-05T00:08:18.836222+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-05T01:55:08.655028+00:00 (updated-by): Updated: section:notes
- 2026-12-05T12:24:56.829087+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-05T15:52:46.741188+00:00 (updated-by): Updated: section:notes
- 2026-12-05T22:34:25.101613+00:00 (updated-by): Updated: section:detailed_solution, section:notes
- 2026-12-05T23:03:39.891976+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-05T23:22:43.297995+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:31:06.552088+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:39:51.614087+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-05T23:43:11.685347+00:00 (updated-by): Updated: section:description, section:detailed_solution
- 2026-12-05T23:51:14.738398+00:00 (updated-by): Updated: section:notes
