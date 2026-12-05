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

Owner direction 2026-12-05: the helper is meant to use the Radiance engine and its kernel selector, so a model does not need its own helper work, and the redundant code is removed. This is the core target for the helper line of work (RUM16, RUM19, RUM22, RUM25).

Today only part of that holds. The IQ8R path (merged) and the IQ2 path (branch) declare the engine's MoE block, but the declaration states operand types itself (BF16 route weights and result). The hand-off operations are our own kernels with fixed assumptions (BF16 route weights, sigmoid shared gate, every rank holding every expert), which is why DeepSeek needed separate fixes. W4NL64 helpers still run the private Runner kernels. The accepted helper formats are a hand-kept list in the serving contract.

## Steps

- [ ] Fresh handcrafted baseline on 2.5.0 with per-architecture replay hashes
- [ ] Delete the helper's block-FP8 expert weight path: the engine refuses that format at 2.5.0 (arch/common/rad_block_moe_q.h, linear_refuse_retired). E4M3 activations, scales and KV stay
- [ ] W4NL64 many-row kernels as a helper-only plugin row (RUM25); delete the private launches
- [ ] Measured row tunable for the form crossover; delete rad46_rows_policy.h
- [ ] W4 small-row forms as rows; delete select_gemv and launch_gemv W4 cases
- [ ] Gated quantiser, gather and reduce on native or plugin ops where order and rounding match
- [ ] Resolve rows by the registry and declared shapes; delete name lookup and the hand-kept format list
- [ ] Device-selected weight tables in the shared executor; delete the Runner's private expert path (takes over what RUM19 had left)
- [ ] DeepSeek hand-off types and layout derived from the graph
- [ ] Extension inventory (including rad0045 route replay, rad0046 retained rows, rad0054 FP8 prefill rows as plugin candidates); reduce the hand-off patch to generic lifecycle hooks

## Detailed Solution & Technical Design

1. Operand types, shared-gate form, top-k and expert layout come from what the engine graph declares and travel with the hand-off; the helper declares its block from them. No per-model or per-type branches.
2. A combination with no kernel is refused by name at load, by selector miss; nothing is computed wrongly in silence.
3. Accepted formats follow from what the selector resolves rather than a hand-kept list.
4. Move W4NL64 onto the same executor. The small-row lane needs device-selected layer weight tables, which the managed operand path does not take today (RUM25): find the smallest core seam or keep routing as transport and feed the shared rows.
5. Where a hand-off kernel repeats native arithmetic (the merge against the native gather), use the native operation if it can consume helper rows; otherwise record why.
6. Delete what the above makes redundant: private Runner kernel forms and launch code, per-type branches, duplicated merge arithmetic, the hand-kept format list. Transport, ownership, mailbox and worker process stay. Managed patches are archived unchanged, not deleted.

Slice order (GPT design review 2026-12-06, read-only, nothing built):
1. W4NL64 many-row kernels (output-lane, quad-16) as one moe_gemm_q row in a helper-only kernel plugin, device code unchanged.
2. Crossover between the two forms becomes a row tunable measured by the engine's tuner; delete rad46_rows_policy.h and the sweep switch.
3. W4 small-row GEMV forms as rows; delete select_gemv/launch_gemv W4 cases.
4. FP8 many-row and small-row forms.
5. Gated quantiser rows (separate arithmetic from request validation).
6. Gather, inverse and reduction on native ops where order and rounding match.
7. Resolve rows through the registry by declared shape instead of by name; drop the hand-kept format list.
8. One native executor; delete the Runner's private expert path.
9. Reduce the engine hand-off patch to generic lifecycle hooks.

Slice 1 contract: the plugin is loaded only by the helper and is not on the engine's plugin path, because the kernels skip empty experts and null tables and do not zero-fill a narrower class, so they are not a full moe_gemm_q. Declare the exact shared moe_gemm_q schema and pass all ten operand slots (split null). Constraints: dtype w4nl64a8h, group 128, M and top_k at least 1, n_expert even and positive, N, N_odd, K, K_odd divisible by 128. The launch refuses before enqueueing what constraints cannot express: a_order token with parts 2 or sorted with parts 1, pointer-table weights (stride[0] == 0), dense activation and output, W4 physical layout as the provider's relayout produces it.

## Code Samples & Guidance



## Files



## Validation

- Unit-harness output hashes per moved kernel per helper architecture; timing judged against an A/A floor.
- Temperature-0 canaries for the four goal models; Gate E on the release that carries a cutover.

## Effort & Risk



## Standards



## Acceptance Criteria

- Adding a model whose expert operations the engine already has kernels for needs no helper source change.
- One expert execution path for all weight formats; the private Runner executor is gone.
- Unserved combinations refuse at load with the missing kernel named.
- Net lines of helper and hand-off code decrease, with removed symbols listed.
- Qwen3.8-27B, Qwen4-35B, Flash-Next and DeepSeek serve.

- Every item in the extension inventory either uses a Radiance extension point or is a named, generic core hook with the reason no extension point covers it.
- Flash-Next is no slower than the baseline recorded from the handcrafted kernels, including the hand-off's per-step host time.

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
