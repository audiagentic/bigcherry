---
id: RUM22
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-02T17:27:50.137740+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# DeepSeek IQ2 on the XTX pair: gfx11 native IQ2 expert and scored-router rows, and the IQ2 helper path

## Description

Owner decision 2026-12-03: make DeepSeek IQ2_XXS text runnable with the 7900 XTX pair in the layout (VRAM plus host RAM, helper experts), instead of the R9700-only engine with the 110.6 GB Engram table on disk, which the fit report names as the only layout the current code supports (docs/evidence will carry the fit report; source: DeepSeek fit analysis, 2026-12-02). Missing pieces the fit report and the F4 declaration receipts name: (1) no gfx11 device row for moe_gemm_ggml iq2_xxs and none for the scored router (router_scored_topk); gfx12 rows exist as source candidates only; (2) the helper path knows only W4NL64 and block FP8 (serving/experts.cpp:29-67,99-117; moe-remote/moe_remote_gpu.h:150-166; archs.yaml:15-38), so IQ2 helper execution must arrive through the NATIVE shared expert path of RUM19, never as a new format in the legacy Runner; (3) the Engram table placement and its disk backing (110.6 GB) and any very small SSD tier sizing, which needs measured per-card allocations from a leased start. This item starts only after RUM19 closes the helper migration for W4 and IQ8R, except the gfx11 kernel rows (1), which are native kernel work that can proceed earlier through the libr3 component with RCS27 independent row oracles and the unit harness.

## Steps

S1 gfx11 iq2_xxs moe_gemm_ggml device row and scored-router row in the libr3 component (native rows, no private dispatch table), each proved with the unit harness against the libref/libavx reference at the shapes of the F4 declaration receipt (resource records, output hashes, replay of changed rows) and an RCS27 oracle; no serving A/B. S2 after RUM19: IQ2 helper execution through the shared native graph (declaration receipts for the helper role), with the fit-derived layout (XTX pair as helpers or engine ranks as the receipts allow). S3 layout and fit: derive per-card expert counts, pinned RAM and the smallest SSD or mapped-Engram footprint from a measured leased start (no hand-picked constants), then one leased bring-up under the RUM17/RHP12 gates. Each model cell is admitted separately; a cell that cannot meet its gate stays BLOCKED with the exact missing row named.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

S1: unit-harness records and bit-exact or documented-bound comparisons per row and shape, mutation-sensitive tests, composition passes for the production set; S2/S3: RUM17 receipts per projection, same-checkpoint parity, measured peaks (pinned and pageable RAM, VRAM per card, PCIe, SSD), RHP12/RCS27 gates unchanged.

## Effort & Risk



## Standards



## Acceptance Criteria

DeepSeek IQ2 text runs on the XTX pair layout through the native shared expert path with measured budgets inside the 180 GB host limit and no more than the agreed very small SSD tier, or each unmet cell is recorded BLOCKED with the missing row or code named; no new format in the legacy Runner; kernel rows carry unit-harness and oracle evidence; the production set and the qualified W4 and IQ8R baselines are unchanged.

## Notes

2026-12-03 S1 status. The gfx11 ggml rows were not missing as kernels: libr3 read only the first R4D_DECLARATION block of libr4d, so R4D_HAVE_GGML and the ggml layout and libquant sources never reached the gfx11 units and the 14 ggml rows (gemm_nt, moe_gemm, logits_gemm, embed_lookup in qk256 and qk32 gemv and tiled forms) were compiled out (fix #2084; libr3 rows 814 to 828; router_scored_topk_f32 was already present). The fix is gated on a variable only libr3 sets (libr2 includes the same file and is unchanged) and copies the libquant ggml sources into the build tree so their object paths survive the lane's compiler launcher. The owned lab test ggml-row-check (#2085, independently reviewed, findings fixed, geometry read from the model container) passed on one gfx1100 card against a libr3 built with the fix: rows present, 547 and 8,286 checks, 0 failed, two processes with identical output hashes; worst |y-ref|/bound 0.965 to 0.967, which the evidence page analyses as the bf16 output rounding term and not a used-up accumulation bound (not separable from accumulation error without a ulp-distance diagnostic, listed open). Evidence: docs/evidence/2026-12-03-rum22-s1-gfx11-ggml-rows. S1 is done at the row-correctness level. NOT proved: DeepSeek model execution, performance, S2 (IQ2 helper through the native shared path after RUM19) and S3 (measured leased fit).

Dependency clarification: S1 gfx1100 row correctness done, S2/S3 remain open. RUM19 closes W4 and IQ8R shared native migration first; IQ2 is not a RUM19 close dependency. Use same shared providers, no legacy format extension. Refresh earlier fit report after #2084/#2085; native gfx11 row availability is no longer the same blocker, but actual whole-model/TP/Engram and small SSD fit remain unproved. Record 180 GB host limit in decimal bytes, per-BDF physical VRAM, pinned/pageable, KV/staging/Engram backing and minimum SSD; owner approves actual SSD ceiling. No fourth card assumed, no row-only inference claim.

2026-12-05 installed 2041.19.4 fit probe: docs/evidence/2026-12-05-deepseek-fit-probe and experiments/radiance/RUM22-deepseek. Offline TP2 explain passes parsed intent only, no memory plan; 81920 MiB/rank pool totals 171798691840 B, reserve 40489713664 B, combined exceeds 180000000000 B by 32288405504 B (configured arithmetic, not model minimum). Four-card helpers refuse 'an expert has no device layout size'; TP4 refuses gfx1030 engine role. Required pair-only ttl90m lease acquisition refused by existing Qwen4 canary holder; active Radiance process independently observed. No start/canary/peaks or smallest byte shortfall/SSD minimum available. BLOCKED-ON-XTX-LEASE for measurement, IQ2 shared native helper still absent; S2/S3 remain pending. Engine code +0/-0; local commit only.

2026-12-05 leased follow-up: NOT WORKING (host admission). Pair ttl60m acquired immediately; clean stop/release, all cards free. Original81920 MiB/rank required212288405504 B vs available191129190400 B; shortfall21159215104 B. One config remedy66523 MiB/rank derived from180000000000 B ceiling minus40489713664 B reserve reached measured two-card plan: device KV16777216 B/rank, weights23928 MiB/rank, margins223232/321536 B; provisional host overflow47261/47126 MiB. Native owner then derived151746 MiB/rank pinned pool (318234427392 B aggregate), refused358724141056 B required vs191299059712 B available: shortfall167425081344 B, ceiling excess178724141056 B. No running/canary; retry12.874963s, exit97, stop0, sampled planning RSS98006392832 B and VRAM25280937984 B/card. Engram already disk103.00 GiB displayed; exact SSD minimum not emitted. Pool-only remedy fails; KV tiny vs gap; reconcile native derived pool vs provisional overflow before placement remedy; helpers still lack IQ2 layout, TP4 gfx1030 role refused. Evidence README includes full plan numbers, remedy ranking limits and raw hashes. S2/S3 remain pending. Engine code0/0; local commit only.

2026-12-05 pass30 native-helper-formats: NOT READY; production format dispatch was not implemented (code +0/-0), W4NL64/block-FP8 Runner unchanged per lead decision. Qwen4 config and actual RAD agree D2048/F512/E256/top-k8, container41 layers incl MTP; candidate deployment has no helper owner map, so all256 is a boundary declaration, not experts-per-helper geometry. Scratch149-line native IQ8R request adapter (136 lines retained from prior147) borrows scalar-fixture loaded views and stream; host6725 checks and gfx1030/gfx1201 each6726 pass rows1/8/512, zero scalar-gate failures and bit-equal native request outputs across1067008 BF16 cells/backend. Current libr2 built/issued signed-INT8 rows; cached libr4d on gfx1201. Existing F1C projection/gather rounding envelope conditions on native quantized activations; no checkpoint/model-quality or independent silu/Hadamard qualification. Request median32 incl operand/result copies+sync, no mailbox: gfx1030=216.005/426.511/5513.598us; gfx1201=195.950/240.429/2647.383us. Fresh masked worker/mailbox build passes, scoped host56/56, masked core/lab1220 passed19 skipped435 subtests. Both leases released. Actual helper Container rejects IQ8R format0 before loading; rad0002 currently materializes E4M3 and mailbox rejects INT8. Still required: extend existing materialization owner for IQ8R native views, preserve typed INT8 engine/mailbox input, bind dynamic layer/generation views without breaking prequeue/park/drain/completion, then one format dispatch and actual starts. No IQ2/sidecar/selector flag, no production candidate retained. Evidence docs/evidence/RUM19-native-helper-iq8r-formats; findings recorded with RUM19. Local commit only, no push.

Pass34 production IQ8R helper integration: promoted native Ctx/MoeQ executor (139 of prior149 candidate lines retained), uses helper-loaded native code/BF16-scale views via native ResidencyTable and generation bank; common enqueue dispatch preserves W4/FP8 Runner, IQ8R lanes issue after publication. Engine mailbox preserves native rotated signed INT8 pair, no second loader or E4M3 conversion. Both gfx1030/gfx1201 worker harnesses pass D2048/F512/E256/K8, two layers, rows1/8/512; identical cross-device hashes; scalar rel_l2 [0,0,0,0,0,0.00020911818] under existing0.005 join gate, max_abs2 in last case. Native completion and event timing exercised. Host56/56 and masked core/lab1220 passed19 skipped437 subtests. Actual four-GPU experiment-composed startup/canary pending; no serving or model-quality qualification yet. No IQ2 implementation.

Pass34 final READY(partial): production IQ8R integration built and validated. Additional real converted Qwen4 payload test on6900XT loads experts0/1 from actual layers0/40 through existing worker loader; rows1/8/512 all pass scalar join gate, max rel_l2=0.00075475889, max_abs=0.001953125. Full requested four-GPU experiment startup attempted with neutral unmeasured initial heat (not model cold-first data); owner accepts IQ8R and chooses9838 R9700/658 6900XT experts but R9700 lane preparation fails: unrelated installed-release Radiance process holds31.47GiB; lease service shows other session's GPUs0–2 reservation. Owner97, stop0, elapsed4.481659s, no engine running or text canary. All task-started children exited, other actor untouched. Next: uncontested four-GPU lease; repeat measured start and fix/run temperature0 canaries/clean stop; record genuine Qwen4 heat and qualify ownership/residency/MTP/model quality. Preserve pending acceptance; no serving qualification, no push. Evidence docs/evidence/RUM19-native-helper-iq8r-start.
2026-12-05 owner direction: add IQ2 and 6900 XT helper ability. Measured native admission of the text-only TP2 config needs about 358.7 GB of pinned host memory against 191.3 GB available (docs/evidence/2026-12-05-deepseek-fit-probe); only about 50 GB of experts fit in the XTX pair VRAM, so the R9700 and 6900 XT must take expert shards as helpers. Work, in order: IQ2_XXS expert layout in the native expert layout code (clears the 'expert has no device layout size' refusal); format-keyed helper executor dispatch at the single execution point; IQ2_XXS rows for gfx1030, gfx1201 and gfx1100 through the component mechanism, ported from the S1 gfx11 rows, one kernel family; the gfx1030 helper role; unit proof at real DeepSeek geometry read from the RAD metadata; changed-bundle explain with real planner numbers; then a measured start. SSD tier byte ceiling still needs an owner number.

2026-12-05 gfx1030 collective audit: docs/evidence/2026-12-05-gfx1030-allreduce. The spine35 helper supplementary TP fixture changed Geom.world1 to2/4, causing native MoeQ to declare engine BF16 all_reduce; full-width helper targets themselves do not require that collective. Actual TP>1 gfx1030 engine lacks exact host rows because libr2 omits all AR units. Entry plus three exact launchers compile gfx1030 (four exit0), but remaining dependency/registration closure makes a bare units.txt addition unsafe: entry wrappers would expose fused rows over stub callees. Created pending child RUM24 for shared exact-family isolation/registry integrity/scalar-oracle and cross-card proof. Qwen4 D2048 and DeepSeek D5120, batch64 full-width messages131072/327680 elements; TP4 two-shot starts above524288. Product0/0, no role change/GPU/start/canary, local only. RV9822 incorporated; RUM22 remains pending.

## Change Log

- 2026-12-02T17:27:50.137740+00:00 (created-by): Created by agent
- 2026-12-02T17:28:08.876436+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-02T20:10:33.833509+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:24:21.044978+00:00 (updated-by): Updated: section:notes
- 2026-12-04T16:56:03.511197+00:00 (updated-by): Updated: section:notes
- 2026-12-04T17:26:29.430029+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:10:07.829552+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:11:20.703992+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:12:53.281745+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:48:30.668365+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:56:01.042640+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:16:18.462894+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9822
- 2026-12-04T22:12:56.836592+00:00 (updated-by): Updated: section:notes
