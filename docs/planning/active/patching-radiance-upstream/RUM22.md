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

2026-12-05 native-helper-iq2 pass: stopped at the first failing IQ2 layout/admission stage per the coordination brief. Fresh host probe of current experts.cpp against the actual DeepSeek RAD reports layers=43 (container directory including auxiliary layers), hidden=5120, intermediate=2304, experts=384, top_k=6, described=1, format=0, device_bytes=-1. Installed 2041.19.4 masked explain reproduces 'memory.helper_budgets_mib: an expert has no device layout size'. Native ggml layout exists in libr4d/r4d_ds41_ggml_layout.cpp; the required pass-30 format dispatch/native loaded-weight executor has no local commit (branch still e2d1e4948), and its report identifies absent admission/views and transport seams. Do not fabricate a packed byte count or advertise IQ2 before that consumer exists. gfx1030 is already helper-only in archs.yaml and flashnext-4gpu.yaml uses it as tail helper; no engine-role broadening is needed. libr2 does not opt into R3_DECLARE_GGML and its units.txt omits the native ggml units. No product changes, GPU lease, model start or new fit claim. Re-entry: merge pass-30 implementation, extend its single shared executor/layout binding for IQ2, qualify native rows on each card, then explain with that bundle. Evidence: docs/evidence/RUM22-native-iq2-prerequisite/README.md. S2/S3 remain pending.

2026-12-05 pass33 owner override: implement missing pass30 prerequisites here; local commits only, no full DeepSeek load. IQ2 descriptor/sizing implemented using libquant PlaneKind and exact encoding; fresh actual candidate probe reports format3 and device_bytes9123840 (D5120/F2304/E384/K6). Serving rebuild and native request-bound execution work underway; this is not yet helper capability qualification.

2026-12-05 pass33 READY(partial), local commits93dd59d09/e3af583e4: native IQ2 sizing and request executor implemented, not another docs-only prerequisite stop. Actual rad-info text40/D5120/F2304/E384/K6; metadata-bound ownership excludes auxiliary MXFP4 entries for this no-speculation/no-vision config. All text experts admit and size9123840 bytes. Native Builder/MoeQ/Ctx/residency borrows existing helper generation views and BF16 mailbox region; W4/FP8 Runner branch retained. Worker/mailbox build passes;56 scoped host tests, expert/backend tests,3 patch applicability/idempotence/admission tests pass. Real gfx1201 native request finite/written canary rows1/8/512 passes,75.55MiB arena; scalar row reference bounds30/30 pass but cached checker overall192/4 fails cross-pass drop-bit equality. Fresh checker built; rerun and other cards obstructed by new leases. Managed libr2 native ggml/BF16 port is building after fixing unsupported prefetch and packed BF16 dot through component rewrite. No engine-role broadening: gfx1030 already helper-only; missing libr3moe in helper YAML fixed. Changed bc-serve offline explain admits intent with explicit heat placeholder and derives28985/13753MiB helper budgets, but has no measured host-pool/191GB shortfall. No full278GB model start, no push. Next3: native arena/budget and real helper/start+W4 canary; fresh three-card rows1/8/512 qualification; real heat seed + changed bundle plan-only native memory receipt. Evidence docs/evidence/RUM22-native-iq2-helper. S2/S3 pending.

Pass36 continuing locally per owner brief; review RV9822 tracks native lane startup allocation replacing lazy first-request allocation. Preparing native Ctx before expert selection, accounting actual prepared VRAM including native pointer tables. Serving-side native pre-split derivation and real startup remain open. GPU0-2 production protected until GPU-WINDOW-OPEN; host work first; local commits only.

Pass36 actual gfx1030 milestone: managed libr2 complete and exact composed FFmpeg-ON bundle built. Native Ctx prepared at lane startup; loaded IQ2 weights no separate scale, fixing slot rounding/residency pointer checks exposed by real worker. Correct internal compare producer lane identity. Real actual-checkpoint layers0/1 rows1/8/512 loader/generation/request/completion finite/nonzero checks all pass. Fresh scalar two processes192/192 checks pass with identical output hashes; retain unexplained initial process GPU fault. Independent NumPy/C decode32768 floats bit-identical; final44-file manifest verifies, but external oracle down step casts encoded BF16 words as integers. Left independent files unchanged; supplemental f64 down outputs following its published contract yield full-FFN relativeL2 .0023353646/.00231764743/.00234391321 at rows1/8/512 under existing.005 gate. Product70added72removed net-2. No full engine start/W4 regression or native measured host-demand receipt; serving pre-split native footprint remains open; gpu0-2 untouched awaiting marker.

Additional gfx1030 shared W4 actual-checkpoint worker regression passes existing host scalar oracle: rows1/8/512 relL2=0/.0004923108/.0012099935, max_abs=0/.000061035156/.00024414062; helper harness only, real engine-start gate remains open. All task GPU3 leases released. Final changed bundle5753c1a34afed96fae4be1c4576b946f built FFmpeg ON, no later source edits. Independent reference source and44 manifest-verified vector files retained in work-root snapshot with source hash matching contract receipt. GPU-WINDOW-OPEN still absent; production gpu0-2 untouched.

## Change Log

- 2026-12-02T17:27:50.137740+00:00 (created-by): Created by agent
- 2026-12-02T17:28:08.876436+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-02T20:10:33.833509+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:24:21.044978+00:00 (updated-by): Updated: section:notes
- 2026-12-04T16:56:03.511197+00:00 (updated-by): Updated: section:notes
- 2026-12-04T17:26:29.430029+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:08:22.323772+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:18:23.559688+00:00 (updated-by): Updated: section:notes
- 2026-12-04T20:42:43.413053+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9822
- 2026-12-04T20:57:58.498419+00:00 (updated-by): Updated: section:notes
- 2026-12-04T21:40:36.848252+00:00 (updated-by): Updated: section:notes
- 2026-12-04T21:49:02.195271+00:00 (updated-by): Updated: section:notes
