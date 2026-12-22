---
id: RUM61
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-20T21:02:38.084053+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
work: M
priority: P1
---

# 2.11.0 decode losses on the 7900 XTX and R9700: confirmed causes, open candidates, and the card test for each

## Description

The 2.11.0 port lost decode speed on Qwen4 (two 7900 XTX), the 27B and Flash-Next. This item holds the causes found so far and the open candidates, each with the one test that settles it, so none is lost between sessions. Card-free reads came from the AQL stamp captures (bump-2101/bisect), the code objects and the upstream source at v2.9.0, v2.10.1 and v2.11.0. Notes: tmp/bigcherry/qwen4-gap/findings.md, opus-kernel-audit.md and kpar/summary.md (scratch; copy the evidence into docs/evidence when a row is closed).

## Steps

1. GDN ordering (confirmed from stamps, fix not yet carded): gemm_i8_kpar2_kernel (libr4d/r4d_gemm_i8a8.hip, new in 2.11.0) has no chained form and launches unchained for decode shapes (!wide, knt<=2, N>2048, N%512==0, ngrp>=8). It is ordered on every launch and leaves plain_inflight set (core/device/aql.cpp), so the next dependent chained launch (the GDN update) is barriered too: ordered 0 of 240 on 2.10.1, 270 of 270 on 2.11, 16.0 to 26.8 us a layer on Qwen4. rad0116 exists for it; card-test it on Qwen4 and the 27B and check ordered drops to 0 on the GDN rows. 2. Unchained heads: lm_wmma_kernel (LM head, M>2) and r4d_gemm_w2a8_nt_kernel (2-bit draft head) keep a kernel-side 384-wave cap that rad0113 does not remove, so they are plain launches that also order the next kernel (audit C2, C3: about 7 to 11 us a verify pass). rad0114 targets them; card-test. 3. MoE down projection on Qwen4: kMoeDownDecG2Rows 200 to 24 and G4Rows 480 to 120 (r4d_moe.hip, in 2.10.1) halve the workgroups at a 32-row verify pass (audit D1). rad0115 reverts them; the 2.9.0 against patched 2.11 stamps behind the 22 to 27 us figure were deleted, so capture both again in one window. 4. gfx1201 spills: with rad0112, the wide SB256 rows at NT 3 and 4 spill 88 to 150 VGPRs (2.10.1 ran them at 6 waves with at most 1 spilled). Reached at M 33 to 64 only. Try 6 waves for NT 3 and 4 on gfx1201 and compare with rad-kbench at M=33..64. 5. Small or unmeasured: group-128 kpar rows at 10 waves spill 2 VGPRs at NT2 on gfx1201; relu2 kpar KW2/4/8 NT2 at 10 waves spill 17 to 28 on gfx1100; non-temporal weight loads on gfx1100 (audit W4) were never measured. 6. Qwen4 prefill is about 36 percent slower (5629 against 3626 prompt tokens a second, one run each); suspects W8, W9, W10, C5 and the rewritten r4d_gemm_8a8_prefill.h, none tested. 7. rad0117 (draft acceptance, grouped norm) is a separate loss: acceptance, not step time. 8. Close each row with a before and after on Qwen4 and the 27B at 1 and 8 requests (gate_e_load.py) and a stamp capture showing the ordered bit.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/patches/rad0112 to rad0117, engines/radiance/components/libr3d-bc/native/r4d_gemm_i8a8.hip.rw, upstream libr4d/r4d_gemm_i8a8.hip, libr4d/r4d_moe.hip, libr4d/r4d_logits_gemm_i8.hip, libr4d/r4d_gemm_w2a8_nt.hip, core/device/aql.cpp.

## Validation

Per row: card A/B, Qwen4 (qwen4-tp2-xtx-iq8r) and the 27B (qwen27b-tp3-q8) at 1 and 8 requests with gate_e_load.py, interleaved, ranges separated; plus an AQL stamp capture compared with the 2.10.1 capture (ordered bit and exclusive time per kernel). Output identity by rad-kbench replay for any kernel change.

## Effort & Risk

Medium. Each kernel change needs a card window the lead schedules. A patch that edits upstream launch rules can be lost at the next bump (see RUM62).

## Standards



## Acceptance Criteria

Each row above is either fixed with a measured gain, accepted upstream (RUM60 table), or recorded as no-effect with its measurement. Ms/step on 2.11.0 is at or within noise of 2.9.0 for Qwen4, the 27B and Flash-Next, or each remaining gap names its cause and owner.

## Notes

Stamps from the Qwen4 captures predate rad0112; recapture on the current branch head before judging any row. Related: RUM60 (gate and upstream watch), RUM62 (patch policy).

2026-12-21, measured on bc-radiance-2110.2.0 (Gate E load test; tok/s easy 1, easy 8, real 1, real 8):

- 27B TP3: 249/709/155/524 against 245/698/152/510 on 2.9.0. No loss.
- Flash-Next: 152/350/133/271 against 152/353/131/251. No loss (MTP grouped-norm patch rad0117).
- Qwen4 TP2: 301/757/224/530 against 318/802/207/512. OPEN: easy prompts 5-6% slower; step time matches (11.15 against 11.08 ms), tokens per step 3.42 against 3.61. Real prompts are faster (2.61 against 2.38 tokens per step).
- Qwen4 prompt speed: restored by rad0119 (5514 tok/s at 120k against 5445; 4205 without it).

Ruled out for the Qwen4 acceptance gap: MTP head norm (rad0117 changes nothing on Qwen4), mtp-draft-head-q2 (default is already on in the source), greedy block-drafter rewrite (metadata only).
Not yet tested: block-drafter propose kernel rewrite (one wave per row), per-request temperature packed into the draft law, confidence readback skipped for greedy batches. Next test: capture proposed tokens and drafter logits on the same prompts on 2.9.0 and 2.11.0 and find the first divergence.

2026-12-21 (AEDT), Qwen4 acceptance, card window on bc-radiance-2110.3.0 at stock power (two XTX), only libgeneric_gfx11 differing between arms: installed plugin, unmodified rebuild, gen_rowtopk_bf16 with use_u32 = false, and with the rerank's ord = false. All four gave the same 16 of 16 texts at temperature 0 (eight easy, eight real prompts) and easy tok/step 3.41 to 3.44, real 2.59 to 2.61. So neither the packed top-K nor the rerank's four accumulators cause the gap. Not reachable by reading (not carded): libr3d's split-KV change (Qwen4's decode attention ops select libr3d-bc rows built from libr4d units) and the greedy confidence readback (needs --draft-depth adaptive; the default is fixed). Next: the same 16 texts and graph on 2.9.0 (release 2090.34.1) for a first diverging position and a row-selection diff.

2026-12-21 (AEDT), window 2: 2.9.0 (release 2090.34.1) against 2.11.0 (2110.3.0), same Qwen4 config, stock power, confirms the gap: easy tok/step 3.62 against 3.42; real 2.38 against 2.60. Greedy texts differ on 15 of 16, some within the first 10 characters, so the two generate different text and tok/step is not yet shown to be a drafter loss. Graph exports: the same 72 issued ops and geometries; the only row renamed among them is hc_enter (libr3d hc_enter_bf16 to libgeneric gen_hc_enter_bf16), a copy; kernel code under unchanged names can still differ. Window 3 prepared: the 16 texts without drafting on both, and KL recorded on 2.9.0 and scored on 2.9.0 (self), 2.9.0 at another prefill chunk (yardstick) and 2.11.0.

2026-12-21 (AEDT), window 3: with num-speculative-tokens=0 the two releases still give different text on 15 of 16, at nearly the same first positions as with drafting. So the difference is in the target model's forward pass (the trunk plugin or kernel code under unchanged row names, or libr3 on 2.9.0 against libr3d-bc on 2.11.0), not in the drafter; the tok/step gap is at least partly the different text. Its size is not measured yet: the KL record on 2.9.0 stopped at startup out of memory (one sequence at 8192 tokens left a 485 MiB host pool, full, with 104 MiB of experts not fitting); window 4 repeats it with x-bigcherry.memory.host-pool-mib 2048.

2026-12-21 (AEDT), windows 4 and 5, KL with the reference recorded on 2.9.0 (release 2090.34.1), Qwen4 TP2, no drafting, the serving memory shape (4 x 262144), 4 documents, 8240 positions: 2.9.0 scored on itself mean KLD 1.4e-7, top-1 1.0; 2.11.0 (2110.3.0) mean 0.0134, median 0.0022, p99 0.125, max 1.74, top-1 0.9516, perplexity ratio 1.000006. So the two forward passes differ numerically with equal perplexity on this corpus. There is no yardstick for a harmless re-ordering on this routed model: the arm at another prefill chunk stopped out of memory (as did the record at 1 x 8192; x-bigcherry.memory.host-pool-mib does not reach the engine there, the planner re-derives 0).

2026-12-21 (AEDT), window 6: 2.11.0 built without rad0112, rad0114, rad0115, rad0116 and rad0117 (from the 2110.3.0 release commit; rad0113 and rad0119 kept) against the installed 2110.3.0, Qwen4 TP2, stock power. Without them: easy 12.01 ms a step against 11.15, tok/step 3.52 against 3.41 (2.9.0: 3.62), 287.7 against 300.6 tok/s one stream; real tok/step 2.49 against 2.60, 200 against 224 tok/s. Texts differ on 15 of 16. KL without drafting, 8240 positions: patches-off against 2.9.0 mean 0.0131, top-1 0.950, perplexity ratio 1.0016; patches-off against patched 2.11.0 mean 0.0081, top-1 0.964, perplexity ratio 1.0028. So both the patches and upstream move the numerics, the patches are worth about 7% of step time, and patched 2.11.0 has the best perplexity of the three arms (equal to 2.9.0). Decision: keep the patches; no further arms. The easy-prompt tok/step stays at 3.42 against 2.9.0's 3.62.

2026-12-22 (AEDT) superseded by RUM60, which now lists the losses still open on 2.12. The measurements above stay the record.

## Change Log

- 2026-12-20T21:02:38.084053+00:00 (created-by): Created by bigcherry-2
- 2026-12-20T21:03:33.508686+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-21T02:02:46.891299+00:00 (updated-by): Updated: section:notes
- 2026-12-21T03:41:17.128091+00:00 (updated-by): Updated: section:notes
- 2026-12-21T03:46:29.743528+00:00 (updated-by): Updated: section:notes
- 2026-12-21T03:50:24.988796+00:00 (updated-by): Updated: section:notes
- 2026-12-21T03:54:48.027845+00:00 (updated-by): Updated: section:notes
- 2026-12-21T04:21:49.417998+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:42:54.794382+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:42:54.918261+00:00 (state-transition): State: pending → superseded
