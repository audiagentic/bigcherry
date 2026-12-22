---
id: GLM10
order: 0
plan: run-glimmer-tp3
state: completed
created-at: '2026-12-21T04:43:04.790215+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P0
---

# Glimmer TP2 prefill speed, exact changes only

## Description

Raise Glimmer 1.5 30B IQ8R prefill on two 7900 XTX (TP2), with exact changes only (the owner refuses lossy ones). Baseline on 2110.x: 1530 tok/s at 32K, 1360 at 128K (22 s and 103 s to first token). Profiled split at 128K: all-reduce about 30%, dense GEMMs 30%, global attention 35%.

## Steps

1. Config canary window: prefill chunk 4096 and 8192 (checkpoint-interval with max-num-batched-tokens), and prefill-span 4. 2. rad-kbench the selected rows at chunk 1024/2048, context 32K/128K: attn_prefill_h128_gqa16_i8_bc and the dense shapes (ffn_down against ffn_gate_up). 3. Pipelined prefill in museglimmer (all-reduce beside the GEMMs), after an assessment.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Written at closing, from the runs made: one build with the pipeline off, on and off again; equal text, tokens and logprobs in solo rows; 32K and 128K cold prompts with a needle check; two cards at int8 and bf16_i8, three cards at int8; 0 GPU fault lines. Concurrent rows are not an exactness test, because batch position changes the reduction order in both arms. See docs/evidence/2026-12-22-glm10-pipelined-prefill.

## Effort & Risk



## Standards



## Acceptance Criteria

A measured prefill gain at 32K and 128K on the shipped layout, with needle and text checks passing and session capacity stated; or each of the three routes recorded with its measurement as not worth it.

## Notes

2026-12-21 (AEDT), window A (installed 2110.3.0, stock power): bigger prefill chunks give nothing. 32K / 128K tok/s: base 1530 / 1363; chunk 4096 1491 / 1340; 8192 1491 / 1346; prefill-span 4 1521 / 1354. The 8192 budgets cost capacity (7.68 sessions against 8.00). Chunk settings stay. Window B (rad-kbench) not run: rad-kbench refuses --world 2 outside --graph, one rank alone would time another attention geometry, and there is no alternative global h128 gqa16 row on gfx1100 to choose between. Step 3 trial rad0123 (experiment glm10-ffn-split): feed-forward in two pieces beside its all-reduce.

2026-12-21 (AEDT), window C (rad0123, only museglimmer.so rebuilt, stock power): 32K 1576 vs 1531 tok/s (+2.9%), 128K 1392 vs 1362 (+2.2%), decode unchanged, 8-stream identity pattern unchanged, 0 faults, split engaged. The transfer and GEMMs coexist, but by a rough estimate only about a third of the time the FFN-only split could hide came back. Cause not yet known; window D (per-launch timestamps on card 0, base and split) is to find it before attention is ported.

2026-12-21 (AEDT) results. Window D (launch stamps): useless, prefill steps are not recorded for replay on this model. Window E (per-op profile, 32K, base vs rad0123): ffn_gate_up GEMM +16% (rank 0) / +31% (rank 1) while the exchange runs beside it; ffn_down, attention, o_proj unchanged; all_reduce device time +2.8 / +1.8 s; wall 22.49 -> 21.69 s. Cause: contention between the host-staged exchange and the widest GEMM, not handoff or boundary waits. The overlap launch width is not plugin-visible (overlap is 0/1; the row is fixed in libr4d). Window F (both pieces' gate/up first, exchange beside the second piece's down only): 32K 1526 = 1526, 128K 1359 vs 1357, no gain; negative. Window C's order stays as rad0123 (+2.9% at 32K, +2.2% at 128K, exact). Decision: shelve the overlap route; attention port expected only +5-8%, two-lane code with the sliding-window trap, not worth it now. Prefill gain would need an engine-side gentler overlap exchange or the ffn_gate_up/ffn_down GEMM rows (unmeasured: window B failed, kbench cannot time a rank-of-2 row without --graph).

Open lead (2026-12-21 AEDT): ffn_down GEMM row (gemm_nt_q i8a8h N=6656 K=9984, gemm_nt_q_iq8r_halo_tiled_bc) measured about 24% slower per FLOP than ffn_gate_up in the prefill profile. Time it with rad-kbench --graph (kbench cannot time a rank-of-2 row otherwise) and compare against alternative rows; an exact gain is possible only if a faster row exists. Not started.

2026-12-21 (AEDT) options ledger (accepted, shelved, rejected, and why). KEPT: rad0123 two-piece FFN overlap (+2.9% at 32K, +2.2% at 128K, exact; local experiment glm10-ffn-split, not pushed). SHELVED: attention overlap port (+5-8% at most by the same ratio; two-lane code with the sliding-window piece-length trap); reorder with the exchange beside ffn_down (0%, window F); bigger prefill chunks 4096/8192 and prefill-span 4 on TP2 (no gain, window A; TP3 4096 queued as W2); kbench of the global h128 gqa16 row (cannot time a rank-of-2 row without --graph; no alternative global row in the 2.11 libraries). REJECTED/NOT APPLICABLE after reading upstream (refs/pull 1498/1499/1505, none in v2.11.0): logits_gemm bf16 verify row 71b30eb88 (needs a bf16 head; Glimmer's head runs logits_gemm_i8_bc), attn_decode_h128_gqa16 to q_len<=16 (only width 15; width 7 verifies 8 rows), O_PSPLIT prefill KV-split (libr4d: the R9700 rank only), 1fdd50afc staging-ring balance (needs a staging ring), 9600b90e6 span default (already step mode), --draft-depth adaptive / --draft-depth-load (need a coupled serial chain drafter; DFlash2 is a block drafter; its load response is --draft-short-from, queued as W1), tp-wire wht6 (owner: no lossy options). FOUND: museglimmer's probe never sets chain_pays = RAD_CHAIN_ALWAYS (the 27B plugin does; upstream 3e1606563 +87% TP4 decode); 0 of 25,941 stamped decode dispatches were chained. Trial patch rad0124 (experiment glm10-tp3-chain) built; window queued. Post-pin upstream museglimmer work to carry one patch at a time, each with identity proof: bf2e59e07 (fused qkv_norm_rope_kv_store + act_mul, 230 -> 96 launches a step), 14d34962e (gemm_i8a8_multi_m16 at group 256 + fused Q+gate+K+V), 2de17cbe3 (fused exact sandwich + IQ8R quant op), 803fdffc5 (block-aligned uneven FFN split). Attention split bound (TP2 per-rank profiles, window I / E): global attention is 2.48 / 2.44 s of 22.5 s at 32K (11%) and 43.4 / 42.5 s of 125 s at 128K (34%), ranks within 2%; sliding 1.3 s / 5 s. The ranks are balanced and each already does half the work, so a query-row split changes no cost on TP2; the only gain would be a faster attention kernel: the 128K global rows run about 24 TFLOP/s (13 layers, 16 heads a rank, 140K rows, mean context 70K), so a 1.5x kernel would save at most about 14 s of 125 s (11%) at 128K and 0.8 s of 22.5 s (3.5%) at 32K. TP3 balance (q=8,8,16, R9700 against XTX) has no profile yet: window P gives it per rank.

2026-12-21 (AEDT) CORRECTION and ranked list. (a) Overlap estimate corrected: rad0123 matched the 27B's form (narrow overlap=1 all-reduce on lane 1, PLAIN post-norm and add beside it, first piece 1024 rows of a 2048 chunk) but covers only the FFN's first-piece exchange, about 2.25 s of the 9 s all-reduce time at 32K (profile). It recovered 0.8 s (36%). The earlier +5-8% for the full attention port under-counted: with every block's exchange pipelined all 9 s is hideable, so at the same 36% efficiency about 3.2 s of 22.5 s (+14%) at 32K and 13 s of 125 s (+10%) at 128K; more if the 16-31% gate/up slowdown beside the exchange shrinks. The 27B plugin's own claim is -25..35%. The overlap route is therefore shelved on cost and risk, not on size alone: its status is OPEN (lead's call). (b) From the 27B comparison (cmp27/out/COMPARE.md), options not yet tried, all exact: 2 chained decode launches = rad0124 (chain_pays + libr4d in the kernel list; 27B claims +35..45% decode; window C3), 3 tune-pin two-shot all-reduce (27B TTFT -13/-24/-22%, decode +8..14%; TP3 config already carries it, TP2 config does not; window C3), 4 weight prefetch beside decode all-reduces (decl_prefetch, qwen35_fp8.cpp:1425-1446; +9..11% decode on the 27B; plugin work), 5 residual add folded into the next norm with the all-reduce absorbed (NormQuant residual + fuse_ar; Glimmer runs AR, post-norm, add, pre-norm as 4 ops at 104 sites), 6 fused attention prologue and act_mul (upstream bf2e59e07), 7 q|gate one GEMM (~0.05%), 8 chunk size (W2), 9 draft-short-from 2 (W1), 10 checkpoint/cache options (turn-level), 11 prefill governor/interleave (concurrent TTFT tail). Item 12 (uneven ownership) applies on TP3 only.

2026-12-21 (AEDT) added options from the lead's outside-analysis check. NATIVE ATTENTION (see GLM04 for the source evidence): Glimmer's attention rows use libr4d's WMMA kernels through the shim (about 12 cross-lane moves and an extra add per WMMA); the native form (rad0051, O_R3NATIVE) is wired only for the h256_gqa6 launch site. Exact option, bound 3.5%/11% (1.5x) to 5.5%/17% (2x) of 32K/128K prefill for the global rows plus 1.5-2.5% at 32K for the sliding rows. GEMM GEOMETRY: not started; rows to time with rad-kbench --graph at 256/512/1024/2048/4096 tokens: ffn_gate_up (6656 to 2x19968), ffn_down (19968 to 6656; about 24% slower per FLOP than gate_up), attn q/gate/o. Needs a card window (the lead runs it) and the kernel list of the TP2 row (libr3d-bc IQ8R tiled row, M>=65).

2026-12-21 (AEDT) WINDOWS C3 and C2 (lead's run, stock power, 0 faults). TP2 (32K prefill tok/s; decode tok/s at 1,2,4,8 streams): base 1525 / 219, 395, 248, 293. tune-pin (the 27B's two-shot all-reduce pin) 1609 (+5.5%) / 219, 400, 253, 301 (+3% at 8): REAL, config only, ship in the TP2 config. chain_pays (rad0124) alone with libr4d in the kernel list: 1524 / 220, 392, 250, 295: NO EFFECT. Both: 1604 / 219, 402, 255, 311 (+6% at 8). TP3 (already pinned): base 1664 / 216, 356, 199, 267; chain 1663 / 222, 360, 204, 269 (+1-3%, noise level). Reading: chain_pays does nothing on Glimmer, most likely because the attention rows are not chained in libr4d (attn_h128_gqa16_rows.cpp: 'None of these rows is chained in libr4d'), so the chain never forms; chained forms of our own native attention rows (GLM11) are the next test. rad0124 stays untested/not promoted.

2026-12-21 (AEDT) global attention now has an exact native gfx1100 form (GLM11): TP2 128K prefill 1353 -> 1733 tok/s, 32K 1518 -> 1615, identical greedy output. The window layers are unchanged.

2026-12-21 (AEDT) readings on installed 2.110.3.0 (shim attention), TP2, int8 KV, stock power, served at max-model-len 1048576: one cold prompt of 522,238 tokens took 881 s (about 590 tok/s), needle found, 0 GPU fault lines. The 260K session on the same attention code took 298.8 s (about 870 tok/s) and 216.7 s with exact native global attention. A two-term fit of the two points puts about two thirds of the 512K time in attention over history; that fit is an estimate, not a measurement. Cache capacity at 8 sessions: 2,363,200 tokens; with card headroom raised by 40% of the pool: 1,383,488.

2026-12-22 (AEDT) external candidates from a community single-R9700 Glimmer tuning (github.com/Spizzerp/muse-glimmer-1.5-r9700-radiance, Apache-2.0; its numbers are for IQ4R, one gfx1201, not measured here). Test, in order: (1) draft-verify: block, a config setting already in 2.11.0 (authors: same output distribution, +4 to 5% code tok/s at sampling); (2) upstream PR 1433, two libr4d commits (decode h128 gqa16 up to 16 query rows, prefill KV split for h128 gqa16), after checking whether our gfx1100 selections reach those rows; (3) a 4-bit DFlash-2 drafter (authors: 1.5 ms less a step, same acceptance). Not taken: the 3-bit MLP trunk (lossy), the parser patches (only needed for a third-party edit of the model), chained launches off (our chain A/B was noise).

2026-12-22 (AEDT) owner: raise Glimmer prefill further, and test an IQ4 file. Queued on release 2.110.5.0 (exact native global attention, native window row), stock power, 32K and 128K cold prompts: IQ8R two XTX, IQ8R three cards, IQ4R two XTX, IQ4R on the R9700 alone, and draft-verify block for decode. IQ4R is lossy against IQ8R: it is measured for speed, adoption is a separate owner decision. After the matrix: profile the fastest IQ8R arm to see what is left (pipelined prefill, the packed 16/8 rows).

2026-12-22 prefill matrix on release 2.110.9.0 (stock power, one cold prompt per arm). CORRECTION: the 140,831-token request in every arm reused a 32,768-token prefix from the earlier 33,731-token request, so its rate is over 108,063 fresh tokens. tok/s at 33.7k cold / at 140.8k over fresh tokens: IQ8R two XTX 1748 / 1422; IQ8R XTX,XTX,R9700 1770 / 1396; IQ4R two XTX 1625 / 1336; IQ4R on the R9700 alone 2506 / 1787. A genuinely cold 140k reading is still missing (driver fixed). Three-card assessment (Codex Astra, read-only, source and logs; estimates not measured): the third card cuts dense work on the busiest XTX by 30% but its x4 link carries the full 1.4 MB a token each way (about 31% of the token budget if serialised) and nothing overlaps the all-reduce with compute. Ranked: (1) two-piece pipelined prefill as in the Qwen3.5 plugin, est +10-20%; (2) FFN ownership sweep 0-8%; (3) all-reduce pin sweep ts_pieces/nblocks 2-8%; (4) long-context attention rebalance 0-12%; larger alternative: layer pipeline 20-45%. First run: per-rank --profile-ops of one cold long prompt at TP3.

2026-12-22 (AEDT) GLM10 two-piece pipelined prefill for Muse Glimmer written as experiment patch rad0128_glm10_pipelined_prefill (experiment glm10-pipelined-prefill, state untested; Codex wrote it, reviewed card-free by bigcherry-2). Schedule: both pieces on lane 0, every attention/FFN/embedding all-reduce at overlap 1 on lane 1 beside the other piece, serial post-norm/add/pre-norm order kept; exact wire only. Window layers use kv_len_trim per KV group, because a window group's seqused is table-relative, not a token position. Steps with drafter rows, a checkpoint cut, media, or a piece under 64 rows stay serial; packed bf16_i8 at TP3 is refused (GQA8 ranks). Card results on the lane build, same build pipeline off vs on, stock power: TP2 no drafter, fixed-mix control (ctl2: off=off2 identical, off vs on identical on every row): solo 32K prefill 21.8 -> 15.6 s, decode beside prefill 27.4 -> 21.8 s. TP3 drafted solo rows identical: 32K 1760 -> 2190 tok/s, 128K 1387 -> 1487 tok/s. Concurrent rows differ at the last bits in the pipelined arm and in the off arm alike (batch position changes the reduction order, spec section 17), so they carry no signal; the deterministic fixed-mix control is the exactness test. Still to read before any promotion: ctl3 (TP3 control), tp2 drafted, bf16_i8 TP2. Not shelved options: none dropped. Default: --pipelined-prefill auto turns it on at two ranks and at owned TP3 (qwen35's rule); it applies only where the experiment is composed, production is unchanged until promotion. Scripts: card/run.sh pairs tp2, tp2nd, tp3, tp3nd, bf16, ctl2, ctl3 (scratch, not in the repo).

2026-12-22 (AEDT) TP3 FFN split result, lead's run on release 2110.11.0, one run each: split 6144,6144,7680 against the shipped 7424,7424,5120 gives prefill +12% (35.7k tokens 1662 to 1867 tok/s) and +9% (142.8k tokens 1387 to 1506 tok/s), decode is undecided: the first reading (one stream 206 to 165 tok/s, four streams about 280 to 252) came from one 256-token prompt with the drafter on, the texts differed between the arms and tok/s follows draft acceptance, with no step time recorded, so it does not support a rejection. Re-measuring ms per step over six prompts with the pipeline on; glimmer15-tp3 stays unchanged meanwhile, and the prefill numbers stand. Shelved option, not dropped: a split that helps prefill only pays if decode holds.

2026-12-22 (AEDT) follow-up for after the Radiance 2.12 bump: try 8192-token prefill chunks with busy-prefill-chunk 2048 on the three-card Glimmer config, one run measuring both prompt speed and the pauses of running replies. On 2.11, 8192 chunks gave 2938-2947 / 2610-2627 tok/s at 33.7k / 132.4k but paused running replies for up to 4.7 s (mixed-step-target-ms 1000 removed the pause and is gone in 2.12). Evidence: docs/evidence/2026-12-22-glimmer-tp3-exchange (PR #3392, held for the freeze).

2026-12-22 (AEDT) the pipeline has shipped, so the acceptance gain is met; left open only for the 8192-chunk run on 2.12 (running under the lead's lease; numbers to follow).

2026-12-22 (AEDT) measured on 2.12, three cards: 8192 chunks against 2048 raise prefill at 33.7k from about 2430 to about 2930 tok/s and at 132k from 2086 to 2571, with the same decode step and longest pause (1.25 and 1.27 s): docs/evidence/2026-12-22-glimmer-tp3-exchange. Left open: the config change (#3392 plus 8192 chunks) ships after 2.12 merges.

2026-12-23 (AEDT) closed: acceptance met. Gain on the shipped two-card layout with bf16_i8 KV, pipeline off to on in one build: 32K 1746 to 2490 tok/s, 128K 1479 to 2008 (docs/evidence/2026-12-22-glm10-pipelined-prefill; rad0128 promoted in #3359). Greedy text, tokens and logprobs are identical in the solo rows off and on, and every needle check recorded in those runs passed in both arms. Capacity is stated above (2,363,200 cache tokens at int8 on two cards). The last open point, 8192-token chunks on three cards, was measured on 2.12 and not taken: prefill rises, but mean completion of an eight-request burst is 8.12 s against 6.48 to 6.58 s on the previous release (docs/evidence/RUM66). #3480 shipped the 8 exchange pieces and block verification without it. The shelved feed-forward split 6144,6144,7680 (prefill +12% and +9%, decode undecided) stays recorded here and is not scheduled.

## Change Log

- 2026-12-21T04:43:04.790215+00:00 (created-by): Created by agent
- 2026-12-21T04:43:16.279892+00:00 (updated-by): Updated: section:description, section:steps, section:acceptance_criteria
- 2026-12-21T04:54:53.283341+00:00 (updated-by): Updated: section:notes
- 2026-12-21T05:13:43.266046+00:00 (updated-by): Updated: section:notes
- 2026-12-21T05:29:28.334500+00:00 (updated-by): Updated: section:notes
- 2026-12-21T05:44:07.347403+00:00 (updated-by): Updated: section:notes
- 2026-12-21T06:45:17.601141+00:00 (updated-by): Updated: section:notes
- 2026-12-21T06:46:38.083375+00:00 (updated-by): Updated: section:notes
- 2026-12-21T06:57:49.938925+00:00 (updated-by): Updated: section:notes
- 2026-12-21T07:17:27.817134+00:00 (updated-by): Updated: section:notes
- 2026-12-21T09:28:16.931649+00:00 (updated-by): Updated: section:notes
- 2026-12-21T12:39:16.059155+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:58:36.020627+00:00 (updated-by): Updated: section:notes
- 2026-12-21T14:02:54.914828+00:00 (updated-by): Updated: section:notes
- 2026-12-21T18:16:20.380589+00:00 (updated-by): Updated: section:notes
- 2026-12-21T21:43:58.616334+00:00 (updated-by): Updated: section:notes
- 2026-12-21T21:49:18.095479+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:17:45.770579+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:23.876771+00:00 (updated-by): Updated: section:notes
- 2026-12-22T06:06:26.848078+00:00 (updated-by): Updated: section:notes
- 2026-12-22T23:43:28.892404+00:00 (updated-by): Updated: section:notes
- 2026-12-22T23:43:37.908153+00:00 (updated-by): Updated: section:validation
- 2026-12-22T23:43:38.011123+00:00 (state-transition): State: pending → completed
