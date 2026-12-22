---
id: GLM02
order: 0
plan: run-glimmer-tp3
state: completed
created-at: '2026-12-20T05:39:20.031609+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: L
---

# Glimmer 1.5 IQ8R TP2 control on the two RX 7900 XTX

## Description

Glimmer 1.5 IQ8R with i8 KV and DFlash2 on TP2 over the two XTX, modelled on `qwen27b-2xtx`. It is the control for GLM07 and the first BigCherry Glimmer layout. Upstream issue #1482 says the maintainers are taking IQ8R TP2 on two XTX themselves; if their change lands first, adopt it and drop the overlapping steps. Modelled (not measured): 15,853 MiB weights and 7,175 MiB KV pool per card with the tower in host RAM, about 27.4 ms a step, 8.1 sessions at 262K.

## Steps

1. Wait for RUM53 (2.9.0 to v2.10.1, plugin ABI 51) to release; do not bump separately. A later upstream tag with #1433 merged is raised under RUM53's process, not here.
2. Dropped 2026-12-21: carrying upstream PR #1433. Chat, image and video work at 2.11.0; upstream is merging it by hand, so it arrives with a later bump.
3. Restore the gfx1100 h128 GQA16 i8 rows dropped by RCS29 from tag `rcs29-libr3-restore` (decode, prefill, qrow, window: `attn_decode_h128_gqa16_i8`, `attn_prefill_h128_gqa16_i8`, `attn_qrow_h128_gqa16_i8kv`, `attn_window_h128_gqa16_i8kv`), class A into libr3d-bc, each in `EXPECTED_ROWS`. Port #1433's prefill KV split to gfx1100 only if GLM07 shows prefill on the critical path.
4. Check the gfx1100 GEMM rows select at hidden 6,656 and FFN 9,984 a rank (#1482: #1439 does not cover 6,656); restore or add the missing row through the unit harness.
5. Add `engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml` from `qwen27b-2xtx`: IQ8R container, i8 KV, DFlash2, `vision.vision_tower_placement=ram`, context 262,144.
6. On cards: start, greedy text on the fixed prompts, 4 concurrent streams correct, one 262K session, image and video prompts.

## Detailed Solution & Technical Design

TP2 on the two XTX is both a layout BigCherry can ship and the exact reference GLM06 and GLM07 measure TP3 against, so it comes first even though TP3 is the expected winner.

**Release.** It rides on RUM53 (2.9.0 to v2.10.1, plugin ABI 51): Glimmer 1.5 needs v2.10's `museglimmer` plugin. No separate bump. #1433 (1.5 chat template and parser, video pooling, h128 GQA16 prefill KV split) is open upstream, so it is carried as a managed patch with `origin = "upstream"` and archived whole when merged.

**Layout.** Even TP2: each XTX holds one KV head and its 16 query heads (local GQA 16), 9,984 FFN rows (39 blocks), half the vocabulary. With the tower in host RAM that models at 15,853 MiB weights and 7,175 MiB KV pool a card. No ownership key is needed.

**Kernels.** At local GQA 16 the XTX need the h128 GQA16 i8 rows RCS29 dropped (decode, prefill, qrow, window); restore them class A into libr3d-bc from `rcs29-libr3-restore`, each listed in `EXPECTED_ROWS`. The dense i8 GEMMs were built for the 27B's hidden 5,120; #1482 notes #1439 does not cover 6,656, so check selection at K = 6,656 and N = 9,984 (FFN), 2,048 each for Q and gate (16 heads x 128), 128 for K and V, and restore or add a row through the unit harness where one falls back to libref.

**Config.** Start from `qwen27b-2xtx.yaml`: same cards and kernels list, `tp: 2`, `tp-wire: exact`, `p2p: "off"`, i8 KV, the IQ8R container with its DFlash2 drafter, context 262,144, tower in host RAM. Keep the all-reduce pin from the 27B two-card config until a sweep says otherwise.

**Upstream overlap.** If upstream's own IQ8R TP2-on-two-XTX change (#1482) lands before this item starts, take it under RUM53 and drop steps 3 and 4.

## Code Samples & Guidance

Config skeleton (values marked `?` are confirmed in GLM01 or by the container):

```yaml
cards: [0, 1]
models:
  glimmer15:
    model: radiance/<uploader>/muse-glimmer-1.5-30b-iq8r/<file>.rad
    tp: 2
    tp-wire: exact
    p2p: "off"
    max-model-len: 262144
    kv-cache-dtype: i8            # ? key name as in qwen27b-2xtx
    vision-tower-placement: ram   # ? key name from GLM01
x-bigcherry:
  schema: 1
  description: "Muse Glimmer 1.5 30B IQ8R over XTX, XTX (even TP2)"
  ranks:
    - {arch: "gfx1100", count: 2}
```

Restored rows follow the RCS29 restore path: copy from the tag, register in `attn_decode_rows.cpp` / `attn_prefill_rows.cpp`, add the name to `EXPECTED_ROWS`, add a unit-harness case. No new kernel source in this item.

## Files

`engines/radiance/recipes.toml`; a new patch package for #1433; `engines/radiance/components/libr3d-bc/attn_decode_rows.cpp`, `attn_prefill_rows.cpp` and `EXPECTED_ROWS`; the new config.

## Validation

patch-compose-check `--compile syntax --arch gfx1100,gfx1201`; unit harness for each restored row (resources, replay against libref); CPU smoke; on cards, the startup ledger's per-rank weights and KV pool against the modelled values.

## Effort & Risk

Large: waits on RUM53 and needs card windows under the exclusive lease. Risk: missing gfx1100 GEMM rows at 6,656.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: the #1433 package starts `state = "untested"`, anchored `patch.py`, explicit already-applied no-op, `SUMMARY.md` metadata matching `patch.toml`.
- docs/reference/testing/STANDARDIZED_PATCH_VALIDATION_CRITERIA.md: build once (fat gfx1100,gfx1201), run per device.
- libr3d-bc README: restored rows are class A and are not reported as engine-qualified until the gfx1100 harness passes.
- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- RUM53 owns the version bump; this item does not change the pin.

## Acceptance Criteria

TP2 serves with correct greedy output and 4-stream correctness. Single-stream tok/s and ms a step, 4-stream tok/s, TTFT at 8K and 128K, and sessions at 32K and 262K are recorded as the control. Quality: no exact larger reference fits one card here, so a KLD on a short corpus against a CPU libref run, or against upstream's published 2xR9700 outputs (owner to choose).

## Notes

2026-12-20 planned from analysis only; nothing measured.

2026-12-21 revised from the v2.11.0 source and the GLM05 build (the bump landed in 2.11.0, so steps 1 and 2 are done or moot: museglimmer is in the tag). Rows for the TP2 control are the gqa 16 family, not gqa 8 (GLM05 covers the TP3 XTX ranks, local gqa 8). None is a restore of a libr3 row and none is a new kernel: (a) global prefill and decode: unit r4d_attn_paged_h128_gqa16.hip (rows attn_prefill_h128_gqa16_i8/bf16kv, attn_decode_h128_gqa16_i8/bf16kv in r4d_rows.cpp, decode q_len <= 8 because the workgroup holds 128 rows; it sets R4D_ATTN_H256 0, so no dead head_dim 256 leg), one new wrapper in libr3d-bc with the shim headers; (b) sliding layers (39 of 52, window 2048): r4d_attn_paged_window.hip with R4D_WIN_DEF(128, 16) (its comment names Muse Glimmer's sliding layers): rows attn_window_h128_gqa16_{bf16,i8}kv and the qrow rows at that geometry; the unit also has a WMMA prefill path, so the first step is a gfx1100 compile of the unit through the shim, which may need a rewrite for the gfx12-only fragments (unknown until built: a risk the plan did not have); (c) verify of 9 to 16: the window unit's scalar kernel takes q at any pitch, so the qrow rows serve it; a gqa 16 global decode stops at 8 rows. The GLM05 recipe applies: descriptors copied from libr4d, test against a fixture, resource records, bf16 replay against libref, timing. i8 proof is end to end here (kbench cannot describe i8 attention operands). Config draft: scratch glimmer15-tp2-xtx-iq8r.yaml (cards 0, 1; tp 2; wht or exact wire to be chosen by a sweep; i8 KV; DFlash2 off for the first start, then 7 and 15 drafts). First start: max-model-len 8192, one sequence, greedy text on the fixed prompts against a TP1 CPU libref prefix, then 4 streams, then 262144. Window need: about 40 minutes of both XTX for the first start and prompts, a second one of about 60 minutes for streams, 262K and media; prod must be off for both.

2026-12-21 (AEDT) windows A and B on the two XTX, plugin built from branch node/glm02-gqa16-rows (six gqa 16 rows; PR waits for the GLM05 PR), lane copy of bc-serve (the installed release refuses a swapped plugin file), Muse Glimmer 1.5 30B IQ8R, i8 KV, TP2 exact, no speculation unless stated. Window A part 1 (one card, rad-kbench, bf16): 58 cases checked, 58 passed, worst rel_l2 1.56e-3, none of the six rows failed (the 7 failures are libr3d's own rows); median q_len 1 at gqa 16: decode 9.1 us, window row 12.8 to 13.5 us, prefill 17.8 us. Part 2: start in 25 s (plan measured first start), gqa 16 i8 decode, prefill and window rows selected, 0 libref attention or GEMM lines; greedy France and repeat identical; needle at 8K tokens found. Window B (262,144 context, 4 sequences): single stream 47.4 tok/s, 21.1 ms a step (model said 27.4); 4 streams 172 tok/s, all four equal their single-stream text; prefill 1,599 tok/s at 8K (5.0 s), 1,812 at 32K (18.6 s), 1,359 at 128K (103.6 s), needle found at each; kv capacity 4.00 sessions of 262,144 at max-num-seqs 4. With 7 DFlash2 drafts: 192.6 tok/s single, 304 tok/s on 4 streams, but 2 of the 4 concurrent texts differ from their single-stream text (investigated in window C: first diverging position, draft width 3, 7, 15). Open: the chat endpoint returned empty content after 64 tokens at 2.11.0 (1.5 template and parser: upstream PR 1433); raw completions are fine, and the engine does stop on the checkpoint's second end token (log: end-of-generation also on <|eot|> 200008); the long session, image and video steps did not run in window B (prompt sized by a hand-picked constant, now derived from the server's limit); the i8 rows have no kbench replay, so the end-to-end runs are their proof. Evidence for the rows: docs/evidence/2026-12-21-glm02-h128-gqa16-rows. Still pending from the acceptance list: 4-stream numbers on a second layout, TTFT at 128K is measured (103.6 s), sessions at 262K (4.0 at 4 sequences, to be measured at more), quality (KLD) reference, owner to choose.

2026-12-21 (AEDT) window C (same build and layout as window B; 262,144 context, 4 sequences). CORRECTION of the previous note: the chat endpoint works at 2.11.0; the empty reply at a 64-token budget was the budget running out in reasoning_content (at 512 tokens: content 391, finish ok), so it is not evidence that upstream PR 1433 is needed. No speculation: 47.4 tok/s single, 4 streams 170 and 173 tok/s, both rounds identical to the single-stream texts; long session passed (limit read from /v1/models, 260,116 prompt tokens, needle found, 297 s). DFlash2 draft widths 3, 7, 15: 131.5, 192.6, 235.0 tok/s single; 323, 309, 161 tok/s on 4 streams. With speculation some texts differ from the single-stream or no-speculation text at every width, at the same few positions across runs and mostly with the same alternative: consistent with near-tie tokens flipping between the verify and plain decode paths, NOT proven (needs logits or a KLD); it occurs at widths 3 and 7, where the global layers' verify uses the decode rows, so the 9 to 16 window path on those layers is not needed to cause it. Image and video: not yet shown either way (driver token budget too small; rerun prepared).

2026-12-21 (AEDT) window D (same build and layout; four starts, draft widths 0, 3, 7, 15). Logprob margins at the differing tokens: each differing stream is a near tie (top-two margin 0.002 to 0.083 nats on both paths), inside the difference the two paths already show on identical text (chosen-token logprob up to about 0.10, also concurrent against single without speculation). Whether that numeric difference is expected for this i8 build needs the KLD against a bf16 reference. Image passed (reads GLIMMER, red circle). Video partial: the frames reach the model (it describes a growing square), but the 768-token budget ran out while it was still reasoning, so there is no answer; rerun inside a later window with a larger budget or thinking off. The six gqa 16 rows are PR #3278.

2026-12-21 (AEDT) shipped config engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml uses DFlash2 draft width 7 (lead's choice). Trade-off measured on the two XTX (one stream / four streams, tok/s): no drafts 47 / 170, width 3 131 / 323, width 7 193 / 310, width 15 235 / 161. Width 15 is for single-session use only. The config's host tier is sized by bc-serve (host-kv-mib auto); the closing window runs this file as written.

2026-12-21 (AEDT) window E, the shipped config as written plus two session-count starts (two XTX, lane copy of bc-serve, plugin with the gqa 16 rows). As shipped (262,144, 4 sessions, 7 drafts): start 25 s; chat ok; 192.6 tok/s single, 5.19 ms a token, 307 tok/s on 4 streams; image ok; video ok (the two squares grow); weights 14.68 GiB a card (15,031 MiB, modelled 15,853); KV 3.45 GiB a card for the 4 sessions with 4.73 GiB a card left free, so 4 is the configured cap, not the limit. At max-num-seqs 32: 2,107,472 tokens, 8.04 sessions of 262,144, KV 7.61 GiB a card (modelled 8.1 sessions, 7,175 MiB); 8 concurrent 262K sessions were not run, and the plan-check line reads 4.22 times its own full-session figure there, unexplained. At 32,768 with max-num-seqs 256: 385,808 tokens, 11.77 sessions. Why the 32K total is far smaller (ledger): the 39 sliding-window layers and the 5 drafter layers hold blocks per sequence in the same pool; at 32 sequences they take 0.98 GiB (4,288 blocks) and the 13 full-length layers 6.63 GiB, at 256 sequences the windowed groups take 3.64 + 1.87 GiB (24,113 blocks each) and leave 1.21 GiB for the full-length layers; the activation arena also grows from 0.93 to 1.80 GiB. That start took 626 s against 25 s, with a bring-up verdict 'no queue advance for 5 s' (card 0, a barrier packet) followed by more than 240 s in the KFD wait before it continued and served; cause not known, not repeated. Step 2 (#1433) is dropped: chat, image and video work at 2.11.0 without it. Not tested here: tool calls; an upstream user reports channel headers in content around tool calls at 2.11.0 (comment on #1433), and upstream says both #1433 and #1445 are being merged by hand, not yet in a tag. GLM02 stays open on the owner's KLD reference.

OPEN (2026-12-21 AEDT, seen once): the window E 32K start stalled in bring-up on card 0 (AQL queue with a barrier-and packet not advancing, then more than 240 s in the KFD wait, then it continued). Possible cause, unproven: the chaining patches rad0113 and rad0114 change barrier behaviour. Engine log kept at <work-root>/runs/glm02-e32-stall-20261221/. Follow-up before raising the config to max-num-seqs 8 (agreed in principle): one window in which 8 concurrent streams run and match their single-stream texts (or differ only as near ties), with a tool-call check in the same window; carry #1433 only if tool calls leak channel headers.

2026-12-21 (AEDT) windows F, G and H. F (release engine, max-num-seqs 8): 8 concurrent streams match their single-stream texts apart from near ties; single tool calls are fine, but all three two-calls-in-one-reply requests leaked channel framing into content and one also duplicated a call, so step 2 is no longer dropped: the reply-parser part of upstream PR #1433 is carried as rad0122 (separate PR). G (same layout, scratch engine with rad0122): all six tool-call requests pass with no leak, chat ok. The shipped config is raised to max-num-seqs 8 (2,097,328 KV tokens, 8.00 sessions of 262,144). H: the served graph was exported for libr3d-bc's shipped-graph fixture. The window E stall stays open.

2026-12-21 (AEDT): GPU page fault serving Glimmer TP2 on the installed bc-radiance 2110.3.0 under the site's default power profile (efficient: gfx1100 sclk max 2500 MHz, vddgfx -125 mV), on the first chat request (about 170 prompt tokens) after a 6-token completion passed. Twice: i8 KV (the shipped config) and bf16 KV. Both on device 1 (0000:06:00.0), kernel gemm_i8_kpar_kernel<4,256,1,false,12,R4dUnchained>. In both the faulting address is the kernel's argument +16 buffer plus a small offset with exactly one bit flipped: i8 fault 0x3af250db9000 = 0x7af250db6100 + 0x2f00 with bit 46 flipped; bf16 fault 0x7acb7a1bb000 = 0x7acbfa1b6100 + 0x4f00 with bit 31 flipped. The card windows B to K passed at stock power (fresh work roots) with the same kernel selection counts. The same release at power profile stock then served a long session (70K+ token prompt) with no GPU fault (reported by bigcherry-1). Read: the undervolt is very likely the cause. Not done: the same release and requests run again under the efficient profile to reproduce the fault (window L prepared; holding for the owner, who also decides production's profile).

2026-12-21 (AEDT): leads from a Glimmer self-review session (36 turns at stock power, no GPU fault), from reading the source and the window I profiles; none measured in kbench, all exact-output. (1) ffn_down (N 6,656, K 9,984 a rank) takes 240.8 ms a layer at 128K against 367.6 ms for ffn_gate_up (N 19,968, K 6,656) with half the FLOPs, about 24% slower per FLOP; compare the two shapes in rad-kbench. (2) q and gate are two GEMMs over one activation pair; a fused q|gate like gate|up is estimated near 0.5% of prefill, worth doing only if cheap. (3) Loader fallbacks in arch/museglimmer/museglimmer.cpp: a layer_types list shorter than the layer count is replaced by the interval rule with a note, and missing qk_scale_factor or output_multiplier take built-in defaults. The shipped IQ8R container is not affected as far as measured; refusing would be the safer upstream behaviour.

2026-12-21 (AEDT) options on the TP2 control, with status. REJECTED: tp-wire wht6 (lossy; owner declined). NO GAIN: prefill chunks 4096/8192 and prefill-span 4 (32K 1530 -> 1491/1491/1521 tok/s; 128K 1363 -> 1340/1346/1354), two-piece FFN overlap reordered beside ffn_down (0%). SMALL: two-piece FFN overlap +2.9% / +2.2% (local experiment). NOT APPLICABLE: --draft-depth adaptive and --draft-depth-load (need a coupled chain drafter; DFlash2 is a block drafter), logits bf16 verify row (int8 head), O_PSPLIT (R9700 rows only). OPEN, exact, untested on Glimmer: chain_pays (rad0124), tune-pin, draft-short-from 2, chunk 4096 on TP3, fused attention prologue, residual+norm+all-reduce fold, weight prefetch (see GLM10).

2026-12-21 (AEDT): GPU page fault serving Glimmer TP2 on the installed bc-radiance 2110.3.0 under the site's default power profile (efficient: gfx1100 sclk max 2500 MHz, vddgfx -125 mV), on the first chat request (about 170 prompt tokens) after a 6-token completion passed. Twice: i8 KV (the shipped config) and bf16 KV. Both on device 1, kernel gemm_i8_kpar_kernel<4,256,1,false,12,R4dUnchained>. In both the faulting address is the kernel's argument +16 buffer plus a small offset with exactly one bit flipped: i8 fault 0x3af250db9000 = 0x7af250db6100 + 0x2f00 with bit 46 flipped; bf16 fault 0x7acb7a1bb000 = 0x7acbfa1b6100 + 0x4f00 with bit 31 flipped. The card windows B to K passed at stock power (fresh work roots) with the same kernel selection counts. The same release at power profile stock then served a long session (70K+ token prompt) with no GPU fault. Read: the undervolt is very likely the cause. Not done: the same release and requests run again under the efficient profile to reproduce the fault. The open work is in the plan item on the fault.

2026-12-22 (AEDT) completed. The control is served and recorded (notes above); the gqa 16 rows and the shipped TP2 config are on main. Quality basis: no weight-exact reference fits one card, so the recorded KLD is of the KV type against a bf16-KV run of the same build (docs/evidence/2026-12-22-glimmer-kv-kld), not against libref. Sessions at 32K were not measured separately; the cap there is max-num-seqs. Left open elsewhere or unexplained: the one bring-up stall on a 32K start (window E) was not reproduced or explained.

## Change Log

- 2026-12-20T05:39:20.031609+00:00 (created-by): Created by claude
- 2026-12-20T05:50:55.548143+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
- 2026-12-20T23:56:20.026770+00:00 (updated-by): Updated: section:notes
- 2026-12-21T00:34:39.402220+00:00 (updated-by): Updated: section:notes
- 2026-12-21T00:45:29.954846+00:00 (updated-by): Updated: section:notes
- 2026-12-21T00:56:14.514760+00:00 (updated-by): Updated: section:notes
- 2026-12-21T00:58:06.340599+00:00 (updated-by): Updated: section:notes
- 2026-12-21T01:12:41.241027+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-21T01:15:04.061324+00:00 (updated-by): Updated: section:notes
- 2026-12-21T01:32:09.855028+00:00 (updated-by): Updated: section:notes
- 2026-12-21T03:02:23.078898+00:00 (updated-by): Updated: section:notes
- 2026-12-21T03:07:36.785526+00:00 (updated-by): Updated: section:notes
- 2026-12-21T06:46:48.986387+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:01:46.451445+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:23.313924+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:31.781483+00:00 (state-transition): State: pending → completed
