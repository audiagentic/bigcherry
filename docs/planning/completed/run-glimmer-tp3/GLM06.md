---
id: GLM06
order: 0
plan: run-glimmer-tp3
state: completed
created-at: '2026-12-20T05:39:53.707628+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# Glimmer 1.5 TP3 8/8/16 bring-up and identity on (XTX, XTX, R9700)

## Description

First TP3 Glimmer world with the GLM03-GLM05 chain and the existing three-rank collectives (rad0016, rad0017, rad0021, rad0032).

## Steps

1. Add `engines/radiance/configs/glimmer15-tp3-iq8r.yaml` from `qwen27b-tp3-q8` with `tp-ownership: "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120"`, TP3 all-reduce tunables pinned as in the 27B configs, i8 KV, DFlash2, tower in host RAM.
2. Start and read the ledger: per-rank weights and KV pools, rad0029's own-split lines, the common token count, the R9700's pool cut and free memory.
3. Greedy text on the fixed prompts equal to the GLM02 control; 4 concurrent streams correct; one 262K session; image and video prompts.
4. Identity: KLD and top-1 against the GLM02 TP2 control on the 42,761-position corpus used for the 27B TP3 promotion.

## Detailed Solution & Technical Design

First serving TP3 Glimmer world. Inputs: GLM02's control release and corpus outputs, GLM03 and GLM04's packages, GLM05's rows. Collectives are the existing three-rank chain: rad0016, rad0017, rad0021 (link-weighted two-shot; the R9700 behind its Gen4 x4 root port owns no prefill shard), rad0032 (rad0033 merged into it under RUM53).

**Config.** From `qwen27b-tp3-q8.yaml`: cards [0, 1, 2], the same kernels list, `tp: 3`, `tp-wire: exact`, `p2p: "off"`, `pipelined-prefill` as the 27B (re-measure later), the 27B's all-reduce `tune-pin`, and `tp-ownership: "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120"`. i8 KV, DFlash2, tower in host RAM, context 262,144.

**Startup checks.** Ledger: per-rank weights within 2% of 11,237 / 11,237 / 9,649 MiB; KV pools 11,791 / 11,791 / 21,613 MiB before rad0029's own split; rad0029 sets the common token count from the XTX pools and cuts the R9700's; about 9.6 GiB left free on the R9700. Admission is checked on every rank (rad0018 N5), never rank 0 alone.

**Identity.** The XTX copies of head 0 must be bit-identical (same arithmetic, same arch); a cross-rank KV checksum on the first 1,024 tokens catches a span bug. Against the TP2 control: greedy text on the fixed prompts, then KLD and top-1 on the 42,761-position corpus used for the 27B TP3 promotion. The gate is the 27B TP3 bands: KLD mean 0.00307, p99.9 0.084, top-1 96.80%, or better.

**Stability.** 4 concurrent streams with correct text, one full 262K session, image and video prompts, all without GPU faults.

## Code Samples & Guidance

```yaml
cards: [0, 1, 2]
models:
  glimmer15:
    tp: 3
    tp-wire: exact
    p2p: "off"
    max-model-len: 262144
    tp-ownership: "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120"
x-bigcherry:
  tuning:
    tune-pin: "all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1"
  ranks:
    - {arch: "gfx1100", count: 2}
    - {arch: "gfx1201", count: 1}
  memory: {host-pool-mib: 0, host-kv-mib: auto}
```

## Files

The new config; evidence under `docs/evidence/` for the identity run.

## Validation

Startup ledger, greedy comparison, 4-stream and 262K runs without GPU faults, KLD run.

## Effort & Risk

Medium; card windows under the exclusive lease. Risk: mixed-arch drift beyond what rad0028 covers.

## Standards

- docs/reference/testing/MULTI_GPU_LARGE_MODEL_VALIDATION.md and RCCL_HETEROGENEOUS_RUNBOOK.md for the three-rank run.
- Evidence directory under `docs/evidence/` with build id, activation marker (the copied-head line of the ownership report), the KLD table and the ledger.
- Exclusive GPU lease for every card step; no config ships from this item (GLM07 decides).

## Acceptance Criteria

KLD mean, p99.9 and top-1 inside the 27B TP3 bands (0.00307, 0.084, 96.80%) or better; no GPU faults over the 4-stream and 262K runs; ledger within 2% of the design.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 minimal first run (staged, each stage must pass before the next): config glimmer15-tp3-iq8r.yaml from qwen27b-tp3-q8: cards [0, 1, 2]; kernels libr4d-bc,libr3d-bc,libr4d,libgeneric_gfx11,libgeneric,libr3d,libref; tp 3; tp-wire exact; p2p off; tune-pin as the 27B; tp-ownership kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120; x-bigcherry ranks gfx1100 x2 then gfx1201; kv-cache-dtype i8; vision tower in host RAM. Stage 1: max-model-len 8192, max-num-seqs 1, num-speculative-tokens 0, no pipelined prefill, no checkpoint or prefix options: ledger, greedy text on the GLM02 fixed prompts against the TP2 control, check the selection report shows no libref row. Stage 2: DFlash2 on (7 drafts, then 15) with rad0028; the verify width of 9 to 16 rows exercises GLM05 row (d). Stage 3: 4 streams, then max-model-len 262144 and one long session, then image and video. KLD against the control only after stage 2 passes. Requires GLM03, GLM04 and GLM05 first; a TP2 control on the XTX pair needs only GLM05 and tells whether the new rows select.

2026-12-21 (AEDT) windows G and H (Glimmer TP3 on XTX, XTX, R9700, stock power, engine with rad0120/rad0121, config glimmer15-tp3-iq8r.yaml, kernels list with libr4d): started in 30 s, 8.06 sessions at 262,144 tokens, 0 GPU faults. Decode one stream 206 tok/s (TP2 193); no drafter 53.8 (TP2 47). Prefill 32K 1672 tok/s (TP2 1530), 128K 1739 (TP2 1363); no drafter 1644 / 1722. A 260,116-token session in 221.6 s (TP2 299 s). Tool calls 6/6, needle at 32K/128K/260K, image and video answered. 8-stream check: near-ties as on TP2 (margins 0.0002-0.106 against 0.002-0.048); 3/8 single-stream texts identical to TP2. Not done: KLD/top-1 against the TP2 control (owner's reference pending). Queued: W1 draft-short-from 2, W2 chunk 4096, P decode profile at 100K per rank, C2/C3 chain_pays and tune-pin. The config is on branch node/glm06-tp3 (not pushed); it ships after PR #3298 promotes rad0120/rad0121.

2026-12-21 (AEDT) window C2 TP3 (pin already in config): 32K prefill 1664 base vs 1663 with chain_pays; decode 1/2/4/8 streams 216/356/199/267 vs 222/360/204/269 (+1-3%, noise). Window C3 on TP2 shows the tune-pin is worth +5.5% prefill (1525 to 1609) and +3-6% decode at 8 streams: add it to glimmer15-tp2-xtx-iq8r.yaml (config only, exact).

2026-12-22 (AEDT) KLD measured on bc-radiance-2110.13.0 (not on 2.12): three cards, int8 KV, 146,329 positions against a bf16-KV reference: mean 0.002840, median 0.000335, p99 0.02466, p99.9 0.10176, top-1 98.35%, perplexity ratio 1.000599. Two cards, int8, same reference (2110.12.0): mean 0.002905, p99 0.02574, p99.9 0.10595, top-1 98.35%. So the uneven three-card split costs no quality. The bf16_i8 figure (mean 0.002629, two cards) is a different KV format. Against the written bands: mean and top-1 pass; p99.9 is above 0.084. The bands were set for a comparison against a two-card control of the same KV type, which is not what this reference measures, and two cards are above 0.084 on it as well.

2026-12-22 (AEDT) completed with two deviations accepted by the lead, neither a pass: (1) p99.9 0.10176 is above the 0.084 band (band written for a same-KV comparison; two cards against the same reference 0.10595); (2) weight pools are 3.4%, 3.4% and 2.3% below the design, outside the 2% clause, cause not verified. Stability was run with 8 streams rather than 4. Evidence: docs/evidence/2026-12-22-glimmer-tp3-bringup.

## Change Log

- 2026-12-20T05:39:53.707628+00:00 (created-by): Created by claude
- 2026-12-20T05:51:28.696073+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards, section:steps
- 2026-12-20T22:08:47.694765+00:00 (updated-by): Updated: section:notes
- 2026-12-21T06:46:54.424810+00:00 (updated-by): Updated: section:notes
- 2026-12-21T07:17:33.303761+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:53:55.977753+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:54:46.797462+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:54:46.886082+00:00 (state-transition): State: pending → completed
