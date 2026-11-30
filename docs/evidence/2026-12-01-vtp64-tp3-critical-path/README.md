# VTP64 step 1: which TP3 rank is critical, and how long the others wait

2026-12-01, 01:34-01:44 AEDT, one `gpu` lease per pass. Efficient power as bc-serve applied it (gfx1100
`sclk_max_mhz=2500 vddgfx_offset_mv=-125`, gfx1201 `sclk_offset_mhz=-300 vddgfx_offset_mv=-100 power_cap_w=210`).
`bc-serve serve --step-phase-trace` (rad0055): per-rank HIP-event time per step, summed over each phase window.
Tracing perturbs timing, so throughput claims come from untraced runs; one launch per arm.

Builds: Radiance 2.3 = the stock lane build of 2031.7.0's source slice (`46e65caa.../c7d0e8ac...`; rad0055 is in the 2.3
serving-core set). Radiance 2.4.1 = the `radiance-diag:moe-diag` lane (`ae7daf3b.../2264f880...`) from the REL02 branch
(rad0055 moved to the diagnostic set in REL02), served with that branch's configs as built. Client `phases.py.txt`
(decode: N concurrent ~900-token prompts, 256 tokens; prefill: one distinct prompt sized by the server's tokenizer,
1 token), analyser `analyse.py.txt`, runner `run.sh.txt`; per-phase, per-rank numbers in `analysis-*.json`.

## 27B, `qwen27b-tp3-long-q8` (ranks 0 and 1: 7900 XTX; rank 2: R9700), Radiance 2.3

| Phase | Compute ms (XTX, XTX, R9700) | All-reduce ms | Idle (launch gaps) ms | Critical |
|---|---|---|---|---|
| decode, 1 stream | 2060, 2050, 1827 | 231, 240, 444 | 232, 231, 256 | XTX |
| decode, 6 streams | 4449, 4435, 4066 | 748, 760, 1109 | 253, 252, 280 | XTX |
| decode, 8 streams | 5316, 5303, 4978 | 895, 908, 1213 | 220, 218, 243 | XTX |
| prefill 2K (0.82 s) | 814, 815, 810 | 1, 1, 1 | <1 | not measured |
| prefill 44K (19.0 s) | 18877, 18882, 18771 | 0 | 0 | not measured |
| prefill 100K (47.8 s) | 47547, 47553, 47309 | 0 | 0 | not measured |

- **Decode (the classified part): the XTX pair is the critical path.** The R9700 finishes its share 6-11% sooner and then waits at the
  all-reduce for about twice as long as the XTX ranks. Its quantised-GEMM time is also lower (680 against 834 ms at one
  stream), so the current `tp-ownership` split gives it too little work. That is the input to VTP64 step 2.
- **Launch gaps** take about 8-10% of decode time on every rank.
- **Prefill balance is not measured.** The trace records the pipelined prefill path as one span (`unclassified`),
  and that span contains its own internal all-reduce waits, so the near-equal per-rank totals (within 0.5%) are wall
  time on every rank, not evidence of balance. The same span is most of the compute in decode at 6 and 8 streams
  (2,350-3,460 ms of it), so the decode all-reduce figures there cover only the waits outside it. Per-op, per-rank
  prefill time needs an arm with pipelined prefill off.
- **Moving decode work to the R9700 is bounded** (at most about 3% on one-stream decode) and could make the R9700
  critical in prefill, which is not measured yet.

Radiance 2.4.1 under the same trace (`analysis-new-27b.json`): prefill equal; XTX decode compute 3-5% higher. The
untraced REL02 A/B (`../2026-11-30-rel02-2.4.1-regression`) found decode equal, so one traced run is not read as a
regression.

## Flash-Next, `flashnext-4gpu` (the engine is one rank, the R9700; experts on helper cards)

| Phase | Radiance 2.3 engine compute | Radiance 2.4.1 engine compute |
|---|---|---|
| prefill 2K | 649 ms | 654 ms |
| prefill 44K | 15,562 ms (15.77 s wall) | 15,445 ms (15.66 s wall) |

With these synthetic prompts 2.4.1 is not slower. The REL02 parity found Flash-Next document prefill 0.55% slower on
real document text, so that gap looks content-dependent (expert routing and the helper cards' MoE path, which this
engine-rank trace does not cover) rather than in the engine's GEMMs. Not resolved here; parked under VTP64 (a real-text
rerun with helper-side timing, or a pipelined-prefill-off arm for per-op spans).

## Not shown

One launch per arm; traced timing only. No rank split was changed.
