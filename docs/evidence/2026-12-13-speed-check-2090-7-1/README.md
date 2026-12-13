# Speed check of release 2090.7.1 against the earlier baselines (2026-12-13)

One short check of the primary models on the installed release 2090.7.1, after the 2.9.0 pin, the libr3d-bc row deletions, the libr2 removal and the native-only plan cache.
Two of those changes are NOT in the measured release: the libr2 removal (#2755) and the 13 libr3d-bc row deletions (#2762) landed after 2090.7.1 was built. So this
measures the 2.3 to 2.9.0 pin move plus the helper changes in 2090.7.1, not the deletions. Decode and prefill/TTFT are reported separately and never blended.
Qwen4 and DeepSeek were not measured (Qwen4 is still to do; DeepSeek is parked).

## Qwen3.8-27B TP3, long q8 (the production config), live instance

Temperature 0, 512-token prompts, 256 generated tokens, medians. Baseline: `docs/evidence/2026-11-29-tp3-27b-baseline-2030.8` (mean of its two arms).

Decode, ms a step (aggregate tokens/s):

| Streams | 2090.7.1 | 2030.8 baseline |
|---|---|---|
| 1 | 22.39 (154) | 20.39 (123.7) |
| 2 | 22.36 (222.5) | 21.66 (217.4) |
| 4 | 26.11 (327) | 25.70 (323.5) |
| 8 | 36.95 (408.5) | 36.63 (410.4) |

- 1 stream: 15 rounds (5 prompts, 3 repetitions), range 22.31 to 22.48 ms a step, 4.0 tokens a step, draft acceptance 0.43. The 4-stream range is 25.71 to 26.43, acceptance 0.66.
  The baseline recorded no acceptance and acceptance varies between runs (0.43 to 0.72 here), so 1-stream ms a step is not like for like; 2 to 8 streams are within noise.
- Prefill: the TTFT of a 512-token prompt is about 241 ms. The baseline has no TTFT at this prompt size, so there is no comparison.

## Flash-Next, 4 GPUs (`tools/lab/radiance/flashnext-parity.sh`)

Two launches of 2090.7.1, compared with `docs/reference/engines/radiance/baselines/flashnext-4gpu-parity-2.3-efficient.json`. The compare verdict is FAIL, on prefill and TTFT only.

Decode, ms a step (one-sided gate, lower is better): all four better than the baseline.

| Round | 2090.7.1 | baseline | change |
|---|---|---|---|
| decode, 1 stream | 24.20 | 24.66 | -1.9% |
| decode, 6 streams | 47.25 | 48.84 | -3.3% |
| 8 sessions | 26.20 | 28.85 | -9.2% |
| 256K context | 25.89 | 26.92 | better |

Prefill and TTFT (higher tokens/s and lower seconds are better):

| Round | 2090.7.1 | baseline | change | allowance |
|---|---|---|---|---|
| document prefill, tokens/s | 3675 | 3698 | -0.6% | 0.47% |
| 256K prefill seed 7, tokens/s | 2388 | 3003 | -20.5% | |
| 256K prefill seed 8, tokens/s | 2423 | 3051 | -20.6% | |
| 8-session TTFT, s | 27.99 | 22.32 | +25% | 1.1% |
| cold 27K TTFT, s | 10.3 | 8.94 | +15.3% | 15.8% (within) |

**Unattributed prefill and TTFT regression.** This is not a verdict on any one change. Caveats that stop the comparison from attributing it:

1. The baseline run had the live expert-placement policy on (9 policy transactions). This run had it off (no calibration file at the work root; the old calibration is archived), so
   expert placement differs. The documented effect of the policy is a cold-TTFT reduction (docs/reference/engines/radiance/LIVE_PLACEMENT.md), which points the same way.
2. The release does not contain #2755 or #2762.
3. The baseline is from the 2.3 pin.

## Next

Attribute the long-prefill gap with the cheapest disproving runs first: (a) one launch with the live policy on in this layout; (b) if the gap stays, the long-prefill round only
(cold fill and the two 256K prefills), ABBA, between 2090.7.0, 2090.7.1 and a build of current main, each under a short whole-machine lease.
