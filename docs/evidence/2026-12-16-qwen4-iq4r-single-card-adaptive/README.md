# Qwen4-35B-A3B IQ4R on one R9700: n-gram in RAM and an adaptive draft window (2026-12-16)

Single R9700, IQ4R-V4 + DFlash2 container, int8 KV, 4 sessions, measured on bc-radiance 2090.27.1 with the stream-bench set (one stream,
four streams, cold 8K and 16K-token prompts). Each row is one run of the arm through the managed start; the ms a step and tokens a step
are the two decode runs. Arms were written with `tools/lab/radiance/arm_yaml.py` from the shipped config.

| arm | ms/step x tokens/step (one stream, two runs) | 4 streams tok/s (ms/step, acceptance) | 8K TTFT | 16K-token TTFT |
|---|---|---|---|---|
| shipped before: depth 3 fixed, n-gram disk | 11.19 x 2.57 (230 tok/s) | 404 (14.4) | 1.02 s | 3.20 s |
| adaptive, block 7, n-gram disk (ad7) | 18.56 x 2.98 | 424 (19.0, 0.49) | 0.99 s | 3.26 s |
| ad7 + n-gram in host RAM, host pool 45056 (the shipped config now) | 13.20 x 3.23 / 13.14 x 3.94 (245-300 tok/s) | 444 (17.2, 0.47) | 0.87 s | 3.03 s |
| ad7 + context 200000 + host KV tier 2048 | 15.43 x 2.86 / 13.60 x 3.30 | 365 (21.7, 0.54) | 0.87 s | 3.00 s |
| same, without libr4d-bc | 14.49 x 3.05 / 14.44 x 3.15 | 392 (16.8, 0.64) | 0.88 s | 3.00 s |
| upstream engine, its own one-card yaml (reference) | 11.33 x 3.10 (273 tok/s) | 444 (14.0, 0.53) | 0.84 s | 2.97 s |

What the table shows:

- The n-gram table's placement is the large lever: the same adaptive depth-7 window costs 18.6 ms a step with the table on disk and 13.2 with it
  in host RAM, and the prompts fall too (8K 1.02 to 0.87 s, 16K 3.20 to 3.03 s).
- A shorter context (200000, experts mostly resident) helps less than the RAM table (18.6 to 14.5-15.4).
- The adaptive window over a block of 7 emits 3.0 to 3.9 tokens a step against 2.57 for the fixed depth 3, so one-stream rate rises from 230
  to about 245-300 tok/s and four streams from 404 to 444.
- The libr4d-bc overlay shows no difference on this model and card in the first pair (the runs with and without it are within the runs' own
  spread). A second pair of this config's own form, alternated in one session on 2090.27.1 (host load about 4, so only the pair is
  comparable): with libr4d-bc 18.3 ms a step x 3.1-3.2 tokens (169-174 tok/s), four streams 446 and 434 tok/s; kernels `libr4d,libref`
  16.6-17.1 ms x 3.2-3.3 (191-193 tok/s), four streams 449 and 416; cold 8K 0.94-0.95 s and 16K-token 3.09-3.11 s identical. The overlay is
  therefore out of this config's kernel list.
- The gap to the upstream engine (13.2 against 11.3 ms a step) is not closed. The upstream run resolved weights placement to all-in-VRAM
  (experts fully resident); the managed owner accepts only `expert_tiered`, so that placement cannot be tried through it.

Not exercised: quality (no KLD run; the window changes how many drafts are verified, not what is emitted), longer contexts than 16K, and the
tensor-parallel Qwen4 configs, which are unchanged.
