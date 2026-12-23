# RUM69: Radiance 2.12.1 against 2.12.0, hardware checks

Old: installed release 2120.10.0 (2.12.0). New: the lane build of this branch at 1431bb81f (includes main up to 2120.10.0). Same session and
configs for both arms unless noted.

## pin-bump

PASS on the merged tree, including its card checks. The `libr3d-bc` own-rows record was renewed first: 12 of 168 `gemm_iq8r_nt_m16_bc` cases
(M = 64, N >= 12288) differ from the old record on 2.12.0 and 2.12.1 alike, byte for byte the same on both. #3432 changed those bytes
(docs/evidence/2026-12-22-iq8r-kpar-64-gfx11: same error against a double reference).

## 27B

| check | 2.12.0 | 2.12.1 |
|---|---|---|
| KLD against the stored reference, qwen27b-2xtx compat, 8240 positions: mean / p99.9 / max / top-1 | 0.000977 / 0.0349 / 1.376 / 0.97840 | identical |
| qwen27b-tp3-q8 decode tok/s, 1 stream (two starts each, medians of three) | 129.6, 129.3 | 129.2, 129.5 |
| decode tok/s, 6 streams | 438.8, 437.5 | 438.2, 438.2 |
| cold prefill, 39973 tokens, tok/s | 2469, 2449 | 2441, 2440 |

Ten minutes of 6 workers on the new build (documents up to about 40K tokens with a planted code, then a second turn on the same prefix):
120 of 120 answers correct, no request errors, no GPU memory faults, engine still running.

## Flash-Next, four cards

Arms old, new, new, old (run by codex-rum64-212). Cold prefill within 0.2 %. Decode ms per step level (-1.6 to +1.2 %), no case higher beyond
the repeat range. Tokens/s at 8 `pattern` streams 317.3 / 306.3 / 305.5 / 321.1 at equal step cost, from the count of pure decode steps.
Text under load: each version repeats its own 8-stream `creative` text in 4 or 5 of 8 streams; old and new match in none. Adaptive verify
width changes rounding (NCK22).

Text with drafting off (`num-speculative-tokens: 0`), temperature 0, eight requests one at a time, 256 tokens each, starts 2.12.0, 2.12.1,
2.12.0: all eight identical across all three. This is the served proof for the changed `moe_iqr` kernels.

## Changed kernels

Old against new, function by function: `moe_iqr` (137 variants), the bf16 64-row GEMM family and `r4d_logits_wmma` changed signature,
`m64_narrow_n` and `kv_len_trim` changed body. Unit replay on an XTX (3446 cases) and the R9700 (2015 cases): all pass, identical error,
time level. That replay was on an earlier build of this bump; the final build's kernels are the same, with 20 kernels added by main.

- `moe_iqr`: no CPU reference, so not replayed; served identically with drafting off (Flash-Next above).
- `r4d_logits_wmma` (bf16 head): opt-in and not selected by any served layout; not measured.
- `kv_len_trim`: runs at drafting steps of the 27B runs above.

Long-context starts and depth checks of the shipped layouts on 2.12.1 are RSC47's (bigcherry-4).
