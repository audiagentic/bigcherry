# GLM11 upstream RDNA3 comparison

The isolated benchmark baseline is Radiance 2130.7.0 on an RX 7900 XTX. Indices refer to the original 78 registrations in libr3d-bc. The first candidate had 63. Keeping chained prefetch brings the count to 64. Use upstream by default. Keep a local implementation if upstream lacks its operation or if the measured workload is faster overall with it. Check the combined change in serving because a different kernel can also change chaining.

## Evidence

[Coverage](coverage.md) describes the initial inventory. [The timing screen](screen.md) weights the recorded shapes by occurrences in the saved rank-zero declarations. These are potential launches. The graphs include alternatives. The older NemoChonk graph predates the changes to its cache and expert split. The [library order check](order.md) measured a slowdown on three prompt operations when libr3d preceded libgeneric_gfx11. Keep the existing order and register libr3d's own BF16 HC reader ahead of the generic library.

[Pairs](pairs.tsv) and [additional pairs](extra-pairs.tsv) record device microseconds for each kernel in both orders, with scratch in bytes. [Steps](steps.tsv) and [additional steps](extra-steps.tsv) show the corresponding sums by layout and row count. Only use a sum where matched equals total. For the additional cases, use the same operand geometry with the short steps expanded to every M from 9 to 15 and the large prompt steps to 2,048. Test-only M 4,096 does not enter the production decision.

## Choices

| Original indices | Decision and evidence |
|---|---|
| 15 | Use upstream tiled INT8 GEMM. At 2,048 rows all 193 Qwen4 occurrences and 189 NemoChonk occurrences were covered. Upstream used 8–10% less time in the sums. |
| 44 | Use upstream BF16 GEMM. The Glimmer exception at N 1,664 and K 6,656 costs 13–47 µs across a step at M 9–15. The other three layouts benefit. |
| 70, 71 | Move both IQR bands together. Upstream used about 5% less time at 2,048 rows for the 27B draft. The 4,096-row test case went the other way. |
| 37, 38 | Use upstream for 37. Keep 38 across the full range because narrowing it reduced Glimmer draft acceptance. Small 27B calls to 37 took 2.8 µs upstream versus 3.9 µs locally. |
| 2, 26 | Keep inverse gather through M 256 and rotated quantization from M 129. Large gathers favor upstream, large rotated quantizations favor the local row. |
| 47 | Use upstream HC launch and scratch callbacks. The direct RDNA3 implementation took 57% of the old time. |
| 52, 58, 59, 60 | Retire the private INT8 attention rows on test layouts. Upstream 52 took less than half the time. 60 took 12% less. 58 and 59 were level with less scratch on 59. The packed 16/8 rows stay. |
| 17, 27, 35, 36, 43, 46 | The live 27B graph declares both the FP8 store and the gated IQ8R input (row 35). Use upstream for those two, gate FP8, multi-GEMM and fused GDN. Keep 46 for chaining on Qwen4. |
| 0, 7, 9 | Keep the local MXFP4 and both group-32 quantizers as a group. The first combined run raised a concern at eight clients. The final comparison was mixed. |

## 27B draft quality

[First order](product-ab.tsv) and [reverse order](product-ba.tsv) give geometry, M, local relative error and upstream relative error against the stored product. Short-band mean error fell from 1.861e-5 to 1.754e-5 in 42 cases. Tiled mean error rose from 1.620e-5 to 2.820e-5 in 14 cases, with the peak rising from 2.77e-5 to 5.58e-5.

The four-document verifier control scored 8,240 positions. Top choices agreed throughout, mean KL was zero and both perplexities were 7.1918955. This control disabled drafting. It cannot measure the IQR changes. The declared graphs without drafting contain only group-256 products on the verifier. With drafting enabled the two XTX ranks selected 82 short and 22 tiled group-128 bands in the baseline and upstream IQR in the candidate. The R9700 kept its original rows. The number of bands differs because upstream subdivides the ranges.

## Paired serving checks

[Run data](serving.tsv) lists each start in execution order within its comparison. A uses the original library. B uses the trial library. Both run the same engine with the separate exchange libraries and the production layout. Each start warms up once, measures three cold 8,192-token prompts with the same seeds, saves a fixed greedy response and requests 256 tokens per client after priming each 512-token prompt. The engine logged zero cache hits on these requests. Both throughput and milliseconds per step include prompt processing and client overhead. The two lines per start repeat the first-token times and response hash. Scratch is the rank-zero graph allocation. Draft counts come from the engine's cumulative counters around each decode. The number of concurrent steps can vary substantially, so a shorter step alone is insufficient to show higher throughput.

The initial trial (`live`) removed 15 registrations at once. For 27B, another GPU job used host CPU during A1 and B1. Discard those samples. B2 and A2 ran after that job stopped, then A1 and B1 were repeated in a second quiet window. The resulting order was B A A B.

* 27B long delivered 112.6–112.8 tokens/s on one client with A and 108.9–109.0 with B. Draft acceptance per step was 1.60–1.64 and 1.59–1.60 respectively. With eight clients B needed 97 and 180 steps, A needed 91 and 97. The text matched and cache capacity grew by 752 tokens. The single-client loss warrants separating the two IQR bands.
* Qwen4's median cold first-token time per start fell from 1.283 s to 1.259–1.264 s. One client fell from 341–342 to 321 tokens/s with 192 of 198 draft tokens accepted on every start. Check the loss of chained prefetch first.
* Glimmer kept 2,428,464 tokens and the same greedy output. With one client it accepted 199 of 441 draft tokens in both baseline starts and 191 of 469 in both trials. Step time rose slightly from 28.22–28.26 to 28.33–28.41 ms. Completing the request took 68 steps instead of 64. At eight clients the throughput ranges overlap. The rank-zero graph selects row 44 at M 9–16 and changes the gated quantizer at M 1–16 in all 52 layers.

* NemoChonk delivered 245–246 tokens/s with A and 246–247 with B on one client. Eight-client throughput fell from 629/653 to 602/615 tokens/s. The step time rose from 30.15/30.73 to 33.33/32.32 ms. Cache capacity was 2,674,912 tokens throughout.

### Separating the changes

In the `iqr` comparison B keeps both local IQR rows while changing the other rows as in the initial trial. The 27B cache returned to 930,752 tokens and scratch to 133,120,000 bytes. Single-client speed stayed below the baseline at 107.3–107.8 versus 112.7 tokens/s. Keeping these two rows alone did not fix the slowdown.

In the `pf` comparison B restores chained prefetch alone. The Qwen4 graph declares 160 prefetch operations on rank zero. The upstream prefetch cannot chain. Restoring the local one brought single-client step time back to 11.20 ms in both runs, inside the baseline range of 11.13–11.33 ms. Throughput was 341.1/341.2 versus 343.1/342.2 tokens/s. Median cold first-token time was 1.258/1.250 versus 1.273/1.274 s. Eight-client throughput was 490/455 versus 401/411 tokens/s with different draft acceptance.

In the `gate-runs` comparison B restores row 38 alone. Glimmer took 64 steps for one client across all starts. B delivered 141.3 tokens/s in both runs against 141.7/141.3 in A. Eight-client throughput was 323/341 versus 330/321 tokens/s. The 9–16 row BF16 band stayed upstream throughout this comparison.

In the `both-runs` comparison B restores rows 38 and 46 and uses upstream IQR on the 27B draft. The solo runs accepted 156 tokens over 95 steps each, against 159 and 155 over 97 steps. End-to-end throughput was 113.6/114.0 against 112.7/113.9 tokens/s. B used slightly more time per step (23.72/23.64 vs 23.41/23.17 ms) and two fewer steps. The graph required 66,576,384 scratch bytes instead of 133,120,000 and cache capacity grew from 930,752 to 931,504 tokens.

Eight clients reached 464/325 vs 453/484 tokens/s. The second B run took 180 steps against 90–96 for the others, accepting 1,368 of 2,383 proposed tokens. The original library also had a 176-step run in the IQR comparison. These data do not establish a stable eight-client rate.

The eight-client rate counts all generated tokens until the last request finishes. In `both-runs` B2, seven requests finished by 4.60 s and the eighth at 6.30 s. The same pattern occurred with the original library in `iqr` A2 (4.65 and 6.24 s). A single request continued alone in each case. All four layouts produced the same fixed greedy text between arms. The rank-zero graphs showed no new missing device operations.

### Final NemoChonk check

In `mx-runs` B uses the final build. The only registration changes from the 27B `both-runs` library were rows 0, 7 and 9, each restored exactly to its original declaration. All 5,803 gfx1100 device functions matched between these builds, with none added or removed (SHA-256 prefixes `a2e879f94fa6` and `ee73a1ff2fb2`).

| Measure | Original A1 / A2 | Final B1 / B2 |
| --- | --- | --- |
| Cold 8K median time to first token (s) | 2.067 / 2.149 | 2.125 / 2.129 |
| One client (ms/step) | 14.415 / 14.470 | 14.389 / 14.700 |
| One client (tokens/s) | 250.12 / 245.73 | 247.10 / 245.28 |
| Eight clients (tokens/s) | 623.56 / 621.38 | 635.53 / 602.23 |

The two orders disagree at eight clients. These runs establish no consistent throughput change and cannot isolate any one of the three rows. Both versions held 2,674,912 cache tokens and used 25,165,824 bytes of rank-zero scratch.

## INT8 test layout accuracy

Rows 58 and 59 were originally kept for accuracy. In the [paired INT8 reference checks](../2026-12-23-glm11-m0-int8/README.md), worst error for prefill was 0.0024 locally and 0.0025 upstream over 25 cases. For decode up to eight rows it was 0.0026 and 0.0027 over 12 cases. For wider decode the upstream prefill row gave 0.0028 against 0.0030 locally over 12 cases. No upstream check failed. These error measurements predate the current timing screen. They apply to the INT8 test layout. Production Glimmer uses packed 16/8.
