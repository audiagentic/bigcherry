# GLM11 upstream RDNA3 comparison

The baseline is Radiance 2130.7.0 on an RX 7900 XTX. Indices refer to the original 78 registrations in libr3d-bc. The candidate has 63. Use upstream by default. Keep a local implementation if upstream lacks its operation or if the measured workload is faster overall with it. Check the combined change in serving because a different kernel can also change chaining.

## Evidence

[Coverage](coverage.md) describes the initial inventory. [The timing screen](screen.md) weights the recorded shapes by occurrences in the saved rank-zero declarations. These are potential launches. The graphs include alternatives. The older NemoChonk graph predates the changes to its cache and expert split. The [library order check](order.md) measured a slowdown on three prompt operations when libr3d preceded libgeneric_gfx11. Keep the existing order and register libr3d's own BF16 HC reader ahead of the generic library.

[Pairs](pairs.tsv) and [additional pairs](extra-pairs.tsv) record device microseconds for each kernel in both orders, with scratch in bytes. [Steps](steps.tsv) and [additional steps](extra-steps.tsv) show the corresponding sums by layout and row count. Only use a sum where matched equals total. For the additional cases, use the same operand geometry with the short steps expanded to every M from 9 to 15 and the large prompt steps to 2,048. Test-only M 4,096 does not enter the production decision.

## Choices

| Original indices | Decision and evidence |
|---|---|
| 15 | Use upstream tiled INT8 GEMM. At 2,048 rows all 193 Qwen4 occurrences and 189 NemoChonk occurrences were covered. Upstream used 8–10% less time in the sums. |
| 44 | Use upstream BF16 GEMM. The Glimmer exception at N 1,664 and K 6,656 costs 13–47 µs across a step at M 9–15. The other three layouts benefit. |
| 70, 71 | Move both IQR bands together. Upstream used about 5% less time at 2,048 rows for the 27B draft. The 4,096-row test case went the other way. |
| 37, 38 | Use upstream for 37 and for 38 below 17 rows. Small 27B calls to 37 took 2.8 µs upstream versus 3.9 µs locally. |
| 2, 26 | Keep inverse gather through M 256 and rotated quantization from M 129. Large gathers favor upstream, large rotated quantizations favor the local row. |
| 47 | Use upstream HC launch and scratch callbacks. The direct RDNA3 implementation took 57% of the old time. |
| 52, 58, 59, 60 | Retire the private INT8 attention rows on test layouts. Upstream 52 took less than half the time. 60 took 12% less. 58 and 59 were level with less scratch on 59. The packed 16/8 rows stay. |
| 17, 27, 35, 36, 43, 46 | KSR05 found no production use for the FP8 store or the gate IQ8R row. Gate FP8 did not win overall. Multi-GEMM, fused GDN and prefetch need the combined serving comparison because the isolated harness cannot replay them. |
| 0, 7, 9 | Keep the sorted MXFP4 down projection and the group-32 ReLU and activation quantizers from M 64 and 256 respectively. The fused token-order gate still calls its own fallback directly. |

## 27B draft quality

[First order](product-ab.tsv) and [reverse order](product-ba.tsv) give geometry, M, local relative error and upstream relative error against the stored product. Short-band mean error fell from 1.861e-5 to 1.754e-5 in 42 cases. Tiled mean error rose from 1.620e-5 to 2.820e-5 in 14 cases, with the peak rising from 2.77e-5 to 5.58e-5.

The four-document verifier control scored 8,240 positions. Top choices agreed throughout, mean KL was zero and both perplexities were 7.1918955. This control disabled drafting. It cannot measure the IQR changes. The declared graphs without drafting contain only group-256 products on the verifier. With drafting enabled the two XTX ranks selected 82 short and 22 tiled group-128 bands in the baseline and upstream IQR in the candidate. The R9700 kept its original rows. The number of bands differs because upstream subdivides the ranges.

## Paired serving checks

[Run data](serving.tsv) lists each start in execution order within its comparison. A uses the original library. B uses the trial library. Both run the same engine with the separate exchange libraries and the production layout. Each start warms up once, measures three cold 8,192-token prompts with the same seeds, saves a fixed greedy response and decodes 256 tokens per client from cached 512-token prompts. The two lines per start repeat the first-token times and response hash. Scratch is the rank-zero graph allocation. Draft counts come from the engine's cumulative counters around each decode. The number of concurrent steps can vary substantially, so a shorter step alone is insufficient to show higher throughput.

The initial trial (`live`) removed 15 registrations at once. For 27B, another GPU job used host CPU during A1 and B1. Discard those samples. B2 and A2 ran after that job stopped, then A1 and B1 were repeated in a second quiet window. The resulting order was B A A B.

* 27B long delivered 112.6–112.8 tokens/s on one client with A and 108.9–109.0 with B. Draft acceptance per step was 1.60–1.64 and 1.59–1.60 respectively. With eight clients B needed 97 and 180 steps, A needed 91 and 97. The text matched and cache capacity grew by 752 tokens. The single-client loss warrants separating the two IQR bands.
* Qwen4's median cold first-token time per start fell from 1.283 s to 1.259–1.264 s. One client fell from 341–342 to 321 tokens/s with 192 of 198 draft tokens accepted on every start. Check the loss of chained prefetch first.
* Glimmer kept 2,428,464 tokens and the same greedy output. With one client it accepted 199 of 441 draft tokens in both baseline starts and 191 of 469 in both trials. Step time rose slightly from 28.22–28.26 to 28.33–28.41 ms. Completing the request took 68 steps instead of 64. At eight clients the throughput ranges overlap. The rank-zero graph selects row 44 at M 9–16 and changes the gated quantizer at M 1–16 in all 52 layers.

### Separating the changes

In the `iqr` comparison B keeps both local IQR rows while changing the other rows as in the initial trial. The 27B cache returned to 930,752 tokens and scratch to 133,120,000 bytes. Single-client speed stayed below the baseline at 107.3–107.8 versus 112.7 tokens/s. Keeping these two rows alone did not fix the slowdown.
