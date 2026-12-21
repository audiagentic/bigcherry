# Nano TP3 diagnostic A then B

Leased XTX/XTX/R9700, IQ8R head, original E2M1/E8M0 experts, group-32 E4M3
activations, BF16 KV, exact host wire, 262144 context, four slots, 2048 chunk,
no drafting or helper. Both arms use GDP 10/10/4, shared 1536/1536/1024 and
204/204/104 routed experts. A assigns dense rows 6144/6144/0 and B 4864/4864/2560.
Each fresh engine answered the arithmetic check with 4 before the same
`nck02_control.py` workload. Each client generated 256 tokens. TTFT is measured
at 8190 and 32766 uncached input tokens, one requested output token.

| XTX grouped kernel | Arm | Single tok/s | ms/step | Four total tok/s | ms/step | 8K s | 32K s |
|---|---|---:|---:|---:|---:|---:|---:|
| libr3d | A | 20.45 | 48.552 | 33.27 | 119.210 | 3.629 | 14.710 |
| libr3d | B | 20.44 | 48.558 | 32.62 | 121.608 | 3.644 | 14.745 |
| gfx11 grouped port | A | 59.50 | 16.493 | 143.47 | 26.326 | 4.119 | 16.739 |
| gfx11 grouped port | B | 59.67 | 16.443 | 142.80 | 26.464 | 4.145 | 16.819 |

The initial A decode profile attributed 7197 ms down and 1661 ms up to the
first XTX in 13121 ms. R9700 collectives accounted for 86.4% of decode and
89.9% of prefill (B prefill 89.8%). With the grouped port the first XTX spent
1170 ms down and 1331 ms fused up in 5040 ms. R9700 collectives fell to 64.3%.
Profiling adds overhead. Collective time includes waiting for peers.

The scratch runtime used the nck07-profile-02 engine, repaired vocabulary
spans and separately linked plugin objects. The new unit was compiled with
an explicit -O0 override. Retest optimized code before changing prefill dispatch.
A CPU build was active. One pass cannot resolve the small difference between
dense splits. The longer prefill and absence of parity evidence preclude promotion.
The model reported 631072 (A) and 635056 (B) tokens of capacity. Rank 0 reports
only its own cache bytes. Neither value proves a 1M fill.

Local manual log set `nck-profile` includes A2, B2, pA, pB, ppA, ppB,
fastA, fastB, fastP and fast11.run. The XTX plugin SHA-256 values were
`b68feb9374cb2c4100a4e4b7ef47456d5999cc3aa518f0ac069f52313cd4e3c2` and
`5a72cc790d0f2235f1d6fcd00720daa85241881a477c45f8d1c6eb8c19ae649e`.
Repeat with the [managed trial](../../guides/RADIANCE_EXTENSIONS.md), same-head
quality gates, placement sweeps, ABBA and real cold retrieval before choosing.
