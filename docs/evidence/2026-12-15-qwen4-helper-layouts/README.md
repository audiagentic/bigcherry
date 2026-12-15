# Qwen4-35B IQ4R with remote-expert helpers: first start and first comparison (RUM38)

Release bc-radiance 2090.21.4, stock power. Qwen4-35B-A3B IQ4R-V4 with DFlash2 depth 3. Each layout ran control, helper, control.
The controls are the same engine cards with no helper. In both helper arms the helpers owned all 10,240 experts and the engine
held none, with a flat heat seed.

| layout | arm | decode 1 stream tok/s | ms/step | decode 4 streams tok/s | TTFT 8k ms | TTFT 27k ms |
|---|---|---|---|---|---|---|
| a: two gfx1100 engine | no helper (2 runs) | 228.9 / 229.0 | 10.75 / 10.76 | 595 / 604 | 1105 / 1102 | 2712 / 2708 |
| a: + gfx1201 helper | helper (1 run) | 95.1 | 26.55 | 256 | 1535 | 3730 |
| b: one gfx1201 engine | no helper (2 runs) | 154.0 / 153.7 | 16.77 / 16.79 | 413 / 416 | 726 / 719 | 1702 / 1711 |
| b: + two gfx1100 helpers | helper (1 run) | 95.9 | 25.18 | 300 | 1700 | 4045 |

Decode-path logprobs, 8 prompts, compared up to the first divergence. The two controls of each layout are identical
(KL 0, top-1 100%).

| layout | shared tokens | top-1 agreement | KL mean | KL median | KL p99 | KL max |
|---|---|---|---|---|---|---|
| a helper vs control | 508 | 98.6% | 2.5e-2 | 3.4e-6 | 0.17 | 9.2 |
| b helper vs control | 411 | 98.0% | 1.0e-2 | 8.2e-6 | 0.21 | 0.69 |

- Both helper layouts start and serve. Both are slower than no helper on every measure here.
- Output is not shown to be correct. The helper runs the other architecture's IQR rows, so bit equality is not expected, but the
  zero control floor cannot tell rounding from an error, and layout a has one large outlier (KL 9.2).
- Not measured: a split where the engine holds most experts, and per-layer handoff time.
