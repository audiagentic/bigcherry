# A heat derived by `measure_heat.py` (2026-12-11)

Same workload and build as the seed-gap README (459 in / 512 out, seed 7, stock power, prequeue auto, two requests).
The heat is the one `tools/lab/radiance/qwen4-multigpu/measure_heat.py` stored for this model, split 128,128 and the
calibration set `streambench-w256-s1-8-t256` (eight fixed stream_bench prompts, 256 words, 256 new tokens): key
`<model-identity>-split128_128-streambench-w256-s1-8-t256`, 131,072 bytes, 1.09 million counts.

| Heat | engine tok/s | decode steps | tokens/step | acceptance | ms/step |
|---|---:|---:|---:|---:|---:|
| derived (this tool) | 183.0 | 208 | 2.442 | 48.1% | 13.34 |
| rhp26 live histogram | 191.1 | 194 | 2.629 | 54.3% | 13.75 |
| rum38 hot-first | 164.9 | 209 | 2.440 | 48.0% | 14.79 |
| 2026-12-08 screen | 200.2 | 193 | 2.6425 | 54.75% | 13.20 |

Reading: the steps do not follow how good a heat is. Each owner map changes the numerics, so the greedy text for this one
prompt diverges and the drafter's acceptance with it (48% to 55%); one prompt cannot rank maps, and the 193-step case was a
favourable trajectory. The derived heat has the lowest step cost of the three we can reproduce (13.34 ms, 1.1% above the
screen's 13.20), so the step-cost gap is closed by the owner map too, not by the engine. A rate comparison between seeds
needs several prompts, which `workload measure` does not yet offer for the whole-helper arm.
