# Qwen4 IQ8R with helper cards: slower than the two XTX alone

23 December 2026 (AEDT). A build of radiance 2.12.0 with the serving components of that day, four cards, stock power.
Three layouts of `qwen4-35b-a3b-iq8r-df2.rad`, tensor-parallel on the two RX 7900 XTX: no helper
(`qwen4-tp2-xtx-iq8r`), an R9700 as expert helper, and an R9700 (hotter experts) plus an RX 6900 XT (coldest) as
helpers. Each was started twice in the order A B C C B A. The helpers' owner map is seeded by one heat file measured with
`tools/lab/radiance/qwen4-multigpu/measure_heat.py` (`tools/lab/radiance/heat/qwen4-tp2-iq8r.rank0.heat`), and both
helper configs state `handoff.prequeue: off` (RSC49). Decode is `stream_bench` (256-token prompt and reply); first token
is a cold prompt; the depth check asks for five keys in one prompt at 96% of the window. Raw lines:
[compare.txt](compare.txt) (262,144), [compare-open.txt](compare-open.txt) (1,048,576).

| Context a session | | No helper | R9700 | R9700 + 6900 XT |
|---|---|---:|---:|---:|
| 262,144 | decode step, 1 stream (ms) | 10.9 | 18.1 | 20.7 to 22.0 |
| 262,144 | 4 streams (tok/s) | 535 to 585 | 377 to 384 | 267 to 322 |
| 262,144 | first token, 8K / 32K prompt (s) | 1.68 / 5.5 | 2.17 / 7.2 | 2.43 / 7.9 |
| 262,144 | depth check, keys found | 5 of 5 | 5 of 5 | 5 of 5 |
| 1,048,576 | decode step, 1 stream (ms) | 10.9 to 11.3 | 20.5 | 20.6 |
| 1,048,576 | 4 streams (tok/s) | 569 to 582 | 291 to 324 | 305 to 318 |
| 1,048,576 | first token, 8K / 32K prompt (s) | 1.72 / 5.7 | 2.39 / 7.8 | 2.44 / 8.0 |
| 1,048,576 | routed experts not on a card | all on host memory | 223 of 10,240 (625 MiB a card) | none |

A helper card makes this model slower at both window lengths. Without a helper the step does not change when the experts
move to host memory: the two XTX stream the few each step routes to. What the helpers add is experts kept on cards. The
1,048,576-token starts had no depth check.
