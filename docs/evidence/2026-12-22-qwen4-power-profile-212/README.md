# Qwen4 IQ8R on two 7900 XTX: stock against efficient power, Radiance 2.12 (PWR20)

22 December 2026 (AEDT). `qwen4-tp2-xtx-iq8r`, final 2.12 build 319c31c1c, one server start per arm in the order stock,
efficient, efficient, stock; no GPU fault lines. Efficient is the host's profile (`sclk_max_mhz` 2500,
`vddgfx_offset_mv` -125 on gfx1100). [driver.py.txt](driver.py.txt) is the load driver and arm writer; each arm's rows
are in the `.steps.jsonl` files. Temperature 0, six 256-token prompts for one stream and four of them together.

| Mean over both arms of a kind | Stock | Efficient | Efficient against stock |
| --- | ---: | ---: | ---: |
| One stream, ms a decode step | 11.47 | 12.45 | +8.5% |
| One stream, tok/s | 212 | 195 | -8% |
| Four streams, tok/s | 486 | 447 | -8% |
| Prefill 40k tokens, tok/s | 5750 | 5350 | -7% |
| Prefill 123k tokens, tok/s | 5606 | 5236 | -7% |
| Four boards, W, one stream | 536 | 346 | -35% |
| Four boards, W, prefill | 587 | 373 | -36% |
| Four boards, W, four streams (2 to 4 samples a window) | about 600 | about 380 | -37% |

- Watts are `amd-smi` socket power summed over all four cards, sampled about twice a second; the two cards the layout
  does not use draw about 22 W of it.
- From these means, one stream costs about 2.5 J a token at stock and 1.8 J efficient.
- The two arms of each kind repeat within about 1%, except one stock four-stream window (509 tok/s in fewer steps,
  against 476 to 483).
- The four-stream watts rest on very few samples; treat them as indicative.

Which profile the shipped Qwen4 configs use is the user's choice; nothing is changed here. The earlier record
([20 December](../2026-12-20-qwen4-power-profile/)) found 9% on one stream and 7% on four.
