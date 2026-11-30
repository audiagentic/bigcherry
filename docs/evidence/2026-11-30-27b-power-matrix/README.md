# Power and speed of the 27B TP3 config at five power settings; efficient moves the XTX to 2500 MHz

2026-11-30. Config `qwen27b-tp3-long-q8` (two gfx1100 ranks, one gfx1201 rank, 262,144 context, bf16_i8 KV, host KV tier off),
release bc-radiance-2031.2.0 for stock and efficient and 2031.2.1 for the XTX variants (2031.2.1 changed only the power
restore code), one gpu lease per setting, each setting served from a scratch work root. Workloads are the canonical ones
(tools/bigcherry/bench/workloads.toml), each publishing a run record with the server manifest. One run per setting: differences
of a few percent are within the noise of a single run. Board watts are the driver's power1_average medians from pwr-phases;
CPU power is not included.

All settings below keep the R9700 at -300 MHz, -100 mV and 210 W (the efficient R9700 setting after
docs/evidence/2026-11-30-r9700-undervolt-hang), except stock.

| Setting | Decode watts XTX / XTX / R9700 | Decode total | Prefill total | Idle total |
|---|---|---|---|---|
| stock | 302 / 303 / 238 | 848 W | 821 W | 47 W |
| efficient (XTX 2700 MHz, -125 mV) | 228 / 224 / 183 | 640 W | 587 W | 38 W |
| efficient + XTX cap 272 W | 227 / 223 / 183 | 638 W | 608 W | 39 W |
| efficient with XTX 2500 MHz | 210 / 206 / 181 | 602 W | 545 W | 33 W |
| efficient with XTX 2000 MHz | 193 / 186 / 175 | 559 W | 502 W | 41 W |

Totals include the unused RX 6900 XT at 5 W.

| Setting | Decode 1 stream tok/s | Decode 6 streams tok/s | Prefill 44K tok/s | Cold TTFT 27K | Decode J/token | Prefill J/token |
|---|---|---|---|---|---|---|
| stock | 127 | 304 | 2,299 | 11.2 s | 7.3 | 0.33 |
| efficient (2700 MHz) | 124 | 290 | 2,316 | 11.1 s | 5.6 | 0.23 |
| + 272 W cap | 124 | 289 | 2,310 | 10.9 s | 5.6 | 0.23 |
| 2500 MHz | 122 | 304 | 2,353 | 11.2 s | 5.3 | 0.22 |
| 2000 MHz | 113 | 279 | 2,117 | 12.1 s | 5.3 | 0.22 |

Joules per token use the pwr-phases decode (1,024-token lighthouse) and prefill rates with their own phase watts.

## Reading

- efficient costs 2-4% decode speed and nothing on prefill, for about a quarter less board power.
- The XTX 272 W cap (the driver's minimum) changes nothing: under efficient the XTX draw about 225 W.
- 2500 MHz keeps the speeds of 2700 MHz within the noise and saves about another 40 W while decoding.
- 2000 MHz saves a little more power but is 7-11% slower: the energy per token is the same as 2500 MHz.

Decision (owner, 2026-11-30): efficient = XTX 2500 MHz and -125 mV; R9700 -300 MHz, -100 mV and 210 W.
Check before adoption: the ten-minute stress (decode beside back-to-back ~130K-token prefills, which stalls the old R9700 -125 mV setting after 345 s) survived 600 s on bc-radiance-2031.3.0 with the new efficient applied and restored; no longer soak was run.
