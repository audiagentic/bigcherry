# ENG09: efficient-power performance baseline of the 2.3 build

Plan item ENG09. The efficient power profile is the base from here on (owner direction, 2026-11-30), so later
regressions are to be judged efficient against efficient. Release bc-radiance-2030.12.0 (upstream Radiance v2.3.0), as
installed. Measured 2026-11-30 06:06 to 06:39 AEDT, one gpu lease per run. Binary hashes, per-launch values and power
readbacks are in `summary.json`. The stock baseline of 2030.5.0 (`../2026-11-29-eng09-2.3-baseline/`) stays as history.

## Power as read from the cards

Each efficient start applied the profile and each stop restored the cards (read from sysfs before, while serving and
after; both Flash-Next power receipts record `restored`).

| Card | before and after | efficient, while serving |
|---|---|---|
| XTX 1 | sclk max 2935 MHz, vddgfx 0 mV, cap 303 W | 2700 MHz, -125 mV, 303 W |
| XTX 2 | sclk max 3010 MHz, vddgfx 0 mV, cap 303 W | 2700 MHz, -125 mV, 303 W |
| R9700 | sclk offset 0 MHz, vddgfx 0 mV, cap 300 W | -300 MHz, -125 mV, 210 W |
| 6900 XT (no efficient rule) | sclk max 2569 MHz, vddgfx 0 mV, cap 303 W | unchanged |

The stock arm's cards read the "before" values while serving. Power draw in watts was not recorded.

An applying start needs qualification receipts in its work root and `BC_WORK_ROOT` equal to `--work-root`. A first 27B
attempt without `BC_WORK_ROOT` set was refused before any write.

## Qwen3.8-27B, TP3 on XTX + XTX + R9700: efficient against stock on one build

This pair isolates the power profile: same release, config (`qwen27b-tp3-long-q8`, bf16_i8 KV) and workload as ENG09's
27B measurements, an arm copy differing only in port and power profile. **One launch per profile** (efficient first),
three seeds per point; values are medians over seeds.

| Prompt tokens | efficient TTFT | stock TTFT | difference |
|---|---|---|---|
| 516 | 258 ms | 253 ms | +2.1% |
| 2,024 | 799 ms | 799 ms | 0.0% |
| 8,129 | 3.18 s | 3.27 s | -2.6% |
| 32,460 | 13.24 s | 13.63 s | -2.9% |
| 255,743 | 152.3 s | 156.2 s | -2.5% |

| Streams | efficient ms/step | stock ms/step | difference | efficient tokens/s | stock tokens/s |
|---|---|---|---|---|---|
| 1 | 20.44 | 20.25 | +0.9% | 133.5 | 135.2 |
| 2 | 21.88 | 21.69 | +0.8% | 223.4 | 232.5 |
| 4 | 25.57 | 25.41 | +0.6% | 331.0 | 328.4 |
| 8 | 36.29 | 36.73 | -1.2% | 413.3 | 412.4 |
| 1, at 255,743 tokens | 35.96 | 35.62 | +1.0% | | |

Draft acceptance differs between the arms on some seeds (2 streams most), so tokens/s moves more than ms/step. At this
resolution the efficient profile shows no cost on the 27B layout beyond about 1% in decode step time. ENG09's earlier
27B figures used an fp8 KV cache on 2030.5.0 and are not compared here.

## Flash-Next, four cards: interim, live placement off

`tools/lab/radiance/flashnext-parity.sh measure`, two launches, `x-bigcherry.power.profile=efficient`.

**Superseded for Flash-Next by `../2026-11-30-eng09-2.3-efficient-parity/` (placement on, baseline file).**
**This is not the final efficient reference.** Live expert placement was off. The start reports
`live policy calibration skipped: no calibration record for key=...`. The calibration key includes the power profile's
name and the only complete record was measured under stock, so making efficient the default left flashnext-4gpu
without a matching record (the stored 2026-11-19 key is reproduced from its inputs, and changing only `power_profile`
to `efficient` gives the key the start asked for). Separately, no shipped caller passes a calibration store to a start
(RHP16); this run passed one. It records the state an efficient start is in until the key is fixed. No parity baseline
file is added for it: the per-launch values and the two run-record hashes are in `summary.json`, and the gating baseline
is to be taken once placement is on.

The right-hand column is the stock history. It differs in power profile, release (2030.5.0) **and** live placement (on),
so the differences are not a power cost and no cause is assigned to them here.

| Metric | efficient, placement off, 2030.12.0 | stock history, placement on, 2030.5.0 |
|---|---|---|
| decode, 1 stream, ms/step | 24.84 | 24.48 |
| decode, 6 streams, ms/step | 49.18 | 47.44 |
| decode, 8 sessions (cold), ms/step | 28.77 | 28.64 |
| decode, long context (seed 8), ms/step | 27.77 | 26.42 |
| cold prefill TTFT (27K tokens), s | 9.87 | 8.33 |
| 8-session TTFT (13.6K each), s | 26.83 | 21.88 |
| document prefill (44K), tokens/s | 3,710 | 3,675 |
| long-context prefill (256K), tokens/s, seeds 7 / 8 | 2,498 / 2,488 | 2,974 / 3,113 |
| draft acceptance, 1 / 6 streams | 0.56 / 0.66 | 0.63 / 0.64 |

A same-build, placement-off stock run would be needed to state a Flash-Next power cost; it has not been run.
