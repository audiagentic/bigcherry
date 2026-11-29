# ENG09: Flash-Next efficient-power parity baseline of the 2.3 build, live placement on

Plan item ENG09. This is the gating efficient reference that the interim figures in
`../2026-11-30-eng09-2.3-efficient-baseline/` said was still to be taken. It replaces their Flash-Next part.
Efficient is the base from here on (owner direction, 2026-11-30).

Baseline file: `docs/reference/engines/radiance/baselines/flashnext-4gpu-parity-2.3-efficient.json`.
Installed release bc-radiance-2030.12.3 (upstream Radiance v2.3.0). `tools/lab/radiance/flashnext-parity.sh measure`,
two launches, `x-bigcherry.power.profile=efficient`, one lease on all four cards, 2026-11-30 10:18 to 10:39 AEDT.
No build or test ran on the host from this session during the run. Command in `run.sh.txt`. Run records: launch 1
`8062362a98f1f678b867db9799a654836392c3cef2cfe02fc1af247bfb6e4e73`, launch 2
`7bb73e837b8c3463430e5ad2bc9de9f66c4b86d83f2022377127979aff755130`.

- **Live placement on** in both launches, from the stored 2026-11-19 calibration record: 8 and 10 expert moves
  committed, none aborted.
- **Power**, read from sysfs (`power.txt`): while serving, both 7900 XTX at 2700 MHz and -125 mV, the R9700 at 210 W,
  -300 MHz and -125 mV, the 6900 XT unchanged (no efficient rule). After the stop all four read their earlier values.

## Values and spread

Two launches only. The compare tool derives each gate's tolerance from them, so a tolerance can come out very tight or
very loose by chance.

| Metric | efficient, launch 1 / 2 | derived tolerance | stock history (2030.5.0) |
|---|---|---|---|
| decode, 1 stream, ms/step | 24.69 / 24.63 | 0.7% | 24.48 |
| decode, 6 streams, ms/step | 47.87 / 49.81 | 4.0% | 47.44 |
| decode, 8 sessions, ms/step | 28.26 / 29.44 | 4.1% | 28.64 |
| decode, long context (seed 8), ms/step | 26.99 / 26.86 | 6.9% | 26.42 |
| document prefill, tokens/s | 3,689 / 3,707 | 0.5% | 3,675 |
| long-context prefill, seed 7, tokens/s | 2,965 / 3,041 | 2.5% | 2,974 |
| long-context prefill, seed 8, tokens/s | 2,998 / 3,105 | 3.5% | 3,113 |
| cold first token (27K), s | **8.23 / 9.64** | 15.8% | 8.33 |
| 8-session first token, s | 22.45 / 22.20 | 1.1% | 21.88 |

**The cold first-token figure is weak:** the two launches differ by 17%, so this gate would pass a large regression.
Why launch 2 was slower was not examined.

## Against the stock history

`compare-vs-stock.txt` compares these launches with the stored stock baseline and reports FAIL on five rows (decode at
6 streams and 8 sessions, long prefill seed 8, both first-token rows). The two differ in power profile **and** release
(2030.5.0 against 2030.12.3, with different calibration inputs), and the stock tolerances also come from two launches
(0.03% on one row). **No cost is assigned to the power profile from this comparison.** The interim run's slow first
token and long prefill were with placement off; with it on, those rows are near the stock history.

## Use

From here, a Flash-Next bump or change is compared efficient against efficient with the new file. The stock file stays
as history.
