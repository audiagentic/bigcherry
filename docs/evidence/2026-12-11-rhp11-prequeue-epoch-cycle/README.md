# RHP11: the native prequeue follows live placement epochs (ABBA, Qwen4 whole-helper)

Question: with #2662 (the prequeue's claims retarget at a placement commit), does the Qwen4 IQ8R whole-helper arm keep
its rate and its text while the helper runs a same-placement epoch cycle every 2 s of burst?

Build: installed bc-radiance-2090.2.0 engine and helpers (archive 5fe2737c, Gate E passed) with a lab `bc-serve` built from
this branch (the only difference is `--lab-experiment` accepting `{"placement":{"mode":"observe","epoch_cycle_s":2}}`).
Arm: the Qwen4 IQ8R whole-helper config (2 gfx1100 ranks, one gfx1201 helper, expert-split 128,128), the stored derived
heat of the work-root store (measure_heat.py), stock power, prequeue `auto`. Workload `decode-multiprompt-1stream`.
Slots ran A B B A (A = epoch cycle on, B = off), one start each, one gpu lease.

| slot | arm | ms/step | tokens/step | engine tok/s |
|---|---|---:|---:|---:|
| 1 | cycle on | 13.436 | 2.7846 | 207.96 |
| 2 | off | 13.431 | 2.7846 | 207.85 |
| 3 | off | 13.407 | 2.7846 | 208.12 |
| 4 | cycle on | 13.449 | 2.7846 | 207.78 |

Cycle on 13.443 ms/step against off 13.419: +0.18%, inside the 0.5% build-to-build band; tokens per step identical to four
digits (the same text on the same prompts). Both arms logged `native IQ8R prequeue on` for the helper; each cycle-on
start completed 7 epoch cycles (`placement epoch cycles completed 7 (every 2 s of burst)`) and served the whole workload
across them; the off starts completed 0.

Limits: the cycle is a same-placement no-op (no expert moves), one helper, one model; policy-driven and forced moves
still disable the prequeue (it needs a card run of its own).
