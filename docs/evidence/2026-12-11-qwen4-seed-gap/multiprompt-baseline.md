# Managed Qwen4 whole-helper baseline over eight prompts (2026-12-11)

Workload `decode-multiprompt-1stream@1` (eight fixed prompts, seeds 11-18, calibrated 450 tokens, 256 new tokens, one stream
each, pure-decode engine counters per prompt). Run rows `4c894b00b0324b40` and `565c23920604488f` (two launches of the same
arm, recorded with `--no-record`, so they are not in the run store).

Arm: Qwen4-35B-A3B IQ8R DFlash2 depth 3, two gfx1100 ranks and one gfx1201 head helper, expert split 128,128, helper budget
1024 MiB, small rows 16, prequeue auto, `max-model-len` 65536, stock power profile (`power_state_changed_during_run: false`),
`powersave` CPU governor. Heat: the derived heat of store key
`e22bbd3fc76ded3e-split128_128-streambench-w256-s1-8-t256` (measured by `measure_heat.py`; see derived-heat.md). Build: a
lane build of main plus the plan-mismatch retry fix (#2640).

**Baseline: median decode step 13.50 ms/step** (launch 1 13.499, launch 2 13.503), 2.785 tokens/step median, 206.7 engine tok/s
median over the eight prompts.

| seed | prompt tokens | ms/step | tokens/step | acceptance | decode steps |
|---:|---:|---:|---:|---:|---:|
| 11 | 446 | 13.58 | 2.758 | 58.6% | 91 |
| 12 | 460 | 13.55 | 2.761 | 58.7% | 92 |
| 13 | 443 | 13.64 | 2.977 | 65.9% | 85 |
| 14 | 450 | 13.48 | 2.886 | 62.9% | 88 |
| 15 | 460 | 13.48 | 2.886 | 62.9% | 88 |
| 16 | 457 | 13.52 | 2.800 | 60.0% | 90 |
| 17 | 461 | 13.42 | 2.769 | 59.0% | 91 |
| 18 | 459 | 13.44 | 2.674 | 55.8% | 95 |

(launch 1; launch 2 differs by at most 0.03 ms/step per prompt, and not at all in tokens/step.)

Reading:
- Step cost is steady across prompts (13.42-13.64 ms, 1.6% spread) while tokens per step moves 2.67-2.98 (11%) with the
  prompt, which is why builds are compared on ms/step.
- This eight-prompt median is 2.3% above the 2026-12-08 screen's 13.20 ms/step; that screen was one prompt, so it neither
  confirms nor contradicts a gap of this size. Future builds are compared against 13.50 ms/step, same arm and heat key.
- Tokens per step here (2.67-2.98) brackets the screen's 2.64: its prompt was not unusually good, the other 459-token
  prompt in the earlier seed-gap runs was not unusually bad. Engine tok/s from this workload is therefore not comparable with
  the 200.229 figure; use ms/step.
