---
id: RUM82
order: 21
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-29T10:13:32.658488+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P2
work: S
---

# Find the small Glimmer long-prompt and NemoChonk decode losses of Radiance 2.14.0

## Description

On Radiance 2.14.0 Glimmer's first reply to a long prompt from cold comes 0.04 s later, about 1.6 %. The lead accepted this for the 2.14.0 release on 29 December 2026, so that the release is not held up; this item finds the cause and removes it.

| Build | Seconds to the first token |
|---|---|
| 2130.9.0 | 2.526, 2.546, 2.526, 2.531 |
| 2.14.0 | 2.577, 2.594, 2.554, 2.564 |

Every new reading is slower than every old one, so it is a real loss. Glimmer's decode speed and quality pass, and the 27B's long prompt is level (2.59 s against 2.60 s).

Also investigate NemoChonk’s single-client decode loss. Easy prompts rose from 12.04 to 12.13 ms per step and real prompts from 11.52 to 11.75 ms per step. The eight-client and mixed loads showed no repeatable loss.

## Steps

1. [x] Compare Glimmer prompt operation times and waits on all ranks with built-in profiling.
2. [x] Compare NemoChonk single-client decode operations and waits on all ranks, including the fused router and R9700 experts.
3. [x] Replay the NemoChonk MXFP4 multiply at K=4096, N=768 on both XTXs at one-client widths with identical routes and inputs. Check clocks and power limits. Done: no slower at the widths one client uses (table below).
4. [x] Repeat Glimmer's cold comparison without profiling. If the loss recurs, compare the fused and two-operation gate on the same release with pipelining unchanged. Done 30 December: the fused gate does not explain the 45 ms ([record](../../../evidence/2026-12-30-rum82.md#glimmer-cold-prompt-without-profiling)).
5. [x] Repeat the MXFP4 expert rows from 32 rows without the power limit before calling them a loss. Dropped: eight clients and the mixed load, which use these widths, showed no loss.
6. [x] One check on the cards, 30 December: NemoChonk with one client, 2130.9.0 against 2140.2.0, three alternated pairs. Easy prompts: +0.4 % ms a step, 0.5 % fewer tok/s. Real prompts: 11.48 to 11.75 ms a step (+2.3 %), but 2.21 to 2.42 accepted tokens a step, so 6 % more tok/s.
7. [-] **Closed without this check, 30 December.** The owner dropped tests that are not worth their time. NemoChonk's replies are 6 % faster in tokens a second on real prompts, so the longer step costs the user nothing. **Not run:** the count of draft rows a step that would prove the cause. Left was the longer step on real prompts. Likely cause, not proven: more draft rows a step. The logs of these starts hold no draft counts.

   Glimmer is done; this is its record.
   - The loss (about 43 ms, 1.3 to 1.7 %) is the same with pipelined prefill off, so it is most likely in work that both forms share. Next: per-operation profile of both releases with pipelining off, A B B A.
   - Found: the R9700's windowed 16/8 attention row lost a wave slot (193 vector registers). Repair: the full barrier in that unit, which gives back about 45 ms of card time a prompt, not visible in the served time of six starts ([record](../../../evidence/2026-12-30-rum82.md#cause-a-lost-wave-slot)).
   - Open small candidate: the two-operation gate may read a cold prompt about 0.6 % faster (7 of 8 pairs; not proven). Any repeatable gain counts. No run of its own for now.
   - Open question: one Glimmer start read all three cold prompts about 9 % faster (2.27 s against 2.43 to 2.57 s in the other 15 starts) on the same build and settings; its log and set-up order show no reason. Finding what sets such a start is worth more than the gate. Every coming Glimmer start reads one cold prompt of this kind; a start near 2.27 s is kept running and read (clocks and power of all cards, link speed under load, per-operation profile if it needs no restart), beside the same readings of a normal start.

## Detailed Solution & Technical Design

The [four profiles](../../../evidence/2026-12-30-rum82.md) did not reproduce the overall losses, but profiling slows a NemoChonk step from about 12 to 20 ms and can hide them; Gate E still shows the decode loss without profiling. The combined Glimmer gate took less measured time on each rank. The 64-row chaining limit does not govern the three-rank two-shot exchange used by large prompts. The XTX expert multiply is the strongest lead on NemoChonk, though two chat responses differed, the profiler changes synchronisation, and the row replay below found the same multiply no slower at one-client widths.

**What the row replay says about NemoChonk** (RX 7900 XTX, 2130.9.0 against 2.14.0, 84 matched rows):

| Rows | 1 to 8 rows | From 32 rows |
|---|---|---|
| MXFP4 expert multiply, 4,096 entries | -1.5 % to -0.2 % | +2.0 % to +3.4 % |
| MXFP4 expert multiply, 768 entries | -0.8 % to -0.6 % | -0.2 % to +2.7 % |
| Fused expert multiply with activation | -1.2 % to +1.5 % | -1.2 % to +2.4 % |

The medians of the GDP, activation quantisation and router rows are within 0.5 %. Several of the runs from 32 rows were limited by power, and one client does not reach 32 rows; eight clients and the mixed load showed no loss. So the timed rows do not explain the one-client loss. Not timed: the fused top-10 router, and every row on the R9700.

## Code Samples & Guidance

Check Glimmer’s two-part prompt in rad0128 and the exact three-rank host exchange in `collectives_rows.cpp`. Avoid external kernel tracing on served Glimmer after the stall recorded in GLM11.

## Files

`engines/radiance/patches/rad0128_glm10_pipelined_prefill/`, or an exchange patch if the limit is the cause.

## Validation

Three alternated pairs of the long prompt from cold, on Glimmer and on the 27B, on a quiet host. Any kernel or exchange change also needs Glimmer's quality score.

NemoChonk: three alternated pairs with one client, easy and real prompts, on a quiet host.

## Effort & Risk

S. The upstream limit may protect against a hang on long chains; read its reason before lifting it.

## Standards

docs/standards/ARCHITECTURE_STANDARDS.md.

## Acceptance Criteria

- The cause is named with a measurement, not only from the source
- Glimmer's long prompt is level with 2130.9.0, or the remaining loss is recorded with its reason
- No layout loses speed or quality

- NemoChonk's one-client decode is level with 2130.9.0, or the remaining loss is recorded with its reason. At close: 2.3 % more ms a step on real prompts with 6 % more tok/s; the likely reason, more draft rows, is not proven

## Notes

Accepted in the comparison gate as `glimmer15-tp3-iq8r-bf16i8/long-prompt=RUM82`, by decision of the lead. No card time before 2.14.0 is released.

NemoChonk's one-client decode loss (+0.7 % on easy prompts, +1.5 % on real prompts) was accepted for the 2.14.0 release by the owner on 29 December 2026, relayed by bigcherry-1.

Gate E for 2140.0.0 is complete. The first four profiles used 2130.10.0 as the comparison release. Further card work awaits a new window.

## Change Log

- 2026-12-29T10:13:32.658488+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T10:44:05.249474+00:00 (updated-by): Updated: order=4
- 2026-12-29T11:09:22.146371+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-29T11:28:47.507013+00:00 (updated-by): Updated: section:steps
- 2026-12-29T14:04:41.487850+00:00 (updated-by): Updated: section:title, section:steps
- 2026-12-29T14:04:41.591952+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria, section:notes

## Reviews

- RV9899
- 2026-12-29T16:14:05.329675+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:notes
- 2026-12-30T04:55:14.425432+00:00 (state-transition): State: pending → completed
