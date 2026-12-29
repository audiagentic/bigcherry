---
id: RUM82
order: 4
plan: patching-radiance-upstream
state: pending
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

1. [ ] **Glimmer:** compare the prompt step's kernel times and gaps of both builds in one trace each.
2. [ ] **NemoChonk:** one kernel trace of each build with one client, on all three cards. It separates longer kernels from longer gaps and shows the two parts that the row replay did not time. The 27B's slowdown on this bump was a gap, not a kernel.
3. [ ] Test the suspect that each trace points to, one change at a time. Time single rows only for what the trace names, and confirm a candidate in a paired single-client run before changing dispatch.
4. [ ] Repeat the MXFP4 expert rows from 32 rows without the power limit before calling them a loss.
5. [ ] Fix what repeats, or record why it stays.

## Detailed Solution & Technical Design

Two suspects from the source, neither tested:

- **Chained exchange only up to 64 rows.** 2.14.0 runs several exchange launches in their chained form only for 64 rows or fewer. 2.13 had no such limit, so prompt steps lost it. The 27B also exchanges between three cards and lost nothing, which speaks against this alone.
- **The combined gate kernel.** 2.14.0 gives Glimmer one combined kernel for the attention gate and its quantisation. Our two-part prompt step now issues it once for each part. The 27B's prompt step does not have this path.

Start with the trace: it separates longer kernels from longer gaps.

**What the row replay says about NemoChonk** (RX 7900 XTX, 2130.9.0 against 2.14.0, 84 matched rows):

| Rows | 1 to 8 rows | From 32 rows |
|---|---|---|
| MXFP4 expert multiply, 4,096 entries | -1.5 % to -0.2 % | +2.0 % to +3.4 % |
| MXFP4 expert multiply, 768 entries | -0.8 % to -0.6 % | -0.2 % to +2.7 % |
| Fused expert multiply with activation | -1.2 % to +1.5 % | -1.2 % to +2.4 % |

The medians of the GDP, activation quantisation and router rows are within 0.5 %. Several of the runs from 32 rows were limited by power, and one client does not reach 32 rows; eight clients and the mixed load showed no loss. So the timed rows do not explain the one-client loss. Not timed: the fused top-10 router, and every row on the R9700.

## Code Samples & Guidance

The limit is in `kernelcommon/rad_ar_entry.h` (`M <= 64` and `mm <= 64` beside `chain`). The prompt step is in rad0128's `pipeline.h`.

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

- NemoChonk's one-client decode is level with 2130.9.0, or the remaining loss is recorded with its reason

## Notes

Accepted in the comparison gate as `glimmer15-tp3-iq8r-bf16i8/long-prompt=RUM82`, by decision of the lead. No card time before 2.14.0 is released.

NemoChonk's one-client decode loss (+0.7 % on easy prompts, +1.5 % on real prompts) was accepted for the 2.14.0 release by the owner on 29 December 2026, relayed by bigcherry-1.

## Change Log

- 2026-12-29T10:13:32.658488+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T10:44:05.249474+00:00 (updated-by): Updated: order=4
- 2026-12-29T11:09:22.146371+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-29T11:28:47.507013+00:00 (updated-by): Updated: section:steps
- 2026-12-29T14:04:41.487850+00:00 (updated-by): Updated: section:title, section:steps
- 2026-12-29T14:04:41.591952+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria, section:notes
