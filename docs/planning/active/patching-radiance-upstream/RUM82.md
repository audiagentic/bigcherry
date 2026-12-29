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

# Find the small Glimmer long-prompt loss of Radiance 2.14.0

## Description

On Radiance 2.14.0 Glimmer's first reply to a long prompt from cold comes 0.04 s later, about 1.6 %. The lead accepted this for the 2.14.0 release on 29 December 2026, so that the release is not held up; this item finds the cause and removes it.

| Build | Seconds to the first token |
|---|---|
| 2130.9.0 | 2.526, 2.546, 2.526, 2.531 |
| 2.14.0 | 2.577, 2.594, 2.554, 2.564 |

Every new reading is slower than every old one, so it is a real loss. Glimmer's decode speed and quality pass, and the 27B's long prompt is level (2.59 s against 2.60 s).

Also investigate NemoChonk’s single-client decode loss. Easy prompts rose from 12.04 to 12.13 ms per step and real prompts from 11.52 to 11.75 ms per step. The eight-client and mixed loads showed no repeatable loss.

## Steps

1. [ ] Compare the prompt step's kernel times and gaps of both builds in one trace each.
2. [ ] Test the suspect that the trace points to, one change at a time.
3. [ ] Fix it if the gain repeats, or record why it stays.
4. [ ] Compare the expert rows on both architectures with the previous release. Confirm any candidate cause in a paired single-client run before changing dispatch.

## Detailed Solution & Technical Design

Two suspects from the source, neither tested:

- **Chained exchange only up to 64 rows.** 2.14.0 runs several exchange launches in their chained form only for 64 rows or fewer. 2.13 had no such limit, so prompt steps lost it. The 27B also exchanges between three cards and lost nothing, which speaks against this alone.
- **The combined gate kernel.** 2.14.0 gives Glimmer one combined kernel for the attention gate and its quantisation. Our two-part prompt step now issues it once for each part. The 27B's prompt step does not have this path.

Start with the trace: it separates longer kernels from longer gaps.

## Code Samples & Guidance

The limit is in `kernelcommon/rad_ar_entry.h` (`M <= 64` and `mm <= 64` beside `chain`). The prompt step is in rad0128's `pipeline.h`.

## Files

`engines/radiance/patches/rad0128_glm10_pipelined_prefill/`, or an exchange patch if the limit is the cause.

## Validation

Three alternated pairs of the long prompt from cold, on Glimmer and on the 27B, on a quiet host. Any kernel or exchange change also needs Glimmer's quality score.

## Effort & Risk

S. The upstream limit may protect against a hang on long chains; read its reason before lifting it.

## Standards

docs/standards/ARCHITECTURE_STANDARDS.md.

## Acceptance Criteria

- The cause is named with a measurement, not only from the source
- Glimmer's long prompt is level with 2130.9.0, or the remaining loss is recorded with its reason
- No layout loses speed or quality

## Notes

Accepted in the comparison gate as `glimmer15-tp3-iq8r-bf16i8/long-prompt=RUM82`, by decision of the lead. No card time before 2.14.0 is released.

## Change Log

- 2026-12-29T10:13:32.658488+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T10:44:05.249474+00:00 (updated-by): Updated: order=4
- 2026-12-29T11:09:22.146371+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-29T11:28:47.507013+00:00 (updated-by): Updated: section:steps
