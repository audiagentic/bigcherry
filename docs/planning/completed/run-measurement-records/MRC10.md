---
id: MRC10
order: 2
plan: run-measurement-records
state: completed
created-at: '2026-12-05T05:12:11.238145+00:00'
breadth: ''
skill: intermediate
created-by: agent
work: S
priority: P1
---

# Radiance parity compares like with like; explain the local-build vs release cold TTFT offset

## Description

**Active, 29 December 2026.** The origin labels are merged (#4003). Left: one paired measurement of a release build against a local build of the same tag, and the tolerance of the cold first-token check that follows from it.

Parity compares a candidate against the installed release. The release is built elsewhere; a candidate is a local build. On 2026-12-05 a local build of the tag bc-radiance-2041.20.0, with the same source slice id as the installed release, read 0.53% slower on cold time to first token in an alternating A C A C session (10.022/10.026 s release, 10.071/10.082 s local) and compare flagged it as a regression although no code differed. The harness gate is therefore not able to separate a code change from the build environment at this size. The cause of the offset is not known.

## Steps

- [x] Label mixed and unverified build origins in parity comparisons. Require matching origins for attribution to a code change. Keep the metric verdict visible.
- [x] Compare the two builds' toolchain, configure options and installed layout and bound the offset
- [x] Revisit the cold_ttft_s tolerance: two launches give spreads as small as 0.04% while the same build moves 0.9% between sessions

## Detailed Solution & Technical Design

The 28 December source review found that the run record hashed run.json but comparison displayed only the hash. Build ID, binary digest and revision do not tell a reader whether both arms came from release bundles.

The parity harness records the verified bundle or qualification source first. Without either receipt, a CMake cache plus Ninja build file identifies a build tree. A catalog fallback alone cannot identify the measured engine's origin. The comparison reads the stored run_info blob on each side and warns for different origins, mixed cohorts or unknown origin (including older parity records). The warning applies to the whole report. It changes neither the cold TTFT tolerance nor the exit code.

[29 December matched launches](../../../evidence/2026-12-29-mrc10-build-offset/README.md) put the local build 0.053% ahead. Apply a minimum 0.9% tolerance when judging cold first-token time in parity and history. Keep stored spreads and origin warnings.

## Code Samples & Guidance



## Files

tools/lab/radiance/flashnext-parity.sh, tools/lab/radiance/flashnext_parity.py, tools/bigcherry/core/results.py and their parity and results tests.

## Validation

46 parity and results tests passed. Four clean starts at 2130.9.0 gave identical maps and capacity. All 32 measured fills were cold. GPU functions matched despite host build differences.

## Effort & Risk



## Standards



## Acceptance Criteria

- A comparison of builds with different provenance is refused or labelled
- The local-versus-release offset is explained or bounded with a recorded measurement
- The cold TTFT gate does not fail an identical source

## Notes

2026-12-19 DEFERRED (owner approved). Resume on a false regression between identical sources.

29 December. Resumed on owner request. The historical offset did not recur. Use repeated same-origin pairs for small changes.

## Change Log

- 2026-12-05T05:12:11.238145+00:00 (created-by): Created by agent
- 2026-12-05T05:12:22.237638+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T07:42:06.010555+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:34:14.469111+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:15.123143+00:00 (state-transition): State: deferred → pending
- 2026-12-28T11:53:47.734349+00:00 (updated-by): Updated: order=6, priority='P1'

## Reviews

- RV9878
- 2026-12-28T12:03:27.236503+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:files, section:validation
- 2026-12-28T23:40:35.059143+00:00 (updated-by): Updated: order=2
- 2026-12-29T01:01:57.475068+00:00 (state-transition): State: pending → in_progress
- RV9894
- 2026-12-29T01:03:57.296667+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:validation, section:notes
- 2026-12-29T01:03:57.393678+00:00 (state-transition): State: in_progress → completed
