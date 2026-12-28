---
id: MRC10
order: 6
plan: run-measurement-records
state: pending
created-at: '2026-12-05T05:12:11.238145+00:00'
breadth: ''
skill: intermediate
created-by: agent
work: S
priority: P1
---

# Radiance parity compares like with like; explain the local-build vs release cold TTFT offset

## Description

**Later.** Set aside on 19 December 2026. Resume when two builds of the same source are reported as a regression. Open, but nobody works on it now.

Parity compares a candidate against the installed release. The release is built elsewhere; a candidate is a local build. On 2026-12-05 a local build of the tag bc-radiance-2041.20.0, with the same source slice id as the installed release, read 0.53% slower on cold time to first token in an alternating A C A C session (10.022/10.026 s release, 10.071/10.082 s local) and compare flagged it as a regression although no code differed. The harness gate is therefore not able to separate a code change from the build environment at this size. The cause of the offset is not known.

## Steps

- [ ] Make the like-for-like comparison the default or require it when the arms differ in build provenance (local vs release), and say so in the compare output
- [ ] Compare the two builds' toolchain, configure options and installed layout and find the source of the offset
- [ ] Revisit the cold_ttft_s tolerance: two launches give spreads as small as 0.04% while the same build moves 0.9% between sessions

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

An A A session of one build, and a release versus local-build session of one tag, recorded under docs/evidence.

## Effort & Risk



## Standards



## Acceptance Criteria

- A comparison of builds with different provenance is refused or labelled
- The local-versus-release offset is explained or bounded with a recorded measurement
- The cold TTFT gate does not fail an identical source

## Notes

2026-12-19 DEFERRED (owner approved). Resume on a false regression between identical sources.

## Change Log

- 2026-12-05T05:12:11.238145+00:00 (created-by): Created by agent
- 2026-12-05T05:12:22.237638+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T07:42:06.010555+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:34:14.469111+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:15.123143+00:00 (state-transition): State: deferred → pending
- 2026-12-28T11:53:47.734349+00:00 (updated-by): Updated: order=6, priority='P1'
