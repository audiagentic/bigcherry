---
id: RSC65
order: 25
plan: run-serving-configuration
state: pending
created-at: '2026-12-27T15:11:14.567281+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
work: S
priority: P1
---

# NemoChonk three-card start can hang on its first step (seen once, Gate E 2130.6.0)

## Description

The owner set this aside on 28 December 2026 and brought it back the same day. It stays open until a recurrence is diagnosed.

Gate E of bc-radiance 2130.6.0 (27 December 2026) hung on `nemochonk-tp3-xtx`: the engine was ready, the first request (6 prompt
tokens) produced nothing for 90 s and the start canary aborted it. The other five layouts passed. 2130.5.0 passed Gate E, but it served an
older NemoChonk layout and cannot serve this one (`bf16_i8`), so it is not known whether the hang is new. Cause unknown.

## Steps

Nothing is planned unless it recurs.

1. [ ] On a recurrence: keep the run folder, record `rocm-smi --showuse` (which cards still compute) and all thread stacks
   (`gdb -p PID -batch -ex 'thread apply all bt'`) during the 90 s before the canary aborts, then start it the same number of times on
   the previous release.

## Detailed Solution & Technical Design

What the failed start logged. The step thread waited on a futex; two threads waited in `kfd_wait_on_events`. Its stack, as
`radiance+offset` of the released binary (image base 0x200000, stripped):

`libc+0x9a5ac, libc+0x8f228, libc+0x8f84c, libc+0x91d18, radiance+0x84670b, radiance+0x11cbdeb, radiance+0x11cd3cd, libstdc++ +0xe1224`

No local build has the same code section, so two frames were matched by instruction shape against an unstripped build of the same source
(48 instructions, one match each): `0x84670b` is `rad::RankBarrier::arrive_and_wait()`, `0x11cbdeb` is `rad::Engine::step_loop()`. One rank
waits at the step barrier for another. `0x11cd3cd` did not match.

Retries on the released 2130.6.0, main's layout, fresh work root each: 7 starts with the three cards leased and 4 under the `gpu` lease, all
answered; then the whole Gate E again, which passed. So 1 failure in 13 starts of this layout on this release, and one Gate E fixed-window repeat.

## Code Samples & Guidance



## Files

- `<work-root>/gate-e.HUwe2T/out-nemochonk-tp3-xtx/` (the failed run; keep)
- `<work-root>/gate-e-2130.6.0-nemochonk/` (retries and the address matcher `resolve.py`)

## Validation

A recurrence is explained and fixed, or the item is closed after many later Gate E passes.

## Effort & Risk



## Standards



## Acceptance Criteria

The cause is identified with a fix, or the owner closes the item.

## Notes

2026-12-28: log review. One rank did not reach the step barrier; the stall report lists only the waiting thread and threads inside driver calls, so the log cannot name that rank or what it waited on. An aborted tp 1 development run has the same stack shape, so the signature is not specific to NemoChonk or to three cards. Cause still unknown. Added experiment `stall-ranks` (rad0148): a stall report now lists every rank thread with its stack and each card's busy figure; card-free test in util_test. Not in the release set until validated.

## Change Log

- 2026-12-27T15:11:14.567281+00:00 (created-by): Created by bigcherry-2
- 2026-12-28T00:26:05.975648+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.797272+00:00 (state-transition): State: deferred → pending
- 2026-12-28T11:53:47.634318+00:00 (updated-by): Updated: order=5, priority='P1'
- 2026-12-28T12:27:37.923424+00:00 (updated-by): Updated: section:notes
- 2026-12-28T12:28:15.506790+00:00 (updated-by): Updated: section:description
- 2026-12-28T23:40:36.699801+00:00 (updated-by): Updated: order=13
- 2026-12-29T10:24:22.089013+00:00 (updated-by): Updated: order=15
