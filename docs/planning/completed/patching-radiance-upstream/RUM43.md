---
id: RUM43
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-07T23:00:12.685094+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
work: M
priority: P1
---

# Named start must replay its last good plan: the replay room VRAM check refuses on clean cards (27B tp3 q8, rank 1)

## Description

Owner rule: a named start reuses the last good plan; cheap identity; admission is the safety net. On the 27B tp3 q8 config every reuse start after the first (clean idle cards, no other process) logs "stored plan not replayable (live admission refused: replay.live.vram: rank 1 has less claimable VRAM than measured); sealing its measurement again", so the byte-for-byte replay path never applies there; the carried path works and nothing is measured twice, but every start re-seals. Evidence: docs/evidence/2026-12-08-plan-key-native-options (starts s2, s4, s5, probe p2). Facts: the check is stored_manifest.cpp check_replay_live_room: refuse when live vram_available_mib*MiB < the plan's measured per-rank free (exact, no slack). Stored free is 24340 MiB for ranks 0,1; an idle card shows 24534 MiB available, so the check passes by 194 MiB at idle. A 1 Hz sysfs poll shows all cards at 26/26/57 MiB used for 5 s before the refused start, so it is not post-stop release lag and not another process; stored cards[].free are identical across the measured and re-sealed manifests and the engine gpu order matches the cards, so rank mapping is excluded. The compared live value is therefore not what sysfs shows at that moment: facts snapshot timing, or s8_replay.cpp claimable_bytes = min(stored, live), are the suspects.

## Steps

- [x] 1. Message with numbers (PR #2413).
- [x] 2. Probe on a card window (2026-12-08): the replay check raced the previous stop's VRAM release.
- [x] 3. Fix: the stop answers only after the engine's cards released (PR #2417); card-free regression with the fake host's VRAM used full then restored between two replays (PR #2658). Slice 3 (required-allocation threshold) skipped: it would not remove the race.
- [x] 4. Card check on installed 2090.1.0, 27B tp3 q8, stock power, fresh work root: start 1 measured; start 2 right after start 1's stop logged 'stored plan reused', no 'not replayable', no 'sealing its measurement again' (2026-12-11).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Step 3 regression (PR #2658) and the step 4 card check on installed bc-radiance 2090.1.0 (two consecutive starts, the second a stored-plan replay on clean cards).

## Effort & Risk

Medium. The admission check is the safety net, so the fix must keep refusing a plan that no longer fits; the risk is loosening it.

## Standards



## Acceptance Criteria

A named start on clean cards replays its last good plan (reused, not re-sealed) on the 27B tp3 q8 config and on Qwen4; a plan that does not fit the live cards is still refused with the numbers in the message.

## Notes

Direction (GPT source reading, 2026-12-08): stored_manifest.cpp:222-233 compares live available (integer MiB, rounded down, sysfs total-used) against the stored plan's HISTORICAL measured free (bytes), so an unchanged machine can be refused by rounding or a few MiB of driver variation. The right threshold is the stored plan's REQUIRED per-rank allocation, not the historical free: reuse the existing admission calculation (v2/s10_inputs.cpp live claimable bytes and required vs claimable, per rank; the limiting rank can change), no second allocation formula, no tolerance constants. The carried path (s8_replay.cpp:194-204) already limits claimable to current availability, so both paths should share admission semantics. Confirm first with the #2413 numbers (live vs stored, e.g. 24339 vs 24340.x MiB). Regression: fake host, available room between required and historical free admits; below required refuses.



Cause named by the #2413 numbers (probe q1,q2,q3, 2026-12-08 AEDT, lane build of #2413, 3 consecutive starts over one work root, 1 Hz sysfs poll): q2 refused rank 1 with 'live 11624 MiB (total 24560, used 12936) against stored 24340'; q3 refused rank 0 'live 23688 (used 872)'. The poll shows every card at 26 MiB used from 1 s after the previous start's stop, so the replay check read the cards in the middle of the previous engine's VRAM release (used falling 24055 -> 26 within the second after 'stop'), a different rank each time. It is a race with the previous stop, not rounding and not a stale threshold. Both the exact compare (stored free) and GPT's proposed required-per-rank threshold would refuse a mid-release snapshot (11.6 GB live is below the plan's ~24 GB need); the threshold change is still correct but does not remove this race. Fix options: (a) stop returns only when the engine's cards have released (bounded wait on sysfs vram_used reaching a stable value), (b) the start's admission re-reads the facts after a bounded settle when the failing rank's used VRAM is falling, no constant slack: the stop itself is the owner of the release.



Correction: GPT's source reading (rounding / historical free vs required) was incomplete: the probe shows a race with the previous stop's VRAM release, which a required-allocation threshold would also refuse. Slice 2 = the stop owns the release (owner choice (a)); the threshold change (slice 3) stays optional. Existing mechanism to reuse: serving/helper_vram.{h,cpp} snapshot() (pre-start used bytes plus observed idle noise per BDF) and await_release() (timeout = hooks.helper_stop_timeout = timing.stop_grace, default 60 s), today used only for measuring helpers (session.cpp release_measuring_helpers); the main engine teardown (session.cpp ~1610-1680, reply_stop_clients) does not wait for the cards.



Slice 2 = PR #2417 (stop owns the release). Probe: 27B tp3 q8, 3 consecutive starts: old refused starts 2 and 3 (rank 1 live 792 and 13266 MiB vs stored 24340), new reused both; stop latency +1-2 s. Launchers: tools/lab/radiance/lab-window.sh and fn-profile.sh end a session with `bc-serve stop` (covered: they get the wait); recall2.py and archive scripts not checked individually; nothing found that kills the engine directly (no pkill, no by-name signals in the two live lab drivers). Slice 3 (threshold vs the plan's required allocation) stays optional.

## Change Log

- 2026-12-07T23:00:12.685094+00:00 (created-by): Created by bigcherry-2
- 2026-12-07T23:10:45.178970+00:00 (updated-by): Updated: section:notes
- 2026-12-07T23:30:00.856721+00:00 (updated-by): Updated: section:notes
- 2026-12-07T23:30:48.788394+00:00 (updated-by): Updated: section:notes
- 2026-12-08T00:15:51.836281+00:00 (updated-by): Updated: section:notes
- 2026-12-10T21:29:54.348685+00:00 (updated-by): Updated: section:steps, section:validation
- 2026-12-10T21:29:59.660745+00:00 (state-transition): State: pending → completed
