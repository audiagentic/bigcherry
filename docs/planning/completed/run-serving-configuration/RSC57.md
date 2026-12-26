---
id: RSC57
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-24T18:04:35.971036+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P0
work: S
---

# Helper: a prompt request must not wait on the armed small lanes (hang with four lanes)

## Description

On 25 December flashnext-4gpu with helper row sizes 4, 8, 16 and 32 hung at the first request in one of two starts. The engine card made no progress for 60 s and the engine exited. The cause is not proven. This item holds what the logs show, the likely cause, a small fix and the test.

**What the logs show** (task folder glm-limits/tune, lanes4-b)

| Fact | Meaning |
|---|---|
| The first request has 393 tokens, so its layers use the large lane. No small lane had served anything | It is not a small request in the wrong lane |
| Helpers 0 and 1 (XTX) each finished 3 large requests, helper 2 (RX 6900 XT) 2. The combine finished 3 steps | All work the helpers had taken on was complete |
| The engine waits in `mailbox_add_rows`. A small fill in another queue of the same card does not start either | The card is full of waiting rows of the first 256. The first chunk's result has not been seen |
| Both XTX helpers stopped from inside the small lanes' serving loop | The burst was still open. The helpers were not asleep |
| No helper logged a stalled wait of the engine's own device layer | The large lane's thread was not waiting in that layer |

**Two explanations remain**

- **A, likely:** the engine had sent request 4 and the large lane's thread did not take it, because it was still busy after request 3. After every large request the thread copies 2 KB of counters with a plain `hipMemcpy` (`moe_remote_gpu.h`, `collect_lane_timing`). That copy does not use the lane's own queue. It goes through the HIP runtime, which may need a hardware queue of its own. With four small lanes armed, four queues hold a kernel that waits without end. If the copy shares a pipe with them or finds no free queue, it can wait as long as they do. At shutdown the waits are released, the copy ends, and the log shows 3 complete requests, as seen.
- **B, less likely:** request 3 was complete but the engine card did not see it. That code is the same with one lane and has run in many starts without this fault.

A would also explain two older findings: large requests start about 250 us late while small lanes are armed (RSC54), and one client gets slower with each armed lane.

The other start with four lanes finished its run, but its RX 6900 XT helper logged a wait of 10 s without progress while all four lanes were armed.

**What it reaches.** Every layout with helpers makes this copy, today with one armed lane, and no hang is known there. Lists of two or four lanes stay out of production until this item is closed.

## Steps

1. Diagnosis on the next hang: a helper reports a large request it has not taken for 2 s, with the stage its thread is in.
2. Fix: no runtime copy between two large requests.
3. Repeated starts with four lanes, then with 4 and 32.
4. If the fault is gone, repeat the timing of RSC56 section 15.

## Detailed Solution & Technical Design

**The fix.** The counters are already copied on the lane's own queue into `d_counts`. Let that copy go to pinned host memory in place of card memory. The lane is drained before the thread reads it, so the later `hipMemcpy` is not needed. The report at the end stays the same. The copy is 2 KB and part of a request that takes milliseconds.

**Other runtime copies while lanes are armed.** List every plain `hipMemcpy` and `hipMemset` of the helper that can run between the first burst and shutdown. Known: the counters above, the small lanes' sampled counters (every 64th request, same function), and `lane_stats` at the end. Tables and expert moves use their own path and must be checked. Each either moves to a lane's queue or runs only when no lane is armed.

**The report.** Each large lane thread keeps one word: waiting, preparing, launched, combining, draining, collecting. A thread that is awake anyway (a small lane's) compares the engine's request number with the last one taken. If they differ for more than 2 s it logs once: lane, both numbers, stage, burst word, and for helper 0 the combine numbers. No cost on the request path beyond one store for each stage.

This separates A from B: in A the engine's number is ahead and the stage is collecting; in B both numbers are equal.

**If it is B.** The next step is the wait in `mailbox_add_rows`: one block reads the host word and passes it on in card memory, while the other blocks fill the card. Not touched before the report says so.

**Limits for lanes.** Until step 3 passes, no list with more than one small lane in a shipped layout.

**What can be saved from a hang.** Stacks of another process cannot be taken on the test machine, so the report must be enough by itself: the stage word names the step the thread is in, and entering `collect_lane_timing` is its own stage. The test runner now saves the shared memory segment. It already tells A from B without any new code: for the large lane, `request_sequence` ahead of `done_sequence` means the helper never answered the request (A); equal numbers mean that the engine card missed a finished result (B). The report is still needed to show where the helper's thread waits.

**Correction, 25 December, after traced runs.** The description says that explanation A would also explain the slowdown of one client and the late start of large requests. The runs do not support that. With one and with two armed lanes a request of more than 32 rows starts equally late (453 and 444 us median on helper 0, upper bounds). One client loses its time in the small lane's own kernels (RSC56 section 15). A remains the likely cause of the hang, since nothing here tested four lanes, but it has lost this support. Validation step 4 can therefore not confirm A by itself; the stall report or a saved memory segment must.

## Code Samples & Guidance

```text
# enqueue_native, after the expert work (today: into card memory)
copy counts -> w.h_counts (pinned host), on w.stream
# collect_lane_timing, after sync_lane
read w.h_counts                      # no hipMemcpy

# large lane thread: stage = X before each step
# small lane thread, in its idle spin, at most every 100 ms
asked = lane[large].request_sequence
if asked is after taken[large] for 2 s and not reported:
    log lane, asked, taken, stage, burst, combine request/done
```

## Files

engines/radiance/components/moe-remote/moe_remote_gpu.h (collect_lane_timing, enqueue_native), worker_lanes.h

## Validation

Without cards: a test that no plain runtime copy is reachable from the large lane's loop; the report fires once when a request is not taken, and not in normal use.

On cards, flashnext-4gpu:

1. Today's build plus the report only, four lanes: start and send one 393-token request, up to 10 starts. At one hang in two starts this shows the fault almost surely, and the report says A or B.
2. With the fix: 20 starts with four lanes without a hang. If the true rate were one in five, 20 clean starts would happen by chance in about 1 % of cases.
3. 5 starts with 4 and 32.
4. The start delay of large requests from the helper trace, with and without the fix, with one lane armed. If A is right it falls from about 250 us.
5. Replies of one client equal to today's; prompt and decode no slower.

## Effort & Risk

Small. The fix changes where 2 KB of counters go. If explanation A is wrong, the hang stays and the report shows where to look next.

## Standards



## Acceptance Criteria

The cause is shown by the report, not assumed. 20 starts with more than one small lane run without a hang: 12 with four lanes (done) and at least 8 with two, 4 and 32, on merged code. Changed on 26 December from 20 with four lanes, agreed with the lead: two lanes are the most that would ship, and four are the harder case already passed 12 times. No layout ships with more than one small lane before that.

## Notes

Found by bigcherry-4 on 25 December. Source: engine and helper logs of lanes4-a and lanes4-b, code of the release on 2.13.0. Related: RSC54 (late start), RSC56 section 15 (lanes) and P5, which needs the large lanes to answer without delay. The runs with four lanes otherwise read as well as one lane of 32 rows at 4 and 8 clients.

2026-12-25. The cause differs from the first text: on the RX 6900 XT an idle queue of a helper lane can stall; the fix reloads it. Head dea766db5 has the approval of both reviewers. One remaining step: finish the card series (long idle, rounds, 12 starts, decode at 1/4/8, forced net), then merge; bigcherry-2.

**Card results, 25 December (bigcherry-2).** Explanation A is wrong: the counter copy was built (commit `449fb8f6b`) and taken out again, because both forms of the hang occurred with it. The large-lane form is the first launch of a kernel loading its module while the small lanes wait; the helper now loads its own code first (`rad0137_helper_code_preload`, experiment `helper-preload`): 1 large-lane hang in 19 starts with it (a queue that stopped launching), 6 in 10 without. The small-lane form is a queue that stops launching after its first park; a queue reload by the driver frees it (one start). Four small lanes still hang. The stall report (`lane_stall.h`) stays.

2026-12-26, card results on `05e233a1f` (bigcherry-2), the reload build on `flashnext-4gpu` with four small lanes.
12 starts: every first request answered, the slowest in 0.48 s, no net on a first request. Decode A/B against the same
source without the reload patch: that build stalled and its engine exited in both runs, the reload build never stalled.
With the preventive reloads left out (start reload kept, net on) against normal, A B B A, six net-free rounds a load:
8 clients 45.23 and 45.31 ms/step (+0.2 %), 4 clients 30.13 and 30.46 (+1.1 %), drafts per step 20.65/20.68 and
10.81/11.18. The large-lane reload and net are precautions, tested without cards only; the small-lane net is shown on a
card (49 and 10 stops freed, no failed request). Unknown: why a queue stops, and what ends an untreated stall after about
30 s. Not covered: a burst sequence that wraps to 0, and a card on which every reload fails (the net then has no time
limit).

2026-12-26, the shipped profile (`small_lanes` empty, one small lane), `flashnext-4gpu`, the reload build against stock
main, A B B A, six rounds a load, none dropped: 1 client 19.25 and 19.26 ms/step (+0.06 %), 4 clients 50.28 and 49.79
(-0.98 %), 8 clients 64.86 and 65.33 (+0.72 %); drafts per step 3.00/3.00, 10.53/10.50, 21.15/21.53. Four starts
answered the first request in 0.78 s, and after two idle waits of 60 s in 0.50 and 0.48 s. No stall, no net; only the
small lane and the large lane reload. The hang was seen with four small lanes, which no shipped layout uses; what this
gives production is the preventive reload and the net.

2026-12-26, merged (#3767). Second review (bigcherry-4) left five notes, none blocking:

- the net fires once a request: a reload that returns 0 without the front starting is not tried again, and the engine's
  60 s limit ends it;
- the waited net may reload a healthy queue that is behind a packet of more than 2 to 4 s;
- the slowest release measured never decays;
- under contention for compute units a reload per request is possible;
- `rad_code_preload` takes its device ordinal unchecked.

2026-12-26, fault in the merged watch (codex's review of #3767): each small lane's thread read the clock before the
watch's lock, so an older time could arrive second, wrap the unsigned age and report a stall at once, using up the one
real report. Also the second look before a waited reload could come from another thread at
once. The helper's threads now look through one gate (one at a time, 100 ms apart, the time read inside), and the watch
drops a look older than the last one.

2026-12-26, closing. The fix is merged (#3767, #3807). The reports show the cause as far as it is known: a queue of the RX 6900 XT stops launching; why it stops is not known and is not pursued here. 12 of the 20 required starts are done, with four small lanes. The 12 fresh starts of RSC56 with two lanes (4 and 32) on merged code are the ones left; they count here because two lanes are what a layout would use. If all 12 answer, this item closes.

2026-12-26, last card step (bigcherry-4): 12 fresh starts of a flashnext-4gpu copy with small-lanes [4, 32] on a build of main a37e21b64. Every first request and both second requests after 60 s idle were answered (slowest 0.37 s), all three helpers prepared lanes 4 and 32, no fault and no stall. Acceptance is met: 12 starts with four lanes and 12 with two. Closed. No shipped layout states small-lanes.

## Change Log

- 2026-12-24T18:04:35.971036+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T18:05:15.788368+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T18:05:54.298375+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-24T18:36:16.543335+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T10:19:11.580954+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.787619+00:00 (state-transition): State: pending → in_progress
- 2026-12-26T12:27:14.823285+00:00 (updated-by): Updated: section:notes
- 2026-12-26T12:27:14.916270+00:00 (state-transition): State: in_progress → completed
