# Slice draft: a derived tail budget for helper layouts with a tail group

Status: draft for the consolidated Radiance plan (trunk, handoff and prefill programme). Not yet a plan item. Written
2026-12-16 from a measured curve and a read of the serving resolver; nothing in this document was run by its author.

## Why

On the shipped four-card Flash-Next layout (engine card, two head helpers, one slower tail helper) the tail card was the
slowest helper in 81% of prefill layer-chunks and 73% of decode layers. Shrinking what it owns moves its experts to the
engine's pinned host pool, which the host link carries easily (stager traffic measured at 0.2 to 0.4 GB/s against about
7 GB/s).

Measured curve (same release, a fresh plan per arm, cold 27K prompt twice, single-stream decode, eight streams):

| tail owns | experts / GiB | cold 27K TTFT | decode step (1 stream) | 8 streams |
|---|---|---|---|---|
| 100% (today) | 4,941 / 11.66 | 9.25, 9.11 s | 24.0 ms | 214-218 tok/s |
| 75% | 3,704 / 8.74 | 8.38, 8.61 s | 23.55 ms | 221 |
| 50% | 2,470 / 5.83 | 7.67, 7.64 s | 23.26 ms | 228 |
| 25% | 1,235 / 2.92 | 7.17, 7.10 s | 23.19 ms | 242 |
| 10% | 494 / 1.17 | 7.10, 7.04 s | 22.98 ms | 240 |
| no tail card (two-XTX layout) | - | 8.04, 7.93 s | - | - |

The knee is near 25%: TTFT -23%, decode step -3.4%, eight streams +11%. Below it the gain is flat. Tokens per step
differ between plans (2.70 to 3.41), so only ms/step is comparable for decode.

## The rule

The tail card's budget is the largest set of experts for which its predicted per-layer helper time does not exceed the
slowest head helper's, at the routes the plan measures. A helper's time per layer-chunk is a fixed cost plus a cost per
route (prefill fit: tail 1.70 ms + 1.91 µs per route; XTX 0.56 ms + 0.24 µs per route). Equalising at the window's
routes gives a ceiling near a quarter of today's tail routes, and the measured knee agrees.

- An explicit `budget-mib` on the tail group stays and overrides the rule (for experiments).
- With no `budget-mib` the budget is derived, as it already is from card size and worker footprint (serving.cpp, the
  budget-derived path; resources.cpp). The shipped yaml carries no literal.
- Inputs are calibration records (serving manifest v2, S8): per card architecture, the fixed cost and the per-route
  cost of a layer-chunk, with `source: seed|cache` and evidence. They are scoped to model, helper build, architecture and
  inventory and not to the owner map, which is the rule's output. A committed seed for the Flash-Next four-card layout
  cites this curve as its evidence. A missing record keeps today's full budget and says so in provenance.
- Expert route rates per expert come from the heat histogram, because the hot-first file is a ranking without counts.

## Parts

(a) **Card-free.** `plan_tail` takes a byte cap from the rule; calibration keys per architecture (the matcher keys on
model, layout and objective today, so the architecture must enter the key name or the matcher); a seed record;
tests: cap applied, missing record, scope invalidation, override wins, host admission refusal reported with the pool
size.

(b) **Always-on collection.** The helper's device stamps for a request's start and end (`trace[3]`, `trace[4]`) and the
request's route and row counts are written on every request; only the stage stamps and the printing depend on
`R3_MOE_WORKER_TRACE`. A small host-side accumulator in the helper process (sum of device time and routes per row class
and layer class, reported through the existing stats path) is enough for a cache refit; no kernel change. Helper-side
work is within the engine component; it needs the lead's go before it is edited and is not yet started.

(c) **One validation window** at the derived budget: text-hash identity against the shipped baseline, ms/step at one
and eight streams, cold 27K TTFT, plus the Qwen4 and 27B layouts that have a tail group (each from its own records).
Decode with the draft depth fixed, since acceptance moves with the plan.

## Risks

- **Host memory.** The engine's pinned host pool absorbs every unowned expert. Measured pool on one engine card: 5.85 GiB
  today, 8.77 GiB at 75%, 14.59 GiB at 25%, 16.34 GiB at 10% (+10.5 GiB). Resource admission multiplies the unowned
  bytes by the engine rank count (resources.cpp), so a multi-rank engine layout pays that per rank; the Qwen4 and 27B
  layouts must be checked for refusal before they get the rule. The host had about 118 GiB available of 188 when read;
  other residents (the n-gram table 47.7 GiB, checkpoint slots 7.9 GiB, the production server) set the real headroom, and
  the resolver's own admission is the authority.
- **Slab shrinks as the pool grows** (1,049 slab slots at today's plan, 575 at 10%): engine VRAM goes to the loan, so
  decode with a wide routing spread should be watched at eight streams and above.
- **Acceptance moves** with the plan (2.70 to 3.41 tokens per step); judge by ms/step and re-check the draft depth.
- **A fresh install on an unseen build** has no cache record and gets the full tail budget until a measurement lands,
  unless a seed matches.
- **Release bumps** invalidate cache records (build digests); seeds need re-evidence per bump or an exemption rule.

## Not exercised by this document

Everything above comes from the measured curve and a source read. The rule, the keys and the accumulator are not
written; the derived budget has not been run; Qwen4 and 27B layouts have not been tried with any tail budget.
