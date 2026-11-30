---
id: RSC21
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-29T07:14:52.223655+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P0
---

# Prod growing session on TP3 27B q8 (20k to 512k in 2k turns): tune and optimise KV reuse and turn latency

## Description

Owner 2026-11-29: the production setup is the max-context three-card Qwen3.8-27B q8 (read as qwen27b-tp3-long-q8). Scenario: one conversation that starts at 20k tokens and grows about 2k a turn up to 512k (about 246 turns). Owner: "We should work on that scenario and tune and optimise kv reuse and performance". Known: a single 515k request completed with fp8 KV (RSC17 evidence; first token 510 s); bf16_i8 at 524288 is untested; positions past 262144 are outside the model's training context; the prefix cache is on (prefix-resume nearest, checkpoint-interval 4096), the host KV tier is off; a short-config warm shared-prefix pass on 2030.11.1 recorded no cache hit (cause not examined; a shared head under a different tail, not a growing conversation).

## Steps

1. Baseline with the upstream scripts/agentreplay.py (v2.3.0), no new harness: one conversation, system 20000, turns of 2000, context just under 524288 minus the reply, no subagents; native copy of qwen27b-tp3-long-q8 with max-model-len 524288 at stock power. Per turn: prompt tokens, cached tokens, tokens computed, first-token time, decode; keep the server's prefix-cache counters. Stop early and diagnose if turns re-prefill the whole history.
2. Explain each turn's recomputed span (checkpoint position, drafter window refill, previous reply, any miss).
3. Tune one setting at a time against the baseline, mirrored where timing decides: checkpoint-interval, checkpoint-draft-window, prefill-tail-snapshot, checkpoint-slots and policy, and the host KV tier sized from the host's measured memory (no literal budget).
4. Contention and breakage: other requests competing for the shared cache, with and without the host tier; a changed or trimmed earlier message (the owner's client format once known); a pause between turns.
5. Profile what a recomputed token costs at 100k, 256k and near 512k; propose engine changes only from that profile.
6. Recall check at 256k and 512k with facts placed early, middle and late. A practical check, not a quality qualification.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

The growing conversation reaches the limit; per-turn cached and computed tokens and first-token time are recorded for the baseline and every kept change; a kept change has same-day mirrored pairs, no reproducible slowdown elsewhere (cold long prompt, decode, concurrent requests) and unchanged exactness or a measured quality check.

## Effort & Risk



## Standards



## Acceptance Criteria

Every ordinary turn of the scenario reuses its history (no unexplained full re-prefill); kept tuning shows a measured reduction in turn wait or in work recomputed; the behaviour under contention is measured and written in plain words for the operator; the recall check is recorded; a 524288 config ships only if the owner accepts the results.

## Notes

- 2026-11-29 baseline and idle expiry (`docs/evidence/2026-11-29-rsc21-growing-session-baseline`): 22K → 520K in 164
  turns with no full re-prefill and 98.7% cached; recomputed per turn stays flat (median 2.9K: new text, the whole
  previous reply, a small resume shortfall) while the cost of a recomputed token triples. `prefix-cache-ttl` expiry
  removes a paused conversation's reuse (shown at 60 s); 0 keeps it over the same pause, and competing prompts still
  evict it. Every turn appended more than a drafter window, so `checkpoint-draft-window` can only matter for smaller
  turns; its A/B uses those and skips the 2K shape.
- 2026-11-29 client format on `/v1/messages` (`docs/evidence/2026-11-29-rsc21-client-format`, a Claude-style client,
  not a capture): `preserve_thinking` unset behaves as true, so no change is needed; false removes earlier reasoning and
  loses more at each new user message. Turns appending under about 2K tokens recompute about 2K-5K because of the
  drafter window refill: the case for `checkpoint-draft-window`.
- 2026-11-29 `checkpoint-draft-window` A/B/B/A on 200-1000 token turns to 100K
  (`docs/evidence/2026-11-29-rsc21-draft-window`): recomputed per turn 2.6K -> 0.86K, first token median 1.36 -> 0.58 s,
  no refills; costs 5 MiB more pinned host memory per slot and rank. Exactness or quality with the flag, longer contexts
  and the shipped config are still open.
- 2026-11-29 exactness and continuity (`docs/evidence/2026-11-29-rsc21-resume-exactness`): resumed greedy replies differ
  from cold about as often without `checkpoint-draft-window` as with it (nearest: 10 and 11 of 24); cold is identical
  with and without it; at 277K both matched at two points. `prefix-resume: exact` did not give resumed = cold either,
  also with speculation off. The reply's ids repeat at the start of the next render except where the thinking budget
  forced the end of thinking.
- 2026-11-29 draft window at long context (`docs/evidence/2026-11-29-rsc21-draft-window-long`): small turns at 262-327K,
  median first token 2.95 -> 1.42 s; cold prompts and lone decode unchanged; eight sessions finish in about half the time.
- 2026-11-30 recall (`docs/evidence/2026-11-30-rsc21-recall`): 102/102 exact answers at 32K, 256K and 505K (two seeds),
  facts early, middle and late. Retrieval of stated notes only, not a quality qualification.
- 2026-11-29 host KV tier (`docs/evidence/2026-11-29-rsc21-host-tier-off`): on this config the engine turns the tier off
  at startup (on this mixed-GPU rig the tier asks for its copy kernels without naming a rank, so none is selected; the limit
  `rad0016` records), so the contention run with a tier was not possible.

- 2026-11-29 owner requirement: the conversation may sit idle, possibly overnight, before the next turn. A `prefix-cache-ttl` of 0 is a candidate, not yet adopted; a real overnight pause is untested.
- 2026-11-29 saving the end of a reply (parked, source reading and estimate only, nothing built): the next turn recomputes the whole previous reply (baseline note above). The saved model state trails the reply by its last token, which was never fed to the model. The simple form (save at completion) helps only when the reply ends on a 64-token chunk boundary, about 1 in 64 if lengths are evenly spread, and an earlier boundary cannot be saved after the fact; it is not recommended. A fuller form would need its own finalization step. Estimated best-case saving after a 4,000-token reply at 256K-512K is about 3-6 s, under 1 s after a 512-token reply. Revisit if captured client sessions show long replies causing noticeable delay.

- 2026-11-30 host tier with rad0076 on cards (`docs/evidence/2026-11-30-rsc21-tier-restore`): tier stays on on the mixed-GPU config; real restores, no transfer failures, first reply after each restore identical to the VRAM-resumed one (later turns not claimed; no block checksum, verify cannot reach the engine through bc-serve). A host tier smaller than the VRAM pool kept nothing in the test. One tier-on run beside a decoding request hung the GPUs under efficient power; production with efficient and tier off, and the lane build with the tier on at stock, each ran clean once. Cause open. The on/off impact comparison was not obtained; rad0076 stays experimental.

- 2026-11-30 closing 2.3 (owner: a clean bump without added features; order approved by the lead). Operator write-up of contention, expiry and eviction added to docs/reference/engines/radiance/RUNBOOK.md. Still needed on 2.3: a real Claude Code session against a test server (isolated config directory, dummy local key) and an overnight pause with expiry off (needs the owner's timing). Deferred, not needed for the bump: the per-token cost profile (step 5), the host tier and contention with it (rad0076 stays experimental; hang cause open), and further tuning. No 524288 config and no checkpoint-draft-window change ships without the owner accepting the results.

- 2026-11-30 owner direction (relayed by the lead): no 8 h overnight test; simulate resuming with short timers and a small context. This replaces the overnight-pause requirement above and in the 2026-11-30 closing note. Done (docs/evidence/2026-11-30-rsc21-short-resume, stock power, one request at a time, no hang): (A) installed 2030.12.4, prefix-cache-ttl 30: reused after 10 s, recomputed in full after 60 s; ttl 0: reused after 90 s. (B) a 57K-token conversation pushed out of the VRAM pool (about 114K tokens) by two ~95K prompts: installed release recomputes it in full (24.8 s against 1.8 s from VRAM; the tier is off, the engine says only that group 1 has no device gather/scatter, without naming a card); rad0076 lane build (experimental, not accepted): returned with the full cached count and equal reply ids, the session list showed it in host memory only, but stall.restores and moved.promoted stayed 0, so this is not a demonstrated restore. A 10-prompt run with the host tier full returned cached 0 although a restore was counted. (C) real Claude Code 2.1.332 client, isolated config, dummy key, seven continued calls on the installed release: 0% then 48-93% cached, still reused after a 90 s pause, no errors; the client's default effort high is refused by the model's chat template (400), medium used. Remaining for RSC21 and not needed for the bump: per-token cost profile, tier on/off impact, further tuning; no 524288 or draft-window change ships.

- 2026-11-30 correction to the note above: the rad0076 lane build DID restore the 57K conversation from host memory. The session list lags the engine by up to several seconds, so counters read right after the reply still showed 0; read 5 s later they showed restores 1, promoted 3,544 blocks, conversation back in VRAM, reply ids equal to the VRAM-resumed ones (docs/evidence/2026-11-30-rsc21-short-resume, provenance-sessions.json). Return took 2.3 s against 24.8 s recomputed on the installed release (tier off), same schedule. Counters must be read after a settle time until the lag is explained (RSC26). Still unproven: byte-level equality of restored data, behaviour under mixed load, and the earlier hang.

- 2026-11-30 owner direction (relayed by the lead): any Claude Code test against the local model uses a 256K context (CLAUDE_CODE_MAX_CONTEXT_TOKENS) and a very high thinking budget or effort; the HTTP 400 at the client's default effort is a server defect to fix, not a setting to avoid. Cause (the lead, checked on cards with the installed release): Qwen3.8's chat template accepts reasoning_effort xhigh (default), medium and low only, and Claude Code sends high; the engine's reasoning-effort-map key (FROM=TO) maps it, and the shipped configs carry high=xhigh,max=xhigh (queued fix). The first client session (docs/evidence/2026-11-30-rsc21-short-resume, section C) therefore ran at effort medium and with the default context; it is to be redone at 256K and the highest effort against a config with the map, with budgets large enough that the model's thinking does not use the whole reply (Qwen thinks until the budget ends unless enable_thinking is false). Not done yet.

- 2026-11-30 13:33-13:37 AEDT redo of the Claude Code session on installed 2031.0.0, default (efficient) power applied, a scratch config with reasoning-effort-map high=xhigh,max=xhigh, client at --effort max, CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144, MAX_THINKING_TOKENS=100000, output 64000: the request was accepted (no 400) and the first turn streamed about 4,800 events in 3.6 minutes without a reply, then was stopped by hand (the user asked for a shorter check; max-effort turns think for minutes). So acceptance at the highest effort through the real client is confirmed; a finished multi-turn session at that effort was not run, and cache reuse across turns is as measured in the first session. A full-length turn can be run later if wanted: one turn, short prompt, a turn limit.

- 2026-11-30 closed for 2.3 (lead; owner asked to finish the outstanding 2.3 work quickly). Done: growing session to 520K with every turn reusing its history, draft-window and expiry findings, recall, operator notes, short-timer resume, real Claude Code client at max effort and 256K accepted (reasoning-effort map). Carried, not 2.3: the per-token cost profile (step 5), tuning, and the host-tier contention and on/off impact, which belong to RSC26 (RAM offload). No 524288 or draft-window config change ships without the owner accepting it. The hang seen with the tier on was the R9700 -125 mV undervolt (docs/evidence/2026-11-30-r9700-undervolt-hang), not the tier.

## Change Log

- 2026-11-29T07:14:52.223655+00:00 (created-by): Created by agent
- 2026-11-29T07:15:14.963247+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-11-29T07:15:20.002893+00:00 (state-transition): State: pending → in_progress
- 2026-11-29T13:55:16.795364+00:00 (updated-by): Updated: section:notes
- 2026-11-29T20:37:02.297007+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:21:54.709275+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:25:17.394390+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:45:56.859531+00:00 (updated-by): Updated: section:notes
- 2026-11-30T02:28:19.346223+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:00:26.261674+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:08:00.997124+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:08:09.662662+00:00 (state-transition): State: in_progress → completed
