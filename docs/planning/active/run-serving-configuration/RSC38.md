---
id: RSC38
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-21T11:01:44.067970+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
priority: P1
work: L
---

# Load any config by name on one port: restart on request, with each config's own power, memory sizes and helpers

## Description

Owner asked on 2026-12-21 whether bc-serve is too custom and whether upstream functions such as autoloading can be passed through. Upstream Radiance serves several models behind one port (docs/MULTIMODEL.md: on-demand load by the request's model name, park or unload of idle models, idle TTL, groups, hot reload). bc-serve's managed start refuses a config with more than one model (engines/radiance/components/serving/bc_serving_managed_bind.cpp), a scoping choice of RSC02, not a measured rejection. The stock entry (radiance --config) is still in the engine. Related: bc-model regenerates BC_ROOT/configs/NAME.yaml from the release at every start, so a local config change is lost.

## Steps

- 1. Study of bc-serve and upstream's fleet: done 2026-12-22; the split design (helper-less models on upstream's fleet) was rejected by the owner the same day.
- 2. Proof of at most 20 minutes with today's serve and stop: 27B, Flash-Next, Glimmer, 27B, checking power, sizes and helpers each time and recording swap times.
- 3. `bc-serve front`: relay, swap state and queue, model list, failed start, idle stop; card-free tests with a fake child, then one card check of the same swaps through the port.
- 4. Later stages only if wanted: keep conversations across a swap (--prefix-cache-save), park instead of stop.

## Detailed Solution & Technical Design

Design 2, 2026-12-22 (AEDT). Restart on request. Proposed; nothing is implemented and the proof has not been run. It replaces the split design of the same day, which the owner rejected: every model must load by name with the settings of its own config. Code references are to the Radiance 2.12 bump base (upstream 45bdf760).

### What the user gets

One port that stays up. A request names a config; if another one is loaded, the front lets its requests finish, stops it through the normal session stop (which restores power), and starts the named config with the same managed start as today, reusing its stored plan. Power profile, memory sizes, helpers and cards are whatever that config says: there is no second launch kind and no hand-written value. One config is loaded at a time.

### Where the front lives

A new `bc-serve front` command. It holds the public port, starts `bc-serve serve CONFIG` as a child (the config keeps its own loopback port, so its stored plan is reused), asks the existing control socket for its state and stop, and relays bytes.

| Part | Lines, estimated |
|---|---|
| Listener, request head and body, relay in both directions | 250 |
| Swap state (idle, loading, loaded, draining, stopping), queue, limits | 200 |
| Model list, errors, keepalive while waiting, idle stop | 100 |
| Command line | 50 |
| Card-free tests with a fake child | 300 |

Upstream's `server/front.h` (453 header and 1,987 source lines) routes to model servers inside one engine process. It cannot restart a process or own helpers, so using it would still need the same relay, plus engine changes. It is not used. Its behaviour is copied where it applies: waiting requests, a stream kept open with comments, 503 with Retry-After.

### Names

- A request names a config (`qwen27b-tp3-q8`, `flashnext-4gpu-bf16i8`). `/v1/models` lists every shipped or local config whose model file exists under the model root, with its state.
- A model key (`qwen27b`, `flashnext`) also works when one config has it, or when the command line states which config it means (`--default qwen27b=qwen27b-tp3-q8`). Ten shipped files share `flashnext`, so the front does not guess: it answers 404 and lists them.
- The front rewrites the request's `model` to the key the engine knows.

### Behaviour

| Case | Rule |
|---|---|
| Request for another config while one is generating | Running responses finish first. Later requests for the loaded config queue behind the waiting one, so a busy client cannot hold the swap off for ever |
| Request arriving during a swap | It waits, at most `--swap-wait` (600 s), then 503 with Retry-After. Running generations are never cut by this limit |
| Streaming | Relayed as received. A stream waiting for a swap gets an SSE comment at intervals; a failure then arrives as an error event |
| Cancel | Closing the client connection closes the connection to the engine, which cancels. A waiting request whose client leaves is dropped from the queue |
| Failed start (exit 96, 97 or 98) | Every waiting request gets 503 with the session's reason. Nothing stays loaded; the next request tries again |
| Loaded model dies | Same as a failed start; the next request starts it again |
| Idle stop | `--idle-stop DURATION`, off by default |
| Front stops | It stops its child first, through the normal session stop |

### Lease

The front knows no lease tool. An optional command prefix runs each child (`--hold 'agent-lease acquire gpu --ttl 12h --purpose front --'`), as `bc-model` does today, so the lease is held exactly while a model is loaded or loading and ends when the child exits. If the prefix command refuses, its message (which names the holder) is returned in the 503. Without the option nothing changes for a machine that has no lease system.

### Conversations

A swap stops the engine, so the conversations in its host KV tier are lost and the next request reprocesses its prompt. Upstream has no disk tier for the prefix cache at this base (`--prefix-cache-dir` was removed), but it has `--prefix-cache-save FILE`: written on a graceful stop, loaded at the next start if model, build and KV layout match, then deleted. It needs a `.rad` model and a host tier, both true for the shipped configs. To check before relying on it: that the managed start accepts the key, that the session's 60 s stop grace covers writing a tier of up to about 33 GiB, and how much it adds to a swap. It is a second stage.

### What a swap costs

Load times from recent Gate E logs: 27B 15 s, Glimmer 16 s, Qwen4 89 s, Flash-Next 134 s. A swap also has the old model's drain and stop (card release wait, power restore) and the new start's checks: YAML inspection about 0.2 s, engine identity 0 to 3 s, plan replay about 0.6 s and helper start about 1 s, from stored session records. A config started for the first time also measures (about 4 to 10 s recorded for the dense configs). The stop side has no recorded figure; the proof records it.

What would shorten it: model files already in the page cache; the stored plan (already used). Later: parking the 27B and Glimmer in host RAM instead of stopping, only if power settings and helpers can follow a park.

### What it does not do

Two models loaded at once; a swap faster than a load; configs on different cards side by side. `bc-model` keeps working and gains no second launch kind; the front can replace its start path later.

### Proof, one card window of at most 20 minutes (not run)

It uses today's `bc-serve serve` and `stop` only, so it can run before any front code, and measures what a swap would cost: 27B, Flash-Next with helpers, Glimmer, 27B again, each config once before by `explain` so nothing is surprising. For each: time from stop to a first token, the session record's phase times, power settings read back against the config's profile (and stock after the stop), the plan's host pool and host KV sizes against that config's earlier start, the helper processes present and gone after the stop, and one short answer. Go: all four start with their own settings, every stop leaves cards released and power restored. No-go: any of those fails.

The front itself is then tested card-free with a fake child (queue, limits, streaming, cancel, failed start, idle stop), followed by one short card check of the same four swaps through the port.

### Decision for the owner

Build it in this form, with conversations lost at a swap in the first stage? Recommendation: yes.

## Code Samples & Guidance



## Files



## Validation

Each inventory row cites code. Step 3 records measured switch time and speed per model against the single-model start. Implementation slices pass Gate E.

## Effort & Risk



## Standards



## Acceptance Criteria

Owner requirement (2026-12-21): autoload covers every served model, including Flash-Next with its remote-MoE helper processes (Qwen 27B, Qwen4, Muse Glimmer, Flash-Next, and models added later, from configuration with no model names in code). A request naming a configured model loads it without a manual stop and start; its helpers start and stop with it; single-model speed does not regress; power settings are applied per model and restored; duplicated bc-serve code is removed; a local config change survives a restart.

## Notes

Proposed, not decided: the approach is chosen after the study in step 1 and 2. Existing constraints: budgets derived from the runtime, one bc process at a time documented and not enforced, no legacy readers or aliases, GPU leasing is platform-only and bc-serve must not depend on it.

2026-12-21 (AEDT) cache sizing on installed 2.110.3.0, each config started once at max-model-len 1048576, not load-tested (tokens of cache / longest session). The second size of each raises gpu-headroom-mib by 40% of the limiting rank's measured pool. Qwen 27B bf16_i8: 930,656 / 930,656 and 535,008 / 535,008. Flash-Next bf16_i8: 941,224 / 941,224 and 529,872. Flash-Next i8: 1,283,784 / 1,048,576 and 836,032. Qwen4 i8: 3,131,764 and 1,859,552 (session 1,048,576); Qwen4 bf16_i8 refused: the qwen4exp_fp8 plugin does not serve that packed cache. Glimmer i8: 2,363,200 and 1,383,488 (session 1,048,576). These configs are local, outside releases: the launcher regenerates its config from the release at each start, so they are served directly.

## Change Log

- 2026-12-21T11:01:44.067970+00:00 (created-by): Created by bigcherry-1
- 2026-12-21T11:02:06.193816+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-21T11:02:43.485262+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-21T12:39:23.982201+00:00 (updated-by): Updated: section:notes
- 2026-12-22T06:27:17.764167+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-22T08:27:22.064536+00:00 (updated-by): Updated: section:title, section:steps
