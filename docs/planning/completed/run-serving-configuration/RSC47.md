---
id: RSC47
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-23T03:43:49.733141+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
work: M
priority: P0
---

# One session can use the model's maximum context on every shipped config

## Description

Owner requirement, 2026-12-23: every deployment config lets one session reach the model's maximum context (native, or extended where quality holds), limited only by the cache that can be allocated on that layout. The number of sessions is a matter for the client and never caps one session.

The engine can already do this. Since rad0130 (RSC42) a config without `max-model-len` serves the model's own length from the container, or what YaRN reaches, lowered only when the cache cannot hold it. Every shipped config stated a length, so none used it. The change is to stop stating it.

## Steps

1. [x] Remove `max-model-len` from the 16 shipped configs where a longer session moves no experts; state `kv-cache-tokens` on the two of them where experts and cache share a card (bigcherry-3, this item's PR).
2. [x] Card starts and depth checks from the table below, before the PR merges (bigcherry-4).
3. [x] Model pages and layout diagrams: put the measured lengths in (same PR, after step 2).
4. [ ] flashnext-r9700, after RSC45 (codex-nck13).
5. [ ] Code: `kv-cache-tokens: model` and the explain output, see below.
6. [ ] 8 sessions and the full length on every config, yarn:4 on the 27B and Flash-Next (bigcherry-4).
7. [ ] Extended length: test what static YaRN does to short prompts on the 27B and Flash-Next.

## Detailed Solution & Technical Design

### The rule: full length, 8 sessions

Owner, 2026-12-23 (second decision): "Stop shortening the sessions - just set sessions to 8 and max out context - let sessions be the max for the model including extended kv". It replaces "experts before context" of the same day. No config lowers a session to keep experts on the cards. Where the maximum moves experts, or a start is refused, the numbers are reported.

The 8 sessions share one cache, and it does not have to hold 8 full ones (owner). With experts, one full session of total cache is enough: `kv-cache-tokens` stays where it covers that, is raised where it does not, and the experts get the rest of the VRAM. The dense layouts (27B, Glimmer) state no cache size, so the cache takes all the room.

Recorded at the maximum, before the smaller score table of RSC48:

| Config | Experts on the cards, before and at the maximum |
|---|---|
| qwen4-tp2-xtx-iq8r | 15.34 to 11.86 GiB a card |
| qwen4-r9700-iq4r | 15.21 to 13.83 GiB |
| flashnext-tp2xtx, flashnext-tp2xtx-r9700 | do not all fit even before |
| qwen4-tp2-xtx-iq4r, nemochonk-tp3-xtx | all stay |

bigcherry-4 changes the configs. The table that follows is the first plan and predates 8 sessions.

### Per config

Native limits are from the containers: Qwen3.8-27B and Flash-Next 262,144; Qwen4, Glimmer and NemoChonk 1,048,576. Cache tokens are from recorded starts; those marked * were taken at another length or step size and must be read again.

| Config | Stated before | One session now | Cache, all sessions | KV |
|---|---:|---:|---:|---|
| qwen27b-tp3-q8 | 8,192 | 262,144 | 925,440 * | bf16_i8 |
| qwen27b-tp3-q8-capacity | 262,144 | 262,144 | 940,672 | bf16_i8 |
| qwen27b-tp3-long-q8 (yarn:4) | 819,200 | about 910,000, the cache | 910,416 * | bf16_i8 |
| qwen27b-tp3-long-q8-bf16 | 262,144 | 262,144 | about 624,000 | bf16 |
| qwen27b-2xtx | 8,192 | 262,144 | about 360,000 * | bf16_i8 |
| flashnext-4gpu and the five flashnext-2xtx layouts | 262,144 | 262,144 | 1,414,044 (4gpu) | i8 |
| flashnext-4gpu-bf16i8 | 262,144 | 262,144 | 974,784 | bf16_i8 |
| flashnext-tp2xtx | 131,072 | 262,144 | 1,048,576, stated | i8 |
| flashnext-tp2xtx-r9700 | 65,536 | 262,144 | 393,216, stated | i8 |
| glimmer15-tp2-xtx-iq8r | 262,144 | 1,048,576 | 1,567,472 | bf16_i8 |
| glimmer15-tp3-iq8r | 262,144 | 1,048,576 | 3,697,904 | i8 |
| nemochonk-tp3-xtx | 262,144 | 1,048,576 | 1,048,576, stated | bf16 |
| qwen4-r9700-iq4r | 393,216 | 1,048,576 | 1,048,576, stated | i8 |
| qwen4-tp2-xtx-iq4r | 65,536 | 1,048,576 | 1,048,576, stated | i8 |
| qwen4-tp2-xtx-iq8r | 262,144 | 1,048,576 | 1,048,576, stated | i8 |

**Cannot reach it yet**

- flashnext-r9700 stays at 8,192 x 1. One card holds everything, a full session needs about 3.8 GiB of cache taken from resident experts, and its first start is still refused for lack of host pool (RSC45). Its 64-token prompt step also makes a 262,144-token prompt impractical. Do it after RSC45.
- qwen27b-tp3-long-q8 reaches about 910,000 of the 1,048,576 that yarn:4 covers. The cache is the limit.

### Why kv-cache-tokens on six configs

Without a stated size the engine aims for sessions x maximum length. On layouts where experts can live in host memory the cache then takes their place. Recorded on qwen4-tp2-xtx-iq8r at 1,048,576 x 4: 17.2 GiB of cache a card, no guaranteed room for experts, and every prefill step copying experts over the link. (Idle cache is lent back to the experts, so decode suffers less.)

`kv-cache-tokens` holds the cache where it was or at one full session, whichever is larger:

| Config | Cache before | Now |
|---|---:|---:|
| nemochonk-tp3-xtx | 1,048,656 | the same |
| qwen4-r9700-iq4r | 1,058,172 | the same, within a block |
| flashnext-tp2xtx, -r9700 | 1,048,696; 393,216 planned | the same |
| qwen4-tp2-xtx-iq8r | 751,316 in the last recorded start, 1,048,712 on 2090.26 | 1,048,576: up to 300,000 tokens or 1.6 GiB a card more, taken from experts |
| qwen4-tp2-xtx-iq4r | 262,280 (1.7 GiB) | 1,048,576 (about 6 GiB). Decode was level at 11.5 GiB of cache (2026-12-14) |

This is a choice of cache size, not a limit on the model. A number in the file is still a number to maintain; step 5 removes it.

### What changes on dense models

The 27B configs that stated 8,192 planned a small cache (110,528 tokens on three cards, 49,152 on two) and left the rest of the VRAM empty. They now use it. With `host-kv-mib: auto` the host tier follows (1.5 x the cache, bounded by host room), and more checkpoint slots are pinned, bounded by an eighth of host memory. So the first start takes longer. qwen27b-tp3-q8-capacity already runs this way.

### Step 5, code

Deriving a shorter length from the room beside the experts was planned here and is dropped (owner's second decision). The smaller score table is RSC48.

1. `kv-cache-tokens: model`: the cache holds one session of the resolved length. Engine option in rad0130: accept the word, resolve it after the length is known, then treat it as the number.

        if (cfg.kv_cache_tokens_word == "model")
            cfg.kv_cache_tokens = floor_tokens(cfg.ctx_wanted, trained, 0)   # context_limit.h

   A stated `max-model-len` with it means that length. Replace the 1,048,576 of qwen4-tp2-xtx-iq4r and nemochonk-tp3-xtx.
2. `bc-serve explain` prints 262,144 for a config without a length, a placeholder used until the measuring start. Print the container's own length, or "decided at start".
3. RSC42's known limit now matters for shipped configs: a stored derived length is not lowered when a changed expert ranking later refits a smaller cache. On start, compare the stored length with the refitted cache and measure again when it is larger. Until then only flashnext-tp2xtx-r9700 comes near it, and its stated cache prevents it.

### Step 7, extension

The owner has decided that the 27B and Flash-Next serve the extended length. Static YaRN changes every prompt, short ones too, so its cost there has to be measured and reported. qwen27b-tp3-long-q8 keeps it: planted keys were found at 737,175 tokens. Not tested on any model: its effect on short prompts. Test: the usual paired KLD on short text, yarn:4 against none, 27B and Flash-Next. Report the result to the owner; if it is outside the accepted limits, the owner decides whether yarn:4 stays the default.

## Code Samples & Guidance



## Files

- engines/radiance/configs/*.yaml, configs/README.md
- engines/radiance/components/serving/native_variant_contract_test.cpp (kv-cache-tokens as a declared difference)
- docs/reference/engines/radiance/models/ (README table, model pages, configs/, images/)
- step 5: engines/radiance/patches/rad0130_context_defaults/patch.py, engines/radiance/components/serving/{context_limit.h,main.cpp,session.cpp} and tests

## Validation

Done without cards: `bc-serve explain` of 2120.6.4 accepts all 21 files.

On cards, one start per layout. Record `context limit`, `kv capacity`, the VRAM split and start time, then:

1. `/v1/models` reports the length in the table, and the canary answers.
2. One cold prompt at 95% of the served length with keys planted at 5, 25, 50, 75 and 95%, reply limit 4,096. Tool: tools/lab/radiance/recall.py. Pass: all five.
3. Speed at the usual short prompts against main: decode at 1 and 4 sessions, 8K and 32K first token. Needed for qwen4-tp2-xtx-iq8r, qwen4-tp2-xtx-iq4r and qwen27b-tp3-q8, whose cache grows. The others keep their cache.

Order: qwen4-tp2-xtx-iq8r first, as it has the most to lose, then qwen4-tp2-xtx-iq4r, qwen27b-tp3-q8, qwen27b-2xtx, nemochonk-tp3-xtx, qwen4-r9700-iq4r, both glimmer layouts, flashnext-tp2xtx, flashnext-tp2xtx-r9700, qwen27b-tp3-long-q8. The seven Flash-Next layouts with the R9700 engine already served 262,144: a start of flashnext-4gpu is enough.

Stop rules: a config that is refused, or slower beyond the spread of repeats, is taken out of the PR and noted here. Do not lower the length to make it pass.

## Effort & Risk

- Raising the limit does not make a model accurate at that depth. The recall check shows facts are found, not that reasoning holds.
- A 1,048,576-token prompt takes minutes: NemoChonk needs about 98 s for 250,000 tokens.
- One session can now fill the whole cache, so others wait while it runs. That follows from the requirement.
- Stored plans of the changed configs are measured again at their first start.

## Standards



## Acceptance Criteria

- No shipped config states `max-model-len`, except where this item names the reason.
- Where the maximum length moves experts off the cards, the amount and the speed cost are recorded.
- On each layout one session is served up to the model's maximum or the allocatable cache, and the depth prompt finds all planted keys.
- No layout is slower at short prompts beyond the spread of repeats, or the cost is stated and accepted by the owner.
- The model pages state the measured lengths.

## Notes

2026-12-23 (AEDT): all twelve card starts passed on provisional 2.12.1 at the maximum, each with five of five keys (docs/evidence/2026-12-23-max-context-card-checks). Four of them moved experts to host memory, and the owner decided against that, so qwen4-tp2-xtx-iq8r, qwen4-r9700-iq4r, flashnext-tp2xtx and flashnext-tp2xtx-r9700 keep main's files. qwen4-tp2-xtx-iq4r is level with main in speed.

qwen27b-tp3-q8 is level with main as well.

Later the same day the owner replaced the rule: 8 sessions, full length, never shortened. The four layouts above therefore change too, and RSC48 keeps only the smaller score table.

2026-12-25, closed. Steps 4 and 6 are done: every shipped layout has 8 sessions and no stated session length (#3632, docs/evidence/2026-12-24-session-limits), and flashnext-r9700 runs on release 2130.1.0. Later the owner set Flash-Next to 524,288 tokens with `yarn:2`. Dropped: step 5 (`kv-cache-tokens: model`), because the layouts state the size and nothing needs the word; step 7 (effect of static YaRN on short prompts), a study nobody asked for.

## Change Log

- 2026-12-23T03:43:49.733141+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T03:44:27.765986+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-25T10:19:09.993239+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.102657+00:00 (state-transition): State: pending → completed
