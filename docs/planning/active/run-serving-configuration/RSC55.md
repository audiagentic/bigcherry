---
id: RSC55
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T10:46:07.789075+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P0
work: M
---

# Every start shows the settings in effect, where each came from, and what is slower than it should be

## Description

Owner, 2026-12-24: "Do we not have defaults? It should not crash because of little things like that - we should output the configured runtime settings that the engine starts up with or determines so we know what it is running."

Two things follow:

1. Every start prints one short summary of what is really running, with the source of each value. The same data is in a file and in `bc-serve status`.
2. A setting that does not fit is lowered to what fits, with a warning. It does not stop the start.

**The case that showed the need.** On 2026-12-24 NemoChonk started with a cache of 1,991,792 tokens, chosen by the launcher. The R9700 then held 121 of its 5,336 experts. A cold 32K prompt took 44.7 s where 9.3 s is normal ([NCK27](../run-nemochonk-tp3/NCK27.md)). The start printed only the cache size and looked healthy.

**Most of the data exists, but nobody sees it.**

| Where | What it has | What is missing |
|---|---|---|
| Engine log, `STARTUP REPORT` | Every option not at its default with its source, derived values, findings | About 200 lines among others in a log file. bc-serve does not show it |
| Engine, `GET /diagnostics` | The same as JSON, with every option | Experts and cache for each card. Nothing reads it at a start |
| Engine finding `experts-from-host` | It did report 16.23 GiB of experts in RAM in the case above | It is a note, not a warning, and says the same where RAM is normal |
| bc-serve, `kv capacity` lines | Cache size for each card | The only lines about the running engine that bc-serve prints |
| `feature-states.v1.json` | Seven features | Written from the config before the engine starts, so it says what was asked for, not what acts |
| `feature-report --run` | Whether a feature acted | Run by hand after the run |

So this item collects and compares. It does not add a second place that decides settings: the engine stays the authority for its own values, and bc-serve for the values it works out.

## Steps

Proposed implementer: bigcherry-2 for the bc-serve and engine work (steps 1, 2, 4, 5). bigcherry-4 for the helper lines and `feature-report` (step 3). bigcherry-3 reviews. Starts after the 2.13.0 port (RUM73), as the lead asked. Each step is one PR.

1. [ ] **Summary from what the engine already reports.** bc-serve reads `/diagnostics` when the engine is ready, joins its own sources, prints the summary, writes `effective.v1.json` and adds it to `status`. No engine change. S.
2. [ ] **Experts and cache for each card, and the avoidable-spill warning.** Small engine change. M.
3. [ ] **What helpers, prequeue, drafter and RAM cache really do.** Helper state line, `feature-report` reads the new file. S.
4. [ ] **Change since the last good start** of the same config. S.
5. [ ] **Lower and warn in place of stopping.** First the list of every refusal with its class, reviewed; then the changes. M.

Steps 1 and 2 would have shown the NemoChonk case. They come first.

6. [ ] Report how many routed experts cannot fit at full KV occupancy, per engine rank, separately for decode and large prompt steps. Reporting only.

## Detailed Solution & Technical Design

### The summary

Printed once, after the start check passes and before `running`. At most about 20 lines. Example with the values of the NemoChonk case; the warning text is new:

```text
bc-serve: running nemochonk-tp3-xtx, radiance 2.12.1, http://127.0.0.1:39011
  sessions          8                       config
  longest session   1,048,576 tokens        derived: the model's maximum
  shared cache      1,991,792 tokens        derived: largest that fits
  cache format      bf16                    config
  experts on card   0: all  1: all  2: 121 of 5,336 (2%)
  host pool         55,008 MiB              derived: 18,336 MiB a card, asked for 8,192
  RAM cache         off                     config
  snapshots         96                      derived
  drafter           MTP, up to 3, adaptive  config: on
  helpers           none
  prequeue          does not apply: no helpers
  all other values: bc-serve status --run-dir DIR --json
WARNING experts-in-ram: card 2 keeps 5,215 of 5,336 experts in RAM. All of them fit beside a cache of one full session.
        Prompts will be much slower. Set kv-cache-tokens: 1048576, or see the log.
```

A warning is printed after the table so that it is the last thing on the screen.

### Where a value comes from

| Source shown | Meaning | Taken from |
|---|---|---|
| config | Written in the config, or given on the command line | Engine source `models.*` or `server.*`; bc-serve origin `profile` or `cli` |
| default | Nobody set it | Engine source `default`; bc-serve origin `schema-default` |
| derived | Worked out at this start, with the reason | Engine source `auto` with its reason; bc-serve origins `derived`, `calibrated`, `detected` |
| environment | From an environment variable | Engine source `environment (NAME)` |

The engine marks values it was handed by bc-serve as `engine admission`. For those, bc-serve shows its own origin and reason, because the engine cannot know them. When a derived value differs from the one asked for, both are shown (host pool above).

An unknown source text is shown as it is. It never stops a start.

### Step 1: collect

- One reader in bc-serve: `GET /diagnostics` on the loopback address, the same way as the start check, 5 s limit.
- If the answer is missing or cannot be read, print the values bc-serve knows and `engine values not available: <why>`. The start goes on.
- `effective.v1.json` in the run directory, written in one step like `session.json`. The earlier one is kept as `effective.previous.json`, as feature-states does today.
- `status` prints the same summary. `status --json` carries the whole document.
- It holds settings, sizes and card addresses. It must not hold the API key, prompts or environment values. Rows for keys and key files are left out by name, with a test.

### Step 2: experts and cache for each card

The engine adds one object to `run` in `/diagnostics`, filled from its final plan after loading:

- for each rank: card address, experts it owns, experts on the card, bytes in RAM, cache bytes, host pool bytes;
- shared cache tokens, longest session, RAM cache size, snapshot slots.

rad0074 already reports the cache sizes in text, so this belongs beside it.

**When experts in RAM deserve a warning.** On Flash-Next it is normal: the cards cannot hold all experts. A warning at every start would be ignored. So the engine works out whether the spill was avoidable:

- *room needed* on a card = fixed weights + all its experts with the mover's spare slots + the cache of one full session (or the stated `kv-cache-tokens`);
- avoidable = every card has that room, and some expert is still not on its card.

| Case | Shown |
|---|---|
| All experts on the cards | `all` |
| Some in RAM, no room for all | The count, no warning |
| Some in RAM, avoidable | The count and WARNING, with the setting that fixes it |
| Some in RAM because of a stated larger cache | The count and `because of kv-cache-tokens` |

The engine has all the terms: `expert_vram_floor(footprint, 0)`, the claimable memory of each rank, and `pool_mib_for_tokens`. No model name and no fixed limit is used. The existing finding `experts-from-host` gets level `warn` in the avoidable case only.

### Step 3: features that were asked for but do not act

Four states: `on`, `off`, `does not apply`, `not acting`, each with a reason. Only `not acting` warns: the config asks for the feature, or the default is on, it applies to this layout, and it is not running.

| Feature | Evidence at a start |
|---|---|
| Prequeue | A line from each helper: `r3_moe_worker: state prequeue=on|off lanes=N reason=...` |
| Helpers | Each helper reported ready, with its experts and size |
| Drafter | The engine's own drafter line and options; adaptive or fixed |
| RAM cache | The size after start and whether the engine started the tier |
| Settings the model ignores | [RSC49](../../completed/run-serving-configuration/RSC49.md): the model code reports which settings it took. `pipelined-prefill` on NemoChonk is the first case |

At a start one can say a feature is ready, not that it helped. `feature-report --run` keeps that job and reads `effective.v1.json` first, so that the patterns for log lines live in one place. `feature-states.v1.json` stays as it is for its present readers.

### Step 4: change since the last good start

The store that keeps measured plans also keeps the last summary of each config that reached `running`. The next start compares sizes, experts on the cards, and feature states, and prints only what changed:

```text
  changed since the last start: shared cache 1,048,640 -> 1,991,792; experts on card 2: all -> 121 of 5,336
```

This catches a silent change after an update even when no rule covers it.

### Step 5: lower and warn

The rule for every refusal at a start:

| Class | Examples | What happens |
|---|---|---|
| Size that does not fit | `kv-cache-tokens`, host pool, RAM cache, snapshots, sessions | Use the largest that fits and warn with both numbers |
| Optional feature that cannot run | Prequeue, combine, pipelined prefill, live placement | Take the normal path and warn |
| Measured plan no longer fits | Less free card memory or RAM than when measured | Measure again once, then start with what fits and warn |
| Would change replies or serve something else | Unknown setting name, wrong model file, cache format or rope setting the model cannot do, missing cards | Stop, with the line to change |
| Unsafe | Card held by another process, API key file unreadable, port taken, not enough memory for the smallest working setup | Stop, with the reason |

- The smallest working setup is all fixed weights, a place on card or in RAM for every expert, and a cache of one short session. Below that a start cannot work.
- A lowered value is never written back to the config.
- Tests and the release check must not accept a lowered value without notice. The existing `--strict-production-features` option is extended to stop on any WARNING of this item.
- bc-serve has more than 200 places that can fail. Most guard a broken file or internal error and stay. The first PR of this step is only the list of those a user can reach with a valid config, and their class.

**NCK27 follows this rule.** If a pool of 0 was planned and the experts no longer fit at the real start, measure again once with a pool, start, and warn. Do not refuse.

### Step 6. Expert capacity with a full cache

A startup placement is a snapshot. For each MoE rank show the projected shortage when no KV pages remain available to lend. Work memory can still be lent. Use the mover’s actual slot classes, usable bytes, stage reservations and shadow and swap allowances at the planned decode and prompt widths. Derive the small width from the largest configured decode batch including verification. For prompts use the resolved full chunk. Show both widths. Keep existing startup counts unchanged.

For each class count local movable routed units, excluding helper-owned, deliberately hosted and fixed resident units. Compare with eligible fixed slab slots plus usable activation loan slots at that width, excluding all KV loans. Subtract unavailable slots once, only where the plan actually holds them. Clamp each class deficit at zero before summing. For reserves that change with use show a range. Missing rank or loan facts give unknown with a reason. Dense ranks show not applicable. Distinguish expert shards from whole experts. Use the engine’s own allocation calculation in the diagnostics patch and consume its values in the serving summary and effective report.

Example output for one card with variable reserves

    Card 0 at full KV • experts without slots • decode ≤256 rows 527–687 of 5120 • prompt 2048 rows 1275 of 5120

Zero on all ranks at a width rules out adding a helper to cover overflow at that width. A positive count justifies measuring staging bytes and exposed copy time against handoff cost. It does not turn on a helper or issue a spill warning. No startup profiling, extra allocation, admission change or automatic placement change.

## Code Samples & Guidance

```text
# bc-serve, after runtime_guard_ready, before "running"
d = http_get("/diagnostics", 5 s)                  # failure: d = none, note why
rows = []
for r in d.configuration + d.derived:
    if r.option in secret_options: continue
    s = r.source
    if   s starts with "models." or "server.":   src = config
    elif s == "default":                         src = default
    elif s == "auto":                            src = derived(r.why)
    elif s starts with "environment":            src = environment(name only)
    elif s == "engine admission":                src = own_origin(r.option) or derived("by bc-serve")
    else:                                        src = s
    rows.add(r.option, r.value, src, asked_for(r.option))
doc = {version: 1, config, engine_version, at, rows, cards: d.run.ranks, features, warnings, changes}
write_atomic(run_dir/effective.v1.json, doc)
record["effective"] = doc                          # status and session.json
print summary(doc); print doc.warnings
if strict and doc.warnings: fail

# engine, after load, for each rank i
need[i]    = statics[i] + expert_vram_floor(wf[i], 0) + kv_bytes(i, stated_tokens or one_session)
missing[i] = owned[i] - resident[i]
avoidable  = any(missing) and all(need[i] <= claimable[i])
```

Check of the rule with the logs of 2026-12-24. The R9700 needs 18,385 MiB for weights and 10,477 MiB for one session, 28,862 MiB in all. It has 30,798 MiB for the two (18,385 + 12,413 in the good split). Each XTX needs 16,998 + 181 MiB of about 22,700. So the spill was avoidable and the warning fires.

## Files

- `engines/radiance/components/serving/session.cpp` (`report_kv_capacity` is replaced), `main.cpp` (`status`), a new `effective_settings.{h,cpp}` with its test
- `engines/radiance/patches/rad0074_session_beyond_pool` (step 2, the `run` object and the finding's level)
- `engines/radiance/components/moe-remote/r3_moe_worker.cpp` (step 3, state line)
- `tools/bigcherry/analysis/feature_run.py` (step 3)
- `engines/radiance/components/serving/README.md`, `docs/guides` page on starting a server

## Validation

Without cards:

- A saved `/diagnostics` answer gives the expected table; one test for each source; unknown source text is shown as it is.
- No answer, a broken answer and a timeout: the start goes on and says why.
- The API key and key file never appear in the file, the status or the output.
- The avoidable rule: the NemoChonk numbers warn; Flash-Next with helpers does not; a stated larger cache does not; all resident does not; one card one byte short does not.
- `not acting` warns, `does not apply` and `off` do not.
- Step 5: one test for each class; strict mode stops on a warning.

On cards, one start each, as part of runs that are needed anyway:

- nemochonk-tp3-xtx as shipped: all experts on the cards, no warning.
- The same without `kv-cache-tokens`, while NCK27 is open: the warning appears.
- flashnext-4gpu: experts in RAM counted, no warning, prequeue on.
- qwen27b-tp3-long-q8: no expert line.

The summary adds less than 100 ms to a start and does nothing while serving.

Step 6. Verify per-class arithmetic against mover data. With 5120 units, 3877 slots including 32 shadow, 748 usable working slots before a variable 0–160 swap allowance and no KV loan, decode lacks 527–687 slots. With no work loan and no loan reserve, prompt lacks 1275. Test an all-resident rank, unequal classes, protected and helper units, deliberate host placement, sparse attention ranks, missing fields and an older engine. Check the line against the effective report. Validate staging separately from mover statistics, since the prompt stager has its own counters.

## Effort & Risk

Medium. The main risk is too many warnings, so that nobody reads them. Each warning therefore needs a reason to act and a named setting. The second risk is step 5 hiding a real fault: only sizes and optional features are lowered, and strict mode stops for tests and releases.

## Standards



## Acceptance Criteria

- Every `bc-serve` start prints one summary with the source of each value, and `status` and `effective.v1.json` show the same.
- The NemoChonk case of 2026-12-24 gives a clear warning at the start.
- Layouts that work as intended start with no warning from this item.
- A size that does not fit no longer stops a start; the summary shows what was asked for and what is used.
- No secret is written or printed.

- [ ] Step 6 shows the expert shortfall at full KV for each rank and both step widths, or explains missing data. No placement, warning or admission decision changes.

## Notes

Related: [NCK27](../run-nemochonk-tp3/NCK27.md) fixes the cause of the NemoChonk case. [RSC49](../../completed/run-serving-configuration/RSC49.md) step 2 (report what really runs) continues here for the start; its report after a run stays there. [RSC53](RSC53.md) measures the best cache sizes.

The figures come from the two start logs and measurement receipts of 2026-12-24 on build 1091e756. Nothing was built or run for this design. Line and function names are from 2.12.1 and must be checked after the 2.13.0 port.

## Change Log

- 2026-12-24T10:46:07.789075+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T10:46:54.066355+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes

## Reviews

- RV9876
- 2026-12-25T10:13:44.123198+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
