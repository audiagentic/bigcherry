# Canonical serving workloads and results

The **one registry** is [tools/bigcherry/bench/workloads.toml](../../../tools/bigcherry/bench/workloads.toml). Each workload has an ID and a monotonically increasing version; change the version when the stimulus, scheduling, metric definition, or repetition policy changes.

| ID @ version | What it measures | Protocol |
| --- | --- | --- |
| `prefill-doc-44k@1` | **Prefill**, prompt tokens / request wall time | `/v1/completions`, ten sequential slices 1–10 of repository `docs/**/*.md`, original `doc_prefill.py` offset and 3.9 chars/token rule, target 44k (~44–50k actual), 1 output token, `temperature=0`, `ignore_eos=true`. Corpus SHA-256 retained, and checked on comparison. |
| `cold-27k-ttft@1` | **Cold TTFT**, milliseconds to first stream output | Eight individual 1-stream `stream-bench` runs, calibrated 27k prompt tokens, seeds 501–508, eight generated tokens each. |
| [Comparison gate](../../../tools/lab/radiance/README.md#comparison-gate-before-publishing) | Pre-release comparison at stock power | Fixed Gate E load, cold long prompt, deep-context retrieval, quality and RAM cache restore. |
| `cold-8k-ttft@1` | **Cold TTFT**, milliseconds to first stream output | Three individual 1-stream `stream-bench` runs, calibrated 8k prompt tokens, seeds 601–603, eight generated tokens each (median). |
| `decode-1stream@1` | **Decode** finite-batch aggregate tokens/s | Existing `stream-bench`, 1 stream, calibrated 900-token prompt, seed 7, 256 output tokens, 2 reps, `temperature=0`; engine decode rate also retained when available. |
| `decode-multiprompt-1stream@1` | **Decode step cost** over several prompts: engine `ms/step` and tokens/step per prompt, median ms/step | `stream-multi` kind: eight fixed prompts (seeds 11-18, calibrated 450 tokens), one stream each, 256 output tokens, `temperature=0`; each prompt's engine decode counters (pure decode window required: a prompt without them refuses the run). **Compare builds on the median `decode_ms_per_step`, not on one prompt's tok/s**: a prompt's greedy trajectory, which owner map and numerics change, moves tokens per step by tens of percent (the whole-helper Qwen4 screen: 193 to 209 steps on one prompt). Whole-helper arms take their heat from `measure_heat.py`, never a hand-picked file. |
| `decode-6stream@1` | **Decode** finite-batch aggregate tokens/s | Same stream-bench inputs, 6 simultaneous streams, 2 reps. |
| `pwr-phases@1` | **Separate decode and prefill** tokens/s and board watts | PWR01 phase order idle-loaded / lighthouse 1024-token decode / unique-prefix 800× fox-sentence 1-token prefill / idle-after, 60 s each plus idle settling. Today's `run` is against an already-running server (no launcher/lease/power writes). Historical PWR01 used 40 s or 60 s and AMD-SMI; the new client samples read-only sysfs hwmon; the index flags phase/sensor differences. |
| `reuse-below-pressure@1` | **Cache reuse** where the working set fits in VRAM | `reuse` kind, below. Sizes are **not yet calibrated** on cards. |
| `reuse-pressure@2` | **Cache reuse** under VRAM pressure, sized from the server | `reuse` kind, sized from the reference server (below): short conversations making twice the VRAM pool, a sample of 96 coming back. @1 (24 fixed 22K-token conversations) was retired after its one calibration run: over capacity for VRAM and RAM together, and sent faster than the server prefilled. |
| `reuse-pressure-72@1` | **Cache reuse** at full size within the 72 snapshot slots | `reuse` kind sized from the reference server (below) with `long_conversations`: three conversations whose first prompt is 0.9 of the longest session the server takes, the rest 120K tokens, 1.5 times the VRAM pool in all; every conversation returns once after push-out, plus hot returns, one-shots, a fan-out and a burst; a stated `host_kv_mib` (61,440) replaces the `ram_fraction` rule. Used by the RSC30 off against overlap comparison. |

**Never call an unqualified number “prefill”.** The document-slice and PWR01 fixed-prompt rates are different workloads. Decode is separately named, never combined with prefill. Stream-bench aggregate rate is finite-batch makespan throughput, **not** instantaneous token generation rate. Cold TTFT is a latency, not prefill throughput.

## The `reuse` kind

Fixed traffic for comparing cache arms: no prefix cache, VRAM only, and VRAM plus host memory by each cache method. The arm is read from what the server reports, not from a label.

- **Open loop.** Every request's complete prompt, earlier assistant turns included, is a token-id array fixed before the run, and leaves at a fixed offset from its phase's start whatever the earlier replies did. Mix: conversations that return after long and (a few hot ones) short gaps, unrelated one-shots, a shared system head, followers at fixed offsets after a leader, and a same-instant burst. A priming phase runs and drains first; engine counters are compared over the second phase only.
- **Fixture.** `workload fixture` generates the earlier replies once, one request at a time on the VRAM-only arm, at temperature 0 and fixed length. Every arm of a comparison uses that one file, which the run record keeps.
- **What the frozen replies cost.** An arm's own replies are not fed back. Where one differs from the reference, a real client would have sent the arm's reply and the server could have reused it; this trace cannot. That is reported as `prefill_reply_reuse_lost_tokens`, with the number of replies that matched exactly. It is a limit of the trace and is not corrected for.
- **Invalid runs** are recorded as invalid with reason codes and must not be averaged: request errors, a pool or host tier other than the fixture was sized for, work that differs from the fixture, a late send, a turn sent before its previous turn ended, a no-cache arm that reused, host-tier activity with the tier off, tier failures, no evictions in a pressure run on the VRAM-only arm, or no host copies and restores in a pressure run on a host arm.
- **Sized from the server** (`pool_multiple` in the workload): the fixture run reads the reference server's VRAM pool (`radiance:kv_cache_max_tokens`) and makes enough conversations for the working set to be `pool_multiple` times it. It measures the prefill rate on the priming turns and sets both send intervals to what the no-cache arm needs per turn (prompt at that rate, plus `decode_share` of a reply), times a margin. It states the host tier the RAM arms need (`host_kv_mib`, from the bytes a cached token takes on the host) for the working set to stay within `ram_fraction` of VRAM and RAM together; give that to every RAM arm. The fixture keeps these values (`derived`). Every arm has the same VRAM cap. An arm without a host tier must report the fixture's pool exactly (`POOL_DIFFERS`). A host tier takes its copy staging out of VRAM, so a RAM arm's pool is smaller: that is part of what the tier costs, and the record keeps both pools (`tier.pool_tokens`, `tier.pool_tokens_fixture`); a RAM arm is invalid only with a larger pool, or with a host size other than the fixture states (`HOST_SIZE_DIFFERS`). Only `return_sample` conversations, spread over the order they were primed in, come back.
- **Step times and RAM-tier tail attribution.** Where the engine reports the 1%-wide histogram, a run retains raw sparse per-phase bin deltas at details.phases.{prime,return}.step_bins, together with existing decode/mixed p50/p95/p99. Experimental tier-offload reports decode_copy, decode_restore, decode_both (mutually exclusive classes) and decode_issued (an independent marker), so decode_overlap.none is all minus the three overlap classes. Per-class p99 and conservative >40/>45 ms counts (only bins entirely above the threshold) are retained for comparison, not interpolated or claimed exact. Phase facts retain host occupancy bytes/cap, host_drops, held_back, paced, copy window maximum, linear store_full and restore-landed histogram percentiles. Missing fields on older engines remain absent. Snapshot timing is an observation: transfer-overlap correlation does not imply causation.
- **Early prefix sharing** is reported only as upper bounds worked out from the prompts (per request against its one best other request, in whole blocks, never summed). They ignore publication, resume points, room and scheduling, and are **not** a speed claim.
- **The unit of comparison is a whole run** from a fresh server start, with the arm order rotated between rounds. Requests in one run are not independent samples. p95 over few requests is close to the maximum (sample counts are recorded), and there is no p99.

## Commands

From a checkout with `PYTHONPATH=tools` (or installed `bigcherry`), first load the host environment so `BC_WORK_ROOT` resolves to the shared results directory:

```bash
source tools/env/bigcherry-env.sh
bigcherry workload list
bigcherry workload run prefill-doc-44k --url http://127.0.0.1:18452
bigcherry workload run decode-6stream --url http://127.0.0.1:18452 --manifest $BC_WORK_ROOT/flashnext/manifest-EXACT.json
bigcherry workload fixture reuse-pressure --url http://127.0.0.1:18452 --out $BC_WORK_ROOT/results/fixtures/reuse-pressure-v2.json
bigcherry workload measure reuse-pressure --fixture $BC_WORK_ROOT/results/fixtures/reuse-pressure-v2.json \
    --build $BUILD --config qwen27b-tp3-long-q8 --native-config arm.yaml --model-root /work/models --wait
bigcherry results list --engine radiance --workload prefill-doc-44k
bigcherry results history --engine radiance --workload prefill-doc-44k --metric prefill_tps
```

**Runs are recorded by default.** `--no-record` keeps the result in the run folder only.

`measure` is one command for one server: it takes the GPU lease (`--lease`, `--ttl`, `--wait`; it runs itself again under `agent-lease` unless the lease is already held), starts the arm with the build's `bc-serve`, runs any registered workload, publishes the record, stops with `bc-serve stop` and releases. It applies power settings only with `--allow-power-apply`. It uses GPUs, so a lead must first arrange GPU authorisation.

`run` requires a **running** OpenAI-compatible server; it sends inference traffic, so a lead must first arrange GPU authorisation. `run` **does not start/stop processes, touch GPU power settings, or take leases**. Use `--manifest` when the active engine's exact manifest cannot be verified via its process command line. Never guess a build, layout, policy state or calibration key from whichever historical manifest happens to be newest.

Each completed run publishes exactly **one** immutable run record (run-record v1, see `docs/reference/tooling/TOOLING.md`) and keeps its run folder, with the workload's own result row, under `$BC_WORK_ROOT/results/workloads/<date-id-uuid>/`. Compare runs with `bigcherry results compare`, `baseline` and `history`, which read only SHA-verified records; they report differences in build, layout, kernel, policy, power, options, corpus and repetition count, and comparisons are **not** proven like-for-like unless that report says so. There is no results index file and no importer of older logs: the 138 rows of the 2026-11-11/12 runs, whose manifests were purged, are summarised in `docs/evidence/2026-11-20-retired-workload-index/`.

**Evidence rule:** Every performance claim in a PR, issue, plan or benchmark report must cite `workload-id@version` **and a concrete `row_id`** (its run-record SHA-256 from `bigcherry results list`). State any comparison warnings and exclude unlike measurements from an attributed improvement claim.
