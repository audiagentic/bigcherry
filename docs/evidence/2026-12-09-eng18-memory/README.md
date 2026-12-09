# ENG18 Stage 2: production 262K-session memory and prefill options (2026-12-09)

## Decision rule and runtime

Stage 2 screens the dense Qwen3.8-27B DFlash2 TP3 long-session profile, retaining production `bf16_i8` KV, depth 3, expert placement, collective pinning and `prefill-governor`. Only settings that engage in this layout and improve cold long prefill, second-turn prefix reuse/TTFT, mixed long-prefill/decode fairness, capacity and one/eight-stream decode **without output regressions** may enter the production configuration. No source patch is necessary merely to expose any of these upstream settings.

Source baseline: pinned Radiance `v2.6.0` (in particular `core/config.cpp`, `core/rad_core.h`, `core/engine_bringup.cpp`, `core/engine.cpp`, `core/mem/prefix.cpp`, `core/sched/geometry.cpp`, `core/sched/scheduler.cpp`, `core/server/metrics.cpp` and `arch/qwen35_fp8/qwen35_fp8.cpp`). Measured installed, read-only release: `bc-radiance-2060.8.2`; its long-profile YAML matches the Stage 1 release. For this installed executable the already-present FFmpeg 6 library directory had to be added to the child process's loader search path. No installed release, models or GPU settings were modified.

Effective launch: `bc-serve serve qwen27b-tp3-long-q8 --native-config <arm.yaml> --model-root <model-root> --run-dir <owned-run> --work-root <work-root>`, with test port 18406. Engine argv is `radiance --config /proc/self/fd/N --bc-admission-fd M`; the sealed native configuration contains the actual options. Launch uses stock power profile and no card writes. The launcher automatically gives the upstream `--prefix-cache-mib` tier **35,162 MiB** (`host-kv-mib: auto`), of which the tier holds roughly 34.34 GiB of data; the default checkpoint store is **72 slots, 11.94 GiB pinned host RAM**, with the drafter's window in each slot. The KV pool is **940,672 tokens**. Production `max-num-batched-tokens=2048`, `checkpoint-interval=4096` and `prefill-interleave=2`.

## Source-based verdicts, before performance promotion

| Setting | Upstream default / effective production | Verdict and source-based reason |
| --- | --- | --- |
| `prefix-cache-mib` | 0 upstream; **35,162 MiB admitted by bc-serve** | **Already on.** The BigCherry `kv-cache-method=overlap` (rad0082) is a different policy for this **same upstream host KV tier**, not another RAM-cache allocation. The engine's `IdleTiers` and `PrefixCache` own the host entries. Retain overlap; deleting it would restore the different `copy-all` policy. |
| `prefix-cache-save` | Empty/off | **Not a live-performance candidate.** It saves the already existing host tier and checkpoints only on graceful stop/unload (or explicit admin action), and reloads only on compatible model/build/layout. Needs a durable, authorized path and a restart durability test; cannot shorten an ordinary second turn. Do not create a new disk writer. |
| `prefix-cache-ttl` | **3600 seconds**, already active | **Already on.** Zero disables time expiry, leaving pressure-based eviction. A real session idling more than an hour might benefit, but would also retain data longer; short tests cannot prove that operational trade-off. No adjustment. |
| `state-cache-dtype=f16` | `f32` | **Real candidate, lossy.** The qwen35 FP8/int8 plugin advertises `state_f16_ok`; engine refuses unsupported plugins. This halves recurrent-state storage/traffic but can change greedy output. Measure parity, KV capacity, long prefill and throughput. |
| `checkpoint-policy` | **`geometric-backoff` already on** | **Conditional memory candidate:** `tip-only` drops historical checkpoints and may lower pinned-memory demand without affecting an incremental turn at the tip; it can degrade replay/branch prefix reuse. `keep-all` retains every checkpoint and increases pinned memory; no forward-only advantage established. Compare `tip-only`; preserve geometric unless its functionality is maintained. |
| `checkpoint-dtype` | `f32` | **Real candidate:** `bf16` or `f16` store a narrower *copy* of live f32 recurrent state, reducing checkpoint bytes; restore rounds the state once. Measure `bf16` for output parity and second-turn TTFT. |
| `checkpoint-dir`, `checkpoint-io` | RAM store, empty directory; `direct` for disk | **Not applicable to current RAM-rich case.** Disk-backed sparse slots replace pinned RAM with a two-slot staging ring and I/O; useful if the host pin budget is the limit, not for shortening an already-RAM-resident second turn. Existing store is allocated and functional; no disk benchmark or unbounded disk files. |
| `tp-attn-split=rows` | `heads` | **Not applicable.** Requires `RadArchProbe::tp_attn_rows_ok`; qwen35 plugin does not advertise it. Bringup explicitly refuses unsupported rows; upstream documents that rows would not be bit-identical even where supported. |
| `shard-attn` | `auto` resolves **off** | **Not applicable.** Live bringup reports “this model's plugin declares no shard-attn.” The model probe has no `attn_shard_ok`; forcing `on` cannot manufacture an attention-shard graph. |
| `long-prefill-token-threshold` | 0/off | **Real concurrency candidate.** The scheduler additionally caps a long prompt's chunk to `max(N,budget/eligible)` when another request is eligible. It does not replace rad0036's global in-flight budget, remaining-work order, small-prompt and age behavior. Compare 512 with the existing busy-chunk auto. |
| `prefill-span`, `prefill-span-pass`, `prefill-span-first`, `prefill-span-min` | 1, piece, off, auto (0 when not routed off host) | **Inactive with production budget.** With checkpoint interval 4096 and batch budget 2048, a two-interval span cannot engage. Compare `prefill-span=2` **with 8192 batch tokens** to a matched 8192 control; only lone prefills may span, and internal snapshots are omitted. The first-interval and pass flags should not be promoted independently; piece is the default and this model has a dense trunk. |
| `prefill-tail-snapshot` | **on**, already active | **Keep.** Preserves the near-tail snapshot that `prefix-resume=nearest` and `checkpoint-draft-window=true` use on the next turn. Off can remove a tail step at the cost of recomputing more next turn; not a no-regression candidate. |
| `prefill-room-gate` | off | **Conditional capacity/pressure candidate.** On requires an entire fresh prompt plus decode headroom to fit alongside runners instead of only the first chunk. Only useful during near-capacity contention; check whether this workload actually gates admission rather than assuming an on flag is active. Does not replace rad0036's fair scheduling. |
| `busy-prefill-chunk` | **auto**, already active | **Real concurrency candidate.** Auto already reserves decode and new-request rows, with a staging floor; explicit 1024 applies an additional chunk ceiling even for shared work. Source counter `radiance:engine_prefill_chunks_capped_total` proves the scheduler capped a chunk; measure mixed decode latency and long TTFT. |

BigCherry `rad0083_prefix_early_publish` remains distinct from upstream: upstream v2.6.0 has no `prefix-cache-early-publish` option or equivalent committed-prefill publication hook. BigCherry `rad0036_prefill_governor` controls admission and ordering, whereas upstream `long-prefill-token-threshold`, `busy-prefill-chunk` and `prefill-room-gate` govern individual chunks or room admission. No source deletion is justified by name similarity.

## Workload and correctness checks

Each arm gets its own `AGENT_INSTANCE=gpt-eng18` queued GPU lease and stops only its own launcher/session. Prompts/seeds and runtime are fixed across arms: four 96-token greedy isolated requests (seeds 17–20), a 78,043-token cold prompt (seed 77) with 32 generated tokens, an appended second turn (seed 78), eight 96-token concurrent requests (seeds 100–107), and a separate ~52K cold prompt beside four 192-token decoding requests (seeds 210–213/250). The two long prompts intentionally have different initial text so the mixed long request cannot reuse the warm-prefix workload; one initial baseline used the shared prefix and was repeated correctly.

Compare the per-request output-token hashes (not just visible text); token counts, cache_n, prompt/prefill and TTFT timings; `radiance:prefill_tokens_total`, `radiance:engine_steps_decode_total`, `radiance:engine_step_seconds_decode_total`, prefix-checkpoint counters, prefill step/capped-chunk counters and KV capacity from `/stats` and `/metrics`. Aggregate eight-stream decode tok/s means engine decode tokens divided by engine decode seconds; it is not per-client tok/s. Cold prefill timings include only request prompt time, not launcher planning. A configured value alone does not prove its gated branch ran; unengaged settings remain unpromoted. Single-session measurements are screening, not statistically established gains.

## Measured candidates (each arm in an independent queued GPU lease)

All units and work definitions follow the preceding method. Engine decode tok/s excludes time spent in prefill steps; therefore mixed-request user latencies are reported separately. The short/long output parity values compare SHA-256 of token ID arrays, not only visible strings. In concurrent requests, scheduler ordering can change tie decisions; a mismatch is a failure of the requested strict-parity contract, not proof of a model-quality change.

| Arm | KV capacity | 1 stream tok/s | 8 streams tok/s | cold 78K prefill s | second-turn TTFT ms | reused tokens | isolated parity | 8-stream parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `base` | 940672 | 160.36 | 634.02 | 35.32 | 233.88 | 77824 | 4/4 | 8/8 |
| `state-f16` | 952704 | 157.83 | 618.70 | 35.77 | 230.34 | 77824 | 2/4 | 8/8 |
| `ckpt-bf16` | 940672 | 156.50 | 610.96 | 35.32 | 231.94 | 77824 | 4/4 | 6/8 |
| `ckpt-tip` | 940672 | 160.33 | 602.05 | 35.54 | 234.03 | 77824 | 4/4 | 6/8 |
| `long512` | 940672 | 160.19 | 638.31 | 35.31 | 234.26 | 77824 | 4/4 | 8/8 |
| `busy1024` | 940672 | 160.39 | 632.67 | 35.15 | 230.92 | 77824 | 4/4 | 8/8 |
| `room-on` | 940672 | 160.29 | 605.72 | 35.12 | 236.94 | 77824 | 4/4 | 6/8 |
| `span-control` | 858768 | 158.73 | 601.04 | 35.53 | 230.93 | 77824 | 4/4 | 6/8 |
| `span2` | 858768 | 158.81 | 604.11 | 34.20 | 231.78 | 77824 | 4/4 | 7/8 |
| `base-repeat` | 940672 | 156.68 | 634.42 | 35.05 | 235.66 | 77824 | 4/4 | 8/8 |
| `copy-all` | 940672 | 160.13 | 684.21 | 34.98 | 234.43 | 77824 | 4/4 | 8/8 |
| `busy-repeat` | 940672 | 160.16 | 597.82 | 35.45 | 235.28 | 77824 | 4/4 | 6/8 |
| `base2` | 940672 | 160.36 | 637.31 | 35.37 | 233.86 | 77824 | 4/4 | 8/8 |
| `copy-all-repeat` | 940672 | 160.55 | 651.10 | 35.02 | 235.17 | 77824 | 4/4 | 6/8 |
| `base3` | 940672 | 160.32 | 635.97 | 34.50 | 227.97 | 77824 | 4/4 | 8/8 |

### Long prompt beside four decoding streams

For this run the long prompt was deliberately distinct from the previously served cold/warm prefix; compare against `base-repeat` rather than the first `base` (which reused 49,152 prompt tokens). Client timings in a mixed workload are sensitive to start ordering. The `mixed_long_cache_tokens` field is the proof that the prompt is cold. `mixed_capped_chunks_delta` is the scheduler's capped-chunk counter, not inferred from the option value.

| Arm | mixed long cache tokens | long TTFT s | 4 decoders median tok/s per client | capped chunks | parity vs clean base (4 decoders) |
| --- | ---: | ---: | ---: | ---: | :---: |
| `base` | 49152 | 1.98 | 71.30 | not sampled | 1/4 |
| `state-f16` | 0 | 24.62 | 13.63 | not sampled | 1/4 |
| `ckpt-bf16` | 0 | 24.45 | 14.80 | not sampled | 4/4 |
| `ckpt-tip` | 0 | 24.56 | 14.65 | 0.0 | 4/4 |
| `long512` | 0 | 24.47 | 14.27 | 0.0 | 2/4 |
| `busy1024` | 0 | 24.05 | 18.27 | 18.0 | 2/4 |
| `room-on` | 0 | 24.61 | 13.70 | 0.0 | 2/4 |
| `span-control` | 0 | 23.04 | 8.84 | 0.0 | 2/4 |
| `span2` | 0 | 23.96 | 10.30 | 0.0 | 3/4 |
| `base-repeat` | 0 | 24.48 | 14.59 | 0.0 | 4/4 |
| `copy-all` | 0 | 24.60 | 14.12 | 0.0 | 2/4 |
| `busy-repeat` | 0 | 24.50 | 18.53 | 18.0 | 4/4 |
| `base2` | 0 | 24.50 | 14.26 | 0.0 | 2/4 |
| `copy-all-repeat` | 0 | 24.37 | 14.38 | 0.0 | 2/4 |
| `base3` | 0 | 24.29 | 14.76 | 0.0 | 4/4 |

### Activation and interpretation

Active default: the engine's own log says the admitted host tier is nonzero, its cache method is `overlap`, and the snapshots include the drafter window. The warm long prompt's 77,824 cached tokens against 78,043 cold prompt tokens (and sub-second second-turn TTFT) demonstrate this is not a declared-but-unused feature. The cache capacity comes from `/stats`, not a pre-plan estimate.

- `base`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `state-f16`: checkpoint slots 72, checkpoint store 6.88 GiB, f16 recurrent state acknowledged, host tier cache policy overlap, busy-prefill auto, tier 35.18 GiB, 47055 entries, 752880 tokens of context.
- `ckpt-bf16`: checkpoint slots 72, checkpoint store 6.88 GiB, stored recurrent state bf16, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `ckpt-tip`: checkpoint slots 16, checkpoint store 2.65 GiB, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `long512`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `busy1024`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill 1024, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `room-on`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `span-control`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill auto, tier 30.78 GiB, 41170 entries, 658720 tokens of context.
- `span2`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, prefill spans 2 intervals, busy-prefill auto, tier 30.78 GiB, 41170 entries, 658720 tokens of context.
- `base-repeat`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `copy-all`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy copy-all, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `busy-repeat`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill 1024, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `base2`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `copy-all-repeat`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy copy-all, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.
- `base3`: checkpoint slots 72, checkpoint store 11.94 GiB, host tier cache policy overlap, busy-prefill auto, tier 34.34 GiB, 45925 entries, 734800 tokens of context.

### Promotion gate

Production configuration is unchanged unless an arm shows both an actual workload improvement and no capacity, parity, throughput or second-turn regression. A one-off throughput fluctuation is not evidence for promotion. An arm that consumes more host RAM or changes branch-prefix retention also fails the long-session functionality requirement when not explicitly justified.

Measurements are a screening window, not a full soak: the test includes one 78K prompt, one follow-up and a concurrent 52K prompt; it does not fill all eight 262K sessions (which cannot coexist in the measured ~941K-token pool). Extending retention TTL, changing checkpoint storage to disk, and extreme-capacity prefill-pressure require separate operational workloads.

## Final screening verdict and production decision

**No production setting or managed engine source was changed.** A requirement of this stage was a gain *without* regression at one/eight decoders, cold/warm long prefill, capacity, or output. None of the evaluated arms clears that gate. Consequently the conditional serving canary was not triggered, and the production server remained stopped.

- **Existing memory tier is engaged:** `prefix-cache-mib=35162` MiB is already present through `host-kv-mib=auto`; the stock `overlap` policy uses the same upstream host tier, not a second BigCherry RAM allocation. Warm 78K reuse is 77,824 cached tokens and about 234 ms TTFT. `copy-all` restores the upstream tier policy, not absence of the tier. In the non-pressure matched repeat its eight-stream rates were **684.21** and **651.10 tok/s** against stock median **635.20**, second-turn reuse **77824** and TTFT **234.43 ms**. These short requests cannot establish that a source deletion returning to `copy-all` is safe under host-tier pressure. The pressure-and-restore evidence and semantics in `engines/radiance/patches/rad0082_kv_cache_method/README.md` remain relevant. Upstream has neither the BigCherry overlap selection nor `prefix-cache-early-publish`; its basic prefix tier and TTL should not be reimplemented.
- **Lossy/cache-memory savings:** `state-cache-dtype=f16` saves recurrent-state device memory but changes isolated greedy output IDs (2/4 matching); eight-stream decode drops from **635.20** to **618.70 tok/s** for a ~1.3% larger KV pool. `checkpoint-dtype=bf16` saves pinned RAM (11.94 to 6.88 GiB) but eight-stream throughput falls to **610.96** and concurrent hashes are 6/8. `checkpoint-policy=tip-only` cuts snapshots to 16 slots/2.65 GiB but discards branch-history restore points, with only **602.05** eight-stream tok/s. None is a no-regression production replacement.
- **Span trades away capacity:** The production 2048-token batch cannot take a two-interval span. Raising it to 8192 alone reduced capacity from 940,672 to **858,768** and eight-stream decode from about **635.20** to **601.04**. `prefill-span=2` then shortened 78K cold prefill from **35.53 to 34.20 sec** and 8-stream decode to **604.11**, still well below production. Its log confirms the two-interval path is admitted at 8192, but there is no published per-span execution counter; only source conditions, the planned shape and the matched cold-prefill improvement demonstrate the tested path.
- **Concurrency controls:** `busy-prefill-chunk=1024` recorded **18** capped chunks in **both** mixed runs, raising median per-client decode beside a cold 52K prompt from **14.43** to **18.40 tok/s** (approximately **+27.6%**), while mixed long TTFT went from **24.49 to 24.27 sec**. This is a genuine workload trade-off, not a safe universal gain: the repeat managed only **597.82** eight-stream tok/s and 6/8 concurrent output hashes; its first trial measured **632.67**, demonstrating instability. Keep `auto`. `long-prefill-token-threshold=512` did not improve mixed decode over stock, and its eight-stream improvement (<1%) is within the observed run variation, without a counter proving additional cap activation. `prefill-room-gate=on` has no demonstrated room-based rejection at this low pressure and worsened eight-stream decode; it cannot be promoted on a configuration flag alone.
- **Unsupported or non-live options:** TP row-split and attention sharding are not offered by this model plugin, as shown by upstream capability probes and bringup. The `prefix-cache-ttl=3600` second default already expires old entries. `prefix-cache-save` and disk `checkpoint-dir` are restart durability and memory-tier-placement features, not quicker ordinary turns; their large persistent files and long-idle durability should be tested only when an actual operational need is defined. No extra source code is justified for any of them.

At the production KV ceiling, the measured **940,672-token pool** can physically hold at most three fully occupied 262,144-token sessions concurrently (before additional reservations). The 78K cold-plus-turn and 52K mixed workloads are useful screens, not a proof at eight maximum-context sessions or one-hour idle intervals.

The supplementary [draft-shortening ABBA](DRAFT_ABBA.md) compared depth 3 with depth 7 plus the existing four-row block from two decoding streams. It found **+1.12%, +0.69%, +0.76%** at 2/4/8 streams respectively, with slower steps offset by more accepted tokens; the earlier 4–7% eight-stream loss was not reproduced. Identical depth-3 eight-stream launches matched only 14/16 output hashes, setting an observed concurrency noise floor. No draft setting was promoted.

### Reproduction and remaining work

For each arm, generate a temporary native YAML from the installed `qwen27b-tp3-long-q8` using `tools/lab/radiance/arm_yaml.py --base <installed-config> --out <scratch-config> --set server.port=18406` and the exact model-field overrides in [measurements.json](measurements.json). Run `bc-serve serve qwen27b-tp3-long-q8 --native-config <scratch-config> --model-root <models> --run-dir <owned-session> --work-root <root>` inside an independently acquired, queued short GPU lease, then query `/v1/models`, `/stats`, `/metrics`, and `/graph`. Issue the prompt/seed lengths listed in the method section at temperature zero, compare token ID SHA-256 digests, and stop only the owned session. Use the installed release read-only; do not start production. The initial baseline's mixed request unexpectedly shared a previously cached prefix and is deliberately excluded from clean mixed timing comparisons.

If another stage is funded, prioritize: (1) a near-262K single-session and 3–4-session near-capacity pressure/restore soak with repeatable snapshot/copy counters, including `copy-all` against `overlap`, before considering removal of rad0082; (2) matching-prefix in-flight adoption to validate rad0083's early-publish behavior; (3) a separately authorized persistence/restart and >3600-second idle-retention experiment if users actually need it; and (4) tighter synchronized mixed-request output parity under identical controller admission order. No custom kernel or engine source implementation is warranted by this Stage 2 screen. All test releases were stopped, no large scratch files were created, and no production configuration was touched.


### Follow-up: host-KV policy comparison and acceptance noise


**An upstream-policy speed signal was observed, but not a safe deletion.** With the same host-tier capacity and the same first-run eight-stream decode work (759 emitted tokens, 531 accepted drafts, 684 proposals, 30 engine decode steps), switching from BigCherry `overlap` to upstream `copy-all` reduced per-step time from approximately **39.7–39.9 ms** (four overlap controls) to **36.98 ms**, raising that arm from about **635 to 684 tok/s** with all eight output token hashes matching. A separate `copy-all` run was **36.81 ms/step** and **651 tok/s** (32 decode steps, 6/8 hashes matched), confirming lower per-step cost but not stable aggregate work or strict concurrent output parity. The final overlap bookend returned to **39.78 ms/step**, **635.97 tok/s**. The difference appears in decode step time, not merely candidate acceptance.


The `copy-all` experiment uses the **same** upstream `prefix-cache-mib` mechanism, but reverts a separately implemented eviction/host-residency policy. This screen did not force VRAM offload under high-pressure 262K sessions; repeated prefix reuse with 77,824 cached tokens tests a trivial, resident hit. The documented 72-turn tier-pressure restore evidence for `overlap` is not reproduced here. No inference that `overlap` is redundant, and no code deletion or production promotion, is justified until host pressure, copy volume, restore parity and TTFT are measured at long-session scale.


`busy-prefill-chunk=1024` eight-stream repeat performed 33 decode steps compared with the matching overlap controls' 30, with divergent accepted candidates. Its 597.82 tok/s alone must therefore not be interpreted as an isolated 8-stream kernel/step-cost regression: measured step cost was 39.08 ms versus approximately 39.8 ms for the controls. The correct conclusion is that its demonstrated mixed-workload benefit does not establish a no-regression *overall* throughput or concurrent-token-parity result.
