# ENG18 stage 1: DFlash2 tree and draft-gate screen (2026-12-09)

## Decision

**Do not change** `qwen27b-tp3-long-q8.yaml` or `qwen27b-tp3-q8.yaml` yet. The shipped, three-token DFlash2 chain remains the only measured configuration that meets the current mixed-card, `bf16_i8` KV and greedy-parity contract at both one and eight streams. Seven-token chaining improves single-stream decode but substantially slows eight streams. A three-token short block automatically selected from two active streams largely restores the original eight-stream rate, but does not prove a no-regression win.

**Trees require no new algorithm:** pinned Radiance v2.6.0 can already declare a 13- or 15-node DFlash2 tree across all 64 trunk layers with the installed libraries when the kernel list includes `libr3d` and KV is `bf16` or `i8`. Neither format is an acceptable drop-in replacement for production: `bf16` reduces KV token capacity by approximately 24%, and `i8` changes multiple isolated greedy outputs. To use a tree with the **production `bf16_i8` KV**, missing device tree-attention rows must be implemented or mapped to an equivalent, validated format. No kernel was written in Stage 1.

## Inputs and effective launch

- Installed release: `bc-radiance-2060.8.1`, run read-only; source baseline: pinned Radiance `v2.6.0` (`990440fdb2dc`). Configuration profiles: `engines/radiance/configs/qwen27b-tp3-long-q8.yaml` and `qwen27b-tp3-q8.yaml`.
- Served long-context profile: dense 27B, DFlash2 trained block 8, three TP ranks (two gfx1100 and one gfx1201), `bf16_i8` KV, `num-speculative-tokens=3`, `max-model-len=262144`, `max-num-seqs=8`, `max-num-batched-tokens=2048`, kernel list `libbciqr,libr3d-bc,libr4d,libref`, TP wire exact, expert-tiered placement. The short profile shares the baseline speculative depth and KV format; it was not independently served in this stage.
- Launcher invocation (values templated to avoid machine paths): `bc-serve serve qwen27b-tp3-long-q8 --native-config <test-arm.yaml> --model-root <model-root> --run-dir <owned-run> --work-root <work-root>`. Its child engine's actual OS argv was `radiance --config /proc/self/fd/N --bc-admission-fd M`; **settings are in the sealed native config**, not separately spelled on the engine command line. The native-config inspector and live session confirm the effective values. Only the test port (18402), speculative depth, and explicitly named arm settings were varied.
- The launcher chose its default `stock` power profile and logged that it wrote **no** card settings. Workloads ran sequentially, one GPU lease per arm, with all owned sessions stopped. The baseline had 940,672 tokens of KV capacity, approximately 11.89 GiB on each gfx1100 rank and 22.64 GiB on gfx1201. Long context was a 43,752-token request. Actual host-KV tier is determined during measurement; the pre-plan inspector's small placeholder is **not** a final memory allocation.

## Preconditions established by source and live graph

1. Dense `arch/qwen35_fp8` (not Qwen3.8 MoE); the DFlash2 metadata is trained at a power-of-two block of 8, and `tree_pays` is probed by `core/engine_bringup.cpp` for a block head. For this model `tree_want` requires `num-speculative-tokens > 7`, trunk taps, and `draft_tree`. A chain uses `max_spec + 1` convolution rows; values of 3 and 7 are legal powers of two. A 13-token **fallback chain** would use 14 rows and be invalid, so the tree cannot silently disappear without consequence.
2. All 16 full-attention layers require `attn_paged_tree` on every TP rank: paged block 16, head dimension 256, GQA 6, BF16 query, `q_len <= 16`, parent indices and valid tree-compactable KV. All 48 GDN layers require `gdn_conv_recurrent_update_had_tree` (K/V head 128, convolution width 4, 18 value heads, group 256, anchor-state update and compactable recurrent history). Any missing form makes `tree_all=false`. The dense attention path must not be replaced by QSA-only sparse attention. `dflash_tree` needs a matching device selector and parent path.
3. The production list omits `libr3d`, which contains the gfx1100 GDN `*_had_tree` kernel. gfx1201 has the corresponding `libr4d` row. Adding `libr3d` is a **settings-only** fix for that missing rank-0/1 GDN row. But `attn_paged_tree` for the deployed `bf16_i8` KV is absent in the installed gfx1100 `libr3d-bc` tree rows **and** the gfx1201 `libr4d` tree rows; both have `i8` and `bf16` tree rows, while the regular non-tree mixed-KV decode exists.
4. Live `/graph` on `bf16` / `i8` and depth 13 or 15 confirms 48 `gdn_conv_recurrent_update_had_tree` declarations from `libr3d`, 16 `attn_paged_tree` from `libr3d-bc` (with `i8` or `bf16` KV as selected), and a `dflash_tree` selector from `libgeneric_gfx11`. These configurations served successful requests on TP3; the mixed-card layout itself is not the blocker. A depth-3 or depth-7 graph reported **zero tree operations**. `draft_tree_` being requested alone is not proof; the recorded op declarations are.

Sources: Radiance v2.6.0 `arch/qwen35_fp8/qwen35_fp8.cpp`, `arch/common/rad_block_dflash2.h`, `arch/common/rad_block_attn_gated_q.h`, `arch/common/rad_block_gdn_q.h`, `core/engine_bringup.cpp`, `core/engine_draft.cpp`, `core/sched/scheduler.cpp`, `libr3d/r3d_rows.cpp`, `libr4d/r4d_rows.cpp`; BigCherry `engines/radiance/components/libr3d-bc/attn_decode_rows.cpp`.

## Method and measurement definitions

- Four independent greedy prompts: FFT explanation, radix-tree code, inventory reasoning, creative story; seeds 17–20; each requested 128 tokens. Eight independent concurrent requests (variants of those prompts), seeds 100–107, each requested 96 tokens. All requests asked for token IDs; output hashes were compared against production depth 3. A 43,752-token archive prompt (seed 77) exercised long prefill, but consistently generated only EOS as its first token, so **it does not yield long-context decode throughput**; no such number is claimed.
- Single-stream decode tok/s uses the server's per-request `predicted_per_second` (median of four); single step time is the median of `radiance:engine_step_seconds_decode_total / radiance:engine_steps_decode_total` between requests. Eight-stream decode tok/s is `delta(radiance:decode_tokens_total) / delta(radiance:engine_step_seconds_decode_total)`, with step time from the same counters; it is total engine throughput **across eight streams**, not a per-stream rate. Accepted per step is `delta(radiance:draft_accepted_total) / delta(radiance:engine_steps_decode_total)`; for eight streams this counts accepted tokens **summed over all active sequences per engine step**, so it must not be compared directly to single-stream acceptance.
- Original production format and trained block retained except on explicitly labelled alternate-KV arms. Launcher plan measurement was included in startup but excluded from decode timing. Each arm underwent startup checks, `/graph`, `/stats`, four single requests, long-context prefill and eight concurrent requests; the launcher stopped the owned session and exited. Long prefill ranged around 18–19 seconds at approximately 2.3–2.4k tokens/s. Results represent one measured session per arm unless labelled repeated.

## Results

| Arm | KV | 1 stream tok/s | 1 stream ms/step | 1 stream accepted/step | 8 streams tok/s | 8 streams ms/step | 8 streams accepted/engine step | KV tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `n3` | `bf16_i8` | 152.16 | 19.38 | 2.24 | 651.684 | 38.065 | 17.3548 | 940672 |
| `n7` | `bf16_i8` | 189.36 | 21.56 | 3.42 | 392.943 | 81.861 | 25.0417 | 939856 |
| `n13` | `bf16_i8` | **not served** | — | — | — | — | — | — |
| `n15` | `bf16_i8` | **not served** | — | — | — | — | — | — |
| `n7-lanes4` | `bf16_i8` | 189.17 | 21.61 | 3.42 | 384.796 | 20.574 | 0.0 | 939856 |
| `n7-accept2` | `bf16_i8` | 65.31 | 15.63 | 0.05 | 330.204 | 24.976 | 2.7849 | 939856 |
| `n7-short2` | `bf16_i8` | 189.16 | 21.55 | 3.33 | 625.54 | 38.317 | 16.625 | 939856 |
| `n7-adapt0` | `bf16_i8` | 183.98 | 21.3 | 2.96 | 395.902 | 23.098 | 1.3494 | 939856 |
| `n3-bf16` | `bf16` | 155.18 | 19.29 | 2.17 | 638.922 | 38.725 | 17.2581 | 716896 |
| `n13-bf16` | `bf16` | 189.13 | 25.69 | 3.93 | 598.536 | 40.046 | 16.6875 | 715296 |
| `n15-bf16` | `bf16` | 175.67 | 27.24 | 4.02 | 618.96 | 39.921 | 17.1935 | 714992 |
| `n13-i8` | `i8` | 178.64 | 25.61 | 3.71 | 647.717 | 38.348 | 17.3548 | 1426496 |
| `n13-bf16-short1` | `bf16` | 148.29 | 20.28 | 2.16 | 627.659 | 38.486 | 16.8125 | 715296 |
| `n13-bf16-lanes4` | `bf16` | 189.22 | 25.68 | 3.95 | 364.598 | 21.713 | 0.0 | 715296 |
| `n13-bf16-accept2` | `bf16` | 100.26 | 21.11 | 1.35 | 378.83 | 22.452 | 0.6667 | 715296 |
| `n3-repeat` | `bf16_i8` | 153.48 | 19.42 | 2.06 | 674.121 | 37.53 | 17.7 | 940672 |
| `n7-short2-repeat` | `bf16_i8` | 188.92 | 21.55 | 3.19 | 626.865 | 37.271 | 16.2121 | 939856 |

### Repeated baseline and long-context decode control

A second independent serving pass returned **674.121 tok/s** at eight streams for the three-token baseline and **626.865 tok/s** for the seven-token chain with a four-row short block at two streams. That is a **-7.0%** throughput difference in the paired repeat. The baseline varied from 651.684 to 674.121 tok/s between independent launches, so the small screen-to-screen percentage must not be interpreted as a deterministic model speedup. The repeat matched **4/4** baseline isolated greedy outputs and **8/8** baseline concurrent outputs for the baseline rerun; the seven-token short-block rerun matched **4/4** isolated outputs and **6/8** concurrent outputs.

Unlike the 43,752-token archive test, the second long-context seed generated **40 tokens** after a **26,007-token prompt**. Baseline long-context decode measured **157.28 tok/s** with TTFT **10.375s**; the seven-token short-block arm measured **214.33 tok/s** with TTFT **10.791s**. Generated token IDs were identical across those two long-context arms. Prefill for that same 26,007-token context was about 10.36s versus 10.78s; there is no established TTFT gain. Long-context and concurrency behavior support retaining the production defaults until more repeated matched trials exist.

### Tree-specific multi-stream gating screen

The tree starts with a **13-node** DFlash2 candidate on TP3, KV `bf16` and the extra existing `libr3d` library; its default `draft-short-from` is auto (=2 for trees). The 13-node tree on its own measured **189.13 median isolated tok/s** and **598.536 aggregate eight-stream tok/s**. When screening its own gates:

- `draft-short-from=1` reduced isolated throughput to **148.29 tok/s** but raised eight-stream throughput to **627.659 tok/s**; even that is slower than the production `bf16_i8` depth-3 baseline (651.684 and repeated 674.121 tok/s) and the matched `bf16` depth-3 control (638.922 tok/s), with only 3/4 isolated outputs matching production.
- `draft-max-lanes=4` preserved single-stream throughput (**189.22 tok/s**), but gated out all eight-stream drafts, resulting in **364.598 tok/s** and zero accepted drafts per engine step.
- `draft-min-accept=2.0` dropped isolated throughput to **100.26 tok/s** and eight-stream throughput to **378.830 tok/s**, with 712 acceptance-gated per-sequence steps.

No tree gate provides a one- and eight-stream win under the same production output and KV constraints. The attractive eight-stream recovery from shortening the tree to the four-row block sacrifices the wider tree at single-stream load; it is not a reason to ship the `bf16` switch.

## Greedy output comparison

| Arm | Short greedy outputs vs d3 | Eight concurrent outputs vs d3 | Long-context prefill / TTFT (ms) |
| --- | --- | --- | ---: |
| `n3` | 4/4 | 8/8 | 18151.4 / 18163.8 |
| `n7` | 4/4 | 4/8 | 18441.0 / 18448.6 |
| `n13` | Not served | Not served | — |
| `n15` | Not served | Not served | — |
| `n7-lanes4` | 4/4 | 7/8 | 18478.1 / 18480.8 |
| `n7-accept2` | 4/4 | 6/8 | 18481.9 / 18484.5 |
| `n7-short2` | 4/4 | 6/8 | 18493.9 / 18496.6 |
| `n7-adapt0` | 4/4 | 7/8 | 18315.6 / 18323.7 |
| `n3-bf16` | 2/4 | 7/8 | 18509.9 / 18518.7 |
| `n13-bf16` | 3/4 | 7/8 | 18482.3 / 18484.5 |
| `n15-bf16` | 2/4 | 7/8 | 18440.5 / 18443.1 |
| `n13-i8` | 1/4 | 8/8 | 19093.4 / 19102.2 |
| `n13-bf16-short1` | 3/4 | 7/8 | 18448.9 / 18451.3 |
| `n13-bf16-lanes4` | 3/4 | 7/8 | 18307.5 / 18313.7 |
| `n13-bf16-accept2` | 2/4 | 6/8 | 18358.4 / 18361.0 |
| `n3-repeat` | 4/4 | 8/8 | 17784.3 / 17787.2 |
| `n7-short2-repeat` | 4/4 | 6/8 | 18340.0 / 18346.0 |

Eight-stream parity can depend on batch admission and concurrent numerical paths; differences in this uncontrolled concurrency arm are **not proven model-quality regressions** but are an insufficient basis for a no-regression promotion. Isolated greedy output differences following a KV format change are stronger evidence that the setting is not byte-for-byte equivalent.

## Verdict by Stage 1 option

| Option | Verdict | Action |
| --- | --- | --- |
| Production depth 3, `bf16_i8` | **None** | Retain; current candidate does not beat it across both loads with output parity |
| Depth 7 chain | **Settings possible; reject promotion** | Better one stream, much worse at eight streams |
| Depth 13/15 tree on **production** `bf16_i8` | **Code needed to preserve format** | Missing rank-0/1 GDN tree from default kernel list can be fixed by settings; mixed-KV attention tree rows missing on both architectures |
| Depth 13/15 tree with `bf16` and `libr3d` | **Settings-only functional; reject promotion** | All tree ops declared; lower KV capacity and no throughput win at eight streams |
| Depth 13 tree with `i8` and `libr3d` | **Settings-only functional; reject promotion** | More KV capacity, but isolated greedy token IDs differ |
| `draft-min-accept=2.0` on depth 7 | **Settings-only; reject** | Excessive gating suppresses useful drafts and reduces throughput |
| `draft-max-lanes=4` on depth 7 | **Settings-only; reject** | Reduced work per step but many more steps and lower aggregate throughput |
| `draft-short-from=2` on depth 7 | **Settings-only; conditional** | Declares a four-row, three-token short block at two concurrent streams; preserves most of the eight-stream baseline, but needs repeated no-regression proof |
| `draft-window=adaptive` + `draft-depth0=on` | **Settings-only; reject** | The block head still proposes its full block; adaptive verified prefix with depth zero measured only 395.902 tok/s at eight streams |
| `draft-short-from=1` on 13-node `bf16` tree | **Settings-only; reject** | Eight-stream rate 627.659 tok/s versus 598.536 default, but isolated 148.29 versus 189.13 tok/s and below the `bf16_i8` production baseline at eight streams |
| `draft-max-lanes=4` on 13-node `bf16` tree | **Settings-only; reject** | Eight-stream throughput 364.598 tok/s; drafts gated out |
| `draft-min-accept=2.0` on 13-node `bf16` tree | **Settings-only; reject** | Eight-stream throughput 378.830 tok/s; 712 per-sequence acceptance-gated steps |
| `draft-depth adaptive` for DFlash2 | **None / not applicable** | Separate serial-head depth adaptation cannot change the fixed DFlash2 block length |

## Kernel work only if production mixed KV trees later demonstrate a win

A minimal production-preserving implementation would add `attn_paged_tree` device rows for **`bf16_i8`** with BF16 query, head dimension 256, GQA 6, page 16, q_len up to 16, parent-masked verification, and mixed-KV read/scale handling on **both gfx1100 and gfx1201**. Reuse the existing `i8`/`bf16` tree geometry, support scratch and shape constraints, add card-free row/graph registration tests and live TP3 parity + 1/8-stream checks. For GDN, either load the existing `libr3d` kernel (settings) or port its head-K/V-128 `*_had_tree` row into `libr3d-bc`; do not invent a new recurrent algorithm. Initial engineering estimate: roughly **3–6 days** for two mixed-KV attention paths and **1–2 days** for integration, parity and profiling, excluding any deeper missing preconditions identified by a new graph. That estimate is not a justification to start work: benchmark evidence presently does **not** demonstrate a production win for wide trees.

## Next stage and safety

Do **not** promote a depth or KV format setting yet. First do matched repeated/ABBA runs of depth 3 and depth 7 + `draft-short-from=2` with eight streams, including a long-context prompt that actually emits more than one token, and investigate concurrent greedy-parity drift. Only if a repeatable all-load gain and exact required outputs emerge should the opt-in setting be promoted to **both** production layouts with the serving canary and Gate E. Otherwise keep the original configs and proceed to ENG18 Stage 2 (memory and long sessions). All tests used short owned GPU leases, temporary port 18402, no model or installed-runtime edits, no power overrides beyond `bc-serve`, and stopped only owned processes. The production server remains down.
