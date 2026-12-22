# What BigCherry releases add to Radiance

One table of the features our releases offer over upstream Radiance. It was written on 2026-12-22 (AEDT) from the
release patch set (`serving-core` in [recipes.toml](../../../../../engines/radiance/recipes.toml)), the shipped
[configs](../../../../../engines/radiance/configs/README.md) and existing records. Nothing was run for it.

Releases are built on Radiance 2.11.0. The "Plain 2.12" column says whether upstream 2.12 has its own version:

- **yes**: upstream has it; our copy goes with the bump.
- **candidate**: an upstream option may replace ours; not compared by a run.
- **no**: upstream has nothing for it.
- **not checked**: the patch is carried into the 2.12 port and nobody has compared it with upstream.

The "Proof" column links the record that supports the feature. A record shows what it measured and no more: several
are correctness or acceptance runs on one layout, not a speed gain. **not measured** means there is no record of the
feature's effect.

Configs: **27B-3** the four three-card Qwen3.8-27B files; **27B-2** `qwen27b-2xtx`; **GL** the two Glimmer files
(**GL-3** the three-card one); **Q4** the three Qwen4 files; **FN-H** the nine Flash-Next files with helpers; **FN-1**
`flashnext-r9700`. A dash means no shipped config turns it on. "Automatic" features have no key.

## Several cards, several GPU generations

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Tensor parallel across generations | RDNA3 and RDNA4 cards share one model | `tp`, `x-bigcherry.ranks` | 27B-3, GL-3 | not checked | [release tests](../../../../evidence/2026-11-24-gate-e-runs/README.md) |
| Uneven split by card | a bigger card holds more heads and rows | `tp-ownership` | 27B-3, GL-3 | no | 27B: [VTP14](../../../../planning/completed/run-dense-27b-virtual-tp/VTP14.md); Glimmer: [GLM04](../../../../planning/completed/run-glimmer-tp3/GLM04.md) |
| Own memory split per card | an uneven dense world pages more cache | automatic | 27B-3, GL-3 | not checked | not measured |
| All-reduce over host memory, three cards | less waiting on the slow PCIe link | `x-bigcherry.tuning.tune-pin` | 27B-3, GL | not checked | [VTP36](../../../../evidence/2026-11-13-vtp36-allreduce/), [pieces A/B](../../../../evidence/2026-11-24-vtp36-pieces-min-ab/) |
| Same draft on every rank | stops a mixed-card GPU fault while drafting | automatic | 27B-3 | not checked | [VTP31](../../../../planning/completed/run-dense-27b-virtual-tp/VTP31.md) (fault found; no A/B of the fix) |
| Overlapped (pipelined) prefill | faster first token on long prompts | `pipelined-prefill` | 27B-3, 27B-2 | not checked | [VTP14](../../../../planning/completed/run-dense-27b-virtual-tp/VTP14.md), [VTP42](../../../../evidence/2026-11-16-vtp42-prefill-governor/README.md) |
| Prefill admission order | a waiting long prompt cannot crowd out the rest | `prefill-governor` | 27B-3 (the two `long` files) | candidate (`busy-prefill-chunk`, `prefill-interleave`, `sched-max-wait-ms`) | [VTP42](../../../../evidence/2026-11-16-vtp42-prefill-governor/README.md) |
| Glimmer overlapped prefill | the same for Glimmer | automatic | GL | not checked | [GLM10](../../../../evidence/2026-12-22-glm10-pipelined-prefill/README.md) |

## Flash-Next helpers (experts on other cards)

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Remote expert helpers | other cards compute experts the engine card cannot hold | `x-bigcherry.helpers` | FN-H | no (upstream's CPU tail is another thing, not compared) | [patch record](../../../../../engines/radiance/patches/rad0002_moe_remote_handoff/SUMMARY.md), [helper layouts](../../../../evidence/2026-12-15-qwen4-helper-layouts/) |
| Combine on the helper | helpers return one summed result | `x-bigcherry.helper.combine` | five of FN-H | no | thread count: [ENG05](../../../../evidence/2026-11-20-eng05-combine-threads/); gain over not combining: not measured |
| Heat seed | the busiest experts are placed first | `x-bigcherry.handoff.heat` | FN-H | candidate (`expert-profile`, `expert-pin-top`) | [RUM36](../../../../evidence/2026-12-07-rum36-engine-first-ownership/) |
| Experts on the engine card too | spare engine memory holds the hottest experts | automatic | FN-H | not checked | [RUM36](../../../../evidence/2026-12-07-rum36-engine-first-ownership/) |
| Live expert moves | placement follows the traffic | on only when a calibration record exists ([how](../LIVE_PLACEMENT.md)) | none by config | candidate (static only) | [quality gate not passed](../../../../evidence/2026-11-22-rhp22-quality-disposition/README.md); speed gain not measured |

## Memory and long conversations

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| `bf16_i8` KV cache on the cards we use | better quality than `fp8`, fewer tokens per GiB | `kv-cache-dtype: bf16_i8` | 27B-3 (three of four), 27B-2, GL (TP2), FN-H (one) | not checked | [27B standard](../../../../evidence/2026-11-29-kv-bf16i8-standard/), [Flash-Next retrieval](../../../../evidence/2026-11-19-eng06-bf16i8/README.md) |
| Host RAM cache sized for you | no MiB number to work out | `x-bigcherry.memory.host-kv-mib: auto` | 27B-3, 27B-2, GL | no | [full-size run](../../../../evidence/2026-12-02-rsc30-ram-cache-fullsize/) (the cache; not the sizing rule) |
| Host pool sized for you | the same for the weight pool | `x-bigcherry.memory.host-pool-mib: 0` | 27B-3, 27B-2, GL | no | not measured |
| Overlap cache method | host copies of entries still in VRAM stay reusable | `kv-cache-method: overlap` | 27B-3, 27B-2 | not checked | [overlap](../../../../evidence/2026-12-01-rsc30-overlap/) |
| Early prefix publication | a second request reuses a prefix still being read | `prefix-cache-early-publish` | 27B-3, 27B-2 | not checked | not measured |
| Host cache integrity check | a corrupted restore is recomputed, never served | `x-bigcherry.memory.kv-tier-verify` | — | not checked | [GPU run](../../../../evidence/2026-11-30-rsc26-tier-verify-gpu/) |
| Host cache fixes and counters | correct restores; shows tokens reused from RAM | automatic | all with a RAM cache | not checked | [restore run](../../../../evidence/2026-11-30-rsc21-tier-restore/); the counters and lost-restore fix: not measured |
| Sessions larger than the pool; growth errors | long sessions start; a clear error when they cannot | automatic | all | not checked | [large sessions](../../../../evidence/2026-11-29-rsc17-large-sessions/), [growth error](../../../../evidence/2026-11-29-rsc18-growth-error/) |

## Kernels and model support

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Our kernel libraries (`libr2d`, `libr3d`, `libr4d` with `-bc`) | tuned rows for low-precision weights on RDNA2, 3 and 4 | `server.kernels` | all | partly (upstream has its own rows) | per row in the [kernel catalogue](../KERNEL_CATALOG.md) |
| Qwen4 device tables | Qwen4 tables stay on the card | automatic | Q4 | not checked | [device tables](../../../../evidence/2026-12-08-qwen4-device-tables/README.md) |
| GDN update without spills | less memory traffic on Qwen4 | automatic | Q4 | not checked | [plugin A/B](../../../../evidence/2026-12-10-kab08-bc-plugin-ab/) |
| int8 and MoE speed changes carried from 2.9.0 | recover decode speed lost in 2.11.0 | automatic | varies | not checked | not measured on the shipped build |
| Launch chaining fixes | decode speed on chained launches | automatic | varies | yes for the upstream change; the extension on top is dropped, not compared | not measured |
| Muse Glimmer reply parser | two tool calls in one reply no longer leak framing | automatic | GL | yes | [patch record](../../../../../engines/radiance/patches/rad0122_muse_channel_parser/SUMMARY.md) (card check) |

## Setup and operation (`bc-serve`)

| Feature | What it does for you | Turned on by | Shipped configs | Plain 2.12 | Proof |
| --- | --- | --- | --- | --- | --- |
| Measured memory plan, stored and reused | later starts skip measuring | automatic on a `bc-serve` start | all | no (plans every start) | [acceptance](../../../../evidence/2026-11-26-rsc02-b-acceptance/); time saved not measured |
| Early refusal | a wrong card set, engine or host size is refused before loading | automatic | all | candidate in part (`--check` reads the file only) | [acceptance](../../../../evidence/2026-11-26-rsc02-b-acceptance/) |
| `explain` | card-free preview of a config | `bc-serve explain` | all | candidate in part (`--check`) | not measured |
| Start, status, stop; helper clean-up | one command each; helpers die with the server | `bc-serve` | all | no (SIGTERM, `/health`) | [acceptance](../../../../evidence/2026-11-26-rsc02-b-acceptance/) |
| Power profiles with restore | undervolt while serving, stock afterwards | `x-bigcherry.power.profile` | GL states `stock`; others take the release default | no | [qualification](../../../../evidence/2026-11-29-power-qualification/), [27B power and speed](../../../../evidence/2026-11-30-27b-power-matrix/README.md) |
| Quality runs with helpers | KL score of a helper layout | `bc-serve quality` | — | candidate without helpers (`--kld-*`) | not measured |
| Release installer and `init` | install a release and get a starting config | `bc-release`, `bc-serve init` | — | no (Docker notes only) | [release tests](../../../../evidence/2026-11-24-gate-e-runs/README.md) |

## Not in releases

Route recording and replay, the step phase trace, stream keepalive and the other diagnostic or experiment patches are
not part of a release build; see the [patch and component catalogue](../ENHANCEMENTS.md). Upstream 2.12 options that
might replace some of them are listed in ENG18 (`docs/planning/active/tuning-radiance-engine/ENG18.md`).

Fleet serving (several models behind one port) is upstream's and is not offered by `bc-serve`; see RSC38.
