# Tuning Radiance Engine

## Integrated expert execution

[ENG29](ENG29.md) tracks a single engine sharing GPUs between tensor-parallel work and whole experts. Start with Qwen4 at 32K. It also holds the design for moving the production layouts to in-engine experts, Flash-Next first. The stage order applies within this track. No production layout changes are scheduled.

1. [Inventory the production control](ENG30.md) and [capture dedicated helper replay](ENG31.md).
2. [Prove one device](ENG32.md), then [share both XTXs](ENG33.md).
3. [Separate attention placement from dense TP3](ENG34.md) and [add the 6900 XT expert pool](ENG35.md).
4. [Prove feature parity under load](ENG36.md) before [Hy4.1 qualification at 1M](ENG37.md).

## Order of all open plans, 30 December 2026

Reviewed on 30 December at the owner's request: first what can close soonest, then the rest by what it gives a user. Each plan carries its number in `order`. A plan that waits for the owner keeps its place; the next one goes on meanwhile.

**1. What closes first**

| Order | Item | What is next |
|---:|---|---|
| 1 | [RUM88](../patching-radiance-upstream/RUM88.md) | Test records written by the runs, the last hand-written figures, the check in CI (bigcherry-2) |
| 2 | [RUM89](../patching-radiance-upstream/RUM89.md) | One place for each text, then home and engine page in a new order (bigcherry-2) |
| 4 | [RSC71](../run-serving-configuration/RSC71.md) | Start time explained; the last reading of the drive on 31 December, then close. Keeping the 48 GiB table in RAM is the owner's choice |
| 6 | [RUM90](../patching-radiance-upstream/RUM90.md) | Trim old builds, then run it with every build (bigcherry-5) |
| 7 | [RUM83](../patching-radiance-upstream/RUM83.md) | One read-only source copy for each pin: two pull requests, no cards (bigcherry-5) |
| 9 | [RUM91](../patching-radiance-upstream/RUM91.md) | Glimmer pictures: a small repair that may take a large picture from minutes to seconds (waits for the owner); three kernel patches to compare again |

**2. Then by benefit**

| Order | Item | What is next |
|---:|---|---|
| 10 | [RSC72](../run-serving-configuration/RSC72.md) | See which card holds how many experts before a start, and state the engine card's share (codex-eng22) |
| 11 | [RSC44](../run-serving-configuration/RSC44.md) | Replays done: the 27B should hold twice as many snapshots, 12 GiB more RAM; waits for the owner |
| 12 | [ENG27](ENG27.md) | Drafts copied from text already seen: up to 6 to 20 % on repeated text such as code edits |
| 13 | [RSC48](../run-serving-configuration/RSC48.md) | Long prompts on Qwen4 with a full cache: about 1 s less. Loses most of its use if Qwen4 moves to three cards; decide after RSC69 |
| 14 | [RSC56](../run-serving-configuration/RSC56.md) | Two pieces of a prompt at once with two XTX as engine: an estimated 3,700 to 4,050 tok/s |
| 15 | [NCK23](../run-nemochonk-tp3/NCK23.md) | NemoChonk replies: time one step again, then decide on the joined exchange |
| 16 | [RUM85](../patching-radiance-upstream/RUM85.md) | ROCm 10.1 against 7.2.4: the repeatable compiler and the kernel comparison need no cards |
| 17 | [RSC70](../run-serving-configuration/RSC70.md) | Flash-Next: the 16/8 cache, no RX 6900 XT, and more than one million tokens; production keeps its settings |
| 18 | [HY01](../run-hy41/HY01.md) | Hy4.1 on the R9700: the test layout is ready; one start shows whether it is worth more |
| 19 | [RUM72](../patching-radiance-upstream/RUM72.md) | BigCherry as a container image: waits for a build machine |
| 20 | [RUM84](../patching-radiance-upstream/RUM84.md) | One command for a new Radiance version: its first use is the next version |
| 21 | [ENG28](ENG28.md) | Tuning the small decode kernels; first the list, without cards |

**Ideas from a community fork, 3 January 2027.** Not in the order yet; its figures are not checked here.

| Item | Expected | Needs |
|---|---|---|
| [ENG40](ENG40.md) | Flash-Next replies about 10 to 20 % faster with a block drafter | Approval for a 1.12 GiB download |
| [NCK30](../run-nemochonk-tp3/NCK30.md) | NemoChonk replies 0 to 7 % faster with a block drafter | Approval for a 1.04 GiB download |
| [ENG41](ENG41.md) | Image encoder on one card: about 4 % more cache on the 27B, 852 MiB on two cards for Qwen4 | Nothing |
| [RSC75](../run-serving-configuration/RSC75.md) | No speed: ends reasoning that repeats itself; first count how often it happens | Nothing |

**Open, but waiting; nobody works on these:**

| Order | Item | Waits for |
|---:|---|---|
| - | [ENG25](../../completed/tuning-radiance-engine/ENG25.md) | Owner approval to resume route recording during a needed Flash-Next start |
| - | [RSC68](../../completed/run-serving-configuration/RSC68.md) | Owner approval to resume layout and helper checks |
| 22 | [RSC67](../run-serving-configuration/RSC67.md) | A question about the cache that only real traffic can answer (owner) |
| 23 | [RUM87](../patching-radiance-upstream/RUM87.md) | A layout that runs two models in one engine; the likely cause is known |
| 24 | [GLM11](../run-glimmer-tp3/GLM11.md) | To be checked again against the kernels of 2.14.0; otherwise a faster RDNA3 kernel from upstream or a fork |
| 25 | [RSC65](../run-serving-configuration/RSC65.md) | The hang to come back; the stall report now names the rank |
| 26 | [RUM57](../patching-radiance-upstream/RUM57.md) | Real prompts that put clearly more than 3 % of routes on the 6900 XT |
| 27 | [HL02](../run-radiance-host-link/HL02.md) | A trace that shows the helper copies as the limit |
| 28 | [ENG24](ENG24.md) | The owner; set aside until GLM11 and others are done, and GLM11 has no end date |
| 29 | [PWR03](../run-power-efficiency/PWR03.md) | The owner's permission for changes to the host |
| 30 | [RWQ01](../patching-radiance-wire-quality/RWQ01.md) | The owner accepting a wire that is not exact |
| 31 | [RUM22](../patching-radiance-upstream/RUM22.md) | A wish for a DeepSeek model again |
| - | [ENG23](../../completed/tuning-radiance-engine/ENG23.md) | Running replies stalling noticeably during long prompts, or a longer run showing that live passes cost steps |

[RUM71](../patching-radiance-upstream/RUM71.md), the fork scan, runs beside all of this and does not close. [ENG22](../../completed/tuning-radiance-engine/ENG22.md) (drafting) closed on 29 December. [RUM78](../../completed/patching-radiance-upstream/RUM78.md) (the fork on both hosts, order 2) closed the same day: 2130.10.0 reached both unattended.

## Earlier

ENG18 is closed. [ENG04](../../completed/tuning-radiance-engine/ENG04.md) is finished, the cache formats are decided. [ENG07](../../completed/tuning-radiance-engine/ENG07.md) went into [RSC48](../run-serving-configuration/RSC48.md) and [ENG10](../../completed/tuning-radiance-engine/ENG10.md) into [RSC44](../run-serving-configuration/RSC44.md). The ranking below is history.

## Priorities from the 22 December 2026 roster

See the [27 configurations, historical baselines and test criteria](../../../evidence/2026-12-22-radiance-feature-review/README.md). Use [ENG18](../../completed/tuning-radiance-engine/ENG18.md) for existing engine features and [RSC39](../../completed/run-serving-configuration/RSC39.md) for shared coverage. These rankings order tests within each objective. Existing model owners retain their work.

| Order | Cache | Throughput |
|---|---|---|
| 1 | Qwen4 TP2 IQ4R full fills at 393216 × 4 then 1048576 × 2 | Done: Glimmer pipelined prefill, [GLM10](../../completed/run-glimmer-tp3/GLM10.md) |
| 2 | Qwen27B long eviction and restore under pressure with [RSC31](../../completed/run-serving-configuration/RSC31.md) | Flash-Next adaptive draft and [ENG21](../../completed/tuning-radiance-engine/ENG21.md) helper wait attribution |
| 3 | Flash-Next equal-slot i8 vs BF16/I8 | Glimmer and Qwen4 DFlash2 policy only where live acceptance warrants it |

NCK13 quality gates Nano promotion independently. Use the existing leased trials and reuse the results for RUM66 where build and workload match. Critical-path attribution moved from ENG01 to ENG21, VTP36 and GLM15. Keep VTP55 tied to measured launch costs and RAD10 independent for correctness.

ENG18 absorbed ENG02 speculation work. Keep the ENG04, ENG07 and ENG10 research separate from current capacity tests. See [Flash-Next execution status](../../../archive/planning/FLASHNEXT_EXECUTION_STATUS.md) for historical evidence and tail sizes.

[ENG23](../../completed/tuning-radiance-engine/ENG23.md) holds the gaps between steps, from the overlap survey of 27 December 2026.
