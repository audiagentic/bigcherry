# NemoChonk Nano IQ8R on three cards: TP3 with attention on the R9700

Revised 2026-12-21 for the Radiance 2.11.0 pin. [NCK01–12](../planning/active/run-nemochonk-tp3/README.md)
include [TP1 measurements](../evidence/2026-12-21-nck02-tp1-control/README.md). Multi-card capacities and timings remain estimates. Section 10 distinguishes
source findings from the earlier model based on the 27B VTP64 trace, RSC17 ledger and upstream calibration.

## 1. Decision to make

Maximize sustained accepted output tokens/s at each usable context target. Measure how many independent
1,048,576-token sessions can actually fill and generate while meeting quality and latency requirements.
Keep one copy of attention, the indexer, KV and draft attention on the R9700. Compare XTX-only dense work
with three-way dense work inside the same TP3 engine. Keep every routed expert resident across the GPUs.

Start with 204/204/104 experts per layer and BF16 KV. See the [trial guide](../guides/RADIANCE_EXTENSIONS.md).
Odd expert allocations below are historical estimates. The current partitioner requires even shares.
Native FP8 missed the initial quality gate.
The earlier 215/215/82 INT8-head model leaves only about 80 MiB per XTX. Approach it after measuring
peak allocations. Pure XTX TP2 would also change attention placement and force host overflow, so it is
only a secondary control. The required fourth-card trial adds a 6900 XT helper outside the collective.
Keep the three-card default unless the helper improves measured throughput or useful capacity.

The scope is Nano 95B-A7B Preview. Existing serving profiles stay unchanged.

## 2. Model facts used

From `params.json` (read through the model page, not downloaded) and the model card:

- 72 sublayers in the pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`: 32 GDP
  (gated DeltaProduct) mixers, 8 sparse-MQA attention mixers (positions 5, 12, 21, 30, 39, 48, 57, 64), 28 latent-MoE
  FFNs and 4 dense FFNs. Upstream calls these 40 blocks. Hidden 3,072; three-stream wide residual.
- Attention: 16 query heads, **1 KV head**, head dim 256, no RoPE ("nope"); DSA lightning indexer with 4 heads of 128
  selecting the top 2,048 tokens, FP8 indexer keys.
- GDP: 24 QK heads of 128, 24 V heads of 64, 3 Householder steps, conv kernel 4, Mamba2 output gate.
- MoE: 512 routed experts, top 10, one shared expert; experts work in a 768-wide latent with hidden 4,096, squared
  ReLU, no gate; normalized-sigmoid routing with a load-balancing bias. Routed experts were trained with MXFP4 fake
  quantisation and ship as MXFP4 (`fp4_e2m1 x e8m0`, blocks of 32).
- Dense FFN hidden 12,288 (squared ReLU, tanh clamp 16). Vocabulary 262,144, untied, logits in fp32.
- MTP: one MoE layer with its own sparse attention, depth 3. Pixtral vision tower, 30 layers, hidden 2,048.
- Containers: native (bf16 trunk) 58.79 GiB; IQ8R trunk with MXFP4 experts 56.09 GiB (1337Hero conversion page).
  Upstream also has an "IQ8R + int8 LM head" recipe; NCK02 compares it to the available IQ8R container with a BF16 head.

**Why "i8 weights" means an IQ8R trunk and MXFP4 experts.** The experts are 90% of the parameters. Re-quantising them
from MXFP4 to int8 gains no accuracy (they were trained at MXFP4) and roughly doubles them to about 89 GiB, which does
not fit the 73 GiB the three cards have. The int8 part is the trunk (GDP, attention, shared expert, dense FFN, latent
input projections) and the LM head, from the released FP8/bf16 tensors.

## 3. Original INT8-head and symmetric i8 cache model (MiB, estimates only)

Weights with the vision tower in host RAM and the int8 head:

| part | MiB | placement |
|---|---|---|
| Routed experts, 29 MoE layers (28 + MTP) x 512 | 48,435 (3.26 a expert) | whole experts per rank (`expert-split`) |
| Trunk int8 (GDP, attention, shared expert, dense FFN, latent in, MTP) | 2,816 | split by rank shares |
| LM head int8 | 780 | vocabulary span by rank share (rad0064) |
| Token table bf16 | 1,536 | whole on the R9700 (gather only) |
| Unquantised bf16 (router, latent out, MTP `eh_proj`, norms) | 270 | replicated, with other per-rank copies about 300 a rank |
| **Total** | **53,837 (52.6 GiB)** | against 56.09 GiB container minus about 3 GiB tower and 0.75 GiB head saving |

The expert size is calibrated to the two container sizes (native minus IQ8R gives the bf16 trunk, the rest is
experts and tower); the split between trunk parts is from the tensor shapes. Usable per rank, from the RSC17 ledger,
less arena, staging, queues, scratch, margin and 800 MiB of activation workspace (assumed): XTX 22,228, R9700 30,495.

**Historical estimate, superseded by section 7 for admission. KV per token** (one copy, whichever rank holds it): 8 attention layers x 520 B (256 i8 K, 256 i8 V, scales) plus
8 x 132 B of FP8 indexer keys, plus the MTP layer's attention, about **5.73 KiB** at i8; about 10.16 KiB at bf16,
which matches upstream's "about 2.1M tokens in 20.5 GiB". GDP state is fixed per session: 32 layers x 24 heads x
128 x 64, fp32 assumed, about 27.1 MiB a session over all ranks, divided by the GDP head shares.

**The single KV head is what decides the layout.** With one KV head, every rank that runs attention must hold the
whole KV of every session. TP2 holds it twice, TP3 with copies three times. Putting all attention on one rank holds it
once, on the card with the most free memory.

### Design point, per rank

| | XTX0 (rank 0) | XTX1 (rank 1) | R9700 (rank 2) |
|---|---|---|---|
| Kernel library | libr3d-bc (gfx1100) | libr3d-bc (gfx1100) | libr4d (gfx1201) |
| Query heads / KV head / indexer | none | none | 16 / 1 / 4 heads |
| GDP QK and V heads | 10 | 10 | 4 |
| Dense FFN rows (blocks of 256) | 4,864 (19) | 4,864 (19) | 2,560 (10) |
| Shared expert rows | 1,536 | 1,536 | 1,024 |
| Routed experts a layer | 215 | 215 | 82 |
| LM head vocabulary | 40% | 40% | 20% |
| Token table | none | none | whole |
| Weights | 21,976 | 21,976 | 10,515 |
| KV pool | none | none | 19,894 (13.6 sessions at 262K, 3.4 at 1M) |
| GDP state reserve, 16 sessions | 171 | 171 | 85 |

Expert split sweep (XTX experts a layer, modelled):

| split | R9700 KV (MiB) | sessions at 262K | step, 1 stream | step, 4 streams at 32K |
|---|---|---|---|---|
| 215/215/82 (design) | 19,894 | 13.6 | 16.2 | 22.9 |
| 205/205/102 | 18,002 | 12.3 | 16.1 | 22.5 |
| 195/195/122 | 16,110 | 11.0 | 16.0 | 22.1 |
| 185/185/142 | 14,218 | 9.7 | 15.9 | 21.6 |
| 170/170/172 | 11,380 | 7.8 | 15.9 | 22.7 |

Treat the sweep as a sensitivity estimate. Recompute with actual head dtype, allocation strides, MTP,
GDP, staging and high-water scratch before comparing admissions. Never count fractional sessions.

## 4. Step model (modelled)

Per rank: bytes read a step over an effective rate (XTX 620 GB/s, R9700 520 GB/s, from the 27B VTP64 trace over the
RSC17 weights ledger), plus all-reduce waits (original assumption of 78 a step: 40 mixers, 32 FFNs, MTP; 26 us each at TP2 and 33 us at TP3,
from the 27B trace), plus a fixed per-step cost of 8.55 ms calibrated so that TP2 on the XTX pair at one row equals
upstream's 68 tok/s without speculation on gfx1100 (#1394 thread). That fixed term carries everything not modelled,
including TP2's own host-pool cost, so it flatters the host-pool layouts.

- Routed-expert bytes a step assume uniform routing: 10, 39 and 139 distinct experts a layer at 1, 4 and 16 rows
  (946, 3,675 and 13,109 MiB over all ranks). Each rank reads its owned share. Real routing is skewed, so NCK08 places
  experts by stored heat (the RHP heat tools) so the hot ones are spread across ranks.
- The R9700 also reads the indexer keys over the whole context (8 x 132 B a token a stream) and the 2,048 selected
  K/V rows. At 4 streams of 262K that is about 1.2 GB a step, still under the XTX ranks' expert reads.
- Per-rank bandwidth time at the design point, 4 rows: XTX 5.12 ms, R9700 3.43 ms (8K) to 3.95 ms (262K).
  At 16 rows: XTX 11.82 ms, R9700 6.92 to 8.79 ms.

What the model cannot see: the fixed cost on a mixed-arch TP3 world, the XTX's MXFP4 GEMM speed (upstream's gfx1100
port has not published decode timings beyond the 68 and 121 tok/s points), and how often routing lands on cold experts.

## 5. Ownership and compute comparisons

All columns below use rank order XTX0/XTX1/R9700. GDP shares apply to both QK and V.
Use separate shared-expert spans. Rows sum to 12,288 dense and 4,096 shared.

| Candidate | GDP heads | Dense FFN rows | Shared rows |
|---|---|---|---|
| XTX pair | 12/12/0 | 6144/6144/0 | 2048/2048/0 |
| Light R9700 | 11/11/2 | 5632/5632/1024 | 1792/1792/512 |
| Weighted baseline | 10/10/4 | 4864/4864/2560 | 1536/1536/1024 |
| Quarter share | 9/9/6 | 4608/4608/3072 | 1536/1536/1024 |
| Near even | 8/8/8 | 4096/4096/4096 | 1280/1280/1536 |

First change dense rows alone between the pair and weighted cases. Then cross GDP and shared work
independently. Keep vocabulary, expert IDs, KV allocation, batch, prompts and draft depth fixed.
Validate projection alignment before running each point. Record any unsupported shapes.
A zero share skips local weights, state and launches while preserving collective participation.
The R9700 still runs attention and its routed experts in the pair case.

### Attention-free ranks

GLM03 (run-glimmer-tp3) adds `kvfirst` to rad0018's `--tp-ownership` so ranks may share a KV head. NemoChonk needs one
more step: a rank may hold **no** attention. The design spec:

```
kv=0,0,1;kvfirst=0,0,0;q=0,0,16;lk=10,10,4;lv=10,10,4;ffn=4864,4864,2560;shx=1536,1536,1024
```

with `expert-split: "204,204,104"` in the nck06-tp3 experiment. Embedding and output
tables keep default sharding. The first implementation requires positive even GDP spans.
The remaining design below includes goals beyond this experiment.

New checks, added to GLM03's in `geom_from` (each refused with its reason):

1. `kv[r] = 0` is allowed only with `q[r] = 0`, only when `kvfirst` is given, and only for a plugin that declares
   attention-free ranks (`Geom::nck_owned_ok`). At least one rank holds attention.
2. An attention-free rank allocates no KV pool, pages no tokens and has no attention or indexer weights. rad0029's own
   split and admission count only attention ranks; GDP state is still checked on every rank (rad0018 limit N5).
3. A layer whose attention is all on other ranks contributes zeros to the attention all-reduce, so the reduce stays
   M x hidden on every rank and the chain is unchanged (it becomes a broadcast from the R9700 in effect).
4. The MTP drafter's attention follows the same owner; its MoE follows `expert-split`.

The fallback arm in the A/B (copies on every rank) needs GLM03 alone: `kv=1,1,1;kvfirst=0,0,0;q=6,6,4;...`. It is
worse on KV by construction (three copies) and needs the sparse-attention and FP8 indexer rows on gfx1100.

**Where the patch lives.** A new package above the GLM03 package, requiring it. If GLM03 has not landed when NCK05
starts, NCK05 waits; it does not fork the parser.

## 6. Plugin opt-in (mistrallarge5)

The plugin accepts TP1, TP2 and TP4. NCK06 must opt into TP3, uneven expert windows, empty attention
ranks, per-rank GDP state and independent dense and shared spans. Apply the following ownership rules.

- **GDP**: QK, V, beta and gate rows by `lk`/`lv` (head-major in the checkpoint, per #1394), conv weights and state by
  head. `bc_own_linear_heads` already checks a delta-net's shares; GDP's V:K head ratio is 1:1.
- **Attention and indexer**: Q, K, V, O, indexer `wq_b`, `wkw` and the KV store only on attention ranks.
- **Latent MoE**: replicate router and latent input. Preserve the existing 768-wide reduce before norm and
  latent output. Assign whole experts by prefix sums and the 4,096-wide shared expert by independent rows.

- **Dense FFN**: up and down by `ffn`, in whole 256-row blocks so IQ8R scale groups never straddle ranks.
- **Vocabulary**: explicit spans; the head vocabulary-weighted per rad0064, the token table per GLM03's `emb` key.
- **Wide residual**: `wres_read`/`wres_write` per rank on the full hidden, unchanged.
- Calibration stays refused under an uneven split, as in rad0018.

## 7. Cache decision at 1M

Use native FP8 first. The plugin selects BF16 or FP8 for the trunk. NCK04 must add sparse store,
gather, verify, prefill and sizing for BigCherry's asymmetric `bf16_i8`. The rad0048 contract gives
512 bytes of keys, 256 bytes of values and 16 bytes of scales. The separate lightning indexer stays FP8.
Higher precision keys may improve attention scores among selected tokens. They cannot restore omitted tokens.

Assume eight trunk layers, nine 132-byte index rows and one BF16 MTP core row. At 1,048,576 tokens
the payload in GiB is (8 × core bytes + 9 × 132 + 1024) / 1024.

| Trunk cache | Core bytes | GiB per 1M | Whole sessions in an illustrative 19.4 GiB pool |
|---|---:|---:|---:|
| BF16 | 1024 | 10.16 | 1 |
| BF16 K / INT8 V | 784 | 8.29 | 2 |
| Native FP8 | 528 | 6.29 | 3 |

These are payload ceilings before paging and reserves. Verify MTP metadata and actual strides.
At identical MTP settings, mixed precision costs exactly 2 GiB more per 1M than native FP8.
Prefer mixed precision if it recovers reproducible long-context quality loss within the session budget.
Use BF16 as the reference. Test depth, distractors and multi-hop retrieval at matched lengths, logging
index selections, draft acceptance and output quality. Symmetric i8 is a follow-up if evidence warrants it.

## 8. Kernels

| rank | needs | today (upstream 2.11.0) | work |
|---|---|---|---|
| R9700 | sparse MQA at 16 heads, indexer, `dsa_*`, GDP at 4 local heads, MXFP4 MoE, IQ8R GEMMs, i8 head | libr4d rows from #1394 at TP1/TP2 local shapes | native FP8 qualification and mixed rows (NCK04); check GDP at 4 heads and GEMM shapes at the TP3 shares |
| XTX | GDP update and chunk at 10 heads, MXFP4 MoE decode and prefill, `relu2_clamped`, `wres_*`, router top-10 sigmoid, latent RMS norm, IQ8R GEMMs at K = 3,072, i8 head span | not in #1394; a community port (11 ops, filed around #1426) is not merged | port the non-attention ops to libr3d-bc (NCK03); carry #1426 (`moe_gemm_mxfp4a8` honours `a_group` 32, E8M0 code 0 is 2^-127) |
| XTX | sparse MQA, FP8 indexer | not needed in the design | only for the fallback arm |

Keeping attention off the XTX ranks matters for the port: gfx1100 has no FP8 WMMA, so the FP8 indexer and its
quantiser are the hardest rows to port, and the design never runs them there.

## 9. Collectives and mixed architecture

TP3 over (gfx1100, gfx1100, gfx1201) is the 27B's world: rad0016 per-rank code selection, rad0017 shared rendezvous,
rad0098 explicit rank arch, rad0021 link-weighted two-shot (the R9700 sits behind a Gen4 x4 root port), rad0032.
Decode reduces are M x 3,072 bf16 (under 100 KB at 16 rows), the even one-shot. #1416's four-rank fence and shuffle
fixes are for four ranks; NCK07 checks whether any applies at three. Upstream #1357 (TP2 `all_gather` writing rank 1's
vocabulary half past a one-row buffer) is in 2.11.0 and must stay in any manual merge. rad0028 covers rank-consistent
block drafts; MTP drafts come from gathered logits, so NCK07 checks draft identity across the mixed world.

## 10. Source findings and fourth-card experiment

NCK01 checked Radiance v2.11.0 commit `127f164786e107d2c93c7021d9711db1c06a4a43`.
Plugin paths below are relative to `arch/mistrallarge5/`. These are source checks. Device qualification
belongs to NCK02, NCK03 and NCK10.

| Question | Finding | Tag location |
|---|---|---|
| ABI and draft gather | ABI 52. Gather reserves world × draft top-R pairs. The snapshot cannot establish PR ancestry. | `abi/rad_abi.h:23`, `mistrallarge5.cpp:561–568` |
| TP2 attention | Query spans differ, the sole KV head and indexer replicate. TP3 fails the world gate and even split. | `rad_block_sdsa.h:40–43,213–217,248–258`, `mistrallarge5.cpp:632–644` |
| GDP | Per layer 24 × 128 × 64 FP32 values and 3 × 24 × (128 + 3 × 128 + 3 × 64) BF16 convolution values. Total 27.09375 MiB per sequence for 32 layers. | `rad_block_gdp.h:46–48,88–103,191–197` |
| Shared and dense | Independent 4096 and 12288 widths. The shared arm would replicate at TP3. | `mistrallarge5.cpp:195`, `rad_block_latent_moe.h:96–105,138–140` |
| Routed reduction | Sum 768-wide contributions before RMSNorm. Even windows only. Expert encoding is restricted to MXFP4. | `rad_block_latent_moe.h:14–18,30–36,380–389,424–445` |
| Host misses | GPU reads pinned host weights over PCIe unless already staged. Optional CPU tail handles rotated INT8 only. | `core/runtime/xprefetch.h:4–12`, `core/runtime/cputail.h:1–9` |
| Cache | BF16 or FP8 core, 132-byte index, separate MTP override. The released IQ8R metadata requests FP8 trunk and BF16 MTP. | `mistrallarge5.cpp:175–177,590–598,659–672`, `rad_block_sdsa.h:81–82,267–288,349,451` |

**NCK03 inventory.** Compare `libr3d/r3d_rows.cpp:2426–2430` with `libr4d/r4d_rows.cpp:4696–4700,5363–5372`
and the NCK03 row list. gfx1100 needs GDP update/chunk and gate, wide residual and clamped squared-ReLU
paths. Verify fused rows and MTP separately. The existing gfx1100 MXFP4 kernel assumes one activation
scale per 128 and maps E8M0 zero to 0x00200000 (`libr3d/r3d_moe_gemm_mxfp4a8.hip:44–46,143–145`).
NemoChonk requires group 32 and 2^-127 (0x00400000). Check both projections. The original IQ8R
container uses 256-wide GDP output groups. Ten V heads give K=640, which cannot split these groups.
Use the 128-wide head recipe for that arm. Eleven and nine heads also split 128-wide groups and
require a separate alignment solution. Record the refusal before trying those points.

NCK10 reuses remote handoff, heat placement and native execution. Verify gfx1030 MXFP4, ungated
clamped squared ReLU and latent combination before timing. Send the 768-wide latent and merge weighted
contributions once before normalization. Keep hot routes local initially. Compare cold-first, concentrated
layers and heat-balanced maps at off/2/4/6/8 GiB, capped by available experts. Start with R9700 ownership.
Measure actual unique bytes freed after staging, then allocate KV. Fixed handoff costs can dominate even
for cold experts, as seen in the [Qwen4 results](../evidence/2026-12-16-qwen4-iq8r-layouts/README.md).
Measure layer touches, transfer waits and host routes. Do not count helper capacity twice.

## 11. Promotion record (pending NCK11)

Use matched ABBA comparisons with fixed cache first, then measure maximum sustainable concurrency.
Report model and build hashes, actual spans and cache formats, quality against TP1, TTFT, p95 token latency,
accepted output tokens/s, prefill speed, peak memory and simultaneous completed sessions. Include full
1M fills with generation space reserved and unique prompts. Publish both the fastest passing layout and
any distinct higher-capacity layout with its latency cost. Keep three cards on ties.

## Sources

- Model: [NemoChonk Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and its
  `params.json`; [reference implementation README](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/README.md).
- Upstream Radiance: [PR #1394](https://codeberg.org/StillDeadcode/radiance/pulls/1394) (mistrallarge5),
  [PR #1416](https://codeberg.org/StillDeadcode/radiance/pulls/1416) (TP4), [PR #1426](https://codeberg.org/StillDeadcode/radiance/pulls/1426) (gfx1100 MXFP4).
- Conversions: [1337Hero native and IQ8R](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance) (sizes, 2 x R9700
  TP2 numbers), [jack-ti IQ8R](https://huggingface.co/jack-ti/NemoChonk-Nano-95B-A7B-Preview-Derisked-iq8r-radiance) (states v2.11.0, plugin ABI 52;
  a modified "derisked" checkpoint, not used here).
- main da66584: [Glimmer TP3 design](glimmer15-tp3-copied-kv-head.md), [Qwen4 IQ8R multi-card](radiance-qwen4-iq8r-multicard-20261216.md),
  `engines/radiance/patches/rad0018`, `rad0021`, `rad0029`, `rad0064`, `rad0098`, `rad0099`, `rad0101` READMEs,
  `engines/radiance/configs/qwen4-tp2-xtx-iq8r.yaml`; evidence `2026-11-29-rsc17-large-sessions`, `2026-12-01-vtp64-tp3-critical-path`.
