# NemoChonk Nano IQ8R on three cards: TP3 with attention on the R9700

Status: design written 2026-12-20 from the model's `params.json` and model card, upstream Radiance PR #1394 (closed
upstream as merged by hand; the jack-ti IQ8R page names v2.11.0, plugin ABI 52), PR #1416, PR #1426, the community
IQ8R conversion pages, and a source read of main da66584. Nothing in this document was run by its author. Every
memory, capacity and step-time figure is a model (sizes from the checkpoint layout, rates from the 27B TP3 trace VTP64
and the RSC17 rank ledger, one calibration point from upstream), not a measurement. Plan:
[run-nemochonk-tp3](../planning/active/run-nemochonk-tp3/README.md) (NCK01-NCK09).

## 1. Summary

Serve Mistral's NemoChonk Nano 95B-A7B Preview (IQ8R trunk, MXFP4 routed experts as released, i8 K and V) as one TP3
engine over (XTX, XTX, R9700). The R9700 owns all 16 query heads, the single KV head, the lightning indexer and the
MTP drafter's attention, and is the only rank with a KV pool. The two XTX ranks hold no attention at all; they carry
most of the routed experts and the larger share of the GDP and FFN rows. All 14,848 routed experts (28 layers and
the MTP layer, 512 each) stay in VRAM, so nothing streams from the host pool.

Modelled, against the other layouts that can run:

| layout | experts in VRAM | KV pool | sessions at 262K (i8 KV) | step, 1 stream (MTP, 4 rows) | step, 4 streams at 32K |
|---|---|---|---|---|---|
| **TP3, attention on the R9700 (design)** | all | 19.4 GiB on the R9700 only | **13.6** (3.4 at 1M) | 16.2 ms | 22.9 ms |
| TP3, KV head copied on all three ranks (q 6/6/4) | all | 6.1 GiB on every rank | 4.3 | 16.6 ms | 24.9 ms |
| TP2 on the XTX pair | 55% at 4 sessions | 5.7 GiB a card | 4 (host pool 21 GiB) | 17.0 ms + host cost | 25.4 ms + host cost |
| TP1 on the R9700 | 40% at 4 sessions | 5.7 GiB | 4 (host pool 28.5 GiB) | 23.6 ms + host cost | 43.1 ms + host cost |

The step model puts every layout within about 10% at one stream, because a fixed per-layer cost (launches, small
GEMMs, the three-stream residual) dominates a 7B-active decode step; BigCherry's own Qwen4 IQ4R TP3 run was 17%
slower than TP2 (12.7 against 10.8 ms, #2956 as quoted, raw run not in the evidence folder). The case for TP3 is memory:
no experts on the host link and about three times the KV of any other layout. "+ host cost" is the unmodelled price of
routing to experts in the host pool; it is the first thing the TP1 control (NCK02) measures.

**Goal.** More KV than any two-card or one-card layout, every expert resident, and decode no slower than TP2 on the
XTX pair, at the output of an exact TP1 reference on the R9700.

**Non-goals.** No multi-engine, router or helper-card work (the Qwen4 window showed a helper slower per touched
layer). No new collective: the three-rank chain (rad0016, rad0017, rad0021, rad0032 with rad0033 merged) is used as it
stands. No change to any shipped config. No 6900 XT rank (gfx1030 has no mistrallarge5 rows and no MXFP4 path). No
NemoChonk Flash 422B-A24B: its MXFP4 container is about 241 GiB against about 73 GiB of usable VRAM.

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
  Upstream also has an "IQ8R + int8 LM head" recipe; this design uses it.

**Why "i8 weights" means an IQ8R trunk and MXFP4 experts.** The experts are 90% of the parameters. Re-quantising them
from MXFP4 to int8 gains no accuracy (they were trained at MXFP4) and roughly doubles them to about 89 GiB, which does
not fit the 73 GiB the three cards have. The int8 part is the trunk (GDP, attention, shared expert, dense FFN, latent
input projections) and the LM head, from the released FP8/bf16 tensors.

## 3. Memory model (MiB, modelled)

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

**KV per token** (one copy, whichever rank holds it): 8 attention layers x 520 B (256 i8 K, 256 i8 V, scales) plus
8 x 132 B of FP8 indexer keys, plus the MTP layer's attention, about **5.73 KiB** at i8; about 10.16 KiB at bf16,
which matches upstream's "about 2.1M tokens in 20.5 GiB". GDP state is fixed per session: 32 layers x 24 heads x
128 x 64, fp32 assumed, about 26.7 MiB a session over all ranks, divided by the GDP head shares.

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
| Shared expert rows | 40% | 40% | 20% (width to confirm, NCK01) |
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

Moving experts to the R9700 buys under 1 ms and costs KV, so the design point is the largest split the XTX cards can
hold. 215 a layer leaves each XTX about 80 MiB under its usable line, which NCK07 confirms from the startup ledger.

## 4. Step model (modelled)

Per rank: bytes read a step over an effective rate (XTX 620 GB/s, R9700 520 GB/s, from the 27B VTP64 trace over the
RSC17 weights ledger), plus all-reduce waits (78 a step: 40 mixers, 32 FFNs, MTP; 26 us each at TP2 and 33 us at TP3,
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

## 5. Ownership: attention-free ranks

GLM03 (run-glimmer-tp3) adds `kvfirst` to rad0018's `--tp-ownership` so ranks may share a KV head. NemoChonk needs one
more step: a rank may hold **no** attention. The design spec:

```
kv=0,0,1;kvfirst=0,0,0;q=0,0,16;lk=10,10,4;lv=10,10,4;ffn=4864,4864,2560;emb=0,0,262144
```

with `expert-split: "215,215,82"` on the model (the native whole-expert option, as Qwen4's `128,128`).

New checks, added to GLM03's in `geom_from` (each refused with its reason):

1. `kv[r] = 0` is allowed only with `q[r] = 0`, only when `kvfirst` is given, and only for a plugin that declares
   attention-free ranks (`Geom::attn_free_ok`). At least one rank holds attention.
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

Upstream's plugin runs TP1, TP2 and (with #1416, open) TP4. The page does not say how TP2 splits heads, experts or the
indexer, so NCK01 reads it first. The opt-in then:

- **GDP**: QK, V, beta and gate rows by `lk`/`lv` (head-major in the checkpoint, per #1394), conv weights and state by
  head. `bc_own_linear_heads` already checks a delta-net's shares; GDP's V:K head ratio is 1:1.
- **Attention and indexer**: Q, K, V, O, indexer `wq_b`, `wkw` and the KV store only on attention ranks.
- **Latent MoE**: router and `latent_in` replicated; each rank runs its owned experts on the 768-wide latent; latent
  out applied per rank before the FFN all-reduce (or the reduce moved to the latent if NCK01 shows upstream does that).
  Shared expert by `ffn`-style row shares (a `shx` key if its width differs from the dense FFN's).
- **Dense FFN**: up and down by `ffn`, in whole 256-row blocks so IQ8R scale groups never straddle ranks.
- **Vocabulary**: explicit spans; the head vocabulary-weighted per rad0064, the token table per GLM03's `emb` key.
- **Wide residual**: `wres_read`/`wres_write` per rank on the full hidden, unchanged.
- Calibration stays refused under an uneven split, as in rad0018.

## 7. KV: i8 K and V for sparse MQA

Upstream serves sparse-MQA KV in bf16 only: `kv-cache-dtype` is not wired (fp8 refused, i8 ignored), and a 528-byte
fp8_ds row exists unselected. The constantix fork has a native FP8 KV, not upstream. NCK04 adds i8 K and V (per-token
scale, BigCherry's existing i8 KV convention under rad0048-rad0052) to `kv_store` and `mqa_attn_sparse` in libr4d only,
because only the R9700 holds KV in this layout. Indexer keys stay FP8. Halves KV per token from about 10.16 to 5.73 KiB.
Gate: KLD and top-1 against bf16 KV on the TP1 reference.

## 8. Kernels

| rank | needs | today (upstream 2.11.0) | work |
|---|---|---|---|
| R9700 | sparse MQA at 16 heads, indexer, `dsa_*`, GDP at 4 local heads, MXFP4 MoE, IQ8R GEMMs, i8 head | libr4d rows from #1394 at TP1/TP2 local shapes | i8 KV rows (NCK04); check GDP at 4 heads and GEMM shapes at the TP3 shares |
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

## 10. Risks and open questions

- **Host-pool cost for the two- and one-card layouts.** Upstream gets 130 tok/s at one stream on 2 x R9700 with about
  13 GiB of experts in the host pool, so routing may be skewed enough that TP2 loses little. NemoChonk was trained with
  a load-balancing bias, which argues the other way. NCK02 measures it on the R9700 and settles how much the TP3 case
  rests on residency.
- **Long-context prefill on one attention rank.** The indexer's prefill cost grows with the square of the prompt and
  all of it runs on the R9700. Upstream's 2 x R9700 TTFT is 70 s at 261K; if its TP2 splits indexer heads, TP3 here
  could be up to twice that. NCK08 measures 32K, 128K and 262K TTFT against the TP1 control.
- **Fixed per-step cost at TP3.** The Qwen4 precedent says TP3 can lose to TP2 per step; the design's win is KV.
- **GDP state dtype and size**, shared-expert width, and how upstream's TP2 splits the indexer: NCK01.
- **Greedy drift** reported in #1394 (MTP against non-MTP, and batching) means identity gates use KLD bands, not text.
- **The Preview weights may change**; conversions are pinned by hash in the recipe (NCK02).
- 2.11.0 is not BigCherry's pin. RUM53 moves 2.9.0 to 2.10.1; no 2.11.0 bump item exists yet (RUM59 phase 2 and 3
  are scheduled before it). This group does not bump; it waits for that item.

## 11. Promotion record (to fill on promotion)

**Model:** NemoChonk Nano 95B-A7B Preview, IQ8R trunk + MXFP4 experts + int8 head, TP3 over (XTX, XTX, R9700),
`kv=0,0,1;kvfirst=0,0,0;q=0,0,16;lk=10,10,4;lv=10,10,4;ffn=4864,4864,2560;emb=0,0,262144`, `expert-split 215,215,82`.
**Mechanics:** patch tests and patch-lint pass; lane builds serve. **Activation:** the startup report shows two
attention-free ranks, one KV pool and the expert split. **Identity:** TP3 against the TP1 R9700 reference (bf16 KV and
i8 KV separately), KLD and top-1 inside the 27B TP3 bands (KLD mean 0.00307, p99.9 0.084, top-1 96.80%).
**A/B:** single- and 4-stream decode, prefill at 8K-262K, sessions admitted at 262K and 1M, against TP1 and (if it
exists) TP2 on the XTX pair.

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
