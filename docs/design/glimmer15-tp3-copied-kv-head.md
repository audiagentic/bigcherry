# Glimmer 1.5 IQ8R on three cards: TP3 with a copied KV head

Status: design written 2026-12-20 from a source read of main e5c75ad, the rad0018/0019/0021/0028/0029/0064 packages,
upstream Radiance PR #1433, PR #1445 and issue #1482. Nothing in this document was run by its author. Every speed and
capacity figure is a model scaled from the 27B TP3 critical-path trace (VTP64) and rank ledger (RSC17), not a
measurement. Plan: [run-glimmer-tp3](../planning/active/run-glimmer-tp3/README.md) (GLM01-GLM08).

## 1. Summary

Serve Muse Glimmer 1.5 30B (IQ8R weights, i8 K and V) as one TP3 engine over (XTX, XTX, R9700). The R9700 owns KV
head 1 and its 16 query heads; each XTX holds a full copy of KV head 0 and 8 of its query heads. Modelled: about
21.2 ms a decode step and 13.3 sessions at 262K, against 27.4 ms and 8.1 for TP2 on the XTX pair.

**Goal.** Faster single-stream decode and more KV than TP2 on the XTX pair, at the same output as an exact TP2
reference (KLD and top-1 inside the 27B TP3 promotion bands).

**Non-goals.** No multi-engine or router work. No new collective: the three-rank chain (rad0016, rad0017, rad0021,
rad0032/0033) is used as it stands. No change to any shipped 27B, Flash-Next or Qwen4 config. No 6900 XT rank.

**Model facts used** (model card and the IQ8R conversion page): 52 layers, 39 sliding-window (2,048 tokens) and 13
global in a 3:1 pattern; hidden 6,656; 32 query heads, 2 KV heads, head dim 128 (GQA 16), gated attention; FFN 19,968
(78 blocks of 256); vocabulary 202,048; vision tower about 1.8B parameters bf16 (3.35 GiB); DFlash2 drafter with 5
window layers, 32 query and 8 KV heads, up to 15 drafts. The IQ8R file is 34.04 GiB.

## 2. Layout

Every rank holds exactly one KV head, so every rank pages the same 3.35 KiB a token; the two XTX ranks set the token
count. Rank order follows `--rank-devices`.

| | XTX0 (rank 0) | XTX1 (rank 1) | R9700 (rank 2) |
|---|---|---|---|
| Kernel library | libr3d-bc (gfx1100) | libr3d-bc (gfx1100) | libr4d (gfx1201) |
| KV head held | 0 (copy) | 0 (copy) | 1 |
| Query heads | 0-7 | 8-15 | 16-31 |
| Local GQA | 8 | 8 | 16 |
| FFN rows (blocks of 256) | 7,424 (29) | 7,424 (29) | 5,120 (20) |
| Drafter query / KV heads | 8 / 2 | 8 / 2 | 16 / 4 |
| Vocabulary rows | about a third | about a third | about a third |
| Vision tower | host RAM | host RAM | host RAM |
| Weights (MiB) | 11,237 | 11,237 | 9,649 |
| KV pool (MiB) | 11,791 | 11,791 | 21,613 before the rad0029 cut |
| Bytes read a decode step (GB) | 10.87 | 10.87 | 9.21 |
| Modelled step at 8K (ms) | 17.6 | 17.6 | 17.8 |

With all-reduce waits and launch gaps (3.4 ms at TP3, scaled from VTP64) the step is about 21.2 ms at 8K and 22.0 ms
at 128K. TP2 on the XTX pair models at 27.4 and 28.1 ms (15,853 MiB weights, 7,175 MiB KV pool a card).

**Why 29/29/20 FFN blocks.** It is the split where the slowest rank is fastest, using the 27B's effective rates (XTX
about 620 GB/s, R9700 about 520 GB/s: VTP64 compute time over the RSC17 weights ledger).

| FFN blocks (XTX/XTX/R9700) | Step at 8K (ms) | Sessions at 262K |
|---|---|---|
| 30/30/18 | 21.5 | 13.0 |
| 29/29/20 (design point) | 21.2 | 13.3 |
| 28/28/22 | 22.4 | 13.7 |
| 27/27/24 | 23.6 | 14.0 |
| 26/26/26 | 24.7 | 14.3 |

The split is configuration (the model's `tp-ownership` key), so the GLM07 sweep needs no rebuild.

Sessions with the tower on the cards instead of host RAM: 9.5 at 262K (TP2: 4.2). If window layers keep the whole
context (section 4, open): 3.4 (TP2: 2.1).

**Token table on the R9700 (optional, GLM08).** The bf16 token table is 2.69 GB and costs almost nothing a step (a
lookup is a gather). Holding all of it on the R9700 frees about 855 MiB on each XTX: 14.3 sessions at 262K at the same
step time.

## 3. Ownership spec: a copied KV head

Add one optional key, `kvfirst`, to rad0018's `--tp-ownership`. It gives each rank's first KV head explicitly, so two
ranks can hold the same head. Without it every rank's first head is the prefix sum of the `kv` shares, as today.

```
kv=<n,..>;ffn=<n,..>[;q=<n,..>][;kvfirst=<n,..>][;lk=<n,..>;lv=<n,..>]
```

The Glimmer layout:

```
kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120
```

Checks added to `geom_from`, each refused with its reason:

1. `kvfirst` has one entry a rank, each with `kvfirst[r] + kv[r] <= n_head_kv`.
2. Every model KV head is held by at least one rank. With `kvfirst` the `kv` shares may sum to more than `n_head_kv`;
   without it they still sum to it exactly.
3. `q` is required when `kvfirst` is given (no default from `kv`) and sums to `n_head`.
4. Query heads stay prefix sums of `q`. Rank r's query range lies inside the groups of its KV heads,
   `[kvfirst[r] * G, (kvfirst[r] + kv[r]) * G)` with G = 16, and touches every KV head it holds (no idle copy).
5. Ranks holding the same KV head split its group into disjoint query ranges; all ranks cover all query heads once.

**What each rank computes.** A rank holding a copied head computes the full K and V projection for it, its RoPE and K
norm, and stores them in its own pool. The two XTX ranks run the same arithmetic on the same architecture, so their
copies are bit-identical. Q, gate and O use only the rank's own query heads; O's partial sums go into the existing
all-reduce, still M x hidden on every rank. The duplicated K/V projection costs each XTX about 1.75 MB a layer, about
0.15 ms a step.

**Relation to upstream PR #1445.** #1445 adds a KV-head replication span when `world > n_head_kv`, with even shares.
`kvfirst` is the uneven form of the same span. If #1445 is in the bump candidate, the patch sets its per-rank KV
index from `kvfirst` and carries only the checks; otherwise it carries the span and is reduced when #1445 lands.

**Geom.** `own_kv_first[]` beside rad0018's per-rank first heads and its `own_kv_split` / `own_ff_split` shares, and
a flag `kv_copied` set when two ranks share a head. Blocks read a rank's KV head from `own_kv_first`. A drafter scales
from the query split when `kv_copied` is set (section 4).

**Optional `emb` key.** `emb=0,0,202048` sets `token_embd`'s vocabulary span apart from the output head's. Ranks with
no rows contribute zeros to the embedding all-reduce. Refused for a plugin that ties the token table to the head.

## 4. Plugin, drafter, KV and all-reduce

### Glimmer plugin opt-in

Only `qwen35_bf16` (rad0018) and `qwen35_fp8` / `qwen35_w8a8` (rad0019) set `Geom::tp_owned_ok` today. The new patch
opts `museglimmer` in for its IQ8R path:

- **Attention** (gated): Q and gate rows by the rank's query range; K and V rows by `own_kv_first`; O columns by the
  query range. Q/K norm and RoPE are per head and unchanged.
- **FFN**: gate, up and down by `own_ff_split`, in whole 256-row blocks so IQ8R scale groups never straddle ranks
  (#1445's block-aligned uneven split).
- **Vocabulary**: explicit spans for `token_embd` and the output head. The IQ8R head is vocabulary-weighted, so this
  follows rad0064 (token table and id-to-row map spans; width classes shard by rows).
- **Calibration** stays refused under an uneven split, as in rad0018.

### Drafter (DFlash2)

8 KV heads for 32 query heads (GQA 4) split without copies: 8/2, 8/2 and 16/4, local GQA 4 on every rank. Under
rad0019 a drafter scales from `own_kv_split`, which here is 1/1/1; with `kv_copied` set it scales from the query split
(8:8:16) instead, and its FFN from `own_ff_split` rounded to its own blocks. rad0028 (rank-consistent block drafts)
already covers `museglimmer` and is required: gfx1100 and gfx1201 ranks round the selector's scores differently.

### KV allocation

- Per rank per token: 13 global layers x one head x 264 B (i8 K and V with scales) = 3.35 KiB. Window layers:
  39 x 2,048 x 264 B, about 20 MiB a session if they page only their window. Drafter: 5 x 2,048 x 264 B x its KV
  heads (5-10 MiB).
- Every rank's per-token cost is equal, so rad0029's own split sets the common token count from the XTX pools and
  cuts the R9700's pool to it. About 9.6 GiB of the R9700 stays free (GLM08's token table or tower).
- Admission and KV tiers are checked per rank (rad0018 limit N5), never with rank 0 as a proxy.
- **Open (GLM01):** whether Glimmer's window layers page only 2,048 tokens. If they keep the whole context the cost
  is 13.41 KiB a token and 262K capacity falls to 3.4 sessions (TP2: 2.1).

### All-reduce

Two all-reduces a layer plus the drafter's, each M x 6,656 bf16. A decode or verify step (M up to 16) is about
213 KB, under the 262,144-element weights floor, so it runs the even one-shot as at TP2. Prefill uses rad0021's link
weights: the R9700 behind its Gen4 x4 root port owns no shard. The chain rad0016, rad0017 and rad0032 (rad0033 merged
into it under RUM53) is used unchanged. The modelled 3.4 ms a step of waits and gaps at TP3 (2.7 ms at TP2) comes
from the 27B trace before the two-shot patches and is the least certain input.

### Vision tower

`vision.vision_tower_placement=ram` keeps the 3.35 GiB tower in host memory, as the capacity figures assume. Image
and video first-token time is then unmeasured. A tower on the R9700 alone, with its output broadcast, needs a
single-rank tower mode Radiance does not have.

## 5. Kernels

The R9700 rank needs nothing new: libr4d has the h128 GQA16 rows and #1433 adds their prefill KV split. All new
kernel work is gfx1100 at local GQA 8, restored the RCS29 way (tag `rcs29-libr3-restore`, class A into libr3d-bc,
added to `EXPECTED_ROWS`).

| Path on the XTX ranks | Row | Today | Work |
|---|---|---|---|
| Global decode and 16-token verify | `attn_decode_h128_gqa8_i8` | dropped in RCS29 | restore; check `q_len` reaches 16 |
| Global verify, if the decode row stops below 16 | `attn_qrow_h128_gqa8_i8_bc` | removed by RUM32 D3-2b slice 1 (restore a39968958) | restore |
| Window decode and verify | `attn_decode_h128_gqa8w_i8_bc` | in libr3d-bc, `q_len <= 8` | extend to `q_len <= 16` |
| Global prefill | `attn_prefill_h128_gqa8_i8` | dropped in RCS29 | restore |
| Window prefill | `attn_prefill_h128_gqa8w_i8` | dropped in RCS29 | restore |
| Drafter, GQA 4, window, `q_len <= 16` | `attn_decode_h128_gqa4_*_bc` | in libr3d-bc for fp8 and bf16 KV | check the drafter's KV format |
| Dense IQ8R GEMMs at K = 6,656 | the 27B q8 i8 rows | built for the 27B shapes | check FFN N 7,424; Q and gate N 1,024; K and V N 128; O and down K 1,024 and 7,424 (#1482: #1439 does not cover 6,656) |
| Logits | `logits_gemm_i8_bc` | in libr3d-bc (accepted difference, RCS29) | none |

The extended window row is the one real kernel change. Its acceptance is the unit harness: resources, bit-identical
output against the restored global row on a window-free case, replay against libref, timing at q_len 1, 8 and 16.

## 6. Risks and open questions

- **Window cache size** (largest): ring of 2,048 or whole context; 13.3 against 3.4 sessions at 262K. GLM01.
- **All-reduce waits at TP3.** Near 5 ms a step instead of 3.4 cuts TP3's lead over TP2 from about 6 ms to about 4.5.
- **R9700 rate.** 520 GB/s is from the 27B at a different GQA; a slower R9700 moves the balance toward 30/30/18.
- **Draft acceptance.** 28.63% in the uploader's test; step-time comparisons do not depend on it.
- **Mixed-arch identity.** rad0028 covers draft selection; the KLD gate against TP2 catches the rest.
- **Image and video first-token time** with the tower in host RAM: unmeasured.
- **#1433 and #1445 are open upstream**, carried as patches until merged, then archived whole.

## 7. Promotion record (to fill on promotion)

**Model:** Muse Glimmer 1.5 30B IQ8R, TP3 over (XTX, XTX, R9700), `kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120`.
**Mechanics:** patch tests and patch-lint pass; lane builds serve. **Activation:** the startup report shows the copied
KV head and the ownership split. **Identity:** TP3 against the exact TP2 control on the 27B's 42,761-position corpus,
inside the 27B TP3 bands (KLD mean 0.00307, p99.9 0.084, top-1 96.80%). **A/B:** single-stream and 4-stream decode,
prefill and sessions at 32K and 262K against the TP2 control.

## Sources

- main e5c75ad: `engines/radiance/patches/rad0018_vtp14_n2_tp_ownership`, `rad0019`, `rad0021`, `rad0028`, `rad0029`,
  `rad0064` READMEs; `engines/radiance/configs/qwen27b-tp3-q8.yaml`; `engines/radiance/components/libr3d-bc/attn_decode_rows.cpp`;
  [libr3 row disposition](radiance-libr3-row-disposition.md); [RUM53](../planning/completed/patching-radiance-upstream/RUM53.md).
- Evidence: `docs/evidence/2026-12-01-vtp64-tp3-critical-path`, `2026-11-29-rsc17-large-sessions`, `2026-11-20-radiance-media`.
- Upstream Radiance PR #1433, PR #1445, issue #1482; the Danielkgr Muse-Glimmer-1.5-30B-Radiance IQ8R conversion page.
