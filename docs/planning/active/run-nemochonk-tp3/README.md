# NCK — NemoChonk Nano 95B-A7B on (XTX, XTX, R9700): TP3 with attention on the R9700

Status: planning group, created 2026-12-20 from analysis only; nothing measured.
Prefix: NCK
Owner scope: mistralai NemoChonk Nano 95B-A7B Preview (IQ8R trunk, MXFP4 experts as released, i8 KV, MTP) as one engine on the two RX 7900 XTX and the R9700.

## Objective

Serve NemoChonk Nano with every routed expert resident in VRAM and about three times the KV of a layout that copies its
single KV head, at TP1's output quality. The R9700 owns all query heads, the KV head, the lightning indexer and the MTP
attention, and holds the only KV pool; both XTX cards are attention-free and carry GDP, FFN and expert shares.
Modelled target (not measured): about 16 ms a decode step at one stream, 13.6 sessions at 262K and 3.4 at 1M with i8 KV,
against 4.3 sessions at 262K with the KV head copied on every rank.
Design: [NemoChonk Nano TP3 with attention on the R9700](../../../design/nemochonk-nano-tp3-attention-rank.md).

## Plan index

| Item | What | Depends on | Cards |
|---|---|---|---|
| [NCK01](NCK01.md) | Read upstream mistrallarge5 at v2.11.0 | 2.11.0 tag source | no |
| [NCK02](NCK02.md) | TP1 control on the R9700, host-pool cost, identity reference | 2.11.0 bump candidate, NCK01 | yes |
| [NCK03](NCK03.md) | gfx1100 rows without attention: GDP, MXFP4 MoE, wide residual | NCK01 | unit harness |
| [NCK04](NCK04.md) | i8 K and V for sparse MQA on libr4d | NCK02 | yes |
| [NCK05](NCK05.md) | Attention-free ranks (`kv=0`, `q=0`) in `--tp-ownership` | GLM03 | no |
| [NCK06](NCK06.md) | mistrallarge5 opt-in: GDP heads, whole experts, vocabulary spans | NCK05, rad0064 | no |
| [NCK07](NCK07.md) | TP3 bring-up and identity | NCK02, NCK03, NCK04, NCK06 | yes |
| [NCK08](NCK08.md) | A/B against TP1, expert split sweep, long-context prefill | NCK07 | yes |
| [NCK09](NCK09.md) | Optional: copied-KV fallback arm, tower on a card, fp8_ds KV | NCK08 | yes |

NCK03, NCK05 and NCK06 run alongside NCK02 once the 2.11.0 candidate exists. Critical path: 2.11.0 bump, NCK02 and
NCK03, NCK07.

## Existing dependencies and boundaries

- The bump to v2.11.0 (mistrallarge5 plugin, plugin ABI 52) is not planned yet. RUM53 covers 2.9.0 to v2.10.1 only, and
  RUM59 places its phases 2 and 3 before 2.11.0. This group does not bump.
- GLM03 (`kvfirst`, `emb`) is a prerequisite for NCK05; this group does not fork its parser.
- rad0016/0017/0018/0021/0028/0029/0032/0064/0098/0101, the unit harness and patch-compose-check.
- Upstream Radiance PR #1426 (gfx1100 MXFP4 a_group and E8M0 fixes) is carried as a managed patch until merged; PR #1416
  (four-rank fixes) is checked at three ranks in NCK07.

No change to shipped 27B, Flash-Next, Qwen4 or Glimmer configs. No new collective, test framework, launch manifest or
acceptance runner. Card work requires the exclusive lease.
