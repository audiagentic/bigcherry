# GLM — Glimmer 1.5 IQ8R on (XTX, XTX, R9700): TP3 with a copied KV head

Status: planning group, created 2026-12-20 from analysis only; nothing measured.
Prefix: GLM
Owner scope: Muse Glimmer 1.5 30B IQ8R (i8 KV, DFlash2) as one engine on the two RX 7900 XTX and the R9700.

## Objective

Serve Glimmer 1.5 IQ8R faster and with more KV than TP2 on the XTX pair, at TP2's output quality, with an 8/8/16
query-head split where the R9700 owns KV head 1 and each XTX holds a copy of KV head 0. Modelled target (not
measured): about 21 ms a decode step against 27 ms, 13.3 sessions at 262K against 8.1.
Design: [Glimmer 1.5 TP3 with a copied KV head](../../../design/glimmer15-tp3-copied-kv-head.md).

## Plan index

| Item | What | Depends on | Cards |
|---|---|---|---|
| [GLM01](../../completed/run-glimmer-tp3/GLM01.md) | Window-cache size and tower placement | RUM53 candidate source | no |
| [GLM02](../../completed/run-glimmer-tp3/GLM02.md) | TP2 control on the XTX pair | RUM53, GLM01 | yes |
| [GLM03](../../completed/run-glimmer-tp3/GLM03.md) | `kvfirst` copied-KV-head ownership | RUM53 | no |
| [GLM04](../../completed/run-glimmer-tp3/GLM04.md) | Glimmer plugin opt-in, drafter, vocabulary spans | GLM03 | no |
| [GLM05](../../completed/run-glimmer-tp3/GLM05.md) | gfx1100 h128 GQA8 attention rows | RUM53 | unit harness |
| [GLM06](../../completed/run-glimmer-tp3/GLM06.md) | TP3 bring-up and identity | GLM02, GLM04, GLM05 | yes |
| [GLM07](../../completed/run-glimmer-tp3/GLM07.md) | A/B against TP2, FFN split sweep | GLM06 | yes |
| [GLM08](../../completed/run-glimmer-tp3/GLM08.md) | Optional: token table and tower on the R9700 | GLM07 | yes |
| [GLM13](../../completed/run-glimmer-tp3/GLM13.md) | **Merged into [ENG22](../../completed/tuning-radiance-engine/ENG22.md)** (28 December): Bound overlapped TP2 drafting before implementation | GLM02, FMTP01–04 | no |

**27 December 2026:** [GLM16](../../completed/run-glimmer-tp3/GLM16.md), faster decode steps on three cards at many clients, is kept open for later (speed work). [GLM15](../../completed/run-glimmer-tp3/GLM15.md) is closed: 16/8 runs on two
and three cards, and three cards are in production. [GLM11](GLM11.md), the shim headers, is open for later: the faster kernels stay on them (owner, 28 December).

GLM03-GLM05 run alongside GLM02 once the RUM53 candidate exists. Critical path: RUM53, GLM02 and GLM05, GLM06.

## Existing dependencies and boundaries

- RUM53 (2.9.0 to v2.10.1, plugin ABI 51) owns the bump; this group does not bump separately.
- rad0016/0017/0018/0019/0021/0028/0029/0032/0064, RCS29's row restore procedure, the unit harness and patch-compose-check.
- Upstream Radiance PR #1433 and PR #1445 are carried as managed patches until merged; issue #1482 (maintainers' IQ8R
  TP2 on two XTX) is adopted if it lands first.

No change to shipped 27B, Flash-Next or Qwen4 configs. No new collective, test framework, launch manifest or
acceptance runner. Card work requires the exclusive lease.
