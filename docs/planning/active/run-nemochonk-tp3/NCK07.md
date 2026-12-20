---
id: NCK07
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-20T09:26:10.746786+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# TP3 bring-up and identity on (XTX, XTX, R9700)

## Description

Serve the design layout on the cards and gate it against NCK02's TP1 reference. Depends on NCK02 to NCK06. Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) sections 9 and 11.

## Steps

1. Lane build with the NCK packages on the 2.11.0 candidate, with rad0016, rad0017, rad0021, rad0032, rad0098 and rad0028.
2. `bc-serve explain`, then start: the ledger shows two attention-free ranks with `kv 0`, one KV pool, and margins above zero.
3. Greedy text, 4-stream correctness, a 262K session, MTP draft identity against TP1.
4. KLD and top-1 against the TP1 reference, bf16 KV and i8 KV separately.
5. Check whether #1416's fence and shuffle fixes are needed at three ranks; no GPU faults over a 30-minute soak.

## Detailed Solution & Technical Design

The world is the 27B's: mixed gfx1100/gfx1201 with per-rank code selection and the shared rendezvous. Decode reduces are M x 3,072 bf16 (under 100 KB at 16 rows), the even one-shot; prefill uses rad0021's link weights with the R9700 behind its Gen4 x4 root port.

**Identity.** #1394 reports greedy drift between MTP and non-MTP and under batching, so the gate is KLD bands, not text equality: inside the 27B TP3 bands (KLD mean 0.00307, p99.9 0.084, top-1 96.80%). MTP drafts come from gathered logits; any draft mismatch between ranks is a defect, not noise.

**Upstream TP4 lessons** (#1416): a compiler-sunk shuffle chain corrupting two-shot reduces, stale reads without a full fence, and a nondeterministic int8 K-parallel tile on gfx1201. Run 100 identical greedy requests and count distinct first-token logprobs.

## Code Samples & Guidance

Startup ledger lines to check:

```text
rank 0 ... weights ~21976 + kv 0       (attention-free)
rank 1 ... weights ~21976 + kv 0       (attention-free)
rank 2 ... weights ~10515 + kv ~19894   (attention rank)
```

Determinism check:

```text
100 x greedy, same prompt, 32 tokens: distinct first-token logprobs == 1
```

## Files

engines/radiance/configs/nemochonk-tp3-xtx-r9700.yaml; docs/evidence/<date>-nck07-tp3-bringup/.

## Validation

All five steps recorded on one build with its id; KLD and top-1 from the same corpus as the TP1 reference.

## Effort & Risk

Medium. Risk: XTX margins under the ledger line at 215 experts; drop to 205 (modelled 12.3 sessions) if so.

## Standards

- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- Identity against the exact TP1 reference on the same corpus; no comparison across builds.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

TP3 serves correctly at 4 streams and 262K, deterministic over 100 repeats, with KLD and top-1 inside the 27B TP3 bands.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T09:26:10.746786+00:00 (created-by): Created by claude
- 2026-12-20T09:26:21.920658+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
