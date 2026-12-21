# NemoChonk Nano 95B-A7B on three engine cards and one optional helper

Updated 2026-12-21. NCK01 complete. [TP1 measurements and kernel diagnostics](../../../evidence/2026-12-21-nck02-tp1-control/README.md) are underway. See the [design and memory model](../../../design/nemochonk-nano-tp3-attention-rank.md).

[TP3 preflight](../../../evidence/2026-12-21-nck06-tp3/README.md) covers both dense layouts.
The [deployment guide](../../../guides/RADIANCE_EXTENSIONS.md) describes the opt-in build and leased trials.
Device validation and helper integration remain open.

## Objective

Maximize sustained accepted output tokens/s and usable cache at 262K and 1M. Keep attention, the indexer,
MTP attention and the only KV pool on the R9700. Compare dense work on the two XTX cards against all three
engine cards while holding routed ownership fixed. Start with 204/204/104 whole experts per layer.
Test the RX 6900 XT as a fourth-card expert helper outside TP. Its inclusion in the experiment is required.
Use it in service only if the measured capacity or throughput gain justifies the latency cost.

## Plan index

| Item | Deliverable | Depends on |
|---|---|---|
| [NCK01](../../completed/run-nemochonk-tp3/NCK01.md) | Reconcile 2.11.0 source, model metadata and kernel coverage | Pinned source |
| [NCK02](NCK02.md) | TP1 R9700 reference, head precision and host miss cost | NCK01 |
| [NCK03](NCK03.md) | gfx1100 GDP, MXFP4, wide residual and dense shapes | NCK01 |
| [NCK04](NCK04.md) | BF16 reference, native FP8 and BF16-key/INT8-value sparse cache at 1M | NCK02 |
| [NCK05](NCK05.md) | Empty attention and independent zero compute shares | GLM03 |
| [NCK06](NCK06.md) | Uneven TP3, separate GDP, dense, shared and whole-expert ownership | NCK01, NCK05, rad0064 |
| [NCK07](NCK07.md) | Three-card activation, memory margins and identity | NCK02, NCK03, native NCK04 result, NCK06 |
| [NCK08](NCK08.md) | Isolated dense comparison, then GDP, shared and expert sweeps | NCK07 |
| [NCK09](NCK09.md) | Optional copied-KV and vision controls | NCK08 |
| [NCK10](NCK10.md) | 6900 XT latent helper correctness and off/2/4/6/8 GiB sweep | NCK07, NCK08 finalists for timing |
| [NCK11](NCK11.md) | Same-build throughput and full-context capacity decision | NCK04, NCK08, NCK10 |
| [NCK12](NCK12.md) | Deployment profiles, extension guide and rollback | NCK11 for promotion |
| [NCK13](NCK13.md) | Isolate TP3 drift, arithmetic order and routing sensitivity before promotion | NCK07 controls |
| [NCK14](NCK14.md) | Qualify two-lane TP3 pipelined prefill against serial execution | NCK06, NCK13 baseline |

## Decision and evidence

Retain BF16 as the reference. Native FP8 missed the short quality gates. Test mixed cache next. With BF16 MTP and all nine index rows, modeled payload per 1,048,576 tokens
is 6.29 GiB for FP8, 8.29 GiB for mixed precision and 10.16 GiB for BF16. Verify actual allocation,
retrieval quality and completed sessions. A configured maximum length alone does not prove capacity.

Use the existing harness, placement tools, managed patch chain and exclusive GPU lease. Keep existing
profiles unchanged. Record provisional three-card results if helper qualification is blocked. NCK11
compares matched workloads and saturation separately and retains three cards on ties.
