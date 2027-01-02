# NemoChonk Nano 95B-A7B on three engine cards and one optional helper

Updated 2026-12-27. Use [layout A](../../../../layouts/radiance/production/nemochonk-tp3-xtx.yaml) with dense rows on both XTXs, 214/214/84 experts, a 16/8 cache ([measurements](../../../evidence/2026-12-27-nck25/README.md)) and three coupled draft tokens. The [first measurements](../../../evidence/2026-12-22-nemochonk/README.md), with 164/164/184 experts and BF16, cover the paired NCK07 comparison, a greedy near tie, the 250K cold retrieval and reasons to leave the helper off. See the [model page](../../../reference/engines/radiance/models/nemochonk-nano-95b-a7b.md) for startup and rollback and the [guide](../../../guides/RADIANCE_EXTENSIONS.md) for controlled trials.

## Objective

Maximize sustained accepted output tokens/s and usable cache at 262K and 1M. Keep attention, the indexer,
MTP attention and the only KV pool on the R9700. Compare dense work on the two XTX cards against all three
engine cards while holding routed ownership fixed. Start with 204/204/104 whole experts per layer.
Test the RX 6900 XT as a fourth-card expert helper outside TP. Its inclusion in the experiment is required.
Use it in service only if the measured capacity or throughput gain justifies the latency cost.

## Plan index

Use the [shared feature checklist](../run-serving-configuration/README.md#shared-radiance-feature-checklist)
for every new arm. RSC39–41 own cross-model discovery, config gap reports and
reusable tests. NCK items supply Nano geometry, measurements and decisions.
Record each missing shared capability once and link affected models to it.

| Item | Deliverable | Depends on |
|---|---|---|
| [NCK01](../../completed/run-nemochonk-tp3/NCK01.md) | Reconcile 2.11.0 source, model metadata and kernel coverage | Pinned source |
| [NCK02](../../completed/run-nemochonk-tp3/NCK02.md) | TP1 R9700 reference, head precision and host miss cost | NCK01 |
| [NCK03](../../completed/run-nemochonk-tp3/NCK03.md) | gfx1100 GDP, MXFP4, wide residual and dense shapes | NCK01 |
| [NCK04](../../completed/run-nemochonk-tp3/NCK04.md) | BF16 reference, native FP8 and BF16-key/INT8-value sparse cache at 1M | NCK02 |
| [NCK05](../../completed/run-nemochonk-tp3/NCK05.md) | Empty attention and independent zero compute shares | GLM03 |
| [NCK06](../../completed/run-nemochonk-tp3/NCK06.md) | Uneven TP3, separate GDP, dense, shared and whole-expert ownership | NCK01, NCK05, rad0064 |
| [NCK07](../../completed/run-nemochonk-tp3/NCK07.md) | Three-card activation, memory margins and identity | NCK02, NCK03, native NCK04 result, NCK06 |
| [NCK08](../../completed/run-nemochonk-tp3/NCK08.md) | Isolated dense comparison, then GDP, shared and expert sweeps | NCK07 |
| [NCK09](../../completed/run-nemochonk-tp3/NCK09.md) | Optional copied-KV and vision controls | NCK08 |
| [NCK10](../../completed/run-nemochonk-tp3/NCK10.md) | 6900 XT latent helper correctness and off/2/4/6/8 GiB sweep | NCK07, NCK08 finalists for timing |
| [NCK11](../../completed/run-nemochonk-tp3/NCK11.md) | Same-build throughput and full-context capacity decision | NCK04, NCK08, NCK10 |
| [NCK12](../../completed/run-nemochonk-tp3/NCK12.md) | Deployment profiles, extension guide and rollback | NCK11 for promotion |
| [NCK13](../../completed/run-nemochonk-tp3/NCK13.md) | Isolate TP3 drift, arithmetic order and routing sensitivity before promotion | NCK07 controls |
| [NCK14](../../completed/run-nemochonk-tp3/NCK14.md) | Qualify two-lane TP3 pipelined prefill against serial execution | NCK06, NCK13 baseline |
| [NCK15](../../completed/run-nemochonk-tp3/NCK15.md) | Layer-major grouped expert prefill | NCK13 reference, NCK14 for overlap comparison |
| [NCK16](../../completed/run-nemochonk-tp3/NCK16.md) | Time-weighted expert placement and hot replicas | NCK13 routes, NCK08 controls |
| [NCK17](../../completed/run-nemochonk-tp3/NCK17.md) | Asymmetric R9700 plus expert workers, arm C | NCK08 A/B, NCK16 routes, NCK10 for fourth card |
| [NCK18](../../completed/run-nemochonk-tp3/NCK18.md) | Adaptive MTP and suffix proposal economics | NCK07 undrafted reference |
| [NCK19](../../completed/run-nemochonk-tp3/NCK19.md) | **Merged into NCK23** (28 December): Sparse scorer, selection and shared-KV cost | NCK04 BF16 control, NCK13 reference |
| [NCK20](../../completed/run-nemochonk-tp3/NCK20.md) | Isolated Strata comparison | NCK02 and matched NCK11 workloads |
| [NCK21](../../completed/run-nemochonk-tp3/NCK21.md) | Eight-client verification cost and provider parity | NCK18, RSC39–41 |
| [NCK22](../../completed/run-nemochonk-tp3/NCK22.md) | **Stopped** (25 December): Four cards: what the 6900 XT can add over the best three-card layout | NCK10, NCK13, NCK16 results |
| [NCK23](NCK23.md) | **Later** (speed work): decode, XTX kernels, joined exchange, prompts in two pieces | NCK22 timing |
| [NCK24](../../completed/run-nemochonk-tp3/NCK24.md) | **Closed** (25 December): Prefill: whole shared expert on every card, then a two-piece pipeline | gfx1100 MXFP4 kernel fix, NCK23 measurement 4 |
| [NCK25](../../completed/run-nemochonk-tp3/NCK25.md) | **Closed** (27 December), in production: 16/8 cache: exact kernel tests, then paired quality against the native weights | NCK04, NCK13 |
| [NCK26](../../completed/run-nemochonk-tp3/NCK26.md) | **Merged into NCK23** (27 December): XTX kernels, with the measurements so far | NCK23 profile, NCK24 |
| [NCK27](../../completed/run-nemochonk-tp3/NCK27.md) | **Done** (28 December): Stop pinning about 65 GiB of host memory for experts that are already on the cards | RSC48 review |
| [NCK28](NCK28.md) | **Waits for the owner's choice**: NemoChonk Flash 422B, layouts to choose from | None |
| [NCK29](NCK29.md) | Drafting over a short vocabulary | None |
| [NCK30](NCK30.md) | A block drafter in place of the built-in one; **waits for a download approval** (1.04 GiB) | None |

## Fast lab screens for NCK14–20

Use the [light harness ladder](../../../../tools/lab/radiance/README.md#light-harness-ladder-l0-to-l4).
These are proposed experiments. The listed tools supply parts of the tests.
Only finalists need a full serving run. Start with NCK16 route accounting,
NCK19 selection and NCK17 transfer cost. These can eliminate expensive designs
before implementing a new scheduler.

| Item | First isolated test | Decision before full integration |
|---|---|---|
| NCK14 | Replay two independent row tiles with a real TP3 reduction and separate scratch. Time serial, then overlapped, with identical work. | Require a shorter critical path and timeline evidence of overlap. Check recurrent ordering in a block slice. Rank wait time alone is not recoverable compute. |
| NCK15 | Replay a fixed token budget through one MoE block with one, two, four and eight chunks grouped per launch. | Count sorting, padding, quantization and combine. Drop variants whose GEMM gain vanishes in the whole block. |
| NCK16 | Replay route histograms offline. Score the slowest rank at each layer with measured row costs, then check predictions on unseen traffic. | Reject duplicate contributions, memory overruns or gains that require moving more bytes than the critical path saves. |
| NCK17 | Use the IPC signal test and a 768-wide latent round trip with concurrent peers. First measure an empty worker, then a routed expert slice. | If the unavoidable handoff alone costs more than the serial work displaced, stop for that workload. A wake-up time alone cannot prove a gain. |
| NCK18 | Replay held-out token prefixes for suffix proposals. Charge draft compute, transfer, target verification and rollback for observed MTP steps. | Compare total elapsed time per committed token with draft off. The RDNA2 microbench hardcodes width 2560 and a dense FFN. Replace that geometry before estimating Nano. |
| NCK19 | Feed a few long score rows directly to the current selector. One 1,048,576-element FP32 score row is 4 MiB. Test controlled tie and page-boundary cases. | Check exact slots and timing with and without split scratch. Only compare alternate radix widths if selection is material beside scoring and attention. |
| NCK20 | Check pack, tokenizer and AMD backend compatibility offline. Use disposable roots for a short smoke and matched 4K single-stream control. | End the matched comparison if identity, correctness or placement differs. Report unmatched observations separately. |

### Reusable fixtures and evidence

- Keep numerical captures separate from timing. The initial NCK13 capture samples
  32 leading rows and synchronizes device reads. Use it to locate drift. Collect
  additional route counts across full requests for load balancing and separate
  draft histories for acceptance. A worker v3 request and an NCK13 tensor dump
  have different schemas. Validate geometry and activation encoding before replay.
- Keep input manifests, private plugins and results under the configured work
  root in separate experiment directories. Record source, model and fixture hashes,
  card order, actual kernel dispatch, scratch and warm-up policy. Leave installed
  kernels and serving profiles untouched. Run CPU fixture checks first.
- Lease only the cards an experiment uses. Reserve the full GPU set for whole-machine comparisons.
  For a supported recorded operation use
  `rad-kbench --fixture FIXTURE --all-rows --bench --report REPORT`.
  For helper transport use the worker replay path. Missing reference coverage,
  empty routes and unissued candidates are inconclusive. Validate signed inputs
  and active rows before timing.
- Compare serial and candidate executions with equal work. Include a correctness
  oracle and paired timings. Keep separate figures for kernel time, exposed
  communication, wall time, memory and completed sessions. Only run NCK11
  finalists at full depth under the NCK07 and NCK13 quality controls.

### Design references

[Strata v0.2.36](https://github.com/Niko1221/Strata/releases/tag/v0.2.36)
motivates grouped prefill, adaptive proposals and the alternative radix layout.
Its staging reset fix also motivates the cancellation test.
[vLLM dual batch overlap](https://docs.vllm.ai/en/latest/design/dbo/)
distinguishes TP all-reduce overlap from expert dispatch overlap.
[vLLM expert load balancing](https://docs.vllm.ai/en/latest/api/vllm/distributed/eplb/eplb_state/)
describes redundant physical copies of a logical expert. Treat all three as
design references until measured on the target cards.

## Decision and evidence

Retain BF16 as the reference. Native FP8 missed the short quality gates. Mixed cache saved 1.88 GiB in a separate undrafted trial but missed the quality gate. With BF16 MTP and all nine index rows, modeled payload per 1,048,576 tokens
is 6.29 GiB for FP8, 8.29 GiB for mixed precision and 10.16 GiB for BF16. Verify actual allocation,
retrieval quality and completed sessions. A configured maximum length alone does not prove capacity.

**Quality of a changed kernel or cache on NemoChonk.** Do not judge it by the mean KL between two builds. The model amplifies
rounding: one build scored against itself with a prefill step of 1,024 instead of 2,048 tokens gives a mean KL of 0.0043 to
0.0048 and 97.1 % top-1, which misses the usual limit of 0.003 (2026-12-24, 7,104 positions, #3624). Do this instead:

1. If the new code should be exact, require equal bytes. No KL run is needed.
2. If only the order of sums or the rounding changes, score each kernel against libref: its error must not grow. Then record two
   references, one with each build, at another prefill step size, and score both builds against both. Pass if the results mirror
   each other and perplexity stays level. #3624 passed with 0.0064 to 0.0067 between the builds in both directions.
3. If a number format or weights change, use the paired test against the native weights (NCK07, NCK25 test Q).

Use the existing harness, placement tools, managed patch chain and exclusive GPU lease. Keep existing
profiles unchanged. Record provisional three-card results if helper qualification is blocked. NCK11
compares matched workloads and saturation separately and retains three cards on ties.
