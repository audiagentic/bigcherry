# rad0126_nck06_nemochonk

**Status:** validated
**Plan item:** NCK06

## Summary

Declare uneven GDP, sparse attention, dense rows and whole experts on three Nano ranks.

## Outcome

Serving core. Nano layout A passed the paired NCK07 gate across 16 documents.

## Detail

Keep the existing split for other plugins. See docs/guides/RADIANCE_EXTENSIONS.md for the qualification procedure.

### Capacity on unequal cards

For a three-rank expert-tiered Nano world with two cheaper KV ranks, the
runtime can place all routed experts first and use the remaining room for
a common paged token count. It recomputes each rank from the original
split, its local arena saving and room above the smallest card after
headroom. The common block table limits every rank to the minimum count.
The configured length and slot count cap the target. MiB rounding may add
a few tokens. The previous capacity is a floor.

The override is all-or-nothing. A broker grant, explicit claim or memory
cap, unified memory, disk placement, KV streaming or copyless residency
keeps the existing allocation. A failed probe, an uncovered fixed cost or
a smaller attainable token count does likewise. The engine logs one
`Nano resident rank` line per rank on success. Check the final KV capacity,
all three mover summaries and the measured host transfers after a real fill.

For Nano each share of the 512 routed experts must be even and at least
10. Both the plain and fused MXFP4 launchers check the local expert count
against the global top-k. Every rank validates every share at declaration
so a bad layout cannot leave peers waiting in the first collective.

At short contexts both common pools can reach their ceilings before the
largest local expert footprint fits. The resident probe also considers
the unused part of that common budget. Add byte counts for weights, KV and
unused space before rounding down to MiB. Compare this total with the
original rounded pools so rounding never spends the same byte twice.
The staging ring, queues and headroom remain reserved.

### Small routed projections

The gfx1100 wrapper defines `BC_NCK_DOT` only on the Nano
MXFP4 unit. A token-ordered 768 → 4096 fused up projection or sorted
4096 → 768 down projection may use dot2 for up to the small router limit of 64 tokens at top-10,
with one part, equal expert widths and 32-value activation groups. Chained
dispatches keep their existing kernels. The up path requires UE8M0 and
aligned output. The R9700 and helper wrappers keep their own dispatch.

The fused graph supplies `experts_total` from the global configuration.
Estimate local rows by multiplying total routed rows by the cohort fraction.
Without a valid total the launcher keeps the scalar kernel.

For short up projections with at least 40 expected local rows, each lane computes eight columns with the same
input group. Launch one workgroup per eight quantization groups per routed
row. The launch width and kernel both read `nck_dot::up_outputs`. Smaller up batches keep the scalar reduction and the original grid. See the
[NCK26 replay](../../../../docs/evidence/2026-12-23-nck26-up/README.md).

### Promotion record

Tier: profile-evidence

Model: NemoChonk Nano 95B-A7B IQ8R with INT8 head, MXFP4 experts and BF16 KV on two gfx1100 XTX and one gfx1201 R9700.
Mechanics: Built and served on the 2.11 development chain. All five NCK patch tests pass with the 2.12 serving composition and pinned source 45bdf760b6269c60f172a84ff5cad84107717569. See docs/evidence/2026-12-22-nemochonk/README.md for development measurements and limitations.
Activation: Nano rank 2 logged q=16 gdp=4@20 dense=0@12288 shared=1024@3072 experts=184@328. All ranks reported 258 mover dispatches without host transfers.
Identity: On 4202 teacher-forced positions both IQ8R placements agreed with the native BF16 reference on 96.86%. Both paired intervals include zero. With three draft tokens the first greedy difference was a near tie after 53 tokens. All three codes were recovered at 250000 cold tokens.
A/B: Same-build undrafted dense pair vs three at 150/150/212 reached 128.85 vs 129.47 solo and 353.91 vs 361.03 aggregate tok/s. At 164/164/184 on the dense pair, depth zero vs three at temperature zero reached 122.33 vs 183.63 solo and 320.58 vs 355.94 aggregate tok/s.
No-regression: Scoped to explicit Nano ownership. The host tests exercise legacy spans. Other models were not measured with this profile build.

### NCK22 symmetric expert pools

On one or two engine ranks of the `mistrallarge5` architecture, the common split can stop at expert payload bytes even when it leaves room for the mover's spare slots. For tiered placement, round each rank's static bytes plus its full expert floor up to MiB. Grow weights only if every resulting pool fits beside its existing KV allocation within the original weights, KV and unused bytes, rounded down. Keep claims, unified memory, streamed KV, disk and explicitly capped runs unchanged. A failure on any rank leaves every rank unchanged. An already sufficient rank keeps its allocation. TP3 still uses its separate ownership calculation.

Set `kv-cache-tokens` explicitly for this trial. At 262,144 shared tokens the measured TP2 layouts left enough unused memory for all spares. If automatic KV sizing spends that room, the 32 shadow slots per rank can still displace experts. This change never takes capacity back from KV.

The composed-block fixture checks one and two ranks, unchanged KV, an exact fit and a one-byte shortage on the second rank. Both calibrated TP2 layouts had zero expert transfers and passed the paired BF16 check. See docs/evidence/2026-12-23-nck22-matrix/README.md.

### NCK22 single-rank helper capacity

A helper measurement can initially leave few experts on the engine. The reservation must describe what the engine can keep after reassigning experts. Nano rounds the total pool down to whole MiB, preserves the resolved KV pool, then subtracts static weights and the difference between the full expert floor and payload. The resulting byte count can only lower the rank ledger's expert capacity. Apply it only to a single engine rank with helper-owned weights skipped. Shadow, mask-only and ordinary local runs retain their previous calculation.

The composed fixture checks an exact fit, a one-byte rounding boundary, a fully assigned pool and the handoff conditions. For a live check compare the sealed engine reservation with usable slab slots after shadows, and check the mover counters through cold prefill and decode.

### NCK26 paired expert down projection

Pass the global expert count to the sorted MXFP4 down projection only for a single cohort covering the entire local expert range. The shared schema accepts the optional count on both operations. The gfx1100 launcher reuses weights across adjacent rows of the same expert from 57 estimated local routes. At 57 through 75, a wave handling a singleton skips the second activation and its arithmetic. From 76 routes the original paired loop runs. A missing count keeps the scalar path. The fused up projection retains its own threshold.

The host fixture checks writers at gaps, odd tails and empty experts. Compare both weight tables against the scalar path before timing. Inspect the declared sorted down operation separately from the fused up operation.
