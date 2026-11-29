# RSC17 step 3: the shared-split check refused a start the per-rank split would serve

Card-free, from two stored engine logs. `python3 check.py` redoes the arithmetic (`check.out`).

## The refusal

2026-11-27 14:24 AEDT, 27B IQ8R with DFlash, TP3 (two gfx1100, one gfx1201), `bf16_i8` KV cache, 8 sequences,
`max-model-len` 524288 with `yarn:2` (an experiment, not a shipped layout). The same configuration was also refused
with 4 and 16 sequences and with a 512 step.

```
I kv: the pool backs 11% of the worst case (8 sequences all at 524288 tokens), 0.9 full-length sessions; ...
radiance: config: BC_CFG_ADMISSION_REFUSED (RAD_E_NOMEM, -6)
  spec.plan.engine_memory.expected.vram: live claimable bytes cannot hold the calibrated KV backing and measured expert floor after exact MiB pool rounding
```

rad0011's refit requires the **common** KV pool, the dearest rank's split applied to every card, to hold one
full-length session. It runs before rad0029 gives each rank of a dense model its own split. The model is dense.

## The refused start's ranks

The refused log records no per-rank figures. They come from a served start of the same model, cache format, rank order
and sequence count at `max-model-len` 262144 (2026-11-23 01:57 AEDT, an earlier release, so this is a reconstruction):

- shared split: 12431 MiB of KV a card; it pages 491206 tokens;
- per-rank split: rank 2 may take 23217 MiB, ranks 0 and 1 12196 MiB; every rank then pages 942016 tokens;
- rank 2 holds twice the attention cache. Its 392 KiB page and 694796 KiB of fixed cost satisfy four logged figures:
  491206, 942016 (these two alone fix the cost within 6 KiB), one session = 6951 MiB and the 49.66 GiB worst case.

| At 524288 tokens | Needs for one session | Shared split | Own split could take |
|---|---:|---:|---:|
| Rank 2 | 13223 MiB | 12431 MiB (0.940) | 23217 MiB |
| Ranks 0 and 1 | 7199 MiB | 12431 MiB | 12196 MiB |

0.940 prints as the refused log's "0.9". Every rank's own pool holds the session, with at least 4997 MiB to spare, far
more than any difference in arena size between the two starts could take. So the plan's step 3 condition is met.

## What a fix touches

It is not only the order of two calls. The same shared-split minimum is also checked from the recorded plan: the stored
and live admission checks (`components/serving/v2/admission.cpp`) require `kv_resolved >= max(kv_one_session, floor)`,
where `kv_resolved` is the shared KV share. A fix has to judge each rank's own pool against that rank's own need in the refit
and in both checks, and the recorded plan carries only the shared figures today. No shipped layout is refused.
