# Qwen4-35B-A3B IQ4R, tp 2: collective-class issues of one decode step, from the declared graph (2026-12-07 AEDT)

No GPU, no model weights, no runtime change. The qwen4exp architecture plugin is declared twice (rank 0 and rank 1 of world 2) with the
metadata of the IQ4R-V4 + DFlash2 container, and the three passes of one depth-3 speculative step are issued on the engine's fake builder
(`tests/arch_fakes.h`, the harness of `arch_test`): the trunk verify of 4 rows, the DFlash2 context pass, the DFlash2 query pass (4 rows,
3 drafted). Counts are of issued operations (what the tape records), per rank and per pass.

Source: the Radiance tree the pin builds (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `arch/common/rad_block_hc.h`, `rad_block_dflash2.h`);
the test body is `qwen4_tp2_collective_contract.test.inc` (appended to `tests/arch_test.cpp`), its metadata `qwen4_iq4r_keys.inc`
(every un-prefixed key of the container, dumped with `dump_rad_meta.cpp` through `RadFile`; `layer_types` is the interval-4 schedule, 30 GDN
and 10 full-attention layers). Build: the arch_test compile line with `-I<dev-root>`-style include roots as in the CMake target, linked
against `librad_core.a`; the output is `output.txt`.

| pass | issues | `ar_hc_write` | `ar_gather_hc_write` | `all_reduce` | `all_gather` | collective-class |
|---|---|---|---|---|---|---|
| trunk verify, 4 rows | 770 | 40 | 40 | 1 | 0 | 81 |
| DFlash2 context | 29 | 0 | 0 | 0 | 0 | 0 |
| DFlash2 query | 136 | 0 | 0 | 11 | 1 | 12 |
| **step, per rank (both ranks identical)** | 935 | 40 | 40 | 12 | 1 | **93** |

- The 12 plain `all_reduce` of the profile are the drafter's: one after the embedding lookup of the query pass and ten after the five DFlash2
  layers' projections (two a layer, each before `dflash_conv`); the trunk's one `all_reduce` follows its own embedding lookup. The `all_gather`
  is the drafter's top-k merge (`row_topk` -> `row_topk_merge`).
- Both fused forms are one per layer, 40 each, not 41: the engine log's "95" and the profile's 94.7 calls a step (41 + 41 + 12) count a few steps
  that are not full speculative steps (prefill, canary), and the extra is not resolved here. 93 is the declared count of a full step.
- The recorded passes of the same model in the engine log are 29 records (context, equal to the 29 issues), 153 (query, 136 issues + copies),
  865 (trunk, 770 issues + copies and table points): the fake tape agrees with the engine's own tape on the pass that has no copies.
- Not claimed: the plain-bf16 fake declares weights without IQR encodings, so GEMM variants are not the subject; per-pass counts of the
  cross-rank ops do not depend on them.

Use: the golden for the fewer-collectives work (candidate A removes the 40 `ar_hc_write`, candidate B the 11 drafter `all_reduce` and the
`all_gather`, each adding what it needs): a candidate's fake-tape count must equal the golden minus what it claims, per rank and pass.
