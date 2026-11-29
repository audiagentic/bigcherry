# VTP59: the long config keeps 2048-token steps; shipped scheduler settings

## Long config: 2048 against 4096

Question: VTP59 moved the short `qwen27b-tp3` default to 4096-token steps. Should `qwen27b-tp3-long-q8` follow, either
plainly or with the wide steps kept to a lone prefill (`prefill-span`, VTP36's step)?

Method: installed bc-radiance 2030.10.0, native YAML copies of the release config with the port, `stock` power and
`kv-cache-dtype: bf16_i8` (the new standard), existing knobs only. A is that copy; B sets
`max-num-batched-tokens: 4096`; C sets 4096, `checkpoint-interval: 2048` and `prefill-span: 2`, which gives a lone
prefill 4096-token steps and every other step 2048. Interleave 2 and the governor stay. One managed start and one gpu
lease an arm, order A B C C B A, 29 November 2026, 12:30 to 13:36 AEDT. Lone prompts are one stream (2,052 to 253,796
tokens; 3 seeds to 32K, 2 at 100K, 1 at 256K). The concurrent cells are VTP59's, 2 seeds each. "Beside" is four
decoding streams while one 32K or 100K prompt arrives; their event gaps are measured until its first token. Every
round completed. A cell is the mean of the two arms.

| | A (2048) | B (4096) | C (4096 span 2) |
|---|---|---|---|
| TTFT 2K ms | 794 | 805 | 802 |
| TTFT 8K ms | 3,185 | 3,017 (-5%) | 3,210 |
| TTFT 32K ms | 13,626 | 12,827 (-6%) | 13,103 (-4%) |
| TTFT 100K ms | 47,314 | 47,255 | 47,673 |
| TTFT 256K ms | 153,263 | **171,180 (+12%)** | **172,214 (+12%)** |
| 8 x 8K at once, last TTFT ms | 32,845 | 30,976 (-6%) | 33,405 (+2%) |
| 8x512/192 t/s; worst gap ms | 372.9; 807 | 378.3; **1,372** | 372.1; 806 |
| 4x4K/128 t/s; TTFT max s | 58.3; 7.70 | 57.4; 7.76 | **46.5; 10.13** |
| 4x4K/512 t/s; TTFT max s | 163.2; 7.72 | 160.7; 7.69 | **90.1; 18.87** |
| 8x4K/512 t/s; TTFT max s | 178.4; 16.10 | 185.1; 14.92 | **90.9; 41.19** |
| 4x4K/512 gap p95 / max ms | 28 / 1,018 | 28 / **2,058** | 21 / 999 |
| Beside 100K: decoder gap p95 / max ms | 1,040 / 1,120 | **2,094 / 2,365** | 1,004 / 1,111 |
| Beside 100K: decoders t/s; long TTFT s | 42.5; 54.1 | **31.1**; 51.2 | 54.9; 56.6 |
| Beside 32K: decoder gap p95 / max ms | 855 / 876 | **1,570 / 1,640** | 858 / 881 |
| Beside 32K: decoders t/s; long TTFT s | 48.7; 15.6 | **35.9**; 13.9 | 60.2; 16.4 |
| Decode only, 1 / 8 streams ms/step | 20.3 / 36.5 | 20.4 / 37.3 (+2%) | 20.35 / 37.0 |

Limits as in VTP59: p95 event gap no more than 10% above the default, first token no later, no workload more than 3%
slower.

- **B is rejected.** Beside a long prompt the decoders' p95 gap rises 84 to 101% and they run 26 to 27% slower; the longest gap
  doubles in every 4K cell; a 256K prompt is 12% slower.
- **C is rejected.** Concurrent 4K prompts lose 20 to 49% of throughput and the last first token comes up to 2.6 times
  later. A 256K prompt is 12% slower.
- **The long config stays at 2048.** No config change.
- Both 4096 arms are slower at 256K although B is faster at 8K and 32K. This run does not show why; no per-op profile
  was taken. The 2026-11-14 result that 4096 steps halve the depth-dependent term
  (`../2026-11-14-tp3-long-context`) does not hold on this release at 256K.
- One cell goes the other way: at 4x4K/128 A's p95 gap is 753 and 784 ms against 41 for B and 21 for C, while A's
  longest gap (1.02 s) is half B's. This was not examined.
- Output quality was not scored: nothing changes.

## Shipped scheduler settings (VTP59 audit, 29 November 2026)

The YAML's authored value for each shipped config on `main` (`-`: not stated), and what the 2030.10.0 matched parser
reports (`bc-serve explain --json`, `parsed_scheduler`; for the Flash-Next helper layouts with
`handoff.histogram=off`, which only a session otherwise supplies). `omitted` means the engine's default applies. For
the 27B configs, today's 2030.10.0 start logs show that default: `--prefill-interleave auto:1` where omitted, the
authored 2 on the `long` configs. This table is the parse; effective values of the Flash-Next layouts at bring-up were
not collected.

| Config | batched | ckpt interval | interleave | mixed ms | pipelined | min rows | governor | depth | seqs | parser | result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flashnext-2xtx-combine | 2048 | 4096 | - | - | - | - | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| flashnext-2xtx-rdna2-head | 2048 | 4096 | - | - | - | - | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| flashnext-2xtx-rdna2-tail-combine | 2048 | 4096 | 0 | 0 | - | - | - | 3 | 8 | interleave 0, mixed 0, preempt 5000 ms | pass |
| flashnext-2xtx-rdna2-tail | 2048 | 4096 | - | - | - | - | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| flashnext-2xtx | 2048 | 4096 | - | - | - | - | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| flashnext-4gpu-bf16i8 | 2048 | 4096 | 0 | 0 | - | - | - | 3 | 4 | interleave 0, mixed 0, preempt 5000 ms | pass |
| flashnext-4gpu | 2048 | 4096 | 0 | 0 | - | - | - | 3 | 8 | interleave 0, mixed 0, preempt 5000 ms | pass |
| flashnext-r9700 | 64 | 4096 | - | - | - | - | - | 3 | 1 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| flashnext-tp2xtx-r9700 | 2048 | 4096 | - | - | - | - | - | 3 | 6 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| flashnext-tp2xtx | 2048 | 4096 | - | - | - | - | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| qwen27b-2xtx | 4096 | 4096 | - | - | on | 256 | - | 3 | 6 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-long-q4bc | 2048 | 4096 | 2 | - | on | 256 | budget | 3 | 8 | interleave 2, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-long-q6 | 2048 | 4096 | 2 | - | on | 256 | budget | 3 | 8 | interleave 2, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-long-q6bc-fp8 | 2048 | 4096 | 2 | - | on | 256 | budget | 3 | 8 | interleave 2, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-long-q6bc | 2048 | 4096 | 2 | - | on | 256 | budget | 3 | 8 | interleave 2, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-long-q8-bf16 | 2048 | 4096 | 2 | - | on | 256 | budget | 3 | 8 | interleave 2, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-long-q8-fp8 | 2048 | 4096 | 2 | - | on | 256 | budget | 3 | 8 | interleave 2, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-long-q8 | 2048 | 4096 | 2 | - | on | 256 | budget | 3 | 8 | interleave 2, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-q6bc | 2048 | 4096 | - | - | on | 256 | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-q8-capacity | 2048 | 4096 | - | - | on | 256 | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |
| qwen27b-tp3-q8 | 4096 | 4096 | - | - | on | 256 | - | 3 | 8 | interleave omitted, mixed omitted, preempt 5000 ms | pass |

What is covered by a VTP59 measurement:

| Layout | State |
|---|---|
| `qwen27b-2xtx`, `qwen27b-tp3-q8` | 4096 steps, qualified 2026-11-28 with an fp8 cache (`../2026-11-28-vtp59-post-bump-concurrency`); not repeated with bf16_i8 |
| `qwen27b-tp3-long-q8` | 2048 kept (above, bf16_i8) |
| other `qwen27b-tp3-long-*` | 2048 as the base they are variants of; not measured themselves |
| `qwen27b-tp3-q6bc`, `qwen27b-tp3-q8-capacity` | 2048, **never measured** against 4096 |
| Flash-Next layouts | not in this screen |

The variant test (`tools/tests/release/test_native_profiles.py`) fails when a variant differs from its base outside
its stated `differs`, so a changed default cannot spread or fail to spread unnoticed.
