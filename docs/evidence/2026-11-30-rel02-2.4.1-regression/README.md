# REL02: Radiance 2.4.1 regression check against 2.3 (2031.7.0)

2026-11-30 22:42 to 2026-12-01 00:45 AEDT, one `gpu` lease per arm. Candidate: branch `node/rel02-240` at 0a4b114e9 (later commits
on the branch change tests only), stock lane `radiance:stock:linux-radiance`, source slice d63324372ee4746a3f51c8795350292f,
build plan 2c830c4732a3e45e74c331685e023a86. Previous: installed bc-radiance-2031.7.0 (upstream 2.3.0). All arms at the
host's efficient profile as bc-serve applied it (gfx1100 `sclk_max_mhz=2500 vddgfx_offset_mv=-125`, gfx1201
`sclk_offset_mhz=-300 vddgfx_offset_mv=-100 power_cap_w=210`). Scripts are the `*.sh.txt` files, the per-row kernel table is `ab-table.txt`; numbers and run-record
SHA-256s are in `summary.json`.

Host gates on this build (no GPU): components-build, plugin ABI and component tests (libr3 5/5, moe-remote 48/48,
serving 42/42) pass (`component-gates.json`).

## Quality: 27B KL against the stored bf16 reference - pass, unchanged

`bc-serve quality qwen27b-tp3-q8` (KL mode, no speculation), shipped config, reference
`<work-root>/references/kld/qwen27b-bf16-corpus4-2020.8.5`, 8,240 positions. The engine identities differ
(89413b9d... old, 40c2ec18... new).

| | Mean KLD | Median | p99 | p99.9 | Max | Top-1 | PPL (reference 7.1598) |
|---|---|---|---|---|---|---|---|
| 2031.7.0 | 0.000836 | 0.000285 | 0.00728 | 0.0296 | 0.2268 | 97.852% | 7.1699 |
| 2.4.1 | 0.000836 | 0.000285 | 0.00728 | 0.0296 | 0.2268 | 97.852% | 7.1699 |

Identical in every digit, so zero change against every `27b-native-kld.json` threshold. The scored path (BigCherry's own
libr3 and bc-iqr kernels) is the same in both builds.

## Performance: 27B workloads, same session, interleaved

`qwen27b-tp3-long-q8` as shipped (port changed), launches old, new, old, new (all four workloads), then decode-6stream
only: new, old, old, new, new, old, old, new. One old decode-6stream launch (old-4) has no score: it started from the
stored plan and the harness found no manifest file to pass (a harness fault, not the engine).

| Workload | 2031.7.0 | 2.4.1 | Change |
|---|---|---|---|
| decode-1stream@1, aggregate tok/s | 122.7, 121.7 (122.2) | 121.6, 122.0 (121.8) | -0.3% |
| decode-1stream@1, engine decode tok/s | 151.1, 151.4 | 151.3, 151.6 | +0.1% |
| decode-6stream@1, aggregate tok/s | 298.0, 288.7, 296.4, 297.8, 291.7 (294.5) | 285.4, 289.1, 289.3, 291.9, 297.1, 287.9 (290.1) | -1.5%, inside the old spread |
| prefill-doc-44k@1, tok/s | 2294, 2285 (2290) | 2287, 2286 (2286) | -0.1% |
| cold-27k-ttft@1, ms | 11231, 11247 (11239) | 11189, 11241 (11215) | -0.2% |

The KV pool is the same in both (`the cache can grow to 11.91 GiB a card`).

**decode-6stream.** Six chat requests of about 900 tokens arrive together; the aggregate is 6 x 256 tokens over the
makespan. From the engine's request lines, decode after the last first token takes the same time in both builds
(2.76-2.91 s). The makespan falls in three modes, about 5.09, 5.24 and 5.37 s, set by how the six prompts split into
2,048-token prefill steps (first tokens at about 0.4, 1.2 and 2.1-2.5 s). Both builds land in all three modes; 2.4.1 was
in the slowest one more often in these runs. The -1.5% mean is inside 2031.7.0's own spread, so no regression is shown.
Cause of the frequency shift not proven: the only behavioural difference found is upstream's snapshot of a chat
prompt's linear state where its history ends (upstream #673 and 4283e7b7), which can add a prefill step boundary.
Kernel choice per band is the same; 2.4.1's startup report counts fewer op bands (libbciqr 156 to 52, libr3 4051 to
3763), a change in the report.

## Hang stress at efficient - clean

One decode stream beside back-to-back distinct ~130K-token prompts, `qwen27b-tp3-long-q8` at 524,288 context, tier off
as shipped, 600 s: survived 600.8 s, 8 long prompts, 2,397 decode tokens, no queue fault or stall in the engine log.

## Flash-Next parity

`tools/lab/radiance/flashnext-parity.sh` (flashnext-4gpu, four cards). The script runs at **stock** power by definition
(the arm sets `x-bigcherry.power.profile=stock`; every launch's owner log says so) and the live placement policy was
**off** in every launch: the script's env file sets the work root to one with no `live-policy-calibration.toml`. Both
builds ran the same way, so this is a like-for-like comparison of the engines, not of the policy.

The committed baseline (2026-11-24, #1536) could not be compared: #1773 later added `SESS8_COVARIATE` to the workload
definition, and `results compare` refuses a different definition. It is replaced by a same-session baseline of three
2031.7.0 launches (`flashnext-4gpu-parity.json` in this PR). Launch order: new, new, old, old, then old, new (the third
pair reversed to break the order confound). One new launch was stopped and discarded because a tool of mine had rewritten
its `libr4d.so` in place; it was rerun after the library was relinked to its original digest. Every kept launch recorded
the original libraries (`runtime-members.json`: 2031.7.0 libr4d `0680afe9...`, 2.4.1 libr4d `0e52080f...`).

| Metric | 2031.7.0 (3 launches) | 2.4.1 (3 launches) | Change | Verdict |
|---|---|---|---|---|
| decode1 ms/step | 24.54 | 24.58 | +0.17% | ok |
| decode6 ms/step | 48.40 | 48.88 | +1.01% | ok |
| long8 decode ms/step | 27.37 | 27.31 | -0.19% | better |
| sess8 ms/step | 29.32 | 28.69 | -2.16% | better |
| cold TTFT s | 10.04 | 10.06 | +0.13% | ok |
| sess8 TTFT s | 27.14 | 27.37 | +0.85% | ok |
| doc prefill tok/s | 3726 | 3707 | **-0.52%** | regression |
| long7 prefill tok/s | 2492 | 2424 | **-2.71%** | regression |
| long8 prefill tok/s | 2437 | 2481 | +1.80% | better |

**Doc prefill is about 0.5% slower on 2.4.1, and it is real.** Every one of the six document slices is slower in all
three new launches, with no overlap between the builds' ranges, in either run order (slice medians -0.89, -0.58, -0.77,
-0.56, -0.35, -0.17%; `parity-slices.json`). The two 256K rounds take either about 101.8 s or about 104.0-104.9 s, the
same 126 prefill steps and no preemption in every case; which one a round lands in follows its prompt (2031.7.0: seed 7
always 101.8 s, seed 8 always about 104.1 s; 2.4.1: seed 7 104.0-104.9 s, seed 8 101.8/104.3/102.3 s), so long7 and
long8 move in opposite directions and together are about 0.6% slower, consistent with doc prefill. The 27B doc prefill
(above) did not move, so this is in a Flash-Next-only path.

### Kernel A/B on the R9700 (gfx1201)

`tools/lab/radiance/kbench_ab.py`, timing only, A/B/A: A = the 2.3 lane build `46e65caa.../c7d0e8ac...` (the source slice
2031.7.0 was built from; the release omits `rad-kbench`), B = the 2.4.1 build; libraries libbciqr, libr4d, libr3moe,
libref; op families gdn, gemm_nt, attn, qk_norm_rope_gate, moe; the generic fixture the build ships (`kernels.rkb`,
recorded from Qwen3.8-27B: no Flash-Next shapes; recording a Flash-Next fixture did not finish in 30 min). Radiance device
2 (the R9700) under the all-card `gpu` lease: Radiance's backend enumerates the cards itself and ignores
`ROCR_VISIBLE_DEVICES`, so a per-card lease does not select the card (a first attempt under a `gpu2` lease ran on gpu0
and was discarded).

371 rows were timed on all three sides; 366 moved less than 1% or less than twice the old/old-again spread, including
every gdn, attention and qk_norm_rope_gate row. Five rows are slower on 2.4.1 (`ab-table.txt`):

| Kernel (library) | Shape | Old / new / old again, us | Change |
|---|---|---|---|
| `gemm_iq8r_tiled` (libr4d, upstream) | N=16384 K=5120 M=258 | 315.0 / 343.0 / 321.5 | +7.8% |
| `gemm_iq8r_tiled` (libr4d) | N=16384 K=5120 M=129 | 211.1 / 224.7 / 210.3 | +6.6% |
| `gemm_iq8r_tiled` (libr4d) | N=12288 K=5120 M=129 | 177.4 / 180.2 / 177.5 | +1.5% |
| `gemm_iq8r_tiled` (libr4d) | N=34816 K=5120 M=129 | 496.9 / 503.7 / 495.9 | +1.5% |
| `bc_gemm_iqr_nt_m64` (libbciqr, ours) | N=5120 K=25600 M=64 | 387.3 / 394.7 / 390.2 | +1.5% |

`gemm_iq8r_tiled` is registered in `libr4d/r4d_rows.cpp`, which changed by 624 lines between the two sources. These are
IQ8R shapes from the 27B fixture at the R9700; the 27B end-to-end prefill did not move, so they are not shown to be the
Flash-Next cause. A candidate not yet tested: 2.4.1 adds an upstream `gemm_fp8a8_tiled` row ("the block-scaled E4M3
prefill GEMM"), and Flash-Next's dense weights are FP8, so its prefill GEMMs may now resolve to a different kernel. The
cause is assigned to VTP64's per-op step-phase trace on the real model with diag builds of both versions.

## Decision

Lead (2026-12-01): the bump is accepted with the -0.55% Flash-Next doc prefill difference (27B equal, no quality change,
stress clean); its cause is tracked in VTP64.

## Not shown

One host and card set; efficient power only. The 27B workloads were run on `qwen27b-tp3-long-q8` only; other shipped
configs were not measured here. KL on one four-document corpus, one sequence at a time.
