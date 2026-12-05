# Expert helpers on the engine's blocks: DeepSeek IQ2, Flash-Next W4, Qwen4 IQ8R (2026-12-05)

Branch `node/native-helper-experts`: the hand-off takes operand types, shared-gate form, top-k and expert layout from the
engine's graph, IQ2 and IQ8R experts run on one native executor, and the route record is 8 bytes.

Builds of the merged tree: production build plan `d34a27cc958240b0dfe0be740cb58973`; the same head with
`--experiment qwen4-converter-bridge` is `d08c187c150bb709e62690ece3a490a1`. Cards: two gfx1100 engine ranks, helpers on
gfx1201 and gfx1030 (Flash-Next also uses a third helper).

## Engine starts

One start per model, temperature 0, then a clean stop (`start.py`, results in `starts.json`; paths are placeholders, so
the script does not run as committed).

| Model | Build | To running | Canaries | Requests served by each helper | Faults |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash IQ2 (no chat template: `/v1/completions`) | production | 244 s | capital, arithmetic, 790-token passphrase correct | 3706, 806 | none |
| Flash-Next W4 (`flashnext-4gpu`) | production | 230 s | capital, arithmetic, 860-token passphrase correct | 1013, 1003, 974 | none |
| Qwen4 35B IQ8R (`2xtx-mtp-native-helpers`) | experiment | 180 s | capital, arithmetic correct | 1872, 198 | none |

- The Qwen4 passphrase prompt is not scored: the model refused to repeat it, calling it a prompt injection.
- The Qwen4 layout does not start on the production build: its attention kernels (head dim 256, grouped-query ratio 8,
  INT8 KV) come from the experiment patch `rad0097_qwen4_converter_bridge`. The installed 2041.20.0 release does not
  have them either.

## Worker fixtures on gfx1030

`gfx1030-worker.txt`. The six IQ8R result hashes equal the ones recorded in
`docs/evidence/RUM19-native-helper-iq8r-start/gfx1030-worker.txt`; the IQ2 and W4 hashes are the same before and after
the merge with main. Route compaction and ticket replay pass. The helper's `--route-selftest` option only prints its
usage on this build and the one before, so that check did not run.

A fault found and fixed here: with the executor owning its stream, rebuilding a lane's program destroyed the stream and
the next request faulted the card's queue. The lane now creates the Radiance stream once and the program borrows it.

## Flash-Next parity

`flashnext-parity.sh`, `flashnext-4gpu`, one launch per run, runs alternating, live policy off.

### 1. Installed release (old) vs first branch build with the 16-byte route record (new), A B A B

| metric | old 1 | old 2 | new 1 | new 2 | old spread % | new - old % |
|---|---|---|---|---|---|---|
| cold TTFT s | 10.013 | 10.025 | 10.102 | 10.155 | 0.11 | +1.09 |
| 8-session TTFT s | 27.471 | 27.270 | 27.460 | 27.523 | 0.73 | +0.44 |
| document prefill tok/s | 3693.198 | 3701.258 | 3687.320 | 3684.149 | 0.22 | -0.31 |
| long7 prefill tok/s | 2488.357 | 2419.356 | 2455.354 | 2454.756 | 2.81 | +0.05 |
| long8 prefill tok/s | 2424.753 | 2439.589 | 2456.416 | 2456.303 | 0.61 | +0.99 |
| decode1 ms/step | 24.515 | 24.515 | 24.527 | 24.542 | 0.00 | +0.08 |
| decode6 ms/step | 47.703 | 47.912 | 47.993 | 48.434 | 0.44 | +0.85 |
| long7 ms/step | 26.111 | 26.186 | 26.271 | 26.113 | 0.29 | +0.17 |
| long8 ms/step | 25.962 | 26.009 | 26.009 | 26.052 | 0.18 | +0.17 |
| 8-session ms/step | 26.358 | 26.823 | 26.118 | 26.085 | 1.75 | -1.84 |
| 8-session warm ms/step | 59.036 | 59.007 | 57.381 | 57.230 | 0.05 | -2.91 |

### 2. Installed release (old) vs merged build (new), A B A B

| metric | old 1 | old 2 | new 1 | new 2 | old spread % | new - old % |
|---|---|---|---|---|---|---|
| cold TTFT s | 10.049 | 10.096 | 10.097 | 10.188 | 0.46 | +0.70 |
| 8-session TTFT s | 27.319 | 27.520 | 27.317 | 27.430 | 0.74 | -0.17 |
| document prefill tok/s | 3700.250 | 3693.975 | 3700.031 | 3692.887 | 0.17 | -0.02 |
| long7 prefill tok/s | 2484.426 | 2483.342 | 2387.352 | 2465.424 | 0.04 | -2.31 |
| long8 prefill tok/s | 2408.168 | 2409.869 | 2398.691 | 2394.931 | 0.07 | -0.51 |
| decode1 ms/step | 24.521 | 24.514 | 24.410 | 24.483 | 0.03 | -0.29 |
| decode6 ms/step | 47.704 | 49.439 | 48.495 | 48.100 | 3.57 | -0.56 |
| long7 ms/step | 26.119 | 26.080 | 26.211 | 26.038 | 0.15 | +0.10 |
| long8 ms/step | 25.909 | 26.099 | 25.851 | 25.867 | 0.73 | -0.56 |
| 8-session ms/step | 26.356 | 26.614 | 26.395 | 25.853 | 0.97 | -1.36 |
| 8-session warm ms/step | 57.807 | 59.190 | 59.087 | 57.452 | 2.36 | -0.39 |

### 3. Control: installed release (old) vs a local build of its own tag, same source slice id (new), A C A C

| metric | old 1 | old 2 | new 1 | new 2 | old spread % | new - old % |
|---|---|---|---|---|---|---|
| cold TTFT s | 10.022 | 10.026 | 10.071 | 10.082 | 0.04 | +0.53 |
| 8-session TTFT s | 27.222 | 27.303 | 27.313 | 27.238 | 0.30 | +0.05 |
| document prefill tok/s | 3698.344 | 3694.240 | 3694.633 | 3692.349 | 0.11 | -0.08 |
| long7 prefill tok/s | 2439.354 | 2483.876 | 2481.547 | 2432.957 | 1.81 | -0.18 |
| long8 prefill tok/s | 2423.818 | 2442.167 | 2413.779 | 2475.127 | 0.75 | +0.47 |
| decode1 ms/step | 24.471 | 24.505 | 24.542 | 24.529 | 0.14 | +0.20 |
| decode6 ms/step | 48.336 | 47.805 | 48.363 | 48.500 | 1.10 | +0.75 |
| long7 ms/step | 26.081 | 26.130 | 26.120 | 26.035 | 0.19 | -0.11 |
| long8 ms/step | 26.129 | 25.942 | 25.966 | 25.897 | 0.72 | -0.40 |
| 8-session ms/step | 25.888 | 26.597 | 25.950 | 25.987 | 2.70 | -1.04 |
| 8-session warm ms/step | 58.867 | 59.306 | 59.142 | 59.177 | 0.74 | +0.12 |

### 4. Like for like: local build of the tag (old) vs merged build (new), B C B C

| metric | old 1 | old 2 | new 1 | new 2 | old spread % | new - old % |
|---|---|---|---|---|---|---|
| cold TTFT s | 9.998 | 10.072 | 10.066 | 10.062 | 0.74 | +0.29 |
| 8-session TTFT s | 27.239 | 27.431 | 27.530 | 27.317 | 0.70 | +0.32 |
| document prefill tok/s | 3693.814 | 3693.769 | 3695.533 | 3694.146 | 0.00 | +0.03 |
| long7 prefill tok/s | 2483.746 | 2419.521 | 2403.048 | 2451.643 | 2.62 | -0.99 |
| long8 prefill tok/s | 2486.564 | 2420.454 | 2445.432 | 2475.178 | 2.69 | +0.28 |
| decode1 ms/step | 24.524 | 24.518 | 24.452 | 24.424 | 0.03 | -0.34 |
| decode6 ms/step | 48.697 | 47.977 | 48.005 | 48.081 | 1.49 | -0.61 |
| long7 ms/step | 26.180 | 26.268 | 26.023 | 25.985 | 0.33 | -0.84 |
| long8 ms/step | 25.866 | 26.098 | 25.902 | 25.984 | 0.89 | -0.15 |
| 8-session ms/step | 26.349 | 26.848 | 26.297 | 25.226 | 1.87 | -3.15 |
| 8-session warm ms/step | 57.410 | 59.060 | 59.407 | 59.343 | 2.83 | +1.96 |

Reading (lower is better except prefill):

- Sessions 1 and 2 show cold TTFT 1.09% and 0.70% above the installed release. Shrinking the route record from 16 to 8
  bytes did not remove the offset, so the record size was not its cause.
- Session 3 has no code difference at all and still reads +0.53%: the local build environment accounts for most of it.
- Session 4 compares like with like and is the gate: cold TTFT +0.29% against an allowance of 0.74%, and `compare`
  reports PASS with no gated metric outside its allowance. A residual of a few tenths of a percent cannot be excluded with
  two launches an arm. Why a local build differs from the release is not explained (plan item MRC10).
- In session 4 the first run of the old arm was repeated: its first attempt did not start because the control source
  worktree had been removed.

The stored anchor for the handcrafted W4 helpers is
`docs/reference/engines/radiance/baselines/flashnext-4gpu-handcrafted-w4-2041.20.0.json`, from the installed release's
runs of session 1; the raw per-launch values of all four sessions are in `parity.json`.

## Not qualified

- IQ2 expert rows on gfx1100 and gfx1201 have no per-card row comparison; they are exercised by the DeepSeek start only.
- There is no engine-only reference output for DeepSeek (it does not fit without helpers), so its answers are checked
  for correctness of simple prompts, not against a reference.
- DeepSeek runs with a 2048-token context.
- The helpers' arena charging for the native programs is not measured against the budget.
- IQ8R is verified on gfx1030 by hash and in one three-card-type start; there is no new performance measurement for it.
