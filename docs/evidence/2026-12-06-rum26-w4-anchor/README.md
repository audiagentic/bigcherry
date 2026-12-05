# RUM26: Flash-Next anchor and W4 helper replay hashes on bc-radiance-2050.0.0 (2026-12-06 AEDT)

Both were taken with the installed release `bc-radiance-2050.0.0`, before any helper cutover.

## Anchor

`docs/reference/engines/radiance/baselines/flashnext-4gpu-handcrafted-w4-2050.0.0.json`: `flashnext-parity.sh measure`
(two launches, stock power, mixed heat, no live-policy calibration) then `baseline`.

| metric | value | spread between launches |
|---|---|---|
| cold TTFT s | 10.11 | 0.44% |
| 8-session TTFT s | 27.62 | 0.62% |
| document prefill tok/s | 3684 | 0.04% |
| long-8 prefill tok/s | 2454 | 0.39% |
| decode, 1 stream, ms/step | 24.52 | 1.16% |
| decode, 6 streams, ms/step | 48.09 | 2.38% |
| 8 sessions, ms/step | 26.06 | 2.39% |

`parity-vs-2041.20.0.txt` compares it with the 2041.20.0 anchor: cold TTFT +0.86%, 8-session TTFT +0.93% and document
prefill -0.35% fail their gates (the margin tracked in RUM28); decode is level or better.

A first measurement was discarded: a full test suite ran on the host during its second launch, and 6-stream decode read
74 ms/step against 48.

## Helper replay captures

None existed. The capture settings are manifest diagnostics that a serving start does not write, so they were recorded by
serving a copy of the release whose `helpers/r3_moe_worker` is a wrapper that sets `capture`, `capture_every` 11 and
`capture_max` 48 in helper0's sealed settings and execs the real worker. No product file changed. 48 large-lane captures
(format 5) were written; the replay set is three of them (393, 1728 and 2048 rows) plus 9, 64, 256 and 1024-row cuts of
a fourth made with `tools/lab/radiance/small_capture.py` (`captures.sha256`). The captures hold E4M3 activations and
scales and routes; the experts are W4NL64. They are kept under the work root in `runs/20261206-rum26-anchor/replay-set`.

## Replay hashes

`replay-hashes.txt`: `r3_moe_worker --replay-sweep` per card type, one hash a capture, with the private rows kernels
(production choice, output-lane forced, quad-16 forced) and with the engine GEMM.

- On each card type the three private forms give the same bytes for every capture.
- gfx1030 and gfx1201 give the same private-rows bytes; gfx1100 differs from them from 64 rows up.
- On gfx1030 the engine row gives the same bytes as the private kernels at 64, 393, 1728 and 2048 rows and different
  bytes at 256 and 1024 (and at 9, where that setting takes the GEMV).
- In production `flashnext-4gpu` only the gfx1030 helper uses the private rows kernels (`rows_kernel`); the XTX helpers
  run the engine GEMM and the GEMV. The other cards' private-rows hashes were taken with rows forced on.

### How the replay was run

`--replay` and `--replay-sweep` refuse a manifest with more than one helper (`GPU lane preparation failed`): the worker
sizes its lanes for the manifest's helper count, then applies a one-helper lane plan. Each replay therefore used a lab
copy of the capture run's manifest cut to the one helper (card, plugin and `rows_kernel` set; digests recomputed;
`profile = lab` with `diagnostics.kernels.sweep_fast`). `sweep_fast` skips the CPU reference, whose `rel_l2` does not
apply to a replayed capture (it reads about 1.0 although the rows and engine paths agree bit for bit on several
captures). `tools/lab/radiance/w4-replay-hash.sh` takes `DEV`, `ROLE` and `VARIANTS` for this.

## gfx1030: private rows against the engine row

`gfx1030-rows-vs-engine.txt`: `rocprofv3` kernel trace, order private, engine, private, engine, 12 replays a capture,
the first two dropped, medians. The engine `moe_gemm_q` row of libr2 takes 3.3 to 5.2 times the private kernels' GEMM
time from 64 to 2048 rows (+229% to +420%); the same-arm repeats differ by 0.1 to 2.4%. At 9 rows the engine setting
takes the GEMV and is 4.8% faster.
