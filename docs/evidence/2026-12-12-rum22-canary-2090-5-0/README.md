# RUM22: DeepSeek IQ2 start canary on radiance 2090.5.0 (2026-12-12)

One DeepSeek IQ2 start through `bc-serve` on the installed 2090.5.0 (two RDNA3 ranks, an R9700 head helper and a 6900 XT tail helper), with the
explicit diagnostic helper budgets of the 2090.3.1 diagnostic canary (docs/evidence/2026-12-11-rum22-canary). Production was stopped for the run
(about 5 minutes) and restarted on the same release afterwards.

| stage | 2090.3.1 | 2090.5.0 |
|---|---|---|
| offline admission (`explain`) | passes | passes |
| helper measuring passes (head, tail) | start refused at the tail helper budget without explicit budgets; with them, 17 ops had no gfx1100 kernel | both helpers measured; no missing-op refusal |
| engine up, `/health` | not reached | reached |
| first request (5-token prompt, one token generated, 0.47 s) | not reached | token generated, request ends `finish=error` |

What failed: the start canary sends a plain completion (no logprobs). The engine generated one token in 0.47 s and the request ended `finish=error`;
the scheduler reports "the logprobs of a token it generated could not be computed (called in the wrong phase)" when the sampled token of the step
is negative, that is when sampling over the step's logits found no valid token. Read this as invalid logits from the first decode step (a NaN or a
failed sample), not as a logprobs feature. The helper measuring passes and the engine start show no missing-op refusal, so the 17 ops are served; whether
the invalid token comes from the new gfx1100 rows, the tail helper's IQ2 rows (libr2) or another path is not yet known, and 2090.3.1 never reached a
token, so there is no control run.

Next (card window, short): the same start with RADIANCE_DUMP_BUF on the logits and first-layer outputs at -vv to find the first non-finite buffer, then
the same run with the new gfx1100 ds41 rows removed from the kernel list (libr3d-bc replaced by a build without them) as the control.

## Second run, buffer dumps (2026-12-12)

A repeat with `RADIANCE_LOG=debug` and `RADIANCE_DUMP_BUF` (pre_attn, post, comb, router_logits, expert_ids, final_hidden, logits) printed nothing:
`bc-serve` starts the engine with its own environment, so neither variable reaches it, and the engine's manifest start refuses extra flags. The same
first-token failure repeated (a second, identical result in a second window). `rad-kbench` cannot exercise the DeepSeek ops either: it needs a declare of
the container, which refuses the IQ2 container's MXFP4 experts, and no IQ8R DeepSeek container exists in the model store. The remaining ways to localise
the first non-finite buffer are a debug-environment pass-through in `bc-serve` for diagnostic runs, or a per-op selftest of the ds41 ggml rows against
libref; both are card-free to build, one short window to run.

## Third run, trace level

`RADIANCE_LOG=trace` with the same dump list also printed no buffer lines and the same first-token failure repeated. The serving owner builds the engine's
environment itself, so these variables do not reach it; no further card windows are spent on this path. Localising the invalid first token needs a
diagnostic option in the serving config that passes the probe settings to the engine (a typed option, not an environment pass-through), or per-op
replay of the ds41 rows against the reference once a DeepSeek-capable fixture recorder exists.

## Fourth run, typed probe options (2090.6.3)

With `x-bigcherry.diagnostics.probe-buffers` and `log-level: trace` in the config (the typed options of #2714), the canary reached the same first-token failure
and the engine log still carries no buffer lines. Whether the options reach the engine child is not shown by the logs; to be checked from the owner's
engine launch record before another card window is spent.

## Fifth run, probe prints (2090.6.4)

The typed probe options now reach the engine (trace level, buffer dump lines present). Result for the DeepSeek IQ2 start, two gfx1100 ranks with the
gfx1201 head and gfx1030 tail helpers:

- Step 0 (the 5-token prefill) answers: the sampled logits are valid (top token 11111 at 23.93, then 2619 at 23.30 and 1613 at 20.96, mean -0.25).
- Step 1 (the first decode step) and every later step: logits are NaN in all 2048 sampled columns, final_hidden is NaN in all 4096, router_logits NaN in all
  384, pre_attn, post and comb NaN. expert_ids are valid. The values do not change between steps 1 and 2 (identical hashes).

So the prefill graph runs correctly end to end and the decode graph produces NaN from the first layer it reaches. The first layers' buffers are
already non-finite on the decode step, so the cause is at or before the first attention or the router of the decode step, not in the lm head. The rows
the decode step uses that the prefill step does not are the decode attention and indexer rows and the compressed-KV update; those are the candidates
(the gfx1100 ds41 rows of the DeepSeek rows change and the libr3d-bc decode attention rows, against the host-site decode ops listed in the engine
log). Next, with this probe: dump the first layer's attention output and the compressed-KV buffers on step 1 to name the op, then replay that op's
rows with rad-kbench against the reference once a DeepSeek-capable fixture exists.
