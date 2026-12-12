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

- The engine's own sampling line is the reliable reading: step 0 (the 5-token prefill) has valid logits (top token 11111 at 23.93, then 2619 at 23.30 and
  1613 at 20.96, mean -0.25); step 1 (the first decode step) and step 2 have NaN logits (top tokens print -nan).
- The buffer dump lines are not a reliable reading of the layer buffers: they are read after the pass, where the arena shares bytes between buffers whose
  lifetimes do not overlap (the probe's own note), and they show NaN at step 0 too, whose logits were valid. The dumped hashes are identical across
  steps. This corrects the reading above that the decode graph is non-finite from its first layer: only "prefill valid, decode logits NaN" is shown.

So the prefill graph runs correctly end to end and the decode step's logits are NaN. The rows the decode step uses that the prefill step does not
(decode attention and indexer rows, the compressed-KV update, the helper decode path) are the candidates.
Next: dump the decode step's buffers in a step where they are persistent (a PERSIST buffer is never shared) or bisect by kernel list (the new gfx1100 ds41 rows removed) to name the op, then replay that op's
rows with rad-kbench against the reference once a DeepSeek-capable fixture exists.

## Sixth and seventh runs, 2090.6.4

- Persistent KV and indexer buffers dumped at trace level: they print NaN at step 0 as well (comp_kv_score, index_score, expert_weights), where the sampled
  logits are valid, so a dump after the pass does not show a buffer's state during it. No op is named by this probe.
- Kernel order with the generic gfx11 build ahead of libr3d-bc: step 0 logits are identical to the digit (top 11111 = 23.9296) and steps 1 and 2 are
  NaN again. Either the order does not change which rows the DeepSeek ops select (priority, not list order, decides) or the NaN is not in the libr3d-bc rows.
  Not shown: which op produces the NaN.

What is left is an op-level replay (rad-kbench with a DeepSeek fixture, or a selftest of the decode attention, indexer and compressed-KV rows against the
reference), which needs a fixture recorder that declares the IQ2 container.
