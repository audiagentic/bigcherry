# RUM22 canary: DeepSeek IQ2 start on release 2090.3.1 (2026-12-11)

Whole-machine lease 30 min (`agent-lease acquire gpu`), `canary.sh` below, production down. Result: **refused at the
measuring-helper stage, 5 s after the start; no weights loaded, no completion, clean stop (rc 0), all cards free after.**

## First refusal, verbatim

```
bc-serve start: the session failed:
  callback failed: session.plan: injected callable threw: helper1: measuring helper exited before the whole set was ready
```

The helper's own log (`helper1-measuring.log`, the 6900 XT, gfx1030 tail helper):

```
r3_moe_worker: tail placement: helper 1 of 2 owns 1580 of 15360 ranked experts, 13.43 GiB of its 13.43 GiB
r3_moe_worker: insufficient free VRAM for unchanged expert selection: shortfall 427320960 bytes, required 17401669248 (arena 14415667200 + lanes 2975858688 + pointer banks 988800 + slot map 30720 + incoming 9123840), free before lanes 16974348288, free now 13998489600, future need 14425810560
r3_moe_worker: failed to prepare expert arena/pool for 1580 selected experts
```

## Reading

- Offline `explain` passes (pool 66523 MiB, kernels list without libr3, uniform placeholder heat file); the derived
  tail-helper budget (13753 MiB) is too large for the 6900 XT once the lanes (2.98 GB) are added: shortfall 427 MB.
  This is a helper-budget problem on the tail card, not a missing-kernel refusal.
- The question the canary was meant to answer, whether the gfx1100 ranks have the DeepSeek attention and indexer rows,
  is **not answered**: the start never reached the ranks.
- `memory.helper_budgets_mib` is a derived value in the schema; whether `--set` can lower the tail helper's budget
  is untested. One retry with a lower tail budget (about 13000 MiB) would move the refusal to the next stage.

Files: `canary.sh`, `dsB.yaml` (the config), `canary.log`, `owner.log`, `helper1-measuring.log`. Paths are placeholders.

## Diagnostic retry (explicit tail budget, not config)

`diagnostic/canary2.sh` repeats the canary with `--set memory.helper_budgets_mib=[28985,12496]` (12496 MiB = 16368 total
- 1024 reserve - the measured 2848 MiB lanes). Both helpers now prepare. The start then stops in the measuring engine:

```
E rank 0: 988 device band(s) resolved to no kernel -- a request that lands in one of them cannot run:
E startup stopped: unsupported (the reason is said above the startup report)
E model deepseek: not loaded: startup failed with unsupported (see the log)
```

Rank 1 reports the same 988 bands. The bands resolve to 17 ops, no device kernel in any plugin on the gfx1100 ranks
(`diagnostic/missing-ops.txt`, bands per op): gemm_nt_ggml 804, ds41_rope_rows 272, quant_roundtrip 192, mhc_collapse 162,
moe_gemm_ggml 160, mhc_mix 160, router_scored_topk 80, attn_sparse_sink 80, index_topk 16, index_score 16, entry_store 16,
softmax_pool 6, stream_gate_add 4, token_map 2, logits_gemm_ggml 2, index_candidates 2, embed_lookup_ggml 2.
This confirms that the gfx1100 ranks have no DeepSeek rows in the 2090.3.1 library set: the rows are the ones the libr3
retirement dropped (docs/design/radiance-libr3-row-disposition.md). No weights were served; clean stop, cards free.
