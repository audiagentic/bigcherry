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
