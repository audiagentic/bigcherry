# rad0011_plan_memory

## Summary

The engine's own memory plan (`Engine::plan()`) as a serving manifest v1 `EnginePlan`, measured or checked, through the

## Outcome

Validated (profile evidence, Qwen3.8-Flash-Next on the four-card layout, Radiance v1.17.0): the engine started from the measured serving manifest serves identical text and the same speed as the argv start. See SUMMARY.md for the design.

## Detail

Model: Qwen3.8-Flash-Next fp8-iq4r-moe (.rad), R9700 engine with two RX 7900 XTX expert helpers and an RX 6900 XT tail (flashnext-4gpu)
Mechanics: patch tests (tools/tests/patch) and the serving component's card-free tests (bc_v1_test, bc_serving_test, manifest_argv_test through the real main.cpp order of rad0011 then rad0009) pass on the final PR #651 tree; patch-lint clean; the lane build radiance:stock:linux-radiance builds both patches (build c6938079 / plan 8b4285bc) and the engine starts with --manifest.
Activation: every gate arm's startup report labels every option [manifest 8f0efb5b89c7] (the engine read its configuration from the manifest, rad0009), the cold measuring start from an unmeasured manifest wrote the plan in 64 s through --plan-memory (rad0011) and bc-serve --measured-plan stored it; plan check "admitted" from the manifest on every arm; a one-byte plan drift was refused before weights with BC_CFG_PLAN_MISMATCH (runs/rsc08-s3-gate, drift.result).
Identity: 1-stream text sha 5691231c on all 8 arms (manifest-started engine and main's argv engine, ABBA x2, 3 reps each); accept-bench on the manifest-started cold start against main's argv engine: identical text sha, accepted count and acceptance on all five RAD23 prompts (code 370/417, hello 323, list 382, random 381, story 292).
A/B: runs/rsc08-s3-gate, ABBA x2, temperature 0: 1-stream step 25.10 ms (manifest) vs 25.16 ms (argv) (-0.25%), 6-stream 49.36 vs 49.38 ms (-0.05%), TTFT 426 vs 427 ms (1-stream) and 5,719 vs 5,777 ms (6-stream); 24 of 24 six-stream soaks passed; /metrics answered on every arm.

### NCK22 single-rank helper capacity

A helper measurement can initially leave few experts on the engine. The reservation must describe what the engine can keep after reassigning experts. Nano rounds the total pool down to whole MiB, preserves the resolved KV pool, then subtracts static weights and the difference between the full expert floor and payload. The resulting byte count can only lower the rank ledger's expert capacity. Apply it only to a single engine rank with helper-owned weights skipped. Shadow, mask-only and ordinary local runs retain their previous calculation.

The composed fixture checks an exact fit, a one-byte rounding boundary, a fully assigned pool and the handoff conditions. For a live check compare the sealed engine reservation with usable slab slots after shadows, and check the mover counters through cold prefill and decode.

### NCK27 resident experts and a zero host pool

The rank receipt reports, from the final split, whether each card holds all of its own experts. When every rank does and there
are no helpers, the measured host pool is 0. At serving, a zero pool on several ranks is proved again on the final split
before any weight is read; a failure is a plan mismatch. Card record: see the NCK27 plan.

### RSC69 per-card cache budget

When Radiance assigns separate card budgets, measurement and startup keep each rank's resident experts and spare slots with that rank's static weights. The common cache must fit beside those weights and staging on each rank that holds cache. A rank without cache groups still needs a 1 MiB pool beside its weights and staging. A rank already streaming experts can give back up to 2 MiB of rounding overhead to preserve one complete session. Fully resident ranks keep every expert. If whole-MiB rounding leaves too little room for the original cache, the start log names the rank and its shortfall. Radiance can then shrink a cheaper cache to the same token count. The final per-rank receipt records that split.

The card-free B2 regression uses 20.64, 20.64 and 28.59 GiB claimable and retains 6,156 MiB of common cache. It also checks an experts-only rank and a card one byte short of a MiB boundary. Empty per-card budgets follow the existing scalar calculation.
