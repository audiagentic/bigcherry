# RUM47 step B: native IQ8R prequeue on hardware (2026-12-10)

Build: main with the typed `x-bigcherry.handoff.prequeue` (#2604) and experiment `qwen4-whole-expert-device-tables`
(rad0101 expert split, rad0102 device weight tables), lane `radiance:stock:linux-radiance`; the helper logs
`native IQ8R prequeue on` only when the field is `auto` and the core carries rad0102.
Layout: Qwen4 IQ8R whole-helper (expert-split 128,128, two gfx1100 ranks TP2 exact, one gfx1201 head helper with small
rows 16 and budget 1024 MiB, p2p off, kernels libbciqr,libr3d-bc,libr3moe,libref), from
`tools/lab/radiance/qwen4-multigpu/prepare_arms.py`. Two arms, identical but for `handoff.prequeue: off` or `auto`.
`gpu` lease, production down, work-root default power profile for both arms (compare the arms only with each other).

## Arithmetic: identical greedy token IDs

Three 64-token prompts (token-ID prompts), `temperature 0`, `ignore_eos`, `return_token_ids`:

| Check | result |
|---|---|
| sequential, 64 tokens x 3 prompts, off against auto | identical (192 of 192) |
| 256-token reply, off against auto | identical |
| four concurrent requests (prompts 0,1,2,0), repeated four times per arm, second run | identical across repeats in each arm, and off equals auto in every slot |
| three different prompts concurrent, repeated three times, second run | same: repeats identical, off equals auto |
| after the cancellation rounds below, the three prompts and the 256-token reply again | identical to the pre-cancel IDs in both arms |

Concurrent output differs from the same prompt run alone for two of the three prompts in BOTH arms (batch composition
changes the engine's numerics; present with the prequeue off).

The first run's concurrent batch differed between off and auto in two slots. Canary (`run3-interleaved-canary.json`):
same build, same prompts, four fresh starts interleaved off, auto, off, auto, each with the three sequential requests
then three concurrent batches of four. Sequential IDs: identical in all four starts. Concurrent batches, per slot over
the six off batches and the six auto batches: off gives 2, 3, 2 and 2 distinct outputs (so off differs from off), auto
gives exactly one output in every slot and every batch (both auto starts equal); every auto output is one of the off
outputs, and in the two slots whose prompt was also run alone (prompt 0) auto equals the solo output where off varies
between the solo output and another. The off variants of a slot first differ at token 0 (slots 0 and 3), 2 and 9 (slot 1), 3 (slot 2); the off-against-auto differences are at exactly those positions.
Reading: the off path's concurrent output varies from batch to batch (pre-existing,
batch-dependent numerics); the prequeue path is deterministic and lands on one of the same outputs. No difference that
off against off does not also show, so no prequeue ordering fault is indicated.

## Cancellation under load

Six rounds of four concurrent streams (192 tokens each), two of the four closed by the client after 3 and 4 chunks:
every round finished the two kept streams (52 and 64 chunks), no round lost a stream, and the following requests in both
arms returned the same IDs as before. Helper logs: `placement_fault=0 journal_fault=0`, no refusal; the prequeue arm
logs `native prequeue lane 0 rows 16 entries 1024 epoch 1`, lane 1 likewise, static tables 692,232 device bytes.

## Rate (single 256-token request wall, includes prefill; not a benchmark)

off 158.7 tok/s, auto 245.1 tok/s on the first run. Repeatability and the managed DFlash2 rate are not measured here.

## Not covered

Live placement moves (the prequeue is refused unless static placement), 262K sessions, a second helper, the managed
rate. rad0102 stays default-off in the managed composition; promotion is profile-evidence only.
