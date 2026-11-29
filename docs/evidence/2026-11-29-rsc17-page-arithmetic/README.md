# RSC17 step 2: KV page arithmetic on real group geometry

Card-free. `kv_page_probe.cpp` links the real `KVManager` from a bc-radiance 2.3.0 managed build's core library (compiled
with kv.cpp's own command, linked with the radiance binary's link line, cards hidden); its output is
`kv_page_probe.out`. The split and inverse functions of that build's source are line for line the vendored ones. Page
sizes are those the engine's KV reports log. The state groups are left out: they only lower the bytes left to split.

## Geometry

1456 stored engine logs with a KV report: every program's paged groups share one block size, 16 tokens on 27B
(attention and the drafter's window) and 4 on Flash-Next (attention and the indexer's block keys). No log mixes sizes.
The 1456-log sample missed the 27B `bf16_i8` reports; a later search found one (TP3, 262144 tokens): attention block 16
(196 KiB page) and the drafter's window block 16 (40 KiB), so it is covered. No Flash-Next `bf16_i8` report was found,
so that layout's block size is not confirmed here.

## What is exact

- **Allocation.** With one block size b, tokens = floor(R*b/S) and each group gets floor(tokens/b) = floor(R/S) blocks:
  every whole block that fits. In 32768 pool sizes per geometry, none had room for one more block of every group.
- **Sessions.** Admission and growth count blocks per sequence and per group with a ceiling (`blocks_for`, `can_grow`,
  `can_ever_fit`): at block 16, sessions of 65 and 1 tokens take 5 + 1 = 6 blocks. The scheduler finds the longest
  single sequence the carved pool holds by `can_ever_fit` and refuses a longer prompt, naming that figure.

## What is not

| Geometry | Pools (1-32768 MiB) whose token figure exceeds blocks x b | Most | Non-multiple targets the inverse leaves short | Multiples left short |
|---|---:|---:|---:|---:|
| 27B, 128K + 40K pages, b = 16 | 32749 | 15 | 34322 of 281250 | 0 of 18750 |
| 27B, 256K + 80K pages, b = 16 | 32749 | 15 | 68776 of 281250 | 0 of 18750 |
| Flash-Next, 52K + 3.25K, b = 4 | 24465 | 3 | 6037 of 225000 | 0 of 75000 |
| Flash-Next, 48K + 3K, b = 4 | 24415 | 3 | 5490 of 225000 | 0 of 75000 |

1. **The token figure** can exceed what the carved blocks hold by up to b - 1. The 2030.8.0 baseline's 1,442,463 tokens a
   rank for 27B Q8 is 15 above 90153 blocks x 16. The KV report's per-group token counts are already blocks x b.
2. **The inverse** (`pool_mib_for_tokens`) can name a pool one block short of a target that is not a multiple of b
   (27B 128K pages: 193 tokens gives 2 MiB, which carves 192). On multiples it was never short, and never a MiB larger
   than needed.

## Who calls the inverse

- One full-length sequence's pool (`--max-model-len`, or twice it for generators). Every shipped layout's
  `max-model-len` is a multiple of 256, so these are exact. A user-set length that is not a multiple of b can be one
  block short where this floor decides the pool; the scheduler then refuses the longest prompts, naming the exact
  limit.
- The cheaper-rank and per-rank splits. Their target is the limiting rank's own token figure, usually not a multiple.
  What they need is the limiting rank's block count, floor(target/b), which the inverse does give. **Rounding the
  inverse up to ceil(target/b) would be wrong here:** the limiting rank could not reach its own target, and the
  per-rank split would turn itself off.

## Options

1. No patch: no shipped layout loses a block or misallocates; item 1 is a reported figure off by under one block.
2. Round only the one-sequence target up to a multiple of b at its caller: removes the user-set corner and changes
   nothing for shipped layouts. Needs a new managed patch.
3. Make the token figure blocks x b: changes every shipped layout's reported count, and can lower a re-split pool by
   a MiB, since the split's target moves. This would need same-day pairs, for no extra capacity.

## Decision

No patch (lead, 2026-11-29): no shipped layout loses or misallocates a block. **Known limitation:** a user-set
`max-model-len` that is not a multiple of the block size can leave a one-session pool one block short; the engine then
refuses only the longest prompts, naming the exact limit. A later change must not make `pool_mib_for_tokens` round up
for the per-rank split: its target is the limiting rank's own token figure.
