# rad0149_eng22_rank_choices promotion evidence

Model: glimmer15-tp3-iq8r-bf16i8, eight clients, 30 sampled and ten greedy rounds.
Model: qwen27b-tp3-long-q8, two gfx1100 ranks and one gfx1201 rank, eight clients, 30 sampled rounds per layout.
Model: nemochonk-tp3-xtx, three serial passes, adaptive widths, five sampled rounds of eight clients before and after the change.
Mechanics: the same advance hook runs in a private host probe with per-rank slot readback after acceptance and the final serial or block proposals. An independent guard counts page misses in the attention kernels, including replayed dispatches. The probe links the hook into a single-engine process. The packaged patch owns its state per engine. The offline test changes a pick, pitched proposals and parents, then deliberately corrupts a context to test rejection.
Activation: Glimmer compared 31,404 accepted slots and 31,074 proposals. The 27B compared 47,722 accepted slots and 47,434 proposals.
Identity: zero disagreements and zero bad pages in 88,023 Glimmer and 50,944 27B guarded launches. The kernel guard is diagnostic only. Single-client greedy replies matched on every layout. Concurrent replies varied across starts even with unchanged binaries.
A/B: before sharing picks Glimmer disagreed on 45 of 5,468 sampled acceptance checks and 16 of 5,414 proposals. Greedy selection also diverged, with 39 bad page reads. After sharing the IDs all sampled checks above agreed. Across one start per arm, four rounds each at one and eight clients, no median decode cost increased more than 0.33%.
No-regression: 27B had zero sampled disagreements before and after sharing choices. Glimmer also passed ten greedy rounds with 9,376 acceptance and 9,296 proposal checks and zero misses in 27,066 guarded dispatches. NemoChonk had zero disagreements in 9,684 acceptance and 9,634 proposal checks before the fix and 9,716 and 9,662 respectively afterwards.

## Decode cost

One quiet start per arm, four greedy rounds of 192 tokens per client count. The table shows the median of all four decode times in milliseconds per step. Both arms retain the same diagnostic attention guard on Glimmer and 27B. Neither has the synchronous acceptance probe. The private trial uses the production header in a single-engine process. The per-engine adaptation was composed twice to check idempotence and compiled separately.

| Layout | One client before | One client after | Eight before | Eight after |
|---|---:|---:|---:|---:|
| Glimmer | 22.639 | 22.678 | 56.685 | 56.635 |
| 27B | 21.228 | 21.258 | 32.559 | 32.411 |
| NemoChonk | 12.037 | 12.076 | 22.811 | 21.484 |

No median increased by more than 0.33%. Adaptive widths changed on NemoChonk, so the lower eight-client median does not establish a gain.

## Greedy text

A and B are the original and fixed runs. R repeats A and T repeats B for Glimmer. Repeat starts are for text comparison only. At one client each pair matched all four replies. At eight clients the table counts unequal hashes among 32 replies, matched by prompt and stream. Concurrent replies varied even on the same binary. These checks establish agreement between ranks within a run, without claiming that a concurrent request gives reproducible text across starts.

| Layout | A–B | A–R | A–T | B–R | B–T | R–T |
|---|---:|---:|---:|---:|---:|---:|
| Glimmer | 8 | 4 | 9 | 9 | 10 | 7 |
| 27B | 4 | 7 | — | 5 | — | — |
| NemoChonk | 32 | 32 | — | 29 | — | — |
