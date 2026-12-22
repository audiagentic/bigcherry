# Muse Glimmer 1.5 30B on three cards: bring-up and identity (GLM06)

22 December 2026 (AEDT). `glimmer15-tp3-iq8r` on XTX, XTX, R9700, int8 KV, stock power.

## Quality

146,329 positions against a bf16-KV reference. Three cards measured on bc-radiance-2110.13.0 (not on 2.12);
[tp3-i8.kld.json](tp3-i8.kld.json). Two cards from [the KV-type record](../2026-12-22-glimmer-kv-kld/README.md)
(2110.12.0).

| Layout | mean KLD | median | p99 | p99.9 | top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three cards, int8 | 0.002840 | 0.000335 | 0.02466 | 0.10176 | 98.35% |
| Two cards, int8 | 0.002905 | | 0.02574 | 0.10595 | 98.35% |

Perplexity ratio on three cards: 1.000599. The uneven split costs no quality. The bf16_i8 figure (mean 0.002629, two
cards) is a different KV format.

## Stability

Bring-up windows on 21 December (2.11.0 with rad0120 and rad0121): 8 concurrent streams and a 260,116-token session,
image and video prompts, no GPU fault lines ([bringup-verdicts.txt](bringup-verdicts.txt),
[long-session.jsonl](long-session.jsonl)). The 8-stream texts differ from the single-stream ones only at near-ties.

## Deviations from the acceptance criteria, accepted by the team lead

These are not passes.

1. **p99.9 is above its band**: 0.10176 against 0.084. The band was written for a comparison with a same-KV two-card
   control; this reference is bf16 KV, and two cards int8 against it are higher still (0.10595). No further card run.
2. **The ledger is not within 2% of the design.** A served start on the 2.12 test build
   ([own-split-212.txt](own-split-212.txt)) has weight pools of 10,851 / 10,851 / 9,431 MiB against 11,237 / 11,237 /
   9,649: 3.4%, 3.4% and 2.3% below, so less card memory is used. The token embedding and vision tower being in host RAM
   may explain it; cause not verified. KV pools are 7,034 / 7,034 / 7,081 MiB, limited by the setting of 8 sessions of
   262,144 tokens, not by memory.
