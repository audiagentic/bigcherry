# Shared BF16 cache on three cards

Use the original expert split for throughput. The larger cache is an experimental option for two long conversations. It loses speed and has no paired quality qualification.

One direct engine start per layout on build `4255b2b92384ee82ba29d0d526e50244`, stock power. Use the shipped TP3 ownership and model, eight slots, adaptive MTP up to three with block verification, batch 2,048, vision tower in RAM, 4,096 MiB of host pool per rank for fixed placements, no host KV. Omit both the total token cap and session length. The engine limits one session to 1,048,576. The measurements below use [the same prompts](README.md) with one and eight clients and a single cold 32,768-token completion before the decode tests.

| Experts per layer | Shared tokens | Cold seconds | Greedy tok/s 1 / 8 | Greedy ms/step 1 / 8 | T=1 tok/s 1 / 8 |
|---|---:|---:|---:|---:|---:|
| [164/164/184](capacity-164.json) | 1,243,872 | 9.596 | 191 / 559 | 11.25 / 21.07 | 207 / 563 |
| [222/222/68](capacity-222.json) | 2,324,592 | 10.149 | 173 / 494 | 11.86 / 23.29 | 194 / 492 |

Throughput includes processing the requests. Only the step column isolates decode. The XTX cards each had 5,564 MiB available in the plan after weights and KV. Dividing by 93.09 MiB per additional expert across the layers and rounding down to an even number allowed 58 more per XTX. The R9700 owns sparse attention and receives the released weight memory as KV.

| Layout | Rank | Weight pool MiB | KV pool MiB | Used / free MiB after decode |
|---|---|---:|---:|---:|
| Original | XTX 0 and 1, each | 16,998 | 181 | 18,762 / 5,798 |
| Original | R9700 | 18,385 | 12,414 | 32,359 / 265 |
| Shifted | XTX 0 and 1, each | 22,359 | 181 | 24,124 / 436 |
| Shifted | R9700 | 7,662 | 23,137 | 32,359 / 265 |

All three ranks reported all experts resident, zero promotions, demotions and staging for 1,092 and 1,107 dispatches respectively. Fixed RAM placements and host-mediated collectives still use the link.

An earlier direct test omitted the RAM placement for the vision tower. It consumed another 3.11 GiB per rank, failed uncapped admission with the host pool at zero and could serve 922,944 tokens with an explicit cap. That result does not apply to the shipped placement. Rechecking the original 1M run on build `6ad72360c2dbe9b2f65e3cd33d258ce4` confirmed 4,788 / 4,788 / 5,368 slots including 32 shadow slots each, RAM placement for the encoder, and zero expert moves across 1,531 dispatches per rank.
