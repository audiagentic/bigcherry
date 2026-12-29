# Qwen4 draft rescoring on three cards

RSC69 steps 1b and 1c on Radiance 2.14.0. The private bundle uses the installed
2140.0.0 engine, manager and kernel libraries with the reviewed rad0153
architecture modules. All arms use this same bundle. The experiment recipe
is `rsc69-draft-vocab`.

## Before the cards

The three-rank vocabulary has 248,320 rows. All ranks choose the same
whole-tile split. The old declaration at three ranks has no exact rerank.
In both B layouts, the candidate has these rank-local spans:

| Rank | Start, inclusive | End, exclusive |
| --- | ---: | ---: |
| RX 7900 XTX, rank 0 | 0 | 82,816 |
| RX 7900 XTX, rank 1 | 82,816 | 165,632 |
| R9700, rank 2 | 165,632 | 248,320 |

Each rank selects the device `logit_rerank_i8` for its span and declares the
three-way gather and merge for 32 candidates. The composed host test verifies
every rank at TP3 and TP6 and the even-split and unaligned boundary cases.
The native reference test passes all 18 checks, including equal scores and
global ID order across a short final shard.

The five production engine declarations are compared byte for byte before the
aggregate selection table. The comparison covers the device kernel choices
within every declared rank graph. Flash-Next's engine declares one rank.

## Served protocol

Stock power. A is the production two-card layout. B1 splits whole experts
86/86/84. B2 splits 64/64/128 and enables the per-card budget. The smoke start
checks B1's known answer and first-guess acceptance. The timed order is
A, B1, B2, A. Each start uses a fresh work root, checks the known answer and
RAM cache, and verifies expert residency for B1 and B2. Cold requests and
the Gate E easy and real workloads use the same inputs as the first screen.

## Bring-up result

B1 accepted 76.08% of 3,357 reached first guesses. The installed two-card
control accepted 75.59% before the repair, and the original B1 accepted 62.5%.
B1 passed the known-answer check and stopped cleanly. Its start reported zero
expert bytes in RAM on all three cards with the host KV tier active.

The raw receipts are stored under `artifacts/RSC69/2140.0.0-drafter-c67f4c5d1`.

## Four-start result

All four canaries and clean stops passed. B1 and B2 held all experts on the
cards. A used its production host expert pool, 3.83 GiB per XTX. The RAM KV
tier was active in all arms.

| Measure | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| First guess accepted | 75.42% | 76.73% | 75.00% | 76.27% |
| First guesses reached | 3,364 | 3,318 | 3,404 | 3,371 |
| Easy, 8 clients, ms/step | 23.29 | 20.40 | 22.33 | 22.07 |
| Easy, 8 clients, tokens/step | 26.60 | 24.67 | 22.26 | 23.01 |
| Easy, 8 clients, tokens/s | 1,097.3 | 1,153.3 | 956.6 | 998.6 |
| Real, 8 clients, ms/step | 23.14 | 21.15 | 21.85 | 24.48 |
| Real, 8 clients, tokens/step | 17.21 | 18.12 | 16.79 | 18.96 |
| Real, 8 clients, tokens/s | 700.6 | 791.4 | 705.3 | 725.2 |
| Easy, 1 client, ms/step | 10.25 | 9.77 | 9.61 | 10.23 |
| Easy, 1 client, tokens/step | 3.51 | 3.66 | 3.70 | 3.49 |
| Easy, 1 client, tokens/s | 334.3 | 365.2 | 375.8 | 333.5 |
| Easy, 1 client, first token (s) | 0.02 | 0.02 | 0.02 | 0.02 |
| Real, 1 client, ms/step | 10.19 | 9.74 | 9.53 | 10.18 |
| Real, 1 client, tokens/step | 2.53 | 2.48 | 2.51 | 2.53 |
| Real, 1 client, tokens/s | 237.8 | 242.2 | 248.9 | 236.8 |
| Real, 1 client, first token (s) | 0.05 | 0.06 | 0.07 | 0.06 |
| Mixed load, first token (s) | 1.38 | 1.76 | 1.85 | 1.33 |
| Cold 3,391-token request (s) | 0.560 | 0.727 | 0.757 | 0.579 |
| Cold 28,520-token request (s) | 4.423 | 5.978 | 6.124 | 4.445 |
| Actual KV pool (tokens) | 1,048,688 | 1,048,728 | 470,932 | 1,048,688 |

Relative to the mean of A1 and A2, B1 was 10.1% faster on easy text and 11.0%
faster on real text at eight clients. B1 beat both A starts on real text at
eight clients and on both single-client workloads. The easy eight-client A
starts differed by 10%, so the size of that gain needs more repeats. B2 was
8.7% and 1.1% slower at eight clients. B2's
tokens-per-step deficits of 2.55 and 1.30 were within the A repeats' spreads
of 3.59 and 1.75. The step 1 rules support proceeding when using the mean A
as the control. The fixed greedy reply matched across both A starts and B1.
B2's fixed reply differed, so its output is kept with the raw receipts.
All four starts passed Gate E's same-arm four-prompt determinism check.

B1 is the stronger speed candidate for the next size and workload checks.
B2 measured 470,932 KV tokens with the per-card budget, up from the earlier
453,208. The common-budget refit still capped B2's pool after native planning
gave each XTX room for 6.01 GiB of cache. B1 took about 35% longer than A
for the cold 28,520-token request, and B2 took about 38% longer. Later RSC69 steps cover cache sizing, long sessions and quality.

## Automatic B1 sizing

C1 ran B1 without `kv-cache-tokens` on the same bundle at stock power. The
engine sized a pool of 1,395,116 tokens, 33% more than the two-card control.
The session limit stayed at 1,048,576 tokens. All three ranks reported zero
expert weights in RAM. The canary and clean stop passed. The C1 receipt is
in the raw evidence directory alongside the four timed starts.
