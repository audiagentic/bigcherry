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

## Exchange setting and longer drafts (step 3)

Stock power, one start per arm, on the repaired bundle, order A1, C1, B3, D1, A2. All B arms here split
86/86/84 and let the engine size the cache. C1 has no exchange setting. B3 adds NemoChonk's `tune-pin` for
the three-card all-reduce. D1 drafts seven tokens with an adaptive window and has no exchange setting.

| Measure | A1 | C1 | B3 | D1 | A2 |
|---|---:|---:|---:|---:|---:|
| Easy, 8 clients, ms/step | 22.45 | 20.61 | 19.97 | 25.13 | 22.15 |
| Easy, 8 clients, tokens/s | 994 | 1,129 | 1,176 | 1,094 | 1,022 |
| Real, 8 clients, ms/step | 23.95 | 21.13 | 20.31 | 22.09 | 23.52 |
| Real, 8 clients, tokens/s | 727 | 771 | 766 | 745 | 749 |
| Easy and real, 1 client, tokens/s | 334, 237 | 365, 242 | 367, 243 | 473, 261 | 333, 237 |
| Cold 28,520-token prompt (s) | 4.46 | 5.99 | 5.04 | 6.00 | 4.48 |
| Mixed load, first token (s) | 1.37 | 1.79 | 1.52 | 1.76 | 1.37 |
| First guess accepted | 76.9% | 75.7% | 75.8% | 75.1% | 76.3% |
| Cache (tokens) | 1,048,688 | 1,395,104 | 1,395,104 | 1,393,792 | 1,048,688 |

The exchange setting took most of the prompt loss back. B3 is the arm taken further.

## Two more pairs, A against B3 (step 4)

Same bundle, order A, B3, B3, A, host load under 2 at each start.

| Measure | A | B3 | B3 | A |
|---|---:|---:|---:|---:|
| Cold 28,520-token prompt (s) | 4.48 | 4.95 | 5.02 | 4.44 |
| Easy, 1 client, tokens/s | 334 | 366 | 367 | 333 |
| Easy, 8 clients, tokens/s | 988 | 1,085 | 1,179 | 1,001 |
| Real, 1 client, tokens/s | 237 | 244 | 243 | 237 |
| Real, 8 clients, tokens/s | 735 | 765 | 792 | 737 |
| First guess accepted | 75.9% | 74.8% | 75.8% | 76.3% |

No sign differs from step 3. Against A, B3 is about 10% faster with one client on easy text and 14% with
eight, 3% and 6% on real text, and 12% slower on the cold prompt. It holds 33% more cache with no expert in
host memory, where A keeps 3.83 GiB of experts a card there.

## Three long sessions (step 4)

Three sessions of about 400,000 tokens (397,690, 406,466 and 400,597), each with a secret code at five
depths, then back to the first. Together they are above A's cache and below B3's. Installed 2140.1.0, which
does not carry the drafter repair, so B3's step figures from this run are not used.

| | A | B3 |
|---|---:|---:|
| Cache (tokens) | 1,048,688 | 1,378,668 |
| New prompt, first token (s) | 72 to 80 | 76 to 78 |
| Return to the first session, first token (s) | 0.76 | 0.22 |
| Tokens restored from host memory on that return | 397,632 (all) | 170,688 |
| Later returns, first token (s) | 0.51 to 0.58 | 0.20 to 0.23 |
| Preemptions | 0 | 0 |

Every answer was right in both arms, the depth questions and the usual known-answer set included.

One reply on each of the three at once, on a repaired build: B3 took 17.72 then 17.99 ms a step at 6.45
tokens a step (in the D2 run below). A, in the run above, took 20.41 then 14.78 ms at about 3.5 tokens a
step. A has two cards and no drafter fault to repair.

## Quality (step 5)

The comparison gate's KL reference for this layout is production's own output, so it can only say that
production repeats itself. B3 computes a third of the model with the R9700's kernels. The figure it is
judged against is therefore a control: production's layout with only `max-num-batched-tokens` halved
(2048 to 1024). Both runs use the repaired bundle, 8,240 positions of four documents.

| | Control | B3 |
|---|---:|---:|
| Perplexity (reference 7.3113) | 7.3303 | 7.3148 |
| Mean KL | 1.59e-2 | 1.94e-2 |
| p99 KL | 0.157 | 0.177 |
| Largest KL at one position | 1.52 | 3.29 |
| First choice agrees | 94.56% | 93.76% |

| Document | Control: mean KL | B3: mean KL | Control: perplexity | B3: perplexity | Reference |
|---|---:|---:|---:|---:|---:|
| 00 | 1.71e-2 | 1.79e-2 | 8.308 | 8.270 | 8.265 |
| 01 | 2.10e-2 | 1.93e-2 | 7.281 | 7.247 | 7.246 |
| 02 | 2.03e-2 | 2.08e-2 | 7.292 | 7.277 | 7.314 |
| 03 | 4.11e-3 | 1.93e-2 | 6.554 | 6.575 | 6.530 |

The worst window of 64 positions in each document has a mean KL of 0.088, 0.047, 0.076 and 0.062 for B3 and
0.062, 0.046, 0.070 and 0.024 for the control, without a raised loss there. The reviewer read the rows and
passed B3: the loss difference to the reference is inside the noise in all four documents, and in document 03
it is the control that is unusually close to the reference.

## Seven drafts alone, three from two clients (D2)

B3, D2, D2, B3 on a test build with the repair and the short draft block, stock power, no faults. D2 is B3
with a fixed seven-token window and `draft-short-from: 2`. **Measured and on hold:** its first reply differs
from B3's in both repeats, so it needs the output check first, and the gain on real text with one client
depends on the text.

| Tokens/s | B3, first and last | D2, first and second |
|---|---|---|
| Easy, 1 client | 353, 352 | 450, 451 |
| Easy, 2 clients | 567, 567 | 587, 594 |
| Easy, 4 clients | 946, 955 | 918, 951 |
| Easy, 8 clients | 1,256, 1,255 | 1,306, 1,302 |
| Real, 1 client | 236, 235 | 354, 356 |
| Real, 2 clients | 389, 411 | 380, 385 |
| Real, 4 clients | 592, 604 | 602, 608 |
| Real, 8 clients | 779, 781 | 762, 791 |
| **Real, 1 client, the Gate E load in the same starts** | **244, 244** | **252, 253** |
| Easy, 1 client, the Gate E load | 367, 367 | 475, 478 |

The table's sweep reads one real prompt with one client and gains 50%. The Gate E load reads another and
gains 4%. With one client a step is longer (9.7 to 11.4 ms easy, 9.6 to 11.5 ms real) and takes more tokens;
from two clients on the steps are level. The cold 28,520-token prompt is level (B3 4.95 and 5.09 s, D2 4.98
and 4.91 s), the first guess is accepted slightly less often (75.9 and 76.0% against 74.1 and 75.4%), and the
cache is 1,395,104 against 1,393,792 tokens.

Receipts of steps 3 to 5 are under `<work-root>/artifacts/RSC69/steps3-5/`.

