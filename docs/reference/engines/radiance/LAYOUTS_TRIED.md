# Layouts and helpers: what was tried

One line for each attempt, so that it is not repeated without a reason. Figures compare arms within one record only;
releases, settings and power differ between records. "Release" is the bundle or the Radiance build measured. The current
layouts are in [LAYOUTS.md](LAYOUTS.md).

## Qwen3.8-Flash-Next

| Date | Release | Tried | Result | Evidence |
| --- | --- | --- | --- | --- |
| 2026-11-24 | 2020.8.5 | Four cards against the XTX pair as helpers, and TP2 | At 8 streams four cards were 6-12 % slower (54-55 against 49-52 ms a step) with a full tail share; TP2 slowest | [record](../../../evidence/2026-11-24-flashnext-config-comparison/README.md) |
| 2026-12-16 | 2090.25.0 | Smaller expert share on the RX 6900 XT tail | A quarter share: cold 27K prompt 23 % sooner, 8 clients +11 %. Adopted | [record](../../../evidence/2026-12-16-flashnext-tail-share/README.md) |
| 2026-12-24 | Radiance 2.12.1 | XTX pair as engine (TP2), R9700 and RX 6900 XT as helpers | With 32-row lanes mixed decode result, 32K prompt about 22 % slower. Not adopted | [record](../../../evidence/2026-12-25-flashnext-two-xtx/README.md) |
| 2026-12-24 | Radiance 2.12.1 | Helper lane lists 32; 4+32; 4,8,16,32 | 32-row lane fixes many-client decode; four lanes no better than two (one start) | [record](../../../evidence/2026-12-25-flashnext-two-xtx/README.md) |
| 2026-12-26 | source `451cd8b50` | Two lanes, the one in use queued ahead | 24-46 % less time a step at 2-8 clients. Adopted | [record](../../../evidence/2026-12-26-rsc56-step-b/README.md) |
| 2026-12-29 | 2130.9.0 | Four drafts, adaptive depth, `spechub` | +6 to +23 % sampled. Adopted | [record](../../../evidence/ENG22-law/README.md) |
| 2026-12-29 | 2130.9.0 and source | Experts placed by a learned ranking | 27K prose prompts 8-9 % faster (two excerpts of one novel), decode level. Adopted | [record](../../../evidence/RUM57/README.md) |
| 2026-12-29 | 2130.9.0 | Moving experts while serving | Payback undecided in replay. Left off | [record](../../../evidence/RUM57/README.md) |
| 2026-12-29 | source `de5ea0f40` | Fresh plan with two lanes | Starts after the budget fix | [record](../../../evidence/2026-12-29-flashnext-release-gate-6900-power/README.md) |

Not tried: a 40-row second lane (its condition, a loss at eight clients, was not met); the two XTX alone with the
four-draft production settings (about 65 GiB of experts do not fit in about 40 GiB, [RSC68](../../../planning/completed/run-serving-configuration/RSC68.md)).

## Qwen4-35B-A3B

| Date | Release | Tried | Result | Evidence |
| --- | --- | --- | --- | --- |
| 2026-12-15 | 2090.21.4 | IQ4R, all experts on helpers | Step 2.5 times (XTX engine) and 1.5 times (R9700 engine) as long | [record](../../../evidence/2026-12-15-qwen4-helper-layouts/README.md) |
| 2026-12-16 | 2090.26.0 | R9700 head helper, 1 to 16 GiB, on two XTX | No faster; slower from 4 GiB | [record](../../../evidence/2026-12-16-qwen4-iq8r-layouts/README.md) |
| 2026-12-16 | 2090.26.0 | Three engine cards (TP3, XTX, XTX, R9700) | 14.35 ms and 5.70 s (27K) against 13.65 ms and 4.85 s on two XTX | [record](../../../evidence/2026-12-16-qwen4-iq8r-layouts/README.md) |
| 2026-12-16 | 2090.26.0 | R9700 alone, experts in host memory | 36 ms a step against 13.65 ms | [record](../../../evidence/2026-12-16-qwen4-iq8r-layouts/README.md) |
| 2026-12-23 | Radiance 2.12.0 | R9700 helper; R9700 and RX 6900 XT helpers, no pre-queue | 20.5 and 20.6 ms against 10.9-11.3 ms. The second helper itself cost little at a 1M window | [record](../../../evidence/2026-12-23-qwen4-helper-layouts/README.md) |
| 2026-12-24 | Radiance 2.12.1 | IQ4R: XTX or RX 6900 XT helper against host memory, pre-queue on | Both slower; 178 ms a step with the 6900 XT (an IQ4R kernel, not the production IQ8R one) | [record](../../../evidence/2026-12-24-qwen4-helper-prequeue/README.md) |
| 2026-12-24 | Radiance 2.12.1 | IQ8R: R9700 helper with pre-queue | One client 20.05 to 15.5 ms, eight clients 444 to 334-342 tok/s. Off for many clients | [record](../../../evidence/2026-12-24-qwen4-helper-prequeue/README.md) |
| 2026-12-26 | 2130.1.0 | No helper, session cap 524,288 so that all experts stay on the cards | Seven running sessions: first token 8.62 s against 10.72 s. Owner kept the 1M session | [RSC53](../../../planning/completed/run-serving-configuration/RSC53.md) |
| 2026-12-29 | 2130.9.0 | Offline screen of helper and session choices | No candidate worth a card run | [RSC68](../../../planning/completed/run-serving-configuration/RSC68.md) |

Not tried: the RX 6900 XT as the only helper with IQ8R (kernel check paused, not run: owner, layout work later); an R9700 helper under running
sessions that exceed the cards (estimate only); IQ8R row times on the RX 6900 XT at small row counts.

## Qwen3.8-27B (dense)

| Date | Release | Tried | Result | Evidence |
| --- | --- | --- | --- | --- |
| 2026-11-24 | 2020.8.5 | Two XTX against three cards (TP3) | TP3 faster at 6 and 8 streams. Adopted | [record](../../../evidence/2026-11-24-vtp36-tp2-vs-tp3/README.md) |
| 2026-11-25 | 2020.9.2 | Two XTX in the regression sweep | Speed history only; its lossy wire was later rejected by the owner | [record](../../../evidence/2026-11-25-vtp57-regression-sweep-2020-9-2/README.md) |

Not tried: the two-XTX layout with the exact wire on a current release.

## Muse Glimmer 1.5 30B (dense)

| Date | Release | Tried | Result | Evidence |
| --- | --- | --- | --- | --- |
| 2026-12-22 | 2110.13.0 | Three cards with uneven ownership (TP3), int8 cache | Quality equal to two cards | [record](../../../evidence/2026-12-22-glimmer-tp3-bringup/README.md) |
| 2026-12-22 | 2.11 | Two XTX under the efficient undervolt | Two faults; two-card layouts stay at stock power | [GLM12](../../../planning/completed/run-glimmer-tp3/GLM12.md) |
| 2026-12-27 | 2130.5.0 | TP3 with BF16 keys and INT8 values against the two-card layout | 2,428,464 shared tokens against 1,567,472. Adopted | [record](../../../evidence/2026-12-27-glimmer-production/README.md) |
| 2026-12-29 | 2130.9.0 | Coded exchange from 524,288 elements | Adopted. Eight-client code reviews gained 2.48% and 6.03% with 2,426,400 shared tokens. | [record](../../../evidence/2026-12-29-glm16-exchange/README.md) |
| 2026-12-29 | 2130.9.0 | Short draft block from two sequences | +4-8 % at 4 clients, +10-19 % at 8. Adopted | [record](../../../evidence/ENG22-law/README.md) |
| 2026-12-29 | 2130.9.0 | Three cards, efficient power, 30 minutes | No fault or wrong answer | [record](../../../evidence/2026-12-29-efficient-power-soak/README.md) |

Not tried: expert helpers (the model is dense).

## NemoChonk Nano 95B-A7B

| Date | Release | Tried | Result | Evidence |
| --- | --- | --- | --- | --- |
| 2026-12-21 | Radiance 2.11 (development) | RX 6900 XT as expert helper, 2 to 8 GiB | Quality measured at each size; experimental, led to the next row | [record](../../../evidence/2026-12-21-nck10-helper/README.md) |
| 2026-12-22 | 2.11 and 2.12 | RX 6900 XT helper with two calibrated expert maps | Added 0.0047 and 0.0053 mean KL. Left off | [record](../../../evidence/2026-12-22-nemochonk/README.md) |
| 2026-12-23 | Radiance 2.12.1 | Experts ordered by use across three cards | Cold 32K prompt 1.8 % faster, fewer tokens a step. Not adopted | [record](../../../evidence/2026-12-23-nck22-heat/README.md) |
| 2026-12-23 | Radiance 2.12.1 | RX 6900 XT helper for cold experts (NCK22) | Quality passes; one client 11.85-12.22 ms against 11.25 ms. Not adopted | [record](../../../evidence/2026-12-23-nck22-helper/README.md) |
| 2026-12-27 | Radiance 2.13.0 | Expert split 214/214/84 with BF16 keys and INT8 values | 2,665,024 shared tokens against 1,048,640. Adopted | [record](../../../evidence/2026-12-27-nck25/README.md) |
| 2026-12-29 | 2130.9.0 | A 3M-token cache | Closed on paper: experts would leave the cards | [RSC68](../../../planning/completed/run-serving-configuration/RSC68.md) |
| 2026-12-29 | 2130.9.0 | Efficient power, 30 minutes | No fault or wrong answer | [record](../../../evidence/2026-12-29-efficient-power-soak/README.md) |

Not tried: helpers with the current 214/214/84 split.

## RX 6900 XT across models

| Date | Release | Tried | Result | Evidence |
| --- | --- | --- | --- | --- |
| 2026-12-23 | - | 2000 MHz and 272 W limits in the `efficient` profile | A precaution after host resets; speed and stability not measured | [record](../../../evidence/2026-12-23-rx6900xt-power-limit/README.md) |
| 2026-12-29 | source `de5ea0f40` | Starting a serving config with that rule | Works and restores after the fix | [record](../../../evidence/2026-12-29-flashnext-release-gate-6900-power/README.md) |
