# RSC58: RX 7900 XTX helper against copying overflow experts into the R9700

Model and layout: Qwen4 IQ4R on one R9700 (`qwen4-r9700-iq4r`), test copies with a larger cache. Radiance 2.13.0, one build for all arms, RAM cache off, one difference between the arms: the helper.

- **Host**: overflow experts are kept in host memory and copied into the R9700.
- **XTX**: the least used experts live and run on one RX 7900 XTX.

## Result

**With experts really off the card, the helper wins in every case that can be compared. With a cache of the shipped size it does not.**

| Cache 1.6 million tokens, filled | Host | XTX |
|---|---:|---:|
| 1 client, 3 drafts a step, ms/step (2 starts each) | 13.83, 13.83 | 11.01, 11.01 |
| The same, tokens/s in decode | 168, 168 | 212, 212 |
| 1 client after a 54K prompt, ms/step | 18.78, 18.24 | 12.29, 12.39 |
| First token of that 54K prompt | 31.4, 31.4 s | 7.65, 7.64 s |
| 8 clients, tokens/s, median of 3 rounds | 338, 346 | 736, 748 |

| Cache 1,048,576 tokens (shipped size) | Host | XTX |
|---|---:|---:|
| 1 client, cache nearly empty, ms/step, median of 3 rounds | 11.05, 11.21 | 12.70, 12.76 |
| 8 clients, cache nearly empty, tokens/s, median of 3 rounds | 884, 877 | 778, 741 |
| Repeated 54K prompt, cache nearly empty, first token | 0.37, 0.37 s | 0.42, 0.41 s |
| 1 client after a 54K prompt, 512 tokens, ms/step (`m1`, `m2`) | 12.24, 12.29 | 12.24, 12.20 |
| First token of that prompt | 7.50, 7.54 s | 6.44, 6.45 s |

At the shipped size the overflow fits into cache and working memory that the engine lends to experts, so there is nothing to win in decode. Long prompts take that memory back; there the helper is about 1.1 s faster.

## The check that decides the one-client case

An earlier one-client comparison could not be read: draft length follows the step time, so the host arm drafted 2 to 5 tokens a step and the helper arm 4 to 5. There the host arm had 10.2 to 13.7 ms a step and the helper arm 11.5 to 12.0, with fewer steps for the same text. The last run fixes the window at 3 in both arms. Order XTX, host, host, XTX; cache filled to about 1.5 million tokens; six different prompts of about 512 tokens, 512 generated each.

| Start | Steps | Drafted a step | Tokens a step | ms/step |
|---|---:|---:|---:|---:|
| XTX 1 | 1,307 | 3.00 | 2.337 | 11.011 |
| Host 1 | 1,314 | 3.00 | 2.329 | 13.831 |
| Host 2 | 1,316 | 3.00 | 2.328 | 13.833 |
| XTX 2 | 1,307 | 3.00 | 2.337 | 11.008 |

The rule set before the run: the helper passes if it is not slower than host in either pair by more than two starts of one arm differ. It is 20 % faster a step. It is also faster in each of the six prompts; the closest is prompt 6 with 10.85 against 12.68 ms. The host arm copied about 23,260 experts onto the card in a run, the helper arm about 810.

Three drafts are fewer than the layout uses. These tokens/s say nothing about the shipped draft window.

## What the hand-over costs

From profiled runs with a nearly empty cache, one client. Profiled times are used for the split only.

| us a layer | No helper | XTX helper |
|---|---:|---:|
| Publish the request | - | 18.9 |
| Collect and merge | - | 22.6 |
| Gather (replaced by the merge) | 9.5 | - |
| Extra scatter | - | 6.7 |
| Sum | 9.5 | 48.2 |

The difference is 1.55 ms in a step of 40 layers and explains nearly all of the 1.6 ms by which the helper loses at the shipped size. Only 15 % of the layers had work for the helper, so most of it is paid for nothing. The helper's own computing is not on the critical path.

Publishing only when a layer has work would save an estimated 0.6 to 0.7 ms a step. That leaves the helper about 1 ms behind where all experts fit on the card.

## Limits

- One model, one engine card, one kind of filling text.
- Two starts for each arm in every cell. The RX 6900 XT has one start with a full cache.
- Earlier helper arms (KSR12 step 3 and the first repeat here) gave the helper the busiest experts by mistake. They are not used.
- The RX 6900 XT as helper was slower than the XTX in all full-cache cells: 1 client after 54K 18.2 ms/step, 8 clients 211 tokens/s.
- Prompts are compared by first token only. Replies were not scored; the arms run the same experts on different cards.
