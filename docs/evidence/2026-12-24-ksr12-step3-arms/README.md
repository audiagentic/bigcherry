# KSR12 step 3: Qwen4 IQ4R overflow experts in host memory, on an RX 7900 XTX or on an RX 6900 XT

Date: 2026-12-24 (UTC). Layout `qwen4-r9700-iq4r` at 1,048,576 cache tokens, Radiance 2.12.1, one build of commit
`d45f7ef48` (helper prequeue allowed for IQR experts; that commit was a work-in-progress branch), all cards at stock
power. Test copies of the runtime configuration; the installed release was not edited.

**Correction, 2026-12-25 (UTC): the arms do not compare a helper with copying experts from host memory (RSC58).**
The measured times stand; what they compare was wrong here.

- Host-memory arm: the cache was nearly empty, and the engine lends unused cache memory to experts. Its log gives 1,312
  lendable places (1.94 GiB, the whole overflow) and 1,321 distinct experts promoted. During the measurement the
  overflow experts were on the R9700, not copied from host memory at each step.
- Helper arms: the helper was not given the least used experts. The list inverted a count file of rank 0 of a two-card
  layout, which has no counts for experts 128 to 255 of any layer, so those looked unused. In the trace the helper got
  about 48 % of the expert calls.
- The main cause, found later on 2026-12-25: the owner map reserves the busiest 9,019 experts for the engine and gives the
  helper the rest, so an inverted list leaves it the busiest ones. By counts recorded on this layout, its 1,221 experts
  take 24 % of the calls; the least used 1,221 take 0.5 %. A plain count file (form `counts`) is the right input.

The step 5 conclusion below rests on these arms and does not stand. RSC58 and KSR12 rerun the comparison with counts
recorded on this layout and with a full cache.

The helper holds only the overflow experts, within a 2,048 MiB budget (meant to be the least used; see the correction). In the helper arms
48.42 MiB of experts a rank stay in host memory; in the host-memory arm 1.94 GiB do.

Load: `bigcherry.bench.stream_bench`, seed 11, `--no-calibrate`, 3 repetitions. 256 prompt and 256 output tokens at
1 and 8 clients; a 32,768-token prompt with 16 output tokens for the time to first token. Two starts an arm, both shown.

| Overflow experts in | Step, 1 client, ms | Tokens a second, 8 clients | Time to first token, 32K, ms |
|---|---:|---:|---:|
| Host memory | 11.42, 11.35 | 881, 868 | 364, 370 |
| RX 7900 XTX helper, prequeue and combine | 13.70, 13.73 | 655, 652 | 522, 521 |
| RX 7900 XTX helper, no prequeue | 18.74, 18.64 | 555, 524 | 641, 640 |
| RX 6900 XT helper, prequeue and combine | 178.4, 178.4 | 86, 85 | 2,087, 2,088 |
| RX 6900 XT helper, no prequeue | 189.7, 189.9 | 89, 91 | 1,989, 1,984 |

Order: XTX, 6900 XT, host, host, 6900 XT, XTX with prequeue; then XTX, 6900 XT, 6900 XT, XTX without.

## Traced runs

Separate runs, one client, mailbox trace on every 8th helper request. Medians over the requests of 8 rows or fewer
(the decode requests), microseconds.

| Helper | Requests | Helper's own time | Engine's wait |
|---|---:|---:|---:|
| RX 7900 XTX, prequeue | 1,069 | 124 | 52 |
| RX 7900 XTX, no prequeue | 1,244 | 226 | 182 |
| RX 6900 XT, prequeue | 1,144 | 4,226 | 4,160 |
| RX 6900 XT, no prequeue | 1,209 | 4,475 | 4,435 |

## Step 5: no own kernel on the plan's rule

The rule: take the traced step, remove the kernel time, and compare what is left with host memory. Calls a step were
not counted; at most one a layer, so 40. Removing the whole median wait of 40 calls (more than the kernel time the
engine can gain back) leaves:

- RX 6900 XT, prequeue: 178.4 - 40 x 4.16 = 12.0 ms
- RX 6900 XT, no prequeue: 189.8 - 40 x 4.44 = 12.4 ms

Host memory takes 11.35 to 11.42 ms. What remains after the kernel is still slower, so by the plan's rule no kernel
is written for this layout. Fewer than 40 calls a step would leave more, not less.

Limits: the waits come from the traced runs and the step times from the runs without trace. The launch-grid cause
recorded in KSR12 (empty workgroups in the IQR row) was not changed or measured again here.
