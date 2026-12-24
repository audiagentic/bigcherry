# Qwen4 expert helpers with prequeue: still slower than host RAM

24 December 2026 (AEDT). Radiance 2.12.1 build with IQR helpers allowed to prequeue (branch `node/prequeue-iqr`), stock
power. `qwen4-r9700-iq4r` at 1,048,576 cache tokens, one session. A keeps the experts that do not fit (48 MiB) in host
RAM; C and B put 2,048 MiB of experts on an RX 7900 XTX and an RX 6900 XT helper. Two starts an arm, one client with
256 prompt and reply tokens, eight clients the same.

| Arm | Prequeue, combine | ms a step, 256-token prompt | ms a step, 32K prompt | tok/s, 8 clients |
|---|---|---:|---:|---:|
| A host RAM | - | 11.4 | 11.8 to 12.2 | 868 to 881 |
| C XTX helper | on | 13.7 | 13.8 to 14.1 | 652 to 655 |
| C XTX helper | off | 18.7 | 21.8 to 22.3 | 524 to 555 |
| B 6900 XT helper | on | 178 | 180 | 85 to 86 |
| B 6900 XT helper | off | 190 | 188 | 89 to 91 |

- IQR prequeue works: the helper claims its tables, and the one-client replies and the 32K-prompt replies hash the same
  with prequeue on and off (XTX four starts, 6900 XT four starts). Eight-client replies differ between starts of the
  same arm, so they say nothing here.
- On the 6900 XT, eight clients read 85 to 86 tok/s with prequeue on against 89 to 91 off, although a one-client step got
  shorter. No shipped layout runs IQR helpers.
- Host RAM is still faster on this layout, where little overflows.

## Where the hand-off time goes

One lab start a setting with the mailbox trace on every 8th helper request; medians for requests of 8 rows or fewer.
The engine's local work is `local_us`, its wait for the helper `wait_us`, both on the engine clock; the kernel time is
the helper's own clock.

| Arm | Helper kernel, us a call | Engine waits, us a call | Outside the kernel, us a call | Publish, us a call |
|---|---:|---:|---:|---:|
| XTX, on | 124 | 52 | 12 | 16 |
| XTX, off | 226 | 182 | 32 | 16 |
| 6900 XT, on | 4,226 | 4,160 | 18 | 15 |
| 6900 XT, off | 4,475 | 4,435 | 39 | 16 |

With 40 layers a step:

- XTX with prequeue: the engine waits 2.1 ms a step for the helper's kernel beyond its own work, and publishing adds
  0.6 ms. That is about the 2.3 ms between C and A.
- 6900 XT: 169 ms a step is the upstream IQR kernel itself, which launches thousands of nearly empty workgroups for a
  few rows (KSR12). The hand-off is not the cause, and a faster kernel there could not beat host RAM on this layout.

## TP2 IQ8R: the refused claim

`qwen4-tp2-xtx-iq8r-r9700-helper` with prequeue on auto now starts and serves: the claim returns -16, both small lanes
say so and take the original path. The refusing check is "a table that is not settled", on both lanes:

`checked 0, n 128, mirror 0, device 1, carved 1, full 0, pending 0`

A table of 128 entries is carved on the card but was never checked or filled: no op had issued it when the warm step
ended. Why that op does not run in the warm step on this layout is not yet known; it is RSC54's open point.

## TP2 IQ8R with a helper, after the claim fix

The claim was refused because a block declares the unfused gate/up projection beside the fused one and issues only the
fused one, so one of its weight tables was never issued. A never-issued table may now be claimed. Layout
qwen4-tp2-xtx-iq8r-r9700-helper, one build, order on, off, off, on; medians of 3 repeats.

| Case | prequeue on | prequeue off |
|---|---|---|
| 1 client, ms/step (256-token prompt) | 15.5 | 20.05 |
| 1 client, ms/step (32K prompt) | 16.5 to 17.1 | 21.0 to 21.1 |
| 8 clients, tok/s | 334 to 342 | 444 to 445 |

One-client replies are identical on and off. Eight-client replies differ between runs of the same arm, so they are not
compared.

Eight clients are slower with prequeue on. Only the small lanes (8 rows or fewer on this layout) are pre-queued; with
drafting, eight clients send about 32 rows a step to the large lanes, which take the stock path in both arms. In a
traced run the large lanes' calls wait 751 to 756 us with prequeue on against 468 us off, while the helper's GPU time is
about the same (492 and 453 us): the calls start about 250 us late while the small lanes hold pre-queued chains. The
start delay is bimodal (about one call in ten starts on time). Eight hardware queues instead of the default change
nothing. What holds the large lane back is not yet known. The candidate layout keeps prequeue off.
