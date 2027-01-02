# NemoChonk production layout: one step by exchange, waiting and kernels (NCK23 step 1)

2 January 2027. Release 2140.9.2, `nemochonk-tp3-xtx` on a test copy (own port), stock power, two XTX and one R9700,
214/214/84 experts, 2,674,912 cache tokens, all cards leased and the host otherwise quiet. Three starts, one run
each, no fault lines, no failed requests. Production was not changed.

## Rates, without per-operation timing

| Workload (`load.py`, 512 tokens a reply) | tok/s | Step | Tokens a step |
|---|---:|---:|---:|
| 1 client | 188.1 | 11.39 ms | 2.22 |
| 8 clients | 616.8 | 22.12 ms | 14.27 |

The Gate E load sample on the same start: easy text 304 and 1,110 tok/s, real tasks 192 and 598. The host load
average was still 5.5 when this start began (2.4 and 3.4 at the other two).

## Where a step goes

From a second and third start with `profile-ops`, last cumulative table minus the first (903 steps at one client,
256 at eight). Timing slows the step to 20.1 and 32.6 ms, so read these as shares, not as the untimed milliseconds.
Full output: [1 client](split-1-client.txt), [8 clients](split-8-clients.txt); `split.py` reads an engine log.

| ms a step, timed | 1 client: XTX / R9700 | 8 clients: XTX / R9700 |
|---|---:|---:|
| Exchange itself (least-waiting card at each of 107 exchanges) | 2.2 / 2.2 | 4.4 / 4.4 |
| Waiting beyond that | 1.4 / 4.2 | 1.7 / 9.5 |
| Expert GEMMs | 3.0 / 1.3 | 9.1 / 3.8 |
| Mixers (GDP; attention on the R9700) | 2.2 / 1.5 | 2.8 / 1.7 |
| Router, latent, scatter, gather | 1.6 / 1.4 | 2.1 / 1.6 |
| Residual reads, writes, norms | 1.7 / 1.3 | 2.0 / 1.4 |
| Drafter, ops on its own weights (a lower bound) | 0.9 / 0.9 | 1.3 / 1.1 |
| Shared expert | 0.8 / 0.7 | 1.1 / 0.8 |
| Other (output head, activation quantisers, adds) | 1.7 / 1.7 | 1.9 / 1.9 |

A card launches about 680 kernels a step besides 117 exchanges.

## What is still worth building

These are bounds from shares of single runs. The replay (NCK23 step 2) was not run.

- **Faster XTX expert kernels: yes, for load.** At eight clients they are 9.1 ms against 3.8 on the R9700, and the
  R9700 waits 9.5 ms. A fifth off would take about 1.8 ms off the XTX path, of the order of 7 % of the step. With one
  client the same gain is about 0.6 ms of 20.
- **Joined mixer and expert exchange: small.** It removes 28 exchanges a step. At the measured cost of an exchange
  (19 us at one client, 38 at eight) that is at most about 0.5 and 1.1 ms, about 5 % of the untimed step, and less where
  the cost is bytes and not latency. Evening out waiting could add to it; only the replay can say how much.
- **Short draft vocabulary (NCK29): about 3 % at most** with one client. The draft head is 0.14 ms a call.
- **Three-rank fused exchange: undecided.** Its gate is launch overhead above 15 % of the untimed step, and
  per-operation timing cannot measure that: it adds the barriers that create the gaps (2.4 ms a step here).

## Not measured

- Waiting is from the mean of each exchange, not step by step, so uneven steps are hidden (measurement 2 asks
  for 200 single steps).
- Kernel time by route count (measurement 3) and the route digest across cards (measurement 4) need
  instrumentation and were not run. Measurement 4 is still required before a joined exchange.
