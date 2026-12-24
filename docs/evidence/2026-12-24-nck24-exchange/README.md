# NemoChonk three-card exchange

Four pieces reduced mean cold request time by 15.6% at 32K and 15.9% at 128K. All six mean decode rates were at least as high as the default. Eight pieces took longer on both prompt lengths and averaged 2.5% fewer tokens per second than default at eight clients and temperature 1.

## Conditions

Run the native engine on build `1091e75649c0236e09e6569ee2dfc1fa` with the ordinary plugin list from `nemochonk-tp3-xtx` at 0401eddc9. Leave the experimental library unloaded. Use two XTX ranks and one R9700, 164/164/184 experts, exact host exchange, eight sessions, BF16 auto cache, adaptive depth up to three and coupled block verification. The pool was 8,192 MiB per rank. Every start gave 1,243,872 shared tokens. All experts remained resident with zero promotions, demotions or staging on each rank.

Start a fresh process for each run in order default, four, eight, eight, four, default. Leave RADIANCE_TUNE unset for default. For the other two use the launcher's export below, changing only ts_pieces for eight.

```text
all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1
```

At temperatures 0 then 1, run one, four and eight clients in sequence. Cycle through the six Gate E prompts in REAL, using seed 7123 plus request index. Generate 192 tokens ignoring EOS. Use six serial requests or three waves of concurrent requests. Then send one cold completion per length with one generated token. For length n, start with ID 629 and append 1000 + ((317j + n) mod 30000) for j from zero through n − 2. Check zero cached tokens. Times include the HTTP round trip. The [run record](exchange.json) includes response hashes for greedy requests and per-run draft statistics.

## Measurements

| Pieces | 32K seconds | 128K seconds | T0 tokens/s at 1 / 4 / 8 | T1 tokens/s at 1 / 4 / 8 |
|---|---|---|---|---|
| Default | 9.599, 9.647 | 38.923, 39.023 | 189.6 / 422.1 / 629.3 | 197.6 / 436.3 / 632.3 |
| 4 | 8.117, 8.125 | 32.490, 33.080 | 190.4 / 438.5 / 637.1 | 198.0 / 438.6 / 640.0 |
| 8 | 8.632, 8.612 | 35.151, 34.895 | 190.3 / 436.8 / 631.9 | 203.2 / 445.7 / 616.6 |

Treat decode as a regression screen. Two runs per setting give little precision. At four greedy clients the step time barely changed (17.517 to 17.522 ms) while mean verification depth rose from 2.647 to 2.739. The increase in output tokens per step explains the higher rate.

All six solo greedy hashes matched across all six starts. Under concurrent adaptive drafting even the two default runs differed on 9 of 12 responses at four clients and 15 of 24 at eight. Relative to the first default run the four-piece runs differed on 3 and 10 at four, 21 and 9 at eight. This test cannot establish concurrent bit identity.

For a separate greedy check, fix draft depth at three. Start once with the default exchange and once with four pieces. Use the same token formula at 2,048 and 32,768 tokens, seed 3227 and 192 generated tokens ignoring EOS. With no cached prompt tokens both starts produced identical SHA-256 hashes of the completion text at both lengths.

| Input tokens | SHA-256 of the UTF-8 text in both runs |
|---|---|
| 2,048 | `cce42c95d573fd35825d0c37683f4eb4339f055548f828536385c23fcc3a8877` |
| 32,768 | `405116345c1c42d083f24338050aacbb06658cab14ebf3f5bef9ae90ca4b732e` |

## Serial split and contention

The four-piece setting took 8,307.06 ms for an unsplit profiled 32K request and 9,198.15 ms with two serial 1,024-row pieces per 2,048-row chunk. Profiling changes synchronization. Keep these measurements separate from the unprofiled comparison.

In a private diagnostic, use the same pinned serial build. Replay two exact reductions on a separate zero-filled 1,024-row buffer between successive real boundaries. Lane 1 always issues those reductions. Either wait before starting the local segment on lane 0 or wait at its end. Alternate these conditions in ABBA order over 16 chunks. Time the current stream on each lane with AQL timestamps enabled. Exclude two invalid attempts with timestamps disabled and with both event pairs on the default lane. The final run captured 257 intervals per rank per chunk. The final full-width reduction issues two halves in one interval.

| Device or operation | Wait first, ms | Run together, ms | Ratio |
|---|---:|---:|---:|
| XTX 0 local work | 2096.43 | 2368.74 | 1.130 |
| XTX 1 local work | 1991.84 | 2377.73 | 1.194 |
| R9700 local work | 1136.22 | 2423.44 | 2.133 |
| XTX 0 GDP chunk | 183.14 | 371.11 | 2.026 |
| XTX 1 GDP chunk | 179.49 | 430.77 | 2.400 |
| R9700 gemm_nt_q | 203.70 | 545.53 | 2.678 |
| Exchange, sum of shortest rank times | 7856.86 | 7801.63 | 0.993 |

To estimate a pipeline, multiply each rank's local durations by its own aggregate ratio and reduction times by the exchange ratio. Keep full route gathers, both lane dependencies, the split tail (123.49 ms) and remaining split overhead (294.66 ms). Compared with pinned unsplit, the ideal 6,982.11 ms projection (15.95% saving) becomes 7,929.13 ms (4.55%). Flooring the exchange ratio at one gives 7,953.72 ms (4.25%). The probe deliberately sustained exchange traffic. A real schedule could expose different contention. Park overlap until a lighter exchange or different scheduling reduces contention on the R9700 and a new projection clears 10%.

## Combined launcher control

A stock bc-serve start with a fresh store on the same build used the restored shared KV budget of 1,048,576 tokens, automatic host KV, the resumable checkpoint calibration and the four-piece exchange. Only the listening port was changed for the run. The shared cache reported 1,048,640 tokens across eight sessions. The RAM tier reported 15,608 MiB. Usable expert slots after subtracting the 32 shadow slots were 4,756 / 4,756 / 5,336, covering every unit. All ranks reported zero promotions, demotions and staging.

The cold 32,768-token completion took 8.039 seconds. Repeating the same request immediately took 0.524 seconds with 30,720 cached tokens. Both generated one token. An immediate return verifies prefix reuse but cannot identify which tier served it. This check uses the launcher's measured 18,336 MiB host pool per rank. It is separate from the direct-engine timing comparison above.
