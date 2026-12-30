# Qwen4 whole-expert controls, 30 December 2026

ENG29–ENG33. [Lab](../../../tools/lab/integrated/README.md). Qwen4 35B A3B IQ8R with the merged DFlash2 head. Model SHA256 0d1e5635e201971665c6e304e85fe039d8a2bbbe8d857a19f70318e9b0428494. BC Radiance 2140.7.1, stock power, exclusive GPU leases, ROCm 7.2.4. Source checkout 68d0a285e. The shipped TP3 layout answered 123 + 123 with 246. This sanity request proposed three tokens and accepted two.

Controlled runs use one client, 32,768 shared INT8 KV tokens, max length 32,768, max batched tokens 512, drafting off, no draft window override, n-grams in RAM, zero host KV. Each helper control uses a flat seed of 128 × 256 little-endian uint32 ones, round-robin placement, prequeue auto and no live moves. The rank-zero-only seed is excluded. Start A from qwen4-tp3-iq8r, B from qwen4-r9700-iq8r-2xtx-helpers. The TP2 helper control starts from qwen4-tp2-xtx-iq4r-r9700-helper with the same IQ8R file substituted. These compare complete topologies, including their kernel sets.

Median of three first attempts per short workload, 128 output tokens each. Decode in tokens/s. Last columns give first-token milliseconds for a 31,292-token retrieval and its repeat with 31,232 cached tokens. All returned ZX94173. Repeated short requests hit zero cached tokens. Each row starts a fresh server.

| Arm | Writing | Code | Cold | Repeat |
|---|---:|---:|---:|---:|
| A, TP3 86/86/84 | 147.13 | 146.67 | 6289 | 40 |
| B, R9700 and two XTX helpers | 104.43 | 104.27 | 6875 | 56 |
| B, second start | 104.06 | 103.93 | 6891 | 56 |
| A, second start | 147.13 | 146.61 | 6274 | 49 |
| TP2 XTX with R9700 helper, exploratory | 98.74 | 98.68 | 9316 | 74 |
| R9700 alone, split phase, exploratory | 121.25 | 109.65 | 29872 | 64 |
| XTX TP2 128/128, stock | 140.00 | 139.96 | 5703 | 41 |
| XTX TP2 128/128, split phase | 139.84 | 139.79 | 5718 | 48 |
| XTX TP2 128/128, trained order | 139.93 | 139.76 | 5653 | 43 |

A held 3440, 3440 and 3360 whole experts. Each B helper held 5120 slots (15.234 GiB) with prequeue active, and the engine held none. On the R9700 alone only 9122 of 10240 slots fit. The mover reported 182.12 GiB host to device over the run. The upstream link reported 16 GT/s ×4. This is a spill control.

The experimental architecture was compiled with the composed c67f4c5d1 headers and loaded only in private development copies of the 2140.7.1 runtime. The TP2 split-phase identity arm matched all 14 stock choices. The trained order changed 12 of 14 choices and showed no compelling speed gain. Reject it pending per-layer numerical comparison. Each arm reused the same measured memory plan for the same split. Isolate plan keys before promotion. The separate full-router training run produced 9,488 selections on each of 40 layers and 191,578 total in columns 128–255. Histogram SHA256 47743564b475696071fa09d69eea07d8ecc65fb18177656eb9f73df28b0279db.

The synthetic CPU check covers 360 routing cases with unique scores and exact integer products. It cannot establish native kernel or tie parity. The inventory mapped 41 features with no provider gaps. None of these checks qualifies in-process workers or Hy4.1.

## Single-process control

First lab prototype on stock build 640da4149 with the three entry points
relinked. Same inputs as B. The engine mapped two worker libraries and no
separate worker process served requests. Both XTXs loaded 5,120 experts and
reported native prequeue on. Both returned zero on stop. The front reported
held counts unavailable because it reads separate worker logs. All 14 choices
matched B. Writing 103.93 and code 103.83 tokens/s, cold retrieval 6,869 ms
and repeat 56 ms. No speed gain from moving the existing worker loops into
the engine with the same mailbox and disjoint devices. This is a feasibility
run, not a comparison with shared dense and expert devices.

## Three proposed tokens, DFlash2

Same controlled IQ8R workload and 32K cache as above. Use draft-hybrid off
and checkpoint-draft-window true. Both stock TP geometries hold whole experts.
Run in table order under exclusive build and GPU leases. All eight retrievals
returned ZX94173. Each start gave the same draft counts as its replicate.

| Arm | Writing | Code | Cold | Repeat | Writing accepted | Code accepted |
|---|---:|---:|---:|---:|---:|---:|
| TP3 | 221.67 | 240.52 | 6308 | 53 | 199/549 | 220/486 |
| TP2 | 225.43 | 224.55 | 5782 | 52 | 211/522 | 223/486 |
| TP2 | 225.65 | 225.02 | 5765 | 46 | 211/522 | 223/486 |
| TP3 | 222.23 | 240.21 | 6297 | 38 | 199/549 | 220/486 |

The TP3 engine placed the two attention KV heads on the XTXs. The R9700
still held 72.78 MiB of cache state against 226.96 MiB per XTX. Without
drafting those figures were 43.22 and 200.97 MiB. The extra rank helped
code decode but lost on these writing prompts and cold long prefill.
Prompt-dependent acceptance and different generated tokens limit inference
about kernel speed. These are single-client diagnostic results.

## Local execution on shared TP devices

The second ENG32 run using the portable builder matched all 14 standalone
choices at 103.58 writing and 103.48 code tokens/s. Retrieval took 6,872
and 54 ms. Its log ends during shutdown after zero outstanding admissions.
Only the first run logged both final worker return codes.

ENG33 uses engine-local whole experts with the TP2 IQ8R split above. The
same two XTXs perform dense and routed work. Both logged nonzero gate/up
and down handles for their local expert spans, starting at 0 and 128. The
engine owns its tables. No separate process or helper queue serves them.
This differs from ENG32 which retains a mailbox with dedicated devices.

Each row below uses a fresh service, drafting off, one client, 32K cache.
All 14 choices per row matched stock. Timings are independent of profiling.

| Local dispatch | Writing | Code | Cold | Repeat |
|---|---:|---:|---:|---:|
| Shared FFN on second lane | 131.03 | 130.83 | 5730 | 48 |
| Shared up first, native down | 139.43 | 139.45 | 5721 | 47 |
| Entire shared FFN first | 137.82 | 137.75 | 5718 | 53 |
| Native order with TP3 exchange tuning | 140.27 | 140.15 | 5703 | 48 |

The second lane adds two record/wait pairs per layer. The recorded pass
grew from 941 to 1,101 records, while dispatches stayed at 938 and
unordered dispatches fell from 231 to 111. Moving just the shared up
stage forward on one lane restored the original counts. Moving the
entire arm reduced unordered dispatches to 191. Keep the stock order.

[Device profile](schedule.tsv) uses the first writing and code prompts
twice each plus the startup check, 536 hc_enter calls per rank. Both
arms matched the four unprofiled choices. qref uses stock ordering and
qside uses the second lane. The collective column includes one all_reduce
and 40 each of ar_hc_write and ar_gather_hc_write per step, including their
local math. Idle sums per-lane gaps, including time while another lane
is busy. Neither column isolates transfer time. Profiling changes execution,
so use the unprofiled runs for the actual slowdown.
