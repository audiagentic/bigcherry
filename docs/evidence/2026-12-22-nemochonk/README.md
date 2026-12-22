# NemoChonk Nano placement and drafting decision

Use [layout A](../../../engines/radiance/configs/nemochonk-tp3-xtx.yaml). The performance and paired quality data below were collected on the 2.11 development build with the corrected INT8 prefill wait. The development build included experimental MXFP4 work. Treat these as placement measurements, separate from release verification.

## Dense placement and expert residency

With 150/150/212 whole experts per layer, BF16 KV and drafting off, A put 6144 dense rows on each XTX. B assigned 4864/4864/2560 rows across both XTXs and the R9700. Single-client and four-client output rates were 128.85 and 353.91 tok/s for A, 129.47 and 361.03 for B. A took 11.888 s for the 32K trial and B took 12.091 s. Both had 1,048,672 pooled tokens with no expert moves. On the initial four-document screen against the original trunk A matched five more positions than IQ8R TP1 and B matched 23 fewer out of 7,104. This small sample did not establish a quality difference. We chose A for the larger screen.

Adding three draft tokens at that split triggered 5,354 R9700 promotions and raised solo decode steps from about 7.5 to 28 ms. Four 196,608-token slots restored residency. Moving 14 more experts to each XTX restored the full window with drafting. At 164/164/184 the pool held 1,048,656 tokens and all three ranks reported zero promotions, demotions and staged transfers.

## Matched drafting trial at 164/164/184

Run the [lab procedure](../../../tools/lab/radiance/README.md#nano-drafting-and-quality) against each fresh server. Each cell covers six prompts, 128 tokens per request, 768 tokens solo or 1,536 with four clients. Throughput includes prompt time. Acceptance counts draft tokens only. These short runs do not predict generation speed at full context.

| Temperature | Clients | [Off](mtp0.jsonl) tok/s | [Depth 3](mtp3.jsonl) tok/s | Decode ms/step off → 3 | Aggregate tokens/step off → 3 | Accepted |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 122.33 | 183.63 | 7.51 → 11.52 | 1.00 → 2.43 | 48.1% |
| 0 | 4 | 320.58 | 355.94 | 9.93 → 19.98 | 3.97 → 8.91 | 47.6% |
| 1 | 1 | 121.55 | 187.89 | 7.57 → 11.66 | 1.00 → 2.51 | 50.9% |
| 1 | 4 | 316.76 | 354.63 | 9.99 → 20.42 | 3.98 → 9.29 | 49.4% |

At temperature zero, seed 8129, ask “List the first ten square numbers, then explain the difference between each adjacent pair.” Request 96 tokens with raw IDs and the top two log probabilities. Off and block verification agreed on the first 53 tokens. At token 54, space and space followed by n swapped places. The margins were 0.01164 and 0.07879 log units. Both continuations listed the same squares and differences. This near tie prevents a claim of token identity.

## Paired quality against native BF16

On 2026-12-22 the owner approved scoring both placements against the native BF16 trunk. Both containers preserve the original packed MXFP4 experts. The old direct TP3 versus TP1 diagnostic limits were mean KL 0.00307, p99.9 KL 0.084 and top-1 agreement 96.8%. Even the native trunk across layouts measured 0.005654 mean KL in a separate cross-build screen. Direct distance cannot identify which placement better preserves the original distribution.

Record 16 documents across code, prose, dialogue and maths on one build, one sequence, 8192 context, batch 2048, BF16 KV, exact wire, no pipeline or speculation. Set `kld-corpus` to the generated JSONL and a fresh `kld-record` directory for each arm. Use the R9700 for native and IQ8R TP1, then the selected TP3 ownership for IQ8R A. The respective host pools were 55000, 49888 and 18336 MiB. Check SHA-256 before recording.

| Input | SHA-256 |
|---|---|
| Native trunk | `c2d70795114550f5e859eef37ed381adcd381ecf4a0504316b8a67457d7934e4` |
| IQ8R and INT8 head | `d56c59dbd7310c4dac42d69878b84bea2504abb2f764d742548e9a3561c4da29` |
| Corpus | `7fc9faf56e90fcd51e315616bea8553c51bfa823df836f3037488f4b80bfd739` |

Restore FP32 top entries over the FP16 tails, normalize, then compute KL from native to each arm on identical tokens. Resample whole documents in pairs 50,000 times with seed 20261222, weighting scored positions equally. [Paired results](paired.json) cover 4,202 positions.

| Metric | TP1 | A | A minus TP1 | 95% interval |
|---|---:|---:|---:|---:|
| Mean KL | 0.00611945 | 0.00636979 | +0.00025035 | −0.00022645 to +0.00067721 |
| Top-1 matches | 96.86% | 96.86% | 0 pp | −0.633 to +0.679 pp |

Both matched 4,003 positions, each alone matched 67, and neither matched 65. A's p99.9 KL against native was 0.11622. Both intervals include zero and pass NCK07. A small loss remains possible.

### What the 132 disagreements mean

Top-1 agreement counts positions where A and native BF16 prefer the same next token. It does not measure whether a finished response is correct. In 114 of the 132 disagreements, A chose BF16's second choice. The median gap between BF16's probability for its own winner and for A's choice was 1.28 percentage points. At the largest gap (31.67 points, zero-based row 1060 in the code sample), A chose the recorded next token, which BF16 ranked fourth.

| BF16 probability for its preferred token | Positions | A disagreed |
|---|---:|---:|
| At least 50% | 2,331 | 1 |
| At least 75% | 1,651 | 0 |
| At least 90% | 1,258 | 0 |

These cumulative groups overlap. They describe this sample and were examined after the gate. As a separate check, compare the top prediction with each document's actual next token. Native BF16 and A both matched 2,244 of 4,202 tokens. They matched 2,220 together and each matched 24 the other missed. On 84 of the 132 disagreements neither chose the recorded token. A different plausible continuation can also be valid. The sample has just 419 dialogue positions and 373 maths positions, so do not infer equivalence in chat, reasoning or long-form code.

## Alternatives

- Two calibrated 6900 XT helper maps freed 642 R9700 slots each. Global and layer-specific placement added 0.004710 and 0.005304 mean KL respectively. Leave the helper off. The Flash-Next style worker trial reached 159.90 aggregate tok/s.
- BF16 keys and INT8 values reduced the undrafted million-token pool from 9.04 to 7.16 GiB. The B screen added 0.006474 mean KL. Keep BF16. The [separate capacity trial](../../planning/completed/run-nemochonk-tp3/NCK11.md) completed two 1,048,576-token sessions with 204/204/104 and no drafting. Its result does not extend the selected profile's per-request limit.

## Isolating repeatability from placement

Repeat each GDP projection six times on the first 1,734-row step with the live weights and 164/164/184 split. Input codes and scales were identical. Outputs varied in 3 of 32 blocks on the first XTX, 8 of 32 on the second and none on the R9700. A unit-weight fixture passed 160 calls on each XTX even before the fix. The live inputs revealed a defect that fixture missed.

The original gfx1100 prefill loop reached a workgroup barrier after two outstanding LDS stores on its back edge. Draining them with `s_waitcnt lgkmcnt(0)` immediately before the barrier restored stability in all 96 rank/block combinations. A and B reproduced the stronger synchronization control byte for byte. Fresh self comparisons matched 100% of top tokens with mean KL about 1.84e-7 on 7,104 positions. The 2.12 base carries the shared fix and built-code audit.

A separate 32-row intervention forced TP1's top ten router IDs and weights for 28 blocks. Relative L2 error at block 39 fell from 0.09784 to 0.04026 on A and 0.06737 to 0.03957 on B. Routing amplified the differences. A residual remained even when every route matched. The intervention did not measure full-corpus quality.

## Prefill

With 150/150/212, the serial A and B trials took 13.813 and 13.932 seconds for 32K. Splitting the GDP work took 14.181 and 14.202 seconds. Splitting the shared projection took 13.824 and 13.874 seconds. The split executed on all ranks. Neither showed a repeatable improvement, so keep pipelining off. These observations and the 11.888/12.091 second placement comparison above are separate trials. The short decode samples exceeded the 130 solo and 300 aggregate stretch targets with MTP. The 32K timings did not reach 4,000 prompt tokens/s.

## Cold retrieval with drafting

Call `nck04_depth.probe` with size 250512 and seed 7193 after startup and the short greedy and sampled checks. The [response](retrieval.json) returned all three codes in order at offsets 25,000, 125,000 and 225,000. Of 250,000 prompt tokens, zero came from cache. The engine reported 100.69 s to the first token (about 2,483 prompt tokens/s including startup of the request), 163 generated tokens and a stop finish. The client measured 101.58 s total. All ranks recorded 258 mover dispatches each with zero promotions, demotions and staged transfers. This is one retrieval probe. It does not establish reasoning quality at depth.

## Radiance 2.12 release verification

The production lane used source pin `45bdf760b6269c60f172a84ff5cad84107717569` and build `c965b654441e4c57f6e766daaa438922`. It includes the two ownership patches and no experimental cache or helper patches. The model store copy matched the research container byte for byte.

The initial 2.12 Nano build exposed a second outstanding-store path at the fused A/B tail barrier of the gfx1100 GDP anchor. The compiled-code audit flagged 14 variants. Only the GDP wrapper now includes the rewritten GDP source. An LGKM drain immediately before the loop barrier cleared all 14 findings. The rebuilt audit checked 36 GDP functions with barriers and 5,538 across the entire plugin with zero findings. There was no observed output error specifically attributed to this barrier.

Repeat the three 16-document recordings with this build. The top entries matched the earlier binary files byte for byte for native, TP1 and A. The complete [paired report](paired.json) was identical after removing local input paths. The native owner admitted the profile, ran its canary and logged the expected spans at stock power. Drafting off and depth three repeated the same token 54 near tie as the development test. The sampled run confirmed `spechub_mtp_couple_verify` on device. All 100 deterministic one-token requests returned token 34 with the same log probability. A continuous 30-minute soak was outside this check.

The undrafted pool had 1,048,672 tokens and the drafted pool 1,048,656, including 10.20 GiB on the attention rank. All ranks reported zero promotions, demotions and staged transfers on both runs. The live `/graph` export yielded 55 selected bands for the gfx1100 plugin. Reproduce the release fixtures with the unmodified export and the matching library.

```bash
python3 tools/tests/release/shipped_graph_selections.py --config nemochonk-tp3-xtx --graph "$GRAPH"
python3 tools/tests/release/test_libr3d_bc_own_rows.py --refresh "$LIBR3D_BC_SO"
```

The production libr3d-bc CTest ran all 221 built-plugin tests with no failures or skips. The row fixture adds 17 Nano registrations. The 121 earlier registrations retained identical answers. The older IQ8R boundary test now checks the full registry size and ABI 52 from this pin.

### Hybrid lookup on 2.12

On build `c965b654441e4c57f6e766daaa438922` before the exclusive-card AQL change, keep MTP at depth three with block verification and coupling. Toggle only `draft-hybrid`. Use the [lab recipe](../../../tools/lab/radiance/README.md#nano-drafting-and-quality) with fresh servers, the same prompts and three repetitions per cell. The [samples](hybrid.jsonl) below are summarized by median. One and four clients used the four-slot profile. Eight used eight 131072-token slots, with 1,048,640 pooled tokens. All arms had zero promotions, demotions and staged transfers.

| Temperature | Clients | Off tok/s | On tok/s | Off ms/step | On ms/step | On tokens/step | On acceptance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 180.13 | 183.81 | 11.54 | 11.57 | 2.43 | 48.2% |
| 0 | 4 | 343.24 | 344.33 | 19.73 | 19.68 | 8.56 | 49.5% |
| 0 | 8 | 281.36 | 278.45 | 50.14 | 50.87 | 16.39 | 46.1% |
| 1 | 1 | 189.57 | 198.40 | 11.70 | 11.73 | 2.66 | 56.3% |
| 1 | 4 | 346.39 | 348.24 | 20.30 | 20.25 | 8.86 | 49.6% |
| 1 | 8 | 280.18 | 273.12 | 51.19 | 52.29 | 16.84 | 48.6% |

Keep the 2.12 default on for four slots. It gained 2–5% solo and changed four-client throughput by less than 1%. Relative to the 2.11 temperature-zero development sample, solo was effectively unchanged and four clients fell 3.3%. The builds include other changes, so this comparison cannot isolate the engine version. At eight clients both settings lost throughput despite full residency. Turning hybrid off recovered 1–3% at eight. The 96-token square-number control was identical between hybrid modes at both slot counts.

### Cold 34K failure and controls

At temperature zero, seed 4732, the 34304-token probe inserts three facts by replacing individual tokens. This can split a distractor record and leave a second apparent receipt number next to the target. [Diagnostic results](diagnostic.json) retain the original misses. All prompts were uncached.

| Mode | Output budget | Tokens generated | Outcome |
|---|---:|---:|---|
| No drafting | 512 | 512 | Length limit |
| MTP 3, hybrid off | 512 | 380 | All three facts correct |
| MTP 3, hybrid on | 512 | 512 | Length limit |
| MTP 3, hybrid on | 2048 | 2048 | Length limit |
| MTP 3, hybrid on, whole records | 512 | 82 | All three facts correct |

The first four inputs have the same SHA-256. The last control blanks clipped distractors and preserves the input count and offsets 3430, 17152 and 30873. It changes the prompt. Its success suggests ambiguity matters and does not erase the original failures. Hybrid on took 12.93 s to first token on the original (about 2653 prompt tokens/s), off took 13.25 s and undrafted took 12.91 s.

For the first three arms, repeat the original completion with `return_token_ids=true` and `logprobs=3`. Compare only up to the first unequal token of each pair. Hybrid on first disagreed with undrafted at token 89 on a trailing newline (top-two gaps 0.126 and 0.165 log units). Hybrid off first disagreed with undrafted at 207 (0.171 and 0.029). Each generated token across all 1404 positions had the highest reported log probability to within 1e-5. This checks greedy selection locally. It cannot establish identical distributions or identical final answers.

### Release retrieval after the AQL change

Build `71e234485104cbefa3a231de3f503658` includes the 2.12 exclusive-card AQL change. At stock power, the owner passed startup and reproduced all 96 greedy tokens from the previous drafted build. The [cold retrieval runs](release-retrieval.json) used temperature zero, a fresh owner per arm, a 34K screen and then the 250K request. The whole-record 34K control passed in 82 tokens. The hybrid-off arm used the original 34K screen and passed in 380. Every rank recorded zero promotions, demotions and staged transfers.

| 250000-token prompt | Hybrid | Budget | Generated | First token | Final answer |
|---|---|---:|---:|---:|---|
| Original | On | 512 | 512 | 98.40 s | Length limit |
| Original | Off | 512 | 512 | 97.70 s | Length limit |
| Original | On | 4096 | 711 | 97.77 s | All three correct |
| Whole records | On | 512 | 124 | 97.69 s | All three correct |

The first three prompts have the same hash as the 2.11 test. The longer allowance let Nano finish after considering conflicting fragments. With complete records, all facts stayed at the original offsets. The original 512-token result on 2.11 did not reproduce on 2.12. Keep the default hybrid setting based on the matched speed comparison. For long reasoning, leave room for generation inside the slot. A 4096-token allowance is a tested example, without a guarantee that every prompt will finish. On the successful original prompt, 250000 tokens divided by 97.77 s gives about 2557 prompt tokens/s versus 2483 on 2.11. These single observations are below the 4000 target and do not isolate a version effect.

### Eight-client follow-up

See the [adaptive MTP measurements](adaptive.md) and [per-run counters](adaptive.jsonl) for the subsequent dispatch and scheduling changes. The following paragraph describes the original baseline.

All 18 eight-client waves had eight requests in flight before the first completion. At temperature zero, median proposals divided by three times the sum of mixed and decode steps correspond to 1.00, 3.45 and 6.93 full-depth sequences per step at one, four and eight clients. The eight-client slowdown remained with hybrid off and zero hybrid interruptions. The [follow-up](../../planning/completed/run-nemochonk-tp3/NCK21.md) separates two dispatch changes. Four full verification groups occupy 16 rows. Eight occupy 32. The gfx1100 MXFP4 dot path accepts at most 160 routed rows at top-10, and the BF16 GDP projection with N=40 and K=3072 changes from m16 to m64. The graph alone cannot attribute the extra time to either change.

### Prefix reuse and RAM admission

The selected profile sets `host-kv-mib: 0`. On build `71e234485104cbefa3a231de3f503658` a separate four-slot trial changed only host KV sizing to `auto` and used an isolated port. Admission and the cache configuration metric reported 5805 MiB, with 161.70 GiB available after startup. The engine logged `kv tiers: off`. In `TierExec::configure` a rank with only zero-byte groups could be a follower but could not lead. Rank zero here is an XTX with both paged groups empty. The engine closed all transfers. A requested or advertised capacity does not prove offload.

The R9700 holds 65541 blocks of 16 tokens. Each entry combines 147456 bytes of BF16 sparse core with 19008 bytes of index across nine layers. Exact reuse also requires a matching checkpoint of the GDP state and convolution across all ranks. Forty pinned slots at 30.19 MiB each use 1.18 GiB separately from the RAM page tier. Every 2048 tokens the engine can save a checkpoint. Geometric backoff retains the tip and progressively coarser history. When full, the store first applies retention to every session and then discards the least recently used eligible checkpoint. More host pages alone cannot preserve an evicted checkpoint.

Repeat the whole-record 34304-token screen on one server at temperature zero, seed 4732. Between returns use distinct seeds 4733–4735 and then 4736–4741, each with a one-token reply. All four target responses were identical across all 82 generated token IDs.

| Return | Cached tokens | First token | Cumulative retention drops | Cumulative full-store drops |
|---|---:|---:|---:|---:|
| Cold | 0 | 12.82 s | 0 | 0 |
| Immediate | 32768 | 0.59 s | 0 | 0 |
| After three other prompts | 32768 | 0.58 s | 40 | 0 |
| After six more | 32768 | 0.59 s | 100 | 20 |

The working set fit in VRAM. There were no paged evictions. Before enabling a host tier, check live transfer activation and require a correct return after displacing the original pages from VRAM.
