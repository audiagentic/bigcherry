# Flash-Next packed attention on two XTX cards

The candidate keeps BF16 keys and stores INT8 values with one FP16 scale per 32 channels. The control uses INT8 for both. Both use H256, twelve queries per KV head and four tokens per page. The tests below cover the final paired-wave implementation at 6be048d21, Radiance 2.13.0 ABI 53.

## Graph and binary

The packed graph declared 2,359 operations per rank. Both ranks went from 52 unresolved device bands to zero. The 455 host bands without a CPU implementation on rank zero remain unavailable for host placement. All 19 row tests passed with the compiled plugin and source present. Comparing the baseline and candidate gfx1100 libraries by function found 8,601 common symbols, zero changed bodies, zero removals and ten additions including descriptors. The five attention variants use 225 VGPRs for prefill and 246, 239, 212 and 206 for decode, with no register spills or scratch.

## One-card measurements

The [results](results.txt) record two sequences with reversed pages, partial final pages and a second pass with selected pages. All six pairs of aggregate attention output hashes matched on values representable in both formats. The sampled double-precision references gave equal errors for each pair, with maximum relative L2 of 0.0029401. Nine further packed cases with independent key and scale values reached at most 0.0029171. Altering the key offset or scale group separately triggered error 6 on each of the three operations. The store test found zero bad keys or values across 40 rows, with at most half a code of rounding error.

The table gives median cold milliseconds per launch over 11 samples, 8/8 then 16/8. Each launch follows a 256 MiB cache flush. A packed cache row reads 784 bytes versus 516 bytes. All measured time ratios were below the 1.52 byte ratio.

| Operation | Query rows per sequence | 8,192 tokens | 65,536 tokens | 262,144 tokens |
|---|---:|---:|---:|---:|
| Decode | 1 | 0.071 → 0.083 | 0.262 → 0.348 | 0.661 → 0.705 |
| Decode | 5 | 0.077 → 0.085 | 0.389 → 0.314 | 0.930 → 0.812 |
| Gated decode | 1 | 0.072 → 0.079 | 0.266 → 0.316 | 0.654 → 0.704 |
| Gated decode | 5 | 0.081 → 0.086 | 0.376 → 0.338 | 0.929 → 0.808 |
| Prefill | 2,048 | 5.213 → 7.367 | 45.118 → 64.173 | 181.701 → 262.781 |

These results isolate individual launches. The hash comparison tests exact inputs and cannot establish model quality on real text.

## Reproduce

Set REPO to this checkout, RADIANCE_SRC to its composed source, and KERNELS to the build's radiance_home/kernels directory. Build in a scratch directory, then run on a leased XTX.

```sh
components="$REPO/engines/radiance/components"
evidence="$REPO/docs/evidence/2026-12-25-rsc46-flash-xtx"
hipcc -O2 -std=c++17 -I"$RADIANCE_SRC/abi" -I"$components/serving" -rdynamic \
  "$evidence/packed.cpp" -o packed -ldl
bash "$evidence/cases.sh" "$KERNELS" >results.txt 2>&1
python3 "$evidence/compare.py" results.txt
```

## Served comparison

One fresh start per layout on build 19467248eab51d32d9601a19c7b1cd5e, stock first. Two XTX ranks served Flash-Next with R9700 and 6900 XT expert helpers. Both requested 524,288 shared tokens and eight slots. The engine listed all five packed rows in the candidate, including the fused store. Both short completions began with Paris. Greedy output text matched for all three requests.

| Measurement | Stock 8/8 | Candidate 16/8 |
|---|---:|---:|
| KV per XTX | 4.54 GiB | 6.25 GiB |
| Carved tokens per rank | 524,408 | 524,368 |
| Experts per XTX, by weight | 12.32 GiB | 11.01 GiB |
| Cold 32,768 tokens through one output token | 14.496 s | 12.709 s |
| Cold prompt tokens per wall second | 2,260.6 | 2,578.4 |
| 192 output tokens including the 23-token prompt and request overhead | 1.072 s | 1.091 s |
| Output tokens per wall second | 179.1 | 176.0 |

The cold prompts had zero cached tokens. The packed run processed the request faster despite slower isolated prefill kernels. The planner also placed fewer expert weights on each XTX. With one start per arm and different placements we cannot attribute the difference to attention or establish a repeatable speedup. Keep this layout as a candidate.
