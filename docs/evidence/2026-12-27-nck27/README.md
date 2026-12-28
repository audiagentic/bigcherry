# NCK27: experts first on unequal ranks, `kv-cache-priority`, and no host pool

## Part A: experts first and `kv-cache-priority`

Card starts of 27 December 2026 (UTC) on the two XTX cards and the R9700, through `bc-serve`, on a quiet host.
Logs: `<work-root>` task scratch `nck27-cards`; builds are lane builds of the branch.

### Checks without cards

Lane build composes the production patch set, component tests pass, `test_compose_check.py` 13 of 13 against
Radiance 2.13.0. The rule's eight tests in `mem_test` pass. `config_test` has two failing checks that predate this
change (the `--tp-ownership` value list and no value for `--kv-cache-tokens`); the setting's own test passes.

### Shipped `nemochonk-tp3-xtx` (214/214/84, BF16 keys and INT8 values, no size stated)

| Start | Tokens | Experts on cards | Promotions | Known answers | TTFT 32K, s | ms/step 1 / 4 / 8 clients |
|---|---:|---|---:|---|---|---|
| Fresh, two measuring rounds and live | 2,674,912 | all | 0 | 3+3 of 3+3 | 8.58-8.63 | 14.51 / 26.47 / 31.40 |
| From the stored plan | 2,674,912 | all | 0 | 3+3 of 3+3 | 8.65-9.27 | 14.43 / 26.65 / 33.26 |

No prefill staging ring on any rank. Both starts give the same greedy text. Speed against the older 164/164/184
layout belongs to the layout change and is recorded with NCK25.

### The former layout (164/164/184, BF16), on the build before the new layout was merged

| Start | Tokens | Note |
|---|---:|---|
| No size stated | 1,249,808 | all experts, 0 promotions; the same count in both measuring rounds, live and from the stored plan |
| Stated 1,048,576 | 1,048,640 | greedy text as with no size; ms/step 13.68 / 24.91 / 31.69 against 13.85 / 24.92 / 31.01 |
| `kv-cache-priority: kv-first` | 1,989,776 | as before the rule; started in the work folder of the first row, it did not reuse that plan |
| 214/214/84, no size, BF16 | 2,181,472 | all experts |

With equal ranks, `qwen4-tp2-xtx-iq8r` without `kv-cache-tokens` gives the same pools on main and on the branch
(371,992 tokens, 15.34 GiB of experts on each card).

The start report of the 164/164/184 layout still prints the common split's line `prefill staging 1.15 GiB`; no ring
is allocated there.

## Part B: no host pool when every rank holds its experts

Shipped `nemochonk-tp3-xtx` on the same cards, lane builds of the part B branch and of part A, quiet host.
Logs: `<work-root>` task scratch `nck27b`.

| | Part A | Part B |
|---|---:|---:|
| `host-pool-mib` in the plan | 8192 | 0 |
| Host pool buffers, three ranks | 62.6 GB | 4.95 GB |
| Automatic RAM cache | 29,031 MiB | 32,464 MiB (1.5x the card cache) |
| Cache | 2,674,912 tokens | 2,674,912 tokens |
| Experts | all on cards, 0 promotions | all on cards, 0 promotions |

Eight clients, median of six bursts after one dropped, one start of each build per lease:

| Order in the lease | Part A tok/s, ms/step | Part B tok/s, ms/step |
|---|---:|---:|
| A then B | 659.5, 31.00 | 633.4, 29.15 |
| B then A | 622.7, 31.37 | 636.3, 31.85 |

Further part B starts gave 656.3 and 645.0 (fresh) and 638.4 (from the stored plan). No difference beyond the spread
between starts. Time to first token at 32K and one and four clients were also alike, except one four-client sample of
part A (91.8 ms/step) that no other start showed.

A fixed greedy prompt gave the same text in all of 40 repeats on each build. Single requests in the timing runs
differed once on each build (one of the starts of part A, one of part B), so that variation is not from part B.

Known answers 3 of 3 (fresh start) and 3 of 3 (stored start), a returning 32K conversation served from the cache
(30,720 tokens, 0.63 s) and 96 checkpoint slots were measured before the RAM cache was sized by the final split.
The final build's start from its stored plan reused it, with the same pools, RAM cache and text.

On the merged build, three 224 x 224 images of one colour each (red, green, blue) were answered with the colour, with
the same pools and no faults. The vision tower is in host memory in this layout.
