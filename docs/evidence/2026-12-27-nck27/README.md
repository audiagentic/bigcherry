# NCK27 part A: experts first on unequal ranks, and `kv-cache-priority`

Card starts of 27 December 2026 (UTC) on the two XTX cards and the R9700, through `bc-serve`, on a quiet host.
Logs: `<work-root>` task scratch `nck27-cards`; builds are lane builds of the branch.

## Checks without cards

Lane build composes the production patch set, component tests pass, `test_compose_check.py` 13 of 13 against
Radiance 2.13.0. The rule's eight tests in `mem_test` pass. `config_test` has two failing checks that predate this
change (the `--tp-ownership` value list and no value for `--kv-cache-tokens`); the setting's own test passes.

## Shipped `nemochonk-tp3-xtx` (214/214/84, BF16 keys and INT8 values, no size stated)

| Start | Tokens | Experts on cards | Promotions | Known answers | TTFT 32K, s | ms/step 1 / 4 / 8 clients |
|---|---:|---|---:|---|---|---|
| Fresh, two measuring rounds and live | 2,674,912 | all | 0 | 3+3 of 3+3 | 8.58-8.63 | 14.51 / 26.47 / 31.40 |
| From the stored plan | 2,674,912 | all | 0 | 3+3 of 3+3 | 8.65-9.27 | 14.43 / 26.65 / 33.26 |

No prefill staging ring on any rank. Both starts give the same greedy text. Speed against the older 164/164/184
layout belongs to the layout change and is recorded with NCK25.

## The former layout (164/164/184, BF16), on the build before the new layout was merged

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
