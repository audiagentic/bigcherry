# Maximum context per shipped config: card starts and depth checks (RSC47)

2026-12-23. Configs from 4d6eb65f7, on two provisional 2.12.1 builds (ids 2700f7... and 479447...). One start a layout,
canary answered in each, then one prompt at 95 % of the served length with five keys at 5/25/50/75/95 % (`depth.py`;
filler and needles from tools/lab/radiance/recall.py). Token counts are the server's. The calibration overshoots a little,
so prompts are 96 to 98 % of the served length; the first 2,048 tokens were cached from the calibration requests in some
starts (no key lies in them). The work root started empty.

| Config | Build | Served | KV cache tokens | Start s | Prompt tokens | Keys | Request s |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen4-tp2-xtx-iq8r | 2700f7 | 1,048,576 | 1,048,712 | 40 | 1,027,285 (98.0%) | 5/5 | 281 |
| qwen4-tp2-xtx-iq4r | 2700f7 | 1,048,576 | 1,048,712 | 25 | 1,027,285 (98.0%) | 5/5 | 245 |
| qwen27b-tp3-q8 | 2700f7 | 262,144 | 925,440 | 30 | 251,748 (96.0%) | 5/5 | 167 |
| qwen27b-2xtx | 2700f7 | 262,144 | 314,848 | 25 | 251,748 (96.0%) | 5/5 | 226 |
| nemochonk-tp3-xtx | 479447 | 1,048,576 | 1,048,656 | 55 | 1,011,127 (96.4%) | 5/5 | 499 |
| qwen4-r9700-iq4r | 479447 | 1,048,576 | 1,048,604 | 35 | 1,027,285 (98.0%) | 5/5 | 152 |
| glimmer15-tp2-xtx-iq8r | 479447 | 1,048,576 | 1,567,472 | 25 | 1,011,804 (96.5%) | 5/5 | 1339 |
| glimmer15-tp3-iq8r | 479447 | 1,048,576 | 3,695,424 | 30 | 1,011,804 (96.5%) | 5/5 | 1264 |
| flashnext-tp2xtx | 479447 | 262,144 | 1,048,696 | 526 | 251,748 (96.0%) | 5/5 | 117 |
| flashnext-tp2xtx-r9700 | 479447 | 262,144 | 393,236 | 371 | 251,748 (96.0%) | 5/5 | 103 |
| qwen27b-tp3-long-q8 | 479447 | 930,752 | 930,752 | 30 | 910,842 (97.9%) | 5/5 | 1055 |
| flashnext-4gpu | 479447 | 262,144 | 1,429,204 | 370 | 251,748 (96.0%) | 5/5 | 79 |

Start times of about 370 s and more (flashnext-tp2xtx, -r9700, flashnext-4gpu) are first starts on the empty work root,
which include the measuring rounds; they are not the start time of a measured config. The last three rows ran after the
host was restarted (riser change), from the same scripts.

## Experts on the cards

The owner's rule (2026-12-23): a longer session must not move experts off the cards. Experts resident a card, main's
length against the length above:

| Config | Main's length | Experts, main | Experts, longer | Ships |
|---|---:|---:|---:|---:|
| qwen4-tp2-xtx-iq8r | 262,144 | 15.34 GiB, all | 11.86 GiB | 262,144, as main |
| qwen4-r9700-iq4r | 393,216 | 15.21 GiB, all | 13.83 GiB | 393,216, as main |
| flashnext-tp2xtx | 131,072 | not recorded | 9.76 GiB, not all | 131,072, as main |
| flashnext-tp2xtx-r9700 | 65,536 | 15.03 GiB, not all | 14.58 GiB | 65,536, as main |
| qwen4-tp2-xtx-iq4r | 65,536 | 7.62 GiB, all | 7.62 GiB, all | 1,048,576 |
| nemochonk-tp3-xtx | 262,144 | all | all | 1,048,576 |
| flashnext-4gpu | 262,144 | 1.74 GiB beside the helpers | the same | 262,144 |

The 27B and Glimmer layouts are dense and have no experts to move. Main's figures come from the speed run below
(both tensor-parallel Qwen4 layouts), the 2120.9.1 release gate (flashnext-4gpu) and starts of 22 December
(qwen4-r9700-iq4r, nemochonk-tp3-xtx). flashnext-tp2xtx-r9700 is a measuring start of 27 November on an older build, so
that pair is only indicative. flashnext-tp2xtx has no recorded start at main's length; its experts do not all fit, so the
larger work buffer can only come out of them.

Two things take the room: the cache, and the engine's work buffer, which grows with the maximum length (970 MiB to
2.63 GiB a card on qwen4-tp2-xtx-iq8r) because the sparse-attention score table is prompt step x maximum length / 4 floats.

## Speed against main

Build 479447, order main, branch, branch, main; three repeats a case, medians in seconds until all requests finished
(256 new tokens each).

| Config | Case | main | longer | longer | main |
|---|---|---:|---:|---:|---:|
| qwen4-tp2-xtx-iq4r | one 8K prompt | 2.74 | 2.78 | 2.78 | 2.73 |
| | one 32K prompt | 7.07 | 7.10 | 7.02 | 7.00 |
| | four 8K prompts | 8.73 | 8.74 | 8.43 | 8.47 |
| qwen27b-tp3-q8 | one 5K prompt | 3.73 | 3.68 | 3.67 | 3.68 |
| | four 5K prompts | 11.82 | 11.68 | 11.24 | 11.67 |
| qwen4-tp2-xtx-iq8r | four 8K prompts | 8.42 | 8.78 | 9.19 | 8.55 |

qwen4-tp2-xtx-iq4r and qwen27b-tp3-q8 are level. The 27B prompts are short because main serves 8,192 tokens a session
there. qwen4-tp2-xtx-iq8r lost about 4 % with its experts displaced and keeps main's length.
