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

Not run yet: the speed comparison against main for qwen4-tp2-xtx-iq8r, qwen4-tp2-xtx-iq4r and qwen27b-tp3-q8.
