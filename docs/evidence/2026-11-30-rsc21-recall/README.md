# RSC21 step 6: recall at 32K, 256K and 505K

Date 2026-11-30 (AEDT; the runs began late on 29), bc-radiance 2030.12.0, `qwen27b-tp3-long-q8` copy as in
`../2026-11-29-rsc21-growing-session-baseline` (524288, `bf16_i8`, three cards, stock power, shipped settings otherwise).
Two server runs, one per seed, one GPU lease each; both ended cleanly with power settings unchanged.

Method (`recall.py.txt`): a document of this engine repository's text, with 15 invented facts of one sentence form
("the vault code for site X is YY-1234"), five early, five middle and five late, so each has 14 look-alikes. Each fact
is asked for on its own at the end of the document, in random order, plus two sites that no note names. Chat endpoint,
greedy, thinking off. The cache is reset before each document; later questions about the same document reuse it. 32K
is the control.

| prompt tokens (two seeds) | named facts correct: early, middle, late | unnamed sites answered NOT STATED | first question, cold, first token |
|---|---|---|---|
| 32.2K, 32.5K | 10/10, 10/10, 10/10 | 4/4 | 13.6, 13.7 s |
| 255.9K, 255.8K | 10/10, 10/10, 10/10 | 4/4 | 157.4, 157.2 s |
| 505.0K, 504.9K | 10/10, 10/10, 10/10 | 4/4 | 421.4, 421.5 s |

All 102 answers were exactly the expected text (`answers.jsonl`). In the 505K documents the facts sat at about
15K-44K (early), 237K-273K (middle) and 468K-494K (late) tokens; recorded positions are to within about 4K.

What this shows: on these documents the three-card setup can retrieve a stated fact from anywhere in about 505K
tokens, including past 262,144, the model's training context.

What it does not show: quality of reasoning, summarising or coding at that length; facts that need combining; facts
that look like the surrounding text (these notes stand out from it); thinking on; many-turn conversations. It is a
practical check, not a quality qualification.
