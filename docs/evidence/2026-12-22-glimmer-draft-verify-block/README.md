# Muse Glimmer 1.5 30B TP2: block against token draft verification

22 December 2026 (AEDT). `glimmer15-tp2-xtx-iq8r` on the two 7900 XTX, temperature 1.0, top-p 0.95, six prompts by nine
seeds by 256 tokens, alone and four at a time ([driver.py.txt](driver.py.txt)). One run per arm. The configs differ
only in `draft-verify: block`.

| Streams | Verification | tokens per decode step | tok/s | ms per decode step | draft acceptance |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | token | 2.857 | 103.9 | 27.19 | 0.267 |
| 1 | block | 3.031 (+6%) | 109.6 | 27.33 | 0.293 |
| 4 | token | 10.42 | 276.8 | 36.39 | 0.266 |
| 4 | block | 11.58 (+11%) | 302.7 | 36.94 | 0.299 |

Tokens per step are totals over the three rounds; the other columns are means of the rounds
([token.steps.jsonl](token.steps.jsonl), [block.steps.jsonl](block.steps.jsonl)). No GPU memory fault in either arm.

At temperature 0 it makes no difference to speed: 193 against 194 tok/s on a single prompt (a separate run, not in
the files here).

Limits: one run per arm, and the planned repeat of the token arm did not start. The arms ran on different patch
releases (2110.12.0 token, 2110.12.2 block) with the same engine. The TP3 config has not been started with it.
