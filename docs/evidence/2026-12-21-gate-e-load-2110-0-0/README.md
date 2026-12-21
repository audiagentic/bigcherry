# Gate E with the load test: bc-radiance-2110.0.0

First release on Radiance 2.11.0. Stock power, one run, compared with the same day's 2.9.0-based 2090.34.1 run.

## Result row

```
2110.0.0 | 6dc9410e | 96 s | 21 s | PASS (decode tok/s: flashnext-4gpu 149.7, qwen27b-tp3-q8 213.1; prefill tok/s at about 1k tokens: 3910, 2420; load flashnext-4gpu: easy1_tps=152.6 easy8_tps=350.1 easy1_ms_step=20.06 easy1_tok_step=3.16 real1_tps=133.1 real8_tps=241.2 real1_ms_step=19.77 real1_tok_step=2.75 mixed_first_s=2.07 mixed_pause_s=0.54 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=248.3 easy8_tps=706.0 easy1_ms_step=21.45 easy1_tok_step=5.48 real1_tps=154.3 real8_tps=520.9 real1_ms_step=21.47 real1_tok_step=3.53 mixed_first_s=3.99 mixed_pause_s=2.00 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 29 s, decode 239.2, prefill 5741, load: easy1_tps=300.9 easy8_tps=754.0 easy1_ms_step=11.14 easy1_tok_step=3.41 real1_tps=223.7 real8_tps=516.4 real1_ms_step=11.10 real1_tok_step=2.60 mixed_first_s=5.12 mixed_pause_s=0.35 repeat=4/4 failed=0)
```

## Against 2090.34.1 (tok/s: easy 1, easy 8, real 1, real 8)

| Layout | 2090.34.1 | 2110.0.0 |
|---|---|---|
| qwen27b-tp3-q8 | 245 / 698 / 152 / 510 | 248 / 706 / 154 / 521 |
| flashnext-4gpu | 152 / 353 / 131 / 251 | 153 / 350 / 133 / 241 |
| qwen4-tp2-xtx-iq8r | 318 / 802 / 207 / 512 | 301 / 754 / 224 / 516 |

## Open

- Qwen4 easy prompts are about 5% slower: the step time is the same, fewer draft tokens are accepted per step (3.41 against 3.61).
- Flash-Next with 8 real prompts varies between runs on 2110.0.0 (217 to 274 tok/s over four runs).
