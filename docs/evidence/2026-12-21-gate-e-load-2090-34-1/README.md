# Gate E with the load test: bc-radiance-2090.34.1

First hardware run of the load test, on the 2.9.0-based release. It is the same-day baseline for the 2.11.0 bump. Stock power, one run.

## Result row

```
2090.34.1 | 96244c4a | 94 s | 21 s | PASS (decode tok/s: flashnext-4gpu 148.1, qwen27b-tp3-q8 213.6; prefill tok/s at about 1k tokens: 3835, 2440; load flashnext-4gpu: easy1_tps=151.7 easy8_tps=353.0 easy1_ms_step=20.22 easy1_tok_step=3.16 real1_tps=130.8 real8_tps=250.5 real1_ms_step=20.03 real1_tok_step=2.75 mixed_first_s=2.18 mixed_pause_s=0.58 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=244.9 easy8_tps=697.6 easy1_ms_step=21.75 easy1_tok_step=5.48 real1_tps=152.2 real8_tps=509.5 real1_ms_step=21.78 real1_tok_step=3.53 mixed_first_s=3.89 mixed_pause_s=1.90 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 24 s, decode 229.0, prefill 5683, load: easy1_tps=318.4 easy8_tps=802.2 easy1_ms_step=11.08 easy1_tok_step=3.62 real1_tps=206.8 real8_tps=512.1 real1_ms_step=11.01 real1_tok_step=2.38 mixed_first_s=5.34 mixed_pause_s=0.35 repeat=4/4 failed=0)
```
