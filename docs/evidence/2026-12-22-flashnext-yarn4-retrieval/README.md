# Flash-Next past its trained length with YaRN factor 4

22 December 2026 (AEDT). Release 2110.12.2, four cards, KV cache `bf16_i8`, `rope-scaling: yarn:4` (trained on 262,144
positions; the rotary then reaches 1,048,576). One run.

Engine lines:

```
I rope: YaRN factor 4 over 262144 trained positions -- the rotary reaches 1048576; --max-model-len 940000 (--rope-scaling)
I kv capacity: 953384 tokens in all, 1.01 sessions of --max-model-len 940000; one session is limited to --max-model-len
```

| Check | Result |
| --- | --- |
| Three codes planted near the start, middle and end of one 490,883-token prompt | 3 of 3 returned |
| Time to first token on that prompt | 239 s (about 2,050 tok/s) |
| Decode | 60 tok/s |
| Short question (17 x 23) on the same server | correct |
| Exit and faults | exit 0, no faults |

The prompt is one filler sentence repeated with a changing number ([probe.py.txt](probe.py.txt)), so retrieval is easy.

Not tested: prompts beyond 491K tokens, and answer quality on short prompts in general. No shipped config sets
`rope-scaling`.
