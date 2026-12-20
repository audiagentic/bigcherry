# 819,200-token sessions on the long 27B configuration

`max-model-len` 819,200 with `rope-scaling: yarn:4` (the model is trained to 262,144), bc-radiance 2090.33.4, three cards.

- KV capacity at start: 933,424 tokens, 1.14 sessions of the full length.
- Retrieval, `../2026-12-03-long-context-retrieval/needle.py`, one seeded cold prompt: 737,175 input tokens, 5 of 5 planted
  keys correct (5, 25, 50, 75 and 95 percent depth), 821 s in all.

Not shown: reasoning at depth, more seeds, or the effect of rope scaling on short requests.
