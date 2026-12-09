# ENG18: 27B TP3 drafts 7 tokens for one request, 3 from two

Change: `num-speculative-tokens: 7` with `draft-short-from: 2` in `qwen27b-tp3-q8` and `qwen27b-tp3-long-q8` (was 3).

Check before the change: installed bc-radiance 2060.8.2, the RCS29 S13 load (short greedy prompts, image, three long
prefills, a second turn on the first long prompt, two 600-token decodes, 8 concurrent streams), one lease an arm,
order 3, 7, 7, 3 on the long layout and 3, 7 on the short one. Every arm stopped cleanly.

| Layout | Drafts | Long TTFT s | Second turn ms | Decode ms per token (two stories) | 8 streams tok/s |
|---|---|---|---|---|---|
| long | 3 | 12.52-12.82 | 150, 150 | 8.55-8.57, 7.93-7.95 | 704, 706 |
| long | 7 | 12.49-12.77 | 147, 164 | 8.00-8.01, 7.63-7.64 | 721, 706 |
| short | 3 | 2.32-2.49 | 158 | 8.57, 7.96 | 702 |
| short | 7 | 2.41-2.51 | 154 | 8.03, 7.67 | 706 |

One request, by prompt (long layout, decode tok/s after the first token):

| Prompt | 3 drafts | 7 drafts |
|---|---|---|
| quicksort code, 128 tokens | 168 | 244 |
| factual completion, 128 | 164 | 217 |
| maths explanation, 128 | 150 | 196 |
| translations, 120 | 161 | 196 |
| two stories, 600 | 117, 126 | 125, 131 |
| riddle, 45 | 151 | 140, 133 |

A step costs about 11 % more with 7 drafts (21.6 against 19.4 ms), so a reply whose drafts miss decodes slower.

Output: 3 of 12 greedy texts (one long prompt, one 600-token story, the image reply) differ between 3 and 7 drafts, the
same way on every launch; each depth reproduces itself. The other 9 are identical. No quality measurement was made.

Larger lone-stream gains on other prompts (152 to 189 tok/s short, 157 to 214 at 26K) and the 2/4/8 stream ABBA:
`../2026-12-09-eng18-drafting/`, `../2026-12-09-eng18-memory/`. Prefill ABBA: `../2026-12-09-eng18-prefill/`. KV
capacity changes by -0.09 %; a checkpoint slot grows by about 1.4 MiB of pinned host memory.

The other TP3 layouts (q4bc, q6, q6bc, bf16, fp8, capacity) are not measured with 7 drafts and stay at 3; each lists the
two keys under `x-bigcherry.differs`.
