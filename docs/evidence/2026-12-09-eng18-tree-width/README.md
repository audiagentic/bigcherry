# ENG18: tree overhead and smaller trees on the 27B TP3 layout

Installed bc-radiance 2060.8.2, long layout with bf16 KV and `libr3d` added (a tree needs both; the 7 chain here uses
them too, so only the draft shape differs). One request at a time, four prompts of 384 tokens, unprofiled, one launch a
size.

| Drafts | Shape | ms/step | Tokens/step, by prompt | tok/s, by prompt | tok/s mean |
|---|---|---|---|---|---|
| 7 | chain | 21.5 | 4.45, 5.76, 5.48, 2.53 | 207, 267, 255, 118 | 212 |
| 8 | tree | 23.0 | 4.81, 6.03, 5.70, 3.39 | 211, 262, 248, 148 | 217 |
| 10 | tree | 24.0 | 5.00, 6.36, 6.06, 3.21 | 210, 264, 251, 134 | 215 |
| 11 | tree | 24.4 | 5.03, 6.66, 6.08, 3.28 | 207, 274, 247, 134 | 216 |
| 13 | tree | 25.7 | 5.08, 6.70, 6.53, 3.30 | 201, 260, 254, 128 | 211 |

Prompts: FFT explanation, quicksort code, inventory reasoning, short story.

Per-op, 13-node tree against the 7 chain (earlier profile, `../2026-12-09-eng18-tree-tuning/`), gfx1100 rank, +3.1 ms a
step: exact all-reduces +1.55, `gdn_conv_recurrent_update_had_tree` (upstream libr3d, no tunables) +1.36, matrix
multiplies +0.23, everything else about 0.

Reading: the 8-node tree is the best size. Its mean is 2 % above the chain, all of it from the least predictable prompt
(+25 %); the other three are within -3 to +2 %. A tree has a step cost of about 1.5 ms before its extra nodes count.
If that cost were removed entirely, the 8-node tree would be about 9 % above the chain (estimate). Doing so on the
production `bf16_i8` KV needs a gfx1100 GDN tree row of our own and tree attention rows on both architectures. No
configuration change.
