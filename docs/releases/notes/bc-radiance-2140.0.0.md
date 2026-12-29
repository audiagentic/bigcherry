# bc-radiance-2140.0.0

BigCherry on Radiance `v2.14.0` (upstream `9de96b5faed1`).

## Radiance 2.14.0

This release moves BigCherry Radiance to upstream Radiance 2.14.0 (plugin ABI 54). Our kernels, layouts, KV cache and scheduling carry over.

Fixed while moving to 2.14.0:

- a GPU memory fault on the R9700 during long prompts: that kernel keeps its previous version;
- slower decoding on the R9700 in multi-GPU tensor parallel, caused by a new choice of hardware queue;
- a crash in Glimmer on long prompts;
- a crash in NemoChonk's expert layers.

Also in this release:

- a waiting request now retries its RAM-cache restore when other work frees KV room;
- Glimmer compresses the data exchanged between cards on large prompt steps.

Measured against the previous release on the same cards: Flash-Next, 27B and Qwen4 match it. Two small losses are known and will be looked at next: NemoChonk with one client decodes 0.7 to 1.5 % slower, and Glimmer's long prompt takes about 1.6 % longer to the first token.
