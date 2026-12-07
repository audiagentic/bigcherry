# RCS29: hc_read_e4m3_bc chains like the row it replaces (Qwen4 decode +4.3 percent)

Model: <models-root>/qwen4-35B-A3B/rad/qwen4-35b-a3b-iq4r-v4-df2.rad, config qwen4-tp2-xtx-iq4r (tp 2 on the two 7900 XTX, kernels libbciqr,libr3d-bc,libr3,libr3moe,libref)
A: libr3d-bc of main (hc_read_e4m3_bc answers chain 0)
B: the same plus rad_kernel_chain answering 2 for hc_read_e4m3_bc

Why: the reference compare of every row libr3d-bc registers against libr3's own registry found that libr3's hc_read_e4m3 answers chain 2 (it is in libr4d's chain list) while the
owned row answered 0. The launcher is upstream's r4d_rad_hc_read with the same kernels (only a register cap differs), and its chained forms (r4dchain, r4d_chain.h) are compiled in the
same unit. Qwen4's decode graph selects the row 80 times, so every decode step issued it without the chained packets (the class of the S06 chain-flag regression).

Window (2026-12-08, gpu0+gpu1, one lease, 7 minutes), A1 B1 B2 A2, one start each, 8 prompts x 96 tokens greedy top-20, TTFT prompts of 2.8k and 9.7k tokens:

| run | text sha256 (first 12) | tokens | capture decode tok/s (mean of 8) | decode after 2.8k / 9.7k tokens | TTFT 2.8k / 9.7k |
|---|---|---|---|---|---|
| A1 chain 0 | 85a26ed34502 | 768 | 253.0 | 205.2-209.0 / 203.7-204.7 | 0.64 s / 2.14 s |
| B1 chain 2 | 85a26ed34502 | 768 | 263.8 | 211.4-215.8 / 210.1-211.9 | 0.64 s / 2.14 s |
| B2 chain 2 | 85a26ed34502 | 768 | 263.8 | 210.8-215.0 / 210.2-212.1 | 0.64 s / 2.15 s |
| A2 chain 0 | 85a26ed34502 | 768 | 253.0 | 204.8-208.6 / 203.4-205.0 | 0.65 s / 2.16 s |

KL(A||B) mean/max 0, no divergence on any prompt, between A1-B1 and B1-B2. Per prompt the capture rate rose on all eight (for example 257.1 -> 266.5, 207.7 -> 217.3, 303.7 -> 316.9 tok/s). The arms
repeat to 0.1 tok/s, so the +4.3 percent (10.8 tok/s) is far outside the spread.
