# RHP24: route observer, Qwen4 helper layout with pruned layers (2026-12-09)

Question: with the route histogram on, can layers the graph drops still be counted, without changing output?

Setup: Qwen4 IQ8R, two 7900 XTX engine ranks, one R9700 head helper owning a 1 GiB share seeded from a heat file that puts its experts in five layers (so 5 of 40 layers keep mailbox ops), histogram on, DFlash2 depth 3, greedy, 96 tokens per prompt, four prompts. Arms: base (main, histogram on keeps all 40 layers) and dev (rad0106 plus the moe-remote collector, 5/40 layers retained). Order dev, base, base, dev, each on a fresh run folder under a whole-machine lease.

Result:

- Chosen token IDs identical in all four prompts, in both dev launches against both base launches.
- Chosen-token logprob difference at most 0.08 between arms (top-20 tails are not compared; they are not stable across launches).
- Pruned layers are counted: the dev histogram is non-zero in all 40 layers and each layer's total is the same number, so the 35 observed layers agree with the 5 counted by the publish kernel (base: 1512 per layer; dev: 1248 per layer in the single-prompt canary, the difference being the number of decode steps of a run, not a per-layer difference).
- Decode speed with the histogram on: dev mean 204.8 and 203.3 tok/s, base mean 187.7 and 187.7 tok/s (+8.6%), because the 35 layers no longer carry mailbox ops.

Reference figure for the layout without histogram is the earlier 200 tok/s helper baseline. Raw results are kept in the task scratch folder, not in the repository.
