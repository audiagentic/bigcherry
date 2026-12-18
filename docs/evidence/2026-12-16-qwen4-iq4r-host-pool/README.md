# Qwen4 IQ4R on one R9700: the authored 44 GiB host pool displaced the experts (2026-12-16)

Direct-engine arms on 2090.27.3, one R9700, kernels `libr4d,libref`, the same stream-bench set per arm (decode twice, 4 streams, cold 8K and 16K prompts).
Arms are yamls of the stock single-card config (A: its own defaults, placement auto, 200,000-token context, default host pool) and of this repository's config
(E: expert_tiered, 393,216-token context, `host-pool-mib` 45056, n-gram table in RAM, adaptive window over 7); D is A with the 393,216-token context.

| arm | ms/step x tokens/step (decode 1, 2) | 4 streams | cold 8K | cold 16K | experts in VRAM |
|---|---|---|---|---|---|
| A stock yaml | 11.30 x 3.02, 12.20 x 3.28 | 453 tok/s (15.0 ms) | 0.83 s | 1.72 s | 15.2 GiB, 58-59% (the whole plane) |
| D A + 393,216 context | 11.28 x 3.10, 12.20 x 3.26 | 421 tok/s | 0.84 s | 1.73 s | whole plane |
| E shipped-equivalent | 17.37 x 3.20, 17.70 x 3.47 | 428 tok/s (18.3 ms) | 0.95 s | 1.83 s | 9.69 GiB, 37% |

Reading: the context is not the cost (D equals A). The authored 44 GiB pinned pool (E) holds experts the card could keep ("the experts keep what the host pool
cannot hold"); about 5.5 GiB of experts then cross the link each step. The managed plan's own derivation of the pool (host embeddings, unowned experts, staging, margin)
had reported a need of 18,764 MiB against the authored 45,056.

Not exercised here: the managed start without an authored pool (the owner's measured derivation), arms with a pool of the engine default or 18,764 MiB (F, G: run in a
later window), any quality measurement. The tp2 IQ4R and IQ8R configs also author 45,056 and are untouched.
