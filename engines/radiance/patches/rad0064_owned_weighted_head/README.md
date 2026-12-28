# rad0064_owned_weighted_head

## Summary

The uneven ownership split of the 27B layout (two XTX and one R9700) refused any container whose output head is stored as width classes: it read only a plain `output.weight`. The three-rank vocabulary-weighted head gives every rank the same number of rows per class (a multiple of 256 x 3, padded with dropped rows), so the classes shard by rows exactly as in the even split; only the vocabulary-sized tensors need the explicit span of the rank's vocabulary share: the token table and the id-to-row map. This patch declares those two spans instead of refusing, and leaves the plain-head path unchanged. Requires rad0019.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B IQR-V4 container with the three-rank vocabulary-weighted head (.rad), tensor parallel over two RX 7900 XTX and an R9700 (TP3)
Mechanics: engines/radiance/patches/rad0064_owned_weighted_head/tests/test_radiance_rad0064.py passes (metadata and requires closure; applies once, idempotent, fails closed without rad0019; the weighted-head branch declares the token-table and output.vrow spans while the plain branch and everything outside the block are byte-identical before and after); patch-lint is clean; the lane build carrying it (experiment owned-weighted-head on radiance:stock:linux-radiance) builds.
Activation: without the patch the IQR container on the TP3 ownership split stops at startup with 'radiance: qwen35: --tp-ownership reads a plain output.weight, not a vocabulary-weighted head'; with it the server starts, the canary prompts are answered, and the engine log shows the class rows 178944/38400/48384/66048 sharded over three ranks. The plain output.weight path is not entered.
Identity: plain-head path unchanged: IQ8R (plain int8 head) on qwen27b-tp3, exact wire, speculation 0, BF16 corpus-4 reference (8240 positions): stock 2020.8.7 and the rad0064 build give identical mean KLD 0.0015113740896302477, p99 0.012598370863124712 and top-1 0.9727 to every printed digit. The new path: IQR-V4 on three ranks mean KLD 0.001906, p99 0.0164, top-1 96.82%, ppl ratio 1.0013 (the same container on two ranks 0.001979 / 96.99%); temp-0 canary texts byte-identical between the two-rank and three-rank runs.
A/B: IQR-V4 against IQ8R on qwen27b-tp3 on the rad0064 build, 12 launches ABBA, 3 warm-ups, seeds 1-3 x 3 repetitions: the patch adds no kernel and no per-step work (it declares two spans at start-up), so the A/B compares the containers: decode ms/step IQ8R 20.25 / 29.02 / 31.72 against IQR 30.18 / 57.31 / 58.14 at 1 / 6 / 8 streams before the IQR kernel changes (separate changes since reduced the gap to +4..8%). The long layout (262144 context) loads and serves the IQR container with 3.3 full-length sessions against 2.8 for IQ8R.
