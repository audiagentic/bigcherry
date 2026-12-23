# Radiance downstream forks: first pass (RUM71)

Read on 2026-12-23 from Codeberg's public API. Nothing from a fork was built or run. Claims below are the authors' own
and are not verified.

Coverage: 169 forks listed (`forks.tsv`), 1,154 branch heads that upstream does not have (`branches.tsv`). `class`:
`shared` = the same head in several forks or an upstream-style commit; `read` = read in this pass; `kernel-or-speed` =
matched by branch name or subject, **not yet read**; `other` = not matched. Not covered: GitHub and other hosts,
forks of forks not listed by Codeberg, commits below each branch head.

A later pass reads only heads whose commit is not in `branches.tsv`, then the unread `kernel-or-speed` ones.

| Fork | Branch | Claim | For us | Status |
|---|---|---|---|---|
| squarecylinder | r3d-268-w8a8-splitk, r3d-w4a8-skinny-splitk | XTX decode GEMM split-K and nontemporal weight loads: 331 to 179 us, 218 to 112 us (4-bit) | XTX decode | to test (bigcherry-2) |
| squarecylinder | r3d-263a-logits-bench-m16 | XTX verify logits 9.9 to 3.6 ms (M=16); not wired | drafting | to test |
| meeow | h128-gqa8-splitkv-dec16 | Glimmer h128 attention 12.9 ms to 0.24 ms a layer at 253K | R9700 Glimmer | to test |
| ErikBAndersen | pr-glimmer-windecode | windowed decode rows for h128/gqa16 sliding layers | Glimmer drafting | to test |
| vick2djax | feat-museglimmer-chain-pays | one setting; +87% decode on 4 cards | Glimmer | to test |
| gostar | feat/moe-iqr-no-compact-loop | about 0.1 ms a step | Qwen4 | to test |
| meeow | muse-qgkv-multi-pr | 19.75 to 19.62 ms a step | small | noted |
| beantownbytes | upstream/ar-chain-4rank | about 3% decode on four cards | we run three | noted |
| demilenos | feature/muse-verify-splits, -qad32-coop, -fractional-q4-g256 | Glimmer on gfx1100, no figures in messages | XTX Glimmer | noted |
| gostar | feat/r4d-gemm-bf16-full-m, feat/r4d-embed-attn-h128-wmma | large-M GEMM, h128 embed attention | unclear | noted |
| oopsdump, testeddoughnut, jwlarocque, AustinM731 | see `branches.tsv` | DeepSeek support, K%8 fix, gfx1101, TP4 split | low | noted |
