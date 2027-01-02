# Whole experts from `expert-split`

**Status:** untested
**Plan item:** ENG29

## Summary

A stated `expert-split` gives every tensor rank whole routed experts, in even counts that may differ between ranks. Qwen4, Flash-Next and Hy4.1 otherwise cut each quantised expert into slices.

## Outcome

One rule in the shared MoE block replaces the Qwen4-only text of rad0101, which is folded in and archived after promotion. Without the setting, nothing changes. A model whose architecture does not take the list is refused at start, unless helper cards are in use. Helper cards beside whole experts still need IQ8R experts and two ranks.

## Detail

Architectures with their own support (NemoChonk, DeepSeek, GLM, Ernie) are unchanged. Hy4.1 still accepts only 1, 2 or 4 ranks. Run `tools/lab/radiance/qwen4-multigpu/check_whole_expert.py --source COMPOSED --scratch SCRATCH` for the card-free declaration checks.

### Promotion record

Tier: profile-evidence

Model: Qwen4-35B-A3B IQ8R on qwen4-tp3-iq8r (expert-split 86,86,84)
Mechanics: the full composition applies on Radiance 2.14.0. engine_bringup, qwen4exp_fp8, hyv4flash and mistrallarge5 pass a host syntax compile with the flags of a real build. tools/lab/radiance/qwen4-multigpu/check_whole_expert.py passes: one owner per expert, uneven lists, int8 and four-bit experts, refused lists.
Activation: a stated expert-split selects whole experts on Qwen4 and Hy4; each rank declares the stated count and first expert at the full expert width. On a build with the experiment, Qwen4 (86/86/84) and NemoChonk (214/214/84, its own list support) each started once on their production layouts at stock power; the log says the split fits as stated, both answered the canary and stopped cleanly. So the new start check accepts both.
Identity: the declared graph of every rank equals that of main with rad0101 byte for byte, for Qwen4 without a list at one to three ranks and with 128,128 and 86,86,84, and for Hy4 without a list at one, two and four ranks with int8 and four-bit experts. The issued kernels are therefore unchanged and the card results of rad0101 and docs/evidence/2026-12-30-qwen4-three-cards/README.md apply.
A/B: none needed for an equal graph; speed was not measured. Flash-Next shares the Qwen4 architecture, but its own geometry was not compared. Not run on a card: Hy4 and four-bit Qwen4 experts with a list, and the refusal of an architecture that ignores the list.
