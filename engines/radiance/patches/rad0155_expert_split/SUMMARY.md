# Whole experts from `expert-split`

**Status:** validated
**Plan item:** ENG29

## Summary

A stated `expert-split` gives every tensor rank whole routed experts, in even counts that may differ between ranks. Qwen4, Flash-Next and Hy4.1 otherwise cut each quantised expert into slices.

## Outcome

One rule in the shared MoE block replaces the Qwen4-only text of rad0101, which is folded in and archived after promotion. Without the setting, nothing changes. A model whose architecture does not take the list is refused at start, unless helper cards are in use. Helper cards beside whole experts still need IQ8R experts and two ranks.

## Detail

Architectures with their own support (NemoChonk, DeepSeek, GLM, Ernie) are unchanged. Hy4.1 still accepts only 1, 2 or 4 ranks. Run `tools/lab/radiance/qwen4-multigpu/check_whole_expert.py --source COMPOSED --scratch SCRATCH` for the card-free declaration checks.
