# Radiance enhancements

Use the [feature report](../../../guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
to check prerequisites, compare profiles and find the smallest trial for a feature.

BigCherry extends Radiance for AMD inference. Each capability depends on the model, GPU layout and build; see the [package catalogue](ENHANCEMENTS.md) for validation status.

## Mixed-generation GPUs

Use available Radeon cards together rather than requiring identical GPUs. A newer card can run the engine while older cards handle selected expert calculations. Mixed-architecture tensor parallelism also allows supported calculations to be split across cards.

See [GPU layouts](LAYOUTS.md) and [architecture selection](../../../../engines/radiance/patches/rad0098_explicit_rank_arch/SUMMARY.md).

## Distributed inference

Mixture-of-experts models use only selected parts of the model for each token. BigCherry can assign those experts to helper GPUs, taking account of available memory and bandwidth. This is distinct from tensor parallelism, which divides calculations between engine GPUs.

See [remote expert component](../../../../engines/radiance/components/moe-remote/README.md) and [remote hand-off](../../../../engines/radiance/patches/rad0002_moe_remote_handoff/SUMMARY.md).

## Model compression

Compressed weights reduce the memory needed to hold a model. BigCherry adds GPU kernels for formats including IQR and IQ8R, allowing supported compressed weights to be used directly in calculations. Format and GPU support vary.

See [RDNA3 kernels](../../../../engines/radiance/components/libr3d-bc/README.md) and [IQR kernels](../../../../engines/radiance/components/libr4d-bc/README.md).

## Prompt processing

Prefill is the work needed to read a prompt before generating an answer. BigCherry overlaps portions of this work across GPUs and improves the exchange of intermediate results. The benefit depends on prompt length and layout.

See [pipelined prefill](../../../../engines/radiance/patches/rad0020_vtp14_tp3_pipelined_prefill/SUMMARY.md) and [implementation notes](IMPLEMENTATION_NOTES.md).

## Concurrent requests

When several requests arrive together, prompt scheduling controls which ones begin processing and in what order. This can reduce contention between short and long prompts. It does not guarantee a particular response time. From bundle 2130.8.0 the serving front can select layouts on one port by model name, swapping the running model when needed. Eligible RAM or disk conversation caches can be retained across swaps; storage and layout restrictions apply. See the [serving component](../../../../engines/radiance/components/serving/README.md).

See [prefill scheduling](../../../../engines/radiance/patches/rad0036_prefill_governor/SUMMARY.md).

## Memory management

Attention caches retain information from earlier tokens. Compact cache formats reduce their memory footprint, reusable prefixes avoid repeating some prompt work, and memory tiering lets supported data reside in host memory when appropriate.

See [cache formats](../../../../engines/radiance/patches/rad0056_b16i8_kv/SUMMARY.md), [prefix reuse](../../../../engines/radiance/patches/rad0083_prefix_early_publish/SUMMARY.md) and [memory tiering](../../../../engines/radiance/patches/rad0076_tier_kernels_per_rank/SUMMARY.md).

## Speculative decoding

Supported models can propose several possible next tokens and verify them together. BigCherry adds coordination for this process across engine GPUs. Actual speed depends on how many proposed tokens are accepted and the cost of verifying them.

See [coordinated drafts](../../../../engines/radiance/patches/rad0028_rank_consistent_block_drafts/SUMMARY.md).

## Simplified setup

Serving tools inspect hardware, check memory requirements and record configurations so they can be reused. Full strict loader and manifest integration remains subject to end-to-end qualification.

See [serving component](../../../../engines/radiance/components/serving/README.md) and [runbook](RUNBOOK.md).

## Performance diagnostics

Optional diagnostic builds expose information about GPU timing and expert routing to help locate bottlenecks. These are not default production features and diagnostic measurements need not represent normal serving performance.

See [remote expert diagnostics](../../../../engines/radiance/patches/rad0004_moe_remote_diagnostics/SUMMARY.md) and [routing evidence](../../../../engines/radiance/patches/rad0010_routing_evidence/SUMMARY.md).
