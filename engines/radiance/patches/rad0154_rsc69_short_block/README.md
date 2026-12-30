# Short DFlash2 blocks under load

The RSC69 D2 experiment enables the alternate block in the existing Qwen4 expert drafter declaration. The long block has eight rows including the anchor. The short block has four. A fixed window with seven speculative tokens and `draft-short-from: 2` therefore proposes seven tokens for one decoding sequence and three for two or more. The scheduler uses the number of sequences decoded in the preceding step. It returns to the long block at one.

This experiment includes the uneven vocabulary repair used by B3. B3 keeps its three-token setting. The default chain schedule has no load threshold, and a four-row block has no shorter alternative. No production recipe changes.

## Card-free checks

The recording builder runs verification, context and query passes at eight, four and eight rows on each rank at TP2 and TP3. It checks the selector stride and proposal count. The package test checks the composed change, the four-row limit and scheduler transitions.

Using the same 2.14.0 bundle as B3, the declared graphs at TP2 and TP3 were unchanged on the B3 settings. The D2 graphs selected both four-row and eight-row convolution and selector kernels on every rank (gfx1100 and gfx1201). Optional fused junctions unavailable on gfx1100 retain the separate convolution and normalization or quantization paths. No throughput or answer-quality claim follows from declarations.
