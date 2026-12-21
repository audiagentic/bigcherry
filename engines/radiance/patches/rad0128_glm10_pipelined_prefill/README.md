# rad0128_glm10_pipelined_prefill

Status: untested. Plan: GLM10. Upstream: Radiance v2.11.0.

Select experiment `glm10-pipelined-prefill` above the current serving source.
Production promotion requires card correctness and performance evidence.

The rotated-int8 Muse Glimmer trunk runs wide prefill steps as two pieces.
Every attention and FFN boundary uses a separate exact all-reduce with
`overlap=1` on lane 1 beside the other piece's compute on lane 0. The
embedding is also split; the final boundary drains before the output head.
The schedule retains the serial post-norm, residual-add and pre-norm order.

Single prefills split inside the sequence. Multiple prefills split between
whole sequences. A mixed step keeps decode sequences in the first piece;
decode and prefill attention remain in one launch at the serial attention
band. Per-group `kv_len_trim` supplies the first piece's table-relative
context end. The second piece's store follows the first piece's attention.

The existing `--pipelined-prefill` and `--pipelined-prefill-min-rows` options
control selection. The floor and compute bands follow the existing Qwen35
pipeline. Narrow pieces, speculative rows, checkpoints inside a step,
media, calibration, missing paged bindings and nonexact wires retain the
serial path. Encoder and drafter dispatch precede pipeline selection.

Packed bf16_i8 retains rad0052's local GQA16 gate. The uneven TP3 split
has GQA8 on ranks 0 and 1 and is therefore refused with packed KV.
Packed GQA8 readers are outside GLM10; TP3 qualification uses int8 KV.

Card-free validation:

- Run the focal Python composition tests and the GQA8/GQA16 component tests.
- Build and run the composed `museglimmer_test`, `arch_test` and
  `config_test` targets.
- Build the Muse Glimmer plugin and libr3d-bc for both card architectures.

Card qualification must compare pipeline on/off on the same build and
ownership: int8 at TP2/TP3 and bf16_i8 at TP2. Require identical tokens and
logprob bytes, including cold 32K/128K prompts, continuation beyond the
2048-token window, recorded-pass replay and mixed serving. Measure overlap
with tracing separately from unprofiled throughput. No speedup or numerical
equivalence is claimed by the offline schedule tests.
