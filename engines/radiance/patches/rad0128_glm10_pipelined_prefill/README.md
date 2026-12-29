# rad0128_glm10_pipelined_prefill

## Summary

Adds the full two-piece Muse Glimmer prefill schedule, including the embedding, attention and FFN collectives.
Preserves per-group KV coordinates, combined mixed attention launches and the serial block-boundary arithmetic.

## Outcome

Validated on the promotion evidence below.

## Detail

The serving recipe includes this schedule.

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
media, calibration, active control vectors, missing paged bindings and
nonexact wires retain the serial path. Encoder and drafter dispatch
precede pipeline selection.

On Radiance 2.14, layers that declare `gate_had_quant_i8g` write each
piece directly to the INT8 codes and scales that the output projection
reads. The scale stride is the local query width divided by the INT8
group size. Other layers use `act_mul` or separate sigmoid and multiply
operations. A control vector requires the serial projection of the block
residual before the next block or drafter reads it.

With GLM15, packed bf16_i8 supports local GQA8 on ranks 0 and 1 and
GQA16 on rank 2. The schedule and cache checks exercise both KV formats
on every rank. The original promotion results below cover the earlier
GQA16-only implementation.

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

### Promotion record

Tier: profile-evidence

Model: Muse Glimmer 1.5 30B IQ8R, int8 KV, exact wire: TP2 on two XTX, TP3 on two XTX plus the R9700 (ownership kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120); and TP2 with bf16 keys and int8 values (kv-cache-dtype bf16_i8)
Mechanics: Applies to the serving chain after rad0121 and builds in a lane (experiment glm10-pipelined-prefill); patch-lint clean; museglimmer_test 31 cases and the patch tests pass on the arch fakes; bc-serve native admission preflight passes for every layout tested.
Activation: One engine log line per arm, "prefill steps from 1024 rows are pipelined: two pieces", present with pipelined-prefill on and absent with it off, same build; 0 GPU faults in every arm. Steps with drafter rows, a checkpoint cut, media or a piece under 64 rows stay serial and log the reason once.
Identity: Pipelining off against on, same build, temperature 0 with 5 logprobs, distinct prompts: every solo row identical in text, tokens and logprobs (TP3 drafted 4K, 32K twice, 128K and four rate rows; bf16_i8 TP2 drafted the same set plus a mixed prefill). Fixed-mix controls without drafter and with deterministic placement (one request at a time, two-prompt requests sent as one): TP2 and TP3 off=off repeat and off=on on all 8 rows including decode beside a 32K prefill. Concurrent rows differ in the last logprob digits between on and off and also between repeats, because batch position changes the reduction order (spec section 17); they carry no signal. Drafter quality after a pipelined prefill is not measured (output identity does not show it). No KLD.
A/B: Same build, stock power, cold prompts, tok/s off to on: TP3 32K 1761 to 2198 and 128K 1387 to 1487; bf16_i8 TP2 32K 1746 to 2490 and 128K 1479 to 2008; TP2 no drafter 32K prefill 21.8 to 15.6 s and a decode beside a 32K prefill 27.4 to 21.8 s. Drafted TP2 int8 solo rows are queued and not included yet.
No-regression: The patch edits arch/museglimmer only; no other architecture sees it. At the time of this qualification, TP3 packed bf16_i8 was refused on the GQA8 ranks. GLM15 subsequently added support. Gate E on the release must still cover the Glimmer layouts.
