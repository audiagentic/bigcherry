# RSC35 Qwen4-35B INT8 qualification preparation

Candidate-only files; do not install these configurations into the production bundle.
The converter branch stays pinned at dcf2c4f95c5873cdba5de13efb5d6c9a49195cdb
while its existing conversion job runs. Fork abfa948e122ba231b55059159cbeeb9f1b14fad2
is integrated in rad0097. Checkpoint 849378c8db0d4537b7c6731738147378729d8920
has identical weight, config and tokenizer hashes to fork checkpoint c06f0c19
(manifests differ only in README). No new model conversion or GPU test is started here.

## Ordered gates

1. Verify all 33 shards and manifest hash, build the matched patched Radiance
   engine and plugin home, validate BF16 and INT8 declaration and exact per-weight
   encodings. Review conversion receipt including 20,992 routed projections,
   22,149 logical weights, recipe, tokenizer, n-gram table scale, SHA-256.
   Do not treat a plan-only pass as successful inference.
2. Use the matched build's r4d_selftest and component r3_selftest (build target
   r3_selftest in libr3 component; same source and ABI). Under an exclusive
   GPU lease for the correct card, run kernel_gate.py for each provider:
   --selftest <binary> --plugin <matched-plugin.so> --output <fresh-run-dir>.
   The eight H256/GQA8/page4 rows cover BF16/i8 prefill, decode, gate-quant
   and rotated gate-quant. Preserve every log; fail on a skip, timeout, absent
   row or failure. Upstream numeric checks include q_len 97, 1, 8 and
   negative controls; gate-fold tests include 3 and 40 sequences.
   Use libref adjacent to the provider. Record card BDF, ISA and build hash.
   Existing libr3 rewrite pass is structural evidence only, not gfx1100
   compilation or issue evidence. Do not add a second attention implementation
   unless the current shared kernel fails correctness or performance.
3. Use the existing bc-serve owner: explain with --native-config and --model-root
   against the matched engine, then measured admission under a lease. The
   model-root is the directory holding the candidate RAD. The config files
   are engine-only, not legacy mailbox helpers. Port 18417 must be free.
   Start with 4096 context, batch 64, one sequence, spec=0 and mm=0;
   BF16 KV. R9700 first; XTX TP2 second. Host pool is per rank
   (40 GiB total in both examples), an initial ceiling, not a measured fit.
   RAM n-gram placement is requested; validate actual admission and no swap.
   If MemFree/pinning/cgroup limits refuse the plan, reduce only after measured
   working-set assessment; do not bypass the owner. No unqualified helper.
4. Quality: convert a same-checkpoint BF16 reference using the matched converter
   without a quant recipe, keeping tokenizer and all text weights identical.
   Record the provided smoke-corpus.jsonl with the existing Radiance finite
   quality capture (--kld-record DIR --kld-corpus FILE; full rows for this small
   corpus). Score the candidate via bc-serve quality CONFIG --native-config YAML
   --model-root DIR --kld-ref DIR --kld-out FILE. Use same token IDs, full BF16
   KV, no speculation and no vision; compare reference CPU against Transformers
   using the official pinned implementation before relying on the RAD reference.
   Then compare candidate BF16 KV vs INT8 KV, and TP1 vs TP2. Record mean,
   p99/p99.9 KL, top-1, per-document scores and greedy output. The ten prompts
   are a smoke gate, not the full quality corpus or a production threshold.
   Re-tokenize the wider existing held-out corpus for Qwen4; never reuse 27B
   golden token IDs. Verify literal marker handling separately in raw and chat
   paths against the official encoder. Report quality against current MEN17/
   RAD08/RCS27 gates; no invented pass threshold.
5. After short smoke, test sparse crossover around 2048 context (including
   partial four-token pages), 4096, 16K, 64K, 131072, 262144, 400000,
   then 1048576 with output allowance within the total context limit.
   Vary one/two/four/eight sessions, prefill chunk size, cancellation and
   repeat-prefix restore at page and recurrent checkpoint boundaries.
   Compare cache-off/recompute to restored output on identical IDs. Measure
   TTFT, prefill and decode throughput, p95/p99 inter-token latency, context
   occupancy, per-rank KV/group bytes, RSS, pinned room, swap and errors.
   Use existing RSC30 retention harness and current admission caps; host
   retention is not active GPU KV capacity. Keep QSA BF16 index resident.
6. Only after local native IQ8R parity/issue, qualify selected expert materialisation
   via RUM19/RUM14/RUM17; verify real GU/down rows for every relevant M/K/N
   including ragged decode, prefill and tail; whole expert ownership is
   exactly-once across TP ranks. No legacy Runner IQ8R extension. R9700 helper
   first, then 6900 XT only if native coverage and measured throughput/capacity
   improve. Hold RHP13 live movement. Promote through normal patch admission
   only after rollback, numerical, native kernel and serving receipts.

## Capacity calculator

Run capacity.py --tp 2 --kv i8 --context 400000 --sequences 8
--kv-budget-gib 30 --offload-fraction 0.75 (illustrative assumptions).
For 40 trunk layers, 256 experts, top-8, hidden 2048, expert width 512,
the INT8 GU/down code plus BF16 group128 scale payload is 30.46875 GiB,
excluding MTP. TP2 halves that only if each rank really owns its slice;
offload fraction reduces the retained weight only if both ranks omit those
experts. A 75% whole-expert offload releases 22.85 GiB aggregate, or
11.43 GiB per rank before alignment and staging. R9700 alone cannot hold
all experts plus runtime, so qualify tiering.

The main KV has 10 layers, 2 KV heads, H256: BF16 20,480 bytes/token;
INT8 with one FP16 K and V scale per head/token 10,320. The BF16
QSA compressed block key is 128 values per four tokens, 640 bytes/token
per rank across ten layers. With replicated index TP2: 21,760 and
11,600 B/token respectively; eight 400K active sequences require 64.85 or
34.57 GiB, plus GDN matrices (~0.469 GiB for eight) and all other overhead.
At a hypothetical 30 GiB usable paged pool INT8 fits 2,776,918 tokens
aggregate, not 3.2M. At least 34.57 GiB paged room is needed for that goal.
TP2 aggregate 48 GiB leaves at most 13.43 GiB for everything else at
3.2M INT8 tokens. Compute actual rank-by-rank constraints, not just sum
VRAM. No MTP, packed formats, FP8 indexer or NVFP4 capacity claim here.
Existing GQA8 rows only qualify BF16 and INT8 main KV. Actual QSA index
replication, GDN sharding, allocator alignment and snapshot multiplicity
must come from measured plans.

## Evidence and limits

Structural application against a previous composed source and libr3 native
rewrite passed. YAML syntax and smoke JSONL parse, Python compile, numerical
calculator checks, and fake selftest receipt checks are offline only. No
native owner admission with candidate RAD, real selftest, device issue,
BF16 logits or serving throughput has been measured. Active measurement
lease blocks heavy work; keep production unchanged.

## 2026-12-04: pre-build evidence and supersession gate

- All 33 checkpoint shards independently SHA-256 verified; checkpoint index
  agrees with 1,466 safetensors header entries (1,463 BF16 and 3 I64), 41
  stacked GU tensors of shape [256,1024,2048], 41 stacked down tensors
  [256,2048,512], 128 n-gram shards. Receipt in the RSC35 conversion work root.
- Pre-bridge CPU plan-only probe with explicit architecture/tokenizer and
  libr4d:libavx:libref failed on H256/GQA8/page4 device rows (11 layers
  including MTP); host-domain misses also reported. No candidate generated.
- Exact pinned composition plus rad0097: rewrite gate and 112 syntax-only
  host/device checks PASS across gfx1201 and gfx1100; includes the new
  r4d_attn_paged_h256_gqa8_bs4 translation unit on both. This is not object
  generation, link or device issue. Full output retained in conversion work
  root compose-syntax.log.
- Shared native MoeQ::probe sets expert_i8 for group128 rotated INT8
  (arch/common/rad_block_moe_q.h:755-803); qwen4exp uses the probe at :561
  and sets its rotated activation arm at :899-918. No additional architecture
  override is needed solely to wire expert_i8. Native helper eligibility
  must be proved with the exact Qwen4 payload, GU/down shapes and groups:
  RUM19 F1C host evidence is not whole-engine or device-helper coverage.
- plan_gate.py requires exactly 22,149 unique weight names, every one of
  20,992 expert projections in layers 0..40, correct GU/down dimensions and
  exact i8*bf16[1x128]/fwht128 encodings, and identical logical source maps
  between BF16 and INT8 cache declarations. Synthetic positive and mutation
  tests pass; actual conversion declaration not yet run.

Retain rad0097 opt-in only until this candidate passes full production
admission. When upstream adds support, pin that revision in a separate
bump worktree, compare all fork changes (importer alias, tokenizer discovery,
kernel rows and tests, calibration) against upstream equivalents; rerun the
same source-inventory, plan, tokenizer, BF16 reference, attention, expert,
native helper, KV retention and concurrent-serving gates on matched builds.
Reconvert from the verified source if container ABI/encoding changes; do not
assume old RAD reuse. Preserve current qualified provider choices and rollback
artifact. Remove temporary patch membership, file payloads and shared-unit
ownership exception only after replacement is qualified. Keep the independent
BigCherry native helper work and existing KV enhancements. No auto-promotion.

## Tokenizer preflight (before matched build)

With the existing pinned 2.4.1 rad-tokcheck (not the new candidate binary),
the exact verified checkpoint's tokenizer-compat/tokenizer.json parses and
agrees with the built-in reference encoder:
- Ten smoke prompts plus separate literal-marker text: 273 tokens in
  protocol-marker mode, 286 in user-text mode; zero differences in both.
- The official README-tokenizer.md user content example ending in literal
  <think> yields exactly the 14 published token IDs in user-text mode
  (7734,264,12654,709,310,10562,1330,10300,10278,11140,13,361,26003,29).
  No injected control-token ID. The rad-tokcheck --hf-dir fixture uses
  these published IDs, not a fresh HF encoder run. Both references agree.
- Raw logs: tokcheck-compat.log, tokcheck-user.log, tokcheck-official-literal.log
  in the conversion work root. No GPU, model loading or heavy build.
- This does not establish parity for chat rendering, tools, multimodal
  ordering or the official Python encoder on the wider corpus. Those remain
  required before production; repeat the raw test with the matched binary.
- The fork is reference/provenance only: rad0097 and all recipe/qualification
  code are versioned in BC, build uses our pinned upstream plus patches.
  Do not install the fork or use a fork-produced serving binary.

## Required serving target: MTP plus helpers (owner direction)

The engine-only BF16/no-MTP YAMLs are diagnostic controls, not the desired
deployment. The target is TP2 on the two XTX cards, three MTP draft tokens,
INT8 paged KV, host-resident n-gram table and at least the R9700 expert
helper. The 6900 XT tail is a second helper candidate, qualified separately.
Use 2xtx-mtp-i8.yaml as an isolation control, then
2xtx-mtp-r9700.blocked.yaml and 2xtx-mtp-r9700-6900xt.blocked.yaml as topology
targets. These last two use current owner YAML keys, but are NOT runnable:
libr3moe is the existing mailbox provider, not proof of a native IQ8R helper.
The model-specific heat file is intentionally unresolved. Native provider
binding must be adapted to the RUM19 owner contract when that lands; do not
add INT8 to the retired Runner or reuse Flash-Next expert placement.
The present experts.cpp describe_expert (45-75) identifies W4NL64 and
block FP8 only, not rotated INT8, and helper_backend (84-99) accepts only
those two formats. Refusal is correct until native admission qualifies
the candidate's exact i8*bf16[1x128]/fwht128 GU/down and MTP expert planes.
A recipe alone cannot make the current helper work.

Start with 4096 context, one sequence, batch 64 and three speculative tokens,
then grow under measured admission. At matching context, compare spec=0
and spec=3 with fixed seeds and greedy tokens, acceptance counts, verification
correctness across page/checkpoint boundaries and quality. Compare helper
off/on with exact owner coverage, provider issue receipt, no silent local
fallback, and matched output. Record n-gram host residence, resident
weights, per-rank KV bytes, helper VRAM, PCIe transfer and p99 latency.
For initial helper target the 4 GiB host pool per engine rank is merely
an exploratory request; actual measured fit governs. No heat file fabricated.
MTP adds a full-attention layer and routed experts; the existing capacity
calculator omits MTP and is therefore NOT a production capacity estimate.
Measure MTP groups before extending to eight 400K sessions. Host KV
retention is not active GPU capacity. Do not enable packed KV before
GQA8 packed-row support qualifies.
