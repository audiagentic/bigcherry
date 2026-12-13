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
   --selftest <binary> --plugin <matched-plugin.so> --output <fresh-run-dir> --timeout <lease-owner-seconds>.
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
--spec 3 --kv-budget-gib 30 --offload-fraction 0.75. The budget is usable
room after non-KV allocations, NOT installed VRAM. For 40 trunk routed
layers the code and BF16 group128 scale payload is 30.46875 GiB. The MTP
expert layer adds 0.76171875 GiB, total 31.23046875 GiB with speculation.
Whole-expert offload is only credited when both ranks omit those experts.

Historical stress calculation only (not a deployment target): with 3 draft tokens, TP2 and 8 x 400K committed context, provision a page
of speculative slack per sequence (not an admission guarantee).
The native main KV group includes 10 trunk plus one MTP attention layer;
the QSA BF16 index is replicated per rank. INT8 main + index = 12,760
bytes/token. GDN matrices, GDN convolution, QSA raw tail and PLE state
total 0.494 GiB. Paged KV plus live state is approximately:
- INT8: 38.52 GiB total, 19.26 GiB per rank.
- I6R: 30.13 GiB total (unqualified).
- I4R: 21.74 GiB total (unqualified).

With 30 GiB usable room, the estimated INT8 maximum is 310,357 committed
tokens per sequence at concurrency eight; actual admission depends on
per-rank measured capacity. 8x400K INT8 leaves only 9.48 GiB across the
two XTX cards for everything else. The 30 GiB example excludes checkpoint
copies, page/allocator overhead, runtime scratch, all weights and transport
buffers; it is not an assertion those allocations fit. Use --spec 0 to
recover the non-speculative comparison. The index stays BF16 in all arms.
Do not use hypothetical formats for production without matched evidence.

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
MTP adds a full-attention layer and routed experts; the updated calculator
includes their analytical payloads but is NOT a production capacity estimate.
Measure MTP groups before increasing context/concurrency. Eight active streams share the actual KV pool; eight full 400K contexts are not a target. Host KV
retention is not active GPU capacity. Do not enable packed KV before
GQA8 packed-row support qualifies.


## Qwen4 placement heat and lower-bit KV follow-up

Use the existing serving owner to collect authenticated native route
histograms, including MTP. Only after the matched model has actually run,
copy its final immutable rank0 snapshot (TP router replicated; do not sum
replicated rank counts). Convert offline with:
```sh
python tools/lab/radiance/heat-placement/heat-invert.py   "$MATCHED_QWEN4_RANK0_SNAPSHOT" "$NEW_COLD_FIRST"   --experts 256 --active-layers 41 --helper-order cold-first --receipt "$NEW_HEAT_RECEIPT"
```
The native histogram is 128x256 uint32 (131072 bytes); require every
active layer including layer 40 to have routes and inactive padding zero.
Wrong size, all-zero, missing MTP and nonzero padding fail. Retain source
and output SHA256 and per-layer totals; the offline receipt is not launch
attestation. If native instrumentation has no MTP layer, fail and extend
the existing owner instrumentation, never synthesize counts. Keep the
default Flash-Next 128x512 invocation unchanged. No model heat generated.

### Lower-bit GQA8/page4 engineering audit

Pinned source fe12b49a plus the existing BC composition: the shared
libr4d/r4d_attn_paged_gqa8.hip already instantiates I4R/I6R at page4
(260/388 bytes per H256 head/token, including K and V scales).
rad0097 creates a distinct GQA8/page4 instantiation and registers only
BF16/INT8. Thus the rotated cache work is a row/contract integration
candidate, not another codec or another inference architecture.
Add an independent opt-in patch after rad0097, registering the prefill,
decode, gated decode and gated-Hadamard decode rows for each of i4r/i6r
with exact H256/GQA8/page4, causal/varlen and q_len<=8 decode constraints.
Reuse matching native launch/scratch functions and native shape/fusion
hooks. Mirror r4d_rows.cpp R4D_ROT_ATTN_ROWS for GQA6/12; preserve
dynamic-prefill split flags. Use explicit prototype declarations in
r4d_plugin.h and ensure unique bs4 symbol tags; no row-name alias to GQA6.
Verify actual layout/store/reader matching, not merely syntax.

The other packed layouts (k6_v4, fp8_v4, bf16_fp8, bf16_i8) are separate
RAD_KVQ layouts; their G8_BYTE_ENTRIES are currently instantiated only
for GQA6/12/page4. qwen4exp_fp8.cpp native_e4m3_geometry, packed
admission and architecture probe also restrict those formats to GQA6/12.
They need additional exact instantiation, row/layout/streamed-store and
probe evidence before a geometry guard may change. The sparse prefill
shape-key path currently refuses GQA8; preserve its unknown/fallback
behavior until a matched trace proves the correct GQA8 grid key. Do not
globally widen guards or use GQA6's tuning or unverified row names.

Qualification: actual resolved/issued native rows on gfx1201 then gfx1100;
existing selftest's codec oracle, asymmetric ragged decode q_len1/4/8,
causal prefill at the 2051 dense/QSA boundary, long context, split/merge,
both gate folds, MTP verify/reject, checkpoint restore and host KV
retention. Compare against same-checkpoint BF16 and INT8 with matched
quality, acceptance and timing. Do not activate low-bit formats or alter
the already queued INT8 conversion. No low-bit row implementation or
hardware qualification is claimed by this audit.


## Primary deployment strategy: hot XTX experts, adaptive INT8 KV

Owner direction 2026-12-04: keep the core model, attention, GDN, MTP
and frequently routed expert shards on the two XTX cards; use R9700
and optionally 6900 XT for the remainder, with host n-grams and
host-tier overflow. Do not sacrifice throughput or evict hot experts
to reserve equal-sized contexts per stream. First qualify INT8 and spec3 with
R9700 only, then A/B the second helper. All helper templates remain
blocked by RUM19 native INT8 helper admission.

The native helper selector in components/serving/experts.cpp sorts
the input heat ascending. The previous inverted hot-first seed would
therefore offer the hottest experts to helpers. Use the original
validated counts (--helper-order cold-first) for the hot-XTX arm.
This is a correction to the intended ranking, not proof that the
remaining experts are device-resident. Host tiering may leave some
unowned experts off-card. Never infer XTX residency solely from
the complement of the helper owner map. The existing default of
heat-invert for older models remains hot-first.

1. Collect matched authenticated rank0 heat with layer40 routes, then
   freeze it. Compare cold-first and existing hot-first as lab A/B,
   keeping actual model, engine, batch, contexts and sampling fixed.
2. Use the native owner to select experts and record per-helper
   owner identities, actual device layout bytes, per-rank engine
   resident experts and host overflow. No new production owner.
   The head/tail selector gives the head first picks in the ranking:
   with cold-first, the tail may get warmer experts, so do not assume
   the 6900 XT tail is the slow-card optimum. Compare the new equal
   share round-robin control (both helpers head), and then vary native
   helpers[].share and budget-mib with measured capacity and time.
   Do not reuse Flash-Next balance coefficients for this model.
3. Normalize the matched actual residency export into the schema of
   audit_placement.py (one row for every logical expert, both TP
   shards explicitly verified for xtx; host if any shard spills).
   Run it against raw heat. Record route fraction by device, per-layer
   helper load and gap versus ideal hottest local set of same size.
   This is an offline audit, not an authentication or timing claim.
   Measure PCIe, helper waits, decode, prefill and MTP acceptance
   alongside it; route counts alone are not workload cost.
4. Freeze the selected owner map and use the native owner's measured
   memory plan to determine each XTX's remaining usable room AFTER
   weights (including retained experts), non-live-KV/state scratch,
   runtime buffers, allocator overhead and checkpoint copies for the
   intended batch and concurrency. Do not subtract those allocations
   twice. Extract and record the two conservative MiB amounts from
   matched evidence; do not use free VRAM from an unrelated process
   or sum the cards. The native owner must declare any additional
   per-rank reserve; the diagnostic supplies no default.
5. Author eight active slots (max-num-seqs: 8) with an independent
   per-stream context cap. For the 8/8 agent layout use 1,000,000 tokens;
   for 16/8 use 500,000 tokens while keeping eight engine slots. Both
   consume the same native shared KV pool subject to actual measured
   context-dependent allocations. There is no reservation of eight
   full-length contexts or enforced one-eighth share. Use fit_context.py
   only as a shared-payload diagnostic and to copy the requested cap
   into an experimental YAML. Example (illustrative room only):
   python fit_context.py --rank-room-mib 12000 10000 --sequences 8
   --cap 1000000 --reserve-mib 512 --alignment 4096
   The estimate includes state for eight active slots, page slack,
   the limiting rank, the shared pool and separate single-stream and
   equal-share illustrations. The latter never controls the cap.
   For candidate output add --measurement-receipt PATH --base
   2xtx-mtp-r9700.blocked.yaml --out NEW_DIR. The receipt is not
   authenticated by the diagnostic; it cannot grant admission.
   Actual capacity comes from native carved groups/rank receipts and
   the existing rad0074 capacity report. Do not generate a fixed
   per-stream quota or assume the entire authored context fits.
6. Re-measure exact generated YAML using the matched native owner under
   lease. Context can affect other allocations. If the rank plan refuses,
   record the exact shortfall and review the intended cap with the owner;
   do not silently lower it to a per-stream equal share or evict hot experts. Record final admitted context/concurrency,
   exact owner coverage, quality/spec parity and p99/tokens per second.
   After initial qualification, consider measured host KV retention
   (host-kv-mib: auto); this is not active GPU capacity. I6R/I4R
   become optional later experiments, not deployment prerequisites.

All generated arms are diagnostic. No live owner moves, no legacy
Runner extension, no production launch or forced changes to the
existing queued conversion. 9 card-free unit tests cover cold-first
ranking with legacy preservation, rank asymmetry, insufficient room,
candidate YAML, and residency coverage/contradictions. No real model
heat or native memory receipt available yet.

## Reuse active native integration work (reviewed 2026-12-04)

Baseline main d3ab00c9a. The Qwen4 native expert test branch adopted
merged F3 #2189 (b59f43d66) and reran 20483 host route checks against
the actual merged headers. Preserve this dependency, not a private
sidecar export or another owner. RUM19's matched-worker-build,
F3a-ownership-latch and F3-tail-gather-bounds worktrees are active
uncommitted work; consume their reviewed/merged results rather than
copying their diffs. The worker build uses CMake native_build.cmake
DEFER plus matched whole-archive rad_core; this is a core-linked
consumer, not a new public helper plugin ABI. RUM14's production
materializer is already exercised by our synthetic RAD selected-load
test; use it for actual payloads. RUM17 #2193 tightens legacy full-pair
admission, still refuses IQ8R/INT8: no new legacy format enum.
Reuse the F4 native startup declaration path for Qwen4 real RAD
(rad_tools_load_plugins, rad_container_sources, rad_tools_declare,
instances=false), adding spec3, TP1/2 rank-specific and full-width helper
cells, with exact encoding/layout/activation/selected bands. Do not
interpret prior host-only TP2 collective misses as device failure.
Coordinate F5 and H4a under RUM19/RUM17, not a second helper roadmap.

### Native provider and overlay review

Pinned composed 9920e79817bde217dda7682711f3c2fc (upstream fe12b49a):
libhalo/halo_rows.cpp:5528-5534 cMoeGemmI8 covers group128, a_group
128/256, N divisible64, K divisible128 and i8a8h. Its registered
moe_gemm_i8a8 and mod4 rows (10081-10128) have native layout hooks.
libhalo supports gfx1100; candidate for actual Qwen4 expert A/B,
not a whole-provider replacement. Its H256 GQA8 BF16/I8 constraints
(4617-4653) require block_size16; cannot replace Qwen4 page4 attention.
libr3d/r3d_rows.cpp:1520-1527 IQR-specific gate rows require
K2560, 512 experts, top10 and different class widths; they do not
cover Qwen4's 256/top8, K2048/512 pair. Do not pick either merely by
name, or put libhalo globally first without exact graph coverage and
performance proof. Existing libr3/libr4d native rows are the
baseline. libr2's experimental INT8 path still requires numerical
qualification. RCS29 owns later family-by-family provider adoption;
do not turn it into a Qwen4 prerequisite except an actual missing row.

RCS23 overlay components bc-gfx12 and libr4d-bc already use rad_add_plugin
and public row registration. Reuse that lifecycle, origins, constraints,
ABI fingerprint and RCS27 unit_harness.py/unit_families.toml plus
rad-kbench and actual graph/issue evidence. Existing overlays have
private dlsym/layout coupling: do not copy that anti-pattern. Public
RadKernelInfo shape/layout/relayout, fusion, scratch and concurrency
contracts must hold for every band, including helper/MTP. Registry
order is first compatible library, not a speed competition.

rad0097 is the isolated temporary converter bridge; its checkpoint.cpp
alias/tokenizer fallback is importer behavior (not a new quantizer).
The plain INT8 recipe uses existing native quantization, so no new
quantizer plugin is warranted. For the GQA8/page4 additions, evaluate
a narrowly registered overlay using the matched shared kernel body
rather than extending the global libr4d table. Prove standalone
symbols/headers, exact schemas, hooks and no duplicated launch/layout
math before retiring source hunks. Existing generic body needs the
unique symbol-tag seam; do not assume a public ABI-only build can
include private kernel internals unchanged. If that seam is necessary
retain the minimal managed patch until upstream support. The existing
queued converter commit stays pinned; any later overlay candidate
needs a separate matched build/plan and repeat of all gates. No
production hierarchy or capability changes in this review.
RUM23 owns the native packed KV audit; optional lower-bit work
uses the same typed layout/codec and native store/reader contracts,
not a second KV subsystem.

## Consolidated native integration branch (2026-12-04)

chatgpt/qwen4-native-integration is stacked on Qwen4 qualification
209cb58bd, includes merged main d3ab00c9a via the native expert branch
043052ff4, RDNA2 branch e5c23506d and the exact F2s tail fix PR #2195
head c77d14f3d (CI-pass success at inspection). This keeps the queued
converter worktree and commit dcf2c4f95 immutable. The tail fix is
experimental only; existing libr3/libr2 already use the live view
extent, and this does not qualify GPU execution. The duplicate RV9815
review ID on the imported branch was preserved as evidence under
docs/evidence/2026-12-04-f3-host-sidecar/imported-tail-review-RV9815.md;
the completed main review remains canonical. No edits to other agents'
worktrees. RUM17 #2193 had failed Radiance build and ci-pass checks at
head bae03390b, so it was not imported. Uncommitted worker/latch work
also remains with its owners.

Use existing named patches and native tooling for the shared
experimental composition (not a new production recipe):
```sh
python -m bigcherry --engine radiance patch-compose-check \
  --source radiance --experiment qwen4-converter-bridge \
  --patch rad0092_selected_load --patch rad0093_f2s_device_routed_test \
  --patch rad0094_f1c_iq8r_host_test --compile none --json
```
Actual pinned composition passed. F1C had an exact closed CMake list
anchor incompatible with the existing F2 registration. The integration
branch changes only that diagnostic test registration to append the
target after the existing known whole-core list, retaining F2/F1 list
membership and idempotence. Five F1C patch tests and five subtests
passed including composition variants. No additional production source
injection or helper ABI.

Combined branch validation: nine qualification unittest cases; three
pytest cases (gather-tail replay incl red mutation, two converter
mechanics); 20,483 route checks against merged main header; 6,676
declaration and selected-loader checks using the existing matched F1C
host archive/plugin, not a freshly built integration engine; composed
source rewrite gate PASS (compile=none). RCS27 unit_harness.py plan was
attempted on an actual composed converter+F2+F2s source for both
gfx1100 and gfx1201 against installed bc-radiance-2041.16.0. Both
refused: "overlay iqr_gemm_m64: expected one target origin for case
gemm_iqr". Do not weaken the catalogue to get a green result; resolve
with RCS27 owner, then extend exact GQA8 page4/INT8 MoE family coverage
and prove a narrow public-plugin overlay. No standalone attention
overlay implementation claimed here. Keep the existing importer/row
bridge pinned until equivalent overlay or upstream support qualifies.
Full link, actual GPU issue, native helper binding, real RAD conversion
and production qualification are outstanding. The existing 27B lease
still holds the shared measurement resources.

## RUM16 native-first acceptance dependency (current)

Qwen4 is a consumer, not a replacement for the Delivery A W4/Qwen35
baselines or an additional gate on closing RUM16. The implementation
authority and handoff are:

| Concern | Existing authority | RSC35 requirement |
|---|---|---|
| Shared expert execution and lifecycle | RUM19 F1/F3 matched-core worker and F3-A owner | Native per-projection contracts, no Runner INT8 extension. Actual device destination, capture/event/retire proof before qualification. |
| Selected loading | RUM14 F2 | Real converted weights and resolved layouts; no model-specific loader. |
| Actual declaration/admission | RUM17 F4 | Native rad_tools_load_plugins/rad_container_sources/rad_tools_declare(instances=false); fresh matched per-rank declarations with spec0/3, page4, actual model metadata, explicit device misses; then actual local/worker issue. |
| Kernel registration and tuning | RCS23/27; later RCS29 under RUM20 | rad_add_plugin and native RadKernelInfo hooks, real selected and issued row and independent oracle; first-compatible ordering not a performance ranking. No broad provider adoption before A, except exact missing winning cell under RUM19. |
| Memory and placement | RUM16-S/RSC29 native Engine::plan, VramFacts, rank split and typed owner | Existing sealed native config and plan_cache_store_owned/decode_engine_rank_demand. Native per-BDF budgets, admitted expert residency and KV; no second planner or parser. |
| KV and other contraction | RUM21 independent, RUM23 audit | Native typed KV descriptor and readers/stores, i8 first; optional lower-bit only after evidence. |

The existing native F3-A Arena/Ledger now passes Qwen4-specific host
tests (24024 route+owner checks total). This is a consumer-side
diagnostic of actual component classes, not an alternate owner,
not shared native device execution. F3 matched worker CMake,
device readiness, actual capture/completion and RUM19 F5 are still
required. Keep F2s as the only authorised pre-F5 risk spike.
Run H3/H4a baseline preservation per RUM19; add actual Qwen4
model-specific qualification under RSC35 rather than expanding
the Delivery A closure. H5/H6 retirement gates stay untouched.

Native memory authority: rad0011_plan_memory/patch.py emits the
rank demand after the actual rank split; claimable_bytes is the
measured free memory (not usable memory after reserve/drift), and
required_bytes includes weight and KV pools. Subtracting fixed_bytes
from claimable_bytes does NOT calculate residual KV after hot experts.
The existing native plan owner seals measurement/config/rank BDF
identity and checks live admission before weight load. capacity.py
and fit_context.py remain exploratory proposal tools, never inputs
that override measured rank demand or the native expert/KV split.
Keep reserve and residency measured; change authored context and
concurrency through arm_yaml and remeasure using the owner, not
log parsing, manual manifest authoring or free-VRAM guesses.

Temporary bridge rad0097: importer qwen4moe alias/tokenizer fallback
remains a minimal necessary importer delta until upstream supplies
it; native libquant owns INT8 quantisation. For GQA8 page4, examine
the eight BF16/i8 rows and all matching native hooks, use a narrow
public plugin overlay if source-matched kernel body/shape/layout/
scratch/fusion contracts can be carried without private symbol
coupling. Existing bc-gfx12/libr4d-bc lifecycle is precedent, not its
private dlsym. Retain minimal generic seam where public ABI lacks
it; no injection of another executor, scheduler, allocator or
registry. RCS27 planner currently refuses existing origin ambiguity.
Do not retire row patches merely because another library has a
similar name. Test real row/fusion/layout/codec, per-role issue,
same-checkpoint quality, performance and rollback; count stock and
union source anchors/files and patch-created bytes before/after.
Once official Qwen4 support arrives, compare exact checkpoint and
native architecture/encoding and reconvert if necessary, qualify,
then archive superseded bridge. No unqualified production changes.

See [RESOURCE_AUDIT.md](RESOURCE_AUDIT.md) for resource defaults removed and exact model/layout bindings requiring owner decisions.

Blocked templates declare `x-bigcherry.qualification` status and reasons. The closed native schema rejects these design annotations; they cannot grant admission.
