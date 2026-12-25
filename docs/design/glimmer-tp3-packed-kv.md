# Glimmer 1.5 on three cards with BF16 keys and int8 values

GLM09 and GLM15 step 8. The first deliverable is a private layout in which
every rank stores and reads the packed cache on its own GPU. Keep the shipped
layout on int8 until qualification. GLM15 step 9 decides whether to prefer
three cards.

## Baseline and missing work

Start from `bc-radiance-2130.1.0` (ea3cd3000, Radiance 2.13.0). Record the
release and pin again if either moves. Use
[the TP3 layout](../../engines/radiance/configs/glimmer15-tp3-iq8r.yaml)
with only the experimental libraries and `kv-cache-dtype: bf16_i8` changed.
Keep exact TP, IQ8R, stock power, eight sessions sharing the cache, full
1,048,576-token session capability, block verification with seven drafts,
auto:1 interleave and eight exchange pieces. Keep the
[copied KV head](glimmer15-tp3-copied-kv-head.md) and FFN split.

| Rank | Target | First KV head | Query heads | FFN rows | New device rows |
|---|---|---:|---:|---:|---|
| 0, 1 | gfx1100 | 0 | 8 each | 7424 each | global prefill, global decode, window |
| 2 | gfx1201 | 1 | 16 | 5120 | global prefill, global decode, window, store |

Each rank has one local KV head. Ranks 0 and 1 write independent copies.
The GLM11 H128 card work (`card-m16.sh`, `decl-m16`, M1) exercised int8
on TP3. It also showed that a broad prefill row in an earlier library can
take decode work. The packed GQA16 rows in `libr3d-bc` serve TP2 on gfx1100.
They cannot serve rank 2. The existing XTX
`kv_store_page16_h128_b16i8_bc` already matches both XTX ranks. Reuse it.
Plan seven registrations plus an eighth if XTX windowed decode needs it.

## Measure before writing the window rows

Use the released libraries and stock power. Save the device, selected rows,
launch counts, timing spread and raw samples. Alternate order across repeats.

1. On XTX compare `libr3d`'s general `attn_window_h128_gqa8_i8kv` against
   the current causal split decoder `attn_decode_h128_gqa8w_i8` at q_len
   1, 4 and 8, with one and eight sequences and both filling and full
   2,048-token windows. Use identical pages and check outputs. If the
   general row is slower beyond repeat spread in any cell, add
   `attn_decode_h128_gqa8w_b16i8_bc` with packed split scratch and merge.
   Give it causal positive-window lengths 1–8 and decode priority. Keep the
   general window row for longer causal queries and all noncausal ones.
   Verify those predicates are disjoint or that decode wins in the same
   plugin. Settle this before writing the XTX window path.
2. Confirm chaining is active in the int8 start log. Compare normal R9700
   operation with one run setting
   `RADIANCE_R4D_CHAIN_SKIP=attn_decode_h128_gqa16_i8,attn_window_h128_gqa16_i8kv`.
   Check that the two rows actually run plain. Repeat in reverse order and
   compare ms/step at matched widths. If chaining is inactive, record that
   and make no inference about its benefit. XTX global
   `attn_decode_h128_gqa8_i8_bc` can also chain. The new packed rows start
   unchained. If skipping chains costs time outside repeat spread, include
   equivalent packed chains and validate plain against chained before the
   served matrix.
3. Count actual GPU launches per rank for the same decode step, first in
   int8 and then in packed qualification. Separate attention, merges and
   cache writes. Int8 can use `qkv_norm_rope_kv_store_i8`. Packed norm,
   rotary and store can take up to five launches per layer per rank.
   Record the selected fusion and chain state alongside those counts.
   Defer packed store fusion beyond the first build.

## Build order

1. Capture the released int8 per-rank declarations, selected libraries,
   row names, scratch and memory plans. Reproduce the packed refusal on an
   eight-query rank. In the private composition change `b16-muse-groups` in
   `patches/rad0056_b16i8_kv/patch.py` to accept local GQA 8 or 16 for
   `RAD_KVQ_B16I8`, H128. Keep both full and window layout assignments and
   the independent drafter geometry. Update the message and the embedded
   `museglimmer_test.cpp` cases. Reject other packed kinds, head sizes and
   unsupported ratios. Require all device rows to resolve before serving.
2. Build XTX rows in `components/libr3d-exp`. Create or reuse a gfx1201-only
   `components/libr4d-exp` with `experimental = true`, separate registry,
   export map and built-plugin tests. Use the existing experimental component
   recipe convention. Load each experiment first on its own architecture
   only in the private run. Share layout definitions through kernel-shared
   where needed. Compile each card's own code without linking another card's
   plugin. Check the normal package excludes both experiments.
3. Register the following rows. Use the corresponding suffixes
   `h128_gqa8_b16i8_bc` and `h128_gqa16_b16i8_bc` for global attention and
   `b16i8kv_bc` for window, following `attn_h128_gqa16_rows.cpp`. Record the
   plugin with the name because other targets reuse names.

| Operation | Match in addition to H128, block 16 and bf16_i8 | Callback contract |
|---|---|---|
| attn_paged decode | local GQA, BF16 query, window 0, q_len 1–8, either causal flag | decode priority, split tunable, matching scratch size and merge |
| attn_paged prefill | local GQA, BF16 query, window 0, causal, q_len ≥ 9 | query-tiled chunks, split scratch and dynamic split capability |
| attn_paged window | local GQA, BF16 query, positive window, either causal flag, any positive q_len | window launch including split and merge |
| kv_store on gfx1201 | packed layout, no query-head constraint | store priority and kv_store shape callback |

   Use the same paged shape callback as TP2. Check declaration as well as
   runtime selection for variable lengths. If a declaration lacks a length,
   preserve TP2's broad causal prefill and higher decode priority within the
   same plugin. If the graph requests noncausal global lengths above eight,
   stop and specify the additional coverage before widening a predicate.
   Never route a draft through a causal-only row.

4. Implement the global launches following
   `attn_h128_gqa16_b16.inc`. Instantiate the shared GQA8 body at the
   correct compile-time ratio in separate translation units. For gfx1100
   use the native exact path in `native/r4d_attn_paged_gqa8.hip.rw`.
   For gfx1201 use the native `libr4d/r4d_attn_paged_h128_gqa16.hip`
   geometry with the split path enabled. Disable O_FOLDQ on both. Check
   generated ISA for the target's matrix instructions.

   Both global prefill descriptors must supply a scratch callback using
   `g8_prefill_h128_scratch(a, 392)` in the matching geometry and advertise
   `RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT`. The TP2 packed descriptor omits
   both. Use the int8 descriptor pattern with the packed stride so recorded
   passes adapt the launch to context length. Test 64, 256 and 2,048 query
   rows at 64K and 256K context, including replay across a split change.
   Compare split and unsplit results bytewise or within harness limits. Avoid duplicate
   Q·K computation across waves. Keep the original int8 and TP2 entries.
5. For the 39 window layers use the packed branch of
   `native/r4d_attn_paged_window.hip.rw` as the layout specification.
   Instantiate `launch_attn<128,8,3>` on XTX. Port the packed addressing
   and scale reads onto the native gfx1201 window body for
   `launch_attn<128,16,3>`. Cover the small-tile and WMMA paths.
   The other 13 layers use global attention. For the R9700 store compile
   the rad0056 H128 specialization of `r4d_rad_kv_store_b16i8` locally.
   Check that the plugin resolves its own callbacks with no missing symbols.

## Byte contract and dispatch

Use the existing packed codec and slot map. A token per local head has
256 bytes of BF16 K, 128 signed V bytes and four FP16 scales for groups
of 32 V elements. The row is 392 bytes (eight 49-byte units), page payload
6,272 bytes. Maintain byte addressing even though queries are BF16.

```text
row = page_base[physical_page] + slot_in_page * 392   # one local KV head
key[d] = read_bf16(row + 2*d)
value[d] = read_i8(row + 256 + d) * read_f16(row + 384 + 2*(d // 32))
if window > 0 and XTX and specialized and causal and q_len <= 8:
    use packed windowed decode
else if window > 0: use packed window
else if q_len <= 8: use packed split decode
else if causal: use packed global prefill
else: require a separately qualified row
```

Apply the real page and head strides. In global decode pass the same packed
row size to scratch and launch. Use the per-sequence query count for the
dispatch test. Eight simultaneous eight-row verifies remain eight-row
verifies. The raw ratio to int8 is 392/260. Price the 2,048-token sliding
windows separately from the global pages and include snapshots, draft,
scratch and host tier in the measured plans. Stop for a shorter session,
new spill or allocation failure. Check the measured shared token
capacity against the GLM15 estimate of about 2.45 million tokens on TP3
and 1.57 million on TP2 packed. Explain differences using the rank plans.

## Evidence before promotion

- **First disproof, CPU only.** Run the model tests and built-plugin callback
  tests, then resolve the real three rank graphs for prefill, decode and
  verify. Check page 16, local heads, packed storage and both window states.
  Remove each required row in turn and require the coverage check to fail
  even if libref answers. Diff the other shipped declarations, including
  TP2 packed and TP3 int8. Stop on any unexpected change.
- **Device correctness.** On each architecture run the unit harness with
  nonzero signed data, different scales per group, shuffled pages, sentinel
  padding and a partial last page. Check store bytes against the reference
  codec, then feed the same packed bytes to device and reference readers.
  Compare each callback against libref or an independent unpacked FP32
  attention calculation with the existing harness limits. Include lengths
  1, 7, 8, 9, 15, 16, 17, a chunk and a ragged batch, contexts around
  16 and 2,048, and split and unsplit reductions. Check causal masking and
  noncausal cases within the table. Deliberately use a 260-byte stride and
  a wrong V scale index in separate negative controls. Both must fail.
  Stop on nonfinite output, guard damage, a mismatch or an undetected mutant.
- **Cost.** Record VGPRs, scratch, spills and selected symbols. Check unchanged
  functions with the kernel code comparator. Alternate packed and int8 on
  each card at 8K, 64K and 256K with cold data, identical query lengths and
  the real window. Investigate any spill or global slowdown beyond 392/260
  before promotion. Compare window time at the same visible length.
- **R9700 timing gate before serving.** Time global and window decode
  separately at eight query rows against the corresponding int8 rows on
  gfx1201. Use the chain decision above and repeat noisy cells.
  Full-window decode at every context and global decode at 8K must take
  at most 1.05 times the int8 time. For global decode at 64K and 256K,
  allow up to 392/260 times int8 because each layer reads the entire
  context. Apply this byte ratio at 8K only if the int8 control timings
  around 8K already show time proportional to context length. Record the
  supporting measurements. Where the byte ratio applies, record slowdowns
  above 1.05 up to that limit and continue. Stop and fix any path above
  its applicable limit before serving.

  For each format at 8K, 64K and 256K, report the estimated attention
  time per step as `39 × full-window time + 13 × global time` using
  per-layer timings at that context. The served matrix decides the
  end-to-end result.
- **Served result.** Freeze the best known GLM15 steps 1–6 TP3 int8 settings,
  including any qualified short-draft rule, across all four arms. Record
  differences from the release layout used for bring-up. Change only KV
  format and required plugins. Repeat int8, packed, packed, int8 with independent
  starts and identical texts. Record wall prefill tokens/s, total decode
  tokens/s, ms/step, acceptance, first token, longest pause, cold and resumed
  turns, generation faults and actual placement. Use 1, 2, 4 and 8 clients
  at 1K, 8K, 33K and 132K. Treat differences inside repeat spread as
  inconclusive. Verify a full-length start and long-context recall.
  With drafting off, use TP2 BF16 KV as the common quality reference
  for both TP3 arms. Verify `libr3d` device selection of
  `attn_prefill_h128_gqa16_bf16kv`, `attn_decode_h128_gqa16_bf16kv` and
  `attn_window_h128_gqa16_bf16kv` for the applicable shapes and confirm
  GPU stores. Reject any libref fallback. Record a TP2 BF16 repeat and
  disclose the rank difference when interpreting the scores.
  Score identical positions on the
  [GLM09 corpus](../evidence/2026-12-22-glimmer-kv-kld/). Report mean and
  tail KLD, top-1 agreement and perplexity ratio. Require packed mean KLD
  no worse than int8 and investigate tail or recall regressions.
- **Promotion is separate.** Review the evidence, then move the qualified
  rows to `libr3d-bc` and `libr4d-bc`, remove duplicate experimental
  registrations, land the model gate with its coverage and repeat selection
  and smoke checks on the production build. Change the layout only after
  those pass. For step 9 repeat the served matrix against TP2 packed at each
  layout's best settings. Prefer TP3 only if it matches or beats TP2 in every
  cell and wins at least one.
