# Glimmer with BF16 keys and int8 values: native rows for two and three cards

Plan: [GLM15](../planning/completed/run-glimmer-tp3/GLM15.md) steps 1 to 4. Rewritten on 26 December 2026; it replaces the design of #3775,
which built on the shim units and gated the work on comparisons between layouts.

## What is missing

The original production layout (two XTX, 16/8) works, but it lost four things that int8 has. Read from a start log of 2130.1.0 and the row tables:

| Lost with 16/8 | int8 | 16/8 today |
|---|---|---|
| Query and key norms, rotary and cache write in one launch | `qkv_norm_rope_kv_store_i8`, one launch a layer | five launches on the 39 layers with a rotary (`rmsnorm` twice, `rope` twice, `kv_store`), three on the 13 without |
| Chained launch of the decode and window rows | both are in `kChainedRows` | neither is |
| Split of a prompt step along the context | scratch callback and `RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT` | neither |
| Native attention | prefill and decode include `libr3d`'s own units | `libr4d`'s units through the shim headers |

The fused launch removes 182 launches from every step. What a launch costs here has not been measured, so no gain is claimed.

On three cards 16/8 does not start at all: the plugin refuses it unless each rank has 16 queries a cache head, and the XTX ranks have 8.
The R9700 rank has 16 but no packed row in any library for its card.

## Rows

Everything at head size 128, page 16, `q_dtype` bf16, `kv_dtype` bf16_i8. One cache head on each rank.

| Row | Cards | Match | Built from |
|---|---|---|---|
| `qkv_norm_rope_kv_store_h128_b16i8_bc` | both | as `qkv_norm_rope_kv_store_i8` at head size 128 | `libgeneric/gen_qkv_norm_rope.hip` |
| `attn_prefill_h128_gqa{8,16}_b16i8_bc` | XTX | window 0, causal | `libr3d/r3d_attn_prefill_h256.hip` |
| `attn_prefill_h128_gqa{8,16}w_b16i8_bc` | XTX | causal window, from 17 queries for GQA8 and 64 for GQA16 | the same, `WIN` 1 |
| `attn_decode_h128_gqa{8,16}_b16i8_bc` | XTX | window 0, `q_len` at most 8 | `libr3d/r3d_attn_decode_h256.hip` |
| `attn_decode_h128_gqa{8,16}w_b16i8_bc` | XTX | causal window, GQA8 through 16 and GQA16 through 8 | the same, `WIN` 1 |
| `attn_prefill_h128_gqa16_b16i8_bc`, `attn_decode_h128_gqa16_b16i8_bc` | R9700 | window 0 | `libr4d/r4d_attn_paged_h128_gqa16.hip`, packed form of rad0056 |
| `attn_window_h128_gqa16_b16i8kv_bc` | XTX | causal window, 9–63 queries | scalar path in the existing window unit |
| `attn_window_h128_gqa16_b16i8kv_bc` | R9700 | window at least 1 | `libr4d/r4d_attn_paged_window.hip` with the packed rules we have |

The trunk always asks with `causal` 1 and the drafter keeps its own int8 cache, so no row for non-causal packed attention is needed. The
rows must not accept it.

On XTX, keep the scalar window kernel for GQA16 at 9–63 queries. At 65,536 and 262,144 tokens the native window prefill took
1.2–2.7 times as long at the measured points in this band. At 64 queries it took 0.51–0.66 times as long across all three contexts. The scalar kernel loads whole pages, so it can use
aligned transfers despite the 392-byte slot pitch. Exclude the packed matrix path from this launcher.

### XTX: extend the generator of #3821

`kernel-shared/packed/generate.py` already makes the packed form at head size 256 from the same two units. Extend it by shape:

```text
layout.rw:  static_assert accepts (HEAD_DIM 256, BS 4) or (HEAD_DIM 128, BS 16)
            # offsets are already in terms of HEAD_DIM: V codes at 2*HD, scales at 3*HD, row 49*HD/16 = 392 bytes
generate.py LIBR3D OUT 8|12|h128
prefill_h128.inc, one launcher per (GQA in 8, 16) x (WIN in 0, 1):
    fill_paged_row(a, &r, 128, 392); refuse unless block_size == 16 and q_heads == GQA * kv_heads
    if !WIN: r3dh_prefill_split_setup<G8_P_NWARPS, G8_P_TILE, 128, GQA>(a, &r)
    r3dh_prefill_launch<G8_P_NWARPS, G8_P_TILE, 128, GQA, 16, 2, G8_P_OPT_128 & ~O_FOLDQ, WIN>
decode_h128.inc, the same four:
    OPT = R3DH_D_OPT & ~O_PF8 & ~O_FOLDQ
    decode_common<128, GQA, 16, OPT, WIN>(a, &r, 392)
    decode_launch<128, GQA, 16, OPT, 2, WIN, (GQA == 16 || WIN) ? 128 : 64>
```

`O_FOLDQ` stays off: folding the scale into the query costs accuracy on this cache. The two prefill rows without a window carry the scratch callback
`r3dh_prefill_scratch<..., 128, GQA>(a, 392)` and the dynamic split capability. All four decode rows go into `kChainedRows`.

**Compile probe, 26 December 2026** (device code only, nothing has run on a card). All eight launchers compile for gfx1100 from the extended
generator. VGPRs spilled:

| Kernel | No window | Window |
|---|---:|---:|
| Prefill, 8 and 16 queries | 2 and 2 | 11 and 10 |
| Decode, 1, 4 or 8 warps | 0 | 0 |
| Decode, 2 or 3 warps, plain and chained | 0 (16 queries; 8 not built) | 3 to 16 |

Two things follow. The generator cuts the source before `libr3d`'s `G8_P_*` constants, so the launcher file must take that block over (`between`,
as decode does for its helpers). And the prefill rows should first be tried with K prefetch 2, which upstream uses at head size 256 to avoid a
spill; keep the faster form.

### R9700: its own source, no shim

- rad0056 allows head size 128 only in the shim build: the `#else` branch of two `static_assert`s, in `bc_b16_prefill_impl.h` and
  `bc_b16_decode_impl.h`, must accept it too. With that change the global rows compile for gfx1201 without a spill, and so does the window row
  (the same probe).
- Global rows use the private copy of the GQA16 unit in `libr4d-bc`. Clear `O_FOLDQ` in decode including the one-wave case. Global prefill uses `g8_prefill_h128_scratch(a, 392)` and dynamic splitting.
- The R9700 window unit applies one value scale per 32 channels to both the scalar and WMMA paths. Only the XTX int8 rules remain in `libr3d-bc`.
- The fused row from step A covers every Glimmer store on this rank. Omit the standalone R9700 store.
- The rows live in `libr4d-bc`, which every layout with this card lists first.

### One launch for norm, rotary and store

```text
rules on gen_qkv_norm_rope.hip, new form KV == 4 (HD 128 only, VK false):
    ROW = 392
    K: write the 128 bf16 values as they are at r0
    V: four groups of 32 at r0 + 256; for each group
         amax = max |v| over the wave; bits = r4d_b16_scale_bits(amax); code = r4d_b16_i8_code(v, scale)
         scale to r0 + 384 + 2 * group
launch: kv->dtype RAD_U8 and shape[3] == 392 select form 4; refuse any other head size
```

The int8 form's scale is one for each head and rounds to nearest. The packed codec has one for each 32 values and rounds up. Take the functions of
`r4d_b16_kv.h`; do not adapt the int8 text. The plugin needs no change: it asks for the fused operation with the cache type as a parameter and
falls back to the five launches when no row answers. The packed row's shape callback returns 392 bytes of type `RAD_U8` for operand 7.
Upstream's callback gives 256 values for this operand.

The unit is generated into `kernel-shared/packed` and compiled in `libr3d-bc` and in `libr4d-bc`, each for its own card. Upstream's
`libgeneric` is not patched.

### Plugin gate

In rad0056, edit `b16-muse-groups`: accept 8 or 16 queries a cache head. Keep the refusal of other counts, head sizes and packed kinds, change the
message, and extend `museglimmer_test` with 8 (accepted) and 4 (refused).

## Bytes

```text
row   = page_base[physical_page] + slot_in_page * 392        # one cache head; a page holds 6,272 bytes
K[d]  = bf16 at row + 2 * d
V[d]  = int8 at row + 256 + d, times f16 at row + 384 + 2 * (d // 32)
```

A page has 392/260 of the int8 size. The three-card layout then holds about 2.45 million tokens, against 1.57 million on two cards.

## Checks

1. **Without a card.** Built-library tests: row table, the chained list, and the shim rows gone where replaced. For native XTX packed rows,
   assert exactly one causal match and no noncausal match at 8, 9, 16, 17, 63 and 64.
   Declare the four Glimmer cases (two and three cards, int8 and 16/8) and compare the selected rows: only 16/8 changes,
   and no attention or store step falls to `libref`. The spill count of every new kernel is 0 or the reason is stated.
2. **Bytes of the store, first on the card.** The fused launch against the five launches: q, k and cache bytes identical, with a zero group,
   a NaN, a negative slot and a partial last page; with and without a rotary; chained and not, at 1, 64 and 65 rows.
3. **Attention rows** in the unit harness against double precision: 1, 7, 8, 9, 16, 17 and 2,048 rows; context around 16, 2,048, 65,536 and
   262,144; shuffled pages; a window that starts inside a page; the split on and off. Require relative L2 error at most 0.0025 per case.
   For B also require at most 1.05 times the error of the matching A case. Compare each output with its double-precision reference.
   For 8 and 64 window rows, use distinct even and odd slots and four V scales in the ratio 1, 8, 64, 512. Report errors
   separately for each group of 32 values. Each fault must exceed the absolute limit when injected alone. Test a 260-byte pitch,
   a shifted scale index and one scale shared by all four groups. Finish the accuracy checks before timing.
4. **Time of one kernel** next to the row it replaces, at 1, 8 and 2,048 rows and 8K, 64K and 256K context. A row that is slower at a step the
   layout runs is not selected there.
5. **One start of each layout:** right answers, a cold 32K prompt, eight clients, no fault, and the log names the new rows. The two-card run
   is compared with the release because production changes; the median step may not get slower.

Quality needs no new KLD run if check 3 holds: the cache bytes and the arithmetic are those of GLM09's measurement.

## Order

| PR | Content | Reaches |
|---|---|---|
| A | fused store, both cards; chained list for the present packed rows | production on two cards |
| B | XTX rows at 16 queries, with split; keep the scalar row for short windows | production on two cards |
| C | XTX rows at 8 queries, R9700 rows, plugin gate, initially a test layout `glimmer15-tp3-iq8r-bf16i8` | three cards |

A and B are independent. C needs B's generator. Rows start in `libr3d-exp` only if their check 3 is not yet run when the PR is ready.

### Step B implementation and decision

Build A and B from one base. Keep the int8 tables unchanged. For packed causal queries select exactly one row at 8 and 9 queries for each of window zero and window positive. Reject noncausal queries. Only global prefill advertises dynamic splitting. Compare the window kernel with prefetch 2 before choosing the form.

In one leased XTX session, check correctness at one row, 2,048 rows and a window starting inside a page first. Stop on any mismatch. Run the remaining reference and mutant cases above before timing. Check the issued kernel names in the log. Compare with A at 1–8, 9–63, 64 and 2,048 rows over 8K to 256K context. Keep the shim for any band where the native row loses and record the exception in the PR. The production two-card start must give correct replies without faults and a median step no slower than A. Step C copies only the three-card test layout and changes its cache type.

### Step C window timing follow-up

On the XTX, GQA8 window prefill cost 4.47–5.92 times the int8 query-row kernel at the measured 9 and 16 query endpoints.
Use eight decode tiles for 9–16 queries, then prefill from 17. Global GQA8 still switches at 9.
Compare 1, 8, 9, 12, 15, 16, 17, 24, 32, 48 and 63 queries with int8 in both orders. Include 1, 8, 9, 15 and 16 in the reference checks.

On the R9700, packed window attention took about 1.6 times the int8 time at 1,024 and 2,048 rows at 64K context.
Keep the scaled probabilities for one 32-value group across its two matrix operations. The device compile drops from
204 vector registers to 191 without spilling. Compare output bits with the previous packed row before timing 512, 1,024
and 2,048 rows again. Keep the distinct scales and masked keys in the reference cases.
