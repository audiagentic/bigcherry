# ENG18 stage 2 — actual bound rows and calibration audit

## Rank-by-rank binding

Full source and row table: [README.md](README.md), *Row binding and tuning implications*. All ranks were independently resolved for both `bf16` and `i8` tree KV; the executable's selected rows agree with the engine's `/graph` and rank startup receipts.

- **gfx1100 (ranks 0 and 1):** 48 `gdn_conv_recurrent_update_had_tree_k128_v128_bf16` from pinned upstream **libr3d**, **no tunables**. Sixteen `attn_tree_decode_h256_gqa6_{bf16kv,i8}_bc` from our **libr3d-bc**, tunable `splits` with choices `0,8,16,32,64`; 0 is the existing algorithmic split law. `dflash_tree_bf16` from upstream `libgeneric_gfx11`, **no tunables**.
- **gfx1201 (rank 2):** 48 GDN rows with the same name, from pinned upstream **libr4d**, **no tunables**. Sixteen `attn_tree_decode_h256_gqa6_{bf16kv,i8}` from pinned upstream **libr4d**, same `splits` choices and default. `dflash_tree_bf16` from upstream `libgeneric`, **no tunables**.
- Tree attention geometry is head dimension 256, GQA 6, page size 16, BF16 query, KV BF16 or I8, `q_len <= 16`; the 13-node graph resolves the `q_len <= 14` band. GDN uses K/V head dimensions 128/128, width 4, anchored state. The selector is one row per graph, not 48 layers of recurrent verification.

Pinned upstream v2.6.0 source: `libr3d/r3d_rows.cpp`, `libr4d/r4d_rows.cpp` and `libgeneric/gen_rows.cpp`. Owned rows: `engines/radiance/components/libr3d-bc/attn_decode_rows.cpp` and `attn_tunables.h`. The `ROW_DEV_NOTUNE` declarations are decisive: setting a GDN/selector tune value cannot optimize those rows.

## What the startup "measuring" step does

The managed serving owner prints `no stored plan reused; measuring`, then measures **memory and placement**. Its per-attempt engine log ends with `--plan-memory`: no kernel payload is allocated beyond that plan. In the actual profiled starts, the **only pinned tune** is:

`all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1`

There is **no evidence of any startup benchmark or autotune** of the tree GDN row, 13/14/16-row attention splits, or `dflash_tree`. Existing runtime plans are not equivalent to kernel calibration. The tree GDN and selector do not even advertise tune axes.

## Diagnostic rad-kbench attempts (not timings)

Using the same pinned upstream version and the installed release's architecture/plugin ABI, the stock kernel benchmark failed to declare 13 tokens: it constructed a 14-token chain rather than enabling `RadBuildCtx::draft_tree`, which the production engine does enable. An isolated scratch-only diagnostic build of `rad-kbench` with tree admission for depths over 7 fixed **declaration only**; it did not modify the installed runtime, shared compiled source, or managed components.

With that tool, on a gfx1100 lease, `--num-speculative-tokens 13 --op gdn_conv_recurrent_update_had_tree --timing-only` declared the tree, but recorded **0 timed rows** and skipped 10 cases: *neither the reference nor the kernel describes its operands, and opshapes.h has no recipe*. The same tool with `--op attn_paged_tree` reached **30 synthetic cases** (including `q_len=14` on BF16 KV) but **withheld all 30 timings** because its 4-byte-fill launch-floor calibration returned an invalid `-1.00 us` floor. Therefore neither run provides a valid per-row speed comparison. `--timing-only` would not establish numerical correctness in any case. These failure modes are explicitly identified rather than reporting a benchmark pass as a tuned result.

The trustworthy active alternative is the matched native serving A/B, with real TP partitions, real 13-node tree masks, independent per-rank `--profile-ops` and unprofiled throughput. For future **kernel-level** tuning, first give GDN tree an operand-shape fixture, repair launch-floor calibration on gfx1100 (and check gfx1201), and run checked cases with `--all-rows` and explicit attention splits. Keep diagnostic-only code outside production.

## Follow-on decision gate

Only promote a new split, ownership layout or owned GDN kernel if unprofiled one/eight-stream and long-context comparisons demonstrate a repeatable improvement with required greedy output parity. Stage 1 shows the gfx1100 tree GDN row has a larger optimization ceiling than the selector or the tree attention row. There is still no evidence that adding production `bf16_i8` tree-attention kernels would overcome the production baseline across loads.
