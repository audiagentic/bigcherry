---
id: RSC46
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-23T03:21:43.232620+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# 16/8 KV (bf16 keys, int8 values) available on every model we serve

## Description

The owner's default cache format is 16/8: bf16 keys with int8 values (`kv-cache-dtype: bf16_i8`). It serves the 27B and the two-card Glimmer. Flash-Next has one 16/8 layout, which also halves the sessions. Qwen4, three-card Glimmer and NemoChonk do not have it.

**Available** means a config can select 16/8 and every attention and cache-store step runs on a GPU kernel on every rank. **Default** is a separate step, taken per layout and only when the layout passes the acceptance below.

Two things decide how much work a layout needs:

- **Kernels.** They exist per card family, head size, queries per cache head (gqa) and page size. Since rad0134 (#3545) a layout with a missing kernel refuses to start instead of using the CPU.
- **Memory.** Against 8/8, 16/8 takes 1.52 times the cache memory at head size 256 (784 bytes against 516 per token, layer and cache head) and 1.51 times at 128 (392 against 260). bf16 takes 1,024 and 512.

### State and gaps, 2026-12-23

| Model and layouts | Now | Missing for 16/8 | Extra cache memory at today's sessions |
|---|---|---|---|
| 27B: qwen27b-2xtx, tp3-q8, tp3-q8-capacity, tp3-long-q8 | 16/8 | nothing; tp3-long-q8-bf16 stays bf16 on purpose | - |
| Glimmer, two XTX: glimmer15-tp2-xtx-iq8r | 16/8 | nothing | - |
| Flash-Next, R9700 engine: 4gpu, 2xtx, 2xtx-combine, 2xtx-rdna2-head, 2xtx-rdna2-tail, 2xtx-rdna2-tail-combine | 8/8 | no code; memory and measurement | 13.6 GiB: 26.2 to 39.8 GiB, more than the card has |
| Flash-Next, R9700 alone: flashnext-r9700 | 8/8 | no code; the layout does not start at present (RSC45) | 0.05 GiB |
| Flash-Next, two XTX: tp2xtx, tp2xtx-r9700 | 8/8 | five XTX rows (gqa 12, page 4) | 3.4 and 1.3 GiB a card |
| Qwen4, R9700: qwen4-r9700-iq4r | 8/8 | no code (#3583); memory and measurement | 7.9 GiB: 15.1 to 23.0 |
| Qwen4, two XTX: qwen4-tp2-xtx-iq4r, -iq8r | 8/8 | five XTX rows; the model check and drafter rule are done (#3583) | 0.7 and 2.6 GiB a card |
| Glimmer, three cards: glimmer15-tp3-iq8r | 8/8 | GLM09: gqa 8 rows for the XTX, and gqa 16 rows for the R9700 | 3.4 GiB a card, window layers not counted |
| NemoChonk: nemochonk-tp3-xtx and candidates | bf16 | open: 16/8 was built, but the quality test could not judge it (NCK25) | saves 1.9 GiB at 1M tokens |

Memory figures are arithmetic over the attention layers in the declared graph at max-num-seqs x max-model-len. They leave out block keys and draft caches.

**Qwen4 before #3583.** No decision is recorded. The configs came with i8 (#2329, #2336, #2974), and the old engine refused anything else: its check allows gqa 6 and 12, and Qwen4 has 8. Selecting 16/8 then ended in `qwen4exp: the packed B16 cache requires H256, GQA6 or GQA12, and page4`.

**How this was checked.** Each 8/8 layout was declared with 16/8 on patched 2.12 source, without a card. Flash-Next on the R9700 engine resolves to GPU rows for every attention and store step. Flash-Next on two XTX resolves to CPU rows or none. Qwen4 and the XTX ranks of three-card Glimmer are refused at declaration.

## Steps

Step 3 (two XTX) is the active work. Its Qwen4 part is "Step 3, Qwen4 on two XTX: current text" in the solution, with the result of A and the current text of C at its end. GLM15 owns three-card Glimmer, NCK25 owns NemoChonk.

1. [x] Flash-Next on two XTX: native rows in libr3d-exp (#3798), card run on 26 December. Slower than 8/8 at equal cache tokens, so no layout changes. Left: the repeat with equal experts on the cards and the long known answers, then the merge (bigcherry-2).
2. [x] Qwen4 A: production against the R9700 helper, both 8/8. The helper is much slower: no.
3. [x] Qwen4 B: three native GQA8 rows and their two packed stores (#3821), merged. On the owner's decision they go to libr3d-bc for general use, not to libr3d-exp.
4. [x] Qwen4 C: 16/8 on the two XTX alone against production. Slower for a cold prompt under full load, quality better by a twentieth of the noise; the owner keeps 8/8 in production.
5. Dropped, 26 December: flashnext-4gpu against its 16/8 layout. The layout exists, so 16/8 is available; the format does not change without a measurement, and none is planned.
6. Dropped, 26 December: the R9700 rows for Qwen4 stay in the shipped library (KSR11 step 5), where they have already run.

A production layout changes only on the owner's decision.

## Detailed Solution & Technical Design

### What the kernels need

| Rank | Head, gqa, page | Rows present | Rows to add |
|---|---|---|---|
| Flash-Next, R9700 | 256, 12, 4 | libr4d: prefill, decode, gated decode, store, fused store | none |
| Flash-Next, XTX pair | 256, 12, 4 | none (libr3d-bc has page 16 only) | 5 |
| Qwen4, R9700 | 256, 8, 4 | libr4d: prefill, decode, gated decode, store, fused store | none |
| Qwen4, XTX pair | 256, 8, 4 | none | 5, two of them shared with Flash-Next |
| Glimmer TP3, XTX ranks | 128, 8, 16 | libr3d-bc: store | prefill, decode, window |
| Glimmer TP3, R9700 rank | 128, 16, 16 | none: the packed gqa 16 rows are in libr3d-bc, which is built for the XTX only | prefill, decode, window, store in libr4d-exp |

### Little new kernel code

The packed read is already a layout argument of the shared attention bodies, and gqa and page size are compile-time settings of each unit. The decode body limits q_len x gqa to 64, so gqa 8 covers 8 query rows. That is exactly a draft block of 7 plus one, the shipped Qwen4 R9700 setting.

The page-4 store code also exists. libr3d-bc registers only its page-16 form.

### Step 3, Qwen4 on two XTX

The owner asked for Qwen4 with 8-bit weights on two XTX (tensor parallel) and the R9700 as expert helper, with 16/8 cache. Designer and reviewer bigcherry-3, implementer bigcherry-2 after the 2.12.1 bump, helper layout bigcherry-4 (8/8 first).

**Reuse existing launchers where exported.** Check that libr3d-exp resolves each launcher independently. If a launcher is private, compile its shared source for the experimental library and verify the output.

- No model change. `b16_geometry` accepts gqa 8 and the drafter stays int8 on every card (#3583). Tensor parallel splits query and cache heads alike, so each rank also has gqa 8. The int8 drafter row for the XTX is in libr3d-bc already.
- No new kernel. libr3d-bc compiles libr4d's `r4d_attn_paged_h256_gqa8_bs4.hip` through its shim. The library of the step 2 test build (a760deb1) already contains the packed instantiations (layout 4, head 256, gqa 8, page 4) for prefill and for one to four split decode, but nothing lists them.
- The two stores use the launchers of the page-16 rows. These read the page size from the arguments, and the fused one accepts 4 or 16.

**The five rows.** Copy constraints, strings, shape hooks and capabilities from `bc_kv_rows.h` (rad0056), not from the int8 rows beside them: the int8 rows have no shape hook, the packed ones do.

| Row to register in libr3d-exp | Op | Launcher | Limits | Priority, tunable, chain |
|---|---|---|---|---|
| attn_prefill_h256_gqa8_bs4_b16i8_bc | attn_paged | r4d_rad_attn_prefill_h256_gqa8_bs4_b16i8 | causal | prefill, none, 0; dynamic split capability |
| attn_decode_h256_gqa8_bs4_b16i8_bc | attn_paged | r4d_rad_attn_decode_h256_gqa8_bs4_b16i8 | q_len up to 8 | decode, tAttnSplit, 2 |
| attn_decode_ghq_h256_gqa8_bs4_b16i8_bc | attn_paged_gate_had_quant | r4d_rad_attn_decode_ghq_h256_gqa8_bs4_b16i8 | q_len up to 8, group 128, sigmoid | decode, tAttnSplit, 0; fusion hook |
| kv_store_b16i8_bc | kv_store | r4d_rad_kv_store_b16i8 | head 256, page 4 | only, none, 0 |
| qk_norm_rope_gate_kv_store_b16i8_bc | qk_norm_rope_gate_kv_store | r4d_rad_qk_norm_rope_gate_kv_store | head 256, page 4, q bf16 | only, none, 2; fusion hook |

```text
# attn_gqa8_bs4_rows.cpp: three rows after the int8 ones
base = window 0, head_dim 256, gqa 8, block_size 4, q_dtype bf16, kv_dtype bf16_i8
k_prefill_b16i8    = base + causal == 1
k_decode_b16i8     = base + causal >= 0, q_len <= 8
k_decode_ghq_b16i8 = k_decode_b16i8 + group == 128, act sigmoid
both decode rows use r4d_rad_attn_decode_h256_gqa8_bs4_b16i8_scratch
kChainedRows += "attn_decode_h256_gqa8_bs4_b16i8_bc"

# kv_store_rows.cpp: two rows, copies of the page-16 head-256 rows with block_size 4
kChainedRows += "qk_norm_rope_gate_kv_store_b16i8_bc"

# no change: CMakeLists.txt, registry.cpp (it counts both tables), rad0056, qwen4exp_fp8
```

The two store rows also serve Flash-Next on two XTX if its gqa 12 rows are ever added; that part is not planned now.

**Work order and proof.** Each step can stop the work before the next one costs more.

1. *Declare without a card.* Print the graph of qwen4-tp2-xtx-iq8r with `kv-cache-dtype: bf16_i8`. Before the rows it must be refused or name missing bands; after them, every attention and store step on both ranks names one of the five rows, and the drafter its int8 row. Stop if any other band is missing.
2. *Tables.* Extend `test_attn_gqa8_bs4_in_libr3d_bc.py` and `test_kv_store_rows_in_libr3d_bc.py` to the new rows and refresh their fixtures from the pinned source. Refresh the row-answer and graph-selection fixtures that list the library, and add the five rows to `engines/radiance/reference/shadows.toml` (`test_libr3d_bc_reference_rows.py` checks it). The mutation checks must cover `block_size` and `kv_dtype` of the packed rows.
3. *Store on one XTX.* As on the R9700 (docs/evidence/2026-12-23-rsc46-r9700): 40 head rows through a reversed slot table, both store forms. Every key equal bit for bit, every value within half a code.
4. *Attention on one XTX.* The same 24 cases against a double-precision reference, int8 and packed in the same run: two sequences, partial last pages, reversed page order, repeated launches. Pass: relative L2 below 0.002 or no worse than the int8 row's. The R9700 numbers do not carry over, because the shim replaces the matrix instructions. Add q_len 4, which is what three proposed tokens need, and 8.
5. *Kernel time.* Same harness, int8 against packed: decode at q_len 1 and 4 with 8K, 64K and 256K tokens; gated decode over 2,048 rows, which is what prefill uses. Record it; it is the input for the follow-ups below, not a gate.
6. *Start.* Two XTX without the helper, build with the rows: up to 1,048,576 tokens a session, 8 sessions, and a shared cache of one full session. The engine's list of issued rows names all five and nothing from a CPU library; a short greedy reply is correct; five of five keys at 97 % of the length.
7. Then the helper layout with the cache format as the only change against its 8/8 run, and the acceptance in this item.

One PR for steps 1 to 6, title `feat(radiance): ...`. No auto-merge before the card run.

**Where it may be slow, and what to do then.**

- *Prefill.* The int8 gated row first tries the paired launch `r4d_try_attn_qsa_pair_ghq_i8`. It reads int8 keys only, so packed prefill always takes the split form. If cold prefill loses more than the repeat range, write a packed pair kernel in libr3d-bc as its own item.
- *Native form.* Both formats run through the gfx12 shim on the XTX here. The faster native form (`BC_G8_NATIVE_LAUNCH`) excludes head size 256. Do not switch it on in this PR: it would change the int8 rows' unit too and mix two effects.

**What 16/8 costs in context.** Per card on qwen4-tp2-xtx-iq8r. The int8 figures come from recorded starts. The packed ones add the increase measured on the R9700 (17,098 against 11,482 bytes a token), halved for two ranks. None is a measured 16/8 start.

| | 8/8 | 16/8 |
|---|---:|---:|
| Cache per token | about 5,800 bytes | about 8,600 bytes |
| Two XTX alone, every expert resident, today at 262,144 a session: shared cache | 751,316 tokens | about 505,000 |
| Cache for one 1,048,576-token session | 5.9 GiB | about 8.7 GiB |
| Experts that then do not fit on the two XTX, both together, today | about 7 GiB | about 12 GiB |
| The same after RSC48 | about 3 GiB | about 9 GiB |

So the same cache memory holds about a third fewer tokens with 16/8. A session still gets the full 1,048,576 tokens; the difference is how many experts have to leave the cards. Without the helper they go to host memory. With it, none should have to: the R9700 has room for 12 GiB. The figures leave out what the helper link itself takes on the XTX cards, which bigcherry-4's 8/8 start will show.

For the helper layout this means: state 1,048,576, then check in the log that the derived host pool is 0 and that every expert is on a card. If experts do go to host memory, report the amount; do not lower the length (owner's rule, RSC47). Experts on the R9700 are slower to reach than local ones, so the decode comparison must use the same helper share for both formats, or say that it differs.

### Two places where 16/8 can be slower than 8/8

1. **Qwen4 prefill.** The 8/8 gated row first tries a paired launch (`r4d_try_attn_qsa_pair_ghq_i8`) for 32 or more query rows; it is written for int8 keys. 16/8 falls through to the split decode form, which fills half as much of each matrix product. Measure before writing a packed pair kernel. If prefill loses more than the repeat range, that kernel is the follow-up.
2. **Long contexts.** Decode reads 1.52 times the bytes of 8/8. ENG06 found 16/8 faster than bf16 and fp8 at 248K; nobody has compared it with 8/8 there.

### Limits

- Drafters: 27B uses an E4M3 draft cache with its own rows, Glimmer an int8 one. Qwen4 joins the int8 rule in step 2b. Flash-Next drafts from its MTP head, which shares the main cache and its rows.
- Containers: none has to change. The format is chosen at start.
- Kernel removals (KSR09, GLM11): the rows added here count as needed from the PR that adds the config, or a configured-layout check will list them as unused. The libr4d gqa 6 page-4 packed rows are not needed by any layout here.
- Price Qwen4 on the R9700 at its current shared token limit. Preserve the configured per-session limit and concurrency. Report any capacity refusal and lost expert slots.

### Three-card Glimmer

GLM15 step 8 owns both local geometries. See the archived GLM09 design. The R9700 rank also has none: it holds 16 query heads on one cache head, and the packed gqa 16 rows are compiled for the XTX only. libr4d has no packed row at head size 128. The window form for that rank must come from the text in libr3d-bc/native, since upstream's window unit has no packed form. After that, the model's own check (gqa 16 only) must allow gqa 8.

### Step 3, Flash-Next on two XTX

A start of flashnext-tp2xtx with `bf16_i8` on 2026-12-24 was refused: 52 device bands without a kernel on both ranks. That is 13 attention layers times 4 operations, all at head size 256, 12 queries a cache head, page size 4. The five rows are in draft #3756. The table records the starting point.

| Row | State | Work |
|---|---|---|
| `kv_store_b16i8_bc` | written, proven on one XTX | take from branch node/rsc46-xtx |
| `qk_norm_rope_gate_kv_store_b16i8_bc` | written, proven on one XTX | same |
| prefill (`attn_paged`, any number of rows, causal) | missing | write |
| decode (`attn_paged`, up to 5 rows) | missing | write |
| decode with gated output (`attn_paged_gate_quant`, up to 5 rows, group 128, sigmoid) | missing | write |

The rotated gated form is not needed: Flash-Next does not use it.

**The three Qwen4 attention rows on that branch are not merged.** They serve 8 queries a cache head, and they compile the R9700's text through the headers that imitate its instructions. KERNEL_LIBRARIES.md rule 2 no longer allows new units of that kind. Glimmer's 16/8 prefill took twice as long in that form (20.3 against 9.8 ms).

**Native design.** Upstream's XTX library has both halves already, in the same templates (`r3d_attn_prefill_h256.hip`, `r3d_attn_decode_h256.hip`):
- the bf16 cache reads bf16 keys;
- the int8 cache reads int8 values and widens them with one scale;
- the older E4M3 and int4 form has one value scale for each 32 dimensions, which is what 16/8 stores.

The new layout joins them: keys as in the bf16 cache, value codes as in the int8 cache, scales by group of 32. It goes in as a build-time rewrite in libr3d-exp (`native/*.rw`), like the existing ones, with the rows compiled from upstream's own source for this card. A rewrite whose text is not found stops the build, so a version bump cannot drop it silently. The number of queries a cache head is a template argument: the same body then gives Qwen4 its three rows at 8, in a second PR.

A row of the cache is 784 bytes: 512 of keys, 256 of values, 16 of scales. The R9700's reader for this layout (`bc_b16_prefill_impl.h`, `bc_b16_decode_impl.h`) is the reference for the offsets.

**Where the rows go.** #3756 was developed in libr3d-bc. Move its new rows and private build inputs into libr3d-exp before any further #3756 card test. Keep the unpaired prefill and byte-offset correction. Share source through kernel-shared if needed. Verify the loaded library per operation, including starts with helpers. Production must remain unchanged.

**Memory.** About 1.8 GiB more cache a card at 524,288 shared tokens (estimate, scaled from flashnext-4gpu). About 1,500 experts then move to helpers. The R9700 is full; the 6900 XT has room for about 2,900, but its share slows prompts. The timing against 8/8 must therefore use the same total cache, and state each card's experts.

### Step 3, Qwen4 on two XTX: current text (26 December 2026)

Replaces, in "Step 3, Qwen4 on two XTX" above: the row table, its pseudocode, the paragraph "No new kernel", the work order and "Native form". The memory table there is an estimate from before 2.13.0 and is replaced by what the starts report. The owner's request stands: Qwen4 IQ8R on two XTX with the R9700 as expert helper and a 16/8 cache.

**A. Does the helper pay today? (bigcherry-4, 8/8, release 2130.1.0, no code)**

On 23 December it did not: 18.1 against 10.9 ms a step with one client, 4 clients about 380 against 535 to 585 tokens/s, a cold 32K prompt 7.2 against 5.5 s (`docs/evidence/2026-12-23-qwen4-helper-layouts`).

- Arms: production `qwen4-tp2-xtx-iq8r`, and the same file with only the `helpers` and `handoff` blocks of `qwen4-tp2-xtx-iq8r-r9700-helper` added. Not the test layout itself: it lacks `checkpoint-draft-window` and has the RAM cache off.
- Start log of each arm: RAM cache on, cache tokens, experts on each card and in host memory.
- Order A B B A. After the fill: decode at 1, 4 and 8 clients; cold 32K alone, and beside seven replying sessions of 65,000 tokens; the step of those seven; every first token.
- **Pass:** nothing worse than production beyond the spread of its own two starts (1 % where the spread is smaller), and at least one measure better beyond it. Then the owner gets it as a proposal.
- **Fail:** any loss beyond that. The helper layout stays a test layout.

**B. The rows (bigcherry-2)**

The two stores of #3798 have no limit on queries a cache head and serve Qwen4 as they are. Three attention rows are missing.

**Not from branch `node/rsc46-xtx`.** Its three rows compile the R9700's text through headers that imitate its instructions. Rule 2 of KERNEL_LIBRARIES.md forbids that in every library, the experimental one included. From the branch only the checks and their inputs are used.

Upstream's XTX templates have what is needed: `r3dh_prefill_launch<24, 48, 256, 8, 4, ...>`, `decode_launch` with GQA as an argument (64 rows a workgroup, so 8 query rows), and the rotated int8 gate (`gate_had_quant_args`, GQ 3) that Qwen4 uses. So `native/packed` gets a second geometry and no new kernel body:

```text
# generate.py, decode: one more function of upstream's file, after gate_quant_args
body += between(source, "[[maybe_unused]] static int gate_had_quant_args", "\n}\n") + "\n}\n"

# decode.inc: the gate is a value instead of a bool
enum class Gate { none, quant, had_quant };
template <int GQA, Gate G> packed_decode(a, s):
    as today; had_quant fills HaloGateQuant with gate_had_quant_args (i8 = 1, rot = 1)
    return decode_launch<256, GQA, 4, PACKED_OPT, 2>(&r, s, G == none ? nullptr : &gate)
exports: bc_packed_decode_g8, bc_packed_decode_ghq_g8, bc_packed_decode_g8_scratch

# prefill.inc: packed_prefill<8>, r3dh_prefill_scratch<24, 48, 256, 8>(a, 784)

# packed_rows.cpp, base = window 0, head_dim 256, gqa 8, block_size 4, q_dtype bf16, kv_dtype bf16_i8
attn_prefill_h256_gqa8_b16i8_bc      attn_paged                 base, causal == 1             as the GQA12 row
attn_decode_h256_gqa8_b16i8_bc       attn_paged                 base, causal >= 0, q_len <= 8  as the GQA12 row, chain 2
attn_decode_ghq_h256_gqa8_b16i8_bc   attn_paged_gate_had_quant  the decode limits, group 128, act sigmoid;
                                     fusion hook r4d_fuse_attn_paged_gate_had_quant, no shape hook (as the int8 row)
```

Nothing is included from libr3d-bc (rule 6). `rows.toml`, `row_answers.json`, README and `test_packed_rows_in_libr3d_exp.py` get the three rows. The existing five rows keep their code: check with `kernel_code_compare`.

Checks, in this order, each one a stop:

1. Without a card: the graph of the 16/8 layout names the two stores and the three rows on both ranks, and the drafter keeps its int8 row. No CPU row, no missing band.
2. One XTX against the double-precision reference with values both formats hold exactly: relative L2 no larger than int8's in the same run. Query lengths 1, 2, 4, 8, 9, 48 and 2,048; two sequences, partial last pages, reversed pages, selected blocks. For the gated row also 2,048 sequences of one query each: that is how a prompt step runs it.
3. A wrong key offset and a wrong scale group must each fail.
4. Time against int8, cold: decode with 1, 4 and 8 query rows at 8K, 64K and 256K tokens, and the gated row over 2,048 sequences. The cache is read 1.52 times as much; slower than that is explained before any start. The likely weak point is the gated prompt step: int8 has a paired launch there (`r4d_try_attn_qsa_pair_ghq_i8`), 16/8 has none.
5. No kernel spills more than its int8 row. Prefill is judged by time and output, as for Flash-Next.

The rows get their own PR on top of #3798, without auto-merge before check 2 to 5 have run on a card.

**C. The 16/8 arm (bigcherry-4, after B)**

The helper arm of A with `kv-cache-dtype: bf16_i8` and libr3d-exp ahead of libr3d-bc. The same `kv-cache-tokens` in both formats: that is the comparison that counts for shipping.

1. One start: the engine's list of issued rows names the packed rows and no CPU row; the experts on each card and in host memory; the R9700's free memory.
2. Answers: five keys at different depths in a prompt of 40,000 and one of 200,000 tokens, asked twice; four such prompts at once. No more misses than 8/8. A prompt of random words is no check of correctness.
3. Speed, A B B A, as in A. Against the 8/8 helper arm it shows what the format costs, against production whether the layout is a candidate.
4. Only if nothing is slower than production: KLD with the expert route replayed, both formats against BF16. Pass: the 95 % interval of (16/8 minus 8/8) is not above zero.

- **If A fails**, C is cut to its points 1 and 2. That makes 16/8 with the helper *available*, and the owner gets the figures. No A B B A, since the layout could not replace production.
- **Pass for a proposal:** answers and KLD as above, and no speed measure worse than production beyond its spread. Better quality with a loss of speed goes to the owner as a choice, never as a default.
- After Flash-Next's result (16/8 slower at equal tokens, about 1.7 GiB more cache a card) a loss is likely on Qwen4 too. The helper is what could prevent it, as it takes the experts the larger cache pushes out.

**Result of A, 26 December: no helper on Qwen4.** First pair, full 8/8 cache, 1,048,688 tokens in both arms (bigcherry-4); the second pair was cut short, as the loss is many times any spread.

| | Production | With the R9700 helper |
|---|---:|---:|
| 1 / 4 / 8 clients, tokens/s | 213 / 517 / 711 | 119 / 307 / 449 |
| Cold 32K alone / as the eighth | 9.9 / 10.7 s | 13.1 / 11.6 s |
| Seven prompts of 65,000: mean first token | 65.5 s | 108.9 s |
| Seven replying, step | 25.5 ms | 40.6 ms |

- The placement was not the intended one. The helper owned 10,017 of the 10,240 experts and each XTX had 11.2 GiB unclaimed. bc-serve wanted to reserve 3,934 experts a card, measured again, found 0 of them (`engine_first_fallback reason=room_shrank`) and went back to the plan that gives the helper everything it can hold. Likely cause, not proven: the cache-first split leaves the experts only what the host pool cannot hold, and the larger pool of that round could hold all of them.
- A better placement cannot turn this around. RSC53 measured the limit: with every expert on the XTX cards and no helper in between, the step is the same as production's (10.42 against 10.40 ms) and only a prompt under load is faster (8.6 against 10.7 s). A helper adds its link to that. So no repair and no further helper run for Qwen4. The fallback is a line for whoever next works on helper placement.

**C, current text: 16/8 on the two XTX alone against production.** It replaces the helper arm above; the rules for the rows (B) stay.

- Arms: the production file of the day, and the same file with only `kv-cache-dtype: bf16_i8` and libr3d-exp ahead of libr3d-bc in `kernels`. One build with B's rows for both arms. The same `kv-cache-tokens`. RAM cache on.
1. **Placement, one 16/8 start.** Issued rows: the two stores and the three new rows on both ranks, no CPU row, the drafter on int8. Record cache GiB, permanent experts of 5,120 and the RAM cache for both arms. Expected: about 8.8 against 6.2 GiB of cache a card, so roughly 870 experts fewer.
2. **Answers, same start.** Five keys at different depths in prompts of 40,000 and 200,000 tokens, each asked twice; four such prompts of 40,000 at once. No more misses than 8/8 on the same prompts.
3. **Speed, A B B A.** After the fill: 1, 4 and 8 clients and a cold 32K. Then seven running sessions of 65,000 tokens: every first token, the step, and a cold 32K as the eighth. The running sessions are where the larger cache takes experts away for good.
4. **Quality, only after 3 passes:** KLD with the expert route replayed, both formats against BF16.

- **Yes:** answers as good, no speed measure worse than production beyond the spread of its two starts (at least 1 %), and the 95 % interval of KLD (16/8 minus 8/8) not above zero.
- **No:** a wrong answer that 8/8 gets right, or any speed loss beyond that.
- **Early stop:** if the first pair has a measure more than 5 % worse, the second pair is not run.

**C has a third arm, U: production with upstream's int8 attention rows (26 December).** Its start log shows that production issues two rows of `libr3d-bc`, `attn_prefill_h256_gqa8_bs4_i8_bc` and `attn_decode_ghq_h256_gqa8_bs4_i8_bc`; plain decode is upstream's. On one XTX (#3821) they are slower than upstream's rows of the same name: prefill of 2,048 queries at 65,536 tokens 78.7 against 30.3 ms, the gated row over 2,048 one-query sequences about 2.4 times. The packed 16/8 rows equal upstream's int8 within 0.83 to 1.35. So 16/8 against today's production also measures a row change.

- One doubt about the gated figure: our row takes the pair kernel from 32 sequences on, which saves work when neighbouring queries read the same blocks. The harness gives every sequence its own blocks. Only the served run decides.
- U is the production file unchanged on a build of #3821's branch without those two table entries. Listing `libr3d` ahead of `libr3d-bc` is no substitute: it replaces other rows too. Before timing: both upstream rows named in the start log on both ranks, no other row changed, the known keys right.
- Order A S U U S A, the measures of C. **U against A:** if nothing is slower beyond production's spread and at least one measure is faster, the two rows leave `libr3d-bc` in a PR of their own (unit, pair unit if unused, removed-kernels list, `shadows.toml`, tests, graphs). No layout change.
- **S against U** gives the yes or no on 16/8, with the pass rule of C. S faster than A alone is no yes.
- 16/8 check start: passed. The new rows on both ranks, the drafter on int8, all keys right at 40,000 and 200,000 tokens and four at once. 8.81 GiB of cache a card, experts 8.76 GiB a card (49 %) against 11.54 GiB (64 %).

**Result of C, 26 December: no 16/8 cache for Qwen4 on two XTX.** One pair, same 1,048,652 to 1,048,688 cache tokens, RAM cache on, stopped by the 5 % rule. No KLD run.

| | 8/8 (production) | 16/8 |
|---|---:|---:|
| Cold 32K beside seven running sessions | 10.95 s (10.7 to 11.0 in the day's starts) | 12.59 s |
| Decode step of the seven while it is read | 32.6 ms | 52.5 ms |
| Cold 32K alone | 9.96 s | 9.34 s |
| Step at 1 / 4 / 8 clients | 10.52 / 14.66 / 22.81 ms | 10.49 / 15.26 / 21.51 ms |
| Seven running: mean first token, step | 65.8 s, 25.9 ms | 65.8 s, 25.7 ms |
| Experts on the cards | 64 % | 49 % |
| Experts copied from the host, a card | 406 GiB | 647 GiB |

- Known answers right in all eight requests. The kernels are correct; the cost is the size of the cache.
- Tokens per second (+13, +11, -5 %) are not used: at one client the step is equal, so the difference is the number of accepted draft tokens.
- 8/8 ran here with the two slow rows of `libr3d-bc`, 16/8 with fast ones, and 16/8 still lost under load.
- Left of C: arm U (upstream's int8 rows) against production, order U U A.

## Code Samples & Guidance

### Dispatch and stop conditions by model

```text
for rank in declared_engine_ranks:
    shape = local_heads(rank), head_dim, page_size
    if local_query_heads == 0:
        require no local attention operation
        continue
    if model == Glimmer:
        if TP2: verify existing packed XTX path
        if TP3:
            XTX H128 GQA8 page16 -> existing store + experimental prefill, decode, window
            R9700 H128 GQA16 page16 -> experimental store, prefill, decode, window
            use GLM15 timings to decide separate XTX windowed decode at 1/4/8
            require dynamic split and scratch sized for 392-byte global KV rows
    if model == FlashNext or model == Qwen4:
        require H256 page4
        FlashNext -> GQA12, decode limit 5, sigmoid gated quant group 128
        Qwen4 -> GQA8, decode limit 8, sigmoid gated Hadamard quant group 128
        XTX -> libr3d-exp, common plain and fused stores plus three rows per geometry
        R9700 -> existing stores and FlashNext rows in libr4d
        Qwen4 R9700 after KSR11 step 5 -> three attention rows in libr4d-exp
        require causal dynamic prefill and decode with and without gated output
        outside decode limits -> require a supported wider path or explicit refusal
        preserve declared draft cache, including Qwen4 DFlash int8
    if model == NemoChonk:
        TP1 or owned TP3 (0/0/16) -> R9700 H256 page16, one KV head
        verify packed writer, sparse prefill, decode, partial pages and block verify
        keep MTP BF16, require NCK25 K then M then Q
        future TP2 -> require separate eight-head XTX proof before enabling
    if model == Qwen27B:
        keep existing packed rows, BF16 control and current quality gate
    check actual device selection for every declared operation, including draft
    reject CPU fallback and a row built for a different card
```

For Qwen4 R9700 after the move, assert a useful missing-row error in the shipped bundle for packed H256 GQA8 page 4, successful i8 selection and complete experimental selection. For both XTX models compare identical inputs to reference, require wrong-offset and wrong-scale controls to fail, and run stock, packed, packed, stock on the same build. Trace each rank independently. A helper-only card has no trunk attention obligation.

```text
# step 2a, qwen4exp_fp8, one test used by probe and declare
packed_geometry(head_dim, gqa) = head_dim == 256 and gqa in {6, 8, 12}

# step 2b, rad_arch.h, drafter_kv_group
if native_e4m3:                                   dtype = E4M3     # 27B, unchanged
elif trunk is i4r, i6r or fp8, or has a kv_layout: dtype = int8     # the kv_layout case is new
else:                                             dtype = trunk dtype
# museglimmer's private copy of the build context for its drafter can then go

# step 2c, r4d_attn_paged_gqa8.hip
#if page == 4 and gqa in {6, 8, 12}:  instantiate the packed entries
# rows: head_dim 256, gqa 8, block_size 4, q bf16, kv bf16_i8
#   prefill                 causal, window 0, dynamic splits
#   decode                  q_len <= 8
#   decode + rotated gate   q_len <= 8, group 128, sigmoid

# step 3, libr3d-exp
kv_store_rows:       two page-4 rows (plain, fused), same launchers as page 16
attn_gqa8_bs4_rows:  the three rows of 2c over the unit already built
new gqa-12 page-4 unit, wrapped like the gqa-8 one: prefill, decode, gated decode
```

```text
# step 3, Flash-Next on two XTX: the native 16/8 layout in upstream's XTX templates
B16I8 = new option bit; only with bf16 query, head 256, page 4
ROWB  = 2*H + H + 2*(H/32)              # 784 at H = 256
K     = bf16 path (as KVP = 1), offset 0, no scale
VOFF  = 2*H                             # int8 codes, staged as the int8 cache does
VSOFF = 3*H                             # one f16 scale for each 32 dims: scale(d) = s[d / 32]
fetchV: two code words a key and the group's scale; widen (code * scale) as for int8
static_assert the other layout bits are off; other instantiations unchanged

rows (libr3d-exp), base = window 0, head_dim 256, gqa 12, block_size 4, q_dtype bf16, kv_dtype bf16_i8
  attn_prefill_h256_gqa12_b16i8_bc     base + causal == 1; same split capability as the int8 row
  attn_decode_h256_gqa12_b16i8_bc      base + causal >= 0, q_len <= 5; chained like the int8 row
  attn_decode_gq_h256_gqa12_b16i8_bc   the decode limits + group == 128, act sigmoid; fusion hook
priorities, tunables and shape hooks: copy from upstream's int8 rows of the same geometry
```

## Files

- engines/radiance/patches/rad0056_b16i8_kv (steps 2a to 2c), rad0120_glm03_kvfirst or the owning Glimmer patch if the private drafter context is removed
- engines/radiance/components/libr3d-exp: kv_store_rows.cpp, attn_gqa8_bs4_rows.cpp, a gqa 12 page-4 row file, CMakeLists.txt, registry.cpp
- engines/radiance/components/libr4d-bc (Glimmer R9700 rank, under GLM09)
- engines/radiance/configs: the 8/8 layouts in the table
- tools/tests/release and tools/tests/patch: the row-table and declaration tests beside each change
- docs/reference/engines/radiance/KERNEL_LIBRARIES.md, model pages after a config moves

## Validation

Smallest disproving tests first, before any card time:

1. Declare the layout with 16/8 and no card. Every attention and store step on every rank must name a GPU row built for that rank's card. A row in the listing is not enough: check that the library holds code for the card (libr3d-exp and libr3d-bc target XTX, libr4d-exp and libr4d-bc target R9700).
2. Declaration tests: Qwen4 at gqa 8 is accepted, another gqa is still refused, and its drafter cache is int8.
3. Unit harness for each new row on its card: packed prefill and decode against a double-precision reference, at the level of the int8 row in the same run (relative error about 2e-3 for the Glimmer rows); store read back with keys exact and values within half a code. Include several sequences, partly filled pages and page reuse: NCK04's reader failed on partly filled groups.
4. One start of each changed layout, the engine's own list of issued rows, and a short coherent reply.

Then the acceptance measurements.

Flash-Next on two XTX, in this order:

1. Declare the layout without a card. Before: 52 missing bands. After: 0 on both ranks, and every attention and store band names one of the five rows. The graph of every other layout is unchanged.
2. `kernel_code_compare`: no existing kernel of libr3d-bc changed.
3. One XTX, unit harness: int8 and 16/8 on the same queries with keys and values that both formats hold exactly. Error against a double-precision reference no larger than int8's. Query lengths 1, 4, 5 and 2,048; two sequences, partly filled last pages, reversed page order, selected blocks (the sparse path) as well as full ones. Then random values against the 16/8 cache's own reference.
4. Mutation checks: a wrong value scale group and a wrong key offset must each fail the test.
5. Kernel time against int8 at 8K, 64K and 256K tokens, cold caches. 16/8 reads 1.52 times the bytes; anything slower than that is explained before the merge. No spills.
6. One start: the engine's list of issued rows names all five, a correct short reply, then the speed and cache figures against 8/8.



Correction to step 5 of the Flash-Next list, 2026-12-25: "No spills" does not apply to the prefill row. Avoiding 79 spilled registers made it 1.38 to 1.45 times slower than int8. With them it takes 1.00 to 1.02 times int8's time, and the int8 row itself spills 78. Judge that row by time and output.

## Effort & Risk

Step 1 is measurement only. Step 2 is one small patch change with three rows. Step 3 is rows and one more compile unit. GLM09 is the largest part, because of the window kernel on the R9700.

Risks: the R9700 layouts of Flash-Next and Qwen4 may not have the memory for 16/8 at their current sessions; Qwen4 prefill may lose the paired launch; the packed XTX forms may be slow until their native form is enabled, as Glimmer's prefill was (20.3 against 9.8 ms).

## Standards

- docs/reference/patches/PATCH_AUTHORING.md
- docs/reference/engines/radiance/KERNEL_LIBRARIES.md: our rows in our libraries, upstream source included and not copied
- No CPU fallback and no silent change of format (rad0134, rad0048)
- No model names or model-specific constants outside the model plugins; formats are chosen in the config

## Acceptance Criteria

**Available**, per layout: the config with `bf16_i8` starts, every rank's attention and store steps run on GPU rows, and the unit harness passes for each new row. This closes when it holds for every Flash-Next, Qwen4 and Glimmer layout in the table, or the layout has a recorded refusal for memory with the session count that does fit. NemoChonk closes on NCK25's result.

**Default**, per layout, all of these against the same build and settings with only the format changed, order A B B A:

| Measure | Reference | Pass |
|---|---|---|
| Quality, 27B and Glimmer | KLD against a bf16 cache, long corpus | 16/8 no further from bf16 than the current format; the 27B gate file also passes. Both met already on the layouts that ship 16/8 |
| Quality, Flash-Next and Qwen4 | KLD against bf16 with the recorded expert route replayed (rad0044) | the 95% interval of (16/8 minus 8/8) is not above zero |
| Retrieval | needles at 48K and 100K | no more misses than the current format |
| Speed | current format: decode at 1, 4 and 8 clients where admitted, plus the configured maximum if different; cold prefill at 2K, 8K and 32K; one long-context decode | within the repeat range or better |
| Capacity | sessions and total cache tokens now | stated beside the result; a cut in sessions needs the owner's decision |

Plain KLD cannot rank formats on Flash-Next, because any change in arithmetic changes some expert choices; Qwen4 also routes experts, so it uses the replay too. Score both formats against BF16 with drafting off and identical text and routes. Restore identical drafting for throughput. Test cold and resumed requests. Do not count queued requests as simultaneous decode. Any decode loss beyond control spread at any measured load keeps i8 as the default on an i8 layout. Report packed as an option only if otherwise qualified.

A layout moves only when it passes. One that fails keeps its format, with the figures and reason in this item. A gain in quality with a loss of speed or sessions goes to the owner as a choice.

## Notes

2026-12-23 (AEDT), created at the owner's request. Existing evidence:
- 27B: 16/8 became the standard on the owner's decision (docs/evidence/2026-11-29-kv-bf16i8-standard); quality of the shipped step in docs/evidence/2026-11-30-vtp59-bf16i8-quality.
- Glimmer TP2: mean KLD 0.002629 for 16/8 and 0.002905 for 8/8 (docs/evidence/2026-12-22-glimmer-kv-kld).
- Flash-Next: replayed-route KLD 0.0074 for 16/8, no different from arithmetic noise, on two XTX in November (docs/evidence/2026-11-16-vtp44-generic-kv-layouts/FLASHNEXT-REPLAY.md). 8/8 was not in that run. The XTX rows it used came from a library we no longer ship.
- NemoChonk: 16/8 against bf16 gave mean KLD 0.0059 and 0.0065 against a proposed bar of 0.003, with no measured gain in speed (NCK04). The bar itself was never confirmed by the owner. Corrected 2026-12-24: the shipped layout misses that bar with a BF16 cache too, so these figures do not count against 16/8 (docs/evidence/2026-12-24-nck25-kv-quality).

Links: RUM66 step 3 (Flash-Next measurement), GLM09 (Glimmer), RSC45 (flashnext-r9700 start), NCK04, ENG06.

Step 2 on 2.12.0 passed 33 host tests and both arch_test and museglimmer_test. The GQA8 page-4 declaration checks packed trunk and INT8 draft groups. Three R9700 rows use the existing H256 unit, with up to eight query positions for decode. The GPU comparison and start still need the RUM69 build. No defaults changed.

RSC46 step 2. The R9700 packed store preserved every key and kept all values within half a code. The three packed attention rows and the INT8 controls stayed below 0.002 relative L2 against a double reference on 24 cases. On provisional 2.12.1 both formats started with adaptive drafting and answered a greedy request. The same 11.32 GiB held 710892 tokens with packed keys or 1058552 with INT8. Four slots remain configured. No default change. See docs/evidence/2026-12-23-rsc46-r9700.

2026-12-24 (AEDT): step 3 designed for Flash-Next after the refused start. Branch node/rsc46-xtx (two commits, never opened as a PR) holds the two store rows and the evidence for them.

2026-12-26, card run of #3798 on two XTX: the five `libr3d-exp` rows are correct (references, store, mutants, known
answers) and serving is slower than 8/8 (cold 39.7K prompt +9 %, 8 clients +3 %), so it does not ship; numbers to the
owner. Replayed-route KLD not run. Record: `docs/evidence/2026-12-26-rsc46-exp-card/README.md`.

2026-12-26, arm U measured (three starts, two of production; known answers right, same operations as production except the two rows).

| | production | arm U |
|---|---|---|
| cold 32K, first token | 9.96, 9.96 s | 9.32, 9.29, 9.30 s |
| 1 client, ms a step | 10.52, 10.52 | 10.50, 10.52, 10.51 |
| 4 clients | 14.66, 14.66 | 15.24, 15.20, 15.06 |
| 8 clients | 22.81, 22.40 | 22.53, 21.98, 22.52 |

The mean step looks 3 % worse at four clients, but the arms write different texts, and production had more steps in which a client had already finished. The median gap between a client's updates compares steps with all four clients active (16 rows). Over all six rounds of each arm: production 15.40 ms, arm U 15.64 ms, **+1.5 %**. One client 10.54 against 10.54 ms, eight 23.70 against 23.62. The second start of arm U ran beside a test job and is left out.

**Result: open.** First tokens are 6 to 8 % sooner, also with seven other clients, but the four-client step is over the 1 % limit. Six rounds of different texts are few, so it is measured again: ten four-client rounds with ten prompts in every start of the next window, production starts included, judged on the same median. The PR that takes the two int8 rows out of libr3d-bc is prepared as a draft and waits for this. If the step stays above 1 %, the trade goes to the owner.

**Second window, U A A U, 26 rounds an arm: over the limit, cause unknown.** Median gap at four clients 15.33 ms in production, 15.65 ms in arm U, **+2.1 %**; one client +0.2 %, eight +0.3 %. First tokens again about 6 % sooner. The rows do not explain it:

- The gated row was timed alone on one XTX at 4 to 2,048 one-query sequences (512 and 2,048 tokens). Upstream's is faster at every size: 0.53 to 0.71 of our time below 32 sequences, 0.09 at 32, 0.76 and 0.84 at 2,048.
- The prefill row takes 9 or more queries a sequence; a four-client decode step has at most 4.
- In the ten-prompt series tokens a second are the same (-0.3 %, standard error 0.9), and the gap changes by -1.8 to +5.6 % depending on the prompt.

A round is only about 100 steps and the arms write different texts, so the text may be the cause. That is not shown. Deciding check, limits set before the run: four clients, 2,048 output tokens each, eight prompts, order A U U A. Arm U passes if the median gap is at most 1 % longer and tokens a second are not more than 1 % lower. If it fails, the removal PR is closed, unless the owner accepts the slower step for the sooner first tokens.

**Result, 2026-12-26: arm U passes, the rows are removed (#3828).** Four clean starts, order U A A U, eight prompts each. Two earlier starts ran beside a CPU job; they were repeated and are not counted (they agree).

| four clients, 2,048 tokens | production | arm U | |
|---|---|---|---|
| median gap | 13.88, 13.89 ms | 13.66, 13.65 ms | -1.6 %, shorter for all eight prompts |
| tokens a second | 1,051, 1,053 | 1,081, 1,043 | +0.9 % |

No faults. The +2.1 % of the 256-token rounds did not hold over longer replies. For later step comparisons use replies of 2,048 tokens.

**The 16/8 verdict of arm C is open again (owner's doubt).** Arm C gave both arms the same number of tokens, so 16/8 held 8.76 GiB of experts a card against 11.54, and the cause of its loss was never isolated. Two starts decide, limits set before the run: Q, 16/8 with production's 11.54 GiB of experts; P, 8/8 with 8.76 GiB. If Q answers a cold 32K prompt as the eighth client in at most 11.0 s with decode steps of at most 35 ms meanwhile, and P is as slow as arm C (12.6 s, 52 ms), memory was the cause. If Q stays slow, the fault is in the 16/8 rows. Flash-Next is repeated with equal expert memory as well (#3798, on hold).

**Q and P, 2026-12-26: neither is slow, so arm C's "no" is withdrawn.** (Overtaken the same day by the repeats below.)

| start | experts a card | cold 32K as eighth | step meanwhile |
|---|---|---|---|
| production, 8/8 (four starts) | 11.54 GiB | 10.69 to 10.95 s | 28.1 to 32.6 ms |
| arm C, 16/8 | 8.76 GiB | 12.59 s | 52.5 ms |
| Q, 16/8 | 11.50 GiB | 10.97 s | 29.2 ms |
| P, 8/8 | 8.78 GiB | 10.88 s | 28.5 ms |

- Q meets its limits: no sign of a fault in the 16/8 rows. P is not slow: fewer experts are not the cause either. Arm C's 12.59 s is one reading that nothing reproduces yet.
- The median gap of 16/8 equals 8/8 at one, four and eight clients (10.52, 15.4, 23.7 ms). The loss of 5 % at eight clients was fewer accepted drafts in three rounds of 256 tokens, not speed.
- Known answers 5 of 5 in every request of both starts.

Next: arm C's start twice more, with three eighth-client readings each. 16/8 is as fast as 8/8 if their median is at most 11.0 s and the four-client gap over 2,048-token replies is at most 1 % above arm U. Then quality (KL at 4 x 262,144) decides, since better quality is the only purpose of 16/8.

**Result, 2026-12-26: 16/8 is slower on Qwen4 when eight long conversations run; the section above on Q and P is corrected.**

| start | experts a card | cold 32K as eighth, three trials | median |
|---|---|---|---|
| 8/8 (arm U, two starts) | 11.5 GiB | 10.15 10.28 10.08; 10.14 10.30 10.42 s | 10.21 s |
| 16/8, 718,868 tokens (Q repeated) | 11.50 GiB | 11.03 11.82 11.59 s | 11.59 s, +13.5 % (limit 3 %) |
| 16/8, 1,048,652 tokens (arm C repeated twice) | 8.76 GiB | 11.98 12.80 13.17; 12.15 12.79 13.13 s | 12.80 s, +25 % |

- Arm C's slow reading is reproduced, and Q's single fast reading was its best case. P was a poor control: the cache no live request holds is lent to the experts, so 8/8 with a large cache is not short of memory.
- Where 16/8 is not slower: median gap at four clients over 2,048-token replies 13.67 to 13.68 ms against 13.66; a cold 32K prompt alone 9.30 and 9.34 s against 9.29 to 9.34 s. The attention and store rows run in those cases too, so slow rows are not the cause. Known answers 5 of 5.
- Most likely cause: an entry takes 33.12 KiB against 22.66, so eight long conversations leave less card memory for experts and more of them are copied from host memory. Q repeated copied 608 GiB to a card against 495 to 499 in the 8/8 starts of the same session, and 30 % more experts were promoted. The experts on the card at the time of the prompt are not recorded, so this is not proven directly.
- 16/8 therefore fails the speed condition for the default on this layout. A smaller cache does not avoid it. The remaining question is quality: KLD with the expert route replayed (point 4 of C), as the last Qwen4 step. The owner then gets one choice: better quality with a slower long prompt under full load, or 8/8 as now.

**Arm W, 2026-12-26: libr3d's gated-residual read passes (GLM11 C1, #3835).** Order W U U W against arm U: median gap 13.60 and 13.58 ms against 13.68 and 13.66 (-0.6 %), cold 128 tokens -0.7 %, cold 32K 8.60 against 9.32 s, eighth client median 9.93 against 10.21 s, no faults.

**Quality result, 2026-12-26: 16/8 is closer to BF16 than 8/8, by very little.** One build (#3821 with rad0044), one sequence, expert route recorded once and replayed in every arm, 11 documents (three of 36,795 to 40,025 positions), 138,624 positions, no faults. Self checks 1.8e-7 and 7.7e-7.

| arm against BF16 | mean KLD | p99 | same first choice |
|---|---|---|---|
| BF16 with another prompt chunk (arithmetic noise) | 0.001082 | 0.00645 | 98.20 % |
| 16/8 | 0.001174 | 0.00686 | 98.17 % |
| 8/8 | 0.001226 | 0.00723 | 98.12 % |

- 16/8 minus 8/8: -0.000053, 95 % interval -0.000061 to -0.000038, closer in 9 of 11 documents. Point 4 passes.
- The difference is a twentieth of the arithmetic noise. The cost is a 13.5 to 25 % slower cold 32K prompt beside seven long conversations and 46 % more memory an entry.
- **Owner's decision, 2026-12-26: merge the rows for general use; production stays 8/8.** The three GQA8 attention rows and the two packed stores they need move from libr3d-exp to libr3d-bc (#3821), so `kv-cache-dtype: bf16_i8` works for Qwen4 on a normal build. No layout and no default changes.
- Before the merge: the five production layouts select the same kernels as before; the rows exist in one library only; one Qwen4 start with 16/8 on a normal build issues all five rows, answers the known questions and has no fault; one production start is unchanged.

2026-12-26, closing. Glimmer on three cards is GLM15's, NemoChonk NCK25's. With #3821 merged, 16/8 is available on every Flash-Next, Qwen4 and two-card Glimmer layout, and this item closes.

**Closed, 2026-12-26 (#3821).** The four checks: the five production layouts cannot select a new row, and no existing kernel changed; one Qwen4 start with 16/8 on a normal build issued all five rows, keys 5 of 5 in 8 requests (up to 200,000 tokens, four at once), no fault; one production start planned the same rows as before, 13.57 ms a step against 13.58 to 13.68; two code reviews. Not covered here: three-card Glimmer (GLM15) and NemoChonk (NCK25). Production formats are unchanged.

2026-12-27: the unit checks of the first Qwen4 rows on two XTX are in [this record](../../../evidence/2026-12-23-rsc46-xtx/README.md). The rows were built again for step 3.

## Change Log

- 2026-12-23T03:21:43.232620+00:00 (created-by): Created by agent
- 2026-12-23T03:22:46.025067+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-23T04:56:08.964285+00:00 (state-transition): State: pending → in_progress
- 2026-12-23T04:56:40.396993+00:00 (updated-by): Updated: section:notes
- 2026-12-23T06:01:23.308575+00:00 (updated-by): Updated: section:notes
- 2026-12-24T12:19:16.044743+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-24T21:12:39.470983+00:00 (updated-by): Updated: section:validation
- 2026-12-25T11:09:24.870595+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:acceptance_criteria
- 2026-12-25T11:10:07.273927+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T11:12:06.373637+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-25T22:10:00.071917+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-25T22:39:54.452984+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T22:39:54.541996+00:00 (updated-by): Updated: section:steps
- 2026-12-25T23:03:34.227034+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T23:14:21.349913+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T23:57:33.094948+00:00 (updated-by): Updated: section:notes
- 2026-12-26T11:30:48.647362+00:00 (state-transition): State: in_progress → completed
