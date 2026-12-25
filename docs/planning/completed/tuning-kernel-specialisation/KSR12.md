---
id: KSR12
order: 0
plan: tuning-kernel-specialisation
state: completed
created-at: '2026-12-24T01:46:02.112366+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P2
---

# Qwen4 IQ4R experts on the RX 6900 XT helper: use upstream's kernel first

## Description

A Qwen4 IQ4R layout with the RX 6900 XT as expert helper does not start: `expert (0,0): incompatible or unsupported pair/format iqr on gfx1030`. The owner wants experts tried on this card, and a missing capability gets built.

**Most of it exists already.** Upstream added an RX 6900 XT kernel for these experts in 2.12.0, `r2d_moe_gemm_q_iqr`. It is in the `libr2d.so` we ship, and the helper already loads that library. By its source it takes our experts: 4-bit codes, 16-bit trellis, 256 experts, trellis runs of 128 and 256 rows, activation groups of 128. What refuses is our list of formats for the card in `archs.yaml`, written before that kernel existed. No test has run the kernel in our helper yet.

**IQ8R is not missing.** `moe_gemm_i8a8_bc` in libr2d-bc serves it, and `archs.yaml` lists it. The Qwen4 IQ8R layouts on the two XTX can try the RX 6900 XT now.

**Speed is the real doubt.** On `qwen4-r9700-iq4r` at 1,048,576 tokens, the experts that do not fit were held in host memory or on one RX 7900 XTX (2,048 MiB):

| Overflow experts in | Step, 1 client | Tokens a second, 8 clients | Time to first token, 32K prompt |
|---|---:|---:|---:|
| Host memory (2 runs) | 10.84 and 10.99 ms | 862 and 839 | 369 and 363 ms |
| RX 7900 XTX helper (2 runs) | 18.73 and 18.64 ms | 546 and 517 | 645 and 645 ms |

The helper adds 7.8 ms a step, about 0.19 ms for each of 40 layers. The RX 6900 XT is a slower card on a narrower link, so expect it to be slower than the XTX. This item therefore enables and measures first. It writes a faster kernel only if the figures show that kernel time is what matters.

## Steps

Proposed owner: bigcherry-2, who owns libr2d-exp (KSR11 step 4). The card comparison is for bigcherry-4, who has the scripts and the other arms. Review: bigcherry-3.

1. **Host check.** Extend the two helper IQR tests to the RX 6900 XT library list. No card. S.
2. **Kernel check on the card.** Run the existing worker test on real experts. One short `gpu3` lease. S.
3. **Compare the arms.** Host memory against the RX 6900 XT helper, with a test copy of `archs.yaml`. S.
4. **Merge the format entry** with the tests and the evidence, if steps 1 and 2 pass. It merges even if step 3 is slow: it makes the layout possible, and no layout uses it by itself. S.
5. **Decide on a fix** from step 3's trace. The kernel time comes from empty workgroups, so a fix is a smaller launch grid, not a new decode (see "Why the RX 6900 XT helper is slow"). S.

## Detailed Solution & Technical Design

### Why the refusal happens

Before the start, the launcher asks whether the helper's card runs the container's expert format. The answer comes from the `formats` list in `archs.yaml`, not from the libraries. For gfx1030 the list is `w4nl64, iq8r, mxfp4_up`.

With `iqr` in the list, the helper chooses a kernel: it goes through libr2d-bc, then libr2d, and takes the first row for `moe_gemm_q` whose layout hook accepts the expert. One row must serve both shapes.

| Row | Library | On an IQR expert |
|---|---|---|
| `moe_gemm_i8a8_bc` | libr2d-bc | Must refuse: it reads plain int8 with two planes |
| `r2d_moe_gemm_q_i8` | libr2d | Refused: no layout hook |
| `r2d_moe_gemm_q_iqr` | libr2d | Should accept both shapes |

The layout code is the file that libr4d and libr3d use too, so an expert has the same bytes on all three cards: 1,049,088 + 4,352 for gate and up, 524,800 + 8,448 for down.

### Step 1, host check

- `native_helper_iqr_select_test`: add gfx1030 with libr2d-bc and libr2d. Expect `r2d_moe_gemm_q_iqr` for gate/up and for down, and `moe_gemm_i8a8_bc` for an IQ8R expert as today.
- `native_helper_iqr_declare_test`: add the same list. All other operations of the helper program must resolve too, not only this one.
- Test with the real five planes that `moe_gemm_i8a8_bc` refuses the expert. If it accepts, it would be chosen first and give wrong output: fix its hook before anything else.
- Compare the relaid bytes of one gate/up and one down expert with the libr3d-bc result. They must be equal.

If upstream's row refuses the down shape, the own row of step 5 is needed for capability and not only for speed. Report that before writing it.

### Step 2, card check

`r3_native_iqr_worker_test` takes the library list as an argument, so it needs no change of `archs.yaml`. It loads real experts through the helper's own loader and compares with a host decode. Use the experts of the earlier check (0/0, 12/100, 39/255), 1, 2, 3, 17, 64 and 300 rows, both shapes. Bound the run in time: a hung kernel on one card can stop runs on the others.

The bound of that test catches a wrong expert or scale, but not one wrong weight. So also compare with the RX 7900 XTX output on the same inputs. Do not expect equal bytes: `libr2d` adds the 128-wide blocks in order, while the RX 7900 XTX row adds per-wave partial sums, so the last bit can differ ([evidence](../../../evidence/2026-12-24-ksr12-gfx1030-iqr/README.md)). A difference above one bf16 step needs an explanation before going on.

Measure the kernel time at 1, 8, 64 and 512 rows, with other weights read in between, so that they are not in the card's cache.

### Step 3, the comparison

Same build, settings and prompts as the table above, on `qwen4-r9700-iq4r` at 1,048,576 tokens. The helper holds only the overflow, least used experts first. Order: host memory, helper, helper, host memory.

The test uses a complete copy of the runtime with its own `archs.yaml` (KSR11's test home). The installed release is not edited.

Report for each arm: step time at 1 client, tokens a second at 8, time to first token at 32K, and experts still in host memory. From one traced run of the helper arm: helper calls a step, kernel time a call, and the engine's wait a call.

### Step 5, is an own kernel worth writing?

Take the traced step and set the kernel time to zero. What remains is the hand-over: publish, transfer and wait.

- **Still slower than host memory:** stop. No kernel can fix it. Close the item with the figures.
- **Faster than host memory with a kernel at most twice as fast as upstream's:** write it.
- **In between:** stop, and keep the figure in case the hand-over becomes cheaper.

The XTX result makes the first case likely, because that hand-over is over a faster link.

If it is written: upstream's kernel lets each lane group read a whole block of 16 weight rows but use one, so the same data is read 16 times from the cache. An own row decodes the block once for each wave, serves its 16 output columns and adds the lanes up at the end. It uses the card's native `v_dot4_i32_i8` in 32-lane waves. It goes into libr2d-exp with an entry in `rows.toml`, takes the same stored form as upstream's row, and must give the same bytes. It may not use the imitation headers. KSR11's promotion checks apply.

### Why the RX 6900 XT helper is slow (step 3)

Same layout and size as the table above, 2026-12-24, one build. "Prequeue" means helper prequeue and combine are both on.

| Overflow experts in | Step, 1 client | Tokens a second, 8 clients | Time to first token, 32K prompt |
|---|---:|---:|---:|
| Host memory (2 runs) | 11.42 and 11.35 ms | 881 and 868 | 365 and 370 ms |
| RX 7900 XTX helper, prequeue (2 runs) | about 14 ms | 655 and 652 | 522 and 521 ms |
| RX 6900 XT helper, prequeue (2 runs) | about 180 ms | 86 and 85 | 2,088 and 2,088 ms |
| RX 6900 XT helper, no prequeue (1 run) | about 189 ms | 89 | 1,989 ms |

**The cause is the kernel's launch grid, not the arithmetic or the hand-over.** `r2d_moe_gemm_q_iqr` starts this many workgroups:

```
(ceil(rows * top_k / segment) + n_expert + 1) * ceil(N / 32)
```

`n_expert` is 256, because the kernel allows for one part-filled segment in every expert. A request with one row therefore starts 8,480 groups for gate and up, and 16,960 for down. Almost all of them find no work, but each first walks the list of up to 256 experts to learn that (`moe_tile_of`).

The kernel times of step 2 follow the group count and nothing else. For 1 to 17 rows, in both shapes, every case is 138 to 146 ns a group. Down has half the weights of gate and up, twice the groups, and takes twice as long.

This accounts for the whole loss: at 8 rows the two launches take 4.3 ms, and 40 layers make 171 ms. The step grew by about 168 ms. Prequeue changes little for the same reason.

**A fix, with the same output bytes:**

1. Bound the grid by the runs that can exist: `min(n_expert, rows * top_k)` in place of `n_expert`, and exactly `rows * top_k` when the segment is one row.
2. Leave at once when the group index is at or above the number of rows. A segment holds at least one row, so there is no work.
3. With a segment of one row, find the expert by binary search in the offsets: 8 reads in place of up to 256.

At 8 rows, point 1 alone takes 30,816 groups down to 6,144. At today's cost a group that is about 0.9 ms a layer, or 35 ms a step: far better, and still three times host memory. Points 2 and 3 make a group cheaper; by how much is not known without a run.

**Do not write the kernel described in step 5 for this.** It makes the decode cheaper, and the decode is not what costs time here. Whether the fix above is worth making for Qwen4 depends on the trace: the RX 7900 XTX helper is also slower than host memory, with a kernel that takes about 0.1 ms. No other layout uses this row: Flash-Next and IQ8R experts take rows of `libr2d-bc`.

**The slow start is a separate matter.** Preparing the 1.9 GB of experts takes about 55 s on this helper and 1 s on the RX 7900 XTX. Upstream builds the layout code of `libr2d` without the vector and threaded path. The same code with that path is already compiled into `libr2d-bc`, so an own row can use it.

### What this does not do

- No change to IQ8R. A Qwen4 IQ8R layout with this card needs no work here.
- No layout is added or changed. Production layouts change on the owner's order.

## Code Samples & Guidance

```text
# archs.yaml, step 4
gfx1030: formats: [w4nl64, iq8r, iqr, mxfp4_up]

# step 1, added to native_helper_iqr_select_test
run(dir, "gfx1030", [libr2d-bc.so, libr2d.so], iqr_row = "r2d_moe_gemm_q_iqr", iq8r_row = "moe_gemm_i8a8_bc")
for shape in (gate_up, down):
    hook(moe_gemm_i8a8_bc, real five planes) must refuse
    relayout(r2d_moe_gemm_q_iqr) == relayout(moe_gemm_iqr_bc)      # same bytes

# step 2, under a gpu3 lease with a time limit
r3_native_iqr_worker_test HOME libr2d-bc.so,libr2d.so MODEL.rad --layer L --expert E

# step 5, from the traced helper arm
floor = step_time - calls_per_step * kernel_time_on_the_critical_path
if floor >= host_memory_step: stop
if floor + 0.5 * calls_per_step * kernel_time_on_the_critical_path < host_memory_step: write the kernel
else: stop, keep the figures

# own kernel, one wave of 32 lanes, only if step 5 says so
for each 128-wide block of the expert:
    decode the unit of 16 weight rows once, 4 columns a lane      # state -> value is arithmetic, no table
    for each activation row of the segment:
        for each of the 16 weight rows: sum[row] += dot4(weight, activation)     # exact integers
    add the lanes up, then acc[row] = fma(sum[row], block_factor * activation_scale, acc[row])
output = bf16(acc[row] * row_scale[row])                          # same order of rounding as upstream
```

```text
# the grid fix, as built: moe_gemm_iqr_bounded_bc in libr2d-exp (moe_iqr_bounded.hip)
# upstream's kernel unit is included unchanged; moe_tile_of is replaced, the launcher is our own
T = rows * top_k; MT = upstream's segment height (1 while T <= n_expert)
grid.x = T                                        if MT == 1     # each row is one tile
       = ceil(T / MT) + min(n_expert, T) + 1      otherwise      # one part-filled segment per non-empty run, tail
tile_of(j):
    if MT != 1: return upstream_walk(j)                          # unchanged, no added scalar spills
    lo = clamp(off[0], 0, T); if j >= T - lo: return none        # point 2
    i = lo + j; e = first e with off[e + 1] > i (binary search)  # point 3
    return (e or tail, first row i, end min(off[e + 1], T))
# layout hooks: libr4d's vector and threaded ones (same bytes), refused outside r2d_iqr::moe_built
```

## Files

- engines/radiance/archs.yaml
- engines/radiance/components/moe-remote/native_helper_iqr_select_test.cpp, native_helper_iqr_declare_test.cpp, CMakeLists.txt
- engines/radiance/components/moe-remote/native_iqr_worker_test.cpp (used as it is; the comparison with the XTX output is an addition)
- engines/radiance/components/libr2d (upstream's library, built unchanged)
- engines/radiance/components/libr2d-exp (step 5 only)
- docs/evidence: kernel check and arm comparison

- engines/radiance/components/libr2d-exp/moe_iqr_bounded.hip, moe_iqr_bounded.h, moe_iqr_bounded_layout.cpp, registry.cpp, rows.toml, row_answers.json, CMakeLists.txt, component.toml
- tools/tests/release/test_kernel_library_boundaries.py (libr2d-exp may include libr2d by path, as libr2d-bc)

## Validation

Smallest disproving test: the host selection test of step 1. If upstream's row does not accept both real expert shapes, the plan's main assumption is wrong and an own row is needed.

Then the card check with real experts, equal output to the RX 7900 XTX or an explained difference, and the four-run comparison. The helper's kernel trace must show `r2d_moe_gemm_q_iqr` running.

## Effort & Risk

Steps 1 to 4 are small: no new kernel. Step 5 is a normal kernel task and will probably not be needed.

Risks:
- Upstream has no engine use of this kernel with the down shape and a run of 256 rows that we know of. Step 2 covers it.
- The kernel is newer than our helper path. A failure on this card can stop work on the other cards, so the first run has a time limit and no other measurement beside it.
- The card has 16 GB, so it can hold part of the experts and never all of them.

## Standards

- KERNEL_LIBRARIES.md and KSR11: new kernels start in libr2d-exp
- Use upstream's row where it serves; no own copy of it
- No kernel change merges before a card run
- Formats and limits stay in archs.yaml; nothing in the helper names a card

## Acceptance Criteria

- A Qwen4 IQ4R layout with the RX 6900 XT as helper starts and serves.
- The kernel's output on real experts is checked against a host decode and against the RX 7900 XTX.
- The table above has a row for the RX 6900 XT.
- An own kernel is written or refused from the traced figures, and the reason is recorded.

## Notes

2026-12-24 (AEDT): created on the lead's request after the arms with the RX 6900 XT did not start. Facts were read from the sources of 2.12.1 and the shipped libr2d.so, which contains the row; nothing has been run on the card. RUM38's slice 5 planned to build libr4d's kernel for this card through the compatibility header. Upstream's own kernel replaces that plan.

Closed 25 December. Host selection and RX 6900 XT vs XTX and host reference checks are in docs/evidence/2026-12-24-ksr12-gfx1030-iqr. The gfx1030 format is enabled. The measured helper starts and grid diagnosis are in 2026-12-24-ksr12-step3-arms. Those arms held hot experts, so use RSC58 for placement decisions. The bounded experimental implementation and card and mapping checks landed in #3757 (2026-12-25-ksr12-bounded-grid). This closes the capability and kernel decision only. No promotion or served speedup is claimed.

Related Qwen4 TP2 IQ8R helper study closed into RSC48 (#3786). The same cold 34.8K text took 6.27 s at low cache use and 8.99 s under pressure. Each large step stages every expert without a slot. A prompt-only helper lacks a local decode path, 4,096 rows project 1.28 s saved, and equal-sized swaps save no staged bytes. RSC48 tests a smaller score table first at about 70% cache use, targeting 1.3 s saved. No helper card test is planned.

## Change Log

- 2026-12-24T01:46:02.112366+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T01:46:44.226797+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T19:19:39.601597+00:00 (updated-by): Updated: section:code_samples, section:files
- 2026-12-25T10:19:18.886993+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:24.022088+00:00 (state-transition): State: pending → completed
- 2026-12-25T10:22:33.335314+00:00 (updated-by): Updated: section:notes
