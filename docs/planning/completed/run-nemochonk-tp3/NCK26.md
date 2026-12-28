---
id: NCK26
order: 0
plan: run-nemochonk-tp3
state: superseded
created-at: '2026-12-23T19:56:30.165584+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P2
work: L
---

# NemoChonk on the XTX cards: find and fix the slow kernels it really runs

## Description

The owner asks whether more XTX kernels can gain as much as the expert prefill kernel of NCK24. A scan of the installed 2121.1.1 libraries found many XTX kernels that keep part of their registers in memory (register spills). This item covers the shipped NemoChonk layout only: find what it really runs, then fix in order of what a step gains.

Implementation: codex-nck13. Design and review: bigcherry-3. This item replaces step 3 of NCK23.

The kernel trace of 2026-12-23 (UTC) corrects the first reading, which followed the launch rules in the source and missed our own decode kernel:

- Register spills are not the problem. Only two XTX kernels that matter spill at all, by 11 and 7 registers, both for prompts.
- The largest item is our own expert kernel for decode, `nck_dot::dot_decode`. With eight clients it takes 13.8 of about 25 ms of kernel time a step on the slower XTX. It has no spills. It repeats work: weights are read and unpacked again for every row, and inputs are decoded again for every output.
- With one client the same kernel is worth about 1 ms a step.

## Steps

1. [x] Trace with kernel names: decode at 1 and 8 clients, cold 32K prompt. Joined with the scan.
2. [x] Candidate 1: `dot_decode` that shares the work between rows and outputs.
   1. [x] Replay recorded route lists on the scalar and grouped prompt kernels. The prompt kernel failed byte equality.
   2. [x] Reuse one input group across eight outputs in the up projection. Byte equality and ABBA recorded in #3645.
   3. [x] Paired down projection. Recorded and generated routes gave the scalar kernel's bytes on both weight tables.
   4. [x] Engine run, order A B B A: about 6 % less time a step at eight clients with draft depth three. On main as #3879.
3. [x] Candidate 2, `gemm_8a8_prefill_kernel<0,128>`. Stopped at the private XTX assembly check. Recomputing scale addresses reduced loop scratch loads from four to two and spills from 11 to four at 240 VGPRs and 64 loop matrix instructions. Two other specializations also changed instruction order. The zero-load and unchanged-kernel checks both failed. No device timing or production change.
4. [ ] Candidate 3: `moe_mx_pre_kernel`, the down projection for prompts.
5. [ ] Candidate 4: GDP scan for prompts.
6. [ ] After each merged fix: trace again and reorder.
7. [ ] **Assign experts to the cards by use, at load** (a feature the owner asked for; from RSC53 step 3). Today the engine splits experts by count. It gains an optional order: a heat file named by the layout, from which it hands out the same counts by use while loading, with the router rows and bias reordered together. The file comes from the usual heat recording. No file: exactly today's assignment. Deferred, no owner yet; it does not wait for steps 2 to 6.
   - Without a card: each expert has one card, the counts stay as stated, an unknown or incomplete file is refused, no file gives today's map.
   - On a card, one start: the assignment as planned and known answers right. Outputs equal those of a container reordered the same way.
8. [ ] **Two pieces of a prompt at once**, taken up again from [NCK24](../../completed/run-nemochonk-tp3/NCK24.md). It was parked on 24 December because the projected saving was under 10 %. The owner sets no minimum, so that reason is gone. With today's exchange the projections give 4.5 % at cold 32K with every slowdown measured and 6.5 to 11.6 % if the known delays are removed. Serial splitting was byte equal.
   - First, one short lease: NCK24's two probes, one timer a segment instead of one a kernel, and an exchange that only waits. They show the real slowdown of the R9700 and its cause. Owner codex-rum64-212, cards bigcherry-4, after step 5.
   - Then project again with the exchange in use. Build it if the projection shows a gain with the slowdown as measured. It is a large change to the model code, so the design comes to bigcherry-3 first.
9. [ ] Three-rank gather: write a card's own part to the output while sending it, instead of reading it again afterwards. The two-rank form does so already. A NemoChonk prompt step has 56 route gathers. First check without a card which gather kernel they use; if it is `rad_gpu_ar_gather_Nrank.h`, time both forms with equal bytes, in place included. At most about 1 µs a call by size. Owner codex-nck13, after RSC56 steps 12 and 13.

Dropped: retuning the split of the shipped layout (NCK23 step 5).

## Detailed Solution & Technical Design

### What the trace says

Kernels started as a chain overlap in this trace: a later one is stamped as running while it waits for an earlier one. Adding up durations therefore counts time twice, on the R9700 up to 25 ms in a 14 ms step. The table counts only the time each kernel adds after the one before it has ended.

A step waits at each exchange for the slowest card. "Halved saves" replays the trace with that kernel at half its time on both XTX, and keeps the slowest card of each stretch. It is an estimate of the kernel time saved, not a forecast for the engine: tracing slows the step, and exchange time is left as it was.

| Kernel on the XTX | Workload | Time | Halved saves | Spilled |
|---|---|---:|---:|---:|
| `dot_decode<768,8>`, experts up | 8 clients, ms a step | 7.38 | 3.9 | 0 |
| `dot_decode<4096,32>`, experts down | 8 clients | 6.40 | 3.4 | 0 |
| `gemm_i8_kpar_kernel<4,128,2>` | 8 clients | 2.13 | 1.0 | 0 |
| `gemm_i8_kpar_kernel<4,128,1>` | 1 client | 1.60 | 0.7 | 0 |
| `dot_decode<768,8>` | 1 client | 1.15 | 0.6 | 0 |
| `dot_decode<4096,32>` | 1 client | 1.10 | 0.6 | 0 |
| `r4d_gemm_w2a8_nt_kernel<1,1>`, draft head | 1 client | 0.60 | 0.3 | 0 |
| `moe_mxfp4_gate_wmma`, experts up (NCK24) | 32K prompt, ms in all | 994 | 550 | 0 |
| `gemm_8a8_prefill_kernel<0,128>` | 32K prompt | 1,038 | 528 | 11 |
| `moe_mx_pre_kernel`, experts down | 32K prompt | 638 | 340 | 0 |
| `r4d_gdp_scan_v32_16w_kernel<3>` | 32K prompt | 376 | 188 | 7 |

For scale, the traced step took 14.1 ms with one client and 37.6 ms with eight, and the 32K prompt 9.2 s. Without tracing the eight-client step takes about 21 ms. Both `dot_decode` kernels together at half their time save 7.3 ms of the traced eight-client step and 1.1 ms of the one-client step.

With eight clients an XTX sets the pace in nearly all of the time: at 320 routed rows, 592 and 523 us between two exchanges, against 185 us on the R9700.

In the 32K prompt the R9700 also spends 3.5 s in `aql_copy_link`. That is part of the exchange between the cards, possibly with waiting included. It belongs to NCK23, not here.

### Candidate 1: dot_decode

**What it does today.** One launch row is one routed row. Each block computes 32 (up) or 8 (down) outputs of that row. For each output it reads that output's weights, unpacks them, and decodes the row's input from FP8 again.

| | Up | Down |
|---|---:|---:|
| Inputs K, outputs N | 768, 4096 | 4096, 768 |
| Lanes for one output L | 8 | 32 |
| Median at 40 routed rows | 40.7 us | 38.2 us |
| Median at 320 routed rows | 290.8 us | 250.2 us |

**Why that costs too much.** Route lists recorded for NCK22, on one XTX (averages, layers together):

| Tokens in the step | Local rows | Different experts | Tiles of 4 rows |
|---:|---:|---:|---:|
| 1 | 3.3 | 3.3 | 3.3 |
| 4 | 12.9 | 9.3 | 9.3 |
| 16 | 51.6 | 28.8 | 30.3 |
| 32 | 104.0 | 39.9 | 48.1 |

- *Memory.* One expert has 1.67 MB of weights and scales in each projection. At 32 tokens, reading them once for each row is 174 MB, or 181 us at the card's 960 GB/s. Reading them once for each tile is 80 MB, or 84 us. Cached re-reads can cost less, so this is not proof that memory is the limit.
- *Arithmetic.* Decoding an input pair takes about ten instructions, the product itself one. That decoding is repeated for every output.

Both causes have the same remedy: a lane handles several outputs and several rows, so each input is decoded once for a group of outputs, and each weight is unpacked once for a group of rows.

**New form.**

| | |
|---|---|
| Block | 256 lanes, one expert, up to R = 4 of its rows |
| Lane | keeps its present place `lane` in the sum, but handles M outputs instead of one |
| Outer loop | the lane's groups of 32 inputs, in today's order |
| Decoded once a group | the inputs of all live rows, as FP16 pairs: 16 registers a row |
| Inner loop | M outputs: read 16 bytes of weights, unpack once, multiply with each row |
| Sums | M x R values in FP32 |

Start with M = 8. Registers for the down form: 64 for inputs, 32 for sums, 16 for weights, plus addresses and temporaries, about 140 of 256. With R = 8 it would be near 240 and likely to spill. At 32 tokens R = 8 needs only 42 tiles instead of 48, so it is not worth it.

**The result stays the same to the bit.** For one output and one row, the order of all FP32 operations is unchanged: the same 16 dot products in a group, the same `group * input scale * weight scale`, the same order of groups in a lane, the same pairwise sum over the lanes. Only independent sums are interleaved. Keep the operands of the dot product and the handling of scale codes 0 and 255 as they are. Do not switch to matrix instructions in this step, as they add in another order.

**Jobs.** Use the job list of the NCK24 kernel with 4 instead of 16: `first_job(e) = ((off[e] - off[0]) >> 2) + e`. The launch has `(rows + 3) / 4 + experts` jobs, and empty ones return before any load. Per job the block count is N / (256 / L * M): 16 for up, 12 for down. That is about 3,900 and 2,900 blocks at 320 routed rows, where today 41,000 and 31,000 are started, two thirds of them for rows of other cards.

A short tile must not pay for four rows. Compile the body for 1, 2 and 4 live rows and choose at the start of the block; 3 live rows use the form for 4 with the last one ignored. One live row is the usual case with one client.

**Unsorted or cut lists.** Today's kernel skips a row whose route is negative or whose token lies outside the input. Keep that test for each row in the tile, and write nothing for it.

**Up projection, last part.** Clamp, square, common scale of 32 outputs and FP8 rounding stay as they are, applied to each live row. The present code collects 32 outputs in shared memory. A block now holds 256 outputs for each of 4 rows, 4 KB. Reduce over groups of 32 as today. Mind the wait before each barrier (NCK13).

**First measurement, before writing the kernel.** In the lab cell, with recorded route lists at 1, 4, 8, 16, 32 and 64 tokens:

1. Today's kernel.
2. Today's kernel with 104 local rows spread over 104, 40, 13 and 1 experts. If the time falls with fewer experts, re-reading weights is a real cost. If it stays flat, the arithmetic is.
3. `moe_mxfp4_gate_wmma` at the same sizes, by lifting its lower limit in a lab build. It already shares weights between up to 16 rows. If it is faster from some row count on, that is a cheap comparison. Its sums differ in the last bits, so it would need the run with a step size control before it could ship ([rule](../../active/run-nemochonk-tp3/README.md#decision-and-evidence)).

**First result (2026-12-24, one XTX, 104 local of 320 rows, made-up inputs, median us).**

| Different experts | Up, today | Up, `moe_mxfp4_gate_wmma` | Down, today |
|---:|---:|---:|---:|
| 104 | 334 | 498 | 297 |
| 40 | 321 | 204 | 258 |
| 13 | 316 | 87 | 262 |
| 1 | 312 | 54 | 262 |

- Today's time hardly depends on the number of experts. So reading weights again is not the main cost, the arithmetic is. The first thing to test is several outputs a lane with one input decode (M), with one row. Rows sharing weights (R) comes second.
- Recorded routes have about 40 experts at this size. There the prompt kernel is a third faster already, but not equal to the bit (one byte in the 40 and 13 expert cases). It stays the comparison, not the solution. The new up form should be at least as fast as its 204 us.
- With 104 different experts, reading the weights once takes 181 us at 960 GB/s. Half of today's time is therefore out of reach in that case. The target applies to recorded routes.

**Target.** At most half of today's time at 240 to 320 routed rows, and not slower at 10 to 40. If the new form misses half but is faster everywhere, ship it and record the limit.

**Launch rule.** Unchanged: `nck_limits::small_routes`. After the kernel is in, measure 640 to 1,280 routed rows. If the new form also wins above 64 tokens, move the limit, together with the router and the launcher that share it.

### Candidate 2: gemm_8a8_prefill_kernel

**Step 3, XTX prompt GEMM.** Release 2130.3.0, libr3d-bc.so (SHA-256 starts 393ead8c), gfx1100 object 17. The loop at kernel offsets 0x794 through 0x22d4 reloads four 32-bit values from scratch per lane per iteration (offsets 8, 0, 4 and 12). Two feed LDS scale addresses. Two form the global scale pointer. The last load is followed immediately by vmcnt(0). Stores precede the loop. Seven more words return after it. These are repeated loads, without a measurement of their exposed cost. Both M128 and M64 use 240 VGPRs, spill 11 and reserve 48 bytes per lane. M128 uses 19,456 bytes LDS and eight wave32s per group. The register ceiling is six waves per SIMD (1,536 / 240 rounded down), three groups per WGP. Removing the loads alone need not raise occupancy.

**Where it runs.** The host graph supplies shapes only. Applying libr3d-bc/i8a8_rows.cpp and the tiled launcher to both XTX ranks gives the same table. Group 128 i8a8h uses gemm_i8a8_nt_m16_bc through M=64, then gemm_i8a8_tiled_bc. The latter takes M64 until ceil(M/128) × (N/128) reaches 96. The table gives the first M for the 128-row tile up to the layout limit of 2,048. Counts are declarations per rank, including draft weights separately where present. Verify device launches before timing.

| Weight | K → N | Trunk + draft | First M |
|---|---|---:|---:|
| gdp_in | 3072 → 7680 | 32 | 129 |
| ffn_up | 3072 → 6144 | 4 | 129 |
| gdp_out | 640 → 3072 | 32 | 385 |
| ffn_down | 6144 → 3072 | 4 | 385 |
| ffn_latent_out | 768 → 3072 | 28 + 1 | 385 |
| ffn_down_shexp | 1536 → 3072 | 28 + 1 | 385 |
| ffn_up_shexp | 3072 → 1536 | 28 + 1 | 897 |
| mtp.eh_proj | 6144 → 1024 | 0 + 1 | 1409 |
| ffn_latent_in | 3072 → 768 | 28 + 1 | 1921 |

Qwen4 TP2 also uses the group-128 unit, with other dimensions. Glimmer TP2 and the 27B trunk declare group 256. The 27B host declaration needed drafting off because libref cannot join the draft weights. Leave the draft path unclassified.

**First experiment.** Keep the original symbols and launch geometry. In a private gfx1100 unit, specialize only the 128-row, group-128 path. Keep the scale block base uniform, add a 32-bit clamped lane offset at the load and recompute the LDS scale offsets at use. Preserve the final-row clamp, scale prefetch distance, barriers and fold order. Compare the built loop with the release. Stop if the four loads remain or the change trades them for spills or lower occupancy. M64 already spills and doubles the number of blocks on full tiles, so leave its boundary alone.

Before any use outside the lab, require byte equality including padded strides and tail rows at each transition and at 2,048. Compare both orders on the two XTX cards, record launch names, test other users for unchanged dispatch and ISA and leave R9700 untouched. Stop on any mismatch or repeatable loss. Only a measured saving warrants a served cold 32K comparison. The 528 ms estimate assumes a halving of the entire kernel time.

### Candidate 3: moe_mx_pre_kernel

It starts one block column for every 16 rows and has no spills. The matching kernel on the R9700 takes 525 us, this one 1,469 and 1,280 us, with fewer experts on the XTX. The NCK24 kernel handled the up form with native matrix instructions and grouping by expert. The down form needs 4,096 inputs, 768 outputs, rows already sorted, and BF16 output instead of FP8. Its order of sums must follow `moe_mx_pre_kernel`, so read that first. The row count of each expert is known to the job list, so nearly empty tiles do not occur.

### Candidate 4: GDP scan

7 spilled registers. Same first question as for candidate 2. The split of the heads (NCK23 step 5) changes the same time, so measure that first. Keep the NCK13 waits.

### Not pursued now

- `gemm_i8_kpar_kernel`: about 1 ms with eight clients and 0.7 ms with one. No spills and no known waste. Look at it after candidate 1.
- Draft head: 0.3 ms with one client. NCK23's shorter draft vocabulary shrinks the same operation.
- The upstream short forms for exactly 256 experts: the XTX does not use them. The R9700 runs the general forms and could gain, but with eight clients it is waiting. With one client it paces about a fifth of the time.
- The 250-spill tile and the other kernels with high counts in the scan: this layout does not run them.

### Order and stop rule

Candidate 1 first: it is the largest for eight clients and helps one client too. Then 2, 3 and 4 for prompts, one kernel a PR. There is no minimum gain: a kernel ships if it is faster beyond the spread at some size and slower at none it is used for. Limit it to the sizes where it wins.

## Code Samples & Guidance

```cpp
// R rows of one expert, M outputs a lane, L lanes an output. K/32 groups of inputs.
template <int K, int L, int M, bool F, int Live>          // Live: 1, 2 or 4 rows
body(expert e, int base, int live) {
  constexpr int C = 256 / L;                               // outputs side by side in the block
  const int lane = tid % L;
  const int n0 = blockIdx.x * C * M + tid / L * M;         // this lane's first output
  float sum[M][Live] = {};
  for (int i = lane; i < K / 32; i += L) {                 // same order as today; do not unroll
    HalfPair in[Live][16];
    float sc[Live];
    for (int r = 0; r < Live; ++r) load_and_decode(row[r], i, in[r], &sc[r]);
    for (int c = 0; c < M; ++c) {
      HalfPair w[16] = unpack(load16(weights + (n0 + c) * wrow + i * 16));
      float ws = scale(scales[(n0 + c) * srow + i]);       // codes 0 and 255 as today
      for (int r = 0; r < Live; ++r) {
        float g = 0;
        for (int j = 0; j < 16; ++j) g = fdot2(in[r][j], w[j], g);   // the order of today's two<> calls
        sum[c][r] += g * sc[r] * ws;                       // same expression, same contraction as today
      }
    }
  }
  for (int i = L / 2; i; i >>= 1)                          // same pairwise sum
    for (every c, r) sum[c][r] += __shfl_xor(sum[c][r], i, L);
  write the live, valid rows only
}
```

- Split `two<>` into its two halves, input decode and weight unpack, and use them in the old and the new kernel. Then the exhaustive test of all input codes covers both.
- Neighbouring lane groups start M outputs apart. For the up form, 32 outputs with one scale must still be neighbours: outputs `n0 .. n0+7` of four lane groups.
- Keep today's kernel in the lab build as the reference.

## Files

- `engines/radiance/components/libr3d-bc/bc_nck_dot.h`: new form; today's stays until the engine run has passed
- `engines/radiance/patches/rad0126_nck06_nemochonk/patch.py`: grid and kernel name in the two launch rules. Change `patch.py` itself when only the header changes, or a cached source is reused
- `tools/lab/radiance/nck24_gate.cpp`: down form, decode sizes, route lists from a file
- `tools/lab/radiance/kernel_trace_summary.py`: count overlapping kernels once, add the replay per exchange
- candidates 2 to 4: new units in `libr3d-bc` or the owning patch
- `docs/evidence`: one folder with the joined table, the route counts and the lab times

## Validation

Per candidate:

1. Bytes: every live output row and scale equal to the present kernel. Cover both weight table forms, recorded and random route lists, 1 to 9 rows for one expert, absent experts, negative routes, offsets inside a longer list, all 256 input codes, scale codes 0 and 255, and both edges of the launch range. Bytes of rows not written stay untouched. For candidate 1 equality is required. Elsewhere, if the order of sums has to change, the error against a double-precision reference must not grow and the run with a step size control must pass, not a fixed KL limit ([rule](../../active/run-nemochonk-tp3/README.md#decision-and-evidence)).
2. Built code: `kernel_code_compare` shows only the intended change. No spill, no private memory, no missing wait before a barrier in the new kernel.
3. Kernel time on one XTX with cold weights, at every size listed for the lab cell.
4. Engine: order A B B A, decode at 1, 4 and 8 clients, cold 32K, 128K and 250K, one build with only the library changed. For candidate 1, equal greedy output.
5. The trace shows the new kernel's name. A changed hash alone does not prove that it ran.

Step 2.3 compares each rank with its own control. In the earlier prompt replay S and R matched across ranks, but 56 W records differed in routing weights before the down projection.

## Effort & Risk

Large, in separate small PRs. Candidate 1 is medium.

- The saving is replayed from a traced run. Untraced steps are shorter, and part of the saving may turn into waiting for the R9700. At 320 routed rows it needs 185 us where the XTX needs 592, so there is room.
- The route counts come from another run than the trace. The averages may differ, not the picture.
- More outputs in a lane need more registers. If the built kernel spills, use M = 4 before anything else.
- A faster XTX changes the best expert split, so the engine gain is complete only after step 7.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- No model name and no expert count of ours in a launch rule
- Loop kernels need a bound on their run time
- No automatic merge before the card run
- No decode loss ships

## Acceptance Criteria

- A committed table joins every kernel above 0.5% of the time with its spill count, for decode at 1 and 8 clients and a cold 32K prompt, with overlapping kernels counted once.
- Each candidate has a merged fix or a recorded reason to stop, with numbers.
- Decode at 1, 4 and 8 clients is not slower than before in any merged step.
- The engine figures before and after stand in the NemoChonk model page.

## Notes

2026-12-27. Owner: library work and patch reduction come before the speed plans. Pull requests already open are finished; further kernel steps wait. The order is in [KSR05](../../active/tuning-kernel-specialisation/KSR05.md), "Order across the plans".

2026-12-24 (AEDT), after the trace: reordered. The first list named upstream's short expert forms and a 250-spill tile as the main candidates. The XTX runs neither. Trace by codex-nck13 on the shipped split with a 262,144-token test cache, 45 one-client steps, 46 eight-client steps and one 32K prompt. The eight-client window also contains some prompt work.

2026-12-24 (AEDT). Scan and list by bigcherry-1 (register counts read from the built libraries). Operation times: the same profile as NCK23, 128 one-client steps, 95 eight-client steps, 27 prompt passes. Precedents: docs/evidence/2026-12-22-iq8r-kpar-spill-gfx1201 (spill fix), docs/evidence/2026-12-22-iq8r-kpar-64-gfx11 (wrong tile, 2.5 to 3.3 times faster without touching a kernel), docs/evidence/2026-12-23-nck24-gate.

2026-12-24. [Up projection measurements](../../../evidence/2026-12-23-nck26-up/README.md) cover the two rejected dispatches and the selected 40 expected local rows. All 1,336 comparisons were exact. Fixed-depth greedy batches matched 1,920 tokens. Eight-client adaptive MTP improved from 544 to 599 tok/s at temperature zero and from 533 to 599 at temperature one. Two clients at temperature zero lost 0.9% within repeat variation. Next measure down separately, then test sharing weights across rows.

2026-12-26. Owner, 26 December 2026: the work is about adding features, not about layouts. The kernel steps stay. Step 7 is now the assignment by use at load; the retune of the shipped layout is dropped.

**Step 2.3 and 2.4, result.** Four starts at fixed draft depth three, order A B B A. At eight clients, with 17.01 drafted tokens a step in every arm, the control took 22.29 and 22.36 ms and the paired down projection 20.98 and 21.01 ms; corrected for the slope within a start that is 1.33 ms less, 6 %. One, two and four clients stay below its limit of 24 rows and differ by less than 0.5 %. Starts with adaptive depth had different draft counts and prove no gain. Cold prompts of 34,200 tokens took 8.63 to 8.66 s against 8.62 to 8.65 s. All answers were right, with no faults and all experts on the cards. The new kernel was issued in all 87 cases of the trial and in none of the control.

**One-row and small groups, 27 December.** A new form for groups with few rows was built into the existing pair kernel. Recompiling that kernel made its unchanged path slower at all 164 band points, 7 % on average (1 to 15 %). Stopped in that shape. The old kernel text comes back unchanged, with its hash equal to the baseline, and the new form becomes a kernel of its own, benched at 18 to 23 rows.

**Prompt kernel that skips empty upper waves, 27 December.** Over 24 recorded layers at 2,048 rows it takes 4.7 and 2.7 % less time (two orders), with equal bytes. Layers 16, 32, 61 and 66 are slower in both. Next: 256, 512 and 1,024 rows and the cause of the slow layers, then the engine source and a cold 32K prompt, A B B A.

**Step 8, segment probes, 27 December.** Across 229 matched segments on 2.12.1, exchanges running beside the computing added 35.0 and 47.8 ms on the two XTX and 120.3 ms on the R9700. Waits of the same length added less than 1 ms, so the cost is the transfers and not the waiting. Segments with GDP hold 28.3 and 40.1 ms of the XTX increase. The earlier estimate of 4.5 % is open until the segments are measured with today's GDP and down kernels and the slowest rank is taken at every join.

**Step 7, parked for the branch limit.** #3877 (experts by use at load) is closed for now; its last commit is `cfce5c236` (GitHub keeps it: `git fetch origin refs/pull/3877/head`). It is wanted: it comes back as the next branch when a place is free.

**Step 7, measured on 26 December: no gain proven on new prompts.** An experimental build, fixed depth 3, order A B B A. The busier XTX served 35.1 % of the routes of a layer with either order.

| Clients | Without the order, ms a step | With it |
|---|---|---|
| 1 | 11.27, 11.29 | 11.29, 11.30 |
| 2 | 14.30, 14.36 | 14.27, 14.28 |
| 4 | 17.22, 17.19 | 17.13, 17.11 |
| 8 | 22.13, 22.33 | 22.20, 22.32 |

With adaptive depth at eight clients that share fell to 34.3 % and the step went from 20.29 and 20.24 to 20.00 and 19.96 ms. The 1.4 % is not proven, because the drafts were not equal. Cold prompts of 34,200 tokens took 8.60 to 8.64 s without and 8.51 to 8.71 s with the order. All answers were right. One test remains: familiar prompts at eight clients, with the order made from a recording of the same prompts. No repeatable gain there closes step 7.

2026-12-27, merged into [NCK23](../../active/run-nemochonk-tp3/NCK23.md), so that NemoChonk has one speed item. This page keeps the measurements. Moved: steps 4, 5, 7, 8 and 9.

## Change Log

- 2026-12-23T19:56:30.165584+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:17:02.904194+00:00 (state-transition): State: pending → in_progress
- 2026-12-23T23:17:05.314671+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-26T17:17:41.415510+00:00 (updated-by): Updated: section:validation
- 2026-12-26T17:53:45.543410+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-26T18:10:42.883869+00:00 (updated-by): Updated: section:steps
- 2026-12-27T12:20:52.327200+00:00 (state-transition): State: in_progress → superseded
