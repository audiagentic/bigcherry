---
id: NCK26
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-23T19:56:30.165584+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: L
---

# NemoChonk on the XTX cards: find and fix the slow kernels it really runs

## Description

The owner asks whether more XTX kernels can gain as much as the expert prefill kernel of NCK24. A scan of the installed 2121.1.1 libraries found many XTX kernels that keep part of their registers in memory (register spills): 1,146 of 9,464 in libr3d-bc and 239 of 3,415 in libr3d. Most belong to other models or never run.

This item covers the shipped NemoChonk layout only: list what it runs with its share of the time, join that with the scan, then fix in order of time. Other layouts come later.

Implementation: codex-nck13. Design and review: bigcherry-3. This item replaces step 3 of NCK23.

First reading, from the launch rules in the source and the measured operation times:

- Yes, there is more to gain, but a spill is the likely cause in only part of it.
- The largest loss while generating is the expert kernels, about 15 of 35 ms on each XTX with eight clients. The variants chosen there spill 1 to 12 registers, so spilling does not explain it.
- For prompts, the expert down projection is the clearest spill candidate: 250 spilled registers.

## Steps

1. [ ] Trace one build with kernel names: decode at 1 and 8 clients, and a cold 32K prompt. Join with the scan. Confirm or correct the table below.
2. [ ] Candidate 1: expert kernels for decode. First the two launch rules, then the kernel.
3. [ ] Candidate 2: expert down projection for prompts.
4. [ ] Candidates 3 and 4: GDP input projection and GDP chunk for prompts.
5. [ ] Candidate 5: draft head, only if the trace still shows at least 1% to gain.
6. [ ] After each merged fix: repeat step 1 and reorder.
7. [ ] Retune the expert split (NCK23 step 5).

## Detailed Solution & Technical Design

### Candidates

Times are milliseconds a step or pass on one XTX and on the R9700, from the operation profile behind NCK23 (before NCK24's kernel). The profile slows the engine, so use the shares. Per work means scaled by each card's share of experts (164 and 184) or GDP heads (10 and 4). The last column is what the XTX step would save if the XTX were as fast as the R9700 for the same work. It is a comparison, not a limit and not a forecast.

| # | Operation | When | XTX | R9700 | XTX / R9700 per work | Variant expected from the source | Spilled | Possible saving |
|---|---|---|---:|---:|---:|---|---:|---:|
| 1 | Experts, up and down | decode, 8 clients | 14.7 | 9.0 | 1.8 | up `moe_mxfp4_small_relu2_fp8_kernel<256,2>`, down `moe_mxfp4_small_kpar_kernel` | 1; 8 to 12 | 6.6 of 35 |
| 1 | the same | decode, 1 client | 2.2 | 2.1 | 1.2 | the same | 0 to 12 | 0.4 of 14 |
| 2 | Experts, down | prompt | 24.7 | 9.3 | 3.0 | `moe_mxfp4_p64_kernel<128,128,128,1,..,2>` | 250 | 16 of 460 |
| 3 | GDP input projection | prompt | 23.0 | 5.0 | 1.8 | `gemm_8a8_prefill_kernel` or a sibling | 11 to 21 | 10 of 460 |
| 4 | GDP chunk | prompt | 17.5 | 4.5 | 1.6 | `r4d_gdp_scan_v16_kernel`, `r4d_gdp_scan_kernel` or `r4d_gdp_chunk_kernel` | 37 to 160 | 6 of 460 |
| 5 | Draft head | decode, 8 clients | 0.69 | 0.39 | 1.8 | `r4d_gemm_w2a8_nt_kernel` | 0, or 52 to 492 by rows | 0.3 of 35 |

The expert up projection for prompts was the largest: 126.7 against 12.6 ms. NCK24 replaced it with a kernel without spills, 3.4 times faster in the engine profile. That kernel starts at 66 tokens. It cut the time of a cold 32K prompt from 11.9 to 9.3 seconds.

Not candidates: other kernels with large spill counts on the list, such as hyper-connection up (`hc_up_w`, up to 921), dense and paged attention, `iqr_m64` and `gemm_wa8`. NemoChonk's XTX graph does not use them. They matter for other layouts later.

### Step 1: the join

```text
run rocprofv3 kernel trace on the shipped config, one start per workload
for each dispatch on an XTX: (symbol, grid, workgroup, scratch bytes, duration)
sum by symbol -> count and share of kernel time
join with spill.tsv on the demangled name with its template values
output: share, count, median, symbol, spills, scratch bytes, matching R9700 time per work
check: symbols with a share above 0.5% cover at least 95% of kernel time
check: every symbol comes from the installed library that was scanned
```

A high count means little by itself. For each candidate, look in the built code whether the scratch reads and writes are inside the inner loop. Outside the loop they cost almost nothing.

### Candidate 1: experts in decode

**Two launch rules miss our layout.** Upstream added better forms for short steps, but only if the card holds exactly 256 experts, that is, two equal cards. Ours hold 164, 164 and 184, so all three cards take the general form.

| Projection | Special form | Its condition | We run |
|---|---|---|---|
| up | one 64-column tile a block | 256 experts, 20 to 50 routed rows | two tiles a block |
| down | `small_kpar_decode`, 7 waves | 256 experts, up to 50 rows, wide launch | `small_kpar`, 12 waves |

First experiment: time both forms at our expert counts, on the XTX and on the R9700, for 10, 20, 30, 40, 50, 80, 160 and 320 routed rows, with real route lists. If a form wins, replace the test for 256 by the measured range of launch size. Do not write our expert counts into the kernel. The R9700 can gain from the same change.

**Then the kernel.** With eight clients there are 80 to 320 routed rows, outside those rules. The XTX emulates the R9700's matrix instruction. A native form that uses the XTX dot products, as in NCK24, is the main option.

```text
input : FP8 activations with one scale for 32 values, MXFP4 weights, routed row list
for each expert with local rows:             # skip absent experts before any load
    unpack 4-bit weights once per expert, not per row
    for each group of up to 8 rows:
        native products over the 32-value groups, sum in FP32 in today's order
    write only the live rows
up : clamp, square, quantise as today, both clamps kept
down: BF16 rounding as today
```

Before writing it, find the limit: weight bytes read for the distinct experts of a step against the card's memory rate. NCK23 measurement 3 asks for the same numbers. If the kernel already runs near that rate, stop.

### Candidate 2: down projection for prompts

The tile height is chosen from routed rows divided by local experts. The routed rows include routes that belong to other cards. At 2,048 tokens that gives 20,480 / 164 = 125, so the 128-row tile. On average an expert here has 40 rows. Tiles are then mostly empty.

Try in this order and stop at the first that reaches the target:

1. Another existing tile: 32 or 64 rows. The spill count there is higher (394 to 827), so this may lose. It is a cheap measurement and tells whether empty rows or spills cost more.
2. The same tile with less in registers at once: fewer waves, or the two-step loop rolled up. This removed most spills in rad0112 and made the affected kernels 1.7 to 3.3 times faster on the R9700.
3. The NCK24 kernel's row grouping for the down shape: 4,096 inputs, 768 outputs, rows already sorted, BF16 output instead of FP8. It reads the exact row count of every expert, so neither problem occurs.

Target: at most 12 ms a pass.

### Candidates 3 and 4: GDP for prompts

Both are needed on every card, and the XTX does 10 of 24 heads each. The spill counts are small to medium and the gap is 1.6 to 1.8. First check the variant and whether scratch use is in the loop. For the chunk kernel compare the three existing forms at 10 heads before changing code. The split of heads (10/10/4) is the alternative: NCK23 step 5 measures 8/8/8. Do that before a new GDP kernel.

Keep the waits before each barrier that NCK13 added. The compiled-code check must pass for every new variant.

### Candidate 5: draft head

The variant depends on the number of rows, and only the taller tiles spill. If the trace shows a spilling one at eight clients, cap the tile at the height that does not spill. NCK23's shorter draft vocabulary shrinks the same operation, so measure that setting first.

### Order and stop rule

Work in order of measured time, one kernel a PR. Decode at eight clients and cold 32K are both goals; candidate 1 and 2 can run in parallel. Stop when no kernel has a possible saving above 1% of a step or pass.

## Code Samples & Guidance



## Files

- engines/radiance/components/libr3d-bc: new units beside moe_mxfp4_gate.hip, CMakeLists.txt, registry.cpp
- the owning patch for a changed launch rule in libr4d/r4d_moe_mxfp4.hip (R9700)
- tools/lab/radiance/nck24_gate.cpp, extended by the down shape and short steps
- tools/lab/radiance/kernel_trace_summary.py for the join
- docs/evidence: one folder with the joined table

## Validation

Per candidate:

1. Bytes: every live output row and scale equal to the present kernel, over both weight table forms, offsets inside a longer list, absent experts, special exponent codes and both edges of each launch range. Bytes before and after the live rows stay untouched. If the summing order has to change, the error against a double-precision reference must not grow, and the paired quality test against the native weights must pass.
2. Built code: kernel_code_compare shows only the intended change; no spill, no private memory and no missing wait before a barrier in the new kernel.
3. Kernel time on one XTX with cold weights, at every row count in the launch range.
4. Engine: order A B B A, decode at 1, 4 and 8 clients, cold 32K, 128K and 250K, on one build with only the library changed.
5. The trace shows the new kernel's name. A changed hash alone does not prove that it ran.

## Effort & Risk

Large, in separate small PRs. The estimate per operation compares two different cards; memory rate and instruction set differ, so the real limit may be lower or higher. A faster XTX shifts waiting to the R9700, so the engine gains less than the kernel until the split is tuned again. Kernel names follow from reading the source of the pinned release and must be confirmed by step 1.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- No model name and no expert count of ours in a launch rule
- Loop kernels need a bound on their run time
- No automatic merge before the card run
- No decode loss ships

## Acceptance Criteria

- A committed table joins every kernel above 0.5% of the time with its spill count, for decode at 1 and 8 clients and a cold 32K prompt.
- Each candidate has a merged fix or a recorded reason to stop, with numbers.
- Decode at 1, 4 and 8 clients is not slower than before in any merged step.
- The engine figures before and after stand in the NemoChonk model page.

## Notes

2026-12-24 (AEDT). Scan and list by bigcherry-1 (register counts read from the built libraries). Operation times: the same profile as NCK23, 128 one-client steps, 95 eight-client steps, 27 prompt passes. Precedents: docs/evidence/2026-12-22-iq8r-kpar-spill-gfx1201 (spill fix), docs/evidence/2026-12-22-iq8r-kpar-64-gfx11 (wrong tile, 2.5 to 3.3 times faster without touching a kernel), docs/evidence/2026-12-23-nck24-gate.

## Change Log

- 2026-12-23T19:56:30.165584+00:00 (created-by): Created by bigcherry-3
