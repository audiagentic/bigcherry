# KSR12: upstream's RX 6900 XT IQR expert kernel on a bounded launch grid

Date: 2026-12-25 (UTC 2026-12-24). Radiance 2.13.0 pin, libr2d-exp built from this change. Model: Qwen4 35B-A3B IQ4R
(`qwen4-35b-a3b-iq4r-v4-df2.rad`). Card: RX 6900 XT (gfx1030), one `gpu3` lease, every run under a time limit.

## What changed

`moe_gemm_iqr_bounded_bc` in libr2d-exp includes upstream's `libr2d/r2d_moe_iqr.hip` unchanged and changes three
things around its kernel (the design is in KSR12, "Why the RX 6900 XT helper is slow"):

1. The grid has `rows * top_k` workgroups along x when a segment is one row, otherwise
   `ceil(T / MT) + min(n_expert, T) + 1`. Upstream's has `ceil(T / MT) + n_expert + 1`.
2. With one-row segments a group past the last row leaves after one read.
3. With one-row segments a row's expert is found by binary search over the offsets, not by walking all 256.

Taller segments (more routed rows than experts) keep upstream's walk: there the bound equals upstream's grid, and a
test inside the walk added scalar spills. The layout hooks are libr4d's vector and threaded ones, refused outside the
six forms the RDNA2 kernel is compiled for.

## Output

`r3_native_iqr_worker_test` run twice per expert (0/0, 12/100, 39/255), two passes, once with the upstream list
(`libr2d-bc,libr2d`: the helper takes `r2d_moe_gemm_q_iqr`) and once with `libr2d-exp` in front (the helper takes
`moe_gemm_iqr_bounded_bc`). Each run covers 1, 2, 3, 8, 17, 64, 300 and 512 rows in both shapes.

- The `--dump` files of the two lists are **byte-identical** in all six pairs (5,572,608 bytes each).
- Inside the bounded run, its output against libr2d's own row on the same inputs: `rel_l2 = 0` in all 96 cases.
- Every case is inside the host-decode bound; no unrouted row is written. Log: [card-runs.txt](card-runs.txt).
- Host check (`--host --like libr2d.so`): the stored bytes from this row's hooks equal upstream's for both shapes
  and all three experts (1,049,088 + 4,352 and 524,800 + 8,448 bytes), and `moe_gemm_i8a8_bc` does not take them.

## Kernel time, one cold launch (256 MiB written before it), microseconds

Range over 3 experts x 2 passes; "ratio" is the medians'.

| Rows | gate/up upstream | gate/up bounded | ratio | down upstream | down bounded | ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,195-1,388 | 113-116 | 10.5x | 2,357-2,369 | 52-58 | 41x |
| 2 | 1,227-1,238 | 93-109 | 12.5x | 2,420-2,442 | 45-51 | 53x |
| 3 | 1,259-1,280 | 87-107 | 13.0x | 2,482-2,516 | 46-48 | 52x |
| 8 | 1,430-1,467 | 120-126 | 11.7x | 2,801-2,877 | 70-73 | 40x |
| 17 | 1,736-1,813 | 222-234 | 7.9x | 3,373-3,527 | 126-128 | 27x |
| 64 | 1,841-1,921 | 1,845-1,921 | 1.0x | 3,585-3,743 | 3,585-3,741 | 1.0x |
| 300 | 1,994-2,091 | 1,996-2,090 | 1.0x | 3,824-4,010 | 3,824-4,010 | 1.0x |
| 512 | 2,781-3,119 | 2,698-3,142 | 1.0x | 5,081-5,517 | 4,977-5,615 | 1.0x |

At 8 rows the two launches of a layer take about 0.19 ms of kernel time instead of 4.3 ms (kernel time only; this
says nothing yet about the served step). From 64 rows (512 routed rows, more than the 256 experts) the segment is taller than one row and the grid is
upstream's, so the time is unchanged. The test routes every row to one expert, so at those sizes most groups are
still empty; served prefill spreads the rows over many experts.

## Registers

From the code objects: the one-row kernels use the same VGPRs as upstream's and 46-47 SGPRs instead of 56; the
four- and sixteen-row kernels are unchanged. No added spill, no private memory.

## Layout preparation

Host check of one expert (decode 0.39 s of it): upstream's hooks 1.14 and 1.25 s, this row's 0.69 and 0.88 s. The full
1.9 GB helper preparation (55 s with upstream's hooks) is measured in the served comparison.

## Not covered

The served comparison (host memory against this helper) is not run here.

## Run map, checked on the CPU

Every card row went to one expert, so the card runs did not exercise the binary search over mixed or empty experts. Review compared the upstream and bounded run maps side by side on 231,636 offset sets (all small ones, plus random ones up to 512 experts and 1,500 rows; 80,657 starting above row 0): same tiles, none missing or doubled, no differences.
