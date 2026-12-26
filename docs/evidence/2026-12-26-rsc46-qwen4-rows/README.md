# RSC46 step 3 B: Qwen4's packed 16/8 rows (8 queries a cache head) on one RX 7900 XTX

Build `a7691f27544818b15b241cc8ec648390` of commit `303294238`, 2026-12-26. Component tests pass. Kernel code against the
build of #3798: 2,726 functions unchanged, none removed, 10 added.

Run: `qcases.sh <radiance_home>/kernels` in the directory of the compiled `packed.cpp` (the Flash-Next harness with a
second geometry, the rotated gate and a settable sequence count; built as in
[2026-12-25-rsc46-flash-xtx](../2026-12-25-rsc46-flash-xtx/README.md)). Output: [results.txt](results.txt).

## Correct

- Packed and INT8 give equal output hashes on exact inputs for prefill, decode and rotated gated decode, with plain and
  selected blocks, query lengths 1 to 2,048 (decode up to 8), and the gated row over 2,048 sequences of one query. The
  gated codes and scales are equal too, and match a Walsh-Hadamard of the output.
- Store: 40 head rows, every key bit for bit, every value within half a code.
- A wrong key offset and a wrong scale group each fail, on all three operations.
- Largest relative L2 against the double-precision reference, random inputs included: 0.0030.

## Time

Packed over INT8, cold launches, one card:

| | against `libr3d` (upstream) | against `libr3d-bc` |
|---|---|---|
| Decode, 1 to 8 query rows, 8K to 256K | 0.84 to 1.35 | no INT8 row there |
| Gated decode, 1 to 8 query rows | 0.83 to 1.31 | 0.39 to 0.92 |
| Gated decode, 2,048 one-query sequences | 1.14, 1.23 | 0.47, 0.52 |
| Prefill | 0.98 to 1.02 | 0.36 to 0.80 |

Nothing is slower than the 1.52 times the cache bytes. The `libr3d-bc` figures are in [results-bc.txt](results-bc.txt)
(the launches for 32 and 256 sequences as well). Which INT8 rows a production start issues is not shown here.

The packed prefill kernel spills 79 vector registers; upstream's INT8 instantiations of the same shape spill 62, 78 and
90 (which of them launches was not determined). Decode spills none.

## Not done

No graph declaration without a card (check 1) and no served model: the start of step 3 B and arm C show the issued rows.

## Served (arm C, bigcherry-4): 16/8 does not ship

Added after the run, 2026-12-26, one A B pair of `qwen4-tp2-xtx-iq8r` with equal cache tokens; the second pair was not run
and there is no quality run. All planted keys were found. 1 and 4 clients gained 13 and 11 %, a cold 32K prompt 6 %.
8 clients lost 5.2 %, the cold 32K prompt beside seven sessions 15 % (12.6 against 11.0 s), and the decode step meanwhile
went from 32.6 to 52.5 ms. Experts resident on each XTX fell from 11.54 to 8.76 GiB and copies from host memory rose
59 %. Production issued `libr3d-bc`'s INT8 prefill and gated rows, so the comparison is not of the cache format alone.
No layout uses these rows.

## Shared blocks

2,048 one-query sequences reading the same pages apart from their last one ([share.sh](share.sh), the harness with a
`SHARE` switch over the page table; output [results-share.txt](results-share.txt)). Milliseconds at 512 and 2,048 tokens:

| | `libr3d` INT8 | `libr3d-bc` INT8 | packed |
|---|---|---|---|
| Decode | 0.78, 2.65 | | 0.62, 2.41 |
| Gated decode | 0.88, 2.65 | 1.04, 3.17 | 0.71, 2.51 |
| Prefill | 2.08, 7.63 | 13.9, 54.0 | 2.06, 7.56 |

`libr3d-bc`'s prefill row takes 9 query rows or more, so its figure here is not a served shape.

**2026-12-26, later:** the owner chose general use with production unchanged. These three rows and the two stores moved
to `libr3d-bc` (their GPU code is identical to the build measured above and in the KLD run). Qwen4 stays 8/8 (RSC46).

