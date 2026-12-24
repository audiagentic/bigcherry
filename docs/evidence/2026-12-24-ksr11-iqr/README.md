# KSR11 step 6 and KSR09 dense IQR

The comparison uses the 2121.3.0 candidate and private copies of both plugins.
Only the changed units were rebuilt. The dense format list covers a 4-bit table
with BF16 scales and a 5-bit computed trellis with FP32 row scales. Both keep
all step sizes. No graph listing chose the gated row. Expert kernels remain
because remote helpers select their own operations outside the main graph.

| Device | Plugin | Kernel descriptors before | After | Table | Trellis | Changed common symbols |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gfx1100 | libr3d-bc | 8,366 | 5,205 | 53 | 66 | 0 |
| gfx1201 | libr4d-bc | 3,958 | 797 | 53 | 66 | 0 |

Run `tools/lab/radiance/kernel_code_compare.py` on the baseline and candidate
for each library. It counts the kernel and its descriptor separately, hence
6,322 removed symbols per device. No symbols were added. Two symbols per
device changed copy count. Keeping the unused device argument and fixing the
template flag to false preserved the generated code of the ungated paths.

All 42 distinct layout and rank listings matched byte for byte. The earlier
KSR09 launch trace covered 37 symbols on gfx1201 and 450 on gfx1100. All 37
and 429 respectively were present in both builds. The same 21 XTX names
were absent in both, so the old trace only establishes parity with the baseline.

For both dense rows in both plugins, the host probe used N and K of 512,
group 128, i8a8h and FWHT128 table weights. It called the layout hook for codes
and scales separately. Both builds accepted the 4-bit table with identical
dtypes and sizes. The baseline also took 3-bit and 5-bit tables. The candidate
returned RAD_E_DTYPE on both operands for these tables so selection can continue.
RAD_E_UNSUPPORTED would allow raw single-plane data through the resolver.

The focused host suite passed 67 tests including built rows, library boundaries,
shadow declarations, reference answers and harness cases.

## Device checks

The private harness used the injected libr4d selftest with `UH_IQR_OWNED=1`
and the `bc_` row prefix. On the XTX the runner admitted gfx1100 and looked up
the INT8 reference rows with their local `_bc` suffix. The additional N × K
pairs were 3072 × 3072, 4096 × 3072 and 5120 × 2304 at M of 1, 3, 5, 6, 8, 9,
15, 16, 17, 32, 33, 48, 49, 63, 64, 65, 96, 128, 129, 256 and 512.

| Card | Matching baseline and candidate hashes | Cases differing from INT8 reference, baseline | Candidate |
| --- | ---: | ---: | ---: |
| RX 7900 XTX | 144/144 | 10 | 10 |
| R9700 | 144/144 | 0 | 0 |

Both XTX selftests exited 1. Their ten failure lines were identical, all on
the 4-bit table in gemm_iqr_nt_m64. They occurred at M=64 for 512 × 2560,
M=17,32,33,48,49,63,64 for 3072 × 3072 and M=17,32 for 4096 × 3072.
The paired check compared all 144 hash lines and all failure lines. It
establishes unchanged outputs while leaving the INT8 discrepancies unresolved.

A separate qwen27b-tp3-q8 smoke test on two XTX cards and the R9700 used
explicit model cards [0, 1, 2], temperature 0, seed 42 and the prompt “The
first five prime numbers are”. The two runs each generated 48 tokens and
returned identical text. This checks startup and generation on a mixed fleet.
The per-format evidence comes from the unit runs.

The device results precede the main-branch merge. That merge changed unrelated
XTX rows and left the shared IQR source unchanged. The 67 host tests passed again.

## XTX rounding follow-up (#3677)

The original exact comparison flagged ten cases on the rotated 4-bit table.
For 17–64 rows the aligned gfx1100 kernel sums 16-token slices in a different
order. The rerun used the existing BF16 error bound for that path. For each
output, the allowed absolute difference is the absolute reference value
divided by 128 plus the reference RMS divided by 256.

The RX 7900 XTX selftest exited 0 with 144 passes and no skips. All ten
previously flagged cases were within the bound. All 144 output hashes
matched both the baseline and the pruned library from #3673. The change
affects only the test comparison. It leaves the kernel and output bytes unchanged.
