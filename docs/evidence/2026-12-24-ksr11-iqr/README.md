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
