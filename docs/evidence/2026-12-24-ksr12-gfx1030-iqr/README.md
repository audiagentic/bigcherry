# KSR12 steps 1 and 2: the RX 6900 XT runs upstream's IQR expert row

Date: 2026-12-24. Radiance 2.12.1, `main` of that day plus this change. Model: Qwen4 35B-A3B IQ4R (`qwen4-35b-a3b-iq4r-v4-df2.rad`). Card: RX 6900 XT (gfx1030), compared with an RX 7900 XTX (gfx1100).

## Step 1, host

`native_helper_iqr_select_test` and `native_helper_iqr_declare_test` pass with the gfx1030 list (`libr2d-bc`, `libr2d`): an IQR expert takes `r2d_moe_gemm_q_iqr` for both shapes, and an IQ8R expert still takes `moe_gemm_i8a8_bc`. `native_helper_executor_iqr_test` passes unchanged.

The host check of the worker test with `--like libr3d-bc.so` gives the same stored bytes on both cards, for experts 0/0, 12/100 and 39/255: 1,049,088 + 4,352 for gate and up, 524,800 + 8,448 for down.

## Step 2, card

`r3_native_iqr_worker_test RADIANCE_HOME libr2d-bc.so,libr2d.so MODEL --layer L --expert E --time --dump FILE`, under `agent-lease` on one card with a time limit ([RX 6900 XT log](card-helper.txt), [RX 7900 XTX log](card-xtx.txt)). Experts 0/0, 12/100 and 39/255; 1, 2, 3, 8, 17, 64, 300 and 512 rows; both shapes. Every case is inside the bound of the host decode on both cards. No fault.

### The two cards do not give the same bytes

The plan expected equal bytes. About 2.6 % of the output values differ (71,556 to 71,773 of 2,786,304 per expert). Where a value is above 0.01 in size the difference is one bf16 step; the largest absolute difference is 0.00195.

The cause is the order of the f32 additions over the 128-wide blocks:

- `libr2d/r2d_moe_iqr.hip` folds the blocks in ascending order, `acc = fmaf((float)sub, s, acc)`. The host reference uses the same order, and the RX 6900 XT output matches the reference rounded to bf16 in essentially every value.
- `kernel-shared/iqr/bc_iqr_gemm.hip` (the RX 7900 XTX row) gives each of `KW` waves every `KW`-th block and adds the waves' f32 sums at the end. Its output matches the rounded reference in 91 to 98 % of the values.

Each block's integer sum is exact on both, so only the last bit moves. A layout whose experts are partly on this card therefore does not give bit-identical output to one without it, at the level the RX 7900 XTX and the reference already differ.

### Kernel time, RX 6900 XT

One launch each, after writing 256 MiB so that the weights are not in cache. Range over the three experts.

| Rows | 1 | 8 | 64 | 512 |
|---|---|---|---|---|
| gate and up | 1.20-1.28 ms | 1.44-1.48 ms | 1.86-1.93 ms | 2.69-3.07 ms |
| down | 2.38-2.68 ms | 2.82-2.89 ms | 3.61-3.76 ms | 5.25-5.61 ms |

These are single cold launches, not service times. Step 3 measures the helper in service and decides whether an own kernel is worth writing.

## Not covered

Step 3 (host memory against the helper) and step 5 (own kernel).
