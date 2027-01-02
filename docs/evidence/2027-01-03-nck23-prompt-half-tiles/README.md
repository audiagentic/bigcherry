# NCK23 step 6: prompt down projection, skip the empty half of a tile

Scope: `moe_mx_pre_kernel` for the NemoChonk down projection (4096 to 768) on one gfx1100 card, 164 of 512 experts,
kernel launches replayed outside an engine, 3 January 2027 (AEDT).
Revision: release source of 2140.9.2, the one unit recompiled; an unchanged recompile gives the shipped code.
Limits: kernel time only. 24 recorded layers, each cut to the stated number of token rows. No served run.

## Result

A tile is 64 routed rows; with 32 or fewer left for an expert, half of its waves multiply rows that do not exist.
Skipping that work for every call is a loss at small batches, so it is gated ([ungated.txt](ungated.txt)):

| Token rows | 256 | 512 | 1024 | 2048 |
| --- | --- | --- | --- | --- |
| Kernel time, skip always / today | 1.18 | 1.15 | 1.02 to 1.03 | 0.96 |

With the gate at 1792 token rows (`T >= 1792 * top_k`), composed from the patch ([final.txt](final.txt)):

| Token rows | 256 to 1791 | 1792 | 1920 | 2048 |
| --- | --- | --- | --- | --- |
| Kernel time, new / today | 1.00 | 0.97 | 0.97 to 0.98 | 0.96 to 0.97 |

Output bytes are equal (pointer and strided tables, 9 and 10 inputs, dropped rows, special scales). The path below
the gate and `moe_mx_dec_kernel` differ from the shipped code only in one PC-relative table address.

Not uniform: at 2048 rows layers 16 and 66 take 2 to 11 % more time; the total over the 24 layers is what falls.
The cause is not known. The gain is about 3 % of one prompt kernel, too small to show in a prompt's total time.
