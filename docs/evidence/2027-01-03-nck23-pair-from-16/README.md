# NCK23 step 7: the paired down projection from 16 token rows

Scope: the XTX decode down projection of the NemoChonk experts (4096 to 768, 164 of 512 experts on the card), one
gfx1100 card, kernel launches replayed outside an engine, 3 January 2027 (AEDT).
Revision: release source of 2140.9.2 with the unit relinked; the rule as in `bc_nck_dot.h` of this change.
Limits: kernel time only, no served run. The 12 route lists of each size are slices of recorded 23-row batches.

## Result

The existing paired kernel gives the same output bytes as the scalar kernel at 12 to 32 token rows (both table
forms, ordinary and special scales), and its machine code is unchanged. Median time ratio of the new rule against
today's, per route list ([final.txt](final.txt)):

| Token rows | 12 to 15 | 16 | 18 | 20 | 23 | 24 to 32 |
| --- | --- | --- | --- | --- | --- | --- |
| Ratio, pointer table | 1.00 | 0.82 | 0.80 | 0.77 | 0.78 | 1.00 |
| Ratio, strided table | 1.00 | 0.81 | 0.78 | 0.76 | 0.77 | 1.00 |

At 16 rows the slowest strided list read 1.009; no list from 17 rows was slower. With the start point at 5 tokens,
route lists at 8 to 14 rows ran from 0.71 to 1.33 times today's time, so the pair does not start there.

## A separate kernel was tried first

A second kernel that skips the unused second row of an unpaired expert (the form of commit 602f4f551) was also
byte-equal. Against today's code it took less time, but the existing pair was as fast or faster at every size, so it
was not added. Ratios of the new kernel's time, over both table forms and 9 and 10 inputs:

| Token rows | against scalar (today) | against the existing pair |
| ---: | --- | --- |
| 18 | 0.86 to 0.88 | 1.06 to 1.07 |
| 19 | 0.86 to 0.90 | 1.06 to 1.09 |
| 20 | 0.94 to 0.97 | 1.10 to 1.11 |
| 21 | 0.95 to 0.97 | 1.07 to 1.08 |
| 22 | 0.85 to 0.86 | 1.05 to 1.05 |
| 23 | 0.80 to 0.81 | 1.00 to 1.02 |
