# NCK25 test K: the packed sparse INT8 reader matches BF16 bit for bit

24 December 2026 (AEDT). `tools/lab/radiance/nck25_test_k.cpp` on the Radeon AI PRO R9700, against libr4d with
`rad0127_nck04_sparse_i8` composed.

**Result: 145 cases, 0 failed.** For each case the stores are exact and the outputs read from the packed INT8 cache equal
those read from BF16 rows. On cases of up to 65,536 rows times selected entries the CPU reference (libref) is also run:
its packed and BF16 results must be identical, which they are. The gap between libref and the card is only printed, not
judged: at most 128 (two range-limit cases, where the format's own error is 23,400 and 37,200) and 8 (two outlier cases).

## The test catches the faults it is for

Five broken copies of libr4d, each with only the sparse reader recompiled and relinked outside the build tree. All five
fail, as required.

| Broken copy | Change | Cases failed of 145 |
|---|---|---:|
| load1 | first load site reads the rows still packed | 59 |
| load2 | second load site | 57 |
| load3 | third load site | 24 |
| load4 | fourth load site | 41 |
| scale | the next scale group is used | 137 |

Two faults in the test itself were fixed before these results: it compared buffers that not every case writes, and it
stored into a paged table, which the store does not support.
