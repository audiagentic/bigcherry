# rad0146_rsc63_table_direct

**Status:** validated
**Plan item:** RSC63

## Summary

The n-gram table copy reads the container with direct I/O, one `DirectFile` a reader thread.

## Outcome

No card run yet.

## Detail

`table_copy_fill` read through the page cache with 16 threads. Whole 4 KiB blocks now go through `DirectFile`
(`RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED`); the last partial block, an offset or destination that is not 4 KiB aligned
and a failed open read as before. A direct read that fails is warned about once a thread and the
same piece is read buffered; only a failed buffered read ends the start. Pages are dropped after each piece and the end check against the mapping stays. The
RAM, locked, shared-file and disk placements all copy through this function.
