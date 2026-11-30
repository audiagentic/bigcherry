# rad0077_aql_karg_shadow

**Status:** untested
**Plan item:** RSC26

## Summary

A diagnostic for a GPU queue fault whose kernel arguments hold addresses that no live buffer owns (the first RSC26 hang:
`r4d_attn_prefill_kernel` on card 2, `block_table` and `seqused_k` inside a freed pinned range). With `--aql-karg-shadow on`
each queue keeps a host copy of the arguments written to every slot of its kernel-argument ring. When a queue faults, the
report compares the slot the card reads with that copy and prints each word that differs (at most eight), or says they match.

## Reading the result

- **Words differ:** the arguments reached the card changed or late (an argument write through the BAR not yet in VRAM, a
  slot overwritten): a transport or ordering fault. The existing `--host-kargs` test switch is the A/B.
- **They match:** the engine wrote those two pointers itself; look at how the step tables are built per rank.
- **"not the queue's slot":** the packet reads a recorded pass's argument block, which has no host copy here.

## Cost

Off by default and costs nothing then (one empty-vector test per launch). On: one memcpy of the launch's arguments (under
1 KiB) per launch and `queue packets x 1 KiB` of host memory per queue.
