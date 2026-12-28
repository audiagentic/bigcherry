# rad0149_eng22_rank_choices

**Status:** validated
**Plan item:** ENG22

## Summary

Before advancing a sequence on multiple cards, use rank zero's integer picks, proposals and tree parents on every rank. Check each rank's accepted count, token and position after its own stream completes.

## Outcome

Different local picks can otherwise advance one card beyond the host's page table. Single-card steps use the existing path.

## Detail

The rank agreement hook runs after local sampling and before ADV_ACCEPT, ADV_ROUND, ADV_TAKE and ADV_BTAKE. It includes parents for tree proposals. Each staging slot owns the producer event and a completion event per reader. The host polls each acceptance snapshot on a later step and waits only to reuse an unfinished slot. No layout change is required.
