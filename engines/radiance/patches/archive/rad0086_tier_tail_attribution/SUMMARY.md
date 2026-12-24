# rad0086_tier_tail_attribution

**Status:** untested
**Plan item:** RSC30

## Summary

Experimental tier-offload step histograms split decode and mixed steps by transfer overlap and copy-issue marker, plus restore completion histogram and windowed copy peak.

## Outcome

Card-free compose and unit qualification only; GPU correlation remains unmeasured. No production recipe selects the patch.

## Detail

Relaxed inflight and issued counters are read at step start/end. Restore landing is polled on existing tick without added device synchronization. Phase counters remain in /sessions and /stats and typed recorder metadata exposes the histogram.

The host timeline scratch reserves at server start from max_seqs; admissions do not allocate for timing. If a pending count ever exceeds this configuration-derived bound, it retires the surplus count without pretending it measured a restore latency.
