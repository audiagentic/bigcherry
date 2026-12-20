# rad0118_prefill_credits_heat

**Status:** untested
**Plan item:** none

## Summary

A prompt-processing pass credits expert heat again, as 2.10.1 did; 2.11.0 skips it.

## Outcome

Not measured.

## Detail

- Upstream reports this skip makes long prompts about twice as slow when experts stream from host memory, and has accepted a fix (limit the skip to SSD-tiered models). Retire this patch at the first release that has it.
