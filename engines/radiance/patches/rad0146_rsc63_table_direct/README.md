# rad0146_rsc63_table_direct

## Summary

The n-gram table copy reads the container with direct I/O, one `DirectFile` a reader thread.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: flashnext-4gpu (experts in host memory, four cards with helpers): six cold starts of serve, main and new, container pages dropped and kept.
Model: qwen4-tp2-xtx-iq8r and nemochonk-tp3-xtx: one start each on the new build.
Mechanics: lane build with the experiment and component tests pass; the core format_test (the table copy) passes from that source. A failed direct read falls back to a buffered read with a warning.
Activation: n-gram table copy on flashnext-4gpu with pages dropped: 24.0 and 27.8 s on the old build, 20.6 and 20.0 s on the new one. With pages kept: 21.0 s old, 20.6 s new.
Identity: known answers 8 of 8 long and 8 of 8 short on every start, no faults, equal expert counts per helper. The patch changes how the file is read on the host, no kernel computes differently.
A/B: start to healthy engine, flashnext-4gpu, quiet host, pages dropped: old 98.2 and 156.1 s, new 70.7 and 55.6 s; pages kept: old 86.9 s, new 55.5 s. The new build of these starts also carried the expert read-ahead (#3891), so the start time is not this patch's alone; the table copy time is. The old build varies a lot between starts, so the size of the gain is not settled. docs/planning/active/run-serving-configuration/RSC63.md
