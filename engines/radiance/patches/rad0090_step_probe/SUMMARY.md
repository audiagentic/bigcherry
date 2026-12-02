# rad0090_step_probe

**Status:** untested
**Plan item:** RSC30

## Summary

Opt-in, per-rank, per-step hashes of explicitly selected persistent Radiance buffers. A native model-specific `--step-probe` setting enables bounded device-to-pinned-host copies before next-step issue; no environment variables or extra stream synchronization inside the step.

## Outcome

Experimental and GPU-unqualified. The patch is confined to the `tier-offload` experiment; no production set includes it. Card-free tests and composition gates are required before any GPU diagnostic.

## Detail

See README.md for the strict grammar, buffer-selection rules, sample logs, costs, and limits.
