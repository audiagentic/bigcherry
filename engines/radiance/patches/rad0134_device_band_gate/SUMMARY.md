# rad0134_device_band_gate

**Status:** untested
**Plan item:** KSR09

## Summary

Before loading weights, device serving refuses a reference kernel in any selected band and a host fallback forced by missing device coverage.

## Outcome

The per-rank layout audit is pending. This check is available in the device-band-gate experiment.

## Detail

Radiance 2.12 checks whether an operation has any real implementation. A working decode kernel can hide a missing prefill kernel. This check follows placement across every rank. It reports the operation, shape, band, selected library, device miss when available and kernel library list. Restore the missing format or load a library covering that shape.

The planner marks a host assignment forced by missing device coverage. An intentional host assignment still needs a real host kernel. Zero-copy weights use the device row. An unused reference oracle does not count. Declined optional and LoRA probes are skipped. The upstream debug flag `--debug-accept-reference-kernels` changes refusal to a warning. CPU-only serving, conversion and graph inspection keep their existing checks.

Kernel plugins cannot see the other libraries' final selections. A serving extension cannot access the placement plan before weights load. The engine owns both decisions.
