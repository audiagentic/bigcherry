# rad0134_device_band_gate

**Status:** validated
**Plan item:** KSR09

## Summary

Before loading weights, device serving refuses a reference kernel in any selected device band and a host fallback forced by missing device coverage.

## Outcome

The declaration and placement suites passed 216 cases. Flash-Next on disk and Qwen4 in RAM each answered a request. Flash-Next required a 49152 MiB host pool override to pass memory admission on the R9700. The shipped pool also failed on 2120.6.4. The 27B BF16/I8 configuration started on two XTX cards. Omitting libr3d-bc exposed 48 missing device bands at declaration. The mixed-band and forced-host cases exercise the new check in the unit suites. The 42 rank listings in KSR09 exclude the candidate whose cache type the declaration tool refused.

## Detail

Radiance 2.12 checks whether an operation has any real implementation. A working decode kernel can hide a missing prefill kernel. This check follows placement across every rank. It reports the operation, shape, band, selected library, device miss when available and kernel library list. Restore the missing format or load a library covering that shape.

The planner marks a host assignment forced by missing device coverage. An intentional host assignment can use a reference row, including disk-backed n-gram lookup. Zero-copy weights use the device row. An unused reference oracle does not count. Declined optional and LoRA probes are skipped. The upstream debug flag `--debug-accept-reference-kernels` changes refusal to a warning. CPU-only serving, conversion and graph inspection keep their existing checks.

Kernel plugins cannot see the other libraries' final selections. A serving extension cannot access the placement plan before weights load. The engine owns both decisions.
