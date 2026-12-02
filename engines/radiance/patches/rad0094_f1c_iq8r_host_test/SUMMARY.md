# rad0094_f1c_iq8r_host_test

**Status:** untested
**Plan item:** RUM19

## Summary

Experimental first F1C cell: native external-route IQ8R quantised host execution on libavx, with independent scalar checks and a derived bound covering scaled-f32 accumulation, grouped BF16-code accumulation and final BF16 rounding.

## Outcome

Checks GU/down and gather against immutable weights and actual quantised activations; covers empty routes, M1/2/16/64/65, changed-route reuse, mutation reds and stale plane/scale refusal before reserve. Baseline: 1150 checks, two cases; all five mutations fail distinct named assertions. Uniform 1% coefficient-scale interval gaps are at least 0.211668% for GU and 0.194305% for down; isolated coefficient perturbations are not qualified. SiLU/quantisation themselves, W4, mixed classes, helper slots and all device/performance cells remain unqualified.

## Upstream

Local RUM19 native test only. No production source changes or promotion.

## Detail

See README.md for arithmetic derivation, mutation commands and admission limits.
