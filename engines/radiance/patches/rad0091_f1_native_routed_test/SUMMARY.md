# rad0091_f1_native_routed_test

**Status:** untested
**Plan item:** RUM19

## What it does

Adds the bounded BF16 external-route native MoeQ host test and whole-core CMake registration. Selected only by the F1 experiment.

## Why

Exercise real libref/libavx provider resolution and native context issue, with an independent bit-exact libref oracle and mutation-sensitive checks. Libavx numerical agreement is non-gating; finite deterministic issue and comparison with its unmutated control are checked.

## Upstream

Local RUM19 test. No production arithmetic changes or device qualification.
