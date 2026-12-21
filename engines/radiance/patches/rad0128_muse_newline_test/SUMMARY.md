# rad0128_muse_newline_test

**Status:** untested
**Plan item:** GLM02/RUM65

## Summary

Retain GLM02 window F from rad0122 after Radiance 2.12 adopted the parser fixes. The host chatparse test checks that two calls separated by a newline before the end marker leave content empty and preserve reasoning. No runtime edits.

## Outcome

The experiment applies to the pinned parser test. Host execution and the six GLM02 requests remain to be checked.

## Detail

Use the muse-newline-test experiment on the radiance source and run chatparse_test. The test expects two calls, the original reasoning and empty content.
