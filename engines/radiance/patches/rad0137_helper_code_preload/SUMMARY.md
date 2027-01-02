# rad0137_helper_code_preload

**Status:** validated
**Plan item:** RSC57

## Summary

A program can load the code of its own kernels before the first launch; the Radiance helper does so before its lanes wait.

## Outcome

With the preload the large-lane hang of four small lanes occurred once in 19 starts of `flashnext-4gpu`, against 6 of 10 without it; the small-lane stall it does not cure is handled by rad0138. Shipped layouts use one small lane, where neither hang was seen. Record: `docs/planning/completed/run-serving-configuration/RSC57.md`.

## Detail

Without it, the weight-table patch kernel's module is loaded at its first launch, inside a large request, while the small lanes' kernels wait. On the RX 6900 XT the runtime's cache-invalidate packet for that load did not complete and the request never finished. Libraries loaded later are not covered.

The engine's records of a closed library stay, and another library can be mapped at its addresses. The preload skips those records. Before that (ENG29), one start of a layout with helpers in the engine ended without a message inside the preload, and another tried 987 kernels of closed libraries as its own.
