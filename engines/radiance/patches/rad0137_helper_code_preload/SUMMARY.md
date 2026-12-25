# rad0137_helper_code_preload

**Status:** untested
**Plan item:** RSC57

## Summary

A program can load the code of its own kernels before the first launch; the Radiance helper does so before its lanes wait.

## Outcome

In 6 starts of `flashnext-4gpu` with four small helper lanes, the large-lane hang did not occur with the preload; it had occurred in about half of the starts without it. The small-lane stall of RSC57 still occurred and is a separate fault.

## Detail

Without it, the weight-table patch kernel's module is loaded at its first launch, inside a large request, while the small lanes' kernels wait. On the RX 6900 XT the runtime's cache-invalidate packet for that load did not complete and the request never finished. Libraries loaded later are not covered.
