# rad0137_helper_code_preload

**Status:** untested
**Plan item:** RSC57

## Summary

A program can load the code of its own kernels before the first launch; the Radiance helper does so before its lanes wait.

## Outcome

Four small helper lanes still hang. The preload cures one of two forms. In 16 starts of `flashnext-4gpu` with four small lanes and the preload (4 of this patch, 12 of diagnosis builds) the large-lane hang did not occur; it had occurred in about half of the starts without it. The small-lane stall occurred in those starts too, including 1 of the 4 with this patch (61 s, then the reply completed). It is a separate, open fault of RSC57.

## Detail

Without it, the weight-table patch kernel's module is loaded at its first launch, inside a large request, while the small lanes' kernels wait. On the RX 6900 XT the runtime's cache-invalidate packet for that load did not complete and the request never finished. Libraries loaded later are not covered.
