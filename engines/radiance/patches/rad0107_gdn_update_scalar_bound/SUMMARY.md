# rad0107_gdn_update_scalar_bound

**Status:** untested
**Plan item:** RUM48

## Summary
Keeps the gdn recurrent update's early anchor bound (token count and accepted count) but checks it on wave-uniform scalar copies, which removes the vector spills Radiance 2.7.0 added to the anchor variants on gfx11.
