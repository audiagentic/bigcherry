# rad0111_moe_route_report_opt_out

**Status:** validated
**Plan item:** none

## Summary

Adds `MoeQ::Config::report_routes` (default 1, behaviour unchanged).

## Outcome

Experimental recipe only; production promotion is separate. See PR #3160 for the scoped hardware evidence.

## Detail

When the flag is 0, skip the end-of-step routing report so a caller with its own counts and no heat engine avoids the core's per-pass flush copy and event.
