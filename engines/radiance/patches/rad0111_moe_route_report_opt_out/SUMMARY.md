# rad0111_moe_route_report_opt_out

**Status:** untested
**Plan item:** none

Adds `MoeQ::Config::report_routes` (default 1, behaviour unchanged) and skips the end-of-step routing report when it is 0, so a caller with its own counts and no heat engine avoids the core's per-pass flush copy and event. Not run on a card.
