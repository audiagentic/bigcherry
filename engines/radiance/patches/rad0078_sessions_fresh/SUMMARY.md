# rad0078_sessions_fresh

**Status:** validated
**Plan item:** RSC26

## Summary

GET /sessions is answered from a copy kept for five seconds per model (`core/server/front.cpp`, `kSessionsKeepNs`), with no sign
that it is a copy: the tier counters and every session's `idle_s` read up to five seconds old. A client measuring a restore
read "no restore" for a restore that had happened. Likely an upstream defect (the copy is reasonable for dashboard pages, the
silence is not). With this patch a reused answer carries `Age` (seconds, RFC 9111) and `X-Radiance-Age-Ms`, and `?fresh=1`
reads the engine now (and refreshes the copy).

## Outcome

Card-free: the reuse rule's test passes in a host build. Not run on cards.

## Detail

`Front::sessions_reusable` (front.h/front.cpp) holds the rule; `Front::forward` uses it and sets the age headers;
`tests/front_test.cpp` covers reuse within five seconds, expiry, a clock going backwards, `fresh=1` and `fresh=0`.
