# rad0151_admission_wake

**Status:** untested
**Plan item:** RUM79

## Summary

Retry a queued whole restore when free blocks or reclaimable room increase. Keep the retry guard while neither changes.

## Outcome

The host regression passes. Promotion depends on a real RAM restore on cards.

## Detail

### Host regression

The scheduler fixture uses the real KV manager and prefix cache. It injects
one declined restore while two requests decode. With unchanged room the next
step makes no second attempt. When the shorter request finishes, its blocks
become cache-only while free blocks do not increase. The original guard left
the waiter queued. The new guard retries while the second request still runs.

### Card check before promotion

Use the three-card 27B with 65,536 KV tokens, a 49,152-token session limit
and overlap. Verify actual capacity first. Warm a 30,720-token conversation
and use unrelated prompts to drive it out of VRAM into RAM. With distinct
prefixes, run A (28,672 input, 512 output) and B (18,432 input, 4,096 output)
together, ignoring EOS. Once both decode, resubmit the warm prefix with a
suffix. Check a real decline followed by a successful retry after A finishes
and before B ends. At that retry the minimum free count must be no higher
than at decline and reclaimable room must have grown. Otherwise the old guard
could also have retried. Report cached tokens and compare greedy output with
the same request alone. Require activation, identity and second-model
regression evidence before promotion.
