# rad0151_admission_wake

**Status:** validated
**Plan item:** RUM79

## Summary

Retry a queued whole restore when free blocks or reclaimable room increase. Keep the retry guard while neither changes.

## Outcome

The host regression passes. The 27B card run restored 28,672 cached tokens while another request was still decoding.

## Detail

### Host regression

The scheduler fixture uses the real KV manager and prefix cache. It injects
one declined restore while two requests decode. With unchanged room the next
step makes no second attempt. When the shorter request finishes, its blocks
become cache-only while free blocks do not increase. The original guard left
the waiter queued. The new guard retries while the second request still runs.

### Three-card 27B check

Free blocks fell from 1,139 to 1,073 while reclaimable blocks grew from 1,139 to 2,896. The waiter retried before the longer request finished.

[Card evidence](../../../../docs/evidence/2026-12-29-rum79-radiance-2140/window.md)
