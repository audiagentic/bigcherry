# rad0085_recorder

**Status:** untested
**Plan item:** MRC09

## Summary

Features register typed fields with a recorder (BigCherry's `engines/radiance/components/recorder`), and
`GET /admin/recorder/snapshot` returns them on request. Adding a feature's figures needs only a new provider. Two
providers exist: the host KV tier (rank 0; always registered, `host_on` false with zeros when the tier is off; capped
ticks and issued entries by the kind of step beside them) and the scheduler's published step counts and queue gauges.
Step-time histograms stay on `/stats`.

## Outcome

Card-free only: registry, wire format checked by the platform validator, and the route (operator access, API key,
model selection, a parked model is not woken, no cached or stored response). Not run on cards; its effect on decode and
prefill speed, with the route unused and used, is not measured, so it stays experimental.

## Detail

The registry and providers are built and frozen before the model is ready and live as long as the serving model. There
is no background collector, timer, step hook or per-request thread: nothing runs unless the route is requested. The
scheduler provider reads published state only. The largest possible snapshot size follows from the fixed declarations
and is logged at start; no other size limit is imposed.
