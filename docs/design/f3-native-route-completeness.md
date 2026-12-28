# F3 native expected-route completeness

Status: **dropped** (28 December 2026, plan item RUM31). Serving has no runtime expected-route check and none is planned.

The design derived, per helper, the routes the router chose and compared them with the route records before the helper's
result was used. Both sides of that comparison are written by the engine, so it says nothing about the helper's work:

- One publish kernel masks a route locally and writes it into the owning helper's request, by one predicate
  (`route_role`, `r3_moe_owner_has`); `route_count` is that pass's own counter.
- A helper refuses a route that is out of range, not held or given twice. Route-mark traps on a weight that differs from
  the router's, on a second route for a slot and on a request of another ticket. Results are positional.
- The publish kernel itself is checked on a card: `mailbox-publish-bench --complete 1` (`tools/lab/radiance`) shows that
  every slot is kept locally or is in exactly one helper's request.

No wrong or missing expert has been seen. The parked host library, model and tests were deleted; they and the full design
are in git history.
