# rad0111_moe_route_report_opt_out

## Summary

A flag on the MoeQ block config that turns the end-of-step routing report off. Default on, so every existing caller is unchanged.

## Outcome

Untested. The remote-MoE helper executor clears it behind an environment switch for an A/B; no result yet.

## Detail

Why: `rad_route_report` ends every MoeQ step and the core flushes the reported rows to a pinned host bank with a copy and an event on the compute stream. A caller that keeps its own counts and has no heat engine reading that bank pays the copy every step, and the copy into host memory waits for in-flight link writes. The opt-out removes both for such a caller.

Upstream shape: one config field (default on) and one early return; nothing consumer-specific.
