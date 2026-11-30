# rad0077: kernel-argument shadow for queue faults (RSC26)

**Status:** untested
**Plan item:** RSC26

## Summary

See SUMMARY.md. The setting is `--aql-karg-shadow on|off` (default off), a normal engine option: in a native config it is
`models.NAME.aql-karg-shadow: "on"`, sealed with the rest of the configuration, not an environment variable.

## Detail

- `--aql-host-kargs on|off` (default off; native key `models.NAME.aql-host-kargs: "on"`) calls `aql_force_host_kargs` before the
  device layer starts, so every queue's argument ring and recorded passes' argument blocks live in pinned host memory, the
  placement a card with a small PCI window gets. It is the A/B for a stale or torn argument slot; the card reads each
  launch's arguments over the link, which costs launch rate.

- `core/rad_core.h`, `core/config.cpp`: the `Config` field, the parser (`on` or `off`, anything else is refused), the help
  and explain entries. `tests/config_test.cpp`: the option inventory and a parse test.
- `core/engine_bringup.cpp`: before the first device call, `aql_set_karg_shadow` carries the setting to the device layer.
- `core/device/device.h`, `core/device/aql.cpp`: a queue made while the flag is set allocates its shadow; the two places a
  dispatch's arguments are written into the queue's ring (an issued dispatch, a played chained dispatch) copy them; the
  fault report (`report_running`) compares the slot the packet reads with the copy.
- A recorded pass's argument block lives outside the ring and is not shadowed; the report says so.

## HDP flush, as read from the code (`core/device/aql.cpp`)

The same code path serves gfx1100 and gfx1201: a card whose BAR spans its VRAM keeps the argument ring in VRAM and the
host writes it through the BAR; `host_writes_out` (store fence, then a write to the driver's HDP flush register when the
card gives one) runs in front of every doorbell (`publish`, and `PlayRun::ring` for played passes). A card that gives no
flush register logs a warning and chained launches keep the packet processor's acquire. Nothing in the code is specific
to an architecture. The code comment records the R9700 as the card where an unflushed slot read stale arguments within a
microsecond or two of the doorbell.

## Outcome

Not run on cards. Built in the `tier-karg-shadow` experiment with rad0076.
