# rad0106_moe_route_observer

**Status:** validated
**Plan item:** RHP24

## Summary

A second per-layer callback in the remote-MoE plugin table, beside `layer_needed`. For a layer the plugin does not retain in the graph, `route_observer(self, layer)` may name a read-only op the plugin provides; the MoE block declares it with the layer's geometry (reading the routed expert ids) and issues it once per pass after the router. A plugin that returns NULL, or a table without the field, changes nothing.

## Outcome

Written as an upstream proposal: three files of engine change (ABI header, plugin registry, MoE block) and one test fake, nothing model- or consumer-specific. Qualified by the moe-remote component's route collector (RHP24).

## Detail

Why: pruning a layer's mailbox ops from the graph also removes the only place its routes were counted, so the helper placement's route histogram could not coexist with the pruned graph. The observer lets a plugin keep a counting-only op in a layer it dropped, without the engine learning what is counted. Retire unchanged to the archive when upstream takes the extension point.
