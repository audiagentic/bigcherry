# rad0106_moe_route_observer

Upstream proposal: a route observer beside `layer_needed` in the remote-MoE plugin ABI.

Proposed text for the upstream issue: "A plugin that drops a layer's hand-off ops with `layer_needed` has no way to still see that layer's routed expert ids (for placement statistics). We propose an optional `route_observer(self, layer)` returning the name of a read-only op the block declares and issues once per pass after the router, for layers the plugin does not retain. It adds one optional table field, one query function and about twenty lines to the MoE block; a NULL field is the current behaviour."
