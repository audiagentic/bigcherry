# Helper route completeness (parked)

Plan item: RUM31
Status: parked; not built by any component and not called by serving
Owner: bigcherry lead
Question state: open
Canonical-state mutation: none

## Question

Can serving prove that every helper returned exactly the experts it was asked
for? Each helper's expected set of (token, slot, expert, weight bits) is derived
from the router output before the engine masks or injects anything, then checked
against what the helper claims.

Design and the reading of the production path: `docs/design/f3-native-route-completeness.md`.
Serving has no such check today. Production wiring was removed in 58ac80a75: it
swept every route on every layer and step with no consumer, and the product
never supplied its budget, so every remote-helper start was refused.

## Inputs

`route_sidecar.h` (the host library) and `mailbox_route_expected.h` (the
specification model), compiled against the moe-remote headers.

## Outputs

Pass or fail from four host tests: `run.sh OUT_DIR`.

## Runtime

GPU required: no
Real compilation required: yes (host C++ only)

## Safety

Do not import this from product code. It proves nothing about device visibility,
atomicity or transport.

## Disposition

Decided under RUM31: graduate into the engine-based helper path, or delete.
