# Expert route record and replay diagnostic

This is the single managed package for VTP44's paired expert-route record and replay options. It preserves the full record format, replay validation, runtime and generic router kernel, while collapsing duplicate anchoring at eleven sites. No production source selects these opt-in diagnostics.

`--expert-route-record FILE` writes a route record after a complete, single-sequence prefill-only run. `--expert-route-replay FILE` admits and checks that record, then uses its selected expert IDs with the measured logits. Missing kernel support, mismatched metadata, incomplete use, and invalid document positions fail closed; the options cannot be used together.

Validation: compose `radiance-vtp44-evidence` and compare its materialised tree byte-for-byte with the original VTP44 diagnostic composition; run `patch-lint`, `patch-rebase-check`, the VTP44 card-free patch tests, and `patch-compose-check --source radiance-vtp44-evidence --only-patch rad0044_expert_route_record_replay --compile syntax`. Historical diagnostic evidence for the original packages is retained unchanged in the archive; it is not evidence for a new runtime promotion.
