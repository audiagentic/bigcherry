# rad0044_expert_route_record_replay

**Status:** diagnostic
**Plan item:** VTP44

## Summary

The VTP44 diagnostic adds `--expert-route-record FILE` and `--expert-route-replay FILE` together. Record writes each token's selected experts for routed trunk layers; replay forces the recorded expert IDs while computing weights from the measured run's logits. Both options are off unless explicitly selected. Manifest fields are `engine.tuning.expert_route_record` and `engine.tuning.expert_route_replay`.

## Outcome

Combined managed package replaces the two diagnostic packages, with the same composed source bytes. Record and replay were qualified as diagnostics separately on Flash-Next (2026-11-20); those immutable historical results remain in the archived package evidence. The new package identity has not been requalified on hardware.

## Detail

VTP44's input, output, fail-closed validation, per-document digests, one-sequence prefill admission, per-layer coverage, recorded-ID lookup, and replay kernel are unchanged. The 11 identical upstream anchors are now authored once, reducing the two packages' 49 edit records to 38 in 16 files. Retired inputs remain in `patches/archive/` for provenance; this single package is the only composed owner.
