# rad0106_moe_route_observer promotion evidence

Model: Qwen4-35B-A3B IQ8R width-helper (2 x 7900 XTX engine, R9700 head helper, 5 of 40 layers owned)
Mechanics: card-free patch-package tests (apply, anchors, idempotence), patch-lint, and the plugin-struct mirror test with rad0002 plus rad0106 applied.
Activation: with the route histogram on, the engine prints "remote graph layers 5/40" and the moe_route_observe op counts the 35 dropped layers; the histogram is non-zero in all 40 layers with one identical total per layer.
Identity: chosen token IDs identical in all 4 prompts, both dev launches against both base launches; chosen-token logprob difference at most 0.08.
A/B: decode with the histogram on, ABBA dev/base/base/dev: dev 204.8 and 203.3 tok/s, base 187.7 and 187.7 tok/s (+8.6%). See docs/evidence/2026-12-09-rhp24-route-observer/README.md.
