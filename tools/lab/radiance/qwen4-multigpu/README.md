# Qwen4 multi-GPU placement screens

Owner: RSC35 / RUM36 expert placement qualification. These card-free lab tools compare hypothetical whole-expert ownership maps using global routing-count histograms, explicit rank boundaries and budget/cost constraints. They are not serving configuration generators or latency predictors.

- `layer_placement.py` searches prefix placements under a budget and layer cap using an independent-route proxy.
- `route_capped_placement.py` retains the reference seed's per-layer quotas and screens placements against a remote-route fraction cap. Optional validation heat checks generalisation.

Inputs are native padded histogram files (128 layers of uint32 counts per expert), model dimensions and explicit cost or cap parameters; use each script's `--help` for CLI syntax. The route-capped screen also needs a reference seed. Outputs are scratch seed files and JSON reports, never production state. Supply a fresh output path under the owning experiment's artifact directory; the tools write the requested file. No GPU or live service is required. Marginal counts do not identify correlated top-k routes or decode timing. Treat all outputs as candidate screens only; native admission, correctness and matched serving measurements are required before promotion. Retire or graduate the tools under the owning qualification plan.
