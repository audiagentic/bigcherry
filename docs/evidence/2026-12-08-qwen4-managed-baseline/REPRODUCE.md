# ENG11 portable experiment-arm reconstruction

This is a card-free configuration generator for the recorded DFlash2 depth-3 **experimental** 200.229 engine pure-decode tokens/s case. It prepares comparison arms but neither installs a model nor runs a GPU; an identical config alone cannot reproduce the private prequeue engine.

The historical measured heat seed has SHA256 `c7bd580a7a17e85e638015d5d1095352b499716b3e1178ebde14db5600f6d8cf`. The model input and heat **bytes** must be independently supplied. Invoke the maintained, already-existing four-arm generator with the measured values:

```sh
python3 tools/lab/radiance/qwen4-multigpu/prepare_arms.py \
  --output <fresh-output-dir> --model <model-file-relative-to-model-root> \
  --heat <measured-heat-seed-file> \
  --expected-heat-sha256 c7bd580a7a17e85e638015d5d1095352b499716b3e1178ebde14db5600f6d8cf \
  --split 128,128 --host-pool-mib 45056 --helper-budget-mib 1024 \
  --context 8192 --depth 3 --histogram-off --helper-small-rows 16
```

These numeric settings are captured historical inputs, **not new defaults or recommended tuning constants**. The optional generator arguments preserve previous output when omitted. The expected SHA256 is checked *before* creating the output directory; mismatch refuses rather than silently running with different heat. The output `arms.json` records source heat digest, selected row class and histogram setting.

Use `whole-helper.yaml` as the experimental whole-expert plus helper arm; `width-local`, `whole-local` and `width-helper` are matched controls. Validate the live resolved memory plan (the historical host pool resolved to 17099 MiB), owner SHA `edd9b2afbddae1ab503b7d3fbf1d25945234d4acd662a99d10685c36d41346e0`, graph row winners, DFlash2 U2 draft weights, selected helper native prequeue and exact GPU/driver/toolchain binaries before timing. The generator does not bind ports or card indices to a specific host, build an IQ8R container, or prove runtime equality.

Card-free tests: `tools/tests/lab/test_qwen4_whole_expert_arms.py` tests the existing default output and the measured-input override, including negative mismatched-heat and invalid-row scenarios. The missing native IQ8R M16 prequeue caller is separate from this config-generation slice.
