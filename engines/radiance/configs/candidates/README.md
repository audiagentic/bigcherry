# Candidate profiles

These YAML files are experiments. Check the [deployment guide](../../../../docs/guides/RADIANCE_EXTENSIONS.md)
for the required build and [config conventions](../README.md) before use.

From the checkout, compare the two Nano placements offline.

```sh
cfg=engines/radiance/configs/candidates
PYTHONPATH=tools python -m bigcherry feature-report --diff \
  "$cfg/nemochonk-tp3-pair.yaml" "$cfg/nemochonk-tp3-three.yaml"
```

The intended change is the dense FFN split. Keep expert ownership fixed.
Add `--model-root "$MODEL_ROOT"` to check the declared pack. A missing
output-head variant cannot be substituted with another pack for a paired run.
Use a matched native explain and the existing leased trial before promotion.

## Qwen4 expert helpers

`qwen4-tp2-xtx-iq8r-r9700-helper.yaml` and `qwen4-tp2-xtx-iq8r-r9700-6900xt-helpers.yaml` add expert helpers to the two
XTX layout. Both measured [slower than the two XTX alone](../../../../docs/evidence/2026-12-23-qwen4-helper-layouts/README.md).
Their heat file is `tools/lab/radiance/heat/qwen4-tp2-iq8r.rank0.heat`. A release bundle carries only the heat files that
shipped configs name, so from a checkout write a run copy that names the file by its full path
(`tools/lab/radiance/arm_yaml.py --set x-bigcherry.handoff.heat=...`).
