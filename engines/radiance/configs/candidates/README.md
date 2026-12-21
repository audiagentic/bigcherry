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
