# Candidate profiles

These YAML files are experiments. Check the [deployment guide](../../../docs/guides/RADIANCE_EXTENSIONS.md)
for the required build and [config conventions](../README.md) before use.

From the checkout, compare the two Nano placements offline.

```sh
cfg=layouts/radiance/test
PYTHONPATH=tools python -m bigcherry feature-report --diff \
  "$cfg/nemochonk-tp3-pair.yaml" "$cfg/nemochonk-tp3-three.yaml"
```

The intended change is the dense FFN split. Keep expert ownership fixed.
Add `--model-root "$MODEL_ROOT"` to check the declared pack. A missing
output-head variant cannot be substituted with another pack for a paired run.
Use a matched native explain and the existing leased trial before promotion.

## Qwen4 expert helpers

`qwen4-tp2-xtx-iq8r-r9700-helper.yaml` and `qwen4-tp2-xtx-iq8r-r9700-6900xt-helpers.yaml` add expert helpers to the two
XTX layout. Both measured [slower than the two XTX alone](../../../docs/evidence/2026-12-23-qwen4-helper-layouts/README.md).
Their heat file is `layouts/radiance/heat/qwen4-tp2-iq8r.rank0.heat`. `@layouts/heat/NAME` finds it in the
`heat/` folder beside the layout's own folder.

## Lab layouts

Variants of shipped serving configs to try and time; none ships. Each file says what it changes (`variant-of`, `differs`)
and authors no VRAM budget: the planner derives them.

    tools/lab/radiance/step-split.sh BUILD layouts/radiance/test/NAME.yaml OUT

| Layout | Question |
|---|---|
| `glimmer15-tp3-iq8r-bf16i8-short2` | [Glimmer drafting checks](../../../docs/evidence/ENG22-law/README.md) with three drafts from two concurrent decoding sequences. |
| `flashnext-4gpu-load` | [Adaptive drafting up to four tokens](../../../docs/evidence/ENG22-law/README.md) with helper lanes of 5 and 32 rows and the production power profile. |
| `flashnext-4gpu-no-tail` | What the RX 6900 XT tail contributes to `flashnext-4gpu`. |
| `qwen4-r9700-iq4r-2xtx-helpers` | Whether two XTX expert helpers beat the R9700 alone (IQ4R). |
| `qwen4-r9700-iq8r-2xtx-helpers` | The same with IQ8R. Needs `iq8r` in gfx1100's `formats` (`archs.yaml`). |
| `qwen4-tp2-xtx-iq4r-r9700-helper` | Whether an R9700 expert helper speeds the XTX pair. |

The Qwen4 layouts name no expert heat file: no Qwen4 heat ships. Add one before the run, measured with
`qwen4-multigpu/measure_heat.py` (raw counts, kept under `<work-root>/heat/`):

    python3 tools/lab/radiance/arm_yaml.py --base NAME.yaml --out ARM.yaml --set x-bigcherry.handoff.heat=FILE

State on 2026-12-17: all four pass `bc-serve explain` (native admission only, no card). `explain` derives no budgets and
does not check helper formats, so whether each one plans is known only from a start.
