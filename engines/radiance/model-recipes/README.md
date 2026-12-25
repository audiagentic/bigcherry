# Radiance conversion recipes

These files describe conversion choices. They do not establish which weights
are present in a particular converted container. Review the output head,
activation scales, draft head and tokenizer before comparing profiles.

From the checkout run `PYTHONPATH=tools python -m bigcherry feature-report --container "$PACK"`
on the resulting RAD file. The reader checks bounded metadata only. Confirm
actual encoded tensors with the matched Radiance tools and follow the
[deployment guide](../../../docs/guides/RADIANCE_EXTENSIONS.md).
Keep new layouts under [layouts/radiance/test](../../../layouts/radiance/test/README.md) until qualified.
