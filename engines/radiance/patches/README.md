# Radiance patches

Use [the package catalogue](../../../docs/reference/engines/radiance/ENHANCEMENTS.md)
for patch descriptions and the [feature report](../../../docs/guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
to compare native options, active packages, experiments and component settings.

From the checkout run `PYTHONPATH=tools python -m bigcherry feature-report --inventory --json`.
Check the production recipe separately from lifecycle state. When upstream
covers a patch, keep the capability ID, update its provider link and test
the actual composition. Follow the [bump checklist](../../../docs/reference/engines/radiance/BUMP_COUPLING.md)
and preserve the original package in the [archive](archive/ARCHIVE.md).
