# Radiance in BigCherry

The source pin is **Radiance 2.14.0**. See the [candidate comparison](../../docs/evidence/2026-12-29-rum79-radiance-2140/window.md) for performance, accepted losses and release checks.

Radiance is BigCherry's primary engine. The [pinned build](recipes.toml)
adds AMD RDNA2 and RDNA3 kernel components, remote MoE helpers and narrow
engine patches alongside the RDNA4 engine kernels.

Current documentation:

- [Discover features, compare profiles and read native diagnostics](../../docs/guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
- [Components](components/README.md), [patches](patches/README.md), [conversion recipes](model-recipes/README.md) and [candidate profiles](../../layouts/radiance/test/README.md)

- [Radiance overview and best results](../../docs/reference/engines/radiance/README.md)
- [Models, their layouts and context lengths](../../docs/reference/engines/radiance/models/README.md)
- [Patch and component catalogue](../../docs/reference/engines/radiance/ENHANCEMENTS.md)

The [dated lab history](../../docs/archive/radiance/LAB_HISTORY.md) preserves
previous measurements and investigations. It is not the current performance
or build reference.

## CI documentation changes

Changes confined to Radiance Markdown documentation do not need a native engine
build. The required PR `ci-pass` check still runs; kernel, patch and CMake
changes continue through the normal build and component-test gate.
