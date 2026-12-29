# Radiance in BigCherry

The source pin is **Radiance 2.14.0**. See the [candidate comparison](../../docs/evidence/2026-12-29-rum79-radiance-2140/window.md) for performance, accepted losses and release checks.

Radiance is BigCherry's primary engine. The [pinned build](recipes.toml)
adds AMD RDNA2 and RDNA3 kernel components, remote MoE helpers and narrow
engine patches alongside the RDNA4 engine kernels.

Current documentation:

- [Discover features, compare profiles and read native diagnostics](../../docs/guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
- [Components](components/README.md), [patches](patches/README.md), [conversion recipes](model-recipes/README.md) and [candidate profiles](../../layouts/radiance/test/README.md)

- [Radiance overview and best results](../../docs/reference/engines/radiance/README.md)
- [Flash-Next](../../docs/reference/engines/radiance/models/qwen3.8-flash-next.md),
  [27B](../../docs/reference/engines/radiance/models/qwen3.8-27b.md) and
  [35B-A3B](../../docs/reference/engines/radiance/models/qwen3.6-35b-a3b.md)
- [Patch and component catalogue](../../docs/reference/engines/radiance/ENHANCEMENTS.md)

The [dated lab history](../../docs/archive/radiance/LAB_HISTORY.md) preserves
previous measurements and investigations. It is not the current performance
or build reference.

## Upgrading from a 2.4.1 build

The first start on Radiance 2.5.0 reseals stored plans once. Against 2.4.1,
Flash-Next long-prompt prefill is about 1% slower and time to first token about
1% longer; decode speed is level.

## CI documentation changes

Changes confined to Radiance Markdown documentation do not need a native engine
build. The required PR `ci-pass` check still runs; kernel, patch and CMake
changes continue through the normal build and component-test gate.
