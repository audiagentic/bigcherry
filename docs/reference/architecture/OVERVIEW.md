# BigCherry architecture

BigCherry builds pinned inference engines with AMD-specific extensions.
[Radiance](../engines/radiance/README.md) is the active engine. The
[llama.cpp overlay](LLAMACPP_OVERVIEW.md) is deprecated.

## Radiance

- **Build:** [recipes](../../../engines/radiance/recipes.toml) select the
  upstream pin and patch sets. [Components](../engines/radiance/ENHANCEMENTS.md)
  supply kernel libraries, remote expert workers and serving tools.
- **Install:** CI packages the engine, runtime libraries and configs.
  [bc-release](../build/RELEASES.md#installing-a-release) verifies and
  installs the bundle for its exact release tag.
- **Serve:** the operator selects a native YAML config. `bc-serve`
  resolves the GPU layout, checks memory, supervises the engine and
  helpers, and writes a [serving manifest](../engines/radiance/SERVING_MANIFEST.md)
  as a record of the start.
- **Validate:** [testing](../testing/README.md) separates build checks,
  device correctness and measured performance. See [run evidence](../../evidence/)
  for the exact build and workload behind a result.

Current work and decisions live in [planning](../../planning/).
Historical designs and measurements remain in the [archive](../../archive/).
