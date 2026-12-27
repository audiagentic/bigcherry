# nemochonk-tp3-xtx

This production layout uses 3 engine ranks. The [layout YAML](../../../../../../layouts/radiance/production/nemochonk-tp3-xtx.yaml) gives the full configuration.
The [serving manifest](../../SERVING_MANIFEST.md) explains how the launcher checks the exchange providers.

## Settings

| Setting | Value |
|---|---|
| `server.kernels` | `libexchange_gfx11,libexchange,libr4d-bc,libr3d-bc,libr4d,libgeneric_gfx11,libgeneric,libr3d,libref,spechub_gfx11,spechub` |
| `tp` | `3` |
| `tp-wire` | `exact` |
| `kv-cache-dtype` | `bf16_i8` |
| `max-num-seqs` | `8` |
