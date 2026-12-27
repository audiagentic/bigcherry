# glimmer15-tp2-xtx-iq8r

This test layout uses 2 engine ranks. The [layout YAML](../../../../../../layouts/radiance/test/glimmer15-tp2-xtx-iq8r.yaml) gives the full configuration.
The [serving manifest](../../SERVING_MANIFEST.md) explains how the launcher checks the exchange providers.

## Settings

| Setting | Value |
|---|---|
| `server.kernels` | `libexchange_gfx11,libexchange,libr4d-bc,libr3d-bc,spechub_gfx11,libgeneric_gfx11,libgeneric,libr3d,libref` |
| `tp` | `2` |
| `tp-wire` | `exact` |
| `kv-cache-dtype` | `bf16_i8` |
| `max-num-seqs` | `8` |
