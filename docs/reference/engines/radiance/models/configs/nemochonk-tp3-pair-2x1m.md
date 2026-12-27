# nemochonk-tp3-pair-2x1m

This test layout uses 3 engine ranks. The [layout YAML](../../../../../../layouts/radiance/test/nemochonk-tp3-pair-2x1m.yaml) gives the full configuration.
The [serving manifest](../../SERVING_MANIFEST.md) explains how the launcher checks the exchange providers.

## Settings

| Setting | Value |
|---|---|
| `server.kernels` | `libexchange_gfx11,libexchange,libr4d-bc,libr3d-bc,libr4d,libgeneric_gfx11,libgeneric,libr3d,libref` |
| `tp` | `3` |
| `tp-wire` | `exact` |
| `kv-cache-dtype` | `bf16` |
| `max-model-len` | `1048576` |
| `max-num-seqs` | `2` |
