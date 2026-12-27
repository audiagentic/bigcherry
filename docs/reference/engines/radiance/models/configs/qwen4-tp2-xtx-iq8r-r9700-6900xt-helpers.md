# qwen4-tp2-xtx-iq8r-r9700-6900xt-helpers

This test layout uses 2 engine ranks. The [layout YAML](../../../../../../layouts/radiance/test/qwen4-tp2-xtx-iq8r-r9700-6900xt-helpers.yaml) gives the full configuration.
The [serving manifest](../../SERVING_MANIFEST.md) explains how the launcher checks the exchange providers.

## Settings

| Setting | Value |
|---|---|
| `server.kernels` | `libexchange_gfx11,libexchange,libr4d-bc,libr3d-bc,libgeneric_gfx11,libgeneric,libr3d,libr3moe_gfx11,libref` |
| `tp` | `2` |
| `tp-wire` | `exact` |
| `kv-cache-dtype` | `i8` |
| `kv-cache-tokens` | `1048576` |
| `max-num-seqs` | `8` |
