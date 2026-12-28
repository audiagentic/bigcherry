# rad0147_rsc67_kv_trace

**Status:** untested

Records the shape of real KV cache traffic for offline replay (RSC67): one numbers-only text file per engine start under
`--kv-trace DIR`, stopped at `--kv-trace-max-mib`. Off by default; each hook is then one null test.
