# Native device-owned weight tables: bounded qualification (2026-12-08)

## Build and fixture

Source: Radiance `63965a4e`, main `ae82e3a40`, with the opt-in whole-expert composition and rad0102 (patch SHA256 `976f43c8f81930647d5e8e7e926b20018c0f815e81dfd640385b04141e14da78`). The patch applied cleanly and a second application was idempotent. Against the historical native core source, the composed core, ABI and common architecture headers differed in only `core/engine.cpp` and `core/runtime/ctx.cpp`; these and `issue.cpp` were recompiled and replaced in the pinned core archive. The historical private fixture was recompiled. This is not a full current-main build.

The R9700 static-generation fixture, under exclusive GPU lease, exited zero: capacity 1 and 8 each passed 16/16 numerical cases, 3/3 invalid requests, 4/4 cancellations and one reopen. Independent engine-join comparisons had zero relative L2 and maximum absolute error. Fixture replay hashes `1a82cef9b092cf83` and `3afa9ca4cd724483` matched the earlier proof. Executable SHA256 `75be14b77c9147d668b3788c325f8bf6e059a2ec041c2c23086f6a887910553b`; libr4d plugin SHA256 `d03964c49a5521c26394d8595fa748a63a7329dae071f982ec6ff82d79298b6e`. Raw fixture-log SHA256 `4d6df021860745a5e72cfc92c734e24d54d4c793d97b4ec9684dc4aaef69b13e`.

## Matched serving worker-only screen

The historic M16 prequeue worker was rebuilt against the patched core archive (worker SHA256 `a30cadb5b3af13ccb56757439812fd22e767405f03c8c60fe145c442dedfb185`). Only the worker changed; the original experimental whole-expert engine, kernels and owner executable remained fixed. Independent fresh runtime, cache and work roots; verified baseline file digests. Qwen4 IQ8R DFlash2 depth 3, two XTX ranks, R9700 helper, no P2P, 1024 MiB helper budget, 336 experts on five of 40 layers. Both arms matched the owner map, memory plan and rank-zero graph. Both matched all 512 historical token IDs and top-20 log probabilities exactly. Both stopped cleanly.

See `summary.json` for the single paired measurement: pure decode 194.711 versus 194.520 tok/s; finite wall 185.628 versus 185.505 tok/s; 193 pure decode steps and identical acceptance 0.5475. No regression detected in this one pair; not a promotion gate. No shipped configuration enables this patch. Managed caller, memory accounting, live generation turnover and full integrated build remain outstanding.

## Standalone package validation

Against the same upstream pin, the independent `native-device-weight-tables` experiment passed 44/44 patch composition checks; 64 Python tests and five subtests; 27 native package tests, including apply/idempotence and missing-anchor refusal. The initial native test invocation could not execute binaries in the default temporary directory; rerunning in the project scratch directory passed all 27. No production activation.
