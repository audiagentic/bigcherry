# RSC35 candidate conversion and native admission evidence (2026-12-05)

Unpublished Qwen4-35B-A3B checkpoint `849378c8db0d4537b7c6731738147378729d8920`; converter checkout `dcf2c4f95c5873cdba5de13efb5d6c9a49195cdb`; build plan `c2823e1ac9e6931a692d8c0b40f39991`, ABI47.

Converter reported 22,149 weights, 54.83 GiB weight payload and 248,077 vocabulary tokens. Container size 58,882,686,976 bytes; independently recovered SHA-256 `67a2851666f030e4542354a69355fff58a2dd1bb288eb3c6282b3d3fcc546d2b`. Original wrapper receipt absent; recovered hash is not wrapper exit evidence. Matched rad-info metadata and recipe commands exited 0. Routed group128 rotated INT8, FP8 PLE n-gram and other encodings are present.

R9700 gfx1201 under exclusive card lease: all eight matched libr4d H256/GQA8/page4 prefill, decode, gated and gated-Hadamard rows passed for BF16 and INT8 KV. Row selftests are not full inference or performance evidence.

## Admission defect

Original r9700.yaml sets host-system-reserve: 0.2. Matched bc-serve explain returns 2 (strict protocol or snapshot identity validation). Raw sealed inspector returns 0, valid JSON, ABI47, protocol v3, matching YAML SHA-256 and resolution root. Its fractional reserve is refused by Sax::number_float in serving/v2/strict_json.cpp. native_fleet_config.cpp emits the authored subtree; host_kv_setting.h and configs/README.md explicitly support fractions.

Diagnostic local YAML with only reserve changed to 38,614 MiB (ceil of 20% of measured 193,067 MiB) passes explain. Retains 40 GiB host-pool ceiling, 4096 context, one sequence, BF16 KV, spec0 and no helpers. No production or memory safety change; not measured model loading.

Follow-up: inspector-specific handling of contract-authorized fractional reserve, retain finite/range, duplicate, depth, size, UTF-8, integer range, snapshot and typed field checks. Add sealed inspector-to-owner regression; preserve integer-only canonical manifest parsing. Permanent fix, model load, XTX, quality, helper and throughput gates remain pending. Another agent held the all-GPU release measurement lease. Raw evidence remains in existing RSC35 work root; no host YAML or model payload tracked.
