# Nano sparse BF16 K and INT8 V preflight

Radiance 2.11.0 plus serving-core and [nck04-sparse-i8](../../../engines/radiance/recipes.toml).
This experiment includes the TP3 patches and the sparse score pitch fix. The
[managed patch](../../../engines/radiance/patches/rad0127_nck04_sparse_i8/) adds one
R9700 sparse MQA row. Deployment defaults remain unchanged.

## Archived single-slot trial

The [original 1M trial configuration](nemochonk-r9700-1m-bf16i8.yaml.txt)
requires the opt-in rad0127 patch. The stock 2.12 architecture rejected the
packed cache during graph declaration on the R9700. In the separate TP3 quality
comparison, mixed cache missed all three targets against BF16 and showed no
speed gain. See [NCK04 results](../2026-12-22-nemochonk/README.md).
Keep the [BF16 1M candidate](../../../engines/radiance/configs/candidates/nemochonk-r9700-1m.yaml)
for stock builds. Revisit the archived experiment if the numerical path changes.

## Byte accounting

A selected slot holds 512 bytes of BF16 K, 256 signed value codes and eight FP16 scales.
Each lane expands eight values from a single group before the BF16 matrix product. Only the
trunk changes. Keep the indexer's 132-byte row and the draft core's 1,024-byte BF16 row.
Compute row size with `bc_kv_group_row_elems` and allocation with `packed_kv_block_bytes`.
The native helper alone does not interpret the packed layout.

At eight trunk layers and a 1,048,576-token session, the payload reduction is
8 × (1,024 − 784) × 1,048,576 bytes, or 1.875 GiB. The
[capacity estimates](../../design/nemochonk-nano-tp3-attention-rank.md) exclude paging,
recurrent state, workspaces and reserves.

## Reproduction

Set RADIANCE_SRC to a local checkout containing the pin and run the following from the repository root.

```bash
PYTHONPATH=tools python3 -m pytest -qs tools/tests/patch/test_nck06_tp3.py \
  tools/tests/patch/test_radiance_rad0048.py tools/tests/campaign/test_experiment_contract.py
```

The local run passed 191 tests and 19 subtests. Both mixed layouts passed 183 checks each,
including TP1 declaration, rejection of unsupported layouts, draft depth 0 and 3, group sizes,
zero attention ranks and collective schedules on the 72-sublayer fixture. The CPU test
compiles the value loader with host vector types, covers all 32 lanes, rewrites pages,
and compares sparse attention against independently expanded BF16 storage. It covers signed
codes, scale boundaries, a zero scale, invalid slots, an empty selection and a truncated row.
Compiled the reader for gfx1201 plus the registry, plugin declaration and libref objects.

## Device work pending

Use the [run guide](../../guides/RADIANCE_EXTENSIONS.md) with the experimental build.
Check selection of `kv_store_page16_b16i8` and `mqa_attn_sparse_h256_b16i8`. Compare the
device writer and reader to the reference on real pages. Run the same corpus through
BF16 and mixed caches with drafting disabled, then enable the BF16 draft core. Check page
reuse, prefix resume, verification and rejection. Follow [NCK04](../../planning/completed/run-nemochonk-tp3/NCK04.md)
for depth, retrieval and quality gates. No mixed-cache device results are claimed here.
