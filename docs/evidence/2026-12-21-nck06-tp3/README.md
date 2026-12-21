# Nano TP3 preflight, 2026-12-21

[Deployment guide](../../guides/RADIANCE_EXTENSIONS.md) · [Single-card measurements](../2026-12-21-nck02-tp1-control/README.md)

Radiance 2.11.0 at 127f164786e107d2c93c7021d9711db1c06a4a43, serving-core plus
`nck06-tp3`. Target conversion SHA256
`d56c59dbd7310c4dac42d69878b84bea2504abb2f764d742548e9a3561c4da29`.

* Installed 2110.3.0 owner parsed both YAMLs with `explain`. [Tuning fields](ownership.json)
  are in pair, three order. Only the dense spans change in model settings. The expert
  partitioner needs even counts. 204 + 204 + 104 assigns every expert once.
* [Recording builder output](geometry.txt) covers pair then three, each with zero then three
  speculative tokens. Each count@offset is a rank-local interval. The synthetic architecture
  fixture exercises 72 sublayers and compares collective order and issue sizes across ranks. It does not load checkpoint
  bytes, execute a collective or establish numerical parity.
* Compiled the new gfx1100 GDP and elementwise translation units plus registry and linked
  libr3d-bc with cached component objects using no-undefined. Local SHA256
  `90f28797b5b5a241c773c736b6f4ba30a44f3804fc51f5d2491516ee6a626a67`.
  A clean matched build, runtime selection, missing-row audit and device tests are pending.
  The global lease was occupied. There are no TP3 throughput or capacity observations here.

To reproduce the CPU checks, set RADIANCE_SRC to a Git checkout containing the pin and run
`PYTHONPATH=tools python3 -m pytest -qs tools/tests/patch/test_nck06_tp3.py` with g++.
Verify that neither test skips. Check the [plan](../../planning/active/run-nemochonk-tp3/README.md)
for parity thresholds and promotion criteria.
