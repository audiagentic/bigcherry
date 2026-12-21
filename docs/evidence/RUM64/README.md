# Radiance 2.12.0 preflight

At BigCherry `cc1f90bea`, the [coverage inventory](../../planning/active/patching-radiance-upstream/RUM64-coverage.md)
matches all 73 live patch directories. No engine changes landed since
`f0107d3d5`. The declared compositions cover 55 packages with 791 edits
on 108 files. Retain the inventory's investigations for every package,
including experimental arms. No retirement has been qualified.

## Source identity

Current-pin triage was clean. Codeberg tag object `f9fd1a6055f90c04cbc45a3f25fcf0190c6fa7c2`
peels to `45bdf760b6269c60f172a84ff5cad84107717569` (ABI 52).
A bounded 32-commit deepen restored all five ancestry checks. The 461
paths from Git match target triage exactly. It found 93 patch targets,
seven rewrite inputs and 30 manual anchors. No automatic repair was verified.

* Embed and vocabulary from `e96d7d3f` and the prefill header from
  `127f1647` have identical upstream blobs.
* In `r4d_gemm_i8a8.hip` since `127f1647`, six dispatch sites now use
  row eligibility without the occupancy budget. Keep the extracted narrow
  and split-K helpers unchanged. Check launch ordering separately with
  rad0113 and rad0114 before accepting the chaining change.
* In `r4d_gemm_iqr.hip` since `fb0b4a3c`, the new verify namespace and
  m64_part dispatch specialize six rows of trellis IQ6 with row-f32 scales.
  Compare aligned and fallback shapes, including the N=4096 wave change.
  Keep the owned dispatch pending overlay measurement. Neither origin
  record has advanced.

## Installed comparison arm

The bundled installer verified `bc-radiance-2110.11.0`. All 20 deployed
YAMLs match byte for byte. Gate E uses flashnext-4gpu, qwen27b-tp3-q8,
qwen4-tp2-xtx-iq8r and glimmer15-tp2-xtx-iq8r.

| Artifact | SHA-256 |
|---|---|
| Archive 79ce8c48 | b05c62011e62a52e2f39cd91e628eef2a2fc436a1301b88508827d294a1e15de |
| bc-release | a4d4df9dba92b9e2786b49625716c737fe732c87808f1ff8b11244b046ec19d8 |
| Engine | f76d326fb2f63436cd4c860ff72c79371a6dd21709c7f7926db60d7d91523756 |

Raw preflight reports use run `RUM64-cc1f90bea`. Runtime, quality and
paired performance remain unverified.
