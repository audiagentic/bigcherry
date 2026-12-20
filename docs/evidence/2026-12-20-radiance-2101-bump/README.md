# Radiance v2.10.1 bump: what was checked

`pin-bump v2.10.1` passed its build, component tests, card checks (libr3d-bc own rows and `had_quant_act_fp8`) and CPU smoke.

## IQR GEMM (libr4d-bc, gfx1201)

The owned unit took upstream 2.10's chain-wait order by hand, so it was proved with the unit harness
(`unit_harness.py run --family iqr --arch gfx1201`) against the release built on 2.9.0 (2090.34.0):

- output bytes: 656 cases compared, 0 differ; self-test failures 0 on both;
- replay, 144 points: 137 same, 5 faster (up to 45%), 2 slower by about 4% (one settled: warm N=6144 K=5120 M=256, whose
  cold point and neighbouring shapes are unchanged; one unsettled), 12 unsettled in all;
- resource records: 1055 kernels changed, 72 added, none removed (new upstream source).

## Upstream changes our recorded outputs picked up

- the decode down-projection switches to wider column tiles at fewer rows (24 and 120, was 200 and 480);
- `hc_read_e4m3` gives different output bytes for 24 of 240 cases (all 32 rows, E4M3 mix); all still match the reference;
- `had_quant_act_i8g` is now chained; the two gathers accept int8, uint8 and fp8.

## Not yet checked

Gate E needs the published release; compare it with 2090.34.0. `rad0077` (never validated, not built) no longer anchors.
