# RUM25: why the provider row was slower than the private W4 path (2026-12-05)

Base: Radiance 2.4.1, branch head 98bd5ed36. The two-layer device-tables fixture, provider row and private path
alternating in one process; every cell bit-exact. Figures are provider time / private time. A/A is within 0.1% or so.

- The slowdowns are real: 60 to 180 samples a cell, confidence intervals clear of the A/A spread.
- gfx1030, dropped routes: the provider row writes zeros for dropped rows and the private kernel returns. Without the
  write, rows 4/8/32 go from +0.89/+0.59/+0.45% to +0.05/+0.15/-1.15%.
- gfx1201 and gfx1030: the rest is in the down projection only; gate/up is equal or faster.
- Ruled out: -ffp-contract=off (identical machine code), code-object descriptors (differ only in kernarg size and
  instruction prefetch size), inner-loop alignment (no effect), the inner loop itself (not longer in the provider).
- Cause on gfx1201: the provider kernel's signature (four class structs by value and a run-time class choice; 78
  against 30 SGPRs). The same arithmetic with the private kernel's flat two-class signature, compiled in the provider
  unit, takes the down kernel's gap on a one-row request from +0.60 us to +0.08 us.
- In the helper nothing reads dropped rows (the reduce kernels read down results only through the route inverse, which
  holds placed routes only; the native gather is sized there and never launched). Engine ranks feed the same row to the
  native gather, so a skip would have to be a helper-only caller flag with the fill as default.

Not zero: with both changes, dense rows 4 stays +0.25 to +0.32% and dropped rows 1/2/4 +0.20 to +0.46% on gfx1201.
Decision: the private down path is kept; nothing is rerouted or removed. The flat signature and the flag were trial
builds only and are not in the source.

Could still be deleted while the private down path stays, subject to the owner's approval for kernel removal: the
sweep-only W4 rows forms (output-lane, quad, row-lane in `moe_lane_gemm.h`, `moe_lane_rows_stock_replay.h`, and their
launch sites in `moe_remote_gpu.h`). Routing gate/up to the provider row would remove no source, because the private
kernel template remains for down.

## gfx1201, round 1 (provider as built, and without the zero fill)

base:
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu2 dense cells=540 unequal=0
  rows   1 n=90 provider 1.0057 [1.0052,1.0062]  A/A 0.9998 [0.9991,1.0004]
  rows   2 n=90 provider 1.0067 [1.0061,1.0077]  A/A 0.9999 [0.9993,1.0004]
  rows   4 n=90 provider 1.0091 [1.0081,1.0100]  A/A 1.0003 [0.9996,1.0011]
  rows   8 n=90 provider 1.0036 [1.0025,1.0045]  A/A 0.9998 [0.9988,1.0020]
  rows  32 n=90 provider 1.0062 [1.0055,1.0065]  A/A 0.9997 [0.9991,1.0006]
  rows 512 n=90 provider 1.0001 [0.9999,1.0002]  A/A 1.0001 [1.0000,1.0002]
gpu2 dropped cells=540 unequal=0
  rows   1 n=90 provider 1.0135 [1.0126,1.0147]  A/A 0.9996 [0.9990,1.0003]
  rows   2 n=90 provider 1.0101 [1.0094,1.0110]  A/A 0.9992 [0.9985,1.0002]
  rows   4 n=90 provider 1.0136 [1.0124,1.0146]  A/A 0.9993 [0.9982,1.0002]
  rows   8 n=90 provider 0.9958 [0.9943,0.9965]  A/A 1.0010 [0.9996,1.0023]
  rows  32 n=90 provider 1.0083 [1.0079,1.0097]  A/A 0.9990 [0.9983,1.0006]
  rows 512 n=90 provider 1.0000 [0.9998,1.0001]  A/A 1.0001 [1.0000,1.0001]
```

nofill:
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu2 dense cells=540 unequal=0
  rows   1 n=90 provider 1.0047 [1.0042,1.0056]  A/A 0.9998 [0.9994,1.0003]
  rows   2 n=90 provider 1.0058 [1.0052,1.0065]  A/A 1.0000 [0.9996,1.0007]
  rows   4 n=90 provider 1.0066 [1.0056,1.0081]  A/A 0.9997 [0.9988,1.0010]
  rows   8 n=90 provider 1.0012 [1.0005,1.0020]  A/A 1.0015 [1.0001,1.0024]
  rows  32 n=90 provider 1.0050 [1.0038,1.0058]  A/A 1.0002 [0.9995,1.0010]
  rows 512 n=90 provider 0.9998 [0.9998,1.0000]  A/A 1.0001 [1.0000,1.0002]
gpu2 dropped cells=540 unequal=0
  rows   1 n=90 provider 1.0093 [1.0089,1.0099]  A/A 0.9999 [0.9992,1.0004]
  rows   2 n=90 provider 1.0071 [1.0063,1.0085]  A/A 0.9998 [0.9992,1.0005]
  rows   4 n=90 provider 1.0088 [1.0076,1.0099]  A/A 1.0001 [0.9982,1.0010]
  rows   8 n=90 provider 0.9957 [0.9947,0.9976]  A/A 0.9991 [0.9973,1.0005]
  rows  32 n=90 provider 1.0005 [0.9997,1.0013]  A/A 0.9998 [0.9983,1.0006]
  rows 512 n=90 provider 1.0000 [0.9999,1.0001]  A/A 1.0000 [0.9999,1.0001]
```

## gfx1201, round 2 (66 samples a cell)

base:
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu2 dense cells=396 unequal=0
  rows   1 n=66 provider 1.0061 [1.0055,1.0066]  A/A 0.9993 [0.9990,0.9996]
  rows   2 n=66 provider 1.0073 [1.0070,1.0079]  A/A 0.9998 [0.9993,1.0007]
  rows   4 n=66 provider 1.0082 [1.0070,1.0091]  A/A 0.9997 [0.9981,1.0007]
  rows   8 n=66 provider 1.0033 [1.0021,1.0045]  A/A 1.0008 [0.9982,1.0022]
  rows  32 n=66 provider 1.0058 [1.0052,1.0070]  A/A 1.0004 [0.9990,1.0018]
  rows 512 n=66 provider 0.9998 [0.9998,1.0000]  A/A 1.0001 [0.9999,1.0002]
gpu2 dropped cells=396 unequal=0
  rows   1 n=66 provider 1.0130 [1.0117,1.0139]  A/A 0.9997 [0.9991,1.0001]
  rows   2 n=66 provider 1.0098 [1.0090,1.0108]  A/A 1.0002 [0.9989,1.0012]
  rows   4 n=66 provider 1.0139 [1.0130,1.0153]  A/A 1.0005 [0.9989,1.0024]
  rows   8 n=66 provider 0.9955 [0.9943,0.9968]  A/A 0.9998 [0.9985,1.0005]
  rows  32 n=66 provider 1.0094 [1.0085,1.0108]  A/A 1.0000 [0.9977,1.0013]
  rows 512 n=66 provider 0.9999 [0.9997,1.0002]  A/A 1.0003 [1.0001,1.0004]
```

align:
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu2 dense cells=396 unequal=0
  rows   1 n=66 provider 1.0058 [1.0053,1.0066]  A/A 0.9997 [0.9992,1.0003]
  rows   2 n=66 provider 1.0058 [1.0055,1.0068]  A/A 1.0001 [0.9991,1.0008]
  rows   4 n=66 provider 1.0083 [1.0066,1.0094]  A/A 1.0006 [0.9998,1.0021]
  rows   8 n=66 provider 1.0040 [1.0028,1.0046]  A/A 0.9999 [0.9989,1.0010]
  rows  32 n=66 provider 1.0053 [1.0046,1.0065]  A/A 0.9995 [0.9986,1.0008]
  rows 512 n=66 provider 0.9999 [0.9998,1.0001]  A/A 1.0001 [1.0000,1.0003]
gpu2 dropped cells=396 unequal=0
  rows   1 n=66 provider 1.0130 [1.0125,1.0135]  A/A 0.9994 [0.9988,1.0000]
  rows   2 n=66 provider 1.0105 [1.0093,1.0112]  A/A 0.9994 [0.9985,1.0005]
  rows   4 n=66 provider 1.0134 [1.0126,1.0152]  A/A 0.9993 [0.9975,1.0009]
  rows   8 n=66 provider 0.9957 [0.9946,0.9966]  A/A 1.0015 [0.9992,1.0027]
  rows  32 n=66 provider 1.0090 [1.0072,1.0113]  A/A 0.9987 [0.9971,1.0000]
  rows 512 n=66 provider 1.0000 [0.9998,1.0002]  A/A 1.0001 [0.9999,1.0003]
```

flat:
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu2 dense cells=396 unequal=0
  rows   1 n=66 provider 1.0003 [0.9997,1.0007]  A/A 0.9996 [0.9990,1.0008]
  rows   2 n=66 provider 0.9992 [0.9986,1.0003]  A/A 0.9997 [0.9990,1.0007]
  rows   4 n=66 provider 1.0032 [1.0023,1.0041]  A/A 1.0001 [0.9990,1.0011]
  rows   8 n=66 provider 0.9997 [0.9988,1.0010]  A/A 1.0003 [0.9985,1.0015]
  rows  32 n=66 provider 0.9992 [0.9984,1.0003]  A/A 0.9994 [0.9989,1.0006]
  rows 512 n=66 provider 1.0000 [0.9998,1.0000]  A/A 1.0001 [1.0000,1.0003]
gpu2 dropped cells=396 unequal=0
  rows   1 n=66 provider 1.0040 [1.0027,1.0046]  A/A 1.0001 [0.9995,1.0008]
  rows   2 n=66 provider 1.0037 [1.0027,1.0043]  A/A 1.0002 [0.9995,1.0012]
  rows   4 n=66 provider 1.0064 [1.0053,1.0073]  A/A 0.9994 [0.9983,1.0006]
  rows   8 n=66 provider 0.9935 [0.9924,0.9948]  A/A 1.0006 [0.9991,1.0016]
  rows  32 n=66 provider 1.0067 [1.0049,1.0078]  A/A 1.0000 [0.9992,1.0016]
  rows 512 n=66 provider 1.0000 [0.9999,1.0001]  A/A 1.0003 [1.0000,1.0004]
```

flatnofill:
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu2 dense cells=396 unequal=0
  rows   1 n=66 provider 1.0006 [0.9999,1.0011]  A/A 1.0002 [0.9995,1.0008]
  rows   2 n=66 provider 0.9994 [0.9989,1.0003]  A/A 1.0006 [0.9998,1.0012]
  rows   4 n=66 provider 1.0025 [1.0016,1.0044]  A/A 1.0000 [0.9984,1.0011]
  rows   8 n=66 provider 0.9995 [0.9987,1.0004]  A/A 1.0001 [0.9988,1.0016]
  rows  32 n=66 provider 1.0006 [0.9995,1.0014]  A/A 0.9998 [0.9986,1.0003]
  rows 512 n=66 provider 1.0001 [0.9999,1.0002]  A/A 1.0001 [1.0000,1.0003]
gpu2 dropped cells=396 unequal=0
  rows   1 n=66 provider 1.0041 [1.0032,1.0048]  A/A 1.0002 [0.9995,1.0009]
  rows   2 n=66 provider 1.0020 [1.0008,1.0031]  A/A 1.0007 [0.9992,1.0013]
  rows   4 n=66 provider 1.0046 [1.0037,1.0055]  A/A 1.0011 [0.9984,1.0019]
  rows   8 n=66 provider 0.9917 [0.9906,0.9925]  A/A 0.9987 [0.9977,1.0004]
  rows  32 n=66 provider 1.0015 [0.9995,1.0035]  A/A 0.9997 [0.9975,1.0021]
  rows 512 n=66 provider 0.9999 [0.9997,1.0001]  A/A 1.0003 [0.9999,1.0004]
```

## gfx1030 (as built, then without the zero fill)
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu3 dense cells=1080 unequal=0
  rows   1 n=180 provider 0.9998 [0.9997,1.0002]  A/A 0.9996 [0.9994,0.9999]
  rows   2 n=180 provider 1.0013 [1.0011,1.0014]  A/A 1.0000 [0.9999,1.0002]
  rows   4 n=180 provider 1.0020 [1.0019,1.0021]  A/A 0.9999 [0.9997,1.0000]
  rows   8 n=180 provider 1.0020 [1.0017,1.0024]  A/A 0.9999 [0.9995,1.0004]
  rows  32 n=180 provider 0.9906 [0.9904,0.9907]  A/A 0.9998 [0.9997,0.9999]
  rows 512 n=180 provider 1.0001 [0.9991,1.0012]  A/A 1.0006 [0.9997,1.0017]
gpu3 dropped cells=1080 unequal=0
  rows   1 n=180 provider 0.9927 [0.9923,0.9929]  A/A 0.9997 [0.9993,0.9999]
  rows   2 n=180 provider 0.9967 [0.9956,0.9985]  A/A 1.0000 [0.9984,1.0014]
  rows   4 n=180 provider 1.0089 [1.0083,1.0095]  A/A 0.9999 [0.9997,1.0001]
  rows   8 n=180 provider 1.0059 [1.0053,1.0063]  A/A 1.0003 [0.9997,1.0009]
  rows  32 n=180 provider 1.0045 [1.0043,1.0046]  A/A 0.9998 [0.9997,0.9999]
  rows 512 n=180 provider 1.0003 [0.9994,1.0015]  A/A 1.0020 [1.0009,1.0027]
```
```
# median of per-sample ratios [95% bootstrap CI]; provider = provider row / mean(private,private2); A/A = private2 / private
gpu3 dense cells=540 unequal=0
  rows   1 n=90 provider 0.9991 [0.9988,0.9994]  A/A 0.9994 [0.9992,0.9997]
  rows   2 n=90 provider 1.0016 [1.0013,1.0018]  A/A 0.9998 [0.9996,1.0002]
  rows   4 n=90 provider 1.0035 [1.0033,1.0038]  A/A 0.9997 [0.9995,1.0001]
  rows   8 n=90 provider 1.0008 [1.0004,1.0013]  A/A 0.9993 [0.9987,1.0000]
  rows  32 n=90 provider 0.9894 [0.9893,0.9895]  A/A 0.9998 [0.9997,1.0000]
  rows 512 n=90 provider 0.9999 [0.9980,1.0012]  A/A 0.9992 [0.9978,1.0004]
gpu3 dropped cells=540 unequal=0
  rows   1 n=90 provider 0.9915 [0.9913,0.9921]  A/A 0.9996 [0.9992,1.0000]
  rows   2 n=90 provider 0.9825 [0.9810,0.9834]  A/A 0.9975 [0.9963,1.0004]
  rows   4 n=90 provider 1.0006 [1.0004,1.0009]  A/A 1.0000 [0.9999,1.0003]
  rows   8 n=90 provider 1.0019 [1.0010,1.0027]  A/A 0.9993 [0.9990,1.0002]
  rows  32 n=90 provider 0.9885 [0.9884,0.9887]  A/A 0.9997 [0.9996,0.9998]
  rows 512 n=90 provider 1.0008 [0.9995,1.0026]  A/A 1.0030 [1.0007,1.0038]
```

Raw runs, traces, code objects and the trial build script are under <work-root>/runs-keep/rum25-gpu2-20261205 and rum25-gpu3-repeat-20261205.
