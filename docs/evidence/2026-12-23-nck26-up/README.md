# Eight outputs per lane for short expert batches

The Radeon RX 7900 XTX uses packed MXFP4 weights and half-precision
dot products on the short path. With at least 40 expected local rows each lane loads the input once per
group for eight independent outputs. Each column retains its scalar
reduction order. One workgroup emits eight groups of 32 quantized values.
The down projection still handles one output per lane.

## Why this variant

- [Concentration screen](concentration.txt) fixes 104 local rows and varies
  the number of active experts. The scalar up cost barely moved. Sharing
  weight loads across rows was a lower priority than reusing the input.
- [Forced prompt kernel](forced-wmma.txt) compares scalar (0) with WMMA (1).
  One differing byte on the first replay ruled out substituting the prompt
  kernel even where it ran faster.
- [Width screen](widths.txt) uses warm weights, with scalar, four and eight
  outputs numbered 0, 1 and 2. The 104-row up medians were 323, 201 and
  112 µs. Down timings are exploratory. Only up changes in this comparison.

## First build, superseded

Run the [public row comparison](../../../tools/lab/radiance/README.md)
with hipcc and [expert IDs](routes.txt). The one-token sample takes the
first token of the four-token batch. The 64-token sample repeats the
32-token routes. Weights and activations are synthetic. For each layout
compare both output planes including the unused tail. The timed interval
excludes the preceding 192 MiB cache displacement. The stress case checks
correctness only.

Use control 4255b2b92384ee82ba29d0d526e50244 and candidate
64a5ff791a39df2621841c2037a09733. Of 17,177 common gfx1100 symbols,
only the up function and its descriptor changed. The library added and
removed no symbols. The three composition and fixture tests passed.

The two dot functions have zero spills and zero private bytes. The LDS
check found no outstanding stores at barriers in 8,943 functions.
The arithmetic oracle passed products and both projection sizes. All
36 [public row comparisons](cold.txt) matched, including codes and scales.

|Tokens|Local rows|Pointer scalar µs|Pointer eight µs|Strided scalar µs|Strided eight µs|
|---:|---:|---:|---:|---:|---:|
|1|3|28.76|29.68|27.48|28.96|
|4|13|70.88|71.32|69.64|70.20|
|8|26|123.44|117.68|120.88|115.72|
|16|51|185.84|154.52|180.32|152.68|
|32|104|321.96|203.56|322.12|203.40|
|64|208|619.57|239.60|616.09|240.32|

On these recorded lists the two smallest batches cost up to 1.48 µs more. At 104 rows the
reduction is about 37%. A wider spread across experts limits reuse.
The generated 100-row pointer case is slower than the recorded 104-row
case. Route count alone is a poor predictor of this gain.

## First build on generated routes

The same build regressed at small sizes with synthetic assignments. The
pointer case at eight tokens added 19.24 µs. The generated routes were a
reason to reject the first build and group its independent weight reads.

|Tokens|Local rows|Pointer scalar µs|Pointer eight µs|Change|Strided scalar µs|Strided eight µs|Change|
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|3|32.36|32.32|-0.1%|31.12|33.00|+6.0%|
|2|4|38.68|41.32|+6.8%|37.04|40.92|+10.5%|
|3|13|87.80|95.92|+9.2%|87.80|95.76|+9.1%|
|4|10|80.80|86.96|+7.6%|80.84|86.08|+6.5%|
|5|21|121.32|136.72|+12.7%|120.92|137.36|+13.6%|
|8|25|138.52|157.76|+13.9%|140.28|158.96|+13.3%|
|16|51|205.68|217.68|+5.8%|202.68|217.36|+7.2%|
|24|70|269.32|270.76|+0.5%|265.08|270.36|+2.0%|
|32|100|342.08|299.72|-12.4%|332.48|297.76|-10.4%|
|48|143|469.97|367.28|-21.9%|468.25|367.08|-21.6%|
|64|187|574.25|403.72|-29.7%|615.61|403.61|-34.4%|

## Grouped load screen

The first binary interleaved each weight read with an immediate wait.
Moving the eight independent reads ahead of the arithmetic needed a
compiler scheduling barrier. In the isolated object all eight loads and
both activation loads precede the first vector memory wait. No hardware
workgroup barrier was added.

The [extended replay](replay.txt) starts with 50 recorded batches for
each of six sizes, then the original six batches. Sample without replacement
within each exact size from both NCK22 route files in capture order, with
NumPy default_rng(26), increasing size order. Only the token count and
expert IDs are retained. The compiled lab variant used the grouped kernel
at every size. These are pointer-table results over the first 300 batches.
Changes are paired per list, positive means slower. Each duration is the
median of 101 cold launches. The worst change is the largest paired increase.

|Tokens|Scalar µs|Grouped µs|Median Δ µs|Worst Δ µs|Median Δ %|Worst Δ %|
|---:|---:|---:|---:|---:|---:|---:|
|1|29.60|30.00|0.36|2.92|1.06|9.86|
|2|47.42|47.24|0.44|3.68|0.98|7.14|
|4|69.96|66.34|0.02|15.40|0.04|14.53|
|8|119.62|133.30|7.30|34.44|6.61|24.36|
|16|191.96|157.56|-34.24|8.12|-17.56|4.26|
|32|330.04|202.84|-130.18|-64.20|-38.20|-23.53|

The generated 16-token batch still took 219.92 µs, up from 206.68 µs.
At 24 it took 265.04 µs, down from 271.20 µs. The first cutoff kept the original scalar
kernel below 24 tokens and selected the grouped kernel at 24–64. This
selection uses the total batch size already known to the launcher. Reading
a local expert count back from the device would synchronize the stream.


## Superseded 24-token dispatch

Intermediate build f1aef4e3539a20cd243f5bc36e00d992 used grouped loads for 24–64
tokens. Relink its plugin with just the original grouped MXFP4 object
from 4255b2b92384ee82ba29d0d526e50244 for the scalar control.
The composed MXFP4 source differs only by the wide launch. The control
and candidate share 16,747 unchanged gfx1100 symbols. The only additions
are dot_decode_wide and its descriptor. All ten 128-bit loads (two input,
eight weight) occur before the first vector wait in the loop. Both scalar
kernels and the wide kernel have zero spills and zero private bytes.
The LDS check found no outstanding stores across 8,743 barrier functions.

All 636 [comparisons](final.txt) and the product and projection oracles
passed. Run the cold comparator on [replay.txt](replay.txt) with each table
form. Each form includes 300 sampled batches, six earlier lists, eleven
generated batches and a 32-token stress check. Only the 32-token sample
rows in these tables use the wide kernel. The others measure repeated
execution of the same scalar code.


### pointer tables

|Tokens|Scalar µs|Final µs|Median Δ µs|Worst Δ µs|Median Δ %|Worst Δ %|
|---:|---:|---:|---:|---:|---:|---:|
|1|29.56|29.74|-0.04|0.80|-0.20|4.51|
|2|47.10|47.20|-0.06|0.60|-0.13|2.46|
|4|69.36|69.22|-0.08|0.60|-0.11|1.03|
|8|118.02|117.90|0.08|0.60|0.07|0.46|
|16|190.88|191.26|0.16|1.20|0.08|0.63|
|32|329.56|202.46|-130.28|-67.08|-38.26|-23.32|

### strided tables

|Tokens|Scalar µs|Final µs|Median Δ µs|Worst Δ µs|Median Δ %|Worst Δ %|
|---:|---:|---:|---:|---:|---:|---:|
|1|28.76|28.70|-0.04|0.64|-0.15|2.78|
|2|46.68|46.20|-0.08|0.76|-0.17|1.19|
|4|69.08|69.12|-0.10|0.56|-0.13|1.13|
|8|117.86|117.66|-0.08|0.36|-0.06|0.28|
|16|190.92|190.32|-0.22|1.12|-0.11|0.60|
|32|331.23|201.64|-129.94|-66.12|-38.81|-23.64|

## Select by expected local work

The 24-token rule ignored the partition. The first 300 batches put the
crossover near 40 local rows. At declaration, the fused projection now
carries the full expert count as `experts_total`. The XTX launcher uses
`floor(routed_rows × cohort_experts / experts_total)`. Unknown or
inconsistent totals keep the scalar path. For 164 of 512 experts and ten
routes per token this first selects wide at 13 tokens. Actual counts vary
with the routing distribution.

For validation, select 50 distinct [held-out batches](holdout.txt) per
size in ascending token count order. Use the same source files in order,
deduplicate by the complete ordered list of IDs, exclude every earlier
sample, then use NumPy default_rng(40) without replacement. Force both
kernels at each size with the pointer table. All 350 pairs matched. The
totals sum each batch's median of 101 cold launches. Relative changes
compare the totals or individual paired lists as indicated.

|Tokens|Lists|Scalar total µs|Wide total µs|Total Δ %|Median Δ %|Worst Δ %|
|---:|---:|---:|---:|---:|---:|---:|
|9|50|6437.96|6364.68|-1.14|-0.64|16.07|
|12|50|7504.64|6765.92|-9.84|-8.04|11.54|
|13|50|8294.12|7889.12|-4.88|-3.60|11.38|
|14|50|8658.28|8150.72|-5.86|-6.70|9.90|
|16|50|9600.84|8280.12|-13.76|-13.66|4.18|
|18|50|10898.68|9348.52|-14.22|-13.49|-0.86|
|20|50|11393.84|9423.04|-17.30|-15.20|-2.82|

|Actual local rows|Lists|Scalar total µs|Wide total µs|Total Δ %|Median Δ %|Worst Δ %|
|---:|---:|---:|---:|---:|---:|---:|
|8–15|1|83.80|69.84|-16.66|-16.66|-16.66|
|16–23|6|640.48|606.68|-5.28|-7.73|12.75|
|24–31|39|5016.60|5002.24|-0.29|0.76|16.07|
|32–39|76|11441.68|10767.56|-5.89|-5.66|13.61|
|40–47|76|13008.96|12221.28|-6.05|-6.95|10.93|
|48–55|49|9425.48|8379.88|-11.09|-10.19|7.20|
|56–63|49|10464.28|9061.88|-13.40|-12.84|-1.39|
|64–71|40|9209.04|7395.36|-19.69|-18.16|-2.82|
|72–79|10|2464.60|1968.24|-20.14|-15.43|-11.63|
|80–87|4|1033.44|749.16|-27.51|-26.31|-20.67|


## Final build with the split-aware selector

Build 59b64fc34894f29a48409d2be5098cce includes the graph argument.
Both arms use that engine. Only the XTX library changes. The scalar
control was relinked as above against the new shared schema. The plugin comparison retained all
16,747 symbols byte for byte and added the wide kernel and descriptor.
No dot kernel spilled. All 8,743 functions with a barrier passed the LDS
check. The arithmetic oracle passed both dimensions and all products.

For the [paired medians](selector.csv), concatenate replay.txt and
holdout.txt as input to the cold comparator. Batches 1–306 are the
original replay, 307–656 the holdout, 657–667 generated, and 668 the
stress case, which has no cache displacement. All 1,336 cases matched.
The table uses the held-out sample where available, otherwise the
original 50 lists. The original 16-token sample separately measured
−18.06% and −18.36% median time change. The generated 16-token case
still lost 12.73 µs and 9.97 µs. The rule optimizes total recorded time
at each selected size. It cannot predict the exact local distribution.

|Tokens|Pointer total Δ %|Median Δ %|Worst Δ %|Strided total Δ %|Median Δ %|Worst Δ %|
|---:|---:|---:|---:|---:|---:|---:|
|1|-0.11|-0.29|3.72|-0.20|-0.13|2.55|
|2|-0.10|-0.21|2.13|-0.28|-0.32|1.19|
|4|-0.03|-0.09|1.11|-0.16|-0.12|1.26|
|8|0.04|0.04|0.44|-0.04|-0.03|0.65|
|9|-0.03|-0.01|0.50|-0.01|-0.03|0.55|
|12|0.06|0.03|2.15|-0.02|-0.04|0.85|
|13|-5.19|-4.10|11.41|-5.91|-4.50|10.62|
|14|-6.09|-6.68|9.78|-6.80|-7.39|8.39|
|16|-14.06|-13.05|3.54|-14.63|-14.54|3.90|
|18|-14.53|-13.87|-1.09|-14.86|-14.12|-1.40|
|20|-17.69|-15.49|-2.87|-17.85|-15.69|-3.49|
|32|-40.26|-38.31|-23.32|-40.50|-38.55|-23.97|

The previous build b17fade5 passed direct kernel tests but the engine
refused the new graph argument on every rank. The final build declares
the count as optional in the shared operation schema. The composition
test checks both declaration and use. Library SHA-256 values follow.

- Scalar `8556557046f22a8356f0ad01fd188f49b3a0d73dbd351e5b79922de2d7b40bf3`
- Candidate `812e0f05d04d29150ff479cd90e573b0f9b35c49f80e556d657e428e083d3175`
