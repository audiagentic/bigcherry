# rad0126_nck06_nemochonk promotion evidence

Model: NemoChonk Nano 95B-A7B IQ8R with INT8 head, MXFP4 experts and BF16 KV on two gfx1100 XTX and one gfx1201 R9700.
Mechanics: Built and served on the 2.11 development chain. All five NCK patch tests pass with the 2.12 serving composition and pinned source 45bdf760b6269c60f172a84ff5cad84107717569. See docs/evidence/2026-12-22-nemochonk/README.md for development measurements and limitations.
Activation: Nano rank 2 logged q=16 gdp=4@20 dense=0@12288 shared=1024@3072 experts=184@328. All ranks reported 258 mover dispatches without host transfers.
Identity: On 4202 teacher-forced positions both IQ8R placements agreed with the native BF16 reference on 96.86%. Both paired intervals include zero. With three draft tokens the first greedy difference was a near tie after 53 tokens. All three codes were recovered at 250000 cold tokens.
A/B: Same-build undrafted dense pair vs three at 150/150/212 reached 128.85 vs 129.47 solo and 353.91 vs 361.03 aggregate tok/s. At 164/164/184 on the dense pair, depth zero vs three at temperature zero reached 122.33 vs 183.63 solo and 320.58 vs 355.94 aggregate tok/s.
No-regression: Scoped to explicit Nano ownership. The host tests exercise legacy spans. Other models were not measured with this profile build.
