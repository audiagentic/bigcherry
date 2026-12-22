# rad0125_nck05_ownership

**Status:** validated
**Plan item:** NCK05

## Summary

Opt in to attention-free ranks and independent dense and shared FFN spans.

## Outcome

Serving core. Nano layout A passed the paired NCK07 gate across 16 documents.

## Detail

Keep the existing split for other plugins. See docs/guides/RADIANCE_EXTENSIONS.md for the qualification procedure.

### Promotion record

Tier: profile-evidence

Model: NemoChonk Nano 95B-A7B IQ8R with INT8 head, MXFP4 experts and BF16 KV on two gfx1100 XTX and one gfx1201 R9700.
Mechanics: Built and served on the 2.11 development chain. All five NCK patch tests pass with the 2.12 serving composition and pinned source 45bdf760b6269c60f172a84ff5cad84107717569. See docs/evidence/2026-12-22-nemochonk/README.md for development measurements and limitations.
Activation: Opt-in ownership accepted attention-free ranks and independent dense and shared spans. Ranks 0 and 1 each logged q=0, dense=6144 and shared=1536.
Identity: On 4202 teacher-forced positions both IQ8R placements agreed with the native BF16 reference on 96.86%. Both paired intervals include zero. With three draft tokens the first greedy difference was a near tie after 53 tokens. All three codes were recovered at 250000 cold tokens.
A/B: Same-build undrafted dense pair vs three at 150/150/212 reached 128.85 vs 129.47 solo and 353.91 vs 361.03 aggregate tok/s. At 164/164/184 on the dense pair, depth zero vs three at temperature zero reached 122.33 vs 183.63 solo and 320.58 vs 355.94 aggregate tok/s.
No-regression: Scoped to explicit Nano ownership. The host tests exercise legacy spans. Other models were not measured with this profile build.
