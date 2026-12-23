# qwen4-tp2-xtx-iq8r-r9700-helper

**Not recommended: measured slower than the two XTX alone.** Qwen4-35B-A3B IQ8R + DFlash2 tensor-parallel on the two 7900 XTX, with the R9700 as expert helper. Use [qwen4-tp2-xtx-iq8r](qwen4-tp2-xtx-iq8r.md) unless you are measuring helper layouts. Model: [Qwen4-35B-A3B](../qwen4-35b-a3b.md). Source: [`engines/radiance/configs/qwen4-tp2-xtx-iq8r-r9700-helper.yaml`](../../../../../../engines/radiance/configs/qwen4-tp2-xtx-iq8r-r9700-helper.yaml).

## Layout

The two XTX hold the dense weights and whole routed experts as in qwen4-tp2-xtx-iq8r; the R9700 (gfx1201, head of the heat order) computes experts the XTX pair does not keep. The RX 6900 XT is not used. The owner map is seeded from `tools/lab/radiance/heat/qwen4-tp2-iq8r.rank0.heat`. `handoff.prequeue` is `off`: with `auto` the helper start failed (RSC49).

The settings that differ from qwen4-tp2-xtx-iq8r are `x-bigcherry.helpers` and `x-bigcherry.handoff`; the rest, including the session and cache limits, is the same.

## Performance

23 December 2026, a radiance 2.12.0 build, stock power ([record](../../../../../evidence/2026-12-23-qwen4-helper-layouts/README.md)). Decode step for one stream: 18.1 to 20.5 ms against 10.9 to 11.3 ms without the helper; four streams 291 to 384 tok/s against 535 to 585. Depth check 5 of 5 at 262,144 tokens.
