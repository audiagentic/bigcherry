# bc-radiance-2050.0.0

BigCherry on Radiance `v2.5.0` (upstream `e96d7d3f0f51`).

## Radiance 2.5.0

BigCherry now builds on upstream Radiance 2.5.0 (from 2.4.1). The serving patches and components are re-fitted to it, and the libraries for gfx11 and gfx10.3 cards build upstream's new shared kernels.

**Checked on hardware**

- Kernel self-tests show no failure that is new in 2.5.0.
- Qwen3.8-Flash-Next on four GPUs, DeepSeek-V4.1-Flash (IQ2) with helper cards, Qwen3.8-27B with tensor parallel 3 and Qwen4-35B (no converter bridge) start, answer and stop cleanly.

**Known limitations**

- Flash-Next, against 2.4.1 in the same session: long-prompt prefill is about 1% slower and time to first token about 1% longer. Decode speed is level.
- Qwen4-35B refuses one long test prompt as a prompt injection, as it did on 2.4.1.

**Changed**

- Start-up no longer revalidates stored plans because of version or digest changes alone. Stored plans are resealed once on the first start.
- The Qwen4 converter bridge and an obsolete lab fixture patch are retired.
