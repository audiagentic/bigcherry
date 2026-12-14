# Qwen4-35B-A3B

The [shipped IQ4R-V4 layout](../../../../../engines/radiance/configs/qwen4-tp2-xtx-iq4r.yaml) uses two RX 7900 XTX GPUs with DFlash2 speculative decoding and four configured sessions of up to 65,536 tokens. See [GPU layouts](../LAYOUTS.md).

## Performance

Current-release prefill and decode tokens/s, time to first token, concurrent throughput and output quality have not been verified for publication here. Report these separately with release, upstream pin, precision, hardware, workload, context, cache state and stream count.

Earlier measurements, including draft-depth and context-capacity tests on releases 2090.11.1 and 2090.13.1, are retained in [technical evidence](../../../../evidence/2026-12-14-qwen4-tp2-xtx-contexts/README.md). They do not qualify as current-release performance.
