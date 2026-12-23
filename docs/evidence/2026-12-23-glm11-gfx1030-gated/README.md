# Gated E4M3 on RX 6900 XT

Flash-Next selects the gfx1030 gated helper row for 2xtx-rdna2-head, 2xtx-rdna2-tail, 2xtx-rdna2-tail-combine, tp2xtx, 4gpu and 4gpu-bf16i8. These measurements isolate the kernel. They do not measure end-to-end speed or change placement.

## Paired check

Use GPU3 under its lease at 272 W and 2000 MHz maximum SCLK. Load installed 2120.6.0 and the candidate locally, look up `gated_had_quant_fp8_bc` in each and run their ordinary launch callbacks on the same stream. Each BF16 row contains 640 gate and 640 up values. The largest batch covers 4096 tokens times ten routes. For each height in gated.csv use a continuing MT19937 stream seeded with 5, with a random sign and magnitude bits 0x3800 plus the next draw modulo 3200. Zero the first 256 entries and set entry 159 to −1.

Compare all E4M3 codes, FP32 scales and optional BF16 outputs as bytes, including padding initialized to 0x11. Exercise SiLU with and without output and sigmoid with and without output with three padding elements per row. Time contiguous SiLU without optional output. Capture 100 calls per graph for each implementation, alternate order each round, warm up with one replay and time four replays with HIP events. Discard two rounds and report the median of 15 in microseconds per launch.

The first implementation passed the gated comparison. Sharing the packer changed the six input kernels too. A separate width-768 UE8M0 check at 2048 rows rose from 10.355 to 10.577 microseconds, so that version was held back.

## Final result

Sharing the rotation and the E4M3 conversion leaves all four group-32 functions identical to release 2120.6.0. The binary comparison found 865 common functions and descriptors, of which only the two group-128 input functions changed. Removing the generated collective unit removed 1388 entries. The four new gated kernels and their descriptors add eight entries. Each uses 24 VGPRs or 25 with chaining, zero spills and zero private bytes. Timing and value checks use the ordinary launch, as selected by the registry.

All 216 gated cases matched byte for byte. Median gated time fell 3.86–29.06% across 54 heights. At 10, 40 and 80 routes the paired medians in microseconds were 4.1112 to 3.9449, 4.1513 to 3.9704 and 4.3384 to 4.0823. At 40960 routes they were 297.6250 to 237.2925.

The retained input row at width 2560 matched every byte at 43 heights in three paired runs (input.csv). The largest increase in the median paired difference was 0.0019 microseconds at seven rows, within the measured run variation. The PCIe correctable error counter stayed at zero.
