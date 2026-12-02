# BigCherry

BigCherry builds and tests inference engines for AMD GPUs. The focus is
**Radiance on mixed-generation Radeon systems**: an RDNA4 card can run the
model while RDNA2 and RDNA3 cards handle selected experts.

## What BigCherry adds

- **AMD kernels:** additional matrix, attention, quantisation and reduction
  kernels for RDNA2, RDNA3 and RDNA4.
- **Remote experts:** run selected parts of a mixture-of-experts model on
  helper GPUs, with placement that accounts for each card's memory and bandwidth.
- **Serving:** pick a model and GPU layout, check that it fits, and keep a
  record of the configuration that ran.

See [what each patch and component does](docs/reference/engines/radiance/ENHANCEMENTS.md).
The catalogue distinguishes validated packages from experiments and diagnostics.

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See the Radiance layouts and v2.4.1 benchmarks](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
