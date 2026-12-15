# IQR helper expert rows against a host decode (RUM38)

Real Qwen4-35B IQ4R-V4 experts (layer/expert 0/0, 12/100, 39/255), gate/up and down, M = 1, 2, 3, 17, 64, 300, on one gfx1100
card and one gfx1201 card. Test `r3_native_iqr_worker_test` (PR #2909).

- 72 helper-row measurements: all inside the derived bound (worst max_err/bound 0.52), relative L2 against the host decode
  1.6e-3 to 1.75e-3, no unrouted non-zeros.
- The helper's loader and row give bit-identical output to the card's own library row loaded from its own hooks (rel_l2 0).
- The bound is a few percent of a typical value: it catches a wrong expert, unit or scale, not one wrong weight.
- Not covered: the handoff around the kernel (activation publish and quantisation, per-expert weighting and reduce, add into the
  residual). The output drift in docs/evidence/2026-12-15-qwen4-helper-layouts is therefore not explained by this kernel on
  these inputs.
