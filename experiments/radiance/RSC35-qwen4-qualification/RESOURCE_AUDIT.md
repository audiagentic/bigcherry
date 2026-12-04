# RSC35 resource declaration audit

These tools propose candidates; the native owner remains admission authority.
No device facts or owner allocations may be inferred from this analytical model.

Fixed review defects:

- `capacity.py` CLI context 400000, sequences 8 and KV budget 30 GiB defaults were hand-picked. All three are now required operator inputs.
- `fit_context.py` reserve 512 MiB, cap 400000 and alignment 4096 defaults were hand-picked. Current main already requires these function and CLI inputs and has no 24576 MiB per-card or eight-sequence ceiling. The newer shared-pool calculation and independent authored cap are preserved. Measured per-rank room is still required.
- `kernel_gate.py` timeout 180 seconds was an execution-budget guess. The lease owner must now supply it explicitly.

Remaining exact source-declaration work (needs model/native owner decision):

| File | Literals still requiring a runtime layout/config binding |
| --- | --- |
| `capacity.py` | `ROWS`: bf16 1024, i8 516, i4r 260, i6r 388, fp8 512, k6_v4 352, fp8_v4 400, bf16_fp8 768, bf16_i8 784 elements; these model `rad_kv_row_elems` at H256 and must be read from the matched native layout declaration. |
| `capacity.py` | Context ceiling 1048576; TP choices 1/2; spec default/limit 3; trunk full layers 10, routed layers 40, GDN layers 30; experts 256, expert projection factors 3/2048/512, quant group128 and 2-byte scale. Bind to verified model configuration and encoding declaration. |
| `capacity.py` | Page granularity 4; QSA block key 128 BF16 values per four tokens replicated by TP; GDN dimensions 32/128/128 with four-byte state; convolution dimensions 16/32/128, four taps and two-byte storage; QSA tail four tokens; PLE three-gram, four taps, dilation3, HC4x2048, token IDs four bytes and BF16 two bytes. Bind to matched runtime layout/state requirements, including MTP additions. |
| `fit_context.py` | TP2, i8, spec3, page4 and 1048576 model ceiling; lower alignment bound/multiple4. These duplicate the analytical model above. Replace with native layout/model declarations together rather than independently guessing. |
| `kernel_gate.py` | Eight H256/GQA8/page4 BF16/i8 rows are the exact bridge inventory, not memory estimates; no remaining resource budget default. |
| `plan_gate.py` | Exact checkpoint contract: 22149 logical weights, 41 layers (0..40), 256 experts, GU1024x2048, down2048x512, group128 BF16 FWHT encoding and 20992 routed projections. These validate this pinned model rather than allocating resources; bind to the verified model/plan declaration before generalizing. |

GiB/MiB powers and byte-width/algebra factors are unit conversions, not budget policy.
Tests intentionally supply synthetic owner inputs; they grant no runtime admission.
The existing model constant guard is not evidence of measured memory availability.
Until the listed layout bindings exist these scripts remain analytical only.
