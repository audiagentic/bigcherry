# rad0112_moe_gated_int8_only

## Summary

Radiance 2.10's fused gate_up expert op is declared only for int8 experts, so IQR experts take the unfused form again.

## Outcome

Card-free: `r3_native_helper_iqr_declare_test` fails without it on 2.10.1 (gfx1100 and gfx1201) and passes with it.

## Detail

`moe_gemm_q_gated` was declared for any cohort with `i8a8h` activations; IQR experts have that activation dtype but the op's
only row reads int8 codes, and the declaration is required. Drop the patch when upstream tests the format itself.
