# rad0056_b16i8_kv

## Summary

Packed `bf16_i8` KV: BF16 keys and int8 values with an FP16 scale a group, on the Qwen3.8 and Qwen4-Exp trunk.
One package over the ABI44 KV contract (rad0048). It replaces rad0049 to rad0052.

## Outcome

Validated on the records carried over from those four packages.

## Detail

The runtime option `--kv-cache-dtype bf16_i8`, its planning, the typed store and reader kernels
(`bc_b16_prefill_impl.h`, `bc_b16_decode_impl.h`, `bc_kv_rows.h`), the H256 GQA6 and GQA12 geometries and the
declarations. The Qwen35 DFlash2 drafter keeps its native E4M3 cache over a packed trunk.

Retired with the old packages: the E4M3 (`fp8`) KV cache on Qwen4-Exp and the `bf16_fp8` layout. Qwen4-Exp now
refuses `fp8`; upstream's `fp8` for other models is unchanged. The ABI44 layout table (rad0048) still numbers
`bf16_fp8`, so the ids do not move; no model offers it and the option refuses it.

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B W8A8 on TP3 (two RX 7900 XTX and an R9700)
Model: Qwen3.8-Next-Flash HCBF16 on two RX 7900 XTX at TP2

Mechanics: Carried over from rad0049 to rad0052 without a new measurement: the composed Radiance 2.12 source with this package differs from the composition with those four only by the removed E4M3-value code, so the measured bf16_i8 code is the same text. The exact v2.2 production rebase at b6b8751cccb0e834a13ae9e5afca824ee9a487aa passed all 32 ordered packages. The seven-package replay fixture reapplied the chain byte-identically. RUM07 checked exact H256/GQA12/page4 registry linkage, 768/784 bytes per head, separate BF16 QSA storage and one trunk/MTP kv_attn group. Selected gfx1201 store, attention, registry and shape units compiled during RUM07.

Activation: Carried over from rad0049 to rad0052 without a new measurement: the composed Radiance 2.12 source with this package differs from the composition with those four only by the removed E4M3-value code, so the measured bf16_i8 code is the same text. VTP44 DEVICE-AB.md records 274 additional passing gfx1201 rows and no failed rows, including the B16 fused-versus-standalone GQA12 byte check. The historical gfx1100 diagnostic ran all 21 focused B16 selftest cases successfully after the inventory fix.

Identity: Carried over from rad0049 to rad0052 without a new measurement: the composed Radiance 2.12 source with this package differs from the composition with those four only by the removed E4M3-value code, so the measured bf16_i8 code is the same text. Historical rad0042 selftest and DEVICE-AB.md supply device row and store reference agreement. B16F8 and B16I8 deliberately use different V codecs. The historical VTP44 default-cache controls agreed at the KL scorer float floor with 100% top-1 on Flash-Next and 27B. See IDENTITY.md and EQUALITY-27B.md.

A/B: Carried over from rad0049 to rad0052 without a new measurement: the composed Radiance 2.12 source with this package differs from the composition with those four only by the removed E4M3-value code, so the measured bf16_i8 code is the same text. The historical VTP43/VTP44 27B long-corpus BF16-reference comparison measured mean KL 0.002685 for B16I8, 0.003228 for B16F8 and 0.004947 for FP8. Flash-Next TP2 serving and capacity are recorded in FLASHNEXT-AB.md. The Flash-Next KL in that A/B was inside the arithmetic-noise band.

[Historical sources and port checks](../../../../docs/evidence/radiance-latest-bump/RETAINED-KV-G4.md)
