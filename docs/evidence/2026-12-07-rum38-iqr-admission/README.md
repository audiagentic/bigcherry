# RUM38 S2: the IQR expert reaches the helper planner (2026-12-07 AEDT)

Card-free. Before (release 2050.8.0, `bc-serve explain` of a scratch layout, `scratch-r9700-xtxhelpers.yaml`: the R9700 the engine, the two 7900 XTX the
helpers, Qwen4 IQ4R-V4): `bc-serve: memory.helper_budgets_mib: an expert has no device layout size`. The planner asked `describe_expert` for the stored
form, which knew W4NL64, IQ8R and IQ2_XXS only, so an IQR expert had no size and no helper budget could be derived.

After (this change): `describe_expert` recognises the IQR-V4 encoding by its plane roles (`codes` u4, `scale` f32 a row, `trellis` a 2^k table,
`trellis.mad`, `scale.col`, transform `fwht128`) and gives it `MOE_FMT_IQR` with the table bits as layout id; `moe_backend.h` (S1) sizes it from the five planes;
`archs.yaml` lists `iqr` for gfx1100 and gfx1201; the serving contract's `ExpertFormat` enum takes `iqr` (schema and field reference regenerated with the
generator, byte-identical before the change). `experts_test` (the owner-map unit test, built and run offline) checks on an IQR container fixture: the
description, the device size (gate+up [256,128] 82,956 bytes, down [128,128] 74,252), acceptance by a backend listing `iqr` on gfx1100 and gfx1201, refusal by
one that does not (also gfx1030, whose formats do not list it), and refusal of a trellis table that is not a power of two.

Not done here, by design: the helper's GPU path (upload of the five planes, the `moe_gemm_iqr` op through the helper, S3) and any measurement. The `bc-serve
explain` after-state needs a release that carries this change; run the same command on it and expect per-card budgets for the two XTX instead of the line above.
