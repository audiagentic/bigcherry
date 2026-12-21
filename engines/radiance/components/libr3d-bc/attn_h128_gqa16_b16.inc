// Packed H128 attention at the including unit's GQA (8 or 16). The shared
// packed prefill/decode templates and row layout are unchanged.
#define BC_B16I8_H128_ROW (128 / 16 * R4dKvBytes<RAD_KVQ_B16I8>::row16)
extern "C" int GQ_SYM(bc_rad_attn_prefill_h128_gqa, _b16i8)(const RadArgs* a, RadStream s) {
    R4DArgs r;
    const int rc = fill_paged_row(a, &r, 128, BC_B16I8_H128_ROW);
    if (rc != RAD_OK) return rc;
    return g8_prefill_launch<128, G8_P_OPT_128, 0, RAD_KVQ_B16I8>(&r, (hipStream_t)s);
}
extern "C" int64_t GQ_SYM(bc_rad_attn_decode_h128_gqa, _b16i8_scratch)(const RadArgs* a) { return g8_decode_scratch(a, 128, BC_B16I8_H128_ROW); }
extern "C" int GQ_SYM(bc_rad_attn_decode_h128_gqa, _b16i8)(const RadArgs* a, RadStream stream) {
    R4DArgs r;
    const int rc = g8_decode_common(a, &r, 128, BC_B16I8_H128_ROW);
    if (rc != RAD_OK) return rc;
    return g8_decode_launch<128, 0, 0, RAD_KVQ_B16I8>(&r, stream);
}
