template<int GQA, bool Gated>
static int packed_decode(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<256, GQA, 4, R3DH_D_OPT>(a, &r, 784);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gate{};
    if constexpr (Gated) {
        const int err = gate_quant_args(a, r, &gate);
        if (err != RAD_OK) return err;
    }
    return decode_launch<256, GQA, 4, R3DH_D_OPT, 2>(&r, (hipStream_t)s, Gated ? &gate : nullptr);
}
extern "C" int64_t bc_packed_decode_scratch(const RadArgs* a) {
    return decode_scratch<256, 12, 4, R3DH_D_OPT>(a, 784);
}
extern "C" int bc_packed_decode(const RadArgs* a, RadStream s) {
    return packed_decode<12, false>(a, s);
}
extern "C" int bc_packed_decode_gq(const RadArgs* a, RadStream s) {
    return packed_decode<12, true>(a, s);
}
