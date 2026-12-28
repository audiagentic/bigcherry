// Compare packed sparse MQA with independently materialised BF16 values.
// Tensor and argument helpers are supplied by the pinned ref_test.cpp.
int main() {
    constexpr int D = 256, H = 16, B = 16, M = 4;
    T q(RAD_BF16, {M, H, D}), dense(RAD_BF16, {2, 1, B, 2*D});
    T packed(RAD_U8, {2, 1, B, 784}), slots(RAD_I32, {M, 5}), len(RAD_I32, {M});
    T expected(RAD_BF16, {M, H*D}), result(RAD_BF16, {M, H*D});
    slots.n({31, -1, 0, 99, 16, 15, 16, 31, 0, 1, -1, -1, 100, 2, 3, 16, 0, 0, 0, 0});
    len.n({5, 3, 3, 1});
    for (int i = 0; i < M*H*D; ++i) q.set(i, float(i%23-11)/16);
    for (int epoch : {0, 1}) {
        for (int r = 0; r < 2*B; ++r) {
            auto* row = packed.mem.data() + r*784;
            for (int d = 0; d < D; ++d) {
                const float key = float((d*3+r+epoch)%17-8)/16;
                const int group = d/32;
                const float scale = group ? float(group + epoch)/64 : 0.0f;
                const int code = (d+r*7+epoch)%255-127;
                dense.set(2*D*r+d,key);
                dense.set(2*D*r+D+d,scale*code);
                const uint16_t k = f32_to_bf16(key), s = f32_to_f16(scale);
                std::memcpy(row+d*2,&k,2);
                std::memcpy(row+768+group*2,&s,2);
                row[512+d] = (uint8_t)code;
            }
            for (int lane=0; lane<32; ++lane) {
                auto decoded=nck_value_rad0127<true>(row,lane);
                assert(std::memcmp(&decoded, dense.mem.data()+r*1024+512+lane*16,16)==0);
            }
        }
        auto run = [&](T& kv,T& dst,const char* fmt) {
            A a;
            a.t(q).t(kv).t(slots).t(len).t(dst).i("M",M).i("heads",H)
             .i("head_dim",D).i("block_size",B).d("scale",0.0625)
             .s("dtype","bf16").s("kv_dtype",fmt);
            return ref_mqa_attn_sparse(a.get(),{});
        };
        assert(run(dense,expected,"bf16")==RAD_OK);
        assert(run(packed,result,"bf16_i8")==RAD_OK);
        assert(result.mem==expected.mem);
        assert(result.at(3*H*D+41)!=0);
        for (int i=0;i<H*D;++i) assert(result.at(2*H*D+i)==0);
        T short_row(RAD_U8,{2,1,B,783});
        assert(run(short_row,result,"bf16_i8")==RAD_E_SHAPE);
        assert(run(dense,result,"bf16_i8")!=RAD_OK);
    }
}
