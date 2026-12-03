// Measurement-only H13a fixed-cell execution. Delete with legacy executor at H5.
#include "legacy_lane_bench_contract.h"
#include "moe_remote_shm.h"
#include "moe_lane_common.h"
#include "moe_lane_gemm.h"
#include <charconv>
#include <iostream>
#include <memory>
#include <iomanip>
#include <filesystem>

namespace legacy_lane_bench {
// Enqueue with already validated geometry/caps; event batches do not requery
// attributes or occupancy between launches. Used only after explicit preflight.
template<bool TOKEN, Kernel FORM>
hipError_t enqueue_validated(const Parameters& p, const Geometry& g,
    hipStream_t stream, const uint8_t* aq, const float* as, const int32_t* sorted,
    const int32_t* off, void* const* code0, void* const* scale0,
    void* const* code1, void* const* scale1, uint16_t* out) {
    const uint32_t k1 = TOKEN ? p.k : p.k1;
    if constexpr (FORM == Kernel::W4H2) {
        const r3_moe_gpu::LaneShape shape{TOKEN ? uint32_t(p.k) : uint32_t(p.n0),
            uint32_t(p.top_k), 128, uint32_t(p.experts), 0, 0};
        hipLaunchKernelGGL((r3_moe_gpu::lane_moe_gemv_w4h2<TOKEN>), dim3(g.grid_x, g.grid_y),
            dim3(256), g.dynamic_lds, stream, aq, as, sorted, off, uint32_t(p.top_k),
            code0, scale0, code1, scale1, uint32_t(p.n0), uint32_t(p.n1),
            uint32_t(p.k), k1, g.a_stride, g.out_stride, out, g.part_pitch, shape);
    } else if constexpr (FORM == Kernel::OutputLane) {
        hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_outputlane<TOKEN, r3_moe_gpu::kOutputLaneRB>),
            dim3(g.grid_x, g.grid_y), dim3(r3_moe_gpu::kOutputLaneN), 0, stream,
            aq, as, sorted, off, uint32_t(p.top_k), code0, scale0, code1, scale1,
            uint32_t(p.n0), uint32_t(p.n1), uint32_t(p.k), k1, g.a_stride, g.out_stride, out, g.part_pitch);
    } else {
        hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_quaddpp<TOKEN, r3_moe_gpu::kQuadDppRB>),
            dim3(g.grid_x, g.grid_y), dim3(128), 0, stream,
            aq, as, sorted, off, uint32_t(p.top_k), code0, scale0, code1, scale1,
            uint32_t(p.n0), uint32_t(p.n1), uint32_t(p.k), k1, g.a_stride, g.out_stride, out, g.part_pitch);
    }
    return hipGetLastError();
}
// Shared preflight for the retained H06/H07 forms. Production: moe_remote_gpu.h:914-915 grids,
// :942-952 Quad16 GU, :973-983 OutputLane GU, :1080-1101 rows DOWN,
// :997-1005 GU GEMV, :1124-1132 DOWN GEMV. No executor is linked.
template<bool TOKEN, Kernel FORM>
hipError_t launch_skeleton(const Parameters& p, uint32_t block_lds,
    hipStream_t stream, const uint8_t* aq, const float* as, const int32_t* sorted,
    const int32_t* off, void* const* code0, void* const* scale0,
    void* const* code1, void* const* scale1, uint16_t* out) {
    if ((p.projection == Projection::GateUp) != TOKEN || p.kernel != FORM)
        return hipErrorInvalidValue;
    Geometry g; std::string refusal;
    if (!validate(p, g, refusal)) return hipErrorInvalidValue;
    const void* kernel;
    if constexpr (FORM == Kernel::W4H2)
        kernel = reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_gemv_w4h2<TOKEN>);
    else if constexpr (FORM == Kernel::OutputLane)
        kernel = reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_rows_w4_outputlane<TOKEN, r3_moe_gpu::kOutputLaneRB>);
    else kernel = reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_rows_w4_quaddpp<TOKEN, r3_moe_gpu::kQuadDppRB>);
    hipFuncAttributes attrs{};
    auto err = hipFuncGetAttributes(&attrs, kernel);
    if (err != hipSuccess) return err;
    if (attrs.sharedSizeBytes > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t dynamic_limit = attrs.maxDynamicSharedSizeBytes > 0
        ? static_cast<uint32_t>(attrs.maxDynamicSharedSizeBytes) : block_lds;
    int active = 0;
    // Precheck without querying occupancy for an impossible LDS request.
    Capabilities actual{block_lds, dynamic_limit, static_cast<uint32_t>(attrs.sharedSizeBytes),
                        1, static_cast<uint32_t>(std::max(attrs.maxThreadsPerBlock, 0)), true};
    if (!validate_caps(g, actual, refusal)) return hipErrorInvalidValue;
    err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, g.block, g.dynamic_lds);
    if (err != hipSuccess) return err;
    actual.active_blocks = static_cast<uint32_t>(std::max(active, 0));
    if (!validate_caps(g, actual, refusal)) return hipErrorInvalidValue;
    if constexpr (FORM == Kernel::W4H2) {
        const uint32_t k1 = TOKEN ? p.k : p.k1;
        gg::Capabilities caps{block_lds, dynamic_limit, static_cast<uint32_t>(attrs.sharedSizeBytes),
                              static_cast<uint32_t>(active), true, false};
        if (!std::holds_alternative<gg::Gemv>(gg::choose_stage(true, gg::Variant::W4H2, p.k, k1, 128, caps)))
            return hipErrorInvalidValue;
    }
    return enqueue_validated<TOKEN,FORM>(p,g,stream,aq,as,sorted,off,code0,scale0,code1,scale1,out);
}
// Retain compile coverage for every H06/H07 form; execution CLI is W4H2 GU only.
#define INSTANTIATE(T, F) template hipError_t launch_skeleton<T, Kernel::F>(const Parameters&, uint32_t, hipStream_t, const uint8_t*, const float*, const int32_t*, const int32_t*, void* const*, void* const*, void* const*, void* const*, uint16_t*);
INSTANTIATE(true, W4H2)
INSTANTIATE(false, W4H2)
INSTANTIATE(true, OutputLane)
INSTANTIATE(false, OutputLane)
INSTANTIATE(true, Quad16)
INSTANTIATE(false, Quad16)
#undef INSTANTIATE
} // namespace legacy_lane_bench


namespace legacy_lane_bench {
static int last_hip_status=0;
static void hip_check(hipError_t rc) {
    last_hip_status=int(rc);
    if(rc!=hipSuccess) throw std::runtime_error("HIP_"+std::to_string(int(rc)));
}
struct DevicePlane {
    uint8_t* base=nullptr;
    std::vector<uint8_t> initial;
    DevicePlane(const void* src,size_t n):initial(guarded(src,n)) {
        hip_check(hipMalloc(reinterpret_cast<void**>(&base),initial.size()));
        auto rc=hipMemcpy(base,initial.data(),initial.size(),hipMemcpyHostToDevice);
        if(rc!=hipSuccess){(void)hipFree(base);base=nullptr;hip_check(rc);}
    }
    ~DevicePlane(){if(base)(void)hipFree(base);}
    void close(){if(base){auto p=base;base=nullptr;hip_check(hipFree(p));}}
    void* data() const{return base+guard_bytes;}
    std::vector<uint8_t> read(bool immutable) const {
        auto b=initial;hip_check(hipMemcpy(b.data(),base,b.size(),hipMemcpyDeviceToHost));
        if(!guards_ok(b))throw std::runtime_error("CanaryCorruption");
        if(immutable&&b!=initial)throw std::runtime_error("InputCorruption");
        return b;
    }
};
struct Event {
    hipEvent_t event=nullptr;
    Event(){hip_check(hipEventCreate(&event));}
    ~Event(){if(event)(void)hipEventDestroy(event);}
    void close(){if(event){auto e=event;event=nullptr;hip_check(hipEventDestroy(e));}}
};
static uint64_t wire_hash(const std::vector<uint8_t>& b) {
    uint64_t h=14695981039346656037ull;
    for(auto v:b){h^=v;h*=1099511628211ull;}return h;
}
int execute_h13(const char* input,const char* output,const char* receipt,int batches,int reps) {
    try {
        const auto in=std::filesystem::weakly_canonical(input);
        const auto out=std::filesystem::weakly_canonical(output);
        const auto r=std::filesystem::weakly_canonical(receipt);
        if(in==out||in==r||out==r||std::filesystem::exists(out)||std::filesystem::exists(r)) {
            std::cerr<<"FreshDistinctOutputsRequired\n";return 2;
        }
    } catch(const std::exception&){std::cerr<<"OutputPathError\n";return 2;}
    std::ofstream rec(receipt,std::ios::trunc);
    if(!rec){std::cerr<<"ReceiptOpen\n";return 2;}
    const char* stage="input";std::string error;int exit_status=2;
    hipFuncAttributes a{};hipDeviceProp_t prop{};int active=0; bool attrs=false,caps=false,guards=false,cleaned=false;
    uint64_t ih=0,oh=0;unsigned launches=0;std::vector<float> times;
    Geometry g;Parameters p;
    try {
        if(batches<6||batches>20||reps<1||reps>100)throw std::runtime_error("TimingBounds");
        auto x=read_h13(input);p=x.parameters;ih=wire_hash(x.bytes);
        stage="device";hip_check(hipSetDevice(0));hip_check(hipGetDeviceProperties(&prop,0));
        const std::string arch=prop.gcnArchName;
        if(arch.substr(0,arch.find(':'))!="gfx1100"&&arch.substr(0,arch.find(':'))!="gfx1030")throw std::runtime_error("UnsupportedISA");
        p.lds_limit=prop.sharedMemPerBlock;std::string refusal;
        if(!validate(p,g,refusal))throw std::runtime_error(refusal);
        auto kernel=reinterpret_cast<const void*>(r3_moe_gpu::lane_moe_gemv_w4h2<true>);
        stage="attributes";hip_check(hipFuncGetAttributes(&a,kernel));attrs=true;
        hip_check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,g.block,g.dynamic_lds));
        Capabilities c{uint32_t(prop.sharedMemPerBlock),uint32_t(a.maxDynamicSharedSizeBytes>0?a.maxDynamicSharedSizeBytes:prop.sharedMemPerBlock),uint32_t(a.sharedSizeBytes),uint32_t(std::max(active,0)),uint32_t(std::max(a.maxThreadsPerBlock,0)),true};
        if(!validate_caps(g,c,refusal))throw std::runtime_error(refusal);
        gg::Capabilities selected{c.block_lds,c.dynamic_lds,c.static_lds,c.active_blocks,true,false};
        if(!std::holds_alternative<gg::Gemv>(gg::choose_stage(true,gg::Variant::W4H2,p.k,p.k,128,selected)))
            throw std::runtime_error("ProductionGemvSelection");
        caps=true;
        stage="allocation";
        std::vector<std::unique_ptr<DevicePlane>> planes;
        auto alloc=[&](const void* src,size_t n){planes.emplace_back(std::make_unique<DevicePlane>(src,n));return planes.back()->data();};
        auto aq=static_cast<uint8_t*>(alloc(x.aq.data(),x.aq.size()));
        auto as=static_cast<float*>(alloc(x.as.data(),x.as.size()*4));
        auto sorted=static_cast<int32_t*>(alloc(x.sorted.data(),x.sorted.size()*4));
        auto off=static_cast<int32_t*>(alloc(x.off.data(),x.off.size()*4));
        std::vector<void*> code[2],scale[2];for(int c0=0;c0<2;++c0){code[c0].assign((p.experts+1)/2,nullptr);scale[c0].assign((p.experts+1)/2,nullptr);}
        for(size_t r=0;r<x.experts.size();++r){int e=x.experts[r];code[e&1][e>>1]=alloc(x.codes[r].data(),x.codes[r].size());scale[e&1][e>>1]=alloc(x.scales[r].data(),x.scales[r].size());}
        auto c0=static_cast<void**>(alloc(code[0].data(),code[0].size()*sizeof(void*)));
        auto s0=static_cast<void**>(alloc(scale[0].data(),scale[0].size()*sizeof(void*)));
        auto c1=static_cast<void**>(alloc(code[1].data(),code[1].size()*sizeof(void*)));
        auto s1=static_cast<void**>(alloc(scale[1].data(),scale[1].size()*sizeof(void*)));
        std::vector<uint16_t> sentinel(g.output_bytes/sizeof(uint16_t),0x7fc1);
        DevicePlane out(sentinel.data(),sentinel.size()*2);
        auto launch=[&](){hip_check(enqueue_validated<true,Kernel::W4H2>(p,g,nullptr,aq,as,sorted,off,c0,s0,c1,s1,static_cast<uint16_t*>(out.data())));++launches;};
        stage="warmup";for(int i=0;i<2;++i)launch();hip_check(hipDeviceSynchronize());
        Event begin,end;
        stage="timing";
        for(int b=0;b<batches;++b){
            hip_check(hipEventRecord(begin.event,nullptr));for(int r=0;r<reps;++r)launch();
            hip_check(hipEventRecord(end.event,nullptr));hip_check(hipEventSynchronize(end.event));
            float ms=0;hip_check(hipEventElapsedTime(&ms,begin.event,end.event));
            if(!std::isfinite(ms)||ms<=0)throw std::runtime_error("InvalidEventTime");times.push_back(ms*1000/reps);
        }
        stage="timing_guards";for(const auto& plane:planes)plane->read(true);out.read(false);
        // A separate checked launch starts from unwritten sentinels; prior timed
        // launches cannot hide a row that this final launch fails to write.
        stage="checked_launch";
        hip_check(hipMemcpy(out.data(),sentinel.data(),sentinel.size()*2,hipMemcpyHostToDevice));
        launch();hip_check(hipDeviceSynchronize());
        stage="copy_guards";for(const auto& plane:planes)plane->read(true);
        auto raw=out.read(false);guards=true;
        raw=std::vector<uint8_t>(raw.begin()+guard_bytes,raw.end()-guard_bytes);
        for(size_t i=0;i<raw.size();i+=2)if((raw[i+1]&0x7f)==0x7f&&(raw[i]&0x80))throw std::runtime_error("NonfiniteOutput");
        stage="output";std::ofstream f(output,std::ios::binary|std::ios::trunc);
        if(!f||!f.write(reinterpret_cast<const char*>(raw.data()),raw.size()))throw std::runtime_error("OutputWrite");
        f.close();if(!f)throw std::runtime_error("OutputClose");oh=wire_hash(raw);
        stage="cleanup";begin.close();end.close();out.close();for(auto& plane:planes)plane->close();cleaned=true;
        stage="complete";exit_status=0;
    }catch(const std::exception& e){error=e.what();std::cerr<<stage<<":"<<error<<'\n';}
    rec<<"{\"kernel\":\"r3_moe_gpu::lane_moe_gemv_w4h2<true>\",\"schema\":1,\"case\":\"M"<<p.m<<"-E"<<p.experts<<"-TK"<<p.top_k<<"-N"<<p.n0<<"-K"<<p.k<<"-W4H2\",\"measurement_only\":true,"
       <<"\"hip_status\":"<<last_hip_status<<",\"exit_status\":"<<exit_status<<",\"stage\":\""<<stage<<"\",\"error\":\""<<error<<"\","
       <<"\"input_fnv1a64\":\""<<std::hex<<ih<<"\",\"output_fnv1a64\":\""<<oh<<std::dec<<"\","
       <<"\"attributes_observed\":"<<(attrs?"true":"false")<<",\"caps_validated\":"<<(caps?"true":"false")
       <<",\"resource_cleanup_complete\":"<<(cleaned?"true":"false")<<",\"guards_ok\":"<<(guards?"true":"false")<<",\"oracle_checked\":false,\"device\":0,"
       <<"\"arch\":\""<<prop.gcnArchName<<"\",\"pci_domain\":"<<prop.pciDomainID<<",\"pci_bus\":"<<prop.pciBusID<<",\"pci_device\":"<<prop.pciDeviceID
       <<",\"warp_size\":"<<prop.warpSize<<",\"block_lds_limit\":"<<prop.sharedMemPerBlock
       <<",\"grid\":["<<g.grid_x<<','<<g.grid_y<<"],\"block\":"<<g.block<<",\"dynamic_lds\":"<<g.dynamic_lds
       <<",\"n0\":"<<p.n0<<",\"n1\":"<<p.n1<<",\"k0\":"<<p.k<<",\"k1\":"<<p.k<<",\"top_k\":"<<p.top_k<<",\"experts\":"<<p.experts<<",\"a_stride\":"<<g.a_stride<<",\"out_stride\":"<<g.out_stride<<",\"part_pitch\":"<<g.part_pitch<<",\"static_lds_observed\":"<<a.sharedSizeBytes<<",\"max_dynamic_lds\":"<<a.maxDynamicSharedSizeBytes
       <<",\"max_threads\":"<<a.maxThreadsPerBlock<<",\"registers\":"<<a.numRegs<<",\"local_bytes\":"<<a.localSizeBytes
       <<",\"constant_bytes\":"<<a.constSizeBytes<<",\"cache_mode_ca\":"<<a.cacheModeCA<<",\"preferred_shmem_carveout\":"<<a.preferredShmemCarveout
       <<",\"binary_version\":"<<a.binaryVersion<<",\"ptx_version\":"<<a.ptxVersion
       <<",\"active_blocks_per_cu\":"<<active<<",\"warmup_launches_requested\":2,\"launches\":"<<launches
       <<",\"checked_launches_requested\":1,\"batches_requested\":"<<batches<<",\"reps\":"<<reps<<",\"batch_us\":[";
    for(size_t i=0;i<times.size();++i){if(i)rec<<',';rec<<std::setprecision(9)<<times[i];}
    rec<<"]}\n";rec.close();return rec?exit_status:2;
}
}
int main(int argc, char** argv) {
    using namespace legacy_lane_bench;
    if(argc>=2 && std::string(argv[1])=="--execute") {
        if(argc!=7){std::cerr<<"usage: --execute OPERANDS OUTPUT RECEIPT BATCHES REPS\n";return 2;}
        int batches=0,reps=0;
        auto number=[](const char* t,int& v){auto e=t+std::strlen(t);auto r=std::from_chars(t,e,v);return r.ec==std::errc{}&&r.ptr==e;};
        if(!number(argv[5],batches)||!number(argv[6],reps)){std::cerr<<"TimingArgument\n";return 2;}
        return execute_h13(argv[2],argv[3],argv[4],batches,reps);
    }
    Parameters p;
    bool mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--describe" || arg == "--validate-only") { mode = true; continue; }
        if (arg == "--projection" || arg == "--kernel") {
            if (++i == argc) { std::cerr << "ArgumentError: " << arg << '\n'; return 2; }
            const std::string v = argv[i];
            if (arg == "--projection" && v == "gate-up") p.projection = Projection::GateUp;
            else if (arg == "--projection" && v == "down") p.projection = Projection::Down;
            else if (arg == "--kernel" && v == "w4h2") p.kernel = Kernel::W4H2;
            else if (arg == "--kernel" && v == "outputlane") p.kernel = Kernel::OutputLane;
            else if (arg == "--kernel" && v == "quad16") p.kernel = Kernel::Quad16;
            else { std::cerr << "SelectorError: " << arg << '\n'; return 2; }
            continue;
        }
        int64_t* value = nullptr;
        if (arg == "--m") value = &p.m;
        else if (arg == "--routed-rows") value = &p.routed_rows;
        else if (arg == "--top-k") value = &p.top_k;
        else if (arg == "--experts") value = &p.experts;
        else if (arg == "--n0") value = &p.n0;
        else if (arg == "--n1") value = &p.n1;
        else if (arg == "--k") value = &p.k;
        else if (arg == "--k1") value = &p.k1;
        else if (arg == "--lds-limit") value = &p.lds_limit;
        if (!value || ++i == argc) { std::cerr << "ArgumentError: " << arg << '\n'; return 2; }
        const std::string text = argv[i];
        const auto result = std::from_chars(text.data(), text.data() + text.size(), *value);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
            std::cerr << "ArgumentError: " << arg << '\n'; return 2;
        }
    }
    if (!mode) { std::cerr << "ModeRequired: --describe, --validate-only or --execute for the fixed H13a cell\n"; return 2; }
    Geometry g; std::string refusal;
    if (!validate(p, g, refusal)) { std::cerr << refusal << '\n'; return 2; }
    std::cout << describe(p, g);
    return 0;
}
