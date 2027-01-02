// Exercise the actual exchange plugins with the engine's own registration,
// shared-slot and AQL stream implementations. No model or serving process.
#include "rad_abi.h"
#include "rad_device.h"
#include <array>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <set>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failure at %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
constexpr int world = 3;
static const RadKernelInfo* select_row(int device, const char* path) {
    RadDeviceProps props{};
    CHECK(rad_dev_props(device, &props) == RAD_OK);
    void* so = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!so) std::fprintf(stderr, "%s\n", dlerror());
    CHECK(so);
    auto info = reinterpret_cast<decltype(&rad_plugin_info)>(dlsym(so,"rad_plugin_info"));
    auto at = reinterpret_cast<decltype(&rad_kernel_at)>(dlsym(so,"rad_kernel_at"));
    auto count = reinterpret_cast<decltype(&rad_kernel_count)>(dlsym(so,"rad_kernel_count"));
    CHECK(info && at && count && info()->build_target && !std::strcmp(props.arch, info()->build_target));
    for (int i = 0; i < count(); ++i)
        if (!std::strcmp(at(i)->op,"hy41_broadcast")) return at(i);
    return nullptr;
}

int main(int argc, char** argv) {
    const bool proposals = (argc == 2+2*world || argc == 3+2*world) &&
                           !std::strcmp(argv[1+2*world], "--proposals");
    const std::string depth = argc == 3+2*world ? argv[2+2*world] : "2";
    if (depth != "2" && depth != "3" && depth != "4") return 2;
    const int ids = 8 * (depth[0] - '0');
    if (!proposals && argc != 1+2*world) {
        std::fprintf(stderr,"expected three pairs of device ordinal and exchange plugin path [--proposals [2|3|4]]\n");
        return 2;
    }
    std::array<int,world> devices{};
    std::array<const RadKernelInfo*,world> ops{};
    std::set<int> picked;
    for (int r = 0; r < world; ++r) {
        std::size_t end{};
        const std::string id = argv[1+2*r];
        int d = devices[r] = std::stoi(id, &end);
        CHECK(end == id.size() && d >= 0 && d < rad_dev_count() && picked.insert(d).second);
        ops[r] = select_row(d,argv[2+2*r]);
        CHECK(ops[r] && ops[r]->init && ops[r]->launch && ops[r]->fini);
    }
    std::barrier sync(world);
    std::vector<std::thread> threads;
    for (int r = 0; r < world; ++r) threads.emplace_back([&,r] {
        CHECK(rad_dev_set(devices[r]) == RAD_OK);
        const RadKernelInfo* op = ops[r];
        constexpr int max = 4096*1024;
        RadParam p[] = {{"world_size",RAD_P_INT,world},{"numel",RAD_P_INT,max},{"exact",RAD_P_INT,1},
                        {"dtype",RAD_P_STR,0,0,"bf16"},{"owner",RAD_P_INT,0},{"projection_heads",RAD_P_INT,0}};
        RadArgs args{};
        args.p = p;
        args.n_p = 5;
        args.rank = r;
        args.world_size = world;
        RadStream stream{};
        CHECK(rad_stream_create(&stream,0) == RAD_OK);
        RadTensor x{rad_dev_alloc(max*2,RAD_MEM_DEVICE),RAD_BF16,1,{max},{1}};
        auto* data = static_cast<uint16_t*>(rad_dev_alloc(max*2,RAD_MEM_HOST_PINNED));
        CHECK(x.data && data);
        args.t = &x;
        args.n_t = 1;
        sync.arrive_and_wait();
        // Match the solo draft exchange at its actual bound, including
        // the small mailbox, alternating IDs and repeated buffer reuse.
        if (proposals) p[1].ival = x.shape[0] = ids * 2;
        CHECK(op->init(p,5,r,world,&args.instance) == RAD_OK);
        if (proposals) {
            auto* tokens = reinterpret_cast<uint32_t*>(data);
            for (int step = 0; step < 512; ++step) {
                auto pattern = [&](int i, int rank) {
                    return uint32_t((step*541+rank*101+i*13691)%120832);
                };
                for (int i = 0; i < ids; ++i) tokens[i] = pattern(i,r);
                CHECK(rad_memcpy_async(x.data,data,ids*4,stream) == RAD_OK);
                CHECK(op->launch(&args,stream) == RAD_OK);
                CHECK(rad_memcpy_async(data,x.data,ids*4,stream) == RAD_OK);
                CHECK(rad_stream_sync(stream) == RAD_OK);
                for (int i = 0; i < ids; ++i) CHECK(tokens[i] == pattern(i,0));
            }
            sync.arrive_and_wait();
            op->fini(args.instance);
            rad_dev_free(x.data,RAD_MEM_DEVICE);
            rad_dev_free(data,RAD_MEM_HOST_PINNED);
            rad_stream_destroy(stream);
            std::fprintf(stderr,"rank %d passed 512 proposal cases\n",r);
            return;
        }
        int step = 0;
        for (int rows : {1,4,8,127,1024,7,1,1024,3,1}) for (int owner = 0; owner < world; ++owner) {
            const int n = 4096*rows;
            p[1].ival = x.shape[0] = n;
            p[4].ival = owner;
            ++step;
            auto pattern = [&](int i,int rank) { return (i*23+rank*177+step*13)%31744; };
            for (int i = 0; i < n; ++i) data[i] = pattern(i,r);
            CHECK(rad_memcpy_async(x.data,data,n*2,stream) == RAD_OK);
            sync.arrive_and_wait();
            CHECK(op->launch(&args,stream) == RAD_OK);
            CHECK(rad_memcpy_async(data,x.data,n*2,stream) == RAD_OK);
            CHECK(rad_stream_sync(stream) == RAD_OK);
            for (int i = 0; i < n; ++i) CHECK(data[i] == pattern(i,owner));
        }
        sync.arrive_and_wait();
        op->fini(args.instance);
        RadTensor values[2] = {
            {rad_dev_alloc(max*8,RAD_MEM_DEVICE),RAD_BF16,1,{4*max},{1}},
            {rad_dev_alloc(max*8,RAD_MEM_DEVICE),RAD_BF16,1,{4*max},{1}}};
        auto* stripe_data = static_cast<uint16_t*>(rad_dev_alloc(max*8,RAD_MEM_HOST_PINNED));
        CHECK(stripe_data && values[0].data && values[1].data);
        args.t = values;
        args.n_t = 2;
        args.n_p = 6;
        p[4].ival = 0;
        for (int heads : {8,16}) {
            p[1].ival = 4*max;
            p[5].ival = heads;
            const int cols = (r ? heads : 64-2*heads)*256;
            const int first = (r ? 64-(3-r)*heads : 0)*256;
            args.instance = nullptr;
            CHECK(op->init(p,6,r,world,&args.instance) == RAD_OK);
            for (int rows : {1,4,8,127,1024,9,1}) {
                const int n = 16384*rows;
                values[0].shape[0] = p[1].ival = n;
                values[1].shape[0] = cols*rows;
                ++step;
                auto pattern = [&](int i){ return (i*17+step*13)%31744; };
                for (int i = 0; i < n; ++i) stripe_data[i] = r ? 0 : pattern(i);
                CHECK(rad_memcpy_async(values[0].data,stripe_data,n*2,stream) == RAD_OK);
                sync.arrive_and_wait();
                CHECK(op->launch(&args,stream) == RAD_OK);
                CHECK(rad_memcpy_async(stripe_data,values[1].data,cols*rows*2,stream) == RAD_OK);
                CHECK(rad_stream_sync(stream) == RAD_OK);
                for (int i = 0; i < rows*cols; ++i)
                    CHECK(stripe_data[i] == pattern((i/cols)*16384+first+i%cols));
            }
            sync.arrive_and_wait();
            op->fini(args.instance);
        }
        p[5] = {"collect_gate",RAD_P_INT,1};
        p[1].ival = 16*8192;
        args.instance = nullptr;
        CHECK(op->init(p,6,r,world,&args.instance) == RAD_OK);
        for (int rows : {1,3,8,4,16,2,7,1,16}) {
            const int n = 8192*rows;
            values[0].shape[0] = p[1].ival = n;
            values[1].shape[0] = 2*n;
            ++step;
            auto pattern = [&](int i,int rank) { return (i*11+step*77+rank*7)%31744; };
            for (int i = 0; i < n; ++i) stripe_data[i] = pattern(i,r);
            CHECK(rad_memcpy_async(values[0].data,stripe_data,n*2,stream) == RAD_OK);
            sync.arrive_and_wait();
            CHECK(op->launch(&args,stream) == RAD_OK);
            if (!r) CHECK(rad_memcpy_async(stripe_data,values[1].data,n*4,stream) == RAD_OK);
            CHECK(rad_stream_sync(stream) == RAD_OK);
            if (!r) for (int i = 0; i < 2*n; ++i)
                CHECK(stripe_data[i] == pattern((i/16384)*8192+i%8192,1+(i/8192)%2));
        }
        sync.arrive_and_wait();
        op->fini(args.instance);
        for (auto& t : values) rad_dev_free(t.data,RAD_MEM_DEVICE);
        rad_dev_free(stripe_data,RAD_MEM_HOST_PINNED);
        rad_dev_free(x.data,RAD_MEM_DEVICE);
        rad_dev_free(data,RAD_MEM_HOST_PINNED);
        rad_stream_destroy(stream);
        std::fprintf(stderr,"rank %d passed %d cases\n",r,step);
    });
    for (auto& thread : threads) thread.join();
}
