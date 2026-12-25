"""RSC57: a helper loads its own kernels' code before its lanes wait.

The AQL backend loads a module at the first launch that needs it. Freezing it ends with a cache-invalidate packet on the
runtime's own queue, which an RX 6900 XT with four armed lanes did not complete until the lanes were released."""
import re

from bigcherry.patcher import Edit, FilePatch


CODE = r'''int rad_code_preload(int ord) {
    std::vector<Func*> own;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        Dl_info self{};
        if (!dladdr(reinterpret_cast<const void*>(&rad_code_preload), &self)) return 0;
        for (const auto& [stub, fn] : r.by_stub) {
            Dl_info di{};
            if (dladdr(stub, &di) && di.dli_fbase == self.dli_fbase) own.push_back(fn);
        }
    }
    int n = 0;
    for (Func* fn : own)
        if (resolve(fn, ord)) ++n;
    RAD_INFO("device %d: %d of %zu of this program's kernels loaded ahead of use", ord, n, own.size());
    return n;
}

'''

LAUNCH = ("hipError_t hipLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t shm, "
          "hipStream_t st) {\n")

PATCHES = (
    FilePatch(path="core/device/aql.cpp", language="none", edits=(
        Edit(id="code-preload-export", mode="replace", anchor=re.escape(LAUNCH), text=CODE + LAUNCH,
             guard=re.escape("int rad_code_preload(int ord)"), expect_matches=1, max_span_lines=2,
             rationale="Inside the file's extern C block, so the helper can name it."),
    )),
)
