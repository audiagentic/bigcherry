"""RSC57: a helper loads its own kernels' code before its lanes wait.

The AQL backend loads a module at the first launch that needs it. Freezing it ends with a cache-invalidate packet on the
runtime's own queue, which an RX 6900 XT with four armed lanes did not complete until the lanes were released."""
import re

from bigcherry.patcher import Edit, FilePatch


CODE = r'''/* Returns how many of the program's kernels it loaded; for a negative device, how many it would load. */
int rad_code_preload(int ord, const void* caller) {
    std::vector<Func*> own;
    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        Dl_info self{}, from{};
        if (!dladdr(reinterpret_cast<const void*>(&rad_code_preload), &self)) return 0;
        if (!caller || !dladdr(caller, &from)) from = self;
        for (const auto& [stub, fn] : r.by_stub) {
            /* A closed library's records stay, and another library can be mapped over its addresses. */
            if (fn->mod->closed) continue;
            Dl_info di{};
            if (dladdr(stub, &di) && (di.dli_fbase == self.dli_fbase || di.dli_fbase == from.dli_fbase)) own.push_back(fn);
        }
    }
    if (ord < 0) return (int)own.size();
    int n = 0;
    for (Func* fn : own)
        if (resolve(fn, ord)) ++n;
    RAD_INFO("device %d: %d of %zu of this program's kernels loaded ahead of use", ord, n, own.size());
    g_code_preloaded[ord].store(true, std::memory_order_release);
    return n;
}

'''

LAUNCH = ("hipError_t hipLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t shm, "
          "hipStream_t st) {\n")

NAMES = "std::unordered_map<uint64_t, std::string> g_names;\n"
META = "    if (!module_meta(m, d.isas, &co, &co_size, &meta, sym, &why) ||\n"

SYNTHETIC = "    bool        synthetic = false;\n"
REGISTERED = "        m->bundle = w->binary;\n        r.order.push_back(m);\n"
UNREGISTER = "void __hipUnregisterFatBinary(void** modules) {\n"

PATCHES = (
    FilePatch(path="core/device/aql.cpp", language="none", edits=(
        Edit(id="code-preload-flag", mode="replace", anchor=re.escape(NAMES),
             text=NAMES + "std::atomic<bool> g_code_preloaded[kMaxDevices];\n", guard=re.escape("g_code_preloaded[kMaxDevices]"),
             expect_matches=1, max_span_lines=2, rationale="Which cards a program has loaded ahead of use."),
        Edit(id="code-preload-closed-flag", mode="replace", anchor=re.escape(SYNTHETIC),
             text=SYNTHETIC + "    bool        closed = false;   /* its library was closed; guarded by Registry::mu */\n",
             guard=re.escape("bool        closed = false;"), expect_matches=1, max_span_lines=2,
             rationale="Records outlive their library, so they must say that it is gone."),
        Edit(id="code-preload-reopened", mode="replace", anchor=re.escape(REGISTERED),
             text=REGISTERED.replace("        r.order", "        m->closed = false;\n        r.order"),
             guard=re.escape("m->closed = false;"), expect_matches=1, max_span_lines=3,
             rationale="A record used again names an open library."),
        Edit(id="code-preload-closed", mode="replace", anchor=re.escape(UNREGISTER),
             text=UNREGISTER + '''    {
        Registry& r = reg();
        std::lock_guard<std::mutex> lk(r.mu);
        if (auto it = r.by_handle.find(modules); it != r.by_handle.end()) it->second->closed = true;
    }
''', guard=re.escape("it->second->closed = true;"), expect_matches=1, max_span_lines=2,
             rationale="A library unregisters its code when it is closed."),
        Edit(id="code-preload-late", mode="replace", anchor=re.escape(META),
             text='''    if (g_code_preloaded[ord].load(std::memory_order_acquire) && !m->loaded[ord])
        RAD_WARN("device %d: code of %s is loaded after the program loaded its own ahead of use", ord, fn->name.c_str());
''' + META, guard=re.escape("is loaded after the program loaded its own"), expect_matches=1, max_span_lines=2,
             rationale="A load the preload missed is named, once a module."),
        Edit(id="code-preload-export", mode="replace", anchor=re.escape(LAUNCH), text=CODE + LAUNCH,
             guard=re.escape("int rad_code_preload(int ord,"), expect_matches=1, max_span_lines=2,
             rationale="Inside the file's extern C block, so the helper can name it."),
    )),
)
