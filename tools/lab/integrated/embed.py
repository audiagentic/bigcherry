"""Build the ENG32 single-process control in an isolated development prefix.

Reuse the compiled stock objects, changing only the front, worker and engine entry.
Requires a trusted Ninja tree from the same sources. Never install the result.
"""

import os, sys, shlex, subprocess as sp, shutil
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "build", type=Path, help="Complete native Ninja build with components"
)
parser.add_argument("output", type=Path, help="New private lab directory")
args = parser.parse_args()
here = Path(__file__).resolve().parent
root = here.parents[2]
B = args.build.resolve(strict=True)
home = args.output.resolve()
home.mkdir(mode=0o700)
shutil.copy(here / "actor.h", home)

dev = home / "dev"
c = root / "engines/radiance/components"
S = B / "components/serving"
m = c / "moe-remote"
local = home / "components/moe-remote"
local.mkdir(exist_ok=True, parents=True)
for d in ("serving", "kernel-shared"):
    if not (home / "components" / d).exists():
        (home / "components" / d).symlink_to(c / d)


def change(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f"anchor no longer unique: {old!r}")
    return code.replace(old, new)


def commands(b, t):
    return sp.check_output(
        ["ninja", "-t", "commands", t], cwd=b, text=True
    ).splitlines()


def patch(b, t, name, output, edit):
    commands_ = commands(b, t)
    (line,) = [s for s in commands_ if s.endswith("/" + name + ".cpp") and " -c " in s]
    args = shlex.split(line)
    if args[0].endswith("ccache"):
        args = args[1:]
    src = Path(args[-1])
    dest = local / src.name if t == "r3_moe_worker" else home / src.name
    dest.write_text(edit(src.read_text()))
    obj = dest.with_suffix(".o")
    old = args[args.index("-o") + 1]
    link = shlex.split(commands_[-1])[2:-2]
    if t == "bc-serve":
        link.insert(link.index("libbc_serving.a"), str(obj))
    else:
        link[link.index(old)] = str(obj)
    link[link.index("-o") + 1] = str(dev / output)
    flags = (
        args[: args.index("-MD")]
        + ["-I" + str(src.parent), "-g0", "-O1", "-o", str(obj)]
        + args[args.index("-o") + 2 : -1]
    )
    if t == "r3_moe_worker":
        flags += ["-fPIC", "-fvisibility=hidden", "-fvisibility-inlines-hidden"]
        flags = [s for s in flags if s != "-fPIE"]
        link = link[: link.index("-Xlinker", link.index("-o"))] + [
            "-shared",
            "-Wl,-Bsymbolic",
            "libbc_experts.a",
            "core/libbc_serving_v2.a",
            "-ldl",
            "-lamdhip64",
        ]
    print("compiling", dest, flush=True)
    sp.run(flags + [str(dest)], cwd=b, check=True)
    print("linking", output, flush=True)
    sp.run([s for s in link if "dependency-file=" not in s], cwd=b, check=True)


def session(s):
    a = s.index(
        "        for (const auto& h : plan_.helpers) {",
        s.index("    void start_helpers() {"),
    )
    b = s.index("\n    }", a)
    s = (
        s[:a]
        + "        // Lab only: native workers register in the engine before model load.\n"
        + s[b:]
    )
    s = change(
        s,
        "        plan_.engine_launched_at = std::chrono::system_clock::now();",
        (here / "start.inc").read_text()
        + "        plan_.engine_launched_at = std::chrono::system_clock::now();",
    )
    return change(
        s,
        "native_launch->root.descriptor(), {inputs.admission->descriptor()});",
        "native_launch->root.descriptor(), extra);",
    )


def engine(s):
    s = change(
        s,
        "int main(int argc, char** argv) {",
        """#include "actor.h"
int main(int argc, char** argv) {
    for (int i=1;i<argc;++i) {
        if (std::strcmp(argv[i],"--eng32")!=0) continue;
        if (argc-i<3 || argc-i>5) return 2;
        eng32::n=argc-i-2;
        eng32::base=std::atoi(argv[i+1]);
        for(int j=0;j<eng32::n;++j)eng32::descriptors[j]=argv[i+2+j];
        argv[i]=nullptr;
        argc=i;
        break;
    }""",
    )
    s = change(
        s,
        "    if (const int managed = bc_serving_managed_bind(&fleet)) return managed;",
        """    if (const int managed = bc_serving_managed_bind(&fleet)) return managed;
    if (eng32::n && (!bc_serving_managed() || !eng32::start())) return 2;""",
    )
    return change(
        s,
        "\n    rad::rad_dev_flush_stamps();",
        "\n    eng32::finish();\n    rad::rad_dev_flush_stamps();",
    )


def worker(s):
    g = (m / "moe_remote_gpu.h").read_text()
    for a, b in [
        ("hipSetDevice(0),", "hipSetDevice(eng_device),"),
        (
            "hipGetDeviceProperties(&prop, 0)",
            "hipGetDeviceProperties(&prop, eng_device)",
        ),
        (
            "load_helper_plugins(native_registry_, plan, 0,",
            "load_helper_plugins(native_registry_, plan, eng_device,",
        ),
        (
            "prepare(reinterpret_cast<RadStream>(w.stream), 0,",
            "prepare(reinterpret_cast<RadStream>(w.stream), eng_device,",
        ),
    ]:
        g = change(g, a, b)
    (local / "moe_remote_gpu.h").write_text(g)
    h = (m / "worker_lanes.h").read_text()
    (local / "worker_lanes.h").write_text(
        change(
            h,
            "void run(uint32_t lane) noexcept {",
            "void run(uint32_t lane) noexcept {\n        if(hipSetDevice(eng_device)!=hipSuccess){request_stop();return;}",
        )
    )
    s = change(
        s,
        '#include "moe_remote_gpu.h"',
        'static int eng_device;\n#include "moe_remote_gpu.h"',
    )
    s = change(
        s,
        "int main(int argc, char** argv) {",
        """extern "C" __attribute__((visibility("default"))) void bc_integrated_stop() {request_stop();}
extern "C" __attribute__((visibility("default"))) int bc_integrated_run(int argc,char** argv,int ordinal,std::atomic<int>* state) {
    eng_device=ordinal;
    if(hipSetDevice(ordinal)!=hipSuccess)return 1;
    std::fprintf(stderr,"ENG32 worker device %d pid %d\\n",ordinal,int(getpid()));""",
    )
    s = (
        s[: s.index("    struct sigaction sa{};")]
        + s[s.index("    const uint64_t manifest_digest =") :]
    )
    s = change(
        s,
        '    std::fprintf(stderr, "r3_moe_worker: waiting for engine runtime expert maps',
        '    state->store(1);\n    std::fprintf(stderr, "r3_moe_worker: waiting for engine runtime expert maps',
    )
    return s


if not dev.exists():
    shutil.copytree(B / "radiance_home", dev / "radiance_home")
    shutil.copytree(S / "bin", dev / "radiance_home/bin", dirs_exist_ok=True)
    if not (dev / "radiance_home/data").exists():
        (dev / "radiance_home/data").mkdir()
    for f in ["calibration.yaml", "archs.yaml", "helper_profile.yaml"]:
        shutil.copy(c.parent / f, dev / "radiance_home/data" / f)
    (dev / "bin").mkdir(exist_ok=True)
    shutil.copy(B / "bigcherry-build-metadata-radiance.json", dev)
for target in ("worker", "engine", "session"):
    if target == "worker":
        patch(B, "r3_moe_worker", "r3_moe_worker", "bin/eng32-0.so", worker)
        for i in [1, 2]:
            shutil.copy(dev / "bin/eng32-0.so", dev / f"bin/eng32-{i}.so")
    if target == "engine":
        patch(B, "radiance", "core/main", "bin/radiance", engine)
    if target == "session":
        patch(S, "bc-serve", "session", "radiance_home/bin/bc-serve", session)
