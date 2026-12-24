"""Run the Qwen4 declaration probe against an existing native F1C host build.

This is a lab-only read-only consumer of a matched whole-core build; it
never configures, rebuilds, or modifies that build. No GPU or model payload.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("build",type=Path,help="existing matched f1c-iq8r-host Ninja build")
    p.add_argument("out",type=Path,help="new isolated scratch directory")
    a=p.parse_args()
    b=a.build.resolve(strict=True)
    out=a.out.resolve()
    if out==b or b in out.parents:
        p.error("output must be outside the reference build")
    out.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).with_name("contract.cpp").resolve()
    plugin=b/"radiance_home/kernels/libavx.so"
    os.nice(15)
    env=dict(os.environ,ROCR_VISIBLE_DEVICES="99",HIP_VISIBLE_DEVICES="99",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    cc=[x for x in json.loads((b/"compile_commands.json").read_text()) if x["file"].endswith("/f1c_iq8r_test.cpp")]
    if len(cc)!=1 or Path(cc[0]["directory"]).resolve()!=b:
        raise ValueError("expected one matched F1C compile entry")
    args=shlex.split(cc[0]["command"])
    args[args.index("-o")+1]=str(out/"contract.o")
    args[args.index("-c")+1]=str(source)
    args[args.index("-O3")]="-O0"
    ninja=(b/"build.ninja").read_text()
    i=ninja.index("build tests/f1c_iq8r_test:")
    block=ninja[i:].split("\n\n",1)[0]
    libs=shlex.split(next(x for x in block.splitlines() if x.startswith("  LINK_LIBRARIES = ")).split(" = ",1)[1])
    if "core/librad_core.a" not in libs or "-Wl,--push-state,--whole-archive" not in libs:
        raise ValueError("matched native whole-core link required")
    def run(cmd,log):
        with (out/log).open("w") as f:
            subprocess.run(cmd,cwd=b,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    run(args,"compile.log")
    run([args[0],"-Wl,--export-dynamic","-rdynamic",str(out/"contract.o"),"-o",str(out/"contract"),*libs],"link.log")
    run([str(out/"contract"),str(plugin),str(out)],"run.log")
    paths=[source,b/"core/librad_core.a",plugin,out/"contract",out/"run.log"]
    receipt={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}
    (out/"receipt.json").write_text(json.dumps({"status":"host_declaration_and_synthetic_selected_load","sha256":receipt},indent=2)+"\n")
    print((out/"run.log").read_text())

if __name__=="__main__":
    main()
