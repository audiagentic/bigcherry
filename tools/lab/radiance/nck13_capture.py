"""Instrument a private copy of Nano's architecture for first-chunk traces.

Use a patched source tree matching the build. Never install this diagnostic
plugin. The synchronous reads disturb timing. Set NCK_TRACE to a separate
existing, empty directory for each leased KL run. Capture 32 leading rows.
Set NCK_FORCE to the matched TP1 reference directory only for an intervention
on these rows. The resulting KL is not a qualification measurement.
"""

import argparse
import shutil
from pathlib import Path

HOOK = r"""
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace nck13 {
static thread_local bool active = false, seen = false;
static thread_local int block;
static bool restore(RadCtx* c, const char* base, rad_buf ids, rad_buf weights) {
    int index[32*10];
    float values[32*10];
    auto read = [&](const char* field, void* data, size_t n) {
        char path[4096];
        int len = snprintf(path,sizeof(path),"%s/r0-%02d-%s.raw",base,block,field);
        FILE* f = len > 0 && size_t(len)<sizeof(path) ? fopen(path,"rb") : nullptr;
        if (!f) return false;
        bool ok = fread(data,1,n,f) == n && fgetc(f) == EOF && !ferror(f);
        return fclose(f) == 0 && ok;
    };
    if (!read("ids",index,sizeof(index)) || !read("weights",values,sizeof(values))) return false;
    for (int i=0; i<32*10; ++i) {
        if (index[i] < 0 || index[i] >= 512 || !(values[i] >= 0 && values[i] <= 4)) return false;
        for (int j=(i/10)*10; j<i; ++j) if (index[i]==index[j]) return false;
    }
    if (rad_memcpy_async(rad_buf_ptr(c,ids), index, sizeof(index),rad_stream(c)) < 0 ||
        rad_stream_sync(rad_stream(c)) < 0) return false;
    return rad_memcpy_async(rad_buf_ptr(c,weights),values,sizeof(values),rad_stream(c)) >= 0 &&
           rad_stream_sync(rad_stream(c)) >= 0;
}
static void save(RadCtx* c, int rank, const char* name, const void* src, size_t n) {
    if (!active) return;
    std::vector<unsigned char> host(n);
    if (!src || rad_memcpy_async(host.data(),src,n,rad_stream(c)) < 0 ||
        rad_stream_sync(rad_stream(c)) < 0) {
        rad_step_fail(c,"NCK13 trace read failed");
        return;
    }
    char path[4096];
    int len = snprintf(path,sizeof(path),"%s/r%d-%02d-%s.raw",std::getenv("NCK_TRACE"),
                       rank,block,name);
    FILE* f = len > 0 && size_t(len)<sizeof(path) ? fopen(path,"wbx") : nullptr;
    if (!f) { rad_step_fail(c,"NCK13 trace open failed"); return; }
    size_t written=fwrite(host.data(),1,n,f);
    if (fclose(f) || written!=n) rad_step_fail(c,"NCK13 trace write failed");
}
}
"""

ROUTES = """
    if (nck13::active && r0 == 0 && rows >= 32 && k == 10 && ne_all == 512) {
        nck13::save(c_,g.rank,"ids",rad_buf_ptr(c_,w.ids),32*k*4);
        nck13::save(c_,g.rank,"weights",rad_buf_ptr(c_,w.ew),32*k*4);
        nck13::save(c_,g.rank,"logits",rad_buf_ptr(c_,w.logits),32*ne_all*4);
        nck13::save(c_,g.rank,"bias",rad_weight_ptr(c_,glm_router.correction),ne_all*4);
    }
"""


FORCE = """
    if (nck13::active && r0 == 0 && std::getenv("NCK_FORCE")) {
        if (sgfused || sfused || rfused || !c.sigmoid_router || rows < 32 ||
            k != 10 || ne_all != 512 || g.world != 3 ||
            !nck13::restore(c_,std::getenv("NCK_FORCE"),w.ids,w.ew)) {
            rad_step_fail(c_,"NCK13 invalid forced route or fused scatter");
            return;
        }
    }
"""


def change(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"expected unique {old!r} in {path}")
    path.write_text(text.replace(old, new))


def instrument(source, out):
    out.mkdir()
    model = out / "mistrallarge5"
    shutil.copytree(source / "arch/mistrallarge5", model)
    moe = out / "arch/rad_block_moe_q.h"
    moe.parent.mkdir()
    shutil.copyfile(source / "arch/common/rad_block_moe_q.h", moe)
    remote = Path(__file__).resolve().parents[3] / "engines/radiance/components/moe-remote/engine"
    for header in ("abi/bc_moe_remote.h", "arch/common/bc_moe_remote_block.h"):
        shutil.copyfile(remote / header, moe.parent / Path(header).name)
    main = model / "mistrallarge5.cpp"
    anchor = "#include <arch/rad_linear.h>"
    change(main, anchor, anchor + HOOK)
    anchor = "    m.enter.step(c, m.embd, m.S, T);"
    change(
        main,
        anchor,
        anchor
        + """
    nck13::active = !nck13::seen && T >= 1024 && std::getenv("NCK_TRACE");
    if (nck13::active) nck13::seen = true;
    nck13::block = -1;""",
    )
    anchor = "        l.mix_junc.step(c, T);"
    change(
        main,
        anchor,
        anchor
        + """
        ++nck13::block;
        if (nck13::active) {
            nck13::save(c,m.g.rank,"mix",rad_buf_ptr(c,m.S),32*E*m.s.wr.streams*2);
            nck13::save(c,m.g.rank,"input",rad_buf_ptr(c,m.act.cq()),32*E);
        }""",
    )
    anchor = "        if (l.bl.ffn == '-') l.dense.step(c, batch);"
    change(
        main,
        anchor,
        """        if (nck13::active)
            nck13::save(c,m.g.rank,"ffn",rad_buf_ptr(c,m.S),32*E*m.s.wr.streams*2);
"""
        + anchor,
    )
    anchor = "    if (m.tail_write) m.tail_write->step(c, T);"
    change(main, anchor, "    nck13::active = false;\n" + anchor)
    gdp = model / "rad_block_gdp.h"
    anchor = "    out.step(c, w.o, w.out, T);"
    change(
        gdp,
        anchor,
        """    if (nck13::active && !nck13::block) {
        nck13::save(c,g.rank,"codes",rad_buf_ptr(c,w.o.cq()),32*zd);
        nck13::save(c,g.rank,"scales",rad_buf_ptr(c,w.o.cs()),32*zd/128*4);
        // Replay the three partials on TP1 without repacking a weight.
        // Mask whole scale groups, then restore them before the real step.
        if (g.world == 1) {
            if (zd != 1536 || w.o.cg() != 128 || !out.i8 || out.op_q) {
                rad_step_fail(c,"unexpected GDP projection for masked replay");
                return;
            }
            float original[32*12], masked[32*12];
            void* scales = rad_buf_ptr(c,w.o.cs());
            if (rad_memcpy_async(original,scales,sizeof(original),rad_stream(c)) < 0 ||
                rad_stream_sync(rad_stream(c)) < 0) {
                rad_step_fail(c,"cannot read GDP scales");
                return;
            }
            const int bounds[] = {0,5,10,12};
            for (int part=0; part<3; ++part) {
                for (int i=0; i<32*12; ++i)
                    masked[i] = i%12 >= bounds[part] && i%12 < bounds[part+1] ? original[i] : 0;
                if (rad_memcpy_async(scales,masked,sizeof(masked),rad_stream(c)) < 0 ||
                    rad_stream_sync(rad_stream(c)) < 0) {
                    rad_step_fail(c,"cannot mask GDP scales");
                    return;
                }
                out.step(c,w.o,w.out,T);
                nck13::save(c,part,"replay",rad_buf_ptr(c,w.out),32*g.n_embd*2);
            }
            if (rad_memcpy_async(scales,original,sizeof(original),rad_stream(c)) < 0 ||
                rad_stream_sync(rad_stream(c)) < 0) {
                rad_step_fail(c,"cannot restore GDP scales");
                return;
            }
        }
    }
"""
        + anchor
        + """
    if (nck13::active && !nck13::block)
        nck13::save(c,g.rank,"partial",rad_buf_ptr(c,w.out),32*g.n_embd*2);""",
    )
    anchor = "    if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);\n}"
    change(
        gdp,
        anchor,
        anchor[:-1]
        + """    if (nck13::active && !nck13::block)
        nck13::save(c,g.rank,"reduced",rad_buf_ptr(c,w.out),32*g.n_embd*2);
}""",
    )
    anchor = (
        "    /* The rotated quantisation of the input, when the experts are rotated"
    )
    scatter = "    /* topk + scatter fused, or the pair. In the fused op `w.ids` is an output. */"
    change(moe, scatter, FORCE + scatter)
    change(moe, anchor, ROUTES + anchor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    instrument(args.source, args.out)
