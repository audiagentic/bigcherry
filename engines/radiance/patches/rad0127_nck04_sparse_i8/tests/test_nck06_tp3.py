"""Compose the same pinned serving chain as GLM03 and run the TP3 rank geometry."""

import io
import itertools
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[5]
from _vtp_promotion_support import CANDIDATE_COMMIT, apply_all, load_patch_files, recipe
from glm03_harness import GLIMMER, HARNESS
from _vtp_promotion_support import radiance_checkout


def compile_dot_oracle(root, hip, binary):
    """Compile only. The operator runs the device test under a GPU lease."""
    shim = ROOT / "engines/radiance/shim"
    fixture = Path(__file__).resolve().parent / "fixtures/nck03_dot.hip"
    source = root / "dot.hip"
    start = hip.index("struct MxMeta {")
    stop = hip.index("\n}", hip.index("float mx_relu2c_f32(", start)) + 2
    load = hip.index("typedef r4d_u32x4 mx_g16")
    end = hip.index("\n}", hip.index("r4d_u32x4 mx_ldg16(", load)) + 2
    source.write_text(
        '#include "bc_gfx11_fp8.h"\n#include "r4d_mxfp4.h"\n#include "r4d_q8.h"\nnamespace {\n'
        + hip[start:stop]
        + "\n"
        + hip[load:end]
        + "\n"
        + fixture.read_text()
    )
    subprocess.run(
        [
            "hipcc",
            "--offload-arch=gfx1100",
            "-O3",
            "-ffp-contract=off",
            f"-I{shim}",
            f"-I{shim.parent}/components/libr3d-bc",
            f"-I{root}/libr4d",
            f"-I{root}/kernelcommon",
            source,
            "-o",
            binary,
        ],
        check=True,
    )


def model(name):
    path = ROOT / f"layouts/radiance/test/nemochonk-tp3-{name}.yaml"
    return yaml.safe_load(path.read_text())["models"]["nemochonk"]


class NemoRanks(unittest.TestCase):
    def test_matched_trials(self):
        a, b = model("pair"), model("three")
        for m, rows in [(a, "6144,6144,0"), (b, "4864,4864,2560")]:
            self.assertIn("ffn=" + rows, m["tp-ownership"])
            m["tp-ownership"] = m["tp-ownership"].replace(
                "ffn=" + rows, "ffn=controlled"
            )
            shares = list(map(int, m["expert-split"].split(",")))
            self.assertEqual(sum(shares), 512)
            self.assertTrue(all(n > 0 and n % 2 == 0 for n in shares))
            self.assertEqual(m["tp"], 3)
        self.assertEqual(a, b)

    def test_ownership(self):
        self.chain("nck06-tp3")

    @unittest.skipUnless(shutil.which("g++"), "needs g++")
    def test_down_writers(self):
        source = (ROOT / "engines/radiance/components/libr3d-bc/bc_nck_dot.h").read_text()
        helpers = source[source.index("constexpr int down_outputs"):source.index(
            "__global__ __launch_bounds__(256) void dot_decode_pair"
        )]
        fixture = Path(__file__).resolve().parent / "fixtures/nck26_down.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "writers"
            subprocess.run(
                ["g++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                input=fixture.read_text().replace("// PAIR_HELPERS", helpers),
                text=True, check=True,
            )
            subprocess.run([exe], check=True)

    def test_packed_sparse(self):
        self.assertIn(Path(__file__).resolve().parents[1].name, recipe()["patch-set"]["serving-core"]["patches"])
        self.chain("nck04-sparse-i8")

    def chain(self, experiment):
        source = radiance_checkout()
        if not source or not shutil.which("g++"):
            self.skipTest("set RADIANCE_SRC and install g++")
        core = recipe()["patch-set"]["serving-core"]["patches"]
        extra = recipe()["experiment"][experiment]["patches"]
        self.assertFalse(set(core) & set(extra))
        with tempfile.TemporaryDirectory(dir=os.getenv("TMPDIR")) as tmp:
            root = Path(tmp)
            data = subprocess.check_output(
                ["git", "-C", str(source), "archive", "--format=tar", CANDIDATE_COMMIT]
            )
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                tar.extractall(root, filter="data")
            for name in core + extra:
                files = load_patch_files(name)
                result = apply_all(files, root)
                self.assertTrue(all(f.ok for f in result), (name, result))
                if name in extra or name.startswith(("rad0125_", "rad0126_", "rad0127_")):
                    self.assertTrue(
                        all(
                            f.ok
                            and all(e.status == "already-applied" for e in f.results)
                            for f in apply_all(files, root)
                        )
                    )
            hip = (root / "libr4d/r4d_moe_mxfp4.hip").read_text()
            self.assertEqual(hip.count("#ifdef BC_NCK_DOT"), 3)
            schemas = (root / "abi/rad_op_schemas.h").read_text()
            down = schemas.split("kRadSp_150[]", 1)[1].split("};", 1)[0]
            self.assertIn('RAD_SP_IO("experts_total")', down)
            self.assertEqual(hip.count("nck_dot::dot_decode_pair,"), 1)
            fused = schemas.split("kRadSp_moe_relu2_fp8[]", 1)[1].split("};", 1)[0]
            self.assertIn('RAD_SP_IO("experts_total")', fused)
            graph = (root / "arch/common/rad_block_moe_q.h").read_text()
            self.assertEqual(graph.count('RAD_INT("experts_total", c.n_expert_all)'), 2)
            self.assertIn("cohorts.size() == 1 && co.base == 0 && co.len == c.n_expert", graph)
            self.assertIn('dtype && !std::strcmp(dtype, "mxfp4a8")', graph)
            self.assertIn('r4d_geti_or(a, "experts_total", 0)', hip)
            self.assertEqual(hip.count("nck_dot::dot_decode_wide<"), 1)
            self.assertEqual(hip.count("nck_dot::dot_decode<"), 2)
            self.assertEqual(hip.count("m.T <= nck_limits::small_routes"), 2)
            self.assertEqual(hip.count("m.topk == nck_limits::top_k"), 2)
            if experiment == "nck06-tp3" and (binary := os.getenv("NCK_DOT_TEST_OUT")):
                compile_dot_oracle(root, hip, binary)
            bringup = (root / "core/engine_bringup.cpp").read_text()
            block = bringup.split("/* NCK06_SPARES */", 1)[1].split(
                "/* ---- uneven worlds: each rank's own prefill staging ring", 1
            )[0]
            # rad0144's per-rank step (NCK27) follows rad0126's block and is not part of it.
            block = block.split("/* BC_RSC53: the per-rank step.", 1)[0]
            header = (root / "core/mem/vram_budget.h").read_text()
            rule = header[header.index("struct VramExpertsFirst {"):]
            rule = rule[:rule.index("\n}", rule.index("inline VramExpertsFirst vram_partial_fit")) + 2]
            guards = bringup[bringup.index("        const char* excluded = cfg_.kv_cache_tokens"):]
            guards = guards[:guards.index("        if (!cfg_.effective_expert_split.empty()")]
            fixture = Path(__file__).resolve().parent / "fixtures/nck08_resident.cpp"
            cpp = root / "resident.cpp"
            plan = (root / "core/bc_plan_memory.cpp").read_text()
            cap = plan.split('extern "C" int bc_serving_remote_settings', 1)[1]
            cap = cap[cap.index("bool bc_plan_memory_exact_helper_ownership"):].split("void bc_plan_memory_note_ranks", 1)[0]
            cpp.write_text(
                fixture.read_text().replace("// NCK08_BODY", block).replace("// NCK22_CAP", cap)
                .replace("// NCK23_RULE", rule).replace("// NCK23_GUARDS", guards)
            )
            binary = root / "resident"
            subprocess.run(["g++", "-std=c++17", cpp, "-o", binary], check=True)
            subprocess.run([binary], check=True)
            packed = experiment == "nck04-sparse-i8"
            if packed:
                check_sparse(root)
            shim = ROOT / "engines/radiance/shim"
            script = root / "nano_shape.cmake"
            script.write_text(
                f'include("{shim.parent}/components/kernel-shared/mxfp4/mxfp4_shape.cmake")\nmxfp4_shape("{root}/libr4d")\n'
            )
            subprocess.run(["cmake", "-P", script], cwd=root, check=True)
            rows = ROOT / "engines/radiance/components/libr3d-bc/grouped_quant_and_gdp_rows.h"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    f"-I{shim}",
                    "-I.",
                    "-Iabi",
                    "-Ilibr3d",
                    "-Ilibr4d",
                    "-Ikernelcommon",
                    "-x",
                    "c++",
                    "-fsyntax-only",
                    "-",
                ],
                cwd=root,
                input=f'#include "rad_abi.h"\n#include "{rows}"\nstatic_assert(grouped_quant_and_gdp::count == 14);\n',
                text=True,
                check=True,
            )
            arch = (root / "arch/common/rad_arch.h").read_text()
            helpers = arch[
                arch.index("inline bool bc_own_spec_ok") : arch.index(
                    "/* BC_VTP14_N2_LINEAR_HEADS"
                )
            ]
            start = arch.index("    /* BC_VTP14_N2_GEOM_OWNED")
            block = arch[
                start : arch.index("    int s;\n    /* The attention world", start)
            ]
            harness = HARNESS.replace("g.world = W;", "g.world = W; g.nck_owned_ok = argc>6;")
            cpp = root / "geometry.cpp"
            cpp.write_text(harness % (helpers, block))
            exe = root / "test"
            subprocess.run(["g++", "-std=c++17", str(cpp), "-o", str(exe)], check=True)

            def run(spec, opt=True, dims=("16", "1", "12288")):
                return subprocess.run(
                    [exe, spec, "3", *dims, *(["owned"] if opt else [])],
                    check=True,
                    text=True,
                    capture_output=True,
                ).stdout

            pair = model("pair")["tp-ownership"]
            self.assertIn("q=16@0 kv=1@0 kvoff=0 ff=0@12288", run(pair))
            self.assertIn("ff=2560@9728", run(model("three")["tp-ownership"]))
            self.assertIn("q=16@16", run(GLIMMER, False, ("32", "2", "19968")))
            self.assertIn("refused", run(pair, False))
            for old, new in [
                ("kvfirst=0,0,0;", ""),
                ("0,0,16", "1,0,15"),
                ("0,0,1;", "0,0,0;"),
                ("6144,6144", "6145,6143"),
                ("1024", "1023"),
                ("lv=10,10", "lv=12,8"),
                ("shx", "other"),
            ]:
                self.assertIn("refused", run(pair.replace(old, new)), old)
            (root / "inc").mkdir()
            (root / "inc/arch").symlink_to(root / "arch/common")
            # Use the pin's recording builder, actual 72 sublayers and IQ8R encodings.
            # Activate exactly one layer in the pin's recording builder, leaving
            # every other layer on its normal local path.
            remote = ROOT / "engines/radiance/components/moe-remote/engine"
            fake = root / "tests/bc_moe_remote_fakes.h"
            shutil.copyfile(remote / fake.name, fake)
            self.assertIn('#include "bc_moe_remote_fakes.h"', (root / "tests/arch_fakes.h").read_text())
            source = fake.read_text()
            for fn in ("wanted", "wanted_upto", "layer_needed"):
                at = source.index("int bc_moe_remote_" + fn + "(")
                end = source.index("}", at)
                enabled = 'std::getenv("NCK_REMOTE") != nullptr'
                head = source[at : source.index("{", at)]
                if fn == "layer_needed":
                    head = head.replace(", int)", ", int layer)")
                    enabled += " && layer == 5"
                source = (
                    source[:at] + head + "{ return " + enabled + "; " + source[end:]
                )
            needle = "const BcMoeRemoteExpert*) { return 0; }"
            self.assertIn(needle, source)
            source = source.replace(
                needle,
                """const BcMoeRemoteExpert* expert) {
    if (!std::getenv("NCK_REMOTE")) return 0;
    return expert && expert->swiglu_limit == 16.0 && expert->flags == 4u &&
           expert->format == ((1u << 1) | (1u << 12)) ? 0 : -1;
}""",
            )
            fake.write_text("#include <cstdlib>\n" + source)
            fixture = root / "tests/mistrallarge5_test.cpp"
            baseline = '#include "../core/mem/packed_kv.h"\n' + fixture.read_text()
            begin = baseline.index(
                "    RadEncoding i8h =",
                baseline.index("TEST(mistrallarge5_mtp_fusions"),
            )
            enc = baseline[begin : baseline.index("    for (int world", begin)]
            fixture.write_text(
                baseline.replace(
                    "RAD_TEST_MAIN()",
                    "TEST(nck06_release) {\n" + enc + RANKS + "\nRAD_TEST_MAIN()",
                )
            )
            exe = root / "ranks"
            subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-I" + str(remote / "abi"),
                    "-I" + str(remote / "arch/common"),
                    "-I" + str(root / "arch/common"),
                    "-I" + str(root / "inc"),
                    "-I" + str(root / "abi"),
                    str(fixture),
                    "-ldl",
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            for arm, remote, empty in itertools.product(
                ("pair", "three"), (False, True), (False, True)
            ):
                m = model(arm)
                if empty:
                    m["tp-ownership"] = (
                        m["tp-ownership"]
                        .replace("10,10,4", "12,12,0")
                        .replace("1536,1536,1024", "2048,2048,0")
                    )
                subprocess.run(
                    [exe, "nck06_release"],
                    env={
                        **{k: v for k, v in os.environ.items() if k != "NCK_REMOTE"},
                        **({"NCK_REMOTE": "1"} if remote else {}),
                        "NCK_SPEC": m["tp-ownership"],
                        "NCK_PACKED": str(int(packed)),
                        "NCK_EXPERTS": m["expert-split"],
                    },
                    check=True,
                    timeout=45,
                )


RANKS = r"""
    Chonk f;
    f.release();
    const bool packed_trial = std::atoi(std::getenv("NCK_PACKED"));
    if (packed_trial) {
        RadArchProbe probe{};
        REQUIRE_EQ(mistrallarge5::probe(f.meta(),&probe),RAD_OK);
        CHECK_EQ(probe.kv_layout_ok,1u<<RAD_KVQ_B16I8);
        for (int spec : {0,3}) {
            RadBuilder b;
            set_full_iq8r_128(b);
            RadBuildCtx ctx=build_ctx(0,1);
            ctx.kv_dtype=RAD_U8;
            ctx.kv_layout=RAD_KVQ_B16I8;
            ctx.max_spec=spec;
            REQUIRE_EQ(mistrallarge5::declare(&b,f.meta(),&ctx),RAD_OK);
            auto batch=kit(b,{1,1},{8});
            auto passes=run_passes(b,mistrallarge5::step,{batch.get()},0,1);
            CHECK_PASSES(b,passes);
        }
        for (int world : {1,2,4}) {
            RadBuilder b;
            set_full_iq8r_128(b);
            RadBuildCtx ctx=build_ctx(0,world);
            ctx.kv_dtype=RAD_U8;
            ctx.kv_layout=world==1 ? RAD_KVQ_B16F8 : RAD_KVQ_B16I8;
            CHECK_EQ(mistrallarge5::declare(&b,f.meta(),&ctx),RAD_E_UNSUPPORTED);
        }
    }
    for (int rank = 0; rank < 3; ++rank) {
        for (const char* split : {"2,2,508", "252,252,8", "10,10,492", "214,214,84"}) {
            RadBuilder b;
            set_full_iq8r_128(b);
            RadBuildCtx ctx=build_ctx(rank,3);
            ctx.tp_ownership=std::getenv("NCK_SPEC");
            ctx.expert_split=split;
            const bool valid = std::string(split) == "10,10,492" || std::string(split) == "214,214,84";
            const int expected = valid ? RAD_OK : RAD_E_INVAL;
            CHECK_EQ(mistrallarge5::declare(&b,f.meta(),&ctx),expected);
        }
    }
    // Mixed TP2: the XTX owns dense FFN and the R9700 owns all sparse attention.
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        set_full_iq8r_128(b);
        RadBuildCtx ctx=build_ctx(rank,2);
        ctx.max_spec=3;
        ctx.tp_ownership="kv=0,1;kvfirst=0,0;q=0,16;lk=12,12;lv=12,12;ffn=12288,0;shx=2048,2048";
        ctx.expert_split="210,302";
        if (packed_trial) {
            ctx.kv_layout=RAD_KVQ_B16I8;
            ctx.kv_dtype=RAD_U8;
        }
        REQUIRE_EQ(mistrallarge5::declare(&b,f.meta(),&ctx),RAD_OK);
        auto& m=*mistrallarge5::models[rank];
        CHECK_EQ(m.g.attn_zero,rank==0);
        CHECK_EQ(m.moe_cfg.expert_base,rank==0 ? 0 : 210);
        CHECK_EQ(m.moe_cfg.n_expert,rank==0 ? 210 : 302);
    }
    std::vector<std::string> reference;
    for (int spec : {0, 3}) for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        set_full_iq8r_128(b);
        RadBuildCtx ctx=build_ctx(rank,3);
        ctx.max_spec=spec;
        const bool mixed = packed_trial;
        if (mixed) {
            ctx.kv_layout=RAD_KVQ_B16I8;
            ctx.kv_dtype=RAD_U8;
        }
        ctx.tp_ownership=std::getenv("NCK_SPEC");
        ctx.expert_split=std::getenv("NCK_EXPERTS");
        REQUIRE_EQ(mistrallarge5::declare(&b,f.meta(),&ctx),RAD_OK);
        auto& m=*mistrallarge5::models[rank];
        if (std::getenv("NCK_REMOTE")) {
            auto* pub = find_op(b,"moe_mailbox_publish");
            REQUIRE(pub);
            CHECK_EQ(pint(pub,"n"),768);
            CHECK_EQ(pint(pub,"layer"),5);
            CHECK_EQ(pint(pub,"bf16_input"),1);
            CHECK_EQ(pint(pub,"top_k"),10);
            CHECK_EQ(count_op(b,"moe_mailbox_add"),1);
        } else CHECK_EQ(count_op(b,"moe_mailbox_publish"),0);
        for (auto w : {m.token, m.head}) {
            auto& weight=b.weights.at(w-1);
            CHECK_EQ(weight.span_set,true);
            CHECK_EQ(weight.span_lo,m.g.vocab_off);
            CHECK_EQ(weight.span_hi,m.g.vocab_off+m.g.n_vocab);
        }
        CHECK_EQ(m.moe_cfg.expert_base,rank*204);
        CHECK_EQ(m.moe_cfg.n_expert,rank==2 ? 104 : 204);
        const bool empty = std::string(ctx.tp_ownership).find("lk=12") != std::string::npos;
        CHECK_EQ(m.gdp_cfg.n_head,rank==2 ? (empty ? 0 : 4) : (empty ? 12 : 10));
        CHECK_EQ(m.g.attn_zero,rank!=2);
        int paged=0;
        for(const auto& kv:b.kv_groups) if(kv.d.kind == RAD_KV_FULL) {
            ++paged;
            CHECK_EQ(kv.zero,rank!=2);
        }
        CHECK_EQ(paged,2+int(mixed && spec));
        if (mixed) {
            int packed=0, index=0, draft=0;
            for (const auto& kv:b.kv_groups) if (kv.d.kind==RAD_KV_FULL) {
                if (kv.d.kv_layout==RAD_KVQ_B16I8) {
                    CHECK_EQ(kv.d.dtype,RAD_U8);
                    CHECK_EQ(kv.d.head_dim,256);
                    CHECK_EQ(bc_kv_group_row_elems(kv.d.kv_layout,kv.d.dtype,kv.d.head_dim),784);
                    CHECK_EQ(rad::packed_kv_block_bytes(kv.d,16,8),784*16*8);
                    ++packed;
                } else if (kv.d.dtype==RAD_U8) {
                    CHECK_EQ(kv.d.head_dim,66);
                    ++index;
                } else if (kv.d.dtype==RAD_BF16) ++draft;
            }
            CHECK_EQ(packed,1);
            CHECK_EQ(index,1);
            CHECK_EQ(draft,int(spec!=0));
        }
        const bool pair = std::string(ctx.tp_ownership).find("ffn=6144") != std::string::npos;
        CHECK_EQ(m.g.n_ff,rank==2 ? (pair ? 0 : 2560) : (pair ? 6144 : 4864));
        CHECK_EQ(m.g.own_ff_lo,rank*(pair ? 6144 : 4864));
        CHECK_EQ(m.g.own_shared,rank==2 ? (empty ? 0 : 1024) : (empty ? 2048 : 1536));
        CHECK_EQ(m.g.own_shared_lo,rank*(empty ? 2048 : 1536));
        std::vector<std::string> schedule;
        int published = 0, merged = 0;
        auto record = [&](const auto& passes) {
            for (const auto& pass : passes) {
                for (const auto& issue : pass->issues) {
                    const auto* op = b.op_of(issue.op);
                    if (!op) continue;
                    const std::string name = op->op;
                    if (name == "moe_mailbox_publish") {
                        CHECK_EQ(published,merged);
                        ++published;
                    }
                    if (name == "moe_mailbox_add") {
                        ++merged;
                        CHECK_EQ(published,merged);
                    }
                    if (name == "all_reduce" || name == "all_gather" || name.starts_with("ar_"))
                        schedule.push_back(name + "/" + std::to_string(issue.n));
                }
                CHECK_EQ(published,merged);
                schedule.push_back("end");
            }
        };
        auto batch = kit(b,{1,1},{8});
        auto passes=run_passes(b,mistrallarge5::step,{batch.get()},rank,3);
        CHECK_PASSES(b,passes);
        record(passes);
        CHECK(schedule.size()>1);
        CHECK_EQ(published>0,std::getenv("NCK_REMOTE")!=nullptr);
        if(spec) {
            REQUIRE(m.have_mtp);
            for (int streams : {1,4}) {
                auto verify=kit(b,{},std::vector<int>(streams,4),40);
                auto history=history_pass(b,*verify);
                auto r2=round_pass(b,streams,2);
                auto r3=round_pass(b,streams,3);
                auto v=run_passes(b,mistrallarge5::step,
                    {verify.get(),history.get(),r2.get(),r3.get()},rank,3);
                CHECK_PASSES(b,v);
                record(v);
                auto cache=context_pass(b,*verify);
                auto c=run_passes(b,mistrallarge5::step,{verify.get(),cache.get()},rank,3);
                CHECK_PASSES(b,c);
                record(c);
            }
        }
        if (!rank) reference = schedule;
        else CHECK(reference == schedule);
    }
}
"""


def check_sparse(root):
    # Exercise libref's operand validation with the pin's tensor helpers.
    base = (root / "tests/ref_test.cpp").read_text()
    helpers = base[base.index("int64_t dt_bytes(") : base.index("struct T {")]
    for name in ("T", "A"):
        begin = base.index("struct " + name + " {")
        helpers += base[begin : base.index("\n};", begin) + 3] + "\n"
    # Compile the actual value unpacker on the host. Only the device qualifiers
    # and vector declarations are adapted, keeping all byte offsets unchanged.
    hip = (root / "libr4d/r4d_attn_mqa_sparse_h256.hip").read_text()
    # Full and masked groups have separate load sites in each addressing mode.
    for address in ("kv + (size_t)off[j]", "rp[j]"):
        if hip.count(f"raw_v[j] = nck_value_rad0127<Packed>({address}, lane);") != 2:
            raise AssertionError(f"incomplete sparse mixed dispatch at {address}")
    if "raw_v[j] = *(g_cu32x4)" in hip:
        raise AssertionError("raw BF16 load bypasses the packed sparse reader")
    # Compose does not compile: a launch flag renamed by a pin bump would otherwise reach the build.
    passed = set(re.findall(r"emit_mqa_main<[^>]*>\(s, (\w+),", hip))
    if not passed or any(f"const bool {name} =" not in hip for name in passed):
        raise AssertionError(f"sparse dispatch passes an undeclared chain flag: {sorted(passed)}")
    begin = hip.index(
        "template <bool Packed>\n__device__ __forceinline__ r4d_u32x4 nck_value_rad0127"
    )
    unpack = hip[begin : hip.index("template <bool H8, bool Packed>", begin)]
    unpack = unpack.replace("__device__ __forceinline__", "inline").replace(
        "ext_vector_type(8)", "vector_size(8)"
    )
    fmt = (root / "libr4d/r4d_b16_kv.h").read_text()
    fmt = fmt[
        fmt.index("template<RadKVLayout Layout> struct R4dKvBytes") : fmt.index(
            "constexpr bool r4d_b16_layout"
        )
    ]
    path = root / "mixed.cpp"
    source = (
        r"""
#include "rad_builder.h"
#include "ref_common.h"
#include "ref_ops.h"
#include <cassert>
#include <deque>
#include <string>
#include <vector>
using namespace ref;
constexpr int kD=256;
using r4d_u32x4 = uint32_t __attribute__((vector_size(16)));
using g_cu32x4 = const r4d_u32x4*;
using v8s_t = short __attribute__((vector_size(16)));
"""
        + fmt
        + unpack
        + helpers
        + (Path(__file__).resolve().parent / "fixtures/nck04_sparse.cpp").read_text()
    )
    path.write_text(source)
    exe = root / "mixed"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Iabi",
            "-Ilibref",
            "-Ilibquant",
            "-ffp-contract=off",
            path,
            "libref/ref_sdsa.cpp",
            "-o",
            exe,
        ],
        cwd=root,
        check=True,
    )
    subprocess.run([exe], check=True)
