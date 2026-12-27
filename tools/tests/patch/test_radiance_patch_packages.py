"""Mechanics tests for RAD01 Radiance patch packages.

These intentionally load patch.py directly instead of the registry: until RAD01 PR 2,
registry discovery is rooted at engines/llamacpp/patches.
"""

from __future__ import annotations

import atexit
import functools
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patcher import apply_all
from _vtp_promotion_support import CANDIDATE_COMMIT
from test_vtp14_n1_rank_code_selection import radiance_checkout

SERVING_COMPONENT = REPO / "engines" / "radiance" / "components" / "serving"
_GENERATED_CODEC: dict[str, Path] = {}


def generated_serving_codec(test: unittest.TestCase, compiler: str) -> Path:
    """The serving codec (serving_types.h, serving_codec.{h,cpp}) generated from contract/serving.toml by the
    component's own bc_contract_gen, exactly as the build does (bc_generate_serving_v3). Built once per test process."""
    if compiler in _GENERATED_CODEC:
        return _GENERATED_CODEC[compiler]
    serving = SERVING_COMPONENT
    work = Path(tempfile.mkdtemp(prefix="bc-serving-codec-"))
    gen = work / "bc_contract_gen"
    out = work / "generated"
    out.mkdir()
    build = subprocess.run(
        [compiler, "-std=c++20", "-O1", f"-I{serving}", f"-I{serving / 'contract'}", f"-I{serving / 'third_party'}",
         str(serving / "contract" / "generate.cpp"), str(serving / "contract" / "registry.cpp"),
         str(serving / "jcs.cpp"), str(serving / "sha256.cpp"), "-o", str(gen)],
        capture_output=True, text=True, check=False)
    test.assertEqual(build.returncode, 0, f"bc_contract_gen: {build.stderr}")
    run = subprocess.run([str(gen), str(serving / "contract" / "serving.toml"), str(out)], capture_output=True, text=True, check=False)
    test.assertEqual(run.returncode, 0, f"bc_contract_gen run: {run.stderr}")
    _GENERATED_CODEC[compiler] = out
    return out


def manifest_library_sources() -> list[Path]:
    """The v2/ sources of bc_add_manifest_library, read from bc_serving_v2.cmake (the ONE source list every build
    compiles), so these compile tests cannot fall behind it."""
    text = (SERVING_COMPONENT / "bc_serving_v2.cmake").read_text(encoding="utf-8")
    body = text.split("function(bc_add_manifest_library target abi generated)", 1)[1].split("endfunction()", 1)[0]
    names = re.findall(r'"\$\{src\}/v2/([A-Za-z0-9_]+\.cpp)"', body)
    if not names:
        raise AssertionError("bc_add_manifest_library lists no v2 sources")
    return [SERVING_COMPONENT / "v2" / n for n in names]

PACKAGES = REPO / "engines" / "radiance" / "patches"
#: the upstream files these tests read, taken from the pinned revision of the radiance checkout
SOURCE_FILES = (
    "abi/rad_types.h", "arch/common/rad_arch.h", "arch/common/rad_block_hc.h", "arch/qwen4exp_fp8/rad_block_mtp_hc.h",
    "arch/qwen4exp_fp8/qwen4exp_fp8.cpp", "arch/common/rad_block_moe_q.h",
    "core/CMakeLists.txt", "core/config.cpp", "core/engine.cpp", "core/engine.h", "core/engine_bringup.cpp", "core/engine_load.cpp", "core/engine_server.cpp",
    "core/fleet/fleet.cpp", "core/main.cpp", "core/place/planner.cpp", "core/runtime/ctx.cpp", "core/runtime/ctx.h",
    "core/runtime/issue.cpp",
    "tests/CMakeLists.txt", "tests/arch_fakes.h",
)


@functools.lru_cache(maxsize=None)
def fixture() -> Path:
    """A pristine tree of SOURCE_FILES, made once per process; tests that need it skip without a checkout."""
    checkout = radiance_checkout()
    if checkout is None:
        raise unittest.SkipTest("no radiance checkout with the pinned revision; set RADIANCE_SRC")
    temp = tempfile.TemporaryDirectory()
    atexit.register(temp.cleanup)
    root = Path(temp.name)
    for relative in SOURCE_FILES:
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{CANDIDATE_COMMIT}:{relative}"]))
    return root

# rad0001 is superseded by radiance 1.7.0 (Engine::~Engine drains the mover stream itself) and is not applied.
RAD0002 = "rad0002_moe_remote_handoff"
RAD0004 = "rad0004_moe_remote_diagnostics"
RAD0106 = "rad0106_moe_route_observer"
RAD0070 = "rad0070_managed_native_entry"
RAD0011 = "rad0011_plan_memory"

#: package -> (file, a line that must be unique in it as applied, its replacement that breaks the anchor)
CASES = {
    "rad0102_native_device_weight_tables": (
        "core/runtime/issue.cpp",
        "int Ctx::table_refresh(rad_op h, int operand, WeightTable& t) {",
        "int Ctx::table_refresh(rad_op h, int operand, WeightTable& other) {",
    ),
    RAD0002: (
        "arch/common/rad_block_moe_q.h",
        "rad_op op_ar = 0, op_add = 0;",
        "rad_op op_ar = 0, op_add = 0, int changed_shape;",
    ),
    RAD0004: (
        "arch/common/rad_block_moe_q.h",
        "if (shared && !sh_dn_first) sh_down.step(c_, w.sff, w.sout, T, r0, rows);",
        "if (shared && !sh_dn_first) sh_down.step(c_, w.sff, w.sout, T, r0, rows + 0);",
    ),
    RAD0070: (
        "core/main.cpp",
        "int main(int argc, char** argv) {",
        "int main(int argc, char** argv, char** envp) {",
    ),
}

#: packages that must already be applied for a package to apply (patch.toml `requires`)
PREREQUISITES = {RAD0004: (RAD0002,)}


#: the core files rad0002 edits (everything else it ships is a file of its own)
RAD0002_CORE_FILES = (
    "arch/common/rad_arch.h",
    "arch/common/rad_block_hc.h",
    "arch/qwen4exp_fp8/rad_block_mtp_hc.h",
    "arch/qwen4exp_fp8/qwen4exp_fp8.cpp",
    "arch/common/rad_block_moe_q.h",
    "core/engine.cpp",
    "core/engine.h",
    "core/engine_bringup.cpp",
    "core/engine_load.cpp",
    "core/engine_server.cpp",
    "core/place/planner.cpp",
    "core/runtime/ctx.cpp",
    "core/runtime/ctx.h",
)


def _load(package_id: str):
    path = PACKAGES / package_id / "patch.py"
    spec = importlib.util.spec_from_file_location(f"radiance_{package_id}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    patches = getattr(module, "PATCHES", None)
    if patches is None:
        patch = getattr(module, "PATCH", None)
        patches = (patch,) if patch is not None else ()
    if not patches:
        raise AssertionError(f"{package_id} exports neither PATCH nor PATCHES")
    return tuple(patches)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


class TestRadiancePatchPackages(unittest.TestCase):
    def _tree(self):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        shutil.copytree(fixture(), root, dirs_exist_ok=True)
        return temp, root

    def _prepared(self, package_id):
        """A fresh fixture tree with the package's prerequisites applied."""
        temp, root = self._tree()
        for required in PREREQUISITES.get(package_id, ()):
            results = apply_all(list(_load(required)), root)
            self.assertTrue(all(result.ok for result in results), results)
        return temp, root

    def test_apply_output_and_idempotence(self):
        for package_id in CASES:
            with self.subTest(package=package_id):
                temp, root = self._prepared(package_id)
                try:
                    patches = _load(package_id)
                    before = {
                        patch.path: (root / patch.path).read_text(encoding="utf-8")
                        for patch in patches
                        if (root / patch.path).exists()
                    }
                    first = apply_all(list(patches), root)
                    self.assertTrue(all(result.ok for result in first), first)
                    first_status = {}
                    for patch, result in zip(patches, first):
                        self.assertEqual(patch.path, result.path)
                        for edit, outcome in zip(patch.edits, result.results):
                            expected = (
                                "not-applicable"
                                if edit.applies_if and not re.search(edit.applies_if, before.get(patch.path, ""), re.MULTILINE)
                                else "applied"
                            )
                            self.assertEqual(outcome.status, expected, f"{package_id}:{patch.path}:{edit.id}")
                            first_status[(patch.path, edit.id)] = outcome.status
                    for patch in patches:
                        text = (root / patch.path).read_text(encoding="utf-8")
                        for edit in patch.edits:
                            if first_status[(patch.path, edit.id)] == "not-applicable":
                                continue
                            self.assertRegex(
                                text,
                                re.compile(edit.guard_pattern(), re.MULTILINE),
                                f"{package_id}:{patch.path}:{edit.id}",
                            )

                    after_first = _snapshot(root)
                    second = apply_all(list(patches), root)
                    self.assertTrue(all(result.ok for result in second), second)
                    for patch, result in zip(patches, second):
                        self.assertEqual(patch.path, result.path)
                        for edit, outcome in zip(patch.edits, result.results):
                            expected = (
                                "already-applied"
                                if first_status[(patch.path, edit.id)] == "applied"
                                else "not-applicable"
                            )
                            self.assertEqual(outcome.status, expected, f"{package_id}:{patch.path}:{edit.id}")
                    self.assertEqual(_snapshot(root), after_first)
                finally:
                    temp.cleanup()

    def test_rad0004_does_not_apply_without_rad0002(self):
        """The diagnostics hang off rad0002's extension point; on the bare pin they fail closed and write nothing."""
        temp, root = self._tree()
        try:
            before = _snapshot(root)
            results = apply_all(list(_load(RAD0004)), root)
            self.assertTrue(any(not result.ok for result in results), results)
            self.assertEqual(_snapshot(root), before)
        finally:
            temp.cleanup()

    @staticmethod
    def _added_lines(before: str, after: str) -> list[str]:
        import difflib

        return [
            line[1:]
            for line in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
            if line.startswith("+") and not line.startswith("+++")
        ]

    def test_rad0002_encoder_pass_skips_the_ticket_setter(self):
        """RUM37: an encoder pass (b->enc) has no admitted ticket and runs no MoE layer, so Ctx::run_step must not
        call before_pass for it; every other pass still does, and the edit applies once (a second apply is a no-op)."""
        temp, root = self._tree()
        try:
            patches = _load(RAD0002)
            self.assertTrue(all(result.ok for result in apply_all(list(patches), root)))
            text = (root / "core/runtime/ctx.cpp").read_text(encoding="utf-8")
            call = "(b->enc == 0 && bc_moe_remote_before_pass(bc_remote_, rank_, bc_remote_ticket_, stream_) < 0)"
            self.assertEqual(text.count(call + " ? RAD_E_STATE : run_pass(b);"), 1)
            self.assertEqual(text.count("bc_moe_remote_before_pass(bc_remote_"), 1)
            engine = (root / "core/engine.cpp").read_text(encoding="utf-8")
            self.assertEqual(engine.count("b->enc ? BcMoeRemoteTicket{} : bc_remote_admission_.issued_ticket()"), 1)
            self.assertNotIn("bc_remote_admission_.generation(), bc_remote_admission_.issued_ticket())", engine)
            again = apply_all(list(patches), root)
            self.assertTrue(all(result.ok for result in again))
            self.assertEqual((root / "core/runtime/ctx.cpp").read_text(encoding="utf-8"), text)
        finally:
            temp.cleanup()

    def _encoder_ticket_binary(self, root, ctx_text, engine_text, name):
        """Compile engines/radiance/tests/encoder_pass_ticket_test.cpp against the generated extension with the two
        patched lines cut out of the applied tree (the rank-thread issue call, Ctx::run_step's before_pass line)."""
        import re
        import subprocess

        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("C++ compiler unavailable")
        step = re.search(r"^\s*const int rc = .*run_pass\(b\);$", ctx_text, re.M)
        issue = re.search(r"^\s*r\.ctx\.bc_moe_remote_issue\(.*\);$", engine_text, re.M)
        self.assertTrue(step and issue)
        gen = root / "encoder-ticket" / name
        gen.mkdir(parents=True)
        (gen / "device").mkdir()
        (gen / "device" / "device.h").write_text("#pragma once\nenum { RAD_OK=0, RAD_E_STATE=-1, RAD_E_DEVICE=-2 };\n", encoding="utf-8")
        (gen / "step_line.inc").write_text(step.group(0) + "\n", encoding="utf-8")
        (gen / "issue_line.inc").write_text(issue.group(0) + "\n", encoding="utf-8")
        binary = gen / "test"
        compiled = subprocess.run(
            [compiler, "-std=c++17", "-I", str(gen), "-I", str(root / "abi"), "-I", str(root / "core/place"),
             str(REPO / "engines/radiance/tests/encoder_pass_ticket_test.cpp"),
             str(root / "core/place/bc_moe_remote.cpp"), "-ldl", "-pthread", "-o", str(binary)],
            capture_output=True, text=True, check=False)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        return subprocess.run([str(binary)], capture_output=True, text=True, timeout=30, check=False)

    def test_rad0002_encoder_pass_ticket_matrix_and_mutations(self):
        """RUM37 card-free matrix on the patched lines (exact call counts), and mutations that must FAIL it: bypassing
        admission for every pass, or for multimodal text prefill (enc == 0, n_mm_rows > 0), or not publishing the empty
        ticket for an encoder pass."""
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            ctx = (root / "core/runtime/ctx.cpp").read_text(encoding="utf-8")
            engine = (root / "core/engine.cpp").read_text(encoding="utf-8")
            good = self._encoder_ticket_binary(root, ctx, engine, "good")
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertIn("ok", good.stdout)
            guard = "(b->enc == 0 && "
            self.assertEqual(ctx.count(guard), 1)
            for label, mutant in (("all", "(false && "), ("mm", "(b->enc == 0 && b->n_mm_rows == 0 && ")):
                bad = self._encoder_ticket_binary(root, ctx.replace(guard, mutant, 1), engine, "mut-" + label)
                self.assertNotEqual(bad.returncode, 0, f"mutation {label} survived the matrix")
            stale = engine.replace("b->enc ? BcMoeRemoteTicket{} : ", "", 1)
            self.assertNotEqual(stale, engine)
            bad = self._encoder_ticket_binary(root, ctx, stale, "mut-issue")
            self.assertNotEqual(bad.returncode, 0, "an encoder pass handed the parent's ticket survived the matrix")
        finally:
            temp.cleanup()

    def test_rad0002_core_edits_are_thin_calls_into_the_extension_point(self):
        """Policy lives in rad0002's own files and the plugin: every added code line in an upstream file calls the
        extension point, including the preplaced filter."""
        temp, root = self._tree()
        try:
            patches = _load(RAD0002)
            core_edits = {
                p.path: len(p.edits)
                for p in patches
                if not p.create and not p.path.startswith("tests/")
            }
            self.assertEqual(set(core_edits), set(RAD0002_CORE_FILES))
            self.assertEqual(sum(core_edits.values()), 45)
            self.assertEqual(sum(1 for p in patches if p.create), 5)
            self.assertTrue(all(result.ok for result in apply_all(list(patches), root)))
            for relative in RAD0002_CORE_FILES:
                added = self._added_lines(
                    (fixture() / relative).read_text(encoding="utf-8"),
                    (root / relative).read_text(encoding="utf-8"),
                )
                code = [line.strip() for line in added if line.strip() and not line.strip().startswith(("/*", "*"))]
                # the lines of the package's multi-line edits (a call spread over lines, a guarded block)
                block_lines = {l.strip() for patch in patches if patch.path == relative for edit in patch.edits
                               if edit.text.count("\n") > 3 for l in edit.text.splitlines()}
                for line in code:
                    if line.startswith(("(c.expert_rot ? gin_q", ": gin_q != w.h.q")):   # the continuation of rad0002's own call
                        continue
                    if line == "scatter_inv ? brows(w.inv, rows * k) : RAD_NONE);":
                        self.assertIn("bc_remote.after_route(c_, *this, T, r0, rows, ecnt,\n", (root / relative).read_text())
                        continue
                    if line in block_lines:
                        continue
                    self.assertRegex(
                        line, r"bc_moe_remote|bc_remote|BcMoeRemote", f"{relative}: {line}"
                    )
                text = (root / relative).read_text(encoding="utf-8")
                self.assertNotIn("rad_moe_remote", text, relative)
                self.assertNotIn('getenv("R3_MOE', text, relative)
                # the shadow compare and mask-only machinery is rad0004's, not rad0002's
                self.assertNotIn("moe_mailbox_shadow", text, relative)
                self.assertNotIn("moe_mailbox_mask_ref", text, relative)
        finally:
            temp.cleanup()

    def test_rad0002_local_moe_layer_keeps_reducing_hyperconn_write(self):
        """A 35/40 pruned local MoE layer must not lose its HyperConn all-reduce.

        Exercise the actual composed C++ predicates rather than a Python policy
        duplicate. The old incomplete port omitted the source-layer flag and
        returned false for takes_ar on all 35 local layers.
        """
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            block = (root / "arch/common/bc_moe_remote_block.h").read_text()
            hc = (root / "arch/common/rad_block_hc.h").read_text()
            pred = re.search(r"inline bool bc_moe_remote_hc_open\([^}]+?\}", block)
            takes = re.search(r"    bool takes_ar\(int64_t T\) const \{[^\n]+\}", hc)
            self.assertIsNotNone(pred)
            self.assertIsNotNone(takes)
            src = """
#include <cstdint>
struct Geom { int bc_remote = 1; };
bool bc_moe_remote_wanted(int, int64_t) { return true; }
bool bc_moe_remote_shadow(int) { return false; }
bool bc_moe_remote_fuses(const Geom&, int64_t t, int64_t, int64_t) { return t <= 1; }
""" + pred.group(0) + """
struct Source { int64_t top_k = 8; bool bc_remote_layer = false; };
struct HyperConn {
    Source gsrc{};
    Geom g{};
    int64_t gather_rows = 4, gather_rows6 = 0;
    int ar_write(int64_t) const { return 1; }
""" + takes.group(0) + """
};
int main() {
    HyperConn local;
    if (!local.takes_ar(3)) return 1;  // local layer needs reducing write
    if (!local.takes_ar(1)) return 2;  // local layer also needs fused reducing write
    local.gsrc.bc_remote_layer = true;
    if (local.takes_ar(3)) return 3;   // remote, unfused: block owns reduction
    if (!local.takes_ar(1)) return 4;  // remote, fused: HyperConn owns reduction
    return 0;
}
"""
            with tempfile.TemporaryDirectory() as d:
                source = Path(d) / "local_reduce.cpp"
                binary = Path(d) / "local_reduce"
                source.write_text(src)
                compile = subprocess.run(["c++", "-std=c++17", str(source), "-o", str(binary)],
                                         capture_output=True, text=True)
                self.assertEqual(compile.returncode, 0, compile.stderr)
                run = subprocess.run([str(binary)], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0,
                                 f"local/remote HyperConn reduction mismatch: {run.returncode} {run.stderr}")
        finally:
            temp.cleanup()

    def test_rad0002_handoff_output_on_the_pin(self):
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            moe = (root / "arch/common/rad_block_moe_q.h").read_text(encoding="utf-8")
            # Remote hand-off must not globally change the normal router/top-k arithmetic.
            self.assertIn("const bool rfused = op_router_fused && rows <= router_fused_rows;", moe)
            self.assertIn("} else if (op_topk_scatter && rows <= topk_scatter_rows) {", moe)
            self.assertNotIn("rfused = !", moe)
            # the call sites, in pass order: route -> (grouped GEMMs) -> merge replaces gather -> all-reduce
            declare = moe.index("RAD_ARCH_TRY(bc_remote.declare(b, *this, reg, l));")
            self.assertLess(moe.index('op_add = rw(b, RAD_OP(b, "add",'), declare)
            self.assertLess(declare, moe.index("xp_parts.assign("))
            # One publication per pass. The second would clear the first's flags after masking its IDs.
            self.assertEqual(moe.count("bc_remote.after_route("), 1)
            after_route = moe.index("bc_remote.after_route(c_, *this, T, r0, rows, ecnt,")
            self.assertIn("scatter_inv ? brows(w.inv, rows * k) : RAD_NONE", moe[after_route:after_route + 160])
            # the first grouped GEMM's weight table after the route (2.9.0 builds it per cohort; it was `n4[4]` before)
            n4 = moe.index("RAD_WTAB(", after_route)
            hq = moe.index("RAD_ISSUE_N(c_, op_hq, rows")
            self.assertLess(hq, after_route)
            self.assertLess(after_route, n4)
            merge = moe.index("if (!bc_remote.merge(c_, *this, T, r0, rows) &&")
            gather = moe.index("RAD_ISSUE_N(c_, op_gather, rows")
            ar = moe.index("if (own_ar && issues_ar(T, rows)) issue_ar(c_, r0, rows, false);")
            self.assertLess(n4, merge)
            self.assertLess(merge, gather)
            self.assertLess(gather, ar)
            # RAD49: a handed-off step that fuses (bc_moe_remote_fuses) keeps the write's fused gather + reducing write,
            # which takes the helper rows (moe_mailbox_inject); one that does not runs the block's own all-reduce
            # behind a plain HyperConn write, and both sides ask the same predicate.
            self.assertIn("return op_ar && (bc_remote.forces_ar(*this, T) ||", moe)
            hc = (root / "arch/common/rad_block_hc.h").read_text(encoding="utf-8")
            self.assertIn(
                "bool takes_ar(int64_t T) const { return ar_write(T) != 0 && "
                "!bc_moe_remote_hc_open(gsrc.top_k, gsrc.bc_remote_layer, g, T, gather_rows, gather_rows6); }",
                hc,
            )
            self.assertIn("bool bc_remote_layer = true;", hc)
            block = (root / "arch/common/bc_moe_remote_block.h").read_text(encoding="utf-8")
            self.assertIn("moe_top_k > 0 && bc_remote_layer && bc_moe_remote_wanted", block)
            mtp = (root / "arch/qwen4exp_fp8/rad_block_mtp_hc.h").read_text(encoding="utf-8")
            self.assertIn("gs.bc_remote_layer = mlp.bc_remote.publish != 0;", mtp)
            qwen4 = (root / "arch/qwen4exp_fp8/qwen4exp_fp8.cpp").read_text(encoding="utf-8")
            self.assertIn("gs.bc_remote_layer = lay.mlp.bc_remote.publish != 0;", qwen4)
            planner = (root / "core/place/planner.cpp").read_text(encoding="utf-8")
            self.assertIn("if (bc_moe_remote_pin_unit(bc_moe_remote_lookup(rad_build_slot(&prog.ctx)), prog.ctx.rank, mu, in_.config->max_tok)) continue;", planner)
            self.assertIn("bc_moe_remote_mark_footprint(bc_moe_remote_lookup(rad_build_slot(&prog.ctx)), prog.ctx.rank, units);", planner)
            self.assertIn("bc_moe_remote_rank_units(p, order);", planner)
            bringup = (root / "core/engine_load.cpp").read_text(encoding="utf-8")
            placeholder = "if (bc_moe_remote_publish_placeholder(bc_moe_remote_lookup(rad_build_slot(&r->program.ctx)), r->program.ctx.rank, cfg_.max_tok, w, e, *file_, r->mover, (rad_weight)i)) continue;"
            self.assertIn(placeholder, bringup)
            self.assertLess(
                bringup.index(placeholder),
                bringup.index("if ((w.tier == Tier::Mapped && (!direct || !e)) ||"),
            )

            abi = (root / "abi/bc_moe_remote.h").read_text(encoding="utf-8")
            core = (root / "core/place/bc_moe_remote.cpp").read_text(encoding="utf-8")
            for symbol in ("bc_moe_remote_open", "bc_moe_remote_close", "bc_moe_remote_lookup", "bc_moe_remote_wanted", "bc_moe_remote_wanted_upto",
                           "bc_moe_remote_layer_map", "bc_moe_remote_skip_unit", "bc_moe_remote_shadow",
                           "bc_moe_remote_mask_only", "bc_moe_remote_diag_build"):
                self.assertRegex(abi, rf"\b{symbol}\(")
                self.assertRegex(core, rf'extern "C" [\w* ]+?\b{symbol}\(')
            # Diagnostics are compiled out of a production build and refused loudly, never silently ignored.
            self.assertIn("#ifdef BC_MOE_REMOTE_DIAG", core)
            self.assertIn("static constexpr bool kDiagBuild = false;", core)
            self.assertIn("need the diagnostic build", core)
            self.assertIn("g->vt.struct_size != sizeof(BcMoeRemotePlugin)", core)
            self.assertIn("g->skip_owned == 0", core)
            self.assertIn("bc_serving_remote_settings", core)
            # Every mailbox op the engine declares carries its generation's owner serial; init binds to it.
            self.assertEqual((PACKAGES / RAD0002 / "patch.py").read_text().count('RAD_INT("owner", bc_moe_remote_owner('), 3)
            # A hard dependency, not an optional reader: no weak symbol, and the package declares rad0070.
            self.assertNotIn("__attribute__((weak))", core)
            self.assertNotIn("if (bc_serving_remote_settings)", core)
            self.assertIn("rad0070_managed_native_entry", (PACKAGES / RAD0002 / "patch.toml").read_text())
            self.assertNotIn("std::getenv(", core)
            block = (root / "arch/common/bc_moe_remote_block.h").read_text(encoding="utf-8")
            self.assertIn("moe_mailbox_publish", block)
            # RUM38: IQ8R and IQR experts read the engine's rotated int8 pair, so both publish it, not the E4M3 materialization
            self.assertIn("const bool native_i8 = (c.expert_i8 || c.expert_iqr) && c.expert_rot;", block)
            self.assertIn("moe_mailbox_add", block)
            self.assertIn('RAD_INT("gate_sigmoid", c.shared_ungated ? 0 : 1)', block)
            self.assertIn("moe_mailbox_inject", block)
            self.assertIn("return m.ar_out_take != kArOutNorm && active(T) && !fused(m, T);", block)
            self.assertIn("inline int64_t bc_moe_remote_fuse_rows(const Geom& g) { return 1 + (g.max_spec > 0 ? g.max_spec : 0); }",
                          block)
            self.assertIn(
                "return active(T) && bc_moe_remote_fuses(m.g, T, m.gather_out_rows, m.gather_out_rows6);",
                block,
            )
            # a fused step's publish never asks for the helper combine (the inject reads each helper's own plane)
            self.assertIn('RAD_INT("fused", f)', block)
            self.assertIn("RAD_ISSUE_N(c_, fused(m, T) ? publish_fused : publish, rows,", block)
            inject = block.index("RAD_ISSUE_N(c_, inject, rows,")
            fused_branch = block.index("if (fused(m, T)) {")
            # the routing print reads the router weights before the inject overwrites the injected slots'
            debug = block.index("moe_debug_weights(c_, m.layer, k, w.ids, w.ew, c.sigmoid_router != 0);")
            self.assertLess(fused_branch, debug)
            self.assertLess(debug, inject)
            self.assertLess(inject, block.index("RAD_ISSUE_N(c_, add, rows,"))
            self.assertIn("brows(w.eoff, c.n_expert + 1));", block)
            self.assertNotIn("moe_mailbox_shadow", block)
            self.assertNotIn("moe_mailbox_mask_ref", block)
            self.assertIn("brows(aq, T));", block)
            self.assertIn("m.gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE", block)
            self.assertIn("m.gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE", block)
        finally:
            temp.cleanup()

    def test_rad0002_actual_declare_policy_to_engine_admission_gate(self):
        # Compile the ACTUAL managed-patch generation code (core/place/bc_moe_remote.cpp) with a typed manifest
        # policy source, not a duplicated Python parser: a generation exists exactly when the manifest asks for a
        # hand-off, and its policy feeds the exact header called by moe_remote_hook.cpp::admit_ticket. No GPU required.
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            gate_header = REPO / "engines/radiance/components/moe-remote"
            hook = (gate_header / "moe_remote_hook.cpp").read_text(encoding="utf-8")
            # The plugin no longer resolves engine policy from the global symbol table: its generation exists only
            # when the engine's manifest asks for a hand-off.
            self.assertNotIn("dlsym", hook)
            self.assertNotIn("RTLD_DEFAULT", hook)
            self.assertIn('admission_bootstrap(\n        g.remote_possible,g.bootstrap_ready_ranks,mask)', hook)
            program = """
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstdlib>
#include "bc_moe_remote.h"
#include "engine_admission_gate.h"
static int64_t g_remote_rows = 0;
extern "C" int bc_serving_remote_settings(int64_t* rows, uint32_t* skip, uint32_t* shadow, uint32_t* mask) {
    *rows = g_remote_rows; *skip = 0; *shadow = 0; *mask = 0;
    return 1;
}
static int factory(const BcMoeRemoteOpenArgs*, BcMoeRemotePlugin* out) {
    *out = BcMoeRemotePlugin{};
    out->struct_size = sizeof(BcMoeRemotePlugin);
    return 0;
}
int main(int argc, char** argv) {
    if (argc != 4) return 7;
    g_remote_rows = std::atoll(argv[2]);
    // Inherited variables cannot change the typed manifest policy.
    setenv("R3_MOE_REMOTE_MIN_ROWS", "999", 1);
    setenv("R3_MOE_REMOTE_MAX_ROWS", "0", 1);
    BcMoeRemoteGeneration* gen = nullptr;
    if (bc_moe_remote_open_with(factory, 0, 1, 4, &gen) != 0) return 12;
    const bool declared = bc_moe_remote_wanted_upto(gen, 128) != 0;
    const bool any_remote = bc_moe_remote_wanted_upto(gen, LLONG_MAX) != 0;
    const bool expect = argv[3][0] == '1';
    if (declared != expect || any_remote != expect || (gen != nullptr) != expect) return 8;
    std::atomic<uint32_t> ready{0};
    using r3::epoch::AdmissionBootstrap;
    const auto before = r3::epoch::admission_bootstrap(any_remote, ready, 3);
    if (before != (expect ? AdmissionBootstrap::Uninitialized :
                            AdmissionBootstrap::LocalOnly)) return 9;
    ready.store(1u,std::memory_order_release);
    if (r3::epoch::admission_bootstrap(any_remote, ready, 3) !=
        (expect ? AdmissionBootstrap::Uninitialized :
                  AdmissionBootstrap::LocalOnly)) return 10;
    ready.store(3u,std::memory_order_release);
    if (r3::epoch::admission_bootstrap(any_remote, ready, 3) !=
        (expect ? AdmissionBootstrap::Ready :
                  AdmissionBootstrap::LocalOnly)) return 11;
    bc_moe_remote_destroy(gen);
    return 0;
}
"""
            with tempfile.TemporaryDirectory() as build:
                exe = Path(build) / "policy_gate"
                compiled = subprocess.run(["c++", "-std=c++17", "-x", "c++",
                    "-", str(root / "core/place/bc_moe_remote.cpp"), "-o", str(exe), "-I", str(gate_header),
                    "-I", str(root / "abi"), "-ldl", "-pthread"],
                    input=program, text=True, capture_output=True, check=False)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                for lo, hi, allowed in (("1", "0", "0"), ("1", "64", "1")):
                    case = subprocess.run([str(exe), lo, hi, allowed],
                                          capture_output=True, text=True, check=False)
                    self.assertEqual(case.returncode, 0,
                                     f"actual engine policy min={lo} max={hi}: {case.stderr}")
        finally:
            temp.cleanup()

    def test_rad0002_fused_choice_agrees_between_block_and_hyperconn(self):
        """RAD49: the actual predicates, compiled. A handed-off step fuses (inject + the fused gather + reducing write)
        exactly when HyperConn keeps its reducing write; otherwise the block runs its own all-reduce behind a plain
        write. The switch is one sequence's decode or verify step (1 + max_spec rows), never a literal."""
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            block = (root / "arch/common/bc_moe_remote_block.h").read_text(encoding="utf-8")
            free = block[block.index("inline int64_t bc_moe_remote_fuse_rows("):block.index("struct BcMoeRemote {")]
            self.assertIn("if (refuses(m, T)) {\n            rad_step_fail(c_,", block)
            self.assertLess(block.index("if (refuses(m, T)) {"), block.index("if (fused(m, T)) {"))
            fused = block[block.index("    template <class Moe>\n    bool fused("):
                          block.index("    /* Preserve the native group-128 activation pair")]
            program = """
#include <cstdint>
#include <cstdio>
struct BcMoeRemoteGeneration;
struct Geom { int64_t max_spec; int64_t max_seqs; BcMoeRemoteGeneration* bc_remote; };
enum { kArOutNorm = 0, kArOutExact = 1, kArOutBoth = 2 };
static int64_t g_lo, g_hi; static int g_shadow, g_mask;
/* both wires: the exact bound on even T, the rotated one on odd T (the real choice is ar_exact_write_takes) */
inline bool gather_taken(const Geom&, int64_t T, int64_t rows, int64_t rows6) {
    const int64_t r = T % 2 == 0 ? rows : rows6;
    return r > 0 && T <= r;
}
extern "C" int bc_moe_remote_wanted(const BcMoeRemoteGeneration*, int64_t T) { return T >= g_lo && T <= g_hi; }
extern "C" int bc_moe_remote_shadow(const BcMoeRemoteGeneration*) { return g_shadow; }
extern "C" int bc_moe_remote_mask_only(const BcMoeRemoteGeneration*) { return g_mask; }
""" + free + """
struct Moe { Geom g; bool op_combine; int64_t gather_out_rows, gather_out_rows6; int ar_out_take; };
struct R {
    BcMoeRemoteGeneration* gen = nullptr;
    bool active(int64_t T) const { return bc_moe_remote_wanted(gen, T) && !bc_moe_remote_shadow(gen); }
""" + fused + """
};
int main() {
    R r;
    int fused_any = 0, unfused_any = 0, refused_any = 0;
    for (int64_t spec = 0; spec <= 5; ++spec)
    for (int64_t grows = 0; grows <= 64; grows += 32)
    for (int64_t grows6 = 0; grows6 <= 64; grows6 += 32)
    for (int combine = 0; combine <= 1; ++combine)
    for (int shadow = 0; shadow <= 1; ++shadow)
    for (int mask = 0; mask <= 1; ++mask)
    for (int64_t T = 1; T <= 48; ++T) {
        g_lo = 1; g_hi = 40; g_shadow = shadow; g_mask = mask;
        const Moe m{{spec, 6, nullptr}, combine != 0, grows, grows6, kArOutBoth};
        const bool f = r.fused(m, T), forced = r.forces_ar(m, T);
        const bool open = bc_moe_remote_hc_open(10, true, m.g, T, grows, grows6);
        if (f && T > 1 + spec) return 2;                       /* fuses only up to one sequence's step */
        if (f && (mask || shadow || !gather_taken(m.g, T, grows, grows6))) return 3;
        if (r.refuses(m, T) != (combine && f)) return 10;      /* a separate FP32 combine fails a fused step closed */
        if (!r.active(T) || !gather_taken(m.g, T, grows, grows6) || T > 1 + spec || mask) {
            if (f) return 11;
        } else if (!f) return 12;                              /* the block's choice is the write's, combine or not */
        if (forced != open) return 4;                          /* the block reduces exactly when the write leaves it */
        if (f && open) return 5;
        if (!r.active(T) && (f || forced)) return 6;
        Moe norm = m; norm.ar_out_take = kArOutNorm;
        if (r.forces_ar(norm, T)) return 7;                    /* a norm-fused consumer keeps its fold */
        if (bc_moe_remote_hc_open(0, true, m.g, T, grows, grows6)) return 8;   /* attention / delta-net connections untouched */
        fused_any |= f; unfused_any |= r.active(T) && !f; refused_any |= r.refuses(m, T);
    }
    return fused_any && unfused_any && refused_any ? 0 : 9;
}
"""
            with tempfile.TemporaryDirectory() as build:
                exe = Path(build) / "fused_choice"
                compiled = subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", str(exe)],
                                          input=program, text=True, capture_output=True, check=False)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                case = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
                self.assertEqual(case.returncode, 0, case.stderr)
        finally:
            temp.cleanup()

    def test_rad0004_diagnostics_are_compiled_out_without_the_macro(self):
        temp, root = self._prepared(RAD0004)
        try:
            pre = (root / "arch/common/rad_block_moe_q.h").read_text(encoding="utf-8")
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0004)), root)))
            post = (root / "arch/common/rad_block_moe_q.h").read_text(encoding="utf-8")
            added = self._added_lines(pre, post)
            # every line it adds to the upstream header sits inside an #ifdef BC_MOE_REMOTE_DIAG ... #endif
            depth = 0
            for line in added:
                text = line.strip()
                if text == "#ifdef BC_MOE_REMOTE_DIAG":
                    depth += 1
                elif text == "#endif":
                    depth -= 1
                else:
                    self.assertEqual(depth, 1, f"diagnostic line outside the macro guard: {line}")
            self.assertEqual(depth, 0)
            self.assertEqual(sum(1 for line in added if line.strip() == "#ifdef BC_MOE_REMOTE_DIAG"), 4)
            self.assertEqual(
                {p.path for p in _load(RAD0004)},
                {"arch/common/bc_moe_remote_diag.h", "arch/common/rad_block_moe_q.h"},
            )
            diag = (root / "arch/common/bc_moe_remote_diag.h").read_text(encoding="utf-8")
            self.assertIn("#error", diag)
            for name in ("moe_mailbox_shadow", "moe_mailbox_mask_ref", "bc_moe_remote_mask_only(base.gen)",
                         "bc_moe_remote_shadow(g.bc_remote)", "bc_moe_remote_diag_build()"):
                self.assertIn(name, diag)
            self.assertIn("base.publish", diag)
        finally:
            temp.cleanup()

    def test_admission_bridge_preserves_parent_across_issue_ahead(self):
        """Exercise the generated bridge with fake scheduler/device callbacks."""
        import subprocess

        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("C++ compiler unavailable")
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            stub = root / "card-free" / "device"
            stub.mkdir(parents=True)
            (stub / "device.h").write_text(
                "#pragma once\n"
                "enum { RAD_OK=0, RAD_E_STATE=-1, RAD_E_DEVICE=-2 };\n",   # no rad_dev_set: the bridge never switches device
                encoding="utf-8",
            )
            binary = root / "admission-bridge-test"
            source = REPO / "engines/radiance/tests/admission_bridge_test.cpp"
            compiled = subprocess.run(
                [compiler, "-std=c++17", "-I", str(root / "card-free"),
                 "-I", str(root / "abi"), "-I", str(root / "core/place"),
                 str(source), str(root / "core/place/bc_moe_remote.cpp"), "-ldl", "-pthread", "-o", str(binary)],
                capture_output=True, text=True,
            check=False)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            temp.cleanup()

    def test_rum06_generation_lifetime_on_the_generated_engine_code(self):
        """RUM06 S1: the engine-owned generation (open/close/destroy, slot-keyed lookup, stale and foreign refusals,
        per-generation state, concurrent lifetimes), compiled from the generated core/place/bc_moe_remote.cpp and run
        under address/undefined-behaviour checking where the compiler has them."""
        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("C++ compiler unavailable")
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            binary = root / "generation-test"
            compiled = subprocess.run(
                [compiler, "-std=c++17", "-O1", "-pthread", "-I", str(root / "abi"),
                 str(REPO / "engines/radiance/tests/moe_remote_generation_test.cpp"),
                 str(root / "core/place/bc_moe_remote.cpp"), "-ldl", "-o", str(binary)],
                capture_output=True, text=True, check=False)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            # none of the process-global registry state the generation replaced
            core = (root / "core/place/bc_moe_remote.cpp").read_text(encoding="utf-8")
            for gone in ("g_plugin", "g_mu", "g_layer_maps", "g_burst_active", "thread_local", "bc_moe_remote_register"):
                self.assertNotIn(gone, core)
            # clean stop never interrupts; only the fault paths call the generation's fault wake
            engine = (root / "core/engine.cpp").read_text(encoding="utf-8")
            self.assertIn("if (!bc_remote_admission_.clean()) bc_remote_admission_.fault();", engine)
            server = (root / "core/engine_server.cpp").read_text(encoding="utf-8")
            self.assertEqual(engine.count("bc_remote_admission_.fault();") + server.count("bc_remote_admission_.fault();"), 3)
            self.assertNotIn("bc_remote_admission_.shutdown()", engine)
            for text in ("core/runtime/ctx.cpp", "core/engine.cpp"):
                self.assertNotIn("bc_moe_remote_current_ticket", (root / text).read_text(encoding="utf-8"))
        finally:
            temp.cleanup()

    def test_plugin_registration_struct_matches_the_engine_abi(self):
        """libr3moe mirrors BcMoeRemotePlugin (it builds against an unpatched tree); the two must not drift."""
        temp, root = self._tree()
        try:
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0002)), root)))
            self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0106)), root)))
            abi = (root / "abi/bc_moe_remote.h").read_text(encoding="utf-8")
            hook = (REPO / "engines/radiance/components/moe-remote/moe_remote_hook.cpp").read_text(encoding="utf-8")

            def fields(text: str, opener: str) -> list[str]:
                body = text.split(opener, 1)[1].split("}", 1)[0]
                body = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
                body = body.replace("struct BcMoeRemoteTicket", "StepTicket")
                return [re.sub(r"\s+", " ", f.strip()) for f in body.split(";") if f.strip()]

            self.assertEqual(
                fields(abi, "typedef struct BcMoeRemotePlugin {"),
                fields(hook, "struct EnginePlugin {"),
            )
            self.assertEqual(
                fields(abi, "typedef struct BcMoeRemoteOpenArgs {"),
                fields(hook, "struct EngineOpenArgs {"),
            )
            # The factory the engine finds on the plugin's own handle, and the typed refusals the plugin returns.
            symbol = re.search(r'#define BC_MOE_REMOTE_OPEN_SYMBOL "([a-z_0-9]+)"', abi).group(1)
            self.assertIn(f'extern "C" int {symbol}(const EngineOpenArgs* args, EnginePlugin* out)', hook)
            for name, mirrored in (("BC_MOE_REMOTE_REFUSED", "kOpenRefused"), ("BC_MOE_REMOTE_BUSY", "kOpenBusy")):
                value = re.search(rf"{name} = (-\d+)", abi).group(1)
                self.assertIn(f"constexpr int {mirrored} = {value};", hook)
        finally:
            temp.cleanup()

    def test_remote_helper_merges_in_gather_order_and_exposes_diagnostics(self):
        helper = REPO / "engines" / "radiance" / "components" / "moe-remote"
        hook = (helper / "moe_remote_hook.cpp").read_text(encoding="utf-8")
        ops = (helper.parent / "libr3moe" / "moe_mailbox_ops.hip").read_text(encoding="utf-8")
        self.assertNotIn('setenv("R3_MOE_REMOTE_MIN_ROWS"', hook)
        self.assertNotIn('setenv("R3_MOE_REMOTE_MAX_ROWS"', hook)
        self.assertIn("The block's declaration and plugin admission share ONE typed manifest", hook)
        self.assertIn('{"sorted", RAD_OPD_IN, 0}', ops)
        self.assertIn('{"down", RAD_OPD_IN, 0}', ops)
        self.assertIn('{"ew", RAD_OPD_IN, 0}', ops)
        self.assertIn('{"shared", RAD_OPD_IN, 1}', ops)
        self.assertIn('{"shared_gate", RAD_OPD_IN, 1}', ops)
        self.assertIn('{"out", RAD_OPD_OUT, 0}', ops)
        self.assertIn('for (uint32_t slot = 0; slot < top_k; ++slot)', ops)
        self.assertIn('if (src) acc = fmaf(router_weight(ew, ew_f32, flat), bf16_to_f32(src[col]), acc);', ops)
        self.assertIn('acc += bf16_to_f32(__builtin_nontemporal_load(result + col))', ops)
        self.assertIn('const uint16_t gathered = f32_to_bf16_rn(acc);', ops)
        self.assertIn(
            'f32_to_bf16_rn(bf16_to_f32(part) + bf16_to_f32(gathered))', ops
        )
        self.assertNotIn('float acc = bf16_to_f32(dst[col]);', ops)
        self.assertIn('R3_MOE_WORKER poison', hook)
        self.assertIn('R3_MOE_WORKER_SHADOW enabled', hook)
        self.assertIn('R3_MOE_WORKER_MASK_ONLY enabled', hook)
        self.assertIn('R3_MOE_WORKER_SHADOW layer=', hook)
        self.assertIn('hipMalloc mask-only engine rows', hook)
        self.assertIn('"moe_mailbox_mask_ref"', ops)
        self.assertIn('if (mask_only == 1u) src = mask_ref + (uint64_t)flat * hidden;', ops)
        self.assertIn('__float_as_uint(r.weight) != __float_as_uint(router_weight(ew, ew_f32, flat))', ops)
        self.assertIn('gate = gate_sigmoid ? 1.0f / (1.0f + __expf(-v)) : v;', ops)
        self.assertIn('if (mask_only && m && local_index[slot] >= 0) __builtin_trap();', ops)
        self.assertIn('hipMemsetAsync(d->mask_ref, 0', ops)
        self.assertIn('extern "C" int bc_moe_remote_plugin_open(const EngineOpenArgs* args, EnginePlugin* out)', hook)
        self.assertIn("*out = EnginePlugin{sizeof(EnginePlugin), h, cb_close, cb_layer_map, cb_owns_expert, cb_burst, cb_before_pass, cb_admit,", hook)
        self.assertNotIn("bc_moe_remote_register", hook)
        self.assertNotIn("HookLifetime", hook)
        self.assertIn("void cb_fault(void* self)", hook)
        self.assertNotIn("cb_shutdown", hook)
        self.assertIn("close_generation(g_live, g,", hook)
        self.assertNotIn("\nHookState g;", hook)
        self.assertNotIn("r3_moe_mailbox_enabled", hook)
        self.assertNotIn('rad_moe_remote', hook)
        # The layer-map wait keeps its bound and now also records the wall of every wait (whatever its outcome) in the
        # generation's own stats; the timed wrapper delegates to the bounded wait.
        self.assertIn('g.maps.settle(g.hdr, layer_map_bound())', hook)
        wait = (helper / "layer_map_wait.h").read_text(encoding="utf-8")
        timed = wait[wait.index("inline MapWait await_layer_consumed_timed"):]
        self.assertIn("await_layer_consumed(h, layer, bound)", timed)
        self.assertIn("stats->record(", timed)
        self.assertIn('await_helpers_registered(g.hdr, g.watch, registration_bound())', hook)
        self.assertNotIn('kRegisterTimeoutS', hook)
        # Close order: workers stopped first, then LiveHook::retire (refuse intake, cancel waits, drain borrowers, free).
        self.assertIn("close_generation(g_live, g, [&](bool clean) { stop_workers(g, clean); },", hook)
        self.assertIn("[&] { release_resources(g); }", hook)
        self.assertIn("&g.closing);", hook)
        self.assertIn("await_drain(", hook)
        self.assertNotIn("helper_faulted(g) || g.closing", hook)
        # A previously drained ledger returns Ok even after close: the production
        # request and final success paths must BOTH refuse a closing generation.
        drain_body = hook.split('extern "C" int r3_moe_wait_drained(', 1)[1].split(
            'extern "C" int r3_moe_reopen_admission(', 1)[0]
        request_body = drain_body.split('request_helper_drain(g, snap->closure_id);', 1)[0]
        final_body = drain_body.split('if (waited != DrainWait::Drained)', 1)[1].split(
            'g.drain_verified = true;', 1)[0]
        self.assertIn('g.closing.load(std::memory_order_acquire)', request_body)
        self.assertIn('g.closing.load(std::memory_order_acquire)', final_body)
        self.assertNotIn("close_mailbox(", hook)
        self.assertIn('slot_map[(uint32_t)le] < 0', ops)
        self.assertIn('{"aq", RAD_OPD_IN, 0}', ops)
        self.assertIn('{"as", RAD_OPD_IN, 0}', ops)
        self.assertIn('{"aq_base", RAD_OPD_IN, 0}', ops)
        self.assertIn('"moe_mailbox_shadow"', ops)
        self.assertIn('q->row_base', ops)
        gpu = "".join(f.read_text(encoding="utf-8") for f in [helper / "moe_remote_gpu.h", *sorted(helper.glob("moe_lane_*.h"))])
        self.assertIn('R3_MOE_WORKER_POISON', gpu)
        self.assertIn('build_layer_table', gpu)
        self.assertIn('slot_of_expert', gpu)
        self.assertNotIn('model_.expert_slot', gpu)
        self.assertIn('stage_compare_activation', gpu)
        self.assertIn('return enqueue_native(host_map, device_map, lane, sequence, rows, sample);', gpu)
        helper_main = "".join(f.read_text(encoding="utf-8") for f in [helper / "r3_moe_worker.cpp", *sorted(helper.glob("worker_*.h"))])
        self.assertIn("--synthetic-protect", helper_main)
        self.assertIn("did not shift an owned TP class", helper_main)
        self.assertNotIn("regular_slot", helper_main)
        component = (REPO / "engines" / "radiance" / "components" / "moe-remote" / "component.toml").read_text(encoding="utf-8")
        self.assertNotIn("[setting.R3_MOE_WORKER_SHADOW]", component)
        self.assertNotIn("[setting.R3_MOE_WORKER_MASK_ONLY]", component)
        self.assertIn("/spec/experiment/engine/shadow", (REPO / "engines/radiance/components/serving/contract/serving.toml").read_text(encoding="utf-8"))
        self.assertIn('status = "diagnostic"', component)

    def test_missing_anchor_fails_closed_and_is_atomic(self):
        for package_id, (relative, before, after) in CASES.items():
            with self.subTest(package=package_id):
                temp, root = self._prepared(package_id)
                try:
                    target = root / relative
                    text = target.read_text(encoding="utf-8")
                    self.assertEqual(text.count(before), 1)
                    target.write_text(text.replace(before, after), encoding="utf-8", newline="")
                    before_apply = _snapshot(root)

                    results = apply_all(list(_load(package_id)), root)
                    self.assertTrue(any(not result.ok for result in results), results)
                    self.assertEqual(_snapshot(root), before_apply)
                    for patch in _load(package_id):
                        if patch.create:
                            self.assertFalse((root / patch.path).exists(), patch.path)
                finally:
                    temp.cleanup()


if __name__ == "__main__":
    unittest.main()


class TestManagedNativeEntryPatch(unittest.TestCase):
    """rad0070: the engine's one owner-facing entry: thin hooks into core/bc_serving_engine.* and the managed bind."""

    def _applied(self):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        shutil.copytree(fixture(), root, dirs_exist_ok=True)
        self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0070)), root)))
        return temp, root

    def test_main_edits_are_thin_calls_into_the_extension_point(self):
        patches = _load(RAD0070)
        self.assertEqual({p.path for p in patches if not p.create},
                         {"core/main.cpp", "core/CMakeLists.txt", "tests/CMakeLists.txt", "core/fleet/fleet.cpp"})
        self.assertFalse(any(p.create for p in patches))
        main_patch = next(p for p in patches if p.path == "core/main.cpp")
        self.assertEqual(len(main_patch.edits), 4)  # includes, typed callable, closure, bind
        for file in ("bc_serving_engine.h", "bc_serving_engine.cpp", "bc_serving_managed.h", "bc_serving_managed.cpp",
                     "bc_serving_managed_bind.cpp"):
            self.assertTrue((SERVING_COMPONENT / file).is_file())
            self.assertFalse((fixture() / "core" / file).exists())
        temp, root = self._applied()
        try:
            original = (fixture() / "core/main.cpp").read_text(encoding="utf-8")
            patched = (root / "core/main.cpp").read_text(encoding="utf-8")
            self.assertEqual(patched.count("bc_serving_engine_entry("), 1)
            self.assertIn('return bc_serving_engine_entry(argc, argv, [](int argc, char** argv) -> int {', patched)
            self.assertIn('    std::_Exit(rc != 0 ? 1 : 0);\n    });\n}', patched)
            self.assertIn("if (const int managed = bc_serving_managed_bind(&fleet)) return managed;", patched)
            self.assertIn("const int rc = rad::fleet::run(fleet);", patched)
            # Restore only the narrow hooks: vendor startup remains byte-for-byte identical rather than copied.
            restored = patched.replace('#include "bc_serving_engine.h"\n#include "bc_serving_managed.h"\n', "", 1)
            restored = restored.replace(
                "    return bc_serving_engine_entry(argc, argv, [](int argc, char** argv) -> int {\n", "", 1)
            restored = restored.replace("    std::_Exit(rc != 0 ? 1 : 0);\n    });\n}", "    std::_Exit(rc != 0 ? 1 : 0);\n}", 1)
            restored = re.sub(r"    /\* BigCherry rad0070[^\n]*\n    if \(const int managed[^\n]*\n", "", restored, count=1)
            self.assertEqual(restored, original)
        finally:
            temp.cleanup()

    def test_the_owners_flags_are_taken_before_rad0011s_and_the_stock_entry_runs_last(self):
        source = (SERVING_COMPONENT / "bc_serving_engine.cpp").read_text(encoding="utf-8")
        entry = source[source.index("int bc_serving_engine_entry("):]
        inspect = entry.index("inspect_native_fleet_config_command(argc, argv)")
        managed = entry.index("bc_serving_managed_take_flag(&argc, &argv)")
        plan = entry.index("bc_plan_memory_take_flag(&argc, &argv)")
        stock = entry.index('run_stock.invoke("stock YAML entry", argc, argv)')
        self.assertLess(inspect, managed)
        self.assertLess(managed, plan)
        self.assertLess(plan, stock)
        for retired in ("--manifest", "bc_serving_engine_argv", "bc_serving_managed_front", "bc_serving_mark_given"):
            self.assertNotIn(retired, source)

    def test_the_core_link_is_added_and_fails_closed(self):
        temp, root = self._applied()
        try:
            cmake = (root / "core/CMakeLists.txt").read_text(encoding="utf-8")
            guard = cmake.index("if(NOT DEFINED BC_SERVING_V2_CMAKE)")
            self.assertLess(cmake.index("target_link_libraries(rad_core PUBLIC rad_abi"), guard)
            self.assertIn("message(FATAL_ERROR", cmake[guard:guard + 400])
            self.assertIn('"${_bc_serving}/bc_serving_engine.cpp" "${_bc_serving}/bc_serving_managed_bind.cpp"', cmake)
            self.assertEqual(cmake.count('target_sources(rad_core PRIVATE "${_bc_serving}/bc_plan_check.cpp")'), 1)
            self.assertIn('target_include_directories(rad_core PUBLIC "${_bc_serving}")', cmake)
            self.assertLess(guard, cmake.index('include("${BC_SERVING_V2_CMAKE}")'))
            self.assertLess(cmake.index('include("${BC_SERVING_V2_CMAKE}")'),
                            cmake.index("target_link_libraries(rad_core PUBLIC bc_serving_v2)"))
            tests = (root / "tests/CMakeLists.txt").read_text(encoding="utf-8")
            for name in ("bc_native_fleet_config_test", "bc_native_managed_test"):
                self.assertIn(f"add_test(NAME {name} COMMAND {name})", tests)
            self.assertLess(tests.index("if(TARGET bc_native_fleet_config_test)"),
                            tests.index("get_property(RAD_ALL_TESTS DIRECTORY PROPERTY TESTS)"))
        finally:
            temp.cleanup()

    def test_the_fleet_guards_are_anchored_and_idempotent(self):
        temp, root = self._applied()
        try:
            fleet = (root / "core/fleet/fleet.cpp").read_text(encoding="utf-8")
            for fragment in ("usable = bc_serving_managed_usable(usable);", "bc_serving_managed_chosen(chosen)",
                             "a managed start is not reloaded", "model admin is disabled in a managed start",
                             "reload is disabled in a managed start", "bc_serving_managed_note_engine_exit();",
                             "bc_serving_managed_engine_exited()"):
                self.assertEqual(fleet.count(fragment), 1, fragment)
            before = {p: (root / p).read_text(encoding="utf-8") for p in ("core/main.cpp", "core/fleet/fleet.cpp")}
            self.assertTrue(all(r.ok for r in apply_all(list(_load(RAD0070)), root)))
            self.assertEqual(before, {p: (root / p).read_text(encoding="utf-8") for p in before})
        finally:
            temp.cleanup()


class TestPlanMemoryPatch(unittest.TestCase):
    """rad0011: the engine's memory plan as a serving manifest v1 EnginePlan: `--plan-memory FILE` measures it,
    a start from a measured manifest checks it at start-up against the manifest's own plan; thin hooks into core/bc_plan_*.* and a fail-closed
    link of the shared bc_serving_v2 library into rad_core."""

    SERVING = REPO / "engines" / "radiance" / "components" / "serving"

    def _applied(self):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        shutil.copytree(fixture(), root, dirs_exist_ok=True)
        self.assertTrue(all(result.ok for result in apply_all(list(_load(RAD0011)), root)))
        return temp, root

    def test_a_host_drafter_and_copyless_residents_never_prove_a_zero_host_pool(self):
        """NCK27: both keep experts in host memory, so the rank reports none held and a zero pool is not proved."""
        temp, root = self._applied()
        try:
            plan = (root / "core/bc_plan_memory.cpp").read_text(encoding="utf-8")
        finally:
            temp.cleanup()
        unprovable = 'cfg.draft_expert_placement == "host" || cfg.copyless_residents'
        self.assertEqual(plan.count(unprovable), 2)   # the measuring report and the serving check
        self.assertIn("? -1 : expert_vram_floor(wf, 0)", plan)
        self.assertIn("? -1 : facts[i].statics + expert_vram_floor(wfs.at(i), 0)", plan)
        self.assertIn("g_rank_expert_all_bytes[i] >= 0 && ", plan)       # -1 reports 0 resident
        self.assertIn("g_zero_pool_need[i] >= 0 && ", plan)              # -1 is a refusal at serving

    def _added_code(self, root, path):
        added = TestRadiancePatchPackages._added_lines(
            (fixture() / path).read_text(encoding="utf-8"), (root / path).read_text(encoding="utf-8"))
        return [line.strip() for line in added if line.strip() and not line.strip().startswith(("/*", "*", "#"))]

    def test_upstream_edits_are_thin_calls_into_the_extension_point(self):
        patches = _load(RAD0011)
        self.assertEqual({p.path for p in patches if not p.create},
                         {"core/engine_bringup.cpp"})
        self.assertEqual({p.path for p in patches if p.create},
                         {"core/bc_plan_memory.h", "core/bc_plan_memory.cpp"})
        temp, root = self._applied()
        try:
            entry = (SERVING_COMPONENT / "bc_serving_engine.cpp").read_text()
            self.assertLess(entry.index("bc_serving_managed_take_flag(&argc, &argv)"),
                            entry.index("bc_plan_memory_take_flag(&argc, &argv)"))
            added = self._added_code(root, "core/engine_bringup.cpp")
            for expected in (
                ("bc_plan_memory_note(cfg_, facts, vb, emb_bytes, wfs, ngram_bytes, ck_slot, host_arenas, kv_floor, ctx, "
                 "ranks_[0]->program, bc_kv_probes);"),
                "std::vector<std::unique_ptr<KVManager>> bc_kv_probes;",
                "bc_kv_probes.push_back(std::make_unique<KVManager>()); KVManager& probe = *bc_kv_probes.back();",
                ("if (ri == 0) { std::vector<int> actual_rank_devices; actual_rank_devices.reserve(ranks_.size()); "
                 "for (const auto& rank : ranks_) actual_rank_devices.push_back(rank->device); "
                 "bc_plan_memory_note_ranks(rank_cfg_, actual_rank_devices); }"),
                "RAD_TRY(bc_plan_memory_done());",
            ):
                self.assertIn(expected, " ".join(added))
            self.assertEqual(sum("report_exact_pool_shortfall" in line for line in added), 1)
            self.assertEqual(sum("report_host_room_if_short" in line for line in added), 2)

        finally:
            temp.cleanup()

    def test_the_check_precedes_the_pools(self):
        temp, root = self._applied()
        try:
            bringup = (root / "core/engine_bringup.cpp").read_text(encoding="utf-8")
            self.assertIn("    RAD_TRY(plan());\n    RAD_TRY(bc_plan_memory_done());\n", bringup)
            self.assertLess(bringup.index("RAD_TRY(bc_plan_memory_done());"), bringup.index("RAD_TRY(load_weights());"))
            resolve = bringup.index("RAD_TRY(vram_budget_resolve(cfg_, facts, &vb));")
            split = bringup.index("vram_budget_rank_split(")
            rank_cfg = bringup.index("const Config& rc = rank_cfg_[ri];")
            note = bringup.index("bc_plan_memory_note(cfg_, facts, vb,")
            self.assertLess(split, rank_cfg)
            self.assertLess(note, rank_cfg)
            self.assertLess(resolve, note)
            rank_note = bringup.index("bc_plan_memory_note_ranks(rank_cfg_, actual_rank_devices)")
            self.assertLess(split, rank_note)
            self.assertLess(rank_cfg, rank_note)
            # RSC08 S4: the live plan is checked right after the VRAM split, before any pool is configured
            self.assertLess(note, bringup.index("r->pools.configure("))
            self.assertLess(note, bringup.index("int Engine::start()"))
        finally:
            temp.cleanup()

    def test_measurement_uses_scratch_pool_but_reports_configured_pool_and_floor(self):
        temp, root = self._applied()
        try:
            plan = (root / "core/bc_plan_memory.cpp").read_text()
            guard = plan.index('bc_plan::mode() == bc_plan::Mode::measure && cfg.placement == "expert_tiered"')
            self.assertLess(plan.index("configured_pool = cfg.host_pool_mib;"), guard)
            self.assertLess(plan.index("configured_floor = vb.expert_floor;"), guard)
            trial = plan[guard:plan.index("auto fitted = ")]
            self.assertIn("cfg.host_pool_mib = trial.pool_mib;", trial)
            self.assertIn("vb.expert_floor = trial.floor_bytes;", trial)
            self.assertIn("p.host_pool_mib = configured_pool;", plan)
            self.assertIn("p.vram.expert_floor = configured_floor;", plan)
        finally:
            temp.cleanup()

    def test_p1_native_rank_demand_is_post_split_and_v1_plan_is_unchanged(self):
        temp, root = self._applied()
        try:
            source = (root / "core/engine_bringup.cpp").read_text()
            plan = (root / "core/bc_plan_memory.cpp").read_text()
            flags = (self.SERVING / "bc_plan_check.cpp").read_text()
            assert source.index("bc_plan_memory_note(cfg_, facts, vb,") < source.index("vram_budget_rank_split(")
            assert source.index("vram_budget_rank_split(") < source.index(
                "if (ri == 0) {") < source.index("r->pools.configure(")
            for line in ("room.weights_mib = c.vram_weights_mib;", "room.kv_mib = c.vram_kv_mib;",
                         "room.queue_bytes = f.queue_bytes;", "room.host_pinned = f.unified ? f.host_pinned : 0;",
                         "room.claim = c.vram_claim > 0 ? c.vram_claim : 0;", "room.stage = g_rank_stage;"):
                self.assertIn(line, plan)
            # RSC17: the rank's costs are the native budget's, the queue scratch and prefetch ring among them, and its
            # reserve is the budget's own headroom rule and drift (the arithmetic is bc_plan_check's, compiled below).
            for field in ("arena", "staging", "n_queues", "queue_bytes", "queue_scratch", "prefetch", "statics",
                          "held_out", "host_reserve"):
                self.assertIn(f"room.{field} = f.{field};", plan)
            self.assertIn("room.headroom = rad::vram_budget_headroom_mib(c, i) * mib;", plan)
            self.assertIn("g_rank_drift = vb.drift;", plan)
            self.assertIn("bc_plan::rank_ledger_report(rooms, ledgers)", plan)
            assert '"radiance_p1_rank_demand"' in plan
            assert "rad::dev_pci_address(actual_rank_devices[i]) != bdfs[i]" in plan
            assert "c.devices.front()" not in plan
            assert "g_rank_gpu" in plan
            assert "g_rank_facts = facts;" in plan
            assert "void bc_plan_memory_note_ranks(" in plan
            assert source.count("bc_plan_memory_note_ranks(rank_cfg_, actual_rank_devices);") == 1
            assert "--plan-memory-ranks" in flags
            assert "out << v2::encode(g_plan).dump(2)" in plan
            assert (fixture() / "core/engine_bringup.cpp").read_text().find(
                "if (ri == 0) bc_plan_memory_note_ranks(") == -1
            assert (fixture() / "core/engine_bringup.cpp").read_text().find(
                "g_rank_gpu") == -1
        finally:
            temp.cleanup()

    def test_p1_rank_hook_fails_closed_on_missing_or_ambiguous_anchor(self):
        patches = list(_load(RAD0011))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(fixture(), root, dirs_exist_ok=True)
            source = root / "core/engine_bringup.cpp"
            original = source.read_text()
            needle = "        const Config& rc = rank_cfg_[ri];"
            assert original.count(needle) == 1
            for changed in (original.replace(needle, ""),
                            original.replace(needle, needle + "\\n" + needle)):
                source.write_text(changed)
                result = apply_all(patches, root)
                self.assertFalse(all(r.ok for r in result))
                self.assertEqual(source.read_text(), changed)
                self.assertFalse((root / "core/bc_plan_memory.cpp").exists())
                source.write_text(original)

    def test_both_builds_compile_one_source_list(self):
        """The serving component and radiance's core include the same bc_serving_v2.cmake: the library is defined there
        and nowhere else, and the lane hands the engine that file."""
        for cmake in (self.SERVING / "CMakeLists.txt", *self.SERVING.glob("*.cmake")):
            text = cmake.read_text(encoding="utf-8")
            if cmake.name == "bc_serving_v2.cmake":
                self.assertEqual(text.count("function(bc_add_manifest_library target abi generated)"), 1)
                self.assertEqual(text.count("add_library(${target} STATIC"), 1)
                self.assertEqual(text.count("add_library(bc_jcs "), 1)
                self.assertEqual(text.count("bc_add_manifest_library(bc_serving_v2 "), 1)
            else:
                self.assertNotIn("add_library(bc_serving_v2 ", text, cmake.name)
                self.assertNotIn("add_library(bc_jcs", text, cmake.name)
        self.assertIn('include("${CMAKE_CURRENT_SOURCE_DIR}/bc_serving_v2.cmake")',
                      (self.SERVING / "CMakeLists.txt").read_text(encoding="utf-8"))
        engine = tomllib.loads((REPO / "engines" / "radiance" / "engine.toml").read_text(encoding="utf-8"))
        self.assertEqual(engine["build"]["repo-paths"]["BC_SERVING_V2_CMAKE"],
                         "engines/radiance/components/serving/bc_serving_v2.cmake")
        shared = (self.SERVING / "bc_serving_v2.cmake").read_text(encoding="utf-8")
        manifest_library = shared.split("function(bc_add_manifest_library target abi generated)", 1)[1].split("endfunction()", 1)[0]
        listed = re.findall(r'"\$\{src\}/([^"]+\.cpp)"', manifest_library)
        self.assertTrue(listed and all((self.SERVING / f).is_file() for f in listed), listed)

    def test_second_apply_is_a_no_op(self):
        temp, root = self._applied()
        try:
            names = ("core/engine_bringup.cpp",)
            before = {p: (root / p).read_text(encoding="utf-8") for p in names}
            self.assertTrue(all(r.ok for r in apply_all(list(_load(RAD0011)), root)))
            self.assertEqual(before, {p: (root / p).read_text(encoding="utf-8") for p in before})
        finally:
            temp.cleanup()

    def test_without_rad0070_it_fails_closed_and_writes_nothing(self):
        # The source system's requires edge, not a new main.cpp shim, prevents
        # a production composition of rad0011 without its manifest owner.
        from bigcherry.patch import patchset
        root = REPO / "engines/radiance/patches"
        with (root / RAD0011 / "patch.toml").open("rb") as f:
            meta = tomllib.load(f)
        self.assertIn(RAD0070, meta["requires"])
        expanded = patchset.expand_composition("radiance", (RAD0011,), directory=root)
        self.assertIn(RAD0070, expanded.expanded)
        self.assertFalse(any(p.path == "core/main.cpp" for p in _load(RAD0011)))

    def test_plan_flags_are_taken_after_the_owners_admission(self):
        # The owned entry installs the owner's admission before the plan flags are extracted: the check is armed from it.
        source = (SERVING_COMPONENT / "bc_serving_engine.cpp").read_text()
        entry = source[source.index("int bc_serving_engine_entry("):]
        reader = entry.index("bc_serving_managed_take_flag(&argc, &argv)")
        flags = entry.index("bc_plan_memory_take_flag(&argc, &argv)")
        self.assertLess(reader, flags)

    def test_plan_flags_compiled_and_run(self):
        """Compile the owned serving bc_plan_check.cpp with the shared v1 sources, under radiance's own warning flags
        (-Wall -Wextra, C++20) plus -Werror, and run its card-free test: the flags, the expected plan read, the one
        start-up line and its refusals."""
        compiler = shutil.which("g++") or shutil.which("c++")
        include = str(REPO / "engines/radiance/components/serving/third_party")
        if compiler is None:
            message = "needs a C++ compiler"
            if os.environ.get("CI"):
                self.fail(message)   # in CI the test must run, never skip
            self.skipTest(message)
        temp, root = self._applied()
        try:
            work = Path(temp.name)
            codec = generated_serving_codec(self, compiler)
            flags = ["-std=c++20", "-O0", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-missing-field-initializers",
                     "-Werror", f"-I{root / 'core'}", f"-I{root / 'abi'}", f"-I{self.SERVING}", f"-I{self.SERVING / 'v2'}",
                     f"-I{codec}", f"-I{include}"]
            sources = [self.SERVING / "bc_plan_check.cpp", SERVING_COMPONENT / "bc_serving_engine.cpp",
                       REPO / "engines" / "radiance" / "tests" / "plan_memory" / "plan_flags_test.cpp",
                       *manifest_library_sources(),
                       codec / "serving_codec.cpp", self.SERVING / "jcs.cpp", self.SERVING / "sha256.cpp"]
            objects = []
            procs = []
            for index, source in enumerate(sources):
                obj = work / f"{index}-{source.stem}.o"
                objects.append(obj)
                procs.append((source, subprocess.Popen([compiler, *flags, "-c", str(source), "-o", str(obj)],
                                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
            for source, proc in procs:
                _, err = proc.communicate()
                self.assertEqual(proc.returncode, 0, f"{source.name}: {err}")
            exe = work / "plan_flags_test"
            link = subprocess.run([compiler, *map(str, objects), "-o", str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(link.returncode, 0, link.stderr)
            vectors = REPO / "docs" / "design" / "serving-manifest-v2" / "admission-vectors.json"
            scratch = work / "scratch"
            scratch.mkdir()
            run = subprocess.run([str(exe), str(vectors), str(scratch)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("ok", run.stdout)
        finally:
            temp.cleanup()


