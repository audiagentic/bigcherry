"""Stable compile paths for ccache (CI time): slots are exclusive, the launcher rewrites only this build's two directories,
concurrent builds with different sources never see each other's headers, and with a slot an unchanged unit hits."""
from __future__ import annotations

import multiprocessing
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))

from bigcherry.campaign import ccache_paths  # noqa: E402
from bigcherry.campaign import build as campaign_build  # noqa: E402
from bigcherry.release import pin_bump  # noqa: E402

LAUNCHER = REPO / "tools" / "bigcherry" / "bin" / "bc-ccache"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("g++")


def _fake_ccache(directory: Path, log: Path | None = None) -> Path:
    """A `ccache` that only runs the compiler (and records its argument text): the launcher's behaviour does not depend on
    ccache's own caching, which is tested separately with the real one."""
    bindir = directory / "bin"
    bindir.mkdir(exist_ok=True)
    script = bindir / "ccache"
    record = f'printf "%s\\n" "$*" >> "{log}"\n' if log else ""
    script.write_text(f"#!/usr/bin/env bash\n{record}exec \"$@\"\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return bindir


def _build_one(args: tuple[str, str, str, str, str, int]) -> tuple[int | None, str, str]:
    """One 'build' in its own process: take a slot, compile its own tree through the launcher, report which value the object
    holds. The header is found through -I<source>/inc, which the launcher rewrites to the slot's link."""
    work, source, build, value, bindir, rounds = args
    from bigcherry.campaign import ccache_paths as paths_module
    seen = []
    slot = None
    with paths_module.stable_paths(Path(work), Path(source), Path(build)) as slot:
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
        for round_number in range(rounds):
            out = Path(build) / f"unit{round_number}.o"
            subprocess.run([str(LAUNCHER), CC, "-c", f"-I{source}/inc", f"{source}/unit.c", "-o", str(out)],
                           env=env, check=True, cwd=build)
            symbols = subprocess.run(["nm", str(out)], capture_output=True, text=True, check=True).stdout
            seen.append(symbols)
            time.sleep(0.15)   # overlap with the other builds: every one of them holds its slot (or none) for the whole run
    return slot, value, "\n".join(seen)


class StableSlotTests(unittest.TestCase):
    def setUp(self) -> None:
        # The fake launcher is executed, which a noexec /tmp (a hardened container) refuses: use an exec-capable scratch.
        scratch = pin_bump.exec_capable_tempdir(Path(os.environ.get("BC_WORK_ROOT") or tempfile.gettempdir()) / "test-tmp")
        if scratch is not None:
            self.addCleanup(shutil.rmtree, scratch, ignore_errors=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.saved = {name: os.environ.get(name) for name in ccache_paths.VARIABLES}
        self.addCleanup(self._restore)

    def _restore(self) -> None:
        for name, value in self.saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def _tree(self, name: str) -> tuple[Path, Path]:
        source, build = self.root / "sources" / name, self.root / "builds" / name / "plan"
        source.mkdir(parents=True)
        build.mkdir(parents=True)
        return source, build

    def test_slots_are_exclusive_and_released(self) -> None:
        (s1, b1), (s2, b2), (s3, b3) = self._tree("a" * 32), self._tree("b" * 32), self._tree("c" * 32)
        with ccache_paths.stable_paths(self.root, s1, b1, slots=2) as first:
            self.assertEqual(first, 0)
            self.assertEqual(os.environ["BC_CCACHE_REAL_SRC"], str(s1.resolve()))
            link = Path(os.environ["BC_CCACHE_LINK_SRC"])
            self.assertEqual(link.resolve(), s1.resolve())
            with ccache_paths.stable_paths(self.root, s2, b2, slots=2) as second:
                self.assertEqual(second, 1)          # a second holder gets its own slot, never the first's
                self.assertEqual(Path(os.environ["BC_CCACHE_LINK_SRC"]).resolve(), s2.resolve())
                self.assertEqual(link.resolve(), s1.resolve())   # the first slot still names the first build
                with ccache_paths.stable_paths(self.root, s3, b3, slots=2) as third:
                    self.assertIsNone(third)         # all taken: plain ccache, no variables
                    self.assertNotIn("BC_CCACHE_REAL_SRC", os.environ)
                self.assertEqual(os.environ["BC_CCACHE_REAL_SRC"], str(s2.resolve()))   # restored for the enclosing build
            self.assertEqual(os.environ["BC_CCACHE_REAL_SRC"], str(s1.resolve()))
        self.assertNotIn("BC_CCACHE_REAL_SRC", os.environ)
        with ccache_paths.stable_paths(self.root, s3, b3, slots=2) as again:
            self.assertEqual(again, 0)               # released on exit: the slot is free again

    def test_the_launcher_rewrites_exactly_this_builds_two_directories(self) -> None:
        log = self.root / "args.log"
        bindir = _fake_ccache(self.root, log)
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
        subprocess.run([str(LAUNCHER), "true", "-I/r/sources/AAA/core", "/r/sources/AAA/x.c", "-I/r/builds/H/P/rad_include",
                        "-I/elsewhere/core", "-DKEEP=/r/sources/BBB"],
                       env={**env, "BC_CCACHE_REAL_SRC": "/r/sources/AAA", "BC_CCACHE_REAL_BLD": "/r/builds/H/P",
                            "BC_CCACHE_LINK_SRC": "/r/.cc-stable/slot0/src", "BC_CCACHE_LINK_BLD": "/r/.cc-stable/slot0/bld"},
                       check=True)
        self.assertEqual(log.read_text().strip(),
                         "true -I/r/.cc-stable/slot0/src/core /r/.cc-stable/slot0/src/x.c -I/r/.cc-stable/slot0/bld/rad_include "
                         "-I/elsewhere/core -DKEEP=/r/sources/BBB")
        log.unlink()
        subprocess.run([str(LAUNCHER), "true", "-I/r/sources/AAA/core"], env=env, check=True)   # no slot: unchanged
        self.assertEqual(log.read_text().strip(), "true -I/r/sources/AAA/core")

    def test_hip_cuid_is_stable_for_each_unit_across_build_plan_ids(self) -> None:
        # CMake's HIP -cuid changes when the same generated unit moves between build plans.
        # The launcher must retain uniqueness between objects without hashing the plan directory.
        log = self.root / "hip-args.log"
        bindir = _fake_ccache(self.root, log)
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
        originals = []
        for name, unit in (("a" * 32, "gemm"), ("b" * 32, "gemm"), ("c" * 32, "attention")):
            source, build_dir = self._tree(name)
            wrapper = build_dir / "components" / "libr3d-bc" / "units" / f"{unit}.hip"
            wrapper.parent.mkdir(parents=True)
            wrapper.write_text("int placeholder;\n")
            original = name[:16]
            originals.append(original)
            with ccache_paths.stable_paths(self.root, source, build_dir):
                subprocess.run(
                    [str(LAUNCHER), "true", f"-cuid={original}",
                     "-o", f"CMakeFiles/libr3d-bc.dir/units/{unit}.hip.o",
                     "-c", str(wrapper)],
                    env={**env, **{k: os.environ[k] for k in ccache_paths.VARIABLES}},
                    cwd=build_dir, check=True,
                )
        self.assertEqual(len(set(originals)), len(originals))
        lines = log.read_text().splitlines()
        self.assertEqual(len(lines), 3)
        ids = [next(arg.split("=", 1)[1] for arg in line.split() if arg.startswith("-cuid=")) for line in lines]
        self.assertTrue(all(len(value) == len(originals[0]) for value in ids))
        self.assertEqual(ids[0], ids[1], "an unchanged HIP unit must have the same ccache command across plans")
        self.assertNotEqual(ids[1], ids[2], "different HIP objects must retain distinct compilation identities")
        self.assertNotIn(str(self.root / "builds"), lines[0])
        self.assertNotIn(str(self.root / "builds"), lines[1])

    @unittest.skipUnless(CC and shutil.which("nm"), "needs a C compiler and nm")
    def test_concurrent_builds_with_different_sources_never_compile_each_others_headers(self) -> None:
        """Eight 'builds' at once, four slots: each has its own header value. An object must carry its own build's value in
        every round, whichever slot (or no slot, plain ccache) the build got."""
        bindir = _fake_ccache(self.root)
        jobs = []
        for index in range(8):
            source, build = self._tree(f"{index:032x}")
            (source / "inc").mkdir()
            (source / "inc" / "value.h").write_text(f"#define TAG tag_{1000 + index}\n")
            (source / "unit.c").write_text('#include "value.h"\nint TAG = 1;\n')
            jobs.append((str(self.root), str(source), str(build), f"tag_{1000 + index}", str(bindir), 6))
        with multiprocessing.get_context("fork").Pool(8) as pool:
            results = pool.map(_build_one, jobs)
        slots = [slot for slot, _, _ in results]
        self.assertTrue(any(s is not None for s in slots) and any(s is None for s in slots),
                        f"eight overlapping builds on four slots: some got a slot and some ran plain: {slots}")
        for index, (slot, tag, symbols) in enumerate(results):
            # every round's object carries the symbol its own header defines, and no other build's
            self.assertEqual(symbols.count(tag), 6, (slot, tag, symbols))
            for other in range(8):
                if other != index:
                    self.assertNotIn(f"tag_{1000 + other}", symbols, (slot, tag))

    @unittest.skipUnless(CC and shutil.which("ccache"), "needs a C compiler and the real ccache")
    def test_with_a_slot_an_unchanged_unit_hits_in_a_build_with_another_id(self) -> None:
        cache = self.root / "ccache-dir"
        env = dict(os.environ, CCACHE_DIR=str(cache), CCACHE_NOHASHDIR="true", CCACHE_COMPILERCHECK="content")
        env.pop("CCACHE_DISABLE", None)

        def hits() -> int:
            out = subprocess.run(["ccache", "-s"], env=env, capture_output=True, text=True, check=True).stdout
            line = next(l for l in out.splitlines() if l.strip().startswith("Hits:"))
            return int(line.split()[1])

        def build(name: str, use_slot: bool) -> None:
            source, build_dir = self._tree(name)
            (source / "inc").mkdir()
            (source / "inc" / "value.h").write_text("#define VALUE 7\n")
            (source / "unit.c").write_text('#include "value.h"\nint f(void) { return VALUE; }\n')
            command = [str(LAUNCHER), CC, "-c", f"-I{source}/inc", f"{source}/unit.c", "-o", str(build_dir / "unit.o")]
            if use_slot:
                with ccache_paths.stable_paths(self.root, source, build_dir):
                    subprocess.run(command, env={**env, **{k: os.environ[k] for k in ccache_paths.VARIABLES}}, check=True, cwd=build_dir)
            else:
                subprocess.run(command, env=env, check=True, cwd=build_dir)

        build("a" * 32, False)
        build("b" * 32, False)
        self.assertEqual(hits(), 0, "without a slot the id is in the command and nothing hits (the defect this fixes)")
        build("c" * 32, True)
        build("d" * 32, True)
        self.assertEqual(hits(), 1, "with a slot the second build's unchanged unit hits")

    @unittest.skipUnless(CC and shutil.which("ccache"), "needs a C compiler and the real ccache")
    def test_a_local_build_with_debug_info_hits_without_hand_set_ccache_variables(self) -> None:
        # A local lane build sets no CCACHE_* itself, compiles with -g (RelWithDebInfo) and runs from its own real build
        # directory, which the launcher cannot rewrite: ccache's default hash_dir then puts that directory in the hash and
        # nothing hits (18% locally against 85% in CI). The slot must set what CI sets.
        env = {k: v for k, v in os.environ.items() if not k.startswith("CCACHE_")}

        def hits() -> int:
            out = subprocess.run(["ccache", "-s"], env={**env, "CCACHE_DIR": str(self.root / ".ccache")},
                                 capture_output=True, text=True, check=True).stdout
            line = next(l for l in out.splitlines() if l.strip().startswith("Hits:"))
            return int(line.split()[1])

        def build(name: str) -> None:
            source, build_dir = self._tree(name)
            (source / "inc").mkdir()
            (source / "inc" / "value.h").write_text("#define VALUE 7\n")
            (source / "unit.c").write_text('#include "value.h"\nint f(void) { return VALUE; }\n')
            command = [str(LAUNCHER), CC, "-g", "-c", f"-I{source}/inc", f"{source}/unit.c", "-o", str(build_dir / "unit.o")]
            with ccache_paths.stable_paths(self.root, source, build_dir):
                names = ccache_paths.VARIABLES + ccache_paths.CCACHE_VARIABLES
                subprocess.run(command, env={**env, **{k: os.environ[k] for k in names if k in os.environ}}, check=True,
                               cwd=build_dir)

        build("e" * 32)
        build("f" * 32)
        self.assertEqual(hits(), 1, "the second build's unchanged unit hits with only what the slot sets")
        self.assertTrue((self.root / ".ccache").is_dir(), "the cache lives in the work root, not in $HOME")

    @unittest.skipUnless(CC and shutil.which("ccache"), "needs a C compiler and the real ccache")
    def test_a_component_unit_hits_from_another_checkout_only_with_its_engines_mapped(self) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("CCACHE_")}

        def hits() -> int:
            out = subprocess.run(["ccache", "-s"], env={**env, "CCACHE_DIR": str(self.root / ".ccache")},
                                 capture_output=True, text=True, check=True).stdout
            return int(next(l for l in out.splitlines() if l.strip().startswith("Hits:")).split()[1])

        def build(checkout: str, plan: str, mapped: bool) -> None:
            # as real checkouts are: further from the build than the slot is (ccache takes the shorter relative spelling of
            # a path through a link, and only the slot's spelling is the same from every checkout)
            repo = self.root / "worktrees" / f"{checkout}-checkout-outside-the-work-root"
            component = repo / "engines" / "x" / "components" / "kern"
            component.mkdir(parents=True, exist_ok=True)
            (component / "value.h").write_text("#define VALUE 7\n")
            (component / "unit.c").write_text('#include "value.h"\nint f(void) { return VALUE; }\n')
            source, build_dir = self._tree(plan)
            command = [str(LAUNCHER), CC, "-c", f"-I{component}", f"{component}/unit.c", "-o", str(build_dir / "unit.o")]
            with ccache_paths.stable_paths(self.root, source, build_dir, repo_root=repo if mapped else None):
                names = ccache_paths.VARIABLES + ccache_paths.CCACHE_VARIABLES
                subprocess.run(command, env={**env, **{k: os.environ[k] for k in names if k in os.environ}}, check=True,
                               cwd=build_dir)

        build("one", "h" * 32, False)
        build("two", "i" * 32, False)
        self.assertEqual(hits(), 0, "the checkout path is in the command (the defect)")
        build("three", "j" * 32, True)
        build("four", "k" * 32, True)
        self.assertEqual(hits(), 1)

    def test_hip_cuid_does_not_depend_on_the_checkout(self) -> None:
        log = self.root / "cuid-args.log"
        bindir = _fake_ccache(self.root, log)
        env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
        for checkout, plan in (("one", "l" * 32), ("two", "m" * 32)):
            repo = self.root / "worktrees" / checkout
            unit = repo / "engines" / "x" / "unit.hip"
            unit.parent.mkdir(parents=True)
            unit.write_text("int placeholder;\n")
            source, build_dir = self._tree(plan)
            with ccache_paths.stable_paths(self.root, source, build_dir, repo_root=repo):
                subprocess.run([str(LAUNCHER), "true", "-cuid=0123456789abcdef", "-o",
                                f"CMakeFiles/t.dir{unit}.o", "-c", str(unit)],
                               env={**env, **{k: os.environ[k] for k in ccache_paths.VARIABLES if k in os.environ}},
                               cwd=build_dir, check=True)
        first, second = [next(a for a in line.split() if a.startswith("-cuid=")) for line in log.read_text().splitlines()]
        self.assertEqual(first, second)

    def test_the_slot_restores_the_ccache_settings_it_set(self) -> None:
        before = {k: os.environ.get(k) for k in ccache_paths.CCACHE_VARIABLES}
        source, build_dir = self._tree("g" * 32)
        with ccache_paths.stable_paths(self.root, source, build_dir) as slot:
            self.assertIsNotNone(slot)
            self.assertEqual(os.environ["CCACHE_NOHASHDIR"], "true")
            self.assertEqual(os.environ["CCACHE_BASEDIR"], str(self.root / ".cc-stable" / f"slot{slot}"))
        self.assertEqual({k: os.environ.get(k) for k in ccache_paths.CCACHE_VARIABLES}, before)



class LauncherTokenTests(unittest.TestCase):
    def test_the_declared_cap_is_applied_to_a_cache_the_driver_places_and_never_to_one_the_environment_names(self) -> None:
        if not shutil.which("ccache"):
            self.skipTest("ccache is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            (work / "src").mkdir(parents=True)
            (work / "bld").mkdir()
            saved = os.environ.pop("CCACHE_DIR", None)
            try:
                with ccache_paths.stable_paths(work, work / "src", work / "bld", max_size="7G"):
                    self.assertEqual(os.environ["CCACHE_DIR"], str(work / ".ccache"))
                conf = (work / ".ccache" / "ccache.conf").read_text()
                self.assertIn("max_size = 7G", conf)
                named = Path(tmp) / "named"
                os.environ["CCACHE_DIR"] = str(named)
                with ccache_paths.stable_paths(work, work / "src", work / "bld", max_size="9G"):
                    pass
                self.assertFalse((named / "ccache.conf").exists())
            finally:
                os.environ.pop("CCACHE_DIR", None)
                if saved is not None:
                    os.environ["CCACHE_DIR"] = saved

    def test_the_engine_declares_a_valid_cap(self) -> None:
        from bigcherry.core import engines, paths
        self.assertEqual(engines.load(paths.REPO_ROOT, engines.RADIANCE).ccache_max_size, "20G")
        self.assertEqual(engines._ccache_size("", "x"), "")
        for bad in ("20", "0G", "G", "20 G", 20):
            with self.assertRaises(engines.EngineError):
                engines._ccache_size(bad, "x")

    def test_the_token_resolves_to_the_script_and_other_values_are_unchanged(self) -> None:
        resolved = campaign_build.resolve_launcher(campaign_build.CCACHE_LAUNCHER_TOKEN)
        self.assertEqual(Path(resolved), LAUNCHER)
        self.assertTrue(os.access(resolved, os.X_OK))
        self.assertEqual(campaign_build.resolve_launcher("ccache"), "ccache")

    def test_the_launcher_is_executable_in_git(self) -> None:
        # A checkout (CI) takes the mode from git, not from this working tree.
        out = subprocess.run(["git", "ls-files", "-s", str(LAUNCHER)], cwd=REPO, capture_output=True, text=True)
        if out.returncode != 0 or not out.stdout:
            self.skipTest("not a git checkout")
        self.assertTrue(out.stdout.startswith("100755"), out.stdout)

    def test_the_launcher_keeps_real_paths_in_output_arguments(self) -> None:
        """An object whose source lies outside its target's directory carries the source's whole path in its name; the -o,
        -MF and -MT values must stay as ninja made them while the source argument is rewritten to the slot's link."""
        with tempfile.TemporaryDirectory() as tmp:
            bindir = _fake_ccache(Path(tmp), Path(tmp) / "args.log")
            env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", BC_CCACHE_REAL_SRC="/real/src",
                       BC_CCACHE_LINK_SRC="/link/src", BC_CCACHE_REAL_BLD="/real/bld", BC_CCACHE_LINK_BLD="/link/bld")
            subprocess.run([str(LAUNCHER), "echo", "-MT", "o/real/src/x.o", "-MF", "o/real/src/x.o.d", "-o", "o/real/src/x.o",
                            "-c", "/real/src/x.hip"], env=env, check=True, capture_output=True)
            logged = (Path(tmp) / "args.log").read_text().split()
            self.assertEqual(logged, ["echo", "-MT", "o/real/src/x.o", "-MF", "o/real/src/x.o.d", "-o", "o/real/src/x.o",
                                      "-c", "/link/src/x.hip"])

    def test_the_radiance_recipe_names_the_token_for_every_compiler_launcher(self) -> None:
        text = (REPO / "engines/radiance/recipes.toml").read_text(encoding="utf-8")
        for language in ("C", "CXX", "HIP"):
            self.assertIn(f'CMAKE_{language}_COMPILER_LAUNCHER = "bc-ccache"', text)


if __name__ == "__main__":
    unittest.main()
