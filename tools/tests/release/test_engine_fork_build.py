"""Exercise generated shell in an isolated tree without a compiler or a GPU."""

import os
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from bigcherry.release.engine_fork_build import render


class ForkBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "clone space"
        self.bc = self.root / "bigcherry"
        self.bc.mkdir(parents=True)
        self.sdk = self.root / "SDK"
        tools = self.sdk / "bin"
        tools.mkdir(parents=True)
        (tools / "hipcc").touch(mode=0o755)
        self.out = self.root / "build space"
        self.script = self.bc / "build.sh"
        self.engine = {
            "build": {
                "binary": "bin/test",
                "runtime-home": "runroot",
                "targets-option": "CARDS",
                "runtime-targets": ["all"],
                "repo-paths": {"INJECT": "comp/a.cmake"},
                "rocm-paths": {"COMPILER": "bin/hipcc"},
            },
            "components": {"second": "comp/b", "first": "comp/a"},
        }
        self.parts = {
            "second": {
                "outputs": ["bin/helper"],
                "targets": ["a", "b"],
                "build": {"after": ["first"], "configure": {"GPU": "{targets}"}},
            },
            "first": {
                "outputs": ["kernels/x.so"],
                "targets": ["a"],
                "build": {"configure": {"ROOT": "{engine_source}"}},
            },
        }
        cmake = tools / "cmake"
        cmake.write_text("""#!/usr/bin/env bash
set -eu
printf '%s\\n' "$@" >> "$LOG"
if [[ $1 == --build ]]; then
    case "$2" in
        */first) mkdir -p "$2/runroot/kernels"; touch "$2/runroot/kernels/x.so" ;;
        */second) mkdir -p "$2/bin"; touch "$2/bin/helper" ;;
        *) mkdir -p "$2/bin"; touch "$2/bin/test"; chmod +x "$2/bin/test" ;;
    esac
fi
""")
        cmake.chmod(0o755)

    def invoke(self, *args):
        self.script.write_text(render(self.engine, self.parts))
        return subprocess.run(
            ["bash", self.script, "--rocm", self.sdk, "--out", self.out, *args],
            check=False,
            cwd=self.root,
            capture_output=True,
            text=True,
            env=dict(os.environ, LOG=str(self.root / "args")),
        )

    def test_order_options_and_staging(self):
        run = self.invoke("--targets", "gpu1;gpu2")
        self.assertEqual(run.returncode, 0, run.stderr)
        args = (self.root / "args").read_text().splitlines()
        self.assertLess(
            args.index(str(self.bc / "comp/a")), args.index(str(self.bc / "comp/b"))
        )
        for flag in (
            "-DCARDS=gpu1;gpu2",
            "-DGPU=a;b",
            "-DBUILD_TESTING=OFF",
            f"-DROOT={self.root}",
            f"-DINJECT={self.bc}/comp/a.cmake",
            f"-DCOMPILER={self.sdk}/bin/hipcc",
            f"-DCMAKE_PREFIX_PATH={self.out}/prefix",
        ):
            self.assertIn(flag, args)
        for item in self.parts.values():
            self.assertTrue((self.out / "runroot" / item["outputs"][0]).is_file())

    def test_experimental_component_is_not_built_or_staged(self):
        self.parts["second"]["experimental"] = True
        run = self.invoke()
        self.assertEqual(run.returncode, 0, run.stderr)
        script = self.script.read_text()
        self.assertNotIn("comp/b", script)
        self.assertNotIn("bin/helper", script)
        self.assertTrue((self.out / "runroot/kernels/x.so").is_file())

    def test_production_dependency_cannot_pull_in_experiment(self):
        self.parts["first"]["experimental"] = True
        with self.assertRaisesRegex(
            ValueError, "second requires unavailable component first"
        ):
            render(self.engine, self.parts)

    def test_default_targets_and_narrowing(self):
        self.assertEqual(self.invoke().returncode, 0)
        self.assertIn("-DCARDS=gfx1201", (self.root / "args").read_text().splitlines())
        self.engine["fork"] = {"targets": ["gfx1201", "gfx11-generic", "gfx10-3-generic"]}
        self.assertEqual(self.invoke().returncode, 0)
        self.assertIn(
            "-DCARDS=gfx1201;gfx11-generic;gfx10-3-generic", (self.root / "args").read_text().splitlines()
        )
        self.engine["fork"] = {"targets": ["gfx1201'; true '"]}
        with self.assertRaisesRegex(ValueError, "invalid GPU targets"):
            render(self.engine, self.parts)

    def test_engine_built_library_is_kept(self):
        self.engine["fork"] = {"engine-builds": ["first"]}
        built = self.out / "runroot/kernels/x.so"
        cmake = self.sdk / "bin/cmake"
        cmake.write_text(cmake.read_text().replace(
            '*) mkdir -p "$2/bin"; ', '*) if [[ -n ${ENGINE_KERNEL:-} ]]; then mkdir -p "$2/runroot/kernels";'
            ' echo engine > "$2/runroot/kernels/x.so"; fi; mkdir -p "$2/bin"; '))
        with patch.dict(os.environ, {"ENGINE_KERNEL": "1"}):
            self.assertEqual(self.invoke().returncode, 0)
        self.assertEqual(built.read_text(), "engine\n")
        # a rerun for cards the engine builds nothing for stages the component's, not the earlier run's file
        self.assertEqual(self.invoke().returncode, 0)
        self.assertEqual(built.read_text(), "")

    def test_missing_output_and_unknown_argument(self):
        self.assertEqual(self.invoke("--bogus").returncode, 2)
        self.parts["first"]["outputs"] = ["kernels/absent.so"]
        self.assertIn("absent.so", self.invoke().stderr)

    def test_release_declarations(self):
        root = Path(__file__).resolve().parents[3]
        engine = tomllib.loads((root / "engines/radiance/engine.toml").read_text())
        parts = {
            name: tomllib.loads((root / path / "component.toml").read_text())
            for name, path in engine["components"].items()
        }
        script = render(engine, parts)
        recipes = tomllib.loads((root / "engines/radiance/recipes.toml").read_text())
        platform = recipes["platform"]["linux-radiance"]
        for key in ("RAD_BUILD_TESTS", "RAD_WITH_FFMPEG"):
            self.assertIn(
                f"-D{key}={platform['options'][key]}", script.replace(")", " ").split()
            )
        # the fork builds our release's targets and every other family
        self.assertLessEqual(set(platform["targets"]), set(engine["fork"]["targets"]))
        self.assertIn(f"targets='{';'.join(engine['fork']['targets'])}'", script.splitlines())
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        production = [part for part in parts.values() if not part.get("experimental")]
        for part in production:
            self.assertLessEqual(set(part["targets"]), set(engine["fork"]["targets"]))
        # one configure for the engine, one for each component that has a tree of its own
        own_tree = [part for part in production if not part.get("build", {}).get("engine-targets")]
        self.assertEqual(script.count("cmake -S "), 1 + len(own_tree))
        for part in production:
            for output in part["outputs"]:
                self.assertIn(output, script)
        self.assertNotIn(str(root), script)
        self.assertNotIn("configs/", script)


class ForkBuildWorkflow(unittest.TestCase):
    def test_matrix_legs_together_are_the_default_targets(self):
        root = Path(__file__).resolve().parents[3]
        engine = tomllib.loads((root / "engines/radiance/engine.toml").read_text())
        workflow = yaml.safe_load((root / ".github/workflows/radiance-fork-build.yml").read_text())
        legs = workflow["jobs"]["verify"]["strategy"]["matrix"]["targets"]
        built = [name for leg in legs for name in leg.split(";")]
        self.assertEqual(sorted(built), sorted(engine["fork"]["targets"]))
        self.assertIn(";".join(tomllib.loads((root / "engines/radiance/recipes.toml").read_text())
                               ["platform"]["linux-radiance"]["targets"]), legs)

    def test_publish_workflow_keeps_the_key_from_pull_requests(self):
        root = Path(__file__).resolve().parents[3]
        text = (root / ".github/workflows/radiance-fork-publish.yml").read_text()
        triggers = yaml.safe_load(text)[True]  # YAML reads "on" as true
        self.assertEqual(sorted(triggers), ["schedule", "workflow_dispatch", "workflow_run"])
        self.assertTrue(triggers["workflow_dispatch"]["inputs"]["dry-run"]["default"])
        users = [path.name for path in (root / ".github/workflows").glob("*.yml")
                 if "RADIANCE_FORK_SSH_KEY" in path.read_text()]
        self.assertEqual(sorted(users), ["radiance-fork-follow.yml", "radiance-fork-publish.yml"])
        # RUM81: the follow job writes the version branch from main only, never for a pull request
        follow = yaml.safe_load((root / ".github/workflows/radiance-fork-follow.yml").read_text())
        self.assertEqual(sorted(follow[True]), ["push", "workflow_dispatch"])
        self.assertEqual(follow[True]["push"]["branches"], ["main"])
        self.assertEqual(follow["jobs"]["push"]["needs"], ["source", "build"])
        self.assertEqual(follow["jobs"]["push"]["if"].strip(),
                         "!cancelled() && github.ref == 'refs/heads/main' && needs.source.result == 'success' && "
                         "(needs.build.result == 'success' || needs.build.result == 'skipped' && "
                         "needs.source.outputs.build == 'false')")
        self.assertEqual(follow["jobs"]["build"]["if"], "needs.source.outputs.build == 'true'")
        self.assertNotIn("BC_FORK_FILES:", text)
        # RUM78: the new host's token reaches the publish job on main only; the watch learns only whether it is set
        uses = {path.name: [line.strip() for line in path.read_text().splitlines() if "secrets.RADIANCE_HOST_TOKEN" in line]
                for path in (root / ".github/workflows").glob("*.yml")}
        self.assertEqual({name: lines for name, lines in uses.items() if lines}, {
            "radiance-fork-follow.yml": [
                "RADIANCE_HOST_TOKEN: ${{ github.ref == 'refs/heads/main' && secrets.RADIANCE_HOST_TOKEN || '' }}"],
            "radiance-fork-publish.yml": [
                "RADIANCE_HOST_TOKEN: ${{ github.ref == 'refs/heads/main' && secrets.RADIANCE_HOST_TOKEN || '' }}"],
            "radiance-fork-watch.yml": ["BC_WATCH_FORGE: ${{ secrets.RADIANCE_HOST_TOKEN != '' }}"]})
        mirror = {path.name: [line.strip() for line in path.read_text().splitlines()
                              if "secrets.RADIANCE_GITHUB_ADMIN_TOKEN" in line]
                  for path in (root / ".github/workflows").glob("*.yml")}
        only = "MIRROR_ADMIN: ${{ github.ref == 'refs/heads/main' && secrets.RADIANCE_GITHUB_ADMIN_TOKEN || '' }}"
        self.assertEqual({name: lines for name, lines in mirror.items() if lines},
                         {"radiance-fork-follow.yml": [only], "radiance-fork-publish.yml": [only]})


class ForkCheck(unittest.TestCase):
    def test_device_comparison_and_missing_artifacts(self):
        import json

        from lab.radiance import fork_build_check as check

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lib = "runtime-prefix/lib/plugin.so"
            (root / "bundle.json").write_text(json.dumps({"files": {lib: {}}}))
            target = root / "prefix/lib/plugin.so"
            target.parent.mkdir(parents=True)
            target.touch()
            with self.assertRaisesRegex(ValueError, "missing"):
                check.verify(root, root, root)
            target.write_bytes(b"test")
            with (
                patch.object(check.subprocess, "check_output", return_value=b".text"),
                self.assertRaisesRegex(ValueError, "no device"),
            ):
                check.verify(root, root, root)
            with (
                patch.object(
                    check.subprocess, "check_output", return_value=b".hip_fatbin"
                ),
                patch.object(check.subprocess, "run") as compare,
            ):
                check.verify(root, root, root)
                self.assertEqual(compare.call_args.args[0][2:4], [root / lib, target])
                self.assertTrue(compare.call_args.kwargs["check"])
