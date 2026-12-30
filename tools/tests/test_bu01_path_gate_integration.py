"""BU01: end-to-end PR gate path selection using actual workflow patterns."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = ROOT / ".github/scripts/changed_paths.py"
WORKFLOW = ROOT / ".github/workflows/pr-ci.yml"
PUSH_WORKFLOW = ROOT / ".github/workflows/radiance-build.yml"


def patterns(area: str = 'radiance') -> str:
    source = WORKFLOW.read_text()
    section = source.split(f"      - id: {area}\n", 1)[1]
    match = re.search(r"<<'PATTERNS'\n(.*?)\n          PATTERNS", section, re.S)
    assert match, f"{area} PR gate must retain the documented changed_paths.py pattern list"
    return "\n".join(line.strip() for line in match.group(1).splitlines()) + "\n"


def git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], check=True,
                            capture_output=True, text=True)
    return result.stdout.strip()


class ChangedPathsIntegration(unittest.TestCase):
    def setUp(self):
        work = ROOT / "work" / "bu01-offline-tests"
        work.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=work)
        self.repo = Path(self.temp.name)
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.name", "BU01 Test")
        git(self.repo, "config", "user.email", "bu01@example.invalid")
        (self.repo / "init").write_text("test")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "base")
        self.base = git(self.repo, "rev-parse", "HEAD")

    def tearDown(self):
        self.temp.cleanup()

    def check(self, files: dict[str, str], *, documentation: bool = False, area: str = "radiance") -> str:
        for name, content in files.items():
            dest = self.repo / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "updated")
        head = git(self.repo, "rev-parse", "HEAD")
        args = ["--non-documentation"] if documentation else []
        p = subprocess.run([sys.executable, str(SELECTOR), self.base, head, *args],
                           cwd=self.repo, input=patterns(area), capture_output=True, text=True,
                           check=True)
        return p.stdout.strip()

    def test_markdown_only_skips(self):
        self.assertEqual(self.check({
            "engines/radiance/components/moe-remote/README.md": "docs",
            "engines/radiance/docs/planning/BU01.md": "plan",
        }), "run=false")

    def test_docs_only_skips_all_expensive_areas(self):
        self.assertEqual(self.check({
            "README.md": "readme",
            "docs/reference/guide with spaces/intro.md": "guide",
            "docs/evidence/rsc72/receipt.json": "{}",
            "docs/planning/NEW.md": "plan",
            "tools/bigcherry/campaign/README": "readme",
            "layouts/radiance/guide.svg": "<svg/>",
            "engines/radiance/fork/example.png": "image",
        }, documentation=True), "run=false")

    def test_mixed_prs_and_engine_metadata_run_tests(self):
        self.assertEqual(self.check({"docs/guide.md": "guide", "engines/radiance/SUMMARY.md": "notes"},
                                    documentation=True), "run=true")
        self.assertEqual(self.check({"tools/bigcherry/cli/main.py": "changed"},
                                    documentation=True), "run=true")

    def test_serving_manifests_are_inputs_on_pr_and_main(self):
        from runpy import run_path

        matches = run_path(str(SELECTOR))["first_match"]
        for version in ("1", "2"):
            self.base = git(self.repo, "rev-parse", "HEAD")
            fixture = f"docs/design/serving-manifest-v{version}/schema.json"
            readme = f"docs/design/serving-manifest-v{version}/README.md"
            self.assertEqual(self.check({readme: "notes"}, documentation=True), "run=false")
            self.assertEqual(self.check({fixture: "{}"}, documentation=True), "run=true")
            for area, workflow in (("core", "core-offline-validation.yml"), ("radiance", "radiance-build.yml")):
                with self.subTest(version=version, area=area):
                    self.assertEqual(self.check({fixture: area}, area=area), "run=true")
                    self.assertEqual(matches([readme], patterns(area).splitlines()), None)
                    source = (PUSH_WORKFLOW.parent / workflow).read_text()
                    block = re.search(r"\n    paths:\n((?:      - '[^']+'\n)+)", source)
                    paths = re.findall(r"      - '([^']+)'", block.group(1))
                    self.assertIsNone(matches([readme], paths))
                    self.assertEqual(matches([fixture], paths), fixture)
                    vector_image = f"docs/design/serving-manifest-v{version}/vector.png"
                    self.assertEqual(matches([vector_image], paths), vector_image)

    def test_code_renamed_into_docs_still_runs_tests(self):
        git(self.repo, "mv", "init", "guide.md")
        git(self.repo, "commit", "-qm", "move source")
        head = git(self.repo, "rev-parse", "HEAD")
        result = subprocess.check_output(
            [sys.executable, str(SELECTOR), self.base, head, "--non-documentation"],
            cwd=self.repo, text=True,
        )
        self.assertEqual(result.strip(), "run=true")

    def test_docs_classifier_failure_runs_tests(self):
        result = subprocess.check_output(
            [sys.executable, str(SELECTOR), "invalid_base", self.base, "--non-documentation"],
            cwd=self.repo, text=True,
        )
        self.assertEqual(result.strip(), "run=true")

    def test_kernel_edits_still_build(self):
        self.assertEqual(self.check({
            "engines/radiance/components/libr3moe/mailbox_inverse_kernel.hip": "kernel"
        }), "run=true")

    def test_mixed_docs_and_kernel_still_build(self):
        self.assertEqual(self.check({
            "engines/radiance/README.md": "docs",
            "engines/radiance/components/libr3/CMakeLists.txt": "cmake"
        }), "run=true")

    def test_patches_build(self):
        self.assertEqual(self.check({"engines/radiance/patches/rad0001_x/patch.py": "patch"}), "run=true")

    def test_patch_tests_and_model_guard_skip(self):
        # read by the offline patch and core tests, never by the lane build or the component tests
        self.assertEqual(self.check({
            "engines/radiance/tests/check.py": "test",
            "engines/radiance/tests/fixtures/abc/core/config.cpp": "fixture",
            "engines/radiance/model_constant_guard.toml": "guard",
        }), "run=false")

    def test_layout_and_arch_data_build(self):
        # declared build inputs (engine.toml [build] repo-inputs): moe-remote reads archs.yaml
        for name in ("engines/radiance/layouts/flashnext.toml", "engines/radiance/archs.yaml"):
            self.assertEqual(self.check({name: name}), "run=true", name)

    def test_a_serving_layout_starts_no_engine_build(self):
        # RSC52: the layout check reads it; graphs.json alone is held against the built kernel libraries
        self.assertEqual(self.check({
            "layouts/radiance/production/a.yaml": "cards: [0]", "layouts/radiance/test/b.yaml": "cards: [0]",
            "layouts/radiance/heat/a.hot-first": "heat", "layouts/radiance/index.toml": "", "layouts/radiance/README.md": "x",
        }), "run=false")
        self.assertEqual(self.check({"layouts/radiance/graphs.json": "{}"}), "run=true")

    def test_build_tooling_and_config_build(self):
        # the build command, source materialisation, patch application and evidence gates, and the configuration
        # the lane build reads
        for name in ("tools/bigcherry/__main__.py", "tools/bigcherry/cli/build.py",
                     "tools/bigcherry/source/workspace.py", "tools/bigcherry/patch/apply.py",
                     "tools/bigcherry/patch/gates.py", "tools/bigcherry/release/pin_status.py",
                     "tools/bigcherry/release/ci_bundle.py", "tools/bigcherry/release/runtime_assets.py",
                     "config/recipes.toml", "config/release.toml", "tools/lab/radiance/ci_ccache.py",
                     "tools/bigcherry/bin/bc-ccache"):
            self.assertEqual(self.check({name: name}), "run=true", name)

    def test_push_paths_match_the_pr_check(self):
        source = PUSH_WORKFLOW.read_text()
        block = re.search(r"\n    paths:\n((?:      - '[^']+'\n)+)", source)
        assert block, "radiance-build.yml must keep its push paths list"
        push = re.findall(r"      - '([^']+)'", block.group(1))
        pr = [line for line in patterns().splitlines() if line and not line.startswith("#")]
        # the PR check also reruns when its own workflow or the matcher changes
        self.assertEqual(sorted(push), sorted(set(pr) - {".github/workflows/pr-ci.yml",
                                                         ".github/scripts/changed_paths.py"}))

    def test_main_push_build_and_test_filters_skip_documentation(self):
        from runpy import run_path

        matches = run_path(str(SELECTOR))["first_match"]
        workflows = PUSH_WORKFLOW.parent
        for filename, code in (
            ("core-offline-validation.yml", "tools/docs/generate.py"),
            ("patch-offline-validation.yml", "engines/radiance/patches/a/SUMMARY.md"),
            ("patch-compile-validation.yml", "engines/llamacpp/patches/a/patch.py"),
            ("radiance-build.yml", "tools/bigcherry/campaign/workers.py"),
        ):
            with self.subTest(workflow=filename):
                source = (workflows / filename).read_text()
                block = re.search(r"\n    paths:\n((?:      - '[^']+'\n)+)", source)
                paths = re.findall(r"      - '([^']+)'", block.group(1))
                docs = ["README.md", "docs/reference/models.md", "docs/public/figure.svg",
                        "tools/bigcherry/campaign/README.md", "layouts/radiance/guide.svg",
                        "engines/llamacpp/patches/a/figure.png"]
                self.assertIsNone(matches(docs, paths))
                self.assertEqual(matches([*docs, code], paths), code)

    def test_diff_failure_runs_checks(self):
        p = subprocess.run([sys.executable, str(SELECTOR), "not_a_sha", "also_bad"],
                           cwd=self.repo, input=patterns(), capture_output=True, text=True,
                           check=True)
        self.assertEqual(p.stdout.strip(), "run=true")

    def test_ci_pass_accepts_skipped_area(self):
        text = WORKFLOW.read_text()
        self.assertIn('if: always()', text)
        self.assertIn('("success", "skipped")', text)


if __name__ == "__main__":
    unittest.main()
