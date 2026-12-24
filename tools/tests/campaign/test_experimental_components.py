"""KSR11: an experimental component builds beside the runtime home and cannot reach a release."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from bigcherry.campaign import runtime_bundle as rb
from bigcherry.core import components, config as campaign_config, paths
from bigcherry.release import runtime_assets as ra

DECLARATION = """schema = 1
name = "{name}"
engine = "radiance"
built-against = "abc"
targets = ["x"]
outputs = ["{output}"]
{extra}
"""


def _declare(root: Path, name: str, output: str, extra: str = "") -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "component.toml").write_text(DECLARATION.format(name=name, output=output, extra=extra), encoding="utf-8")
    return directory


class DeclarationTests(unittest.TestCase):
    def test_production_cannot_depend_on_an_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _declare(root, "exp", "kernels/exp.so", "experimental = true")
            _declare(root, "prod", "kernels/prod.so", '[build]\nafter = ["exp"]')
            layout = mock.Mock(components=(("exp", "exp"), ("prod", "prod")))
            with mock.patch.object(components.engines, "load", return_value=layout):
                with self.assertRaisesRegex(components.ComponentError, "prod: build.after names experimental component exp"):
                    components.load_all(root, "radiance")

    def test_experimental_outputs_are_kernel_libraries_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok = components.load(_declare(Path(tmp), "lib-exp", "kernels/lib-exp.so", "experimental = true"), "radiance")
            self.assertTrue(ok.experimental)
            self.assertFalse(components.load(_declare(Path(tmp), "lib", "kernels/lib.so"), "radiance").experimental)
            for i, output in enumerate(("bin/tool", "kernels/../x.so", "helpers/x.so")):
                with self.assertRaisesRegex(components.ComponentError, "experimental component's outputs"):
                    components.load(_declare(Path(tmp), f"bad{i}", output, "experimental = true"), "radiance")


class BuildTests(unittest.TestCase):
    def test_the_library_is_staged_beside_the_runtime_home_and_stale_ones_go(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, build = Path(tmp) / "src", Path(tmp) / "build"
            layout = replace(rb.engines.load(paths.REPO_ROOT, "radiance"), runtime_targets=())
            component = components.load(_declare(Path(tmp) / "c", "lib-exp", "kernels/lib-exp.so", "experimental = true"), "radiance")
            stale = build / rb.EXPERIMENTAL_HOME / "kernels" / "gone-exp.so"
            stale.parent.mkdir(parents=True)
            stale.write_text("old", encoding="utf-8")

            def runner(cmd: list[str], cwd: Path) -> None:
                if cmd[:2] == ["cmake", "-S"]:
                    output = Path(cmd[cmd.index("-B") + 1]) / layout.runtime_home / "kernels" / "lib-exp.so"
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text("new", encoding="utf-8")

            platform = campaign_config.Platform(name="p", targets=(), options=(), stack="s", sdk=None, sdk_root=None)
            with mock.patch.object(rb.engines, "load", return_value=layout), \
                    mock.patch.object(rb.components, "load_all", return_value={"lib-exp": component}), \
                    mock.patch.object(rb, "rocm_configure_options", return_value={}):
                rb.build_runtime("radiance", source_root=root, build_dir=build, platform=platform, runner=runner)
            self.assertEqual("new", (build / rb.EXPERIMENTAL_HOME / "kernels" / "lib-exp.so").read_text(encoding="utf-8"))
            self.assertFalse((build / layout.runtime_home / "kernels" / "lib-exp.so").exists())
            self.assertFalse(stale.exists())


class ReleaseTests(unittest.TestCase):
    def test_a_library_carrying_an_experimental_name_is_not_packed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp) / "renamed.so"
            library.write_bytes(b"\x7fELF...libr3d-exp\0...")
            files = {"radiance_home/kernels/libr3d-bc.so": library}
            with self.assertRaisesRegex(ra.BundleError, "experimental kernel library libr3d-exp"):
                ra.check_no_experimental(files, ("libr3d-exp",))
            ra.check_no_experimental(files, ("libr4d-exp",))
            ra.check_no_experimental(files, ())


if __name__ == "__main__":
    unittest.main()
