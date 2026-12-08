"""RCS29: libr3d-bc exports the two helper-configuration functions libr3 exports (libr4d's bc_helper_config.h), because the moe helper (r3_moe_worker) installs its settings
through whatever library `archs.yaml` names as the card's own: a libr3d-bc without them is refused ("plugin lacks bc_r4d_configure_helper"). Source checks (the unit is the
header's text, the version map lists exactly these two beyond the plugin ABI) run everywhere; the built-plugin checks (symbol kinds equal libr3's, and the functions behave as
the header says: unconfigured -> null, one valid installation -> 0 and visible, a second or malformed one -> -1) run where BC_LIBR3D_BC_SO names a built plugin. Each case loads the
plugin into a fresh process, because the configuration is installed once per process."""
import ctypes
import os
import re
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

from bigcherry.core import paths

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
SO = os.environ.get("BC_LIBR3D_BC_SO")
REF = os.environ.get("BC_REFERENCE_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
NAMES = ("bc_r4d_configure_helper", "bc_r4d_helper_config")


def _skip_unless(path, reason):
    if path and Path(path).is_file():
        return lambda x: x
    return (lambda x: x) if REQUIRE else unittest.skip(reason)


def kinds(so):
    out = subprocess.run(["nm", "-D", "--defined-only", str(so)], capture_output=True, text=True, check=True).stdout
    return {l.split()[2].split("@")[0]: l.split()[1] for l in out.splitlines() if len(l.split()) == 3 and l.split()[2].split("@")[0] in NAMES}


class Source(unittest.TestCase):
    def test_the_unit_is_libr4ds_header_with_the_implementation_switch(self):
        text = (BC / "helper_config.cpp").read_text(encoding="utf-8")
        code = [l for l in text.splitlines() if l.strip() and not l.startswith("//")]
        self.assertEqual(code, ["#define BC_R4D_HELPER_CONFIG_IMPLEMENTATION", "#pragma GCC visibility push(default)", '#include "bc_helper_config.h"',
                                "#pragma GCC visibility pop", "#undef BC_R4D_HELPER_CONFIG_IMPLEMENTATION"])

    def test_the_version_map_lists_exactly_the_two_beyond_the_plugin_abi(self):
        text = (BC / "exports.map").read_text(encoding="utf-8")
        self.assertEqual(sorted(re.findall(r"^\s*(bc_\w+);$", text, re.M)), sorted(NAMES))
        self.assertIn("helper_config.cpp", (BC / "CMakeLists.txt").read_text(encoding="utf-8"))


PROBE = textwrap.dedent("""
    import ctypes, sys
    lib = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_LOCAL)
    class Cfg(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_uint32), ("native", ctypes.c_uint32), ("fp16", ctypes.c_uint32), ("ahalf", ctypes.c_uint32),
                    ("moe_probe", ctypes.c_uint32), ("refusal_trace", ctypes.c_uint32)]
    lib.bc_r4d_configure_helper.argtypes = [ctypes.POINTER(Cfg)]
    lib.bc_r4d_configure_helper.restype = ctypes.c_int
    lib.bc_r4d_helper_config.restype = ctypes.POINTER(Cfg)
    size = ctypes.sizeof(Cfg)
    case = sys.argv[2]
    out = []
    if case == "install":
        out.append(("before", bool(lib.bc_r4d_helper_config())))
        out.append(("rc", lib.bc_r4d_configure_helper(ctypes.byref(Cfg(size, 1, 0, 1, 2, 1)))))
        got = lib.bc_r4d_helper_config().contents
        out.append(("fields", [got.native, got.fp16, got.ahalf, got.moe_probe, got.refusal_trace]))
        out.append(("again", lib.bc_r4d_configure_helper(ctypes.byref(Cfg(size, 0, 0, 0, 0, 0)))))
        out.append(("kept", lib.bc_r4d_helper_config().contents.native))
    elif case == "refused":
        for bad in (Cfg(size - 4, 0, 0, 0, 0, 0), Cfg(size, 2, 0, 0, 0, 0), Cfg(size, 0, 2, 0, 0, 0), Cfg(size, 0, 0, 2, 0, 0), Cfg(size, 0, 0, 0, 3, 0), Cfg(size, 0, 0, 0, 0, 2)):
            out.append(lib.bc_r4d_configure_helper(ctypes.byref(bad)))
        out.append(lib.bc_r4d_configure_helper(None))
        out.append(("still_null", not lib.bc_r4d_helper_config()))
    print(repr(out))
""")


def run(so, case):
    r = subprocess.run([sys.executable, "-I", "-c", PROBE, str(so), case], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    return eval(r.stdout)


@_skip_unless(SO, "no built plugin: set BC_LIBR3D_BC_SO to the built libr3d-bc.so")
class Built(unittest.TestCase):
    def test_the_exports_have_the_symbol_kinds_libr4d_has(self):
        self.assertEqual(kinds(SO), {"bc_r4d_configure_helper": "T", "bc_r4d_helper_config": "W"})
        if REF and Path(REF).is_file():
            self.assertEqual(kinds(SO), kinds(REF))
        else:
            self.assertFalse(REQUIRE, "BC_REQUIRE_BUILT is set but BC_REFERENCE_SO is not a built libr4d.so")

    def test_one_installation_is_accepted_and_visible_and_a_second_is_refused(self):
        self.assertEqual(run(SO, "install"), [("before", False), ("rc", 0), ("fields", [1, 0, 1, 2, 1]), ("again", -1), ("kept", 1)])

    def test_malformed_configurations_are_refused_and_install_nothing(self):
        self.assertEqual(run(SO, "refused"), [-1, -1, -1, -1, -1, -1, -1, ("still_null", True)])

    @_skip_unless(REF, "no reference plugin: set BC_REFERENCE_SO to a built libr4d.so")
    def test_the_reference_answers_the_same(self):
        self.assertEqual(run(REF, "install"), run(SO, "install"))
        self.assertEqual(run(REF, "refused"), run(SO, "refused"))


if __name__ == "__main__":
    unittest.main()
