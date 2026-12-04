"""Staged lane builds (BU06): the header-only engine prefix and the stage marker."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from bigcherry.campaign import runtime_bundle


def _configure(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    (src / "abi").mkdir(parents=True)
    (src / "abi" / "rad_abi.h").write_text("#define RAD_ABI_VERSION 45\n")
    (src / "components" / "x").mkdir(parents=True)
    (src / "components" / "x" / "CMakeLists.txt").write_text("install(FILES ../../abi/rad_abi.h DESTINATION include/x)\n")
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\nproject(t NONE)\n"
        "install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/abi/ DESTINATION include/radiance FILES_MATCHING PATTERN \"*.h\")\n"
        "file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/radiance-config.cmake \"\")\n"
        "install(FILES ${CMAKE_CURRENT_BINARY_DIR}/radiance-config.cmake DESTINATION lib/cmake/radiance)\n"
        "install(FILES abi/rad_abi.h DESTINATION share/radiance)\n"
        "add_subdirectory(components/x)\n"
    )
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(src), "-B", str(build)], check=True, capture_output=True)
    return build


def _run(argv, cwd):
    subprocess.run(argv, cwd=cwd, check=True, capture_output=True)


def test_development_files_are_the_headers_and_package_files_only(tmp_path):
    build = _configure(tmp_path)
    prefix = tmp_path / "prefix"
    runtime_bundle.install_development_files(build, prefix, _run)
    files = sorted(str(p.relative_to(prefix)) for p in prefix.rglob("*") if p.is_file())
    assert files == ["include/radiance/rad_abi.h", "lib/cmake/radiance/radiance-config.cmake"]


def test_unconfigured_build_is_refused(tmp_path):
    with pytest.raises(runtime_bundle.RuntimeBundleError):
        runtime_bundle.install_development_files(tmp_path, tmp_path / "prefix", _run)


def test_stage_marker_is_a_safe_file_name(tmp_path):
    marker = runtime_bundle.stage_marker(tmp_path, "component:moe-remote,serving")
    assert marker.parent == tmp_path / "lane-stage"
    assert marker.name == "component_moe-remote_serving.done"

# Conversion scope: ask the configured native CMake graph, never a
# second hand-maintained list of engine targets.
_CONVERTER_PLUGINS = ("architectures/model_arch", "kernels/kernel_provider", "quantizers/quant_provider")


def test_converter_native_target_and_exact_output_closure(tmp_path, monkeypatch):
    monkeypatch.delenv("BC_LANE_STAGE", raising=False)
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.c").write_text("int main(void) { return 0; }")
    (src / "plugin.c").write_text("int exported(void) { return 42; }")
    text = ["cmake_minimum_required(VERSION 3.20)", "project(t C)"]
    for name in ("rad-convert", "rad-info", "radiance"):
        text += [f"add_executable({name} main.c)",
                 f"set_target_properties({name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY \"${{CMAKE_BINARY_DIR}}/bin\")"]
    for entry in (*_CONVERTER_PLUGINS, "kernels/unused_provider"):
        kind, name = entry.split("/")
        text += [f"add_library({name} MODULE plugin.c)",
                 f"set_target_properties({name} PROPERTIES PREFIX \"\" LIBRARY_OUTPUT_DIRECTORY \"${{CMAKE_BINARY_DIR}}/radiance_home/{kind}\")"]
    (src / "CMakeLists.txt").write_text("\n".join(text)+"\n")
    build = tmp_path / "build"
    runtime_bundle.converter_query(build)
    _run(["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja"], src)
    runtime_bundle.verify_converter_targets(build, "radiance_home", _CONVERTER_PLUGINS)
    for bad in ("kernels/model_arch", "kernels/radiance", "kernels/all", "kernels/not_present"):
        with pytest.raises(runtime_bundle.RuntimeBundleError, match="CMake target verification"):
            runtime_bundle.verify_converter_targets(build, "radiance_home", (bad,))
    targets = runtime_bundle.converter_targets("radiance", "bin/rad-convert", _CONVERTER_PLUGINS)
    _run(runtime_bundle.cmake_build_args(build, targets=("rad-convert", *targets)), src)
    assert (build/"bin/rad-info").is_file()
    assert not (build/"bin/radiance").exists()
    members = runtime_bundle.converter_members(build, "radiance_home", _CONVERTER_PLUGINS)
    assert set(members) == {f"radiance_home/{p}.so" for p in _CONVERTER_PLUGINS}
    plugin = members["radiance_home/kernels/kernel_provider.so"]
    data = plugin.read_bytes()
    plugin.unlink()
    with pytest.raises(runtime_bundle.RuntimeBundleError, match="missing"):
        runtime_bundle.converter_members(build, "radiance_home", _CONVERTER_PLUGINS)
    plugin.write_bytes(data)
    _run(runtime_bundle.cmake_build_args(build, targets=("unused_provider",)), src)
    with pytest.raises(runtime_bundle.RuntimeBundleError, match="extra"):
        runtime_bundle.converter_members(build, "radiance_home", _CONVERTER_PLUGINS)


def test_converter_scope_rejects_nonconversion_requests(monkeypatch):
    monkeypatch.delenv("BC_LANE_STAGE", raising=False)
    for engine, binary, plugins, kwargs in (
        ("llamacpp", "bin/rad-convert", _CONVERTER_PLUGINS, {}),
        ("radiance", "bin/radiance", _CONVERTER_PLUGINS, {}),
        ("radiance", "bin/rad-convert", (), {}),
        ("radiance", "bin/rad-convert", _CONVERTER_PLUGINS[:-1], {}),
        ("radiance", "bin/rad-convert", (*_CONVERTER_PLUGINS, _CONVERTER_PLUGINS[0]), {}),
        ("radiance", "bin/rad-convert", (*_CONVERTER_PLUGINS, "kernels/../escape"), {}),
        ("radiance", "bin/rad-convert", _CONVERTER_PLUGINS, {"smoke": True}),
    ):
        with pytest.raises(runtime_bundle.RuntimeBundleError):
            runtime_bundle.converter_targets(engine, binary, plugins, **kwargs)
    monkeypatch.setenv("BC_LANE_STAGE", "engine")
    with pytest.raises(runtime_bundle.RuntimeBundleError, match="staged release"):
        runtime_bundle.converter_targets("radiance", "bin/rad-convert", _CONVERTER_PLUGINS)
