"""Pinned F2 transformations refuse drift, ambiguity and created-file collisions."""
import importlib.util
import re
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest
from bigcherry.patch.apply import apply_all, apply_patch
from bigcherry.patch.pinned_source import pinned_checkout

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / 'engines/radiance/patches/rad0092_selected_load'
spec = importlib.util.spec_from_file_location('rad0092_test', PACKAGE / 'patch.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_pristine_applies_and_is_idempotent(tmp_path):
    pristine = pinned_checkout('radiance')
    for patch in mod.PATCHES:
        if not patch.create:
            target = tmp_path / patch.path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((pristine / patch.path).read_bytes())
    first = apply_all(list(mod.PATCHES), tmp_path)
    assert all(r.ok for r in first), first
    contents = {p.path: (tmp_path / p.path).read_bytes() for p in mod.PATCHES}
    second = apply_all(list(mod.PATCHES), tmp_path)
    assert all(r.ok for r in second), second
    assert contents == {p.path: (tmp_path / p.path).read_bytes() for p in mod.PATCHES}
    assert all(e.status == 'already-applied' for r in second for e in r.results)


@pytest.mark.parametrize('patch', mod.PATCHES, ids=lambda p: p.path)
def test_every_edit_refuses_missing_and_ambiguous_anchor(tmp_path, patch):
    target = tmp_path / patch.path
    target.parent.mkdir(parents=True, exist_ok=True)
    for edit in patch.edits:
        one = replace(patch, edits=(edit,))
        target.write_text('unexpected upstream content\n')
        assert not apply_patch(one, tmp_path).ok
        if not patch.create:
            # Hunk anchors are exact literals; the CMake membership seam is the only regex.
            if edit.id == 'f2-whole-core':
                before = 'set(RAD_TESTS_WHOLE_CORE shipped_plugins_test generator_lora_engine_test)'
            else:
                before = next(b for entry in mod.DATA if entry['path'] == patch.path
                              for b, a in entry['hunks'] if re.escape(b) == edit.anchor)
            target.write_text(before + '\n' + before)
            assert not apply_patch(one, tmp_path).ok


def test_f1_membership_and_drift(tmp_path):
    patch = next(p for p in mod.PATCHES if p.path == 'tests/CMakeLists.txt')
    one = replace(patch, edits=(patch.edits[0],))
    target = tmp_path / patch.path
    target.parent.mkdir(parents=True)
    prefix = 'set(RAD_TESTS_WHOLE_CORE shipped_plugins_test generator_lora_engine_test'
    for extra in ('', ' f1_native_routed_test'):
        target.write_text(prefix + extra + ')\n')
        assert apply_patch(one, tmp_path).ok
        assert target.read_text() == prefix + ' f2_selected_load_test' + extra + ')\n'
        assert apply_patch(one, tmp_path).ok
    target.write_text(prefix + ' unknown_test)\n')
    assert not apply_patch(one, tmp_path).ok


def test_experiment_and_dependencies():
    data = tomllib.loads((PACKAGE / 'patch.toml').read_text())
    assert data['requires'] == [] and data['state'] == 'untested'
    recipes = tomllib.loads((ROOT / 'engines/radiance/recipes.toml').read_text())
    assert recipes['experiment']['selected-load']['patches'] == [data['id']]
    assert all(data['id'] not in p.get('patches', []) for p in recipes['patch-set'].values())
