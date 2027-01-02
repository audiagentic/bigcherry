"""radiance_kernel_code (lab: kernel_code_compare.py): what counts as the same kernel between two builds."""
import importlib
import struct
import sys

import pytest

from bigcherry.core.paths import REPO_ROOT

from bigcherry.engine_adapters import radiance_kernel_code as compare

GETPC = 0xBE804700


def code(*words):
    return struct.pack(f"<{len(words)}I", *words)


def test_only_words_after_getpc_may_move():
    assert compare.same_code(code(1, GETPC, 2, 100), code(1, GETPC, 2, 200))
    assert not compare.same_code(code(1, 2, 3), code(1, 2, 4))
    assert not compare.same_code(code(100, GETPC, 2), code(200, GETPC, 2))       # before it
    assert not compare.same_code(code(GETPC, *range(8), 7), code(GETPC, *range(8), 9))       # too far after it
    assert not compare.same_code(code(1, 2), code(1, 2, 3))


OLD = {("gfx1100", "k"): [code(1, 2)], ("gfx1100", "k.kd"): [b"a" * 64], ("gfx1030", "k"): [code(5)]}


@pytest.mark.parametrize("new, drop, expected", [
    (OLD, [], 0),
    ({k: v for k, v in OLD.items() if k[0] == "gfx1100"}, ["gfx1030"], 0),
    ({k: v for k, v in OLD.items() if k[0] == "gfx1100"}, [], 1),                       # a card gone and not named
    (OLD | {("gfx1100", "k"): [code(1, 2)] * 2}, [], 0),                                # one more copy of the same form
    (OLD | {("gfx1100", "k"): [code(1, 2), code(1, 3)]}, [], 1),                        # a second, other form
    (OLD | {("gfx1100", "k"): [code(1, 3)]}, [], 1),
    (OLD | {("gfx1100", "k.kd"): [b"b" * 64]}, [], 1),                                  # registers or scratch differ
    (OLD | {("gfx1100", "more"): [code(1)]}, [], 1),
])
def test_exit_code(monkeypatch, new, drop, expected):
    monkeypatch.setattr(compare, "load", lambda libraries, llvm: {"old": OLD, "new": new}[libraries])
    assert compare.main(["old", "new", *(a for card in drop for a in ("--drop-card", card))]) == expected


def test_both_lab_spellings_reach_the_production_reader(monkeypatch):
    for name, path in (("lab.radiance.kernel_code_compare", "tools"), ("kernel_code_compare", "tools/lab/radiance")):
        monkeypatch.syspath_prepend(str(REPO_ROOT / path))
        monkeypatch.delitem(sys.modules, name, raising=False)
        facade = importlib.import_module(name)
        assert (facade.load, facade.run, facade.main) == (compare.load, compare.run, compare.main)
