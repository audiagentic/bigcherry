"""kernel_code_compare.py: what counts as the same kernel between two builds."""
import importlib.util
import struct

import pytest

from bigcherry.core.paths import REPO_ROOT

SPEC = importlib.util.spec_from_file_location("kernel_code_compare", REPO_ROOT / "tools/lab/radiance/kernel_code_compare.py")
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)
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
