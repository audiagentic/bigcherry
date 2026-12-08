"""Card-free tests for the route-capped placement screen."""
import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "lab/radiance/qwen4-multigpu/route_capped_placement.py"
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("route_capped_placement", SCRIPT)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_capped_balancing():
    heat = [24, 20, 16, 0, 20, 10, 10, 0]
    selected = mod.choose(heat, 4, 3, Fraction(1, 4))
    assert len(selected) == len(set(selected)) == 3
    assert sum(heat[e] for e in selected) <= 25
    assert 0 in selected
    assert selected == mod.choose(heat, 4, 3, Fraction(1, 4))
    assert max(sum(heat[e] for e in range(lo, hi) if e not in selected)
               for lo, hi in ((0, 4), (4, 8))) == 40


def test_infeasible_cap():
    with pytest.raises(ValueError, match="infeasible"):
        mod.choose([2, 2, 2, 2], 2, 2, Fraction(1, 4))


def test_zero_route_counts():
    assert mod.choose([0, 0, 0, 0], 2, 2, Fraction(1, 4)) == (0, 1)
