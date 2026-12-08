"""Check the lab screen without a GPU or external heat captures."""
import importlib.util
import itertools
import math
from pathlib import Path
import struct

SCRIPT = Path(__file__).resolve().parents[2] / "lab/radiance/qwen4-multigpu/layer_placement.py"
SPEC = importlib.util.spec_from_file_location("layer_placement", SCRIPT)
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_options_match_scoring_and_dp():
    heat = [[20, 5, 11, 1], [3, 4, 16, 5], [4, 20, 1, 2]]
    args = (2, 2, 2, 1.2, 0.2, 0.1)
    opts = [mod.layer_options(c, *args, 3) for c in heat]
    for counts, options in zip(heat, opts):
        for k, (cost, ids) in enumerate(options):
            assert len(ids) == k
            assert math.isclose(cost, mod.score(counts, set(ids), *args))
    ids = mod.place(heat, *args[:3], 3, 2, *args[3:])
    assert len(ids) == len(set(ids)) == 3
    assert len({l for l, _ in ids}) <= 2
    expected = min(sum(opts[l][k][0] for l, k in enumerate(ks))
                   for ks in itertools.product(range(4), repeat=3)
                   if sum(ks) == 3 and sum(k > 0 for k in ks) <= 2)
    assert math.isclose(mod.evaluate(heat, ids, *args)["proxy_after"], expected)
    assert mod.place(heat, *args[:3], 3, 2, *args[3:]) == ids


def test_seed_encoding_and_rank_histogram(tmp_path):
    heat = tmp_path / "rank0"
    other = tmp_path / "rank1"
    heat.write_bytes(struct.pack("<512I", 5, 1, 0, 0, *([0] * 508)))
    other.write_bytes(struct.pack("<512I", 0, 0, 3, 4, *([0] * 508)))
    assert mod.read_heat([heat, other], 1, 4) == [[5, 1, 3, 4]]
    output = tmp_path / "keys"
    mod.write_keys(output, [(0, 2), (0, 0)], 1, 4)
    keys = struct.unpack("<512I", output.read_bytes())
    assert {e for e in range(4) if keys[e] < 2} == {0, 2}
    assert all(x == 0xffffffff for x in keys[4:])
