"""RHP26 layer tier table: the card-free expert byte, heat and budget arithmetic."""
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "lab" / "radiance" / "heat-placement" / "layer_tier_table.py"
spec = importlib.util.spec_from_file_location("layer_tier_table", PATH)
ltt = importlib.util.module_from_spec(spec)
sys.modules["layer_tier_table"] = ltt
spec.loader.exec_module(ltt)

MIB = 1 << 20


def listing(layers, experts, gu_mib, down_mib, pad=4096):
    """A rad-info -v shaped listing: per layer, experts laid out gate_up, down, gate_up, ... with alignment padding."""
    lines, off = [], 1 << 30
    for layer in range(layers):
        for e in range(experts):
            gu, down = int(gu_mib * MIB), int(down_mib * MIB)
            lines.append(f"      blk.{layer}.ffn_gate_up_exps.{e}.weight   i8*bf16[1x128]  1024x2048  {gu_mib:.2f} MiB  @{off}  rtn")
            off += gu
            lines.append(f"      blk.{layer}.ffn_down_exps.{e}.weight   i8*bf16[1x128]  2048x512  {down_mib:.2f} MiB  @{off}  rtn")
            off += down + pad
    lines.insert(0, "      slot 0  +0   blk.0.ffn_gate_up_exps.0.weight   x 1x1 1.00 MiB")
    return "\n".join(lines)


def heat_file(tmp, layers, experts, fn):
    flat = [0] * (ltt.HEAT_LAYERS * experts)
    for layer in range(layers):
        for e in range(experts):
            flat[layer * experts + e] = fn(layer, e)
    p = Path(tmp) / "h.heat"
    p.write_bytes(struct.pack(f"<{len(flat)}I", *flat))
    return p


def manifest(tmp, experts_plane, kv_plane=1000, per_token=10, name="m.json"):
    m = {"spec": {"plan": {"engine_memory": {"expected": {"vram": {"experts": experts_plane, "kv_resolved": kv_plane,
                                                                     "cards": [{}, {}]},
                                                           "kv_one_session": {"bytes": 500}}},
                           "resource_inputs": {"kv_bytes_per_token": per_token}},
                  "processes": {"engine": {"execution": {"kv_cache_dtype": "i8"}}}}}
    p = Path(tmp) / name
    p.write_text(json.dumps(m))
    return p


class TierTableTests(unittest.TestCase):
    def test_stride_includes_padding_and_skips_slot_lines(self):
        per = ltt.parse_experts(listing(2, 3, 2.0, 1.0))
        self.assertEqual(sorted(per), [0, 1])
        self.assertEqual(per[0][0], 3 * MIB + 4096)            # offset stride: gate_up + down + padding
        self.assertEqual(per[0][2], 3 * MIB)                    # the last expert falls back to the printed sizes

    def test_missing_down_tensor_is_an_error(self):
        text = "\n".join(l for l in listing(1, 2, 1.0, 1.0).splitlines() if "ffn_down_exps.1" not in l)
        with self.assertRaises(ltt.TableError):
            ltt.parse_experts(text)

    def test_heat_size_checked(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "bad"
            p.write_bytes(b"\0" * 12)
            with self.assertRaises(ltt.TableError):
                ltt.load_heat(p, 4)

    def test_heat_only_placement_and_full_layers(self):
        with tempfile.TemporaryDirectory() as t:
            layers, experts = 4, 4
            # layer 0 holds all the heat in experts 0 and 1; the others are cold and equal
            heat = heat_file(t, layers, experts, lambda l, e: 100 if (l == 0 and e < 2) else 1)
            rep = ltt.build({"a": "x"}, heat, manifest(t, 6 * (3 * MIB + 4096)), None, {"a": listing(layers, experts, 2.0, 1.0)})
            tier = rep["tiers"]["a"]
            h = tier["heat_only"]
            self.assertEqual(h["local_experts"], 6)              # six experts fit; the two hot ones come first
            self.assertEqual(h["layers"], 4)
            self.assertEqual(h["layers_with_remote"], 3)         # the hot layer is whole after the ties break to its cold experts
            self.assertLess(h["remote_heat_fraction"], 1.0)
            self.assertEqual(tier["layers_fully_local_at_budget"], 1)   # 6 experts hold one 4-expert layer
            self.assertEqual(rep["max_context_tokens"], 100)
            fr = tier["frontier"]
            self.assertEqual([r["pruned_layers"] for r in fr], [0, 1])      # the budget holds one whole layer
            self.assertEqual(fr[0]["remote_heat_fraction"], h["remote_heat_fraction"])
            self.assertEqual(fr[1]["layers_with_remote"], 3)

    def test_frontier_is_priced_per_layer_moved(self):
        with tempfile.TemporaryDirectory() as t:
            heat = heat_file(t, 4, 4, lambda l, e: 100 if (l == 0 and e < 2) else 1)
            budget = 9 * (3 * MIB + 4096)                       # two whole layers and one expert
            rep = ltt.build({"a": "x"}, heat, manifest(t, budget, per_token=1 << 20), None,
                            {"a": listing(4, 4, 2.0, 1.0)}, idle_us=45.0)
            fr = rep["tiers"]["a"]["frontier"]
            self.assertEqual([r["pruned_layers"] for r in fr], [0, 1, 2])
            self.assertEqual(fr[0]["saved_us_per_pass"], 0.0)
            self.assertEqual(fr[0]["context_equiv_tokens"], 0)
            for i in (1, 2):
                self.assertEqual(fr[i]["layers_saved"], fr[0]["layers_with_remote"] - fr[i]["layers_with_remote"])
                self.assertEqual(fr[i]["saved_us_per_pass"], 45.0 * fr[i]["layers_saved"])
                self.assertEqual(fr[i]["step_us_saved"], fr[i]["saved_us_per_pass"] - fr[i - 1]["saved_us_per_pass"])
                self.assertEqual(fr[i]["context_equiv_tokens"], i * 4 * (3 * MIB + 4096) // (1 << 20))   # a layer is four experts
                self.assertAlmostEqual(fr[i]["extra_remote_heat"], fr[i]["remote_heat_fraction"] - fr[0]["remote_heat_fraction"])

    def test_each_tier_uses_its_own_planner_answer(self):
        with tempfile.TemporaryDirectory() as t:
            heat = heat_file(t, 2, 2, lambda l, e: 1 + l)
            listings = {"a": listing(2, 2, 1.0, 1.0), "b": listing(2, 2, 1.0, 1.0)}
            big = manifest(t, 10**9, kv_plane=2000, per_token=20, name="big.json")
            small = manifest(t, 2 * MIB, kv_plane=500, per_token=5, name="small.json")
            rep = ltt.build({"a": "x", "b": "y"}, heat, big, None, listings, tier_manifests={"b": small})
            self.assertEqual(rep["tiers"]["a"]["budget"]["experts_plane_bytes"], 10**9)
            self.assertEqual(rep["tiers"]["b"]["budget"]["experts_plane_bytes"], 2 * MIB)
            self.assertEqual(rep["tiers"]["a"]["max_context_tokens"], 100)
            self.assertEqual(rep["tiers"]["b"]["max_context_tokens"], 100)
            self.assertEqual(rep["tiers"]["a"]["layers_fully_local_at_budget"], 2)
            self.assertLess(rep["tiers"]["b"]["layers_fully_local_at_budget"], 2)
            with self.assertRaises(ltt.TableError):
                ltt.build({"a": "x"}, heat, big, None, {"a": listings["a"]}, tier_manifests={"zz": small})

    def test_tiers_with_different_layers_are_refused(self):
        with tempfile.TemporaryDirectory() as t:
            heat = heat_file(t, 2, 2, lambda l, e: 1)
            with self.assertRaises(ltt.TableError):
                ltt.build({"a": "x", "b": "y"}, heat, manifest(t, 10**9), None,
                          {"a": listing(2, 2, 1.0, 1.0), "b": listing(3, 2, 1.0, 1.0)})


if __name__ == "__main__":
    unittest.main()
