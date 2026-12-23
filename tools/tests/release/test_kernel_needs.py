"""KSR09 declaration coverage without opening containers or GPU devices."""
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from bigcherry.core.paths import REPO_ROOT
from bigcherry.engine_adapters.radiance_kernel_reach import (
    Band, declaration_digest, device_bands, encoding_counts, helper_needs, helper_operations, inspect_dense_iqr, layouts,
    dense_iqr_form, trace_symbols,
)

CONFIGS = REPO_ROOT / "engines/radiance/configs"


class KernelNeedsTests(unittest.TestCase):
    def test_all_ranks_and_candidates(self):
        inputs = layouts(CONFIGS)
        self.assertEqual({x.path for x in inputs}, set(CONFIGS.rglob("*.yaml")))
        self.assertEqual({x.source for x in inputs}, {"shipped", "candidate"})
        for layout in inputs:
            with self.subTest(path=layout.path):
                ranks = [i for card in set(layout.ranks) for i in layout.ranks_for(card)]
                self.assertCountEqual(ranks, range(len(layout.ranks)))

    def test_rank_order_helpers_and_digest(self):
        data = {
            "models": {"a": {"model": "a.rad", "tp": 3}},
            "server": {"kernels": "a,b"},
            "x-bigcherry": {
                "ranks": [{"arch": "a", "count": 2}, {"arch": "b", "count": 1}],
                "helpers": [{"arch": "a", "count": "all"}],
            },
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "a.yaml"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            original = layouts(root)
            self.assertEqual(original[0].ranks_for("a"), (0, 1))
            self.assertEqual(original[0].ranks_for("b"), (2,))
            self.assertEqual(original[0].helpers_for("a"), ({"arch": "a", "count": "all"},))
            self.assertFalse(original[0].helpers_for("b"))
            digest = declaration_digest(original)
            data["server"]["port"] = 8080
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            self.assertEqual(declaration_digest(layouts(root, [path])), digest)
            data["server"]["kernels"] = "b,a"
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            self.assertNotEqual(declaration_digest(layouts(root)), digest)
            data["models"]["a"]["tp"] = 2
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "rank count"):
                layouts(root)


class DeclarationTests(unittest.TestCase):
    def test_mixed_experts_use_complete_counts(self):
        report = """weight directory (3 entries, grouped by layer and movement unit)
  model  1 tensor(s)  4 KiB   unit: one tensor
      w  table  128x128
          plane codes u4
  layer 0  2 expert(s) x 1 slot(s)  2 KiB   unit: one expert
      slot 0  +0  weight  table  128x128
  by encoding
      table 2 2 KiB
      trellis 1 1 KiB
  by what made it
"""
        self.assertEqual(encoding_counts(report), {
            "dense": {"table": 1}, "experts": {"table": 1, "trellis": 1}})
        for broken in ("table 2", "2 expert(s)", "by what made it", "1 tensor(s)"):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                encoding_counts(report.replace(broken, ""))

    def test_device_cuts_and_missing_bands(self):
        lines = """==== declared graph: example [op]  rank 1/2  max_tok 64
gemm  N=512
    M <=  8  ->  (nothing)
    M <= 32  ->  small(lib, prio 1)
    M <= 64  ->  large  (lib, prio 2)
    host domain:
    M <= 64  ->  ref  (libref, prio 0)
---- weights:
""".splitlines()
        self.assertEqual(device_bands(lines, 1, 2), [
            Band("gemm", "N=512", "M", 9, 32, "lib", "small"),
            Band("gemm", "N=512", "M", 33, 64, "lib", "large")])
        with self.assertRaisesRegex(ValueError, "rank"):
            device_bands(lines, 0, 2)
        with self.assertRaisesRegex(ValueError, "truncated"):
            device_bands(lines[:-1], 1, 2)


class HelperNeedsTests(unittest.TestCase):
    def test_worker_inventory_is_independent_of_main_ranks(self):
        from bigcherry.engine_adapters.radiance_layout import load_archs

        inputs = layouts(CONFIGS)
        cards = load_archs()
        inventory = {x.model["model"]: {"dense": {"main": 1}, "experts": {"worker": 1}}
                     for x in inputs}
        workers = helper_needs(inputs, inventory)
        expected = {h["arch"] for x in inputs for h in x.topology.get("helpers", [])}
        self.assertEqual(set(workers), expected)
        self.assertTrue(expected - {rank for x in inputs for rank in x.ranks})
        for card, group in workers.items():
            self.assertTrue(group["retain_worker_kernels"])
            self.assertEqual(group["plugins"], list(cards[card].plugins))
            self.assertEqual(group["formats"], [{"from": source, "experts": ["worker"]}
                                                 for source in sorted({x.source for x in inputs
                                                                       if x.helpers_for(card)})])

    def test_dense_iqr_rows_are_not_worker_lookups(self):
        components = CONFIGS.parent / "components"
        worker = (components / "moe-remote/moe_remote_gpu.h").read_text(encoding="utf-8")
        rows = (components / "kernel-shared/iqr/iqr_rows.cpp").read_text(encoding="utf-8")
        operations = set(helper_operations(worker))
        self.assertTrue({"moe_gemm_q", "moe_gemm_ggml", "had_quant_act_fp8",
                         "had_quant_act_i8g", "gated_had_quant_fp8"} <= operations)
        dense = set(re.findall(r'\{\s*"bc_gemm_iqr_[^"]+",\s*"([^"]+)"', rows))
        self.assertEqual(dense, {"gemm_nt_q", "gemm_nt_q_gated"})
        self.assertFalse(operations & dense)


class DenseFormatTests(unittest.TestCase):
    table = "affine:codes=u4[1x1],scale=bf16[1x128],table=i8{1x16}/fwht128"
    trellis = ("trellis:codes=u5[1x1],scale=f32[1x*],trellis=i8{65536x1},"
               "trellis.mad=u32{2x1},scale.col=f32[*x128]/fwht128")
    small = "iqr_gemv_kernelIN11r4d_iqr_dev5FormTILj3ELj4ELj0ELj0ELj0ELj0EEE"
    wide = "iqr_m64_kernelIN11r4d_iqr_dev5FormTILj6ELj5ELj0ELj16ELj0ELj3EEE"

    def test_preserve_untraced_variants_and_exclude_worker_symbols(self):
        built = [self.small, self.small, self.small + "chain", self.wide, "lane_moe_rows_w4_gemv"]
        results = inspect_dense_iqr(built, [self.small], [self.table, self.trellis])
        self.assertEqual(results["built"], 3)
        self.assertEqual(results["outside"], 0)
        self.assertEqual(inspect_dense_iqr(built, [self.small], [self.table])["outside"], 1)

    def test_incomplete_evidence(self):
        for hits, formats in [(["missing"], [self.table]), ([self.wide], [self.table]),
                              ([], [self.table, "unknown:codes=u4"]),
                              ([], [self.table.replace("1x16", "1x32")])]:
            with self.subTest(hits=hits, formats=formats), self.assertRaises(ValueError):
                inspect_dense_iqr([self.small, self.wide], hits, formats)


class InventoryTests(unittest.TestCase):
    def test_committed_inventory(self):
        document = json.loads((CONFIGS.parent / "reference/kernel_needs.json").read_text())
        inputs = layouts(CONFIGS)
        self.assertEqual(document["declarations"], declaration_digest(inputs),
                         "regenerate the inventory with kernel-reach collect")
        for layout in inputs:
            for card in layout.ranks:
                groups = document["engines"][card]
                self.assertTrue(any(any(row["from"] == layout.source for row in rows)
                                    for rows in groups.values()))
        for libraries in document["engines"].values():
            for groups in libraries.values():
                for group in groups:
                    expected = {form for enc in group["dense"] if (form := dense_iqr_form(enc))}
                    self.assertEqual(group["dense_iqr"], [list(form) for form in sorted(expected)])

    def test_trace_evidence_is_per_library(self):
        with TemporaryDirectory() as directory:
            trace = Path(directory) / "hits.tsv"
            trace.write_text("first.so\tfoo\t1\nsecond.so\tbar\t2\n")
            self.assertEqual(trace_symbols([trace], "first.so"), {"foo"})
            with self.assertRaisesRegex(ValueError, "no trace evidence"):
                trace_symbols([trace], "other.so")
            trace.write_text("first.so\tfoo\tbad\n")
            with self.assertRaisesRegex(ValueError, "invalid recorder"):
                trace_symbols([trace], "first.so")
