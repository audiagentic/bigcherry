"""KSR11 step 3: the test home of an experimental library and the row check, without a build or a card."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import yaml

from bigcherry.engine_adapters.radiance_experimental import (
    ExperimentError, compare, engine_cards, listing_command, prepare, read_graph, read_graphs, require_selected, write_configs,
)


def listing(gemm="slow_gemm   (lib, prio 1)", norm="norm  (lib, prio 1)", form="as declared", extra=""):
    return f"""==== declared graph: toy [toy]  rank 0/1  max_tok 64  max_seqs 4

gemm  N=512
    M <=  8  ->  (nothing)
    M <= 64  ->  {gemm}
    host domain:
    M <= 64  ->  ref_gemm  (libref, prio 0)
      matched  slow_gemm: -> anything
      weights  blk.0.weight

norm  n=512
    M <= 64  ->  {norm}
      weights  blk.0.norm
{extra}
---- weights: 2, 1 KiB held by rank 0 of 1
  name                  bytes  align  access     layer  expert  first  last  layout           tier  site
  blk.0.weight       1.00 MiB     16  per-token      0      -1      1     1  {form}
  blk.0.norm            512 B   4096  per-token      0      -1      2     2  as declared

"""


def run(after, rows=("new_gemm",), new_operations=(), before=None):
    return compare(read_graph(before or listing()), read_graph(after), "libr3d-exp.so", rows, new_operations)


class RowCheckTests(unittest.TestCase):
    CANDIDATE = "new_gemm (libr3d-exp, prio 1)"

    def test_the_named_row_is_accepted_with_its_stored_form(self):
        changes = run(listing(gemm=self.CANDIDATE, form="exp.w4"))
        self.assertEqual(changes, [
            "gemm  N=512  M 9..64  slow_gemm (lib) -> new_gemm (libr3d-exp)",
            "stored    blk.0.weight  as declared -> exp.w4"])

    def test_nothing_changed_is_empty(self):
        self.assertEqual(run(listing()), [])

    def test_a_second_experimental_row_is_refused(self):
        with self.assertRaisesRegex(ExperimentError, "another row"):
            run(listing(gemm=self.CANDIDATE, norm="other_norm (libr3d-exp, prio 1)"))

    def test_a_stored_form_of_another_op_is_refused(self):
        with self.assertRaisesRegex(ExperimentError, "stored form"):
            run(listing(form="exp.w4"))

    def test_other_operations_are_refused_unless_declared_new(self):
        after = listing(extra="\nfused  n=512\n    M <= 64  ->  new_gemm (libr3d-exp, prio 1)\n")
        with self.assertRaisesRegex(ExperimentError, "operations"):
            run(after)
        self.assertEqual(run(after, new_operations=["fused"]), ["added     fused  n=512"])

    def test_a_named_row_no_rank_selects_is_refused(self):
        graphs = [read_graph(listing(gemm=self.CANDIDATE))]
        require_selected(graphs, "libr3d-exp", ["new_gemm"])
        with self.assertRaisesRegex(ExperimentError, "no rank selects never_runs"):
            require_selected(graphs, "libr3d-exp", ["new_gemm", "never_runs"])

    def test_a_changed_weight_needs_its_own_named_row(self):
        # norm reads the moved weight as well as a second one that changed form, and runs no named row.
        both = listing().replace("weights  blk.0.norm", "weights  blk.0.weight, blk.0.norm")
        after = (both.replace("slow_gemm   (lib, prio 1)", self.CANDIDATE)
                 .replace("2     2  as declared", "2     2  other.form"))
        with self.assertRaisesRegex(ExperimentError, "stored form of blk.0.norm"):
            run(after, before=both)

    def test_a_changed_weight_no_op_reads_is_refused(self):
        spare = "  blk.0.spare            512 B   4096  per-token      0      -1      3      3  {}\n"
        before = listing().rstrip() + "\n" + spare.format("as declared")
        after = listing(gemm=self.CANDIDATE).rstrip() + "\n" + spare.format("other.form")
        with self.assertRaisesRegex(ExperimentError, "stored form of blk.0.spare"):
            run(after, before=before)

    def test_a_changed_host_row_is_refused(self):
        after = listing(gemm=self.CANDIDATE).replace("ref_gemm  (libref, prio 0)", "avx_gemm  (libavx, prio 5)")
        with self.assertRaisesRegex(ExperimentError, "host rows"):
            run(after)

    def test_an_unlabelled_host_table_is_not_a_device_change(self):
        only_host = listing().replace("    M <=  8  ->  (nothing)\n    M <= 64  ->  slow_gemm   (lib, prio 1)\n    host domain:\n", "")
        self.assertEqual(run(listing(gemm=self.CANDIDATE), before=only_host),
                         ["gemm  N=512  M 9..64  (nothing) -> new_gemm (libr3d-exp)"])

    def test_a_before_listing_that_has_the_library_is_refused(self):
        graph = read_graph(listing(gemm=self.CANDIDATE))
        with self.assertRaisesRegex(ExperimentError, "already selects"):
            compare(graph, graph, "libr3d-exp", ["new_gemm"])

    def test_a_truncated_listing_is_refused(self):
        with self.assertRaisesRegex(ExperimentError, "truncated"):
            read_graph(listing().split("---- weights")[0])


class ReadGraphsTests(unittest.TestCase):
    def test_one_output_splits_into_its_ranks(self):
        second = listing().replace("rank 0/1", "rank 1/2")
        graphs = read_graphs("log line\n" + listing().replace("rank 0/1", "rank 0/2") + "\n---- buffers: 1\n" + second)
        self.assertEqual([(g.rank, g.world, len(g.instances)) for g in graphs], [(0, 2, 2), (1, 2, 2)])


class TestHomeTests(unittest.TestCase):
    def build(self, root: Path) -> Path:
        build = root / "build"
        for name, text in {
            "bin/radiance": "engine", "radiance_home/bin/bc-serve": "serve",
            "radiance_home/kernels/libr2d.so": "shipped", "experimental_home/kernels/libr2d-exp.so": "candidate",
            "radiance_home/data/archs.yaml": "schema: 1\narch:\n  gfx1030:\n    plugins: [libr2d.so]\n",
        }.items():
            path = build / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return build

    def test_one_home_copies_the_executables_and_links_the_rest(self):
        with TemporaryDirectory() as tmp:
            build = self.build(Path(tmp))
            home = prepare(build, "libr2d-exp", Path(tmp) / "home")["both"]
            for copied in ("bin/radiance", "radiance_home/bin/bc-serve"):
                self.assertFalse((home / copied).is_symlink())
                self.assertTrue((home / copied).is_file())
            self.assertTrue((home / "radiance_home/kernels/libr2d.so").is_symlink())
            self.assertEqual((home / "radiance_home/kernels/libr2d-exp.so").read_text(), "candidate")
            self.assertFalse((build / "radiance_home/kernels/libr2d-exp.so").exists())

    def test_a_helper_card_gets_one_list_per_arm_and_the_build_is_not_written(self):
        with TemporaryDirectory() as tmp:
            build = self.build(Path(tmp))
            original = (build / "radiance_home/data/archs.yaml").read_text()
            homes = prepare(build, "libr2d-exp.so", Path(tmp) / "home", "gfx1030")
            plugins = {arm: yaml.safe_load((home / "radiance_home/data/archs.yaml").read_text())["arch"]["gfx1030"]["plugins"]
                       for arm, home in homes.items()}
            self.assertEqual(plugins, {"before": ["libr2d.so"], "after": ["libr2d-exp.so", "libr2d.so"]})
            self.assertEqual((build / "radiance_home/data/archs.yaml").read_text(), original)

    def test_the_configs_are_the_layout_with_debug_graph_and_differ_in_the_kernel_list(self):
        with TemporaryDirectory() as tmp:
            layout = Path(tmp) / "layout.yaml"
            layout.write_text("server: {kernels: 'libr3d,libref'}\nmodels: {a: {model: m/a.rad, tp: 3, kv-cache-dtype: bf16_i8}}\n"
                              "x-bigcherry: {schema: 1, tuning: {tune-pin: 'all_reduce:nblocks=4,ts_once=1'}}\n")
            cards = ["0000:03:00.0", "0000:06:00.0", "0000:09:00.0"]
            configs, environment = write_configs(layout, "libr3d-exp.so", Path(tmp) / "models", Path(tmp) / "out", cards)
            self.assertEqual(environment, {"RADIANCE_TUNE": "all_reduce:nblocks=4,ts_once=1"})
            self.assertIn("RADIANCE_TUNE=all_reduce:nblocks=4,ts_once=1 ",
                          listing_command(Path("/h"), configs["before"], Path("/h/before.txt"), environment))
            before, after = (yaml.safe_load(configs[arm].read_text()) for arm in ("before", "after"))
            self.assertEqual((before["server"]["kernels"], after["server"]["kernels"]),
                             ("libr3d,libref", "libr3d-exp,libr3d,libref"))
            self.assertEqual(before["models"], after["models"])
            self.assertEqual(before["models"]["a"], {"model": str(Path(tmp).resolve() / "models/m/a.rad"), "tp": 3,
                                                     "kv-cache-dtype": "bf16_i8", "debug-graph": True,
                                                     "rank-devices": ",".join(cards)})

    def test_cards_come_from_explain_and_helpers_are_refused(self):
        layout = {"engine_cards": ["0000:03:00.0", "0000:06:00.0"], "helper_cards": []}
        with mock.patch("bigcherry.engine_adapters.radiance_inventory._run", lambda *a: {"values": {"layout": layout}}):
            self.assertEqual(engine_cards(Path("/b"), Path("/l/x.yaml"), Path("/m")), layout["engine_cards"])
            layout["helper_cards"] = ["0000:0c:00.0"]
            with self.assertRaisesRegex(ExperimentError, "helper cards"):
                engine_cards(Path("/b"), Path("/l/x.yaml"), Path("/m"))

    def test_refusals(self):
        with TemporaryDirectory() as tmp:
            build = self.build(Path(tmp))
            with self.assertRaisesRegex(ExperimentError, "outside"):
                prepare(build, "libr2d-exp", build / "home")
            with self.assertRaisesRegex(ExperimentError, "has no"):
                prepare(build, "libr3d-exp", Path(tmp) / "home")
            with self.assertRaisesRegex(ExperimentError, "not empty"):
                prepare(build, "libr2d-exp", build.parent)


if __name__ == "__main__":
    unittest.main()
