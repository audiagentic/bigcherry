"""Card-free H04 tests: the v3 capture decoder, the typed manifest and the checks.

Acceptance (harness ladder design, slice H04): miniature capture, malformed
lengths/overflow, invalid offsets, zero-expert and deterministic digest tests.
The miniature captures are written here in the exact v3 layout the worker writes
(engines/radiance/components/moe-remote/worker_harness.h:17-40); no card, no
model, no production capture leaves the test's temp dir.

Post-review additions (r14 items 5 and 6): the export boundary refuses a
semantically invalid capture (decode-level, not just validator-level); the
activation contract (forbidden E4M3 NaN codes, finite positive f32 scales) is
checked and pinned against independent scalar bit patterns; the manifest is a
strict typed schema (exact keys, digests, canonical sections/offsets, portable
identifiers, status consistent with the provenance) with a CLI metadata input.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
from io import StringIO
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "lab" / "radiance"))
import kbench_route_fixture as krf  # noqa: E402


# ---------------------------------------------------------------- miniature capture writer
def default_routes():
    # token 1 is unrouted; experts 0 and 5 repeat; every (token, slot) is distinct
    return [(0, 0, 0x3C00, 0), (0, 3, 0x3D00, 1), (2, 0, 0x3B80, 0),
            (2, 5, 0x3E00, 1), (3, 5, 0x3A83, 0)]


def default_slots():
    return [0, 1, 2, -1, 4, 5, 6, 7]


def make_capture(path, *, layer=0, rows=4, route_count=None, hidden=128, experts=8,
                 top_k=2, act_group=128, magic=krf.CAPTURE_MAGIC, version=krf.CAPTURE_VERSION,
                 slots=None, routes=None, actq=None, acts=None, truncate=0, extra=b""):
    routes = default_routes() if routes is None else routes
    if route_count is None:
        route_count = len(routes)
    slots = default_slots() if slots is None else slots
    # The default codes walk 0..125: legal finite E4M3 encodings only -- the
    # worker's encoder (moe_lane_quant.h) cannot emit 0x7f/0xff (NaN), so a
    # faithful miniature capture must not either.
    actq = bytes((i * 7 + 3) % 126 for i in range(rows * hidden)) if actq is None else actq
    n_scales = rows * (hidden // act_group) if act_group else 0
    acts = struct.pack(f"<{n_scales}f", *([0.25] * n_scales)) if acts is None else acts
    out = struct.pack(krf.HEADER_FORMAT, magic, version, layer, rows, route_count,
                      hidden, experts, top_k, act_group)
    out += struct.pack(f"<{len(slots)}i", *slots)
    for r in routes:
        out += struct.pack(krf.ROUTE_FORMAT, *r)
    out += actq + acts
    if truncate:
        out = out[:-truncate]
    out += extra
    Path(path).write_bytes(out)
    return out


class RouteFixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, name="cap.bin", **kw):
        path = self.dir / name
        make_capture(path, **kw)
        return path

    def decode(self, path):
        return krf.decode_capture(path)

    def refused(self, path, why):
        with self.assertRaisesRegex(krf.CaptureError, why):
            self.decode(path)

    # -- miniature capture: round trip, manifest, checks
    def test_minature_roundtrip(self):
        path = self.write()
        c = self.decode(path)
        self.assertEqual((c.magic, c.version, c.layer, c.rows, c.route_count),
                         (krf.CAPTURE_MAGIC, 3, 0, 4, 5))
        self.assertEqual((c.hidden, c.experts, c.top_k, c.act_group), (128, 8, 2, 128))
        self.assertEqual(c.slots, default_slots())
        self.assertEqual(c.routes, default_routes())
        self.assertEqual(c.actq, bytes((i * 7 + 3) % 126 for i in range(512)))
        self.assertEqual(c.acts, struct.pack("<4f", 0.25, 0.25, 0.25, 0.25))
        self.assertEqual(krf.validate_capture(c), [])

    def test_route_pattern_keeps_order_runs_tails_and_zero_tokens(self):
        c = self.decode(self.write())
        self.assertEqual(krf.route_pattern(c), {
            "per_expert": [2, 0, 0, 1, 0, 2, 0, 0],
            "experts_routed": 3,
            "max_run": 2,
            "tokens_routed": 3,
            "tokens_unrouted": 1,
            "zero_routes": False})

    def test_manifest_binds_by_digest_and_carries_no_path(self):
        path = self.write()
        c = self.decode(path)
        m = krf.build_manifest(c, hashlib.sha256(path.read_bytes()).hexdigest(),
                               model_pin="test-pin", container_sha256="c" * 64,
                               rank_role="engine 0")
        self.assertEqual(krf.validate_manifest(m, c), [])
        text = str(m)
        self.assertNotIn(str(self.dir), text)
        self.assertNotIn("cap.bin", text)
        self.assertEqual(m["provenance"]["capture_source_sha256"],
                         hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(m["capture"]["content_sha256"], krf.capture_digest(c))
        self.assertEqual(m["capture"]["fixture_id"], krf.fixture_id(c))
        self.assertEqual(m["origin"], "v3 capture")

    # -- deterministic digest: a content hash, nothing more
    def test_digest_is_deterministic_and_content_bound(self):
        a = self.decode(self.write("a.bin"))
        b = self.decode(self.write("b.bin"))
        self.assertEqual(krf.capture_digest(a), krf.capture_digest(b))
        self.assertEqual(krf.fixture_id(a), krf.fixture_id(b))
        self.assertEqual(krf.capture_digest(a), hashlib.sha256(self.dir.joinpath("a.bin").read_bytes()).hexdigest())

    def test_plane_change_moves_only_the_content_digest(self):
        base = self.decode(self.write("base.bin"))
        actq = bytearray(base.actq)
        actq[10] ^= 1
        changed = self.decode(self.write("p.bin", actq=bytes(actq)))
        self.assertNotEqual(krf.capture_digest(base), krf.capture_digest(changed))
        self.assertEqual(krf.fixture_id(base), krf.fixture_id(changed))

    def test_route_change_moves_the_fixture_id(self):
        base = self.decode(self.write("base.bin"))
        routes = default_routes()
        routes[0] = (0, 1, 0x3C00, 0)   # expert 0 -> 1 on the first route
        changed = self.decode(self.write("r.bin", routes=routes))
        self.assertNotEqual(krf.fixture_id(base), krf.fixture_id(changed))
        self.assertNotEqual(krf.capture_digest(base), krf.capture_digest(changed))

    def test_slot_change_moves_the_fixture_id(self):
        base = self.decode(self.write("base.bin"))
        slots = default_slots()
        slots[2] = 9
        changed = self.decode(self.write("s.bin", slots=slots))
        self.assertNotEqual(krf.fixture_id(base), krf.fixture_id(changed))

    # -- zero-expert and the zero-routes capture
    def test_zero_routes_capture(self):
        c = self.decode(self.write("z.bin", routes=[]))
        self.assertEqual(c.route_count, 0)
        self.assertEqual(krf.validate_capture(c), [])
        self.assertTrue(krf.route_pattern(c)["zero_routes"])
        self.assertEqual(krf.route_pattern(c)["per_expert"], [0] * 8)
        m = krf.build_manifest(c, hashlib.sha256(self.dir.joinpath("z.bin").read_bytes()).hexdigest())
        self.assertEqual(krf.validate_manifest(m, c), [])

    def test_zero_experts_is_refused(self):
        self.refused(self.write("e0.bin", experts=0, slots=[], routes=[]), "experts")

    # -- malformed lengths: the header bounds, load_replay's, each named
    def test_header_bound_refusals(self):
        cases = [
            (dict(magic=krf.CAPTURE_MAGIC ^ 1), "bad magic"),
            (dict(version=2), "unsupported capture version"),
            (dict(version=4), "unsupported capture version"),
            (dict(hidden=0), "hidden"),
            (dict(hidden=16385), "hidden"),
            (dict(experts=4097), "experts"),
            (dict(top_k=0), "top_k"),
            (dict(top_k=17), "top_k"),
            (dict(act_group=3), "act_group"),
            (dict(act_group=0), "act_group"),
            (dict(layer=128), "layer"),
            (dict(rows=0), "rows"),
            (dict(rows=4097), "rows"),
            (dict(route_count=10 ** 9, routes=[]), "route_count"),
        ]
        for i, (kw, why) in enumerate(cases):
            with self.subTest(**kw):
                self.refused(self.write(f"h{i}.bin", **kw), why)

    def test_truncated_header(self):
        path = self.dir / "th.bin"
        path.write_bytes(struct.pack(krf.HEADER_FORMAT, *([0] * 9))[:20])
        self.refused(path, "truncated: header")

    def test_truncated_sections_name_the_missing_one(self):
        # The miniature layout: header 36, slots 32 (to 68), routes 60 (to 128),
        # actq 512 (to 640), acts 16 (to 656). The decoder names the FIRST section
        # that does not fit.
        full = make_capture(self.dir / "t0.bin")
        self.assertEqual(len(full), 656)
        for name, cut in (("acts", 1), ("actq", 20), ("routes", 656 - 127), ("slots", 656 - 60)):
            with self.subTest(name=name):
                path = self.dir / f"t-{name}.bin"
                path.write_bytes(full[:-cut])
                self.refused(path, f"truncated: the {name} section")

    def test_trailing_bytes_are_refused(self):
        self.refused(self.write("tr.bin", extra=b"\x00"), "trailing")

    def test_max_allocation_caps_before_the_planes_are_read(self):
        # A header at the bounds is legal; its planes are not, within the cap.
        path = self.write("big.bin", rows=4096, hidden=16384, routes=[],
                          slots=[-1] * 8, actq=b"", acts=b"")
        with self.assertRaisesRegex(krf.CaptureError, "maximum allocation"):
            krf.decode_capture(path, max_bytes=1 << 20)
        # And the derived ceiling admits the largest representable capture.
        self.assertGreaterEqual(krf.max_capture_bytes(), 36 + 4 * 4096
                                + 12 * 4096 * 16 + 4096 * 16384 + 4 * 4096 * 16384)

    def test_oversized_file_is_refused_unread(self):
        # The size cap applies to the file before any read: an oversized file
        # is refused even when its header (if read) would pass the bounds.
        path = self.dir / "huge.bin"
        path.write_bytes(b"\0" * (1 << 21))
        with self.assertRaisesRegex(krf.CaptureError, "above the"):
            krf.decode_capture(path, max_bytes=1 << 20)

    # -- invalid offsets and route content: decoded structurally, refused semantically
    def check_problems(self, kw, want):
        c = self.decode(self.write("bad.bin", **kw))
        problems = krf.validate_capture(c)
        for fragment in want:
            self.assertTrue(any(fragment in p for p in problems),
                            f"no problem naming {fragment!r} in {problems}")

    def test_invalid_offsets(self):
        self.check_problems(dict(routes=[(4, 0, 0x3C00, 0)]), ["token"])
        self.check_problems(dict(routes=[(-1, 0, 0x3C00, 0)]), ["token"])
        self.check_problems(dict(routes=[(0, 8, 0x3C00, 0)]), ["expert"])
        self.check_problems(dict(routes=[(0, -1, 0x3C00, 0)]), ["expert"])
        self.check_problems(dict(routes=[(0, 0, 0x3C00, 2)]), ["slot"])
        self.check_problems(dict(routes=[(0, 0, 0x3C00, 0), (0, 3, 0x3D00, 0)]),
                            ["duplicate"])
        self.check_problems(dict(routes=[(0, 0, 0x7FC0, 0)]), ["non-finite"])
        self.check_problems(dict(routes=[(0, 0, 0xFFC0, 0)]), ["non-finite"])
        slots = default_slots()
        slots[0] = -2
        self.check_problems(dict(slots=slots), ["below -1"])
        routes = default_routes() + [(0, 0, 0x3C00, 1)]   # 6 routes, one repeat
        self.check_problems(dict(routes=routes, route_count=6), ["duplicate"])
        # more routes than the token x slot grid allows
        grid = [(t, (t * 3 + s) % 8, 0x3C00, s) for t in range(4) for s in range(2)]
        grid += [(3, 7, 0x3C00, 1)]
        self.check_problems(dict(routes=grid), ["exceeds rows 4 * top_k 2"])

    # -- the CLI, direct invocation
    def cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = krf.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_cli_decode_check_digest(self):
        path = self.write()
        code, text, _ = self.cli("decode", str(path))
        self.assertEqual(code, 0)
        self.assertIn('"schema": 1', text)
        code, text, _ = self.cli("check", str(path))
        self.assertEqual(code, 0)
        self.assertEqual(text, "")
        code, text, _ = self.cli("digest", str(path))
        self.assertEqual(code, 0)
        self.assertIn("content_sha256", text)
        self.assertIn("fixture_id", text)

    def test_cli_refusals_exit_nonzero(self):
        bad = self.write("bad-cli.bin", routes=[(9, 0, 0x3C00, 0)])
        code, text, _ = self.cli("check", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("token", text)
        corrupt = self.write("corrupt-cli.bin", magic=1)
        code, _, err = self.cli("check", str(corrupt))
        self.assertEqual(code, 2)
        self.assertIn("bad magic", err)

    # -- item 5: bf16 fineness, the activation contract, the export boundary
    def test_bf16_finite_rejects_infinities_and_nans(self):
        self.assertTrue(krf._bf16_finite(0x0000))
        self.assertTrue(krf._bf16_finite(0x7F7F))    # largest positive finite
        self.assertTrue(krf._bf16_finite(0xFF7F))    # largest negative finite
        self.assertFalse(krf._bf16_finite(0x7F80))   # +infinity
        self.assertFalse(krf._bf16_finite(0xFF80))   # -infinity
        self.assertFalse(krf._bf16_finite(0x7FC0))   # +quiet NaN
        self.assertFalse(krf._bf16_finite(0x7F81))   # +NaN, smallest
        self.assertFalse(krf._bf16_finite(0xFFC0))   # -quiet NaN
        self.assertFalse(krf._bf16_finite(0xFFFF))   # -NaN, largest

    def test_infinity_weights_are_nonfinite(self):
        self.check_problems(dict(routes=[(0, 0, 0x7F80, 0)]),
                            ["non-finite bf16 weight 0x7f80"])
        self.check_problems(dict(routes=[(0, 0, 0xFF80, 0)]),
                            ["non-finite bf16 weight 0xff80"])

    def test_forbidden_e4m3_codes_are_refused(self):
        actq = bytearray((i * 7 + 3) % 126 for i in range(512))
        actq[3] = 0x7F
        c = self.decode(self.write("e1.bin", actq=bytes(actq)))
        self.assertIn("activation code 3: forbidden E4M3 NaN 0x7f",
                      krf.validate_capture(c))
        actq[5] = 0xFF
        c = self.decode(self.write("e2.bin", actq=bytes(actq)))
        problems = krf.validate_capture(c)
        self.assertIn("activation code 3: forbidden E4M3 NaN 0x7f", problems)
        self.assertIn("activation code 5: forbidden E4M3 NaN 0xff", problems)

    def test_all_legal_e4m3_codes_pass(self):
        # Every packed E4M3 code except the forbidden NaNs is a legal finite
        # encoding: subnormals, zero, +-448 saturation and the rest.
        codes = bytes(v for v in range(256) if v not in (0x7F, 0xFF))
        c = self.decode(self.write("sweep.bin", rows=2, routes=[], actq=codes + b"\x00\x00"))
        self.assertEqual(krf.validate_capture(c), [])

    def test_plane_problems_are_capped_and_counted(self):
        actq = bytes([0x7F] * 20 + [(i * 7 + 3) % 126 for i in range(492)])
        c = self.decode(self.write("cap.bin", actq=actq))
        problems = krf.validate_capture(c)
        self.assertEqual(sum(1 for p in problems if p.startswith("activation code")),
                         krf.MAX_PLANE_PROBLEMS)
        self.assertIn("activation: 20 forbidden E4M3 codes in total, "
                      f"{krf.MAX_PLANE_PROBLEMS} listed", problems)

    def test_nonfinite_and_nonpositive_scales_are_refused(self):
        cases = [
            ((float("inf"), 0.25, 0.25, 0.25), "scale 0: non-finite f32 0x7f800000"),
            ((float("-inf"), 0.25, 0.25, 0.25), "scale 0: non-finite f32 0xff800000"),
            ((float("nan"), 0.25, 0.25, 0.25), "scale 0: non-finite f32 0x7fc00000"),
            ((0.0, 0.25, 0.25, 0.25), "scale 0: non-positive 0.0"),
            ((0.25, -0.0, 0.25, 0.25), "scale 1: non-positive -0.0"),
            ((0.25, -1.0, 0.25, 0.25), "scale 1: non-positive -1.0"),
        ]
        for vals, want in cases:
            with self.subTest(want=want):
                c = self.decode(self.write("sc.bin", acts=struct.pack("<4f", *vals)))
                problems = krf.validate_capture(c)
                self.assertTrue(any(want in p for p in problems), problems)

    def test_finite_positive_scales_pass(self):
        # The encoder's scale range is (0, finite): the wave absmax can exceed
        # 448 before the clamp, so 2.23 and the largest finite are legal.
        c = self.decode(self.write("ok-scale.bin",
                                   acts=struct.pack("<4f", 0.25, 1.0, 2.23, 3.4e38)))
        self.assertEqual(krf.validate_capture(c), [])

    def test_decode_cli_refuses_invalid_token(self):
        # The audit case: a route token 999 in a rows=4 capture must not emit a
        # manifest, and the refusal must be named.
        bad = self.write("tok.bin", routes=[(999, 0, 0x3C00, 0)])
        code, out, err = self.cli("decode", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("token 999", err)
        self.assertIn("semantic problem", err)
        self.assertNotIn('"schema"', out)

    def test_decode_cli_refuses_invalid_expert_without_throwing(self):
        # An out-of-range expert used to index route_pattern wrongly (or
        # throw); the export boundary names it and refuses instead.
        bad = self.write("exp.bin", routes=[(0, 8, 0x3C00, 0)])
        code, out, err = self.cli("decode", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("expert 8", err)
        self.assertNotIn("Traceback", err)
        self.assertNotIn('"schema"', out)
        bad = self.write("expn.bin", routes=[(0, -1, 0x3C00, 0)])
        code, out, err = self.cli("decode", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("expert -1", err)
        self.assertNotIn('"schema"', out)

    def test_decode_cli_refuses_duplicate_slot_and_nonfinite_weight(self):
        bad = self.write("dup.bin", routes=[(0, 0, 0x3C00, 0), (0, 3, 0x3D00, 0)])
        code, out, err = self.cli("decode", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("duplicate", err)
        self.assertNotIn('"schema"', out)
        bad = self.write("infw.bin", routes=[(0, 0, 0xFF80, 0)])
        code, out, err = self.cli("decode", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("non-finite bf16 weight 0xff80", err)
        self.assertNotIn('"schema"', out)

    def test_decode_cli_refuses_contract_violating_planes(self):
        actq = bytearray((i * 7 + 3) % 126 for i in range(512))
        actq[3] = 0x7F
        bad = self.write("e4m3-cli.bin", actq=bytes(actq))
        code, out, err = self.cli("decode", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("forbidden E4M3 NaN 0x7f", err)
        self.assertNotIn('"schema"', out)
        bad = self.write("scale-cli.bin",
                         acts=struct.pack("<4f", float("inf"), 0.25, 0.25, 0.25))
        code, out, err = self.cli("decode", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("non-finite f32", err)
        self.assertNotIn('"schema"', out)

    def test_check_stays_the_diagnostic_decoder(self):
        # `check` reports the raw-byte semantic problems on stdout (exit 1);
        # the export boundary `decode` is what refuses.
        bad = self.write("diag.bin", routes=[(9, 0, 0x3C00, 0)])
        code, out, err = self.cli("check", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("token 9", out)
        self.assertEqual(err, "")

    def test_cli_decode_content_identity_guard(self):
        path = self.write()
        real = krf.capture_digest
        krf.capture_digest = lambda c: "0" * 64
        self.addCleanup(setattr, krf, "capture_digest", real)
        code, out, err = self.cli("decode", str(path))
        self.assertEqual(code, 1)
        self.assertIn("does not match the decoded content", err)
        self.assertEqual(out, "")

    # -- item 6: the manifest as a strict, portable typed contract
    def sound_manifest(self):
        path = self.write("mm.bin")
        c = krf.decode_capture(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        return c, krf.build_manifest(c, sha, model_pin="qwen27b-fp8-pin",
                                     model_sha256="a" * 64,
                                     container_sha256="b" * 64,
                                     rank_role="engine 0",
                                     graph_receipt="graph-1234",
                                     issue_receipt="issue-5678")

    def test_build_manifest_refuses_bad_inputs(self):
        c, _ = self.sound_manifest()
        sha = krf.capture_digest(c)
        with self.assertRaisesRegex(krf.ManifestError, "64 lowercase hex"):
            krf.build_manifest(c, "not-a-digest")
        with self.assertRaisesRegex(krf.ManifestError, "64 lowercase hex"):
            krf.build_manifest(c, "A" * 64)
        with self.assertRaisesRegex(krf.ManifestError, "portable identifier"):
            krf.build_manifest(c, sha, model_pin="/abs/host-path")
        with self.assertRaisesRegex(krf.ManifestError, "portable identifier"):
            krf.build_manifest(c, sha, model_pin="rel/ative")
        with self.assertRaisesRegex(krf.ManifestError, "portable identifier"):
            krf.build_manifest(c, sha, rank_role={"bad": "type"})
        with self.assertRaisesRegex(krf.ManifestError, "portable identifier"):
            krf.build_manifest(c, sha, issue_receipt="")
        with self.assertRaisesRegex(krf.ManifestError, "64 lowercase hex"):
            krf.build_manifest(c, sha, model_sha256="a" * 63)
        with self.assertRaisesRegex(krf.ManifestError, "64 lowercase hex"):
            krf.build_manifest(c, sha, container_sha256="A" * 64)

    def test_build_manifest_requires_sound_capture(self):
        path = self.write("bad-capture.bin", routes=[(999, 0, 0x3C00, 0)])
        c = krf.decode_capture(path)
        with self.assertRaisesRegex(krf.ManifestError, "not exportable"):
            krf.build_manifest(c, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_eligible_manifest_validates_clean(self):
        c, m = self.sound_manifest()
        self.assertEqual(m["status"], "eligible")
        self.assertEqual(m["status_reasons"], [])
        self.assertEqual(krf.validate_manifest(m, c), [])
        self.assertEqual(krf.validate_manifest(m), [])   # schema-only pass

    def test_incomplete_manifest_names_missing_metadata(self):
        path = self.write("inc.bin")
        c = krf.decode_capture(path)
        m = krf.build_manifest(c, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(m["status"], "incomplete")
        self.assertEqual(m["status_reasons"], list(krf.METADATA_FIELDS))
        self.assertEqual(krf.validate_manifest(m, c), [])
        self.assertIsNone(m["provenance"]["model_pin"])
        self.assertIsNone(m["provenance"]["issue_receipt"])

    def test_manifest_offsets_are_cumulative_and_deterministic(self):
        c, m = self.sound_manifest()
        self.assertEqual(m["capture"]["section_bytes"],
                         {"header": 36, "slots": 32, "routes": 60, "actq": 512, "acts": 16})
        self.assertEqual(m["capture"]["offsets"],
                         {"slots": 36, "routes": 68, "actq": 128, "acts": 640, "end": 656})

    def test_validate_manifest_rejects_non_object(self):
        c, _ = self.sound_manifest()
        for bad in ([], "v3 capture", 42, None, ()):
            with self.subTest(bad=type(bad).__name__):
                problems = krf.validate_manifest(bad, c)
                self.assertEqual(len(problems), 1)
                self.assertIn("not an object", problems[0])

    def test_validate_manifest_rejects_wrong_nested_types(self):
        c, m = self.sound_manifest()
        m["provenance"]["rank_role"] = {"bad": "type"}
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("provenance.rank_role {'bad': 'type'} is not a portable "
                            "identifier" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["capture"]["rows"] = "4"
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("capture.rows '4' is not an integer" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["route_pattern"]["per_expert"] = "a list"
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("per_expert" in p and "list of integers" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["schema"] = "1"
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("schema '1'" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["route_pattern"]["zero_routes"] = 0
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("zero_routes" in p and "boolean" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["capture"] = []
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("capture is not an object: list" in p for p in problems), problems)

    def test_validate_manifest_rejects_missing_and_extra_keys(self):
        c, m = self.sound_manifest()
        del m["planes"]
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("missing key 'planes'" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["surprise"] = 1
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("unexpected key 'surprise'" in p for p in problems), problems)
        c, m = self.sound_manifest()
        del m["capture"]["offsets"]
        m["capture"]["extra"] = 1
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("capture: missing key 'offsets'" in p for p in problems), problems)
        self.assertTrue(any("capture: unexpected key 'extra'" in p for p in problems), problems)
        c, m = self.sound_manifest()
        del m["provenance"]["model_pin"]
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("provenance: missing key 'model_pin'" in p for p in problems), problems)

    def test_validate_manifest_rejects_bad_digests_and_version(self):
        c, m = self.sound_manifest()
        m["provenance"]["model_sha256"] = "Z" * 64
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("model_sha256" in p and "64 lowercase hex" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["provenance"]["model_sha256"] = "a" * 63
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("model_sha256" in p and "64 lowercase hex" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["capture"]["content_sha256"] = "0" * 64
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("content_sha256 does not match" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["provenance"]["capture_source_version"] = 999
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("capture_source_version 999 != capture version 3" in p
                            for p in problems), problems)

    def test_validate_manifest_rejects_wrong_plane_contract(self):
        c, m = self.sound_manifest()
        m["planes"]["activation"]["encoding"] = "wrong"
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("planes.activation.encoding 'wrong'" in p for p in problems), problems)
        c, m = self.sound_manifest()
        del m["planes"]["activation"]["scale"]
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("planes.activation: missing key 'scale'" in p for p in problems), problems)

    def test_validate_manifest_rejects_noncanonical_sections_and_offsets(self):
        c, m = self.sound_manifest()
        m["capture"]["section_bytes"] = {}
        problems = krf.validate_manifest(m, c)
        self.assertEqual(sum(1 for p in problems if "section_bytes: missing key" in p), 5)
        c, m = self.sound_manifest()
        m["capture"]["section_bytes"]["acts"] = 0
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("section_bytes.acts 0, want canonical 16" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["capture"]["offsets"]["routes"] = 0
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("offsets.routes 0, want cumulative 68" in p for p in problems), problems)
        c, m = self.sound_manifest()
        m["capture"]["offsets"]["end"] += 1
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("offsets.end 657, want cumulative 656" in p for p in problems), problems)

    def test_validate_manifest_rejects_status_metadata_mismatch(self):
        c, m = self.sound_manifest()
        m["provenance"]["model_pin"] = None
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("status 'eligible', want 'incomplete' for this provenance" in p
                            for p in problems), problems)
        self.assertTrue(any("status_reasons [] != missing provenance fields ['model_pin']" in p
                            for p in problems), problems)
        c, m = self.sound_manifest()
        m["status"] = "incomplete"
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("status 'incomplete', want 'eligible' for this provenance" in p
                            for p in problems), problems)
        c, m = self.sound_manifest()
        m["status_reasons"] = ["model_pin"]
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("status_reasons ['model_pin'] != missing provenance fields []" in p
                            for p in problems), problems)

    def test_audit_probe_combination_is_named(self):
        # The r14 probe: wrong plane encoding, empty section sizes, an invalid
        # source version, a dict-valued rank_role and a path-bearing model_pin
        # must all come back as named problems, not an empty list.
        c, m = self.sound_manifest()
        m["planes"]["activation"]["encoding"] = "wrong"
        m["capture"]["section_bytes"] = {}
        m["provenance"]["capture_source_version"] = 999
        m["provenance"]["rank_role"] = {"bad": "type"}
        m["provenance"]["model_pin"] = "/abs/host-path"
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("planes.activation.encoding 'wrong'" in p for p in problems), problems)
        self.assertTrue(any("section_bytes: missing key 'header'" in p for p in problems), problems)
        self.assertTrue(any("capture_source_version 999 != capture version 3" in p for p in problems), problems)
        self.assertTrue(any("provenance.rank_role {'bad': 'type'} is not a portable "
                            "identifier" in p for p in problems), problems)
        self.assertTrue(any("provenance.model_pin '/abs/host-path' is not a portable "
                            "identifier" in p for p in problems), problems)
        self.assertGreaterEqual(len(problems), 5)

    def test_stream_reads_only_header_then_derived_payload(self):
        from io import BytesIO
        class ReadSpy(BytesIO):
            def __init__(self, data):
                super().__init__(data)
                self.requests = []
            def read(self, count=-1):
                self.requests.append(count)
                return super().read(count)
        raw = self.write().read_bytes()
        source = ReadSpy(raw + b"extra trailing bytes")
        with self.assertRaisesRegex(krf.CaptureError, "trailing"):
            krf._decode_stream(source, krf.max_capture_bytes())
        self.assertEqual(source.requests, [36, len(raw) - 36 + 1])
        source = ReadSpy(b"\x00" * len(raw))
        with self.assertRaisesRegex(krf.CaptureError, "bad magic"):
            krf._decode_stream(source, krf.max_capture_bytes())
        self.assertEqual(source.requests, [36])

    def test_manifest_bound_to_mutated_capture_refuses_by_name(self):
        c, m = self.sound_manifest()
        c.act_group = 0
        problems = krf.validate_manifest(m, c)
        self.assertTrue(any("bound capture" in p and "act_group" in p for p in problems))

    def test_section_digests_and_explicit_byte_order(self):
        c, m = self.sound_manifest()
        raw = self.dir.joinpath("mm.bin").read_bytes()
        offset = 0
        self.assertEqual(m["capture"]["byte_order"], "little")
        for name, length in m["capture"]["section_bytes"].items():
            self.assertEqual(m["capture"]["section_sha256"][name],
                             hashlib.sha256(raw[offset:offset + length]).hexdigest())
            offset += length
        m["capture"]["byte_order"] = "big"
        self.assertTrue(any("byte_order" in p for p in krf.validate_manifest(m)))
        for value in (None, {}, {name: "A" * 64 for name in krf._SECTION_NAMES}):
            _, m = self.sound_manifest()
            m["capture"]["section_sha256"] = value
            self.assertTrue(any("section_sha256" in p for p in krf.validate_manifest(m)))
        _, m = self.sound_manifest()
        m["capture"]["section_sha256"]["actq"] = "0" * 64
        self.assertTrue(any("section_sha256.actq" in p for p in krf.validate_manifest(m, c)))

    def test_standalone_geometry_refusals(self):
        for field, value in (("rows", 0), ("rows", -1), ("rows", krf.K_MAX_ROWS + 1),
                             ("hidden", 0), ("experts", 0), ("top_k", 0),
                             ("act_group", 0), ("act_group", 3), ("layer", -1),
                             ("version", 999), ("route_count", -1), ("route_count", 9)):
            with self.subTest(field=field, value=value):
                _, m = self.sound_manifest()
                m["capture"][field] = value
                if field == "version":
                    m["provenance"]["capture_source_version"] = value
                self.assertTrue(any(field in p for p in krf.validate_manifest(m)))

    def test_offset_types_are_refused_without_capture(self):
        for value in (None, "36", 36.0, True, [], {}, -1):
            with self.subTest(value=value):
                _, m = self.sound_manifest()
                m["capture"]["offsets"]["slots"] = value
                self.assertTrue(any("offsets.slots" in p for p in krf.validate_manifest(m)))

    def test_standalone_pattern_consistency(self):
        for field, value in (("per_expert", [-1] + [0] * 7),
                             ("per_expert", [0] * 8),
                             ("per_expert", [2, 0, 0, 2, 0, 2, 0, 0]),
                             ("experts_routed", -1),
                             ("max_run", 999), ("tokens_routed", 0),
                             ("tokens_unrouted", -1), ("zero_routes", True)):
            with self.subTest(field=field):
                _, m = self.sound_manifest()
                m["route_pattern"][field] = value
                self.assertTrue(any("route_pattern" in p for p in krf.validate_manifest(m)))

    def test_source_digest_identity_at_both_library_boundaries(self):
        c, m = self.sound_manifest()
        wrong = "0" * 64
        self.assertNotEqual(krf.capture_digest(c), wrong)
        with self.assertRaisesRegex(krf.ManifestError, "source digest"):
            krf.build_manifest(c, wrong)
        m["provenance"]["capture_source_sha256"] = wrong
        self.assertTrue(any("source digest" in p for p in krf.validate_manifest(m)))
        self.assertTrue(any("source digest" in p for p in krf.validate_manifest(m, c)))

    def test_mutable_capture_structural_refusals(self):
        for field, value in (("magic", 0), ("rows", 0), ("act_group", 0),
                             ("actq", b""), ("acts", b"x"), ("slots", []),
                             ("routes", []), ("routes", [(0, 0, -1, 0)] * 5),
                             ("routes", [(0, 0, 1)] * 5), ("slots", [True] * 8)):
            with self.subTest(field=field, value=value):
                c, _ = self.sound_manifest()
                setattr(c, field, value)
                with self.assertRaisesRegex(krf.ManifestError, "not exportable"):
                    krf.build_manifest(c, "0" * 64)

    def test_nonportable_control_and_drive_identifiers(self):
        c, _ = self.sound_manifest()
        for value in (" ", "pin\nvalue", "pin\x00value", "C:relative"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(krf.ManifestError, "portable identifier"):
                    krf.build_manifest(c, krf.capture_digest(c), model_pin=value)

    def test_missing_capture_is_named_without_path(self):
        for command in ("decode", "check", "digest"):
            code, out, err = self.cli(command, str(self.dir / "missing.bin"))
            self.assertEqual(code, 2)
            self.assertEqual(out, "")
            self.assertIn("FileNotFoundError", err)
            self.assertNotIn(str(self.dir), err)

    def test_read_stays_bounded_if_file_grows_after_stat(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        path = self.write()
        cap = len(path.read_bytes()) - 1
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_size=0)):
            with self.assertRaisesRegex(krf.CaptureError, "maximum allocation"):
                krf.decode_capture(path, max_bytes=cap)

    # -- the CLI metadata input
    def metadata_file(self, obj):
        path = self.dir / "meta.json"
        path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
        return path

    def test_cli_decode_with_metadata_file_is_eligible(self):
        path = self.write()
        meta = self.metadata_file({"model_pin": "qwen27b-fp8-pin",
                                   "model_sha256": "a" * 64,
                                   "container_sha256": "b" * 64,
                                   "rank_role": "engine 0",
                                   "graph_receipt": "graph-1234",
                                   "issue_receipt": "issue-5678"})
        code, out, err = self.cli("decode", str(path), "--metadata", str(meta))
        self.assertEqual(code, 0, err)
        m = json.loads(out)
        self.assertEqual(m["status"], "eligible")
        self.assertEqual(m["status_reasons"], [])
        self.assertEqual(krf.validate_manifest(m, krf.decode_capture(path)), [])

    def test_cli_decode_partial_metadata_names_only_the_missing(self):
        path = self.write()
        meta = self.metadata_file({"model_pin": "pin-a", "rank_role": "engine 0"})
        code, out, err = self.cli("decode", str(path), "--metadata", str(meta))
        self.assertEqual(code, 0, err)
        m = json.loads(out)
        self.assertEqual(m["status"], "incomplete")
        self.assertEqual(m["status_reasons"],
                         ["model_sha256", "container_sha256", "graph_receipt", "issue_receipt"])
        self.assertEqual(krf.validate_manifest(m, krf.decode_capture(path)), [])

    def test_cli_decode_rejects_bad_metadata(self):
        path = self.write()
        cases = [
            ("[1, 2]", "not an object"),
            (json.dumps({"model_pin": "x", "surprise": 1}), "unexpected key"),
            (json.dumps({"model_pin": "/abs/host-path"}), "portable identifier"),
            (json.dumps({"model_sha256": "A" * 64}), "64 lowercase hex"),
            ("{not json", "while reading"),
        ]
        for text, why in cases:
            with self.subTest(why=why):
                meta = self.metadata_file(text)
                code, out, err = self.cli("decode", str(path), "--metadata", str(meta))
                self.assertEqual(code, 3)
                self.assertIn(why, err)
                self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
