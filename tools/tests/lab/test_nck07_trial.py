"""No devices needed for Nano trial order, rank and lifecycle checks."""

import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "lab/radiance/nck07_trial.py"
spec = importlib.util.spec_from_file_location("trial", SCRIPT)
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)

PAIR = """Nano rank 0 q=0 gdp=10@0 dense=6144@0 shared=1536@0 experts=204@0
Nano rank 1 q=0 gdp=10@10 dense=6144@6144 shared=1536@1536 experts=204@204
Nano rank 2 q=16 gdp=4@20 dense=0@12288 shared=1024@3072 experts=104@408
"""


class NanoTrial(unittest.TestCase):
    def test_repeat_hidden_token(self):
        def reply(i):
            token = {"token": "", "logprob": -0.2}
            choice = {"token_ids": [i], "logprobs": {"content": [token]}}
            return io.StringIO(json.dumps({"choices": [choice]}))

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                trial.urllib.request,
                "urlopen",
                side_effect=[reply(i % 2) for i in range(100)],
            ) as mock,
        ):
            trial.repeat(Path(tmp))
            self.assertTrue(json.loads(mock.call_args.args[0].data)["return_token_ids"])
            self.assertEqual((Path(tmp) / "distinct.txt").read_text(), "2\n")

    def test_wait_for_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            journal = session / "session.json"
            log = session / "engine-a.log"
            log.write_text(PAIR)
            proc = SimpleNamespace(poll=lambda: None)
            states = iter(["healthy", "running"])

            def tick(_):
                journal.write_text(json.dumps({"state": next(states)}))

            def request(*args, **kwargs):
                self.assertEqual(json.loads(journal.read_text())["state"], "running")
                return io.StringIO('{"data":[{"id":"nemochonk"}]}')

            with (
                patch.object(trial.time, "sleep", tick),
                patch.object(trial.urllib.request, "urlopen", request),
            ):
                self.assertEqual(
                    trial.ready(proc, session, trial.config("pair", "wall")[2]), log
                )

    def test_answer(self):
        for answer, reason, valid in [
            (" 4 ", "stop", True),
            ("", "length", False),
            ("4", "length", False),
            ("14", "stop", False),
        ]:
            data = {
                "choices": [{"message": {"content": answer}, "finish_reason": reason}],
                "usage": {"completion_tokens": 43},
            }
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(
                    trial.urllib.request,
                    "urlopen",
                    return_value=io.StringIO(json.dumps(data)),
                ),
            ):
                if valid:
                    trial.check_answer(Path(tmp), 19001)
                else:
                    with self.assertRaisesRegex(RuntimeError, "decode smoke"):
                        trial.check_answer(Path(tmp), 19001)
                receipt = json.loads((Path(tmp) / "answer.json").read_text())
                self.assertEqual(receipt["finish_reason"], reason)
                self.assertNotIn("content", receipt)

    def test_paired_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (arm, kind) in enumerate(trial.schedule("abba") * 3):
                run = root / f"{i + 1}-{arm}-{kind}"
                (run / "session").mkdir(parents=True)
                engine = run / "session/engine-test.log"
                engine.write_text(
                    "".join(
                        f"I[{r}] mover: 4 dispatches, 0 promotions, 0 demotions, 0 staged\n"
                        for r in range(3)
                    )
                )
                # A linear time trend cancels inside every paired block.
                value = 50 + i + (3 if arm == "three" else 0)
                rows = [
                    {"clients": n, "wall_tps": n * value, "decode_ms_step": 10}
                    for n in (1, 4)
                ] + [{"target": n, "first_s": 2} for n in (8192, 32768)]
                (run / "control.jsonl").write_text("\n".join(map(json.dumps, rows)))
            summary = trial.abba_summary(root)
            self.assertEqual(summary["single_tps"]["A"]["blocks"], [51.5, 55.5, 59.5])
            self.assertEqual(summary["four_tps"]["B_minus_A"]["ci95"], [12, 12])
            engine.write_text("")
            with self.assertRaisesRegex(ValueError, "resident"):
                trial.abba_summary(root)

    def test_capacity_candidate(self):
        args = SimpleNamespace(sizes=[1048576, 1048576], interleave="0", experts=204)
        expected = yaml.safe_load(trial.variant(args, "pair", "load")[1])
        path = trial.CONFIGS / "candidates/nemochonk-tp3-pair-2x1m.yaml"
        actual = yaml.safe_load(path.read_text())
        for doc in (actual, expected):
            del doc["x-bigcherry"]["description"]
        self.assertEqual(actual, expected)

    def test_help(self):
        help_text = subprocess.check_output(
            [trial.sys.executable, SCRIPT, "--help"], text=True
        )
        self.assertIn("95% intervals", help_text)

    def test_order(self):
        for mode, arms in [("ab", "AB"), ("abba", "ABBA"), ("profile", "ABAB")]:
            self.assertEqual(
                "".join(
                    "A" if arm == "pair" else "B" for arm, _ in trial.schedule(mode)
                ),
                arms,
            )
        self.assertEqual(
            [kind for _, kind in trial.schedule("profile")],
            ["decode"] * 2 + ["prefill"] * 2,
        )

    def test_profile(self):
        for arm, kind in trial.schedule("profile"):
            base = yaml.safe_load(trial.config(arm, "wall")[1])
            profile = yaml.safe_load(trial.config(arm, kind)[1])
            self.assertIs(profile["models"]["nemochonk"].pop("profile-ops"), True)
            self.assertEqual(base, profile)

    def test_actual_spans(self):
        model = trial.config("pair", "wall")[2]
        trial.check_spans(PAIR + PAIR, model)
        for wrong in (
            PAIR.splitlines()[0],
            PAIR.replace("204@204", "204@0"),
            PAIR.replace("q=16", "q=0"),
        ):
            with self.assertRaises(RuntimeError):
                trial.check_spans(wrong, model)
        with self.assertRaises(RuntimeError):
            trial.check_spans(PAIR, trial.config("three", "wall")[2])

    def test_residency(self):
        lines = [
            f"I[{n}] mover: 33 dispatches, 0 promotions, 0 demotions, 0 staged"
            for n in range(3)
        ]
        log = "\n".join(lines)
        self.assertTrue(trial.resident(log))
        for bad in (
            log.replace("0 promotions", "1 promotions"),
            lines[0],
            log + "note experts-from-host:",
        ):
            self.assertFalse(trial.resident(bad))

    def test_even(self):
        args = SimpleNamespace(even=True)
        m = trial.variant(args, "three", "wall")[2]
        self.assertIn(
            "lk=8,8,8;lv=8,8,8;ffn=4096,4096,4096;shx=1280,1280,1536", m["tp-ownership"]
        )
        with self.assertRaises(ValueError):
            trial.variant(args, "pair", "wall")

    def test_placement(self):
        args = SimpleNamespace(experts=184, chunk=4096, gdp_pair=True, shared_pair=True)
        model = trial.variant(args, "pair", "wall")[2]
        self.assertEqual(model["max-num-batched-tokens"], 4096)
        self.assertEqual(model["expert-split"], "184,184,144")
        self.assertIn("lk=12,12,0;lv=12,12,0", model["tp-ownership"])
        trial.check_spans(
            "Nano rank 0 q=0 gdp=12@0 dense=6144@0 shared=2048@0 experts=184@0\n"
            "Nano rank 1 q=0 gdp=12@12 dense=6144@6144 shared=2048@2048 experts=184@184\n"
            "Nano rank 2 q=16 gdp=0@24 dense=0@12288 shared=0@4096 experts=144@368",
            model,
        )
        with self.assertRaises(RuntimeError):
            trial.check_spans(PAIR, model)

    def test_startup_failure_stops_only_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(build=root, model_root=root, explain_only=False)
            model = trial.config("pair", "wall")[2]
            explanation = json.dumps(
                {
                    "values": {
                        "engine": {
                            key.replace("-", "_"): value for key, value in model.items()
                        },
                        "tuning": {
                            key.replace("-", "_"): model[key]
                            for key in ["tp-ownership", "expert-split"]
                        },
                    }
                }
            )
            run = root / "one"
            with (
                patch.object(subprocess, "check_output", return_value=explanation),
                patch.object(subprocess, "Popen") as start,
                patch.object(subprocess, "run") as stop,
                patch.object(trial, "snapshot"),
                patch.object(trial.socket, "socket"),
                patch.object(trial, "ready", side_effect=TimeoutError),
            ):
                start.return_value.poll.return_value = None
                with self.assertRaises(TimeoutError):
                    trial.trial(args, run, "pair", "wall")
                self.assertEqual(start.call_args.args[0][1], "serve")
                self.assertEqual(
                    stop.call_args.args[0][1:], ["stop", "--run-dir", run / "session"]
                )
                start.return_value.wait.assert_called_once()

    def test_quality_control(self):
        samples = [
            trial.config(arm, kind)[2] for arm, kind in trial.schedule("quality")
        ]
        self.assertEqual([m["tp"] for m in samples], [1, 3, 3])
        for key in (
            "model",
            "max-model-len",
            "max-num-seqs",
            "num-speculative-tokens",
            "kv-cache-dtype",
            "max-num-batched-tokens",
        ):
            self.assertEqual(len({m[key] for m in samples}), 1)
        self.assertEqual(samples[0]["num-speculative-tokens"], 0)
        for m in samples:
            self.assertNotIn("vision-tower-placement", m)
        self.assertIn("vision-tower-placement", trial.config("pair", "wall")[2])

    def test_mixed_lengths(self):
        args = SimpleNamespace(
            sizes=[32768, 262144, 32768, 1048576], busy_chunk="512", interleave="1"
        )
        for arm, kind in trial.schedule("load"):
            self.assertEqual(kind, "load")
            m = trial.variant(args, arm, kind)[2]
            self.assertEqual(m["busy-prefill-chunk"], "512")
            self.assertEqual(m["prefill-interleave"], "1")
            self.assertEqual(m["max-model-len"], 1048576)
            self.assertEqual(m["max-num-seqs"], 4)

    def test_quality_gate(self):
        for mean, tail, top, verdict in (
            (0.00307, 0.084, 0.968, True),
            (0.004, 0.01, 1, False),
            (0.001, 0.09, 1, False),
            (0.001, 0.01, 0.96, False),
        ):
            scores = {
                "positions": 7104,
                "kld": {"mean": mean, "p99_9": tail},
                "top1_agreement": top,
            }
            self.assertEqual(trial.check_quality({"all": scores}), verdict)

    def test_port_release(self):
        with (
            patch.object(trial.socket, "socket") as sock,
            patch.object(trial.time, "sleep") as delay,
        ):
            bind = sock.return_value.__enter__.return_value.bind
            bind.side_effect = [OSError(trial.errno.EADDRINUSE, "busy"), None]
            trial.wait_for_port()
            delay.assert_called_once_with(1)
            bind.side_effect = OSError(trial.errno.EACCES, "denied")
            with self.assertRaises(PermissionError):
                trial.wait_for_port()

    def test_helper_control(self):
        args = SimpleNamespace(
            mode="helper",
            out=Path("trial"),
            arm="three",
            helper_gib=0,
            explain_only=True,
        )
        with patch.object(trial, "trial") as schedule:
            trial.incremental_kl(args)
        self.assertEqual(
            [call.args[0].helper_gib for call in schedule.call_args_list],
            [0, 2, 4, 6, 8],
        )
        for call in schedule.call_args_list:
            self.assertEqual(call.args[2:], ("three", "quality"))
        self.assertEqual(args.helper_gib, 0)

    def test_cache_control(self):
        args = SimpleNamespace(
            mode="cache", out=Path("trial"), arm="pair", cache="bf16", explain_only=True
        )
        with patch.object(trial, "trial") as schedule:
            trial.incremental_kl(args)
        self.assertEqual(
            [(c.args[0].cache, *c.args[2:]) for c in schedule.call_args_list],
            [("bf16", "pair", "quality"), ("bf16_i8", "pair", "quality")],
        )

    def test_helper_placement(self):
        for arm in ("pair", "three"):
            for size in (2, 4, 6, 8):
                with tempfile.TemporaryDirectory() as tmp:
                    base = trial.config(arm, "wall")[1]
                    doc = yaml.safe_load(trial.helper_config(base, Path(tmp), size))
                    self.assertEqual(doc["models"], yaml.safe_load(base)["models"])
                    extra = doc["x-bigcherry"]
                    self.assertEqual(
                        extra["helpers"],
                        [
                            {
                                "arch": "gfx1030",
                                "count": 1,
                                "placement": "head",
                                "budget-mib": 1024 * size,
                            }
                        ],
                    )
                    data = Path(extra["handoff"]["heat"]).read_bytes()
                    self.assertEqual(len(data), 128 * 512 * 4)

                    def key(layer, expert, data=data):
                        return trial.struct.unpack_from(
                            "<I", data, (512 * layer + expert) * 4
                        )[0]

                    self.assertLess(key(5, 511), key(5, 408))
                    self.assertLess(key(5, 408), key(5, 407))
                    self.assertLess(key(71, 0), key(72, 511))

    def test_single_slot_and_cache(self):
        args = SimpleNamespace(cache="bf16_i8", depth=1048576, draft=3)
        for arm, kind in trial.schedule("depth"):
            model = trial.variant(args, arm, kind)[2]
            self.assertEqual(model["max-model-len"], args.depth)
            self.assertEqual(model["max-num-seqs"], 1)
            self.assertEqual(model["kv-cache-dtype"], args.cache)
            self.assertEqual(model["num-speculative-tokens"], 3)
        for arm, kind in trial.schedule("quality"):
            model = trial.variant(args, arm, kind)[2]
            self.assertEqual(model["num-speculative-tokens"], 0)
            self.assertEqual(
                model["kv-cache-dtype"], "bf16" if arm == "reference" else args.cache
            )

    def test_packed_quality_gates(self):
        result = {
            "all": {
                "positions": 112,
                "kld": {"mean": 0.00301, "p99_9": 0.081},
                "top1_agreement": 0.969,
            }
        }
        self.assertTrue(trial.check_quality(result))
        self.assertFalse(trial.check_quality(result, True))


class HelperMapTests(unittest.TestCase):
    def setUp(self):
        phases = ("prefill", "decode")
        self.stats = {
            "format": "radiance-expert-stats/1",
            "arch": "mistrallarge5",
            "final": True,
            "tp": 3,
            "n_trunk_layers": 72,
            "layer_experts": [512] * 28 + [0] * 44 + [512],
            "top_k": [10] * 73,
            "tokens": {"prefill": 1, "decode": 1, "mixed": 0, "draft": 7},
            "ranks": {k: [0] * 3 for k in ("unmapped", "unclassified", "dropped")},
            "counts": {k: [[0] * 502 + [1] * 10 for _ in range(28)] for k in phases},
            "observed_tokens": {k: [1] * 28 for k in phases},
            "selections": {k: [10] * 28 for k in phases},
        }

    def order(self, **opts):
        return trial.reserved_order(self.stats, 5652, "164,164,184", cold=True, **opts)

    def test_zero_routes_and_named_layers(self):
        self.stats["counts"]["prefill"][4][328] = 1
        self.stats["counts"]["prefill"][4][511] = 0
        keys = self.order(layers=[4, 9], unrouted=True)
        eligible = {
            (l, e)
            for l, row in enumerate(keys)
            for e, v in enumerate(row)
            if 5652 <= v < 1 << 20
        }
        self.assertEqual(
            eligible, {(l, e) for l in (4, 9) for e in range(328, 502)} - {(4, 328)}
        )
        self.assertEqual(sum(v < 5652 for row in keys for v in row), 5652)

    def test_reject_nontrunk_and_missing_routes(self):
        for layers in ([72], [28], [1, 1], []):
            with self.assertRaises(ValueError):
                self.order(layers=layers)
        self.stats["ranks"]["dropped"][1] = 1
        with self.assertRaises(ValueError):
            self.order()

    def test_layered_stays_in_one_span(self):
        keys = self.order(layered=True)
        self.assertEqual(sorted(keys[0][328:]), list(range(5652, 5652 + 184)))
        self.assertGreater(keys[72][0], 5652 + 184)

    def test_compare_keeps_control_off(self):
        args = SimpleNamespace(
            mode="helper",
            helper_compare=True,
            arm="pair",
            explain_only=True,
            out=Path("test"),
        )
        with patch.object(trial, "trial") as run:
            trial.incremental_kl(args)
        self.assertEqual(
            [
                (c.args[0].helper_gib, c.args[0].helper_layered)
                for c in run.call_args_list
            ],
            [(0, False), (2, False), (2, True)],
        )

    def test_only_live_worker_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "session").mkdir()
            log = run / "session/helper0-123.log"
            text = "runtime map owns 642 experts, 1.998 GiB\nserved 2 requests, 10 rows, {} routes"
            (run / "session/helper0-measuring-123.log").write_text(text.format(9))
            log.write_text(text.format(0))
            with self.assertRaises(ValueError):
                trial.worker_service(run)
            log.write_text(text.format(4))
            self.assertEqual(trial.worker_service(run)["routes"], 4)

    def test_idle_probe_balances_and_detects_spill(self):
        keys = self.order(layers=[1, 4], unrouted=True)
        self.assertEqual({keys[1][328], keys[4][328]}, {5652, 5653})
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "session").mkdir()
            import struct

            (run / "cold-tail.hot-first").write_bytes(
                struct.pack("<65536I", *(v for row in keys for v in row))
            )
            path = (
                run
                / "session/manifest-native-00000000-0000-0000-0000-000000000000.json"
            )
            experts = [[1, 328], [4, 328]]

            def write():
                path.write_text(
                    json.dumps(
                        {
                            "spec": {
                                "handoff": {
                                    "placement": {"engine_resident_units": 5652}
                                },
                                "plan": {
                                    "owner_map": {
                                        "helpers": [{"count": 2, "experts": experts}]
                                    }
                                },
                            }
                        }
                    )
                )

            write()
            trial.verify_cold_map(run, 5652)
            with self.assertRaises(ValueError):
                trial.verify_cold_map(run, 5651)
            experts[0] = [2, 328]
            write()
            with self.assertRaises(ValueError):
                trial.verify_cold_map(run, 5652)
