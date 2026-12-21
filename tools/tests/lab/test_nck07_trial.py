"""No devices needed for Nano trial order, rank and lifecycle checks."""

import importlib.util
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
        trial.check_spans(PAIR + PAIR, "pair")
        for wrong in (
            PAIR.splitlines()[0],
            PAIR.replace("204@204", "204@0"),
            PAIR.replace("q=16", "q=0"),
        ):
            with self.assertRaises(RuntimeError):
                trial.check_spans(wrong, "pair")
        with self.assertRaises(RuntimeError):
            trial.check_spans(PAIR, "three")

    def test_startup_failure_stops_only_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(build=root, model_root=root, explain_only=False)
            model = trial.config("pair", "wall")[2]
            explanation = json.dumps(
                {
                    "values": {
                        "tuning": {
                            key.replace("-", "_"): model[key]
                            for key in ["tp-ownership", "expert-split"]
                        }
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
